from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .models import FlavorContext, FlavorRecord, canonicalize_text, pair_key
from .validator import expected_classification


FLAVORDB_BASE_URL = "https://cosylab.iiitd.edu.in/flavordb"
FLAVORDB_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
FLAVORDB_TIMEOUT_SECONDS = 30
FLAVORDB_SOURCE_NAME = "FlavorDB"

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FlavorDBIngredientProfile:
    canonical_name: str
    entity_id: int
    entity_name: str
    category: str | None
    compound_ids: set[str]
    compound_names_by_id: dict[str, str]
    sensory_terms: set[str]


class FlavorDBClient:
    def __init__(
        self,
        *,
        base_url: str = FLAVORDB_BASE_URL,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = self._resolve_cache_dir(cache_dir)
        self._profiles_by_query: dict[str, FlavorDBIngredientProfile | None] = {}
        logger.info("FlavorDB client initialized: base_url=%s cache_dir=%s", self.base_url, self.cache_dir)

    def get_ingredient_profile(
        self,
        ingredient: str,
    ) -> FlavorDBIngredientProfile | None:
        canonical_query = canonicalize_text(ingredient)
        if not canonical_query:
            return None
        if canonical_query in self._profiles_by_query:
            logger.debug(
                "FlavorDB memory cache hit: ingredient=%s found=%s",
                canonical_query,
                self._profiles_by_query[canonical_query] is not None,
            )
            return self._profiles_by_query[canonical_query]
        lookup_start = perf_counter()
        logger.info("FlavorDB ingredient lookup started: ingredient=%s", canonical_query)
        entity = self._find_entity(canonical_query)
        if entity is None:
            self._profiles_by_query[canonical_query] = None
            logger.info(
                "FlavorDB ingredient lookup missing: ingredient=%s elapsed=%.2fs",
                canonical_query,
                perf_counter() - lookup_start,
            )
            return None
        payload = self._fetch_entity_json(int(entity["entity_id"]))
        profile = self._build_profile(canonical_query, entity, payload)
        self._profiles_by_query[canonical_query] = profile
        logger.info(
            "FlavorDB ingredient lookup finished: ingredient=%s entity_id=%s entity_name=%s compounds=%s sensory_terms=%s elapsed=%.2fs",
            canonical_query,
            profile.entity_id,
            profile.entity_name,
            len(profile.compound_ids),
            len(profile.sensory_terms),
            perf_counter() - lookup_start,
        )
        return profile

    def _find_entity(self, canonical_query: str) -> dict[str, Any] | None:
        for query in self._build_entity_queries(canonical_query):
            cache_key = f"entity_search__{canonicalize_text(query).replace(' ', '_')}"
            cached = self._read_cache(cache_key)
            logger.debug(
                "FlavorDB entity search: ingredient=%s query=%s cache_hit=%s",
                canonical_query,
                query,
                cached is not None,
            )
            results = cached if cached is not None else self._fetch_json("/entities", {"entity": query})
            if cached is None:
                self._write_cache(cache_key, results)
            if not isinstance(results, list):
                continue
            selected = self._select_best_entity_result(canonical_query, results)
            if selected is not None:
                return selected
        return None

    def _build_entity_queries(self, canonical_query: str) -> list[str]:
        queries = [canonical_query]
        tokens = canonical_query.split()
        if len(tokens) > 1:
            queries.append(" ".join(tokens[-2:]))
            queries.extend(tokens)
        deduped: list[str] = []
        seen: set[str] = set()
        for query in queries:
            cleaned = canonicalize_text(query)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        return deduped

    def _select_best_entity_result(
        self,
        canonical_query: str,
        results: list[Any],
    ) -> dict[str, Any] | None:
        scored: list[tuple[int, dict[str, Any]]] = []
        query_terms = set(canonical_query.split())
        for result in results:
            if not isinstance(result, dict) or result.get("entity_id") is None:
                continue
            aliases = self._result_aliases(result)
            score = 0
            if canonical_query in aliases:
                score += 100
            if any(canonical_query in alias or alias in canonical_query for alias in aliases):
                score += 50
            if any(query_terms and query_terms.issubset(set(alias.split())) for alias in aliases):
                score += 25
            score += max((len(query_terms.intersection(set(alias.split()))) for alias in aliases if alias), default=0)
            if score:
                scored.append((score, result))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]

    def _result_aliases(self, result: dict[str, Any]) -> set[str]:
        aliases: set[str] = set()
        for field_name in ("entity_alias", "entity_alias_readable", "entity_alias_synonyms", "natural_source_name"):
            raw_value = result.get(field_name)
            if not raw_value:
                continue
            for value in str(raw_value).replace("@", ",").split(","):
                canonical = canonicalize_text(value)
                if canonical:
                    aliases.add(canonical)
        for raw_value in result.get("matched_term", []) or []:
            canonical = canonicalize_text(str(raw_value))
            if canonical:
                aliases.add(canonical)
        return aliases

    def _fetch_entity_json(self, entity_id: int) -> dict[str, Any]:
        cache_key = f"entity_details__{entity_id}"
        cached = self._read_cache(cache_key)
        if isinstance(cached, dict):
            logger.debug("FlavorDB entity detail cache hit: entity_id=%s", entity_id)
            return cached
        payload = self._fetch_json("/entities_json", {"id": str(entity_id)})
        if not isinstance(payload, dict):
            raise ValueError(f"FlavorDB returned non-object entity payload for {entity_id}")
        self._write_cache(cache_key, payload)
        return payload

    def _build_profile(
        self,
        canonical_query: str,
        entity: dict[str, Any],
        payload: dict[str, Any],
    ) -> FlavorDBIngredientProfile:
        compound_ids: set[str] = set()
        compound_names_by_id: dict[str, str] = {}
        sensory_terms: set[str] = set()
        for molecule in payload.get("molecules", []) or []:
            if not isinstance(molecule, dict):
                continue
            pubchem_id = str(molecule.get("pubchem_id") or "").strip()
            if not pubchem_id:
                continue
            compound_id = f"pubchem:{pubchem_id}"
            compound_ids.add(compound_id)
            common_name = str(molecule.get("common_name") or pubchem_id).strip()
            compound_names_by_id[compound_id] = f"{common_name} (PubChem {pubchem_id})"
            sensory_terms.update(self._split_terms(molecule.get("flavor_profile")))
            sensory_terms.update(self._split_terms(molecule.get("fooddb_flavor_profile")))
            sensory_terms.update(self._split_terms(molecule.get("fema_flavor_profile")))
        return FlavorDBIngredientProfile(
            canonical_name=canonical_query,
            entity_id=int(payload.get("entity_id") or entity["entity_id"]),
            entity_name=str(payload.get("entity_alias_readable") or entity.get("entity_alias_readable") or canonical_query),
            category=payload.get("category_readable") or entity.get("category_readable"),
            compound_ids=compound_ids,
            compound_names_by_id=compound_names_by_id,
            sensory_terms=sensory_terms,
        )

    def _split_terms(self, raw_value: Any) -> set[str]:
        if raw_value is None:
            return set()
        terms: set[str] = set()
        for item in str(raw_value).replace("@", ",").split(","):
            canonical = canonicalize_text(item)
            if canonical and canonical != "not available":
                terms.add(canonical)
        return terms

    def _fetch_json(self, path: str, query: dict[str, str]) -> Any:
        encoded_query = urllib.parse.urlencode(query)
        url = f"{self.base_url}{path}?{encoded_query}"
        logger.debug("FlavorDB HTTP request started: path=%s query=%s", path, query)
        request = urllib.request.Request(
            url,
            headers={
                "accept": "application/json,text/html;q=0.9,*/*;q=0.8",
                "user-agent": FLAVORDB_USER_AGENT,
            },
        )
        with urllib.request.urlopen(request, timeout=FLAVORDB_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
        logger.debug("FlavorDB HTTP request finished: path=%s query=%s", path, query)
        if isinstance(payload, str):
            return json.loads(payload)
        return payload

    def _resolve_cache_dir(self, cache_dir: str | Path | None) -> Path | None:
        raw_env_path = os.environ.get("THEORY_OF_TASTE_FLAVORDB_CACHE_DIR")
        if cache_dir is None and not raw_env_path:
            return None
        path = Path(cache_dir or raw_env_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _cache_path(self, cache_key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{cache_key}.json"

    def _read_cache(self, cache_key: str) -> Any | None:
        path = self._cache_path(cache_key)
        if path is None or not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, str):
            return json.loads(payload)
        return payload

    def _write_cache(self, cache_key: str, payload: Any) -> None:
        path = self._cache_path(cache_key)
        if path is None:
            return
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class FlavorRAGAgent:
    def __init__(
        self,
        flavor_db_client: FlavorDBClient | None = None,
    ) -> None:
        self.flavor_db_client = flavor_db_client or FlavorDBClient()

    def retrieve_ingredient_pair_context(
        self,
        candidate_ingredients: list[str],
        max_pairs: int | None = None,
    ) -> FlavorContext:
        canonical_ingredients: list[str] = []
        seen_ingredients: set[str] = set()
        for ingredient in candidate_ingredients:
            canonical = canonicalize_text(ingredient)
            if canonical and canonical not in seen_ingredients:
                seen_ingredients.add(canonical)
                canonical_ingredients.append(canonical)
        logger.info(
            "FlavorRAG candidate ingredients prepared: input=%s canonical=%s max_pairs=%s",
            len(candidate_ingredients),
            len(canonical_ingredients),
            max_pairs,
        )
        if max_pairs is not None:
            pairings = self._select_bounded_pairings(
                canonical_ingredients,
                max_pairs=max_pairs,
            )
            covered_ingredients = {
                ingredient
                for pair in pairings
                for ingredient in pair
            }
            logger.info(
                "FlavorRAG bounded pair selection finished: pairs=%s candidate_coverage=%s/%s",
                len(pairings),
                len(covered_ingredients),
                len(canonical_ingredients),
            )
            return self.retrieve_flavor_context(pairings)

        pairings: list[tuple[str, str]] = []
        for left_index, ingredient_a in enumerate(canonical_ingredients):
            for ingredient_b in canonical_ingredients[left_index + 1 :]:
                pairings.append((ingredient_a, ingredient_b))
        logger.info("FlavorRAG generated ingredient pairs: pairs=%s", len(pairings))
        return self.retrieve_flavor_context(pairings)

    def _select_bounded_pairings(
        self,
        canonical_ingredients: list[str],
        *,
        max_pairs: int,
    ) -> list[tuple[str, str]]:
        if max_pairs <= 0 or len(canonical_ingredients) < 2:
            return []
        pairings: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()

        def add_pair(ingredient_a: str, ingredient_b: str) -> bool:
            if ingredient_a == ingredient_b:
                return False
            normalized_pair = pair_key(ingredient_a, ingredient_b)
            if normalized_pair in seen_pairs:
                return False
            seen_pairs.add(normalized_pair)
            pairings.append(normalized_pair)
            return len(pairings) >= max_pairs

        pivot_count = min(12, len(canonical_ingredients))
        pivots = canonical_ingredients[:pivot_count]

        for left_index, ingredient_a in enumerate(pivots):
            for ingredient_b in pivots[left_index + 1 :]:
                if add_pair(ingredient_a, ingredient_b):
                    return pairings

        for index, ingredient in enumerate(canonical_ingredients[pivot_count:]):
            pivot = pivots[index % pivot_count]
            if add_pair(pivot, ingredient):
                return pairings

        for left_index, ingredient_a in enumerate(canonical_ingredients):
            for ingredient_b in canonical_ingredients[left_index + 1 :]:
                if add_pair(ingredient_a, ingredient_b):
                    return pairings
        return pairings

    def retrieve_flavor_context(
        self,
        key_flavor_pairings: list[tuple[str, str]],
    ) -> FlavorContext:
        retrieval_start = perf_counter()
        logger.info("FlavorRAG retrieval started: requested_pairs=%s", len(key_flavor_pairings))
        seen_pairs: set[tuple[str, str]] = set()
        records: list[FlavorRecord] = []
        for ingredient_a, ingredient_b in key_flavor_pairings:
            normalized_pair = pair_key(ingredient_a, ingredient_b)
            if normalized_pair in seen_pairs:
                continue
            seen_pairs.add(normalized_pair)
            records.append(self._build_record(normalized_pair))
        missing_records = sum(1 for record in records if record.status == "missing_flavor_data")
        logger.info(
            "FlavorRAG retrieval finished: records=%s supported=%s missing=%s elapsed=%.2fs",
            len(records),
            len(records) - missing_records,
            missing_records,
            perf_counter() - retrieval_start,
        )
        return FlavorContext(flavor_context=records)

    def _build_record(self, pair: tuple[str, str]) -> FlavorRecord:
        try:
            profile_a = self.flavor_db_client.get_ingredient_profile(pair[0])
            profile_b = self.flavor_db_client.get_ingredient_profile(pair[1])
        except (OSError, TimeoutError, urllib.error.URLError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("FlavorDB lookup failed for pair=%s: %s", pair, exc)
            profile_a = None
            profile_b = None
        if profile_a is None or profile_b is None:
            logger.debug(
                "FlavorDB pair missing data: pair=%s profile_a=%s profile_b=%s",
                pair,
                profile_a is not None,
                profile_b is not None,
            )
            return FlavorRecord(
                pair=pair,
                status="missing_flavor_data",
                similarity_score=None,
                classification=None,
                shared_compound_count=0,
                shared_compounds=[],
                sensory_overlap=[],
                technique_guidance=None,
                evidence_source=FLAVORDB_SOURCE_NAME,
            )
        shared_compound_ids = profile_a.compound_ids.intersection(profile_b.compound_ids)
        union_count = len(profile_a.compound_ids.union(profile_b.compound_ids))
        similarity_score = round(len(shared_compound_ids) / union_count, 3) if union_count else 0.0
        classification = expected_classification(similarity_score)
        shared_compounds = sorted(
            profile_a.compound_names_by_id.get(compound_id)
            or profile_b.compound_names_by_id.get(compound_id)
            or compound_id
            for compound_id in shared_compound_ids
        )
        sensory_overlap = sorted(profile_a.sensory_terms.intersection(profile_b.sensory_terms))[:12]
        if not sensory_overlap:
            sensory_overlap = sorted(profile_a.sensory_terms.union(profile_b.sensory_terms))[:8]
        return FlavorRecord(
            pair=pair,
            similarity_score=similarity_score,
            classification=classification,
            shared_compound_count=len(shared_compound_ids),
            shared_compounds=shared_compounds,
            sensory_overlap=sensory_overlap,
            technique_guidance=self._build_technique_guidance(classification),
            evidence_source=FLAVORDB_SOURCE_NAME,
        )

    def _build_technique_guidance(self, classification: str) -> str:
        if classification == "Flavor Bridge":
            return "Use gentle heat or emulsification so shared FlavorDB molecules stay integrated."
        if classification == "Works with Technique":
            return "Use technique, acid, char, or texture to make the moderate FlavorDB overlap read clearly."
        return "Treat the pair as contrast; FlavorDB molecule overlap is low, so do not claim a natural bridge."
