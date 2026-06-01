from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from unittest.mock import patch

from theory_of_taste.flavor_rag_agent import FlavorRAGAgent
from theory_of_taste.models import CandidateRecipe, pair_key
from theory_of_taste.models import RawScrapeResult, StoreContext


FIXED_NOW = datetime(2026, 4, 25, 19, 5, tzinfo=timezone.utc)


def sample_products() -> list[dict]:
    return [
        {
            "display_name": "Organic White Miso Paste 14 oz",
            "brand": "Example Brand",
            "price": "$6.99",
            "unit": "14 oz",
            "availability": "In Stock",
            "category": "Sauces",
        },
        {
            "display_name": "Yellow Corn 4 ct",
            "brand": "Whole Foods Market",
            "price": "$3.49",
            "unit": "4 ct",
            "availability": "In Stock",
            "category": "Produce",
        },
        {
            "display_name": "Lime",
            "brand": "Whole Foods Market",
            "price": "$0.79",
            "unit": "each",
            "availability": "In Stock",
            "category": "Produce",
        },
        {
            "display_name": "Jalapeno Pepper",
            "brand": "Whole Foods Market",
            "price": "$0.39",
            "unit": "each",
            "availability": "Limited Stock",
            "category": "Produce",
        },
        {
            "display_name": "Scallions",
            "brand": "Whole Foods Market",
            "price": "$1.29",
            "unit": "1 bunch",
            "availability": "In Stock",
            "category": "Produce",
        },
        {
            "display_name": "Cilantro",
            "brand": "Whole Foods Market",
            "price": "$1.49",
            "unit": "1 bunch",
            "availability": "In Stock",
            "category": "Produce",
        },
        {
            "display_name": "Green Cabbage",
            "brand": "Whole Foods Market",
            "price": "$2.99",
            "unit": "1 head",
            "availability": "In Stock",
            "category": "Produce",
        },
    ]


@dataclass
class FakeClock:
    current: datetime = FIXED_NOW

    def now(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> None:
        self.current += timedelta(**kwargs)


async def fake_scrape_backend(store_context, scraped_at=FIXED_NOW) -> RawScrapeResult:
    return RawScrapeResult(
        products=sample_products(),
        scraped_at=scraped_at,
        source_url=store_context.search_url,
    )


def fake_store_lookup(zipcode: str) -> StoreContext | None:
    if zipcode == "60614":
        return StoreContext(
            store_name="Whole Foods Market Lincoln Park",
            store_id="wf_60614_001",
            zipcode="60614",
            search_url="https://www.wholefoodsmarket.com/stores/lincolnpark",
        )
    if zipcode == "60201":
        return StoreContext(
            store_name="Whole Foods Market Green Bay Road",
            store_id="wf_store_10570",
            zipcode="60201",
            search_url="https://www.wholefoodsmarket.com/stores/greenbayroad",
        )
    return None


def write_static_llm_fixture(temp_dir: str, payload: dict) -> str:
    fixture_path = Path(temp_dir) / "static_llm_fixture.json"
    fixture_path.write_text(json.dumps(payload, indent=2))
    return str(fixture_path)


@contextmanager
def static_llm_environment(fixture_path: str):
    with patch.dict(
        os.environ,
        {
            "THEORY_OF_TASTE_LLM_PROVIDER": "static",
            "THEORY_OF_TASTE_STATIC_LLM_FIXTURE": fixture_path,
        },
        clear=False,
    ):
        yield


def successful_agent_fixture() -> dict:
    candidate = {
        "dishes": [
            {
                "dish_name": "Miso-Butter Elote Rice Bowl",
                "servings": 4,
                "ingredients": [
                    {"name": "rice", "quantity": "2 cups cooked", "source": "pantry"},
                    {"name": "butter", "quantity": "3 tbsp", "source": "pantry"},
                    {"name": "soy sauce", "quantity": "1 tbsp", "source": "pantry"},
                    {"name": "eggs", "quantity": "2 eggs", "source": "pantry"},
                    {
                        "name": "white miso paste",
                        "quantity": "2 tbsp",
                        "source": "whole_foods",
                    },
                    {"name": "corn", "quantity": "2 cups", "source": "whole_foods"},
                    {"name": "lime", "quantity": "1 lime", "source": "whole_foods"},
                    {"name": "jalapeno", "quantity": "1 jalapeno", "source": "whole_foods"},
                    {"name": "scallions", "quantity": "3 scallions", "source": "whole_foods"},
                    {"name": "cilantro", "quantity": "1/2 cup", "source": "whole_foods"},
                ],
                "recipe_steps": [
                    "Cook or reheat the rice until fluffy.",
                    "Char the corn in a skillet until lightly blistered.",
                    "Whisk miso, softened butter, soy sauce, and a spoonful of warm water into a glossy sauce.",
                    "Fold the charred corn into the rice and season with soy sauce.",
                    "Finish with lime, jalapeno, scallions, cilantro, and a soft egg if using.",
                ],
                "key_flavor_pairings": [
                    ["miso", "butter"],
                    ["corn", "soy sauce"],
                    ["lime", "jalapeno"],
                ],
            },
            {
                "dish_name": "Soy-Lime Tamago Skillet Rice",
                "servings": 4,
                "ingredients": [
                    {"name": "rice", "quantity": "2 cups cooked", "source": "pantry"},
                    {"name": "eggs", "quantity": "4 eggs", "source": "pantry"},
                    {"name": "soy sauce", "quantity": "1 1/2 tbsp", "source": "pantry"},
                    {"name": "butter", "quantity": "2 tbsp", "source": "pantry"},
                    {"name": "lime", "quantity": "1 lime", "source": "whole_foods"},
                    {"name": "jalapeno", "quantity": "1 jalapeno", "source": "whole_foods"},
                    {"name": "cabbage", "quantity": "2 cups shredded", "source": "whole_foods"},
                    {"name": "scallions", "quantity": "2 scallions", "source": "whole_foods"},
                ],
                "recipe_steps": [
                    "Crisp the rice in a wide skillet until the edges turn golden.",
                    "Push the rice aside, melt butter, and softly scramble the eggs.",
                    "Fold in soy sauce and shredded cabbage until the pan smells savory and lightly sweet.",
                    "Top with jalapeno, scallions, and a final squeeze of lime just before serving.",
                ],
                "key_flavor_pairings": [
                    ["egg", "soy sauce"],
                    ["lime", "jalapeno"],
                    ["cabbage", "lime"],
                ],
            },
        ]
    }
    revised = build_revised_recipe_fixture(candidate)
    ingredient_selection = {
        "selected_ingredients": [
            "rice",
            "soy sauce",
            "eggs",
            "butter",
            "white miso paste",
            "corn",
            "lime",
            "jalapeno",
            "scallions",
            "cilantro",
            "cabbage",
        ],
        "pantry_ingredients": ["rice", "soy sauce", "eggs", "butter"],
        "whole_foods_ingredients": [
            "white miso paste",
            "corn",
            "lime",
            "jalapeno",
            "scallions",
            "cilantro",
            "cabbage",
        ],
        "flavor_pair_targets": [
            ["miso", "butter"],
            ["corn", "soy sauce"],
            ["lime", "jalapeno"],
            ["egg", "soy sauce"],
        ],
        "rationale": [
            "Use pantry staples as the base and Whole Foods produce plus miso for freshness."
        ],
    }
    return {
        "orchestrator_plan": {
            "attempt_goal": "Generate two pantry-forward Japanese-Mexican fusion dishes and use in-stock Whole Foods produce and miso where it strengthens the dishes.",
            "pantry_priority": ["rice", "soy sauce", "eggs", "butter"],
            "whole_foods_priority": [
                "white miso paste",
                "corn",
                "lime",
                "jalapeno",
                "scallions",
                "cilantro",
                "cabbage",
            ],
            "flavor_pair_targets": [
                ["miso", "butter"],
                ["corn", "soy sauce"],
                ["lime", "jalapeno"],
                ["egg", "soy sauce"],
            ],
            "avoid": [],
            "repair_focus": [],
        },
        "chef_ingredient_selection": ingredient_selection,
        "chef_candidate_recipe": candidate,
        "chef_revised_recipe": revised,
    }


def regeneration_agent_fixture() -> dict:
    broken_candidate = {"dishes": successful_agent_fixture()["chef_candidate_recipe"]["dishes"][:1]}
    broken_revised = {"dishes": successful_agent_fixture()["chef_revised_recipe"]["dishes"][:1]}
    success = successful_agent_fixture()
    return {
        "orchestrator_plan": [
            {
                "attempt_goal": "First attempt plan.",
                "pantry_priority": ["rice", "soy sauce", "eggs", "butter"],
                "whole_foods_priority": ["white miso paste", "corn", "lime"],
                "flavor_pair_targets": [["miso", "butter"], ["egg", "soy sauce"]],
                "avoid": [],
                "repair_focus": [],
            },
            {
                "attempt_goal": "Repair the dish count mismatch and keep the supported flavor targets.",
                "pantry_priority": ["rice", "soy sauce", "eggs", "butter"],
                "whole_foods_priority": ["white miso paste", "corn", "lime"],
                "flavor_pair_targets": [["miso", "butter"], ["egg", "soy sauce"]],
                "avoid": [],
                "repair_focus": ["Return exactly two dishes."],
            },
        ],
        "chef_ingredient_selection": [
            success["chef_ingredient_selection"],
            success["chef_ingredient_selection"],
        ],
        "chef_candidate_recipe": [broken_candidate, success["chef_candidate_recipe"]],
        "chef_revised_recipe": [broken_revised, success["chef_revised_recipe"]],
    }


def build_revised_recipe_fixture(candidate_payload: dict) -> dict:
    candidate = CandidateRecipe.from_dict(candidate_payload)
    rag = FlavorRAGAgent()
    seen_pairs: set[tuple[str, str]] = set()
    pairings: list[tuple[str, str]] = []
    for dish in candidate.dishes:
        for pair in dish.key_flavor_pairings:
            normalized = pair_key(*pair)
            if normalized in seen_pairs:
                continue
            seen_pairs.add(normalized)
            pairings.append(pair)
    flavor_context = rag.retrieve_flavor_context(pairings).by_pair()
    revised_dishes: list[dict] = []
    for dish in candidate.dishes:
        evidence = []
        rationale = []
        for pair in dish.key_flavor_pairings:
            record = flavor_context.get(pair_key(*pair))
            if record is None or record.status == "missing_flavor_data" or record.similarity_score is None:
                continue
            named_compounds = record.shared_compounds[:2]
            line = (
                f"{record.pair[0].title()} and {record.pair[1].title()} are used as "
                f"{record.classification} because their similarity score is "
                f"{record.similarity_score:.3f} and they share {record.shared_compound_count} "
                f"compounds, including {', '.join(named_compounds)}."
            )
            if record.technique_guidance:
                line = f"{line} {record.technique_guidance}"
            evidence.append(
                {
                    "pair": list(record.pair),
                    "score": record.similarity_score,
                    "classification": record.classification,
                    "shared_compound_count": record.shared_compound_count,
                    "named_compounds": named_compounds,
                    "rationale": line,
                }
            )
            rationale.append(line)
        if not rationale:
            rationale = [
                "This dish leans on culinary intuition because no supported FlavorDB evidence was available for its ingredient pairings."
            ]
        revised_dishes.append(
            {
                "dish_name": dish.dish_name,
                "servings": dish.servings,
                "ingredients": [item.to_dict() for item in dish.ingredients],
                "recipe_steps": list(dish.recipe_steps),
                "flavor": {
                    "summary": f"This dish merges Japanese and Mexican elements through {', '.join(item.name for item in dish.ingredients[:5])}.",
                    "evidence": evidence,
                    "rationale": rationale,
                },
            }
        )
    return {"dishes": revised_dishes}
