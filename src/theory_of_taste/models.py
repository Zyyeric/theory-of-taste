from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import math
import re
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def canonicalize_text(value: str) -> str:
    lowered = value.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", normalized).strip()


def canonicalize_zipcode(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) < 5:
        raise ValueError("zipcode must contain at least 5 digits")
    return digits[:5]


def pair_key(ingredient_a: str, ingredient_b: str) -> tuple[str, str]:
    return tuple(sorted([canonicalize_text(ingredient_a), canonicalize_text(ingredient_b)]))


def parse_datetime(value: str | datetime | None) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def first_present(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    raise KeyError(keys[0])


def first_optional(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def parse_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer")
    if isinstance(value, int):
        parsed = value
    else:
        match = re.search(r"\d+", str(value))
        if match is None:
            raise ValueError(f"{field_name} must be a positive integer")
        parsed = int(match.group(0))
    if parsed <= 0:
        raise ValueError(f"{field_name} must be positive")
    return parsed


def parse_optional_minutes(value: Any, field_name: str) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive minute count")
    if isinstance(value, (int, float)):
        parsed = int(round(float(value)))
    else:
        raw_value = str(value).strip().lower()
        match = re.search(r"\d+(?:\.\d+)?", raw_value)
        if match is None:
            raise ValueError(f"{field_name} must be a positive minute count")
        parsed_float = float(match.group(0))
        parsed = int(round(parsed_float * 60)) if re.search(r"\b(h|hr|hrs|hour|hours)\b", raw_value) else int(round(parsed_float))
    if parsed <= 0:
        raise ValueError(f"{field_name} must be positive")
    return parsed


def parse_optional_budget(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, bool):
        raise ValueError("budget must be a positive number")
    if isinstance(value, (int, float)):
        parsed = float(value)
    else:
        match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
        if match is None:
            raise ValueError("budget must be a positive number")
        parsed = float(match.group(0))
    if parsed <= 0:
        raise ValueError("budget must be positive")
    return round(parsed, 2)


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = re.split(r"[,;]", value)
    else:
        raw_items = list(value)
    return [str(item).strip() for item in raw_items if str(item).strip()]


def dedupe_preserving_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        canonical = canonicalize_text(value)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        deduped.append(value.strip())
    return deduped


def geographic_distance_miles(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    radius_miles = 3958.8
    lat_a = math.radians(latitude_a)
    lon_a = math.radians(longitude_a)
    lat_b = math.radians(latitude_b)
    lon_b = math.radians(longitude_b)
    lat_delta = lat_b - lat_a
    lon_delta = lon_b - lon_a
    haversine = (
        math.sin(lat_delta / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(lon_delta / 2) ** 2
    )
    arc = 2 * math.atan2(math.sqrt(haversine), math.sqrt(1 - haversine))
    return radius_miles * arc


def jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


class Availability(str, Enum):
    IN_STOCK = "in_stock"
    LIMITED_STOCK = "limited_stock"
    OUT_OF_STOCK = "out_of_stock"
    UNKNOWN = "unknown_availability"


class IngredientSource(str, Enum):
    PANTRY = "pantry"
    WHOLE_FOODS = "whole_foods"
    OPTIONAL = "optional"
    SUBSTITUTE = "substitute"


@dataclass(slots=True)
class UserInput:
    servings: int
    number_of_dishes: int
    cuisine_types: list[str]
    zipcode: str
    pantry_items: list[str] = field(default_factory=list)
    budget: float | None = None
    max_cook_time_minutes: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "UserInput":
        servings = parse_positive_int(first_present(payload, "servings", "serving", "serve_count", "serves"), "servings")
        number_of_dishes = parse_positive_int(
            first_present(payload, "number_of_dishes", "num_dishes", "dish_count", "dishes", "# dishes", "number of dishes"),
            "number_of_dishes",
        )
        cuisine_types = normalize_string_list(first_present(payload, "cuisine_types", "cuisine types", "cuisine_type", "cuisine type", "cuisines", "cuisine"))
        zipcode = canonicalize_zipcode(str(first_present(payload, "zipcode", "zip_code", "zip code", "zip", "address")))
        pantry_items = dedupe_preserving_order(
            normalize_string_list(payload.get("pantry_items"))
            + normalize_string_list(payload.get("available_items"))
            + normalize_string_list(payload.get("available items"))
            + normalize_string_list(payload.get("available_ingredients"))
        )
        budget = parse_optional_budget(first_optional(payload, "budget", "budget_usd", "budget dollars", "max_budget", "max budget"))
        max_cook_time_minutes = parse_optional_minutes(
            first_optional(payload, "max_cook_time_minutes", "time_limit_minutes", "cook_time_minutes", "time_minutes", "available_time_minutes", "max_time", "time limit", "time"),
            "max_cook_time_minutes",
        )
        if not cuisine_types:
            raise ValueError("cuisine_types must contain at least one cuisine")
        return cls(
            servings=servings,
            number_of_dishes=number_of_dishes,
            cuisine_types=cuisine_types,
            zipcode=zipcode,
            pantry_items=pantry_items,
            budget=budget,
            max_cook_time_minutes=max_cook_time_minutes,
        )

    def canonical_pantry_items(self) -> list[str]:
        return [canonicalize_text(item) for item in self.pantry_items]

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class StoreCatalogEntry:
    store_name: str
    store_id: str
    zipcode: str
    latitude: float
    longitude: float
    search_url: str | None = None

    def to_store_context(self) -> "StoreContext":
        return StoreContext(
            store_name=self.store_name,
            store_id=self.store_id,
            zipcode=self.zipcode,
            search_url=self.search_url,
        )


@dataclass(slots=True)
class StoreContext:
    store_name: str | None
    store_id: str | None
    zipcode: str
    last_scraped_at: datetime | None = None
    inventory_fresh: bool = False
    search_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StoreContext":
        return cls(
            store_name=payload.get("store_name"),
            store_id=payload.get("store_id"),
            zipcode=payload["zipcode"],
            last_scraped_at=parse_datetime(payload.get("last_scraped_at")),
            inventory_fresh=bool(payload.get("inventory_fresh", False)),
            search_url=payload.get("search_url"),
        )


@dataclass(slots=True)
class CachedStoreResolution:
    zipcode: str
    store_name: str | None
    store_id: str | None
    search_url: str | None
    resolved_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_store_context(self) -> StoreContext:
        return StoreContext(
            store_name=self.store_name,
            store_id=self.store_id,
            zipcode=self.zipcode,
            search_url=self.search_url,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CachedStoreResolution":
        return cls(
            zipcode=payload["zipcode"],
            store_name=payload.get("store_name"),
            store_id=payload.get("store_id"),
            search_url=payload.get("search_url"),
            resolved_at=parse_datetime(payload["resolved_at"]) or utc_now(),
        )


@dataclass(slots=True)
class IngredientRecord:
    canonical_name: str
    display_name: str
    category: str
    brand: str | None
    price: float | None
    currency: str
    unit: str | None
    availability: Availability
    confidence: float
    source: str
    last_verified_at: datetime
    store_id: str | None = None
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IngredientRecord":
        return cls(
            canonical_name=canonicalize_text(payload["canonical_name"]),
            display_name=payload["display_name"],
            category=payload["category"],
            brand=payload.get("brand"),
            price=payload.get("price"),
            currency=payload.get("currency", "USD"),
            unit=payload.get("unit"),
            availability=Availability(payload["availability"]),
            confidence=float(payload.get("confidence", 0.0)),
            source=payload.get("source", "whole_foods"),
            last_verified_at=parse_datetime(payload["last_verified_at"]) or utc_now(),
            store_id=payload.get("store_id"),
            source_url=payload.get("source_url"),
        )


@dataclass(slots=True)
class RawScrapeResult:
    products: list[dict[str, Any]]
    scraped_at: datetime
    source_url: str | None = None


@dataclass(slots=True)
class CachedInventory:
    store_id: str
    store_name: str | None
    zipcode: str
    scraped_at: datetime
    ingredients: list[IngredientRecord]
    search_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CachedInventory":
        return cls(
            store_id=payload["store_id"],
            store_name=payload.get("store_name"),
            zipcode=payload["zipcode"],
            scraped_at=parse_datetime(payload["scraped_at"]) or utc_now(),
            ingredients=[IngredientRecord.from_dict(item) for item in payload.get("ingredients", [])],
            search_url=payload.get("search_url"),
        )


@dataclass(slots=True)
class IngredientAgentOutput:
    store_context: StoreContext
    available_ingredients: list[IngredientRecord]

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class PantryIngredient:
    canonical_name: str
    source: str = IngredientSource.PANTRY.value
    availability: str = "available"


@dataclass(slots=True)
class ChefConstraints:
    servings: int
    number_of_dishes: int
    required_cuisines: list[str]
    pantry_items: list[PantryIngredient]
    whole_foods_available_ingredients: list[IngredientRecord]
    budget: float | None = None
    max_cook_time_minutes: int | None = None
    orchestrator_plan: "OrchestratorPlan | None" = None
    require_flavor_evidence: bool = True
    violation_feedback: list["ValidationViolation"] = field(default_factory=list)

    def pantry_lookup(self) -> set[str]:
        return {item.canonical_name for item in self.pantry_items}

    def whole_foods_lookup(self) -> dict[str, IngredientRecord]:
        return {ingredient.canonical_name: ingredient for ingredient in self.whole_foods_available_ingredients}

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class RecipeIngredient:
    name: str
    quantity: str
    source: str

    @property
    def canonical_name(self) -> str:
        return canonicalize_text(self.name)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class CandidateDish:
    dish_name: str
    servings: int
    ingredients: list[RecipeIngredient]
    recipe_steps: list[str]
    key_flavor_pairings: list[tuple[str, str]]
    total_time_minutes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidateDish":
        return cls(
            dish_name=str(payload["dish_name"]),
            servings=int(payload["servings"]),
            ingredients=[RecipeIngredient(name=str(item["name"]), quantity=str(item["quantity"]), source=str(item["source"])) for item in payload.get("ingredients", [])],
            recipe_steps=[str(step) for step in payload.get("recipe_steps", [])],
            key_flavor_pairings=[(str(pair[0]), str(pair[1])) for pair in payload.get("key_flavor_pairings", []) if isinstance(pair, (list, tuple)) and len(pair) == 2],
            total_time_minutes=parse_optional_minutes(payload.get("total_time_minutes"), "total_time_minutes"),
        )


@dataclass(slots=True)
class CandidateRecipe:
    dishes: list[CandidateDish]

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidateRecipe":
        return cls(dishes=[CandidateDish.from_dict(item) for item in payload.get("dishes", [])])


@dataclass(slots=True)
class ChefIngredientSelection:
    selected_ingredients: list[str]
    pantry_ingredients: list[str]
    whole_foods_ingredients: list[str]
    flavor_pair_targets: list[tuple[str, str]]
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChefIngredientSelection":
        return cls(
            selected_ingredients=dedupe_preserving_order(
                normalize_string_list(payload.get("selected_ingredients"))
            ),
            pantry_ingredients=dedupe_preserving_order(
                normalize_string_list(payload.get("pantry_ingredients"))
            ),
            whole_foods_ingredients=dedupe_preserving_order(
                normalize_string_list(payload.get("whole_foods_ingredients"))
            ),
            flavor_pair_targets=[
                (str(pair[0]), str(pair[1]))
                for pair in payload.get("flavor_pair_targets", [])
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ],
            rationale=[str(item) for item in payload.get("rationale", [])],
        )


@dataclass(slots=True)
class FlavorRecord:
    pair: tuple[str, str]
    similarity_score: float | None
    classification: str | None
    shared_compound_count: int
    shared_compounds: list[str]
    sensory_overlap: list[str]
    technique_guidance: str | None
    evidence_source: str = "FlavorDB"
    status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class FlavorContext:
    flavor_context: list[FlavorRecord]

    def by_pair(self) -> dict[tuple[str, str], FlavorRecord]:
        return {pair_key(*record.pair): record for record in self.flavor_context}

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class FlavorEvidence:
    pair: tuple[str, str]
    score: float
    classification: str
    shared_compound_count: int
    named_compounds: list[str]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FlavorEvidence":
        return cls(
            pair=(str(payload["pair"][0]), str(payload["pair"][1])),
            score=float(payload["score"]),
            classification=str(payload["classification"]),
            shared_compound_count=int(payload["shared_compound_count"]),
            named_compounds=[str(item) for item in payload.get("named_compounds", [])],
            rationale=str(payload["rationale"]),
        )


@dataclass(slots=True)
class DishFlavor:
    summary: str
    evidence: list[FlavorEvidence]
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DishFlavor":
        return cls(
            summary=str(payload["summary"]),
            evidence=[FlavorEvidence.from_dict(item) for item in payload.get("evidence", [])],
            rationale=[str(item) for item in payload.get("rationale", [])],
        )


@dataclass(slots=True)
class RevisedDish:
    dish_name: str
    servings: int
    ingredients: list[RecipeIngredient]
    recipe_steps: list[str]
    flavor: DishFlavor
    total_time_minutes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RevisedDish":
        return cls(
            dish_name=str(payload["dish_name"]),
            servings=int(payload["servings"]),
            ingredients=[RecipeIngredient(name=str(item["name"]), quantity=str(item["quantity"]), source=str(item["source"])) for item in payload.get("ingredients", [])],
            recipe_steps=[str(step) for step in payload.get("recipe_steps", [])],
            flavor=DishFlavor.from_dict(payload["flavor"]),
            total_time_minutes=parse_optional_minutes(payload.get("total_time_minutes"), "total_time_minutes"),
        )


@dataclass(slots=True)
class RevisedRecipe:
    dishes: list[RevisedDish]

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RevisedRecipe":
        return cls(dishes=[RevisedDish.from_dict(item) for item in payload.get("dishes", [])])


@dataclass(slots=True)
class OrchestratorPlan:
    attempt_goal: str
    pantry_priority: list[str] = field(default_factory=list)
    whole_foods_priority: list[str] = field(default_factory=list)
    flavor_pair_targets: list[tuple[str, str]] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    repair_focus: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OrchestratorPlan":
        return cls(
            attempt_goal=str(payload["attempt_goal"]),
            pantry_priority=[str(item) for item in payload.get("pantry_priority", [])],
            whole_foods_priority=[str(item) for item in payload.get("whole_foods_priority", [])],
            flavor_pair_targets=[(str(pair[0]), str(pair[1])) for pair in payload.get("flavor_pair_targets", []) if isinstance(pair, (list, tuple)) and len(pair) == 2],
            avoid=[str(item) for item in payload.get("avoid", [])],
            repair_focus=[str(item) for item in payload.get("repair_focus", [])],
        )


@dataclass(slots=True)
class ValidationViolation:
    type: str
    severity: str
    message: str
    fix_instruction: str

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass(slots=True)
class ValidationReport:
    passed: bool
    violations: list[ValidationViolation]

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)
