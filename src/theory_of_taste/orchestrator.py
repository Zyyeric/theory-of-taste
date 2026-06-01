from __future__ import annotations

from dataclasses import replace
import json
import logging
from time import perf_counter
from typing import Any

from .benchmarking import BenchmarkLogger
from .chef_agent import ChefAgent
from .flavor_rag_agent import FlavorRAGAgent
from .formatting import format_final_output
from .ingredient_agent import IngredientAgent
from .llm_client import LLMSettings, resolve_llm_client
from .models import (
    Availability,
    ChefConstraints,
    ChefIngredientSelection,
    FlavorContext,
    IngredientAgentOutput,
    OrchestratorPlan,
    PantryIngredient,
    UserInput,
    ValidationReport,
    ValidationViolation,
    canonicalize_text,
    pair_key,
)
from .validator import DeterministicValidator

ORCHESTRATOR_PLAN_OPERATION = "orchestrator_plan"
MAX_FLAVOR_CONTEXT_PAIRS = 300
MAX_SELECTED_FLAVOR_INGREDIENTS = 24

logger = logging.getLogger(__name__)


class OrchestratorAgent:
    def __init__(
        self,
        ingredient_agent: IngredientAgent,
        chef_agent: ChefAgent,
        flavor_rag_agent: FlavorRAGAgent,
        deterministic_validator: DeterministicValidator,
        benchmark_logger: BenchmarkLogger | None = None,
        max_attempts: int = 3,
        freshness_window_minutes: int = 60,
    ) -> None:
        self.ingredient_agent = ingredient_agent
        self.chef_agent = chef_agent
        self.flavor_rag_agent = flavor_rag_agent
        self.deterministic_validator = deterministic_validator
        self.benchmark_logger = benchmark_logger or BenchmarkLogger()
        self.max_attempts = max_attempts
        self.freshness_window_minutes = freshness_window_minutes
        self.last_state: dict[str, Any] | None = None
        self.llm_settings = LLMSettings.load()
        logger.info(
            "Initializing orchestrator: provider=%s orchestrator_model=%s env_file=%s openai_key_present=%s",
            self.llm_settings.provider,
            self.llm_settings.orchestrator_model,
            self.llm_settings.env_path,
            bool(self.llm_settings.openai_api_key),
        )
        self.llm_client = resolve_llm_client()

    def initialize_state(self, user_input: UserInput) -> dict[str, Any]:
        return {
            "user_input": user_input.to_dict(),
            "store_context": {
                "store_name": None,
                "store_id": None,
                "zipcode": user_input.zipcode,
                "last_scraped_at": None,
                "inventory_fresh": False,
            },
            "whole_foods_context": {"available_ingredients": []},
            "chef_constraints": {
                "servings": user_input.servings,
                "number_of_dishes": user_input.number_of_dishes,
                "required_cuisines": list(user_input.cuisine_types),
                "pantry_items": [],
                "whole_foods_available_ingredients": [],
                "budget": user_input.budget,
                "max_cook_time_minutes": user_input.max_cook_time_minutes,
                "orchestrator_plan": None,
                "require_flavor_evidence": True,
                "violation_feedback": [],
            },
            "orchestrator_plan": None,
            "candidate_recipe": None,
            "flavor_context": None,
            "revised_recipe": None,
            "validation_report": None,
            "attempt_count": 0,
            "max_attempts": self.max_attempts,
        }

    def build_chef_constraints(
        self,
        user_input: UserInput,
        whole_foods_context: IngredientAgentOutput,
        violation_feedback=None,
    ) -> ChefConstraints:
        return ChefConstraints(
            servings=user_input.servings,
            number_of_dishes=user_input.number_of_dishes,
            required_cuisines=list(user_input.cuisine_types),
            pantry_items=[
                PantryIngredient(canonical_name=item)
                for item in user_input.canonical_pantry_items()
            ],
            whole_foods_available_ingredients=whole_foods_context.available_ingredients,
            budget=user_input.budget,
            max_cook_time_minutes=user_input.max_cook_time_minutes,
            orchestrator_plan=None,
            require_flavor_evidence=True,
            violation_feedback=list(violation_feedback or []),
        )

    def extract_key_pairings(self, candidate_recipe) -> list[tuple[str, str]]:
        pairings: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for dish in candidate_recipe.dishes:
            for pair in dish.key_flavor_pairings:
                normalized = pair_key(*pair)
                if normalized in seen:
                    continue
                seen.add(normalized)
                pairings.append(pair)
        return pairings

    def merge_flavor_contexts(
        self,
        base_context: FlavorContext,
        extra_context: FlavorContext,
    ) -> FlavorContext:
        records_by_pair = {}
        ordered_pairs: list[tuple[str, str]] = []

        def add_record(record) -> None:
            key = pair_key(*record.pair)
            existing = records_by_pair.get(key)
            if existing is None:
                ordered_pairs.append(key)
                records_by_pair[key] = record
                return
            if (
                existing.status == "missing_flavor_data"
                and record.status != "missing_flavor_data"
            ):
                records_by_pair[key] = record

        for record in base_context.flavor_context:
            add_record(record)
        for record in extra_context.flavor_context:
            add_record(record)
        return FlavorContext(
            flavor_context=[records_by_pair[key] for key in ordered_pairs]
        )

    async def generate_recipe(self, user_input: UserInput | dict[str, Any]) -> dict[str, Any]:
        model = (
            user_input
            if isinstance(user_input, UserInput)
            else UserInput.from_dict(user_input)
        )
        logger.info(
            "Recipe workflow started: zipcode=%s servings=%s dishes=%s cuisines=%s budget=%s max_time_minutes=%s pantry_items=%s",
            model.zipcode,
            model.servings,
            model.number_of_dishes,
            ", ".join(model.cuisine_types),
            model.budget,
            model.max_cook_time_minutes,
            len(model.pantry_items),
        )
        logger.debug("Canonical pantry items: %s", model.canonical_pantry_items())
        state = self.initialize_state(model)
        ingredient_start = perf_counter()
        logger.info("Ingredient stage started")
        whole_foods_context = await self.ingredient_agent.get_available_ingredients(
            zipcode=model.zipcode,
            freshness_window_minutes=self.freshness_window_minutes,
        )
        ingredient_elapsed = perf_counter() - ingredient_start
        self.benchmark_logger.record_latency(
            "ingredient_agent",
            ingredient_elapsed,
        )
        logger.info(
            "Ingredient stage finished in %.2fs: store=%s store_id=%s ingredients=%s inventory_fresh=%s",
            ingredient_elapsed,
            whole_foods_context.store_context.store_name,
            whole_foods_context.store_context.store_id,
            len(whole_foods_context.available_ingredients),
            whole_foods_context.store_context.inventory_fresh,
        )
        state["store_context"] = whole_foods_context.store_context.to_dict()
        state["whole_foods_context"] = whole_foods_context.to_dict()
        constraints = self.build_chef_constraints(model, whole_foods_context)
        state["chef_constraints"] = constraints.to_dict()
        last_revised_recipe = None
        last_validation_report: ValidationReport | None = None

        for attempt in range(self.max_attempts):
            state["attempt_count"] = attempt + 1
            plan_start = perf_counter()
            logger.info(
                "Attempt %s/%s planning started",
                attempt + 1,
                self.max_attempts,
            )
            orchestrator_plan = self.plan_attempt(
                user_input=model,
                whole_foods_context=whole_foods_context,
                constraints=constraints,
                attempt_number=attempt + 1,
            )
            plan_elapsed = perf_counter() - plan_start
            self.benchmark_logger.record_latency(
                "orchestrator_agent_plan",
                plan_elapsed,
            )
            logger.info(
                "Attempt %s/%s planning finished in %.2fs: pantry_priority=%s whole_foods_priority=%s flavor_pairs=%s avoid=%s repair_focus=%s",
                attempt + 1,
                self.max_attempts,
                plan_elapsed,
                len(orchestrator_plan.pantry_priority),
                len(orchestrator_plan.whole_foods_priority),
                len(orchestrator_plan.flavor_pair_targets),
                len(orchestrator_plan.avoid),
                len(orchestrator_plan.repair_focus),
            )
            logger.debug("Attempt %s plan goal: %s", attempt + 1, orchestrator_plan.attempt_goal)
            constraints = replace(
                constraints,
                orchestrator_plan=orchestrator_plan,
            )
            state["orchestrator_plan"] = orchestrator_plan.to_dict()
            state["chef_constraints"] = constraints.to_dict()

            selection_start = perf_counter()
            logger.info(
                "Attempt %s/%s chef ingredient selection started: max_selected=%s",
                attempt + 1,
                self.max_attempts,
                MAX_SELECTED_FLAVOR_INGREDIENTS,
            )
            ingredient_selection = self.chef_agent.select_potential_ingredients(
                constraints=constraints,
                max_selected_ingredients=MAX_SELECTED_FLAVOR_INGREDIENTS,
            )
            selection_elapsed = perf_counter() - selection_start
            self.benchmark_logger.record_latency(
                "chef_agent_select_ingredients",
                selection_elapsed,
            )
            state["chef_ingredient_selection"] = ingredient_selection.to_dict()
            logger.info(
                "Attempt %s/%s chef ingredient selection finished in %.2fs: selected=%s pantry=%s whole_foods=%s flavor_pair_targets=%s",
                attempt + 1,
                self.max_attempts,
                selection_elapsed,
                len(ingredient_selection.selected_ingredients),
                len(ingredient_selection.pantry_ingredients),
                len(ingredient_selection.whole_foods_ingredients),
                len(ingredient_selection.flavor_pair_targets),
            )

            full_ingredient_pool = self.select_candidate_ingredients_for_rag(
                constraints=constraints,
                max_ingredients=None,
            )
            candidate_ingredient_pool = self.build_flavor_pool_from_selection(
                ingredient_selection=ingredient_selection,
                fallback_ingredients=full_ingredient_pool,
            )
            state["candidate_ingredient_pool"] = list(candidate_ingredient_pool)
            logger.info(
                "Attempt %s/%s FlavorDB stage started: candidate_ingredients=%s max_pairs=%s",
                attempt + 1,
                self.max_attempts,
                len(candidate_ingredient_pool),
                MAX_FLAVOR_CONTEXT_PAIRS,
            )
            logger.debug(
                "Attempt %s selected FlavorRAG ingredient pool: %s",
                attempt + 1,
                candidate_ingredient_pool,
            )

            flavor_start = perf_counter()
            flavor_context = self.flavor_rag_agent.retrieve_ingredient_pair_context(
                candidate_ingredients=candidate_ingredient_pool,
                max_pairs=MAX_FLAVOR_CONTEXT_PAIRS,
            )
            flavor_elapsed = perf_counter() - flavor_start
            self.benchmark_logger.record_latency(
                "flavor_rag_agent",
                flavor_elapsed,
            )
            missing_flavor_records = sum(
                1
                for record in flavor_context.flavor_context
                if record.status == "missing_flavor_data"
            )
            logger.info(
                "Attempt %s/%s FlavorDB stage finished in %.2fs: pairs=%s supported_pairs=%s missing_pairs=%s",
                attempt + 1,
                self.max_attempts,
                flavor_elapsed,
                len(flavor_context.flavor_context),
                len(flavor_context.flavor_context) - missing_flavor_records,
                missing_flavor_records,
            )
            state["flavor_context"] = flavor_context.to_dict()

            candidate_start = perf_counter()
            logger.info(
                "Attempt %s/%s chef candidate generation started",
                attempt + 1,
                self.max_attempts,
            )
            candidate_recipe = self.chef_agent.generate_candidate_recipe(
                constraints,
                flavor_context=flavor_context,
            )
            candidate_elapsed = perf_counter() - candidate_start
            self.benchmark_logger.record_latency(
                "chef_agent_generate_candidate",
                candidate_elapsed,
            )
            logger.info(
                "Attempt %s/%s chef candidate generation finished in %.2fs: dishes=%s",
                attempt + 1,
                self.max_attempts,
                candidate_elapsed,
                len(candidate_recipe.dishes),
            )
            state["candidate_recipe"] = candidate_recipe.to_dict()

            candidate_pairings = self.extract_key_pairings(candidate_recipe)
            if candidate_pairings:
                candidate_pair_start = perf_counter()
                logger.info(
                    "Attempt %s/%s candidate-pair FlavorDB enrichment started: pairs=%s",
                    attempt + 1,
                    self.max_attempts,
                    len(candidate_pairings),
                )
                candidate_pair_context = self.flavor_rag_agent.retrieve_flavor_context(
                    candidate_pairings
                )
                candidate_pair_elapsed = perf_counter() - candidate_pair_start
                self.benchmark_logger.record_latency(
                    "flavor_rag_agent_candidate_pairs",
                    candidate_pair_elapsed,
                )
                flavor_context = self.merge_flavor_contexts(
                    flavor_context,
                    candidate_pair_context,
                )
                missing_flavor_records = sum(
                    1
                    for record in flavor_context.flavor_context
                    if record.status == "missing_flavor_data"
                )
                logger.info(
                    "Attempt %s/%s candidate-pair FlavorDB enrichment finished in %.2fs: merged_pairs=%s supported_pairs=%s missing_pairs=%s",
                    attempt + 1,
                    self.max_attempts,
                    candidate_pair_elapsed,
                    len(flavor_context.flavor_context),
                    len(flavor_context.flavor_context) - missing_flavor_records,
                    missing_flavor_records,
                )
                state["flavor_context"] = flavor_context.to_dict()

            revise_start = perf_counter()
            logger.info(
                "Attempt %s/%s chef flavor revision started",
                attempt + 1,
                self.max_attempts,
            )
            revised_recipe = self.chef_agent.revise_with_flavor_context(
                candidate_recipe=candidate_recipe,
                flavor_context=flavor_context,
                constraints=constraints,
            )
            revise_elapsed = perf_counter() - revise_start
            self.benchmark_logger.record_latency(
                "chef_agent_revise",
                revise_elapsed,
            )
            logger.info(
                "Attempt %s/%s chef flavor revision finished in %.2fs: dishes=%s",
                attempt + 1,
                self.max_attempts,
                revise_elapsed,
                len(revised_recipe.dishes),
            )
            state["revised_recipe"] = revised_recipe.to_dict()

            validate_start = perf_counter()
            logger.info(
                "Attempt %s/%s validation started",
                attempt + 1,
                self.max_attempts,
            )
            validation_report = self.deterministic_validator.validate(
                recipe=revised_recipe,
                constraints=constraints,
                ingredient_context=whole_foods_context,
                flavor_context=flavor_context,
            )
            validate_elapsed = perf_counter() - validate_start
            self.benchmark_logger.record_latency(
                "deterministic_validator",
                validate_elapsed,
            )
            self.benchmark_logger.record_validation(validation_report)
            self.benchmark_logger.record_flavor_coverage(revised_recipe, flavor_context)
            state["validation_report"] = validation_report.to_dict()

            last_revised_recipe = revised_recipe
            last_validation_report = validation_report

            if validation_report.passed:
                logger.info(
                    "Attempt %s/%s validation passed in %.2fs",
                    attempt + 1,
                    self.max_attempts,
                    validate_elapsed,
                )
                self.benchmark_logger.set_regeneration_count(attempt)
                self.last_state = state
                self.benchmark_logger.snapshot()
                logger.info("Recipe workflow succeeded after %s attempt(s)", attempt + 1)
                return format_final_output(
                    revised_recipe,
                    include_details=self.should_include_recipe_details(model),
                )

            violation_summary = [
                f"{violation.type}:{violation.severity}"
                for violation in validation_report.violations
            ]
            logger.warning(
                "Attempt %s/%s validation failed in %.2fs: violations=%s summary=%s",
                attempt + 1,
                self.max_attempts,
                validate_elapsed,
                len(validation_report.violations),
                violation_summary,
            )
            constraints = replace(
                constraints,
                orchestrator_plan=orchestrator_plan,
                violation_feedback=self.merge_violation_feedback(
                    constraints.violation_feedback,
                    validation_report.violations,
                ),
            )
            state["chef_constraints"] = constraints.to_dict()
            logger.info(
                "Attempt %s/%s violation feedback merged; retrying if attempts remain",
                attempt + 1,
                self.max_attempts,
            )

        self.benchmark_logger.set_regeneration_count(max(self.max_attempts - 1, 0))
        self.last_state = state
        self.benchmark_logger.snapshot()
        logger.error(
            "Recipe workflow failed validation after %s attempt(s); returning best attempt",
            self.max_attempts,
        )
        return {
            "status": "failed_validation",
            "best_attempt": (
                format_final_output(
                    last_revised_recipe,
                    include_details=self.should_include_recipe_details(model),
                )
                if last_revised_recipe is not None
                else None
            ),
            "validation_report": (
                last_validation_report.to_dict()
                if last_validation_report is not None
                else None
            ),
        }

    def plan_attempt(
        self,
        *,
        user_input: UserInput,
        whole_foods_context: IngredientAgentOutput,
        constraints: ChefConstraints,
        attempt_number: int,
    ) -> OrchestratorPlan:
        payload = self.llm_client.generate_structured(
            operation_name=ORCHESTRATOR_PLAN_OPERATION,
            model=self.llm_settings.orchestrator_model,
            system_prompt=self._plan_system_prompt(),
            user_prompt=self._plan_user_prompt(
                user_input=user_input,
                whole_foods_context=whole_foods_context,
                constraints=constraints,
                attempt_number=attempt_number,
            ),
            json_schema=self._plan_schema(),
        )
        return OrchestratorPlan.from_dict(payload)

    def _plan_system_prompt(self) -> str:
        return (
            "You are OrchestratorAgent for a recipe-generation system. "
            "Return only JSON matching the provided schema. "
            "Do not write full recipes. "
            "Start from the user's available ingredients, which are represented as pantry items, and make them the primary planning anchor. "
            "Build a concise chef brief that combines those user-available pantry items with usable Whole Foods ingredients when any are available. "
            "Do not plan an all-pantry recipe unless no usable Whole Foods ingredient is available or every usable item would violate budget/time constraints. "
            "Whole Foods ingredients with unknown availability are not safe as required ingredients. "
            "Respect the user's budget and time constraints when provided. "
            "If usable Whole Foods inventory is empty, prioritize pantry-first dishes and note optional store ingredients only as optional ideas."
        )

    def _plan_user_prompt(
        self,
        *,
        user_input: UserInput,
        whole_foods_context: IngredientAgentOutput,
        constraints: ChefConstraints,
        attempt_number: int,
    ) -> str:
        prompt_payload = {
            "attempt_number": attempt_number,
            "user_input": user_input.to_dict(),
            "store_context": whole_foods_context.store_context.to_dict(),
            "current_constraints": {
                "budget_usd": constraints.budget,
                "max_cook_time_minutes": constraints.max_cook_time_minutes,
            },
            "user_available_ingredients": [
                item.canonical_name for item in constraints.pantry_items
            ],
            "whole_foods_summary": self._summarize_inventory_for_planning(
                whole_foods_context
            ),
            "violation_feedback": [
                violation.to_dict() for violation in constraints.violation_feedback
            ],
            "planning_rules": [
                "Use the user's available ingredients as the first source of required ingredients.",
                "If usable Whole Foods ingredients exist, select at least one in-stock or limited-stock Whole Foods ingredient as a required purchase and combine it with the user's available ingredients.",
                "Prefer Whole Foods additions that complement the requested cuisine, improve freshness, or complete the dish.",
                "Generate a concise plan for the chef, not recipe steps.",
                "Prefer pantry ingredients when Whole Foods stock is not confidently usable.",
                "When budget is present, prioritize affordable Whole Foods items and pantry items.",
                "When time is present, plan dishes that can fit the time limit.",
                "Focus on ingredient combinations that can plausibly support flavor evidence.",
                "Use repair_focus to address validation failures from prior attempts.",
            ],
        }
        return json.dumps(prompt_payload, indent=2)

    def _summarize_inventory_for_planning(
        self,
        whole_foods_context: IngredientAgentOutput,
    ) -> dict[str, Any]:
        usable_by_category: dict[str, list[str]] = {}
        optional_by_category: dict[str, list[str]] = {}
        for ingredient in whole_foods_context.available_ingredients:
            bucket = (
                usable_by_category
                if ingredient.availability in {Availability.IN_STOCK, Availability.LIMITED_STOCK}
                else optional_by_category
            )
            names = bucket.setdefault(ingredient.category, [])
            if ingredient.canonical_name in names:
                continue
            if len(names) >= 12:
                continue
            names.append(ingredient.canonical_name)
        return {
            "usable_counts_by_category": {
                category: len(names) for category, names in usable_by_category.items()
            },
            "usable_examples_by_category": usable_by_category,
            "optional_counts_by_category": {
                category: len(names) for category, names in optional_by_category.items()
            },
            "optional_examples_by_category": optional_by_category,
        }

    def select_candidate_ingredients_for_rag(
        self,
        *,
        constraints: ChefConstraints,
        max_ingredients: int | None = None,
    ) -> list[str]:
        names: list[str] = []
        seen_names: set[str] = set()

        def add_name(name: str | None) -> None:
            if name is None:
                return
            cleaned = canonicalize_text(name)
            if not cleaned:
                return
            if cleaned in seen_names:
                return
            seen_names.add(cleaned)
            names.append(cleaned)

        for pantry_item in constraints.pantry_items:
            add_name(pantry_item.canonical_name)

        plan = constraints.orchestrator_plan
        if plan is not None:
            for item in plan.pantry_priority:
                add_name(item)
            for item in plan.whole_foods_priority:
                add_name(item)
            for ingredient_a, ingredient_b in plan.flavor_pair_targets:
                add_name(ingredient_a)
                add_name(ingredient_b)

        whole_foods_records = list(constraints.whole_foods_available_ingredients)
        whole_foods_records.sort(
            key=lambda ingredient: (
                ingredient.availability not in {Availability.IN_STOCK, Availability.LIMITED_STOCK},
                constraints.budget is not None
                and ingredient.price is not None
                and ingredient.price > constraints.budget,
                ingredient.availability != Availability.IN_STOCK,
                -(ingredient.confidence or 0.0),
                ingredient.price if ingredient.price is not None else 9999.0,
                ingredient.canonical_name,
            )
        )
        for ingredient in whole_foods_records:
            add_name(ingredient.canonical_name)
        if max_ingredients is None:
            return names
        return names[:max_ingredients]

    def build_flavor_pool_from_selection(
        self,
        *,
        ingredient_selection: ChefIngredientSelection,
        fallback_ingredients: list[str],
        max_ingredients: int = MAX_SELECTED_FLAVOR_INGREDIENTS,
    ) -> list[str]:
        names: list[str] = []
        seen_names: set[str] = set()

        def add_name(name: str | None) -> None:
            if len(names) >= max_ingredients:
                return
            if name is None:
                return
            cleaned = canonicalize_text(name)
            if not cleaned or cleaned in seen_names:
                return
            seen_names.add(cleaned)
            names.append(cleaned)

        for name in ingredient_selection.selected_ingredients:
            add_name(name)
        for ingredient_a, ingredient_b in ingredient_selection.flavor_pair_targets:
            add_name(ingredient_a)
            add_name(ingredient_b)
        for name in ingredient_selection.pantry_ingredients:
            add_name(name)
        for name in ingredient_selection.whole_foods_ingredients:
            add_name(name)
        for name in fallback_ingredients:
            if len(names) >= max(2, min(max_ingredients, 8)):
                break
            add_name(name)

        if len(names) < 2:
            for name in fallback_ingredients:
                add_name(name)
                if len(names) >= 2:
                    break
        return names

    def merge_violation_feedback(
        self,
        previous: list[ValidationViolation],
        current: list[ValidationViolation],
    ) -> list[ValidationViolation]:
        merged: list[ValidationViolation] = []
        seen: set[tuple[str, str, str]] = set()
        for violation in [*previous, *current]:
            key = (
                violation.type,
                violation.message,
                violation.fix_instruction,
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(violation)
        return merged

    def should_include_recipe_details(self, user_input: UserInput) -> bool:
        return True

    def _plan_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "attempt_goal": {"type": "string"},
                "pantry_priority": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "whole_foods_priority": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "flavor_pair_targets": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "string"},
                    },
                },
                "avoid": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "repair_focus": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "attempt_goal",
                "pantry_priority",
                "whole_foods_priority",
                "flavor_pair_targets",
                "avoid",
                "repair_focus",
            ],
        }
