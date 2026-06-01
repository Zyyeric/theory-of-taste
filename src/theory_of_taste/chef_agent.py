from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Any

from .llm_client import LLMSettings, resolve_llm_client
from .models import (
    Availability,
    CandidateRecipe,
    ChefConstraints,
    ChefIngredientSelection,
    FlavorContext,
    RevisedRecipe,
)


CHEF_INGREDIENT_SELECTION_OPERATION = "chef_ingredient_selection"
CHEF_CANDIDATE_OPERATION = "chef_candidate_recipe"
CHEF_REVISED_OPERATION = "chef_revised_recipe"

logger = logging.getLogger(__name__)


class ChefAgent:
    def __init__(self) -> None:
        self.llm_settings = LLMSettings.load()
        logger.info(
            "Initializing chef agent: provider=%s chef_model=%s env_file=%s openai_key_present=%s",
            self.llm_settings.provider,
            self.llm_settings.chef_model,
            self.llm_settings.env_path,
            bool(self.llm_settings.openai_api_key),
        )
        self.llm_client = resolve_llm_client()

    def select_potential_ingredients(
        self,
        constraints: ChefConstraints,
        *,
        max_selected_ingredients: int,
    ) -> ChefIngredientSelection:
        call_start = perf_counter()
        logger.info(
            "Chef ingredient selection LLM call started: model=%s max_selected=%s pantry_items=%s whole_foods_items=%s violations=%s",
            self.llm_settings.chef_model,
            max_selected_ingredients,
            len(constraints.pantry_items),
            len(constraints.whole_foods_available_ingredients),
            len(constraints.violation_feedback),
        )
        payload = self.llm_client.generate_structured(
            operation_name=CHEF_INGREDIENT_SELECTION_OPERATION,
            model=self.llm_settings.chef_model,
            system_prompt=self._ingredient_selection_system_prompt(),
            user_prompt=self._ingredient_selection_user_prompt(
                constraints,
                max_selected_ingredients=max_selected_ingredients,
            ),
            json_schema=self._ingredient_selection_schema(max_selected_ingredients),
        )
        selection = ChefIngredientSelection.from_dict(payload)
        logger.info(
            "Chef ingredient selection LLM call finished: selected=%s pantry=%s whole_foods=%s flavor_pairs=%s elapsed=%.2fs",
            len(selection.selected_ingredients),
            len(selection.pantry_ingredients),
            len(selection.whole_foods_ingredients),
            len(selection.flavor_pair_targets),
            perf_counter() - call_start,
        )
        return selection

    def generate_candidate_recipe(
        self,
        constraints: ChefConstraints,
        flavor_context: FlavorContext | None = None,
    ) -> CandidateRecipe:
        call_start = perf_counter()
        logger.info(
            "Chef candidate generation LLM call started: model=%s dishes=%s servings=%s flavor_records=%s violations=%s",
            self.llm_settings.chef_model,
            constraints.number_of_dishes,
            constraints.servings,
            len(flavor_context.flavor_context) if flavor_context is not None else 0,
            len(constraints.violation_feedback),
        )
        payload = self.llm_client.generate_structured(
            operation_name=CHEF_CANDIDATE_OPERATION,
            model=self.llm_settings.chef_model,
            system_prompt=self._candidate_system_prompt(),
            user_prompt=self._candidate_user_prompt(
                constraints,
                flavor_context=flavor_context,
            ),
            json_schema=self._candidate_recipe_schema(constraints.number_of_dishes),
        )
        recipe = CandidateRecipe.from_dict(payload)
        logger.info(
            "Chef candidate generation LLM call finished: dishes=%s elapsed=%.2fs",
            len(recipe.dishes),
            perf_counter() - call_start,
        )
        return recipe

    def revise_with_flavor_context(
        self,
        candidate_recipe: CandidateRecipe,
        flavor_context: FlavorContext,
        constraints: ChefConstraints,
    ) -> RevisedRecipe:
        call_start = perf_counter()
        logger.info(
            "Chef flavor revision LLM call started: model=%s dishes=%s flavor_records=%s violations=%s",
            self.llm_settings.chef_model,
            len(candidate_recipe.dishes),
            len(flavor_context.flavor_context),
            len(constraints.violation_feedback),
        )
        payload = self.llm_client.generate_structured(
            operation_name=CHEF_REVISED_OPERATION,
            model=self.llm_settings.chef_model,
            system_prompt=self._revision_system_prompt(),
            user_prompt=self._revision_user_prompt(
                candidate_recipe=candidate_recipe,
                flavor_context=flavor_context,
                constraints=constraints,
            ),
            json_schema=self._revised_recipe_schema(constraints.number_of_dishes),
        )
        recipe = RevisedRecipe.from_dict(payload)
        logger.info(
            "Chef flavor revision LLM call finished: dishes=%s elapsed=%.2fs",
            len(recipe.dishes),
            perf_counter() - call_start,
        )
        return recipe

    def _ingredient_selection_system_prompt(self) -> str:
        return (
            "You are ChefAgent selecting a compact working ingredient set before FlavorRAG. "
            "Return only JSON matching the provided schema. "
            "Do not write recipes or cooking steps. "
            "Choose ingredients from the user's available ingredients and usable Whole Foods ingredients. "
            "Start from the user's available ingredients, then add Whole Foods ingredients that make the dish fresher, more complete, or more aligned with the requested cuisine. "
            "If usable Whole Foods ingredients are present, include at least one as a required purchase candidate. "
            "Select a focused set small enough for pairwise FlavorDB retrieval, prioritizing ingredients likely to appear in the final recipe."
        )

    def _candidate_system_prompt(self) -> str:
        return (
            "You are ChefAgent for a constrained recipe generation system. "
            "Return only JSON matching the provided schema. "
            "Generate exact dish counts and servings. "
            "Start from the user's available ingredients, provided as pantry_items and user_available_ingredients, and build the recipe around them. "
            "When whole_foods_usable_ingredients is non-empty, use at least one in-stock or limited-stock Whole Foods ingredient as a required ingredient with source whole_foods and combine it with the user's available ingredients. "
            "Use only pantry ingredients or explicitly usable Whole Foods ingredients as required items. "
            "Whole Foods items with unknown availability may only appear as optional or substitute ingredients. "
            "Write detailed, cookable recipe_steps with quantities, timing, heat level, visual or texture cues, and finishing instructions. "
            "Every ingredient referenced in recipe_steps must appear in that dish's ingredients list. "
            "Every key_flavor_pairing must use ingredients that appear in the same dish. "
            "When flavor_context is provided, choose key_flavor_pairings from that context and copy pair ingredient names exactly as listed. "
            "Respect budget and time limits when provided. "
            "Prefer pantry ingredients when they fit naturally. "
            "If Whole Foods inventory is not confidently usable, build pantry-driven dishes rather than inventing availability."
        )

    def _revision_system_prompt(self) -> str:
        return (
            "You are ChefAgent revising a candidate recipe with structured flavor evidence. "
            "Return only JSON matching the provided schema. "
            "Keep dish count and servings unchanged. "
            "Do not invent FlavorDB evidence. "
            "If usable Whole Foods inventory exists, keep or add at least one required ingredient with source whole_foods unless validation feedback says no usable item fits. "
            "Preserve and improve detailed recipe instructions, including quantities, timing, heat level, visual or texture cues, and finishing instructions. "
            "Every flavor.evidence item must exactly match a provided flavor_context record for pair, score, classification, and shared_compound_count. "
            "Copy every flavor.evidence pair directly from flavor_context; do not rename, simplify, translate, or substitute ingredient names in evidence pairs. "
            "Only cite named_compounds that appear in the matching flavor_context.shared_compounds list. "
            "If a dish has no supported flavor evidence, leave flavor.evidence empty and explain that its flavor logic is culinary intuition rather than FlavorDB-backed evidence. "
            "Respect budget and time limits when provided. "
            "Every recipe step must remain consistent with that dish's ingredient list."
        )

    def _candidate_user_prompt(
        self,
        constraints: ChefConstraints,
        flavor_context: FlavorContext | None = None,
    ) -> str:
        prompt_payload = {
            "servings": constraints.servings,
            "number_of_dishes": constraints.number_of_dishes,
            "required_cuisines": constraints.required_cuisines,
            "budget_usd": constraints.budget,
            "max_cook_time_minutes": constraints.max_cook_time_minutes,
            "pantry_items": [item.canonical_name for item in constraints.pantry_items],
            "user_available_ingredients": [
                item.canonical_name for item in constraints.pantry_items
            ],
            "whole_foods_usable_ingredients": self._summarize_whole_foods_ingredients(
                constraints,
                usable_only=True,
                max_items=60,
            ),
            "whole_foods_optional_ingredients": self._summarize_whole_foods_ingredients(
                constraints,
                usable_only=False,
                max_items=40,
            ),
            "orchestrator_plan": (
                constraints.orchestrator_plan.to_dict()
                if constraints.orchestrator_plan is not None
                else None
            ),
            "flavor_context": (
                self._summarize_flavor_context(flavor_context)
                if flavor_context is not None
                else {"flavor_context": []}
            ),
            "violation_feedback": [
                violation.to_dict() for violation in constraints.violation_feedback
            ],
            "ingredient_source_rules": {
                "required_sources": ["pantry", "whole_foods"],
                "optional_sources": ["optional", "substitute"],
                "whole_foods_usage": "If whole_foods_usable_ingredients is non-empty, include at least one ingredient from that list with source whole_foods as a required recipe ingredient.",
            },
            "recipe_detail_requirements": [
                "Use the user's available ingredients as the first source for required ingredients.",
                "Combine at least one usable Whole Foods ingredient with the user's available ingredients when Whole Foods inventory is available.",
                "Give exact, serving-aware quantities for each ingredient.",
                "Write recipe_steps as a complete cooking procedure, not a short summary.",
                "Include prep actions such as rinsing, chopping, mixing, whisking, marinating, or heating when relevant.",
                "Include cook timing, heat level, and visual or texture cues for each major step.",
                "Explain how to finish, garnish, and serve each dish.",
                "Keep the steps practical for a home cook and within the requested time limit.",
            ],
            "important_rules": [
                "Generate exactly the requested number of dishes.",
                "Set every dish servings field to the requested servings count.",
                "Set total_time_minutes for every dish.",
                "Keep required Whole Foods ingredient package prices within budget when budget_usd is provided.",
                "Do not return an all-pantry recipe when usable Whole Foods ingredients are available and fit the budget.",
                "Keep every dish within max_cook_time_minutes when that limit is provided.",
                "Prefer at least one supported key_flavor_pairing per dish when possible.",
                "Every key_flavor_pairing must exactly match one provided flavor_context pair with status other than missing_flavor_data.",
                "Do not mention ingredients in steps unless they appear in the ingredient list.",
            ],
        }
        return json.dumps(prompt_payload, indent=2)

    def _ingredient_selection_user_prompt(
        self,
        constraints: ChefConstraints,
        *,
        max_selected_ingredients: int,
    ) -> str:
        prompt_payload = {
            "servings": constraints.servings,
            "number_of_dishes": constraints.number_of_dishes,
            "required_cuisines": constraints.required_cuisines,
            "budget_usd": constraints.budget,
            "max_cook_time_minutes": constraints.max_cook_time_minutes,
            "max_selected_ingredients": max_selected_ingredients,
            "user_available_ingredients": [
                item.canonical_name for item in constraints.pantry_items
            ],
            "whole_foods_usable_ingredients": self._summarize_whole_foods_ingredients(
                constraints,
                usable_only=True,
                max_items=100,
            ),
            "orchestrator_plan": (
                constraints.orchestrator_plan.to_dict()
                if constraints.orchestrator_plan is not None
                else None
            ),
            "violation_feedback": [
                violation.to_dict() for violation in constraints.violation_feedback
            ],
            "selection_rules": [
                "Return selected_ingredients as the complete compact working set for FlavorRAG.",
                "Use no more than max_selected_ingredients total selected ingredients.",
                "Include enough user available ingredients to make the recipe feel pantry-led.",
                "Include at least one Whole Foods ingredient when whole_foods_usable_ingredients is non-empty.",
                "Choose Whole Foods ingredients only from whole_foods_usable_ingredients.",
                "Choose pantry ingredients only from user_available_ingredients.",
                "Prefer ingredients that can plausibly form useful flavor pairings.",
                "Flavor pair targets must use only names from selected_ingredients.",
            ],
        }
        return json.dumps(prompt_payload, indent=2)

    def _revision_user_prompt(
        self,
        *,
        candidate_recipe: CandidateRecipe,
        flavor_context: FlavorContext,
        constraints: ChefConstraints,
    ) -> str:
        prompt_payload = {
            "candidate_recipe": candidate_recipe.to_dict(),
            "flavor_context": flavor_context.to_dict(),
            "constraints": {
                "servings": constraints.servings,
                "number_of_dishes": constraints.number_of_dishes,
                "required_cuisines": constraints.required_cuisines,
                "budget_usd": constraints.budget,
                "max_cook_time_minutes": constraints.max_cook_time_minutes,
                "orchestrator_plan": (
                    constraints.orchestrator_plan.to_dict()
                    if constraints.orchestrator_plan is not None
                    else None
                ),
                "user_available_ingredients": [
                    item.canonical_name for item in constraints.pantry_items
                ],
                "violation_feedback": [
                    violation.to_dict() for violation in constraints.violation_feedback
                ],
            },
            "revision_rules": [
                "Keep each dish aligned with its own ingredients.",
                "Keep the user's available ingredients central unless validation feedback requires changing them.",
                "If validation feedback reports missing_whole_foods_usage, add at least one in-stock or limited-stock Whole Foods ingredient with source whole_foods and integrate it into the recipe steps.",
                "Make recipe_steps detailed enough to cook from directly: quantities, timing, heat level, cues, and finishing instructions.",
                "Use only FlavorRAG-provided evidence records.",
                "Do not cite missing_flavor_data records as FlavorDB-backed evidence.",
                "Use score and classification values exactly as provided.",
                "Every flavor.evidence pair must exactly match one flavor_context pair; use the same ingredient names and spelling.",
                "Set total_time_minutes and keep it within the provided max_cook_time_minutes when present.",
                "Do not add required Whole Foods ingredients that push the package-price estimate over budget.",
            ],
        }
        return json.dumps(prompt_payload, indent=2)

    def _ingredient_selection_schema(
        self,
        max_selected_ingredients: int,
    ) -> dict[str, Any]:
        ingredient_array = {
            "type": "array",
            "maxItems": max_selected_ingredients,
            "items": {"type": "string"},
        }
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "selected_ingredients": ingredient_array,
                "pantry_ingredients": ingredient_array,
                "whole_foods_ingredients": ingredient_array,
                "flavor_pair_targets": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "string"},
                    },
                },
                "rationale": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "selected_ingredients",
                "pantry_ingredients",
                "whole_foods_ingredients",
                "flavor_pair_targets",
                "rationale",
            ],
        }

    def _summarize_whole_foods_ingredients(
        self,
        constraints: ChefConstraints,
        *,
        usable_only: bool,
        max_items: int,
    ) -> list[dict[str, Any]]:
        summarized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for ingredient in constraints.whole_foods_available_ingredients:
            is_usable = ingredient.availability in {
                Availability.IN_STOCK,
                Availability.LIMITED_STOCK,
            }
            if usable_only and not is_usable:
                continue
            if not usable_only and is_usable:
                continue
            if ingredient.canonical_name in seen:
                continue
            seen.add(ingredient.canonical_name)
            summarized.append(
                {
                    "canonical_name": ingredient.canonical_name,
                    "category": ingredient.category,
                    "price": ingredient.price,
                    "availability": ingredient.availability.value,
                    "confidence": ingredient.confidence,
                }
            )
            if len(summarized) >= max_items:
                break
        return summarized

    def _summarize_flavor_context(
        self,
        flavor_context: FlavorContext,
        max_records: int = 80,
    ) -> dict[str, list[dict[str, Any]]]:
        records = sorted(
            flavor_context.flavor_context,
            key=lambda record: (
                record.status == "missing_flavor_data",
                -(record.similarity_score or 0.0),
                record.pair,
            ),
        )
        return {
            "flavor_context": [
                {
                    "pair": list(record.pair),
                    "score": record.similarity_score,
                    "classification": record.classification,
                    "shared_compound_count": record.shared_compound_count,
                    "shared_compounds": record.shared_compounds[:6],
                    "sensory_overlap": record.sensory_overlap,
                    "technique_guidance": record.technique_guidance,
                    "status": record.status,
                    "evidence_source": record.evidence_source,
                }
                for record in records[:max_records]
            ]
        }

    def _candidate_recipe_schema(self, number_of_dishes: int) -> dict[str, Any]:
        return self._recipe_schema(number_of_dishes, include_flavor=False)

    def _revised_recipe_schema(self, number_of_dishes: int) -> dict[str, Any]:
        return self._recipe_schema(number_of_dishes, include_flavor=True)

    def _recipe_schema(
        self,
        number_of_dishes: int,
        *,
        include_flavor: bool,
    ) -> dict[str, Any]:
        dish_properties: dict[str, Any] = {
            "dish_name": {"type": "string"},
            "servings": {"type": "integer"},
            "total_time_minutes": {"type": "integer"},
            "ingredients": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "quantity": {"type": "string"},
                        "source": {
                            "type": "string",
                            "enum": ["pantry", "whole_foods", "optional", "substitute"],
                        },
                    },
                    "required": ["name", "quantity", "source"],
                },
            },
            "recipe_steps": {
                "type": "array",
                "items": {"type": "string"},
            },
        }
        required = ["dish_name", "servings", "total_time_minutes", "ingredients", "recipe_steps"]
        if include_flavor:
            dish_properties["flavor"] = {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "summary": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "pair": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "string"},
                                },
                                "score": {"type": "number"},
                                "classification": {"type": "string"},
                                "shared_compound_count": {"type": "integer"},
                                "named_compounds": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "rationale": {"type": "string"},
                            },
                            "required": [
                                "pair",
                                "score",
                                "classification",
                                "shared_compound_count",
                                "named_compounds",
                                "rationale",
                            ],
                        },
                    },
                    "rationale": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["summary", "evidence", "rationale"],
            }
            required.append("flavor")
        else:
            dish_properties["key_flavor_pairings"] = {
                "type": "array",
                "items": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": "string"},
                },
            }
            required.append("key_flavor_pairings")
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "dishes": {
                    "type": "array",
                    "minItems": number_of_dishes,
                    "maxItems": number_of_dishes,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": dish_properties,
                        "required": required,
                    },
                }
            },
            "required": ["dishes"],
        }
