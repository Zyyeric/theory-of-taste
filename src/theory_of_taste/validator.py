from __future__ import annotations

from .models import (
    ChefConstraints,
    FlavorContext,
    RevisedRecipe,
    ValidationReport,
    ValidationViolation,
    canonicalize_text,
    pair_key,
)


ALLOWED_INGREDIENT_SOURCES = {"pantry", "whole_foods", "optional", "substitute"}


def expected_classification(score: float) -> str:
    if score > 0.10:
        return "Flavor Bridge"
    if 0.05 <= score <= 0.10:
        return "Works with Technique"
    return "Contrast Principle"


class DeterministicValidator:
    def validate(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
        ingredient_context,
        flavor_context: FlavorContext,
    ) -> ValidationReport:
        violations: list[ValidationViolation] = []
        violations.extend(self._check_dish_count(recipe, constraints))
        violations.extend(self._check_servings(recipe, constraints))
        violations.extend(self._check_ingredient_sources(recipe, ingredient_context))
        violations.extend(self._check_pantry_sources(recipe, constraints))
        violations.extend(self._check_whole_foods_usage(recipe, constraints))
        violations.extend(self._check_budget(recipe, constraints, ingredient_context))
        violations.extend(self._check_time(recipe, constraints))
        violations.extend(self._check_flavor_evidence(recipe, flavor_context))
        return ValidationReport(passed=not violations, violations=violations)

    def _check_dish_count(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
    ) -> list[ValidationViolation]:
        if len(recipe.dishes) == constraints.number_of_dishes:
            return []
        return [
            ValidationViolation(
                type="dish_count_mismatch",
                severity="high",
                message="The recipe returned the wrong number of dishes.",
                fix_instruction=f"Regenerate exactly {constraints.number_of_dishes} dishes.",
            )
        ]

    def _check_servings(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
    ) -> list[ValidationViolation]:
        violations: list[ValidationViolation] = []
        for dish in recipe.dishes:
            if dish.servings != constraints.servings:
                violations.append(
                    ValidationViolation(
                        type="serving_count_mismatch",
                        severity="high",
                        message="A dish does not match the requested serving count.",
                        fix_instruction=f"Set every dish to exactly {constraints.servings} servings and adjust quantities accordingly.",
                    )
                )
        return violations

    def _check_whole_foods_usage(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
    ) -> list[ValidationViolation]:
        usable_whole_foods = [
            ingredient
            for ingredient in constraints.whole_foods_available_ingredients
            if ingredient.availability.value in {"in_stock", "limited_stock"}
            and (
                constraints.budget is None
                or ingredient.price is None
                or ingredient.price <= constraints.budget
            )
        ]
        if not usable_whole_foods:
            return []
        usable_names = {
            ingredient.canonical_name for ingredient in usable_whole_foods
        }
        uses_usable_whole_foods = any(
            ingredient.source == "whole_foods"
            and ingredient.canonical_name in usable_names
            for dish in recipe.dishes
            for ingredient in dish.ingredients
        )
        if uses_usable_whole_foods:
            return []
        examples = ", ".join(
            ingredient.canonical_name for ingredient in usable_whole_foods[:5]
        )
        return [
            ValidationViolation(
                type="missing_whole_foods_usage",
                severity="medium",
                message="The recipe did not use any usable Whole Foods ingredient even though live inventory had available items.",
                fix_instruction=(
                    "Add at least one in-stock or limited-stock Whole Foods "
                    "ingredient as source='whole_foods' and combine it with "
                    f"the user's available ingredients. Good candidates include: {examples}."
                ),
            )
        ]

    def _check_ingredient_sources(
        self,
        recipe: RevisedRecipe,
        ingredient_context,
    ) -> list[ValidationViolation]:
        violations: list[ValidationViolation] = []
        whole_foods_lookup = {
            ingredient.canonical_name: ingredient
            for ingredient in ingredient_context.available_ingredients
        }
        for dish in recipe.dishes:
            for ingredient in dish.ingredients:
                if ingredient.source not in ALLOWED_INGREDIENT_SOURCES:
                    violations.append(
                        ValidationViolation(
                            type="invalid_ingredient_source",
                            severity="high",
                            message=f"{ingredient.name} uses an invalid source '{ingredient.source}'.",
                            fix_instruction="Use one of pantry, whole_foods, optional, or substitute.",
                        )
                    )
                    continue
                if ingredient.source != "whole_foods":
                    continue
                record = whole_foods_lookup.get(ingredient.canonical_name)
                if record is None or record.availability.value not in {"in_stock", "limited_stock"}:
                    violations.append(
                        ValidationViolation(
                            type="unavailable_required_ingredient",
                            severity="high",
                            message="The recipe requires an ingredient that is not available in pantry or Whole Foods inventory.",
                            fix_instruction="Replace the unavailable ingredient with a pantry item, an in-stock Whole Foods item, or mark it as optional.",
                        )
                    )
        return violations

    def _check_pantry_sources(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
    ) -> list[ValidationViolation]:
        pantry_lookup = constraints.pantry_lookup()
        violations: list[ValidationViolation] = []
        for dish in recipe.dishes:
            for ingredient in dish.ingredients:
                if ingredient.source == "pantry" and canonicalize_text(ingredient.name) not in pantry_lookup:
                    violations.append(
                        ValidationViolation(
                            type="invalid_pantry_source",
                            severity="medium",
                            message="The recipe marks an ingredient as pantry-supplied, but it is not in the pantry list.",
                            fix_instruction="Change the ingredient source or replace it with an actual pantry item.",
                        )
                    )
        return violations

    def _check_budget(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
        ingredient_context,
    ) -> list[ValidationViolation]:
        if constraints.budget is None:
            return []
        price_lookup = {
            ingredient.canonical_name: ingredient.price
            for ingredient in ingredient_context.available_ingredients
            if ingredient.price is not None
        }
        required_whole_foods = {
            ingredient.canonical_name
            for dish in recipe.dishes
            for ingredient in dish.ingredients
            if ingredient.source == "whole_foods"
        }
        estimated_total = round(
            sum(price_lookup.get(canonical_name, 0.0) for canonical_name in required_whole_foods),
            2,
        )
        if estimated_total <= constraints.budget:
            return []
        return [
            ValidationViolation(
                type="budget_exceeded",
                severity="high",
                message=f"The recipe requires about ${estimated_total:.2f} of Whole Foods items, which exceeds the ${constraints.budget:.2f} budget.",
                fix_instruction="Reduce required Whole Foods items, use pantry items, or mark nonessential store items as optional so the required store estimate stays within budget.",
            )
        ]

    def _check_time(
        self,
        recipe: RevisedRecipe,
        constraints: ChefConstraints,
    ) -> list[ValidationViolation]:
        if constraints.max_cook_time_minutes is None:
            return []
        violations: list[ValidationViolation] = []
        for dish in recipe.dishes:
            if dish.total_time_minutes is None:
                violations.append(
                    ValidationViolation(
                        type="missing_time_estimate",
                        severity="medium",
                        message="A dish is missing total_time_minutes.",
                        fix_instruction=f"Set total_time_minutes for every dish and keep it within {constraints.max_cook_time_minutes} minutes.",
                    )
                )
                continue
            if dish.total_time_minutes > constraints.max_cook_time_minutes:
                violations.append(
                    ValidationViolation(
                        type="time_limit_exceeded",
                        severity="high",
                        message=f"{dish.dish_name} takes {dish.total_time_minutes} minutes, which exceeds the {constraints.max_cook_time_minutes}-minute limit.",
                        fix_instruction=f"Simplify prep or cooking steps so every dish fits within {constraints.max_cook_time_minutes} minutes.",
                    )
                )
        return violations

    def _check_flavor_evidence(
        self,
        recipe: RevisedRecipe,
        flavor_context: FlavorContext,
    ) -> list[ValidationViolation]:
        violations: list[ValidationViolation] = []
        flavor_lookup = flavor_context.by_pair()
        supported_records = [
            record
            for record in flavor_context.flavor_context
            if record.status != "missing_flavor_data"
        ]
        total_evidence_items = 0
        for dish in recipe.dishes:
            if not dish.flavor.evidence and supported_records:
                violations.append(self._build_flavor_evidence_missing_violation(supported_records[0].pair, supported_records[0]))
                continue
            for evidence in dish.flavor.evidence:
                total_evidence_items += 1
                evidence_pair = pair_key(*evidence.pair)
                record = flavor_lookup.get(evidence_pair)
                if record is None:
                    supported_examples = self._supported_pair_examples(supported_records)
                    violations.append(
                        ValidationViolation(
                            type="flavor_evidence_missing",
                            severity="high",
                            message=(
                                "The recipe cites a flavor pairing that is not "
                                "present in the FlavorRAGAgent output: "
                                f"{evidence.pair[0]} + {evidence.pair[1]}."
                            ),
                            fix_instruction=(
                                "Only cite flavor evidence that appears in the "
                                "structured FlavorRAGAgent output. Use exact "
                                "pair names from the context"
                                f"{supported_examples}."
                            ),
                        )
                    )
                    continue
                if record.status == "missing_flavor_data":
                    violations.append(
                        ValidationViolation(
                            type="unsupported_flavor_claim",
                            severity="high",
                            message="The recipe cites FlavorDB evidence for a pairing whose flavor data was missing.",
                            fix_instruction="Remove the FlavorDB-backed claim or choose a different pairing with available FlavorDB evidence.",
                        )
                    )
                    continue
                if record.similarity_score != evidence.score or record.shared_compound_count != evidence.shared_compound_count:
                    violations.append(self._build_flavor_evidence_missing_violation(evidence_pair, record))
                if record.classification != evidence.classification:
                    violations.append(self._build_flavor_evidence_missing_violation(evidence_pair, record))
                if expected_classification(evidence.score) != evidence.classification:
                    violations.append(
                        ValidationViolation(
                            type="flavor_classification_mismatch",
                            severity="high",
                            message="A flavor pairing uses a classification that does not match its similarity score.",
                            fix_instruction="Reclassify the pairing according to the threshold rules: >0.10 is Flavor Bridge, 0.05-0.10 is Works with Technique, and <0.05 is Contrast Principle.",
                        )
                    )
                invalid_compounds = [
                    compound
                    for compound in evidence.named_compounds
                    if compound not in record.shared_compounds
                ]
                if invalid_compounds:
                    violations.append(
                        ValidationViolation(
                            type="flavor_evidence_missing",
                            severity="high",
                            message=f"The recipe cites unsupported shared compounds for {evidence.pair[0]} and {evidence.pair[1]}.",
                            fix_instruction=f"Use only named compounds present in the FlavorRAGAgent output, such as {record.shared_compounds[0] if record.shared_compounds else 'a shared compound'}.",
                        )
                    )
        if total_evidence_items == 0 and supported_records:
            violations.append(self._build_flavor_evidence_missing_violation(supported_records[0].pair, supported_records[0]))
        return violations

    def _supported_pair_examples(self, supported_records) -> str:
        examples = [
            f"{record.pair[0]} + {record.pair[1]}"
            for record in supported_records[:5]
        ]
        if not examples:
            return ""
        return ", for example: " + "; ".join(examples)

    def _build_flavor_evidence_missing_violation(
        self,
        pair: tuple[str, str],
        flavor_record,
    ) -> ValidationViolation:
        ingredient_a, ingredient_b = pair
        first_compound = flavor_record.shared_compounds[0] if flavor_record.shared_compounds else "a named shared compound"
        score = flavor_record.similarity_score if flavor_record.similarity_score is not None else 0.0
        return ValidationViolation(
            type="flavor_evidence_missing",
            severity="high",
            message=f"The recipe claims {ingredient_a} and {ingredient_b} are a supported flavor pairing but does not cite the required FlavorDB evidence.",
            fix_instruction=f"Revise the flavor section to cite score {score:.3f}, {flavor_record.classification} classification, {flavor_record.shared_compound_count} shared compounds, and {first_compound}.",
        )
