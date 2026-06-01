from __future__ import annotations

import unittest

from theory_of_taste.models import (
    Availability,
    ChefConstraints,
    DishFlavor,
    FlavorContext,
    FlavorEvidence,
    FlavorRecord,
    IngredientAgentOutput,
    IngredientRecord,
    PantryIngredient,
    RecipeIngredient,
    RevisedDish,
    RevisedRecipe,
    StoreContext,
    utc_now,
)
from theory_of_taste.validator import DeterministicValidator


class DeterministicValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = DeterministicValidator()

    def test_validator_rejects_unavailable_pantry_and_missing_flavor_data_claims(self) -> None:
        now = utc_now()
        constraints = ChefConstraints(
            servings=4,
            number_of_dishes=1,
            required_cuisines=["Japanese", "Mexican"],
            pantry_items=[PantryIngredient(canonical_name="rice")],
            whole_foods_available_ingredients=[
                IngredientRecord(
                    canonical_name="white miso paste",
                    display_name="Organic White Miso Paste",
                    category="fermented ingredient",
                    brand="Example Brand",
                    price=6.99,
                    currency="USD",
                    unit="14 oz",
                    availability=Availability.OUT_OF_STOCK,
                    confidence=0.95,
                    source="whole_foods",
                    last_verified_at=now,
                    store_id="wf_60614_001",
                )
            ],
        )
        ingredient_context = IngredientAgentOutput(
            store_context=StoreContext(
                store_name="Whole Foods Market Lincoln Park",
                store_id="wf_60614_001",
                zipcode="60614",
                last_scraped_at=now,
                inventory_fresh=True,
            ),
            available_ingredients=constraints.whole_foods_available_ingredients,
        )
        recipe = RevisedRecipe(
            dishes=[
                RevisedDish(
                    dish_name="Broken Dish",
                    servings=4,
                    ingredients=[
                        RecipeIngredient(name="soy sauce", quantity="1 tbsp", source="pantry"),
                        RecipeIngredient(
                            name="white miso paste",
                            quantity="2 tbsp",
                            source="whole_foods",
                        ),
                    ],
                    recipe_steps=["Mix everything together."],
                    flavor=DishFlavor(
                        summary="Unsupported example.",
                        evidence=[
                            FlavorEvidence(
                                pair=("miso", "butter"),
                                score=0.138,
                                classification="Flavor Bridge",
                                shared_compound_count=4,
                                named_compounds=["diacetyl"],
                                rationale="Unsupported citation.",
                            )
                        ],
                    ),
                )
            ]
        )
        flavor_context = FlavorContext(
            flavor_context=[
                FlavorRecord(
                    pair=("butter", "miso"),
                    status="missing_flavor_data",
                    similarity_score=None,
                    classification=None,
                    shared_compound_count=0,
                    shared_compounds=[],
                    sensory_overlap=[],
                    technique_guidance=None,
                )
            ]
        )

        report = self.validator.validate(
            recipe=recipe,
            constraints=constraints,
            ingredient_context=ingredient_context,
            flavor_context=flavor_context,
        )

        violation_types = {violation.type for violation in report.violations}
        self.assertIn("invalid_pantry_source", violation_types)
        self.assertIn("unavailable_required_ingredient", violation_types)
        self.assertIn("unsupported_flavor_claim", violation_types)

    def test_validator_rejects_flavor_classification_mismatch(self) -> None:
        now = utc_now()
        constraints = ChefConstraints(
            servings=4,
            number_of_dishes=1,
            required_cuisines=["Japanese", "Mexican"],
            pantry_items=[PantryIngredient(canonical_name="butter")],
            whole_foods_available_ingredients=[],
        )
        ingredient_context = IngredientAgentOutput(
            store_context=StoreContext(
                store_name="Whole Foods Market Lincoln Park",
                store_id="wf_60614_001",
                zipcode="60614",
                last_scraped_at=now,
                inventory_fresh=True,
            ),
            available_ingredients=[],
        )
        recipe = RevisedRecipe(
            dishes=[
                RevisedDish(
                    dish_name="Wrong Classification",
                    servings=4,
                    ingredients=[
                        RecipeIngredient(name="butter", quantity="1 tbsp", source="pantry")
                    ],
                    recipe_steps=["Warm the butter."],
                    flavor=DishFlavor(
                        summary="Mismatched flavor evidence.",
                        evidence=[
                            FlavorEvidence(
                                pair=("miso", "butter"),
                                score=0.138,
                                classification="Works with Technique",
                                shared_compound_count=4,
                                named_compounds=["diacetyl"],
                                rationale="Wrong classification.",
                            )
                        ],
                    ),
                )
            ]
        )
        flavor_context = FlavorContext(
            flavor_context=[
                FlavorRecord(
                    pair=("butter", "miso"),
                    similarity_score=0.138,
                    classification="Flavor Bridge",
                    shared_compound_count=4,
                    shared_compounds=["diacetyl", "acetoin"],
                    sensory_overlap=["savory"],
                    technique_guidance="Use gentle heat.",
                )
            ]
        )

        report = self.validator.validate(
            recipe=recipe,
            constraints=constraints,
            ingredient_context=ingredient_context,
            flavor_context=flavor_context,
        )

        violation_types = [violation.type for violation in report.violations]
        self.assertIn("flavor_classification_mismatch", violation_types)
        self.assertIn("flavor_evidence_missing", violation_types)

    def test_validator_rejects_all_pantry_recipe_when_usable_whole_foods_exists(self) -> None:
        now = utc_now()
        constraints = ChefConstraints(
            servings=3,
            number_of_dishes=1,
            required_cuisines=["Japanese", "Chinese"],
            pantry_items=[PantryIngredient(canonical_name="rice")],
            whole_foods_available_ingredients=[
                IngredientRecord(
                    canonical_name="lime",
                    display_name="Lime",
                    category="produce",
                    brand="Whole Foods Market",
                    price=0.79,
                    currency="USD",
                    unit="each",
                    availability=Availability.IN_STOCK,
                    confidence=0.9,
                    source="whole_foods",
                    last_verified_at=now,
                    store_id="wf_60614_001",
                )
            ],
            budget=40,
        )
        ingredient_context = IngredientAgentOutput(
            store_context=StoreContext(
                store_name="Whole Foods Market Lincoln Park",
                store_id="wf_60614_001",
                zipcode="60614",
                last_scraped_at=now,
                inventory_fresh=True,
            ),
            available_ingredients=constraints.whole_foods_available_ingredients,
        )
        recipe = RevisedRecipe(
            dishes=[
                RevisedDish(
                    dish_name="All Pantry Rice",
                    servings=3,
                    ingredients=[
                        RecipeIngredient(
                            name="rice",
                            quantity="2 cups cooked",
                            source="pantry",
                        )
                    ],
                    recipe_steps=["Warm the rice."],
                    flavor=DishFlavor(summary="Simple rice.", evidence=[]),
                    total_time_minutes=10,
                )
            ]
        )

        report = self.validator.validate(
            recipe=recipe,
            constraints=constraints,
            ingredient_context=ingredient_context,
            flavor_context=FlavorContext(flavor_context=[]),
        )

        violation_types = [violation.type for violation in report.violations]
        self.assertIn("missing_whole_foods_usage", violation_types)
