from __future__ import annotations

from .models import RevisedRecipe


def format_final_output(
    revised_recipe: RevisedRecipe,
    *,
    include_details: bool = False,
) -> dict:
    dishes = []
    for dish in revised_recipe.dishes:
        formatted_dish = {
            "dish_name": dish.dish_name,
            "recipe_steps": list(dish.recipe_steps),
            "flavor": {
                "summary": dish.flavor.summary,
                "evidence": [
                    evidence.to_dict() for evidence in dish.flavor.evidence
                ],
                "rationale": (
                    list(dish.flavor.rationale)
                    if dish.flavor.rationale
                    else [evidence.rationale for evidence in dish.flavor.evidence]
                ),
            },
        }
        if include_details:
            formatted_dish["servings"] = dish.servings
            formatted_dish["ingredients"] = [
                ingredient.to_dict() for ingredient in dish.ingredients
            ]
            if dish.total_time_minutes is not None:
                formatted_dish["total_time_minutes"] = dish.total_time_minutes
        dishes.append(formatted_dish)
    return {
        "dishes": dishes
    }
