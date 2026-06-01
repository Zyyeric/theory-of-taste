from __future__ import annotations

import tempfile
import unittest

from theory_of_taste import (
    BenchmarkLogger,
    CacheStore,
    ChefAgent,
    DeterministicValidator,
    FlavorRAGAgent,
    IngredientAgent,
    OrchestratorAgent,
)
from tests.test_support import (
    FakeClock,
    fake_scrape_backend,
    fake_store_lookup,
    regeneration_agent_fixture,
    static_llm_environment,
    successful_agent_fixture,
    write_static_llm_fixture,
)


class RecordingIngredientAgent(IngredientAgent):
    def __init__(
        self,
        *args,
        scrape_backend=fake_scrape_backend,
        store_lookup_backend=fake_store_lookup,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[dict[str, object]] = []
        self._test_scrape_backend = scrape_backend
        self._test_store_lookup_backend = store_lookup_backend

    def _search_store_via_whole_foods_site(self, zipcode: str):
        return self._test_store_lookup_backend(zipcode)

    async def scrape_whole_foods_inventory_with_playwright(self, store_context):
        return await self._test_scrape_backend(store_context)

    async def get_available_ingredients(
        self,
        zipcode: str,
        freshness_window_minutes: int = 60,
    ):
        self.calls.append(
            {
                "zipcode": zipcode,
                "freshness_window_minutes": freshness_window_minutes,
            }
        )
        return await super().get_available_ingredients(
            zipcode=zipcode,
            freshness_window_minutes=freshness_window_minutes,
        )


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_end_to_end_output_shape_and_ingredient_agent_contract(self) -> None:
        clock = FakeClock()
        benchmark_logger = BenchmarkLogger()
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture_path = write_static_llm_fixture(
                temp_dir,
                successful_agent_fixture(),
            )
            with static_llm_environment(fixture_path):
                ingredient_agent = RecordingIngredientAgent(
                    cache_store=CacheStore(temp_dir),
                    scrape_backend=fake_scrape_backend,
                    store_lookup_backend=fake_store_lookup,
                    now_provider=clock.now,
                    benchmark_logger=benchmark_logger,
                )
                orchestrator = OrchestratorAgent(
                    ingredient_agent=ingredient_agent,
                    chef_agent=ChefAgent(),
                    flavor_rag_agent=FlavorRAGAgent(),
                    deterministic_validator=DeterministicValidator(),
                    benchmark_logger=benchmark_logger,
                )

                result = await orchestrator.generate_recipe(
                    {
                        "servings": 4,
                        "number_of_dishes": 2,
                        "cuisine_types": ["Japanese", "Mexican"],
                        "zipcode": "60614",
                        "pantry_items": ["rice", "soy sauce", "eggs", "butter"],
                    }
                )

        self.assertEqual(
            [{"zipcode": "60614", "freshness_window_minutes": 60}],
            ingredient_agent.calls,
        )
        self.assertEqual({"dishes"}, set(result))
        self.assertEqual(2, len(result["dishes"]))
        for dish in result["dishes"]:
            self.assertTrue(
                {"dish_name", "recipe_steps", "flavor", "servings", "ingredients"}.issubset(
                    set(dish)
                )
            )
            self.assertEqual({"summary", "evidence", "rationale"}, set(dish["flavor"]))
            self.assertEqual(4, dish["servings"])
            self.assertTrue(dish["ingredients"])
        self.assertEqual(0, orchestrator.benchmark_logger.last_snapshot["regeneration_count"])

    async def test_regeneration_loop_uses_violation_feedback(self) -> None:
        clock = FakeClock()
        benchmark_logger = BenchmarkLogger()
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture_path = write_static_llm_fixture(
                temp_dir,
                regeneration_agent_fixture(),
            )
            with static_llm_environment(fixture_path):
                ingredient_agent = RecordingIngredientAgent(
                    cache_store=CacheStore(temp_dir),
                    scrape_backend=fake_scrape_backend,
                    store_lookup_backend=fake_store_lookup,
                    now_provider=clock.now,
                    benchmark_logger=benchmark_logger,
                )
                orchestrator = OrchestratorAgent(
                    ingredient_agent=ingredient_agent,
                    chef_agent=ChefAgent(),
                    flavor_rag_agent=FlavorRAGAgent(),
                    deterministic_validator=DeterministicValidator(),
                    benchmark_logger=benchmark_logger,
                )

                result = await orchestrator.generate_recipe(
                    {
                        "servings": 4,
                        "number_of_dishes": 2,
                        "cuisine_types": ["Japanese", "Mexican"],
                        "zipcode": "60614",
                        "pantry_items": ["rice", "soy sauce", "eggs", "butter"],
                    }
                )

        self.assertEqual({"dishes"}, set(result))
        self.assertEqual(2, len(result["dishes"]))
        self.assertEqual(
            "dish_count_mismatch",
            orchestrator.last_state["chef_constraints"]["violation_feedback"][0]["type"],
        )
        self.assertEqual(
            "Return exactly two dishes.",
            orchestrator.last_state["orchestrator_plan"]["repair_focus"][0],
        )
        self.assertEqual(1, orchestrator.benchmark_logger.last_snapshot["regeneration_count"])
