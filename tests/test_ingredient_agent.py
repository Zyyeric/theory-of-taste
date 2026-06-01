from __future__ import annotations

import tempfile
import unittest

from theory_of_taste import CacheStore, IngredientAgent
from theory_of_taste.models import RawScrapeResult

from tests.test_support import FIXED_NOW, FakeClock, fake_scrape_backend, fake_store_lookup


class TestIngredientAgent(IngredientAgent):
    def __init__(
        self,
        *args,
        scrape_backend=fake_scrape_backend,
        store_lookup_backend=fake_store_lookup,
        store_lookup_calls=None,
        scrape_calls=None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._test_scrape_backend = scrape_backend
        self._test_store_lookup_backend = store_lookup_backend
        self._test_store_lookup_calls = store_lookup_calls
        self._test_scrape_calls = scrape_calls

    def _search_store_via_whole_foods_site(self, zipcode: str):
        if self._test_store_lookup_calls is not None:
            self._test_store_lookup_calls.append(zipcode)
        return self._test_store_lookup_backend(zipcode)

    async def scrape_whole_foods_inventory_with_playwright(self, store_context):
        if self._test_scrape_calls is not None:
            self._test_scrape_calls.append(store_context.store_id or "")
        return await self._test_scrape_backend(store_context)


class IngredientAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_scrapes_caches_and_reuses_fresh_inventory(self) -> None:
        scrape_calls: list[str] = []
        store_lookup_calls: list[str] = []
        clock = FakeClock()

        async def backend(store_context):
            scrape_calls.append(store_context.store_id or "")
            return await fake_scrape_backend(store_context, scraped_at=clock.now())

        def store_lookup(zipcode: str):
            store_lookup_calls.append(zipcode)
            return fake_store_lookup(zipcode)

        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=backend,
                store_lookup_backend=store_lookup,
                now_provider=clock.now,
            )

            first = await agent.get_available_ingredients("60614", freshness_window_minutes=60)
            self.assertEqual(["60614"], store_lookup_calls)
            self.assertEqual(["wf_60614_001"], scrape_calls)
            self.assertTrue(first.store_context.inventory_fresh)
            self.assertIn(
                "white miso paste",
                [ingredient.canonical_name for ingredient in first.available_ingredients],
            )

            clock.advance(minutes=30)
            second = await agent.get_available_ingredients("60614", freshness_window_minutes=60)
            self.assertEqual(["60614"], store_lookup_calls)
            self.assertEqual(["wf_60614_001"], scrape_calls)
            self.assertTrue(second.store_context.inventory_fresh)

            clock.advance(minutes=31)
            third = await agent.get_available_ingredients("60614", freshness_window_minutes=60)
            self.assertEqual(["60614"], store_lookup_calls)
            self.assertEqual(["wf_60614_001", "wf_60614_001"], scrape_calls)
            self.assertTrue(third.store_context.inventory_fresh)

    async def test_reuses_zip_to_store_cache_for_30_days(self) -> None:
        scrape_calls: list[str] = []
        store_lookup_calls: list[str] = []
        clock = FakeClock()

        async def backend(store_context):
            scrape_calls.append(store_context.store_id or "")
            return await fake_scrape_backend(store_context, scraped_at=clock.now())

        def store_lookup(zipcode: str):
            store_lookup_calls.append(zipcode)
            return fake_store_lookup(zipcode)

        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=backend,
                store_lookup_backend=store_lookup,
                now_provider=clock.now,
            )

            await agent.get_available_ingredients("60201", freshness_window_minutes=60)
            self.assertEqual(["60201"], store_lookup_calls)

            clock.advance(days=29, minutes=61)
            await agent.get_available_ingredients("60201", freshness_window_minutes=60)
            self.assertEqual(["60201"], store_lookup_calls)

            clock.advance(days=2, minutes=61)
            await agent.get_available_ingredients("60201", freshness_window_minutes=60)
            self.assertEqual(["60201", "60201"], store_lookup_calls)
            self.assertEqual(
                ["wf_store_10570", "wf_store_10570", "wf_store_10570"],
                scrape_calls,
            )

    async def test_unknown_zipcode_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=fake_scrape_backend,
                store_lookup_backend=lambda zipcode: None,
            )
            agent._search_store_via_whole_foods_site = lambda zipcode: None
            with self.assertRaises(ValueError):
                await agent.get_available_ingredients("99999", freshness_window_minutes=60)

    async def test_add_to_cart_maps_to_in_stock_availability(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=fake_scrape_backend,
                store_lookup_backend=fake_store_lookup,
            )
            self.assertEqual(
                "in_stock",
                agent._normalize_availability("Add to Cart").value,
            )

    async def test_resolves_60201_via_store_search_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=fake_scrape_backend,
                store_lookup_backend=fake_store_lookup,
            )
            result = await agent.get_available_ingredients("60201", freshness_window_minutes=60)
            self.assertEqual("Whole Foods Market Green Bay Road", result.store_context.store_name)
            self.assertEqual("wf_store_10570", result.store_context.store_id)

    async def test_builds_store_scoped_category_api_url(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=fake_scrape_backend,
                store_lookup_backend=fake_store_lookup,
            )
            self.assertEqual(
                (
                    "https://www.wholefoodsmarket.com/api/products/category/produce"
                    "?leafCategory=produce&store=10570&limit=60&offset=120"
                ),
                agent._build_category_api_url(
                    store_code="10570",
                    category_slug="produce",
                    limit=60,
                    offset=120,
                ),
            )

    async def test_category_api_products_default_to_unknown_availability(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = TestIngredientAgent(
                cache_store=CacheStore(temp_dir),
                scrape_backend=fake_scrape_backend,
                store_lookup_backend=fake_store_lookup,
            )
            products = agent._normalize_category_api_results(
                results=[
                    {
                        "slug": "produce-organic-cilantro-b000p6g0ik",
                        "name": "Organic Cilantro, 1 ea",
                        "brand": "PRODUCE",
                        "regularPrice": 1.49,
                    }
                ],
                category_label="Produce",
            )
            self.assertEqual(1, len(products))
            normalized = agent.normalize_scraped_inventory(
                RawScrapeResult(
                    products=products,
                    scraped_at=FIXED_NOW,
                ),
                fake_store_lookup("60201"),
            )
            self.assertEqual("unknown_availability", normalized[0].availability.value)
            self.assertEqual(0.0, normalized[0].confidence)
