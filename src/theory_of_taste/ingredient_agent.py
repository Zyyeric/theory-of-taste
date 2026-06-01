from __future__ import annotations

import asyncio
import http.cookiejar
import json
import logging
import re
from datetime import timedelta
from time import perf_counter
from typing import Any, Callable
import urllib.error
import urllib.request
from urllib.parse import quote_plus, urlencode, urljoin

from .benchmarking import BenchmarkLogger
from .cache import CacheStore
from .models import (
    Availability,
    CachedInventory,
    CachedStoreResolution,
    IngredientAgentOutput,
    IngredientRecord,
    RawScrapeResult,
    StoreContext,
    canonicalize_text,
    canonicalize_zipcode,
    utc_now,
)


CATEGORY_KEYWORDS = {
    "produce": ("corn", "lime", "jalapeno", "cilantro", "scallion", "onion", "cabbage", "avocado"),
    "dairy": ("butter", "milk", "cream", "cheese", "yogurt"),
    "eggs": ("egg",),
    "grains": ("rice", "tortilla", "flour", "masa", "bread", "panko"),
    "beans and legumes": ("bean", "lentil", "chickpea"),
    "sauces": ("soy sauce", "tamari", "salsa", "adobo", "miso"),
    "condiments": ("mayo", "vinegar", "mustard", "sesame oil"),
    "fermented ingredient": ("miso", "kimchi", "pickles", "kombucha"),
    "meat and seafood": ("chicken", "beef", "shrimp", "salmon", "tuna"),
    "herbs": ("cilantro", "parsley", "basil"),
    "spices": ("cumin", "paprika", "chile", "pepper"),
}

AVAILABILITY_RANK = {
    Availability.OUT_OF_STOCK: 0,
    Availability.UNKNOWN: 1,
    Availability.LIMITED_STOCK: 2,
    Availability.IN_STOCK: 3,
}

CANONICAL_NAME_RULES = [
    ("white miso", "white miso paste"),
    ("miso", "miso"),
    ("soy sauce", "soy sauce"),
    ("tamari", "tamari"),
    ("corn tortilla", "corn tortillas"),
    ("tortilla", "tortillas"),
    ("green onion", "scallions"),
    ("scallion", "scallions"),
    ("jalapeno", "jalapeno"),
    ("cilantro", "cilantro"),
    ("lime", "lime"),
    ("cabbage", "cabbage"),
    ("corn", "corn"),
    ("egg", "eggs"),
    ("sesame oil", "sesame oil"),
    ("avocado", "avocado"),
    ("black bean", "black beans"),
    ("rice", "rice"),
]

WHOLE_FOODS_BASE_URL = "https://www.wholefoodsmarket.com"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

DEFAULT_INVENTORY_SEARCHES = [
    ("fermented ingredient", "miso"),
    ("sauces", "soy sauce"),
    ("grains", "rice"),
    ("produce", "lime"),
    ("produce", "jalapeno"),
    ("produce", "cilantro"),
    ("produce", "scallions"),
    ("produce", "cabbage"),
    ("produce", "corn"),
    ("dairy", "butter"),
    ("eggs", "eggs"),
    ("meat and seafood", "chicken"),
    ("meat and seafood", "salmon"),
    ("beans and legumes", "black beans"),
    ("condiments", "sesame oil"),
    ("spices", "cumin"),
    ("baking staples", "flour"),
    ("prepared grocery items useful for cooking", "broth"),
]

DEFAULT_CATEGORY_PAGE_SIZE = 60
DEFAULT_STORE_RESOLUTION_TTL_DAYS = 30

FOOD_CATEGORY_PRIORITY = [
    ("produce", "Produce"),
    ("dairy-eggs", "Dairy & Eggs"),
    ("meat", "Meat"),
    ("seafood", "Seafood"),
    ("prepared-foods", "Prepared Foods"),
    ("pantry-essentials", "Pantry Essentials"),
    ("breads-rolls-bakery", "Breads, Rolls & Bakery"),
    ("frozen-foods", "Frozen Foods"),
]

logger = logging.getLogger(__name__)


class ScrapeUnavailableError(RuntimeError):
    pass


class IngredientAgent:
    def __init__(
        self,
        cache_store: CacheStore,
        now_provider: Callable[[], Any] = utc_now,
        benchmark_logger: BenchmarkLogger | None = None,
        request_delay_seconds: float = 1.0,
        inventory_searches: list[tuple[str, str]] | None = None,
        max_results_per_search: int = 12,
        store_resolution_ttl_days: int = DEFAULT_STORE_RESOLUTION_TTL_DAYS,
    ) -> None:
        self.cache_store = cache_store
        self.now_provider = now_provider
        self.benchmark_logger = benchmark_logger
        self.request_delay_seconds = request_delay_seconds
        self.inventory_searches = inventory_searches or list(DEFAULT_INVENTORY_SEARCHES)
        self.max_results_per_search = max_results_per_search
        self.store_resolution_ttl_days = store_resolution_ttl_days

    async def get_available_ingredients(
        self,
        zipcode: str,
        freshness_window_minutes: int = 60,
    ) -> IngredientAgentOutput:
        lookup_start = perf_counter()
        resolved_zip = canonicalize_zipcode(zipcode)
        logger.info(
            "Whole Foods ingredient lookup started: zipcode=%s freshness_window_minutes=%s",
            resolved_zip,
            freshness_window_minutes,
        )
        store_context = self.resolve_store_context_for_zipcode(resolved_zip)
        logger.info(
            "Whole Foods store resolved: name=%s store_id=%s url=%s",
            store_context.store_name,
            store_context.store_id,
            store_context.search_url,
        )
        cached_inventory = self.read_inventory_cache(store_context.store_id or "")
        if cached_inventory and self.is_cache_fresh(cached_inventory, freshness_window_minutes):
            logger.info(
                "Using fresh Whole Foods inventory cache: store_id=%s ingredients=%s scraped_at=%s elapsed=%.2fs",
                store_context.store_id,
                len(cached_inventory.ingredients),
                cached_inventory.scraped_at,
                perf_counter() - lookup_start,
            )
            store_context.last_scraped_at = cached_inventory.scraped_at
            store_context.inventory_fresh = True
            store_context.search_url = cached_inventory.search_url or store_context.search_url
            return IngredientAgentOutput(store_context=store_context, available_ingredients=cached_inventory.ingredients)
        if cached_inventory is None:
            logger.info("Whole Foods inventory cache miss: store_id=%s", store_context.store_id)
        else:
            logger.info(
                "Whole Foods inventory cache stale: store_id=%s ingredients=%s scraped_at=%s",
                store_context.store_id,
                len(cached_inventory.ingredients),
                cached_inventory.scraped_at,
            )

        try:
            if self.benchmark_logger is not None:
                self.benchmark_logger.record_scrape_attempt()
            logger.info(
                "Whole Foods live scrape started: store=%s store_id=%s",
                store_context.store_name,
                store_context.store_id,
            )
            raw_scrape_result = await self.scrape_whole_foods_inventory_with_playwright(store_context)
            logger.info(
                "Whole Foods live scrape finished: raw_products=%s source_url=%s",
                len(raw_scrape_result.products),
                raw_scrape_result.source_url,
            )
            normalize_start = perf_counter()
            ingredients = self.normalize_scraped_inventory(raw_scrape_result, store_context)
            logger.info(
                "Whole Foods inventory normalized: ingredients=%s elapsed=%.2fs",
                len(ingredients),
                perf_counter() - normalize_start,
            )
            self.write_inventory_cache(
                store_id=store_context.store_id or "",
                ingredients=ingredients,
                scraped_at=raw_scrape_result.scraped_at,
                store_context=store_context,
            )
            store_context.last_scraped_at = raw_scrape_result.scraped_at
            store_context.inventory_fresh = True
            logger.info(
                "Whole Foods ingredient lookup completed from live scrape: ingredients=%s elapsed=%.2fs",
                len(ingredients),
                perf_counter() - lookup_start,
            )
            return IngredientAgentOutput(store_context=store_context, available_ingredients=ingredients)
        except Exception:
            logger.exception(
                "Whole Foods live scrape failed: store=%s store_id=%s",
                store_context.store_name,
                store_context.store_id,
            )
            if self.benchmark_logger is not None:
                self.benchmark_logger.record_scrape_failure()
            if cached_inventory is not None:
                store_context.last_scraped_at = cached_inventory.scraped_at
                store_context.inventory_fresh = False
                store_context.search_url = cached_inventory.search_url or store_context.search_url
                logger.warning(
                    "Using stale Whole Foods inventory cache after scrape failure: store_id=%s ingredients=%s scraped_at=%s elapsed=%.2fs",
                    store_context.store_id,
                    len(cached_inventory.ingredients),
                    cached_inventory.scraped_at,
                    perf_counter() - lookup_start,
                )
                return IngredientAgentOutput(store_context=store_context, available_ingredients=cached_inventory.ingredients)
            raise

    def resolve_store_context_for_zipcode(self, zipcode: str) -> StoreContext:
        resolved_zip = canonicalize_zipcode(zipcode)
        logger.info("Resolving closest Whole Foods store: zipcode=%s", resolved_zip)
        cached_resolution = self.read_store_resolution_cache(resolved_zip)
        if cached_resolution and self.is_store_resolution_cache_fresh(cached_resolution):
            logger.info(
                "Using cached Whole Foods store resolution: zipcode=%s store=%s store_id=%s resolved_at=%s",
                resolved_zip,
                cached_resolution.store_name,
                cached_resolution.store_id,
                cached_resolution.resolved_at,
            )
            return cached_resolution.to_store_context()
        if cached_resolution is None:
            logger.info("Whole Foods store resolution cache miss: zipcode=%s", resolved_zip)
        else:
            logger.info(
                "Whole Foods store resolution cache stale: zipcode=%s resolved_at=%s",
                resolved_zip,
                cached_resolution.resolved_at,
            )

        live_resolution = self.resolve_closest_whole_foods(resolved_zip)
        self.write_store_resolution_cache(
            zipcode=resolved_zip,
            store_context=live_resolution,
            resolved_at=self.now_provider(),
        )
        logger.info(
            "Whole Foods live store resolution cached: zipcode=%s store=%s store_id=%s",
            resolved_zip,
            live_resolution.store_name,
            live_resolution.store_id,
        )
        return live_resolution

    def resolve_closest_whole_foods(self, zipcode: str) -> StoreContext:
        resolved_zip = canonicalize_zipcode(zipcode)
        logger.info("Whole Foods live store lookup started: zipcode=%s", resolved_zip)
        live_result = self.search_store_for_zipcode(resolved_zip)
        if live_result is not None:
            logger.info(
                "Whole Foods live store lookup succeeded: zipcode=%s store=%s store_id=%s",
                resolved_zip,
                live_result.store_name,
                live_result.store_id,
            )
            return live_result
        cached_resolution = self.read_store_resolution_cache(resolved_zip)
        if cached_resolution is not None:
            logger.warning(
                "Whole Foods live store lookup failed; falling back to cached store resolution: zipcode=%s store_id=%s",
                resolved_zip,
                cached_resolution.store_id,
            )
            return cached_resolution.to_store_context()
        raise ValueError(f"zipcode {resolved_zip} could not be resolved to a nearby Whole Foods")

    def search_store_for_zipcode(self, zipcode: str) -> StoreContext | None:
        return self._search_store_via_whole_foods_site(canonicalize_zipcode(zipcode))

    def _search_store_via_whole_foods_site(self, zipcode: str) -> StoreContext | None:
        opener = self._build_store_search_opener()
        try:
            logger.debug("Whole Foods store search: fetching csrf token")
            csrf_token = self._fetch_store_search_csrf_token(opener)
            if csrf_token is None:
                logger.warning("Whole Foods store search did not return a csrf token")
                return None
            logger.debug("Whole Foods store search: fetching closest store payload for zipcode=%s", zipcode)
            closest_store_payload = self._fetch_closest_store_payload(opener=opener, zipcode=zipcode, csrf_token=csrf_token)
            store_code = str(closest_store_payload.get("storeCode") or "").strip()
            if not store_code:
                logger.warning("Whole Foods closest-store payload did not include a store code: zipcode=%s", zipcode)
                return None
            logger.debug("Whole Foods store search: fetching store summary for store_code=%s", store_code)
            store_summary = self._fetch_store_summary_payload(opener=opener, store_code=store_code)
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Whole Foods store search request failed for zipcode=%s: %s", zipcode, exc)
            return None
        display_name = str(store_summary.get("displayName") or "").strip()
        folder = str(store_summary.get("folder") or "").strip()
        details_path = store_summary.get("links", {}).get("Details")
        search_url = (
            urljoin(WHOLE_FOODS_BASE_URL, details_path)
            if details_path
            else (f"{WHOLE_FOODS_BASE_URL}/stores/{folder}" if folder else f"{WHOLE_FOODS_BASE_URL}/stores")
        )
        store_name = (
            f"Whole Foods Market {display_name}"
            if display_name and not display_name.lower().startswith("whole foods market")
            else display_name or "Whole Foods Market"
        )
        return StoreContext(
            store_name=store_name,
            store_id=f"wf_store_{store_code}",
            zipcode=zipcode,
            search_url=search_url,
        )

    def _build_store_search_opener(self):
        cookie_jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
        opener.addheaders = [("User-Agent", DEFAULT_USER_AGENT)]
        return opener

    def _fetch_store_search_csrf_token(self, opener) -> str | None:
        with opener.open(f"{WHOLE_FOODS_BASE_URL}/stores", timeout=30):
            pass
        with opener.open(f"{WHOLE_FOODS_BASE_URL}/api/csrf", timeout=30) as response:
            csrf_payload = json.loads(response.read().decode("utf-8"))
        token = csrf_payload.get("token")
        return str(token).strip() or None

    def _fetch_closest_store_payload(
        self,
        *,
        opener,
        zipcode: str,
        csrf_token: str,
    ) -> dict[str, Any]:
        closest_store_request = urllib.request.Request(
            f"{WHOLE_FOODS_BASE_URL}/api/wwos/location/store/closest",
            data=json.dumps({"zipCode": zipcode, "programType": "GROCERY"}).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-amzn-csrf": csrf_token,
                "referer": f"{WHOLE_FOODS_BASE_URL}/stores",
                "user-agent": DEFAULT_USER_AGENT,
            },
            method="POST",
        )
        with opener.open(closest_store_request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def _fetch_store_summary_payload(
        self,
        *,
        opener,
        store_code: str,
    ) -> dict[str, Any]:
        with opener.open(f"{WHOLE_FOODS_BASE_URL}/api/stores/{store_code}/summary", timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def read_inventory_cache(self, store_id: str) -> CachedInventory | None:
        if not store_id:
            return None
        return self.cache_store.read_inventory(store_id)

    def read_store_resolution_cache(self, zipcode: str) -> CachedStoreResolution | None:
        return self.cache_store.read_store_resolution(canonicalize_zipcode(zipcode))

    def is_store_resolution_cache_fresh(
        self,
        cached_resolution: CachedStoreResolution,
    ) -> bool:
        freshness_boundary = self.now_provider() - timedelta(days=self.store_resolution_ttl_days)
        return cached_resolution.resolved_at >= freshness_boundary

    def is_cache_fresh(
        self,
        cached_inventory: CachedInventory,
        freshness_window_minutes: int,
    ) -> bool:
        freshness_boundary = self.now_provider() - timedelta(minutes=freshness_window_minutes)
        return cached_inventory.scraped_at >= freshness_boundary

    def write_store_resolution_cache(
        self,
        *,
        zipcode: str,
        store_context: StoreContext,
        resolved_at,
    ) -> None:
        self.cache_store.write_store_resolution(
            zipcode=canonicalize_zipcode(zipcode),
            store_name=store_context.store_name,
            store_id=store_context.store_id,
            search_url=store_context.search_url,
            resolved_at=resolved_at,
        )

    async def scrape_whole_foods_inventory_with_playwright(
        self,
        store_context: StoreContext,
    ) -> RawScrapeResult:
        try:
            from playwright.async_api import TimeoutError as PlaywrightTimeoutError
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise ScrapeUnavailableError("Playwright is not installed. Install playwright to scrape Whole Foods inventory.") from exc

        logger.info(
            "Launching Playwright for Whole Foods scrape: store=%s store_id=%s",
            store_context.store_name,
            store_context.store_id,
        )
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            context = await browser.new_context(user_agent=DEFAULT_USER_AGENT)
            page = await context.new_page()
            try:
                await context.route("**/*", self._route_scrape_assets)
                logger.info("Priming Whole Foods browser session: url=%s", store_context.search_url)
                await self._prime_whole_foods_session(page, store_context)
                logger.info("Whole Foods browser session primed; scraping inventory")
                products = await self._scrape_store_inventory_categories(
                    playwright=playwright,
                    page=page,
                    store_context=store_context,
                    timeout_error_cls=PlaywrightTimeoutError,
                )
            finally:
                logger.debug("Closing Whole Foods Playwright browser")
                await context.close()
                await browser.close()
        return RawScrapeResult(
            products=[item for item in products if item.get("display_name")],
            scraped_at=self.now_provider(),
            source_url=store_context.search_url,
        )

    def normalize_scraped_inventory(
        self,
        raw_scrape_result: RawScrapeResult,
        store_context: StoreContext,
    ) -> list[IngredientRecord]:
        deduped: dict[str, IngredientRecord] = {}
        for product in raw_scrape_result.products:
            display_name = str(product.get("display_name") or "").strip()
            if not display_name or not self._is_relevant_search_result(product):
                continue
            canonical_name = self._infer_canonical_name(display_name, product.get("brand"))
            category = self._infer_category(product.get("category"), canonical_name, display_name)
            availability = self._normalize_availability(product.get("availability"))
            price = self._normalize_price(product.get("price"))
            unit = self._normalize_unit(product.get("unit"), display_name)
            confidence = self._calculate_confidence(
                display_name=display_name,
                availability=availability,
                price=price,
                source_url=product.get("source_url"),
            )
            record = IngredientRecord(
                canonical_name=canonical_name,
                display_name=display_name,
                category=category,
                brand=(str(product.get("brand")).strip() or None) if product.get("brand") else None,
                price=price,
                currency=str(product.get("currency") or "USD"),
                unit=unit,
                availability=availability,
                confidence=confidence,
                source="whole_foods",
                last_verified_at=raw_scrape_result.scraped_at,
                store_id=store_context.store_id,
                source_url=product.get("source_url") or raw_scrape_result.source_url,
            )
            existing = deduped.get(record.canonical_name)
            if existing is None or self._record_sort_key(record) > self._record_sort_key(existing):
                deduped[record.canonical_name] = record
        return sorted(deduped.values(), key=lambda item: (item.category, item.canonical_name))

    def write_inventory_cache(
        self,
        store_id: str,
        ingredients: list[IngredientRecord],
        scraped_at,
        store_context: StoreContext,
    ) -> None:
        self.cache_store.write_inventory(
            store_id=store_id,
            store_name=store_context.store_name,
            zipcode=store_context.zipcode,
            ingredients=ingredients,
            scraped_at=scraped_at,
            search_url=store_context.search_url,
        )

    def _infer_canonical_name(self, display_name: str, brand: str | None) -> str:
        normalized = canonicalize_text(display_name)
        if brand:
            brand_tokens = canonicalize_text(brand).split()
            filtered_tokens = [token for token in normalized.split() if token not in set(brand_tokens)]
            normalized = " ".join(filtered_tokens).strip() or normalized
        normalized = re.sub(r"\b(organic|fresh|prepared|traditional|classic|market|whole|foods)\b", " ", normalized)
        normalized = re.sub(r"\b\d+(\.\d+)?\s?(oz|ounce|ounces|lb|lbs|count|ct|pack|ml|l)\b", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        for keyword, canonical_name in CANONICAL_NAME_RULES:
            if keyword in normalized:
                return canonical_name
        return normalized

    def _infer_category(
        self,
        raw_category: Any,
        canonical_name: str,
        display_name: str,
    ) -> str:
        if raw_category:
            return canonicalize_text(str(raw_category))
        haystack = f"{canonical_name} {canonicalize_text(display_name)}"
        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(keyword in haystack for keyword in keywords):
                return category
        return "prepared grocery items useful for cooking"

    def _normalize_price(self, raw_price: Any) -> float | None:
        if raw_price is None or raw_price == "":
            return None
        if isinstance(raw_price, (int, float)):
            return round(float(raw_price), 2)
        match = re.search(r"(\d+(?:\.\d+)?)", str(raw_price))
        return round(float(match.group(1)), 2) if match else None

    def _normalize_unit(self, raw_unit: Any, display_name: str) -> str | None:
        if raw_unit:
            return str(raw_unit).strip()
        match = re.search(r"(\d+(?:\.\d+)?\s?(?:oz|ounce|ounces|lb|lbs|count|ct|pack|ml|l))", display_name.lower())
        return match.group(1) if match else None

    def _normalize_availability(self, raw_availability: Any) -> Availability:
        if raw_availability is None:
            return Availability.UNKNOWN
        haystack = canonicalize_text(str(raw_availability))
        if "instock" in haystack or "in stock" in haystack or "available" in haystack or "add to cart" in haystack:
            return Availability.IN_STOCK
        if "limited" in haystack or "low stock" in haystack or "see options" in haystack or "choose options" in haystack:
            return Availability.LIMITED_STOCK
        if "out of stock" in haystack or "sold out" in haystack:
            return Availability.OUT_OF_STOCK
        return Availability.UNKNOWN

    def _calculate_confidence(
        self,
        display_name: str,
        availability: Availability,
        price: float | None,
        source_url: str | None,
    ) -> float:
        if availability == Availability.UNKNOWN:
            return 0.0
        score = 0.2
        if display_name:
            score += 0.2
        score += 0.35
        if price is not None:
            score += 0.15
        if source_url:
            score += 0.1
        return round(min(score, 1.0), 2)

    def _record_sort_key(self, record: IngredientRecord) -> tuple[int, float]:
        return (AVAILABILITY_RANK[record.availability], record.confidence)

    async def _scrape_store_inventory_categories(
        self,
        playwright,
        page,
        store_context: StoreContext,
        timeout_error_cls,
    ) -> list[dict[str, Any]]:
        store_code = self._extract_store_code(store_context)
        if not store_code:
            logger.info("No Whole Foods store code found; using search fallback")
            return await self._scrape_inventory_search_fallback(page=page, timeout_error_cls=timeout_error_cls)
        logger.info("Whole Foods category API scrape started: store_code=%s", store_code)
        request_context = await playwright.request.new_context(extra_http_headers={"accept": "application/json", "user-agent": DEFAULT_USER_AGENT})
        try:
            categories = await self._fetch_food_categories(request_context=request_context, store_code=store_code)
            if not categories:
                logger.info("Whole Foods category API returned no food categories; using search fallback")
                return await self._scrape_inventory_search_fallback(page=page, timeout_error_cls=timeout_error_cls)
            logger.info(
                "Whole Foods category API categories found: count=%s categories=%s",
                len(categories),
                [label for _, label in categories],
            )
            products: list[dict[str, Any]] = []
            for index, (category_slug, category_label) in enumerate(categories):
                if index > 0 and self.request_delay_seconds > 0:
                    await asyncio.sleep(self.request_delay_seconds)
                logger.info(
                    "Whole Foods category scrape started: %s/%s category=%s slug=%s",
                    index + 1,
                    len(categories),
                    category_label,
                    category_slug,
                )
                category_products = await self._scrape_category_inventory(
                    request_context=request_context,
                    store_code=store_code,
                    category_slug=category_slug,
                    category_label=category_label,
                )
                products.extend(category_products)
                logger.info(
                    "Whole Foods category scrape finished: category=%s products=%s total_products=%s",
                    category_label,
                    len(category_products),
                    len(products),
                )
            return products
        finally:
            await request_context.dispose()

    async def _scrape_inventory_search_fallback(
        self,
        page,
        timeout_error_cls,
    ) -> list[dict[str, Any]]:
        products: list[dict[str, Any]] = []
        logger.info("Whole Foods search fallback started: queries=%s", len(self.inventory_searches))
        for index, (category, search_query) in enumerate(self.inventory_searches):
            logger.info(
                "Whole Foods search fallback query started: %s/%s category=%s query=%s",
                index + 1,
                len(self.inventory_searches),
                category,
                search_query,
            )
            query_products = await self._scrape_inventory_search_query(
                page=page,
                category=category,
                search_query=search_query,
                timeout_error_cls=timeout_error_cls,
            )
            products.extend(query_products)
            logger.info(
                "Whole Foods search fallback query finished: query=%s products=%s total_products=%s",
                search_query,
                len(query_products),
                len(products),
            )
        return products

    async def _fetch_food_categories(
        self,
        request_context,
        store_code: str,
    ) -> list[tuple[str, str]]:
        bootstrap_payload = await self._fetch_category_page_payload(
            request_context=request_context,
            store_code=store_code,
            category_slug="produce",
            limit=1,
            offset=0,
        )
        category_facet = next((facet for facet in bootstrap_payload.get("facets", []) if facet.get("slug") == "category"), None)
        if category_facet is None:
            logger.warning("Whole Foods category bootstrap did not include a category facet: store_code=%s", store_code)
            return []
        refinements = {str(refinement.get("slug") or ""): refinement for refinement in category_facet.get("refinements", [])}
        categories: list[tuple[str, str]] = []
        for category_slug, fallback_label in FOOD_CATEGORY_PRIORITY:
            refinement = refinements.get(category_slug)
            if refinement is not None:
                categories.append((category_slug, str(refinement.get("label") or fallback_label)))
        return categories

    async def _scrape_category_inventory(
        self,
        request_context,
        store_code: str,
        category_slug: str,
        category_label: str,
    ) -> list[dict[str, Any]]:
        products: list[dict[str, Any]] = []
        offset = 0
        total = None
        while True:
            logger.info(
                "Whole Foods category page request started: category=%s offset=%s limit=%s",
                category_label,
                offset,
                DEFAULT_CATEGORY_PAGE_SIZE,
            )
            payload = await self._fetch_category_page_payload(
                request_context=request_context,
                store_code=store_code,
                category_slug=category_slug,
                limit=DEFAULT_CATEGORY_PAGE_SIZE,
                offset=offset,
            )
            results = payload.get("results", [])
            if not isinstance(results, list) or not results:
                logger.info(
                    "Whole Foods category page returned no results: category=%s offset=%s",
                    category_label,
                    offset,
                )
                break
            products.extend(self._normalize_category_api_results(results=results, category_label=category_label))
            total_value = payload.get("meta", {}).get("total", {}).get("value")
            if isinstance(total_value, int):
                total = total_value
            logger.info(
                "Whole Foods category page received: category=%s offset=%s results=%s total=%s",
                category_label,
                offset,
                len(results),
                total,
            )
            offset += len(results)
            if len(results) < DEFAULT_CATEGORY_PAGE_SIZE or (total is not None and offset >= total):
                break
            if self.request_delay_seconds > 0:
                await asyncio.sleep(self.request_delay_seconds)
        return products

    async def _fetch_category_page_payload(
        self,
        request_context,
        store_code: str,
        category_slug: str,
        limit: int,
        offset: int,
    ) -> dict[str, Any]:
        url = self._build_category_api_url(store_code=store_code, category_slug=category_slug, limit=limit, offset=offset)
        last_status = None
        last_body = ""
        for attempt in range(3):
            logger.debug(
                "Whole Foods category API request: category=%s offset=%s limit=%s attempt=%s url=%s",
                category_slug,
                offset,
                limit,
                attempt + 1,
                url,
            )
            response = await request_context.get(url, timeout=60000)
            last_status = response.status
            if response.ok:
                payload = await response.json()
                if isinstance(payload, dict):
                    return payload
                break
            last_body = await response.text()
            if response.status not in {429, 500, 502, 503, 504} or attempt == 2:
                break
            logger.warning(
                "Whole Foods category API request failed; retrying: category=%s status=%s attempt=%s",
                category_slug,
                response.status,
                attempt + 1,
            )
            await asyncio.sleep(max(self.request_delay_seconds, 1.0) * (attempt + 1))
        raise ScrapeUnavailableError(f"Whole Foods category scrape failed for {category_slug} (status={last_status}, body={last_body[:200]!r})")

    def _build_category_api_url(
        self,
        store_code: str,
        category_slug: str,
        limit: int,
        offset: int,
    ) -> str:
        query = urlencode({"leafCategory": category_slug, "store": store_code, "limit": limit, "offset": offset})
        return f"{WHOLE_FOODS_BASE_URL}/api/products/category/{category_slug}?{query}"

    def _normalize_category_api_results(
        self,
        results: list[dict[str, Any]],
        category_label: str,
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for item in results:
            slug = str(item.get("slug") or "").strip()
            display_name = str(item.get("name") or "").strip()
            if not slug or not display_name:
                continue
            normalized.append(
                {
                    "display_name": display_name,
                    "brand": item.get("brand"),
                    "price": item.get("salePrice") or item.get("primePrice") or item.get("regularPrice"),
                    "currency": "USD",
                    "availability": item.get("availability"),
                    "unit": item.get("uom"),
                    "category": category_label,
                    "source_url": f"{WHOLE_FOODS_BASE_URL}/product/{slug}",
                }
            )
        return normalized

    def _extract_store_code(self, store_context: StoreContext) -> str | None:
        match = re.search(r"wf_store_(\d+)$", str(store_context.store_id or ""))
        return match.group(1) if match else None

    async def _prime_whole_foods_session(
        self,
        page,
        store_context: StoreContext,
    ) -> None:
        entrypoint_url = store_context.search_url or "https://www.wholefoodsmarket.com/stores"
        logger.debug("Whole Foods session goto: %s", entrypoint_url)
        await page.goto(entrypoint_url, wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_timeout(int(self.request_delay_seconds * 1000))

    async def _scrape_inventory_search_query(
        self,
        page,
        category: str,
        search_query: str,
        timeout_error_cls,
    ) -> list[dict[str, Any]]:
        search_url = self._build_inventory_search_url(search_query)
        logger.debug("Whole Foods search page goto: query=%s url=%s", search_query, search_url)
        await page.goto(search_url, wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_timeout(int(self.request_delay_seconds * 1000))
        try:
            await page.wait_for_selector('a[data-csa-c-type="productTile"][href*="/grocery/product/"]', timeout=15000)
        except timeout_error_cls:
            body_text = (await page.locator("body").text_content()) or ""
            if "0 results" in body_text.lower():
                logger.info("Whole Foods search query returned zero results: query=%s", search_query)
                return []
            logger.warning("Whole Foods search result selector timed out: query=%s", search_query)
        return await self._extract_search_result_cards(page=page, category=category, search_query=search_query, search_url=search_url)

    async def _extract_search_result_cards(
        self,
        page,
        category: str,
        search_query: str,
        search_url: str,
    ) -> list[dict[str, Any]]:
        results = await page.eval_on_selector_all(
            'a[data-csa-c-type="productTile"][href*="/grocery/product/"]',
            """
            (anchors, params) => {
              const { category, searchQuery, searchUrl, maxResults } = params;
              return anchors.slice(0, maxResults).map((anchor) => {
                const container = anchor.parentElement || anchor;
                const textContent = (node) => (node?.textContent || '').trim();
                const brand = textContent(anchor.querySelector('span.bds--body-2'));
                const title = textContent(anchor.querySelector('span.bds--heading-5'));
                const cardText = textContent(container);
                const priceMatches = cardText.match(/\\$\\d+(?:\\.\\d{2})?/g) || [];
                const actionNodes = Array.from(container.querySelectorAll('button, [role="button"], span')).map((node) => textContent(node)).filter(Boolean);
                return {
                  display_name: title || textContent(anchor),
                  brand: brand || null,
                  price: priceMatches[0] || null,
                  regular_price: priceMatches.length > 1 ? priceMatches[priceMatches.length - 1] : null,
                  unit: title || null,
                  availability: actionNodes.join(' ') || cardText,
                  card_text: cardText,
                  category,
                  search_query: searchQuery,
                  source_url: anchor.href || searchUrl,
                };
              });
            }
            """,
            {"category": category, "searchQuery": search_query, "searchUrl": search_url, "maxResults": self.max_results_per_search},
        )
        logger.debug("Whole Foods search cards extracted: query=%s count=%s", search_query, len(results))
        return results

    def _build_inventory_search_url(self, search_query: str) -> str:
        return f"https://www.wholefoodsmarket.com/grocery/search?k={quote_plus(search_query)}"

    async def _route_scrape_assets(self, route) -> None:
        if route.request.resource_type in {"image", "font", "media"}:
            await route.abort()
            return
        await route.continue_()

    def _is_relevant_search_result(self, product: dict[str, Any]) -> bool:
        search_query = str(product.get("search_query") or "").strip()
        if not search_query:
            return True
        haystack = canonicalize_text(f"{product.get('display_name', '')} {product.get('brand', '')}")
        tokens = [token for token in canonicalize_text(search_query).split() if token not in {"and", "or", "the"}]
        if not tokens:
            return True
        return all(token in haystack or token.rstrip("s") in haystack or f"{token}s" in haystack for token in tokens)
