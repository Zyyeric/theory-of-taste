from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from .models import CachedInventory, CachedStoreResolution, IngredientRecord


class CacheStore:
    def __init__(self, cache_dir: str | Path = ".cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def build_inventory_cache_key(self, store_id: str) -> str:
        return f"whole_foods_inventory:{store_id}"

    def build_store_resolution_cache_key(self, zipcode: str) -> str:
        return f"whole_foods_store_resolution:{zipcode}"

    def _cache_path(self, cache_key: str) -> Path:
        filename = cache_key.replace(":", "__") + ".json"
        return self.cache_dir / filename

    def read_inventory(self, store_id: str) -> CachedInventory | None:
        path = self._cache_path(self.build_inventory_cache_key(store_id))
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CachedInventory.from_dict(payload)

    def write_inventory(
        self,
        store_id: str,
        store_name: str | None,
        zipcode: str,
        ingredients: list[IngredientRecord],
        scraped_at: datetime,
        search_url: str | None = None,
    ) -> None:
        path = self._cache_path(self.build_inventory_cache_key(store_id))
        cached_inventory = CachedInventory(
            store_id=store_id,
            store_name=store_name,
            zipcode=zipcode,
            scraped_at=scraped_at,
            ingredients=ingredients,
            search_url=search_url,
        )
        path.write_text(json.dumps(cached_inventory.to_dict(), indent=2), encoding="utf-8")

    def read_store_resolution(self, zipcode: str) -> CachedStoreResolution | None:
        path = self._cache_path(self.build_store_resolution_cache_key(zipcode))
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CachedStoreResolution.from_dict(payload)

    def write_store_resolution(
        self,
        *,
        zipcode: str,
        store_name: str | None,
        store_id: str | None,
        search_url: str | None,
        resolved_at: datetime,
    ) -> None:
        path = self._cache_path(self.build_store_resolution_cache_key(zipcode))
        cached_resolution = CachedStoreResolution(
            zipcode=zipcode,
            store_name=store_name,
            store_id=store_id,
            search_url=search_url,
            resolved_at=resolved_at,
        )
        path.write_text(json.dumps(cached_resolution.to_dict(), indent=2), encoding="utf-8")
