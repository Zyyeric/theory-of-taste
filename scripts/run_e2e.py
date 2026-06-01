from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from theory_of_taste import (
    BenchmarkLogger,
    CacheStore,
    ChefAgent,
    DeterministicValidator,
    FlavorDBClient,
    FlavorRAGAgent,
    IngredientAgent,
    OrchestratorAgent,
)
from theory_of_taste.llm_client import LLMClientError, LLMSettings


LOGGER = logging.getLogger("theory_of_taste.e2e")


DEFAULT_PAYLOAD = {
    "zipcode": "60614",
    "budget": 30,
    "time": "30 minutes",
    "servings": 2,
    "number_of_dishes": 1,
    "cuisine": "Japanese, Mexican",
    "available_items": "rice, soy sauce, eggs, butter",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full Theory of Taste recipe workflow."
    )
    parser.add_argument(
        "--payload",
        help="JSON request payload. If omitted, a small default payload is used.",
    )
    parser.add_argument(
        "--payload-file",
        type=Path,
        help="Path to a JSON request payload file.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/e2e"),
        help="Cache directory for Whole Foods store and inventory responses.",
    )
    parser.add_argument(
        "--flavordb-cache-dir",
        type=Path,
        default=Path(".cache/flavordb"),
        help="Cache directory for FlavorDB entity responses.",
    )
    parser.add_argument(
        "--freshness-window-minutes",
        type=int,
        default=60,
        help="Reuse Whole Foods inventory cache if it is this fresh.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum chef regeneration attempts after validation failures.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log verbosity for workflow progress.",
    )
    return parser.parse_args()


def load_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.payload and args.payload_file:
        raise SystemExit("Use either --payload or --payload-file, not both.")
    if args.payload_file:
        return json.loads(args.payload_file.read_text(encoding="utf-8"))
    if args.payload:
        return json.loads(args.payload)
    return dict(DEFAULT_PAYLOAD)


def count_payload_items(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len([item for item in value.split(",") if item.strip()])
    try:
        return len(value)
    except TypeError:
        return 1


def configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name.upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )


async def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    LOGGER.info("Starting Theory of Taste E2E workflow")
    payload = load_payload(args)
    LOGGER.info(
        "Payload loaded: zipcode=%s servings=%s dishes=%s cuisine=%s budget=%s time=%s available_items_count=%s",
        payload.get("zipcode") or payload.get("zip_code") or payload.get("zip") or payload.get("address"),
        payload.get("servings") or payload.get("serving"),
        payload.get("number_of_dishes") or payload.get("num_dishes") or payload.get("dish_count") or payload.get("dishes"),
        payload.get("cuisine") or payload.get("cuisines") or payload.get("cuisine_types"),
        payload.get("budget") or payload.get("budget_usd"),
        payload.get("time") or payload.get("max_time") or payload.get("max_cook_time_minutes"),
        count_payload_items(
            payload.get("available_items")
            or payload.get("available_ingredients")
            or payload.get("pantry_items")
        ),
    )
    llm_settings = LLMSettings.load(project_root=PROJECT_ROOT)
    LOGGER.info(
        "LLM settings: provider=%s chef_model=%s orchestrator_model=%s env_file=%s openai_key_present=%s",
        llm_settings.provider,
        llm_settings.chef_model,
        llm_settings.orchestrator_model,
        llm_settings.env_path,
        bool(llm_settings.openai_api_key),
    )
    LOGGER.info(
        "Cache settings: whole_foods_cache=%s flavordb_cache=%s freshness_window_minutes=%s",
        args.cache_dir,
        args.flavordb_cache_dir,
        args.freshness_window_minutes,
    )
    try:
        benchmark_logger = BenchmarkLogger()
        LOGGER.info("Constructing FlavorDB client and workflow agents")
        flavor_db_client = FlavorDBClient(cache_dir=args.flavordb_cache_dir)
        orchestrator = OrchestratorAgent(
            ingredient_agent=IngredientAgent(
                cache_store=CacheStore(args.cache_dir),
                benchmark_logger=benchmark_logger,
            ),
            chef_agent=ChefAgent(),
            flavor_rag_agent=FlavorRAGAgent(flavor_db_client=flavor_db_client),
            deterministic_validator=DeterministicValidator(),
            benchmark_logger=benchmark_logger,
            max_attempts=args.max_attempts,
            freshness_window_minutes=args.freshness_window_minutes,
        )
        LOGGER.info("Calling orchestrator.generate_recipe with max_attempts=%s", args.max_attempts)
        result = await orchestrator.generate_recipe(payload)
    except LLMClientError as exc:
        LOGGER.error("E2E workflow stopped because an LLM request failed: %s", exc)
        raise SystemExit(1) from None
    LOGGER.info("E2E workflow completed")
    print(json.dumps(result, indent=2))
    print("\nBenchmark snapshot:")
    print(json.dumps(orchestrator.benchmark_logger.last_snapshot, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
