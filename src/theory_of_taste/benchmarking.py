from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

from .models import FlavorContext, RevisedRecipe, ValidationReport


class BenchmarkLogger:
    def __init__(self) -> None:
        self._counters: dict[str, float] = defaultdict(float)
        self._latencies: dict[str, list[float]] = defaultdict(list)
        self._last_snapshot: dict[str, object] = {}

    def record_latency(self, component: str, seconds: float) -> None:
        self._latencies[component].append(round(seconds, 6))

    def record_validation(self, report: ValidationReport) -> None:
        self._counters["validation_attempts"] += 1
        if report.passed:
            self._counters["validation_passes"] += 1
        if not any(v.type == "unavailable_required_ingredient" for v in report.violations):
            self._counters["ingredient_availability_passes"] += 1
        if any(v.type == "unsupported_flavor_claim" for v in report.violations):
            self._counters["unsupported_flavor_claim_violations"] += 1

    def record_flavor_coverage(
        self,
        recipe: RevisedRecipe,
        flavor_context: FlavorContext,
    ) -> None:
        supported_pairs = {
            tuple(sorted(record.pair))
            for record in flavor_context.flavor_context
            if record.status != "missing_flavor_data"
        }
        cited_pairs = {
            tuple(sorted(evidence.pair))
            for dish in recipe.dishes
            for evidence in dish.flavor.evidence
        }
        self._counters["supported_flavor_pairs"] += len(supported_pairs)
        self._counters["cited_flavor_pairs"] += len(cited_pairs.intersection(supported_pairs))

    def record_scrape_attempt(self) -> None:
        self._counters["scrape_attempts"] += 1

    def record_scrape_failure(self) -> None:
        self._counters["scrape_failures"] += 1

    def set_regeneration_count(self, count: int) -> None:
        self._counters["regeneration_count"] = float(count)

    def snapshot(self) -> dict[str, object]:
        validation_attempts = self._counters["validation_attempts"]
        scrape_attempts = self._counters["scrape_attempts"]
        supported_flavor_pairs = self._counters["supported_flavor_pairs"]
        snapshot = {
            "constraint_pass_rate": (
                self._counters["validation_passes"] / validation_attempts
                if validation_attempts
                else 0.0
            ),
            "ingredient_availability_pass_rate": (
                self._counters["ingredient_availability_passes"] / validation_attempts
                if validation_attempts
                else 0.0
            ),
            "flavor_evidence_coverage": (
                self._counters["cited_flavor_pairs"] / supported_flavor_pairs
                if supported_flavor_pairs
                else 0.0
            ),
            "unsupported_flavor_claim_rate": (
                self._counters["unsupported_flavor_claim_violations"] / validation_attempts
                if validation_attempts
                else 0.0
            ),
            "regeneration_count": int(self._counters["regeneration_count"]),
            "ingredient_agent_scrape_failure_rate": (
                self._counters["scrape_failures"] / scrape_attempts
                if scrape_attempts
                else 0.0
            ),
            "latency_by_component": {
                component: list(values)
                for component, values in deepcopy(self._latencies).items()
            },
        }
        self._last_snapshot = snapshot
        return snapshot

    @property
    def last_snapshot(self) -> dict[str, object]:
        return deepcopy(self._last_snapshot)
