"""Scoring, aggregation and resampling statistics for the benchmark."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Iterable

from .scenarios import normalize

CHARS_PER_TOKEN = 4.0


def score_probe(probe: dict[str, Any], documents: list[str]) -> dict[str, Any]:
    """Score one probe from the evidence contained in the retrieved documents."""
    expect = [normalize(marker) for marker in probe.get("expect", [])]
    forbid = [normalize(marker) for marker in probe.get("forbid", [])]
    normalized_docs = [normalize(document) for document in documents]
    negative = not expect

    relevant_flags = [
        any(marker in document for marker in expect) for document in normalized_docs
    ]
    found = [
        marker for marker in expect if any(marker in doc for doc in normalized_docs)
    ]
    stale_docs = [
        index
        for index, document in enumerate(normalized_docs)
        if not relevant_flags[index] and any(marker in document for marker in forbid)
    ]
    first_rank = next(
        (index + 1 for index, flag in enumerate(relevant_flags) if flag), None
    )
    injected_chars = sum(len(document) for document in documents)
    relevant_chars = sum(
        len(document) for document, flag in zip(documents, relevant_flags) if flag
    )
    complete = bool(expect) and len(found) == len(expect)
    contaminated = bool(stale_docs)
    rejected = negative and not documents

    return {
        "negative": negative,
        "has_forbid": bool(forbid),
        "success": rejected if negative else (complete and not contaminated),
        "hit": bool(found),
        "complete": complete,
        "recall": (len(found) / len(expect)) if expect else None,
        "reciprocal_rank": (1.0 / first_rank) if first_rank else 0.0,
        "contaminated": contaminated,
        "rejected": rejected,
        "returned": len(documents),
        "injected_chars": injected_chars,
        "relevant_chars": relevant_chars,
    }


def bootstrap_ci(
    values: list[float], resamples: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float] | None:
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        return None
    if len(values) == 1 or resamples <= 0:
        mean = statistics.fmean(values)
        return mean, mean
    rng = random.Random(seed)
    count = len(values)
    means = sorted(
        sum(values[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(resamples)
    )
    low_index = int(((1.0 - level) / 2.0) * resamples)
    high_index = min(resamples - 1, int((1.0 - (1.0 - level) / 2.0) * resamples))
    return means[low_index], means[high_index]


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def summarize_probes(
    results: list[dict[str, Any]], resamples: int = 2000
) -> dict[str, Any]:
    positives = [r for r in results if not r["negative"]]
    negatives = [r for r in results if r["negative"]]
    guarded = [r for r in positives if r["has_forbid"]]
    success_values = [float(r["success"]) for r in results]
    injected = sum(r["injected_chars"] for r in positives)
    relevant = sum(r["relevant_chars"] for r in positives)
    return {
        "probes": len(results),
        "positives": len(positives),
        "negatives": len(negatives),
        "success": _mean(success_values),
        "success_ci": bootstrap_ci(success_values, resamples),
        "hit_rate": _mean(float(r["hit"]) for r in positives),
        "complete_recall": _mean(float(r["complete"]) for r in positives),
        "recall": _mean(r["recall"] for r in positives),
        "mrr": _mean(r["reciprocal_rank"] for r in positives),
        "contamination": _mean(float(r["contaminated"]) for r in guarded),
        "rejection": _mean(float(r["rejected"]) for r in negatives),
        "returned": _mean(r["returned"] for r in results),
        "tokens_per_probe": _mean(
            r["injected_chars"] / CHARS_PER_TOKEN for r in results
        ),
        "context_precision": (relevant / injected) if injected else None,
        "wasted_tokens_negative": _mean(
            r["injected_chars"] / CHARS_PER_TOKEN for r in negatives
        ),
    }


def breakdown(
    results: list[dict[str, Any]], key: str, resamples: int = 0
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(result[key], []).append(result)
    return {
        name: summarize_probes(group, resamples) for name, group in sorted(groups.items())
    }


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summarize_costs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Average per-operation costs (one record per chat turn or probe)."""
    if not records:
        return {"operations": 0}
    wall = [r["wall_ms"] for r in records]
    overhead = [r["wall_ms"] - r["embed_seconds"] * 1000.0 for r in records]
    return {
        "operations": len(records),
        "embed_requests": statistics.fmean(r["embed_requests"] for r in records),
        "embed_inputs": statistics.fmean(r["embed_inputs"] for r in records),
        "embed_tokens": statistics.fmean(
            r["embed_chars"] / CHARS_PER_TOKEN for r in records
        ),
        "db_calls": statistics.fmean(r["db_calls"] for r in records),
        "wall_ms_mean": statistics.fmean(wall),
        "wall_ms_p50": percentile(wall, 0.50),
        "wall_ms_p95": percentile(wall, 0.95),
        "engine_ms_mean": statistics.fmean(overhead),
        "engine_ms_p95": percentile(overhead, 0.95),
    }


def paired_difference(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    resamples: int = 2000,
) -> dict[str, Any] | None:
    """Success-rate difference (candidate - baseline) on identical probes."""
    base = {r["uid"]: float(r["success"]) for r in baseline}
    cand = {r["uid"]: float(r["success"]) for r in candidate}
    shared = sorted(set(base) & set(cand))
    if not shared:
        return None
    diffs = [cand[uid] - base[uid] for uid in shared]
    interval = bootstrap_ci(diffs, resamples, seed=1)
    return {
        "probes": len(shared),
        "difference": statistics.fmean(diffs),
        "ci": interval,
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
        "significant": bool(interval and (interval[0] > 0 or interval[1] < 0)),
    }
