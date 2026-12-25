"""Confidence-aware benchmarking statistics shared by Python tuning and Rust.

The statistical comparison mirrors the Rust ``anynpu-bench`` crate: repeated
samples, bootstrap confidence interval over median latency ratios and an
explicit minimum improvement margin. When the native library is available the
comparison runs in Rust; otherwise the identical algorithm runs in Python so
behavior is available everywhere.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence

from ._native import load_native

_DEFAULT_RESAMPLES = 2000
_DEFAULT_SEED = 1


def percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = max(0.0, min(1.0, float(fraction))) * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower]) * (1.0 - weight) + float(sorted_values[upper]) * weight


def summarize_samples(samples: Sequence[float]) -> Dict[str, Any]:
    values = [float(v) for v in samples]
    if not values:
        raise ValueError("at least one sample is required")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("samples must be finite")
    ordered = sorted(values)
    count = len(ordered)
    mean = sum(ordered) / count
    variance = (
        sum((v - mean) ** 2 for v in ordered) / (count - 1) if count > 1 else 0.0
    )
    return {
        "count": count,
        "min": ordered[0],
        "max": ordered[-1],
        "mean": mean,
        "median": percentile(ordered, 0.5),
        "p95": percentile(ordered, 0.95),
        "stddev": math.sqrt(variance),
    }


def bootstrap_median_ci(
    samples: Sequence[float],
    *,
    resamples: int = 500,
    seed: int = _DEFAULT_SEED,
    alpha: float = 0.05,
) -> Dict[str, Optional[float]]:
    values = [float(v) for v in samples]
    if len(values) < 2:
        return {"low": None, "high": None}
    rng = random.Random(int(seed))
    medians: List[float] = []
    size = len(values)
    for _ in range(max(200, int(resamples))):
        resample = sorted(rng.choice(values) for _ in range(size))
        medians.append(percentile(resample, 0.5))
    medians.sort()
    return {
        "low": percentile(medians, alpha / 2.0),
        "high": percentile(medians, 1.0 - alpha / 2.0),
    }


class _XorShift64:
    def __init__(self, seed: int) -> None:
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF
        if self.state == 0:
            self.state = 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 7
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        self.state = x & 0xFFFFFFFFFFFFFFFF
        return self.state

    def next_index(self, bound: int) -> int:
        return self.next_u64() % int(bound)


def _python_compare(
    baseline: Sequence[float],
    candidate: Sequence[float],
    min_improvement: float,
    resamples: int,
    seed: int,
) -> Dict[str, Any]:
    if not (0.0 <= min_improvement < 1.0):
        raise ValueError("min_improvement must be in [0, 1)")
    baseline_stats = summarize_samples(baseline)
    candidate_stats = summarize_samples(candidate)
    if baseline_stats["median"] <= 0.0 or candidate_stats["median"] <= 0.0:
        raise ValueError("latencies must be positive")
    speedup = baseline_stats["median"] / candidate_stats["median"]
    if len(baseline) < 2 or len(candidate) < 2:
        return {
            "baseline": baseline_stats,
            "candidate": candidate_stats,
            "speedup": speedup,
            "ci_low": speedup,
            "ci_high": speedup,
            "min_improvement": min_improvement,
            "significant": False,
            "decision": False,
            "reason": (
                "single sample per provider; repeat trials are required for a "
                "confidence decision"
            ),
        }
    iterations = max(200, int(resamples))
    rng = _XorShift64(seed)
    baseline_values = [float(v) for v in baseline]
    candidate_values = [float(v) for v in candidate]
    ratios: List[float] = []
    for _ in range(iterations):
        baseline_resample = sorted(
            baseline_values[rng.next_index(len(baseline_values))]
            for _ in range(len(baseline_values))
        )
        candidate_resample = sorted(
            candidate_values[rng.next_index(len(candidate_values))]
            for _ in range(len(candidate_values))
        )
        base_median = percentile(baseline_resample, 0.5)
        cand_median = percentile(candidate_resample, 0.5)
        if base_median > 0.0 and cand_median > 0.0:
            ratios.append(base_median / cand_median)
    ratios.sort()
    ci_low = percentile(ratios, 0.025)
    ci_high = percentile(ratios, 0.975)
    threshold = 1.0 + min_improvement
    significant = ci_low > threshold
    if significant:
        reason = (
            f"candidate is faster with 95% CI [{ci_low:.3f}, {ci_high:.3f}] "
            f"above threshold {threshold:.3f}"
        )
    elif speedup <= threshold:
        reason = (
            f"speedup {speedup:.3f} does not beat the {min_improvement * 100.0:.1f}% "
            "improvement requirement"
        )
    else:
        reason = (
            f"point estimate {speedup:.3f} beats the threshold but 95% CI "
            f"[{ci_low:.3f}, {ci_high:.3f}] overlaps it"
        )
    return {
        "baseline": baseline_stats,
        "candidate": candidate_stats,
        "speedup": speedup,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "min_improvement": min_improvement,
        "significant": significant,
        "decision": significant,
        "reason": reason,
    }


def compare_latency_samples(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    min_improvement: float = 0.05,
    resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED,
    use_native: bool = True,
) -> Dict[str, Any]:
    """Compare latency samples (lower is better) with confidence awareness.

    Returns the comparison dictionary. Uses the Rust core when available unless
    ``use_native=False`` (used by tests to verify both implementations agree).
    """
    baseline_list = [float(v) for v in baseline]
    candidate_list = [float(v) for v in candidate]
    if not baseline_list or not candidate_list:
        raise ValueError("baseline and candidate sample arrays must not be empty")
    if use_native:
        try:
            bridge = load_native()
        except Exception:
            bridge = None
        if bridge is not None:
            result = bridge.bench_compare(
                baseline_list,
                candidate_list,
                min_improvement=min_improvement,
                resamples=resamples,
                seed=seed,
            )
            if isinstance(result, dict) and result.get("ok") is True and isinstance(
                result.get("comparison"), dict
            ):
                return result["comparison"]
    return _python_compare(
        baseline_list, candidate_list, min_improvement, resamples, seed
    )
