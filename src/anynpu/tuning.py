"""Empirical benchmarking and auto-tuning.

The fastest execution provider is not always the NPU: tiny models on a fast
CPU can beat an NPU once transfer/launch overhead is included, and some models
contain ops an NPU EP cannot take. AnyNPU's answer is to measure instead of
guess:

* ``bench`` runs a model on every usable provider and reports parity + latency.
* ``tune`` does the same, picks the fastest provider whose outputs match the
  CPU reference within tolerance, and records the winner in
  ``~/.anynpu/tuning.json``. Later ``run`` calls prefer that winner.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import __version__ as ANYNPU_VERSION
from .bundle import bundle_display_name
from .driver import NPUDriver, benchmark_candidate, select_candidates_for_bench
from .errors import NoProviderAvailableError, ProviderUnavailableError
from .feeds import make_random_feeds
from .models import NPU, BenchmarkResult, ParityResult, ProviderSpec
from .providers import get_provider, resolve_provider_id
from .runtime import Candidate, create_session_bundle, provider_availability
from .utils import (
    atomic_write_json,
    model_fingerprint,
    read_json,
    truncate,
    tuning_cache_path,
)

CACHE_VERSION = 1


@dataclass
class TuningOutcome:
    """Result of a tune run, including every measured candidate."""

    key: str
    model_hash: str
    mode: str
    results: List[BenchmarkResult] = field(default_factory=list)
    baseline_provider_id: str = "cpu"
    cache_path: Optional[Path] = None
    cache_written: bool = False
    cache_error: str = ""
    selected_provider_id: Optional[str] = None

    @property
    def selected(self) -> Optional[BenchmarkResult]:
        for result in self.results:
            if result.selected:
                return result
        return None

    @property
    def speedup_vs_cpu(self) -> Optional[float]:
        selected = self.selected
        baseline = next((r for r in self.results if r.provider_id == self.baseline_provider_id), None)
        if selected is None or baseline is None or not selected.mean_ms or not baseline.mean_ms:
            return None
        return baseline.mean_ms / selected.mean_ms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "model_hash": self.model_hash,
            "mode": self.mode,
            "selected_provider_id": self.selected_provider_id,
            "baseline_provider_id": self.baseline_provider_id,
            "speedup_vs_cpu": None
            if self.speedup_vs_cpu is None
            else round(self.speedup_vs_cpu, 3),
            "cache_path": None if self.cache_path is None else str(self.cache_path),
            "cache_written": self.cache_written,
            "cache_error": self.cache_error,
            "results": [r.to_dict() for r in self.results],
        }


def _cpu_candidate(driver: NPUDriver) -> Optional[Candidate]:
    spec = get_provider("cpu")
    if spec is None:
        return None
    avail = provider_availability(driver.runtime, spec, driver.hardware)
    if not avail.available:
        return None
    return Candidate(spec, avail, spec.priority, "not-applicable")


def tuning_key(driver: NPUDriver, model_hash: str, mode: str) -> str:
    return f"{model_hash}:{driver.hardware.slug}:{mode}:ort-{driver.runtime.ort_version}"


def _unavailable_result(spec: ProviderSpec, reason: str) -> BenchmarkResult:
    return BenchmarkResult(
        provider_id=spec.id,
        provider_name=spec.name,
        tier=spec.tier,
        error=truncate(reason, 500),
    )


def _prepare_reference(
    driver: NPUDriver,
    model: Any,
    mode: str,
    cache_dir: Optional[Path],
    seed: int,
    batch_size: Optional[int],
) -> Tuple[Optional[Candidate], Optional[Any], Dict[str, np.ndarray], List[np.ndarray], float, str]:
    """Create the CPU reference session, shared feeds and reference outputs."""
    cpu = _cpu_candidate(driver)
    if cpu is None:
        return None, None, {}, [], 0.0, "CPUExecutionProvider is not available in ONNX Runtime."
    started = time.perf_counter()
    try:
        bundle = create_session_bundle(driver.runtime, cpu, model, mode=mode, cache_dir=cache_dir)
        feeds = make_random_feeds(bundle, seed=seed, batch_size=batch_size)
        outputs = list(bundle.session.run(None, feeds))
    except Exception as exc:
        return cpu, None, {}, [], 0.0, truncate(str(exc), 600)
    load_ms = (time.perf_counter() - started) * 1000.0
    return cpu, bundle, feeds, outputs, load_ms, ""


def _evaluate_candidates(
    driver: NPUDriver,
    model: Any,
    primary: Sequence[Candidate],
    mode: str,
    cache_dir: Optional[Path],
    provider_options: Optional[Dict[str, Any]],
    runs: int,
    warmup: int,
    atol: float,
    rtol: float,
    seed: int,
    batch_size: Optional[int],
    include_cpu_baseline: bool = True,
) -> Tuple[List[BenchmarkResult], str]:
    """Benchmark primary candidates plus a CPU baseline.

    Returns (results, reference_error). Each BenchmarkResult is in the same
    order as ``primary``; the CPU baseline, if appended, comes last.
    """
    cpu, cpu_bundle, feeds, reference_outputs, cpu_load_ms, error = _prepare_reference(
        driver, model, mode, cache_dir, seed, batch_size
    )
    if error or cpu_bundle is None:
        return [], error or "could not run the CPU reference session"

    results: List[BenchmarkResult] = []
    cpu_done = False
    for candidate in primary:
        if candidate.id == "cpu" and candidate is not None:
            result = driver.benchmark_bundle(cpu_bundle, feeds=feeds, warmup=warmup, runs=runs, load_ms=cpu_load_ms)
            result.provider_name = candidate.spec.name
            result.tier = candidate.spec.tier
            result.parity = ParityResult(ok=True, max_abs_diff=0.0, max_rel_diff=0.0, atol=atol, rtol=rtol)
            results.append(result)
            cpu_done = True
            continue
        result = benchmark_candidate(
            driver,
            model,
            candidate,
            feeds=feeds,
            runs=runs,
            warmup=warmup,
            mode=mode,
            cache_dir=cache_dir,
            provider_options=provider_options,
            reference_outputs=reference_outputs,
            atol=atol,
            rtol=rtol,
        )
        results.append(result)
    if include_cpu_baseline and not cpu_done and cpu is not None:
        baseline = driver.benchmark_bundle(cpu_bundle, feeds=feeds, warmup=warmup, runs=runs, load_ms=cpu_load_ms)
        baseline.provider_name = cpu.spec.name
        baseline.tier = cpu.spec.tier
        baseline.parity = ParityResult(ok=True, max_abs_diff=0.0, max_rel_diff=0.0, atol=atol, rtol=rtol)
        results.append(baseline)
    return results, ""


def _resolve_primary(
    driver: NPUDriver, provider: Optional[str], strict_npu: bool
) -> List[Candidate]:
    if provider and strict_npu:
        resolved = resolve_provider_id(provider)
        spec = get_provider(resolved or "")
        if spec is not None and spec.tier != NPU:
            raise ProviderUnavailableError(
                f"Provider {spec.id!r} is tier {spec.tier!r}; strict NPU mode needs an NPU provider "
                "(coreml, qnn, openvino, vitisai or nnapi)."
            )
    candidates = select_candidates_for_bench(driver, provider=provider, strict_npu=strict_npu)
    if provider and not candidates:
        avail = driver.availability(provider)
        message = f"Provider {avail.provider_id!r} is not available: {avail.reason}"
        if avail.install_hint:
            message += f"\nInstall hint: {avail.install_hint}"
        raise ProviderUnavailableError(message)
    return [c for c in candidates if c.id != "cpu"] if strict_npu else candidates


def benchmark_model(
    driver: NPUDriver,
    model: Any,
    provider: Optional[str] = None,
    strict_npu: bool = False,
    mode: str = "latency",
    cache_dir: Optional[Path] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    runs: int = 20,
    warmup: int = 5,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    seed: int = 0,
    batch_size: Optional[int] = None,
) -> List[BenchmarkResult]:
    """Benchmark usable providers on one model (all tiers, plus CPU baseline)."""
    primary = _resolve_primary(driver, provider, strict_npu)
    if not primary:
        if strict_npu:
            raise NoProviderAvailableError(
                "No NPU execution provider is available to benchmark. Run `anynpu doctor` for install hints."
            )
        raise NoProviderAvailableError("No execution provider is available to benchmark.")
    results, error = _evaluate_candidates(
        driver,
        model,
        primary,
        mode=mode,
        cache_dir=cache_dir,
        provider_options=provider_options,
        runs=runs,
        warmup=warmup,
        atol=atol,
        rtol=rtol,
        seed=seed,
        batch_size=batch_size,
        include_cpu_baseline=True,
    )
    if error:
        raise NoProviderAvailableError(f"Could not benchmark {model}: {error}")
    return results


def _is_eligible(result: BenchmarkResult) -> bool:
    return result.ok and (result.parity is None or result.parity.ok)


def tune_model(
    driver: NPUDriver,
    model: Any,
    provider: Optional[str] = None,
    strict_npu: bool = False,
    mode: str = "latency",
    cache_dir: Optional[Path] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    runs: int = 10,
    warmup: int = 3,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    seed: int = 0,
    batch_size: Optional[int] = None,
    cache_path: Optional[Path] = None,
    write_cache: bool = True,
) -> TuningOutcome:
    """Benchmark candidates, choose the fastest correct one and cache it.

    Selection only considers the primary candidates. A CPU baseline is always
    measured for comparison, and is included as a selectable candidate for
    automatic tuning (``provider=None``).
    """
    primary = _resolve_primary(driver, provider, strict_npu)
    if not primary:
        if strict_npu:
            raise NoProviderAvailableError(
                "No NPU execution provider is available to tune. Run `anynpu doctor` for install hints."
            )
        raise NoProviderAvailableError("No execution provider is available to tune.")

    model_hash = model_fingerprint(model)
    key = tuning_key(driver, model_hash, mode)
    results, error = _evaluate_candidates(
        driver,
        model,
        primary,
        mode=mode,
        cache_dir=cache_dir,
        provider_options=provider_options,
        runs=runs,
        warmup=warmup,
        atol=atol,
        rtol=rtol,
        seed=seed,
        batch_size=batch_size,
        include_cpu_baseline=True,
    )
    if error:
        raise NoProviderAvailableError(f"Could not tune {model}: {error}")

    # Only results from primary candidates may be selected.
    primary_ids = [c.id for c in primary]
    eligible = [r for r in results if r.provider_id in primary_ids and _is_eligible(r)]
    selected = (
        min(eligible, key=lambda r: r.mean_ms if r.mean_ms is not None else float("inf"))
        if eligible
        else None
    )
    if selected is not None:
        selected.selected = True

    outcome = TuningOutcome(
        key=key,
        model_hash=model_hash,
        mode=mode,
        results=results,
        baseline_provider_id="cpu",
        selected_provider_id=selected.provider_id if selected else None,
    )
    if selected is not None and write_cache:
        path = cache_path or tuning_cache_path()
        outcome.cache_path = path
        entry = {
            "key": key,
            "model_hash": model_hash,
            "model_name": bundle_display_name(model),
            "provider_id": selected.provider_id,            "provider_name": selected.provider_name,
            "tier": selected.tier,
            "mode": mode,
            "mean_ms": round(selected.mean_ms, 4) if selected.mean_ms is not None else None,
            "speedup_vs_cpu": None if outcome.speedup_vs_cpu is None else round(outcome.speedup_vs_cpu, 3),
            "platform": driver.hardware.slug,
            "ort_version": driver.runtime.ort_version,
            "anynpu_version": ANYNPU_VERSION,
            "runs": runs,
            "warmup": warmup,
            "atol": atol,
            "rtol": rtol,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "results": [r.to_dict() for r in results],
        }
        try:
            cache = read_json(path, default=None)
            if not isinstance(cache, dict) or cache.get("version") != CACHE_VERSION:
                cache = {"version": CACHE_VERSION, "entries": {}}
            entries = cache.setdefault("entries", {})
            if not isinstance(entries, dict):
                entries = {}
                cache["entries"] = entries
            entries[key] = entry
            atomic_write_json(path, cache)
            outcome.cache_written = True
        except Exception as exc:
            outcome.cache_error = truncate(str(exc), 400)
    return outcome


def load_tuning_cache(cache_path: Optional[Path] = None) -> Dict[str, Any]:
    path = cache_path or tuning_cache_path()
    data = read_json(path, default=None)
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return {"version": CACHE_VERSION, "entries": {}}
    if not isinstance(data.get("entries"), dict):
        return {"version": CACHE_VERSION, "entries": {}}
    return data


def lookup_tuned_provider_for_hash(
    driver: NPUDriver,
    model_hash: str,
    mode: str = "latency",
    cache_path: Optional[Path] = None,
) -> Optional[str]:
    """Return the cached provider id for an already-computed model hash."""
    key = tuning_key(driver, model_hash, mode)
    cache = load_tuning_cache(cache_path)
    entry = cache.get("entries", {}).get(key)
    if not isinstance(entry, dict):
        return None
    provider_id = entry.get("provider_id")
    if not isinstance(provider_id, str):
        return None
    spec = get_provider(provider_id)
    if spec is None:
        return None
    avail = provider_availability(driver.runtime, spec, driver.hardware)
    if not avail.available:
        return None
    return provider_id


def lookup_tuned_provider(
    driver: NPUDriver,
    model: Any,
    mode: str = "latency",
    cache_path: Optional[Path] = None,
) -> Optional[str]:
    """Return the cached provider id for this model/machine/mode, if usable."""
    try:
        model_hash = model_fingerprint(model)
    except OSError:
        return None
    return lookup_tuned_provider_for_hash(driver, model_hash, mode=mode, cache_path=cache_path)


def clear_tuning_cache(cache_path: Optional[Path] = None) -> None:
    path = cache_path or tuning_cache_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
