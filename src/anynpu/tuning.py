"""Workload-aware benchmarking, confidence-based auto-tuning and caching.

Instead of simplified model-only keys and a single fastest-mean pick, tuning:

* records workload dimensions (model hash/architecture, backend, hardware,
  driver/firmware, runtime versions, batch size, sequence lengths, dtype,
  quantization, concurrency, power state),
* runs repeated trials with warm-up and parity validation against a CPU
  reference,
* compares candidates to the CPU baseline with bootstrap confidence intervals
  and a minimum improvement margin (never selecting on a single measurement),
* invalidates cached profiles when hardware/runtime/workload dimensions change,
* counts acceleration only as execution-verified when explicitly profiled with
  :mod:`anynpu.profiling` (availability is not execution proof).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import __version__ as ANYNPU_VERSION
from .bench_stats import compare_latency_samples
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
from .workload import (
    WorkloadDimensions,
    build_workload_dimensions,
    driver_system_fingerprint,
    measured_workload_from_bundle,
)

CACHE_VERSION = 1
DEFAULT_TRIALS = 3
DEFAULT_MIN_IMPROVEMENT = 0.05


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
    workload: Optional[Dict[str, Any]] = None
    selection: Optional[Dict[str, Any]] = None
    trials: int = 1
    execution_verified: bool = False

    @property
    def selected(self) -> Optional[BenchmarkResult]:
        for result in self.results:
            if result.selected:
                return result
        return None

    @property
    def speedup_vs_cpu(self) -> Optional[float]:
        selected = self.selected
        baseline = next(
            (r for r in self.results if r.provider_id == self.baseline_provider_id), None
        )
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
            "trials": self.trials,
            "workload": self.workload,
            "selection": self.selection,
            "execution_verified": self.execution_verified,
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


def tuning_key(
    driver: NPUDriver,
    model_hash: str,
    mode: str,
    workload: Optional[Any] = None,
) -> str:
    """Return the durable tuning key.

    Without ``workload`` the legacy base key is returned (used by older tests
    and callers); tuning itself always passes a :class:`WorkloadDimensions` so
    the key includes architecture, hardware, runtime/driver/firmware versions,
    batch/sequence shape, dtype, quantization, concurrency and power state.
    """
    if workload is None:
        return f"{model_hash}:{driver.hardware.slug}:{mode}:ort-{driver.runtime.ort_version}"
    if isinstance(workload, WorkloadDimensions):
        return workload.cache_key(mode)
    if isinstance(workload, dict):
        return WorkloadDimensions.from_dict(workload).cache_key(mode)
    if hasattr(workload, "cache_key"):
        return str(workload.cache_key(mode))
    raise ValueError("workload must be WorkloadDimensions, a dict, or have cache_key()")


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
    trials: int = DEFAULT_TRIALS,
) -> Tuple[List[BenchmarkResult], str, Dict[str, Any]]:
    """Benchmark primary candidates plus a CPU baseline.

    Returns ``(results, reference_error, measured_workload)``.
    """
    cpu, cpu_bundle, feeds, reference_outputs, cpu_load_ms, error = _prepare_reference(
        driver, model, mode, cache_dir, seed, batch_size
    )
    if error or cpu_bundle is None:
        return [], error or "could not run the CPU reference session", {}
    measured = measured_workload_from_bundle(cpu_bundle, batch_size=batch_size)
    results: List[BenchmarkResult] = []
    cpu_done = False
    for candidate in primary:
        if candidate.id == "cpu" and candidate is not None:
            result = driver.benchmark_bundle(
                cpu_bundle,
                feeds=feeds,
                warmup=warmup,
                runs=runs,
                load_ms=cpu_load_ms,
                trials=trials,
            )
            result.provider_name = candidate.spec.name
            result.tier = candidate.spec.tier
            result.parity = ParityResult(
                ok=True, max_abs_diff=0.0, max_rel_diff=0.0, atol=atol, rtol=rtol
            )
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
            trials=trials,
        )
        results.append(result)
    if include_cpu_baseline and not cpu_done and cpu is not None:
        baseline = driver.benchmark_bundle(
            cpu_bundle,
            feeds=feeds,
            warmup=warmup,
            runs=runs,
            load_ms=cpu_load_ms,
            trials=trials,
        )
        baseline.provider_name = cpu.spec.name
        baseline.tier = cpu.spec.tier
        baseline.parity = ParityResult(
            ok=True, max_abs_diff=0.0, max_rel_diff=0.0, atol=atol, rtol=rtol
        )
        results.append(baseline)
    return results, "", measured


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


def _validate_trial_params(runs: int, warmup: int, trials: int) -> None:
    if int(runs) < 1:
        raise ValueError("runs must be at least 1")
    if int(warmup) < 0:
        raise ValueError("warmup must not be negative")
    if int(trials) < 1:
        raise ValueError("trials must be at least 1")


def _attach_workload(
    results: Sequence[BenchmarkResult], workload: WorkloadDimensions
) -> None:
    payload = workload.to_dict()
    for result in results:
        result.workload = dict(payload)
        result.power_state = workload.power_state


def _is_eligible(result: BenchmarkResult) -> bool:
    return result.ok and (result.parity is None or result.parity.ok)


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
    trials: int = DEFAULT_TRIALS,
    concurrency: int = 1,
    input_sequence_length: Optional[int] = None,
    output_sequence_length: Optional[int] = None,
    dtype: Optional[str] = None,
    quantization: Optional[str] = None,
    power_state: Optional[str] = None,
) -> List[BenchmarkResult]:
    """Benchmark usable providers with repeated trials and workload dimensions."""
    _validate_trial_params(runs, warmup, trials)
    if int(concurrency) < 1:
        raise ValueError("concurrency must be at least 1")
    primary = _resolve_primary(driver, provider, strict_npu)
    if not primary:
        if strict_npu:
            raise NoProviderAvailableError(
                "No NPU execution provider is available to benchmark. Run `anynpu doctor` for install hints."
            )
        raise NoProviderAvailableError("No execution provider is available to benchmark.")
    workload = build_workload_dimensions(
        driver,
        model,
        batch_size=batch_size,
        input_sequence_length=input_sequence_length,
        output_sequence_length=output_sequence_length,
        dtype=dtype,
        quantization=quantization,
        concurrency=concurrency,
        power_state=power_state,
    )
    results, error, _measured = _evaluate_candidates(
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
        trials=trials,
    )
    if error:
        raise NoProviderAvailableError(f"Could not benchmark {model}: {error}")
    _attach_workload(results, workload)
    return results


def _select_with_confidence(
    driver: NPUDriver,
    results: Sequence[BenchmarkResult],
    primary_ids: Sequence[str],
    *,
    baseline_provider_id: str = "cpu",
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
) -> Tuple[Optional[BenchmarkResult], Dict[str, Any]]:
    """Choose the fastest eligible primary only with confidence-aware evidence."""
    eligible_primary = [
        r for r in results if r.provider_id in primary_ids and _is_eligible(r)
    ]
    selection: Dict[str, Any] = {
        "method": "none",
        "baseline_provider_id": baseline_provider_id,
        "min_improvement": min_improvement,
        "confidence": {},
        "reason": "",
        "execution_verified": False,
        "execution_note": (
            "Benchmark timing does not verify per-operation device placement; "
            "run `anynpu profile` for NPU_FULL/GPU_FULL/CPU_FULL/HYBRID/FALLBACK."
        ),
    }
    if not eligible_primary:
        selection["reason"] = "no eligible primary provider passed parity and execution"
        return None, selection
    if len(eligible_primary) == 1:
        selected = eligible_primary[0]
        selection.update(
            {
                "method": "only_eligible_primary",
                "reason": f"{selected.provider_id} is the only eligible primary provider",
            }
        )
        return selected, selection
    baseline = next(
        (r for r in results if r.provider_id == baseline_provider_id and _is_eligible(r)),
        None,
    )
    comparisons: Dict[str, Any] = {}
    significant: List[BenchmarkResult] = []
    for candidate in eligible_primary:
        if candidate.provider_id == baseline_provider_id or baseline is None:
            continue
        base_samples = list(baseline.samples_ms or [])
        cand_samples = list(candidate.samples_ms or [])
        if len(base_samples) < 2 or len(cand_samples) < 2:
            comparisons[candidate.provider_id] = {
                "significant": False,
                "reason": "fewer than two samples per provider",
            }
            continue
        try:
            comparison = compare_latency_samples(
                base_samples,
                cand_samples,
                min_improvement=min_improvement,
                resamples=2000,
                seed=1,
            )
        except Exception as exc:  # pragma: no cover - defensive
            comparisons[candidate.provider_id] = {
                "significant": False,
                "reason": f"comparison failed: {truncate(str(exc), 160)}",
            }
            continue
        comparisons[candidate.provider_id] = {
            "speedup": round(float(comparison["speedup"]), 4),
            "ci_low": round(float(comparison["ci_low"]), 4),
            "ci_high": round(float(comparison["ci_high"]), 4),
            "significant": bool(comparison["significant"]),
            "reason": comparison["reason"],
        }
        if comparison["significant"]:
            significant.append(candidate)
    selection["confidence"] = comparisons
    if significant:
        selected = min(
            significant,
            key=lambda r: r.median_ms if r.median_ms is not None else float("inf"),
        )
        selection.update(
            {
                "method": "confidence_bootstrap_significant",
                "reason": (
                    f"{selected.provider_id} is statistically faster than the "
                    f"{baseline_provider_id} baseline by >{min_improvement * 100:.1f}% "
                    "(95% bootstrap CI)"
                ),
            }
        )
        return selected, selection
    cpu_eligible = next(
        (
            r
            for r in eligible_primary
            if r.provider_id == baseline_provider_id
        ),
        None,
    )
    if cpu_eligible is not None:
        selection.update(
            {
                "method": "fallback_cpu_no_significant_improvement",
                "reason": (
                    f"no accelerator beat the {baseline_provider_id} baseline with "
                    f"95% bootstrap confidence by >{min_improvement * 100:.1f}%; "
                    "baseline stays selected"
                ),
            }
        )
        return cpu_eligible, selection
    selected = min(
        eligible_primary,
        key=lambda r: r.median_ms if r.median_ms is not None else float("inf"),
    )
    selection.update(
        {
            "method": "fastest_primary_no_cpu_baseline",
            "reason": (
                f"{selected.provider_id} is the fastest eligible primary; no CPU "
                "baseline was selectable for confidence comparison"
            ),
        }
    )
    return selected, selection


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
    trials: int = DEFAULT_TRIALS,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    concurrency: int = 1,
    input_sequence_length: Optional[int] = None,
    output_sequence_length: Optional[int] = None,
    dtype: Optional[str] = None,
    quantization: Optional[str] = None,
    power_state: Optional[str] = None,
) -> TuningOutcome:
    """Benchmark candidates, select with confidence evidence and cache the profile."""
    _validate_trial_params(runs, warmup, trials)
    if int(concurrency) < 1:
        raise ValueError("concurrency must be at least 1")
    if not (0.0 <= float(min_improvement) < 1.0):
        raise ValueError("min_improvement must be in [0, 1)")
    primary = _resolve_primary(driver, provider, strict_npu)
    if not primary:
        if strict_npu:
            raise NoProviderAvailableError(
                "No NPU execution provider is available to tune. Run `anynpu doctor` for install hints."
            )
        raise NoProviderAvailableError("No execution provider is available to tune.")

    model_hash = model_fingerprint(model)
    workload = build_workload_dimensions(
        driver,
        model,
        model_hash=model_hash,
        batch_size=batch_size,
        input_sequence_length=input_sequence_length,
        output_sequence_length=output_sequence_length,
        dtype=dtype,
        quantization=quantization,
        concurrency=concurrency,
        power_state=power_state,
    )
    fingerprint = driver_system_fingerprint(driver)
    key = tuning_key(driver, model_hash, mode, workload=workload)
    results, error, measured = _evaluate_candidates(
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
        trials=trials,
    )
    if error:
        raise NoProviderAvailableError(f"Could not tune {model}: {error}")
    _attach_workload(results, workload)

    primary_ids = [c.id for c in primary]
    selected, selection = _select_with_confidence(
        driver,
        results,
        primary_ids,
        baseline_provider_id="cpu",
        min_improvement=min_improvement,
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
        workload=workload.to_dict(),
        selection=selection,
        trials=int(trials),
        execution_verified=False,
    )
    if selected is not None and write_cache:
        path = cache_path or tuning_cache_path()
        outcome.cache_path = path
        entry = {
            "key": key,
            "model_hash": model_hash,
            "model_name": bundle_display_name(model),
            "provider_id": selected.provider_id,
            "provider_name": selected.provider_name,
            "tier": selected.tier,
            "mode": mode,
            "mean_ms": round(selected.mean_ms, 4) if selected.mean_ms is not None else None,
            "median_ms": round(selected.median_ms, 4) if selected.median_ms is not None else None,
            "speedup_vs_cpu": None
            if outcome.speedup_vs_cpu is None
            else round(outcome.speedup_vs_cpu, 3),
            "platform": driver.hardware.slug,
            "ort_version": driver.runtime.ort_version,
            "anynpu_version": ANYNPU_VERSION,
            "runs": runs,
            "warmup": warmup,
            "trials": int(trials),
            "min_improvement": float(min_improvement),
            "atol": atol,
            "rtol": rtol,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "workload": workload.to_dict(),
            "system_fingerprint": fingerprint,
            "measured_workload": measured,
            "selection": selection,
            "execution_verified": False,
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


def _entry_provider_available(driver: NPUDriver, entry: Dict[str, Any]) -> Optional[str]:
    provider_id = entry.get("provider_id")
    if not isinstance(provider_id, str) or not provider_id:
        return None
    spec = get_provider(provider_id)
    if spec is None:
        return None
    avail = provider_availability(driver.runtime, spec, driver.hardware)
    if not avail.available:
        return None
    return provider_id


def lookup_tuned_provider_for_hash(
    driver: NPUDriver,
    model_hash: str,
    mode: str = "latency",
    cache_path: Optional[Path] = None,
    workload: Optional[Any] = None,
) -> Optional[str]:
    """Return the cached provider id for an already-computed model hash.

    With ``workload`` the exact workload-aware profile is required and its
    stored dimensions/fingerprint must match the current system. Without it
    (legacy/server callers that only have a hash), entries for this model hash
    and mode whose system fingerprint matches the current machine/runtime are
    considered and the most recently updated valid provider wins.
    """
    cache = load_tuning_cache(cache_path)
    entries = cache.get("entries", {})
    if not isinstance(entries, dict):
        return None
    if workload is not None:
        dimensions = (
            workload
            if isinstance(workload, WorkloadDimensions)
            else WorkloadDimensions.from_dict(workload)
        )
        if dimensions.model_hash != model_hash:
            return None
        key = tuning_key(driver, model_hash, mode, workload=dimensions)
        entry = entries.get(key)
        if not isinstance(entry, dict):
            return None
        stored_workload = entry.get("workload")
        if not isinstance(stored_workload, dict):
            return None
        if stored_workload != dimensions.to_dict():
            return None
        stored_fingerprint = entry.get("system_fingerprint")
        current_fingerprint = driver_system_fingerprint(driver)
        if isinstance(stored_fingerprint, dict):
            for field_name in (
                "hardware_model",
                "runtime_versions",
                "driver_version",
                "firmware_version",
                "power_state",
            ):
                if stored_fingerprint.get(field_name) != current_fingerprint.get(field_name):
                    return None
        return _entry_provider_available(driver, entry)
    current_fingerprint = driver_system_fingerprint(driver)
    candidates: List[Tuple[str, str, str]] = []
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        if entry.get("model_hash") != model_hash or entry.get("mode") != mode:
            continue
        stored_fingerprint = entry.get("system_fingerprint")
        if not isinstance(stored_fingerprint, dict):
            continue
        if any(
            stored_fingerprint.get(name) != current_fingerprint.get(name)
            for name in (
                "hardware_model",
                "runtime_versions",
                "driver_version",
                "firmware_version",
                "power_state",
            )
        ):
            continue
        provider_id = _entry_provider_available(driver, entry)
        if provider_id is not None:
            candidates.append(
                (str(entry.get("updated_at", "")), provider_id, str(entry.get("key", "")))
            )
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[2]))
    return candidates[-1][1]


def lookup_tuned_provider(
    driver: NPUDriver,
    model: Any,
    mode: str = "latency",
    cache_path: Optional[Path] = None,
    *,
    batch_size: Optional[int] = None,
    input_sequence_length: Optional[int] = None,
    output_sequence_length: Optional[int] = None,
    dtype: Optional[str] = None,
    quantization: Optional[str] = None,
    concurrency: int = 1,
    power_state: Optional[str] = None,
) -> Optional[str]:
    """Return the cached provider id for this exact workload, if still valid."""
    try:
        model_hash = model_fingerprint(model)
    except OSError:
        return None
    try:
        workload = build_workload_dimensions(
            driver,
            model,
            model_hash=model_hash,
            batch_size=batch_size,
            input_sequence_length=input_sequence_length,
            output_sequence_length=output_sequence_length,
            dtype=dtype,
            quantization=quantization,
            concurrency=concurrency,
            power_state=power_state,
        )
    except Exception:
        return None
    return lookup_tuned_provider_for_hash(
        driver, model_hash, mode=mode, cache_path=cache_path, workload=workload
    )


def clear_tuning_cache(cache_path: Optional[Path] = None) -> None:
    path = cache_path or tuning_cache_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
