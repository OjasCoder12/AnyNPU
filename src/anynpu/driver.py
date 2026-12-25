"""High-level inference driver: selection, fallback, execution and benchmarking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .detect import detect_hardware
from .errors import (
    ModelError,
    NoProviderAvailableError,
    ProviderNotFoundError,
    ProviderUnavailableError,
    SessionCreationError,
)
from .feeds import compare_outputs, make_random_feeds
from .models import (
    NPU,
    Attempt,
    BenchmarkResult,
    HardwareReport,
    ParityResult,
    ProviderSpec,
)
from .runtime import (
    Candidate,
    RuntimeInfo,
    SelectionPlan,
    SessionBundle,
    _match_hardware,
    all_provider_statuses,
    create_session_bundle,
    discover_runtime,
    provider_availability,
    rank_candidates,
)
from .utils import truncate


class NPUDriver:
    """The AnyNPU driver.

    It detects the machine's NPU(s) and installed runtimes once, then creates
    configured, auto-falling-back inference sessions and benchmarks them.

    Example::

        from anynpu import NPUDriver
        driver = NPUDriver()
        session = driver.create_session("model.onnx")   # picks the best NPU
        outputs = session.run({"input": x})
    """

    def __init__(
        self,
        hardware: Optional[HardwareReport] = None,
        runtime: Optional[RuntimeInfo] = None,
        ort: Any = None,
    ) -> None:
        self.hardware: HardwareReport = hardware if hardware is not None else detect_hardware()
        self.runtime: RuntimeInfo = runtime if runtime is not None else discover_runtime(ort=ort)

    # -- introspection -----------------------------------------------------
    def refresh(self) -> None:
        self.hardware = detect_hardware()
        self.runtime = discover_runtime()

    def statuses(self) -> List[Dict[str, Any]]:
        return all_provider_statuses(self.runtime, self.hardware)

    def plan(
        self,
        provider: Optional[str] = None,
        allow_fallback: bool = True,
        strict_npu: bool = False,
        exclude: Iterable[str] = (),
    ) -> SelectionPlan:
        return rank_candidates(
            self.runtime,
            self.hardware,
            requested=provider,
            allow_fallback=allow_fallback,
            strict_npu=strict_npu,
            exclude=exclude,
        )

    def recommended(self, strict_npu: bool = False) -> Optional[Candidate]:
        plan = self.plan(strict_npu=strict_npu)
        return plan.candidates[0] if plan.candidates else None

    def availability(self, provider_id: str) -> Any:
        from .providers import get_provider, resolve_provider_id

        resolved = resolve_provider_id(provider_id)
        spec = get_provider(resolved or "")
        if spec is None:
            raise ProviderNotFoundError(f"Unknown provider {provider_id!r}.")
        return provider_availability(self.runtime, spec, self.hardware)

    # -- sessions ----------------------------------------------------------
    def create_session(
        self,
        model: Any,
        provider: Optional[str] = None,
        mode: str = "latency",
        cache_dir: Optional[Path] = None,
        provider_options: Optional[Dict[str, Any]] = None,
        allow_fallback: bool = True,
        strict_npu: bool = False,
        exclude: Iterable[str] = (),
        low_memory: bool = False,
        stage_mb: float = 64.0,
        memory_budget_mb: Optional[float] = None,
        max_loaded_stages: Optional[int] = None,
        enable_profiling: bool = False,
        profile_prefix: str = "",
    ) -> SessionBundle:
        """Create an inference session with automatic NPU selection/fallback.

        With ``low_memory=True`` (or when ``model`` is a low-RAM plan
        directory) the ONNX model is split into disk-backed stages and only
        the stage being executed is loaded into RAM; see :mod:`anynpu.lowram`.
        """
        if not low_memory:
            from .lowram import is_lowram_plan

            if is_lowram_plan(model):
                low_memory = True
        if low_memory:
            from .lowram import create_lowram_bundle

            return create_lowram_bundle(
                self,
                model,
                provider=provider,
                mode=mode,
                cache_dir=cache_dir,
                provider_options=provider_options,
                allow_fallback=allow_fallback,
                strict_npu=strict_npu,
                stage_mb=stage_mb,
                memory_budget_mb=memory_budget_mb,
                max_loaded_stages=max_loaded_stages,
            )
        plan = self.plan(
            provider=provider,
            allow_fallback=allow_fallback,
            strict_npu=strict_npu,
            exclude=exclude,
        )
        attempts: List[Attempt] = []
        for skipped in plan.skipped:
            name = skipped.provider_id
            spec = self._spec_or_none(skipped.provider_id)
            if spec is not None:
                name = spec.name
            attempts.append(
                Attempt(
                    provider_id=skipped.provider_id,
                    provider_name=name,
                    success=False,
                    error="not available: " + skipped.reason,
                )
            )
        if not plan.candidates:
            self._raise_no_candidate(plan, provider, strict_npu)
        last_errors: List[str] = []
        for candidate in plan.candidates:
            started = time.perf_counter()
            try:
                bundle = create_session_bundle(
                    self.runtime,
                    candidate,
                    model,
                    mode=mode,
                    cache_dir=cache_dir,
                    provider_options=provider_options,
                    enable_profiling=enable_profiling,
                    profile_prefix=profile_prefix,
                )
            except ModelError:
                raise
            except SessionCreationError as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                attempts.append(
                    Attempt(
                        provider_id=candidate.id,
                        provider_name=candidate.spec.name,
                        success=False,
                        elapsed_ms=elapsed,
                        error=truncate(str(exc), 700),
                    )
                )
                last_errors.append(f"{candidate.id}: {truncate(str(exc), 300)}")
                continue
            except Exception as exc:
                # Error isolation: a broken provider (including unexpected
                # errors from vendor libraries) must not abort fallback.
                elapsed = (time.perf_counter() - started) * 1000.0
                message = truncate(f"{type(exc).__name__}: {exc}", 700)
                attempts.append(
                    Attempt(
                        provider_id=candidate.id,
                        provider_name=candidate.spec.name,
                        success=False,
                        elapsed_ms=elapsed,
                        error=message,
                    )
                )
                last_errors.append(f"{candidate.id}: {truncate(message, 300)}")
                continue
            elapsed = (time.perf_counter() - started) * 1000.0
            # Guard against ORT silently dropping a classic EP it claimed to
            # support. For the OpenVINO plugin, get_providers() may report the
            # EP differently, so only enforce this for classic sessions.
            if candidate.availability.mode == "classic":
                expected = candidate.availability.ep_name
                if expected and expected not in bundle.ep_used:
                    error = (
                        f"{candidate.id}: ONNX Runtime created the session without {expected} "
                        f"(providers in use: {bundle.ep_used})."
                    )
                    attempts.append(
                        Attempt(
                            provider_id=candidate.id,
                            provider_name=candidate.spec.name,
                            success=False,
                            elapsed_ms=elapsed,
                            error=error,
                        )
                    )
                    last_errors.append(error)
                    continue
            attempts.append(
                Attempt(
                    provider_id=candidate.id,
                    provider_name=candidate.spec.name,
                    success=True,
                    elapsed_ms=elapsed,
                )
            )
            bundle.load_ms = elapsed
            bundle.attempts = attempts
            return bundle
        raise SessionCreationError(
            "Every candidate execution provider failed to create a session. "
            + " | ".join(last_errors)
        )

    def _spec_or_none(self, provider_id: str) -> Optional[ProviderSpec]:
        from .providers import get_provider

        return get_provider(provider_id)

    def create_lowram_session(
        self,
        model: Any,
        **kwargs: Any,
    ) -> SessionBundle:
        """Shortcut for ``create_session(model, low_memory=True, ...)``."""
        kwargs["low_memory"] = True
        return self.create_session(model, **kwargs)

    def profile(self, model: Any, **kwargs: Any) -> Any:
        """Profile per-operation execution and return an ExecutionProfile."""
        from .profiling import profile_provider_execution

        return profile_provider_execution(self, model, **kwargs)

    def _raise_no_candidate(
        self, plan: SelectionPlan, requested: Optional[str], strict_npu: bool
    ) -> None:
        if not self.runtime.ort_available:
            raise NoProviderAvailableError(
                "ONNX Runtime is not installed. " + "; ".join(self.runtime.notes)
            )
        if requested and plan.skipped:
            skipped = plan.skipped[0]
            message = f"Provider {skipped.provider_id!r} is not available: {skipped.reason}"
            if skipped.install_hint:
                message += f"\nInstall hint: {skipped.install_hint}"
            raise ProviderUnavailableError(message)
        if strict_npu:
            detected = ", ".join(f"{d.name} ({d.confidence})" for d in self.hardware.npus) or "none detected"
            note = (" " + " ".join(plan.notes)) if plan.notes else ""
            raise NoProviderAvailableError(
                f"No NPU execution provider is currently usable (NPUs detected: {detected}).{note} "
                "Run `anynpu doctor` to see which vendor runtime to install."
            )
        messages = [f"{p.id}: {p.reason} | hint: {p.install_hint}" for p in plan.skipped]
        if not messages:
            messages = ["No ONNX Runtime execution provider is available."]
        raise NoProviderAvailableError("No execution provider is available. " + " ".join(messages))

    # -- execution helpers -------------------------------------------------
    def run_once(self, bundle: SessionBundle, feeds: Dict[str, np.ndarray]) -> List[np.ndarray]:
        try:
            return list(bundle.session.run(None, feeds))
        except Exception as exc:
            raise RuntimeError(f"Inference failed on {bundle.provider_id}: {truncate(str(exc), 500)}") from exc

    def benchmark_bundle(
        self,
        bundle: SessionBundle,
        feeds: Optional[Dict[str, np.ndarray]] = None,
        warmup: int = 5,
        runs: int = 20,
        load_ms: Optional[float] = None,
        trials: int = 1,
    ) -> BenchmarkResult:
        """Benchmark a session with warmup, repeated trials and statistics.

        Each trial performs ``runs`` timed iterations; per-trial medians and all
        raw samples are retained so callers can make confidence-aware choices.
        Memory/CPU metrics come from :mod:`psutil` when available; accelerator
        utilization, energy and transfer overhead remain ``None`` unless a
        provider-specific measurement exists (never guessed).
        """
        from .bench_stats import bootstrap_median_ci, summarize_samples

        if feeds is None:
            feeds = make_random_feeds(bundle, seed=0)
        run_count = int(runs)
        trial_count = max(1, int(trials))
        if run_count < 1:
            return BenchmarkResult(
                provider_id=bundle.provider_id,
                provider_name=bundle.provider_name,
                tier=bundle.tier,
                ep_used=list(bundle.ep_used),
                error="runs must be at least 1",
            )
        process = None
        baseline_rss = None
        peak_rss = None
        try:
            import psutil  # type: ignore

            process = psutil.Process()
            baseline_rss = process.memory_info().rss
            peak_rss = baseline_rss
            process.cpu_percent(interval=None)  # prime the delta measurement
        except Exception:
            process = None
        warmup_latencies: List[float] = []
        try:
            for _ in range(max(0, int(warmup))):
                started = time.perf_counter()
                bundle.session.run(None, feeds)
                warmup_latencies.append((time.perf_counter() - started) * 1000.0)
            samples: List[float] = []
            trial_medians: List[float] = []
            for _trial in range(trial_count):
                trial_latencies: List[float] = []
                for _ in range(run_count):
                    started = time.perf_counter()
                    bundle.session.run(None, feeds)
                    trial_latencies.append((time.perf_counter() - started) * 1000.0)
                    if process is not None and peak_rss is not None:
                        try:
                            current = process.memory_info().rss
                            if current > peak_rss:
                                peak_rss = current
                        except Exception:
                            pass
                samples.extend(trial_latencies)
                trial_medians.append(float(np.median(trial_latencies)))
        except Exception as exc:
            return BenchmarkResult(
                provider_id=bundle.provider_id,
                provider_name=bundle.provider_name,
                tier=bundle.tier,
                ep_used=list(bundle.ep_used),
                error=truncate(str(exc), 500),
            )
        if not samples:
            return BenchmarkResult(
                provider_id=bundle.provider_id,
                provider_name=bundle.provider_name,
                tier=bundle.tier,
                ep_used=list(bundle.ep_used),
                error="runs must be at least 1",
            )
        stats = summarize_samples(samples)
        mean_ms = float(stats["mean"])
        median_ms = float(stats["median"])
        ci = bootstrap_median_ci(samples, resamples=300, seed=1)
        cpu_utilization = None
        if process is not None:
            try:
                value = process.cpu_percent(interval=None)
                if value is not None and math_isfinite(value):
                    cpu_utilization = float(value)
            except Exception:
                cpu_utilization = None
        peak_memory_mb = None
        if baseline_rss is not None and peak_rss is not None:
            peak_memory_mb = max(0.0, (peak_rss - baseline_rss) / (1024.0 * 1024.0))
        warmup_mean = (
            float(np.mean(np.asarray(warmup_latencies, dtype=np.float64)))
            if warmup_latencies
            else None
        )
        return BenchmarkResult(
            provider_id=bundle.provider_id,
            provider_name=bundle.provider_name,
            tier=bundle.tier,
            ep_used=list(bundle.ep_used),
            mean_ms=mean_ms,
            median_ms=median_ms,
            min_ms=float(stats["min"]),
            p95_ms=float(stats["p95"]),
            throughput_per_s=(1000.0 / mean_ms) if mean_ms > 0 else None,
            load_ms=load_ms,
            runs=run_count,
            warmup=int(warmup),
            cold_start_ms=load_ms,
            warmup_mean_ms=warmup_mean,
            trials=trial_count,
            trial_medians_ms=[float(v) for v in trial_medians],
            samples_ms=[float(v) for v in samples],
            stddev_ms=float(stats["stddev"]),
            median_ci_low_ms=ci.get("low"),
            median_ci_high_ms=ci.get("high"),
            peak_memory_mb=peak_memory_mb,
            cpu_utilization_pct=cpu_utilization,
            accelerator_utilization_pct=None,
            transfer_overhead_ms=None,
            energy_joules=None,
        )


def math_isfinite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except Exception:
        return False


def benchmark_candidate(
    driver: NPUDriver,
    model: Any,
    candidate: Candidate,
    feeds: Optional[Dict[str, np.ndarray]] = None,
    runs: int = 20,
    warmup: int = 5,
    mode: str = "latency",
    cache_dir: Optional[Path] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    reference_outputs: Optional[Sequence[np.ndarray]] = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    trials: int = 1,
) -> BenchmarkResult:
    """Create a session for one candidate, verify it, and measure latency.

    Errors are returned in :attr:`BenchmarkResult.error` instead of raising so
    a caller (``bench``, ``tune``) can report every provider in one table.
    """
    started = time.perf_counter()
    try:
        bundle = create_session_bundle(
            driver.runtime,
            candidate,
            model,
            mode=mode,
            cache_dir=cache_dir,
            provider_options=provider_options,
        )
    except Exception as exc:
        return BenchmarkResult(
            provider_id=candidate.id,
            provider_name=candidate.spec.name,
            tier=candidate.spec.tier,
            error=truncate(str(exc), 500),
        )
    load_ms = (time.perf_counter() - started) * 1000.0
    if feeds is None:
        try:
            feeds = make_random_feeds(bundle, seed=0)
        except Exception as exc:
            return BenchmarkResult(
                provider_id=candidate.id,
                provider_name=candidate.spec.name,
                tier=candidate.spec.tier,
                ep_used=list(bundle.ep_used),
                load_ms=load_ms,
                error=f"could not build feeds: {truncate(str(exc), 400)}",
            )
    try:
        outputs = list(bundle.session.run(None, feeds))
    except Exception as exc:
        return BenchmarkResult(
            provider_id=candidate.id,
            provider_name=candidate.spec.name,
            tier=candidate.spec.tier,
            ep_used=list(bundle.ep_used),
            load_ms=load_ms,
            error=truncate(str(exc), 500),
        )
    parity: Optional[ParityResult] = None
    if reference_outputs is not None:
        parity = compare_outputs(outputs, reference_outputs, atol=atol, rtol=rtol)
    result = driver.benchmark_bundle(
        bundle,
        feeds=feeds,
        warmup=warmup,
        runs=runs,
        load_ms=load_ms,
        trials=trials,
    )
    result.parity = parity
    return result


def parse_provider_options(items: Sequence[str]) -> Dict[str, str]:
    """Parse repeated ``key=value`` provider option arguments."""
    options: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Provider option {item!r} must be key=value")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Provider option {item!r} has an empty key")
        options[key] = value
    return options


def select_candidates_for_bench(
    driver: NPUDriver,
    provider: Optional[str] = None,
    strict_npu: bool = False,
    include_all: bool = True,
) -> List[Candidate]:
    """Return candidates to benchmark.

    With no explicit provider, benchmark every available provider (all tiers)
    so the comparison is honest. With ``provider``, benchmark only that
    provider unless it is unavailable.
    """
    from . import providers as provider_registry

    if provider:
        resolved = provider_registry.resolve_provider_id(provider)
        if resolved is None:
            plan = driver.plan(provider=None, strict_npu=strict_npu)
            return plan.candidates
        spec = provider_registry.get_provider(resolved)
        if spec is None:
            known = ", ".join(p.id for p in provider_registry.all_providers())
            raise ProviderNotFoundError(f"Unknown provider {provider!r}. Known providers: {known}.")
        avail = provider_availability(driver.runtime, spec, driver.hardware)
        if not avail.available:
            return []
        _, adjust = _match_hardware(spec, driver.hardware)
        return [Candidate(spec, avail, spec.priority + adjust, avail.hardware_match)]
    plan = driver.plan(provider=None, allow_fallback=True, strict_npu=strict_npu)
    candidates = list(plan.candidates)
    if strict_npu:
        return [c for c in candidates if c.spec.tier == NPU]
    return candidates
