"""Provider conformance and health-check helpers.

These checks exercise a provider end to end (availability, contract validity,
session creation, execution, optional parity against CPU) and keep reported
capabilities honest. Results distinguish real runtime execution from
unavailable/mocked providers only by what was actually executed; callers/tests
must label simulated runtimes themselves.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .capabilities import capabilities_for_driver
from .errors import AnyNPUError
from .feeds import compare_outputs, make_random_feeds
from .utils import tiny_model_path, truncate


def run_provider_conformance(
    driver: Any,
    provider_id: str,
    model: Optional[str] = None,
    *,
    runs: int = 1,
    warmup: int = 0,
    seed: int = 0,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> Dict[str, Any]:
    """Run an end-to-end conformance check for one provider."""
    started = time.perf_counter()
    checks: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "provider_id": provider_id,
        "model": str(model or tiny_model_path()),
        "status": "failed",
        "checks": checks,
        "runtime": {
            "onnxruntime_version": getattr(driver.runtime, "ort_version", ""),
            "eps": list(getattr(driver.runtime, "base_eps", [])),
        },
    }

    def add_check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    try:
        availability = driver.availability(provider_id)
    except AnyNPUError as exc:
        add_check("availability", False, str(exc))
        report["status"] = "unknown_provider"
        report["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return report

    add_check("availability", bool(availability.available), availability.reason)
    resolved_id = availability.provider_id
    report["provider_id"] = resolved_id
    try:
        caps = capabilities_for_driver(driver, [resolved_id])[0]
        add_check(
            "capability_contract",
            caps.contract_version >= 1,
            f"contract_version={caps.contract_version} inference={caps.inference_status}",
        )
        report["capabilities"] = caps.to_dict()
    except Exception as exc:
        add_check("capability_contract", False, truncate(str(exc), 300))

    if not availability.available:
        report["status"] = "unavailable"
        report["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return report

    model_path = str(model or tiny_model_path())
    bundle = None
    load_ms = 0.0
    try:
        create_started = time.perf_counter()
        bundle = driver.create_session(
            model_path,
            provider=resolved_id,
            allow_fallback=False,
        )
        load_ms = (time.perf_counter() - create_started) * 1000.0
        add_check(
            "session_creation",
            True,
            f"provider={bundle.provider_id} ep={bundle.ep_name} ep_used={bundle.ep_used}",
        )
    except Exception as exc:
        add_check("session_creation", False, truncate(str(exc), 400))
        report["status"] = "failed"
        report["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return report
    report["load_ms"] = round(load_ms, 3)

    feeds = None
    outputs = None
    run_ms = 0.0
    try:
        feeds = make_random_feeds(bundle, seed=seed)
        for _ in range(max(0, int(warmup))):
            bundle.run(feeds)
        run_started = time.perf_counter()
        for _ in range(max(1, int(runs))):
            outputs = list(bundle.run(feeds))
        run_ms = (time.perf_counter() - run_started) * 1000.0
        add_check(
            "execution",
            outputs is not None and len(outputs) == len(bundle.outputs),
            f"outputs={len(outputs or [])}",
        )
    except Exception as exc:
        add_check("execution", False, truncate(str(exc), 400))
    report["run_ms"] = round(run_ms, 3)

    parity_ok: Optional[bool] = None
    if resolved_id != "cpu" and outputs is not None:
        try:
            reference_bundle = driver.create_session(
                model_path, provider="cpu", allow_fallback=False
            )
            reference_feeds = make_random_feeds(reference_bundle, seed=seed)
            reference_outputs = list(reference_bundle.run(reference_feeds))
            parity = compare_outputs(outputs, reference_outputs, atol=atol, rtol=rtol)
            parity_ok = bool(parity.ok)
            add_check(
                "parity_vs_cpu",
                parity_ok,
                parity.detail
                or f"max_abs_diff={parity.max_abs_diff} max_rel_diff={parity.max_rel_diff}",
            )
            report["parity"] = parity.to_dict()
        except Exception as exc:
            add_check("parity_vs_cpu", False, truncate(str(exc), 400))
    elif resolved_id == "cpu":
        add_check("parity_vs_cpu", True, "provider is the CPU reference")
        parity_ok = True

    execution_ok = outputs is not None
    if execution_ok and (parity_ok is None or parity_ok):
        report["status"] = "passed"
    else:
        report["status"] = "failed"
    report["execution_attribution"] = "unverified_by_conformance; run anynpu profile for per-op state"
    report["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
    return report
