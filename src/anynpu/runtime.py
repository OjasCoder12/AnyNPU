"""ONNX Runtime adapter and execution-provider selection.

This module is the heart of AnyNPU's inference driver:

* :func:`discover_runtime` finds ONNX Runtime and any plugin execution providers.
* :func:`provider_availability` explains, per provider, whether it can be used.
* :func:`rank_candidates` orders providers by tier, hardware match and priority.
* :func:`create_session_bundle` creates a configured inference session and
  applies provider-specific performance options and caches.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import providers as provider_registry
from .bundle import resolve_onnx_model_path
from .errors import (
    ModelError,
    ProviderNotFoundError,
    RuntimeUnavailableError,
    SessionCreationError,
)
from .models import NPU, Attempt, HardwareReport, ProviderSpec
from .utils import ensure_dir, model_fingerprint, truncate

_MODES = ("latency", "throughput", "efficiency")
_plugin_lock = threading.Lock()
_openvino_registered = False
_openvino_register_error = ""


@dataclass
class ProviderAvailability:
    """Whether a provider can be used for inference in this environment."""

    provider_id: str
    available: bool
    mode: str = ""
    ep_name: str = ""
    reason: str = ""
    devices: List[str] = field(default_factory=list)
    install_hint: str = ""
    hardware_match: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "available": self.available,
            "mode": self.mode,
            "ep_name": self.ep_name,
            "reason": self.reason,
            "devices": list(self.devices),
            "install_hint": self.install_hint,
            "hardware_match": self.hardware_match,
        }


@dataclass
class RuntimeInfo:
    """Snapshot of the installed ONNX Runtime and its execution providers."""

    ort: Any = None
    ort_available: bool = False
    ort_version: str = ""
    base_eps: List[str] = field(default_factory=list)
    available_eps: List[str] = field(default_factory=list)
    plugin_devices: Dict[str, List[Any]] = field(default_factory=dict)
    openvino_plugin_devices: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ort_available": self.ort_available,
            "ort_version": self.ort_version,
            "base_eps": list(self.base_eps),
            "available_eps": list(self.available_eps),
            "openvino_plugin_devices": list(self.openvino_plugin_devices),
            "notes": list(self.notes),
            "errors": dict(self.errors),
        }


@dataclass
class Candidate:
    """A provider that is available, with its ranking score."""

    spec: ProviderSpec
    availability: ProviderAvailability
    score: int
    hardware_match: str = "unknown"

    @property
    def id(self) -> str:
        return self.spec.id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.spec.id,
            "name": self.spec.name,
            "tier": self.spec.tier,
            "score": self.score,
            "hardware_match": self.hardware_match,
            "ep_name": self.availability.ep_name,
            "mode": self.availability.mode,
        }


@dataclass
class SelectionPlan:
    """Ordered candidates to try, plus skipped providers and notes."""

    requested: Optional[str]
    candidates: List[Candidate] = field(default_factory=list)
    skipped: List[ProviderAvailability] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    strict_npu: bool = False
    allow_fallback: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested": self.requested,
            "strict_npu": self.strict_npu,
            "allow_fallback": self.allow_fallback,
            "candidates": [c.to_dict() for c in self.candidates],
            "skipped": [s.to_dict() for s in self.skipped],
            "notes": list(self.notes),
        }


@dataclass
class SessionBundle:
    """A created inference session with everything needed to describe it."""

    session: Any
    provider_id: str
    provider_name: str
    tier: str
    ep_used: List[str]
    ep_name: str
    mode: str
    options: Dict[str, str] = field(default_factory=dict)
    session_config: Dict[str, str] = field(default_factory=dict)
    load_ms: float = 0.0
    model: Any = None
    model_hash: str = ""
    session_mode: str = "latency"
    attempts: List[Attempt] = field(default_factory=list)
    cache_retry: bool = False

    @property
    def inputs(self) -> List[Any]:
        return list(self.session.get_inputs())

    @property
    def outputs(self) -> List[Any]:
        return list(self.session.get_outputs())

    def run(self, feeds: Dict[str, Any], output_names: Optional[List[str]] = None) -> List[Any]:
        """Run inference and return outputs as a list of numpy arrays."""
        return list(self.session.run(output_names, feeds))


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def import_onnxruntime() -> Any:
    """Import and return onnxruntime, or raise a helpful error."""
    try:
        return importlib.import_module("onnxruntime")
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeUnavailableError(
            "ONNX Runtime is not installed. Install a build that matches your accelerator, "
            'for example: pip install "anynpu[ort]" (CPU), "anynpu[coreml]" (Apple), '
            '"anynpu[qnn]" (Snapdragon), "anynpu[openvino]" (Intel), or "anynpu[cuda]" (NVIDIA).'
        ) from exc


def _register_openvino_plugin(ort_module: Any) -> Tuple[List[Any], str]:
    """Register the optional OpenVINO plugin EP once per process."""
    global _openvino_registered, _openvino_register_error
    try:
        pkg = importlib.import_module("onnxruntime_ep_openvino")
    except ImportError:
        return [], ""
    except Exception as exc:  # pragma: no cover - binary/import issues
        return [], f"onnxruntime-ep-openvino failed to import: {truncate(str(exc), 300)}"
    with _plugin_lock:
        if not _openvino_registered:
            try:
                if not hasattr(ort_module, "register_execution_provider_library"):
                    raise RuntimeError("this ONNX Runtime build does not support plugin execution providers")
                lib_path = pkg.get_library_path()
                ort_module.register_execution_provider_library("anynpu_openvino", lib_path)
                _openvino_registered = True
                _openvino_register_error = ""
            except Exception as exc:  # pragma: no cover - depends on installed plugin
                message = truncate(str(exc), 400)
                if "already" in message.lower() and "register" in message.lower():
                    _openvino_registered = True
                    _openvino_register_error = ""
                else:
                    _openvino_register_error = f"could not register onnxruntime-ep-openvino: {message}"
    if _openvino_register_error:
        return [], _openvino_register_error
    try:
        devices = list(ort_module.get_ep_devices())
    except Exception as exc:  # pragma: no cover
        return [], f"could not enumerate OpenVINO plugin devices: {truncate(str(exc), 300)}"
    ep_name = "OpenVINOExecutionProvider"
    try:
        ep_name = pkg.get_ep_name() or ep_name
    except Exception:
        pass
    return [d for d in devices if getattr(d, "ep_name", "") == ep_name], ""


def discover_runtime(ort: Any = None) -> RuntimeInfo:
    """Inspect ONNX Runtime and enumerate all usable execution providers.

    ``ort`` can be supplied in tests with a fake module. When it is ``None``
    the real ``onnxruntime`` package is imported.
    """
    info = RuntimeInfo()
    if ort is None:
        try:
            ort = import_onnxruntime()
        except RuntimeUnavailableError as exc:
            info.notes.append(str(exc))
            return info
    info.ort = ort
    info.ort_available = True
    info.ort_version = str(getattr(ort, "__version__", "unknown"))
    try:
        info.base_eps = [str(ep) for ep in ort.get_available_providers()]
    except Exception as exc:  # pragma: no cover
        info.base_eps = []
        info.errors["get_available_providers"] = truncate(str(exc), 300)
    info.available_eps = list(info.base_eps)

    devices, error = _register_openvino_plugin(ort)
    if error:
        info.errors["openvino_plugin"] = error
    if devices:
        info.plugin_devices["OpenVINOExecutionProvider"] = devices
        ov_names: List[str] = []
        for device in devices:
            meta = getattr(device, "ep_metadata", {}) or {}
            ov_names.append(str(meta.get("ov_device", "unknown")))
        info.openvino_plugin_devices = ov_names
        if "OpenVINOExecutionProvider" not in info.available_eps:
            info.available_eps.append("OpenVINOExecutionProvider")
    elif not error:
        try:
            if importlib.util.find_spec("onnxruntime_ep_openvino") is not None:
                info.notes.append(
                    "onnxruntime-ep-openvino is installed, but it enumerated no OpenVINO devices."
                )
        except Exception:
            pass
    return info


# ---------------------------------------------------------------------------
# Availability and ranking
# ---------------------------------------------------------------------------


def _parse_version(value: str) -> Optional[Tuple[int, ...]]:
    """Parse dotted numeric versions; non-semver fake versions return None."""
    text = (value or "").strip().split("+", 1)[0].split("-", 1)[0]
    if not text:
        return None
    parts: List[int] = []
    for piece in text.split("."):
        if not piece.isdigit():
            return None
        parts.append(int(piece))
    return tuple(parts) if parts else None


def _ort_version_satisfies(current: str, minimum: Optional[str]) -> Tuple[bool, str]:
    if not minimum:
        return True, ""
    current_parts = _parse_version(current)
    minimum_parts = _parse_version(minimum)
    if current_parts is None or minimum_parts is None:
        return True, ""
    width = max(len(current_parts), len(minimum_parts))
    left = current_parts + (0,) * (width - len(current_parts))
    right = minimum_parts + (0,) * (width - len(minimum_parts))
    if left < right:
        return False, f"ONNX Runtime {current} is older than required {minimum}"
    return True, ""


def _match_hardware(spec: ProviderSpec, hardware: HardwareReport) -> Tuple[str, int]:
    """Return (match kind, score adjustment) for a provider."""
    if spec.tier != NPU:
        return "not-applicable", 0
    npus = hardware.npus
    if spec.vendors:
        if any(d.vendor in spec.vendors and d.confirmed for d in npus):
            return "confirmed", 30
        if any(d.vendor in spec.vendors for d in npus):
            return "inferred", 12
        if npus:
            return "other-npu", -45
        return "no-npu-detected", -15
    # Vendor-neutral NPU providers (e.g. NNAPI).
    if not npus:
        return "no-npu-detected", -15
    if any(d.vendor in ("android",) for d in npus) or any(
        d.runtime_hint == spec.id for d in npus
    ):
        return "inferred", 10
    return "unknown", 0


def provider_availability(
    runtime: RuntimeInfo,
    spec: ProviderSpec,
    hardware: HardwareReport,
) -> ProviderAvailability:
    """Explain whether ``spec`` can be used on this machine right now."""
    hint = spec.install_hint(hardware.system, hardware.machine)
    match, _ = _match_hardware(spec, hardware)
    if not runtime.ort_available or runtime.ort is None:
        return ProviderAvailability(
            provider_id=spec.id,
            available=False,
            reason="ONNX Runtime is not installed.",
            install_hint=hint,
            hardware_match=match,
        )

    version_ok, version_reason = _ort_version_satisfies(
        runtime.ort_version, spec.min_ort_version
    )
    if not version_ok:
        return ProviderAvailability(
            provider_id=spec.id,
            available=False,
            reason=version_reason + ".",
            install_hint=hint,
            hardware_match=match,
        )

    if spec.runtime == "ort":
        for ep_name in spec.ep_names:
            if ep_name in runtime.base_eps:
                return ProviderAvailability(
                    provider_id=spec.id,
                    available=True,
                    mode="classic",
                    ep_name=ep_name,
                    reason=f"{ep_name} is included in ONNX Runtime {runtime.ort_version}.",
                    devices=[ep_name],
                    install_hint=hint,
                    hardware_match=match,
                )
        eps = ", ".join(runtime.base_eps) or "none"
        return ProviderAvailability(
            provider_id=spec.id,
            available=False,
            reason=(
                f"None of {list(spec.ep_names)} is included in this ONNX Runtime build "
                f"(available: {eps})."
            ),
            install_hint=hint,
            hardware_match=match,
        )

    if spec.runtime == "openvino":
        devices = runtime.plugin_devices.get("OpenVINOExecutionProvider", [])
        npu_devices = [
            d for d in devices if str((getattr(d, "ep_metadata", {}) or {}).get("ov_device", "")) == "NPU"
        ]
        if npu_devices:
            return ProviderAvailability(
                provider_id=spec.id,
                available=True,
                mode="openvino_plugin",
                ep_name="OpenVINOExecutionProvider",
                reason=(
                    "OpenVINO plugin EP enumerated an Intel NPU"
                    + (f" (all OpenVINO devices: {', '.join(runtime.openvino_plugin_devices)})." if runtime.openvino_plugin_devices else ".")
                ),
                devices=["NPU"],
                install_hint=hint,
                hardware_match="confirmed" if match in ("other-npu", "no-npu-detected") else match,
            )
        if devices:
            seen = ", ".join(runtime.openvino_plugin_devices) or "unknown"
            return ProviderAvailability(
                provider_id=spec.id,
                available=False,
                mode="openvino_plugin",
                ep_name="OpenVINOExecutionProvider",
                reason=(
                    f"OpenVINO plugin EP is loaded but enumerated no NPU (devices: {seen}). "
                    "Check the Intel NPU driver."
                ),
                install_hint=hint,
                hardware_match=match,
            )
        if "OpenVINOExecutionProvider" in runtime.base_eps:
            return ProviderAvailability(
                provider_id=spec.id,
                available=True,
                mode="openvino_legacy",
                ep_name="OpenVINOExecutionProvider",
                reason=(
                    "Legacy OpenVINO EP is included in this ONNX Runtime build; AnyNPU configures "
                    "device_type=NPU. The legacy EP does not enumerate devices, so NPU readiness is "
                    "confirmed when the session is created."
                ),
                devices=["NPU"],
                install_hint=hint,
                hardware_match=match,
            )
        error = runtime.errors.get("openvino_plugin", "")
        reason = "OpenVINO execution provider is not installed."
        if error:
            reason = f"{reason} {error}"
        return ProviderAvailability(
            provider_id=spec.id,
            available=False,
            reason=reason,
            install_hint=hint,
            hardware_match=match,
        )

    return ProviderAvailability(
        provider_id=spec.id,
        available=False,
        reason=f"Unsupported provider runtime {spec.runtime!r}.",
        install_hint=hint,
        hardware_match=match,
    )


def all_provider_statuses(runtime: RuntimeInfo, hardware: HardwareReport) -> List[Dict[str, Any]]:
    """Availability for every registered provider, highest priority first."""
    rows: List[Dict[str, Any]] = []
    for spec in provider_registry.all_providers():
        avail = provider_availability(runtime, spec, hardware)
        score = spec.priority + _match_hardware(spec, hardware)[1]
        if avail.mode == "openvino_plugin" and avail.available:
            score += 25
        rows.append(
            {
                "spec": spec,
                "availability": avail,
                "score": score,
                "hardware_match": avail.hardware_match,
            }
        )
    rows.sort(key=lambda r: (not r["availability"].available, -r["score"], r["spec"].id))
    return rows


def rank_candidates(
    runtime: RuntimeInfo,
    hardware: HardwareReport,
    requested: Optional[str] = None,
    allow_fallback: bool = True,
    strict_npu: bool = False,
    exclude: Iterable[str] = (),
) -> SelectionPlan:
    """Return the ordered providers AnyNPU will try for a session.

    ``requested`` may be a provider id or alias (``intel``, ``qualcomm`` ...).
    The requested provider is tried first when available; unless fallback is
    disabled, the remaining ranked providers follow so a failed NPU session
    degrades gracefully to GPU/CPU instead of crashing the application.
    """
    excluded = {str(item) for item in exclude}
    plan = SelectionPlan(
        requested=None,
        strict_npu=strict_npu,
        allow_fallback=allow_fallback,
    )

    requested_spec: Optional[ProviderSpec] = None
    if requested:
        resolved = provider_registry.resolve_provider_id(requested)
        if resolved is None:
            plan.requested = None
        else:
            requested_spec = provider_registry.get_provider(resolved)
            if requested_spec is None:
                known = ", ".join(p.id for p in provider_registry.all_providers())
                raise ProviderNotFoundError(
                    f"Unknown provider {requested!r}. Known providers: {known}."
                )
            plan.requested = requested_spec.id
            if requested_spec.id in excluded:
                raise ProviderNotFoundError(f"Provider {requested_spec.id!r} is excluded from this selection.")

    if strict_npu and requested_spec is not None and requested_spec.tier != NPU:
        plan.notes.append(
            f"Requested provider {requested_spec.id!r} is tier {requested_spec.tier!r}, not an NPU."
        )
        if not allow_fallback:
            return plan
        requested_spec = None
        plan.requested = None

    avail_by_id: Dict[str, ProviderAvailability] = {}
    for spec in provider_registry.all_providers():
        if spec.id in excluded:
            continue
        avail_by_id[spec.id] = provider_availability(runtime, spec, hardware)

    if requested_spec is not None:
        req_avail = avail_by_id.get(requested_spec.id)
        if req_avail is None:
            req_avail = provider_availability(runtime, requested_spec, hardware)
        if req_avail.available:
            score = requested_spec.priority + _match_hardware(requested_spec, hardware)[1]
            if req_avail.mode == "openvino_plugin" and req_avail.available:
                score += 25
            candidates = [Candidate(requested_spec, req_avail, score, req_avail.hardware_match)]
            if allow_fallback and not strict_npu:
                candidates.extend(_auto_candidates(avail_by_id, hardware, exclude_ids={requested_spec.id}))
            elif allow_fallback and strict_npu:
                candidates.extend(
                    c
                    for c in _auto_candidates(avail_by_id, hardware, exclude_ids={requested_spec.id})
                    if c.spec.tier == NPU
                )
            plan.candidates = candidates
            return plan
        plan.skipped.append(req_avail)
        if not allow_fallback:
            return plan

    candidates = _auto_candidates(avail_by_id, hardware)
    if strict_npu:
        candidates = [c for c in candidates if c.spec.tier == NPU]
    if not allow_fallback:
        candidates = candidates[:1]
    plan.candidates = candidates
    return plan


def _auto_candidates(
    avail_by_id: Dict[str, ProviderAvailability],
    hardware: HardwareReport,
    exclude_ids: Iterable[str] = (),
) -> List[Candidate]:
    excluded = set(exclude_ids)
    ranked: List[Candidate] = []
    for spec in provider_registry.all_providers():
        if spec.id in excluded:
            continue
        avail = avail_by_id.get(spec.id)
        if avail is None or not avail.available:
            continue
        match, adjust = _match_hardware(spec, hardware)
        score = spec.priority + adjust
        if avail.mode == "openvino_plugin" and avail.available:
            score += 25
        ranked.append(Candidate(spec, avail, score, match))
    ranked.sort(key=lambda c: (-c.score, -c.spec.priority, c.spec.id))
    return ranked


def recommended_candidate(plan: SelectionPlan) -> Optional[Candidate]:
    return plan.candidates[0] if plan.candidates else None


# ---------------------------------------------------------------------------
# Session creation
# ---------------------------------------------------------------------------


def _normalize_mode(mode: Optional[str]) -> str:
    value = (mode or "latency").strip().lower()
    if value in ("balanced", "default"):
        value = "latency"
    if value in ("power", "power-saver", "low-power", "eco"):
        value = "efficiency"
    if value in ("max", "performance", "perf"):
        value = "latency"
    if value not in _MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {', '.join(_MODES)}.")
    return value


def _provider_cache_path(cache_dir: Optional[Path], name: str) -> Optional[Path]:
    if cache_dir is None:
        return None
    return ensure_dir(Path(cache_dir) / name)


def _qnn_options(mode: str) -> Dict[str, str]:
    if mode == "throughput":
        return {
            "htp_performance_mode": "sustained_high_performance",
            "htp_graph_finalization_optimization_mode": "3",
        }
    if mode == "efficiency":
        return {
            "htp_performance_mode": "power_saver",
            "htp_graph_finalization_optimization_mode": "2",
        }
    return {
        "htp_performance_mode": "burst",
        "htp_graph_finalization_optimization_mode": "3",
    }


def _coreml_options(mode: str, cache_dir: Optional[Path]) -> Dict[str, str]:
    options = {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": "ALL" if mode == "throughput" else "CPUAndNeuralEngine",
        "RequireStaticInputShapes": "0",
        "EnableOnSubgraphs": "0",
    }
    cache = _provider_cache_path(cache_dir, "coreml")
    if cache is not None:
        options["ModelCacheDirectory"] = str(cache)
    return options


def _vitisai_options(model_hash: str, cache_dir: Optional[Path]) -> Dict[str, str]:
    options = {"log_level": "error"}
    cache = _provider_cache_path(cache_dir, "vitisai")
    if cache is not None:
        options["cache_dir"] = str(cache)
        options["cache_key"] = model_hash[:16]
    return options


def _openvino_plugin_load_config(mode: str, cache_dir: Optional[Path]) -> str:
    import json

    props: Dict[str, str] = {
        "PERFORMANCE_HINT": "THROUGHPUT" if mode == "throughput" else "LATENCY",
    }
    cache = _provider_cache_path(cache_dir, "openvino")
    if cache is not None:
        props["CACHE_DIR"] = str(cache)
    return json.dumps({"NPU": props}, separators=(",", ":"))


def _openvino_plugin_options(mode: str, cache_dir: Optional[Path]) -> Dict[str, str]:
    return {"load_config": _openvino_plugin_load_config(mode, cache_dir)}


def _openvino_legacy_options(mode: str, cache_dir: Optional[Path]) -> Dict[str, str]:
    options = {"device_type": "NPU"}
    cache = _provider_cache_path(cache_dir, "openvino")
    if cache is not None:
        options["cache_dir"] = str(cache)
    return options


def _default_provider_options(
    spec: ProviderSpec,
    availability: ProviderAvailability,
    mode: str,
    model_hash: str,
    cache_dir: Optional[Path],
) -> Dict[str, str]:
    if spec.id == "qnn":
        return _qnn_options(mode)
    if spec.id == "coreml":
        return _coreml_options(mode, cache_dir)
    if spec.id == "vitisai":
        return _vitisai_options(model_hash, cache_dir)
    if spec.id == "openvino":
        if availability.mode == "openvino_plugin":
            return _openvino_plugin_options(mode, cache_dir)
        return _openvino_legacy_options(mode, cache_dir)
    return {}


def _stringify_options(options: Optional[Dict[str, Any]]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for key, value in (options or {}).items():
        if value is None:
            continue
        if isinstance(value, bool):
            result[str(key)] = "1" if value else "0"
        else:
            result[str(key)] = str(value)
    return result


def _find_openvino_npu_device(runtime: RuntimeInfo) -> Optional[Any]:
    devices = runtime.plugin_devices.get("OpenVINOExecutionProvider", [])
    for device in devices:
        meta = getattr(device, "ep_metadata", {}) or {}
        if str(meta.get("ov_device", "")) == "NPU":
            return device
    return None


def _can_retry_without_cache(
    spec: ProviderSpec,
    availability: ProviderAvailability,
    overrides: Dict[str, str],
) -> bool:
    """Whether cache-related options came from AnyNPU and can be dropped."""
    if spec.id == "coreml":
        return "ModelCacheDirectory" not in overrides
    if spec.id == "vitisai":
        return "cache_dir" not in overrides and "cache_key" not in overrides
    if spec.id == "openvino":
        if availability.mode == "openvino_plugin":
            return "load_config" not in overrides
        return "cache_dir" not in overrides
    if spec.id == "qnn":
        return "ep.context_enable" not in overrides and "ep.context_file_path" not in overrides
    return False


def _qnn_context_path(cache_dir: Path, model_hash: str) -> Path:
    """Path of the cached QNN EP context model for this model hash."""
    directory = ensure_dir(Path(cache_dir) / "qnn")
    return directory / f"{model_hash[:16]}_ctx.onnx"


def _new_session_options(
    ort: Any,
    spec: ProviderSpec,
    availability: ProviderAvailability,
    *,
    enable_profiling: bool = False,
    profile_prefix: str = "",
) -> Any:
    so = ort.SessionOptions()
    graph_level = getattr(ort, "GraphOptimizationLevel", None)
    ep_name = availability.ep_name
    if enable_profiling:
        try:
            so.enable_profiling = True
            if profile_prefix and hasattr(so, "profile_file_prefix"):
                so.profile_file_prefix = profile_prefix
            elif profile_prefix:
                try:
                    so.profile_file_prefix = profile_prefix
                except Exception:
                    pass
        except Exception:
            pass
    if (
        ep_name == "OpenVINOExecutionProvider"
        and availability.mode == "openvino_legacy"
        and graph_level is not None
    ):
        so.graph_optimization_level = graph_level.ORT_DISABLE_ALL
    elif graph_level is not None:
        so.graph_optimization_level = graph_level.ORT_ENABLE_ALL
    if spec.id == "directml":
        # DirectML EP requires sequential execution and no memory pattern.
        try:
            so.enable_mem_pattern = False
            exec_mode = getattr(ort, "ExecutionMode", None)
            if exec_mode is not None:
                so.execution_mode = exec_mode.ORT_SEQUENTIAL
        except Exception:
            pass
    return so


def create_session_bundle(
    runtime: RuntimeInfo,
    candidate: Candidate,
    model: Any,
    mode: str = "latency",
    cache_dir: Optional[Path] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    enable_profiling: bool = False,
    profile_prefix: str = "",
) -> SessionBundle:
    """Create an ONNX Runtime session for one candidate provider.

    If cache options provided by AnyNPU are rejected by the vendor runtime
    (for example a driver that does not support compilation caches), the
    session is retried once without cache options instead of losing the NPU.
    Raises :class:`ModelError` if the model file is missing and
    :class:`SessionCreationError` if the provider fails to initialize.
    """
    if runtime.ort is None or not runtime.ort_available:
        raise RuntimeUnavailableError("ONNX Runtime is not available.")
    ort = runtime.ort
    mode = _normalize_mode(mode)
    model = resolve_onnx_model_path(model)
    if isinstance(model, (str, os.PathLike)):
        path = Path(model)
        if not path.is_file():
            raise ModelError(f"Model file not found: {path}")
        model_arg: Any = str(path)
    elif isinstance(model, (bytes, bytearray)):
        model_arg = bytes(model)
    else:
        raise ModelError("model must be a path to an .onnx file or bytes containing an ONNX model.")

    model_hash = model_fingerprint(model)
    spec = candidate.spec
    availability = candidate.availability
    ep_name = availability.ep_name
    overrides = _stringify_options(provider_options)

    def open_session(use_cache: Optional[Path]) -> Tuple[Any, Dict[str, str], Dict[str, str]]:
        so = _new_session_options(
            ort,
            spec,
            availability,
            enable_profiling=enable_profiling,
            profile_prefix=profile_prefix,
        )
        session_config: Dict[str, str] = {}
        effective_model = model_arg
        cache_state["used_cached_ctx"] = False
        if spec.id == "qnn" and use_cache is not None and qnn_auto_context:
            ctx_path = _qnn_context_path(use_cache, model_hash)
            cache_state["ctx_path"] = ctx_path
            if ctx_path.is_file():
                # Reuse the previously compiled QNN context model: this skips
                # graph conversion/finalization on the next session load.
                effective_model = str(ctx_path)
                cache_state["used_cached_ctx"] = True
            else:
                # First run: let QNN EP compile the graph and embed the
                # resulting context binary into a single cached ONNX file.
                for key, value in (
                    ("ep.context_enable", "1"),
                    ("ep.context_file_path", str(ctx_path)),
                    ("ep.context_embed_mode", "1"),
                ):
                    so.add_session_config_entry(key, value)
                    session_config[key] = value
        if spec.id == "openvino" and availability.mode == "openvino_plugin":
            device_obj = _find_openvino_npu_device(runtime)
            if device_obj is None:
                raise RuntimeError("OpenVINO plugin EP has no NPU device to bind")
            options = _default_provider_options(spec, availability, mode, model_hash, use_cache)
            if "load_config" in overrides:
                options.pop("load_config", None)
            options.update(overrides)
            so.add_provider_for_devices([device_obj], options)
            session = ort.InferenceSession(effective_model, sess_options=so)
            return session, options, session_config

        options = _default_provider_options(spec, availability, mode, model_hash, use_cache)
        options.update(overrides)
        # Session-level options can be passed via provider_options keys
        # prefixed with "session." (ORT session config) or "ep.context_"
        # (EP context/compilation cache entries).
        for key in list(options.keys()):
            if key.startswith("session.") or key.startswith("ep.context_"):
                value = options.pop(key)
                so.add_session_config_entry(key, value)
                session_config[key] = value
        if options:
            session = ort.InferenceSession(effective_model, sess_options=so, providers=[(ep_name, options)])
        else:
            session = ort.InferenceSession(effective_model, sess_options=so, providers=[ep_name])
        return session, options, session_config

    qnn_auto_context = (
        spec.id == "qnn"
        and "ep.context_enable" not in overrides
        and "ep.context_file_path" not in overrides
    )
    cache_state: Dict[str, Any] = {"used_cached_ctx": False, "ctx_path": None}
    cache_retry = False
    try:
        session, options, session_config = open_session(cache_dir)
    except Exception as first_exc:
        used_cached_ctx = bool(cache_state["used_cached_ctx"])
        stale_ctx_path = cache_state.get("ctx_path")
        if cache_dir is not None and _can_retry_without_cache(spec, availability, overrides):
            try:
                session, options, session_config = open_session(None)
                cache_retry = True
            except Exception as exc:
                raise SessionCreationError(
                    f"{spec.name} ({ep_name}) failed to create a session: {truncate(str(exc), 600)}"
                ) from exc
            if used_cached_ctx and isinstance(stale_ctx_path, Path):
                # The cached context model was unusable (e.g. after a driver,
                # runtime or format change). Drop it so the next cached run
                # recompiles a fresh one; this run uses the original model.
                try:
                    stale_ctx_path.unlink()
                except OSError:
                    pass
        else:
            raise SessionCreationError(
                f"{spec.name} ({ep_name}) failed to create a session: {truncate(str(first_exc), 600)}"
            ) from first_exc

    try:
        ep_used = [str(ep) for ep in session.get_providers()]
    except Exception:
        ep_used = [ep_name]
    return SessionBundle(
        session=session,
        provider_id=spec.id,
        provider_name=spec.name,
        tier=spec.tier,
        ep_used=ep_used,
        ep_name=ep_name,
        mode=availability.mode,
        options=options,
        session_config=session_config,
        model=model_arg if isinstance(model_arg, str) else "<bytes>",
        model_hash=model_hash,
        session_mode=mode,
        cache_retry=cache_retry,
    )
