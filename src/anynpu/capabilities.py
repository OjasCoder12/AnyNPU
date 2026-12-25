"""Capability-based backend declarations and versioned provider contract.

Every backend exposes device discovery, identity, supported operations,
tensor formats, data types, quantization formats, memory capabilities,
dynamic-shape support, synchronization, graph compilation, and separate
inference/training capability declarations.

Capabilities are deliberately conservative: a capability is listed only when
the adapter supports it; ``validation`` records whether it is verified on local
hardware, pending hardware validation, or only contract-tested. Provider
availability is never used as evidence that operations executed on an
accelerator (use :mod:`anynpu.profiling` for execution attribution).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import CPU, HardwareReport, ProviderSpec
from .providers import BACKEND_CONTRACT_VERSION

FEATURE_IMPLEMENTED_VERIFIED = "implemented_and_verified"
FEATURE_HARDWARE_PENDING = "implemented_hardware_validation_pending"
FEATURE_PARTIAL = "partially_implemented"
FEATURE_NOT_IMPLEMENTED = "not_implemented"
FEATURE_UNSUPPORTED = "unsupported"
FEATURE_REQUIRES_PROFILE = "requires_execution_profile"


@dataclass(frozen=True)
class MemoryCapabilities:
    host_memory: bool
    device_memory: bool
    unified_memory: bool
    shared_memory: bool
    zero_copy: bool
    capacity_bytes: Optional[int]
    allocation_tracking: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "host_memory": self.host_memory,
            "device_memory": self.device_memory,
            "unified_memory": self.unified_memory,
            "shared_memory": self.shared_memory,
            "zero_copy": self.zero_copy,
            "capacity_bytes": self.capacity_bytes,
            "allocation_tracking": self.allocation_tracking,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SynchronizationCapabilities:
    device_sync: bool
    streams: bool
    events: bool
    explicit_sync: str = "synchronous_session_run"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_sync": self.device_sync,
            "streams": self.streams,
            "events": self.events,
            "explicit_sync": self.explicit_sync,
        }


@dataclass(frozen=True)
class TrainingCapabilities:
    supported: bool
    gradients: str
    mixed_precision: str
    optimizers: Tuple[str, ...]
    feature_extraction_supported: bool
    feature_extraction_status: str
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "supported": self.supported,
            "gradients": self.gradients,
            "mixed_precision": self.mixed_precision,
            "optimizers": list(self.optimizers),
            "feature_extraction_supported": self.feature_extraction_supported,
            "feature_extraction_status": self.feature_extraction_status,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class BackendCapabilities:
    provider_id: str
    tier: str
    contract_version: int
    runtime: str
    runtime_version: str
    driver_version: Optional[str]
    firmware_version: Optional[str]
    inference_status: str
    ops: Tuple[str, ...]
    op_support_evidence: str
    tensor_formats: Tuple[str, ...]
    dtypes: Tuple[str, ...]
    quantization_formats: Tuple[str, ...]
    memory: MemoryCapabilities
    dynamic_shapes: str
    synchronization: SynchronizationCapabilities
    graph_compilation: str
    graph_compilation_cache: bool
    training: TrainingCapabilities
    validation: Dict[str, str] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "tier": self.tier,
            "contract_version": self.contract_version,
            "runtime": self.runtime,
            "runtime_version": self.runtime_version,
            "driver_version": self.driver_version,
            "firmware_version": self.firmware_version,
            "inference_status": self.inference_status,
            "ops": list(self.ops),
            "op_support_evidence": self.op_support_evidence,
            "tensor_formats": list(self.tensor_formats),
            "dtypes": list(self.dtypes),
            "quantization_formats": list(self.quantization_formats),
            "memory": self.memory.to_dict(),
            "dynamic_shapes": self.dynamic_shapes,
            "synchronization": self.synchronization.to_dict(),
            "graph_compilation": self.graph_compilation,
            "graph_compilation_cache": self.graph_compilation_cache,
            "training": self.training.to_dict(),
            "validation": dict(self.validation),
            "notes": list(self.notes),
        }


# Adapter-level declarations per built-in provider. These describe what the
# AnyNPU ONNX Runtime adapter configures and what tests cover; they are not
# vendor marketing claims about every operator.
_PROVIDER_DECLARATIONS: Dict[str, Dict[str, Any]] = {
    "cpu": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8", "qdq_uint16", "qdq_int8", "dynamic_int8"),
        "dynamic_shapes": "full",
        "graph_compilation": "none",
        "graph_compilation_cache": False,
        "quantization_status": FEATURE_IMPLEMENTED_VERIFIED,
        "feature_extraction_status": FEATURE_IMPLEMENTED_VERIFIED,
    },
    "coreml": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8",),
        "dynamic_shapes": "full",
        "graph_compilation": "full",
        "graph_compilation_cache": True,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "qnn": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8", "qdq_uint16", "qdq_int8"),
        "dynamic_shapes": "partial",
        "graph_compilation": "full",
        "graph_compilation_cache": True,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "openvino": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8",),
        "dynamic_shapes": "partial",
        "graph_compilation": "full",
        "graph_compilation_cache": True,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "vitisai": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8", "qdq_uint16"),
        "dynamic_shapes": "partial",
        "graph_compilation": "full",
        "graph_compilation_cache": True,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "nnapi": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8",),
        "dynamic_shapes": "partial",
        "graph_compilation": "partial",
        "graph_compilation_cache": False,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "cuda": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8", "dynamic_int8"),
        "dynamic_shapes": "full",
        "graph_compilation": "none",
        "graph_compilation_cache": False,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "rocm": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8",),
        "dynamic_shapes": "full",
        "graph_compilation": "none",
        "graph_compilation_cache": False,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
    "directml": {
        "dtypes": ("fp32",),
        "quantization_formats": ("qdq_uint8",),
        "dynamic_shapes": "full",
        "graph_compilation": "none",
        "graph_compilation_cache": False,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    },
}


def _conservative_declaration() -> Dict[str, Any]:
    """Third-party providers declare only the minimum until conformance-tested."""
    return {
        "dtypes": ("fp32",),
        "quantization_formats": (),
        "dynamic_shapes": "unknown",
        "graph_compilation": "unknown",
        "graph_compilation_cache": False,
        "quantization_status": FEATURE_HARDWARE_PENDING,
        "feature_extraction_status": FEATURE_HARDWARE_PENDING,
    }


def _package_version(name: str) -> Optional[str]:
    try:
        import importlib.metadata

        return importlib.metadata.version(name)
    except Exception:
        return None


def runtime_versions_for(spec: ProviderSpec, runtime: Any) -> Dict[str, Optional[str]]:
    """Collect runtime/plugin versions relevant to a provider (never fabricated)."""
    versions: Dict[str, Optional[str]] = {
        "onnxruntime": getattr(runtime, "ort_version", None) or None,
    }
    if spec.id == "openvino":
        versions["onnxruntime-ep-openvino"] = _package_version("onnxruntime-ep-openvino")
        versions["openvino"] = _package_version("openvino")
    elif spec.id == "qnn":
        versions["onnxruntime-qnn"] = _package_version("onnxruntime-qnn")
    elif spec.id == "directml":
        versions["onnxruntime-directml"] = _package_version("onnxruntime-directml")
    elif spec.id in ("cuda", "rocm"):
        versions["onnxruntime-gpu"] = _package_version("onnxruntime-gpu")
    return versions


def provider_capabilities(
    spec: ProviderSpec,
    availability: Any,
    hardware: HardwareReport,
    runtime: Any,
    *,
    verified_ops: Optional[Sequence[str]] = None,
) -> BackendCapabilities:
    """Build the honest capability declaration for one provider adapter."""
    declaration = _PROVIDER_DECLARATIONS.get(spec.id, _conservative_declaration())
    is_builtin_verified = spec.id == "cpu"
    inference_status = (
        FEATURE_IMPLEMENTED_VERIFIED
        if is_builtin_verified and getattr(availability, "available", False)
        else (FEATURE_HARDWARE_PENDING if getattr(availability, "available", False) else FEATURE_UNSUPPORTED)
    )
    runtime_version = str(getattr(runtime, "ort_version", "") or "not-installed")
    capacity_bytes = (
        int(hardware.memory_gb * 1024 * 1024 * 1024) if hardware.memory_gb else None
    )
    unified = spec.tier == CPU or spec.id == "coreml"
    memory = MemoryCapabilities(
        host_memory=True,
        device_memory=spec.tier != CPU,
        unified_memory=unified,
        shared_memory=False,
        zero_copy=False,
        capacity_bytes=capacity_bytes,
        allocation_tracking=True,
        notes=(
            "zero_copy is false: ONNX Runtime providers may copy inputs/outputs; "
            "AnyNPU does not claim hidden zero-copy. Use anynpu.memory for explicit "
            "tracked buffers and transfer accounting."
        ),
    )
    dtypes = tuple(declaration["dtypes"])
    if verified_ops is not None:
        ops: Tuple[str, ...] = tuple(verified_ops)
        evidence = "ops observed in execution profile (per-node provider attribution)"
    else:
        ops = ("onnx_standard_ops",)
        evidence = (
            "static op lists are not exposed by ONNX Runtime; actual per-op placement "
            "is measured with `anynpu profile` (provider attribution from runtime trace)"
        )
    training = TrainingCapabilities(
        supported=False,
        gradients=FEATURE_NOT_IMPLEMENTED,
        mixed_precision=FEATURE_NOT_IMPLEMENTED,
        optimizers=(),
        feature_extraction_supported=True,
        feature_extraction_status=declaration["feature_extraction_status"],
        notes=(
            "Inference provider adapter declares inference capabilities only. "
            "PyTorch training capabilities are detected separately by "
            "anynpu.training / anynpu.training_engine; frozen-backbone feature "
            "extraction (train-head) uses this inference provider with a CPU-trained head."
        ),
    )
    validation = {
        "inference": inference_status,
        "execution_attribution": FEATURE_REQUIRES_PROFILE,
        "operation_list": FEATURE_REQUIRES_PROFILE,
        "dtypes": (
            FEATURE_IMPLEMENTED_VERIFIED if spec.id == "cpu" else FEATURE_HARDWARE_PENDING
        ),
        "quantization": declaration["quantization_status"],
        "dynamic_shapes": (
            FEATURE_IMPLEMENTED_VERIFIED
            if declaration["dynamic_shapes"] == "full" and spec.id == "cpu"
            else FEATURE_HARDWARE_PENDING
        ),
        "zero_copy": FEATURE_NOT_IMPLEMENTED,
        "training": FEATURE_NOT_IMPLEMENTED,
        "feature_extraction": declaration["feature_extraction_status"],
    }
    return BackendCapabilities(
        provider_id=spec.id,
        tier=spec.tier,
        contract_version=spec.contract_version,
        runtime=spec.runtime,
        runtime_version=runtime_version,
        driver_version=None,
        firmware_version=None,
        inference_status=inference_status,
        ops=ops,
        op_support_evidence=evidence,
        tensor_formats=("dense_row_major",),
        dtypes=dtypes,
        quantization_formats=tuple(declaration["quantization_formats"]),
        memory=memory,
        dynamic_shapes=str(declaration["dynamic_shapes"]),
        synchronization=SynchronizationCapabilities(
            device_sync=True,
            streams=False,
            events=False,
            explicit_sync="synchronous session.run; provider-internal streams are not exposed",
        ),
        graph_compilation=str(declaration["graph_compilation"]),
        graph_compilation_cache=bool(declaration["graph_compilation_cache"]),
        training=training,
        validation=validation,
        notes=tuple(
            part
            for part in (
                spec.notes,
                "Capability declarations describe the AnyNPU adapter; verify per-op "
                "execution with `anynpu profile` rather than assuming provider availability.",
            )
            if part
        ),
    )


def _provider_availability(driver: Any, spec: ProviderSpec) -> Any:
    from .runtime import provider_availability

    return provider_availability(driver.runtime, spec, driver.hardware)


def capabilities_for_driver(
    driver: Any,
    provider_ids: Optional[Iterable[str]] = None,
    *,
    verified_ops: Optional[Dict[str, Sequence[str]]] = None,
) -> List[BackendCapabilities]:
    """Return capability declarations for selected (or all) registered providers."""
    from .providers import all_providers, resolve_provider_id
    from .errors import ProviderNotFoundError

    if provider_ids is None:
        specs = all_providers()
    else:
        specs = []
        for raw in provider_ids:
            resolved = resolve_provider_id(raw) or raw
            spec = next((p for p in all_providers() if p.id == resolved), None)
            if spec is None:
                raise ProviderNotFoundError(f"Unknown provider {raw!r}")
            specs.append(spec)
    result: List[BackendCapabilities] = []
    for spec in specs:
        availability = _provider_availability(driver, spec)
        result.append(
            provider_capabilities(
                spec,
                availability,
                driver.hardware,
                driver.runtime,
                verified_ops=(verified_ops or {}).get(spec.id),
            )
        )
    return result


def capabilities_report(
    driver: Any, provider_ids: Optional[Iterable[str]] = None
) -> Dict[str, Any]:
    """JSON-ready capability report for the runtime."""
    from ._native import native_status
    from .providers import plugin_diagnostics

    capabilities = capabilities_for_driver(driver, provider_ids)
    return {
        "backend_contract_version": BACKEND_CONTRACT_VERSION,
        "providers": [cap.to_dict() for cap in capabilities],
        "plugin_diagnostics": plugin_diagnostics(),
        "native_core": native_status(),
        "note": (
            "Availability is not execution proof. Use `anynpu profile` to attribute "
            "operations to devices and classify NPU_FULL/GPU_FULL/CPU_FULL/HYBRID/FALLBACK."
        ),
    }
