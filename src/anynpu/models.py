"""Shared data models for AnyNPU."""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


NPU = "npu"
GPU = "gpu"
CPU = "cpu"
TIERS = (NPU, GPU, CPU)


def _clean(value: Any) -> Any:
    """Recursively convert dataclass values into JSON-friendly primitives."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def normalize_machine(machine: str) -> str:
    """Normalise architecture names so install hints and cache keys match."""
    value = (machine or "").strip().lower()
    if value in ("amd64", "x86_64", "x64", "x86-64"):
        return "x64"
    if value in ("arm64", "aarch64", "armv8", "armv8l"):
        return "arm64"
    if value in ("x86", "i386", "i686"):
        return "x86"
    return value


def platform_slug(system: str, machine: str) -> str:
    system_key = (system or "").strip().lower() or "unknown"
    if system_key == "darwin":
        system_key = "macos"
    machine_key = normalize_machine(machine) or "unknown"
    return f"{system_key}-{machine_key}"


@dataclass
class HardwareDevice:
    """A hardware accelerator (or CPU) found on the machine.

    ``confidence`` is ``"confirmed"`` when the operating system or a runtime
    reported the device directly, and ``"inferred"`` when it was deduced from
    the CPU/SoC model. Callers should show that distinction to users.
    """

    kind: str
    vendor: str
    name: str
    detail: str = ""
    confidence: str = "confirmed"
    source: str = ""
    runtime_hint: Optional[str] = None

    @property
    def is_npu(self) -> bool:
        return self.kind == NPU

    @property
    def confirmed(self) -> bool:
        return self.confidence == "confirmed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "vendor": self.vendor,
            "name": self.name,
            "detail": self.detail,
            "confidence": self.confidence,
            "source": self.source,
            "runtime_hint": self.runtime_hint,
        }


@dataclass
class HardwareReport:
    """Result of scanning the machine for NPUs and other accelerators."""

    system: str
    release: str
    machine: str
    processor: str
    devices: List[HardwareDevice] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    memory_gb: Optional[float] = None

    @property
    def npus(self) -> List[HardwareDevice]:
        return [d for d in self.devices if d.kind == NPU]

    @property
    def has_npu(self) -> bool:
        return bool(self.npus)

    @property
    def npu_vendors(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for device in self.npus:
            if device.vendor not in seen:
                seen.append(device.vendor)
        return tuple(seen)

    @property
    def slug(self) -> str:
        """Compact platform slug used in cache keys, e.g. ``windows-arm64``."""
        return platform_slug(self.system, self.machine)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system": self.system,
            "release": self.release,
            "machine": self.machine,
            "processor": self.processor,
            "memory_gb": self.memory_gb,
            "devices": [d.to_dict() for d in self.devices],
            "npus": [d.to_dict() for d in self.npus],
            "notes": list(self.notes),
        }


@dataclass
class ProviderSpec:
    """Description of one acceleration provider known to AnyNPU.

    A provider maps to an ONNX Runtime execution provider (or a plugin EP
    package) plus the tuning defaults AnyNPU applies for it. Third-party
    packages can register additional ``runtime="ort"`` providers through the
    ``anynpu.providers`` entry-point group or :func:`anynpu.providers.register`.
    """

    id: str
    name: str
    tier: str
    priority: int
    summary: str
    runtime: str = "ort"
    ep_names: Tuple[str, ...] = ()
    vendors: Tuple[str, ...] = ()
    install_hints: Tuple[Tuple[str, str], ...] = ()
    homepage: str = ""
    notes: str = ""
    quantized_model_hint: bool = False
    builtin: bool = True
    contract_version: int = 1
    min_ort_version: Optional[str] = None

    @property
    def is_npu(self) -> bool:
        return self.tier == NPU

    def install_hint(self, system: str, machine: str) -> str:
        """Return the best install hint for this OS/architecture."""
        slug = platform_slug(system, machine)
        prefix = slug.split("-", 1)[0]
        table = dict(self.install_hints)
        for key in (slug, f"{prefix}-*", "*"):
            if key in table:
                return table[key]
        if self.homepage:
            return f"See {self.homepage}"
        return "No install instructions available."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "tier": self.tier,
            "priority": self.priority,
            "runtime": self.runtime,
            "ep_names": list(self.ep_names),
            "vendors": list(self.vendors),
            "summary": self.summary,
            "homepage": self.homepage,
            "notes": self.notes,
            "quantized_model_hint": self.quantized_model_hint,
            "builtin": self.builtin,
            "contract_version": self.contract_version,
            "min_ort_version": self.min_ort_version,
        }


@dataclass
class Attempt:
    """One execution-provider attempt made while creating a session."""

    provider_id: str
    provider_name: str
    success: bool
    elapsed_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "success": self.success,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "error": self.error,
        }


@dataclass
class ParityResult:
    """Numerical agreement between two runs of the same model."""

    ok: bool
    max_abs_diff: Optional[float] = None
    max_rel_diff: Optional[float] = None
    atol: float = 1e-2
    rtol: float = 1e-2
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "atol": self.atol,
            "rtol": self.rtol,
            "detail": self.detail,
        }


@dataclass
class BenchmarkResult:
    """Latency/throughput/statistics measurement for one provider on one model.

    Extended workload-aware fields default to ``None`` when a metric cannot be
    measured honestly (for example accelerator utilization or energy without
    hardware counters). ``execution_state`` stays ``None`` until verified with
    :mod:`anynpu.profiling`; provider availability alone is never execution
    proof.
    """

    provider_id: str
    provider_name: str
    tier: str
    ep_used: List[str] = field(default_factory=list)
    mean_ms: Optional[float] = None
    median_ms: Optional[float] = None
    min_ms: Optional[float] = None
    p95_ms: Optional[float] = None
    throughput_per_s: Optional[float] = None
    load_ms: Optional[float] = None
    runs: int = 0
    warmup: int = 0
    parity: Optional[ParityResult] = None
    error: str = ""
    selected: bool = False
    cold_start_ms: Optional[float] = None
    warmup_mean_ms: Optional[float] = None
    trials: int = 1
    trial_medians_ms: List[float] = field(default_factory=list)
    samples_ms: List[float] = field(default_factory=list)
    stddev_ms: Optional[float] = None
    median_ci_low_ms: Optional[float] = None
    median_ci_high_ms: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    cpu_utilization_pct: Optional[float] = None
    accelerator_utilization_pct: Optional[float] = None
    transfer_overhead_ms: Optional[float] = None
    energy_joules: Optional[float] = None
    power_state: Optional[str] = None
    workload: Optional[Dict[str, Any]] = None
    execution_state: Optional[str] = None
    execution_verified: bool = False

    @property
    def ok(self) -> bool:
        return not self.error and self.mean_ms is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "tier": self.tier,
            "ep_used": list(self.ep_used),
            "mean_ms": None if self.mean_ms is None else round(self.mean_ms, 4),
            "median_ms": None if self.median_ms is None else round(self.median_ms, 4),
            "min_ms": None if self.min_ms is None else round(self.min_ms, 4),
            "p95_ms": None if self.p95_ms is None else round(self.p95_ms, 4),
            "throughput_per_s": None
            if self.throughput_per_s is None
            else round(self.throughput_per_s, 3),
            "load_ms": None if self.load_ms is None else round(self.load_ms, 3),
            "runs": self.runs,
            "warmup": self.warmup,
            "parity": None if self.parity is None else self.parity.to_dict(),
            "error": self.error,
            "selected": self.selected,
            "cold_start_ms": None if self.cold_start_ms is None else round(self.cold_start_ms, 4),
            "warmup_mean_ms": None
            if self.warmup_mean_ms is None
            else round(self.warmup_mean_ms, 4),
            "trials": self.trials,
            "trial_medians_ms": [round(v, 4) for v in self.trial_medians_ms],
            "samples_ms": [round(v, 4) for v in self.samples_ms],
            "stddev_ms": None if self.stddev_ms is None else round(self.stddev_ms, 4),
            "median_ci_low_ms": None
            if self.median_ci_low_ms is None
            else round(self.median_ci_low_ms, 4),
            "median_ci_high_ms": None
            if self.median_ci_high_ms is None
            else round(self.median_ci_high_ms, 4),
            "peak_memory_mb": None if self.peak_memory_mb is None else round(self.peak_memory_mb, 3),
            "cpu_utilization_pct": None
            if self.cpu_utilization_pct is None
            else round(self.cpu_utilization_pct, 2),
            "accelerator_utilization_pct": self.accelerator_utilization_pct,
            "transfer_overhead_ms": None
            if self.transfer_overhead_ms is None
            else round(self.transfer_overhead_ms, 4),
            "energy_joules": self.energy_joules,
            "power_state": self.power_state,
            "workload": self.workload,
            "execution_state": self.execution_state,
            "execution_verified": self.execution_verified,
        }


@dataclass
class PlatformInfo:
    """Lightweight snapshot of the current platform."""

    system: str
    release: str
    machine: str
    python: str
    processor: str

    @classmethod
    def current(cls) -> "PlatformInfo":
        return cls(
            system=platform.system(),
            release=platform.release(),
            machine=platform.machine(),
            python=platform.python_version(),
            processor=platform.processor() or "",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system": self.system,
            "release": self.release,
            "machine": self.machine,
            "python": self.python,
            "processor": self.processor,
        }
