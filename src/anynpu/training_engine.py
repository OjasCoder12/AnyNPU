"""Adaptive Training Engine (ATE): profile -> search -> diagnose -> execute.

Traditional training helpers pick a device and stop there. This module adds an
explainable optimisation loop for PyTorch training:

1. **Profile** the selected device (CUDA/ROCm, XPU, MPS, NPU plugins, CPU):
   supported precisions, TF32/fused-optimizer/threads/oneDNN capabilities.
2. **Search** acceleration policies with successive halving: precision
   (fp32/bf16/fp16), micro-batch x gradient-accumulation trade-offs at a fixed
   effective batch, CPU thread counts, optimizer modes, TF32, fp16 reduction,
   channels-last and optional torch.compile. Up to N distinct trials (for
   example 100) can be requested; a short screening pass is followed by a
   longer re-measurement of the best finalists.
3. **Diagnose** the bottleneck from the measured evidence (precision-bound,
   CPU thread scaling, step/launch overhead, optimizer overhead, memory layout
   or baseline-optimal) and record failed trials.
4. **Execute** the selected policy with mixed precision, gradient
   accumulation, gradient clipping, LRU-free checkpointing and resume.

The goal is measurable, explainable speedups for the workload at hand, not a
claim of universal optimality: every decision is backed by measured step times
stored in :class:`AutoTuneReport`.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .errors import TrainingError
from .utils import truncate

_SELECTION_MARGIN = 0.005  # a searched policy must beat baseline by >0.5% to win
_POLICY_FORMAT = "anynpu-training-policy-v1"
_CHECKPOINT_FORMAT = "anynpu-training-checkpoint-v1"


def _torch(torch_module: Any = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        import torch  # type: ignore

        return torch
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise TrainingError(
            'PyTorch is not installed. Install with: pip install "anynpu[train]" (or pip install torch).'
        ) from exc


def _resolve_torch_device(device: Any, torch: Any) -> Any:
    """Accept a TrainingDevice-like object, device string or torch.device."""
    if isinstance(device, torch.device):
        return device
    raw = getattr(device, "id", device)
    try:
        return torch.device(str(raw))
    except Exception as exc:
        raise TrainingError(f"Invalid training device {raw!r}: {excinfo(exc)}") from exc


def _probe_adamw_mode(torch: Any, device_id: str, mode: str) -> bool:
    """Return True if AdamW supports an optimizer mode on this device/torch build."""
    try:
        target = torch.device(device_id)
        parameter = torch.nn.Parameter(torch.zeros(2, device=target))
        kwargs: Dict[str, Any] = {"lr": 1e-3}
        if mode == "fused":
            kwargs["fused"] = True
        elif mode == "foreach":
            kwargs["foreach"] = True
        elif mode == "legacy":
            kwargs["foreach"] = False
        torch.optim.AdamW([parameter], **kwargs)
        return True
    except Exception:
        return False


def _core_counts() -> Tuple[int, int]:
    logical = os.cpu_count() or 1
    physical = logical
    try:
        import psutil  # type: ignore

        detected = psutil.cpu_count(logical=False)
        if detected:
            physical = int(detected)
    except Exception:
        if sys.platform == "darwin":
            try:
                out = subprocess.run(
                    ["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=2
                ).stdout.strip()
                if out.isdigit():
                    physical = int(out)
            except Exception:
                pass
    return logical, max(1, min(int(physical), logical))


@dataclass(frozen=True)
class DeviceProfile:
    """Hardware/runtime capabilities relevant to training acceleration."""

    device_id: str
    device_type: str
    name: str
    backend: str
    kind: str
    torch_version: str
    accelerator: bool
    precision_options: Tuple[str, ...]
    supports_bf16: bool
    supports_fp16: bool
    supports_tf32: bool
    supports_fused_optimizer: bool
    supports_optimizer_foreach: bool
    supports_mkldnn_control: bool
    supports_channels_last: bool
    supports_compile: bool
    supports_grad_scaler: bool
    supports_pin_memory: bool
    logical_cores: int
    physical_cores: int
    cpu_threads: int
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["precision_options"] = list(self.precision_options)
        data["notes"] = list(self.notes)
        return data


def probe_device_profile(device: Any, torch_module: Any = None) -> DeviceProfile:
    """Inspect what acceleration a selected training device actually supports."""
    torch = _torch(torch_module)
    device_id = str(getattr(device, "id", device))
    device_type = device_id.split(":", 1)[0].lower() or "cpu"
    name = str(getattr(device, "name", device_id))
    backend = str(getattr(device, "backend", f"torch_{device_type}"))
    kind = str(getattr(device, "kind", "cpu" if device_type == "cpu" else "gpu"))
    logical, physical = _core_counts()
    try:
        cpu_threads = int(torch.get_num_threads())
    except Exception:
        cpu_threads = logical
    version = str(getattr(torch, "__version__", "unknown"))
    has_compile = hasattr(torch, "compile")

    def _mkldnn_available() -> bool:
        try:
            return bool(torch.backends.mkldnn.is_available()) and hasattr(torch.backends.mkldnn, "enabled")
        except Exception:
            return False

    if device_type == "cpu":
        return DeviceProfile(
            device_id=device_id, device_type=device_type, name=name, backend=backend, kind=kind,
            torch_version=version, accelerator=False,
            precision_options=("fp32", "bf16"),
            supports_bf16=True, supports_fp16=False, supports_tf32=False,
            supports_fused_optimizer=_probe_adamw_mode(torch, device_id, "fused"),
            supports_optimizer_foreach=_probe_adamw_mode(torch, device_id, "foreach"),
            supports_mkldnn_control=_mkldnn_available(), supports_channels_last=True,
            supports_compile=has_compile, supports_grad_scaler=False, supports_pin_memory=False,
            logical_cores=logical, physical_cores=physical, cpu_threads=cpu_threads,
            notes=("CPU acceleration: thread tuning, oneDNN/MKLDNN toggle, bf16 autocast, channels_last and optional torch.compile.",),
        )

    if device_type == "cuda":
        try:
            bf16 = bool(torch.cuda.is_bf16_supported())
        except Exception:
            try:
                bf16 = float(torch.cuda.get_device_capability(0)[0]) >= 8.0
            except Exception:
                bf16 = False
        precisions: List[str] = ["fp32"]
        if bf16:
            precisions.append("bf16")
        precisions.append("fp16")
        tf32 = False
        try:
            tf32 = hasattr(torch.backends.cuda.matmul, "allow_tf32")
        except Exception:
            tf32 = False
        is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
        notes_list = [
            "CUDA acceleration: mixed precision (bf16 Tensor Cores / fp16 + GradScaler), fused AdamW, TF32, channels_last and optional torch.compile."
            if not is_hip
            else "ROCm acceleration: mixed precision and fused/foreach optimizer modes where supported."
        ]
        return DeviceProfile(
            device_id=device_id, device_type=device_type, name=name, backend=backend, kind=kind,
            torch_version=version, accelerator=True, precision_options=tuple(precisions),
            supports_bf16=bf16, supports_fp16=True, supports_tf32=tf32,
            supports_fused_optimizer=_probe_adamw_mode(torch, device_id, "fused"),
            supports_optimizer_foreach=_probe_adamw_mode(torch, device_id, "foreach"),
            supports_mkldnn_control=False, supports_channels_last=True,
            supports_compile=has_compile, supports_grad_scaler=True, supports_pin_memory=True,
            logical_cores=logical, physical_cores=physical, cpu_threads=cpu_threads,
            notes=tuple(notes_list),
        )

    if device_type == "xpu":
        return DeviceProfile(
            device_id=device_id, device_type=device_type, name=name, backend=backend, kind=kind,
            torch_version=version, accelerator=True,
            precision_options=("fp32", "bf16", "fp16"),
            supports_bf16=True, supports_fp16=True, supports_tf32=False,
            supports_fused_optimizer=_probe_adamw_mode(torch, device_id, "fused"),
            supports_optimizer_foreach=_probe_adamw_mode(torch, device_id, "foreach"),
            supports_mkldnn_control=False, supports_channels_last=True,
            supports_compile=has_compile, supports_grad_scaler=False, supports_pin_memory=True,
            logical_cores=logical, physical_cores=physical, cpu_threads=cpu_threads,
            notes=("Intel XPU acceleration: autocast bf16/fp16, optimizer modes, channels_last; trials skip unsupported options.",),
        )

    if device_type == "mps":
        return DeviceProfile(
            device_id=device_id, device_type=device_type, name=name, backend=backend, kind=kind,
            torch_version=version, accelerator=True, precision_options=("fp32", "fp16"),
            supports_bf16=False, supports_fp16=True, supports_tf32=False,
            supports_fused_optimizer=_probe_adamw_mode(torch, device_id, "fused"),
            supports_optimizer_foreach=_probe_adamw_mode(torch, device_id, "foreach"),
            supports_mkldnn_control=False, supports_channels_last=False,
            supports_compile=has_compile, supports_grad_scaler=False, supports_pin_memory=False,
            logical_cores=logical, physical_cores=physical, cpu_threads=cpu_threads,
            notes=("Apple MPS acceleration: fp16 autocast candidates are validated by trials; the Neural Engine is not exposed to PyTorch training.",),
        )

    # Vendor PyTorch plugins (torch_npu, torch_mlu, habana HPU, DirectML...).
    return DeviceProfile(
        device_id=device_id, device_type=device_type, name=name, backend=backend, kind=kind,
        torch_version=version, accelerator=True, precision_options=("fp32", "bf16", "fp16"),
        supports_bf16=True, supports_fp16=True, supports_tf32=False,
        supports_fused_optimizer=_probe_adamw_mode(torch, device_id, "fused"),
        supports_optimizer_foreach=_probe_adamw_mode(torch, device_id, "foreach"),
        supports_mkldnn_control=False, supports_channels_last=True,
        supports_compile=False, supports_grad_scaler=False, supports_pin_memory=True,
        logical_cores=logical, physical_cores=physical, cpu_threads=cpu_threads,
        notes=(
            f"{device_type.upper()} acceleration: bf16/fp16 and optimizer-mode candidates are validated during trials; "
            "unsupported combinations fail gracefully and are reported.",
        ),
    )


@dataclass(frozen=True)
class TrainingPolicy:
    """A reproducible acceleration policy for one training workload."""

    device_id: str = ""
    device_type: str = "cpu"
    precision: str = "fp32"
    micro_batch_size: int = 32
    grad_accum_steps: int = 1
    threads: Optional[int] = None
    optimizer_mode: str = "default"
    mkldnn: Optional[bool] = None
    allow_tf32: Optional[bool] = None
    fp16_reduced_precision_reduction: Optional[bool] = None
    channels_last: bool = False
    compile: bool = False
    source: str = "manual"

    @property
    def effective_batch_size(self) -> int:
        return int(self.micro_batch_size) * int(self.grad_accum_steps)

    @property
    def label(self) -> str:
        bits = [self.precision, f"mb{self.micro_batch_size}x{self.grad_accum_steps}", f"opt={self.optimizer_mode}"]
        if self.threads is not None:
            bits.append(f"threads={self.threads}")
        if self.mkldnn is not None:
            bits.append(f"mkldnn={'on' if self.mkldnn else 'off'}")
        if self.allow_tf32 is not None:
            bits.append(f"tf32={'on' if self.allow_tf32 else 'off'}")
        if self.fp16_reduced_precision_reduction is not None:
            bits.append(f"fp16red={'on' if self.fp16_reduced_precision_reduction else 'off'}")
        if self.channels_last:
            bits.append("channels_last")
        if self.compile:
            bits.append("compile")
        return ",".join(bits)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["effective_batch_size"] = self.effective_batch_size
        data["label"] = self.label
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingPolicy":
        if not isinstance(data, Mapping):
            raise TrainingError("Training policy JSON must be an object.")
        allowed = {
            "device_id", "device_type", "precision", "micro_batch_size", "grad_accum_steps",
            "threads", "optimizer_mode", "mkldnn", "allow_tf32",
            "fp16_reduced_precision_reduction", "channels_last", "compile", "source",
        }
        cleaned = {key: value for key, value in data.items() if key in allowed}
        try:
            policy = cls(**cleaned)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TrainingError(f"Invalid training policy: {exc}") from exc
        if policy.precision not in ("fp32", "bf16", "fp16"):
            raise TrainingError(f"Invalid policy precision {policy.precision!r}")
        if policy.optimizer_mode not in ("default", "foreach", "legacy", "fused"):
            raise TrainingError(f"Invalid policy optimizer_mode {policy.optimizer_mode!r}")
        if int(policy.micro_batch_size) < 1 or int(policy.grad_accum_steps) < 1:
            raise TrainingError("micro_batch_size and grad_accum_steps must be >= 1")
        return policy


def save_policy(path: Any, policy: TrainingPolicy) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": _POLICY_FORMAT, "policy": policy.to_dict()}
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def load_policy(path: Any) -> TrainingPolicy:
    source = Path(path).expanduser()
    if not source.is_file():
        raise TrainingError(f"Training policy file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainingError(f"Could not read training policy {source}: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != _POLICY_FORMAT:
        raise TrainingError(f"{source} is not an AnyNPU training policy file (format={_POLICY_FORMAT!r}).")
    return TrainingPolicy.from_dict(data.get("policy") or {})


def validate_policy(
    policy: TrainingPolicy, profile: DeviceProfile, effective_batch_size: Optional[int] = None
) -> None:
    """Check that a loaded policy can run on ``profile`` (and batch size, if given)."""
    if policy.device_type and policy.device_type != profile.device_type:
        raise TrainingError(
            f"Policy targets device type {policy.device_type!r}, but the selected device is "
            f"{profile.device_type!r} ({profile.device_id})."
        )
    if policy.precision not in profile.precision_options:
        raise TrainingError(
            f"Policy precision {policy.precision!r} is not supported by {profile.device_id} "
            f"(available: {', '.join(profile.precision_options)})."
        )
    if effective_batch_size is not None and policy.effective_batch_size != int(effective_batch_size):
        raise TrainingError(
            f"Policy effective batch size {policy.effective_batch_size} "
            f"({policy.micro_batch_size} x {policy.grad_accum_steps}) does not match the requested "
            f"batch size {int(effective_batch_size)}."
        )


@dataclass
class TrialResult:
    """One measured training policy trial (or the baseline)."""

    policy: TrainingPolicy
    status: str = "ok"                 # ok | failed
    phase: str = "screen"              # baseline | screen | final
    trial_index: int = -1
    step_ms_median: Optional[float] = None
    step_ms_mean: Optional[float] = None
    step_ms_min: Optional[float] = None
    samples_per_s: Optional[float] = None
    steps_measured: int = 0
    peak_memory_mb: Optional[float] = None
    last_loss: Optional[float] = None
    error: str = ""
    selected: bool = False
    screen_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "trial_index": self.trial_index,
            "phase": self.phase,
            "status": self.status,
            "policy": self.policy.to_dict(),
            "step_ms_median": None if self.step_ms_median is None else round(self.step_ms_median, 4),
            "step_ms_mean": None if self.step_ms_mean is None else round(self.step_ms_mean, 4),
            "step_ms_min": None if self.step_ms_min is None else round(self.step_ms_min, 4),
            "samples_per_s": None if self.samples_per_s is None else round(self.samples_per_s, 2),
            "steps_measured": self.steps_measured,
            "peak_memory_mb": None if self.peak_memory_mb is None else round(self.peak_memory_mb, 2),
            "last_loss": None if self.last_loss is None else round(float(self.last_loss), 6),
            "error": self.error,
            "selected": self.selected,
            "screen_ms": None if self.screen_ms is None else round(self.screen_ms, 4),
        }
        return data


@dataclass
class Diagnosis:
    bottleneck: str
    summary: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    findings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AutoTuneReport:
    task_name: str
    profile: DeviceProfile
    trials_requested: int
    trials_evaluated: int
    candidate_space_size: int
    finalist_count: int
    failed_trials: int
    baseline: TrialResult
    best: TrialResult
    speedup_vs_baseline: float
    results: List[TrialResult]
    diagnosis: Diagnosis
    elapsed_s: float
    budget_exhausted: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def best_policy(self) -> TrainingPolicy:
        return self.best.policy

    def top_results(self, limit: int = 8) -> List[TrialResult]:
        ok = [r for r in self.results if r.status == "ok" and r.step_ms_median is not None]
        ok.sort(key=lambda r: (r.phase != "final", r.step_ms_median or float("inf")))
        return ok[:limit]

    def to_dict(self, include_results: bool = True, top_n: int = 8) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "task": self.task_name,
            "device": self.profile.to_dict(),
            "trials_requested": self.trials_requested,
            "trials_evaluated": self.trials_evaluated,
            "candidate_space_size": self.candidate_space_size,
            "finalist_count": self.finalist_count,
            "failed_trials": self.failed_trials,
            "budget_exhausted": self.budget_exhausted,
            "baseline": self.baseline.to_dict(),
            "best": self.best.to_dict(),
            "speedup_vs_baseline": round(self.speedup_vs_baseline, 4),
            "diagnosis": self.diagnosis.to_dict(),
            "elapsed_s": round(self.elapsed_s, 3),
            "top_results": [r.to_dict() for r in self.top_results(top_n)],
            "notes": list(self.notes),
        }
        if include_results:
            data["results"] = [r.to_dict() for r in self.results]
        return data


@dataclass
class TrainingTask:
    """Description of a training workload for tuning and accelerated execution.

    ``make_batches(micro_batch_size, seed)`` must return a fresh iterable of
    ``(inputs, targets)`` pairs. Finite iterables are restarted when exhausted
    (the trainer is step-based; count steps explicitly for epoch semantics).
    Both inputs and targets may be CPU or device tensors; nested tuples/lists/
    dicts of tensors are moved to the selected device automatically.
    """

    make_model: Callable[[], Any]
    make_optimizer: Callable[[Any, TrainingPolicy], Any]
    loss_fn: Callable[[Any, Any], Any]
    make_batches: Callable[[int, int], Iterable[Tuple[Any, Any]]]
    effective_batch_size: int
    supports_channels_last: bool = False
    name: str = "task"


def _require_task(task: TrainingTask) -> None:
    if int(task.effective_batch_size) < 1:
        raise TrainingError("TrainingTask.effective_batch_size must be >= 1")
    if not callable(task.make_model) or not callable(task.make_optimizer) or not callable(task.make_batches):
        raise TrainingError("TrainingTask requires callable make_model, make_optimizer and make_batches.")


def baseline_policy(profile: DeviceProfile, effective_batch_size: int) -> TrainingPolicy:
    """Default-PyTorch-like policy used as the comparison baseline."""
    return TrainingPolicy(
        device_id=profile.device_id, device_type=profile.device_type, precision="fp32",
        micro_batch_size=int(effective_batch_size), grad_accum_steps=1, optimizer_mode="default",
        source="baseline",
    )


def heuristic_policy(
    profile: DeviceProfile,
    effective_batch_size: int,
    *,
    supports_channels_last: bool = False,
    precision: Optional[str] = None,
    source: str = "heuristic",
) -> TrainingPolicy:
    """Best zero-measurement guess for accelerators; CPU stays conservative."""
    if precision is None:
        if profile.device_type == "cuda":
            precision = "bf16" if "bf16" in profile.precision_options else ("fp16" if profile.supports_fp16 else "fp32")
        elif profile.device_type in ("xpu", "npu", "mlu", "hpu", "privateuseone"):
            precision = "bf16" if profile.supports_bf16 else ("fp16" if profile.supports_fp16 else "fp32")
        else:
            precision = "fp32"
    if precision not in profile.precision_options:
        precision = "fp32"
    if profile.supports_fused_optimizer:
        optimizer_mode = "fused"
    elif profile.supports_optimizer_foreach:
        optimizer_mode = "foreach"
    else:
        optimizer_mode = "default"
    return TrainingPolicy(
        device_id=profile.device_id, device_type=profile.device_type, precision=precision,
        micro_batch_size=int(effective_batch_size), grad_accum_steps=1,
        threads=profile.cpu_threads if profile.device_type == "cpu" else None,
        optimizer_mode=optimizer_mode,
        mkldnn=True if profile.device_type == "cpu" and profile.supports_mkldnn_control else None,
        allow_tf32=True if profile.device_type == "cuda" and profile.supports_tf32 else None,
        fp16_reduced_precision_reduction=True if profile.device_type == "cuda" else None,
        channels_last=bool(supports_channels_last and profile.supports_channels_last),
        compile=False, source=source,
    )


def _micro_batch_options(effective_batch_size: int, max_options: int = 5) -> List[int]:
    n = int(effective_batch_size)
    divisors = [d for d in range(1, n + 1) if n % d == 0]
    return sorted(divisors, reverse=True)[:max_options]


def _thread_options(profile: DeviceProfile) -> List[Optional[int]]:
    max_threads = max(1, int(profile.logical_cores))
    ordered = [1, 2, int(profile.physical_cores), int(profile.logical_cores), max(1, int(profile.physical_cores) // 2)]
    result: List[Optional[int]] = []
    seen: set = set()
    for value in ordered:
        value = max(1, min(int(value), max_threads))
        if value not in seen:
            seen.add(value)
            result.append(value)
        if len(result) >= 4:
            break
    return result or [1]


def _policy_key(policy: TrainingPolicy) -> Tuple[Any, ...]:
    return (
        policy.precision, int(policy.micro_batch_size), int(policy.grad_accum_steps),
        policy.threads, policy.optimizer_mode, policy.mkldnn, policy.allow_tf32,
        policy.fp16_reduced_precision_reduction, bool(policy.channels_last), bool(policy.compile),
    )


def generate_candidates(
    profile: DeviceProfile,
    effective_batch_size: int,
    *,
    trials: int,
    supports_channels_last: bool = False,
    allow_compile: bool = False,
    allowed_precisions: Optional[Sequence[str]] = None,
    seed: int = 0,
) -> Tuple[List[TrainingPolicy], int]:
    """Generate up to ``trials`` distinct acceleration policies.

    Returns ``(policies, candidate_space_size)``. The zero-measurement
    heuristic policy is always included first; remaining policies are sampled
    deterministically from the full cartesian search space.
    """
    if int(trials) < 1:
        return [], 0
    precisions = list(profile.precision_options)
    if allowed_precisions:
        wanted = [str(p) for p in allowed_precisions]
        precisions = [p for p in precisions if p in wanted]
        if not precisions:
            raise TrainingError(
                f"None of the requested precisions {wanted} are supported by {profile.device_id} "
                f"(available: {', '.join(profile.precision_options)})."
            )
    micros = _micro_batch_options(effective_batch_size)
    optimizer_modes: List[str] = []
    if profile.supports_fused_optimizer:
        optimizer_modes.append("fused")
    if profile.supports_optimizer_foreach:
        optimizer_modes.extend(["foreach", "legacy"])
    if not optimizer_modes:
        optimizer_modes = ["default"]
    thread_options: List[Optional[int]] = [None]
    if profile.device_type == "cpu":
        thread_options = _thread_options(profile)
    mkldnn_options: List[Optional[bool]] = [True, False] if (profile.device_type == "cpu" and profile.supports_mkldnn_control) else [None]
    tf32_options: List[Optional[bool]] = [True, False] if (profile.device_type == "cuda" and profile.supports_tf32) else [None]
    fp16red_options: List[Optional[bool]] = [True, False] if profile.device_type == "cuda" else [None]
    channels_last_options = [False, True] if (supports_channels_last and profile.supports_channels_last) else [False]
    compile_options = [False, True] if (allow_compile and profile.supports_compile) else [False]

    space: List[TrainingPolicy] = []
    seen: set = set()
    for precision, micro, opt_mode, threads, mkldnn_value, tf32_value, fp16red_value, channels_last, compile_flag in itertools.product(
        precisions, micros, optimizer_modes, thread_options, mkldnn_options, tf32_options, fp16red_options, channels_last_options, compile_options
    ):
        accum = int(effective_batch_size) // int(micro)
        policy = TrainingPolicy(
            device_id=profile.device_id, device_type=profile.device_type, precision=precision,
            micro_batch_size=int(micro), grad_accum_steps=accum, threads=threads,
            optimizer_mode=opt_mode, mkldnn=mkldnn_value, allow_tf32=tf32_value,
            fp16_reduced_precision_reduction=fp16red_value, channels_last=channels_last,
            compile=compile_flag, source="search",
        )
        key = _policy_key(policy)
        if key in seen:
            continue
        seen.add(key)
        space.append(policy)
    space_size = len(space)
    heuristic = heuristic_policy(
        profile, effective_batch_size, supports_channels_last=supports_channels_last, source="search"
    )
    if heuristic.precision not in precisions:
        heuristic = replace(heuristic, precision=precisions[0])
    selected: List[TrainingPolicy] = [heuristic]
    selected_keys = {_policy_key(heuristic)}
    remaining = [p for p in space if _policy_key(p) not in selected_keys]
    rng = random.Random(int(seed))
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, int(trials) - 1)])
    # If the heuristic was not part of the cartesian product (rare), allow one
    # extra slot so exactly min(trials, space_size + 1) policies are returned.
    return selected[: int(trials)], space_size


def _snapshot_runtime(profile: DeviceProfile, torch: Any) -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    try:
        snap["threads"] = int(torch.get_num_threads())
    except Exception:
        snap["threads"] = None
    try:
        snap["mkldnn"] = bool(torch.backends.mkldnn.enabled) if profile.supports_mkldnn_control else None
    except Exception:
        snap["mkldnn"] = None
    try:
        snap["matmul_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32) if profile.supports_tf32 else None
    except Exception:
        snap["matmul_tf32"] = None
    try:
        snap["cudnn_tf32"] = bool(torch.backends.cudnn.allow_tf32) if profile.supports_tf32 else None
    except Exception:
        snap["cudnn_tf32"] = None
    try:
        snap["fp16_red"] = bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction) if profile.device_type == "cuda" else None
    except Exception:
        snap["fp16_red"] = None
    return snap


def _restore_runtime(snap: Mapping[str, Any], profile: DeviceProfile, torch: Any) -> None:
    try:
        if snap.get("threads") is not None:
            torch.set_num_threads(int(snap["threads"]))
    except Exception:
        pass
    try:
        if profile.supports_mkldnn_control and snap.get("mkldnn") is not None:
            torch.backends.mkldnn.enabled = bool(snap["mkldnn"])
    except Exception:
        pass
    try:
        if profile.supports_tf32:
            if snap.get("matmul_tf32") is not None:
                torch.backends.cuda.matmul.allow_tf32 = bool(snap["matmul_tf32"])
            if snap.get("cudnn_tf32") is not None:
                torch.backends.cudnn.allow_tf32 = bool(snap["cudnn_tf32"])
            if snap.get("fp16_red") is not None and hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = bool(snap["fp16_red"])
    except Exception:
        pass


def snapshot_runtime(profile: DeviceProfile, torch_module: Any = None) -> Dict[str, Any]:
    """Capture the global PyTorch runtime knobs a policy may change."""
    return _snapshot_runtime(profile, _torch(torch_module))


def restore_runtime(snapshot: Mapping[str, Any], profile: DeviceProfile, torch_module: Any = None) -> None:
    """Restore knobs captured by :func:`snapshot_runtime`."""
    _restore_runtime(snapshot, profile, _torch(torch_module))


def apply_runtime_policy(policy: TrainingPolicy, profile: DeviceProfile, torch_module: Any = None) -> None:
    """Apply global runtime knobs (threads, oneDNN, TF32 flags) for a policy."""
    torch = _torch(torch_module)
    if profile.device_type == "cpu":
        if policy.threads is not None:
            try:
                torch.set_num_threads(max(1, int(policy.threads)))
            except Exception:
                pass
        if policy.mkldnn is not None and profile.supports_mkldnn_control:
            try:
                torch.backends.mkldnn.enabled = bool(policy.mkldnn)
            except Exception:
                pass
    if profile.device_type == "cuda" and profile.supports_tf32:
        try:
            if policy.allow_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = bool(policy.allow_tf32)
                if hasattr(torch.backends.cudnn, "allow_tf32"):
                    torch.backends.cudnn.allow_tf32 = bool(policy.allow_tf32)
            if policy.fp16_reduced_precision_reduction is not None and hasattr(
                torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"
            ):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = bool(
                    policy.fp16_reduced_precision_reduction
                )
        except Exception:
            pass


def make_adamw_optimizer(
    model: Any,
    policy: TrainingPolicy,
    lr: float,
    weight_decay: float = 0.0,
    *,
    strict: bool = False,
    torch_module: Any = None,
) -> Any:
    """Build AdamW with the optimizer mode requested by a policy.

    ``strict=True`` raises when the requested mode (for example fused AdamW) is
    unsupported, which lets tuning record the failure as a finding. With
    ``strict=False`` it falls back to plain AdamW.
    """
    torch = _torch(torch_module)
    params = model.parameters() if hasattr(model, "parameters") else model
    kwargs: Dict[str, Any] = {"lr": float(lr), "weight_decay": float(weight_decay)}
    mode = policy.optimizer_mode
    if mode == "fused":
        kwargs["fused"] = True
    elif mode == "foreach":
        kwargs["foreach"] = True
    elif mode == "legacy":
        kwargs["foreach"] = False
    try:
        return torch.optim.AdamW(params, **kwargs)
    except (TypeError, ValueError, RuntimeError) as exc:
        if strict:
            raise TrainingError(f"Optimizer mode {mode!r} is not supported on {policy.device_id}: {excinfo(exc)}") from exc
        kwargs.pop("fused", None)
        kwargs.pop("foreach", None)
        return torch.optim.AdamW(params, **kwargs)


def excinfo(exc: BaseException) -> str:
    return truncate(f"{type(exc).__name__}: {exc}", 240)


def _seed_all(torch: Any, seed: int) -> None:
    try:
        torch.manual_seed(int(seed))
    except Exception:
        pass
    try:
        if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "manual_seed_all", None)):
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def _sync_device(torch: Any, device: Any, device_type: str) -> None:
    try:
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            return
        ns = getattr(torch, device_type, None)
        if ns is not None and callable(getattr(ns, "synchronize", None)):
            ns.synchronize()
    except Exception:
        pass


def _autocast(torch: Any, device_type: str, precision: str) -> Any:
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = getattr(torch, "bfloat16" if precision == "bf16" else "float16", None)
    if dtype is None:
        raise TrainingError(f"Precision {precision!r} is not available in this PyTorch build.")
    try:
        return torch.autocast(device_type=device_type, dtype=dtype, enabled=True)
    except Exception:
        ns = getattr(torch, device_type, None)
        amp = getattr(getattr(ns, "amp", None), "autocast", None)
        if callable(amp):
            return amp(dtype=dtype, enabled=True)
        if device_type == "cuda" and hasattr(torch, "cuda") and hasattr(torch.cuda, "amp"):
            return torch.cuda.amp.autocast(dtype=dtype, enabled=True)
        if device_type == "cpu" and hasattr(torch, "cpu") and hasattr(torch.cpu, "amp"):
            return torch.cpu.amp.autocast(dtype=dtype, enabled=True)
        raise


def _make_scaler(torch: Any, device_type: str, precision: str) -> Any:
    if device_type != "cuda" or precision != "fp16":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except Exception:
        try:
            return torch.cuda.amp.GradScaler(enabled=True)
        except Exception:
            return None


def _move_to_device(value: Any, device: Any, non_blocking: bool, torch: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=bool(non_blocking and value.is_pinned()) if non_blocking else False)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device, non_blocking, torch) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device, non_blocking, torch) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device, non_blocking, torch) for item in value]
    return value


def _unpack_batch(batch: Any) -> Tuple[Any, Any]:
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return batch[0], batch[1]
    raise TrainingError("TrainingTask.make_batches() must yield (inputs, targets) pairs.")


class _BatchFeeder:
    """Restartable iterator over a task's batches."""

    def __init__(self, task: TrainingTask, micro_batch_size: int, seed: int) -> None:
        self._task = task
        self._micro = int(micro_batch_size)
        self._seed = int(seed)
        self._iterator: Optional[Any] = None
        self._yielded = 0
        self._restarts = 0

    @property
    def position(self) -> int:
        return self._yielded

    def rewind(self) -> None:
        self._iterator = None
        self._yielded = 0
        self._restarts = 0

    def seek(self, position: int) -> None:
        """Fast-forward a deterministic batch stream to a saved position."""
        target = max(0, int(position))
        self.rewind()
        while self._yielded < target:
            self.next()

    def next(self) -> Any:
        if self._iterator is None:
            self._iterator = iter(self._task.make_batches(self._micro, self._seed))
        try:
            batch = next(self._iterator)
            self._yielded += 1
            return batch
        except StopIteration:
            self._restarts += 1
            self._iterator = iter(self._task.make_batches(self._micro, self._seed))
            try:
                batch = next(self._iterator)
                self._yielded += 1
                return batch
            except StopIteration as exc:
                raise TrainingError("TrainingTask.make_batches() produced no batches.") from exc


def _prepare_model_for_policy(
    model: Any, policy: TrainingPolicy, device: Any, profile: DeviceProfile, torch: Any, *, strict: bool
) -> Any:
    try:
        model = model.to(device)
    except Exception as exc:
        raise TrainingError(f"Could not move model to {profile.device_id}: {excinfo(exc)}") from exc
    if policy.channels_last and profile.supports_channels_last:
        try:
            model = model.to(memory_format=torch.channels_last)
        except Exception as exc:
            if strict:
                raise TrainingError(f"channels_last not supported by this model/device: {excinfo(exc)}") from exc
    if policy.compile:
        if not hasattr(torch, "compile"):
            raise TrainingError("torch.compile is not available in this PyTorch build.")
        try:
            model = torch.compile(model)
        except Exception as exc:
            if strict:
                raise TrainingError(f"torch.compile failed: {excinfo(exc)}") from exc
    return model


class AcceleratedTrainer:
    """Execute training steps with a selected policy, AMP, accumulation and resume."""

    def __init__(
        self,
        model: Any,
        optimizer: Any,
        loss_fn: Callable[[Any, Any], Any],
        policy: TrainingPolicy,
        device: Any,
        profile: DeviceProfile,
        feeder: _BatchFeeder,
        *,
        scheduler: Any = None,
        grad_clip: Optional[float] = None,
        scaler: Any = None,
        torch_module: Any = None,
    ) -> None:
        self.torch = _torch(torch_module)
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.policy = policy
        self.device = device
        self.profile = profile
        self.feeder = feeder
        self.scheduler = scheduler
        self.grad_clip = grad_clip
        self.scaler = scaler
        self.steps_done = 0
        self.samples_done = 0
        self.first_loss: Optional[float] = None
        self.last_loss: Optional[float] = None

    @classmethod
    def from_task(
        cls,
        task: TrainingTask,
        device: Any,
        policy: TrainingPolicy,
        *,
        profile: Optional[DeviceProfile] = None,
        seed: int = 0,
        scheduler: Any = None,
        grad_clip: Optional[float] = None,
        strict: bool = True,
        torch_module: Any = None,
        feeder: Optional[_BatchFeeder] = None,
    ) -> "AcceleratedTrainer":
        torch = _torch(torch_module)
        profile = profile or probe_device_profile(device, torch)
        _require_task(task)
        torch_device = _resolve_torch_device(device, torch)
        apply_runtime_policy(policy, profile, torch)
        _seed_all(torch, seed)
        model = task.make_model()
        model = _prepare_model_for_policy(model, policy, torch_device, profile, torch, strict=strict)
        optimizer = task.make_optimizer(model, policy)
        active_feeder = feeder or _BatchFeeder(task, policy.micro_batch_size, seed)
        scaler = _make_scaler(torch, profile.device_type, policy.precision)
        return cls(
            model, optimizer, task.loss_fn, policy, torch_device, profile, active_feeder,
            scheduler=scheduler, grad_clip=grad_clip, scaler=scaler, torch_module=torch,
        )

    def step_once(self) -> float:
        """Run one optimizer step (including gradient accumulation). Returns mean loss."""
        torch = self.torch
        policy = self.policy
        accum = max(1, int(policy.grad_accum_steps))
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        non_blocking = bool(self.profile.supports_pin_memory)
        for _ in range(accum):
            batch = self.feeder.next()
            inputs, targets = _unpack_batch(batch)
            inputs = _move_to_device(inputs, self.device, non_blocking, torch)
            targets = _move_to_device(targets, self.device, non_blocking, torch)
            with _autocast(torch, self.profile.device_type, policy.precision):
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
            scaled = loss / accum
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total_loss += float(loss.detach().to("cpu").item())
        if self.grad_clip is not None:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        value = total_loss / accum
        if not math.isfinite(value):
            raise TrainingError(f"Non-finite loss encountered: {value}")
        self.steps_done += 1
        self.samples_done += policy.effective_batch_size
        if self.first_loss is None:
            self.first_loss = value
        self.last_loss = value
        return value

    def train_steps(self, steps: int) -> Dict[str, Any]:
        """Run ``steps`` optimizer steps and return throughput/loss metrics."""
        steps = int(steps)
        if steps < 1:
            raise TrainingError("steps must be >= 1")
        _sync_device(self.torch, self.device, self.profile.device_type)
        started = time.perf_counter()
        losses = [self.step_once() for _ in range(steps)]
        _sync_device(self.torch, self.device, self.profile.device_type)
        elapsed = time.perf_counter() - started
        samples = steps * self.policy.effective_batch_size
        return {
            "steps": steps,
            "samples": samples,
            "mean_loss": sum(losses) / len(losses),
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "elapsed_s": elapsed,
            "samples_per_s": (samples / elapsed) if elapsed > 0 else 0.0,
        }

    def save_checkpoint(self, path: Any, *, epoch: Optional[int] = None, extra: Optional[Dict[str, Any]] = None) -> Path:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": _CHECKPOINT_FORMAT,
            "epoch": epoch,
            "policy": self.policy.to_dict(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "steps_done": self.steps_done,
            "samples_done": self.samples_done,
            "feeder_position": self.feeder.position,
            "first_loss": self.first_loss,
            "last_loss": self.last_loss,
            "extra": dict(extra or {}),
            "torch_version": str(getattr(self.torch, "__version__", "unknown")),
        }
        temporary = target.with_name(target.name + ".tmp")
        self.torch.save(payload, str(temporary))
        os.replace(str(temporary), str(target))
        return target

    def load_checkpoint(self, path: Any, *, strict: bool = True) -> Dict[str, Any]:
        source = Path(path).expanduser()
        if not source.is_file():
            raise TrainingError(f"Training checkpoint not found: {source}")
        try:
            try:
                data = self.torch.load(str(source), map_location="cpu", weights_only=False)
            except TypeError:
                data = self.torch.load(str(source), map_location="cpu")
        except Exception as exc:
            raise TrainingError(f"Could not read training checkpoint {source}: {excinfo(exc)}") from exc
        if not isinstance(data, dict) or data.get("format") != _CHECKPOINT_FORMAT:
            raise TrainingError(f"{source} is not an AnyNPU training checkpoint.")
        try:
            self.model.load_state_dict(data["model"], strict=strict)
            self.optimizer.load_state_dict(data["optimizer"])
            if self.scheduler is not None and data.get("scheduler") is not None:
                self.scheduler.load_state_dict(data["scheduler"])
            if self.scaler is not None and data.get("scaler") is not None:
                self.scaler.load_state_dict(data["scaler"])
        except Exception as exc:
            raise TrainingError(f"Checkpoint {source} does not match this model/optimizer: {excinfo(exc)}") from exc
        self.steps_done = int(data.get("steps_done", 0))
        self.samples_done = int(data.get("samples_done", 0))
        self.feeder.seek(int(data.get("feeder_position", 0) or 0))
        self.first_loss = data.get("first_loss")
        self.last_loss = data.get("last_loss")
        return {
            "epoch": data.get("epoch"),
            "policy": data.get("policy"),
            "extra": data.get("extra") or {},
            "steps_done": self.steps_done,
            "samples_done": self.samples_done,
        }


def measure_policy(
    task: TrainingTask,
    policy: TrainingPolicy,
    device: Any,
    profile: DeviceProfile,
    *,
    warmup_steps: int = 1,
    measure_steps: int = 2,
    seed: int = 0,
    phase: str = "screen",
    trial_index: int = 0,
    torch_module: Any = None,
) -> TrialResult:
    """Measure one policy with warmup and median per-step timing."""
    torch = _torch(torch_module)
    measure_steps = max(1, int(measure_steps))
    try:
        resolved = _resolve_torch_device(device, torch)
        trainer = AcceleratedTrainer.from_task(
            task, resolved, policy, profile=profile, seed=seed, strict=True, torch_module=torch
        )
        for _ in range(max(0, int(warmup_steps))):
            trainer.step_once()
        _sync_device(torch, resolved, profile.device_type)
        if profile.device_type == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats(resolved)
            except Exception:
                pass
        latencies_ms: List[float] = []
        last_loss = None
        for _ in range(measure_steps):
            started = time.perf_counter()
            last_loss = trainer.step_once()
            _sync_device(torch, resolved, profile.device_type)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        peak_mb = None
        if profile.device_type == "cuda":
            try:
                peak_mb = float(torch.cuda.max_memory_allocated(resolved)) / (1024.0 * 1024.0)
            except Exception:
                peak_mb = None
        median_ms = float(statistics.median(latencies_ms))
        mean_ms = float(statistics.fmean(latencies_ms))
        return TrialResult(
            policy=policy, status="ok", phase=phase, trial_index=int(trial_index),
            step_ms_median=median_ms, step_ms_mean=mean_ms, step_ms_min=min(latencies_ms),
            samples_per_s=(policy.effective_batch_size / (median_ms / 1000.0)) if median_ms > 0 else None,
            steps_measured=measure_steps, peak_memory_mb=peak_mb, last_loss=last_loss,
        )
    except Exception as exc:
        return TrialResult(
            policy=policy, status="failed", phase=phase, trial_index=int(trial_index),
            steps_measured=measure_steps, error=excinfo(exc),
        )


def _diagnose(
    profile: DeviceProfile,
    baseline: TrialResult,
    best: TrialResult,
    results: Sequence[TrialResult],
) -> Diagnosis:
    bp = baseline.policy
    sp = best.policy
    speedup = (
        baseline.step_ms_median / best.step_ms_median
        if baseline.step_ms_median and best.step_ms_median and best.step_ms_median > 0
        else 1.0
    )
    failed = [r for r in results if r.status == "failed"]
    evidence: Dict[str, Any] = {
        "baseline_step_ms": baseline.step_ms_median,
        "best_step_ms": best.step_ms_median,
        "speedup_vs_baseline": speedup,
        "baseline_policy": bp.label,
        "selected_policy": sp.label,
        "trials": len(results),
        "failed_trials": len(failed),
    }
    findings: List[str] = []
    recommendations: List[str] = []
    if failed:
        counts: Dict[str, int] = {}
        for trial in failed:
            prefix = trial.error.split(":", 1)[0] if trial.error else "unknown"
            counts[prefix] = counts.get(prefix, 0) + 1
        top_error = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        findings.append(
            f"{len(failed)} candidate(s) failed and were skipped; most common: {top_error[0]} ({top_error[1]}x)."
        )
        sample_error = next((t.error for t in failed if t.error), "")
        if sample_error:
            findings.append(f"Example failure: {truncate(sample_error, 200)}")

    ok_results = [r for r in results if r.status == "ok" and r.step_ms_median is not None]
    # Aggregate best median time per individual knob value for the evidence.
    getters: Dict[str, Callable[[TrainingPolicy], Any]] = {
        "precision": lambda p: p.precision,
        "micro_batch": lambda p: f"{p.micro_batch_size}x{p.grad_accum_steps}",
        "optimizer_mode": lambda p: p.optimizer_mode,
        "threads": lambda p: p.threads,
        "mkldnn": lambda p: p.mkldnn,
        "allow_tf32": lambda p: p.allow_tf32,
        "fp16_reduced_precision_reduction": lambda p: p.fp16_reduced_precision_reduction,
        "channels_last": lambda p: p.channels_last,
        "compile": lambda p: p.compile,
    }
    aggregates: Dict[str, Dict[str, float]] = {}
    for name, getter in getters.items():
        if name == "threads" and profile.device_type != "cpu":
            continue
        if name in ("mkldnn",) and profile.device_type != "cpu":
            continue
        if name in ("allow_tf32", "fp16_reduced_precision_reduction") and profile.device_type != "cuda":
            continue
        if name == "compile" and not any(r.policy.compile for r in ok_results):
            continue
        groups: Dict[Any, float] = {}
        for result in ok_results:
            value = getter(result.policy)
            if value is None:
                continue
            best_ms = float(result.step_ms_median or float("inf"))
            if value not in groups or best_ms < groups[value]:
                groups[value] = best_ms
        if len(groups) >= 2:
            aggregates[name] = {str(key): round(value, 4) for key, value in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    evidence["best_ms_by_knob"] = aggregates

    if best.phase == "baseline" or speedup < 1.0 + _SELECTION_MARGIN or sp == bp:
        bottleneck = "baseline-optimal"
        summary = (
            f"No searched policy beat the baseline by more than the {_SELECTION_MARGIN * 100:.1f}% selection margin; "
            f"the default policy stays selected (baseline {baseline.step_ms_median:.3f} ms/step)."
        )
        if aggregates:
            summary += " Measured best step time per knob is included in the evidence."
        recommendations.append(
            "The baseline is already near the best of the searched knobs; profile data loading, host copies or model kernels next."
        )
        if not ok_results:
            summary = "No candidate trial completed successfully; baseline policy stays selected."
    else:
        implications: List[Tuple[str, str]] = []
        if sp.precision != bp.precision:
            implications.append(("compute-precision", f"precision {bp.precision} -> {sp.precision}"))
        if sp.optimizer_mode != bp.optimizer_mode:
            implications.append(("optimizer-overhead", f"optimizer mode {bp.optimizer_mode!r} -> {sp.optimizer_mode!r}"))
        if profile.device_type == "cpu" and sp.threads != bp.threads:
            implications.append(("cpu-thread-scaling", f"CPU threads {bp.threads or 'default'} -> {sp.threads}"))
        if (sp.micro_batch_size, sp.grad_accum_steps) != (bp.micro_batch_size, bp.grad_accum_steps):
            implications.append(
                (
                    "step-granularity",
                    f"micro-batch {bp.micro_batch_size}x{bp.grad_accum_steps} -> {sp.micro_batch_size}x{sp.grad_accum_steps} "
                    "(fixed effective batch)",
                )
            )
        if sp.mkldnn != bp.mkldnn:
            implications.append(("cpu-kernel-library", f"oneDNN/MKLDNN {'on' if sp.mkldnn else 'off'}"))
        if sp.allow_tf32 != bp.allow_tf32:
            implications.append(("matmul-tf32", f"TF32 {'on' if sp.allow_tf32 else 'off'}"))
        if sp.fp16_reduced_precision_reduction != bp.fp16_reduced_precision_reduction:
            implications.append(
                ("fp16-reduction", f"fp16 reduced precision reduction {'on' if sp.fp16_reduced_precision_reduction else 'off'}")
            )
        if sp.channels_last != bp.channels_last:
            implications.append(("memory-layout", f"channels_last {'on' if sp.channels_last else 'off'}"))
        if sp.compile != bp.compile:
            implications.append(("kernel-fusion", f"torch.compile {'on' if sp.compile else 'off'}"))
        if len(implications) == 1:
            bottleneck = implications[0][0]
        elif implications:
            bottleneck = "multi-factor"
        else:
            bottleneck = "other"
        gain = (speedup - 1.0) * 100.0
        summary = (
            f"Best policy improves median optimizer-step time by {gain:.1f}% "
            f"({baseline.step_ms_median:.3f} ms -> {best.step_ms_median:.3f} ms, {speedup:.2f}x) on {profile.device_id}."
        )
        if implications:
            summary += " Winning changes: " + "; ".join(label for _, label in implications) + "."
        if failed:
            summary += f" {len(failed)} failed candidate(s) were skipped."
        for name, label in implications:
            if name == "compute-precision":
                recommendations.append("Low precision is helping; validate loss/accuracy curves and adjust LR if needed.")
            elif name == "optimizer-overhead":
                recommendations.append("Optimizer execution is limiting; keep this optimizer mode for similar models.")
            elif name == "cpu-thread-scaling":
                recommendations.append(
                    "Thread oversubscription or sync overhead limits CPU training; pin the policy's thread count for this workload."
                )
            elif name == "step-granularity":
                recommendations.append(
                    "Per-step overhead dominates; prefer the larger micro-batch with fewer accumulation steps at the same effective batch."
                )
            elif name == "matmul-tf32":
                recommendations.append("TF32 matmuls help fp32 workloads on this GPU; keep allow_tf32 enabled.")
            elif name == "fp16-reduction":
                recommendations.append("Review fp16 reduced-precision reduction with your accuracy requirements.")
            elif name == "memory-layout":
                recommendations.append("channels_last helps convolution workloads; keep this memory format.")
            elif name == "kernel-fusion":
                recommendations.append("torch.compile helps this workload despite compile warm-up; reuse the compiled trainer.")
            elif name == "cpu-kernel-library":
                recommendations.append("oneDNN/MKLDNN setting affects this workload; keep the selected value.")
    return Diagnosis(
        bottleneck=bottleneck, summary=summary, evidence=evidence, findings=findings, recommendations=recommendations
    )


def autotune_training(
    task: TrainingTask,
    device: Any,
    *,
    trials: int = 24,
    trial_steps: int = 2,
    warmup_steps: int = 1,
    finalist_steps: int = 6,
    top_k: int = 6,
    time_budget_s: Optional[float] = None,
    seed: int = 0,
    allow_compile: bool = False,
    allowed_precisions: Optional[Sequence[str]] = None,
    torch_module: Any = None,
) -> AutoTuneReport:
    """Search up to ``trials`` acceleration policies and pick the fastest safe one.

    Screening uses ``trial_steps`` optimizer steps; the best ``top_k`` policies
    are re-measured with ``finalist_steps`` steps. Runtime globals (threads,
    TF32, oneDNN) are restored before returning, so call
    :func:`apply_runtime_policy` with ``report.best_policy`` before training.
    """
    torch = _torch(torch_module)
    _require_task(task)
    if int(trials) < 1:
        raise TrainingError("trials must be >= 1")
    if int(trial_steps) < 1 or int(finalist_steps) < 1:
        raise TrainingError("trial_steps and finalist_steps must be >= 1")
    if time_budget_s is not None and float(time_budget_s) <= 0:
        raise TrainingError("time_budget_s must be positive when provided")
    profile = probe_device_profile(device, torch)
    effective = int(task.effective_batch_size)
    snapshot = _snapshot_runtime(profile, torch)
    started = time.perf_counter()
    notes: List[str] = []
    try:
        baseline = measure_policy(
            task, baseline_policy(profile, effective), device, profile,
            warmup_steps=warmup_steps, measure_steps=trial_steps, seed=seed,
            phase="baseline", trial_index=-1, torch_module=torch,
        )
        if baseline.status != "ok":
            raise TrainingError("Baseline training trial failed: " + (baseline.error or "unknown error"))
        candidates, space_size = generate_candidates(
            profile, effective, trials=int(trials), supports_channels_last=task.supports_channels_last,
            allow_compile=allow_compile, allowed_precisions=allowed_precisions, seed=seed,
        )
        if len(candidates) < int(trials):
            notes.append(
                f"Candidate space for {profile.device_id} contains {space_size} distinct policies; "
                f"evaluated {len(candidates)} of {trials} requested trials."
            )
        results: List[TrialResult] = []
        evaluated = 0
        budget_exhausted = False
        for index, policy in enumerate(candidates):
            if time_budget_s is not None and (time.perf_counter() - started) >= float(time_budget_s):
                budget_exhausted = True
                notes.append(
                    f"Search time budget of {time_budget_s}s reached after {evaluated} trial(s); remaining candidates were skipped."
                )
                break
            result = measure_policy(
                task, policy, device, profile, warmup_steps=warmup_steps, measure_steps=trial_steps,
                seed=seed, phase="screen", trial_index=index, torch_module=torch,
            )
            results.append(result)
            evaluated += 1
        if not results:
            notes.append("No candidate trials were evaluated; baseline policy remains selected.")
        screen_ok = sorted(
            (r for r in results if r.status == "ok" and r.step_ms_median is not None),
            key=lambda r: r.step_ms_median or float("inf"),
        )
        finalists = screen_ok[: max(1, min(int(top_k), len(screen_ok)))] if screen_ok else []
        for finalist in finalists:
            final = measure_policy(
                task, finalist.policy, device, profile, warmup_steps=warmup_steps,
                measure_steps=finalist_steps, seed=seed, phase="final",
                trial_index=finalist.trial_index, torch_module=torch,
            )
            if final.status == "ok":
                final.screen_ms = finalist.step_ms_median
                for position, current in enumerate(results):
                    if current.trial_index == finalist.trial_index:
                        results[position] = final
                        break
            else:
                notes.append(
                    f"Final re-measurement failed for trial {finalist.trial_index} ({finalist.policy.label}); "
                    f"keeping its screening result. {truncate(final.error, 160)}"
                )
        final_ok = [r for r in results if r.status == "ok" and r.phase == "final" and r.step_ms_median is not None]
        pool = final_ok or [r for r in results if r.status == "ok" and r.step_ms_median is not None]
        fastest = min(pool, key=lambda r: r.step_ms_median or float("inf")) if pool else None
        if (
            fastest is not None
            and baseline.step_ms_median is not None
            and fastest.step_ms_median is not None
            and fastest.step_ms_median < baseline.step_ms_median * (1.0 - _SELECTION_MARGIN)
        ):
            best = fastest
            best.selected = True
            speedup = baseline.step_ms_median / best.step_ms_median
        else:
            best = replace(baseline, phase="baseline", selected=True, trial_index=-1, error="")
            speedup = 1.0
            if fastest is not None:
                notes.append(
                    f"Fastest searched policy ({fastest.policy.label}) was within the {_SELECTION_MARGIN * 100:.1f}% "
                    "selection margin; baseline policy remains selected."
                )
        diagnosis = _diagnose(profile, baseline, best, results)
        elapsed = time.perf_counter() - started
        return AutoTuneReport(
            task_name=task.name, profile=profile, trials_requested=int(trials),
            trials_evaluated=evaluated, candidate_space_size=space_size,
            finalist_count=len(finalists), failed_trials=sum(1 for r in results if r.status == "failed"),
            baseline=baseline, best=best, speedup_vs_baseline=speedup, results=results,
            diagnosis=diagnosis, elapsed_s=elapsed, budget_exhausted=budget_exhausted, notes=notes,
        )
    finally:
        _restore_runtime(snapshot, profile, torch)


@dataclass
class TrainingCapabilities:
    """Separate, verified training capability declaration for a PyTorch device.

    Inference capability, accelerator training, mixed precision, optimizer and
    LoRA/QLoRA support are reported separately and only marked verified after
    an actual forward/backward/optimizer probe succeeds on the device.
    """

    device_id: str
    device_type: str
    backend: str
    kind: str
    torch_version: str
    training_mode: str
    inference_capable: bool
    accelerator_training: bool
    gradient_support_verified: bool
    gradient_detail: str
    optimizer_support_verified: bool
    optimizer_modes: List[str]
    mixed_precision_verified: bool
    mixed_precision_detail: str
    mixed_precision_dtype: Optional[str]
    supports_lora: bool
    supports_qlora: bool
    lora_status: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_type": self.device_type,
            "backend": self.backend,
            "kind": self.kind,
            "torch_version": self.torch_version,
            "training_mode": self.training_mode,
            "inference_capable": self.inference_capable,
            "accelerator_training": self.accelerator_training,
            "gradient_support_verified": self.gradient_support_verified,
            "gradient_detail": self.gradient_detail,
            "optimizer_support_verified": self.optimizer_support_verified,
            "optimizer_modes": list(self.optimizer_modes),
            "mixed_precision_verified": self.mixed_precision_verified,
            "mixed_precision_detail": self.mixed_precision_detail,
            "mixed_precision_dtype": self.mixed_precision_dtype,
            "supports_lora": self.supports_lora,
            "supports_qlora": self.supports_qlora,
            "lora_status": self.lora_status,
            "notes": list(self.notes),
        }


def probe_training_capabilities(
    device: Any = None, torch_module: Any = None
) -> TrainingCapabilities:
    """Verify training capability on a device with a real gradient probe.

    Inference provider capability declarations (``anynpu.capabilities``) are
    separate from training: this function tests actual PyTorch autograd,
    optimizer stepping and optional mixed precision on the selected device and
    never reports accelerator training unless the probe succeeds there.
    """
    torch = _torch(torch_module)
    device_name = ""
    if device is None:
        from .training import select_training_device

        selected = select_training_device(requested=None, torch_module=torch)
        device = selected
        device_name = selected.name
    device_obj = _resolve_torch_device(device, torch)
    profile = probe_device_profile(device, torch_module=torch)
    device_type = profile.device_type
    accelerator = bool(
        profile.accelerator
        or device_type in ("cuda", "mps", "xpu", "npu", "mlu", "hpu", "privateuseone")
    )
    gradient_verified = False
    optimizer_verified = False
    gradient_detail = ""
    try:
        torch.manual_seed(0)
        linear = torch.nn.Linear(4, 2).to(device_obj)
        inputs = torch.ones((2, 4), device=device_obj)
        loss = linear(inputs).pow(2).mean()
        loss.backward()
        gradients = [p.grad for p in linear.parameters()]
        gradient_verified = all(
            grad is not None and bool(torch.isfinite(grad).all().item())
            for grad in gradients
        )
        optimizer = torch.optim.AdamW(linear.parameters(), lr=1e-3)
        optimizer.step()
        optimizer_verified = all(
            bool(torch.isfinite(p).all().item()) for p in linear.parameters()
        )
        gradient_detail = (
            "tiny forward/backward produced finite gradients; AdamW step stayed finite"
            if gradient_verified and optimizer_verified
            else "non-finite gradient or parameter detected in probe"
        )
    except Exception as exc:  # pragma: no cover - depends on device plugin
        gradient_detail = f"gradient probe failed: {excinfo(exc)}"

    mixed_verified = False
    mixed_dtype: Optional[str] = None
    mixed_detail = ""
    reduced_precisions = [p for p in profile.precision_options if p in ("bf16", "fp16")]
    if not reduced_precisions:
        mixed_detail = "device profile advertises no reduced-precision autocast option"
    else:
        errors: List[str] = []
        for precision_name in reduced_precisions:
            dtype = (
                torch.bfloat16 if precision_name == "bf16" else torch.float16
            )
            try:
                torch.manual_seed(0)
                linear = torch.nn.Linear(4, 2).to(device_obj)
                inputs = torch.ones((2, 4), device=device_obj)
                with torch.autocast(
                    device_type=device_type, dtype=dtype, enabled=True
                ):
                    outputs = linear(inputs)
                    loss = outputs.float().pow(2).mean()
                loss.backward()
                finite = all(
                    p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                    for p in linear.parameters()
                )
                if not finite or not math.isfinite(float(loss.detach().to("cpu").item())):
                    raise TrainingError("non-finite loss/gradient under autocast")
                mixed_verified = True
                mixed_dtype = precision_name
                mixed_detail = (
                    f"{precision_name} autocast forward/backward produced finite "
                    f"loss and gradients on {device_type}"
                )
                break
            except Exception as exc:
                errors.append(f"{precision_name}: {excinfo(exc)}")
        if not mixed_verified:
            mixed_detail = "autocast probe failed (" + "; ".join(errors) + ")"

    supports_adapters = bool(gradient_verified and optimizer_verified)
    if supports_adapters and device_type == "cpu":
        lora_status = "implemented_and_verified"
    elif supports_adapters:
        lora_status = "implemented_hardware_validation_pending"
    else:
        lora_status = "unavailable_gradients_not_verified"
    effective_accelerator = bool(gradient_verified and optimizer_verified and accelerator)
    if effective_accelerator:
        training_mode = "native_accelerator_training"
    elif gradient_verified and optimizer_verified and device_type == "cpu":
        training_mode = "cpu_training"
    else:
        training_mode = "unavailable"
    notes = [
        "Inference and training capabilities are declared separately; provider "
        "availability in anynpu.capabilities is not training capability.",
        "LoRA and QLoRA adapters are implemented in pure PyTorch (anynpu.lora) "
        "with NF4 base quantization; no PEFT/bitsandbytes dependency is required.",
        "Frozen-backbone feature extraction (anynpu train-head) is a separate "
        "accelerator feature-extraction + CPU-head path, not end-to-end accelerator training.",
    ]
    if device_name:
        notes.append(f"selected device name: {device_name}")
    return TrainingCapabilities(
        device_id=profile.device_id,
        device_type=device_type,
        backend=profile.backend,
        kind=profile.kind,
        torch_version=profile.torch_version,
        training_mode=training_mode,
        inference_capable=True,
        accelerator_training=effective_accelerator,
        gradient_support_verified=gradient_verified,
        gradient_detail=gradient_detail,
        optimizer_support_verified=optimizer_verified,
        optimizer_modes=[
            mode
            for mode, supported in (
                ("default", True),
                ("fused", profile.supports_fused_optimizer),
                ("foreach", profile.supports_optimizer_foreach),
                ("legacy", profile.supports_optimizer_foreach),
            )
            if supported
        ],
        mixed_precision_verified=mixed_verified,
        mixed_precision_detail=mixed_detail,
        mixed_precision_dtype=mixed_dtype,
        supports_lora=supports_adapters,
        supports_qlora=supports_adapters,
        lora_status=lora_status,
        notes=notes,
    )

