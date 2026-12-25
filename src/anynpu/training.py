"""Accelerator-aware training bridge.

Inference providers are standardised through ONNX Runtime, but training is
fragmented across framework-specific device plugins. AnyNPU discovers the
training backends that exist on the machine, ranks them (native NPU plugins
first), exposes one device-selection API, and ships a dependency-free demo
plus a script runner so the selected device is used consistently.

Native NPU training today comes from PyTorch device plugins:

* Huawei Ascend NPU: ``torch_npu`` (device ``npu``)
* Cambricon MLU: ``torch_mlu`` (device ``mlu``)
* Habana Gaudi: ``habana_frameworks.torch`` (device ``hpu``)

Other accelerators (CUDA, ROCm, Intel XPU, DirectML, Apple MPS) and CPU are
supported as fallbacks. Apple's Neural Engine is not exposed to PyTorch for
training, so Apple Silicon training uses MPS on the GPU while AnyNPU inference
still reaches the ANE through Core ML.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import runpy
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .errors import TrainingError
from .training_engine import (
    AcceleratedTrainer,
    AutoTuneReport,
    DeviceProfile,
    TrainingPolicy,
    TrainingTask,
    autotune_training,
    heuristic_policy,
    load_policy,
    make_adamw_optimizer,
    probe_device_profile,
    restore_runtime,
    save_policy,
    snapshot_runtime,
    validate_policy,
)
from .utils import atomic_write_json, truncate

_DEVICE_ALIASES = {
    "auto": None,
    "best": None,
    "default": None,
    "gpu": "gpu",
    "npu": "npu",
    "neural-engine": "npu",
    "ane": "npu",
    "cpu": "cpu",
}


@dataclass
class TrainingDevice:
    """One training-capable device discovered through PyTorch."""

    id: str
    backend: str
    name: str
    kind: str
    vendor: str
    available: bool
    priority: int
    device_count: int = 0
    native_training: bool = False
    reason: str = ""
    hint: str = ""

    @property
    def is_npu(self) -> bool:
        return self.kind == "npu"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "backend": self.backend,
            "name": self.name,
            "kind": self.kind,
            "vendor": self.vendor,
            "available": self.available,
            "priority": self.priority,
            "device_count": self.device_count,
            "native_training": self.native_training,
            "reason": self.reason,
            "hint": self.hint,
        }


@dataclass
class TrainingReport:
    """Training capability snapshot for the machine."""

    torch_available: bool
    torch_version: str = ""
    devices: List[TrainingDevice] = field(default_factory=list)
    selected_device: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def available_devices(self) -> List[TrainingDevice]:
        return [d for d in self.devices if d.available]

    @property
    def npu_training_available(self) -> bool:
        return any(d.available and d.is_npu for d in self.devices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "torch_available": self.torch_available,
            "torch_version": self.torch_version,
            "selected_device": self.selected_device,
            "npu_training_available": self.npu_training_available,
            "devices": [d.to_dict() for d in self.devices],
            "notes": list(self.notes),
        }


@dataclass
class DemoResult:
    """Outcome of the built-in synthetic training demo."""

    device_id: str
    device_name: str
    backend: str
    kind: str
    torch_version: str
    epochs: int
    steps_per_epoch: int
    batch_size: int
    total_steps: int
    initial_loss: Optional[float]
    final_loss: Optional[float]
    val_accuracy: float
    elapsed_s: float
    samples_per_s: float
    native_npu_training: bool = False
    precision: str = "fp32"
    micro_batch_size: Optional[int] = None
    grad_accum_steps: int = 1
    threads: Optional[int] = None
    optimizer_mode: str = "default"
    policy_label: str = ""
    policy_source: str = "heuristic"
    autotune_trials_requested: int = 0
    autotune_trials_evaluated: int = 0
    autotune_speedup: Optional[float] = None
    autotune_elapsed_s: Optional[float] = None
    autotune_bottleneck: str = ""
    autotune_diagnosis: str = ""
    autotune_failed_trials: int = 0
    autotune_top_trials: List[Dict[str, Any]] = field(default_factory=list)
    policy: Optional[Dict[str, Any]] = None
    saved_policy: Optional[str] = None
    search_report: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_name": self.device_name,
            "backend": self.backend,
            "kind": self.kind,
            "torch_version": self.torch_version,
            "epochs": self.epochs,
            "steps_per_epoch": self.steps_per_epoch,
            "batch_size": self.batch_size,
            "total_steps": self.total_steps,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "val_accuracy": self.val_accuracy,
            "elapsed_s": self.elapsed_s,
            "samples_per_s": self.samples_per_s,
            "native_npu_training": self.native_npu_training,
            "precision": self.precision,
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "threads": self.threads,
            "optimizer_mode": self.optimizer_mode,
            "policy_label": self.policy_label,
            "policy_source": self.policy_source,
            "policy": self.policy,
            "autotune": {
                "trials_requested": self.autotune_trials_requested,
                "trials_evaluated": self.autotune_trials_evaluated,
                "speedup_vs_baseline": self.autotune_speedup,
                "elapsed_s": self.autotune_elapsed_s,
                "bottleneck": self.autotune_bottleneck,
                "diagnosis": self.autotune_diagnosis,
                "failed_trials": self.autotune_failed_trials,
                "top_trials": self.autotune_top_trials,
            },
            "saved_policy": self.saved_policy,
            "search_report": self.search_report,
        }


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _add_plugin_device(
    devices: List[TrainingDevice],
    torch: Any,
    module_name: str,
    namespace: str,
    backend: str,
    name: str,
    vendor: str,
    priority: int,
    kind: str = "npu",
    hint: str = "",
) -> None:
    """Probe a PyTorch NPU plugin and append an available/unavailable entry."""
    if not _has_module(module_name):
        devices.append(
            TrainingDevice(
                id=namespace,
                backend=backend,
                name=name,
                kind=kind,
                vendor=vendor,
                available=False,
                priority=priority,
                native_training=kind == "npu",
                reason=f"{module_name} is not installed.",
                hint=hint,
            )
        )
        return
    try:
        importlib.import_module(module_name)
        ns = getattr(torch, namespace)
        available = bool(ns.is_available())
        count = int(ns.device_count()) if available else 0
        devices.append(
            TrainingDevice(
                id=f"{namespace}:0" if count > 0 else namespace,
                backend=backend,
                name=name,
                kind=kind,
                vendor=vendor,
                available=available and count > 0,
                priority=priority,
                device_count=count,
                native_training=kind == "npu",
                reason="" if (available and count > 0) else f"{module_name} is installed but {namespace} is not available.",
                hint=hint,
            )
        )
    except Exception as exc:  # pragma: no cover - depends on vendor plugin
        devices.append(
            TrainingDevice(
                id=namespace,
                backend=backend,
                name=name,
                kind=kind,
                vendor=vendor,
                available=False,
                priority=priority,
                native_training=kind == "npu",
                reason=f"{module_name} failed to initialise: {truncate(str(exc), 240)}",
                hint=hint,
            )
        )


def probe_training_devices(torch_module: Any = None) -> TrainingReport:
    """Discover PyTorch training devices without importing torch eagerly."""
    torch = torch_module
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            return TrainingReport(
                torch_available=False,
                notes=[
                    "PyTorch is not installed. Install it with: pip install \"anynpu[train]\" "
                    "(and the vendor training plugin, e.g. torch_npu for Ascend NPUs)."
                ],
            )
    version = str(getattr(torch, "__version__", "unknown"))
    devices: List[TrainingDevice] = []
    notes: List[str] = []

    _add_plugin_device(
        devices,
        torch,
        "torch_npu",
        "npu",
        "torch_npu",
        "Huawei Ascend NPU (torch_npu)",
        "huawei",
        100,
        hint="Install the Ascend CANN driver/runtime and torch_npu matching your PyTorch version.",
    )
    _add_plugin_device(
        devices,
        torch,
        "torch_mlu",
        "mlu",
        "torch_mlu",
        "Cambricon MLU (torch_mlu)",
        "cambricon",
        96,
        hint="Install the Cambricon driver and torch_mlu matching your PyTorch version.",
    )
    _add_plugin_device(
        devices,
        torch,
        "habana_frameworks.torch",
        "hpu",
        "habana_frameworks",
        "Habana Gaudi (HPU)",
        "habana",
        94,
        hint="Install the SynapseAI driver and habana_frameworks package.",
    )

    # Intel XPU (registered in torch builds with XPU support).
    xpu = getattr(torch, "xpu", None)
    if xpu is not None:
        try:
            available = bool(xpu.is_available())
            count = int(xpu.device_count()) if available else 0
            devices.append(
                TrainingDevice(
                    id="xpu:0" if count > 0 else "xpu",
                    backend="torch_xpu",
                    name="Intel GPU (PyTorch XPU)",
                    kind="gpu",
                    vendor="intel",
                    available=available and count > 0,
                    priority=84,
                    device_count=count,
                    reason="" if (available and count > 0) else "torch.xpu is built but no Intel GPU is available.",
                    hint="Update the Intel GPU driver and use a PyTorch build with XPU support.",
                )
            )
        except Exception as exc:  # pragma: no cover
            devices.append(
                TrainingDevice(
                    id="xpu",
                    backend="torch_xpu",
                    name="Intel GPU (PyTorch XPU)",
                    kind="gpu",
                    vendor="intel",
                    available=False,
                    priority=84,
                    reason=f"torch.xpu probe failed: {truncate(str(exc), 200)}",
                )
            )

    # DirectML (Windows GPU).
    if _has_module("torch_directml"):
        try:
            directml = importlib.import_module("torch_directml")
            count = int(directml.device_count())
            devices.append(
                TrainingDevice(
                    id=str(directml.device()),
                    backend="torch_directml",
                    name="DirectML GPU (torch_directml)",
                    kind="gpu",
                    vendor="",
                    available=count > 0,
                    priority=72,
                    device_count=count,
                    reason="" if count > 0 else "torch_directml found no DirectML devices.",
                    hint="Update your GPU driver and install torch_directml.",
                )
            )
        except Exception as exc:  # pragma: no cover
            devices.append(
                TrainingDevice(
                    id="privateuseone:0",
                    backend="torch_directml",
                    name="DirectML GPU (torch_directml)",
                    kind="gpu",
                    vendor="",
                    available=False,
                    priority=72,
                    reason=f"torch_directml failed to initialise: {truncate(str(exc), 200)}",
                )
            )

    # Apple MPS (GPU, not the Neural Engine).
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None:
        try:
            available = bool(mps_backend.is_available())
            built = bool(mps_backend.is_built()) if hasattr(mps_backend, "is_built") else available
            if available or built:
                devices.append(
                    TrainingDevice(
                        id="mps",
                        backend="mps",
                        name="Apple GPU (MPS)",
                        kind="gpu",
                        vendor="apple",
                        available=available,
                        priority=76,
                        device_count=1 if available else 0,
                        reason=""
                        if available
                        else "MPS is built into PyTorch but not available on this Mac/VM.",
                        hint="MPS needs an Apple Silicon Mac (or a supported AMD GPU on Intel Macs) with macOS 12.3+.",
                    )
                )
        except Exception:
            pass

    # CUDA / ROCm via torch.cuda.
    cuda = getattr(torch, "cuda", None)
    if cuda is not None:
        try:
            available = bool(cuda.is_available())
            count = int(cuda.device_count()) if available else 0
            if available and count > 0:
                is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
                vendor = "amd" if is_hip else "nvidia"
                gpu_name = ""
                try:
                    gpu_name = str(cuda.get_device_name(0))
                except Exception:
                    gpu_name = ""
                label = "AMD GPU (ROCm)" if is_hip else "NVIDIA GPU (CUDA)"
                if gpu_name:
                    label = f"{label}: {gpu_name}"
                devices.append(
                    TrainingDevice(
                        id="cuda:0",
                        backend="torch_cuda_hip" if is_hip else "torch_cuda",
                        name=label,
                        kind="gpu",
                        vendor=vendor,
                        available=True,
                        priority=88,
                        device_count=count,
                        reason="",
                    )
                )
        except Exception:
            pass

    devices.append(
        TrainingDevice(
            id="cpu",
            backend="torch_cpu",
            name="CPU (PyTorch)",
            kind="cpu",
            vendor="cpu",
            available=True,
            priority=10,
            device_count=os.cpu_count() or 1,
            reason="",
        )
    )

    devices.sort(key=lambda d: (not d.available, -d.priority, d.id))
    selected = next((d.id for d in devices if d.available), None)

    hardware = None
    try:
        from .detect import detect_hardware

        hardware = detect_hardware()
    except Exception:
        hardware = None
    hardware_npu = bool(hardware and hardware.has_npu)
    native = next((d for d in devices if d.available and d.is_npu), None)
    if native is not None:
        notes.append(
            f"Native NPU training is available through {native.backend} on {native.id}. "
            "AnyNPU training will prefer it."
        )
    elif hardware_npu and hardware is not None and "apple" not in hardware.npu_vendors:
        notes.append(
            "An NPU is present, but no PyTorch NPU training plugin (torch_npu / torch_mlu) is available. "
            "Training will use the best available PyTorch device; inference still uses the NPU through AnyNPU."
        )
    if selected == "mps":
        notes.append(
            "Apple's Neural Engine is not exposed to PyTorch for training; MPS trains on the GPU, "
            "while AnyNPU inference reaches the ANE via Core ML."
        )
    elif hardware_npu and hardware is not None and "apple" in hardware.npu_vendors:
        notes.append(
            "Apple's Neural Engine is used for inference through Core ML; PyTorch training runs on the "
            "best available PyTorch device (MPS when available, otherwise CPU)."
        )
    return TrainingReport(
        torch_available=True,
        torch_version=version,
        devices=devices,
        selected_device=selected,
        notes=notes,
    )


def training_report(torch_module: Any = None) -> TrainingReport:
    """Public alias for :func:`probe_training_devices`."""
    return probe_training_devices(torch_module=torch_module)


def select_from_devices(devices: Sequence[TrainingDevice], requested: Optional[str] = None) -> TrainingDevice:
    """Pure selection rule used by :func:`select_training_device` (testable)."""
    available = sorted(
        (d for d in devices if d.available),
        key=lambda d: (-d.priority, d.backend),
    )
    if not available:
        raise TrainingError("No training device is available.")
    if requested is None or str(requested).strip().lower() in ("", "auto", "best", "default"):
        return available[0]
    key = str(requested).strip().lower()
    alias = _DEVICE_ALIASES.get(key)
    if alias in ("npu", "gpu", "cpu"):
        for device in available:
            if device.kind == alias:
                return device
        reasons = "; ".join(f"{d.id}: {d.reason or 'not available'}" for d in devices if not d.available)
        raise TrainingError(
            f"No available {alias.upper()} training device was found."
            + (f" Details: {reasons}" if reasons else "")
        )
    for device in available:
        if key == device.id.lower() or key == device.id.split(":")[0].lower() or key == device.backend.lower():
            return device
    # Allow explicit indices into a multi-device backend (cuda:1, npu:1 ...).
    if ":" in key:
        base, index_text = key.split(":", 1)
        if index_text.isdigit():
            for device in available:
                device_base = device.id.split(":")[0].lower()
                if base == device_base and int(index_text) < max(1, device.device_count):
                    return replace(device, id=f"{device_base}:{int(index_text)}")
    available_text = ", ".join(f"{d.id} ({d.name})" for d in available)
    raise TrainingError(
        f"Training device {requested!r} is not available. Available devices: {available_text}."
    )


def select_training_device(
    requested: Optional[str] = None, torch_module: Any = None
) -> TrainingDevice:
    """Select the best available training device, or validate an explicit one."""
    report = probe_training_devices(torch_module=torch_module)
    if not report.torch_available:
        raise TrainingError(
            "PyTorch is not installed. Install training support with: pip install \"anynpu[train]\" "
            "(then install a vendor plugin such as torch_npu for NPU training)."
        )
    return select_from_devices(report.devices, requested=requested)


def resolve_torch_device(requested: Optional[str] = None, torch_module: Any = None) -> Any:
    """Return a ``torch.device`` for the selected training accelerator.

    If ``requested`` is omitted, the ``ANYNPU_TRAINING_DEVICE`` environment
    variable (set by ``anynpu train``) is honoured before auto-selecting.
    """
    if requested is None:
        requested = os.environ.get("ANYNPU_TRAINING_DEVICE") or None
    selected = select_training_device(requested=requested, torch_module=torch_module)
    torch = torch_module or importlib.import_module("torch")
    return torch.device(selected.id)


def torch_device(requested: Optional[str] = None) -> Any:
    """Public convenience used inside training scripts."""
    return resolve_torch_device(requested=requested)


def acceleration_report(requested_device: Optional[str] = None, torch_module: Any = None) -> Dict[str, Any]:
    """Profile the selected training device and list its acceleration options."""
    torch = torch_module
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise TrainingError(
                'PyTorch is not installed. Install training support with: pip install "anynpu[train]"'
            ) from exc
    selected = select_training_device(requested=requested_device, torch_module=torch)
    profile = probe_device_profile(selected, torch_module=torch)
    data = profile.to_dict()
    data["device_name"] = selected.name
    return data


def _sync(torch: Any, device: Any) -> None:
    try:
        device_type = str(getattr(device, "type", device)).split(":")[0]
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            return
        if device_type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
            return
        ns = getattr(torch, device_type, None)
        if ns is not None and hasattr(ns, "synchronize"):
            ns.synchronize()
    except Exception:
        pass


def _print_autotune_summary(report: AutoTuneReport, max_trials: int = 5) -> None:
    baseline_ms = report.baseline.step_ms_median
    best_ms = report.best.step_ms_median
    baseline_text = f"{baseline_ms:.3f} ms" if baseline_ms is not None else "n/a"
    best_text = f"{best_ms:.3f} ms" if best_ms is not None else "n/a"
    print(
        f"Autotune: {report.trials_evaluated}/{report.trials_requested} trials evaluated "
        f"(space {report.candidate_space_size}, finalists {report.finalist_count}, failed {report.failed_trials}) "
        f"in {report.elapsed_s:.2f}s | baseline {baseline_text}/step -> best {best_text}/step "
        f"({report.speedup_vs_baseline:.2f}x)",
        flush=True,
    )
    for note in report.notes:
        print(f"  note: {note}", flush=True)
    print(f"  bottleneck [{report.diagnosis.bottleneck}]: {report.diagnosis.summary}", flush=True)
    for finding in report.diagnosis.findings:
        print(f"  finding: {finding}", flush=True)
    for recommendation in report.diagnosis.recommendations:
        print(f"  recommendation: {recommendation}", flush=True)
    top = report.top_results(limit=max_trials)
    if top:
        print("  top trials:", flush=True)
        for result in top:
            ms = f"{result.step_ms_median:.3f} ms" if result.step_ms_median is not None else "n/a"
            sps = f"{result.samples_per_s:.0f} samples/s" if result.samples_per_s is not None else "n/a"
            print(
                f"    #{result.trial_index:<3} {result.phase:<9} {ms}/step  {sps}  {result.policy.label}",
                flush=True,
            )


def run_training_demo(
    requested_device: Optional[str] = None,
    epochs: int = 12,
    steps_per_epoch: int = 8,
    batch_size: int = 64,
    hidden: int = 64,
    lr: float = 3e-3,
    seed: int = 7,
    verbose: bool = True,
    trials: int = 0,
    search_budget_s: Optional[float] = None,
    trial_steps: int = 2,
    finalist_steps: int = 6,
    top_k: int = 6,
    policy_path: Optional[str] = None,
    save_policy_path: Optional[str] = None,
    search_report_path: Optional[str] = None,
) -> DemoResult:
    """Train a small MLP on a 2-D XOR problem using the selected accelerator.

    The task is deliberately small so it runs quickly on any backend, but is
    non-linear so the loss visibly falls only when training works.

    By default a zero-measurement heuristic policy is used. Pass ``trials > 0``
    to run the Adaptive Training Engine search (precision, micro-batch x
    gradient accumulation, threads, optimizer mode, TF32/oneDNN, optional
    compile), or ``policy_path`` to reuse a policy saved by an earlier run.
    """
    if int(epochs) < 1:
        raise TrainingError("epochs must be >= 1")
    if int(steps_per_epoch) < 1:
        raise TrainingError("steps_per_epoch must be >= 1")
    if int(batch_size) < 1:
        raise TrainingError("batch_size must be >= 1")
    if int(hidden) < 1:
        raise TrainingError("hidden must be >= 1")
    if float(lr) <= 0:
        raise TrainingError("lr must be > 0")
    if int(trials) < 0:
        raise TrainingError("trials must be >= 0")
    if search_budget_s is not None and float(search_budget_s) <= 0:
        raise TrainingError("search_budget_s must be positive when provided")
    if policy_path and int(trials) > 0:
        raise TrainingError("Use either a saved policy (policy_path) or a search (trials), not both.")

    selected = select_training_device(requested=requested_device)
    torch = importlib.import_module("torch")
    import torch.nn as nn

    device = torch.device(selected.id)
    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        train_x = rng.uniform(-2.0, 2.0, size=(1024, 2)).astype("float32")
        train_y = ((train_x[:, 0] > 0) ^ (train_x[:, 1] > 0)).astype("int64")
        val_x = rng.uniform(-2.0, 2.0, size=(512, 2)).astype("float32")
        val_y = ((val_x[:, 0] > 0) ^ (val_x[:, 1] > 0)).astype("int64")
        x_train = torch.from_numpy(train_x)
        y_train = torch.from_numpy(train_y)
        x_val = torch.from_numpy(val_x)
        y_val = torch.from_numpy(val_y)
    except Exception as exc:  # pragma: no cover
        raise TrainingError(f"Could not prepare demo tensors: {exc}") from exc

    n_train = int(x_train.shape[0])

    def make_model() -> Any:
        return nn.Sequential(
            nn.Linear(2, int(hidden)),
            nn.ReLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.ReLU(),
            nn.Linear(int(hidden), 2),
        )

    def make_optimizer(model: Any, policy: TrainingPolicy) -> Any:
        return make_adamw_optimizer(model, policy, lr=lr, strict=True, torch_module=torch)

    def make_batches(micro_batch_size: int, batch_seed: int) -> Any:
        """Deterministic chunk-size-invariant index stream for fair trials."""
        micro = max(1, int(micro_batch_size))
        generator = torch.Generator()
        generator.manual_seed(int(batch_seed) + 7919)
        pool_size = max(8192, micro * 64)
        pool_size = ((pool_size + micro - 1) // micro) * micro
        order = torch.randint(0, n_train, (pool_size,), generator=generator)
        for start in range(0, pool_size, micro):
            indices = order[start : start + micro]
            yield x_train[indices], y_train[indices]

    task = TrainingTask(
        make_model=make_model,
        make_optimizer=make_optimizer,
        loss_fn=nn.CrossEntropyLoss(),
        make_batches=make_batches,
        effective_batch_size=int(batch_size),
        supports_channels_last=False,
        name="xor-mlp-demo",
    )

    if verbose:
        print(
            f"Training demo on {selected.id} ({selected.name}) | torch {getattr(torch, '__version__', '?')} | "
            f"{epochs} epochs x {steps_per_epoch} steps, effective batch {batch_size}",
            flush=True,
        )

    profile: DeviceProfile = probe_device_profile(selected, torch_module=torch)
    report: Optional[AutoTuneReport] = None
    if policy_path:
        policy = load_policy(policy_path)
        validate_policy(policy, profile, effective_batch_size=int(batch_size))
        policy_source = "saved"
    elif int(trials) > 0:
        if verbose:
            print(
                f"Autotuning training acceleration: up to {int(trials)} trials "
                f"(screen {int(trial_steps)} steps, finalists {int(finalist_steps)} steps)...",
                flush=True,
            )
        report = autotune_training(
            task,
            selected,
            trials=int(trials),
            trial_steps=int(trial_steps),
            finalist_steps=int(finalist_steps),
            top_k=int(top_k),
            time_budget_s=search_budget_s,
            seed=int(seed),
            torch_module=torch,
        )
        policy = report.best_policy
        policy_source = "baseline" if report.best.phase == "baseline" else "search"
    else:
        policy = heuristic_policy(profile, int(batch_size), supports_channels_last=False)
        policy_source = policy.source

    if verbose:
        if report is not None:
            _print_autotune_summary(report)
        print(f"Acceleration policy: {policy.label} ({policy_source})", flush=True)

    snapshot = snapshot_runtime(profile, torch)
    try:
        trainer = AcceleratedTrainer.from_task(
            task,
            selected,
            policy,
            profile=profile,
            seed=int(seed),
            strict=True,
            torch_module=torch,
        )
        elapsed = 0.0
        for epoch in range(int(epochs)):
            metrics = trainer.train_steps(int(steps_per_epoch))
            elapsed += float(metrics["elapsed_s"])
            if verbose and (epoch == 0 or epoch == int(epochs) - 1 or (epoch + 1) % 4 == 0):
                print(
                    f"  epoch {epoch + 1:>3}/{epochs}  loss {metrics['mean_loss']:.4f}",
                    flush=True,
                )
        trainer.model.eval()
        with torch.no_grad():
            val_logits = trainer.model(x_val.to(device))
            accuracy = float(
                (val_logits.argmax(dim=1) == y_val.to(device)).float().mean().to("cpu").item()
            )
    finally:
        restore_runtime(snapshot, profile, torch)

    saved_policy_text: Optional[str] = None
    if save_policy_path:
        try:
            saved_policy_text = str(save_policy(save_policy_path, policy))
        except OSError as exc:
            raise TrainingError(f"Could not save training policy {save_policy_path}: {exc}") from exc
    report_text: Optional[str] = None
    if search_report_path:
        target = Path(search_report_path).expanduser()
        payload = {
            "format": "anynpu-training-search-report-v1",
            "task": task.name,
            "policy_source": policy_source,
            "policy": policy.to_dict(),
            "device": profile.to_dict(),
            "demo": {
                "epochs": int(epochs),
                "steps_per_epoch": int(steps_per_epoch),
                "batch_size": int(batch_size),
                "hidden": int(hidden),
                "seed": int(seed),
            },
            "autotune": report.to_dict(include_results=True, top_n=10) if report is not None else None,
        }
        try:
            atomic_write_json(target, payload)
        except OSError as exc:
            raise TrainingError(f"Could not write search report {search_report_path}: {exc}") from exc
        report_text = str(target)

    total_steps = int(epochs) * int(steps_per_epoch)
    total_samples = total_steps * int(batch_size)
    return DemoResult(
        device_id=selected.id,
        device_name=selected.name,
        backend=selected.backend,
        kind=selected.kind,
        torch_version=str(getattr(torch, "__version__", "unknown")),
        epochs=int(epochs),
        steps_per_epoch=int(steps_per_epoch),
        batch_size=int(batch_size),
        total_steps=total_steps,
        initial_loss=trainer.first_loss,
        final_loss=trainer.last_loss,
        val_accuracy=accuracy,
        elapsed_s=elapsed,
        samples_per_s=(total_samples / elapsed) if elapsed > 0 else 0.0,
        native_npu_training=selected.native_training,
        precision=policy.precision,
        micro_batch_size=policy.micro_batch_size,
        grad_accum_steps=policy.grad_accum_steps,
        threads=policy.threads,
        optimizer_mode=policy.optimizer_mode,
        policy_label=policy.label,
        policy_source=policy_source,
        autotune_trials_requested=report.trials_requested if report is not None else 0,
        autotune_trials_evaluated=report.trials_evaluated if report is not None else 0,
        autotune_speedup=report.speedup_vs_baseline if report is not None else None,
        autotune_elapsed_s=report.elapsed_s if report is not None else None,
        autotune_bottleneck=report.diagnosis.bottleneck if report is not None else "",
        autotune_diagnosis=report.diagnosis.summary if report is not None else "",
        autotune_failed_trials=report.failed_trials if report is not None else 0,
        autotune_top_trials=[r.to_dict() for r in report.top_results(limit=5)] if report is not None else [],
        policy=policy.to_dict(),
        saved_policy=saved_policy_text,
        search_report=report_text,
    )


def run_training_script(
    script: str,
    script_args: Sequence[str] = (),
    requested_device: Optional[str] = None,
) -> int:
    """Run a PyTorch training script with the selected device exported.

    The script can call ``anynpu.training.torch_device()`` (or read
    ``ANYNPU_TRAINING_DEVICE``) to place its model and tensors on the chosen
    accelerator.
    """
    selected = select_training_device(requested=requested_device)
    script_path = os.path.abspath(script)
    if not os.path.isfile(script_path):
        raise TrainingError(f"Training script not found: {script}")
    previous_argv = sys.argv[:]
    previous_env = {
        key: os.environ.get(key)
        for key in ("ANYNPU_TRAINING_DEVICE", "ANYNPU_DEVICE", "ANYNPU_TRAINING_BACKEND")
    }
    os.environ["ANYNPU_TRAINING_DEVICE"] = selected.id
    os.environ["ANYNPU_DEVICE"] = selected.id
    os.environ["ANYNPU_TRAINING_BACKEND"] = selected.backend
    sys.argv = [script_path, *list(script_args)]
    print(
        f"AnyNPU training device: {selected.id} ({selected.name}, backend={selected.backend})",
        flush=True,
    )
    code = 0
    started = time.perf_counter()
    try:
        runpy.run_path(script_path, run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            code = 0
        elif isinstance(exc.code, int):
            code = exc.code
        else:
            print(str(exc.code), file=sys.stderr)
            code = 1
    finally:
        sys.argv = previous_argv
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        elapsed = time.perf_counter() - started
        print(f"Training script finished in {elapsed:.2f}s on {selected.id} (exit code {code}).", flush=True)
    return code
