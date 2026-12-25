"""Catalog and registry of NPU / accelerator execution providers.

Built-in providers cover the major PC and mobile NPU stacks. Third parties can
add new providers without changing AnyNPU:

* call :func:`register` with a :class:`~anynpu.models.ProviderSpec` whose
  ``runtime`` is ``"ort"`` (any ONNX Runtime execution provider), or
* publish an entry point in the ``anynpu.providers`` group that returns a
  ``ProviderSpec`` or an iterable of them.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any, Dict, List, Optional

from .errors import ProviderContractError
from .models import CPU, GPU, NPU, ProviderSpec

ENTRY_POINT_GROUP = "anynpu.providers"
BACKEND_CONTRACT_VERSION = 1

# Friendly aliases accepted by the CLI and Python API.
_ALIASES: Dict[str, Optional[str]] = {
    "auto": None,
    "best": None,
    "default": None,
    "intel": "openvino",
    "openvino_plugin": "openvino",
    "intel-npu": "openvino",
    "qualcomm": "qnn",
    "hexagon": "qnn",
    "snapdragon": "qnn",
    "amd": "vitisai",
    "ryzenai": "vitisai",
    "ryzen-ai": "vitisai",
    "xilinx": "vitisai",
    "apple": "coreml",
    "ane": "coreml",
    "neural-engine": "coreml",
    "android": "nnapi",
    "nnapi": "nnapi",
    "dml": "directml",
    "direct-ml": "directml",
    "nvidia": "cuda",
    "tensorrt": "cuda",
    "hip": "rocm",
    "none": "cpu",
    "reference": "cpu",
}


def _builtin_specs() -> List[ProviderSpec]:
    return [
        ProviderSpec(
            id="coreml",
            name="Apple Neural Engine (Core ML)",
            tier=NPU,
            priority=96,
            runtime="ort",
            ep_names=("CoreMLExecutionProvider",),
            vendors=("apple",),
            summary="Apple Neural Engine / Core ML on Apple Silicon Macs.",
            install_hints=(
                (
                    "macos-*",
                    "pip install \"anynpu[coreml]\" (official onnxruntime macOS wheels include CoreML EP). "
                    "The Neural Engine exists only on Apple Silicon (M-series) Macs.",
                ),
                (
                    "*",
                    "Core ML EP ships in ONNX Runtime builds for macOS/iOS only; use it on an Apple Silicon Mac.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html",
            notes=(
                "AnyNPU configures Core ML to prefer the Neural Engine (MLComputeUnits=CPUAndNeuralEngine). "
                "Core ML may still place unsupported ops on CPU/GPU. Apple does not expose the ANE for "
                "PyTorch training; training on Apple Silicon uses MPS (GPU)."
            ),
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="qnn",
            name="Qualcomm Hexagon NPU (QNN)",
            tier=NPU,
            priority=93,
            runtime="ort",
            ep_names=("QNNExecutionProvider",),
            vendors=("qualcomm",),
            summary="Qualcomm Hexagon NPU through the QNN HTP backend.",
            install_hints=(
                (
                    "windows-arm64",
                    "pip install \"anynpu[qnn]\" (installs onnxruntime-qnn; official wheels need Python 3.11 on "
                    "Windows ARM64) and install the latest Qualcomm NPU driver for your Snapdragon PC.",
                ),
                (
                    "windows-x64",
                    "pip install \"anynpu[qnn]\" - on x64 Windows onnxruntime-qnn is used to quantize models; "
                    "run inference on the Snapdragon ARM64 device.",
                ),
                (
                    "linux-*",
                    "Build ONNX Runtime with --use_qnn and the Qualcomm QNN SDK, or use the runtime shipped "
                    "with your Qualcomm board support package (qnn EP is not on PyPI for Linux).",
                ),
                (
                    "android-*",
                    "Use an ONNX Runtime Android build with QNN EP and the vendor QNN libraries, or run the "
                    "model through NNAPI which dispatches to Hexagon.",
                ),
                (
                    "*",
                    "Install onnxruntime-qnn on Windows ARM64, or an ONNX Runtime build with --use_qnn.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html",
            notes=(
                "HTP executes quantized QDQ models with static shapes best. Float32 models can be run by "
                "QNN's GPU backend but HTP wants lower precision; unsupported ops are not offloaded."
            ),
            quantized_model_hint=True,
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="openvino",
            name="Intel NPU (OpenVINO)",
            tier=NPU,
            priority=92,
            runtime="openvino",
            ep_names=("OpenVINOExecutionProvider",),
            vendors=("intel",),
            summary="Intel AI Boost NPU on Core Ultra PCs via the OpenVINO execution provider.",
            install_hints=(
                (
                    "windows-x64",
                    "pip install \"anynpu[openvino]\" (installs onnxruntime + onnxruntime-ep-openvino with "
                    "bundled OpenVINO runtime). Install the Intel NPU driver from Intel or Windows Update.",
                ),
                (
                    "linux-x64",
                    "pip install \"anynpu[openvino]\" (installs onnxruntime + onnxruntime-ep-openvino with "
                    "bundled OpenVINO runtime) and install the intel_vpu kernel driver / NPU firmware.",
                ),
                (
                    "windows-arm64",
                    "OpenVINO plugin wheels are currently Windows x64 / Linux x86_64. On other platforms "
                    "use Intel's legacy onnxruntime-openvino wheel or build OpenVINO EP from source.",
                ),
                (
                    "linux-arm64",
                    "OpenVINO plugin wheels are currently Windows x64 / Linux x86_64. On other platforms "
                    "use Intel's legacy onnxruntime-openvino wheel or build OpenVINO EP from source.",
                ),
                (
                    "*",
                    "Install onnxruntime-ep-openvino with onnxruntime>=1.23 on Windows x64 or Linux x86_64, "
                    "or use Intel's legacy onnxruntime-openvino package.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html",
            notes=(
                "Prefers static shapes and FP16 on the NPU. Unsupported ops are partitioned back to CPU. "
                "AnyNPU supports both the modern plugin EP package and Intel's legacy EP."
            ),
            min_ort_version="1.23.0",
        ),
        ProviderSpec(
            id="vitisai",
            name="AMD Ryzen AI NPU (Vitis AI)",
            tier=NPU,
            priority=90,
            runtime="ort",
            ep_names=("VitisAIExecutionProvider",),
            vendors=("amd",),
            summary="AMD Ryzen AI NPU via the Vitis AI ONNX Runtime execution provider.",
            install_hints=(
                (
                    "windows-x64",
                    "Install AMD Ryzen AI Software (it provides the Vitis AI EP and a matching ONNX Runtime) "
                    "and the AMD Ryzen AI NPU driver, then point this environment at that ONNX Runtime.",
                ),
                (
                    "linux-*",
                    "Install Ryzen AI Software / Vitis AI for Linux with a matching ONNX Runtime built with "
                    "the VitisAI EP, and the AMD NPU driver (amdxdna).",
                ),
                (
                    "*",
                    "Install AMD Ryzen AI Software or Vitis AI for your OS and expose its ONNX Runtime to this "
                    "Python environment.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html",
            notes=(
                "The first session compiles the model for the NPU (this can take minutes) and caches the "
                "compiled executable. INT8 / BF16 quantized models with static shapes are the main target."
            ),
            quantized_model_hint=True,
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="nnapi",
            name="Android NNAPI",
            tier=NPU,
            priority=60,
            runtime="ort",
            ep_names=("NNAPIExecutionProvider",),
            vendors=("qualcomm", "mediatek", "samsung", "google", "android", "exynos"),
            summary="Android Neural Networks API, which dispatches to the device's NPU/DSP/GPU drivers.",
            install_hints=(
                (
                    "android-*",
                    "Use an ONNX Runtime Android package built with NNAPI EP (Maven com.microsoft.onnxruntime) "
                    "inside your Android app, or a Python build of onnxruntime with NNAPI in Termux/Chaquopy.",
                ),
                (
                    "*",
                    "NNAPI EP is built for Android. On desktop Linux use a vendor-specific provider instead.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html",
            notes=(
                "NNAPI acceleration depends on the phone/tablet vendor's driver. AnyNPU treats it as a "
                "best-effort NPU tier provider and verifies it against the CPU reference."
            ),
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="cuda",
            name="NVIDIA GPU (CUDA)",
            tier=GPU,
            priority=82,
            runtime="ort",
            ep_names=("CUDAExecutionProvider",),
            vendors=("nvidia",),
            summary="NVIDIA GPU fallback through ONNX Runtime's CUDA execution provider.",
            install_hints=(
                (
                    "linux-x64",
                    "pip install \"anynpu[cuda]\" and install a matching NVIDIA driver / CUDA runtime libraries.",
                ),
                (
                    "windows-x64",
                    "pip install \"anynpu[cuda]\" and install the NVIDIA driver; CUDA/cuDNN DLLs may be needed "
                    "depending on the ORT release.",
                ),
                (
                    "*",
                    "pip install \"anynpu[cuda]\" on Windows/Linux x64 with an NVIDIA GPU and driver.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html",
            notes="Used as an accelerated fallback when no NPU execution provider is usable.",
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="rocm",
            name="AMD GPU (MIGraphX / ROCm)",
            tier=GPU,
            priority=79,
            runtime="ort",
            ep_names=("MIGraphXExecutionProvider", "ROCMExecutionProvider"),
            vendors=("amd",),
            summary="AMD GPU acceleration through ONNX Runtime ROCm or MIGraphX builds.",
            install_hints=(
                (
                    "linux-*",
                    "Install an ONNX Runtime build with ROCm or MIGraphX EP (AMD's ROCm packages) and a "
                    "compatible AMD GPU driver.",
                ),
                (
                    "*",
                    "ROCm / MIGraphX EPs are mainly available on Linux with an ONNX Runtime ROCm build.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html",
            notes="GPU fallback; does not use the Ryzen AI NPU (see vitisai).",
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="directml",
            name="Windows GPU / NPU via DirectML",
            tier=GPU,
            priority=76,
            runtime="ort",
            ep_names=("DirectMLExecutionProvider",),
            vendors=(),
            summary="Hardware acceleration on Windows through DirectML (GPU; some NPUs via drivers).",
            install_hints=(
                (
                    "windows-*",
                    "pip install \"anynpu[directml]\" (installs onnxruntime-directml). Requires Windows 10 1903+ "
                    "and a DirectX 12 capable device.",
                ),
                (
                    "*",
                    "DirectML EP is available on Windows through onnxruntime-directml.",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html",
            notes=(
                "Fallback acceleration on Windows. DirectML supports opsets up to 20 and runs on DirectX 12 "
                "devices; it is not a vendor NPU stack."
            ),
            min_ort_version="1.18.0",
        ),
        ProviderSpec(
            id="cpu",
            name="CPU (ONNX Runtime)",
            tier=CPU,
            priority=10,
            runtime="ort",
            ep_names=("CPUExecutionProvider",),
            vendors=(),
            summary="Reference ONNX Runtime CPU execution provider; always available.",
            install_hints=(
                (
                    "*",
                    "pip install \"anynpu[ort]\" (installs onnxruntime).",
                ),
            ),
            homepage="https://onnxruntime.ai/docs/execution-providers/",
            notes="The safe fallback for every machine and the reference for numerical checks.",
            min_ort_version="1.18.0",
        ),
    ]


_REGISTRY: Dict[str, ProviderSpec] = {}
_LOADED_PLUGINS = False
_PLUGIN_ERRORS: List[str] = []
_PLUGIN_DIAGNOSTICS: List[Dict[str, str]] = []


def _reset_registry_for_tests() -> None:
    """Clear the registry and reload built-ins and entry points."""
    global _LOADED_PLUGINS
    _REGISTRY.clear()
    _PLUGIN_ERRORS.clear()
    _PLUGIN_DIAGNOSTICS.clear()
    _LOADED_PLUGINS = False
    for spec in _builtin_specs():
        _REGISTRY[spec.id] = spec
    load_plugins()


def _validate_provider_spec(spec: Any) -> None:
    """Validate the versioned provider contract before registration/use."""
    if not isinstance(spec, ProviderSpec):
        raise ProviderContractError("provider must be a ProviderSpec")
    if spec.tier not in (NPU, GPU, CPU):
        raise ProviderContractError(f"provider {spec.id!r} has invalid tier {spec.tier!r}")
    if not spec.id or not isinstance(spec.id, str):
        raise ProviderContractError("provider id must not be empty")
    if any(not (ch.isalnum() or ch in "-_.") for ch in spec.id):
        raise ProviderContractError(f"provider id {spec.id!r} has invalid characters")
    if not isinstance(spec.priority, int):
        raise ProviderContractError(f"provider {spec.id!r} priority must be an integer")
    if not spec.summary or not isinstance(spec.summary, str):
        raise ProviderContractError(f"provider {spec.id!r} must have a summary")
    if spec.runtime not in ("ort", "openvino"):
        raise ProviderContractError(
            f"provider {spec.id!r} uses unsupported runtime {spec.runtime!r}"
        )
    ep_names = spec.ep_names
    if isinstance(ep_names, (list, tuple)) is False:
        raise ProviderContractError(f"provider {spec.id!r} ep_names must be a tuple of strings")
    if ep_names and any(not isinstance(name, str) or not name for name in ep_names):
        raise ProviderContractError(f"provider {spec.id!r} has an invalid EP name")
    if not ep_names:
        raise ProviderContractError(f"provider {spec.id!r} must declare at least one EP name")
    if spec.contract_version != BACKEND_CONTRACT_VERSION:
        raise ProviderContractError(
            f"provider {spec.id!r} contract_version {spec.contract_version} is incompatible "
            f"with supported version {BACKEND_CONTRACT_VERSION}"
        )


def register(spec: ProviderSpec, replace: bool = False) -> None:
    """Register an extra provider (or replace a built-in one)."""
    _validate_provider_spec(spec)
    if spec.id in _REGISTRY and not replace:
        raise ProviderContractError(f"provider {spec.id!r} is already registered")
    _REGISTRY[spec.id] = spec


def unregister(provider_id: str) -> None:
    _REGISTRY.pop(provider_id, None)


def _record_plugin_error(plugin_name: str, exc: Exception, stage: str = "load") -> None:
    _PLUGIN_ERRORS.append(f"plugin {plugin_name} failed: {exc}")
    _PLUGIN_DIAGNOSTICS.append(
        {
            "plugin": plugin_name,
            "stage": stage,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    )


def load_plugins() -> None:
    """Load third-party providers from the ``anynpu.providers`` entry points.

    Each plugin is isolated: import, factory and contract-validation failures
    are recorded as diagnostics and never crash the registry or the runtime.
    """
    global _LOADED_PLUGINS
    if _LOADED_PLUGINS:
        return
    _LOADED_PLUGINS = True
    try:
        eps = importlib.metadata.entry_points()
        selected = eps.select(group=ENTRY_POINT_GROUP) if hasattr(eps, "select") else eps.get(ENTRY_POINT_GROUP, [])
    except Exception as exc:  # pragma: no cover - depends on environment metadata
        _PLUGIN_ERRORS.append(f"could not read entry points: {exc}")
        _PLUGIN_DIAGNOSTICS.append(
            {"plugin": "<entry_points>", "stage": "discovery", "error_type": type(exc).__name__, "error": str(exc)}
        )
        return
    for entry in selected:
        name = str(getattr(entry, "name", "?"))
        try:
            loaded = entry.load()
        except Exception as exc:  # pragma: no cover - depends on installed plugins
            _record_plugin_error(name, exc, "import")
            continue
        try:
            objects = loaded() if callable(loaded) and not isinstance(loaded, ProviderSpec) else loaded
        except Exception as exc:  # pragma: no cover - depends on plugin factory
            _record_plugin_error(name, exc, "factory")
            continue
        if isinstance(objects, ProviderSpec):
            objects = [objects]
        try:
            iterator = list(objects)
        except Exception as exc:
            _record_plugin_error(name, exc, "iteration")
            continue
        for spec in iterator:
            try:
                _validate_provider_spec(spec)
            except Exception as exc:
                _record_plugin_error(name, exc, "contract")
                continue
            if spec.id not in _REGISTRY:
                spec.builtin = False
                _REGISTRY[spec.id] = spec
            else:
                _PLUGIN_ERRORS.append(
                    f"plugin {name} skipped: provider id {spec.id!r} already registered"
                )
                _PLUGIN_DIAGNOSTICS.append(
                    {
                        "plugin": name,
                        "stage": "duplicate",
                        "error_type": "DuplicateProvider",
                        "error": f"provider id {spec.id!r} already registered",
                    }
                )


def plugin_errors() -> List[str]:
    return list(_PLUGIN_ERRORS)


def plugin_diagnostics() -> List[Dict[str, str]]:
    return [dict(item) for item in _PLUGIN_DIAGNOSTICS]


def all_providers() -> List[ProviderSpec]:
    """Return every registered provider, highest priority first."""
    load_plugins()
    return sorted(_REGISTRY.values(), key=lambda p: (-p.priority, p.id))


def get_provider(provider_id: str) -> Optional[ProviderSpec]:
    load_plugins()
    return _REGISTRY.get(provider_id)


def resolve_provider_id(value: Optional[str]) -> Optional[str]:
    """Resolve aliases (``intel``, ``qualcomm``, ``auto`` ...) to a provider id."""
    if value is None:
        return None
    key = value.strip().lower()
    if not key:
        return None
    if key in _REGISTRY or key in {s.id for s in all_providers()}:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    return key


def providers_by_tier(tier: str) -> List[ProviderSpec]:
    return [p for p in all_providers() if p.tier == tier]


def provider_for_ep(ep_name: str) -> Optional[ProviderSpec]:
    for spec in all_providers():
        if ep_name in spec.ep_names:
            return spec
    return None


# Populate built-ins at import time. ``load_plugins`` only runs on first use.
for _spec in _builtin_specs():
    _REGISTRY[_spec.id] = _spec
