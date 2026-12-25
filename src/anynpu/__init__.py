"""AnyNPU - a cross-platform NPU runtime driver and universal model runtime.

AnyNPU sits between AI models and the NPU vendors' software stacks:

* it detects the NPU hardware and the installed vendor runtimes,
* selects and configures the right execution provider (with safe fallback),
* verifies and benchmarks candidates so the fastest correct backend wins,
* bridges training workloads to accelerator-aware frameworks such as PyTorch,
* serves warm NPU sessions over HTTP and prepares models for NPU deployment,
* and exposes one inference API (``AutoModel``) across ONNX, Hugging Face,
  TorchScript and scikit-learn models.
"""

__version__ = "0.5.0"

from .driver import NPUDriver
from .head_training import (
    FeatureSet,
    HeadTrainingOutcome,
    HeadTrainingResult,
    LinearHead,
    extract_features,
    train_head,
    train_linear_head,
)
from .importer import import_model
from .lowram import (
    LowRAMError,
    LowRAMPlan,
    LowRAMSession,
    create_lowram_bundle,
    is_lowram_plan,
    load_lowram_plan,
    prepare_lowram,
)
from .models import (
    BenchmarkResult,
    HardwareDevice,
    HardwareReport,
    ParityResult,
    ProviderSpec,
)
from .prepare import prepare_model
from .runtime import RuntimeInfo, SessionBundle, discover_runtime
from .training_engine import (
    AcceleratedTrainer,
    AutoTuneReport,
    DeviceProfile,
    Diagnosis,
    TrainingPolicy,
    TrainingTask,
    TrialResult,
    autotune_training,
    baseline_policy,
    generate_candidates,
    heuristic_policy,
    load_policy,
    probe_device_profile,
    save_policy,
)
from .tuning import benchmark_model, lookup_tuned_provider, tune_model
from .universal import AutoModel

__all__ = [
    "AcceleratedTrainer",
    "AutoModel",
    "AutoTuneReport",
    "BenchmarkResult",
    "DeviceProfile",
    "Diagnosis",
    "FeatureSet",
    "HardwareDevice",
    "HardwareReport",
    "HeadTrainingOutcome",
    "HeadTrainingResult",
    "LinearHead",
    "LowRAMError",
    "LowRAMPlan",
    "LowRAMSession",
    "NPUDriver",
    "ParityResult",
    "ProviderSpec",
    "RuntimeInfo",
    "SessionBundle",
    "TrainingPolicy",
    "TrainingTask",
    "TrialResult",
    "__version__",
    "autotune_training",
    "baseline_policy",
    "benchmark_model",
    "create_lowram_bundle",
    "discover_runtime",
    "extract_features",
    "generate_candidates",
    "heuristic_policy",
    "import_model",
    "is_lowram_plan",
    "load_lowram_plan",
    "load_policy",
    "lookup_tuned_provider",
    "prepare_lowram",
    "prepare_model",
    "probe_device_profile",
    "save_policy",
    "train_head",
    "train_linear_head",
    "tune_model",
]
