"""Exceptions raised by AnyNPU."""

from __future__ import annotations

from typing import Any


class AnyNPUError(RuntimeError):
    """Base class for all AnyNPU errors."""


class ModelError(AnyNPUError):
    """The model file is missing, unreadable or invalid."""


class RuntimeUnavailableError(AnyNPUError):
    """ONNX Runtime (or another required runtime) is not installed."""


class ProviderError(AnyNPUError):
    """Base class for provider selection errors."""


class ProviderNotFoundError(ProviderError):
    """The requested provider id is not registered."""


class ProviderUnavailableError(ProviderError):
    """The requested provider is registered but not usable on this machine."""


class NoProviderAvailableError(ProviderError):
    """No candidate execution provider is available under the constraints."""


class SessionCreationError(ProviderError):
    """All candidate providers failed to create a session."""


class TrainingError(AnyNPUError):
    """Training-related failure."""


class HeadTrainingError(AnyNPUError):
    """Frozen-backbone feature extraction or linear-head training failure."""


class NPUClientError(AnyNPUError):
    """HTTP client call to an AnyNPU server failed."""

    def __init__(self, message: str, status: int | None = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.payload = payload


class PreparationError(AnyNPUError):
    """Model preparation/quantization failure."""


class ModelImportError(AnyNPUError):
    """Model import/conversion to an AnyNPU bundle failed."""


class UniversalModelError(AnyNPUError):
    """Generic model loading or inference failure across frameworks."""


class LowRAMError(AnyNPUError):
    """Low-RAM plan preparation, loading or staged execution failure."""


class MemoryAllocationError(AnyNPUError):
    """Memory subsystem allocation or lifecycle failure."""


class NativeRuntimeError(AnyNPUError):
    """A Rust native core call failed or the native library is unavailable."""


class ProviderContractError(AnyNPUError, ValueError):
    """A provider plugin does not satisfy the versioned backend contract."""


class ProfilingError(AnyNPUError):
    """Execution profiling or trace parsing failed."""


class LLMError(AnyNPUError):
    """LLM runtime request, tokenizer or generation failure."""
