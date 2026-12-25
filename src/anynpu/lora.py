"""LoRA and QLoRA adapters in pure PyTorch (no PEFT/bitsandbytes dependency).

* :class:`LoRALinear` wraps a frozen ``nn.Linear`` with low-rank trainable
  matrices initialized so the adapter is a no-op at step zero.
* :func:`inject_lora` replaces matching linear layers recursively;
  :func:`merge_lora` folds adapter weights back into the base layer.
* :func:`save_lora_adapter` / :func:`load_lora_adapter` persist only adapter
  tensors in a portable format (``anynpu-lora-adapter-v1``).
* NF4 block quantization and :class:`QLoRALinear` provide QLoRA-style
  training: the base weight is stored as 4-bit NF4 codes plus per-block
  absmax scales and remains frozen; gradients update only LoRA adapters.

Hardware-specific kernel acceleration is not claimed; this is a portable
PyTorch implementation verified on CPU and usable on any device where PyTorch
gradients work.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .errors import TrainingError

try:  # keep module importable without PyTorch for base installs
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    torch = None  # type: ignore
    nn = None  # type: ignore

_ADAPTER_FORMAT = "anynpu-lora-adapter-v1"

# NF4 codebook (QLoRA) values normalized to [-1, 1].
NF4_CODEBOOK: Tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_DEFAULT_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "c_attn",
    "c_proj",
    "fc1",
    "fc2",
    "in_proj",
    "out_proj",
    "query",
    "key",
    "value",
    "dense",
)


def _require_torch() -> Any:
    if torch is None or nn is None:
        raise TrainingError(
            'PyTorch is required for LoRA/QLoRA. Install with: pip install "anynpu[train]" (or pip install torch).'
        )
    return torch


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: Tuple[str, ...] = _DEFAULT_TARGETS

    def __post_init__(self) -> None:
        if int(self.r) < 1:
            raise ValueError("LoRA rank r must be >= 1")
        if float(self.alpha) <= 0:
            raise ValueError("LoRA alpha must be > 0")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError("LoRA dropout must be in [0, 1)")

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.r)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        data["scaling"] = self.scaling
        return data


def _matches_target(name: str, full_name: str, targets: Sequence[str]) -> bool:
    if any(str(target) == "*" for target in targets):
        return True
    for target in targets:
        target = str(target)
        if name == target or full_name == target or full_name.endswith("." + target):
            return True
        if name.endswith("." + target):
            return True
    return False


class LoRALinear(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Frozen linear layer + trainable low-rank adapter (B initialized to zero)."""

    def __init__(self, base_layer: Any, config: LoRAConfig) -> None:
        torch_module = _require_torch()
        super().__init__()
        if not isinstance(base_layer, torch_module.nn.Linear):
            raise TypeError("LoRALinear expects an nn.Linear base layer")
        self.config = config
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.scaling = config.scaling
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.lora_A = torch_module.nn.Parameter(
            torch_module.empty((config.r, self.in_features))
        )
        self.lora_B = torch_module.nn.Parameter(
            torch_module.zeros((self.out_features, config.r))
        )
        torch_module.nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.dropout = (
            torch_module.nn.Dropout(config.dropout)
            if config.dropout > 0
            else torch_module.nn.Identity()
        )

    def forward(self, x: Any) -> Any:
        torch_module = _require_torch()
        base_output = self.base_layer(x)
        adapter_input = self.dropout(x)
        adapter_output = torch_module.nn.functional.linear(
            torch_module.nn.functional.linear(adapter_input, self.lora_A), self.lora_B
        )
        return base_output + adapter_output * self.scaling

    def merged_weight(self) -> Any:
        torch_module = _require_torch()
        with torch_module.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            return self.base_layer.weight + delta.to(
                device=self.base_layer.weight.device,
                dtype=self.base_layer.weight.dtype,
            )

    def merge_into_base(self) -> Any:
        torch_module = _require_torch()
        with torch_module.no_grad():
            self.base_layer.weight.copy_(self.merged_weight())
        return self.base_layer

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.config.r}, alpha={self.config.alpha}, scaling={self.scaling}"
        )


def inject_lora(
    model: Any,
    config: Optional[LoRAConfig] = None,
    *,
    target_modules: Optional[Sequence[str]] = None,
    freeze_non_lora: bool = True,
) -> Any:
    """Replace matching ``nn.Linear`` modules with :class:`LoRALinear`.

    By default all original model parameters are frozen so only LoRA adapter
    parameters are trainable.
    """
    torch_module = _require_torch()
    config = config or LoRAConfig()
    targets = list(config.target_modules if target_modules is None else target_modules)
    replaced: List[str] = []
    if freeze_non_lora:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def visit(module: Any, prefix: str) -> None:
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, torch_module.nn.Linear) and (
                not targets or _matches_target(name, full_name, targets)
            ):
                setattr(module, name, LoRALinear(child, config))
                replaced.append(full_name)
            else:
                visit(child, full_name)

    if isinstance(model, torch_module.nn.Linear):
        raise TrainingError("inject_lora expects a container module, not a bare nn.Linear")
    visit(model, "")
    if not replaced:
        raise TrainingError(
            "no nn.Linear modules matched LoRA targets; pass target_modules=['*'] to wrap all linear layers"
        )
    model.anynpu_lora_replaced = list(replaced)
    return model


def lora_parameters(model: Any) -> List[Any]:
    """Return the trainable LoRA parameters of a model."""
    return [
        parameter
        for name, parameter in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    ]


def merge_lora(model: Any) -> Any:
    """Fold every :class:`LoRALinear` adapter into its base layer and restore it."""
    _require_torch()

    def visit(module: Any) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                merged = child.merge_into_base()
                setattr(module, name, merged)
            else:
                visit(child)

    visit(model)
    return model


def lora_state_dict(model: Any) -> Dict[str, Any]:
    _require_torch()
    return {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
        if ("lora_A" in name or "lora_B" in name)
    }


def save_lora_adapter(
    path: Any,
    model: Any,
    config: Optional[LoRAConfig] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    torch_module = _require_torch()
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    config = config or LoRAConfig()
    payload = {
        "format": _ADAPTER_FORMAT,
        "config": config.to_dict(),
        "metadata": dict(metadata or {}),
        "state_dict": lora_state_dict(model),
        "torch_version": str(getattr(torch_module, "__version__", "unknown")),
    }
    torch_module.save(payload, str(target))
    return target


def load_lora_adapter(path: Any, model: Any, *, strict: bool = True) -> Dict[str, Any]:
    torch_module = _require_torch()
    source = Path(path).expanduser()
    if not source.is_file():
        raise TrainingError(f"LoRA adapter file not found: {source}")
    try:
        payload = torch_module.load(str(source), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch_module.load(str(source), map_location="cpu")
    except Exception as exc:
        raise TrainingError(f"Could not read LoRA adapter {source}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != _ADAPTER_FORMAT:
        raise TrainingError(f"{source} is not an AnyNPU LoRA adapter ({_ADAPTER_FORMAT})")
    state = payload.get("state_dict") or {}
    if not isinstance(state, dict) or not state:
        raise TrainingError(f"LoRA adapter {source} contains no adapter tensors")
    try:
        result = model.load_state_dict(state, strict=False)
    except Exception as exc:
        raise TrainingError(f"LoRA adapter does not match this model: {exc}") from exc
    if strict and getattr(result, "unexpected_keys", None):
        raise TrainingError(
            f"LoRA adapter {source} has unexpected keys: {', '.join(result.unexpected_keys[:5])}"
        )
    missing = [
        name
        for name in model.state_dict()
        if ("lora_A" in name or "lora_B" in name) and name not in state
    ]
    if strict and missing:
        raise TrainingError(
            f"LoRA adapter {source} is missing adapter keys: {', '.join(missing[:5])}"
        )
    return {"config": payload.get("config") or {}, "metadata": payload.get("metadata") or {}}


# ---------------------------------------------------------------------------
# NF4 quantization and QLoRA
# ---------------------------------------------------------------------------


@dataclass
class NF4Weight:
    """Frozen NF4 quantized matrix (codes + per-block absmax)."""

    codes: Any
    absmax: Any
    rows: int
    cols: int
    padded_cols: int
    block_size: int

    def dequantize(self) -> Any:
        torch_module = _require_torch()
        codebook = torch_module.tensor(
            NF4_CODEBOOK, dtype=torch_module.float32, device=self.absmax.device
        )
        values = codebook[self.codes.long()]
        values = values * self.absmax.unsqueeze(-1)
        flattened = values.reshape(self.rows, self.padded_cols)
        return flattened[:, : self.cols].contiguous()

    def storage_bytes(self) -> int:
        return int(self.codes.numel()) + int(self.absmax.numel()) * 4

    def f32_bytes(self) -> int:
        return int(self.rows * self.cols * 4)


def nf4_quantize(tensor: Any, block_size: int = 64) -> NF4Weight:
    """Quantize a 2D float tensor to NF4 blocks (block size 64 by default)."""
    torch_module = _require_torch()
    if not isinstance(tensor, torch_module.Tensor):
        tensor = torch_module.as_tensor(tensor)
    if tensor.dim() != 2:
        raise TrainingError("nf4_quantize expects a 2D weight tensor")
    if block_size < 2:
        raise TrainingError("NF4 block_size must be >= 2")
    original = tensor.detach().to(torch_module.float32)
    rows, cols = int(original.shape[0]), int(original.shape[1])
    num_blocks = (cols + block_size - 1) // block_size
    padded_cols = num_blocks * block_size
    if padded_cols != cols:
        padded = torch_module.zeros((rows, padded_cols), dtype=torch_module.float32)
        padded[:, :cols] = original
    else:
        padded = original
    blocks = padded.reshape(rows, num_blocks, block_size)
    absmax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    normalized = blocks / absmax.unsqueeze(-1)
    codebook = torch_module.tensor(NF4_CODEBOOK, dtype=torch_module.float32)
    # Nearest codebook entry per element.
    distances = (normalized.unsqueeze(-1) - codebook.view(1, 1, 1, -1)).abs()
    codes = distances.argmin(dim=-1).to(torch_module.uint8)
    return NF4Weight(
        codes=codes.contiguous(),
        absmax=absmax.contiguous(),
        rows=rows,
        cols=cols,
        padded_cols=padded_cols,
        block_size=block_size,
    )


def nf4_dequantize(weight: NF4Weight) -> Any:
    return weight.dequantize()


class QLoRALinear(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Frozen NF4-quantized linear base + trainable LoRA adapter."""

    def __init__(
        self,
        base_layer: Any,
        config: LoRAConfig,
        *,
        block_size: int = 64,
        quantized: Optional[NF4Weight] = None,
    ) -> None:
        torch_module = _require_torch()
        super().__init__()
        if not isinstance(base_layer, torch_module.nn.Linear):
            raise TypeError("QLoRALinear expects an nn.Linear base layer")
        self.config = config
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.scaling = config.scaling
        self.block_size = int(block_size)
        quantized = quantized or nf4_quantize(
            base_layer.weight.detach(), block_size=self.block_size
        )
        self.register_buffer("codes", quantized.codes)
        self.register_buffer("absmax", quantized.absmax)
        self._rows = quantized.rows
        self._cols = quantized.cols
        self._padded_cols = quantized.padded_cols
        if base_layer.bias is not None:
            self.register_buffer("bias", base_layer.bias.detach().clone())
        else:
            self.bias = None
        self.lora_A = torch_module.nn.Parameter(
            torch_module.empty((config.r, self.in_features))
        )
        self.lora_B = torch_module.nn.Parameter(
            torch_module.zeros((self.out_features, config.r))
        )
        torch_module.nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.dropout = (
            torch_module.nn.Dropout(config.dropout)
            if config.dropout > 0
            else torch_module.nn.Identity()
        )

    def current_weight(self) -> Any:
        torch_module = _require_torch()
        codebook = torch_module.tensor(
            NF4_CODEBOOK, dtype=torch_module.float32, device=self.absmax.device
        )
        values = codebook[self.codes.long()] * self.absmax.unsqueeze(-1)
        return values.reshape(self._rows, self._padded_cols)[:, : self._cols].contiguous()

    def forward(self, x: Any) -> Any:
        torch_module = _require_torch()
        weight = self.current_weight().to(dtype=x.dtype)
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        base_output = torch_module.nn.functional.linear(x, weight, bias)
        adapter_input = self.dropout(x).to(torch_module.float32)
        adapter_output = torch_module.nn.functional.linear(
            torch_module.nn.functional.linear(adapter_input, self.lora_A), self.lora_B
        ).to(dtype=x.dtype)
        return base_output + adapter_output * self.scaling

    def storage_bytes(self) -> int:
        bias_bytes = 0 if self.bias is None else int(self.bias.numel() * 4)
        return (
            int(self.codes.numel())
            + int(self.absmax.numel()) * 4
            + bias_bytes
            + int(self.lora_A.numel() * 4)
            + int(self.lora_B.numel() * 4)
        )

    def base_f32_bytes(self) -> int:
        bias_bytes = 0 if self.bias is None else int(self.bias.numel() * 4)
        return int(self.out_features * self.in_features * 4) + bias_bytes


def inject_qlora(
    model: Any,
    config: Optional[LoRAConfig] = None,
    *,
    target_modules: Optional[Sequence[str]] = None,
    block_size: int = 64,
    freeze_non_lora: bool = True,
) -> Any:
    """Replace matching linear layers with frozen NF4 QLoRA layers."""
    torch_module = _require_torch()
    config = config or LoRAConfig()
    targets = list(config.target_modules if target_modules is None else target_modules)
    replaced: List[str] = []
    if freeze_non_lora:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def visit(module: Any, prefix: str) -> None:
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, torch_module.nn.Linear) and (
                not targets or _matches_target(name, full_name, targets)
            ):
                setattr(
                    module,
                    name,
                    QLoRALinear(child, config, block_size=block_size),
                )
                replaced.append(full_name)
            else:
                visit(child, full_name)

    visit(model, "")
    if not replaced:
        raise TrainingError(
            "no nn.Linear modules matched QLoRA targets; pass target_modules=['*'] to wrap all linear layers"
        )
    model.anynpu_qlora_replaced = list(replaced)
    return model
