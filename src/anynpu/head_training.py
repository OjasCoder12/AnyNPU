"""Frozen-backbone training on any NPU: feature extraction + linear probing.

Full end-to-end backpropagation is only available on NPUs whose vendors ship
training-capable kernels (for example Ascend via ``torch_npu``). Every other
NPU can still accelerate the expensive part of transfer learning:

1. Run a frozen ONNX backbone on the NPU (through AnyNPU's normal session
   creation, fallback and tuning rules) to turn a dataset into features.
2. Train a small linear classifier head on those features with NumPy on CPU.
3. Save the head (weights, bias, class labels and feature normalization) as a
   portable ``.npz`` file.

This is real training of the head, with the NPU doing the heavy forward pass.
It is not full end-to-end NPU backpropagation, and the documentation says so.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .driver import NPUDriver
from .errors import HeadTrainingError
from .feeds import dtype_for_onnx
from .utils import truncate

HEAD_FORMAT = "anynpu-linear-head-v1"


@dataclass
class FeatureSet:
    """Features extracted from a frozen backbone on an AnyNPU provider."""

    features: np.ndarray
    provider_id: str
    provider_name: str
    tier: str
    ep_used: List[str]
    input_name: str
    output_name: str
    samples: int
    feature_dim: int
    extract_ms: float
    batch_size: int
    cache_retry: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "tier": self.tier,
            "ep_used": list(self.ep_used),
            "input_name": self.input_name,
            "output_name": self.output_name,
            "samples": self.samples,
            "feature_dim": self.feature_dim,
            "extract_ms": round(self.extract_ms, 3),
            "batch_size": self.batch_size,
            "cache_retry": self.cache_retry,
        }


@dataclass
class LinearHead:
    """A trained linear classifier over frozen-backbone features."""

    weights: np.ndarray          # (feature_dim, num_classes)
    bias: np.ndarray             # (num_classes,)
    classes: List[Any]           # class labels in output-index order
    feature_mean: np.ndarray     # (feature_dim,)
    feature_scale: np.ndarray    # (feature_dim,)

    @property
    def feature_dim(self) -> int:
        return int(self.weights.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.weights.shape[1])

    def _normalize(self, features: Any) -> np.ndarray:
        array = np.asarray(features, dtype=np.float64)
        if array.ndim != 2:
            raise HeadTrainingError(
                f"features must be a 2-D array (samples, feature_dim); got shape {list(array.shape)}"
            )
        if array.shape[1] != self.feature_dim:
            raise HeadTrainingError(
                f"expected {self.feature_dim} features per sample, got {array.shape[1]}"
            )
        return (array - self.feature_mean) / self.feature_scale

    def probabilities(self, features: Any) -> np.ndarray:
        """Class probabilities for raw (un-normalized) features."""
        logits = self._normalize(features) @ self.weights + self.bias
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict(self, features: Any) -> np.ndarray:
        """Predict class labels for raw features."""
        indices = np.argmax(self.probabilities(features), axis=1)
        if all(isinstance(label, str) for label in self.classes):
            labels = np.asarray(self.classes, dtype=object)
        else:
            labels = np.asarray(self.classes)
        return labels[indices]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": HEAD_FORMAT,
            "feature_dim": self.feature_dim,
            "num_classes": self.num_classes,
            "classes": [c.item() if isinstance(c, np.generic) else c for c in self.classes],
            "weights_shape": list(self.weights.shape),
        }

    def save(self, path: Any) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(target),
            format=np.array(HEAD_FORMAT),
            weights=self.weights.astype(np.float64),
            bias=self.bias.astype(np.float64),
            classes=np.asarray(self.classes, dtype=object),
            feature_mean=self.feature_mean.astype(np.float64),
            feature_scale=self.feature_scale.astype(np.float64),
        )
        return target

    @classmethod
    def load(cls, path: Any) -> "LinearHead":
        source = Path(path)
        if not source.is_file():
            raise HeadTrainingError(f"Head file not found: {source}")
        try:
            with np.load(str(source), allow_pickle=True) as data:
                fmt = str(data["format"].item()) if "format" in data else ""
                if fmt != HEAD_FORMAT:
                    raise HeadTrainingError(
                        f"{source} is not an AnyNPU linear head (format={fmt or 'missing'!r})"
                    )
                weights = np.asarray(data["weights"], dtype=np.float64)
                bias = np.asarray(data["bias"], dtype=np.float64)
                classes = data["classes"].tolist()
                mean = np.asarray(data["feature_mean"], dtype=np.float64)
                scale = np.asarray(data["feature_scale"], dtype=np.float64)
        except HeadTrainingError:
            raise
        except Exception as exc:
            raise HeadTrainingError(f"Could not read head file {source}: {truncate(str(exc), 300)}") from exc
        if weights.ndim != 2 or bias.ndim != 1 or weights.shape[1] != bias.shape[0]:
            raise HeadTrainingError(f"Corrupt head file {source}: weight/bias shapes do not match")
        if mean.shape != (weights.shape[0],) or scale.shape != (weights.shape[0],):
            raise HeadTrainingError(f"Corrupt head file {source}: normalization shapes do not match")
        if len(classes) != weights.shape[1]:
            raise HeadTrainingError(f"Corrupt head file {source}: class count does not match weights")
        return cls(weights=weights, bias=bias, classes=list(classes), feature_mean=mean, feature_scale=scale)


@dataclass
class HeadTrainingResult:
    """Metrics from training a linear head on extracted features."""

    head: LinearHead
    epochs: int
    initial_loss: float
    final_loss: float
    train_samples: int
    val_samples: int
    train_accuracy: float
    val_accuracy: Optional[float]
    train_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "head": self.head.to_dict(),
            "epochs": self.epochs,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "train_samples": self.train_samples,
            "val_samples": self.val_samples,
            "train_accuracy": self.train_accuracy,
            "val_accuracy": self.val_accuracy,
            "train_ms": round(self.train_ms, 3),
        }


@dataclass
class HeadTrainingOutcome:
    """Complete frozen-backbone training outcome: extraction + head training."""

    extraction: FeatureSet
    training: HeadTrainingResult

    @property
    def head(self) -> LinearHead:
        return self.training.head

    def to_dict(self) -> Dict[str, Any]:
        return {
            "extraction": self.extraction.to_dict(),
            "training": self.training.to_dict(),
        }


def extract_features(
    driver: NPUDriver,
    model: Any,
    inputs: Any,
    *,
    batch_size: int = 32,
    provider: Optional[str] = None,
    mode: str = "latency",
    cache_dir: Optional[Path] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    allow_fallback: bool = True,
    strict_npu: bool = False,
    output_index: int = 0,
) -> FeatureSet:
    """Run a frozen single-input ONNX backbone and return flattened features.

    ``inputs`` must have shape ``(N, *model_input_shape_without_batch)`` matching
    the model input's non-batch dimensions. The selected output must have a
    leading batch dimension; all remaining dimensions are flattened per sample.

    Fixed-batch models are fed their exact batch size (the final partial batch
    is padded and the padding is discarded from the features). Dynamic-batch
    models are fed ``batch_size`` samples at a time.
    """
    if batch_size < 1:
        raise HeadTrainingError("batch_size must be at least 1")
    array = np.asarray(inputs)
    if array.ndim < 2:
        raise HeadTrainingError(
            "inputs must include a leading sample dimension, e.g. shape (N, features) or (N, C, H, W)"
        )
    if array.shape[0] == 0:
        raise HeadTrainingError("inputs contain zero samples")

    bundle = driver.create_session(
        model,
        provider=provider,
        mode=mode,
        cache_dir=cache_dir,
        provider_options=provider_options,
        allow_fallback=allow_fallback,
        strict_npu=strict_npu,
    )
    metas = bundle.inputs
    if len(metas) != 1:
        raise HeadTrainingError(
            f"Frozen-backbone extraction currently supports single-input models; this model has {len(metas)} inputs"
        )
    meta = metas[0]
    shape = list(meta.shape)
    if len(shape) != array.ndim:
        raise HeadTrainingError(
            f"Model input {meta.name!r} has shape {shape}; expected data shaped (N, {shape[1:]}) "
            f"but got array shape {list(array.shape)}"
        )
    tail: List[int] = []
    for dim in shape[1:]:
        if isinstance(dim, int) and dim > 0:
            tail.append(int(dim))
        else:
            raise HeadTrainingError(
                f"Model input {meta.name!r} has a dynamic non-batch dimension ({dim!r}). "
                "Export the backbone with fixed feature/image dimensions before linear probing."
            )
    if tuple(array.shape[1:]) != tuple(tail):
        raise HeadTrainingError(
            f"Model input {meta.name!r} expects samples of shape {tail}, got {list(array.shape[1:])}"
        )
    try:
        dtype = dtype_for_onnx(meta.type)
    except Exception as exc:
        raise HeadTrainingError(str(exc)) from exc
    if dtype is object:
        raise HeadTrainingError("String model inputs are not supported for feature extraction.")
    try:
        cast = array.astype(dtype, copy=False)
    except (TypeError, ValueError) as exc:
        raise HeadTrainingError(f"Could not cast inputs to {dtype}: {exc}") from exc

    outputs_meta = bundle.outputs
    if not outputs_meta:
        raise HeadTrainingError("Model has no outputs")
    resolved_index = output_index if output_index >= 0 else len(outputs_meta) + output_index
    if resolved_index < 0 or resolved_index >= len(outputs_meta):
        raise HeadTrainingError(
            f"output_index {output_index} is out of range for a model with {len(outputs_meta)} output(s)"
        )
    output_name = outputs_meta[resolved_index].name

    first_dim = shape[0]
    fixed_batch = first_dim if isinstance(first_dim, int) and first_dim > 0 else None
    step = fixed_batch if fixed_batch is not None else int(batch_size)
    total = cast.shape[0]
    feature_chunks: List[np.ndarray] = []
    started = time.perf_counter()
    try:
        for start in range(0, total, step):
            chunk = cast[start : start + step]
            actual = chunk.shape[0]
            if actual < step:
                pad_shape = (step - actual,) + tuple(chunk.shape[1:])
                feed_batch = np.concatenate([chunk, np.zeros(pad_shape, dtype=chunk.dtype)], axis=0)
            else:
                feed_batch = chunk
            outputs = bundle.run({meta.name: feed_batch})
            raw = np.asarray(outputs[resolved_index])
            if raw.ndim == 0 or raw.shape[0] != step:
                raise HeadTrainingError(
                    f"Output {output_name!r} returned shape {list(raw.shape)} for a batch of {step}; "
                    "features must keep the leading batch dimension"
                )
            if not np.issubdtype(raw.dtype, np.number):
                raise HeadTrainingError(
                    f"Output {output_name!r} has non-numeric dtype {raw.dtype}; cannot train a linear head"
                )
            raw = raw[:actual]
            feature_chunks.append(raw.reshape(actual, -1))
    except HeadTrainingError:
        raise
    except Exception as exc:
        raise HeadTrainingError(f"Feature extraction failed on {bundle.provider_id}: {truncate(str(exc), 400)}") from exc
    extract_ms = (time.perf_counter() - started) * 1000.0
    features = np.concatenate(feature_chunks, axis=0).astype(np.float32, copy=False)
    if features.ndim != 2 or features.shape[0] != total or features.shape[1] == 0:
        raise HeadTrainingError(f"Unexpected feature shape {list(features.shape)} for {total} samples")
    return FeatureSet(
        features=features,
        provider_id=bundle.provider_id,
        provider_name=bundle.provider_name,
        tier=bundle.tier,
        ep_used=list(bundle.ep_used),
        input_name=meta.name,
        output_name=output_name,
        samples=int(total),
        feature_dim=int(features.shape[1]),
        extract_ms=extract_ms,
        batch_size=int(step),
        cache_retry=bundle.cache_retry,
    )


def _python_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def train_linear_head(
    features: Any,
    labels: Any,
    *,
    epochs: int = 200,
    lr: float = 0.05,
    l2: float = 1e-3,
    val_fraction: float = 0.2,
    seed: int = 0,
    classes: Optional[Sequence[Any]] = None,
) -> HeadTrainingResult:
    """Train a softmax linear classifier on features with NumPy (CPU).

    The split is stratified by class, feature standardisation is fitted on the
    training split only, and optimisation is full-batch Adam with L2 weight
    decay. This is ordinary linear probing, not backpropagation through the
    NPU backbone.
    """
    if epochs < 1:
        raise HeadTrainingError("epochs must be at least 1")
    if lr <= 0:
        raise HeadTrainingError("lr must be positive")
    if l2 < 0:
        raise HeadTrainingError("l2 must not be negative")
    if not (0.0 <= val_fraction < 1.0):
        raise HeadTrainingError("val_fraction must be in [0, 1)")
    try:
        matrix = np.asarray(features, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise HeadTrainingError(f"features could not be converted to numbers: {exc}") from exc
    if matrix.ndim != 2:
        raise HeadTrainingError(f"features must be 2-D (samples, feature_dim); got {list(matrix.shape)}")
    if not np.all(np.isfinite(matrix)):
        raise HeadTrainingError("features contain NaN or infinite values")
    y_array = np.asarray(labels)
    if y_array.ndim != 1 or y_array.shape[0] != matrix.shape[0]:
        raise HeadTrainingError(
            f"labels must be 1-D with {matrix.shape[0]} entries; got shape {list(y_array.shape)}"
        )
    n_samples, feature_dim = matrix.shape
    if n_samples < 2:
        raise HeadTrainingError("at least two labelled samples are required to train a head")

    raw_labels = [_python_scalar(v) for v in y_array.tolist()]
    if classes is None:
        try:
            unique = np.unique(y_array).tolist()
        except Exception as exc:
            raise HeadTrainingError(f"Could not determine classes from labels: {exc}") from exc
        class_list = [_python_scalar(v) for v in unique]
    else:
        class_list = [_python_scalar(v) for v in classes]
        if len(set(class_list)) != len(class_list):
            raise HeadTrainingError("classes must be unique")
    if len(class_list) < 2:
        raise HeadTrainingError("at least two classes are required to train a classifier head")
    index_of = {label: i for i, label in enumerate(class_list)}
    try:
        y_index = np.asarray([index_of[label] for label in raw_labels], dtype=np.int64)
    except KeyError as exc:
        raise HeadTrainingError(f"label {exc.args[0]!r} is not present in classes") from exc
    k = len(class_list)

    rng = np.random.default_rng(seed)
    train_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    for class_index in range(k):
        members = np.where(y_index == class_index)[0]
        rng.shuffle(members)
        if val_fraction > 0 and len(members) >= 2:
            n_val = int(round(len(members) * val_fraction))
            n_val = max(1, min(n_val, len(members) - 1))
        else:
            n_val = 0
        val_parts.append(members[:n_val])
        train_parts.append(members[n_val:])
    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    if train_idx.size == 0:
        raise HeadTrainingError("no training samples remain after the train/validation split")
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    mean = matrix[train_idx].mean(axis=0)
    std = matrix[train_idx].std(axis=0)
    scale = np.where(std < 1e-6, 1.0, std)
    x_train = (matrix[train_idx] - mean) / scale
    x_val = (matrix[val_idx] - mean) / scale if val_idx.size else np.zeros((0, feature_dim))
    y_train_idx = y_index[train_idx]
    one_hot = np.eye(k, dtype=np.float64)[y_train_idx]
    n_train = x_train.shape[0]

    weights = np.zeros((feature_dim, k), dtype=np.float64)
    bias = np.zeros((k,), dtype=np.float64)
    m_w = np.zeros_like(weights)
    v_w = np.zeros_like(weights)
    m_b = np.zeros_like(bias)
    v_b = np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def loss_and_grads() -> Tuple[float, np.ndarray, np.ndarray]:
        logits = x_train @ weights + bias
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        data_loss = -np.mean(np.log(np.clip(probs[np.arange(n_train), y_train_idx], 1e-12, 1.0)))
        loss = float(data_loss + 0.5 * l2 * np.sum(weights * weights))
        error = (probs - one_hot) / n_train
        grad_w = x_train.T @ error + l2 * weights
        grad_b = np.sum(error, axis=0)
        return loss, grad_w, grad_b

    started = time.perf_counter()
    initial_loss, grad_w, grad_b = loss_and_grads()
    final_loss = initial_loss
    for step in range(1, int(epochs) + 1):
        m_w = beta1 * m_w + (1 - beta1) * grad_w
        v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
        m_w_hat = m_w / (1 - beta1**step)
        v_w_hat = v_w / (1 - beta2**step)
        m_b_hat = m_b / (1 - beta1**step)
        v_b_hat = v_b / (1 - beta2**step)
        weights -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
        bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
        final_loss, grad_w, grad_b = loss_and_grads()
    train_ms = (time.perf_counter() - started) * 1000.0

    train_pred = np.argmax(x_train @ weights + bias, axis=1)
    train_accuracy = float(np.mean(train_pred == y_train_idx))
    val_accuracy: Optional[float] = None
    if val_idx.size:
        val_logits = x_val @ weights + bias
        val_accuracy = float(np.mean(np.argmax(val_logits, axis=1) == y_index[val_idx]))

    head = LinearHead(
        weights=weights,
        bias=bias,
        classes=class_list,
        feature_mean=mean,
        feature_scale=scale,
    )
    return HeadTrainingResult(
        head=head,
        epochs=int(epochs),
        initial_loss=float(initial_loss),
        final_loss=float(final_loss),
        train_samples=int(n_train),
        val_samples=int(val_idx.size),
        train_accuracy=train_accuracy,
        val_accuracy=val_accuracy,
        train_ms=train_ms,
    )


def train_head(
    driver: NPUDriver,
    model: Any,
    inputs: Any,
    labels: Any,
    *,
    batch_size: int = 32,
    provider: Optional[str] = None,
    mode: str = "latency",
    cache_dir: Optional[Path] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    allow_fallback: bool = True,
    strict_npu: bool = False,
    output_index: int = 0,
    epochs: int = 200,
    lr: float = 0.05,
    l2: float = 1e-3,
    val_fraction: float = 0.2,
    seed: int = 0,
    classes: Optional[Sequence[Any]] = None,
) -> HeadTrainingOutcome:
    """Extract features on the best NPU/accelerator and train a linear head."""
    labels_array = np.asarray(labels)
    if labels_array.ndim != 1:
        raise HeadTrainingError(f"labels must be 1-D; got shape {list(labels_array.shape)}")
    extraction = extract_features(
        driver,
        model,
        inputs,
        batch_size=batch_size,
        provider=provider,
        mode=mode,
        cache_dir=cache_dir,
        provider_options=provider_options,
        allow_fallback=allow_fallback,
        strict_npu=strict_npu,
        output_index=output_index,
    )
    if labels_array.shape[0] != extraction.samples:
        raise HeadTrainingError(
            f"labels length {labels_array.shape[0]} does not match the number of extracted samples "
            f"{extraction.samples}"
        )
    training = train_linear_head(
        extraction.features,
        labels_array,
        epochs=epochs,
        lr=lr,
        l2=l2,
        val_fraction=val_fraction,
        seed=seed,
        classes=classes,
    )
    return HeadTrainingOutcome(extraction=extraction, training=training)
