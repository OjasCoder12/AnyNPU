"""Model preparation for NPU-friendly ONNX models.

NPU execution providers give their best performance with static shapes and
quantized (QDQ) models. This module turns a float ONNX model into an
NPU-ready one:

* fix dynamic dimensions to concrete static shapes (``--batch-size`` /
  ``--shape``), and
* quantize to QDQ (static quantization with calibration data) or dynamic
  quantization.

Static quantization needs calibration inputs. AnyNPU can generate synthetic
calibration batches or read real ones from an ``.npz`` file. Real calibration
data gives the best accuracy; random calibration is a quick smoke path.
The optional dependencies are ``onnx`` (``pip install "anynpu[prepare]"``) and
ONNX Runtime, which is already required for inference.
"""

from __future__ import annotations

import copy
import logging
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .errors import PreparationError
from .feeds import make_random_feeds
from .utils import truncate


@dataclass
class PrepareReport:
    """Summary of a model preparation run."""

    input_model: str
    output_model: str
    format: str
    quantized: bool
    shapes_fixed: bool
    activation: Optional[str] = None
    weight: Optional[str] = None
    per_channel: bool = False
    calibration: str = "none"
    calibration_samples: int = 0
    original_size_bytes: int = 0
    result_size_bytes: int = 0
    inputs: Dict[str, List[Any]] = field(default_factory=dict)
    outputs: Dict[str, List[Any]] = field(default_factory=dict)
    shapes: Dict[str, List[int]] = field(default_factory=dict)
    unresolved_dynamic_dims: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_model": self.input_model,
            "output_model": self.output_model,
            "format": self.format,
            "quantized": self.quantized,
            "shapes_fixed": self.shapes_fixed,
            "activation": self.activation,
            "weight": self.weight,
            "per_channel": self.per_channel,
            "calibration": self.calibration,
            "calibration_samples": self.calibration_samples,
            "original_size_bytes": self.original_size_bytes,
            "result_size_bytes": self.result_size_bytes,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "shapes": self.shapes,
            "unresolved_dynamic_dims": list(self.unresolved_dynamic_dims),
            "notes": list(self.notes),
        }


def _import_prepare_dependencies() -> Tuple[Any, Any, Any, Any]:
    """Import onnx and onnxruntime.quantization lazily with clear errors."""
    try:
        import onnx  # type: ignore
    except ImportError as exc:
        raise PreparationError(
            'Model preparation needs the onnx package. Install it with: pip install "anynpu[prepare]" '
            "(or: pip install onnx)."
        ) from exc
    try:
        import onnxruntime as ort  # type: ignore
        from onnxruntime import quantization  # type: ignore
    except ImportError as exc:
        raise PreparationError(
            "Model preparation needs ONNX Runtime with its quantization tools. Install a build for "
            'your accelerator, e.g. pip install "anynpu[ort]".'
        ) from exc
    return onnx, ort, quantization, onnx.shape_inference


def _dim_list(value_info: Any) -> List[Any]:
    """Return a tensor shape as a list of ints or symbolic strings."""
    shape = value_info.type.tensor_type.shape
    result: List[Any] = []
    for dim in shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            result.append(int(dim.dim_value))
        elif dim.dim_param:
            result.append(str(dim.dim_param))
        else:
            result.append(None)
    return result


def _validate_shapes(shapes: Optional[Mapping[str, Sequence[int]]]) -> Dict[str, List[int]]:
    parsed: Dict[str, List[int]] = {}
    for name, dims in (shapes or {}).items():
        if not isinstance(name, str) or not name:
            raise PreparationError("Shape overrides must use non-empty input names.")
        try:
            values = [int(v) for v in dims]
        except (TypeError, ValueError) as exc:
            raise PreparationError(f"Shape for input {name!r} must contain integers: {dims!r}") from exc
        if any(v <= 0 for v in values):
            raise PreparationError(f"Shape for input {name!r} must contain positive integers: {values}")
        parsed[name] = values
    return parsed


def _resolve_static_shapes(
    model: Any,
    batch_size: Optional[int],
    shape_overrides: Mapping[str, List[int]],
    *,
    purpose: str,
) -> Dict[str, List[int]]:
    """Resolve every graph input to a concrete positive shape."""
    if batch_size is not None and (isinstance(batch_size, bool) or int(batch_size) < 1):
        raise PreparationError("batch_size must be a positive integer")
    inputs = list(model.graph.input)
    names = {inp.name for inp in inputs}
    unknown = [name for name in shape_overrides if name not in names]
    if unknown:
        raise PreparationError(
            f"Shape override given for unknown input(s): {', '.join(unknown)}. "
            f"Model inputs: {', '.join(inp.name for inp in inputs)}."
        )
    resolved: Dict[str, List[int]] = {}
    for inp in inputs:
        dims = inp.type.tensor_type.shape.dim
        rank = len(dims)
        if inp.name in shape_overrides:
            values = list(shape_overrides[inp.name])
            if len(values) != rank:
                raise PreparationError(
                    f"Shape override for input {inp.name!r} has rank {len(values)} but the model input "
                    f"has rank {rank} ({[d.dim_param or (d.dim_value if d.HasField('dim_value') else '?') for d in dims]})."
                )
            resolved[inp.name] = values
            continue
        values = []
        for index, dim in enumerate(dims):
            has_value = dim.HasField("dim_value") and dim.dim_value > 0
            if index == 0:
                if batch_size is not None:
                    values.append(int(batch_size))
                elif has_value:
                    values.append(int(dim.dim_value))
                else:
                    values.append(1)
            elif has_value:
                values.append(int(dim.dim_value))
            else:
                label = dim.dim_param or "?"
                raise PreparationError(
                    f"Input {inp.name!r} has a dynamic non-batch dimension {index} ({label!r}). "
                    f"Pass --shape {inp.name}=... with a complete static shape for {purpose}."
                )
        resolved[inp.name] = values
    return resolved


def _apply_static_shapes(onnx: Any, onnx_model: Any, resolved: Mapping[str, List[int]]) -> Any:
    model = copy.deepcopy(onnx_model)
    for inp in model.graph.input:
        values = resolved.get(inp.name)
        if values is None:
            continue
        dims = inp.type.tensor_type.shape.dim
        for dim, value in zip(dims, values):
            dim.ClearField("dim_param")
            dim.dim_value = int(value)
    # Clear symbolic annotations on outputs/intermediates so shape inference
    # can propagate the concrete input shapes without conflicts.
    for value_info in list(model.graph.output) + list(model.graph.value_info):
        for dim in value_info.type.tensor_type.shape.dim:
            if dim.HasField("dim_param"):
                dim.ClearField("dim_param")
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except Exception as exc:
        raise PreparationError(
            f"ONNX shape inference failed after fixing input shapes: {truncate(str(exc), 400)}"
        ) from exc
    try:
        onnx.checker.check_model(inferred)
    except Exception as exc:
        raise PreparationError(
            f"Static-shape model failed ONNX validation: {truncate(str(exc), 400)}"
        ) from exc
    return inferred


def _unresolved_dynamic_dims(onnx_model: Any) -> List[str]:
    unresolved: List[str] = []
    for collection, label in ((onnx_model.graph.input, "input"), (onnx_model.graph.output, "output")):
        for value_info in collection:
            dims = value_info.type.tensor_type.shape.dim
            for index, dim in enumerate(dims):
                if not (dim.HasField("dim_value") and dim.dim_value > 0):
                    unresolved.append(f"{label}:{value_info.name}:{index}")
    return unresolved


_ELEM_TYPE_NAMES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
}


def _input_meta(onnx_model: Any) -> List[Dict[str, Any]]:
    result = []
    for inp in onnx_model.graph.input:
        elem = int(inp.type.tensor_type.elem_type)
        result.append(
            {
                "name": inp.name,
                "shape": _dim_list(inp),
                "type": _ELEM_TYPE_NAMES.get(elem, f"elem_type_{elem}"),
            }
        )
    return result


def _output_meta(onnx_model: Any) -> List[Dict[str, Any]]:
    return [{"name": out.name, "shape": _dim_list(out)} for out in onnx_model.graph.output]


def _validate_output_path(input_path: Path, output_path: Path) -> Tuple[Path, Path]:
    src = input_path.expanduser()
    dst = output_path.expanduser()
    if not src.is_file():
        raise PreparationError(f"Input model not found: {src}")
    if dst.exists() and dst.is_dir():
        raise PreparationError(f"Output path is a directory: {dst}")
    if dst.resolve() == src.resolve():
        raise PreparationError("Output model path must be different from the input model path.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    return src, dst


def _build_random_batches(
    onnx: Any,
    ort: Any,
    original_model: Any,
    resolved: Mapping[str, List[int]],
    samples: int,
    seed: int,
) -> Tuple[List[Dict[str, np.ndarray]], int]:
    """Create synthetic calibration batches with the model's real dtypes."""
    probe_model = _apply_static_shapes(onnx, original_model, resolved)
    try:
        session = ort.InferenceSession(
            probe_model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
    except Exception as exc:
        raise PreparationError(
            f"Could not create a CPU calibration session for this model: {truncate(str(exc), 400)}"
        ) from exc
    first_shape = next(iter(resolved.values()), [1])
    batch = max(1, int(first_shape[0]))
    for name, shape in resolved.items():
        if int(shape[0]) != batch:
            raise PreparationError(
                f"All inputs must share the same batch size for automatic calibration; "
                f"{name!r} has batch {shape[0]} while another input has batch {batch}. "
                "Use a calibration .npz instead."
            )
    batches_count = max(1, math.ceil(max(1, int(samples)) / batch))
    batches: List[Dict[str, np.ndarray]] = []
    for index in range(batches_count):
        batches.append(make_random_feeds(session, seed=int(seed) + index))
    return batches, batch * batches_count


def _build_file_batches(
    calibration_path: Path,
    original_model: Any,
    resolved: Optional[Mapping[str, List[int]]],
    batch_size: Optional[int],
) -> Tuple[List[Dict[str, np.ndarray]], int, int]:
    """Load real calibration samples from an NPZ file into feed batches."""
    path = calibration_path.expanduser()
    if not path.is_file():
        raise PreparationError(f"Calibration file not found: {path}")
    inputs = list(original_model.graph.input)
    try:
        archive = np.load(str(path), allow_pickle=False)
    except Exception as exc:
        raise PreparationError(f"Could not read calibration file {path}: {truncate(str(exc), 300)}") from exc
    arrays: Dict[str, np.ndarray] = {}
    try:
        files = set(archive.files)
        missing = [inp.name for inp in inputs if inp.name not in files]
        if missing:
            raise PreparationError(
                f"Calibration file {path} is missing arrays for model input(s): {', '.join(missing)}. "
                f"Found arrays: {', '.join(sorted(files)) or 'none'}."
            )
        sample_counts = set()
        for inp in inputs:
            arr = np.asarray(archive[inp.name])
            model_dims = _dim_list(inp)
            if arr.ndim != len(model_dims):
                expected_desc = "(N, " + ", ".join(str(d) for d in model_dims[1:]) + ")" if len(model_dims) > 1 else "(N,)"
                raise PreparationError(
                    f"Calibration array {inp.name!r} has shape {list(arr.shape)}; expected "
                    f"{expected_desc} (rank {len(model_dims)})."
                )
            sample_counts.add(int(arr.shape[0]))
            # Validate fixed non-batch dimensions and any resolved static shape.
            expected_tail: List[Any]
            if resolved is not None and inp.name in resolved:
                expected_tail = list(resolved[inp.name][1:])
            else:
                expected_tail = [d if isinstance(d, int) else None for d in model_dims[1:]]
            for index, expected in enumerate(expected_tail):
                if isinstance(expected, int) and expected > 0 and int(arr.shape[1 + index]) != expected:
                    raise PreparationError(
                        f"Calibration array {inp.name!r} has dimension {index + 1} = {arr.shape[1 + index]} "
                        f"but the model expects {expected}."
                    )
            if arr.dtype == object or not np.issubdtype(arr.dtype, np.number) and arr.dtype != np.bool_:
                raise PreparationError(
                    f"Calibration array {inp.name!r} must be numeric (got dtype {arr.dtype})."
                )
            arrays[inp.name] = arr
        if len(sample_counts) != 1:
            raise PreparationError(
                f"All calibration arrays must contain the same number of samples; got {sorted(sample_counts)}."
            )
        total_samples = sample_counts.pop()
        if total_samples < 1:
            raise PreparationError("Calibration arrays must contain at least one sample.")
    finally:
        archive.close()

    # Decide the calibration batch size.
    if resolved is not None:
        batch = int(next(iter(resolved.values()))[0])
        fixed_batch = True
    else:
        first_dims = []
        for inp in inputs:
            dims = inp.type.tensor_type.shape.dim
            if dims and dims[0].HasField("dim_value") and dims[0].dim_value > 0:
                first_dims.append(int(dims[0].dim_value))
        if batch_size is not None:
            batch = int(batch_size)
            fixed_batch = True
        elif first_dims:
            if len(set(first_dims)) != 1:
                raise PreparationError(
                    f"Model inputs have conflicting fixed batch sizes {first_dims}; calibration cannot be batched."
                )
            batch = first_dims[0]
            fixed_batch = True
        else:
            batch = 1
            fixed_batch = False
    if batch <= 0:
        raise PreparationError("Calibration batch size must be positive.")
    batches: List[Dict[str, np.ndarray]] = []
    for start in range(0, total_samples, batch):
        chunk = {name: arrays[name][start : start + batch] for name in arrays}
        actual = min(batch, total_samples - start)
        if fixed_batch and actual < batch:
            padded: Dict[str, np.ndarray] = {}
            for name, value in chunk.items():
                pad_shape = (batch - actual,) + tuple(value.shape[1:])
                padded[name] = np.concatenate([value, np.zeros(pad_shape, dtype=value.dtype)], axis=0)
            chunk = padded
        batches.append(chunk)
    return batches, total_samples, batch


def prepare_model(
    model_path: Any,
    output_path: Any,
    *,
    quantize: str = "qdq",
    activation: str = "uint8",
    weight: str = "uint8",
    per_channel: bool = False,
    samples: int = 32,
    calibration: Optional[Any] = None,
    batch_size: Optional[int] = None,
    shapes: Optional[Mapping[str, Sequence[int]]] = None,
    seed: int = 0,
) -> PrepareReport:
    """Fix shapes and/or quantize an ONNX model for NPU deployment.

    ``quantize`` is ``"qdq"`` (static QDQ quantization with calibration data),
    ``"dynamic"`` (dynamic quantization, no calibration) or ``"none"`` (shape
    fixing only). Shapes are made static when ``batch_size`` or ``shapes`` is
    supplied; otherwise the model keeps its original dynamic dimensions.
    """
    quantize = str(quantize or "none").lower()
    if quantize not in ("qdq", "dynamic", "none"):
        raise PreparationError("quantize must be 'qdq', 'dynamic' or 'none'.")
    if activation not in ("uint8", "uint16"):
        raise PreparationError("activation must be 'uint8' or 'uint16'.")
    if weight not in ("uint8", "int8"):
        raise PreparationError("weight must be 'uint8' or 'int8'.")
    if isinstance(samples, bool) or int(samples) < 1:
        raise PreparationError("samples must be a positive integer.")
    if quantize == "dynamic" and activation not in ("uint8", "uint16"):
        raise PreparationError("activation must be 'uint8' or 'uint16'.")

    onnx, ort, quantization, _ = _import_prepare_dependencies()
    from .bundle import resolve_onnx_model_path

    resolved_model = resolve_onnx_model_path(model_path)
    src, dst = _validate_output_path(Path(str(resolved_model)), Path(str(output_path)))
    original_size = src.stat().st_size
    try:
        original_model = onnx.load(str(src))
    except Exception as exc:
        raise PreparationError(f"Could not load ONNX model {src}: {truncate(str(exc), 300)}") from exc

    overrides = _validate_shapes(shapes)
    batch_value = int(batch_size) if batch_size is not None else None
    fix_shapes = bool(overrides) or batch_value is not None
    resolved_for_fix: Optional[Dict[str, List[int]]] = None
    working_model = original_model
    notes: List[str] = []
    if fix_shapes:
        resolved_for_fix = _resolve_static_shapes(
            original_model, batch_value, overrides, purpose="static shape fixing"
        )
        working_model = _apply_static_shapes(onnx, original_model, resolved_for_fix)
    elif quantize == "none":
        raise PreparationError(
            "Nothing to do: choose --format qdq/dynamic or fix shapes with --batch-size / --shape."
        )

    calibration_source = "none"
    calibration_samples = 0
    reader_batches: Optional[List[Dict[str, np.ndarray]]] = None

    if quantize == "qdq":
        if calibration is not None:
            calibration_source = "file"
            reader_batches, calibration_samples, _calibration_batch = _build_file_batches(
                Path(str(calibration)), original_model, resolved_for_fix, batch_value
            )
            notes.append(f"Calibration data loaded from {Path(str(calibration)).expanduser()}.")
        else:
            calibration_source = "random"
            resolved_for_cal = resolved_for_fix
            if resolved_for_cal is None:
                resolved_for_cal = _resolve_static_shapes(
                    original_model, batch_value, overrides, purpose="automatic calibration"
                )
            reader_batches, calibration_samples = _build_random_batches(
                onnx, ort, original_model, resolved_for_cal, int(samples), int(seed)
            )
            notes.append(
                "Random calibration tensors were used. For real accuracy, rerun with "
                "--calibration data.npz containing representative inputs."
            )

    per_channel = bool(per_channel)
    with tempfile.TemporaryDirectory(prefix="anynpu-prepare-") as temp_dir:
        temp_path = Path(temp_dir)
        if fix_shapes:
            stage_input = temp_path / "static.onnx"
            onnx.save(working_model, str(stage_input))
            saved_static = working_model
        else:
            stage_input = src
            saved_static = original_model

        previous_disable = logging.root.manager.disable
        logging.disable(logging.CRITICAL)  # silence ORT quantization advisory warnings
        try:
            if quantize == "none":
                onnx.save(saved_static, str(dst))
            elif quantize == "dynamic":
                weights = quantization.QuantType.QInt8 if weight == "int8" else quantization.QuantType.QUInt8
                quantization.quantize_dynamic(
                    str(stage_input), str(dst), per_channel=per_channel, weight_type=weights
                )
                notes.append(
                    "Dynamic quantization keeps activations in float and quantizes weights at runtime; "
                    "it needs no calibration data but is not QDQ. Prefer --format qdq for QNN/Vitis AI NPUs."
                )
            else:
                class _Reader(quantization.CalibrationDataReader):  # type: ignore[misc, valid-type]
                    def __init__(self, batches: List[Dict[str, np.ndarray]]) -> None:
                        self._batches = batches
                        self._iterator: Optional[Any] = None

                    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
                        if self._iterator is None:
                            self._iterator = iter(self._batches)
                        return next(self._iterator, None)

                    def rewind(self) -> None:
                        self._iterator = None

                activations = (
                    quantization.QuantType.QUInt16 if activation == "uint16" else quantization.QuantType.QUInt8
                )
                weights = quantization.QuantType.QInt8 if weight == "int8" else quantization.QuantType.QUInt8
                quantization.quantize_static(
                    str(stage_input),
                    str(dst),
                    _Reader(reader_batches or []),
                    quant_format=quantization.QuantFormat.QDQ,
                    activation_type=activations,
                    weight_type=weights,
                    per_channel=per_channel,
                )
                if activation == "uint16":
                    notes.append(
                        "uint16 activations use com.microsoft QuantizeLinear/DequantizeLinear on opsets < 21; "
                        "QNN supports these ops, but verify other runtimes with `anynpu bench`."
                    )
                notes.append(
                    "Check NPU-vs-CPU parity on the prepared model with `anynpu bench OUTPUT --atol 0.05 --rtol 0.05`. "
                    "Bench compares execution providers on the prepared model, so also compare its outputs with the "
                    "original float model on validation data to measure quantization accuracy."
                )
        except PreparationError:
            raise
        except Exception as exc:
            raise PreparationError(f"Model preparation failed: {truncate(str(exc), 500)}") from exc
        finally:
            logging.disable(previous_disable)

    if not dst.is_file():
        raise PreparationError(f"Model preparation did not produce an output file: {dst}")
    try:
        final_model = onnx.load(str(dst))
        onnx.checker.check_model(final_model)
    except Exception as exc:
        raise PreparationError(f"Prepared model failed ONNX validation: {truncate(str(exc), 400)}") from exc

    unresolved = _unresolved_dynamic_dims(final_model)
    if unresolved:
        notes.append(
            "Some dimensions are still dynamic after inference: "
            + ", ".join(unresolved[:8])
            + (" ..." if len(unresolved) > 8 else "")
            + ". NPU EPs may require static shapes for every input dimension."
        )
    return PrepareReport(
        input_model=str(src),
        output_model=str(dst),
        format=quantize,
        quantized=quantize in ("qdq", "dynamic"),
        shapes_fixed=fix_shapes,
        activation=activation if quantize == "qdq" else None,
        weight=weight if quantize in ("qdq", "dynamic") else None,
        per_channel=per_channel,
        calibration=calibration_source,
        calibration_samples=int(calibration_samples),
        original_size_bytes=int(original_size),
        result_size_bytes=int(dst.stat().st_size),
        inputs=_input_meta(final_model),
        outputs=_output_meta(final_model),
        shapes=resolved_for_fix or {},
        unresolved_dynamic_dims=unresolved,
        notes=notes,
    )
