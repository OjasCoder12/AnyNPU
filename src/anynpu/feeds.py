"""Model input/output helpers: metadata, random feeds, parsing, parity checks."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .errors import ModelError
from .models import ParityResult

try:  # optional, only needed for bfloat16 inputs
    import ml_dtypes as _ml_dtypes  # type: ignore
except Exception:  # pragma: no cover
    _ml_dtypes = None


_TYPE_MAP: Dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int8)": np.int8,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(uint8)": np.uint8,
    "tensor(uint16)": np.uint16,
    "tensor(uint32)": np.uint32,
    "tensor(uint64)": np.uint64,
    "tensor(bool)": np.bool_,
    "tensor(string)": object,
    "tensor(str)": object,
}
if _ml_dtypes is not None:  # pragma: no cover - depends on optional package
    _TYPE_MAP["tensor(bfloat16)"] = _ml_dtypes.bfloat16

_INT_RANGES: Dict[Any, Tuple[int, int]] = {
    np.int8: (-8, 8),
    np.int16: (-32, 32),
    np.int32: (-100, 100),
    np.int64: (-100, 100),
    np.uint8: (0, 16),
    np.uint16: (0, 64),
    np.uint32: (0, 64),
    np.uint64: (0, 64),
}


def dtype_for_onnx(type_str: str) -> Any:
    key = (type_str or "").strip().lower()
    if key in _TYPE_MAP:
        return _TYPE_MAP[key]
    if key.startswith("tensor(") and key.endswith(")"):
        raise ModelError(f"Unsupported tensor element type {type_str!r} for automatic input generation.")
    raise ModelError(f"Unsupported ONNX input type {type_str!r}.")


def describe_tensor(meta: Any) -> Dict[str, Any]:
    return {"name": meta.name, "shape": list(meta.shape), "type": meta.type}


def describe_inputs(session_or_bundle: Any) -> List[Dict[str, Any]]:
    session = getattr(session_or_bundle, "session", session_or_bundle)
    return [describe_tensor(i) for i in session.get_inputs()]


def describe_outputs(session_or_bundle: Any) -> List[Dict[str, Any]]:
    session = getattr(session_or_bundle, "session", session_or_bundle)
    return [describe_tensor(o) for o in session.get_outputs()]


def _resolve_dim(dim: Any, position: int, batch_size: Optional[int]) -> int:
    if isinstance(dim, bool):
        return int(dim)
    if isinstance(dim, int):
        return dim if dim > 0 else 1
    # Symbolic or None dimension.
    if position == 0 and batch_size:
        return int(batch_size)
    return 1


def resolved_shape(shape: Sequence[Any], batch_size: Optional[int] = None) -> Tuple[int, ...]:
    return tuple(_resolve_dim(dim, index, batch_size) for index, dim in enumerate(shape))


def _random_array(
    rng: np.random.Generator, dtype: Any, shape: Tuple[int, ...]
) -> np.ndarray:
    if dtype is object:
        count = int(np.prod(shape)) if shape else 1
        values = np.array([f"sample_{i % 10}" for i in range(count)], dtype=object)
        return values.reshape(shape)
    if dtype is np.bool_:
        return rng.integers(0, 2, size=shape).astype(np.bool_)
    if dtype in _INT_RANGES:
        low, high = _INT_RANGES[dtype]
        return rng.integers(low, high, size=shape).astype(dtype)
    if _ml_dtypes is not None and dtype is getattr(_ml_dtypes, "bfloat16", None):
        return (rng.standard_normal(shape).astype(np.float32) * 0.5).astype(dtype)
    if np.issubdtype(np.dtype(dtype), np.floating):
        # Values around N(0, 1) exercise most models without producing huge
        # intermediates; cast to float16 is safe at this magnitude.
        return (rng.standard_normal(shape) * 0.5).astype(dtype)
    return rng.standard_normal(shape).astype(dtype)


def make_random_feeds(
    session_or_bundle: Any, seed: int = 0, batch_size: Optional[int] = None
) -> Dict[str, np.ndarray]:
    """Generate valid random inputs for every model input."""
    session = getattr(session_or_bundle, "session", session_or_bundle)
    rng = np.random.default_rng(seed)
    feeds: Dict[str, np.ndarray] = {}
    for meta in session.get_inputs():
        dtype = dtype_for_onnx(meta.type)
        shape = resolved_shape(meta.shape, batch_size=batch_size)
        feeds[meta.name] = _random_array(rng, dtype, shape)
    return feeds


def _parse_text_value(text: str, source: str = "") -> Any:
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    try:
        return ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        pass
    # Comma-separated values such as "1,2,3" or rows separated by semicolons.
    if ";" in stripped or "," in stripped:
        try:
            return json.loads("[" + stripped.replace(";", "],[").replace("\n", "],[") + "]")
        except ValueError:
            pass
    raise ModelError(f"Could not parse input value from {source or 'command line'}: {text[:80]!r}")


def load_value(value: str, expected_dtype: Any, name: str) -> np.ndarray:
    """Load an input value from a file (``@file`` or path) or an inline literal."""
    raw = value.strip()
    path: Optional[Path] = None
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
    elif raw and os.path.isfile(os.path.expanduser(raw)):
        path = Path(raw).expanduser()

    if path is not None:
        if not path.is_file():
            raise ModelError(f"Input file for {name!r} not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            array = np.load(str(path), allow_pickle=False)
            return _cast_array(array, expected_dtype, name, source=str(path))
        if suffix == ".csv":
            try:
                array = np.loadtxt(str(path), delimiter=",")
            except Exception as exc:
                raise ModelError(f"Could not read CSV input {path}: {exc}") from exc
            return _cast_array(array, expected_dtype, name, source=str(path))
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ModelError(f"Could not read input file {path}: {exc}") from exc
        parsed = _parse_text_value(text, source=str(path))
        return _cast_array(np.asarray(parsed), expected_dtype, name, source=str(path))

    parsed = _parse_text_value(raw, source=f"--input {name}")
    return _cast_array(np.asarray(parsed), expected_dtype, name, source="inline value")


def _cast_array(array: np.ndarray, expected_dtype: Any, name: str, source: str = "") -> np.ndarray:
    if expected_dtype is object:
        return np.asarray(array, dtype=object)
    try:
        cast = np.asarray(array, dtype=expected_dtype)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"Input {name!r} from {source or 'value'} cannot be converted to {expected_dtype}: {exc}") from exc
    return cast


def _validate_shape(array: np.ndarray, meta: Any, name: str) -> None:
    if meta is None:
        return
    shape = list(meta.shape)
    if not shape:
        return
    if array.ndim != len(shape):
        raise ModelError(
            f"Input {name!r} expects rank {len(shape)} with shape {shape}, got shape {list(array.shape)}."
        )
    for got, expected in zip(array.shape, shape):
        if isinstance(expected, int) and expected > 0 and got != expected:
            raise ModelError(
                f"Input {name!r} expects shape {shape}, got shape {list(array.shape)}."
            )


def build_feeds(
    session_or_bundle: Any,
    input_args: Sequence[str] = (),
    seed: int = 0,
    batch_size: Optional[int] = None,
    fill_random: bool = True,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Build session feeds from ``name=value`` arguments and random defaults.

    Returns ``(feeds, random_input_names)`` so callers can tell the user which
    inputs were generated synthetically.
    """
    session = getattr(session_or_bundle, "session", session_or_bundle)
    metas = {meta.name: meta for meta in session.get_inputs()}
    given: Dict[str, str] = {}
    args = list(input_args or [])
    for item in args:
        if "=" in item:
            name, value = item.split("=", 1)
            given[name.strip()] = value
        elif len(args) == 1 and len(metas) == 1:
            only_name = next(iter(metas))
            given[only_name] = item
        else:
            raise ModelError(
                f"Input argument {item!r} must use the form name=value. Model inputs: {', '.join(metas)}."
            )
    unknown = [name for name in given if name not in metas]
    if unknown:
        raise ModelError(
            f"Unknown input(s): {', '.join(unknown)}. Model inputs: {', '.join(metas)}."
        )
    feeds: Dict[str, np.ndarray] = {}
    for name, value in given.items():
        meta = metas[name]
        dtype = dtype_for_onnx(meta.type)
        array = load_value(value, dtype, name)
        _validate_shape(array, meta, name)
        feeds[name] = array
    random_names: List[str] = []
    missing = [name for name in metas if name not in feeds]
    if missing and not fill_random:
        raise ModelError(f"Missing input(s): {', '.join(missing)}.")
    if missing:
        random_feeds = make_random_feeds(session, seed=seed, batch_size=batch_size)
        for name in missing:
            feeds[name] = random_feeds[name]
            random_names.append(name)
    return feeds, random_names


def build_feeds_from_values(
    session_or_bundle: Any,
    values: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    batch_size: Optional[int] = None,
    fill_random: bool = True,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Build feeds from already-parsed Python values (for JSON/server APIs).

    Values are converted to the model's expected dtypes and validated against
    fixed dimensions. Missing inputs are filled with synthetic random tensors
    when ``fill_random`` is true.
    """
    session = getattr(session_or_bundle, "session", session_or_bundle)
    metas = {meta.name: meta for meta in session.get_inputs()}
    provided = dict(values or {})
    unknown = [name for name in provided if name not in metas]
    if unknown:
        raise ModelError(
            f"Unknown input(s): {', '.join(unknown)}. Model inputs: {', '.join(metas)}."
        )
    feeds: Dict[str, np.ndarray] = {}
    for name, value in provided.items():
        meta = metas[name]
        dtype = dtype_for_onnx(meta.type)
        try:
            if dtype is object:
                array = np.asarray(value, dtype=object)
            else:
                array = np.asarray(value, dtype=dtype)
        except (TypeError, ValueError) as exc:
            raise ModelError(f"Input {name!r} cannot be converted to {dtype}: {exc}") from exc
        _validate_shape(array, meta, name)
        feeds[name] = array
    random_names: List[str] = []
    missing = [name for name in metas if name not in feeds]
    if missing:
        if not fill_random:
            raise ModelError(f"Missing input(s): {', '.join(missing)}.")
        random_feeds = make_random_feeds(session, seed=seed, batch_size=batch_size)
        for name in missing:
            feeds[name] = random_feeds[name]
            random_names.append(name)
    return feeds, random_names


def _as_numeric(array: np.ndarray) -> np.ndarray:
    if array.dtype == object:
        return array.astype(str)
    if array.dtype == np.bool_:
        return array.astype(np.int8)
    if _ml_dtypes is not None and array.dtype == getattr(_ml_dtypes, "bfloat16", None):
        return array.astype(np.float32)
    if np.issubdtype(array.dtype, np.number):
        return array
    return array.astype(str)


def compare_outputs(
    candidate_outputs: Sequence[np.ndarray],
    reference_outputs: Sequence[np.ndarray],
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> ParityResult:
    """Compare outputs numerically with a clear max-difference report."""
    if len(candidate_outputs) != len(reference_outputs):
        return ParityResult(
            ok=False,
            atol=atol,
            rtol=rtol,
            detail=f"output count differs: {len(candidate_outputs)} vs {len(reference_outputs)}",
        )
    max_abs = 0.0
    max_rel = 0.0
    all_ok = True
    details: List[str] = []
    for index, (got, ref) in enumerate(zip(candidate_outputs, reference_outputs)):
        got_arr = np.asarray(got)
        ref_arr = np.asarray(ref)
        if got_arr.shape != ref_arr.shape:
            all_ok = False
            details.append(f"output[{index}] shape {list(got_arr.shape)} != {list(ref_arr.shape)}")
            continue
        got_num = _as_numeric(got_arr)
        ref_num = _as_numeric(ref_arr)
        if got_num.dtype.kind in ("U", "S", "O") or ref_num.dtype.kind in ("U", "S", "O"):
            same = bool(np.array_equal(got_num, ref_num))
            if not same:
                all_ok = False
                details.append(f"output[{index}] non-numeric values differ")
            continue
        if got_num.dtype != ref_num.dtype:
            compare_dtype = np.result_type(got_num.dtype, ref_num.dtype, np.float32)
            got_cmp = got_num.astype(compare_dtype)
            ref_cmp = ref_num.astype(compare_dtype)
        else:
            got_cmp, ref_cmp = got_num, ref_num
        if got_cmp.size == 0:
            continue
        ok = bool(np.allclose(got_cmp, ref_cmp, rtol=rtol, atol=atol, equal_nan=True))
        if not ok:
            all_ok = False
        diff = np.abs(got_cmp.astype(np.float64) - ref_cmp.astype(np.float64))
        diff = np.where(np.isnan(diff), 0.0, diff)
        abs_diff = float(np.max(diff)) if diff.size else 0.0
        denom = np.maximum(np.abs(ref_cmp.astype(np.float64)), 1e-12)
        denom = np.where(np.isnan(denom), 1.0, denom)
        rel_diff = float(np.max(diff / denom)) if diff.size else 0.0
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel_diff)
        if not ok and not any(d.startswith(f"output[{index}]") for d in details):
            details.append(f"output[{index}] differs beyond tolerance")
    return ParityResult(
        ok=all_ok,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        atol=atol,
        rtol=rtol,
        detail="; ".join(details),
    )


def summarize_outputs(
    outputs: Sequence[np.ndarray], session_or_bundle: Any
) -> List[Dict[str, Any]]:
    session = getattr(session_or_bundle, "session", session_or_bundle)
    metas = session.get_outputs()
    summaries: List[Dict[str, Any]] = []
    for index, array in enumerate(outputs):
        arr = np.asarray(array)
        name = metas[index].name if index < len(metas) else f"output_{index}"
        summary: Dict[str, Any] = {
            "name": name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
        try:
            numeric = _as_numeric(arr)
            if numeric.dtype.kind in ("i", "u", "f") and numeric.size:
                finite = numeric.astype(np.float64)
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    summary["min"] = float(np.min(finite))
                    summary["max"] = float(np.max(finite))
                    summary["mean"] = float(np.mean(finite))
                flat = numeric.reshape(-1)
                summary["preview"] = [float(v) if numeric.dtype.kind == "f" else int(v) for v in flat[:8]]
            else:
                flat = arr.reshape(-1)
                summary["preview"] = [str(v) for v in flat[:8]]
        except Exception:
            pass
        summaries.append(summary)
    return summaries
