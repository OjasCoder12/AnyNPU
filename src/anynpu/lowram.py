"""Low-RAM staged execution: keep model weights on disk, load one part at a time.

A normal ONNX Runtime session loads every weight tensor into RAM before it can
run. ``anynpu.train``/inference on a large model therefore needs RAM roughly
proportional to the whole model. This module splits an ONNX graph into a chain
of stages (cut at tensor boundaries, respecting a per-stage byte budget) and
stores each stage as its own small ONNX file on disk.

At inference time a :class:`LowRAMSession` loads a stage only when its turn
comes, executes it, and can evict it immediately afterwards. The default cache
policy keeps **one stage** resident, so RAM for weights is bounded by the
largest stage rather than the whole model. Intermediate activations are
released as soon as their last consumer stage finishes, and the bounded LRU
cache can be raised with ``memory_budget_mb`` / ``max_loaded_stages`` to trade
RAM for fewer session reloads.

Plan directory layout::

    model.lowram/
      lowram.json          # format: anynpu-lowram-plan-v1
      stages/
        stage_000.onnx     # graph slice + only the weights it needs
        stage_001.onnx
        ...

Preparing a plan needs the optional ``onnx`` package
(``pip install "anynpu[lowram]"``). Running a plan needs only ONNX Runtime and
any execution provider already supported by AnyNPU.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .bundle import resolve_onnx_model_path
from .errors import LowRAMError, ModelError, SessionCreationError
from .utils import anynpu_home, atomic_write_json, sha256_file, truncate

PLAN_FORMAT = "anynpu-lowram-plan-v1"
PLAN_FILENAME = "lowram.json"
STATS_FORMAT = "anynpu-lowram-stats-v1"


# ---------------------------------------------------------------------------
# Plan model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorMeta:
    """Minimal ONNX Runtime-compatible input/output metadata."""

    name: str
    shape: List[Any]
    type: str

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "type": self.type}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorMeta":
        name = data.get("name")
        type_name = data.get("type")
        if not isinstance(name, str) or not name or not isinstance(type_name, str) or not type_name:
            raise LowRAMError("Low-RAM plan contains invalid tensor metadata.")
        shape = data.get("shape")
        if not isinstance(shape, list):
            shape = []
        return cls(name=name, shape=list(shape), type=type_name)


@dataclass(frozen=True)
class StageSpec:
    """One staged slice of the model graph."""

    index: int
    file: str
    inputs: List[str]
    outputs: List[str]
    node_count: int
    weight_bytes: int
    size_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "file": self.file,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "node_count": self.node_count,
            "weight_bytes": self.weight_bytes,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageSpec":
        try:
            index = int(data["index"])
            file = str(data["file"])
            inputs = [str(x) for x in data.get("inputs") or []]
            outputs = [str(x) for x in data.get("outputs") or []]
            node_count = int(data.get("node_count") or 0)
            weight_bytes = int(data.get("weight_bytes") or 0)
            size_bytes = int(data.get("size_bytes") or 0)
        except (KeyError, TypeError, ValueError) as exc:
            raise LowRAMError(f"Invalid stage entry in low-RAM plan: {exc}") from exc
        if not file:
            raise LowRAMError("Low-RAM plan stage has an empty file path.")
        return cls(
            index=index,
            file=file,
            inputs=inputs,
            outputs=outputs,
            node_count=node_count,
            weight_bytes=weight_bytes,
            size_bytes=size_bytes,
        )


@dataclass
class LowRAMPlan:
    """Loaded low-RAM plan (manifest + stage metadata)."""

    directory: Path
    format: str
    name: str
    source_model: str
    source_hash: str
    stage_bytes: int
    total_weight_bytes: int
    total_size_bytes: int
    inputs: List[TensorMeta]
    outputs: List[TensorMeta]
    stages: List[StageSpec]
    notes: List[str] = field(default_factory=list)
    anynpu_version: str = ""

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    @property
    def input_names(self) -> List[str]:
        return [meta.name for meta in self.inputs]

    @property
    def output_names(self) -> List[str]:
        return [meta.name for meta in self.outputs]

    def to_dict(self, *, include_directory: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "format": self.format,
            "name": self.name,
            "source_model": self.source_model,
            "source_hash": self.source_hash,
            "stage_bytes": self.stage_bytes,
            "stage_count": len(self.stages),
            "total_weight_bytes": self.total_weight_bytes,
            "total_size_bytes": self.total_size_bytes,
            "inputs": [meta.to_dict() for meta in self.inputs],
            "outputs": [meta.to_dict() for meta in self.outputs],
            "stages": [stage.to_dict() for stage in self.stages],
            "notes": list(self.notes),
            "anynpu_version": self.anynpu_version,
        }
        if include_directory:
            data["directory"] = str(self.directory)
        return data


def is_lowram_plan(path: Any) -> bool:
    """Return True if ``path`` looks like a low-RAM plan directory."""
    if not isinstance(path, (str, os.PathLike)):
        return False
    directory = Path(path).expanduser()
    return directory.is_dir() and (directory / PLAN_FILENAME).is_file()


def _plan_file(plan: LowRAMPlan, relative: str) -> Path:
    base = plan.directory.resolve()
    target = (base / relative).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise LowRAMError(
            f"Low-RAM plan at {plan.directory} references a stage outside its directory: {relative!r}"
        ) from exc
    return target


def load_lowram_plan(path: Any) -> LowRAMPlan:
    """Read and validate a low-RAM plan directory (or its ``lowram.json``)."""
    source = Path(path).expanduser()
    if source.is_file() and source.name == PLAN_FILENAME:
        source = source.parent
    if not source.is_dir():
        raise LowRAMError(f"Low-RAM plan directory not found: {source}")
    manifest = source / PLAN_FILENAME
    if not manifest.is_file():
        raise LowRAMError(f"{source} is not a low-RAM plan (missing {PLAN_FILENAME}).")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LowRAMError(f"Could not read low-RAM plan {manifest}: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != PLAN_FORMAT:
        raise LowRAMError(f"{manifest} is not an AnyNPU low-RAM plan (format={PLAN_FORMAT!r}).")
    try:
        inputs = [TensorMeta.from_dict(item) for item in data.get("inputs") or []]
        outputs = [TensorMeta.from_dict(item) for item in data.get("outputs") or []]
        stages = [StageSpec.from_dict(item) for item in data.get("stages") or []]
    except (TypeError, ValueError) as exc:
        raise LowRAMError(f"Invalid low-RAM plan {manifest}: {exc}") from exc
    if not stages:
        raise LowRAMError(f"Low-RAM plan {manifest} has no stages.")
    plan = LowRAMPlan(
        directory=source,
        format=PLAN_FORMAT,
        name=str(data.get("name") or source.name),
        source_model=str(data.get("source_model") or ""),
        source_hash=str(data.get("source_hash") or ""),
        stage_bytes=int(data.get("stage_bytes") or 0),
        total_weight_bytes=int(data.get("total_weight_bytes") or 0),
        total_size_bytes=int(data.get("total_size_bytes") or 0),
        inputs=inputs,
        outputs=outputs,
        stages=stages,
        notes=[str(note) for note in data.get("notes") or []],
        anynpu_version=str(data.get("anynpu_version") or ""),
    )
    for position, stage in enumerate(plan.stages):
        if stage.index != position:
            raise LowRAMError(
                f"Low-RAM plan {manifest} has non-sequential stage index {stage.index} at position {position}."
            )
        stage_path = _plan_file(plan, stage.file)
        if not stage_path.is_file():
            raise LowRAMError(f"Low-RAM plan {manifest} is missing stage file: {stage_path}")
    return plan


# ---------------------------------------------------------------------------
# Preparing a plan (needs optional `onnx`)
# ---------------------------------------------------------------------------


def _import_onnx() -> Any:
    try:
        import onnx  # type: ignore

        return onnx
    except ImportError as exc:
        raise LowRAMError(
            'Low-RAM plan preparation needs the onnx package. Install with: pip install "anynpu[lowram]" '
            "(or pip install onnx)."
        ) from exc


def _tensor_nbytes(tensor: Any) -> int:
    if tensor.raw_data:
        return len(tensor.raw_data)
    if tensor.string_data:
        return sum(len(item) for item in tensor.string_data)
    try:
        import numpy as np

        from onnx import helper

        dtype = helper.tensor_dtype_to_np_dtype(tensor.data_type)
        count = 1
        for dim in tensor.dims:
            count *= int(dim)
        return int(count) * int(np.dtype(dtype).itemsize)
    except Exception:
        return 0


def _attribute_weight_bytes(attr: Any, onnx: Any) -> int:
    kind = attr.type
    if kind == onnx.AttributeProto.TENSOR:
        return _tensor_nbytes(attr.t)
    if kind == onnx.AttributeProto.GRAPH:
        return _graph_weight_bytes(attr.g, onnx)
    if kind == onnx.AttributeProto.GRAPHS:
        return sum(_graph_weight_bytes(graph, onnx) for graph in attr.graphs)
    return 0


def _graph_weight_bytes(graph: Any, onnx: Any) -> int:
    total = sum(_tensor_nbytes(tensor) for tensor in graph.initializer)
    for node in graph.node:
        for attr in node.attribute:
            total += _attribute_weight_bytes(attr, onnx)
    return total


def _outer_node_inputs(node: Any, onnx: Any) -> List[str]:
    """Node inputs including tensors captured from outer scope by subgraphs."""
    deps: List[str] = [name for name in node.input if name]
    for attr in node.attribute:
        graphs: List[Any] = []
        if attr.type == onnx.AttributeProto.GRAPH:
            graphs = [attr.g]
        elif attr.type == onnx.AttributeProto.GRAPHS:
            graphs = list(attr.graphs)
        for graph in graphs:
            local = set()
            for tensor in graph.initializer:
                local.add(tensor.name)
            for value in graph.input:
                local.add(value.name)
            for inner in graph.node:
                for out in inner.output:
                    if out:
                        local.add(out)
            for inner in graph.node:
                for dep in _outer_node_inputs(inner, onnx):
                    if dep not in local:
                        deps.append(dep)
    unique: List[str] = []
    seen = set()
    for name in deps:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def _value_info_typed(value_info: Any) -> bool:
    if value_info is None:
        return False
    try:
        return value_info.type.WhichOneof("value") is not None
    except Exception:
        return False


def _value_info_shape(value_info: Any) -> List[Any]:
    try:
        tensor_type = value_info.type.tensor_type
    except Exception:
        return []
    if not getattr(value_info.type, "HasField", lambda _name: False)("tensor_type"):
        return []
    shape: List[Any] = []
    if not tensor_type.HasField("shape"):
        return shape
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            shape.append(str(dim.dim_param))
        else:
            shape.append(None)
    return shape


_ORT_TYPE_BY_ELEM: Dict[int, str] = {}
_NP_TO_ORT = {
    "float32": "tensor(float)",
    "float64": "tensor(double)",
    "float16": "tensor(float16)",
    "int8": "tensor(int8)",
    "int16": "tensor(int16)",
    "int32": "tensor(int32)",
    "int64": "tensor(int64)",
    "uint8": "tensor(uint8)",
    "uint16": "tensor(uint16)",
    "uint32": "tensor(uint32)",
    "uint64": "tensor(uint64)",
    "bool": "tensor(bool)",
    "object": "tensor(string)",
    "str": "tensor(string)",
}


def _ort_type_for_value_info(onnx: Any, value_info: Any) -> str:
    elem_type = int(value_info.type.tensor_type.elem_type)
    if onnx is not None:
        if not _ORT_TYPE_BY_ELEM:
            types = onnx.TensorProto
            mapping = {
                getattr(types, "FLOAT", 1): "tensor(float)",
                getattr(types, "UINT8", 2): "tensor(uint8)",
                getattr(types, "INT8", 3): "tensor(int8)",
                getattr(types, "UINT16", 4): "tensor(uint16)",
                getattr(types, "INT16", 5): "tensor(int16)",
                getattr(types, "INT32", 6): "tensor(int32)",
                getattr(types, "INT64", 7): "tensor(int64)",
                getattr(types, "STRING", 8): "tensor(string)",
                getattr(types, "BOOL", 9): "tensor(bool)",
                getattr(types, "FLOAT16", 10): "tensor(float16)",
                getattr(types, "DOUBLE", 11): "tensor(double)",
                getattr(types, "UINT32", 12): "tensor(uint32)",
                getattr(types, "UINT64", 13): "tensor(uint64)",
                getattr(types, "BFLOAT16", 16): "tensor(bfloat16)",
            }
            _ORT_TYPE_BY_ELEM.update(mapping)
        if elem_type in _ORT_TYPE_BY_ELEM:
            return _ORT_TYPE_BY_ELEM[elem_type]
        try:
            from onnx import helper

            dtype = helper.tensor_dtype_to_np_dtype(elem_type)
            name = getattr(dtype, "name", str(dtype))
            if name in _NP_TO_ORT:
                return _NP_TO_ORT[name]
        except Exception:
            pass
    raise LowRAMError(f"Unsupported ONNX tensor element type {elem_type} in model input/output metadata.")


def _meta_from_value_info(onnx: Any, value_info: Any) -> TensorMeta:
    return TensorMeta(
        name=str(value_info.name),
        shape=_value_info_shape(value_info),
        type=_ort_type_for_value_info(onnx, value_info),
    )


def _detach_initializer(onnx: Any, tensor: Any) -> Any:
    copy = onnx.TensorProto()
    copy.CopyFrom(tensor)
    if len(getattr(copy, "external_data", ())):
        del copy.external_data[:]
    copy.data_location = onnx.TensorProto.DEFAULT
    return copy


@dataclass
class _StageSlice:
    start: int
    end: int
    weight_bytes: int


def _partition_nodes(
    onnx: Any,
    model: Any,
    graph: Any,
    stage_bytes: int,
    max_nodes_per_stage: Optional[int],
) -> List[_StageSlice]:
    nodes = list(graph.node)
    if not nodes:
        raise LowRAMError("The model graph has no compute nodes to partition.")
    init_map = {tensor.name: tensor for tensor in graph.initializer}
    if len(graph.sparse_initializer):
        raise LowRAMError("Models with sparse initializers are not supported by low-RAM preparation.")
    graph_outputs = {value.name for value in graph.output}
    last_use: Dict[str, int] = {}
    node_inputs: List[List[str]] = []
    node_weights: List[int] = []
    for index, node in enumerate(nodes):
        deps = _outer_node_inputs(node, onnx)
        node_inputs.append(deps)
        for name in deps:
            last_use[name] = max(last_use.get(name, -1), index)
        weight = 0
        for name in deps:
            if name in init_map:
                weight += _tensor_nbytes(init_map[name])
        for attr in node.attribute:
            weight += _attribute_weight_bytes(attr, onnx)
        node_weights.append(weight)

    vi_map: Dict[str, Any] = {}
    for value in list(graph.value_info) + list(graph.input) + list(graph.output):
        if value.name and value.name not in vi_map:
            vi_map[value.name] = value

    def cut_is_safe(start: int, cut: int) -> bool:
        produced: List[str] = []
        for idx in range(start, cut + 1):
            produced.extend(name for name in nodes[idx].output if name)
        for name in produced:
            crossing = last_use.get(name, -1) > cut or name in graph_outputs
            if crossing and not _value_info_typed(vi_map.get(name)):
                return False
        return True

    slices: List[_StageSlice] = []
    start = 0
    accumulated = 0
    count = 0
    n = len(nodes)
    for index in range(n):
        accumulated += node_weights[index]
        count += 1
        ready_by_bytes = accumulated >= stage_bytes
        ready_by_count = max_nodes_per_stage is not None and count >= int(max_nodes_per_stage)
        at_end = index == n - 1
        should_cut = at_end or ((ready_by_bytes or ready_by_count) and cut_is_safe(start, index))
        if should_cut:
            slices.append(_StageSlice(start=start, end=index, weight_bytes=accumulated))
            start = index + 1
            accumulated = 0
            count = 0
    return slices


def _build_stage_model(
    onnx: Any,
    source_model: Any,
    graph: Any,
    nodes: Sequence[Any],
    stage_index: int,
    start_index: int,
    end_index: int,
    init_map: Mapping[str, Any],
    vi_map: Mapping[str, Any],
    last_use: Mapping[str, int],
    graph_outputs: Sequence[str],
) -> Tuple[Any, List[str], List[str], int]:
    produced_in_stage = set()
    for node in nodes:
        for out in node.output:
            if out:
                produced_in_stage.add(out)
    stage_init_names: List[str] = []
    seen_init = set()
    stage_input_names: List[str] = []
    seen_input = set()
    stage_output_names: List[str] = []
    seen_output = set()
    output_set = set(graph_outputs)
    for node in nodes:
        for name in _outer_node_inputs(node, onnx):
            if name in init_map and name not in seen_init:
                seen_init.add(name)
                stage_init_names.append(name)
            elif name not in init_map and name not in produced_in_stage and name not in seen_input:
                seen_input.add(name)
                stage_input_names.append(name)
    for node in nodes:
        for name in node.output:
            if not name or name in seen_output:
                continue
            if last_use.get(name, -1) > end_index or name in output_set:
                seen_output.add(name)
                stage_output_names.append(name)

    missing: List[str] = []
    stage_inputs = []
    for name in stage_input_names:
        value = vi_map.get(name)
        if not _value_info_typed(value):
            missing.append(name)
        else:
            stage_inputs.append(value)
    if missing:
        raise LowRAMError(
            "Low-RAM partition could not find type information for stage "
            f"{stage_index} input(s): {', '.join(missing)}. Try shape inference or a simpler cut budget."
        )
    stage_outputs = []
    for name in stage_output_names:
        value = vi_map.get(name)
        if not _value_info_typed(value):
            raise LowRAMError(
                f"Low-RAM partition could not find type information for stage {stage_index} output {name!r}."
            )
        stage_outputs.append(value)

    initializers = [
        _detach_initializer(onnx, init_map[name]) for name in stage_init_names
    ]
    stage_graph = onnx.helper.make_graph(
        list(nodes),
        f"{graph.name or 'graph'}_stage_{stage_index:03d}",
        stage_inputs,
        stage_outputs,
        initializer=initializers,
    )
    opsets = list(source_model.opset_import)
    if not opsets:
        opsets = [onnx.helper.make_opsetid("", 13)]
    stage_model = onnx.helper.make_model(
        stage_graph,
        opset_imports=opsets,
        producer_name="anynpu-lowram",
    )
    try:
        stage_model.ir_version = int(source_model.ir_version)
    except Exception:
        pass
    if hasattr(source_model, "functions") and len(source_model.functions):
        stage_model.functions.extend(source_model.functions)
    weight_bytes = sum(_tensor_nbytes(init_map[name]) for name in stage_init_names)
    return stage_model, stage_input_names, stage_output_names, weight_bytes


def _resolve_source_model(model: Any) -> Path:
    if isinstance(model, (bytes, bytearray)):
        raise LowRAMError(
            "Low-memory preparation needs a model file path or ONNX bundle so stage files can be stored on disk."
        )
    if not isinstance(model, (str, os.PathLike)):
        raise LowRAMError("Low-memory preparation needs an .onnx file path, ONNX bundle or low-RAM plan directory.")
    path = Path(model).expanduser()
    if not path.exists():
        raise ModelError(f"Model not found: {path}")
    if path.is_dir():
        resolved = resolve_onnx_model_path(path)
        if isinstance(resolved, (str, os.PathLike)):
            path = Path(resolved).expanduser()
        if not path.is_file():
            raise LowRAMError(
                "Low-memory mode needs an .onnx model file, an ONNX AnyNPU bundle, or a low-RAM plan directory."
            )
    if not path.is_file():
        raise ModelError(f"Model file not found: {path}")
    if path.suffix.lower() != ".onnx":
        raise LowRAMError(
            f"Low-memory staging supports ONNX models; got {path.name!r}. "
            "Import/export it to ONNX first with `anynpu import` or `anynpu prepare`."
        )
    return path


def prepare_lowram(
    model_path: Any,
    output_dir: Any = None,
    *,
    stage_mb: float = 64.0,
    stage_bytes: Optional[int] = None,
    max_nodes_per_stage: Optional[int] = None,
    force: bool = False,
) -> LowRAMPlan:
    """Split an ONNX model into disk-backed stages for low-RAM execution.

    ``stage_bytes`` (exact bytes) overrides ``stage_mb``. Each stage file holds
    only the nodes and weights it needs. Existing matching plans are reused;
    ``force=True`` rebuilds them.
    """
    if is_lowram_plan(model_path) and output_dir is None:
        return load_lowram_plan(model_path)
    if stage_bytes is None:
        if float(stage_mb) <= 0:
            raise LowRAMError("stage_mb must be positive.")
        budget = max(1, int(float(stage_mb) * 1024 * 1024))
    else:
        budget = int(stage_bytes)
        if budget < 1:
            raise LowRAMError("stage_bytes must be >= 1.")
    if max_nodes_per_stage is not None and int(max_nodes_per_stage) < 1:
        raise LowRAMError("max_nodes_per_stage must be >= 1.")
    onnx = _import_onnx()
    source = _resolve_source_model(model_path)
    source_hash = sha256_file(source)
    if output_dir is None:
        target = source.with_name(source.stem + ".lowram")
    else:
        target = Path(output_dir).expanduser()
    if target.exists():
        if is_lowram_plan(target) and not force:
            existing = load_lowram_plan(target)
            if existing.source_hash == source_hash:
                return existing
            raise LowRAMError(
                f"Low-RAM plan already exists at {target} for a different model; pass force=True (--force) to replace it."
            )
        if not force:
            raise LowRAMError(f"Output path exists and is not a low-RAM plan: {target}")

    try:
        model = onnx.load(str(source), load_external_data=True)
        try:
            inferred = onnx.shape_inference.infer_shapes(
                model, check_type=False, strict_mode=False, data_prop=False
            )
        except Exception:
            inferred = model
        graph = inferred.graph
        nodes = list(graph.node)
        if not nodes:
            raise LowRAMError("The model graph has no compute nodes to stage.")
        init_map = {tensor.name: tensor for tensor in graph.initializer}
        vi_map: Dict[str, Any] = {}
        for value in list(graph.value_info) + list(graph.input) + list(graph.output):
            if value.name and value.name not in vi_map:
                vi_map[value.name] = value
        graph_outputs = [value.name for value in graph.output]
        model_inputs = []
        for value in graph.input:
            if value.name in init_map:
                continue
            model_inputs.append(_meta_from_value_info(onnx, value))
        model_outputs = [_meta_from_value_info(onnx, value) for value in graph.output]

        slices = _partition_nodes(onnx, inferred, graph, budget, max_nodes_per_stage)
        last_use: Dict[str, int] = {}
        for index, node in enumerate(nodes):
            for name in _outer_node_inputs(node, onnx):
                last_use[name] = max(last_use.get(name, -1), index)

        target.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(tempfile.mkdtemp(prefix=target.name + ".tmp-", dir=str(target.parent)))
        try:
            stages_dir = temp_dir / "stages"
            stages_dir.mkdir(parents=True, exist_ok=True)
            stage_specs: List[StageSpec] = []
            stage_nodes = nodes
            for stage_index, piece in enumerate(slices):
                subset = stage_nodes[piece.start : piece.end + 1]
                stage_model, stage_inputs, stage_outputs, weight_bytes = _build_stage_model(
                    onnx,
                    inferred,
                    graph,
                    subset,
                    stage_index,
                    piece.start,
                    piece.end,
                    init_map,
                    vi_map,
                    last_use,
                    graph_outputs,
                )
                relative = f"stages/stage_{stage_index:03d}.onnx"
                stage_path = temp_dir / relative
                onnx.save_model(stage_model, str(stage_path))
                stage_specs.append(
                    StageSpec(
                        index=stage_index,
                        file=relative,
                        inputs=stage_inputs,
                        outputs=stage_outputs,
                        node_count=len(subset),
                        weight_bytes=weight_bytes,
                        size_bytes=stage_path.stat().st_size,
                    )
                )
            total_weight = sum(stage.weight_bytes for stage in stage_specs)
            total_size = sum(stage.size_bytes for stage in stage_specs)
            notes: List[str] = []
            if len(stage_specs) == 1:
                notes.append(
                    "Model fits in one stage at the requested stage budget; low-RAM mode still reports and can cache it."
                )
            else:
                notes.append(
                    f"Partitioned into {len(stage_specs)} stages; low-RAM execution loads stages on demand "
                    "and frees intermediate activations after their last consumer stage."
                )
            notes.append(
                "Stage files contain only their own slice of the graph and weights; shared weights are duplicated "
                "in each stage that uses them."
            )
            from . import __version__

            payload = {
                "format": PLAN_FORMAT,
                "name": source.stem,
                "source_model": source.name,
                "source_hash": source_hash,
                "stage_bytes": budget,
                "total_weight_bytes": total_weight,
                "total_size_bytes": total_size,
                "inputs": [meta.to_dict() for meta in model_inputs],
                "outputs": [meta.to_dict() for meta in model_outputs],
                "stages": [stage.to_dict() for stage in stage_specs],
                "notes": notes,
                "anynpu_version": __version__,
            }
            atomic_write_json(temp_dir / PLAN_FILENAME, payload)
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            os.replace(str(temp_dir), str(target))
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
    except LowRAMError:
        raise
    except Exception as exc:
        raise LowRAMError(f"Could not prepare low-RAM plan for {source}: {truncate(str(exc), 500)}") from exc
    return load_lowram_plan(target)


# ---------------------------------------------------------------------------
# Staged runtime
# ---------------------------------------------------------------------------


@dataclass
class LowRAMStats:
    runs: int = 0
    stage_loads: int = 0
    stage_unloads: int = 0
    cache_hits: int = 0
    peak_loaded_stages: int = 0
    peak_loaded_bytes: int = 0


class LowRAMSession:
    """ONNX Runtime-compatible session that executes a model stage by stage."""

    is_lowram = True

    def __init__(
        self,
        plan: LowRAMPlan,
        driver: Any,
        *,
        provider: Optional[str] = None,
        mode: str = "latency",
        cache_dir: Optional[Any] = None,
        provider_options: Optional[Dict[str, Any]] = None,
        allow_fallback: bool = True,
        strict_npu: bool = False,
        memory_budget_mb: Optional[float] = None,
        max_loaded_stages: Optional[int] = None,
        preload: bool = True,
    ) -> None:
        if memory_budget_mb is not None and float(memory_budget_mb) <= 0:
            raise LowRAMError("memory_budget_mb must be positive.")
        if max_loaded_stages is not None and int(max_loaded_stages) < 1:
            raise LowRAMError("max_loaded_stages must be >= 1.")
        self.plan = plan
        self._driver = driver
        self._provider = provider
        self._mode = mode
        self._cache_dir = cache_dir
        self._provider_options = provider_options
        self._allow_fallback = allow_fallback
        self._strict_npu = strict_npu
        self._max_stages: Optional[int] = (
            int(max_loaded_stages) if max_loaded_stages is not None else None
        )
        if self._max_stages is None and memory_budget_mb is None:
            self._max_stages = 1
        self._max_bytes: Optional[int] = (
            int(float(memory_budget_mb) * 1024 * 1024) if memory_budget_mb is not None else None
        )
        self._loaded: "OrderedDict[int, Any]" = OrderedDict()
        self._loaded_bytes = 0
        self._stats = LowRAMStats()
        self._outer_bundle: Any = None
        self._outer_synced = False
        self._release_after = self._compute_release()
        self.first_bundle: Any = self._load_stage(0) if preload and plan.stages else None

    def _compute_release(self) -> Dict[int, List[str]]:
        output_names = set(self.plan.output_names)
        last_use_stage: Dict[str, int] = {}
        for stage in self.plan.stages:
            for name in stage.inputs:
                last_use_stage[name] = max(last_use_stage.get(name, -1), stage.index)
        release: Dict[int, List[str]] = {}
        for name, stage_index in last_use_stage.items():
            if name in output_names:
                continue
            release.setdefault(stage_index, []).append(name)
        return release

    def get_inputs(self) -> List[TensorMeta]:
        return list(self.plan.inputs)

    def get_outputs(self) -> List[TensorMeta]:
        return list(self.plan.outputs)

    def attach_bundle(self, bundle: Any) -> None:
        self._outer_bundle = bundle
        first = self.first_bundle
        if first is not None:
            self._sync_outer_bundle(first)

    def _sync_outer_bundle(self, stage_bundle: Any) -> None:
        if self._outer_bundle is None:
            return
        if self._outer_synced:
            return
        self._outer_synced = True
        self._outer_bundle.provider_id = stage_bundle.provider_id
        self._outer_bundle.provider_name = stage_bundle.provider_name
        self._outer_bundle.tier = stage_bundle.tier
        self._outer_bundle.ep_used = list(stage_bundle.ep_used)
        self._outer_bundle.ep_name = stage_bundle.ep_name
        self._outer_bundle.mode = stage_bundle.mode
        self._outer_bundle.options = dict(stage_bundle.options)
        self._outer_bundle.session_config = dict(stage_bundle.session_config)
        self._outer_bundle.attempts = list(stage_bundle.attempts)
        self._outer_bundle.cache_retry = stage_bundle.cache_retry
        if not self._outer_bundle.load_ms:
            self._outer_bundle.load_ms = stage_bundle.load_ms

    def _evict_oldest(self) -> None:
        stage_index, bundle = self._loaded.popitem(last=False)
        size = self.plan.stages[stage_index].size_bytes
        self._loaded_bytes = max(0, self._loaded_bytes - size)
        self._stats.stage_unloads += 1
        del bundle

    def _load_stage(self, stage_index: int) -> Any:
        if stage_index in self._loaded:
            self._loaded.move_to_end(stage_index)
            self._stats.cache_hits += 1
            return self._loaded[stage_index]
        stage = self.plan.stages[stage_index]
        while self._loaded:
            prospective_count = len(self._loaded) + 1
            prospective_bytes = self._loaded_bytes + stage.size_bytes
            count_ok = self._max_stages is None or prospective_count <= self._max_stages
            bytes_ok = self._max_bytes is None or prospective_bytes <= self._max_bytes
            if count_ok and bytes_ok:
                break
            self._evict_oldest()
        stage_path = _plan_file(self.plan, stage.file)
        if not stage_path.is_file():
            raise LowRAMError(f"Low-RAM stage file is missing: {stage_path}")
        bundle = self._driver.create_session(
            str(stage_path),
            provider=self._provider,
            mode=self._mode,
            cache_dir=self._cache_dir,
            provider_options=self._provider_options,
            allow_fallback=self._allow_fallback,
            strict_npu=self._strict_npu,
        )
        self._loaded[stage_index] = bundle
        self._loaded_bytes += stage.size_bytes
        self._stats.stage_loads += 1
        self._stats.peak_loaded_stages = max(self._stats.peak_loaded_stages, len(self._loaded))
        self._stats.peak_loaded_bytes = max(self._stats.peak_loaded_bytes, self._loaded_bytes)
        self._sync_outer_bundle(bundle)
        return bundle

    def run(self, output_names: Optional[Sequence[str]], feeds: Mapping[str, Any]) -> List[Any]:
        current: Dict[str, Any] = dict(feeds or {})
        model_outputs = set(self.plan.output_names)
        results: Dict[str, Any] = {}
        try:
            for stage in self.plan.stages:
                stage_feeds: Dict[str, Any] = {}
                missing: List[str] = []
                for name in stage.inputs:
                    if name in current:
                        stage_feeds[name] = current[name]
                    else:
                        missing.append(name)
                if missing:
                    raise LowRAMError(
                        f"Stage {stage.index} is missing input(s): {', '.join(missing)}. "
                        f"Model inputs: {', '.join(self.plan.input_names)}."
                    )
                bundle = self._load_stage(stage.index)
                try:
                    values = bundle.session.run(list(stage.outputs), stage_feeds)
                except Exception as exc:
                    raise LowRAMError(
                        f"Low-RAM stage {stage.index} ({', '.join(stage.outputs)}) failed: "
                        f"{truncate(str(exc), 500)}"
                    ) from exc
                for name, value in zip(stage.outputs, values):
                    current[name] = value
                    if name in model_outputs:
                        results[name] = value
                for name in self._release_after.get(stage.index, []):
                    current.pop(name, None)
            for name in self.plan.output_names:
                if name not in results:
                    if name in current:
                        results[name] = current[name]
                    else:
                        raise LowRAMError(
                            f"Low-RAM execution finished without producing model output {name!r}."
                        )
            self._stats.runs += 1
        except LowRAMError:
            raise
        except Exception as exc:
            raise LowRAMError(f"Low-RAM inference failed: {truncate(str(exc), 500)}") from exc
        if output_names is None:
            return [results[name] for name in self.plan.output_names]
        selected: List[Any] = []
        for name in output_names:
            if name not in results:
                raise LowRAMError(
                    f"Unknown low-RAM output {name!r}. Model outputs: {', '.join(self.plan.output_names)}."
                )
            selected.append(results[name])
        return selected

    @property
    def loaded_stage_indices(self) -> List[int]:
        return sorted(self._loaded)

    @property
    def loaded_bytes(self) -> int:
        return self._loaded_bytes

    def stats(self) -> Dict[str, Any]:
        return {
            "format": STATS_FORMAT,
            "mode": "low-memory-staged",
            "model": self.plan.name,
            "plan": str(self.plan.directory),
            "stage_count": self.plan.stage_count,
            "stage_bytes_budget": self.plan.stage_bytes,
            "total_weight_bytes": self.plan.total_weight_bytes,
            "total_size_bytes": self.plan.total_size_bytes,
            "max_loaded_stages": self._max_stages,
            "memory_budget_mb": None if self._max_bytes is None else round(self._max_bytes / (1024 * 1024), 4),
            "loaded_stage_indices": self.loaded_stage_indices,
            "loaded_bytes": self._loaded_bytes,
            "peak_loaded_stages": self._stats.peak_loaded_stages,
            "peak_loaded_bytes": self._stats.peak_loaded_bytes,
            "stage_loads": self._stats.stage_loads,
            "stage_unloads": self._stats.stage_unloads,
            "cache_hits": self._stats.cache_hits,
            "runs": self._stats.runs,
            "activations_released": True,
            "notes": list(self.plan.notes),
        }

    def close(self) -> None:
        while self._loaded:
            self._evict_oldest()

    def __enter__(self) -> "LowRAMSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Driver / AutoModel integration helpers
# ---------------------------------------------------------------------------


def resolve_lowram_plan(
    model: Any,
    *,
    plan_dir: Any = None,
    stage_mb: float = 64.0,
    max_nodes_per_stage: Optional[int] = None,
    cache_root: Any = None,
    force: bool = False,
) -> LowRAMPlan:
    """Load an existing plan or prepare/cache one for an ONNX model."""
    if is_lowram_plan(model):
        return load_lowram_plan(model)
    if plan_dir is not None:
        target = Path(plan_dir).expanduser()
        if is_lowram_plan(target):
            return load_lowram_plan(target)
        return prepare_lowram(
            model,
            target,
            stage_mb=stage_mb,
            max_nodes_per_stage=max_nodes_per_stage,
            force=force,
        )
    source = _resolve_source_model(model)
    source_hash = sha256_file(source)
    root = Path(cache_root).expanduser() if cache_root is not None else (anynpu_home() / "lowram")
    target = root / f"{source.stem}-{source_hash[:16]}"
    if is_lowram_plan(target):
        try:
            existing = load_lowram_plan(target)
            if existing.source_hash == source_hash:
                return existing
        except LowRAMError:
            pass
    return prepare_lowram(
        source,
        target,
        stage_mb=stage_mb,
        max_nodes_per_stage=max_nodes_per_stage,
        force=True,
    )


def create_lowram_bundle(
    driver: Any,
    model: Any,
    *,
    provider: Optional[str] = None,
    mode: str = "latency",
    cache_dir: Optional[Any] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    allow_fallback: bool = True,
    strict_npu: bool = False,
    stage_mb: float = 64.0,
    memory_budget_mb: Optional[float] = None,
    max_loaded_stages: Optional[int] = None,
    max_nodes_per_stage: Optional[int] = None,
    plan_dir: Any = None,
    cache_root: Any = None,
    force_prepare: bool = False,
    preload: bool = True,
) -> Any:
    """Create a SessionBundle backed by a low-RAM staged session."""
    from .runtime import SessionBundle

    plan = resolve_lowram_plan(
        model,
        plan_dir=plan_dir,
        stage_mb=stage_mb,
        max_nodes_per_stage=max_nodes_per_stage,
        cache_root=cache_root,
        force=force_prepare,
    )
    session = LowRAMSession(
        plan,
        driver,
        provider=provider,
        mode=mode,
        cache_dir=cache_dir,
        provider_options=provider_options,
        allow_fallback=allow_fallback,
        strict_npu=strict_npu,
        memory_budget_mb=memory_budget_mb,
        max_loaded_stages=max_loaded_stages,
        preload=preload,
    )
    first = session.first_bundle
    if first is not None:
        bundle = SessionBundle(
            session=session,
            provider_id=first.provider_id,
            provider_name=first.provider_name,
            tier=first.tier,
            ep_used=list(first.ep_used),
            ep_name=first.ep_name,
            mode=first.mode,
            options=dict(first.options),
            session_config=dict(first.session_config),
            load_ms=first.load_ms,
            model=str(plan.directory),
            model_hash=plan.source_hash,
            session_mode=mode,
            attempts=list(first.attempts),
            cache_retry=first.cache_retry,
        )
    else:
        selection = driver.plan(
            provider=provider,
            allow_fallback=allow_fallback,
            strict_npu=strict_npu,
        )
        if not selection.candidates:
            raise SessionCreationError(
                "No execution provider is available for low-RAM execution."
            )
        candidate = selection.candidates[0]
        bundle = SessionBundle(
            session=session,
            provider_id=candidate.spec.id,
            provider_name=candidate.spec.name,
            tier=candidate.spec.tier,
            ep_used=[],
            ep_name=candidate.availability.ep_name,
            mode=candidate.availability.mode,
            model=str(plan.directory),
            model_hash=plan.source_hash,
            session_mode=mode,
        )
    session.attach_bundle(bundle)
    return bundle
