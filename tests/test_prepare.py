"""Model preparation tests: static shapes, QDQ and dynamic quantization."""

from __future__ import annotations

import json

import numpy as np
import pytest

from anynpu.cli import main
from anynpu.errors import PreparationError
from anynpu.prepare import prepare_model


def _require_prepare():
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxruntime.quantization")
    return onnx


def _run_cli(capsys, argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _dynamic_non_batch_model(onnx, tmp_path):
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "D"])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", "D"])
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"], name="relu")], "dyn2", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="anynpu-test")
    model.ir_version = 9
    onnx.checker.check_model(model)
    path = tmp_path / "dynamic_non_batch.onnx"
    onnx.save(model, str(path))
    return str(path)


# -- QDQ quantization --------------------------------------------------------


def test_prepare_qdq_random_calibration(tiny_model, tmp_path):
    onnx = _require_prepare()
    import onnxruntime as ort

    out = tmp_path / "nested" / "tiny_qdq.onnx"
    report = prepare_model(tiny_model, out, quantize="qdq", samples=8, activation="uint8", weight="uint8")
    assert out.is_file()
    assert report.quantized is True and report.format == "qdq"
    assert report.shapes_fixed is False
    assert report.calibration == "random" and report.calibration_samples == 8
    assert report.result_size_bytes == out.stat().st_size
    assert report.inputs[0]["name"] == "input"
    assert report.inputs[0]["shape"] == [1, 8]
    assert report.inputs[0]["type"] == "float32"
    assert report.outputs[0]["name"] == "logits" and report.outputs[0]["shape"] == [1, 4]
    assert any("Random calibration" in note for note in report.notes)
    assert any("anynpu bench" in note for note in report.notes)
    encoded = json.dumps(report.to_dict())
    assert "tiny_qdq.onnx" in encoded

    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    ops = {node.op_type for node in model.graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} & ops

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"input": np.ones((1, 8), dtype=np.float32)})
    assert outputs[0].shape == (1, 4)
    assert np.all(np.isfinite(outputs[0]))


def test_prepare_qdq_uint16_int8_per_channel_with_static_batch(dynamic_model, tmp_path):
    onnx = _require_prepare()
    import onnxruntime as ort

    out = tmp_path / "dyn_qdq.onnx"
    report = prepare_model(
        dynamic_model,
        out,
        quantize="qdq",
        activation="uint16",
        weight="int8",
        per_channel=True,
        batch_size=2,
        samples=6,
    )
    assert report.quantized and report.shapes_fixed
    assert report.shapes == {"x": [2, 8]}
    assert report.inputs[0]["shape"] == [2, 8]
    assert report.outputs[0]["shape"] == [2, 4]
    assert report.calibration == "random" and report.calibration_samples == 6
    assert report.unresolved_dynamic_dims == []
    assert any("uint16" in note for note in report.notes)
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    result = session.run(None, {"x": np.ones((2, 8), dtype=np.float32)})[0]
    assert result.shape == (2, 4)


def test_prepare_file_calibration_keeps_dynamic_shapes(dynamic_model, tmp_path):
    _require_prepare()
    import onnxruntime as ort

    calibration = tmp_path / "calib.npz"
    rng = np.random.default_rng(0)
    np.savez(calibration, x=rng.normal(size=(40, 8)).astype(np.float32))
    out = tmp_path / "dyn_calib.onnx"
    report = prepare_model(dynamic_model, out, quantize="qdq", calibration=calibration)
    assert report.calibration == "file" and report.calibration_samples == 40
    assert report.shapes_fixed is False and report.shapes == {}
    assert report.inputs[0]["shape"] == ["N", 8]
    assert report.outputs[0]["shape"] == ["N", 4]
    assert any("dynamic after inference" in note for note in report.notes)
    assert any("Calibration data loaded" in note for note in report.notes)

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for batch in (1, 3, 5):
        result = session.run(None, {"x": np.ones((batch, 8), dtype=np.float32)})[0]
        assert result.shape == (batch, 4)


def test_prepare_file_calibration_with_static_batch_pads_last_batch(dynamic_model, tmp_path):
    _require_prepare()
    import onnxruntime as ort

    calibration = tmp_path / "calib.npz"
    np.savez(calibration, x=np.ones((5, 8), dtype=np.float32))
    out = tmp_path / "dyn_static_calib.onnx"
    report = prepare_model(dynamic_model, out, quantize="qdq", calibration=calibration, batch_size=2)
    assert report.shapes_fixed and report.shapes == {"x": [2, 8]}
    assert report.calibration == "file" and report.calibration_samples == 5
    assert report.inputs[0]["shape"] == [2, 8] and report.outputs[0]["shape"] == [2, 4]
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.run(None, {"x": np.ones((2, 8), dtype=np.float32)})[0].shape == (2, 4)


# -- dynamic quantization and shape-only preparation -------------------------


def test_prepare_dynamic_quantization(tiny_model, tmp_path):
    _require_prepare()
    import onnxruntime as ort

    out = tmp_path / "tiny_dynamic.onnx"
    report = prepare_model(tiny_model, out, quantize="dynamic", weight="int8")
    assert report.quantized is True and report.format == "dynamic"
    assert report.activation is None and report.weight == "int8"
    assert report.calibration == "none" and report.calibration_samples == 0
    assert any("not QDQ" in note for note in report.notes)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.run(None, {"input": np.ones((1, 8), dtype=np.float32)})[0].shape == (1, 4)


def test_prepare_static_shapes_only(dynamic_model, tmp_path):
    _require_prepare()
    import onnxruntime as ort

    out = tmp_path / "dyn_static.onnx"
    report = prepare_model(dynamic_model, out, quantize="none", batch_size=4)
    assert report.quantized is False and report.format == "none"
    assert report.shapes_fixed is True and report.shapes == {"x": [4, 8]}
    assert report.inputs[0]["shape"] == [4, 8]
    assert report.outputs[0]["shape"] == [4, 4]
    assert report.calibration == "none"
    assert report.unresolved_dynamic_dims == []
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.run(None, {"x": np.ones((4, 8), dtype=np.float32)})[0].shape == (4, 4)
    with pytest.raises(Exception):
        session.run(None, {"x": np.ones((2, 8), dtype=np.float32)})


def test_prepare_shape_override_takes_precedence_over_batch_size(dynamic_model, tmp_path):
    _require_prepare()
    import onnxruntime as ort

    out = tmp_path / "dyn_shape.onnx"
    report = prepare_model(
        dynamic_model, out, quantize="none", batch_size=5, shapes={"x": [3, 8]}
    )
    assert report.shapes == {"x": [3, 8]}
    assert report.inputs[0]["shape"] == [3, 8] and report.outputs[0]["shape"] == [3, 4]
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.run(None, {"x": np.ones((3, 8), dtype=np.float32)})[0].shape == (3, 4)


# -- validation errors -------------------------------------------------------


def test_prepare_errors(tiny_model, dynamic_model, tmp_path):
    onnx = _require_prepare()

    with pytest.raises(PreparationError) as info:
        prepare_model(tmp_path / "missing.onnx", tmp_path / "out.onnx")
    assert "not found" in str(info.value)

    with pytest.raises(PreparationError) as info:
        prepare_model(tiny_model, tiny_model)
    assert "different from the input" in str(info.value)

    with pytest.raises(PreparationError) as info:
        prepare_model(tiny_model, tmp_path / "out.onnx", quantize="none")
    assert "Nothing to do" in str(info.value)

    with pytest.raises(PreparationError):
        prepare_model(tiny_model, tmp_path / "out.onnx", quantize="bogus")
    with pytest.raises(PreparationError):
        prepare_model(tiny_model, tmp_path / "out.onnx", activation="int4")
    with pytest.raises(PreparationError):
        prepare_model(tiny_model, tmp_path / "out.onnx", weight="int4")
    with pytest.raises(PreparationError):
        prepare_model(tiny_model, tmp_path / "out.onnx", samples=0)
    with pytest.raises(PreparationError):
        prepare_model(dynamic_model, tmp_path / "out.onnx", quantize="none", batch_size=0)
    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", quantize="none", shapes={"nope": [1, 8]})
    assert "unknown input" in str(info.value)
    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", quantize="none", shapes={"x": [1, 8, 3]})
    assert "rank" in str(info.value)

    # Dynamic non-batch dimension cannot be guessed.
    non_batch = _dynamic_non_batch_model(onnx, tmp_path)
    with pytest.raises(PreparationError) as info:
        prepare_model(non_batch, tmp_path / "nb.onnx", quantize="qdq", samples=2)
    assert "--shape x=" in str(info.value)
    report = prepare_model(
        non_batch, tmp_path / "nb_fixed.onnx", quantize="none", shapes={"x": [2, 4]}
    )
    assert report.shapes == {"x": [2, 4]}
    assert report.inputs[0]["shape"] == [2, 4] and report.outputs[0]["shape"] == [2, 4]


def test_prepare_calibration_file_errors(dynamic_model, tmp_path):
    _require_prepare()

    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", calibration=tmp_path / "missing.npz")
    assert "Calibration file not found" in str(info.value)

    bad_keys = tmp_path / "bad_keys.npz"
    np.savez(bad_keys, other=np.ones((4, 8), dtype=np.float32))
    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", calibration=bad_keys)
    assert "missing arrays" in str(info.value)

    bad_rank = tmp_path / "bad_rank.npz"
    np.savez(bad_rank, x=np.ones((4, 8, 1), dtype=np.float32))
    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", calibration=bad_rank)
    assert "expected (N, 8)" in str(info.value)

    bad_tail = tmp_path / "bad_tail.npz"
    np.savez(bad_tail, x=np.ones((4, 7), dtype=np.float32))
    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", calibration=bad_tail)
    assert "expects 8" in str(info.value)

    empty = tmp_path / "empty.npz"
    np.savez(empty, x=np.ones((0, 8), dtype=np.float32))
    with pytest.raises(PreparationError) as info:
        prepare_model(dynamic_model, tmp_path / "out.onnx", calibration=empty)
    assert "at least one sample" in str(info.value)


# -- CLI ---------------------------------------------------------------------


def test_cli_prepare_json_and_suffix(capsys, tiny_model, tmp_path):
    _require_prepare()
    target = tmp_path / "prepared"  # no suffix: CLI adds .onnx
    code, out, err = _run_cli(
        capsys, ["prepare", tiny_model, "-o", str(target), "--samples", "4", "--json"]
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["quantized"] is True and payload["format"] == "qdq"
    assert payload["output_model"].endswith("prepared.onnx")
    assert (tmp_path / "prepared.onnx").is_file()
    assert payload["calibration"] == "random" and payload["calibration_samples"] == 4


def test_cli_prepare_text_static_shapes(capsys, dynamic_model, tmp_path):
    _require_prepare()
    target = tmp_path / "static.onnx"
    code, out, err = _run_cli(
        capsys,
        ["prepare", dynamic_model, "-o", str(target), "--format", "none", "--batch-size", "2"],
    )
    assert code == 0, err
    assert "Model preparation complete" in out
    assert "Format: none | quantized: no | shapes fixed: yes" in out
    assert "Static input shapes: x=[2, 8]" in out
    assert "float32" in out
    assert "Next: anynpu inspect" in out
    assert target.is_file()


def test_cli_prepare_errors(capsys, dynamic_model, tmp_path):
    _require_prepare()
    code, out, err = _run_cli(
        capsys,
        ["prepare", dynamic_model, "-o", str(tmp_path / "out.onnx"), "--shape", "x=1,2,3"],
    )
    assert code == 1
    assert "rank" in err
    assert "out.onnx" not in [p.name for p in tmp_path.iterdir() if p.name == "out.onnx"]

    code, out, err = _run_cli(
        capsys,
        ["prepare", dynamic_model, "-o", str(tmp_path / "out.onnx"), "--shape", "bad-shape"],
    )
    assert code == 1
    assert "--shape" in err

    code, out, err = _run_cli(
        capsys,
        ["prepare", dynamic_model, "-o", str(tmp_path / "out.onnx"), "--format", "none", "--json"],
    )
    assert code == 1
    assert "Nothing to do" in json.loads(out)["error"]
