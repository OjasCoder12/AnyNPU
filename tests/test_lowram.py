"""Low-RAM staged ONNX execution: plan preparation, cache policy and parity."""

from __future__ import annotations

import json

import numpy as np
import pytest

from anynpu.driver import NPUDriver
from anynpu.errors import LowRAMError, ModelError
from anynpu.feeds import make_random_feeds
from anynpu.lowram import (
    PLAN_FILENAME,
    PLAN_FORMAT,
    LowRAMSession,
    is_lowram_plan,
    load_lowram_plan,
    prepare_lowram,
)
from anynpu.universal import AutoModel


def _require_runtime():
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CPU EP is not available in this ONNX Runtime build")
    return onnx, ort


def _residual_model(onnx, tmp_path):
    from onnx import TensorProto, helper

    rng = np.random.default_rng(0)

    def initializer(name, shape):
        values = rng.standard_normal(shape).astype(np.float32) * 0.3
        return helper.make_tensor(name, TensorProto.FLOAT, list(shape), values.flatten().tolist())

    inits = [
        initializer("W1", (8, 8)),
        initializer("W2", (8, 8)),
        initializer("W3", (8, 4)),
        initializer("B3", (4,)),
    ]
    nodes = [
        helper.make_node("MatMul", ["x", "W1"], ["h1"], name="mm1"),
        helper.make_node("Relu", ["h1"], ["r1"], name="relu"),
        helper.make_node("MatMul", ["r1", "W2"], ["h2a"], name="mm2"),
        helper.make_node("Add", ["h2a", "h1"], ["h2"], name="residual"),
        helper.make_node("MatMul", ["h2", "W3"], ["h3"], name="mm3"),
        helper.make_node("Add", ["h3", "B3"], ["y"], name="bias"),
    ]
    graph = helper.make_graph(
        nodes,
        "residual",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / "residual.onnx"
    onnx.save(model, str(path))
    return str(path)


def test_prepare_lowram_partitions_and_persists_plan(tmp_path, tiny_model):
    onnx, _ort = _require_runtime()
    plan_dir = tmp_path / "tiny.lowram"
    plan = prepare_lowram(tiny_model, plan_dir, stage_bytes=300)
    assert plan.format == PLAN_FORMAT
    assert plan.directory == plan_dir
    assert plan.stage_count >= 2
    assert plan.stage_bytes == 300
    assert plan.total_weight_bytes > 0
    assert plan.total_size_bytes > 0
    assert plan.input_names == ["input"]
    assert plan.output_names == ["logits"]
    assert plan.inputs[0].type == "tensor(float)"
    assert plan.inputs[0].shape == [1, 8]
    manifest = json.loads((plan_dir / PLAN_FILENAME).read_text(encoding="utf-8"))
    assert manifest["format"] == PLAN_FORMAT
    assert len(manifest["stages"]) == plan.stage_count
    for stage in plan.stages:
        path = plan_dir / stage.file
        assert path.is_file()
        assert stage.size_bytes == path.stat().st_size
        assert stage.size_bytes > 0
    assert is_lowram_plan(plan_dir)
    loaded = load_lowram_plan(plan_dir)
    assert loaded.to_dict()["stages"] == plan.to_dict()["stages"]
    assert loaded.to_dict(include_directory=True)["directory"] == str(plan_dir)

    # Preparing the same source again reuses the existing matching plan.
    again = prepare_lowram(tiny_model, plan_dir, stage_bytes=300)
    assert again.source_hash == plan.source_hash
    assert again.directory == plan.directory
    # Force rebuilds into a new directory (old stages remain consistent).
    rebuilt = prepare_lowram(tiny_model, plan_dir, stage_bytes=600, force=True)
    assert rebuilt.stage_bytes == 600
    assert rebuilt.stage_count <= plan.stage_count


def test_prepare_lowram_rejects_bad_inputs_and_plans(tmp_path, tiny_model):
    _require_runtime()
    with pytest.raises(LowRAMError):
        prepare_lowram(tiny_model, tmp_path / "x", stage_bytes=0)
    with pytest.raises(LowRAMError):
        prepare_lowram(tiny_model, tmp_path / "x", stage_mb=0)
    with pytest.raises(LowRAMError):
        prepare_lowram(tiny_model, tmp_path / "x", max_nodes_per_stage=0)
    with pytest.raises(ModelError):
        prepare_lowram(str(tmp_path / "missing.onnx"), tmp_path / "x")
    not_onnx = tmp_path / "model.pt"
    not_onnx.write_bytes(b"not onnx")
    with pytest.raises(LowRAMError):
        prepare_lowram(str(not_onnx), tmp_path / "x")
    with pytest.raises(LowRAMError):
        prepare_lowram(b"not a path")

    plan = prepare_lowram(tiny_model, tmp_path / "plan", stage_bytes=300)
    plan_file = plan.directory / PLAN_FILENAME
    plan_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(LowRAMError):
        load_lowram_plan(plan.directory)
    plan_file.write_text(json.dumps({"format": "wrong"}), encoding="utf-8")
    with pytest.raises(LowRAMError):
        load_lowram_plan(plan.directory)
    plan_file.write_text(json.dumps({"format": PLAN_FORMAT, "stages": []}), encoding="utf-8")
    with pytest.raises(LowRAMError):
        load_lowram_plan(plan.directory)


def test_prepare_lowram_detects_missing_stage_and_conflicts(tmp_path, tiny_model):
    _require_runtime()
    plan = prepare_lowram(tiny_model, tmp_path / "plan", stage_bytes=300)
    (plan.directory / plan.stages[0].file).unlink()
    with pytest.raises(LowRAMError) as info:
        load_lowram_plan(plan.directory)
    assert "missing stage" in str(info.value).lower()

    # Existing non-plan directory cannot be overwritten without force.
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(LowRAMError):
        prepare_lowram(tiny_model, occupied, stage_bytes=300)
    rebuilt = prepare_lowram(tiny_model, occupied, stage_bytes=300, force=True)
    assert is_lowram_plan(rebuilt.directory)

    # A plan built for a different source requires force.
    plan2 = prepare_lowram(tiny_model, tmp_path / "plan2", stage_bytes=300)
    json_path = plan2.directory / PLAN_FILENAME
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["source_hash"] = "0" * 16
    json_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LowRAMError):
        prepare_lowram(tiny_model, plan2.directory, stage_bytes=300)
    replaced = prepare_lowram(tiny_model, plan2.directory, stage_bytes=300, force=True)
    assert replaced.source_hash != "0" * 16


def test_lowram_session_matches_normal_session_and_frees_stages(tmp_path, tiny_model):
    _require_runtime()
    plan = prepare_lowram(tiny_model, tmp_path / "plan", stage_bytes=300)
    driver = NPUDriver()
    reference = driver.create_session(tiny_model, provider="cpu")
    feeds = make_random_feeds(reference, seed=4)
    expected = reference.run(feeds)[0]

    bundle = driver.create_session(str(plan.directory), provider="cpu")
    session = bundle.session
    assert isinstance(session, LowRAMSession)
    assert getattr(session, "is_lowram", False) is True
    assert [meta.name for meta in session.get_inputs()] == ["input"]
    assert [meta.name for meta in session.get_outputs()] == ["logits"]
    assert bundle.provider_id == "cpu"

    first = bundle.run(feeds)[0]
    assert np.allclose(first, expected, atol=1e-5)
    stats = session.stats()
    assert stats["mode"] == "low-memory-staged"
    assert stats["stage_count"] == plan.stage_count
    assert stats["max_loaded_stages"] == 1
    assert stats["peak_loaded_stages"] == 1
    assert stats["peak_loaded_bytes"] < plan.total_size_bytes
    assert stats["stage_loads"] == plan.stage_count
    assert stats["stage_unloads"] == plan.stage_count - 1
    assert stats["runs"] == 1
    assert stats["activations_released"] is True

    second = session.run(None, feeds)[0]
    assert np.allclose(second, expected, atol=1e-5)
    stats2 = session.stats()
    assert stats2["runs"] == 2
    assert stats2["stage_loads"] == 2 * plan.stage_count
    session.close()
    assert session.loaded_stage_indices == []
    with pytest.raises(LowRAMError):
        session.run(None, {"wrong_input": feeds["input"]})
    with pytest.raises(LowRAMError):
        session.run(["not_an_output"], feeds)


def test_lowram_cache_policy_and_memory_budget(tmp_path, tiny_model):
    _require_runtime()
    plan = prepare_lowram(tiny_model, tmp_path / "plan", stage_bytes=300)
    driver = NPUDriver()
    reference = driver.create_session(tiny_model, provider="cpu")
    feeds = make_random_feeds(reference, seed=5)

    cached = driver.create_session(str(plan.directory), provider="cpu", max_loaded_stages=plan.stage_count)
    cached.run(feeds)
    loaded_after_first = cached.session.stats()["stage_loads"]
    cached.run(feeds)
    stats = cached.session.stats()
    assert stats["stage_loads"] == loaded_after_first
    assert stats["cache_hits"] >= plan.stage_count
    assert stats["loaded_stage_indices"] == list(range(plan.stage_count))

    bounded = driver.create_session(str(plan.directory), provider="cpu", memory_budget_mb=0.001)
    bounded.run(feeds)
    stats = bounded.session.stats()
    assert stats["peak_loaded_bytes"] <= max(0.001 * 1024 * 1024, max(s.size_bytes for s in plan.stages))
    assert stats["peak_loaded_bytes"] < plan.total_size_bytes
    with pytest.raises(LowRAMError):
        LowRAMSession(plan, driver, memory_budget_mb=0)
    with pytest.raises(LowRAMError):
        LowRAMSession(plan, driver, max_loaded_stages=0)


def test_lowram_handles_skip_connections_and_releases_intermediates(tmp_path):
    onnx, ort = _require_runtime()
    model_path = _residual_model(onnx, tmp_path)
    plan = prepare_lowram(model_path, tmp_path / "plan", stage_bytes=100)
    assert plan.stage_count >= 3
    inputs = [stage.inputs for stage in plan.stages]
    assert any(len(stage_inputs) >= 2 for stage_inputs in inputs)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 8)).astype(np.float32)
    expected = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    driver = NPUDriver()
    bundle = driver.create_session(str(plan.directory), provider="cpu")
    got = bundle.run({"x": x})[0]
    assert np.allclose(got, expected, atol=1e-5)
    assert bundle.session.stats()["peak_loaded_stages"] == 1
    # Every stage is reachable from the model input or a previous stage.
    produced = {"x"}
    for stage in plan.stages:
        assert set(stage.inputs) <= produced
        produced.update(stage.outputs)
    assert {"y"} <= produced


def test_driver_and_automodel_low_memory_reuse_plan_cache(tmp_path, tiny_model, monkeypatch):
    _require_runtime()
    monkeypatch.setenv("ANYNPU_HOME", str(tmp_path / "home"))
    driver = NPUDriver()
    reference = driver.create_session(tiny_model, provider="cpu")
    feeds = make_random_feeds(reference, seed=6)
    expected = reference.run(feeds)[0]

    direct = driver.create_session(
        tiny_model, provider="cpu", low_memory=True, stage_mb=0.0003
    )
    assert isinstance(direct.session, LowRAMSession)
    assert np.allclose(direct.run(feeds)[0], expected, atol=1e-5)
    plan_dir = direct.session.plan.directory
    assert plan_dir.is_dir()
    assert is_lowram_plan(plan_dir)
    assert (tmp_path / "home" / "lowram") in plan_dir.parents

    reused = driver.create_session(tiny_model, provider="cpu", low_memory=True, stage_mb=0.0003)
    assert reused.session.plan.directory == plan_dir

    shortcut = driver.create_lowram_session(tiny_model, provider="cpu", stage_mb=0.0003)
    assert isinstance(shortcut.session, LowRAMSession)

    model = AutoModel.load(tiny_model, provider="cpu", low_memory=True, stage_mb=0.0003)
    outputs = model.predict({"input": feeds["input"]})
    assert np.allclose(outputs["logits"], expected, atol=1e-5)
    described = model.describe()
    assert described["low_memory"]["mode"] == "low-memory-staged"
    assert described["low_memory"]["stage_count"] == direct.session.plan.stage_count

    plan_model = AutoModel.load(str(plan_dir), provider="cpu")
    plan_outputs = plan_model.predict({"input": feeds["input"]})
    assert np.allclose(plan_outputs["logits"], expected, atol=1e-5)
    assert plan_model.describe()["low_memory"]["stage_count"] == direct.session.plan.stage_count


def test_prepare_lowram_missing_onnx_has_install_hint(tmp_path, tiny_model, monkeypatch):
    import sys

    from anynpu import lowram

    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(LowRAMError) as info:
        lowram.prepare_lowram(tiny_model, tmp_path / "plan", stage_bytes=300)
    assert "anynpu[lowram]" in str(info.value)


def test_automodel_low_memory_smoke_without_onnx_still_uses_plan(tmp_path, tiny_model, monkeypatch):
    _require_runtime()
    monkeypatch.setenv("ANYNPU_HOME", str(tmp_path / "home"))
    plan = prepare_lowram(tiny_model, tmp_path / "prebuilt", stage_bytes=300)
    model = AutoModel.load(str(plan.directory), provider="cpu")
    out = model.predict(seed=1)
    assert out["logits"].shape == (1, 4)
