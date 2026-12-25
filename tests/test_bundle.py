"""AnyNPU bundle manifest + ONNX-bundle integration with core commands."""

from __future__ import annotations

import json
import shutil

import pytest

from anynpu.bundle import (
    BUNDLE_FORMAT,
    MANIFEST_FILENAME,
    bundle_display_name,
    bundle_local_file,
    build_manifest,
    is_bundle,
    read_manifest,
    resolve_onnx_model_path,
    write_manifest,
)
from anynpu.driver import NPUDriver
from anynpu.errors import ModelError
from anynpu.server import NPUService, parse_model_specs
from anynpu.tuning import load_tuning_cache, tune_model
from anynpu.utils import model_fingerprint, sha256_file

from conftest import make_hardware, make_runtime


def _make_onnx_bundle(tmp_path, tiny_model, name="tiny"):
    bundle = tmp_path / f"{name}.anynpu"
    bundle.mkdir()
    shutil.copyfile(tiny_model, bundle / "model.onnx")
    write_manifest(
        bundle,
        build_manifest(name=name, framework="onnx", model="model.onnx", source="test fixture"),
    )
    return bundle


def test_manifest_write_read_and_detection(tmp_path):
    bundle = tmp_path / "b"
    manifest = build_manifest(
        name="demo", framework="onnx", model="model.onnx", source="unit-test", task=None
    )
    assert manifest["format"] == BUNDLE_FORMAT
    assert manifest["name"] == "demo" and manifest["framework"] == "onnx"
    assert manifest["model"] == "model.onnx"
    assert manifest["created_at"] and manifest["anynpu_version"]
    write_manifest(bundle, manifest)
    assert (bundle / MANIFEST_FILENAME).is_file()
    data = read_manifest(bundle)
    assert data is not None and data["name"] == "demo" and data["framework"] == "onnx"
    assert is_bundle(bundle) is True
    assert read_manifest(tmp_path / "missing") is None
    assert read_manifest(bundle / MANIFEST_FILENAME) is None  # file, not dir
    (bundle / MANIFEST_FILENAME).write_text("{broken json")
    assert read_manifest(bundle) is None
    (bundle / MANIFEST_FILENAME).write_text(json.dumps({"format": "other"}))
    assert read_manifest(bundle) is None
    (bundle / MANIFEST_FILENAME).write_text(
        json.dumps({"format": BUNDLE_FORMAT, "framework": "tensorflow", "model": "x"})
    )
    assert read_manifest(bundle) is None


def test_resolve_onnx_model_path_variants(tmp_path, tiny_model):
    # Plain files and unrelated directories pass through untouched.
    assert resolve_onnx_model_path(tiny_model) == tiny_model
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    assert resolve_onnx_model_path(plain_dir) == plain_dir
    assert resolve_onnx_model_path(b"model-bytes") == b"model-bytes"

    bundle = _make_onnx_bundle(tmp_path, tiny_model)
    resolved = resolve_onnx_model_path(str(bundle))
    assert resolved == str((bundle / "model.onnx").resolve())
    assert bundle_local_file(bundle) == (bundle / "model.onnx").resolve()


def test_non_onnx_bundle_resolution_error(tmp_path):
    bundle = tmp_path / "ts.anynpu"
    bundle.mkdir()
    (bundle / "model.pt").write_bytes(b"x")
    write_manifest(bundle, build_manifest(name="ts", framework="torchscript", model="model.pt", source="x"))
    assert read_manifest(bundle)["framework"] == "torchscript"
    with pytest.raises(ModelError) as info:
        resolve_onnx_model_path(bundle)
    assert "torchscript" in str(info.value)
    assert "anynpu infer" in str(info.value)


def test_bundle_model_path_missing_and_escape(tmp_path, tiny_model):
    bundle = tmp_path / "bad.anynpu"
    bundle.mkdir()
    write_manifest(bundle, build_manifest(name="bad", framework="onnx", model="missing.onnx", source="x"))
    with pytest.raises(ModelError) as info:
        bundle_local_file(bundle)
    assert "missing its model file" in str(info.value)

    outside = tmp_path / "outside.onnx"
    shutil.copyfile(tiny_model, outside)
    escape = tmp_path / "escape.anynpu"
    escape.mkdir()
    write_manifest(escape, build_manifest(name="e", framework="onnx", model="../outside.onnx", source="x"))
    with pytest.raises(ModelError) as info:
        bundle_local_file(escape)
    assert "outside the bundle" in str(info.value)


def test_bundle_display_name(tmp_path, tiny_model, dynamic_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model, name="my-model")
    assert bundle_display_name(bundle) == "my-model"
    assert bundle_display_name(dynamic_model) == "dynamic_gemm.onnx"
    assert bundle_display_name(b"abc") == "<bytes>"


def test_model_fingerprint_resolves_bundle(tmp_path, tiny_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model)
    assert model_fingerprint(bundle) == sha256_file(bundle / "model.onnx")
    assert model_fingerprint(str(bundle)) == model_fingerprint(bundle / "model.onnx")


def test_driver_creates_session_from_bundle(tmp_path, tiny_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model)
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    session = driver.create_session(bundle, provider="cpu", allow_fallback=False)
    assert session.provider_id == "cpu"
    expected = str((bundle / "model.onnx").resolve())
    assert runtime.ort.created[-1].model == expected
    session2 = driver.create_session(str(bundle), provider="cpu", allow_fallback=False)
    assert runtime.ort.created[-1].model == expected
    assert session2.provider_id == "cpu"


def test_driver_rejects_non_onnx_bundle(tmp_path, tiny_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model, name="hf")
    manifest = read_manifest(bundle)
    manifest["framework"] = "hf"
    write_manifest(bundle, manifest)
    driver = NPUDriver(hardware=make_hardware(), runtime=make_runtime(["CPUExecutionProvider"]))
    with pytest.raises(ModelError) as info:
        driver.create_session(bundle, provider="cpu", allow_fallback=False)
    assert "framework 'hf'" in str(info.value)
    assert "anynpu infer" in str(info.value)


def test_tuning_uses_bundle_model_hash_and_name(tmp_path, tiny_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model, name="tiny-model")
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    cache = tmp_path / "tuning.json"
    outcome = tune_model(driver, bundle, runs=1, warmup=0, cache_path=cache)
    assert outcome.selected_provider_id == "cpu"
    assert outcome.cache_written
    entry = load_tuning_cache(cache)["entries"][outcome.key]
    assert entry["model_name"] == "tiny-model"
    assert entry["model_hash"] == sha256_file(bundle / "model.onnx")


def test_server_accepts_and_resolves_bundles(tmp_path, tiny_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model, name="tiny")
    parsed = parse_model_specs([f"api={bundle}"])
    assert parsed == {"api": str((bundle / "model.onnx").resolve())}
    parsed_default = parse_model_specs([str(bundle)])
    assert parsed_default == {"tiny.anynpu": str((bundle / "model.onnx").resolve())}

    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    service = NPUService({"api": str(bundle)}, driver=driver, quiet=True)
    assert service.models["api"] == str((bundle / "model.onnx").resolve())
    info = service.warm({"model": "api", "provider": "cpu"})
    assert info["warm"] is False and info["provider"]["id"] == "cpu"
    assert service.health()["sessions_loaded"] == 1
    # Invalidation still tracks the resolved model file.
    result, _ = service.run({"model": "api", "provider": "cpu"}, response_format="json")
    assert result["warm"] is True

    with pytest.raises(ValueError) as info:
        parse_model_specs([f"custom={bundle}", f"custom={bundle}"])
    assert "Duplicate model name" in str(info.value)


def test_server_rejects_non_onnx_bundle(tmp_path, tiny_model):
    bundle = _make_onnx_bundle(tmp_path, tiny_model, name="ts")
    manifest = read_manifest(bundle)
    manifest["framework"] = "torchscript"
    write_manifest(bundle, manifest)
    with pytest.raises(ValueError) as info:
        parse_model_specs([f"ts={bundle}"])
    assert "not ONNX" in str(info.value)


def test_prepare_accepts_bundle_input(tmp_path, tiny_model):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from anynpu.prepare import prepare_model

    bundle = _make_onnx_bundle(tmp_path, tiny_model, name="tiny")
    out = tmp_path / "static.onnx"
    report = prepare_model(bundle, out, quantize="none", batch_size=2)
    assert report.shapes_fixed and report.shapes == {"input": [2, 8]}
    assert report.inputs[0]["shape"] == [2, 8]
    assert out.is_file()
