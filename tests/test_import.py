"""Importer tests: ONNX bundles, URLs, Hugging Face, TorchScript, sklearn."""

from __future__ import annotations

import json
import os
import shutil
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from anynpu import importer
from anynpu.bundle import MANIFEST_FILENAME, read_manifest
from anynpu.cli import main
from anynpu.errors import ModelImportError
from anynpu.importer import import_model


def _run_cli(capsys, argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _make_torchscript(tmp_path) -> Path:
    torch = pytest.importorskip("torch")

    class ScaleAdd(torch.nn.Module):
        def forward(self, x):
            return x * 2.0 + 1.0

    module = torch.jit.trace(ScaleAdd(), (torch.randn(1, 4),))
    path = tmp_path / "scale_add.pt"
    torch.jit.save(module, str(path))
    return path


def _make_sklearn(tmp_path) -> Path:
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2], [2, 3], [3, 2], [3, 3]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    model = LogisticRegression().fit(X, y)
    path = tmp_path / "classifier.joblib"
    joblib.dump(model, str(path))
    return path


# -- ONNX files and URLs -----------------------------------------------------


def test_import_onnx_bundle_and_force(tiny_model, dynamic_model, tmp_path):
    out = tmp_path / "tiny.anynpu"
    report = import_model(tiny_model, out)
    assert out.is_dir() and (out / MANIFEST_FILENAME).is_file()
    assert report.framework == "onnx" and report.model == "model.onnx"
    assert report.name == "tiny"
    assert report.size_bytes == sum(f["size_bytes"] for f in report.files)
    assert [f["path"] for f in report.files] == ["anynpu.json", "model.onnx"]
    assert report.inputs and report.inputs[0]["name"] == "input"
    assert report.next_steps and "anynpu tune" in report.next_steps[1]

    manifest = read_manifest(out)
    assert manifest["framework"] == "onnx" and manifest["model"] == "model.onnx"
    assert manifest["source"] == tiny_model
    assert manifest["inputs"][0]["name"] == "input"

    # Existing non-empty directory needs --force.
    with pytest.raises(ModelImportError) as info:
        import_model(tiny_model, out)
    assert "not empty" in str(info.value) and "--force" in str(info.value)

    # --force replaces it; a different model replaces the bundle contents.
    report2 = import_model(dynamic_model, out, force=True, name="renamed")
    assert report2.name == "renamed"
    assert report2.inputs[0]["name"] == "x"
    assert read_manifest(out)["name"] == "renamed"
    assert not any(p.name.startswith(".tiny.anynpu.import-") for p in tmp_path.iterdir())

    # Empty existing directory is accepted without force.
    empty = tmp_path / "empty-dir"
    empty.mkdir()
    report3 = import_model(tiny_model, empty, force=False)
    assert report3.framework == "onnx" and (empty / "model.onnx").is_file()


def test_import_onnx_notes_for_dynamic_shapes(dynamic_model, tmp_path):
    report = import_model(dynamic_model, tmp_path / "dyn.anynpu")
    assert any("Dynamic input shapes" in note for note in report.notes)
    assert "anynpu prepare" in " ".join(report.notes)


def _serve_once(payload: bytes, content_type: str = "application/octet-stream", status: int = 200):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/missing.onnx":
                self.send_response(404)
                self.end_headers()
                return
            if self.path.startswith("/model.onnx") or self.path.startswith("/download"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_import_onnx_from_url(tiny_model, tmp_path):
    payload = Path(tiny_model).read_bytes()
    server, base = _serve_once(payload)
    try:
        report = import_model(base + "/download/model.onnx", tmp_path / "url.anynpu")
        assert report.framework == "onnx" and report.model == "model.onnx"
        assert (tmp_path / "url.anynpu" / "model.onnx").read_bytes() == payload
        assert report.inputs[0]["name"] == "input"
        assert any("external data" in note for note in report.notes)
    finally:
        server.shutdown()
        server.server_close()


def test_import_url_errors(tiny_model, tmp_path):
    server, base = _serve_once(Path(tiny_model).read_bytes())
    try:
        with pytest.raises(ModelImportError) as info:
            import_model(base + "/model.zip", tmp_path / "zip.anynpu")
        assert ".onnx URLs" in str(info.value)
        with pytest.raises(ModelImportError) as info:
            import_model(base + "/missing.onnx", tmp_path / "missing.anynpu")
        assert "Could not download" in str(info.value)
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ModelImportError) as info:
        import_model("ftp://example.com/model.onnx", tmp_path / "ftp.anynpu")
    assert "source not found" in str(info.value).lower()


# -- Hugging Face Hub ONNX repos (simulated hub) -----------------------------


def _fake_hub(monkeypatch, repo_files):
    """Patch importer hub helpers to serve files from a local mapping."""
    real_has = importer._has_module
    monkeypatch.setattr(
        importer, "_has_module", lambda name: True if name == "huggingface_hub" else real_has(name)
    )

    def fake_list(repo_id, token=None):
        return sorted(repo_files[repo_id])

    def fake_download(repo_id, filename, local_dir, token=None):
        source = Path(repo_files[repo_id][filename])
        destination = Path(local_dir) / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return destination

    monkeypatch.setattr(importer, "_hf_list_repo_files", fake_list)
    monkeypatch.setattr(importer, "_hf_download_file", fake_download)


def test_import_hf_onnx_repo_downloads_primary_and_companions(tiny_model, tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text('{"model_type": "bert"}')
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    extra_onnx = tmp_path / "extra.onnx"
    shutil.copyfile(tiny_model, extra_onnx)
    repo_files = {
        "acme/tiny-onnx": {
            "onnx/model.onnx": tiny_model,
            "onnx/extra.onnx": extra_onnx,
            "onnx/model.onnx.data": extra_onnx,  # external-data style sidecar
            "config.json": config,
            "tokenizer.json": tokenizer,
            "README.md": extra_onnx,
        }
    }
    _fake_hub(monkeypatch, repo_files)
    out = tmp_path / "hf.anynpu"
    report = import_model("hf:acme/tiny-onnx", out, task="text-classification")
    assert report.framework == "onnx" and report.model == "onnx/model.onnx"
    assert report.task == "text-classification"
    paths = {f["path"] for f in report.files}
    assert {"anynpu.json", "onnx/model.onnx", "onnx/extra.onnx", "onnx/model.onnx.data", "config.json", "tokenizer.json"} <= paths
    assert "README.md" not in paths
    manifest = read_manifest(out)
    assert manifest["source"] == "hf:acme/tiny-onnx" and manifest["model"] == "onnx/model.onnx"
    assert manifest["task"] == "text-classification"


def test_import_hf_auto_falls_back_to_pipeline_bundle(tiny_model, tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text('{"architectures": ["BertForSequenceClassification"]}')
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fake weights")
    repo_files = {
        "acme/no-onnx": {
            "config.json": config,
            "model.safetensors": weights,
            "tokenizer.json": tmp_path / "tok.json",
        }
    }
    (tmp_path / "tok.json").write_text("{}")
    _fake_hub(monkeypatch, repo_files)
    out = tmp_path / "pipeline.anynpu"
    report = import_model("hf:acme/no-onnx", out, task="text-classification")
    assert report.framework == "hf" and report.model == "acme/no-onnx"
    assert report.task == "text-classification"
    assert any("no ONNX files" in note for note in report.notes)
    manifest = read_manifest(out)
    assert manifest["framework"] == "hf" and manifest["model"] == "acme/no-onnx"
    assert report.files == [{"path": MANIFEST_FILENAME, "size_bytes": report.size_bytes}]

    with pytest.raises(ModelImportError) as info:
        import_model("hf:acme/no-onnx", tmp_path / "explicit.anynpu", fmt="hf-onnx")
    assert "No .onnx files found" in str(info.value)


# -- Hugging Face pipeline bundles / Optimum ---------------------------------


def test_import_local_hf_pipeline_bundle(tmp_path):
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["BertForSequenceClassification"], "model_type": "bert"})
    )
    (model_dir / "model.safetensors").write_bytes(b"fake weights")
    (model_dir / "tokenizer.json").write_text("{}")
    (model_dir / "tokenizer_config.json").write_text("{}")
    (model_dir / "notes.txt").write_text("copied too")

    out = tmp_path / "hf_bundle.anynpu"
    report = import_model(str(model_dir), out)
    assert report.framework == "hf" and report.model == "model"
    assert report.task == "text-classification"
    manifest = read_manifest(out)
    assert manifest["framework"] == "hf" and manifest["model"] == "model"
    assert (out / "model" / "config.json").is_file()
    assert (out / "model" / "model.safetensors").read_bytes() == b"fake weights"
    assert (out / "model" / "notes.txt").is_file()
    assert any("weights included" in note for note in report.notes)

    # Hub pipeline bundle stores a reference, no download needed.
    hub_out = tmp_path / "hub_pipeline.anynpu"
    report2 = import_model("hf:acme/demo-model", hub_out, fmt="hf", task="text-classification")
    assert report2.framework == "hf" and report2.model == "acme/demo-model"
    assert read_manifest(hub_out)["model"] == "acme/demo-model"
    assert read_manifest(hub_out)["task"] == "text-classification"
    assert (hub_out / MANIFEST_FILENAME).is_file()

    with pytest.raises(ModelImportError):
        import_model(str(tmp_path / "plain-empty-dir"), str(tmp_path / "x.anynpu"))


def _install_fake_optimum(tmp_path, tiny_model, returncode: int = 0):
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "optimum-cli"
    log = tmp_path / "optimum_args.txt"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, shutil, sys\n"
        "args = sys.argv[1:]\n"
        f"open({str(log)!r}, 'w').write(json.dumps(args))\n"
        f"if {returncode} != 0:\n"
        "    print('simulated optimum failure', file=sys.stderr); sys.exit(" + str(returncode) + ")\n"
        "# export onnx --model SRC [--task T] OUTDIR\n"
        "out = args[-1]\n"
        "os.makedirs(out, exist_ok=True)\n"
        f"shutil.copyfile({tiny_model!r}, os.path.join(out, 'model.onnx'))\n"
        "open(os.path.join(out, 'config.json'), 'w').write('{}')\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return bin_dir, log


@pytest.mark.skipif(os.name == "nt", reason="fake optimum-cli uses a shebang script")
def test_import_hf_with_optimum_cli_simulation(tiny_model, tmp_path, monkeypatch):
    bin_dir, log = _install_fake_optimum(tmp_path, tiny_model)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    out = tmp_path / "exported.anynpu"
    report = import_model("hf:acme/demo", out, fmt="onnx", task="text-classification")
    assert report.framework == "onnx" and report.model == "model.onnx"
    assert report.task == "text-classification"
    assert (out / "model.onnx").is_file() and (out / "config.json").is_file()
    args = json.loads(log.read_text())
    assert args[:3] == ["export", "onnx", "--model"]
    assert args[3] == "acme/demo"
    assert "--task" in args and "text-classification" in args
    assert args[-1].endswith(".optimum_export") and args[-1] != str(out)
    assert any("Optimum" in note for note in report.notes)


@pytest.mark.skipif(os.name == "nt", reason="fake optimum-cli uses a shebang script")
def test_optimum_cli_failure_is_wrapped(tiny_model, tmp_path, monkeypatch):
    bin_dir, _ = _install_fake_optimum(tmp_path, tiny_model, returncode=3)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    with pytest.raises(ModelImportError) as info:
        import_model("hf:acme/demo", tmp_path / "failed.anynpu", fmt="onnx")
    assert "Optimum ONNX export failed" in str(info.value)
    assert "simulated optimum failure" in str(info.value)
    assert not (tmp_path / "failed.anynpu").exists()
    assert not any(p.name.startswith(".failed.anynpu.import-") for p in tmp_path.iterdir())


def test_optimum_missing_gives_install_hint(tiny_model, tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setattr(importer.shutil, "which", lambda name: None)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args, **kwargs: None if str(name).startswith("optimum") else real_find_spec(name, *args, **kwargs),
    )
    with pytest.raises(ModelImportError) as info:
        import_model("hf:acme/demo", tmp_path / "out.anynpu", fmt="onnx")
    assert "Optimum" in str(info.value) and "optimum[exporters]" in str(info.value)


# -- TorchScript -------------------------------------------------------------


def test_import_torchscript_bundle(tmp_path):
    pytest.importorskip("torch")
    script = _make_torchscript(tmp_path)
    out = tmp_path / "ts.anynpu"
    report = import_model(script, out)
    assert report.framework == "torchscript" and report.model == "model.pt"
    assert report.inputs == [{"name": "x", "type": "Tensor"}]
    manifest = read_manifest(out)
    assert manifest["framework"] == "torchscript" and manifest["model"] == "model.pt"
    assert (out / "model.pt").is_file()
    assert report.next_steps and "anynpu infer" in report.next_steps[0]

    # Explicit torchscript format from a .pt works too.
    out2 = tmp_path / "ts2.anynpu"
    report2 = import_model(script, out2, fmt="torchscript")
    assert report2.framework == "torchscript"


def test_import_torchscript_to_onnx(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    script = _make_torchscript(tmp_path)
    # Without shapes, explicit ONNX conversion explains what is missing.
    with pytest.raises(ModelImportError) as info:
        import_model(script, tmp_path / "missing.anynpu", fmt="onnx")
    assert "--input-shape x=" in str(info.value)
    with pytest.raises(ModelImportError) as info:
        import_model(script, tmp_path / "unknown.anynpu", fmt="onnx", input_shapes={"y": [1, 4]})
    assert "unknown TorchScript argument" in str(info.value)
    with pytest.raises(ModelImportError) as info:
        import_model(script, tmp_path / "neg.anynpu", fmt="onnx", input_shapes={"x": [1, 0]})
    assert "must be positive" in str(info.value)

    out = tmp_path / "ts_onnx.anynpu"
    report = import_model(script, out, input_shapes={"": [1, 4]})  # auto -> onnx because shapes given
    assert report.framework == "onnx" and report.model == "model.onnx"
    assert [(i["name"], i["shape"]) for i in report.inputs] == [("x", [1, 4])]
    assert [(o["name"], o["shape"]) for o in report.outputs] == [("output", [1, 4])]
    assert any("Exported from TorchScript" in note for note in report.notes)
    session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    result = session.run(None, {"x": np.array([[1, 2, 3, 4]], dtype=np.float32)})[0]
    np.testing.assert_allclose(result, np.array([[3, 5, 7, 9]], dtype=np.float32), rtol=1e-5)


# -- scikit-learn ------------------------------------------------------------


def test_import_sklearn_bundle(tmp_path):
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    script = _make_sklearn(tmp_path)
    out = tmp_path / "sk.anynpu"
    report = import_model(script, out)
    assert report.framework == "sklearn" and report.model == "model.joblib"
    manifest = read_manifest(out)
    assert manifest["framework"] == "sklearn"
    assert manifest["estimator"]["name"] == "LogisticRegression"
    assert manifest["estimator"]["has_predict_proba"] is True
    assert any("run on CPU" in note for note in report.notes)

    out2 = tmp_path / "sk_explicit.anynpu"
    assert import_model(script, out2, fmt="sklearn").framework == "sklearn"


# -- validation / cleanup ----------------------------------------------------


def test_import_validation_errors(tiny_model, tmp_path):
    with pytest.raises(ModelImportError) as info:
        import_model(tmp_path / "missing.onnx", tmp_path / "out.anynpu")
    assert "not found" in str(info.value)
    with pytest.raises(ModelImportError):
        import_model("   ", tmp_path / "out.anynpu")
    with pytest.raises(ModelImportError):
        import_model(tiny_model, tmp_path / "out.anynpu", fmt="bogus")
    weird = tmp_path / "model.xyz"
    weird.write_bytes(b"data")
    with pytest.raises(ModelImportError) as info:
        import_model(weird, tmp_path / "out.anynpu")
    assert "--format" in str(info.value)
    with pytest.raises(ModelImportError):
        import_model(tiny_model, tmp_path / "out.anynpu", fmt="hf")
    with pytest.raises(ModelImportError):
        import_model(tiny_model, tmp_path / "out.anynpu", fmt="torchscript")
    with pytest.raises(ModelImportError):
        import_model(tiny_model, tmp_path / "out.anynpu", fmt="hf-onnx")
    with pytest.raises(ModelImportError):
        import_model("hf:acme/demo", tmp_path / "out.anynpu", fmt="torchscript")
    empty_dir = tmp_path / "unrecognised"
    empty_dir.mkdir()
    with pytest.raises(ModelImportError):
        import_model(empty_dir, tmp_path / "out.anynpu")
    assert not any(p.name.startswith(".out.anynpu.import-") for p in tmp_path.iterdir())


# -- CLI ---------------------------------------------------------------------


def test_cli_import_json_and_errors(capsys, tiny_model, tmp_path):
    out = tmp_path / "cli.anynpu"
    code, stdout, stderr = _run_cli(capsys, ["import", tiny_model, "-o", str(out), "--json"])
    assert code == 0, stderr
    payload = json.loads(stdout)
    assert payload["framework"] == "onnx" and payload["model"] == "model.onnx"
    assert payload["next_steps"][0] == f"anynpu inspect {out}"
    assert (out / "model.onnx").is_file()

    # Non-empty output without --force.
    code, stdout, stderr = _run_cli(capsys, ["import", tiny_model, "-o", str(out), "--json"])
    assert code == 1
    assert "--force" in json.loads(stdout)["error"]

    # --force replaces.
    code, stdout, stderr = _run_cli(capsys, ["import", tiny_model, "-o", str(out), "--force", "--json"])
    assert code == 0 and json.loads(stdout)["framework"] == "onnx"

    # Missing source -> JSON error.
    code, stdout, stderr = _run_cli(capsys, ["import", str(tmp_path / "nope.onnx"), "-o", str(tmp_path / "x"), "--json"])
    assert code == 1 and "not found" in json.loads(stdout)["error"]


def test_cli_import_text_output(capsys, tiny_model, tmp_path):
    out = tmp_path / "pretty.anynpu"
    code, stdout, stderr = _run_cli(capsys, ["import", tiny_model, "-o", str(out), "--name", "pretty"])
    assert code == 0, stderr
    assert "Model imported into AnyNPU bundle" in stdout
    assert "Name: pretty | framework: onnx | entry: model.onnx" in stdout
    assert "Inputs:" in stdout and "tensor(float)" in stdout
    assert "Next steps:" in stdout and f"anynpu run {out}" in stdout


def test_cli_import_bad_input_shape(capsys, tiny_model, tmp_path):
    code, stdout, stderr = _run_cli(
        capsys, ["import", tiny_model, "-o", str(tmp_path / "b"), "--input-shape", "x=abc"]
    )
    assert code == 1
    assert "dimensions must be integers" in stderr
    code, stdout, stderr = _run_cli(
        capsys, ["import", tiny_model, "-o", str(tmp_path / "b"), "--input-shape", "x=1,0"]
    )
    assert code == 1
    assert "must be positive" in stderr
