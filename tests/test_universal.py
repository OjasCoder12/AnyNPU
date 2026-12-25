"""Universal AutoModel + `anynpu infer` tests across model families."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from anynpu.cli import main
from anynpu.errors import ModelError, UniversalModelError
from anynpu.importer import import_model
from anynpu.universal import AutoModel, parse_numeric_input, to_jsonable


def _run_cli(capsys, argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _require_ort():
    pytest.importorskip("onnxruntime")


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
    path = tmp_path / "classifier.joblib"
    joblib.dump(LogisticRegression().fit(X, y), str(path))
    return path


@pytest.fixture(scope="module")
def tiny_hf_dir(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    directory = tmp_path_factory.mktemp("tiny_hf_model")
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "movie", "film",
        "great", "terrible", "not", "very", "i", "like", "love", "hate", "this",
    ]
    vocab_file = directory / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True).save_pretrained(str(directory))
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=32, num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )
    torch.manual_seed(0)
    BertForSequenceClassification(config).save_pretrained(str(directory))
    previous = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        yield directory
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# -- shared helpers ----------------------------------------------------------


def test_parse_numeric_input_variants(tmp_path):
    np.testing.assert_array_equal(parse_numeric_input([[1, 2], [3, 4]]), np.array([[1, 2], [3, 4]]))
    np.testing.assert_array_equal(parse_numeric_input("[[1, 2], [3, 4]]"), np.array([[1, 2], [3, 4]]))
    np.testing.assert_array_equal(parse_numeric_input("1,2,3"), np.array([1, 2, 3]))
    np.testing.assert_array_equal(parse_numeric_input("(1, 2)"), np.array([1, 2]))
    file_path = tmp_path / "input.npy"
    np.save(file_path, np.array([[1.5, 2.5]], dtype=np.float32))
    np.testing.assert_array_equal(parse_numeric_input("@" + str(file_path)), np.array([[1.5, 2.5]], dtype=np.float32))
    np.testing.assert_array_equal(parse_numeric_input(str(file_path)), np.array([[1.5, 2.5]], dtype=np.float32))
    json_path = tmp_path / "input.json"
    json_path.write_text("[[7, 8]]")
    np.testing.assert_array_equal(parse_numeric_input("@" + str(json_path)), np.array([[7, 8]]))
    assert parse_numeric_input("1,2", dtype=np.float32).dtype == np.float32
    with pytest.raises(ModelError):
        parse_numeric_input("not numeric at all")
    with pytest.raises(ModelError):
        parse_numeric_input("@" + str(tmp_path / "missing.npy"))
    with pytest.raises(ModelError):
        parse_numeric_input(object())


def test_to_jsonable_converts_numpy_and_containers():
    assert to_jsonable(np.array([1, 2], dtype=np.int32)) == [1, 2]
    assert to_jsonable(np.float32(1.5)) == pytest.approx(1.5)
    assert to_jsonable({"a": np.ones((2, 2)).tolist(), "b": [np.int64(3), (1, 2)]}) == {
        "a": [[1.0, 1.0], [1.0, 1.0]],
        "b": [3, [1, 2]],
    }
    assert to_jsonable(None) is None
    assert to_jsonable("text") == "text"


# -- ONNX --------------------------------------------------------------------


def test_automodel_onnx_file_and_bundle(tiny_model, dynamic_model, tmp_path):
    _require_ort()
    model = AutoModel.load(tiny_model, provider="cpu")
    info = model.describe()
    assert info["framework"] == "onnx" and info["provider"]["id"] == "cpu"
    assert info["inputs"][0]["name"] == "input"
    assert info["outputs"][0]["name"] == "logits"

    outputs = model.predict({"input": [[1, 2, 3, 4, 5, 6, 7, 8]]})
    assert set(outputs) == {"logits"}
    assert outputs["logits"].shape == (1, 4)

    positional = model.predict(np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.float32))
    np.testing.assert_allclose(positional["logits"], outputs["logits"], rtol=1e-6, atol=1e-6)

    payload = model.predict_json({"input": [[1, 2, 3, 4, 5, 6, 7, 8]]})
    assert payload["provider"]["id"] == "cpu"
    assert payload["outputs"]["logits"]["shape"] == [1, 4]
    assert payload["outputs"]["logits"]["dtype"] == "float32"
    assert payload["random_inputs"] == []
    nested = np.asarray(payload["outputs"]["logits"]["data"])
    np.testing.assert_allclose(nested, outputs["logits"], rtol=1e-6, atol=1e-6)

    random_payload = model.predict_json(seed=1)
    assert random_payload["random_inputs"] == ["input"]

    with pytest.raises(ModelError) as info:
        model.predict({"nope": [[1, 2]]})
    assert "Unknown input" in str(info.value)

    # Dynamic batch via random inputs.
    dynamic = AutoModel.load(dynamic_model, provider="cpu")
    dyn_payload = dynamic.predict_json(batch_size=3, seed=2)
    assert dyn_payload["random_inputs"] == ["x"]
    assert dyn_payload["outputs"]["y"]["shape"] == [3, 4]

    # Bundles load through AutoModel transparently after import.
    bundle = tmp_path / "tiny.anynpu"
    import_model(tiny_model, bundle)
    bundled = AutoModel.load(bundle, provider="cpu")
    assert bundled.describe()["name"] == "tiny"
    assert bundled.predict_json({"input": [[1, 2, 3, 4, 5, 6, 7, 8]]})["outputs"]["logits"]["shape"] == [1, 4]


def test_cli_infer_onnx_bundle(capsys, tiny_model, tmp_path):
    _require_ort()
    bundle = tmp_path / "tiny.anynpu"
    import_model(tiny_model, bundle)

    code, out, err = _run_cli(
        capsys,
        ["infer", str(bundle), "--input", "input=[[1,2,3,4,5,6,7,8]]", "--provider", "cpu", "--json"],
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["framework"] == "onnx" and payload["provider"]["id"] == "cpu"
    assert payload["outputs"]["logits"]["shape"] == [1, 4]
    assert payload["requested"] == str(bundle)

    # Positional array for a single-input model.
    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "[[1,2,3,4,5,6,7,8]]", "--provider", "cpu", "--json"]
    )
    assert code == 0 and json.loads(out)["outputs"]["logits"]["shape"] == [1, 4]

    # No inputs -> synthetic random inputs.
    code, out, err = _run_cli(capsys, ["infer", str(bundle), "--provider", "cpu", "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["random_inputs"] == ["input"]

    # Text output.
    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "--input", "input=[[1,2,3,4,5,6,7,8]]", "--provider", "cpu"]
    )
    assert code == 0
    assert "framework: onnx" in out and "Provider: cpu" in out and "Outputs:" in out

    # Unknown input -> structured error.
    code, out, err = _run_cli(capsys, ["infer", str(bundle), "--input", "bad=[[1,2]]", "--json"])
    assert code == 1 and "Unknown input" in json.loads(out)["error"]


# -- TorchScript -------------------------------------------------------------


def test_automodel_torchscript_bundle(tmp_path):
    pytest.importorskip("torch")
    script = _make_torchscript(tmp_path)
    bundle = tmp_path / "ts.anynpu"
    import_model(script, bundle)
    model = AutoModel.load(bundle, device="cpu")
    info = model.describe()
    assert info["framework"] == "torchscript" and info["device"] == "cpu"
    assert info["inputs"] == [{"name": "x", "type": "Tensor"}]

    result = model.predict(np.array([[1, 2, 3, 4]], dtype=np.float32))
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, np.array([[3, 5, 7, 9]], dtype=np.float32), rtol=1e-5)
    payload = model.predict_json([[1, 2, 3, 4]])
    assert payload["outputs"] == [[3.0, 5.0, 7.0, 9.0]]

    with pytest.raises(UniversalModelError) as excinfo:
        model.predict([[1, 2, 3, 4]], [[1, 2, 3, 4]])
    assert "expects 1 tensor argument" in str(excinfo.value)
    with pytest.raises(UniversalModelError):
        model.predict()
    with pytest.raises(UniversalModelError):
        model.predict_proba([[1, 2, 3, 4]])


def test_automodel_torchscript_direct_file_and_errors(tmp_path):
    pytest.importorskip("torch")
    script = _make_torchscript(tmp_path)
    model = AutoModel.load(str(script), device="cpu")
    assert model.describe()["framework"] == "torchscript"
    payload = model.predict_json([[1, 2, 3, 4]])
    assert payload["outputs"] == [[3.0, 5.0, 7.0, 9.0]]

    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a torchscript archive")
    with pytest.raises(UniversalModelError) as excinfo:
        AutoModel.load(str(garbage), device="cpu")
    assert "Could not load TorchScript" in str(excinfo.value)
    bad_input = AutoModel.load(str(script), device="cpu")
    with pytest.raises(UniversalModelError):
        bad_input.predict(["not", "numeric"])


def test_cli_infer_torchscript_bundle(capsys, tmp_path):
    pytest.importorskip("torch")
    script = _make_torchscript(tmp_path)
    bundle = tmp_path / "ts.anynpu"
    import_model(script, bundle)

    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "--input", "x=[[1,2,3,4]]", "--device", "cpu", "--json"]
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["framework"] == "torchscript" and payload["device"] == "cpu"
    assert payload["outputs"] == [[3.0, 5.0, 7.0, 9.0]]

    code, out, err = _run_cli(capsys, ["infer", str(bundle), "[[1,2,3,4]]", "--device", "cpu", "--json"])
    assert code == 0 and json.loads(out)["outputs"] == [[3.0, 5.0, 7.0, 9.0]]

    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "--input", "wrong=[[1,2,3,4]]", "--device", "cpu", "--json"]
    )
    assert code == 1
    assert "Unknown TorchScript input" in json.loads(out)["error"]

    code, out, err = _run_cli(capsys, ["infer", str(bundle), "--input", "x=[[1,2,3,4]]", "--device", "cpu"])
    assert code == 0
    assert "framework: torchscript | device: cpu" in out


# -- scikit-learn ------------------------------------------------------------


def test_automodel_sklearn(tmp_path):
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    path = _make_sklearn(tmp_path)
    model = AutoModel.load(str(path))
    info = model.describe()
    assert info["framework"] == "sklearn" and info["device"] == "cpu"
    assert info["has_predict_proba"] is True and info["n_features_in"] == 2
    assert "LogisticRegression" in info["estimator"]

    preds = model.predict([[0, 0], [3, 3], [1, 0]])
    assert list(preds) == [0, 1, 0]
    single = model.predict([0, 0])  # single 1-D sample auto-reshaped
    assert list(single) == [0]
    proba = model.predict_proba([[0, 0], [3, 3]])
    assert np.asarray(proba).shape == (2, 2)
    payload = model.predict_json([[0, 0], [3, 3]], predict_proba=True)
    assert len(payload["outputs"]) == 2

    with pytest.raises(UniversalModelError):
        model.predict()

    bad_obj = tmp_path / "dict.joblib"
    import joblib

    joblib.dump({"not": "a model"}, str(bad_obj))
    with pytest.raises(UniversalModelError) as info:
        AutoModel.load(str(bad_obj))
    assert "no predict()" in str(info.value)


def test_cli_infer_sklearn_bundle(capsys, tmp_path):
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    path = _make_sklearn(tmp_path)
    bundle = tmp_path / "sk.anynpu"
    import_model(path, bundle)

    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "[[0,0],[3,3],[1,0]]", "--json"]
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["framework"] == "sklearn" and payload["outputs"] == [0, 1, 0]

    # Multiple 1-D samples are stacked into a batch.
    code, out, err = _run_cli(capsys, ["infer", str(bundle), "[0,0]", "[3,3]", "--json"])
    assert code == 0 and json.loads(out)["outputs"] == [0, 1]

    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "[[0,0],[3,3]]", "--proba", "--json"]
    )
    assert code == 0
    proba = json.loads(out)["outputs"]
    assert len(proba) == 2 and len(proba[0]) == 2

    code, out, err = _run_cli(capsys, ["infer", str(bundle), "--json"])
    assert code == 1 and "numeric input" in json.loads(out)["error"]


# -- Hugging Face Transformers pipelines ------------------------------------


def test_automodel_hf_pipeline_from_directory_and_bundle(tiny_hf_dir, tmp_path):
    model = AutoModel.load(str(tiny_hf_dir), device="cpu")
    info = model.describe()
    assert info["framework"] == "hf" and info["task"] == "text-classification"
    assert info["device"] == "cpu" and info["backend"] == "torch_cpu"
    assert info["framework"] == "hf"

    single = model.predict("this movie is very good")
    assert isinstance(single, list) and len(single) == 1
    assert set(single[0]) >= {"label", "score"}
    assert single[0]["label"] in ("NEGATIVE", "POSITIVE")
    assert 0.0 <= single[0]["score"] <= 1.0

    batch = model.predict(["good film", "bad movie"])
    assert len(batch) == 2
    payload = model.predict_json("good movie")
    assert payload["outputs"][0]["label"] in ("NEGATIVE", "POSITIVE")

    with pytest.raises(UniversalModelError):
        model.predict()
    with pytest.raises(UniversalModelError):
        model.predict_proba("good movie")

    # Bundle created from the same local directory loads through AutoModel.
    bundle = tmp_path / "hf.anynpu"
    report = import_model(str(tiny_hf_dir), bundle)
    assert report.framework == "hf" and report.task == "text-classification"
    bundled = AutoModel.load(bundle, device="cpu")
    assert bundled.describe()["task"] == "text-classification"
    assert bundled.predict("good movie")[0]["label"] in ("NEGATIVE", "POSITIVE")


def test_cli_infer_hf_bundle(capsys, tiny_hf_dir, tmp_path):
    bundle = tmp_path / "hf_cli.anynpu"
    import_model(str(tiny_hf_dir), bundle)

    code, out, err = _run_cli(
        capsys, ["infer", str(bundle), "this movie is very good", "--device", "cpu", "--json"]
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["framework"] == "hf" and payload["task"] == "text-classification"
    assert payload["outputs"][0]["label"] in ("NEGATIVE", "POSITIVE")
    assert payload["device"] == "cpu"

    code, out, err = _run_cli(capsys, ["infer", str(bundle), "good movie", "--device", "cpu"])
    assert code == 0
    assert "framework: hf | device: cpu" in out and "Task: text-classification" in out
    assert "Outputs:" in out

    code, out, err = _run_cli(capsys, ["infer", str(bundle), "--device", "cpu", "--json"])
    assert code == 1
    assert "at least one input" in json.loads(out)["error"].lower()


# -- source detection errors -------------------------------------------------


def test_automodel_detection_errors(tmp_path):
    with pytest.raises(ModelError):
        AutoModel.load(str(tmp_path / "missing.onnx"))
    weird = tmp_path / "model.xyz"
    weird.write_bytes(b"x")
    with pytest.raises(ModelError) as info:
        AutoModel.load(str(weird))
    assert "Unsupported model file type" in str(info.value)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ModelError) as info:
        AutoModel.load(str(empty))
    assert "not a recognised model" in str(info.value)
    with pytest.raises(ModelError):
        AutoModel.load(123)  # type: ignore[arg-type]
