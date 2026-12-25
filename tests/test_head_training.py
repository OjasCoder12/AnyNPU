"""Frozen-backbone feature extraction and linear-head training."""

from __future__ import annotations

import json

import numpy as np
import pytest

from anynpu import NPUDriver
from anynpu.cli import main
from anynpu.errors import HeadTrainingError
from anynpu.head_training import (
    LinearHead,
    extract_features,
    train_head,
    train_linear_head,
)


def _require_ort():
    pytest.importorskip("onnxruntime")


def _run_cli(capsys, argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# -- feature extraction ------------------------------------------------------


def test_extract_features_dynamic_batch(dynamic_model):
    _require_ort()
    driver = NPUDriver()
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 8)).astype(np.float32)
    features = extract_features(driver, dynamic_model, X, batch_size=16, provider="cpu")
    assert features.features.shape == (50, 4)
    assert features.samples == 50 and features.feature_dim == 4
    assert features.input_name == "x" and features.output_name == "y"
    assert features.provider_id == "cpu" and features.tier == "cpu"
    assert features.batch_size == 16
    # Features must match direct inference on the same inputs.
    cpu_bundle = driver.create_session(dynamic_model, provider="cpu", allow_fallback=False)
    direct = cpu_bundle.run({"x": X[:7]})[0]
    np.testing.assert_allclose(features.features[:7], direct, rtol=1e-5, atol=1e-5)
    assert features.to_dict()["samples"] == 50


def test_extract_features_fixed_batch_pads_and_slices(tiny_model):
    _require_ort()
    driver = NPUDriver()
    rng = np.random.default_rng(3)
    X = rng.standard_normal((5, 8)).astype(np.float32)
    features = extract_features(driver, tiny_model, X, batch_size=32, provider="cpu")
    assert features.features.shape == (5, 4)
    assert features.batch_size == 1  # model has a fixed batch of 1; padding is internal
    cpu_bundle = driver.create_session(tiny_model, provider="cpu", allow_fallback=False)
    for row in range(5):
        direct = cpu_bundle.run({"input": X[row : row + 1]})[0]
        np.testing.assert_allclose(features.features[row], direct.reshape(-1), rtol=1e-5, atol=1e-5)


def test_extract_features_negative_output_index(dynamic_model):
    _require_ort()
    driver = NPUDriver()
    X = np.ones((4, 8), dtype=np.float32)
    features = extract_features(driver, dynamic_model, X, provider="cpu", output_index=-1)
    assert features.output_name == "y"
    assert features.features.shape == (4, 4)


def test_extract_features_validation_errors(dynamic_model):
    _require_ort()
    driver = NPUDriver()
    with pytest.raises(HeadTrainingError):
        extract_features(driver, dynamic_model, np.ones((8,), dtype=np.float32), provider="cpu")
    with pytest.raises(HeadTrainingError) as info:
        extract_features(driver, dynamic_model, np.ones((4, 7), dtype=np.float32), provider="cpu")
    assert "expects samples of shape" in str(info.value)
    with pytest.raises(HeadTrainingError):
        extract_features(driver, dynamic_model, np.ones((0, 8), dtype=np.float32), provider="cpu")
    with pytest.raises(HeadTrainingError):
        extract_features(driver, dynamic_model, np.ones((4, 8), dtype=np.float32), provider="cpu", batch_size=0)
    with pytest.raises(HeadTrainingError) as info:
        extract_features(driver, dynamic_model, np.ones((4, 8), dtype=np.float32), provider="cpu", output_index=3)
    assert "out of range" in str(info.value)


def test_extract_features_on_auto_falls_back_to_available_provider(dynamic_model):
    _require_ort()
    driver = NPUDriver()
    X = np.ones((6, 8), dtype=np.float32)
    features = extract_features(driver, dynamic_model, X, batch_size=3)
    assert features.features.shape == (6, 4)
    assert features.provider_id in {c.id for c in driver.plan().candidates}


# -- linear head training ----------------------------------------------------


def test_train_linear_head_separable_features():
    rng = np.random.default_rng(0)
    F = rng.standard_normal((360, 6))
    true_w = rng.standard_normal((6, 3))
    labels = np.argmax(F @ true_w, axis=1)
    result = train_linear_head(F, labels, epochs=150, lr=0.05, l2=1e-3, val_fraction=0.25, seed=1)
    assert result.head.weights.shape == (6, 3)
    assert result.head.classes == [0, 1, 2]
    assert result.train_samples + result.val_samples == 360
    assert result.train_accuracy > 0.9
    assert result.val_accuracy is not None and result.val_accuracy > 0.85
    assert result.final_loss < result.initial_loss
    assert result.initial_loss > 0 and result.final_loss >= 0
    new_F = rng.standard_normal((50, 6))
    predicted = result.head.predict(new_F)
    expected = np.argmax(new_F @ true_w, axis=1)
    assert np.mean(predicted == expected) > 0.9
    probs = result.head.probabilities(new_F)
    assert probs.shape == (50, 3)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(50), rtol=1e-9, atol=1e-9)


def test_train_linear_head_string_labels_and_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    F = rng.standard_normal((160, 4))
    labels = np.where(F[:, 0] + F[:, 1] > 0, "positive", "negative")
    result = train_linear_head(F, labels, epochs=120, val_fraction=0.2, seed=0)
    head = result.head
    assert head.classes == ["negative", "positive"]
    assert result.val_accuracy is not None and result.val_accuracy > 0.9
    target = tmp_path / "head.npz"
    head.save(target)
    loaded = LinearHead.load(target)
    assert loaded.classes == head.classes
    np.testing.assert_allclose(loaded.weights, head.weights)
    np.testing.assert_allclose(loaded.feature_mean, head.feature_mean)
    probe = rng.standard_normal((12, 4))
    np.testing.assert_allclose(loaded.probabilities(probe), head.probabilities(probe))
    np.testing.assert_array_equal(loaded.predict(probe), head.predict(probe))
    assert set(loaded.predict(probe)).issubset({"negative", "positive"})
    assert result.to_dict()["head"]["num_classes"] == 2


def test_train_linear_head_without_holdout():
    rng = np.random.default_rng(4)
    F = rng.standard_normal((40, 3))
    labels = (F[:, 0] > 0).astype(int)
    result = train_linear_head(F, labels, epochs=30, val_fraction=0.0)
    assert result.val_samples == 0 and result.val_accuracy is None
    assert result.train_samples == 40


def test_train_linear_head_validation_errors():
    F = np.ones((10, 3))
    y = np.array([0, 1] * 5)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y, epochs=0)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y, lr=0)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y, l2=-1)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y, val_fraction=1.0)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y[:4])
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y.reshape(2, 5))
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, np.zeros(10, dtype=int))  # only one class
    with pytest.raises(HeadTrainingError):
        train_linear_head(np.full((10, 3), np.nan), y)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, np.zeros((10, 3, 1)), epochs=1)
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, np.array([0, 2] * 5), classes=[0, 1])
    with pytest.raises(HeadTrainingError):
        train_linear_head(F, y, classes=[0, 0, 1])


def test_linear_head_predict_validates_shape():
    head = LinearHead(
        weights=np.zeros((3, 2)), bias=np.zeros(2), classes=[0, 1],
        feature_mean=np.zeros(3), feature_scale=np.ones(3),
    )
    with pytest.raises(HeadTrainingError):
        head.probabilities(np.ones((2, 4)))
    with pytest.raises(HeadTrainingError):
        head.predict(np.ones((3,)))


def test_linear_head_load_rejects_wrong_file(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, weights=np.zeros((2, 2)))
    with pytest.raises(HeadTrainingError) as info:
        LinearHead.load(bad)
    assert "not an AnyNPU linear head" in str(info.value)
    with pytest.raises(HeadTrainingError):
        LinearHead.load(tmp_path / "missing.npz")


# -- end-to-end outcome ------------------------------------------------------


def test_train_head_end_to_end_on_cpu(dynamic_model):
    _require_ort()
    driver = NPUDriver()
    rng = np.random.default_rng(5)
    X = rng.standard_normal((200, 8)).astype(np.float32)
    raw_features = extract_features(driver, dynamic_model, X, provider="cpu", batch_size=32).features
    labels = (raw_features[:, 0] + raw_features[:, 1] > 0).astype(np.int64)
    outcome = train_head(
        driver, dynamic_model, X, labels, provider="cpu", batch_size=32, epochs=120, val_fraction=0.25, seed=0
    )
    assert outcome.extraction.samples == 200
    assert outcome.training.train_samples + outcome.training.val_samples == 200
    assert outcome.training.val_accuracy is not None and outcome.training.val_accuracy > 0.9
    payload = outcome.to_dict()
    encoded = json.dumps(payload)
    assert "extraction" in encoded and "training" in encoded
    assert payload["extraction"]["provider_id"] == "cpu"
    assert payload["training"]["head"]["classes"] == [0, 1]
    with pytest.raises(HeadTrainingError):
        train_head(driver, dynamic_model, X, labels[:10], provider="cpu", epochs=1)


# -- CLI ---------------------------------------------------------------------


def test_cli_train_head_demo_json(capsys, tmp_path):
    _require_ort()
    out_path = tmp_path / "demo_head"
    code, out, err = _run_cli(
        capsys,
        [
            "train-head", "--demo", "--provider", "cpu", "--epochs", "60",
            "--output", str(out_path), "--json",
        ],
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["demo"] is True
    assert payload["extraction"]["provider_id"] == "cpu"
    assert payload["extraction"]["samples"] == 384
    assert payload["extraction"]["feature_dim"] == 4
    assert payload["training"]["val_accuracy"] is not None
    assert payload["training"]["val_accuracy"] > 0.85
    saved = tmp_path / "demo_head.npz"
    assert payload["saved_head"] == str(saved)
    assert saved.is_file()
    loaded = LinearHead.load(saved)
    assert loaded.feature_dim == 4 and loaded.num_classes == 2


def test_cli_train_head_demo_text(capsys):
    _require_ort()
    code, out, err = _run_cli(
        capsys, ["train-head", "--demo", "--provider", "cpu", "--epochs", "20"]
    )
    assert code == 0
    assert "Frozen-backbone head training" in out
    assert "Features: 384 x 4" in out
    assert "Head not saved" in out
    assert "not end-to-end NPU backpropagation" in out


def test_cli_train_head_from_npz(capsys, dynamic_model, tmp_path):
    _require_ort()
    rng = np.random.default_rng(7)
    X = rng.standard_normal((96, 8)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    data = tmp_path / "data.npz"
    np.savez(data, X=X, y=y)
    head_path = tmp_path / "head.npz"
    code, out, err = _run_cli(
        capsys,
        [
            "train-head", "--provider", "cpu", "--epochs", "30", "--output", str(head_path),
            "--json", dynamic_model, str(data),
        ],
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["demo"] is False
    assert payload["extraction"]["samples"] == 96
    assert payload["saved_head"] == str(head_path)
    assert head_path.is_file()
    assert LinearHead.load(head_path).classes == [0, 1]


def test_cli_train_head_npz_needs_x_and_y(capsys, dynamic_model, tmp_path):
    _require_ort()
    bad = tmp_path / "bad.npz"
    np.savez(bad, X=np.ones((4, 8)))
    code, out, err = _run_cli(
        capsys, ["train-head", "--json", "--provider", "cpu", dynamic_model, str(bad)]
    )
    assert code == 1
    payload = json.loads(out)
    assert "must be an .npz containing arrays 'X' and 'y'" in payload["error"]


def test_cli_train_head_missing_dataset(capsys, dynamic_model, tmp_path):
    _require_ort()
    code, out, err = _run_cli(
        capsys, ["train-head", "--provider", "cpu", dynamic_model, str(tmp_path / "nope.npz")]
    )
    assert code == 1
    assert "Dataset file not found" in err


def test_cli_train_head_missing_arguments(capsys):
    code, out, err = _run_cli(capsys, ["train-head", "--json"])
    assert code == 1
    assert "needs MODEL and DATA.npz" in json.loads(out)["error"]
