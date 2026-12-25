"""Training device discovery/selection, demo training and script runner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from anynpu import training
from anynpu.errors import TrainingError
from anynpu.training import (
    TrainingDevice,
    probe_training_devices,
    resolve_torch_device,
    run_training_demo,
    run_training_script,
    select_from_devices,
    select_training_device,
)


def _devices():
    return [
        TrainingDevice("mps", "mps", "Apple GPU (MPS)", "gpu", "apple", True, 76, 1),
        TrainingDevice("cpu", "torch_cpu", "CPU (PyTorch)", "cpu", "cpu", True, 10, 8),
        TrainingDevice(
            "npu:0", "torch_npu", "Huawei Ascend NPU (torch_npu)", "npu", "huawei", True, 100, 1,
            native_training=True,
        ),
        TrainingDevice(
            "npu", "torch_npu", "Huawei Ascend NPU (torch_npu)", "npu", "huawei", False, 100, 0,
            native_training=True, reason="driver missing",
        ),
    ]


# -- pure selection ----------------------------------------------------------


def test_select_auto_prefers_native_npu_plugin():
    selected = select_from_devices([d for d in _devices() if d.available])
    assert selected.id == "npu:0"
    assert selected.is_npu and selected.native_training


def test_select_auto_skips_unavailable_npu():
    devices = [d for d in _devices() if d.id != "npu:0"]
    assert select_from_devices(devices).id == "mps"


def test_select_explicit_aliases_and_backends():
    devices = _devices()
    assert select_from_devices(devices, "npu").id == "npu:0"
    assert select_from_devices(devices, "gpu").id == "mps"
    assert select_from_devices(devices, "cpu").id == "cpu"
    assert select_from_devices(devices, "mps").id == "mps"
    assert select_from_devices(devices, "torch_cpu").id == "cpu"


def test_select_explicit_unavailable_npu_explains_why():
    devices = [d for d in _devices() if d.id != "npu:0"]
    with pytest.raises(TrainingError) as info:
        select_from_devices(devices, "npu")
    assert "NO NPU" in str(info.value) or "No available NPU" in str(info.value)
    assert "driver missing" in str(info.value)


def test_select_unknown_device_lists_available():
    with pytest.raises(TrainingError) as info:
        select_from_devices(_devices(), "tpu:0")
    assert "not available" in str(info.value)
    assert "npu:0" in str(info.value)


def test_select_explicit_index_from_multi_device_backend():
    devices = [
        TrainingDevice(
            "npu:0", "torch_npu", "Huawei Ascend NPU (torch_npu)", "npu", "huawei", True, 100, 4,
            native_training=True,
        ),
        TrainingDevice("cpu", "torch_cpu", "CPU (PyTorch)", "cpu", "cpu", True, 10, 8),
    ]
    selected = select_from_devices(devices, "npu:2")
    assert selected.id == "npu:2"
    assert selected.native_training and selected.kind == "npu"
    with pytest.raises(TrainingError):
        select_from_devices(devices, "npu:4")


def test_select_with_no_available_devices_raises():
    with pytest.raises(TrainingError):
        select_from_devices([d for d in _devices() if not d.available])


# -- probe with a fake torch object -----------------------------------------


class _FakeMPS:
    def __init__(self, available: bool):
        self._available = available

    def is_available(self):
        return self._available

    def is_built(self):
        return True


def _fake_torch(mps_available: bool):
    return SimpleNamespace(__version__="9.9.0", backends=SimpleNamespace(mps=_FakeMPS(mps_available)))


def test_probe_prefers_mps_when_available(monkeypatch):
    # Make sure optional plugins are not reported available from a fake torch.
    monkeypatch.setattr(training, "_has_module", lambda name: False)
    report = probe_training_devices(torch_module=_fake_torch(True))
    assert report.torch_available
    assert report.torch_version == "9.9.0"
    assert report.selected_device == "mps"
    mps = next(d for d in report.devices if d.id == "mps")
    assert mps.available and mps.kind == "gpu"
    assert any("Neural Engine" in note for note in report.notes)


def test_probe_falls_back_to_cpu_when_mps_unavailable(monkeypatch):
    monkeypatch.setattr(training, "_has_module", lambda name: False)
    report = probe_training_devices(torch_module=_fake_torch(False))
    assert report.selected_device == "cpu"
    mps = next(d for d in report.devices if d.id == "mps")
    assert not mps.available


def test_probe_without_torch_reports_missing(monkeypatch):
    real_import = training.importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(training.importlib, "import_module", fake_import)
    report = probe_training_devices()
    assert not report.torch_available
    assert any("PyTorch is not installed" in note for note in report.notes)
    with pytest.raises(TrainingError) as info:
        select_training_device()
    assert "PyTorch is not installed" in str(info.value)


def test_select_training_device_with_fake_torch(monkeypatch):
    monkeypatch.setattr(training, "_has_module", lambda name: False)
    selected = select_training_device(torch_module=_fake_torch(True))
    assert selected.id == "mps"
    with pytest.raises(TrainingError):
        select_training_device("npu", torch_module=_fake_torch(True))


# -- real PyTorch tests ------------------------------------------------------


def _require_torch():
    return pytest.importorskip("torch")


def test_resolve_torch_device_honours_env(monkeypatch):
    torch = _require_torch()
    monkeypatch.setenv("ANYNPU_TRAINING_DEVICE", "cpu")
    device = resolve_torch_device()
    assert device == torch.device("cpu")
    explicit = resolve_torch_device("cpu", torch_module=torch)
    assert explicit == torch.device("cpu")


def test_run_training_demo_on_cpu():
    _require_torch()
    result = run_training_demo(requested_device="cpu", epochs=3, steps_per_epoch=4, batch_size=32, verbose=False)
    assert result.device_id == "cpu"
    assert result.kind == "cpu"
    assert result.total_steps == 12
    assert result.initial_loss is not None and result.final_loss is not None
    assert 0.0 <= result.val_accuracy <= 1.0
    assert result.elapsed_s >= 0
    assert result.backend == "torch_cpu"
    data = result.to_dict()
    assert data["device_id"] == "cpu"
    assert data["total_steps"] == 12


def test_run_training_demo_auto_selects_available_device():
    _require_torch()
    result = run_training_demo(epochs=1, steps_per_epoch=1, batch_size=16, verbose=False)
    report = probe_training_devices()
    assert result.device_id == report.selected_device
    assert result.to_dict()["torch_version"] == report.torch_version


def test_run_training_script_exports_device_and_restores_env(tmp_path, capsys, monkeypatch):
    _require_torch()
    monkeypatch.delenv("ANYNPU_TRAINING_DEVICE", raising=False)
    monkeypatch.delenv("ANYNPU_DEVICE", raising=False)
    monkeypatch.delenv("ANYNPU_TRAINING_BACKEND", raising=False)
    script = tmp_path / "train_script.py"
    script.write_text(
        "import os, sys\n"
        "import anynpu.training as t\n"
        "print('ENV=' + os.environ.get('ANYNPU_TRAINING_DEVICE', ''))\n"
        "print('BACKEND=' + os.environ.get('ANYNPU_TRAINING_BACKEND', ''))\n"
        "print('DEVICE=' + str(t.torch_device()))\n"
        "print('ARGS=' + '|'.join(sys.argv[1:]))\n"
    )
    code = run_training_script(str(script), ["--lr", "0.01"], requested_device="cpu")
    out = capsys.readouterr().out
    assert code == 0
    assert "ENV=cpu" in out
    assert "BACKEND=torch_cpu" in out
    assert "DEVICE=cpu" in out
    assert "ARGS=--lr|0.01" in out
    assert "AnyNPU training device: cpu" in out
    assert "Training script finished" in out
    import os

    assert os.environ.get("ANYNPU_TRAINING_DEVICE") is None


def test_run_training_script_propagates_exit_code(tmp_path, capsys):
    _require_torch()
    script = tmp_path / "fail.py"
    script.write_text("import sys\nprint('before exit')\nsys.exit(3)\n")
    code = run_training_script(str(script), requested_device="cpu")
    out = capsys.readouterr().out
    assert code == 3
    assert "before exit" in out
    assert "exit code 3" in out


def test_run_training_script_missing_file_raises(tmp_path):
    _require_torch()
    with pytest.raises(TrainingError):
        run_training_script(str(tmp_path / "nope.py"), requested_device="cpu")
