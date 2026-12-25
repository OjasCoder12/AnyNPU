"""Doctor report construction and text rendering."""

from __future__ import annotations

import json

from anynpu.doctor import build_doctor_report, render_doctor_text
from anynpu.driver import NPUDriver
from anynpu.models import CPU, NPU

from conftest import make_hardware, make_runtime


def test_doctor_report_with_npu_ep_recommends_it():
    runtime = make_runtime(["OpenVINOExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    report = build_doctor_report(driver, include_training=False)
    assert report["recommended_provider"]["provider_id"] == "openvino"
    assert report["recommended_provider"]["tier"] == NPU
    rows = {row["id"]: row for row in report["providers"]}
    assert rows["openvino"]["available"] is True
    assert rows["openvino"]["tier"] == NPU
    assert rows["qnn"]["available"] is False
    assert rows["qnn"]["install_hint"]
    # JSON serializable.
    encoded = json.dumps(report)
    assert "recommended_provider" in encoded

    text = render_doctor_text(report)
    assert "AnyNPU doctor" in text
    assert "NPU HARDWARE" in text
    assert "EXECUTION PROVIDERS" in text
    assert "RECOMMENDED FOR INFERENCE" in text
    assert "openvino" in text
    assert "READY" in text
    assert "HOW TO ENABLE THE NPU" in text
    assert "qnn:" in text


def test_doctor_report_without_usable_npu_explains_gap():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["intel"]), runtime=runtime)
    report = build_doctor_report(driver, include_training=False)
    assert report["recommended_provider"]["provider_id"] == "cpu"
    assert report["recommended_provider"]["tier"] == CPU
    text = render_doctor_text(report)
    assert "no usable execution provider yet" in text
    assert "onnxruntime-ep-openvino" in text
    assert "coreml" in text  # listed as an NPU provider that is not installed


def test_doctor_report_no_npu_hardware():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    report = build_doctor_report(driver, include_training=False)
    assert report["hardware"]["npus"] == []
    assert report["recommended_provider"]["provider_id"] == "cpu"
    text = render_doctor_text(report)
    assert "No NPU detected." in text


def test_doctor_report_with_training_section():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    report = build_doctor_report(driver, include_training=True)
    assert "training" in report
    training = report["training"]
    assert "torch_available" in training
    if training.get("torch_available"):
        text = render_doctor_text(report)
        assert "TRAINING" in text
        assert "PyTorch" in text
    else:
        text = render_doctor_text(report)
        assert "PyTorch is not installed" in text
