"""Provider availability and ranking rules across OS/vendor scenarios."""

from __future__ import annotations

import sys
import types

import pytest

from anynpu import runtime as runtime_mod
from anynpu.driver import NPUDriver
from anynpu.errors import ProviderNotFoundError
from anynpu.runtime import (
    all_provider_statuses,
    discover_runtime,
    provider_availability,
    rank_candidates,
)
from anynpu.providers import get_provider

from conftest import FakeDevice, FakeOrt, make_hardware, make_runtime


def _ids(plan):
    return [c.id for c in plan.candidates]


# -- Automatic ranking ------------------------------------------------------


def test_apple_silicon_prefers_coreml_then_cpu():
    hardware = make_hardware("Darwin", "arm64", ["apple"])
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["coreml", "cpu"]
    assert plan.candidates[0].hardware_match == "confirmed"
    assert plan.candidates[0].score == 96 + 30


def test_snapdragon_prefers_qnn_even_if_other_eps_exist():
    hardware = make_hardware("Windows", "arm64", ["qualcomm"])
    runtime = make_runtime(
        ["QNNExecutionProvider", "OpenVINOExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    )
    plan = rank_candidates(runtime, hardware)
    assert plan.candidates[0].id == "qnn"
    assert plan.candidates[0].hardware_match == "confirmed"
    assert plan.candidates[-1].id == "cpu"


def test_intel_prefers_openvino_over_foreign_npu():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["OpenVINOExecutionProvider", "QNNExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["openvino", "qnn", "cpu"]
    assert plan.candidates[0].hardware_match == "confirmed"
    assert plan.candidates[1].hardware_match == "other-npu"


def test_amd_prefers_vitisai():
    hardware = make_hardware("Windows", "amd64", ["amd"])
    runtime = make_runtime(["VitisAIExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["vitisai", "cpu"]
    assert plan.candidates[0].hardware_match == "confirmed"


def test_inferred_hardware_gets_smaller_bonus():
    hardware = make_hardware("Windows", "amd64", ["intel"], confidence="inferred")
    runtime = make_runtime(["OpenVINOExecutionProvider", "QNNExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert plan.candidates[0].id == "openvino"
    assert plan.candidates[0].hardware_match == "inferred"
    assert plan.candidates[0].score == 92 + 12


def test_no_npu_detected_still_tries_available_npu_ep():
    hardware = make_hardware("Linux", "x86_64", [])
    runtime = make_runtime(["QNNExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert plan.candidates[0].id == "qnn"
    assert plan.candidates[0].hardware_match == "no-npu-detected"


def test_foreign_npu_ranks_below_gpu_fallback():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["QNNExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["cuda", "qnn", "cpu"]


def test_gpu_fallback_used_when_no_npu_ep_available():
    hardware = make_hardware("Linux", "x86_64", ["intel"])
    runtime = make_runtime(["CUDAExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["cuda", "cpu"]


def test_priority_breaks_ties_between_gpus():
    runtime = make_runtime(
        ["DirectMLExecutionProvider", "CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    )
    hardware = make_hardware("Windows", "amd64", [])
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["cuda", "rocm", "directml", "cpu"]


def test_android_nnapi_is_available_with_npu_bonus():
    hardware = make_hardware("Android", "aarch64", ["qualcomm"], confidence="inferred")
    runtime = make_runtime(["NNAPIExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware)
    assert plan.candidates[0].id == "nnapi"
    assert plan.candidates[0].hardware_match == "inferred"
    assert plan.candidates[0].score == 60 + 12


# -- Explicit requests, fallback and strict mode ----------------------------


def test_requested_provider_comes_first_with_fallback_chain():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["CoreMLExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="cpu", allow_fallback=True)
    assert _ids(plan) == ["cpu", "openvino", "coreml"]
    assert plan.requested == "cpu"


def test_requested_provider_without_fallback_only_uses_it():
    hardware = make_hardware("Darwin", "arm64", ["apple"])
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="coreml", allow_fallback=False)
    assert _ids(plan) == ["coreml"]


def test_alias_request_resolves():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["OpenVINOExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="intel")
    assert plan.requested == "openvino"
    assert plan.candidates[0].id == "openvino"


def test_requested_unavailable_falls_back_when_allowed():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="openvino", allow_fallback=True)
    assert plan.requested == "openvino"
    assert _ids(plan) == ["cpu"]
    assert len(plan.skipped) == 1 and plan.skipped[0].provider_id == "openvino"
    assert "not installed" in plan.skipped[0].reason.lower() or "not included" in plan.skipped[0].reason.lower()


def test_requested_unavailable_without_fallback_has_no_candidates():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="openvino", allow_fallback=False)
    assert plan.candidates == []
    assert plan.skipped[0].provider_id == "openvino"


def test_unknown_provider_raises():
    runtime = make_runtime(["CPUExecutionProvider"])
    hardware = make_hardware()
    with pytest.raises(ProviderNotFoundError) as info:
        rank_candidates(runtime, hardware, requested="does-not-exist")
    assert "Unknown provider" in str(info.value)
    assert "coreml" in str(info.value)


def test_strict_npu_only_returns_npu_tier():
    hardware = make_hardware("Darwin", "arm64", ["apple"])
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, strict_npu=True)
    assert _ids(plan) == ["coreml"]


def test_strict_npu_without_any_npu_provider_is_empty():
    hardware = make_hardware("Linux", "x86_64", [])
    runtime = make_runtime(["CUDAExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, strict_npu=True)
    assert plan.candidates == []


def test_strict_npu_ignores_non_npu_request_when_fallback_allowed():
    hardware = make_hardware("Darwin", "arm64", ["apple"])
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="cpu", strict_npu=True, allow_fallback=True)
    assert plan.requested is None
    assert _ids(plan) == ["coreml"]
    assert any("not an NPU" in note for note in plan.notes)


def test_strict_npu_with_non_npu_request_and_no_fallback_is_empty():
    hardware = make_hardware("Darwin", "arm64", ["apple"])
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, requested="cpu", strict_npu=True, allow_fallback=False)
    assert plan.candidates == []
    assert plan.notes


def test_exclude_removes_provider():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["OpenVINOExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, exclude=["openvino"])
    assert _ids(plan) == ["cuda", "cpu"]


def test_no_fallback_auto_limits_to_top_candidate():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    runtime = make_runtime(["OpenVINOExecutionProvider", "CPUExecutionProvider"])
    plan = rank_candidates(runtime, hardware, allow_fallback=False)
    assert _ids(plan) == ["openvino"]


# -- OpenVINO plugin and legacy paths --------------------------------------


def test_openvino_plugin_with_npu_device_is_available_and_top():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    plugin_devices = [
        FakeDevice("OpenVINOExecutionProvider", "NPU"),
        FakeDevice("OpenVINOExecutionProvider", "CPU"),
        FakeDevice("OpenVINOExecutionProvider", "GPU"),
    ]
    runtime = make_runtime(["CPUExecutionProvider"], plugin_devices=plugin_devices)
    avail = provider_availability(runtime, get_provider("openvino"), hardware)
    assert avail.available
    assert avail.mode == "openvino_plugin"
    assert avail.devices == ["NPU"]
    plan = rank_candidates(runtime, hardware)
    assert plan.candidates[0].id == "openvino"
    assert plan.candidates[0].score == 92 + 30 + 25


def test_openvino_plugin_enumerating_no_npu_is_unavailable():
    hardware = make_hardware("Windows", "amd64", ["intel"])
    plugin_devices = [
        FakeDevice("OpenVINOExecutionProvider", "CPU"),
        FakeDevice("OpenVINOExecutionProvider", "GPU.0"),
    ]
    runtime = make_runtime(["CPUExecutionProvider"], plugin_devices=plugin_devices)
    avail = provider_availability(runtime, get_provider("openvino"), hardware)
    assert not avail.available
    assert avail.mode == "openvino_plugin"
    assert "no NPU" in avail.reason
    assert "CPU, GPU.0" in avail.reason
    plan = rank_candidates(runtime, hardware)
    assert _ids(plan) == ["cpu"]


def test_openvino_legacy_ep_available_without_plugin():
    hardware = make_hardware("Linux", "x86_64", ["intel"])
    runtime = make_runtime(["OpenVINOExecutionProvider", "CPUExecutionProvider"])
    avail = provider_availability(runtime, get_provider("openvino"), hardware)
    assert avail.available
    assert avail.mode == "openvino_legacy"
    assert avail.devices == ["NPU"]


def test_openvino_plugin_enumerated_npu_without_hardware_detection_still_ranks_above_gpu():
    hardware = make_hardware("Linux", "x86_64", [])
    plugin_devices = [FakeDevice("OpenVINOExecutionProvider", "NPU")]
    runtime = make_runtime(["CUDAExecutionProvider", "CPUExecutionProvider"], plugin_devices=plugin_devices)
    plan = rank_candidates(runtime, hardware)
    assert plan.candidates[0].id == "openvino"
    assert plan.candidates[0].score >= 92


def test_discover_runtime_registers_openvino_plugin(monkeypatch):
    class PluginOrt(FakeOrt):
        def __init__(self):
            super().__init__(eps=["CPUExecutionProvider"])
            self.registered = []
            self.devices = [FakeDevice("OpenVINOExecutionProvider", "NPU"), FakeDevice("OpenVINOExecutionProvider", "CPU")]

        def register_execution_provider_library(self, name, path):
            self.registered.append((name, path))

        def get_ep_devices(self):
            return list(self.devices)

    fake_pkg = types.ModuleType("onnxruntime_ep_openvino")
    fake_pkg.get_library_path = lambda: "/fake/libonnxruntime_providers_openvino_plugin.so"
    fake_pkg.get_ep_name = lambda: "OpenVINOExecutionProvider"
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_openvino", fake_pkg)
    monkeypatch.setattr(runtime_mod, "_openvino_registered", False)
    monkeypatch.setattr(runtime_mod, "_openvino_register_error", "")
    try:
        ort = PluginOrt()
        info = discover_runtime(ort=ort)
        assert ort.registered and ort.registered[0][1].endswith("openvino_plugin.so")
        assert info.openvino_plugin_devices == ["NPU", "CPU"]
        assert "OpenVINOExecutionProvider" in info.available_eps
        assert info.plugin_devices["OpenVINOExecutionProvider"][0].ep_metadata["ov_device"] == "NPU"
        hardware = make_hardware("Windows", "amd64", ["intel"])
        avail = provider_availability(info, get_provider("openvino"), hardware)
        assert avail.available and avail.mode == "openvino_plugin"
    finally:
        # Reset the process-global registration flag for other tests.
        monkeypatch.setattr(runtime_mod, "_openvino_registered", False)


def test_discover_runtime_without_ort_reports_unavailable():
    info = discover_runtime(ort=None)
    # On machines without onnxruntime this returns available=False; on this
    # machine it returns a valid snapshot. Either way nothing should crash.
    if not info.ort_available:
        hardware = make_hardware("Linux", "x86_64", [])
        avail = provider_availability(info, get_provider("cpu"), hardware)
        assert not avail.available
        assert "not installed" in avail.reason


# -- Status table / driver integration --------------------------------------


def test_all_provider_statuses_lists_available_first():
    hardware = make_hardware("Darwin", "arm64", ["apple"])
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    rows = all_provider_statuses(runtime, hardware)
    available = [r["spec"].id for r in rows if r["availability"].available]
    assert available == ["coreml", "cpu"]
    assert rows[0]["spec"].id == "coreml"


def test_driver_uses_injected_hardware_and_runtime():
    hardware = make_hardware("Windows", "arm64", ["qualcomm"])
    runtime = make_runtime(["QNNExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=hardware, runtime=runtime)
    assert driver.recommended().id == "qnn"
    assert driver.availability("qualcomm").available
    assert driver.availability("intel").available is False
