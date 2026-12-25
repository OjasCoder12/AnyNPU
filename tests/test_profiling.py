"""Execution profiling and explicit execution-state attribution tests.

Synthetic trace tests use hand-built events (simulated providers). The real
ORT test is clearly separated and requires ONNX Runtime on this machine.
"""

from __future__ import annotations

import json

import pytest

from anynpu.driver import NPUDriver
from anynpu.errors import ProfilingError
from anynpu.profiling import (
    classify_execution_state,
    parse_ort_profile,
    profile_provider_execution,
)


def _node_event(op_name, provider, node_index, dur_us=10):
    return {
        "cat": "Node",
        "name": f"{op_name}_kernel_time",
        "dur": dur_us,
        "args": {"op_name": op_name, "provider": provider, "node_index": str(node_index)},
    }


# -- synthetic (simulated) trace classification ---------------------------------


def test_classify_execution_state_explicit_states():
    assert (
        classify_execution_state("npu", "qnn", "QNNExecutionProvider", {"QNNExecutionProvider": 8})
        == "NPU_FULL"
    )
    assert (
        classify_execution_state("gpu", "cuda", "CUDAExecutionProvider", {"CUDAExecutionProvider": 4})
        == "GPU_FULL"
    )
    assert (
        classify_execution_state("cpu", "cpu", "CPUExecutionProvider", {"CPUExecutionProvider": 4})
        == "CPU_FULL"
    )
    assert (
        classify_execution_state(
            "npu", "qnn", "QNNExecutionProvider",
            {"QNNExecutionProvider": 5, "CPUExecutionProvider": 3},
        )
        == "HYBRID"
    )
    assert (
        classify_execution_state("npu", "qnn", "QNNExecutionProvider", {"CPUExecutionProvider": 5})
        == "FALLBACK"
    )
    assert classify_execution_state("npu", "qnn", "QNNExecutionProvider", {}) == "UNKNOWN"


def test_parse_ort_profile_detects_hybrid_and_cpu_fallback():
    events = [
        {"cat": "Session", "name": "session_initialization", "dur": 4000, "args": {}},
        {"cat": "Session", "name": "model_run", "dur": 900, "args": {}},
        {"cat": "DataTransfer", "name": "MemcpyHtoD", "dur": 250, "args": {}},
        _node_event("Gemm", "QNNExecutionProvider", 0, 300),
        _node_event("Relu", "QNNExecutionProvider", 1, 100),
        _node_event("Softmax", "CPUExecutionProvider", 2, 50),
        _node_event("Gemm", "QNNExecutionProvider", 0, 30),  # repeat execution
    ]
    profile = parse_ort_profile(
        events,
        target_tier="npu",
        target_provider_id="qnn",
        target_ep="QNNExecutionProvider",
        provider_name="Qualcomm NPU",
    )
    assert profile.attribution_available is True
    assert profile.execution_state == "HYBRID"
    assert profile.unique_nodes == 3
    assert profile.node_executions == 4
    assert profile.nodes_by_provider == {
        "QNNExecutionProvider": 2,
        "CPUExecutionProvider": 1,
    }
    assert profile.target_nodes == 2 and profile.cpu_nodes == 1
    assert profile.cpu_fallback is True
    assert profile.fallback_to_other_accelerator is False
    assert profile.partition_count == 2  # QNN,QNN,CPU -> 2 partitions
    assert profile.target_coverage_percent == pytest.approx(66.666, abs=0.1)
    assert profile.backend_init_ms == pytest.approx(4.0)
    assert profile.model_run_ms == pytest.approx(0.9)
    assert profile.transfer_overhead_ms == pytest.approx(0.25)
    assert profile.transfer_event_count == 1
    ops = {item["op_name"]: item for item in profile.operations}
    assert ops["Gemm"]["executions"] == 2
    assert ops["Gemm"]["total_ms"] == pytest.approx(0.33)
    assert ops["Softmax"]["provider"] == "CPUExecutionProvider"
    assert profile.verified_ops == ["Gemm", "Relu", "Softmax"]


def test_parse_ort_profile_all_npu_without_provider_attribution_is_unknown():
    events = [
        {
            "cat": "Node",
            "name": "Gemm_kernel_time",
            "dur": 100,
            "args": {"op_name": "Gemm", "node_index": "0"},
        }
    ]
    no_provider = parse_ort_profile(
        events,
        target_tier="npu",
        target_provider_id="qnn",
        target_ep="QNNExecutionProvider",
    )
    assert no_provider.attribution_available is False
    assert no_provider.execution_state == "UNKNOWN"
    assert any("UNKNOWN" in note for note in no_provider.notes)

    empty = parse_ort_profile([], target_tier="npu", target_provider_id="qnn", target_ep="X")
    assert empty.execution_state == "UNKNOWN"
    assert empty.unique_nodes == 0


def test_parse_ort_profile_selected_npu_with_zero_npu_nodes_is_fallback():
    events = [_node_event("Gemm", "CPUExecutionProvider", 0, 100)]
    profile = parse_ort_profile(
        events,
        target_tier="npu",
        target_provider_id="qnn",
        target_ep="QNNExecutionProvider",
        requested_provider="qnn",
        requested_provider_matched=False,
    )
    assert profile.execution_state == "FALLBACK"
    assert profile.cpu_fallback is True
    assert any("requested provider" in note for note in profile.notes)


def test_profile_requires_end_profiling_session(tmp_path, monkeypatch):
    class NoProfileSession:
        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

        def run(self, *_args, **_kwargs):
            return []

    class FakeBundle:
        session = NoProfileSession()
        provider_id = "cpu"
        provider_name = "CPU"
        tier = "cpu"
        ep_name = "CPUExecutionProvider"
        ep_used = ["CPUExecutionProvider"]
        load_ms = 0.0

    driver = NPUDriver()
    monkeypatch.setattr(driver, "create_session", lambda *a, **k: FakeBundle())
    with pytest.raises(ProfilingError) as info:
        profile_provider_execution(driver, "model.onnx")
    assert "end_profiling" in str(info.value)


# -- REAL ONNX Runtime CPU profiling -------------------------------------------


def _require_ort():
    ort = pytest.importorskip("onnxruntime")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CPU EP is not available")
    return ort


def test_real_ort_cpu_profile_attributes_operations(tmp_path, tiny_model):
    _require_ort()
    driver = NPUDriver()
    trace_path = tmp_path / "profile.json"
    profile = profile_provider_execution(
        driver,
        tiny_model,
        provider="cpu",
        runs=2,
        warmup=1,
        output_path=trace_path,
    )
    assert profile.execution_state == "CPU_FULL"
    assert profile.attribution_available is True
    assert profile.unique_nodes > 0
    assert profile.node_executions == profile.unique_nodes * 3  # 1 warmup + 2 runs
    assert profile.nodes_by_provider.get("CPUExecutionProvider") == profile.unique_nodes
    assert profile.cpu_fallback is False
    assert profile.target_coverage_percent == 100.0
    assert profile.operations
    assert profile.verified_ops
    assert profile.backend_init_ms is not None and profile.backend_init_ms >= 0
    assert profile.session_load_ms is not None and profile.session_load_ms >= 0
    assert trace_path.is_file()
    raw = json.loads(trace_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list) and raw
    assert profile.trace_path == str(trace_path)
    as_json = json.dumps(profile.to_dict())
    assert "CPU_FULL" in as_json

    # Driver shortcut and CLI expose the same profile.
    direct = driver.profile(tiny_model, provider="cpu", runs=1, warmup=0)
    assert direct.execution_state == "CPU_FULL"


def test_cli_profile_json_and_text(capsys, tiny_model):
    _require_ort()
    from anynpu.cli import main

    code = main(["profile", tiny_model, "--provider", "cpu", "--runs", "1", "--warmup", "0", "--json"])
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["execution_state"] == "CPU_FULL"
    assert payload["provider_id"] == "cpu"
    assert payload["operations"]

    code = main(["profile", tiny_model, "--provider", "cpu", "--runs", "1", "--warmup", "0"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Profile:" in out
    assert "state: CPU_FULL" in out
    assert "Provider" in out
