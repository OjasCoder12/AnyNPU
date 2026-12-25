"""Benchmarking, parity verification and auto-tuning cache behaviour."""

from __future__ import annotations

import json

import pytest

from anynpu.driver import NPUDriver
from anynpu.errors import NoProviderAvailableError, ProviderUnavailableError
from anynpu.tuning import (
    benchmark_model,
    clear_tuning_cache,
    load_tuning_cache,
    lookup_tuned_provider,
    tune_model,
    tuning_key,
)

from conftest import FakeOrt, make_hardware, make_runtime


def _driver(tmp_path, eps, hardware, **ort_kwargs):
    model = tmp_path / "model.onnx"
    if not model.exists():
        model.write_bytes(b"fake onnx")
    ort = FakeOrt(eps=eps, **ort_kwargs)
    runtime = make_runtime(eps, ort=ort)
    return NPUDriver(hardware=hardware, runtime=runtime), str(model)


def test_benchmark_model_reports_all_candidates_and_cpu_baseline(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Linux", "x86_64", []),
    )
    results = benchmark_model(driver, model, runs=1, warmup=0)
    assert [r.provider_id for r in results] == ["cuda", "cpu"]
    assert all(r.ok for r in results)
    assert all(r.parity and r.parity.ok for r in results)


def test_benchmark_model_explicit_provider_plus_cpu_baseline(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
    )
    results = benchmark_model(driver, model, provider="qnn", runs=1, warmup=0)
    assert [r.provider_id for r in results] == ["qnn", "cpu"]


def test_benchmark_model_unavailable_provider_raises():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    with pytest.raises(ProviderUnavailableError) as info:
        benchmark_model(driver, "model.onnx", provider="intel")
    assert "not available" in str(info.value)
    assert "onnxruntime-ep-openvino" in str(info.value)


def test_benchmark_model_strict_npu_without_npu_raises(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Linux", "x86_64", []),
    )
    with pytest.raises(NoProviderAvailableError):
        benchmark_model(driver, model, strict_npu=True, runs=1, warmup=0)


def test_tune_picks_fastest_eligible_provider_over_priority(tmp_path):
    # Auto priority would pick qnn, but CUDA is faster (CPU is slow on purpose).
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
        delay_by_ep={"CPUExecutionProvider": 0.002, "QNNExecutionProvider": 0.001, "CUDAExecutionProvider": 0.0},
    )
    outcome = tune_model(driver, model, runs=2, warmup=0, cache_path=tmp_path / "tuning.json")
    eligible = [r for r in outcome.results if r.ok and r.parity and r.parity.ok]
    fastest = min(eligible, key=lambda r: r.mean_ms)
    assert outcome.selected_provider_id == fastest.provider_id
    assert fastest.provider_id in ("cuda", "qnn") or outcome.selected_provider_id == "cuda"
    assert [r.provider_id for r in outcome.results if r.selected] == [outcome.selected_provider_id]
    assert outcome.cache_written
    assert outcome.cache_path == tmp_path / "tuning.json"
    assert outcome.speedup_vs_cpu is not None and outcome.speedup_vs_cpu > 1.0


def test_tune_rejects_fast_but_wrong_outputs(tmp_path):
    # QNN is fastest but produces wrong outputs, so CPU must win.
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
        wrong_eps=["QNNExecutionProvider"],
        delay_by_ep={"CPUExecutionProvider": 0.001},
    )
    outcome = tune_model(driver, model, runs=2, warmup=0, cache_path=tmp_path / "tuning.json")
    by_id = {r.provider_id: r for r in outcome.results}
    assert by_id["qnn"].ok and by_id["qnn"].parity is not None and not by_id["qnn"].parity.ok
    assert by_id["cpu"].ok and by_id["cpu"].parity.ok
    assert outcome.selected_provider_id == "cpu"
    assert outcome.selected is not None and outcome.selected.provider_id == "cpu"


def test_tune_explicit_wrong_provider_selects_none_and_does_not_cache(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
        wrong_eps=["QNNExecutionProvider"],
    )
    cache = tmp_path / "tuning.json"
    outcome = tune_model(driver, model, provider="qnn", runs=1, warmup=0, cache_path=cache)
    assert [r.provider_id for r in outcome.results] == ["qnn", "cpu"]
    assert outcome.selected_provider_id is None
    assert outcome.selected is None
    assert not outcome.cache_written
    assert not cache.exists()


def test_tune_explicit_npu_selected_and_cached(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
        delay_by_ep={"CPUExecutionProvider": 0.002},
    )
    cache = tmp_path / "tuning.json"
    outcome = tune_model(driver, model, provider="qualcomm", runs=2, warmup=0, cache_path=cache)
    assert outcome.selected_provider_id == "qnn"
    assert outcome.speedup_vs_cpu is not None and outcome.speedup_vs_cpu > 1.0
    assert cache.exists()
    assert lookup_tuned_provider(driver, model, mode="latency", cache_path=cache) == "qnn"


def test_lookup_respects_mode_and_platform(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
    )
    cache = tmp_path / "tuning.json"
    outcome = tune_model(driver, model, runs=1, warmup=0, cache_path=cache)
    assert outcome.selected_provider_id is not None
    assert lookup_tuned_provider(driver, model, mode="latency", cache_path=cache) == outcome.selected_provider_id
    assert lookup_tuned_provider(driver, model, mode="throughput", cache_path=cache) is None
    other_platform = NPUDriver(
        hardware=make_hardware("Linux", "x86_64", ["qualcomm"]),
        runtime=driver.runtime,
    )
    assert lookup_tuned_provider(other_platform, model, mode="latency", cache_path=cache) is None
    assert tuning_key(driver, "abc", "latency") != tuning_key(driver, "abc", "throughput")


def test_lookup_ignores_unknown_or_unavailable_provider(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        make_hardware("Windows", "arm64", ["qualcomm"]),
    )
    cache = tmp_path / "tuning.json"
    key = tuning_key(driver, __import__("anynpu.utils", fromlist=["model_fingerprint"]).model_fingerprint(model), "latency")
    cache.write_text(json.dumps({"version": 1, "entries": {key: {"provider_id": "ghost"}}}))
    assert lookup_tuned_provider(driver, model, cache_path=cache) is None
    # Provider exists but is unavailable in this runtime (CPU-only).
    runtime2 = make_runtime(["CPUExecutionProvider"])
    driver2 = NPUDriver(hardware=driver.hardware, runtime=runtime2)
    cache.write_text(json.dumps({"version": 1, "entries": {key: {"provider_id": "qnn"}}}))
    assert lookup_tuned_provider(driver2, model, cache_path=cache) is None


def test_tune_recovers_from_corrupt_cache_file(tmp_path):
    driver, model = _driver(
        tmp_path,
        ["CPUExecutionProvider"],
        make_hardware(),
    )
    cache = tmp_path / "tuning.json"
    cache.write_text("{not valid json")
    outcome = tune_model(driver, model, runs=1, warmup=0, cache_path=cache)
    assert outcome.selected_provider_id == "cpu"
    assert outcome.cache_written
    data = json.loads(cache.read_text())
    assert data["version"] == 1
    assert outcome.key in data["entries"]
    assert load_tuning_cache(cache)["entries"][outcome.key]["provider_id"] == "cpu"


def test_clear_tuning_cache(tmp_path):
    cache = tmp_path / "tuning.json"
    cache.write_text(json.dumps({"version": 1, "entries": {}}))
    clear_tuning_cache(cache)
    assert not cache.exists()
    clear_tuning_cache(cache)  # idempotent


def test_tuning_strict_npu_without_npu_provider_raises():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    with pytest.raises(NoProviderAvailableError):
        tune_model(driver, "whatever.onnx", strict_npu=True)


def test_tuning_strict_npu_rejects_non_npu_provider():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    with pytest.raises(ProviderUnavailableError) as info:
        tune_model(driver, "whatever.onnx", provider="cpu", strict_npu=True)
    assert "strict NPU" in str(info.value)
    with pytest.raises(ProviderUnavailableError):
        benchmark_model(driver, "whatever.onnx", provider="cuda", strict_npu=True)


def test_real_ort_tune_smoke_with_auto_selection(tmp_path, tiny_model):
    pytest.importorskip("onnxruntime")
    driver = NPUDriver()
    cache = tmp_path / "tuning.json"
    outcome = tune_model(driver, tiny_model, runs=2, warmup=1, cache_path=cache)
    assert outcome.selected_provider_id is not None
    assert cache.exists()
    ids = [r.provider_id for r in outcome.results]
    assert "cpu" in ids
    assert outcome.selected_provider_id in ids
    assert lookup_tuned_provider(driver, tiny_model, mode="latency", cache_path=cache) == outcome.selected_provider_id
    entry = load_tuning_cache(cache)["entries"][outcome.key]
    assert entry["provider_id"] == outcome.selected_provider_id
    assert entry["anynpu_version"]
