"""Workload-aware benchmarking, confidence-based selection and cache invalidation."""

from __future__ import annotations

import json

import pytest

from anynpu.driver import NPUDriver
from anynpu.models import BenchmarkResult, ParityResult
from anynpu.tuning import (
    _select_with_confidence,
    benchmark_model,
    load_tuning_cache,
    lookup_tuned_provider,
    tune_model,
    tuning_key,
)
from anynpu.workload import (
    WorkloadDimensions,
    build_workload_dimensions,
    detect_model_architecture,
    detect_power_state,
    detect_quantization,
    driver_system_fingerprint,
)

from conftest import FakeOrt, make_hardware, make_runtime


def _driver(tmp_path, eps=("QNNExecutionProvider", "CPUExecutionProvider"), **ort_kwargs):
    model = tmp_path / "model.onnx"
    if not model.exists():
        model.write_bytes(b"fake onnx")
    ort = FakeOrt(eps=eps, **ort_kwargs)
    runtime = make_runtime(eps, ort=ort)
    return NPUDriver(
        hardware=make_hardware("Windows", "arm64", ["qualcomm"]),
        runtime=runtime,
    ), str(model)


@pytest.fixture(autouse=True)
def _stable_power_and_versions(monkeypatch):
    monkeypatch.setenv("ANYNPU_POWER_STATE", "ac")
    monkeypatch.delenv("ANYNPU_DRIVER_VERSION", raising=False)
    monkeypatch.delenv("ANYNPU_FIRMWARE_VERSION", raising=False)
    detect_power_state.cache_clear()
    yield
    detect_power_state.cache_clear()


def test_workload_dimensions_and_system_fingerprint_are_honest(tmp_path, monkeypatch):
    driver, model = _driver(tmp_path)
    fingerprint = driver_system_fingerprint(driver)
    assert fingerprint["power_state"] == "ac"
    assert "Windows".lower() in fingerprint["hardware_model"].lower() or "arm64" in fingerprint["hardware_model"]
    assert "ort=" in fingerprint["runtime_versions"]
    assert fingerprint["driver_version"] == "unknown"
    assert fingerprint["firmware_version"] == "unknown"

    monkeypatch.setenv("ANYNPU_DRIVER_VERSION", "7.1.2")
    monkeypatch.setenv("ANYNPU_FIRMWARE_VERSION", "fw-9")
    fingerprint2 = driver_system_fingerprint(driver)
    assert fingerprint2["driver_version"] == "7.1.2"
    assert fingerprint2["firmware_version"] == "fw-9"

    # Architecture from bundle manifest / HF config, never fabricated for generic files.
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "anynpu.json").write_text(
        json.dumps(
            {
                "format": "anynpu-model-bundle-v1",
                "name": "b",
                "framework": "onnx",
                "model": "model.onnx",
                "architecture": "llama",
            }
        )
    )
    (bundle_dir / "model.onnx").write_bytes(b"fake")
    assert detect_model_architecture(bundle_dir) == "llama"
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]})
    )
    assert detect_model_architecture(hf_dir) == "qwen2:Qwen2ForCausalLM"
    assert detect_model_architecture(model) == "onnx-generic"  # no metadata available
    assert detect_quantization(model) == "unknown"

    dimensions = build_workload_dimensions(
        driver,
        bundle_dir,
        batch_size=8,
        input_sequence_length=128,
        output_sequence_length=64,
        dtype="fp32",
        quantization="none",
        concurrency=2,
    )
    payload = dimensions.to_dict()
    assert payload["batch_size"] == "8"
    assert payload["input_sequence_length"] == "128"
    assert payload["output_sequence_length"] == "64"
    assert payload["dtype"] == "fp32"
    assert payload["quantization"] == "none"
    assert payload["concurrency"] == 2
    assert "arch=llama" in dimensions.cache_key("latency")
    assert WorkloadDimensions.from_dict(payload) == dimensions
    assert dimensions.cache_key("latency") != dimensions.cache_key("throughput")


def test_workload_key_invalidates_on_hardware_runtime_and_shape_changes(tmp_path, monkeypatch):
    driver, model = _driver(tmp_path)
    workload = build_workload_dimensions(driver, model, batch_size=4)
    key = tuning_key(driver, workload.model_hash, "latency", workload=workload)
    assert "bs=4" in key and "conc=1" in key and "pwr=ac" in key
    changed_batch = build_workload_dimensions(driver, model, batch_size=8)
    assert key != changed_batch.cache_key("latency")
    changed_driver = NPUDriver(
        hardware=make_hardware("Linux", "x86_64", []), runtime=driver.runtime
    )
    changed_hw = build_workload_dimensions(changed_driver, model, batch_size=4)
    assert key != changed_hw.cache_key("latency")
    monkeypatch.setenv("ANYNPU_DRIVER_VERSION", "2.0")
    changed_driver_version = build_workload_dimensions(driver, model, batch_size=4)
    assert key != changed_driver_version.cache_key("latency")
    monkeypatch.setenv("ANYNPU_DRIVER_VERSION", "")
    monkeypatch.setenv("ANYNPU_POWER_STATE", "battery")
    detect_power_state.cache_clear()
    battery = build_workload_dimensions(driver, model, batch_size=4)
    assert key != battery.cache_key("latency")


def test_benchmark_collects_repeated_trials_and_workload_metrics(tmp_path):
    driver, model = _driver(
        tmp_path,
        delay_by_ep={"CPUExecutionProvider": 0.001, "QNNExecutionProvider": 0.0},
    )
    results = benchmark_model(
        driver, model, runs=1, warmup=0, trials=4, batch_size=2, concurrency=1
    )
    by_id = {result.provider_id: result for result in results}
    qnn = by_id["qnn"]
    data = qnn.to_dict()
    assert qnn.trials == 4
    assert len(qnn.trial_medians_ms) == 4
    assert len(qnn.samples_ms) == 4
    assert data["trials"] == 4
    assert data["cold_start_ms"] is not None
    assert data["workload"]["batch_size"] == "2"
    assert data["power_state"] == "ac"
    assert data["median_ci_low_ms"] is not None and data["median_ci_high_ms"] is not None
    assert data["execution_verified"] is False
    assert data["execution_state"] is None  # not inferred from availability
    assert "measured" not in data["workload"]


def _result(provider_id, samples, parity_ok=True):
    result = BenchmarkResult(
        provider_id=provider_id,
        provider_name=provider_id,
        tier="cpu" if provider_id == "cpu" else "npu",
        mean_ms=sum(samples) / len(samples),
        median_ms=sorted(samples)[len(samples) // 2],
        samples_ms=list(samples),
        runs=len(samples),
        trials=1,
        parity=ParityResult(ok=parity_ok),
    )
    return result


def test_confidence_selection_rules():
    driver = NPUDriver()
    cpu = _result("cpu", [10.0, 10.2, 9.8, 10.1, 9.9])
    faster = _result("qnn", [2.0, 2.1, 1.9, 2.05, 1.95])
    selected, selection = _select_with_confidence(
        driver, [faster, cpu], ["qnn", "cpu"], min_improvement=0.05
    )
    assert selected is faster
    assert selection["method"] == "confidence_bootstrap_significant"
    assert selection["confidence"]["qnn"]["significant"] is True
    assert selection["execution_verified"] is False

    # Noisy overlapping samples keep the CPU baseline.
    noisy = _result("qnn", [9.9, 10.6, 10.2, 9.7, 10.1])
    selected, selection = _select_with_confidence(
        driver, [noisy, cpu], ["qnn", "cpu"], min_improvement=0.05
    )
    assert selected is cpu
    assert selection["method"] == "fallback_cpu_no_significant_improvement"

    # Single sample cannot justify switching to an accelerator.
    single_cpu = _result("cpu", [10.0])
    single_npu = _result("qnn", [1.0])
    selected, selection = _select_with_confidence(
        driver, [single_npu, single_cpu], ["qnn", "cpu"], min_improvement=0.05
    )
    assert selected is single_cpu
    assert selection["confidence"]["qnn"]["significant"] is False
    assert "fewer than two samples" in selection["confidence"]["qnn"]["reason"]

    # Explicit-only provider primary is selected when no CPU is selectable.
    selected, selection = _select_with_confidence(
        driver, [single_npu, single_cpu], ["qnn"], min_improvement=0.05
    )
    assert selected is single_npu
    assert selection["method"] == "only_eligible_primary"

    selected, selection = _select_with_confidence(
        driver, [noisy, cpu], ["qnn", "cpu"], min_improvement=0.05
    )
    # If parity fails, nothing is selected.
    bad = _result("qnn", [1.0, 1.0], parity_ok=False)
    selected, selection = _select_with_confidence(
        driver, [bad], ["qnn"], min_improvement=0.05
    )
    assert selected is None and selection["method"] == "none"


def test_tune_uses_confidence_and_caches_workload_profile(tmp_path, monkeypatch):
    driver, model = _driver(
        tmp_path,
        delay_by_ep={"CPUExecutionProvider": 0.002, "QNNExecutionProvider": 0.0},
    )
    cache = tmp_path / "tuning.json"
    outcome = tune_model(
        driver,
        model,
        runs=1,
        warmup=0,
        trials=4,
        cache_path=cache,
        batch_size=2,
        min_improvement=0.05,
    )
    assert outcome.selected_provider_id == "qnn"
    assert outcome.selection["method"] == "confidence_bootstrap_significant"
    assert outcome.workload["batch_size"] == "2"
    assert outcome.trials == 4
    assert outcome.execution_verified is False
    data = json.loads(cache.read_text())
    assert data["version"] == 1
    entry = data["entries"][outcome.key]
    assert entry["workload"]["batch_size"] == "2"
    assert entry["selection"]["method"] == "confidence_bootstrap_significant"
    assert entry["trials"] == 4
    assert "system_fingerprint" in entry and "measured_workload" in entry
    assert set(entry["measured_workload"].keys()) >= {"batch_size", "inputs", "outputs"}
    assert load_tuning_cache(cache)["entries"][outcome.key]["provider_id"] == "qnn"

    # Exact workload lookup hits; different batch misses; hardware/runtime changes invalidate.
    assert lookup_tuned_provider(driver, model, cache_path=cache, batch_size=2) == "qnn"
    assert lookup_tuned_provider(driver, model, cache_path=cache, batch_size=8) is None
    monkeypatch.setenv("ANYNPU_DRIVER_VERSION", "new-driver")
    assert lookup_tuned_provider(driver, model, cache_path=cache, batch_size=2) is None
    monkeypatch.setenv("ANYNPU_DRIVER_VERSION", "")
    assert lookup_tuned_provider(driver, model, cache_path=cache, batch_size=2) == "qnn"
    monkeypatch.setenv("ANYNPU_POWER_STATE", "battery")
    detect_power_state.cache_clear()
    assert lookup_tuned_provider(driver, model, cache_path=cache, batch_size=2) is None
    monkeypatch.setenv("ANYNPU_POWER_STATE", "ac")
    detect_power_state.cache_clear()
    other_platform = NPUDriver(
        hardware=make_hardware("Linux", "x86_64", []), runtime=driver.runtime
    )
    assert lookup_tuned_provider(other_platform, model, cache_path=cache, batch_size=2) is None
    # Hash-only lookup (server path) finds matching system fingerprint profiles.
    assert lookup_tuned_provider(driver, model, cache_path=cache, batch_size=2) == "qnn"


def test_single_sample_auto_tuning_conservatively_keeps_cpu(tmp_path):
    driver, model = _driver(
        tmp_path,
        delay_by_ep={"CPUExecutionProvider": 0.002, "QNNExecutionProvider": 0.0},
    )
    outcome = tune_model(
        driver, model, runs=1, warmup=0, trials=1, cache_path=tmp_path / "tuning.json"
    )
    assert outcome.selected_provider_id == "cpu"
    assert outcome.selection["method"] == "fallback_cpu_no_significant_improvement"
    assert outcome.selection["confidence"]["qnn"]["significant"] is False

    explicit = tune_model(
        driver,
        model,
        provider="qnn",
        runs=1,
        warmup=0,
        trials=1,
        cache_path=tmp_path / "tuning-qnn.json",
    )
    assert explicit.selected_provider_id == "qnn"
    assert explicit.selection["method"] == "only_eligible_primary"


def test_cli_tune_trials_and_min_improvement_flags(capsys, tmp_path, monkeypatch):
    from anynpu.cli import main

    monkeypatch.setenv("ANYNPU_HOME", str(tmp_path / "home"))
    driver, model = _driver(
        tmp_path,
        delay_by_ep={"CPUExecutionProvider": 0.002, "QNNExecutionProvider": 0.0},
    )
    monkeypatch.setattr("anynpu.cli._load_driver", lambda: driver)
    code = main(
        [
            "tune",
            model,
            "--runs",
            "1",
            "--warmup",
            "0",
            "--trials",
            "3",
            "--min-improvement",
            "0.1",
            "--batch-size",
            "2",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["trials"] == 3
    assert payload["workload"]["batch_size"] == "2"
    assert payload["selection"]["min_improvement"] == 0.1
    assert payload["selected_provider_id"] == "qnn"
    code = main(["bench", model, "--runs", "1", "--warmup", "0", "--trials", "0", "--provider", "cpu"])
    err = capsys.readouterr().err
    assert code == 1 and "--trials must be at least 1" in err
