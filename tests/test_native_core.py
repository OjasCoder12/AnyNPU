"""Tests for the Rust native bridge, statistical comparison and memory APIs."""

from __future__ import annotations

import pytest

from anynpu._native import load_native, native_info, native_memory_selftest, native_status
from anynpu.bench_stats import compare_latency_samples, summarize_samples
from anynpu.errors import MemoryAllocationError, NativeRuntimeError
from anynpu.memory import MemoryManager


def _require_native():
    bridge = load_native()
    if bridge is None:
        pytest.skip("Rust native core not built (cargo build --release --workspace)")
    return bridge


# -- native status / self-tests -------------------------------------------------


def test_native_status_reports_availability_and_abi():
    status = native_status()
    assert "available" in status
    if status["available"]:
        assert status["abi_version"] == 1
        assert status["path"]
        info = native_info()
        assert info["available"] is True
        assert info["backend_api_version"] >= 1
        assert "cpu-reference" in info["backends"]
        assert info["health"][0]["health"]["healthy"] is True
        selftest = native_memory_selftest()
        assert selftest["ok"] is True
    else:
        assert "not built" in status["error"] or "Rust core" in status["error"]


def test_native_bench_compare_matches_python_fallback():
    bridge = _require_native()
    baseline = [10.0, 10.2, 9.8, 10.1, 9.9, 10.05]
    candidate = [2.0, 2.1, 1.9, 2.05, 1.95, 2.02]
    native_result = bridge.bench_compare(baseline, candidate, 0.05, 2000, 7)
    assert native_result["ok"] is True
    python_result = compare_latency_samples(
        baseline, candidate, min_improvement=0.05, resamples=2000, seed=7, use_native=False
    )
    default_result = compare_latency_samples(
        baseline, candidate, min_improvement=0.05, resamples=2000, seed=7
    )
    for result in (native_result["comparison"], default_result, python_result):
        assert result["significant"] is True
        assert result["decision"] is True
        assert result["speedup"] > 4.0
    # Both implementations use the same deterministic algorithm.
    assert native_result["comparison"]["ci_low"] == pytest.approx(
        python_result["ci_low"], abs=1e-9
    )
    assert default_result["significant"] == python_result["significant"]


def test_confidence_comparison_rejects_noise_and_single_samples():
    baseline = [10.0, 12.0, 9.0, 11.0, 10.5, 9.5]
    candidate = [9.8, 11.5, 9.2, 10.8, 10.1, 9.6]
    noisy = compare_latency_samples(
        baseline, candidate, min_improvement=0.05, resamples=1000, use_native=False
    )
    assert noisy["significant"] is False
    single = compare_latency_samples([10.0], [1.0], min_improvement=0.05, use_native=False)
    assert single["significant"] is False
    assert "single sample" in single["reason"]
    stats = summarize_samples([1.0, 2.0, 3.0, 4.0])
    assert stats["median"] == 2.5
    assert stats["count"] == 4
    with pytest.raises(ValueError):
        summarize_samples([])
    with pytest.raises(ValueError):
        compare_latency_samples([10.0], [1.0], min_improvement=1.5, use_native=False)


# -- memory subsystem ----------------------------------------------------------


def test_memory_manager_native_lifecycle_and_accounting():
    bridge = _require_native()
    manager = MemoryManager("gpu0", "device", 1024, native_bridge=bridge)
    try:
        assert manager.backend == "rust"
        first = manager.allocate(512, "weights")
        assert first.id > 0 and first.size == 512 and first.tag == "weights"
        second = manager.allocate(512, "activations")
        with pytest.raises(MemoryAllocationError):
            manager.allocate(128, "too-much")
        first.free()
        assert first.released
        # RAII: second frees itself at context exit.
        with manager.allocate(256, "pooled") as pooled:
            assert pooled.id > 0
        stats = manager.stats()
        assert stats["used_bytes"] == 512  # second still live
        assert stats["failed_allocations"] == 1
        assert stats["free_count"] >= 2
        manager.record_transfer("host_to_device", 6144)
        manager.record_transfer("device_to_host", 2048)
        assert manager.synchronize() == 2
        stats = manager.stats()
        assert stats["host_to_device_bytes"] == 6144
        assert stats["device_to_host_bytes"] == 2048
        assert stats["pending_ops"] == 0
        assert stats["sync_count"] == 1
        assert stats["peak_used_bytes"] >= 1024
        second.free()
        stats = manager.stats()
        assert stats["used_bytes"] == 0
        assert stats["free_bytes"] == 1024
        assert stats["largest_free_block_bytes"] == 1024
        assert stats["fragmentation_ratio"] == 0.0
    finally:
        manager.close()
    with pytest.raises(MemoryAllocationError):
        manager.allocate(1)


def test_memory_manager_python_fallback_pooling_fragmentation_and_reuse():
    manager = MemoryManager("host", "host", 1024, prefer_native=False)
    assert manager.backend == "python"
    a = manager.allocate(256, "a")
    b = manager.allocate(256, "b")
    c = manager.allocate(256, "c")
    b.free()
    fragmented = manager.stats()
    assert fragmented["used_bytes"] == 512
    assert fragmented["free_bytes"] == 512
    assert fragmented["largest_free_block_bytes"] == 256
    assert fragmented["fragmentation_ratio"] == pytest.approx(0.5)
    # Reuse a freed block via best fit.
    d = manager.allocate(128, "d")
    with pytest.raises(MemoryAllocationError):
        manager.allocate(9999, "fail")
    assert manager.stats()["reuse_count"] >= 1
    d.free()
    a.free()
    c.free()
    stats = manager.stats()
    assert stats["used_bytes"] == 0
    assert stats["largest_free_block_bytes"] == 1024
    assert stats["fragmentation_ratio"] == 0.0
    manager.record_transfer("device_to_device", 64)
    assert manager.synchronize() == 1
    with pytest.raises(ValueError):
        manager.record_transfer("sideways", 1)
    manager.close()


def test_native_memory_handle_error_isolation():
    bridge = _require_native()
    # Invalid handle returns null/error rather than panicking the process.
    result = bridge._take(int(bridge.lib.anynpu_rust_memory_stats_json(0)))
    assert result.get("ok") is False
    with pytest.raises(NativeRuntimeError):
        bridge.memory_alloc(0, 16)
