"""Capability contract, provider reliability, plugin isolation and conformance."""

from __future__ import annotations

import json

import pytest

from anynpu import providers
from anynpu.capabilities import (
    BACKEND_CONTRACT_VERSION,
    capabilities_for_driver,
    capabilities_report,
)
from anynpu.driver import NPUDriver
from anynpu.errors import ProviderContractError
from anynpu.models import NPU, ProviderSpec
from anynpu.reliability import run_provider_conformance
from anynpu.runtime import provider_availability

from conftest import FakeOrt, make_hardware, make_runtime


def _spec(**overrides):
    base = dict(
        id="acme-npu",
        name="ACME NPU",
        tier=NPU,
        priority=50,
        runtime="ort",
        ep_names=("AcmeExecutionProvider",),
        vendors=("acme",),
        summary="Test provider",
    )
    base.update(overrides)
    return ProviderSpec(**base)


def test_provider_contract_rejects_incompatible_and_malformed_specs():
    providers.unregister("acme-npu")
    bad_version = _spec(contract_version=BACKEND_CONTRACT_VERSION + 1)
    with pytest.raises(ProviderContractError) as info:
        providers.register(bad_version)
    assert "incompatible" in str(info.value)
    with pytest.raises(ProviderContractError):
        providers.register(_spec(ep_names=()))
    with pytest.raises(ProviderContractError):
        providers.register(_spec(runtime="unknown-runtime"))
    with pytest.raises(ProviderContractError):
        providers.register(_spec(summary=""))
    with pytest.raises(ValueError):  # subclass compatibility with existing API
        providers.register(_spec(tier="tpu"))


def test_entry_point_plugins_are_isolated_and_errors_are_diagnosed(monkeypatch):
    class GoodPlugin:
        name = "good"

        def load(self):
            return _spec(id="good-entry", ep_names=("GoodExecutionProvider",))

    class ImportFailure:
        name = "broken-import"

        def load(self):
            raise RuntimeError("missing vendor shared library")

    class FactoryFailure:
        name = "broken-factory"

        def load(self):
            def factory():
                raise ValueError("factory failed")

            return factory

    class BadContract:
        name = "bad-contract"

        def load(self):
            return _spec(id="bad-contract", contract_version=99)

    class FakeEntryPoints:
        def select(self, group):
            assert group == providers.ENTRY_POINT_GROUP
            return [ImportFailure(), FactoryFailure(), BadContract(), GoodPlugin()]

    monkeypatch.setattr(providers.importlib.metadata, "entry_points", lambda: FakeEntryPoints())
    monkeypatch.setattr(providers, "_LOADED_PLUGINS", False)
    monkeypatch.setattr(providers, "_PLUGIN_ERRORS", [])
    monkeypatch.setattr(providers, "_PLUGIN_DIAGNOSTICS", [])
    providers.load_plugins()
    try:
        loaded = providers.get_provider("good-entry")
        assert loaded is not None and loaded.builtin is False
        errors = providers.plugin_errors()
        diagnostics = providers.plugin_diagnostics()
        assert len(errors) == 3
        stages = {item["plugin"]: item["stage"] for item in diagnostics}
        assert stages["broken-import"] == "import"
        assert stages["broken-factory"] == "factory"
        assert stages["bad-contract"] == "contract"
        assert any("missing vendor shared library" in message for message in errors)
    finally:
        providers.unregister("good-entry")


def test_capabilities_expose_complete_honest_declarations():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    caps = capabilities_for_driver(driver, ["cpu"])[0]
    data = caps.to_dict()
    for key in (
        "ops",
        "tensor_formats",
        "dtypes",
        "quantization_formats",
        "memory",
        "dynamic_shapes",
        "synchronization",
        "graph_compilation",
        "inference_status",
        "training",
        "runtime_version",
        "driver_version",
        "firmware_version",
        "validation",
    ):
        assert key in data, key
    assert data["inference_status"] == "implemented_and_verified"
    assert data["training"]["supported"] is False
    assert data["training"]["feature_extraction_supported"] is True
    assert data["memory"]["zero_copy"] is False
    assert data["validation"]["execution_attribution"] == "requires_execution_profile"
    assert data["contract_version"] == BACKEND_CONTRACT_VERSION
    assert "onnx_standard_ops" in data["ops"]

    # Accelerator providers never claim verified local hardware execution here.
    runtime2 = make_runtime(
        ["QNNExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    )
    driver2 = NPUDriver(
        hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime2
    )
    by_id = {cap.provider_id: cap.to_dict() for cap in capabilities_for_driver(driver2)}
    assert by_id["qnn"]["inference_status"] == "implemented_hardware_validation_pending"
    assert by_id["qnn"]["validation"]["quantization"] == "implemented_hardware_validation_pending"
    assert by_id["qnn"]["memory"]["device_memory"] is True
    assert by_id["qnn"]["memory"]["zero_copy"] is False
    report = capabilities_report(driver2)
    assert report["backend_contract_version"] == BACKEND_CONTRACT_VERSION
    assert any(item["provider_id"] == "qnn" for item in report["providers"])
    assert "Availability is not execution proof" in report["note"]


def test_capabilities_for_plugin_providers_are_conservative():
    providers.register(
        _spec(id="plugin-cap", ep_names=("PluginExecutionProvider",), vendors=())
    )
    try:
        runtime = make_runtime(["PluginExecutionProvider", "CPUExecutionProvider"])
        driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
        cap = capabilities_for_driver(driver, ["plugin-cap"])[0]
        assert cap.quantization_formats == ()
        assert cap.dynamic_shapes == "unknown"
        assert cap.training.supported is False
        assert cap.validation["execution_attribution"] == "requires_execution_profile"
    finally:
        providers.unregister("plugin-cap")


def test_ort_version_compatibility_check_invalidates_old_runtime():
    runtime = make_runtime(
        ["OpenVINOExecutionProvider", "CPUExecutionProvider"], version="1.20.0"
    )
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    avail = provider_availability(driver.runtime, providers.get_provider("openvino"), driver.hardware)
    assert avail.available is False
    assert "older than required 1.23.0" in avail.reason
    # Unparseable/fake versions are not treated as failures (keeps contract tests working).
    fake_runtime = make_runtime(
        ["OpenVINOExecutionProvider", "CPUExecutionProvider"], version="fake-1.0"
    )
    fake_driver = NPUDriver(
        hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=fake_runtime
    )
    assert provider_availability(
        fake_driver.runtime, providers.get_provider("openvino"), fake_driver.hardware
    ).available is True


def test_driver_fallback_isolates_unexpected_provider_errors(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake onnx")
    ort = FakeOrt(eps=["CUDAExecutionProvider", "CPUExecutionProvider"])
    runtime = make_runtime(["CUDAExecutionProvider", "CPUExecutionProvider"], ort=ort)
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    calls = []
    original = __import__("anynpu.driver", fromlist=["create_session_bundle"]).create_session_bundle

    def flaky_create(runtime_arg, candidate, model_arg, **kwargs):
        calls.append(candidate.id)
        if candidate.id == "cuda":
            raise RuntimeError("vendor library crashed with unexpected error")
        return original(runtime_arg, candidate, model_arg, **kwargs)

    monkeypatch.setattr("anynpu.driver.create_session_bundle", flaky_create)
    bundle = driver.create_session(model)
    assert bundle.provider_id == "cpu"
    assert calls == ["cuda", "cpu"]
    failed = [attempt for attempt in bundle.attempts if not attempt.success]
    assert len(failed) == 1
    assert "vendor library crashed" in failed[0].error


def test_provider_conformance_reports_passed_failed_and_unavailable(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake onnx")
    hardware = make_hardware("Windows", "arm64", ["qualcomm"])
    runtime = make_runtime(
        ["QNNExecutionProvider", "CPUExecutionProvider"],
        ort=FakeOrt(
            eps=["QNNExecutionProvider", "CPUExecutionProvider"],
            wrong_eps=["QNNExecutionProvider"],
        ),
    )
    driver = NPUDriver(hardware=hardware, runtime=runtime)

    cpu_report = run_provider_conformance(driver, "cpu", str(model))
    assert cpu_report["status"] == "passed"
    names = {check["name"]: check["ok"] for check in cpu_report["checks"]}
    assert names["availability"] and names["session_creation"] and names["execution"]
    assert names["capability_contract"]
    assert "unverified_by_conformance" in cpu_report["execution_attribution"]
    assert cpu_report["capabilities"]["provider_id"] == "cpu"

    qnn_report = run_provider_conformance(driver, "qnn", str(model))
    assert qnn_report["status"] == "failed"
    parity_check = next(c for c in qnn_report["checks"] if c["name"] == "parity_vs_cpu")
    assert parity_check["ok"] is False

    runtime_cpu_only = make_runtime(["CPUExecutionProvider"])
    driver2 = NPUDriver(hardware=hardware, runtime=runtime_cpu_only)
    missing = run_provider_conformance(driver2, "qnn", str(model))
    assert missing["status"] == "unavailable"
    assert any(check["name"] == "availability" and not check["ok"] for check in missing["checks"])
    unknown = run_provider_conformance(driver2, "does-not-exist", str(model))
    assert unknown["status"] == "unknown_provider"
    json.dumps(qnn_report)


def test_cli_capabilities_and_health_check(capsys, monkeypatch):
    from anynpu.cli import main

    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    monkeypatch.setattr("anynpu.cli._load_driver", lambda: driver)
    code = main(["capabilities", "--provider", "cpu", "--json"])
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["backend_contract_version"] == BACKEND_CONTRACT_VERSION
    assert payload["providers"][0]["provider_id"] == "cpu"
    assert payload["native_core"]["available"] in (True, False)

    code = main(["capabilities", "--provider", "cpu", "--health-check", "--json"])
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["conformance"][0]["status"] == "passed"

    code = main(["capabilities"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Provider" in out and "cpu" in out
    assert "Rust native core" in out
