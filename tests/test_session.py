"""Session creation, provider options, fallback and ORT integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from anynpu.driver import NPUDriver
from anynpu.errors import (
    ModelError,
    NoProviderAvailableError,
    ProviderNotFoundError,
    ProviderUnavailableError,
    SessionCreationError,
)
from anynpu.feeds import compare_outputs, make_random_feeds
from anynpu.providers import get_provider
from anynpu.runtime import (
    create_session_bundle,
    provider_availability,
)

from conftest import (
    FakeDevice,
    FakeOrt,
    make_hardware,
    make_runtime,
)


def _candidate(driver: NPUDriver, provider_id: str):
    spec = get_provider(provider_id)
    avail = provider_availability(driver.runtime, spec, driver.hardware)
    from anynpu.runtime import Candidate

    return Candidate(spec, avail, spec.priority, avail.hardware_match)


def _driver(tmp_path, eps, hardware, **ort_kwargs):
    # A real temp file is needed because create_session_bundle checks model paths.
    model = tmp_path / "model.onnx"
    if not model.exists():
        model.write_bytes(b"fake onnx")
    return NPUDriver(hardware=hardware, runtime=make_runtime(eps, ort=FakeOrt(eps=eps, **ort_kwargs))), str(model)


# -- Classic provider option assembly --------------------------------------


def test_cpu_session_bundle_basics(tmp_path, tiny_model):
    hardware = make_hardware("Linux", "x86_64", [])
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=hardware, runtime=runtime)
    bundle = driver.create_session(tmp_path / "x.onnx" if False else tiny_model, provider="cpu", allow_fallback=False)
    assert bundle.provider_id == "cpu"
    assert bundle.tier == "cpu"
    assert bundle.ep_used == ["CPUExecutionProvider"]
    assert bundle.load_ms is not None and bundle.load_ms >= 0
    assert len(bundle.attempts) == 1 and bundle.attempts[0].success
    session = runtime.ort.created[-1]
    assert session.ep_name == "CPUExecutionProvider"
    assert session.ep_options == {}
    assert session.sess_options.graph_optimization_level == 99


@pytest.mark.parametrize(
    "mode, perf, finalization",
    [
        ("latency", "burst", "3"),
        ("throughput", "sustained_high_performance", "3"),
        ("efficiency", "power_saver", "2"),
    ],
)
def test_qnn_options_by_mode(tmp_path, mode, perf, finalization):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(["QNNExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    bundle = driver.create_session(model, mode=mode)
    assert bundle.provider_id == "qnn"
    session = runtime.ort.created[-1]
    assert session.ep_name == "QNNExecutionProvider"
    assert session.ep_options["htp_performance_mode"] == perf
    assert session.ep_options["htp_graph_finalization_optimization_mode"] == finalization


def test_provider_option_overrides_and_session_config(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(["QNNExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    bundle = driver.create_session(
        model,
        provider_options={"htp_performance_mode": "high_performance", "session.disable_cpu_ep_fallback": "1"},
    )
    session = runtime.ort.created[-1]
    assert session.ep_options["htp_performance_mode"] == "high_performance"
    assert "session.disable_cpu_ep_fallback" not in session.ep_options
    assert session.sess_options.session_entries["session.disable_cpu_ep_fallback"] == "1"
    assert bundle.session_config["session.disable_cpu_ep_fallback"] == "1"


def test_coreml_options_and_cache(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    cache = tmp_path / "cache"
    runtime = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Darwin", "arm64", ["apple"]), runtime=runtime)
    bundle = driver.create_session(model, mode="latency", cache_dir=cache)
    assert bundle.provider_id == "coreml"
    session = runtime.ort.created[-1]
    assert session.ep_options["ModelFormat"] == "MLProgram"
    assert session.ep_options["MLComputeUnits"] == "CPUAndNeuralEngine"
    assert session.ep_options["ModelCacheDirectory"] == str(cache / "coreml")
    assert (cache / "coreml").is_dir()

    runtime2 = make_runtime(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    driver2 = NPUDriver(hardware=make_hardware("Darwin", "arm64", ["apple"]), runtime=runtime2)
    driver2.create_session(model, mode="throughput")
    assert runtime2.ort.created[-1].ep_options["MLComputeUnits"] == "ALL"


def test_vitisai_options_include_cache_key(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake model")
    cache = tmp_path / "cache"
    runtime = make_runtime(["VitisAIExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["amd"]), runtime=runtime)
    bundle = driver.create_session(model, cache_dir=cache)
    assert bundle.provider_id == "vitisai"
    session = runtime.ort.created[-1]
    assert session.ep_options["log_level"] == "error"
    assert session.ep_options["cache_dir"] == str(cache / "vitisai")
    assert len(session.ep_options["cache_key"]) == 16


def test_openvino_legacy_options(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    cache = tmp_path / "cache"
    runtime = make_runtime(["OpenVINOExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    bundle = driver.create_session(model, cache_dir=cache)
    assert bundle.provider_id == "openvino"
    assert bundle.mode == "openvino_legacy"
    session = runtime.ort.created[-1]
    assert session.ep_options["device_type"] == "NPU"
    assert session.ep_options["cache_dir"] == str(cache / "openvino")
    assert session.sess_options.graph_optimization_level == 0  # ORT_DISABLE_ALL for legacy EP


def test_openvino_plugin_binds_npu_device_and_load_config(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    cache = tmp_path / "cache"
    npu_device = FakeDevice("OpenVINOExecutionProvider", "NPU")
    cpu_device = FakeDevice("OpenVINOExecutionProvider", "CPU")
    runtime = make_runtime(["CPUExecutionProvider"], plugin_devices=[cpu_device, npu_device])
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["intel"]), runtime=runtime)
    bundle = driver.create_session(model, cache_dir=cache)
    assert bundle.provider_id == "openvino"
    assert bundle.mode == "openvino_plugin"
    session = runtime.ort.created[-1]
    assert session.ep_name == "OpenVINOExecutionProvider"
    added = session.sess_options.added_providers
    assert len(added) == 1
    devices, options = added[0]
    assert devices == [npu_device]
    config = json.loads(options["load_config"])
    assert config["NPU"]["PERFORMANCE_HINT"] == "LATENCY"
    assert config["NPU"]["CACHE_DIR"] == str(cache / "openvino")
    assert "OpenVINOExecutionProvider" in bundle.ep_used


def test_openvino_plugin_user_load_config_replaces_default(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(
        ["CPUExecutionProvider"], plugin_devices=[FakeDevice("OpenVINOExecutionProvider", "NPU")]
    )
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["intel"]), runtime=runtime)
    custom = '{"NPU":{"PERFORMANCE_HINT":"THROUGHPUT"}}'
    driver.create_session(model, provider_options={"load_config": custom, "reshape_input": "input[1,8]"})
    _, options = runtime.ort.created[-1].sess_options.added_providers[0]
    assert options["load_config"] == custom
    assert options["reshape_input"] == "input[1,8]"


def test_directml_session_options(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(["DirectMLExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", []), runtime=runtime)
    bundle = driver.create_session(model, provider="directml", allow_fallback=False)
    assert bundle.provider_id == "directml"
    session = runtime.ort.created[-1]
    assert session.sess_options.enable_mem_pattern is False
    assert session.sess_options.execution_mode == 1  # ORT_SEQUENTIAL


def test_gpu_provider_uses_empty_default_options(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(["CUDAExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    bundle = driver.create_session(model, provider="cuda", allow_fallback=False)
    assert bundle.provider_id == "cuda"
    assert runtime.ort.created[-1].ep_options == {}


def test_model_bytes_and_bad_model_type(tmp_path):
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    cand = _candidate(driver, "cpu")
    bundle = create_session_bundle(runtime, cand, b"onnx bytes")
    assert bundle.model == "<bytes>"
    assert len(bundle.model_hash) == 64
    with pytest.raises(ModelError):
        create_session_bundle(runtime, cand, 12345)
    with pytest.raises(ModelError):
        driver.create_session(tmp_path / "missing.onnx", provider="cpu")


# -- Fallback behaviour ------------------------------------------------------


def test_fallback_when_npu_session_creation_fails(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(["QNNExecutionProvider", "CPUExecutionProvider"], ort=FakeOrt(
        eps=["QNNExecutionProvider", "CPUExecutionProvider"], fail_eps=["QNNExecutionProvider"]
    ))
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    bundle = driver.create_session(model)
    assert bundle.provider_id == "cpu"
    assert bundle.tier == "cpu"
    assert [a.provider_id for a in bundle.attempts] == ["qnn", "cpu"]
    assert bundle.attempts[0].success is False
    assert "simulated session failure" in bundle.attempts[0].error
    assert bundle.attempts[1].success is True
    assert bundle.load_ms >= 0


def test_requested_unavailable_provider_falls_back(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    bundle = driver.create_session(model, provider="openvino", allow_fallback=True)
    assert bundle.provider_id == "cpu"
    assert bundle.attempts[0].provider_id == "openvino"
    assert bundle.attempts[0].success is False
    assert "not available" in bundle.attempts[0].error
    assert bundle.attempts[-1].provider_id == "cpu"


def test_requested_unavailable_without_fallback_raises():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", ["intel"]), runtime=runtime)
    with pytest.raises(ProviderUnavailableError) as info:
        driver.create_session("ignored.onnx", provider="openvino", allow_fallback=False)
    message = str(info.value)
    assert "openvino" in message
    assert "Install hint" in message
    assert "onnxruntime-ep-openvino" in message


def test_unknown_provider_raises():
    runtime = make_runtime(["CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    with pytest.raises(ProviderNotFoundError):
        driver.create_session("ignored.onnx", provider="mystery")


def test_strict_npu_without_npu_provider_raises():
    runtime = make_runtime(["CUDAExecutionProvider", "CPUExecutionProvider"])
    driver = NPUDriver(hardware=make_hardware("Linux", "x86_64", []), runtime=runtime)
    with pytest.raises(NoProviderAvailableError) as info:
        driver.create_session("ignored.onnx", strict_npu=True)
    assert "No NPU execution provider" in str(info.value)


def test_session_failure_without_fallback_raises(tmp_path, tiny_model):
    runtime = make_runtime(["QNNExecutionProvider", "CPUExecutionProvider"], ort=FakeOrt(
        eps=["QNNExecutionProvider", "CPUExecutionProvider"], fail_eps=["QNNExecutionProvider"]
    ))
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    with pytest.raises(SessionCreationError) as info:
        driver.create_session(tiny_model, provider="qnn", allow_fallback=False)
    assert "qnn" in str(info.value)
    assert "simulated session failure" in str(info.value)


def test_no_ort_available_raises_clear_error(tmp_path):
    from anynpu.runtime import RuntimeInfo

    runtime = RuntimeInfo(ort=None, ort_available=False, notes=["ONNX Runtime is not installed."])
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    with pytest.raises(NoProviderAvailableError) as info:
        driver.create_session("model.onnx")
    assert "ONNX Runtime is not installed" in str(info.value)


def test_ort_silently_dropping_ep_is_detected_and_falls_back(tiny_model):
    class DropQnnOrt(FakeOrt):
        def InferenceSession(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
            session = super().InferenceSession(path_or_bytes, sess_options, providers, provider_options, **kw)
            if session.ep_name == "QNNExecutionProvider":
                # Simulate ORT accepting the provider name but not actually
                # registering it in the session.
                session.ep_name = "CPUExecutionProvider"
            return session

    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    ort = DropQnnOrt(eps=eps)
    runtime = make_runtime(eps, ort=ort)
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    bundle = driver.create_session(tiny_model)
    assert bundle.provider_id == "cpu"
    assert bundle.attempts[0].provider_id == "qnn"
    assert bundle.attempts[0].success is False
    assert "without QNNExecutionProvider" in bundle.attempts[0].error
    assert bundle.attempts[1].provider_id == "cpu"
    assert bundle.attempts[1].success is True


# -- QNN EP context cache ----------------------------------------------------


class QnnCtxOrt(FakeOrt):
    """Fake QNN runtime that emulates EP context model generation/reuse."""

    def __init__(self, eps, reject_context=False, corrupt_ctx=False, **kwargs):
        super().__init__(eps=eps, **kwargs)
        self.reject_context = reject_context
        self.corrupt_ctx = corrupt_ctx

    def InferenceSession(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
        from pathlib import Path

        entries = getattr(sess_options, "session_entries", {}) if sess_options is not None else {}
        if self.reject_context and entries.get("ep.context_enable") == "1":
            raise RuntimeError("context cache unsupported by this QNN runtime")
        if self.corrupt_ctx and isinstance(path_or_bytes, str) and path_or_bytes.endswith("_ctx.onnx"):
            raise RuntimeError("cached context model is corrupt")
        session = super().InferenceSession(path_or_bytes, sess_options, providers, provider_options, **kw)
        if entries.get("ep.context_enable") == "1" and entries.get("ep.context_file_path"):
            Path(entries["ep.context_file_path"]).write_bytes(b"fake qnn context model")
        return session


def test_qnn_context_cache_generates_then_reuses_and_isolates_model_versions(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"model version 1")
    cache = tmp_path / "cache"
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    ort = QnnCtxOrt(eps=eps)
    runtime = make_runtime(eps, ort=ort)
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)

    # Without --cache QNN gets no context flags.
    plain = driver.create_session(model)
    assert plain.provider_id == "qnn"
    assert ort.created[-1].model == str(model)
    assert ort.created[-1].sess_options.session_entries == {}

    # First cached session: original model, context generation requested.
    first = driver.create_session(model, cache_dir=cache)
    assert first.provider_id == "qnn" and first.cache_retry is False
    assert first.session_config["ep.context_enable"] == "1"
    assert first.session_config["ep.context_embed_mode"] == "1"
    generated = Path(first.session_config["ep.context_file_path"])
    assert generated.is_file() and generated.parent.name == "qnn"
    assert generated.parent == cache / "qnn"
    assert ort.created[-1].model == str(model)

    # Second cached session loads the compiled context model directly.
    second = driver.create_session(model, cache_dir=cache)
    assert second.cache_retry is False
    assert second.session_config == {}
    assert ort.created[-1].model == str(generated)
    assert len(list((cache / "qnn").glob("*_ctx.onnx"))) == 1

    # Changing the model produces a different context cache entry.
    model.write_bytes(b"model version 2")
    third = driver.create_session(model, cache_dir=cache)
    assert third.provider_id == "qnn" and third.cache_retry is False
    assert ort.created[-1].model == str(model)
    assert len(list((cache / "qnn").glob("*_ctx.onnx"))) == 2


def test_qnn_context_cache_retries_without_context_when_rejected(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    cache = tmp_path / "cache"
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    ort = QnnCtxOrt(eps=eps, reject_context=True)
    runtime = make_runtime(eps, ort=ort)
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    bundle = driver.create_session(model, cache_dir=cache)
    assert bundle.provider_id == "qnn"
    assert bundle.cache_retry is True
    assert bundle.session_config == {}
    assert ort.created[-1].model == str(model)
    assert ort.created[-1].sess_options.session_entries == {}
    assert list((cache / "qnn").glob("*.onnx")) == []


def test_qnn_user_context_overrides_are_routed_and_disable_auto_cache(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]
    ort = QnnCtxOrt(eps=eps)
    runtime = make_runtime(eps, ort=ort)
    driver = NPUDriver(hardware=make_hardware("Windows", "arm64", ["qualcomm"]), runtime=runtime)
    bundle = driver.create_session(
        model,
        cache_dir=tmp_path / "cache",
        provider_options={"ep.context_enable": "0", "session.disable_cpu_ep_fallback": "1"},
    )
    assert bundle.session_config == {"ep.context_enable": "0", "session.disable_cpu_ep_fallback": "1"}
    assert set(bundle.options) == {"htp_performance_mode", "htp_graph_finalization_optimization_mode"}
    session = ort.created[-1]
    assert session.model == str(model)
    assert session.sess_options.session_entries == bundle.session_config
    assert list((tmp_path / "cache" / "qnn").glob("*.onnx")) == []


def test_qnn_corrupt_context_cache_self_heals(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake model")
    cache = tmp_path / "cache"
    eps = ["QNNExecutionProvider", "CPUExecutionProvider"]

    # Generate a cached context file.
    good_ort = QnnCtxOrt(eps=eps)
    good_driver = NPUDriver(
        hardware=make_hardware("Windows", "arm64", ["qualcomm"]),
        runtime=make_runtime(eps, ort=good_ort),
    )
    good_driver.create_session(model, cache_dir=cache)
    ctx_files = list((cache / "qnn").glob("*_ctx.onnx"))
    assert len(ctx_files) == 1

    # A runtime/driver change makes the old context unreadable: the request
    # falls back to the original model and removes the stale cache file.
    flaky_ort = QnnCtxOrt(eps=eps, corrupt_ctx=True)
    flaky_driver = NPUDriver(
        hardware=make_hardware("Windows", "arm64", ["qualcomm"]),
        runtime=make_runtime(eps, ort=flaky_ort),
    )
    recovered = flaky_driver.create_session(model, cache_dir=cache)
    assert recovered.provider_id == "qnn"
    assert recovered.cache_retry is True
    assert flaky_ort.created[-1].model == str(model)
    assert list((cache / "qnn").glob("*.onnx")) == []

    # Next cached run compiles a fresh context model instead of failing again.
    regenerated = flaky_driver.create_session(model, cache_dir=cache)
    assert regenerated.cache_retry is False
    assert regenerated.session_config["ep.context_enable"] == "1"
    assert len(list((cache / "qnn").glob("*_ctx.onnx"))) == 1


def test_session_bundle_run_method(tiny_model):
    pytest.importorskip("onnxruntime")
    driver = NPUDriver()
    bundle = driver.create_session(tiny_model, provider="cpu", allow_fallback=False)
    feeds = {"input": np.ones((1, 8), dtype=np.float32)}
    outputs = bundle.run(feeds)
    assert isinstance(outputs, list) and len(outputs) == 1
    assert outputs[0].shape == (1, 4)
    assert bundle.inputs and bundle.outputs


def test_openvino_plugin_retries_without_cache_when_cache_rejected(tmp_path):
    class PickyPluginOrt(FakeOrt):
        def InferenceSession(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
            if sess_options is not None and sess_options.added_providers:
                _, options = sess_options.added_providers[0]
                if "CACHE_DIR" in options.get("load_config", ""):
                    raise RuntimeError("CACHE_DIR not supported for NPU")
            return super().InferenceSession(path_or_bytes, sess_options, providers, provider_options, **kw)

    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    cache = tmp_path / "cache"
    ort = PickyPluginOrt(eps=["CPUExecutionProvider"])
    runtime = make_runtime(
        ["CPUExecutionProvider"], ort=ort, plugin_devices=[FakeDevice("OpenVINOExecutionProvider", "NPU")]
    )
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["intel"]), runtime=runtime)
    bundle = driver.create_session(model, cache_dir=cache)
    assert bundle.provider_id == "openvino"
    assert bundle.cache_retry is True
    assert len(ort.created) == 1
    config = json.loads(ort.created[-1].ep_options["load_config"])
    assert "CACHE_DIR" not in config["NPU"]
    assert config["NPU"]["PERFORMANCE_HINT"] == "LATENCY"


def test_vitisai_retries_without_cache_when_cache_rejected(tmp_path):
    class PickyVitisOrt(FakeOrt):
        def InferenceSession(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
            if providers and isinstance(providers[0], tuple) and "cache_dir" in (providers[0][1] or {}):
                raise RuntimeError("cache_dir unsupported by this driver")
            return super().InferenceSession(path_or_bytes, sess_options, providers, provider_options, **kw)

    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    eps = ["VitisAIExecutionProvider", "CPUExecutionProvider"]
    ort = PickyVitisOrt(eps=eps)
    runtime = make_runtime(eps, ort=ort)
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["amd"]), runtime=runtime)
    bundle = driver.create_session(model, cache_dir=tmp_path / "cache")
    assert bundle.provider_id == "vitisai"
    assert bundle.cache_retry is True
    assert "cache_dir" not in bundle.options and "cache_key" not in bundle.options
    assert bundle.options["log_level"] == "error"
    assert ort.created[-1].ep_options == {"log_level": "error"}


def test_cache_retry_not_attempted_when_user_controls_cache_options(tmp_path):
    import json as _json

    class PickyPluginOrt(FakeOrt):
        def InferenceSession(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
            if sess_options is not None and sess_options.added_providers:
                _, options = sess_options.added_providers[0]
                if "CACHE_DIR" in options.get("load_config", ""):
                    raise RuntimeError("CACHE_DIR not supported for NPU")
            return super().InferenceSession(path_or_bytes, sess_options, providers, provider_options, **kw)

    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake")
    ort = PickyPluginOrt(eps=["CPUExecutionProvider"])
    runtime = make_runtime(
        ["CPUExecutionProvider"], ort=ort, plugin_devices=[FakeDevice("OpenVINOExecutionProvider", "NPU")]
    )
    driver = NPUDriver(hardware=make_hardware("Windows", "amd64", ["intel"]), runtime=runtime)
    with pytest.raises(SessionCreationError):
        driver.create_session(
            model,
            provider="openvino",
            allow_fallback=False,
            cache_dir=tmp_path / "cache",
            provider_options={"load_config": _json.dumps({"NPU": {"CACHE_DIR": "/custom"}})},
        )


def test_run_once_wraps_session_errors(tiny_model):
    ort = FakeOrt(eps=["CPUExecutionProvider"], raise_on_run=["CPUExecutionProvider"])
    runtime = make_runtime(["CPUExecutionProvider"], ort=ort)
    driver = NPUDriver(hardware=make_hardware(), runtime=runtime)
    bundle = driver.create_session(tiny_model, provider="cpu", allow_fallback=False)
    with pytest.raises(RuntimeError) as info:
        driver.run_once(bundle, {"input": np.zeros((1, 8), dtype=np.float32)})
    assert "Inference failed on cpu" in str(info.value)
    assert "simulated run failure" in str(info.value)


# -- Real ONNX Runtime integration ------------------------------------------


def test_real_ort_cpu_smoke(tiny_model):
    ort = pytest.importorskip("onnxruntime")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CPU EP not available in this ONNX Runtime build")
    driver = NPUDriver()
    bundle = driver.create_session(tiny_model, provider="cpu", allow_fallback=False)
    assert bundle.provider_id == "cpu"
    feeds = make_random_feeds(bundle, seed=5)
    outputs = bundle.session.run(None, feeds)
    assert len(outputs) == 1
    assert outputs[0].shape == (1, 4)
    assert np.all(np.isfinite(outputs[0]))


def test_real_ort_auto_session_and_parity(tiny_model):
    ort = pytest.importorskip("onnxruntime")
    if "CPUExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CPU EP not available in this ONNX Runtime build")
    driver = NPUDriver()
    bundle = driver.create_session(tiny_model)
    assert bundle.provider_id in {p.id for p in [driver.recommended().spec]}
    feeds = make_random_feeds(bundle, seed=11)
    outputs = list(bundle.session.run(None, feeds))
    assert outputs[0].shape == (1, 4)
    if bundle.provider_id != "cpu":
        cpu_bundle = driver.create_session(tiny_model, provider="cpu", allow_fallback=False)
        expected = list(cpu_bundle.session.run(None, feeds))
        parity = compare_outputs(outputs, expected, atol=1e-2, rtol=1e-2)
        assert parity.ok, parity.detail
    if (
        driver.hardware.system == "Darwin"
        and driver.hardware.machine in ("arm64", "aarch64")
        and "CoreMLExecutionProvider" in driver.runtime.base_eps
    ):
        assert bundle.provider_id == "coreml"
        assert "CoreMLExecutionProvider" in bundle.ep_used
