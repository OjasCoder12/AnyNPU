"""Provider catalog, aliases, install hints and plugin registration."""

from __future__ import annotations

import pytest

from anynpu import providers
from anynpu.models import CPU, GPU, NPU, ProviderSpec


def test_builtin_providers_present():
    ids = {p.id for p in providers.all_providers()}
    assert {"coreml", "qnn", "openvino", "vitisai", "nnapi", "cuda", "rocm", "directml", "cpu"} <= ids


def test_provider_tiers_and_priorities():
    by_id = {p.id: p for p in providers.all_providers()}
    for npu_id in ("coreml", "qnn", "openvino", "vitisai", "nnapi"):
        assert by_id[npu_id].tier == NPU
    for gpu_id in ("cuda", "rocm", "directml"):
        assert by_id[gpu_id].tier == GPU
    assert by_id["cpu"].tier == CPU
    assert by_id["cpu"].priority < by_id["cuda"].priority


@pytest.mark.parametrize(
    "alias, expected",
    [
        ("auto", None),
        ("best", None),
        ("intel", "openvino"),
        ("qualcomm", "qnn"),
        ("snapdragon", "qnn"),
        ("amd", "vitisai"),
        ("ryzenai", "vitisai"),
        ("apple", "coreml"),
        ("ane", "coreml"),
        ("android", "nnapi"),
        ("dml", "directml"),
        ("nvidia", "cuda"),
        ("none", "cpu"),
        ("coreml", "coreml"),
        ("unknown-provider", "unknown-provider"),
    ],
)
def test_alias_resolution(alias, expected):
    assert providers.resolve_provider_id(alias) == expected


def test_install_hints_are_os_specific():
    qnn = providers.get_provider("qnn")
    openvino = providers.get_provider("openvino")
    coreml = providers.get_provider("coreml")
    assert "onnxruntime-qnn" in qnn.install_hint("Windows", "arm64")
    assert "quantize" in qnn.install_hint("Windows", "AMD64")
    assert "onnxruntime-ep-openvino" in openvino.install_hint("Windows", "AMD64")
    assert "onnxruntime-ep-openvino" in openvino.install_hint("Linux", "x86_64")
    assert "Core ML" in coreml.install_hint("Darwin", "arm64") or "coreml" in coreml.install_hint("Darwin", "arm64")


def test_register_and_unregister_custom_provider():
    spec = ProviderSpec(
        id="acme-npu",
        name="ACME NPU",
        tier=NPU,
        priority=50,
        runtime="ort",
        ep_names=("AcmeExecutionProvider",),
        vendors=("acme",),
        summary="Test provider",
    )
    providers.register(spec)
    try:
        assert providers.get_provider("acme-npu") is spec
        with pytest.raises(ValueError):
            providers.register(spec)  # duplicate without replace
        replacement = ProviderSpec(
            id="acme-npu", name="ACME NPU v2", tier=NPU, priority=55, runtime="ort",
            ep_names=("AcmeExecutionProvider",), vendors=("acme",), summary="v2",
        )
        providers.register(replacement, replace=True)
        assert providers.get_provider("acme-npu").name == "ACME NPU v2"
    finally:
        providers.unregister("acme-npu")
    assert providers.get_provider("acme-npu") is None


def test_register_rejects_bad_inputs():
    with pytest.raises(ValueError):
        providers.register(ProviderSpec(id="bad-tier", name="x", tier="tpu", priority=1, summary=""))
    with pytest.raises(ValueError):
        providers.register(ProviderSpec(id="", name="x", tier=NPU, priority=1, summary=""))


def test_entry_point_plugins_are_loaded(monkeypatch):
    class FakeEntryPoint:
        name = "acme"

        def load(self):
            return ProviderSpec(
                id="acme-entry",
                name="ACME Entry NPU",
                tier=NPU,
                priority=40,
                runtime="ort",
                ep_names=("AcmeEntryExecutionProvider",),
                vendors=("acme",),
                summary="loaded through an entry point",
            )

    class FakeEntryPoints:
        def select(self, group):
            assert group == providers.ENTRY_POINT_GROUP
            return [FakeEntryPoint()]

    monkeypatch.setattr(providers.importlib.metadata, "entry_points", lambda: FakeEntryPoints())
    monkeypatch.setattr(providers, "_LOADED_PLUGINS", False)
    monkeypatch.setattr(providers, "_PLUGIN_ERRORS", [])
    providers.load_plugins()
    try:
        loaded = providers.get_provider("acme-entry")
        assert loaded is not None
        assert loaded.builtin is False
    finally:
        providers.unregister("acme-entry")


def test_provider_for_ep_maps_coreml():
    spec = providers.provider_for_ep("CoreMLExecutionProvider")
    assert spec is not None and spec.id == "coreml"
    assert providers.provider_for_ep("DoesNotExist") is None


def test_provider_to_dict_is_json_friendly():
    data = providers.get_provider("openvino").to_dict()
    assert data["id"] == "openvino"
    assert data["ep_names"] == ["OpenVINOExecutionProvider"]
    assert data["tier"] == NPU
