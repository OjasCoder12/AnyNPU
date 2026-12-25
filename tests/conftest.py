"""Shared pytest fixtures and lightweight fake ONNX Runtime objects."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anynpu.models import NPU, HardwareDevice, HardwareReport  # noqa: E402
from anynpu.runtime import RuntimeInfo  # noqa: E402


@pytest.fixture
def tiny_model() -> str:
    return str(ROOT / "tests" / "fixtures" / "tiny_mlp.onnx")


@pytest.fixture
def bundled_model() -> str:
    return str(SRC / "anynpu" / "assets" / "tiny_mlp.onnx")


@pytest.fixture
def dynamic_model() -> str:
    return str(ROOT / "tests" / "fixtures" / "dynamic_gemm.onnx")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeGraphOptimizationLevel:
    ORT_DISABLE_ALL = 0
    ORT_ENABLE_BASIC = 1
    ORT_ENABLE_EXTENDED = 2
    ORT_ENABLE_ALL = 99


class FakeExecutionMode:
    ORT_SEQUENTIAL = 1
    ORT_PARALLEL = 2


class FakeSessionOptions:
    def __init__(self) -> None:
        self.graph_optimization_level = None
        self.enable_mem_pattern = True
        self.execution_mode = None
        self.added_providers: List[Any] = []
        self.session_entries: Dict[str, str] = {}

    def add_provider_for_devices(self, devices: List[Any], options: Dict[str, str]) -> None:
        self.added_providers.append((list(devices), dict(options)))

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.session_entries[key] = value


class FakeMeta:
    def __init__(self, name: str, shape: Iterable[Any], type_: str) -> None:
        self.name = name
        self.shape = list(shape)
        self.type = type_


class FakeDevice:
    def __init__(self, ep_name: str, ov_device: str) -> None:
        self.ep_name = ep_name
        self.ep_metadata = {"ov_device": ov_device}
        self.ep_vendor = "Intel"


class FakeSession:
    def __init__(self, ort: "FakeOrt", ep_name: str, options: Dict[str, str], sess_options: Any, model: Any) -> None:
        self.ort = ort
        self.ep_name = ep_name
        self.ep_options = dict(options)
        self.sess_options = sess_options
        self.model = model
        self.run_calls = 0
        self.fail_on_run = False

    def get_providers(self) -> List[str]:
        if self.ep_name == "CPUExecutionProvider":
            return ["CPUExecutionProvider"]
        return [self.ep_name, "CPUExecutionProvider"]

    def get_inputs(self) -> List[FakeMeta]:
        return [FakeMeta("input", [1, 8], "tensor(float)")]

    def get_outputs(self) -> List[FakeMeta]:
        return [FakeMeta("logits", [1, 4], "tensor(float)")]

    def run(self, output_names: Any, feeds: Dict[str, Any]) -> List[Any]:
        import numpy as np

        self.run_calls += 1
        if self.ep_name in self.ort.raise_on_run:
            raise RuntimeError(f"simulated run failure in {self.ep_name}")
        x = np.asarray(feeds["input"])
        base = x[:, :4] * 2.0
        if self.ep_name in self.ort.wrong_outputs:
            return [base + 100.0]
        if self.ort.delay_by_ep.get(self.ep_name):
            import time

            time.sleep(self.ort.delay_by_ep[self.ep_name])
        return [base]


class FakeOrt:
    """Minimal stand-in for the onnxruntime module."""

    __version__ = "fake-1.0"
    GraphOptimizationLevel = FakeGraphOptimizationLevel
    ExecutionMode = FakeExecutionMode
    SessionOptions = FakeSessionOptions

    def __init__(
        self,
        eps: Iterable[str] = ("CPUExecutionProvider",),
        fail_eps: Iterable[str] = (),
        wrong_eps: Iterable[str] = (),
        raise_on_run: Iterable[str] = (),
        delay_by_ep: Optional[Dict[str, float]] = None,
    ) -> None:
        self.eps = list(eps)
        self.fail_eps = set(fail_eps)
        self.wrong_outputs = set(wrong_eps)
        self.raise_on_run = set(raise_on_run)
        self.delay_by_ep = dict(delay_by_ep or {})
        self.created: List[FakeSession] = []

    def get_available_providers(self) -> List[str]:
        return list(self.eps)

    def InferenceSession(
        self,
        path_or_bytes: Any,
        sess_options: Any = None,
        providers: Any = None,
        provider_options: Any = None,
        **kwargs: Any,
    ) -> FakeSession:
        if sess_options is None:
            sess_options = FakeSessionOptions()
        if providers is not None:
            first = providers[0]
            if isinstance(first, str):
                ep_name, options = first, {}
            else:
                ep_name, options = first[0], dict(first[1] or {})
            # A second classic provider entry for CPU fallback is not modelled.
        elif sess_options.added_providers:
            devices, options = sess_options.added_providers[0]
            ep_name = devices[0].ep_name
        else:
            ep_name, options = "CPUExecutionProvider", {}
        if ep_name in self.fail_eps:
            raise RuntimeError(f"simulated session failure for {ep_name}")
        session = FakeSession(self, ep_name, options, sess_options, path_or_bytes)
        self.created.append(session)
        return session


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

_VENDOR_NAMES = {
    "intel": "Intel NPU (AI Boost)",
    "amd": "AMD Ryzen AI NPU",
    "qualcomm": "Qualcomm Hexagon NPU",
    "apple": "Apple Neural Engine (ANE)",
    "hailo": "Hailo AI accelerator",
}


def make_hardware(
    system: str = "Linux",
    machine: str = "x86_64",
    npu_vendors: Iterable[str] = (),
    confidence: str = "confirmed",
) -> HardwareReport:
    devices: List[HardwareDevice] = []
    for vendor in npu_vendors:
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor=vendor,
                name=_VENDOR_NAMES.get(vendor, f"{vendor} NPU"),
                detail="test device",
                confidence=confidence,
                source="test fixture",
            )
        )
    return HardwareReport(
        system=system,
        release="test",
        machine=machine,
        processor="Test CPU",
        devices=devices,
    )


def make_runtime(
    eps: Iterable[str] = ("CPUExecutionProvider",),
    ort: Optional[FakeOrt] = None,
    plugin_devices: Optional[List[FakeDevice]] = None,
    version: str = "fake-1.0",
) -> RuntimeInfo:
    eps = list(eps)
    fake_ort = ort if ort is not None else FakeOrt(eps=eps)
    plugin_devices = list(plugin_devices or [])
    info = RuntimeInfo(
        ort=fake_ort,
        ort_available=True,
        ort_version=version,
        base_eps=list(eps),
        available_eps=list(eps),
    )
    if plugin_devices:
        info.plugin_devices["OpenVINOExecutionProvider"] = plugin_devices
        info.openvino_plugin_devices = [d.ep_metadata.get("ov_device", "unknown") for d in plugin_devices]
        if "OpenVINOExecutionProvider" not in info.available_eps:
            info.available_eps.append("OpenVINOExecutionProvider")
    return info
