"""Workload-aware tuning dimensions and honest system fingerprinting.

Benchmark/tuning keys include model hash, model architecture, backend, hardware
model, driver/firmware versions, runtime versions, batch size, input/output
sequence lengths, dtype, quantization, concurrency and power state. Unknown
values are recorded as ``"unknown"``/``"n/a"`` — never fabricated — and any
change to a key dimension invalidates cached tuning profiles.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from . import __version__
from .providers import all_providers
from .utils import model_fingerprint


def _sanitize(value: Any) -> str:
    text = str(value if value is not None else "unknown")
    cleaned = "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in text)
    return cleaned or "unknown"


@functools.lru_cache(maxsize=1)
def detect_power_state() -> str:
    """Best-effort power state without fabricating data."""
    override = os.environ.get("ANYNPU_POWER_STATE")
    if override:
        return str(override)
    system = platform.system().lower()
    try:
        if system == "darwin":
            proc = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=2
            )
            text = (proc.stdout or "").lower()
            if "ac power" in text or "ac attached" in text:
                return "ac"
            if "battery" in text:
                return "battery"
        elif system == "linux":
            base = Path("/sys/class/power_supply")
            if base.is_dir():
                for entry in sorted(base.glob("AC*")):
                    online = entry / "online"
                    if online.is_file():
                        return "ac" if online.read_text().strip() == "1" else "battery"
                for entry in sorted(base.glob("BAT*")):
                    status = entry / "status"
                    if status.is_file():
                        return "battery" if status.read_text().strip().lower() == "discharging" else "ac"
    except Exception:
        pass
    return "unknown"


def _package_versions(names: Any) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for name in sorted(set(names)):
        try:
            versions[name] = importlib.metadata.version(name)
        except Exception:
            continue
    return versions


def driver_system_fingerprint(driver: Any) -> Dict[str, Any]:
    """Collect the hardware/runtime/driver/firmware dimensions for cache keys."""
    hardware = driver.hardware
    runtime = driver.runtime
    device_parts = []
    for device in getattr(hardware, "devices", []) or []:
        device_parts.append(
            f"{device.kind}:{device.vendor}:{device.name}"
        )
    hardware_model = "|".join(
        [
            hardware.slug,
            hardware.processor or "unknown-cpu",
            f"mem={hardware.memory_gb if hardware.memory_gb is not None else 'unknown'}",
            ";".join(device_parts) or "no-extra-devices",
        ]
    )
    packages = _package_versions(
        {
            "onnxruntime",
            "onnxruntime-gpu",
            "onnxruntime-qnn",
            "onnxruntime-directml",
            "onnxruntime-ep-openvino",
            "onnxruntime-openvino",
            "anynpu",
        }
    )
    runtime_parts = [
        f"ort={getattr(runtime, 'ort_version', '') or 'not-installed'}",
        f"python={platform.python_version()}",
        f"anynpu={__version__}",
    ]
    for name, version in sorted(packages.items()):
        if name != "anynpu":
            runtime_parts.append(f"{name}={version}")
    runtime_versions = ";".join(runtime_parts)
    driver_version = os.environ.get("ANYNPU_DRIVER_VERSION") or "unknown"
    firmware_version = os.environ.get("ANYNPU_FIRMWARE_VERSION") or "unknown"
    power_state = detect_power_state()
    return {
        "platform": hardware.slug,
        "hardware_model": hardware_model,
        "runtime_versions": runtime_versions,
        "runtime_packages": packages,
        "driver_version": driver_version,
        "firmware_version": firmware_version,
        "power_state": power_state,
        "python": platform.python_version(),
        "onnxruntime": getattr(runtime, "ort_version", "") or "not-installed",
    }


def detect_model_architecture(model: Any) -> str:
    """Detect architecture from explicit metadata/config; never guess from names."""
    if not isinstance(model, (str, os.PathLike)):
        return "bytes"
    path = Path(model).expanduser()
    try:
        if path.is_dir():
            manifest_path = path / "anynpu.json"
            if manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    for key in ("architecture", "model_type"):
                        if isinstance(manifest.get(key), str) and manifest[key]:
                            return manifest[key]
                    if isinstance(manifest.get("framework"), str):
                        return f"bundle:{manifest['framework']}"
                except Exception:
                    pass
            config_path = path / "config.json"
            if config_path.is_file():
                try:
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    model_type = config.get("model_type")
                    architectures = config.get("architectures")
                    if isinstance(model_type, str) and model_type:
                        if isinstance(architectures, list) and architectures:
                            return f"{model_type}:{architectures[0]}"
                        return model_type
                    if isinstance(architectures, list) and architectures:
                        return str(architectures[0])
                except Exception:
                    pass
            if (path / "lowram.json").is_file():
                return "onnx-lowram-plan"
            return "directory"
        if path.suffix.lower() == ".onnx" and path.is_file():
            try:
                import onnx  # type: ignore

                proto = onnx.load(str(path), load_external_data=False)
                metadata = {item.key: item.value for item in proto.metadata_props}
                for key in ("architecture", "model_type"):
                    if metadata.get(key):
                        return str(metadata[key])
            except Exception:
                pass
            return "onnx-generic"
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix in (".pt", ".pth", ".torchscript"):
                return "torchscript"
            if suffix in (".joblib", ".pkl"):
                return "sklearn"
    except Exception:
        pass
    return "unknown"


def detect_quantization(model: Any) -> str:
    """Detect quantization from explicit metadata/ops; otherwise unknown."""
    if not isinstance(model, (str, os.PathLike)):
        return "unknown"
    path = Path(model).expanduser()
    try:
        if path.is_dir():
            manifest_path = path / "anynpu.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for key in ("quantization", "quantization_format"):
                    value = manifest.get(key)
                    if isinstance(value, str) and value:
                        return value
            config_path = path / "config.json"
            if config_path.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                quant = config.get("quantization_config")
                if isinstance(quant, dict):
                    return str(quant.get("quant_method") or "quantized")
            for candidate in (path / "model.onnx",):
                if candidate.is_file():
                    path = candidate
                    break
        if path.is_file() and path.suffix.lower() == ".onnx":
            try:
                import onnx  # type: ignore

                proto = onnx.load(str(path), load_external_data=False)
                metadata = {item.key: item.value for item in proto.metadata_props}
                for key in ("quantization", "quantization_format"):
                    if metadata.get(key):
                        return str(metadata[key])
                op_types = {node.op_type for node in proto.graph.node}
                if op_types & {"QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul", "QGemm"}:
                    return "qdq"
                if op_types & {"MatMulInteger", "MatMulIntegerToFloat", "DynamicQuantizeLinear", "ConvInteger"}:
                    return "dynamic_int8"
            except Exception:
                pass
    except Exception:
        pass
    return "unknown"


@dataclass(frozen=True)
class WorkloadDimensions:
    model_hash: str
    model_architecture: str
    backend: str
    hardware_model: str
    driver_version: str
    firmware_version: str
    runtime_versions: str
    batch_size: str
    input_sequence_length: str
    output_sequence_length: str
    dtype: str
    quantization: str
    concurrency: int
    power_state: str

    def cache_key(self, mode: str) -> str:
        """Canonical durable key used for workload-aware tuning profiles."""
        return (
            f"{self.model_hash}:arch={_sanitize(self.model_architecture)}"
            f":backend={_sanitize(self.backend)}"
            f":hw={_sanitize(self.hardware_model)}"
            f":drv={_sanitize(self.driver_version)}"
            f":fw={_sanitize(self.firmware_version)}"
            f":rt={_sanitize(self.runtime_versions)}"
            f":mode={_sanitize(mode)}"
            f":bs={_sanitize(self.batch_size)}"
            f":in={_sanitize(self.input_sequence_length)}"
            f":out={_sanitize(self.output_sequence_length)}"
            f":dtype={_sanitize(self.dtype)}"
            f":quant={_sanitize(self.quantization)}"
            f":conc={int(self.concurrency)}"
            f":pwr={_sanitize(self.power_state)}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkloadDimensions":
        return cls(
            model_hash=str(data["model_hash"]),
            model_architecture=str(data["model_architecture"]),
            backend=str(data["backend"]),
            hardware_model=str(data["hardware_model"]),
            driver_version=str(data["driver_version"]),
            firmware_version=str(data["firmware_version"]),
            runtime_versions=str(data["runtime_versions"]),
            batch_size=str(data["batch_size"]),
            input_sequence_length=str(data["input_sequence_length"]),
            output_sequence_length=str(data["output_sequence_length"]),
            dtype=str(data["dtype"]),
            quantization=str(data["quantization"]),
            concurrency=int(data["concurrency"]),
            power_state=str(data["power_state"]),
        )


def build_workload_dimensions(
    driver: Any,
    model: Any,
    *,
    model_hash: Optional[str] = None,
    backend: str = "onnxruntime",
    batch_size: Optional[int] = None,
    input_sequence_length: Optional[int] = None,
    output_sequence_length: Optional[int] = None,
    dtype: Optional[str] = None,
    quantization: Optional[str] = None,
    concurrency: int = 1,
    power_state: Optional[str] = None,
) -> WorkloadDimensions:
    """Build canonical workload dimensions from driver/model/args."""
    fingerprint = driver_system_fingerprint(driver)
    resolved_hash = model_hash if model_hash is not None else model_fingerprint(model)
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    return WorkloadDimensions(
        model_hash=str(resolved_hash),
        model_architecture=detect_model_architecture(model),
        backend=str(backend),
        hardware_model=str(fingerprint["hardware_model"]),
        driver_version=str(fingerprint["driver_version"]),
        firmware_version=str(fingerprint["firmware_version"]),
        runtime_versions=str(fingerprint["runtime_versions"]),
        batch_size=str(int(batch_size)) if batch_size is not None else "default",
        input_sequence_length=(
            str(int(input_sequence_length)) if input_sequence_length is not None else "n/a"
        ),
        output_sequence_length=(
            str(int(output_sequence_length)) if output_sequence_length is not None else "n/a"
        ),
        dtype=str(dtype or "auto"),
        quantization=str(quantization or detect_quantization(model)),
        concurrency=int(concurrency),
        power_state=str(power_state or fingerprint["power_state"]),
    )


def measured_workload_from_bundle(bundle: Any, batch_size: Optional[int] = None) -> Dict[str, Any]:
    """Record actual session input/output metadata and chosen batch size."""
    inputs = []
    try:
        for meta in bundle.inputs:
            inputs.append({"name": meta.name, "shape": list(meta.shape), "type": meta.type})
    except Exception:
        pass
    outputs = []
    try:
        for meta in bundle.outputs:
            outputs.append({"name": meta.name, "shape": list(meta.shape), "type": meta.type})
    except Exception:
        pass
    return {"batch_size": batch_size, "inputs": inputs, "outputs": outputs}


def provider_registry_snapshot() -> Dict[str, str]:
    return {spec.id: spec.contract_version for spec in all_providers()}
