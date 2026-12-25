"""Hardware detection rules: pure classifiers and OS probes with fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anynpu import detect
from anynpu.detect import (
    classify_cpu,
    classify_linux_pci,
    classify_windows,
    detect_hardware,
)


def _pci_entry(root: Path, address: str, vendor: str, device: str, cls: str, driver: str = "") -> None:
    # Windows paths cannot contain ':' so sanitize PCI addresses in fixtures.
    base = root / "sys" / "bus" / "pci" / "devices" / address.replace(":", "_")
    base.mkdir(parents=True, exist_ok=True)
    (base / "vendor").write_text(vendor + "\n")
    (base / "device").write_text(device + "\n")
    (base / "class").write_text(cls + "\n")
    if driver:
        driver_dir = root / "sys" / "bus" / "pci" / "drivers" / driver
        driver_dir.mkdir(parents=True, exist_ok=True)
        (base / "driver").symlink_to(driver_dir)


# -- macOS / CPU heuristics -------------------------------------------------


def test_apple_silicon_reports_neural_engine():
    devices = classify_cpu("Apple M1", system="Darwin", machine="arm64")
    assert len(devices) == 1
    assert devices[0].vendor == "apple"
    assert devices[0].confidence == "confirmed"
    assert devices[0].runtime_hint == "coreml"
    assert devices[0].is_npu


def test_intel_mac_has_no_neural_engine():
    devices = classify_cpu("Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz", system="Darwin", machine="x86_64")
    assert devices == []


def test_detect_hardware_macos_apple_silicon():
    report = detect_hardware(system="Darwin", machine="arm64", cpu_name="Apple M1")
    assert report.has_npu
    assert report.npus[0].vendor == "apple"
    assert "Apple Neural Engine" in report.npus[0].name
    assert any("Core ML" in note for note in report.notes)


def test_detect_hardware_intel_mac_has_no_npu():
    report = detect_hardware(system="Darwin", machine="x86_64", cpu_name="Intel(R) Core(TM) i7-9750H")
    assert not report.has_npu
    assert any("No Apple Neural Engine" in note for note in report.notes)


@pytest.mark.parametrize(
    "cpu, vendor",
    [
        ("Intel(R) Core(TM) Ultra 7 155H", "intel"),
        ("Intel(R) Core(TM) Ultra 9 288V", "intel"),
        ("AMD Ryzen AI 9 HX 370 w/ Radeon 890M", "amd"),
        ("AMD Ryzen AI Max+ 395", "amd"),
        ("AMD Ryzen 7 7840U w/ Radeon 780M Graphics", "amd"),
        ("AMD Ryzen 9 8945HS", "amd"),
        ("Qualcomm Snapdragon X Elite - X1E-80-100", "qualcomm"),
        ("Rockchip RK3588", "rockchip"),
    ],
)
def test_cpu_models_with_npus(cpu, vendor):
    devices = classify_cpu(cpu, system="Windows", machine="amd64")
    assert any(d.vendor == vendor for d in devices), (cpu, devices)


@pytest.mark.parametrize(
    "cpu",
    [
        "12th Gen Intel(R) Core(TM) i7-12700H",
        "Intel(R) Xeon(R) Silver 4314",
        "AMD Ryzen 9 7945HX with Radeon Graphics",  # Dragon Range: no NPU
        "AMD EPYC 7763 64-Core Processor",
        "Apple M2",
    ],
)
def test_cpus_without_npus(cpu):
    # Apple M2 is only an ANE when running macOS/arm64, not a generic x86 CPU.
    assert classify_cpu(cpu, system="Linux", machine="x86_64") == []


# -- Windows classifier -----------------------------------------------------


def test_windows_confirmed_pnp_beats_inferred_cpu():
    devices = classify_windows(
        "Intel(R) Core(TM) Ultra 7 155H",
        [{"FriendlyName": "Intel(R) AI Boost", "Manufacturer": "Intel Corporation"}],
    )
    assert len(devices) == 1
    assert devices[0].vendor == "intel"
    assert devices[0].confidence == "confirmed"
    assert devices[0].runtime_hint == "openvino"


def test_windows_amd_generic_npu_name_uses_manufacturer():
    devices = classify_windows(
        "AMD Ryzen AI 9 365",
        [{"FriendlyName": "NPU Compute Accelerator Device", "Manufacturer": "Advanced Micro Devices, Inc."}],
    )
    assert len(devices) == 1
    assert devices[0].vendor == "amd"
    assert devices[0].confidence == "confirmed"
    assert devices[0].runtime_hint == "vitisai"


def test_windows_qualcomm_hexagon_pnp():
    devices = classify_windows(
        "Snapdragon(R) X Elite - X1E80100",
        ["Qualcomm(R) Hexagon(TM) NPU"],
        machine="arm64",
    )
    assert any(d.vendor == "qualcomm" and d.confidence == "confirmed" for d in devices)


def test_windows_unknown_npu_name_uses_cpu_vendor():
    devices = classify_windows(
        "Intel(R) Core(TM) Ultra 5 125H",
        ["NPU Compute Accelerator Device"],
    )
    assert any(d.vendor == "intel" and d.confidence == "confirmed" for d in devices)


def test_windows_ignores_unrelated_pnp_devices():
    devices = classify_windows(
        "Intel(R) Core(TM) i5-1235U",
        ["Intel(R) Iris(R) Xe Graphics", "Realtek High Definition Audio"],
        machine="amd64",
    )
    assert devices == []


def test_windows_probe_parses_powershell_json(monkeypatch):
    payload = {
        "cpu": "Snapdragon(R) X Elite - X1E80100 - Qualcomm(R) Oryon(TM) CPU",
        "pnp": [
            {"FriendlyName": "Qualcomm(R) Hexagon(TM) NPU", "Manufacturer": "Qualcomm", "Class": "ComputeAccelerator"}
        ],
        "memory_bytes": 16 * 1024**3,
    }

    def fake_runner(args, timeout=6.0):
        return "warning line\n" + json.dumps(payload)

    monkeypatch.setattr(detect, "_powershell", lambda: "powershell")
    report = detect_hardware(system="Windows", machine="arm64", runner=fake_runner)
    assert report.has_npu
    assert report.npus[0].vendor == "qualcomm"
    assert report.npus[0].confidence == "confirmed"
    assert report.memory_gb == 16.0
    assert "Snapdragon" in report.processor


def test_windows_probe_handles_missing_powershell(monkeypatch):
    monkeypatch.setattr(detect, "_powershell", lambda: None)
    report = detect_hardware(
        system="Windows",
        machine="amd64",
        cpu_name="Intel(R) Core(TM) Ultra 7 155H",
        pnp_devices=[],
    )
    assert report.npus and report.npus[0].vendor == "intel"
    assert report.npus[0].confidence == "inferred"


def test_windows_supplied_pnp_facts_in_detect_hardware():
    report = detect_hardware(
        system="Windows",
        machine="amd64",
        cpu_name="AMD Ryzen AI 9 365",
        pnp_devices=["AMD Ryzen AI NPU"],
    )
    assert report.npus[0].confidence == "confirmed"
    assert report.npus[0].vendor == "amd"


# -- Linux classifier / sysfs ----------------------------------------------


@pytest.mark.parametrize(
    "vendor, cls, driver, expected",
    [
        ("0x8086", "0x120000", "intel_vpu", "intel"),
        ("0x1022", "0x120000", "amdxdna", "amd"),
        ("0x17cb", "0x120000", "", "qualcomm"),
        ("0x1e60", "0x120000", "hailo_pci", "hailo"),
        ("0x19e5", "0x120000", "", "huawei"),
        ("0xabcd", "0x120000", "", "unknown"),
    ],
)
def test_linux_pci_accelerator_classification(vendor, cls, driver, expected):
    device = classify_linux_pci(vendor, "0x0001", cls, driver, address="0000:00:0b.0")
    assert device is not None
    assert device.vendor == expected
    assert device.confidence == "confirmed"


def test_linux_pci_driver_detection_without_class():
    device = classify_linux_pci("0x8086", "0x7d1d", "0xff0000", "intel_vpu")
    assert device is not None and device.vendor == "intel"


def test_linux_pci_ignores_gpu_and_other_devices():
    assert classify_linux_pci("0x10de", "0x2684", "0x030000", "nvidia") is None
    assert classify_linux_pci("0x8086", "0x51fd", "0x060000", "") is None


def test_detect_linux_sysfs_intel_npu(tmp_path):
    _pci_entry(tmp_path, "0000:00:0b.0", "0x8086", "0x7d1d", "0x120000", "intel_vpu")
    # A VGA GPU must be ignored.
    _pci_entry(tmp_path, "0000:00:02.0", "0x8086", "0x7d55", "0x030000", "i915")
    report = detect_hardware(
        system="Linux",
        machine="x86_64",
        cpu_name="Intel(R) Core(TM) Ultra 7 155H",
        root=str(tmp_path),
    )
    assert len(report.npus) == 1
    intel = report.npus[0]
    assert intel.vendor == "intel"
    assert intel.confidence == "confirmed"
    assert intel.source == "Linux sysfs PCI scan"
    assert intel.runtime_hint == "openvino"


def test_detect_linux_sysfs_amd_npu(tmp_path):
    _pci_entry(tmp_path, "0000:c1:00.0", "0x1022", "0x1502", "0x120000", "amdxdna")
    report = detect_hardware(system="Linux", machine="x86_64", cpu_name="AMD Ryzen AI 9 HX 370", root=str(tmp_path))
    assert len(report.npus) == 1
    assert report.npus[0].vendor == "amd"
    assert report.npus[0].confidence == "confirmed"


def test_detect_linux_accel_subsystem_unknown_vendor(tmp_path):
    accel = tmp_path / "sys" / "class" / "accel" / "accel0" / "device"
    accel.mkdir(parents=True)
    (accel / "vendor").write_text("0x1234\n")
    (accel / "class").write_text("0x120000\n")
    report = detect_hardware(system="Linux", machine="x86_64", cpu_name="Generic CPU", root=str(tmp_path))
    assert report.has_npu
    assert report.npus[0].source == "Linux accel subsystem"


def test_detect_linux_rockchip_device_node(tmp_path):
    (tmp_path / "dev").mkdir(parents=True)
    (tmp_path / "dev" / "rknpu").write_text("")
    report = detect_hardware(system="Linux", machine="aarch64", cpu_name="Rockchip RK3588", root=str(tmp_path))
    assert len(report.npus) == 1
    assert report.npus[0].vendor == "rockchip"
    assert report.npus[0].confidence == "confirmed"
    assert report.npus[0].runtime_hint == "rknn"


def test_detect_linux_android_build_prop(tmp_path):
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "build.prop").write_text("ro.product.model=Pixel Test\nro.board.platform=kalama\n")
    report = detect_hardware(
        system="Linux",
        machine="aarch64",
        cpu_name="Qualcomm Snapdragon 8 Gen 3",
        root=str(tmp_path),
    )
    assert report.system == "Android"
    assert report.has_npu
    assert any(d.vendor == "qualcomm" for d in report.npus)
    assert any("NNAPI" in note for note in report.notes)


def test_detect_linux_without_sysfs_notes_incomplete(tmp_path):
    report = detect_hardware(system="Linux", machine="x86_64", cpu_name="Generic CPU", root=str(tmp_path))
    assert not report.has_npu
    assert any("not readable" in note for note in report.notes)


def test_hardware_report_slug_and_json():
    report = detect_hardware(system="Darwin", machine="arm64", cpu_name="Apple M3")
    data = report.to_dict()
    assert report.slug == "macos-arm64"
    assert data["npus"][0]["vendor"] == "apple"
    assert data["npus"][0]["runtime_hint"] == "coreml"
