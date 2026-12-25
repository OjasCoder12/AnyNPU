"""Hardware detection for NPUs across Windows, Linux, macOS and Android.

The detectors deliberately use only information a normal user process can
read: CIM/PnP queries on Windows, sysfs / procfs on Linux, sysctl on macOS.
Nothing here requires administrator/root privileges, installs anything or
changes system state.

Every OS detector splits into a thin probing function and a pure classifier
(``classify_windows``, ``classify_linux_pci``, ``classify_cpu``) so the rules
are easy to test on any machine.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import NPU, HardwareDevice, HardwareReport

CommandRunner = Callable[..., str]

# PCI vendor IDs for NPU / accelerator silicon.
_PCI_VENDORS: Dict[str, Tuple[str, str]] = {
    "0x8086": ("intel", "Intel NPU"),
    "0x1022": ("amd", "AMD Ryzen AI NPU"),
    "0x17cb": ("qualcomm", "Qualcomm Hexagon NPU"),
    "0x1e60": ("hailo", "Hailo AI accelerator"),
    "0x19e5": ("huawei", "Huawei Ascend NPU"),
    "0x14c3": ("mediatek", "MediaTek NPU"),
    "0x1d17": ("zhaoxin", "Zhaoxin NPU"),
}

_PCI_DRIVER_VENDORS: Dict[str, Tuple[str, str]] = {
    "intel_vpu": ("intel", "Intel NPU"),
    "amdxdna": ("amd", "AMD Ryzen AI NPU"),
    "hailo_pci": ("hailo", "Hailo AI accelerator"),
    "hailo": ("hailo", "Hailo AI accelerator"),
    "qcom": ("qualcomm", "Qualcomm Hexagon NPU"),
    "vpu": ("intel", "Intel NPU"),
}

_RUNTIME_HINTS: Dict[str, str] = {
    "apple": "coreml",
    "intel": "openvino",
    "qualcomm": "qnn",
    "amd": "vitisai",
    "android": "nnapi",
    "mediatek": "nnapi",
    "samsung": "nnapi",
    "google": "nnapi",
    "exynos": "nnapi",
}


def _run_command(args: Sequence[str], timeout: float = 6.0) -> str:
    """Run a read-only probe command, returning stdout or an empty string."""
    kwargs: Dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "timeout": timeout,
        "check": False,
    }
    try:
        if sys.version_info >= (3, 7):
            kwargs["text"] = True
            kwargs["encoding"] = "utf-8"
            kwargs["errors"] = "replace"
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            kwargs["creationflags"] = creationflags
        completed = subprocess.run(list(args), **kwargs)
        return completed.stdout or ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def _read_text(path: Path, limit: int = 65536) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit)
    except OSError:
        return ""


def _add_device(devices: List[HardwareDevice], device: HardwareDevice) -> None:
    """Add a device unless an equivalent or better one is already present."""
    for index, existing in enumerate(devices):
        if existing.kind != device.kind or existing.vendor != device.vendor:
            continue
        # Prefer confirmed over inferred; keep the first confirmed name.
        if existing.confirmed and not device.confirmed:
            return
        if device.confirmed and not existing.confirmed:
            devices[index] = device
            return
        # Same confidence and vendor: keep the more specific existing entry.
        if existing.name == device.name or "PCI" in existing.name or "Compute Accelerator" in existing.name:
            devices[index] = device
        return
    devices.append(device)


def _memory_gb_posix() -> Optional[float]:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round(pages * page_size / (1024**3), 1)
    except (ValueError, OSError, AttributeError):
        pass
    return None


# ---------------------------------------------------------------------------
# Pure classifiers (easy to unit test on any host)
# ---------------------------------------------------------------------------


def classify_cpu(cpu_name: str, system: str = "", machine: str = "") -> List[HardwareDevice]:
    """Infer which NPU an OEM/CPU model string implies.

    Only strong, well-known markers are used so the report does not claim an
    NPU on machines that do not have one. Confirmed devices from the OS always
    take precedence over these inferred entries.
    """
    cpu = (cpu_name or "").lower()
    system = (system or "").lower()
    machine = (machine or "").lower()
    devices: List[HardwareDevice] = []

    if system == "darwin" and (machine in ("arm64", "aarch64") or "apple m" in cpu or "apple a" in cpu):
        detail = cpu_name.strip() or "Apple Silicon"
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor="apple",
                name="Apple Neural Engine (ANE)",
                detail=f"Integrated in {detail}",
                confidence="confirmed" if machine in ("arm64", "aarch64") else "inferred",
                source="macOS Apple Silicon detection",
                runtime_hint="coreml",
            )
        )
        return devices

    # Intel Core Ultra (Meteor Lake, Arrow Lake, Lunar Lake, ...) ships an NPU.
    if "core" in cpu and "ultra" in cpu and "intel" in cpu:
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor="intel",
                name="Intel NPU (AI Boost)",
                detail=cpu_name.strip(),
                confidence="inferred",
                source="CPU model (Intel Core Ultra)",
                runtime_hint="openvino",
            )
        )

    # AMD Ryzen AI branded processors (Ryzen AI 300 / Max / 200 series).
    if "ryzen" in cpu and re.search(r"\bryzen\s+ai\b", cpu):
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor="amd",
                name="AMD Ryzen AI NPU",
                detail=cpu_name.strip(),
                confidence="inferred",
                source="CPU model (AMD Ryzen AI)",
                runtime_hint="vitisai",
            )
        )
    # Common Ryzen 7040/8040 laptops (Phoenix/Hawk Point) whose names do not
    # say "AI". HX desktop-replacement parts lack the NPU, so exclude them.
    elif re.search(r"ryzen\s+(?:9|7|5|3)\s+(?:pro\s+)?(?:7[6-9]4[05]|8[4-9]4[05])(?:u|hs|h)?\b", cpu) and not re.search(
        r"hx\b", cpu
    ):
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor="amd",
                name="AMD Ryzen AI NPU",
                detail=cpu_name.strip(),
                confidence="inferred",
                source="CPU model (Ryzen 7040/8040 family)",
                runtime_hint="vitisai",
            )
        )

    if "snapdragon" in cpu or ("qualcomm" in cpu and ("arm" in machine or "aarch64" in machine)):
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor="qualcomm",
                name="Qualcomm Hexagon NPU",
                detail=cpu_name.strip(),
                confidence="inferred",
                source="CPU/SoC model (Qualcomm Snapdragon)",
                runtime_hint="qnn",
            )
        )

    if any(token in cpu for token in ("rk3588", "rk3576", "rk3568", "rockchip")):
        devices.append(
            HardwareDevice(
                kind=NPU,
                vendor="rockchip",
                name="Rockchip NPU (RKNN)",
                detail=cpu_name.strip(),
                confidence="inferred",
                source="CPU/SoC model (Rockchip)",
                runtime_hint="rknn",
            )
        )

    return devices


def _classify_device_name(name: str, manufacturer: str = "") -> Optional[HardwareDevice]:
    """Map a PnP device name/manufacturer to an NPU device."""
    text = f"{name} {manufacturer}".lower()
    if not text.strip():
        return None
    if "hailo" in text:
        return HardwareDevice(
            kind=NPU,
            vendor="hailo",
            name="Hailo AI accelerator",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
        )
    if "ascend" in text or ("huawei" in text and ("npu" in text or "neural" in text)):
        return HardwareDevice(
            kind=NPU,
            vendor="huawei",
            name="Huawei Ascend NPU",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
        )
    if "ryzen ai" in text or "xdna" in text or "ai engine" in text or ("amd" in text and ("npu" in text or "ipu" in text)):
        return HardwareDevice(
            kind=NPU,
            vendor="amd",
            name="AMD Ryzen AI NPU",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
            runtime_hint="vitisai",
        )
    if ("intel" in text and any(t in text for t in ("ai boost", "npu", "vpu", "neural"))) or (
        "compute accelerator" in text and "intel" in text
    ):
        return HardwareDevice(
            kind=NPU,
            vendor="intel",
            name="Intel NPU (AI Boost)",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
            runtime_hint="openvino",
        )
    if any(t in text for t in ("hexagon", "snapdragon", "qualcomm")) and any(
        t in text for t in ("npu", "hexagon", "compute", "neural")
    ):
        return HardwareDevice(
            kind=NPU,
            vendor="qualcomm",
            name="Qualcomm Hexagon NPU",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
            runtime_hint="qnn",
        )
    if "mediatek" in text and ("apu" in text or "npu" in text):
        return HardwareDevice(
            kind=NPU,
            vendor="mediatek",
            name="MediaTek APU",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
        )
    if any(t in text for t in ("npu", "neural processor", "neural processing", "compute accelerator")):
        # Name says NPU but vendor is unknown; the caller can refine it using
        # the CPU vendor or manufacturer.
        vendor = "unknown"
        if "intel" in text:
            vendor = "intel"
        elif "amd" in text:
            vendor = "amd"
        elif "qualcomm" in text:
            vendor = "qualcomm"
        return HardwareDevice(
            kind=NPU,
            vendor=vendor,
            name="NPU Compute Accelerator",
            detail=name,
            confidence="confirmed",
            source="Windows PnP",
            runtime_hint=_RUNTIME_HINTS.get(vendor),
        )
    return None


def classify_windows(cpu_name: str, pnp_devices: Iterable[Any] = (), machine: str = "amd64") -> List[HardwareDevice]:
    """Build an NPU list from Windows CPU name and PnP device facts.

    ``pnp_devices`` may contain strings (friendly names) or dicts with
    ``FriendlyName``/``Name`` and ``Manufacturer`` keys, matching the JSON the
    PowerShell probe emits.
    """
    devices: List[HardwareDevice] = []
    cpu_devices = classify_cpu(cpu_name, system="Windows", machine=machine)
    cpu_vendor = ""
    for dev in cpu_devices:
        if dev.vendor in ("intel", "amd", "qualcomm"):
            cpu_vendor = dev.vendor
            break
    for item in pnp_devices or []:
        if isinstance(item, dict):
            name = str(item.get("FriendlyName") or item.get("Name") or item.get("friendly_name") or "")
            manufacturer = str(item.get("Manufacturer") or item.get("manufacturer") or "")
        else:
            name = str(item or "")
            manufacturer = ""
        found = _classify_device_name(name, manufacturer)
        if found is None:
            continue
        if found.vendor == "unknown" and cpu_vendor:
            found.vendor = cpu_vendor
            found.runtime_hint = _RUNTIME_HINTS.get(cpu_vendor)
            if cpu_vendor == "intel":
                found.name = "Intel NPU (AI Boost)"
            elif cpu_vendor == "amd":
                found.name = "AMD Ryzen AI NPU"
            elif cpu_vendor == "qualcomm":
                found.name = "Qualcomm Hexagon NPU"
        _add_device(devices, found)
    for dev in cpu_devices:
        _add_device(devices, dev)
    return devices


def classify_linux_pci(
    vendor_id: str,
    device_id: str = "",
    class_code: str = "",
    driver: str = "",
    address: str = "",
) -> Optional[HardwareDevice]:
    """Classify one Linux PCI/sysfs entry as an NPU if it is one."""
    vid = (vendor_id or "").lower().strip()
    cls = (class_code or "").lower().strip()
    drv = (driver or "").lower().strip()
    if vid and not vid.startswith("0x"):
        vid = "0x" + vid
    is_accel_class = cls.startswith("0x1200") or cls.startswith("0x120") or cls.startswith("1200")
    known = _PCI_VENDORS.get(vid)
    driver_match = _PCI_DRIVER_VENDORS.get(drv)
    if not driver_match and drv:
        for key, value in _PCI_DRIVER_VENDORS.items():
            if key in drv:
                driver_match = value
                break
    if not (is_accel_class or driver_match or (known and known[0] in ("hailo", "huawei"))):
        return None
    if driver_match:
        vendor, name = driver_match
    elif known:
        vendor, name = known
    else:
        vendor, name = "unknown", "PCI processing accelerator"
    where = f" at {address}" if address else ""
    detail = f"PCI {vid or '?'}:{(device_id or '?').lower()}{where}" + (f", driver {driver}" if driver else "")
    return HardwareDevice(
        kind=NPU,
        vendor=vendor,
        name=name,
        detail=detail,
        confidence="confirmed",
        source="Linux sysfs PCI scan",
        runtime_hint=_RUNTIME_HINTS.get(vendor),
    )


# ---------------------------------------------------------------------------
# OS probes
# ---------------------------------------------------------------------------


def _detect_macos(cpu_name: str = "", machine: str = "") -> Tuple[List[HardwareDevice], List[str]]:
    if not machine:
        machine = _run_command(["uname", "-m"]).strip()
    if not cpu_name:
        cpu_name = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    if not cpu_name:
        cpu_name = platform.processor()
    devices: List[HardwareDevice] = []
    for dev in classify_cpu(cpu_name, system="Darwin", machine=machine):
        _add_device(devices, dev)
    notes: List[str] = []
    if devices:
        notes.append(
            "Apple Silicon includes a Neural Engine; AnyNPU reaches it through Core ML (CoreMLExecutionProvider)."
        )
    else:
        notes.append("No Apple Neural Engine detected (Intel Macs do not have an ANE).")
    return devices, notes


def _powershell() -> Optional[str]:
    for candidate in ("powershell", "powershell.exe", "pwsh"):
        if _which(candidate):
            return candidate
    return None


def _which(program: str) -> Optional[str]:
    paths = os.environ.get("PATH", "").split(os.pathsep)
    exts = [""]
    if os.name == "nt":
        exts = [".exe", ".cmd", ".bat", ""]
    for directory in paths:
        for ext in exts:
            candidate = os.path.join(directory, program + ext)
            if os.path.isfile(candidate):
                return candidate
    return None


_WINDOWS_PROBE = r"""
$ErrorActionPreference = 'SilentlyContinue'
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$pnp = @()
try {
  $pnp = @(Get-PnpDevice -PresentOnly -ErrorAction Stop |
    Where-Object {
      $_.Class -match 'ComputeAccelerator|Neural' -or
      $_.FriendlyName -match 'NPU|Neural|AI Boost|Ryzen AI|Hexagon|Hailo|Ascend|XDNA|AI Engine|IPU|Compute Accelerator'
    } |
    Select-Object FriendlyName, Manufacturer, Class)
} catch {}
if ($pnp.Count -eq 0) {
  try {
    $pnp = @(Get-CimInstance Win32_PnPEntity -ErrorAction Stop |
      Where-Object {
        $_.Name -match 'NPU|Neural|AI Boost|Ryzen AI|Hexagon|Hailo|Ascend|XDNA|AI Engine|IPU|Compute Accelerator'
      } |
      Select-Object @{Name='FriendlyName';Expression={$_.Name}}, Manufacturer, Class)
  } catch {}
}
$mem = (Get-CimInstance Win32_ComputerSystem | Select-Object -First 1).TotalPhysicalMemory
@{ cpu = $cpu; pnp = @($pnp); memory_bytes = $mem } | ConvertTo-Json -Compress -Depth 4
"""


def _probe_windows(runner: CommandRunner = _run_command) -> Dict[str, Any]:
    shell = _powershell()
    if not shell:
        return {}
    out = runner([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _WINDOWS_PROBE])
    out = (out or "").strip()
    if not out:
        return {}
    # PowerShell may emit warnings before the JSON object.
    start = out.find("{")
    if start > 0:
        out = out[start:]
    try:
        data = json.loads(out)
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


def _detect_windows(
    runner: CommandRunner = _run_command,
    cpu_name: Optional[str] = None,
    pnp_devices: Optional[Iterable[Any]] = None,
    machine: Optional[str] = None,
) -> Tuple[List[HardwareDevice], List[str], str, Optional[float]]:
    facts: Dict[str, Any] = {}
    if cpu_name is None:
        facts = _probe_windows(runner)
    cpu = cpu_name if cpu_name is not None else str(facts.get("cpu") or platform.processor() or "")
    pnp = pnp_devices if pnp_devices is not None else facts.get("pnp") or []
    if isinstance(pnp, (str, dict)):
        pnp = [pnp]
    if not machine:
        machine = platform.machine()
    devices = classify_windows(cpu, pnp, machine=machine)
    notes: List[str] = []
    if not pnp and not devices:
        notes.append(
            "Windows PnP probe returned no NPU entries. If your PC has an NPU, update Windows and the NPU driver."
        )
    mem = None
    try:
        if facts.get("memory_bytes"):
            mem = round(float(facts["memory_bytes"]) / (1024**3), 1)
    except (TypeError, ValueError):
        mem = None
    return devices, notes, cpu, mem


def _read_sysfs(path: Path) -> str:
    return _read_text(path, limit=4096).strip()


def _detect_linux(
    root: Path,
    system_name: str = "Linux",
    cpu_name: str = "",
    machine: str = "",
) -> Tuple[List[HardwareDevice], List[str], str]:
    devices: List[HardwareDevice] = []
    notes: List[str] = []
    cpu = cpu_name or ""
    cpuinfo = _read_text(root / "proc/cpuinfo", limit=262144)
    for line in cpuinfo.splitlines():
        if line.lower().startswith(("model name", "hardware", "processor")) and ":" in line:
            key, value = line.split(":", 1)
            value = value.strip()
            if key.strip().lower() == "processor" and not value:
                continue
            if value and not value.isdigit():
                cpu = value
                if key.strip().lower() == "model name":
                    break
    if not cpu:
        for candidate in ("sys/firmware/devicetree/base/model", "proc/device-tree/model"):
            value = _read_sysfs(root / candidate).rstrip("\x00").strip()
            if value:
                cpu = value
                break
    cpu = cpu or platform.processor() or ""

    # 1) PCI processing accelerators (Intel NPU, AMD XDNA, Hailo, Ascend ...).
    pci_root = root / "sys" / "bus" / "pci" / "devices"
    if pci_root.is_dir():
        try:
            entries = sorted(pci_root.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        for entry in entries:
            vendor_id = _read_sysfs(entry / "vendor")
            device_id = _read_sysfs(entry / "device")
            class_code = _read_sysfs(entry / "class")
            driver = ""
            driver_link = entry / "driver"
            try:
                if driver_link.exists():
                    driver = os.path.basename(os.path.realpath(str(driver_link)))
            except OSError:
                driver = ""
            dev = classify_linux_pci(vendor_id, device_id, class_code, driver, address=entry.name)
            if dev is not None:
                _add_device(devices, dev)

    # 2) Linux accel subsystem (/sys/class/accel/accelX), used by newer drivers.
    accel_root = root / "sys" / "class" / "accel"
    if accel_root.is_dir():
        try:
            entries = sorted(accel_root.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        for entry in entries:
            driver = ""
            try:
                if (entry / "device" / "driver").exists():
                    driver = os.path.basename(os.path.realpath(str(entry / "device" / "driver")))
            except OSError:
                driver = ""
            vendor_id = _read_sysfs(entry / "device" / "vendor")
            device_id = _read_sysfs(entry / "device" / "device")
            class_code = _read_sysfs(entry / "device" / "class") or "0x120000"
            dev = classify_linux_pci(vendor_id, device_id, class_code, driver, address=entry.name)
            if dev is None:
                # An accel-class device with an unknown vendor is still an NPU.
                dev = HardwareDevice(
                    kind=NPU,
                    vendor="unknown",
                    name="Linux accel device",
                    detail=f"/sys/class/accel/{entry.name}" + (f", driver {driver}" if driver else ""),
                    confidence="confirmed",
                    source="Linux accel subsystem",
                )
            else:
                dev.source = "Linux accel subsystem"
            _add_device(devices, dev)

    # 3) Rockchip RKNN runtime device node (if present) or device-tree model.
    if (root / "dev" / "rknpu").exists() or (root / "dev" / "rknpu0").exists():
        _add_device(
            devices,
            HardwareDevice(
                kind=NPU,
                vendor="rockchip",
                name="Rockchip NPU (RKNN)",
                detail="RKNN device node present",
                confidence="confirmed",
                source="Linux /dev/rknpu",
                runtime_hint="rknn",
            ),
        )

    for dev in classify_cpu(cpu, system=system_name, machine=machine or platform.machine()):
        _add_device(devices, dev)

    if system_name == "Android":
        # On Android every accelerator is reached through NNAPI from ONNX Runtime.
        for dev in devices:
            if dev.kind == NPU:
                dev.runtime_hint = "nnapi"
        if not any(d.vendor == "qualcomm" for d in devices) and any(
            token in cpu.lower() for token in ("qualcomm", "snapdragon", "qcom")
        ):
            _add_device(
                devices,
                HardwareDevice(
                    kind=NPU,
                    vendor="qualcomm",
                    name="Qualcomm Hexagon NPU",
                    detail=cpu,
                    confidence="inferred",
                    source="Android SoC properties",
                    runtime_hint="nnapi",
                ),
            )
        if not devices:
            devices.append(
                HardwareDevice(
                    kind=NPU,
                    vendor="android",
                    name="Android NNAPI accelerators",
                    detail="NPU/DSP/GPU accelerators are exposed through NNAPI on supported devices",
                    confidence="inferred",
                    source="Android detection",
                    runtime_hint="nnapi",
                )
            )
        notes.append("On Android the NPU is reached through NNAPI; the exact accelerator depends on the vendor driver.")

    if not cpuinfo and not pci_root.exists():
        notes.append("Linux /proc and /sys are not readable; NPU detection may be incomplete in this sandbox/container.")
    return devices, notes, cpu


def _android_facts(root: Path) -> Optional[Dict[str, str]]:
    """Return Android build facts when running on Android/Termux, else None."""
    if os.environ.get("ANDROID_ROOT") or (root / "system" / "build.prop").is_file():
        props: Dict[str, str] = {}
        text = _read_text(root / "system" / "build.prop", limit=200000)
        for line in text.splitlines():
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                props[key.strip()] = value.strip()
        return props
    return None


def detect_hardware(
    system: Optional[str] = None,
    machine: Optional[str] = None,
    cpu_name: Optional[str] = None,
    runner: CommandRunner = _run_command,
    root: Optional[str] = None,
    pnp_devices: Optional[Iterable[Any]] = None,
) -> HardwareReport:
    """Detect NPUs and other accelerators on this machine.

    The keyword arguments are primarily for tests and for embedding AnyNPU in
    environments where platform probing should be overridden.
    """
    system = system or platform.system()
    machine = machine or platform.machine()
    root_path = Path(root) if root else Path("/")
    notes: List[str] = []
    devices: List[HardwareDevice] = []
    cpu = cpu_name or ""
    memory_gb: Optional[float] = None
    release = platform.release()

    if system == "Darwin":
        devices, notes = _detect_macos(cpu_name=cpu_name or "", machine=machine)
        if not cpu:
            cpu = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or platform.processor()
        memory_gb = _memory_gb_posix()
        release = _run_command(["sw_vers", "-productVersion"]).strip() or release
    elif system == "Windows":
        devices, notes, probed_cpu, memory_gb = _detect_windows(
            runner=runner, cpu_name=cpu_name, pnp_devices=pnp_devices, machine=machine
        )
        cpu = cpu or probed_cpu
        release = platform.release()
    elif system in ("Linux", "Android") or root is not None:
        android = _android_facts(root_path)
        effective_system = "Android" if (system == "Android" or android is not None) else "Linux"
        devices, notes, probed_cpu = _detect_linux(
            root_path,
            system_name=effective_system,
            cpu_name=cpu_name or "",
            machine=machine,
        )
        cpu = cpu or probed_cpu
        memory_gb = _memory_gb_posix() if root is None else None
        system = effective_system
        if effective_system == "Linux" and not devices:
            notes.append(
                "No NPU detected. NPU EPs may still be usable if a vendor runtime detects hardware that sysfs hides."
            )
    else:
        for dev in classify_cpu(cpu or platform.processor(), system=system, machine=machine):
            _add_device(devices, dev)
        notes.append(f"Hardware detection is limited on {system}; relying on CPU model heuristics and runtime probes.")

    # Never duplicate NPU/GPU/CPU entries with the same vendor+kind from
    # multiple sources; _add_device already merged them in OS probes.
    return HardwareReport(
        system=system,
        release=release,
        machine=machine,
        processor=cpu or platform.processor() or "",
        devices=devices,
        notes=notes,
        memory_gb=memory_gb,
    )
