"""`anynpu doctor`: one screen that explains what this PC can accelerate and how."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import __version__
from .driver import NPUDriver
from .models import NPU, PlatformInfo
from ._native import native_status
from .providers import plugin_diagnostics, plugin_errors
from .training import probe_training_devices
from .utils import format_table


def build_doctor_report(driver: NPUDriver, include_training: bool = True) -> Dict[str, Any]:
    """Return a JSON-serializable capability report for this machine."""
    statuses = driver.statuses()
    provider_rows: List[Dict[str, Any]] = []
    for row in statuses:
        spec = row["spec"]
        avail = row["availability"]
        provider_rows.append(
            {
                **spec.to_dict(),
                "available": avail.available,
                "score": row["score"],
                "mode": avail.mode,
                "ep_name": avail.ep_name,
                "devices": avail.devices,
                "reason": avail.reason,
                "install_hint": avail.install_hint,
                "hardware_match": avail.hardware_match,
            }
        )
    plan = driver.plan(provider=None, allow_fallback=True, strict_npu=False)
    recommended = plan.candidates[0] if plan.candidates else None
    training: Optional[Dict[str, Any]] = None
    if include_training:
        try:
            training = probe_training_devices().to_dict()
        except Exception as exc:  # pragma: no cover
            training = {"torch_available": False, "notes": [f"training probe failed: {exc}"], "devices": []}
    return {
        "anynpu_version": __version__,
        "platform": PlatformInfo.current().to_dict(),
        "hardware": driver.hardware.to_dict(),
        "runtime": driver.runtime.to_dict(),
        "providers": provider_rows,
        "recommended_provider": None
        if recommended is None
        else {
            "provider_id": recommended.id,
            "name": recommended.spec.name,
            "tier": recommended.spec.tier,
            "score": recommended.score,
            "reason": recommended.availability.reason,
            "hardware_match": recommended.hardware_match,
        },
        "training": training,
        "plugin_errors": plugin_errors(),
        "plugin_diagnostics": plugin_diagnostics(),
        "native_core": native_status(),
    }


def _status_mark(available: bool) -> str:
    return "READY" if available else "not available"


def render_doctor_text(report: Dict[str, Any]) -> str:
    """Render the doctor report as a compact, plain-text terminal report."""
    lines: List[str] = []
    platform = report.get("platform", {})
    hardware = report.get("hardware", {})
    runtime = report.get("runtime", {})
    lines.append(f"AnyNPU doctor {report.get('anynpu_version', '')}".strip())
    lines.append("")
    lines.append("SYSTEM")
    proc = hardware.get("processor") or platform.get("processor") or "unknown CPU"
    mem = hardware.get("memory_gb")
    mem_text = f", {mem} GB RAM" if mem else ""
    lines.append(
        f"  {platform.get('system', '?')} {platform.get('release', '')} | {platform.get('machine', '?')} | {proc}{mem_text}"
    )
    lines.append(f"  Python {platform.get('python', '?')} | ONNX Runtime {runtime.get('ort_version') or 'not installed'}")
    if runtime.get("ort_available"):
        lines.append("  Execution providers in this build: " + (", ".join(runtime.get("base_eps", [])) or "none"))
    if runtime.get("openvino_plugin_devices"):
        lines.append("  OpenVINO plugin devices: " + ", ".join(runtime["openvino_plugin_devices"]))

    lines.append("")
    lines.append("NPU HARDWARE")
    npus = hardware.get("npus", [])
    if npus:
        for device in npus:
            lines.append(
                f"  - {device['name']} [{device['confidence']}] | {device.get('detail') or device.get('vendor', '')}"
                f" | source: {device.get('source', '')}"
            )
    else:
        lines.append("  - No NPU detected.")
    for note in hardware.get("notes", []):
        lines.append(f"  note: {note}")
    for note in runtime.get("notes", []):
        lines.append(f"  note: {note}")
    for name, error in (runtime.get("errors") or {}).items():
        lines.append(f"  runtime note ({name}): {error}")

    lines.append("")
    lines.append("EXECUTION PROVIDERS")
    rows = report.get("providers", [])
    npu_rows = [row for row in rows if row.get("tier") == NPU]
    other_rows = [row for row in rows if row.get("tier") != NPU]
    if npu_rows:
        table_rows = []
        for row in npu_rows:
            table_rows.append(
                [
                    row["id"],
                    "NPU",
                    _status_mark(row["available"]),
                    str(row["score"]),
                    (row.get("ep_name") or "-") if row["available"] else "not installed",
                ]
            )
        lines.append(format_table(["Provider", "Tier", "Status", "Score", "Execution provider"], table_rows))
    lines.append("")
    other_available = [row for row in other_rows if row["available"]]
    if other_available:
        lines.append("  Other available accelerators:")
        for row in other_available:
            lines.append(f"  - {row['id']} ({row['tier']}): {row['reason']}")
    unavailable_other = [row["id"] for row in other_rows if not row["available"] and row["id"] != "cpu"]
    if unavailable_other:
        lines.append("  Not installed (optional fallbacks): " + ", ".join(unavailable_other))

    hints = [row for row in npu_rows if not row["available"] and row.get("install_hint")]
    if hints:
        lines.append("")
        lines.append("HOW TO ENABLE THE NPU")
        for row in hints:
            lines.append(f"  {row['id']}: {row['install_hint']}")

    lines.append("")
    recommended = report.get("recommended_provider")
    if recommended:
        lines.append("RECOMMENDED FOR INFERENCE")
        lines.append(f"  {recommended['provider_id']} - {recommended['name']} ({recommended['tier']})")
        lines.append(f"  {recommended['reason']}")
        if recommended["tier"] != NPU and npus:
            lines.append(
                "  The detected NPU has no usable execution provider yet; install one from the hints above."
            )
    else:
        lines.append("RECOMMENDED FOR INFERENCE")
        lines.append("  None. Install ONNX Runtime and a provider: pip install \"anynpu[ort]\"")

    training = report.get("training")
    if training is not None:
        lines.append("")
        lines.append("TRAINING")
        if not training.get("torch_available"):
            lines.append("  PyTorch is not installed.")
            for note in training.get("notes", []):
                lines.append(f"  {note}")
        else:
            lines.append(f"  PyTorch {training.get('torch_version', '?')} | selected device: {training.get('selected_device') or 'none'}")
            available = [d for d in training.get("devices", []) if d.get("available")]
            if available:
                lines.append(
                    format_table(
                        ["Device", "Kind", "Name", "Backend", "Native NPU training"],
                        [
                            [
                                d["id"],
                                d["kind"],
                                d["name"],
                                d["backend"],
                                "yes" if d.get("native_training") and d["kind"] == "npu" else "no",
                            ]
                            for d in available
                        ],
                    )
                )
            for note in training.get("notes", []):
                lines.append(f"  note: {note}")
            lines.append("  Train now: anynpu train --demo   (or anynpu train your_script.py)")

    plugin_errors = report.get("plugin_errors") or []
    if plugin_errors:
        lines.append("")
        lines.append("PROVIDER PLUGINS")
        for error in plugin_errors:
            lines.append(f"  - {error}")
    native = report.get("native_core") or {}
    lines.append("")
    lines.append("RUST NATIVE CORE")
    if native.get("available"):
        lines.append(
            f"  available (C ABI {native.get('abi_version')}): {native.get('path')}"
        )
    else:
        lines.append(f"  not built/unavailable: {native.get('error', 'unknown')}")
    return "\n".join(lines)
