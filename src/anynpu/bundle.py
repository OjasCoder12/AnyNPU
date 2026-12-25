"""Portable AnyNPU model bundles and ONNX model-path resolution.

A bundle is a directory with an ``anynpu.json`` manifest and the model file(s)
it references. Bundles let ``anynpu import`` produce one directory that can be
copied, shared or uploaded as a GitHub release asset and then used directly by
``anynpu run``, ``anynpu tune``, ``anynpu serve``, ``anynpu prepare`` and
``anynpu infer``.

Manifest format::

    {
      "format": "anynpu-model-bundle-v1",
      "name": "resnet50",
      "framework": "onnx",              # onnx | torchscript | hf | sklearn
      "model": "model.onnx",            # relative file, local dir, or HF repo id
      "task": "image-classification",   # optional (Hugging Face pipelines)
      "source": "hf:org/repo",
      "created_at": "2026-...",
      "anynpu_version": "0.4.0"
    }
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .errors import ModelError

MANIFEST_FILENAME = "anynpu.json"
BUNDLE_FORMAT = "anynpu-model-bundle-v1"
FRAMEWORKS = ("onnx", "torchscript", "hf", "sklearn")


def read_manifest(path_or_dir: Any) -> Optional[Dict[str, Any]]:
    """Return the bundle manifest for a directory, or ``None`` if absent/invalid."""
    if not isinstance(path_or_dir, (str, os.PathLike)):
        return None
    directory = Path(path_or_dir).expanduser()
    if not directory.is_dir():
        return None
    manifest_path = directory / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != BUNDLE_FORMAT:
        return None
    if data.get("framework") not in FRAMEWORKS:
        return None
    return data


def is_bundle(path_or_dir: Any) -> bool:
    return read_manifest(path_or_dir) is not None


def _safe_bundle_path(directory: Path, relative: str) -> Path:
    base = directory.resolve()
    target = (base / relative).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ModelError(
            f"Bundle at {directory} references a model path outside the bundle directory: {relative!r}"
        ) from exc
    return target


def bundle_local_file(bundle_dir: Any, manifest: Optional[Dict[str, Any]] = None) -> Path:
    """Resolve a file-based bundle member (onnx/torchscript/sklearn) to an absolute path."""
    directory = Path(bundle_dir).expanduser()
    data = manifest if manifest is not None else read_manifest(directory)
    if data is None:
        raise ModelError(
            f"{directory} is not an AnyNPU model bundle (missing or invalid {MANIFEST_FILENAME})."
        )
    relative = data.get("model")
    if not isinstance(relative, str) or not relative:
        raise ModelError(f"Bundle {directory} has no 'model' entry in its manifest.")
    target = _safe_bundle_path(directory, relative)
    if not target.is_file():
        raise ModelError(f"Bundle {directory} is missing its model file: {target}")
    return target


def resolve_onnx_model_path(model: Any) -> Any:
    """Resolve an ONNX bundle directory to its ONNX file; pass other inputs through."""
    if not isinstance(model, (str, os.PathLike)):
        return model
    path = Path(model).expanduser()
    if not path.is_dir():
        return model
    manifest = read_manifest(path)
    if manifest is None:
        return model
    framework = manifest.get("framework")
    if framework != "onnx":
        raise ModelError(
            f"Model bundle {path} uses framework {framework!r}, not ONNX. "
            "Use `anynpu infer` for universal models, or convert/import it as ONNX for NPU execution."
        )
    return str(bundle_local_file(path, manifest))


def bundle_display_name(path: Any) -> str:
    """Best-effort human name for a model or bundle path."""
    if isinstance(path, (str, os.PathLike)):
        p = Path(path).expanduser()
        manifest = read_manifest(p) if p.is_dir() else None
        if manifest and isinstance(manifest.get("name"), str) and manifest["name"]:
            return manifest["name"]
        try:
            resolved = resolve_onnx_model_path(p)
            if isinstance(resolved, (str, os.PathLike)):
                return Path(resolved).name
        except Exception:
            pass
        return p.name
    return "<bytes>"


def build_manifest(
    *,
    name: str,
    framework: str,
    model: str,
    source: str,
    task: Optional[str] = None,
    notes: Optional[list] = None,
    inputs: Optional[list] = None,
    outputs: Optional[list] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from . import __version__

    if framework not in FRAMEWORKS:
        raise ModelError(f"Unsupported bundle framework {framework!r}; expected one of {', '.join(FRAMEWORKS)}.")
    manifest: Dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "name": name,
        "framework": framework,
        "model": model,
        "source": source,
        "task": task,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anynpu_version": __version__,
    }
    if notes:
        manifest["notes"] = list(notes)
    if inputs is not None:
        manifest["inputs"] = inputs
    if outputs is not None:
        manifest["outputs"] = outputs
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(bundle_dir: Any, manifest: Dict[str, Any]) -> Path:
    directory = Path(bundle_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / MANIFEST_FILENAME
    target.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target
