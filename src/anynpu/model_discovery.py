"""Discover local Hugging Face-style model directories for the AnyNPU console.

The console and desktop app use this to auto-detect local models without
requiring the user to type a path. Detection is deliberately shallow and
cheap: it checks configured/allowed roots and their immediate children for a
``config.json`` with weight files, plus Hugging Face cache ``snapshots``.

Default roots: ``./models``, ``~/models``, ``~/Models``, ``~/.anynpu/models``
and the Hugging Face hub cache (``HF_HUB_CACHE`` / ``HUGGINGFACE_HUB_CACHE`` /
``HF_HOME/hub`` / ``~/.cache/huggingface/hub``). Additional roots come from
``ANYNPU_MODELS_DIRS`` (``os.pathsep``-separated) and ``--models-dir`` flags.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

MODELS_DIRS_ENV = "ANYNPU_MODELS_DIRS"
_WEIGHT_INDEX_FILES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "spiece.model",
)
_SKIP_CHILD_DIRS = {
    "node_modules",
    "__pycache__",
    "venv",
    ".venv",
    "dist",
    "build",
    "target",
}
_MAX_ROOTS = 16
_MAX_CANDIDATES = 500
_MAX_MODELS = 50


def _candidate_roots(extra_dirs: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    roots: List[Dict[str, Any]] = []
    seen: set = set()

    def add(raw: Any, source: str) -> None:
        if raw is None or raw == "":
            return
        try:
            path = Path(str(raw)).expanduser()
        except (TypeError, ValueError):
            return
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            return
        seen.add(key)
        roots.append({"path": path, "source": source, "exists": path.is_dir()})

    if extra_dirs:
        for item in extra_dirs:
            add(item, "flag")
    env_dirs = os.environ.get(MODELS_DIRS_ENV, "")
    if env_dirs:
        for item in env_dirs.split(os.pathsep):
            if item.strip():
                add(item.strip(), "env")

    home = Path.home()
    add(Path.cwd() / "models", "default")
    add(home / "models", "default")
    add(home / "Models", "default")
    add(home / ".anynpu" / "models", "default")

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        add(Path(hf_home).expanduser() / "hub", "huggingface-cache")
    for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(env_name)
        if value:
            add(Path(value).expanduser(), "huggingface-cache")
    add(home / ".cache" / "huggingface" / "hub", "huggingface-cache")

    cwd = Path.cwd()
    if cwd != Path("/") and cwd != home:
        add(cwd, "cwd")

    return roots[:_MAX_ROOTS]


def _inspect_model_dir(
    path: Path,
    name: str,
    source: str,
    root: Path,
) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_dir():
            return None
        config_path = path / "config.json"
        if not config_path.is_file():
            return None
        entries = [entry.name for entry in path.iterdir()]
    except OSError:
        return None
    safetensors = [entry for entry in entries if entry.endswith(".safetensors")]
    pytorch_bins = [
        entry
        for entry in entries
        if entry.endswith(".bin") and entry.startswith("pytorch_model")
    ]
    indexes = [entry for entry in entries if entry in _WEIGHT_INDEX_FILES]
    if not (safetensors or pytorch_bins or indexes):
        return None

    if safetensors or "model.safetensors.index.json" in entries:
        weight_format = "safetensors"
    else:
        weight_format = "pytorch"
    has_tokenizer = any((path / filename).is_file() for filename in _TOKENIZER_FILES)

    model_type = ""
    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(config_data, dict):
            architectures = config_data.get("architectures")
            if isinstance(architectures, list) and architectures:
                model_type = str(architectures[0])
            elif config_data.get("model_type"):
                model_type = str(config_data["model_type"])
    except Exception:
        model_type = ""

    try:
        resolved_path = str(path.resolve())
    except OSError:
        resolved_path = str(path)
    try:
        resolved_root = str(root.resolve())
    except OSError:
        resolved_root = str(root)
    return {
        "name": name or path.name,
        "path": resolved_path,
        "source": source,
        "root": resolved_root,
        "format": weight_format,
        "model_type": model_type or "unknown",
        "has_tokenizer": has_tokenizer,
        "sharded": bool(indexes),
    }


def discover_local_models(
    extra_dirs: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return detected local model directories and the scanned roots."""
    roots = _candidate_roots(extra_dirs)
    existing_roots = [root for root in roots if root["exists"]]
    models: List[Dict[str, Any]] = []
    seen_paths: set = set()
    scanned = [0]

    def register(path: Path, name: str, source: str, root: Path) -> Optional[Dict[str, Any]]:
        if scanned[0] >= _MAX_CANDIDATES or len(models) >= _MAX_MODELS:
            return None
        scanned[0] += 1
        info = _inspect_model_dir(path, name, source, root)
        if info is None:
            return None
        if info["path"] in seen_paths:
            return info
        seen_paths.add(info["path"])
        models.append(info)
        return info

    for root_entry in existing_roots:
        root_path: Path = root_entry["path"]
        register(root_path, root_path.name, root_entry["source"], root_path)
        try:
            children = sorted(root_path.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            continue
        for child in children:
            if scanned[0] >= _MAX_CANDIDATES or len(models) >= _MAX_MODELS:
                break
            try:
                if not child.is_dir():
                    continue
            except OSError:
                continue
            if child.name.startswith("models--"):
                snapshots = child / "snapshots"
                if not snapshots.is_dir():
                    continue
                repo_name = child.name[len("models--"):]
                if "--" in repo_name:
                    repo_name = repo_name.replace("--", "/", 1)
                try:
                    snapshot_dirs = sorted(
                        (item for item in snapshots.iterdir() if item.is_dir()),
                        key=lambda item: item.stat().st_mtime,
                        reverse=True,
                    )
                except OSError:
                    continue
                for snapshot in snapshot_dirs:
                    if (register(snapshot, repo_name, "huggingface-cache", root_path) is not None):
                        break
                continue
            if child.name.startswith(".") or child.name in _SKIP_CHILD_DIRS:
                continue
            register(child, child.name, root_entry["source"], root_path)

    models.sort(key=lambda item: (item["name"].lower(), item["path"]))
    result: Dict[str, Any] = {
        "models": models[:_MAX_MODELS],
        "count": len(models[:_MAX_MODELS]),
        "roots": [str(root["path"].resolve()) for root in existing_roots],
        "searched": [str(root["path"]) for root in roots],
    }
    if not result["models"]:
        result["note"] = (
            "No local model directories detected. Put a Hugging Face model folder "
            "in ~/models, ~/.anynpu/models or ./models, or pass --models-dir PATH."
        )
    return result


__all__ = ["MODELS_DIRS_ENV", "discover_local_models"]
