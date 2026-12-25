"""Import and convert models into portable AnyNPU bundles.

Supported inputs:

* local ``.onnx`` files and direct ``.onnx`` URLs (single-file or with ONNX
  external-data sidecars),
* Hugging Face repos that already contain ONNX files (``hf:org/repo``),
* Hugging Face Transformers models exported through Optimum (``--format onnx``),
* TorchScript ``.pt``/``.pth``/``.torchscript`` files exported to ONNX with
  ``torch.onnx.export`` (``--format onnx --input-shape ...``) or bundled as
  TorchScript for ``anynpu infer``,
* Hugging Face pipeline bundles (local directory copied, or Hub repo referenced),
* scikit-learn / joblib models.

The output directory contains ``anynpu.json`` plus the model files. ONNX
bundles work with ``anynpu run/bench/tune/serve/prepare/inspect`` directly;
universal bundles work with ``anynpu infer`` and ``AutoModel``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen

from .bundle import build_manifest, write_manifest
from .errors import ModelImportError
from .utils import truncate

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_COMPANION_NAMES = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "spiece.model",
    "preprocessor_config.json",
    "processor_config.json",
    "feature_extractor_config.json",
    "chat_template.json",
    "labels.json",
}
_COMPANION_SUFFIXES = (".yaml", ".yml")
_COMPANION_PREFIXES = ("tokenizer", "special_tokens", "vocab", "merges", "sentencepiece")
_EXTERNAL_SUFFIXES = (".onnx_data", ".onnx.data", ".data", ".bin", ".weight", ".weights")


@dataclass
class ImportReport:
    """Outcome of importing/converting one model into a bundle."""

    output_dir: str
    name: str
    framework: str
    model: str
    source: str
    task: Optional[str] = None
    files: List[Dict[str, Any]] = field(default_factory=list)
    size_bytes: int = 0
    inputs: Optional[List[Dict[str, Any]]] = None
    outputs: Optional[List[Dict[str, Any]]] = None
    notes: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "name": self.name,
            "framework": self.framework,
            "model": self.model,
            "source": self.source,
            "task": self.task,
            "size_bytes": self.size_bytes,
            "files": list(self.files),
            "inputs": self.inputs,
            "outputs": self.outputs,
            "notes": list(self.notes),
            "next_steps": list(self.next_steps),
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _has_module(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _looks_like_hf_repo(text: str) -> bool:
    if text.startswith("hf:"):
        return True
    if Path(text).expanduser().exists():
        return False
    return bool(_HF_REPO_RE.match(text))


def _safe_destination(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise ModelImportError(f"Refusing path outside the bundle directory: {relative!r}") from exc
    return target


def _prepare_output(output_dir: Any, force: bool) -> Tuple[Path, Path]:
    target = Path(str(output_dir)).expanduser()
    if target.exists():
        if not target.is_dir():
            raise ModelImportError(f"Output path exists and is not a directory: {target}")
        if any(target.iterdir()) and not force:
            raise ModelImportError(
                f"Output directory {target} is not empty. Pass --force to replace it, or choose a new path."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.import-", dir=str(target.parent)))
    return target, staging


def _finalize_output(target: Path, staging: Path, force: bool) -> None:
    if target.exists():
        if any(target.iterdir()) and not force:
            shutil.rmtree(staging, ignore_errors=True)
            raise ModelImportError(
                f"Output directory {target} is not empty. Pass --force to replace it, or choose a new path."
            )
        shutil.rmtree(target)
    os.replace(str(staging), str(target))


def _file_summary(root: Path) -> Tuple[List[Dict[str, Any]], int]:
    files: List[Dict[str, Any]] = []
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            size = path.stat().st_size
            total += size
            files.append({"path": path.relative_to(root).as_posix(), "size_bytes": size})
    return files, total


def _describe_onnx_file(onnx_file: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]], List[str]]:
    notes: List[str] = []
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError:
        return None, None, ["ONNX Runtime is not installed; input/output metadata was not inspected."]
    try:
        session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        inputs = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in session.get_inputs()]
        outputs = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in session.get_outputs()]
        return inputs, outputs, notes
    except Exception as exc:
        return None, None, [f"Could not inspect ONNX inputs/outputs: {truncate(str(exc), 200)}"]


def _onnx_external_locations(model_bytes_or_path: Any, from_bytes: bool = False) -> List[str]:
    """Return external-data file locations referenced by an ONNX model, or []."""
    if not _has_module("onnx"):
        return []
    try:
        import onnx  # type: ignore

        if from_bytes:
            model = onnx.load_model_from_string(model_bytes_or_path, load_external_data=False)
        else:
            model = onnx.load(str(model_bytes_or_path), load_external_data=False)
    except Exception:
        return []
    locations: List[str] = []
    try:
        tensors = list(model.graph.initializer)
        for node in model.graph.node:
            tensors.extend(node.attribute.tensors)
            for attr in node.attribute:
                if attr.HasField("g"):
                    tensors.extend(attr.g.initializer)
                elif attr.HasField("graphs"):
                    for sub in attr.graphs:
                        tensors.extend(sub.initializer)
        for tensor in tensors:
            if getattr(tensor, "data_location", 0) == getattr(onnx.TensorProto, "EXTERNAL", 1):
                for entry in tensor.external_data:
                    if entry.key == "location" and entry.value and entry.value not in locations:
                        locations.append(str(entry.value))
    except Exception:
        return locations
    return locations


def _copy_onnx_file(source: Path, staging: Path, relative_model: str, notes: List[str]) -> None:
    """Copy an ONNX model plus external-data sidecars into the bundle."""
    dest_model = _safe_destination(staging, relative_model)
    dest_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest_model)
    locations = _onnx_external_locations(source, from_bytes=False)
    if locations:
        for location in locations:
            src = (source.parent / location).resolve()
            if not src.is_file():
                notes.append(f"External data file {location!r} was referenced but not found next to the model.")
                continue
            dest = _safe_destination(staging, location)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    else:
        # Without onnx installed we cannot read external_data entries. Copy
        # obvious same-name sidecars so large models still work.
        for candidate in source.parent.iterdir():
            if not candidate.is_file() or candidate.name == source.name:
                continue
            name = candidate.name
            if name.startswith(source.name + ".") or name.endswith(".onnx_data") or name.endswith(".onnx.data"):
                shutil.copy2(candidate, staging / name)


def _copy_companions(source_dir: Path, staging: Path, notes: List[str]) -> None:
    """Copy tokenizer/config companion files from an HF-style directory."""
    for entry in source_dir.iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        if (
            name in _COMPANION_NAMES
            or name.startswith(_COMPANION_PREFIXES)
            or (name.endswith(_COMPANION_SUFFIXES) and "config" in name)
        ):
            try:
                shutil.copy2(entry, staging / name)
            except OSError as exc:
                notes.append(f"Could not copy companion file {name}: {truncate(str(exc), 120)}")


def _dynamic_inputs(inputs: Optional[List[Dict[str, Any]]]) -> List[str]:
    if not inputs:
        return []
    return [
        item["name"]
        for item in inputs
        if any(not isinstance(dim, int) or dim <= 0 for dim in item.get("shape", []))
    ]


def _next_steps_for(framework: str, bundle_label: str) -> List[str]:
    if framework == "onnx":
        return [
            f"anynpu inspect {bundle_label}",
            f"anynpu tune {bundle_label} --cache",
            f"anynpu run {bundle_label}",
            f"anynpu serve model={bundle_label} --cache --preload",
        ]
    if framework == "hf":
        return [f'anynpu infer {bundle_label} "your input text or file path"']
    if framework == "torchscript":
        return [f"anynpu infer {bundle_label} <numeric inputs>"]
    return [f"anynpu infer {bundle_label} <numeric samples>"]


# ---------------------------------------------------------------------------
# Importers
# ---------------------------------------------------------------------------


def _bundle_from_onnx_file(source: Path, staging: Path, name: str, notes: List[str], companions_dir: Optional[Path] = None) -> Dict[str, Any]:
    _copy_onnx_file(source, staging, "model.onnx", notes)
    if companions_dir is not None:
        _copy_companions(companions_dir, staging, notes)
    inputs, outputs, meta_notes = _describe_onnx_file(staging / "model.onnx")
    notes.extend(meta_notes)
    dynamic = _dynamic_inputs(inputs)
    if dynamic and not companions_dir:
        notes.append(
            "Dynamic input shapes detected in: "
            + ", ".join(dynamic)
            + ". Make the model NPU-ready with `anynpu prepare <bundle> -o <new_bundle> --batch-size 1`."
        )
    return {
        "framework": "onnx",
        "model": "model.onnx",
        "inputs": inputs,
        "outputs": outputs,
        "task": None,
    }


def _bundle_from_onnx_directory(source_dir: Path, staging: Path, notes: List[str]) -> Dict[str, Any]:
    primary_rel: Optional[str] = None
    for candidate in ("onnx/model.onnx", "model.onnx"):
        if (source_dir / candidate).is_file():
            primary_rel = candidate
            break
    if primary_rel is None:
        onnx_files = sorted(source_dir.glob("*.onnx"))
        if len(onnx_files) == 1:
            primary_rel = onnx_files[0].name
    if primary_rel is None:
        raise ModelImportError(f"No ONNX model found in directory {source_dir}.")
    _copy_onnx_file(source_dir / primary_rel, staging, primary_rel, notes)
    _copy_companions(source_dir, staging, notes)
    # Copy any other root/onnx ONNX files (encoder/decoder splits) and data.
    for extra in sorted(source_dir.glob("*.onnx")) + sorted((source_dir / "onnx").glob("*.onnx") if (source_dir / "onnx").is_dir() else []):
        rel = extra.relative_to(source_dir).as_posix()
        if rel == primary_rel:
            continue
        dest = _safe_destination(staging, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(extra, dest)
            for sidecar in extra.parent.glob(extra.name + ".*"):
                if sidecar.is_file():
                    shutil.copy2(sidecar, dest.parent / sidecar.name)
    inputs, outputs, meta_notes = _describe_onnx_file(staging / primary_rel)
    notes.extend(meta_notes)
    return {"framework": "onnx", "model": primary_rel, "inputs": inputs, "outputs": outputs, "task": None}


def _download_url(url: str, destination: Path, timeout: float = 120.0) -> None:
    request = Request(url, headers={"User-Agent": "anynpu-import"})
    with urlopen(request, timeout=timeout) as response, open(destination, "wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)


def _bundle_from_url(url: str, staging: Path, notes: List[str]) -> Dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ModelImportError(f"Unsupported URL scheme: {url}")
    filename = unquote(Path(parsed.path).name) or "download.onnx"
    if not filename.lower().endswith(".onnx"):
        raise ModelImportError(
            "Only direct .onnx URLs are supported (for Hugging Face repos use hf:org/repo)."
        )
    raw_path = staging / ".download.onnx"
    try:
        _download_url(url, raw_path)
    except Exception as exc:
        raise ModelImportError(f"Could not download {url}: {truncate(str(exc), 300)}") from exc
    model_bytes = raw_path.read_bytes()
    target = staging / "model.onnx"
    target.write_bytes(model_bytes)
    raw_path.unlink(missing_ok=True)
    locations = _onnx_external_locations(model_bytes, from_bytes=True)
    for location in locations:
        if location.startswith(("http://", "https://")):
            source_url = location
            relative = Path(urlparse(location).path).name
        else:
            source_url = urljoin(url, location)
            relative = location.lstrip("/")
        dest = _safe_destination(staging, relative)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            _download_url(source_url, dest)
        except Exception as exc:
            notes.append(f"Could not download external data {location!r}: {truncate(str(exc), 160)}")
    inputs, outputs, meta_notes = _describe_onnx_file(target)
    notes.extend(meta_notes)
    if not locations:
        notes.append("If this model uses ONNX external data, download those sidecar files next to model.onnx and update the bundle.")
    return {"framework": "onnx", "model": "model.onnx", "inputs": inputs, "outputs": outputs, "task": None}


# -- Hugging Face Hub ONNX repos --------------------------------------------


def _hf_list_repo_files(repo_id: str, token: Optional[str] = None) -> List[str]:
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi()
    return list(api.list_repo_files(repo_id=repo_id, token=token))


def _hf_download_file(repo_id: str, filename: str, local_dir: Path, token: Optional[str] = None) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore

    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir), token=token)
    return Path(path)


def _select_primary_hf_onnx(files: Sequence[str]) -> Optional[str]:
    onnx_files = [f for f in files if f.lower().endswith(".onnx")]
    if not onnx_files:
        return None
    for preferred in ("onnx/model.onnx", "model.onnx"):
        if preferred in onnx_files:
            return preferred
    return sorted(onnx_files, key=lambda f: (f.count("/"), len(f), f))[0]


def _is_companion_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (
        name in _COMPANION_NAMES
        or name.startswith(_COMPANION_PREFIXES)
        or (name.endswith(_COMPANION_SUFFIXES) and "config" in name)
    )


def _bundle_from_hf_onnx(
    repo_id: str,
    task: Optional[str],
    staging: Path,
    notes: List[str],
    token: Optional[str] = None,
) -> Dict[str, Any]:
    if not _has_module("huggingface_hub"):
        raise ModelImportError(
            'Downloading Hugging Face models needs huggingface-hub. Install with: pip install "anynpu[hf]"'
        )
    try:
        files = _hf_list_repo_files(repo_id, token=token)
    except Exception as exc:
        raise ModelImportError(
            f"Could not list files in Hugging Face repo {repo_id!r}: {truncate(str(exc), 300)}"
        ) from exc
    primary = _select_primary_hf_onnx(files)
    if primary is None:
        raise ModelImportError(
            f"No .onnx files found in Hugging Face repo {repo_id!r}. "
            "Use --format hf for a Transformers pipeline bundle, or --format onnx --task TASK "
            "to export with Optimum."
        )
    primary_dir = primary.rsplit("/", 1)[0] if "/" in primary else ""
    wanted: set = set()
    for item in files:
        lower = item.lower()
        if item == primary:
            wanted.add(item)
        elif primary_dir and item.startswith(primary_dir + "/") and (
            lower.endswith(".onnx") or lower.endswith(_EXTERNAL_SUFFIXES) or ".onnx_data" in lower or ".onnx.data" in lower
        ):
            wanted.add(item)
        elif not primary_dir and "/" not in item and (
            lower.endswith(".onnx") or ".onnx_data" in lower or ".onnx.data" in lower or item.startswith(primary + ".")
        ):
            wanted.add(item)
        elif _is_companion_file(item):
            wanted.add(item)
    downloaded: List[str] = []
    for item in sorted(wanted):
        try:
            path = _hf_download_file(repo_id, item, staging, token=token)
            downloaded.append(item)
            if path.is_file() and path.resolve() != _safe_destination(staging, item):
                dest = _safe_destination(staging, item)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(path, dest)
        except Exception as exc:
            if item == primary:
                raise ModelImportError(
                    f"Could not download {item!r} from {repo_id!r}: {truncate(str(exc), 300)}"
                ) from exc
            notes.append(f"Could not download companion file {item!r}: {truncate(str(exc), 140)}")
    # External-data locations read from the downloaded model, if available.
    model_path = _safe_destination(staging, primary)
    for location in _onnx_external_locations(model_path, from_bytes=False):
        relative = location.lstrip("/")
        dest = _safe_destination(staging, relative)
        if dest.is_file():
            continue
        candidate = f"{primary_dir}/{relative}" if primary_dir and f"{primary_dir}/{relative}" in files else relative
        if candidate in files:
            try:
                _hf_download_file(repo_id, candidate, staging, token=token)
                notes.append(f"Downloaded external data file {candidate!r}.")
            except Exception as exc:
                notes.append(f"Could not download external data {candidate!r}: {truncate(str(exc), 160)}")
    inputs, outputs, meta_notes = _describe_onnx_file(model_path)
    notes.extend(meta_notes)
    notes.append(f"Downloaded ONNX model {primary!r} and {max(0, len(downloaded) - 1)} companion file(s) from {repo_id}.")
    return {"framework": "onnx", "model": primary, "inputs": inputs, "outputs": outputs, "task": task}


# -- Hugging Face pipeline / Optimum export ---------------------------------


def _infer_task_from_dir(source_dir: Path) -> Optional[str]:
    config_path = source_dir / "config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    tag = config.get("pipeline_tag")
    if isinstance(tag, str) and tag:
        return tag
    from .universal import _PIPELINE_TASK_BY_ARCH

    for architecture in config.get("architectures") or []:
        for marker, task in _PIPELINE_TASK_BY_ARCH:
            if marker in str(architecture):
                return task
    return None


def _bundle_from_hf_pipeline(
    source: str,
    staging: Path,
    task: Optional[str],
    notes: List[str],
) -> Dict[str, Any]:
    raw = source[3:] if source.startswith("hf:") else source
    local_dir = Path(raw).expanduser()
    if local_dir.is_dir():
        if not (local_dir / "config.json").is_file():
            raise ModelImportError(
                f"{local_dir} does not look like a Hugging Face model directory (config.json is missing)."
            )
        destination = staging / "model"
        # Avoid recursively copying our own staging directory when the output
        # bundle is being created inside the source model directory.
        ignored_top: set = set()
        try:
            relative_staging = staging.resolve().relative_to(local_dir.resolve())
            if relative_staging.parts:
                ignored_top.add(relative_staging.parts[0])
        except ValueError:
            pass

        def _ignore_entries(directory: str, names: List[str]) -> List[str]:
            return [name for name in names if name in ignored_top]

        try:
            shutil.copytree(local_dir, destination, symlinks=False, ignore=_ignore_entries)
        except Exception as exc:
            raise ModelImportError(
                f"Could not copy Hugging Face model directory {local_dir}: {truncate(str(exc), 300)}"
            ) from exc
        resolved_task = task or _infer_task_from_dir(local_dir)
        notes.append(
            "Copied the local Transformers model directory into the bundle (model weights included). "
            "Inference runs through transformers.pipeline on the best PyTorch device."
        )
        return {"framework": "hf", "model": "model", "task": resolved_task, "inputs": None, "outputs": None}
    if not _looks_like_hf_repo(raw):
        raise ModelImportError(f"Not a local Hugging Face directory or Hub repo id: {source!r}")
    notes.append(
        "Bundle stores a reference to the Hugging Face Hub repo; weights are downloaded by transformers "
        "on first load. Inference runs through transformers.pipeline on the best PyTorch device."
    )
    return {"framework": "hf", "model": raw, "task": task, "inputs": None, "outputs": None}


def _pick_primary_onnx_in_dir(directory: Path) -> Optional[Path]:
    candidates = sorted(directory.rglob("*.onnx"))
    if not candidates:
        return None
    for name in ("model.onnx", "onnx/model.onnx"):
        for item in candidates:
            if item.relative_to(directory).as_posix() == name:
                return item
    return sorted(candidates, key=lambda p: (len(p.relative_to(directory).parts), len(str(p))))[0]


def _bundle_from_hf_optimum(
    source: str,
    staging: Path,
    task: Optional[str],
    notes: List[str],
) -> Dict[str, Any]:
    raw = source[3:] if source.startswith("hf:") else source
    cli = shutil.which("optimum-cli")
    prefix: List[str] = []
    if not cli:
        try:
            import importlib.util

            if importlib.util.find_spec("optimum.commands.optimum_cli") is not None:
                prefix = [sys.executable, "-m", "optimum.commands.optimum_cli"]
        except Exception:
            prefix = []
    if not cli and not prefix:
        raise ModelImportError(
            'Hugging Face to ONNX export needs Optimum. Install with: pip install "optimum[exporters]" '
            "(plus onnx, and onnxscript for newer PyTorch exporters)."
        )
    export_dir = staging / ".optimum_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    command = (prefix or [cli]) + ["export", "onnx", "--model", raw]
    if task:
        command += ["--task", task]
    command.append(str(export_dir))
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    except Exception as exc:
        raise ModelImportError(f"Could not run Optimum ONNX export: {truncate(str(exc), 300)}") from exc
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout or "").strip()
        raise ModelImportError(
            "Optimum ONNX export failed: " + truncate(details[-800:] if details else "unknown error", 800)
        )
    primary = _pick_primary_onnx_in_dir(export_dir)
    if primary is None:
        raise ModelImportError("Optimum export finished but produced no .onnx file.")
    primary_rel = primary.relative_to(export_dir).as_posix()
    all_onnx = sorted(p.relative_to(export_dir).as_posix() for p in export_dir.rglob("*.onnx"))
    # Move exported files into the bundle root.
    for item in sorted(export_dir.rglob("*")):
        if item.is_file():
            rel = item.relative_to(export_dir).as_posix()
            dest = _safe_destination(staging, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item), str(dest))
    shutil.rmtree(export_dir, ignore_errors=True)
    inputs, outputs, meta_notes = _describe_onnx_file(staging / primary_rel)
    notes.extend(meta_notes)
    notes.append("Exported to ONNX with Optimum (static shapes; export multiple files for encoder/decoder models).")
    return {
        "framework": "onnx",
        "model": primary_rel,
        "task": task,
        "inputs": inputs,
        "outputs": outputs,
        "onnx_files": all_onnx,
    }


# -- TorchScript -------------------------------------------------------------


def _torchscript_arg_names(module: Any) -> List[str]:
    schema = getattr(getattr(module, "forward", None), "schema", None)
    if schema is None:
        return []
    return [str(arg.name) for arg in list(schema.arguments)[1:]]


def _bundle_from_torchscript(source: Path, staging: Path, notes: List[str]) -> Dict[str, Any]:
    if not _has_module("torch"):
        raise ModelImportError('TorchScript bundling needs PyTorch: pip install "anynpu[train]"')
    try:
        import torch  # type: ignore

        module = torch.jit.load(str(source), map_location="cpu")
        args = _torchscript_arg_names(module)
    except Exception as exc:
        raise ModelImportError(f"Could not load TorchScript model {source}: {truncate(str(exc), 300)}") from exc
    shutil.copy2(source, staging / "model.pt")
    notes.append(
        "Bundled as TorchScript. `anynpu infer` runs it on the best PyTorch accelerator; "
        "use `--format onnx --input-shape ...` to convert it to an ONNX bundle for NPU execution providers."
    )
    return {
        "framework": "torchscript",
        "model": "model.pt",
        "task": None,
        "inputs": [{"name": name, "type": "Tensor"} for name in args],
        "outputs": None,
    }


def _bundle_torchscript_to_onnx(
    source: Path,
    staging: Path,
    input_shapes: Optional[Mapping[str, Sequence[int]]],
    notes: List[str],
) -> Dict[str, Any]:
    if not _has_module("torch"):
        raise ModelImportError('TorchScript to ONNX export needs PyTorch: pip install "anynpu[train]"')
    if not _has_module("onnx"):
        raise ModelImportError(
            'TorchScript to ONNX export needs onnx: pip install "anynpu[prepare]" (or pip install onnx).'
        )
    try:
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ModelImportError(f"PyTorch import failed: {truncate(str(exc), 200)}") from exc
    try:
        module = torch.jit.load(str(source), map_location="cpu")
        module.eval()
        arg_names = _torchscript_arg_names(module)
    except Exception as exc:
        raise ModelImportError(f"Could not load TorchScript model {source}: {truncate(str(exc), 300)}") from exc
    if not arg_names:
        raise ModelImportError(
            "Could not read the TorchScript forward() argument names; export to ONNX with a script instead."
        )
    shapes = {str(k): [int(v) for v in dims] for k, dims in (input_shapes or {}).items()}
    if "" in shapes:
        if len(arg_names) != 1:
            raise ModelImportError(
                f"Bare --input-shape given but the model has {len(arg_names)} inputs ({', '.join(arg_names)}). "
                "Use --input-shape NAME=d0,d1,..."
            )
        shapes[arg_names[0]] = shapes.pop("")
    unknown = [name for name in shapes if name not in arg_names]
    if unknown:
        raise ModelImportError(
            f"--input-shape given for unknown TorchScript argument(s): {', '.join(unknown)}. "
            f"forward() arguments: {', '.join(arg_names)}."
        )
    missing = [name for name in arg_names if name not in shapes]
    if missing:
        raise ModelImportError(
            "TorchScript to ONNX export needs static dummy input shapes for every argument. Missing: "
            + ", ".join(f"--input-shape {name}=..." for name in missing)
        )
    dummies = []
    for name in arg_names:
        dims = shapes[name]
        if any(dim <= 0 for dim in dims):
            raise ModelImportError(f"--input-shape {name} dimensions must be positive, got {dims}")
        dummies.append(torch.randn(*dims, dtype=torch.float32))
    output_names: Optional[List[str]] = None
    try:
        with torch.no_grad():
            probe = module(*dummies)
        count = len(probe) if isinstance(probe, (tuple, list)) else 1
        if count == 1:
            output_names = ["output"]
        elif count > 1:
            output_names = [f"output_{index}" for index in range(count)]
    except Exception:
        output_names = None
    output_path = staging / "model.onnx"
    try:
        try:
            torch.onnx.export(
                module,
                tuple(dummies),
                str(output_path),
                input_names=arg_names,
                output_names=output_names,
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            # Older PyTorch versions do not accept the dynamo keyword.
            torch.onnx.export(
                module,
                tuple(dummies),
                str(output_path),
                input_names=arg_names,
                output_names=output_names,
                opset_version=17,
            )
    except Exception as exc:
        raise ModelImportError(
            f"torch.onnx.export failed for {source}: {truncate(str(exc), 500)}"
        ) from exc
    if not output_path.is_file():
        raise ModelImportError("torch.onnx.export finished without producing model.onnx.")
    inputs, outputs, meta_notes = _describe_onnx_file(output_path)
    notes.extend(meta_notes)
    notes.append(
        "Exported from TorchScript with static input shapes "
        + ", ".join(f"{name}={shapes[name]}" for name in arg_names)
        + " using float32 dummy inputs."
    )
    notes.append("Only the traced/scripted graph is exported; data-dependent control flow must be TorchScript-compatible.")
    return {"framework": "onnx", "model": "model.onnx", "task": None, "inputs": inputs, "outputs": outputs}


# -- scikit-learn ------------------------------------------------------------


def _bundle_from_sklearn(source: Path, staging: Path, notes: List[str]) -> Dict[str, Any]:
    shutil.copy2(source, staging / "model.joblib")
    estimator_info: Dict[str, Any] = {}
    if _has_module("joblib"):
        try:
            import joblib  # type: ignore

            estimator = joblib.load(str(source))
            estimator_info = {
                "name": type(estimator).__name__,
                "has_predict_proba": hasattr(estimator, "predict_proba"),
                "n_features_in": getattr(estimator, "n_features_in_", None),
            }
            if not hasattr(estimator, "predict"):
                notes.append(f"Warning: {type(estimator).__name__} has no predict() method.")
        except Exception as exc:
            notes.append(f"Could not pre-inspect the joblib model: {truncate(str(exc), 200)}")
    else:
        notes.append("joblib is not installed here; it is needed at inference time for this bundle.")
    notes.append("scikit-learn / joblib models run on CPU (not on the NPU).")
    return {
        "framework": "sklearn",
        "model": "model.joblib",
        "task": None,
        "inputs": None,
        "outputs": None,
        "estimator": estimator_info,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _parse_local_dir_kind(path: Path) -> str:
    if (path / "config.json").is_file() and any(
        (path / name).is_file()
        for name in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    ):
        return "hf_local"
    for candidate in ("onnx/model.onnx", "model.onnx"):
        if (path / candidate).is_file():
            return "onnx_dir"
    if list(path.glob("*.onnx")):
        return "onnx_dir"
    if (path / "config.json").is_file():
        return "hf_local_config_only"
    raise ModelImportError(
        f"Directory {path} is not a recognised model directory (no config.json/weights or ONNX files)."
    )


def import_model(
    source: Any,
    output_dir: Any,
    *,
    fmt: str = "auto",
    task: Optional[str] = None,
    input_shapes: Optional[Mapping[str, Sequence[int]]] = None,
    name: Optional[str] = None,
    force: bool = False,
    hf_token: Optional[str] = None,
) -> ImportReport:
    """Import or convert a model into a portable AnyNPU bundle directory."""
    fmt = str(fmt or "auto").lower()
    requested_format = fmt
    if fmt not in ("auto", "onnx", "torchscript", "hf", "hf-onnx", "sklearn"):
        raise ModelImportError("format must be one of: auto, onnx, torchscript, hf, hf-onnx, sklearn")
    raw = str(source).strip()
    if not raw:
        raise ModelImportError("A model source is required.")
    path = Path(raw).expanduser()
    is_url = raw.startswith(("http://", "https://"))
    is_hf_ref = not path.exists() and not is_url and _looks_like_hf_repo(raw)
    if not path.exists() and not is_url and not is_hf_ref:
        raise ModelImportError(f"Model source not found: {raw}")

    # Resolve auto format.
    if fmt == "auto":
        if is_url:
            fmt = "onnx"
        elif is_hf_ref:
            fmt = "hf-onnx" if _has_module("huggingface_hub") else "hf"
        elif path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".onnx":
                fmt = "onnx"
            elif suffix in (".pt", ".pth", ".torchscript"):
                fmt = "onnx" if input_shapes else "torchscript"
            elif suffix in (".joblib", ".pkl"):
                fmt = "sklearn"
            else:
                raise ModelImportError(
                    f"Unsupported file type {suffix!r}. Use --format to choose onnx, torchscript, hf or sklearn."
                )
        elif path.is_dir():
            kind = _parse_local_dir_kind(path)
            fmt = "onnx" if kind == "onnx_dir" else "hf"
        else:
            raise ModelImportError(f"Unsupported model source: {raw}")

    target, staging = _prepare_output(output_dir, force)
    bundle_name = name or (target.stem if target.suffix else target.name)
    notes: List[str] = []
    task = task or None
    try:
        # Validate source/format combinations and run the right importer.
        if is_url:
            if fmt != "onnx":
                raise ModelImportError("URL sources only support --format onnx.")
            result = _bundle_from_url(raw, staging, notes)
        elif is_hf_ref:
            repo_id = raw[3:] if raw.startswith("hf:") else raw
            if fmt == "hf-onnx":
                try:
                    result = _bundle_from_hf_onnx(repo_id, task, staging, notes, token=hf_token)
                except ModelImportError as exc:
                    if requested_format == "auto" and "No .onnx files found" in str(exc):
                        notes.append(
                            "The repository contains no ONNX files; created a Transformers pipeline bundle instead. "
                            "Use --format onnx to export it with Optimum."
                        )
                        fmt = "hf"
                        result = _bundle_from_hf_pipeline(raw, staging, task, notes)
                    else:
                        raise
            elif fmt == "hf":
                result = _bundle_from_hf_pipeline(raw, staging, task, notes)
            elif fmt == "onnx":
                result = _bundle_from_hf_optimum(raw, staging, task, notes)
            else:
                raise ModelImportError(f"--format {fmt} is not supported for Hugging Face repo sources.")
                # (auto for HF repos resolves to hf-onnx or hf above)
        elif path.is_dir():
            kind = _parse_local_dir_kind(path)
            if fmt == "onnx":
                if kind == "onnx_dir":
                    result = _bundle_from_onnx_directory(path, staging, notes)
                elif kind == "hf_local" or kind == "hf_local_config_only":
                    result = _bundle_from_hf_optimum(str(path), staging, task, notes)
                else:  # pragma: no cover
                    raise ModelImportError(f"Cannot import directory {path} as ONNX.")
            elif fmt == "hf":
                result = _bundle_from_hf_pipeline(str(path), staging, task, notes)
            elif fmt == "hf-onnx":
                if kind == "onnx_dir":
                    result = _bundle_from_onnx_directory(path, staging, notes)
                else:
                    raise ModelImportError(
                        "Directory sources use --format hf for Transformers pipelines or --format onnx for export."
                    )
            else:
                raise ModelImportError(f"--format {fmt} is not supported for directory sources.")
        elif path.is_file():
            suffix = path.suffix.lower()
            if fmt == "onnx":
                if suffix == ".onnx":
                    result = _bundle_from_onnx_file(path, staging, bundle_name, notes)
                elif suffix in (".pt", ".pth", ".torchscript"):
                    result = _bundle_torchscript_to_onnx(path, staging, input_shapes, notes)
                else:
                    raise ModelImportError(
                        f"--format onnx does not know how to convert {path.name!r}; supported: .onnx, .pt/.pth/.torchscript."
                    )
            elif fmt == "torchscript":
                if suffix not in (".pt", ".pth", ".torchscript"):
                    raise ModelImportError("--format torchscript expects a .pt/.pth/.torchscript file.")
                result = _bundle_from_torchscript(path, staging, notes)
            elif fmt == "sklearn":
                result = _bundle_from_sklearn(path, staging, notes)
            elif fmt == "hf":
                raise ModelImportError("--format hf expects a Hugging Face model directory or Hub repo id.")
            else:  # hf-onnx
                raise ModelImportError("--format hf-onnx expects a Hugging Face Hub repo id (org/name or hf:org/name).")
        else:  # pragma: no cover
            raise ModelImportError(f"Unsupported source: {raw}")

        framework = str(result["framework"])
        model_rel = str(result["model"])
        manifest = build_manifest(
            name=bundle_name,
            framework=framework,
            model=model_rel,
            source=raw,
            task=result.get("task") or task,
            notes=notes,
            inputs=result.get("inputs"),
            outputs=result.get("outputs"),
            extra={
                key: value
                for key, value in result.items()
                if key not in ("framework", "model", "task", "inputs", "outputs") and value is not None
            },
        )
        write_manifest(staging, manifest)
        files, total_size = _file_summary(staging)
        _finalize_output(target, staging, force)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return ImportReport(
        output_dir=str(target),
        name=bundle_name,
        framework=framework,
        model=model_rel,
        source=raw,
        task=manifest.get("task"),
        files=files,
        size_bytes=total_size,
        inputs=result.get("inputs"),
        outputs=result.get("outputs"),
        notes=notes,
        next_steps=_next_steps_for(framework, "BUNDLE"),
    )
