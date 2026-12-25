"""Small shared helpers: hashing, cache paths, atomic JSON, formatting."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, List, Sequence

APP_DIR_NAME = ".anynpu"


def anynpu_home() -> Path:
    """Return the per-user AnyNPU state directory (``~/.anynpu``)."""
    override = os.environ.get("ANYNPU_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / APP_DIR_NAME


def default_cache_dir() -> Path:
    return anynpu_home() / "cache"


def tuning_cache_path() -> Path:
    return anynpu_home() / "tuning.json"


def sha256_file(path: os.PathLike | str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_fingerprint(model: Any) -> str:
    """Return a stable hash for a model path, bundle or in-memory model bytes."""
    if isinstance(model, (bytes, bytearray)):
        return sha256_bytes(bytes(model))
    if isinstance(model, (str, os.PathLike)):
        path = Path(model)
        if path.is_dir():
            try:
                from .bundle import resolve_onnx_model_path

                resolved = resolve_onnx_model_path(path)
                if isinstance(resolved, (str, os.PathLike)):
                    path = Path(resolved)
            except Exception:
                pass
        if path.is_file():
            return sha256_file(path)
    return sha256_bytes(repr(model).encode("utf-8"))


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically so a crash cannot corrupt the tuning cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass


def ensure_dir(path: os.PathLike | str) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def tiny_model_path() -> Path:
    """Path to the bundled tiny MLP used by demos and smoke tests."""
    candidate = Path(__file__).resolve().parent / "assets" / "tiny_mlp.onnx"
    if not candidate.is_file():
        raise FileNotFoundError(
            "Bundled demo model is missing. Reinstall AnyNPU or pass an explicit model path."
        )
    return candidate


def tiny_features_model_path() -> Path:
    """Path to the bundled dynamic-batch feature extractor (linear probe demo)."""
    candidate = Path(__file__).resolve().parent / "assets" / "tiny_features.onnx"
    if not candidate.is_file():
        raise FileNotFoundError(
            "Bundled feature-extractor model is missing. Reinstall AnyNPU or pass an explicit model path."
        )
    return candidate


def format_ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{value / 1000:.2f} s"
    if value >= 10:
        return f"{value:.1f} ms"
    if value >= 0.1:
        return f"{value:.2f} ms"
    if value >= 0.0005:
        return f"{value:.3f} ms"
    return f"{value * 1000:.1f} us"


def format_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a plain-text table that stays readable in logs and tests."""
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            if index < len(widths):
                widths[index] = max(widths[index], len(cell))
    lines = []
    header_line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)).rstrip()
    lines.append(header_line)
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        cells: List[str] = []
        for index in range(len(headers)):
            cell = row[index] if index < len(row) else ""
            cells.append(cell.ljust(widths[index]))
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def truncate(text: str, limit: int = 500) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def json_dumps(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=False, default=str)
