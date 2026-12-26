"""Local web console for AnyNPU.

``anynpu web`` starts a loopback-only HTTP server that serves a small app for
viewing the committed benchmark results, reading local system/backend status
and generating from a local model directory with the AnyNPU Torch or Rust LLM
engine. It uses only the Python standard library and the existing AnyNPU
Python modules; no new dependencies are required.
"""

from __future__ import annotations

import json
import platform
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from . import __version__
from .errors import AnyNPUError
from .llm import RustLlmEngine, llm_info, load_hf_tokenizer
from .torch_llm import TorchLlmEngine, torch_llm_info

DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 8766
MAX_WEB_BODY_BYTES = 1024 * 1024
MAX_WEB_ENGINES = 3

_ASSETS = Path(__file__).resolve().parent / "web_assets"
_ASSET_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
    "tokens.css": "text/css; charset=utf-8",
    "base.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
}
_BENCHMARK_FILES = (
    ("t4", "smollm-135m-t4-colab.json"),
    ("m1", "smollm-135m-m1-cpu.json"),
)


def find_benchmarks_dir(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate the repository benchmarks directory, if present."""
    if explicit:
        path = Path(explicit).expanduser()
        return path.resolve() if path.is_dir() else None
    candidates = [
        Path.cwd() / "benchmarks",
        Path(__file__).resolve().parents[2] / "benchmarks",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(
            (candidate / filename).is_file() for _, filename in _BENCHMARK_FILES
        ):
            return candidate.resolve()
    return None


class WebConsole:
    """Service layer behind the AnyNPU web console HTTP API."""

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        benchmarks_dir: Optional[str] = None,
    ) -> None:
        self.model = model
        self.benchmarks_dir = find_benchmarks_dir(benchmarks_dir)
        self.explicit_benchmarks_dir = benchmarks_dir
        self._generate_lock = threading.Lock()
        self._engines: Dict[str, Any] = {}
        self._engine_order: list = []

    def system_snapshot(self) -> Dict[str, Any]:
        try:
            rust_info = llm_info()
        except Exception as exc:  # pragma: no cover - environment dependent
            rust_info = {"available": False, "error": str(exc)}
        try:
            torch_info = torch_llm_info()
        except Exception as exc:  # pragma: no cover - environment dependent
            torch_info = {"available": False, "error": str(exc)}
        return {
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "default_model": self.model,
            "llm": rust_info,
            "torch_backend": torch_info,
            "benchmarks_dir": str(self.benchmarks_dir)
            if self.benchmarks_dir is not None
            else None,
        }

    def benchmarks(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "directory": str(self.benchmarks_dir)
            if self.benchmarks_dir is not None
            else None,
            "requested_directory": self.explicit_benchmarks_dir,
            "files": {},
        }
        if self.benchmarks_dir is None:
            payload["note"] = (
                "Restart anynpu web with --benchmarks-dir PATH from a folder "
                "that contains benchmark JSON files."
            )
            return payload
        for key, filename in _BENCHMARK_FILES:
            path = self.benchmarks_dir / filename
            if not path.is_file():
                continue
            try:
                payload["files"][key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                payload.setdefault("errors", {})[key] = str(exc)
        if not payload["files"]:
            payload["note"] = (
                "No benchmark JSON files were found in "
                f"{self.benchmarks_dir}; expected {_BENCHMARK_FILES[0][1]} or "
                f"{_BENCHMARK_FILES[1][1]}."
            )
        return payload

    def _close_engine(self, key: str) -> None:
        engine = self._engines.pop(key, None)
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        if key in self._engine_order:
            self._engine_order.remove(key)

    def _store_engine(self, key: str, engine: Any) -> None:
        self._engines[key] = engine
        if key not in self._engine_order:
            self._engine_order.append(key)
        while len(self._engine_order) > MAX_WEB_ENGINES:
            self._close_engine(self._engine_order[0])

    def _resolve_backend(self, requested: str) -> str:
        if requested in ("torch", "rust"):
            return requested
        rust_info = llm_info()
        torch_info = torch_llm_info()
        if torch_info.get("available") and torch_info.get("cuda_available"):
            return "torch"
        if rust_info.get("available") and not torch_info.get("available"):
            return "rust"
        if torch_info.get("available"):
            return "torch"
        if rust_info.get("available"):
            return "rust"
        raise ValueError(
            "Neither the Rust LLM runtime nor the PyTorch LLM backend is available."
        )

    def generate(self, payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        raw_model = payload.get("model") or self.model
        if not raw_model:
            raise ValueError("Enter a local model directory path.")
        model_path = Path(str(raw_model)).expanduser()
        if not model_path.is_dir():
            raise ValueError(f"Model directory not found: {model_path}")
        model_path = model_path.resolve()
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Enter a prompt.")
        if len(prompt) > 4000:
            raise ValueError("Prompt must be at most 4000 characters.")
        try:
            max_tokens = int(payload.get("max_tokens", 32))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_tokens must be an integer.") from exc
        if max_tokens < 1 or max_tokens > 256:
            raise ValueError("max_tokens must be between 1 and 256.")
        backend = str(payload.get("backend") or "auto").strip().lower()
        if backend not in ("auto", "torch", "rust"):
            raise ValueError("backend must be auto, torch or rust.")
        raw_penalty = payload.get("repeat_penalty")
        penalty: Optional[float] = None
        if raw_penalty is not None:
            try:
                penalty = float(raw_penalty)
            except (TypeError, ValueError) as exc:
                raise ValueError("repeat_penalty must be a number.") from exc
            if not 0.5 <= penalty <= 3.0:
                raise ValueError("repeat_penalty must be between 0.5 and 3.0.")
        with self._generate_lock:
            resolved = self._resolve_backend(backend)
            if penalty is None:
                penalty = 1.1 if resolved == "rust" else 1.0
            key = f"{resolved}:{model_path}:{penalty}"
            if resolved == "torch":
                engine = self._engines.get(key)
                if engine is None:
                    engine = TorchLlmEngine(
                        model_path,
                        device="auto",
                        dtype="auto",
                        attn_implementation="auto",
                        local_files_only=True,
                        compile=None,
                    )
                    self._store_engine(key, engine)
                tokens = engine.encode_prompt(prompt)
                output = engine.generate_tokens(
                    tokens,
                    max_tokens,
                    temperature=0.0,
                    seed=0,
                    repeat_penalty=penalty,
                )
                result = dict(output)
                if engine.tokenizer is not None:
                    result["text"] = engine.decode_tokens(result.get("tokens", []))
                result["backend"] = "torch"
                result["engine"] = engine.stats()
                return result
            engine = self._engines.get(key)
            if engine is None:
                engine = RustLlmEngine(
                    model_path,
                    quantize_q4=True,
                    threads=0,
                    repeat_penalty=penalty,
                )
                self._store_engine(key, engine)
            tokenizer = load_hf_tokenizer(model_path)
            output = engine.generate(
                prompt,
                max_tokens,
                tokenizer=tokenizer,
                temperature=0.0,
                seed=0,
                use_hf_tokenizer=tokenizer is not None,
            )
            result = dict(output)
            result["backend"] = "rust"
            return result

    def close(self) -> None:
        with self._generate_lock:
            for key in list(self._engine_order):
                self._close_engine(key)


class _WebHandler(BaseHTTPRequestHandler):
    server_version = "AnyNPUWeb/" + __version__

    def log_message(self, fmt: str, *args: Any) -> None:
        if not getattr(self.server, "quiet", False):
            super().log_message(fmt, *args)

    @property
    def console(self) -> WebConsole:
        return self.server.console  # type: ignore[attr-defined]

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_asset(self, name: str) -> None:
        content_type = _ASSET_TYPES.get(name)
        if content_type is None:
            self._send_json(404, {"error": "Not found"})
            return
        path = _ASSETS / name
        if not path.is_file():
            self._send_json(500, {"error": f"Web asset missing: {name}"})
            return
        cache = "no-cache" if name.endswith((".css", ".js", ".html")) else "no-store"
        self._send_bytes(200, path.read_bytes(), content_type, cache=cache)

    def _read_json(self) -> Any:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_WEB_BODY_BYTES:
            raise ValueError("Request body is too large.")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Request body must be valid JSON.") from exc

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                self._send_asset("index.html")
            elif path.lstrip("/") in _ASSET_TYPES and path != "/index.html":
                self._send_asset(path.lstrip("/"))
            elif path == "/api/overview":
                self._send_json(200, self.console.system_snapshot())
            elif path == "/api/benchmarks":
                self._send_json(200, self.console.benchmarks())
            elif path == "/favicon.ico":
                self._send_bytes(204, b"", "image/x-icon")
            else:
                self._send_json(404, {"error": "Not found"})
        except (ValueError, AnyNPUError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        parsed = urlsplit(self.path)
        try:
            if parsed.path != "/api/generate":
                self._send_json(404, {"error": "Not found"})
                return
            payload = self._read_json()
            result = self.console.generate(payload)
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except AnyNPUError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


def create_web_server(
    *,
    host: str = DEFAULT_WEB_HOST,
    port: int = DEFAULT_WEB_PORT,
    model: Optional[str] = None,
    benchmarks_dir: Optional[str] = None,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Build (but do not start) the local AnyNPU web console server."""
    console = WebConsole(model=model, benchmarks_dir=benchmarks_dir)
    server = ThreadingHTTPServer((host, int(port)), _WebHandler)
    server.daemon_threads = True
    server.console = console  # type: ignore[attr-defined]
    server.quiet = bool(quiet)  # type: ignore[attr-defined]
    return server


__all__ = [
    "DEFAULT_WEB_HOST",
    "DEFAULT_WEB_PORT",
    "WebConsole",
    "create_web_server",
    "find_benchmarks_dir",
]
