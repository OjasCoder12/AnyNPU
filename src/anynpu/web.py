"""Local web console for AnyNPU.

``anynpu web`` starts a loopback-only HTTP server that serves a small app for
viewing the committed benchmark results, reading local system/backend status,
chatting with or generating from a local model directory with the AnyNPU Torch
or Rust LLM engine. It uses only the Python standard library and the existing AnyNPU
Python modules; no new dependencies are required.
"""

from __future__ import annotations

import json
import platform
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from urllib.parse import urlsplit

from . import __version__
from .errors import AnyNPUError
from .llm import RustLlmEngine, benchmark_generation, llm_info, load_hf_tokenizer
from .model_discovery import discover_local_models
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
    package_dir = Path(__file__).resolve().parent
    candidates = [
        package_dir / "web_benchmarks",
        Path.cwd() / "benchmarks",
        package_dir.parents[1] / "benchmarks",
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
        models_dirs: Optional[Sequence[str]] = None,
    ) -> None:
        self.model = model
        self.benchmarks_dir = find_benchmarks_dir(benchmarks_dir)
        self.explicit_benchmarks_dir = benchmarks_dir
        self.models_dirs = list(models_dirs or [])
        self._generate_lock = threading.Lock()
        self._engines: Dict[str, Any] = {}
        self._engine_order: list = []
        self._frozen = bool(getattr(sys, "frozen", False))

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
            "web": {
                "frozen": self._frozen,
                "cached_engines": len(self._engines),
                "max_cached_engines": MAX_WEB_ENGINES,
            },
        }

    def local_models(self) -> Dict[str, Any]:
        return discover_local_models(self.models_dirs)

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

    def _model_path(self, payload: Dict[str, Any]) -> Path:
        raw_model = payload.get("model") or self.model
        if not raw_model:
            raise ValueError("Enter a local model directory path.")
        model_path = Path(str(raw_model)).expanduser()
        if not model_path.is_dir():
            raise ValueError(f"Model directory not found: {model_path}")
        return model_path.resolve()

    def _prompt_field(self, payload: Dict[str, Any], limit: int) -> str:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Enter a prompt.")
        if len(prompt) > limit:
            raise ValueError(f"Prompt must be at most {limit} characters.")
        return prompt

    def _int_field(
        self,
        payload: Dict[str, Any],
        key: str,
        default: int,
        minimum: int,
        maximum: int,
    ) -> int:
        raw = payload.get(key, default)
        if isinstance(raw, bool):
            raise ValueError(f"{key} must be an integer.")
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer.") from exc
        if value < minimum or value > maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}.")
        return value

    def _backend_field(self, payload: Dict[str, Any]) -> str:
        backend = str(payload.get("backend") or "auto").strip().lower()
        if backend not in ("auto", "torch", "rust"):
            raise ValueError("backend must be auto, torch or rust.")
        return backend

    def _penalty_field(self, payload: Dict[str, Any]) -> Optional[float]:
        raw_penalty = payload.get("repeat_penalty")
        if raw_penalty is None:
            return None
        try:
            penalty = float(raw_penalty)
        except (TypeError, ValueError) as exc:
            raise ValueError("repeat_penalty must be a number.") from exc
        if not 0.5 <= penalty <= 3.0:
            raise ValueError("repeat_penalty must be between 0.5 and 3.0.")
        return penalty

    def _batch_sizes_field(self, payload: Dict[str, Any]) -> list:
        raw = payload.get("batch_sizes", "1")
        if isinstance(raw, str):
            parts: list = [
                part.strip()
                for part in raw.replace("x", ",").split(",")
                if part.strip()
            ]
        elif isinstance(raw, (list, tuple)):
            parts = list(raw)
        else:
            raise ValueError("batch_sizes must be a comma-separated string or a list.")
        sizes: list = []
        for part in parts:
            if isinstance(part, bool):
                raise ValueError("Batch sizes must be integers.")
            try:
                value = int(part)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid batch size: {part}") from exc
            if value < 1 or value > 2048:
                raise ValueError("Batch sizes must be between 1 and 2048.")
            if value not in sizes:
                sizes.append(value)
        if not sizes:
            raise ValueError("Enter at least one batch size.")
        if len(sizes) > 4:
            raise ValueError("Use at most 4 batch sizes per live run.")
        return sizes

    def _get_torch_engine(self, model_path: Path, penalty: float) -> Any:
        key = f"torch:{model_path}:{penalty}"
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
        return engine

    def _get_rust_engine(self, model_path: Path, penalty: float) -> Any:
        key = f"rust:{model_path}:{penalty}"
        engine = self._engines.get(key)
        if engine is None:
            engine = RustLlmEngine(
                model_path,
                quantize_q4=True,
                threads=0,
                repeat_penalty=penalty,
            )
            self._store_engine(key, engine)
        return engine

    def generate(self, payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        model_path = self._model_path(payload)
        prompt = self._prompt_field(payload, 4000)
        max_tokens = self._int_field(payload, "max_tokens", 32, 1, 256)
        backend = self._backend_field(payload)
        penalty = self._penalty_field(payload)
        with self._generate_lock:
            resolved = self._resolve_backend(backend)
            if penalty is None:
                penalty = 1.1 if resolved == "rust" else 1.0
            if resolved == "torch":
                engine = self._get_torch_engine(model_path, penalty)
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
            engine = self._get_rust_engine(model_path, penalty)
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

    def benchmark(self, payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        model_path = self._model_path(payload)
        prompt = self._prompt_field(payload, 2000)
        max_tokens = self._int_field(payload, "max_tokens", 16, 1, 128)
        runs = self._int_field(payload, "runs", 2, 1, 5)
        warmup = self._int_field(payload, "warmup", 1, 0, 3)
        batches = self._batch_sizes_field(payload)
        backend = self._backend_field(payload)
        penalty = self._penalty_field(payload)
        with self._generate_lock:
            resolved = self._resolve_backend(backend)
            if penalty is None:
                penalty = 1.1 if resolved == "rust" else 1.0
            if resolved == "torch":
                engine = self._get_torch_engine(model_path, penalty)
                tokens = engine.encode_prompt(prompt)
                report = engine.benchmark_batches(
                    tokens,
                    batches,
                    max_tokens,
                    runs=runs,
                    warmup=warmup,
                    sample_gpu=True,
                )
                result = dict(report)
                result.update(
                    {
                        "backend": "torch",
                        "live": True,
                        "prompt_tokens": len(tokens),
                        "max_tokens": max_tokens,
                        "runs": runs,
                        "warmup": warmup,
                        "batch_sizes": batches,
                        "engine": engine.stats(),
                    }
                )
                return result
            engine = self._get_rust_engine(model_path, penalty)
            tokenizer = load_hf_tokenizer(model_path)
            tokens: list = []
            if tokenizer is not None:
                encoded = tokenizer.encode(prompt, add_special_tokens=False)
                if hasattr(encoded, "tolist"):
                    encoded = encoded.tolist()
                if encoded and isinstance(encoded[0], list):
                    encoded = encoded[0]
                tokens = [int(token) for token in encoded]
            if not tokens:
                tokens = list(prompt.encode("utf-8"))
            if not tokens:
                raise ValueError("Prompt produced no tokens.")
            report = benchmark_generation(
                engine,
                tokens,
                max_tokens,
                runs=runs,
                warmup=warmup,
                temperature=0.0,
                seed=0,
            )
            sampled = report.get("results", [])
            best_tokens_s = max(
                (float(row.get("tokens_per_s") or 0.0) for row in sampled),
                default=0.0,
            )
            row = {
                "batch": 1,
                "median_tokens_per_s": round(
                    float(report.get("median_tokens_per_s") or 0.0), 2
                ),
                "best_tokens_per_s": round(best_tokens_s, 2),
                "median_decode_ms": round(
                    float(report.get("median_decode_ms") or 0.0), 3
                ),
                "gpu_utilization_avg_pct": None,
                "gpu_utilization_max_pct": None,
                "gpu_memory_max_mib": None,
                "mode": "rust-generate",
            }
            result = {
                "backend": "rust",
                "live": True,
                "mode": "rust-generate",
                "results": [row],
                "best": row,
                "single": row,
                "prompt_tokens": len(tokens),
                "max_tokens": max_tokens,
                "runs": runs,
                "warmup": warmup,
                "batch_sizes": batches,
                "requested_batch_sizes": batches,
                "engine": engine.stats(),
            }
            if batches != [1]:
                result["note"] = (
                    "The Rust LLM engine runs one stream at a time; batch sizes "
                    "other than 1 were measured as batch 1."
                )
            return result

    def _float_field(
        self,
        payload: Dict[str, Any],
        key: str,
        default: float,
        minimum: float,
        maximum: float,
    ) -> float:
        raw = payload.get(key, default)
        if isinstance(raw, bool):
            raise ValueError(f"{key} must be a number.")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a number.") from exc
        if not minimum <= value <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}.")
        return value

    def _chat_messages_field(self, payload: Dict[str, Any]) -> list:
        raw = payload.get("messages")
        if not isinstance(raw, list) or not raw:
            raise ValueError("messages must be a non-empty list.")
        if len(raw) > 60:
            raise ValueError("Use at most 60 messages per chat request.")
        messages: list = []
        total = 0
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Each message must be an object with role and content.")
            role = str(item.get("role") or "").strip().lower()
            if role not in ("user", "assistant"):
                raise ValueError("Message roles must be user or assistant.")
            content = str(item.get("content") or "").strip()
            if not content:
                raise ValueError("Message content must not be empty.")
            if len(content) > 12000:
                raise ValueError("Each message must be at most 12000 characters.")
            total += len(content)
            if total > 48000:
                raise ValueError(
                    "Conversation is too long; start a new chat or remove older messages."
                )
            messages.append({"role": role, "content": content})
        if messages[-1]["role"] != "user":
            raise ValueError("The last message must be from the user.")
        return messages

    def _chat_system_field(self, payload: Dict[str, Any]) -> str:
        system = str(payload.get("system") or "").strip()
        if len(system) > 4000:
            raise ValueError("System prompt must be at most 4000 characters.")
        return system

    def _model_context_limit(self, model_path: Path) -> int:
        config_path = model_path / "config.json"
        if config_path.is_file():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                for key in ("max_position_embeddings", "n_positions", "seq_length", "n_ctx"):
                    value = config.get(key)
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and value > 0
                    ):
                        return max(64, min(int(value), 32768))
            except Exception:
                pass
        return 2048

    def _render_chat_prompt(self, tokenizer: Any, chat_messages: list) -> str:
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                rendered = tokenizer.apply_chat_template(
                    chat_messages, tokenize=False, add_generation_prompt=True
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                pass
        parts: list = []
        for message in chat_messages:
            role = message["role"]
            label = {
                "system": "System",
                "user": "User",
                "assistant": "Assistant",
            }.get(role, role.title())
            parts.append(f"### {label}:\n{message['content']}")
        parts.append("### Assistant:\n")
        return "\n\n".join(parts)

    def _prepare_chat_input(
        self,
        tokenizer: Any,
        model_path: Path,
        system: str,
        messages: list,
        max_tokens: int,
    ) -> tuple:
        chat_messages: list = []
        if system:
            chat_messages.append({"role": "system", "content": system})
        chat_messages.extend(messages)
        context_limit = self._model_context_limit(model_path)
        budget = max(16, context_limit - max_tokens - 16)
        work = [dict(message) for message in chat_messages]
        rendered = ""
        tokens: list = []
        while True:
            rendered = self._render_chat_prompt(tokenizer, work)
            if tokenizer is not None:
                try:
                    encoded = tokenizer.encode(rendered, add_special_tokens=False)
                except Exception as exc:
                    raise ValueError(f"Could not encode chat prompt: {exc}") from exc
                if hasattr(encoded, "tolist"):
                    encoded = encoded.tolist()
                if encoded and isinstance(encoded[0], list):
                    encoded = encoded[0]
                tokens = [int(token) for token in encoded]
            else:
                tokens = list(rendered.encode("utf-8"))
            if not tokens:
                raise ValueError("Chat prompt produced no tokens.")
            if len(tokens) <= budget:
                break
            drop_index = None
            for index, message in enumerate(work):
                if message["role"] != "system" and index < len(work) - 1:
                    drop_index = index
                    break
            if drop_index is None:
                if tokenizer is not None:
                    tokens = tokens[-budget:]
                else:
                    raw = rendered.encode("utf-8")[-budget:]
                    rendered = raw.decode("utf-8", errors="ignore")
                    tokens = list(rendered.encode("utf-8"))
                break
            work.pop(drop_index)
            first_non_system = next(
                (i for i, message in enumerate(work) if message["role"] != "system"),
                None,
            )
            if (
                first_non_system is not None
                and work[first_non_system]["role"] == "assistant"
                and first_non_system < len(work) - 1
            ):
                work.pop(first_non_system)
        return rendered, tokens, len(chat_messages) - len(work), context_limit

    def chat(self, payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        model_path = self._model_path(payload)
        messages = self._chat_messages_field(payload)
        system = self._chat_system_field(payload)
        max_tokens = self._int_field(payload, "max_tokens", 128, 1, 256)
        backend = self._backend_field(payload)
        penalty = self._penalty_field(payload)
        temperature = self._float_field(payload, "temperature", 0.0, 0.0, 2.0)
        top_p = self._float_field(payload, "top_p", 0.95, 0.1, 1.0)
        with self._generate_lock:
            resolved = self._resolve_backend(backend)
            if penalty is None:
                penalty = 1.1 if resolved == "rust" else 1.0
            top_p_value = None if temperature <= 0.0 else top_p
            if resolved == "torch":
                engine = self._get_torch_engine(model_path, penalty)
                try:
                    tokenizer = engine._ensure_tokenizer()
                except Exception as exc:
                    raise ValueError(
                        "This model directory needs a Hugging Face tokenizer for chat."
                    ) from exc
                rendered, tokens, truncated, context_limit = self._prepare_chat_input(
                    tokenizer, model_path, system, messages, max_tokens
                )
                output = engine.generate_tokens(
                    tokens,
                    max_tokens,
                    temperature=temperature,
                    top_p=top_p_value,
                    seed=0,
                    repeat_penalty=penalty,
                )
                result = dict(output)
                generated = result.get("tokens", [])
                try:
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                except Exception:
                    text = engine.decode_tokens(generated)
                result["text"] = str(text or "").strip()
                result["backend"] = "torch"
                result["engine"] = engine.stats()
            else:
                engine = self._get_rust_engine(model_path, penalty)
                tokenizer = load_hf_tokenizer(model_path)
                rendered, tokens, truncated, context_limit = self._prepare_chat_input(
                    tokenizer, model_path, system, messages, max_tokens
                )
                if tokenizer is not None:
                    output = engine.generate_tokens(
                        tokens,
                        max_tokens,
                        temperature=temperature,
                        top_p=top_p_value,
                        seed=0,
                    )
                    result = dict(output)
                    generated = result.get("tokens", [])
                    try:
                        text = tokenizer.decode(generated, skip_special_tokens=True)
                    except Exception:
                        text = " ".join(str(token) for token in generated)
                    result["text"] = str(text or "").strip()
                else:
                    output = engine.generate(
                        rendered,
                        max_tokens,
                        tokenizer=None,
                        temperature=temperature,
                        top_p=top_p_value,
                        seed=0,
                        use_hf_tokenizer=False,
                    )
                    result = dict(output)
                    result["text"] = str(result.get("text") or "").strip()
                result["backend"] = "rust"
            result["reply"] = {"role": "assistant", "content": result["text"]}
            result["chat"] = {
                "system": system or None,
                "context_limit": context_limit,
                "truncated_messages": truncated,
            }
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
            elif path == "/api/models":
                self._send_json(200, self.console.local_models())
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
            if parsed.path not in ("/api/generate", "/api/bench", "/api/chat"):
                self._send_json(404, {"error": "Not found"})
                return
            payload = self._read_json()
            if parsed.path == "/api/generate":
                result = self.console.generate(payload)
            elif parsed.path == "/api/chat":
                result = self.console.chat(payload)
            else:
                result = self.console.benchmark(payload)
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
    models_dirs: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Build (but do not start) the local AnyNPU web console server."""
    console = WebConsole(
        model=model,
        benchmarks_dir=benchmarks_dir,
        models_dirs=models_dirs,
    )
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
