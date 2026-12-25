"""Persistent AnyNPU inference server and Python client.

The server keeps compiled ONNX Runtime sessions warm inside one process, so
repeated calls skip session creation and vendor compilation (which can take
milliseconds on Core ML or minutes on Vitis AI/QNN). Any language that can
send HTTP requests can then use the NPU through a small JSON API.

Security defaults:

* bind to ``127.0.0.1`` only;
* optionally require ``Authorization: Bearer <token>`` on every ``/v1/*`` call;
* only serve the models explicitly listed at startup;
* reject oversized request bodies (default limit 64 MiB).

Inference/benchmark/tune requests are serialised through one accelerator lock:
HTTP handling stays concurrent, but only one NPU job runs at a time, which is
the safe and usually fastest behaviour for a single accelerator.
"""

from __future__ import annotations

import hmac
import io
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import urlsplit

import numpy as np

from . import __version__
from .bundle import read_manifest, resolve_onnx_model_path
from .doctor import build_doctor_report
from .driver import NPUDriver
from .errors import (
    AnyNPUError,
    ModelError,
    NPUClientError,
    NoProviderAvailableError,
    ProviderError,
    ProviderNotFoundError,
    ProviderUnavailableError,
    SessionCreationError,
)
from .feeds import build_feeds_from_values, describe_inputs, describe_outputs
from .tuning import benchmark_model, lookup_tuned_provider_for_hash, tune_model
from .utils import sha256_file, truncate, tuning_cache_path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_MAX_SESSIONS = 8
DEFAULT_MAX_BODY_BYTES = 64 * 1024 * 1024
_MODES = ("latency", "throughput", "efficiency")


# ---------------------------------------------------------------------------
# Model spec parsing and request validation helpers
# ---------------------------------------------------------------------------


def parse_model_specs(specs: Sequence[str]) -> Dict[str, str]:
    """Parse ``NAME=PATH`` or bare ``PATH`` model arguments into a name map."""
    if not specs:
        raise ValueError("At least one model is required: anynpu serve MODEL [NAME=MODEL ...]")
    models: Dict[str, str] = {}
    for raw in specs:
        text = str(raw).strip()
        if not text:
            continue
        name = ""
        path_text = text
        if "=" in text:
            left, right = text.split("=", 1)
            # Treat the left side as a name only if it does not look like part
            # of a filesystem path (drive letters, separators).
            if left and right and not any(ch in left for ch in ("/", "\\", ":")):
                name = left.strip()
                path_text = right.strip()
        path = Path(path_text).expanduser()
        if path.is_dir() and read_manifest(path) is not None:
            try:
                resolved = resolve_onnx_model_path(path)
            except ModelError as exc:
                raise ValueError(str(exc)) from exc
            if not isinstance(resolved, (str, os.PathLike)) or not Path(resolved).is_file():
                raise ValueError(f"Model directory {path} is not a valid ONNX model bundle.")
            default_name = path.name
            model_path = Path(resolved).resolve()
        elif path.is_file():
            default_name = path.stem
            model_path = path.resolve()
        else:
            raise ValueError(f"Model file not found: {path}")
        if not name:
            name = default_name
        if not name:
            raise ValueError(f"Could not derive a model name from {raw!r}; use NAME=PATH.")
        if name in models:
            raise ValueError(
                f"Duplicate model name {name!r}. Use NAME=PATH to give each model a distinct name."
            )
        models[name] = str(model_path)
    if not models:
        raise ValueError("At least one model is required: anynpu serve MODEL [NAME=MODEL ...]")
    return models


class RequestError(Exception):
    """An HTTP-level client error raised by the service layer."""

    def __init__(self, status: int, message: str, kind: str = "BadRequest", headers: Optional[Dict[str, str]] = None) -> None:
        super().__init__(message)
        self.status = int(status)
        self.kind = kind
        self.headers = dict(headers or {})


def _require_object(body: Any) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise RequestError(400, "Request body must be a JSON object")
    return body


def _provider_field(body: Dict[str, Any], default: Optional[str]) -> Optional[str]:
    raw = body.get("provider", default)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise RequestError(400, "'provider' must be a string or null")
    value = raw.strip()
    if value.lower() in ("", "auto", "best", "default"):
        return None
    return value


def _mode_field(body: Dict[str, Any], default: str) -> str:
    raw = body.get("mode", default)
    if raw is None:
        return default
    if not isinstance(raw, str) or raw not in _MODES:
        raise RequestError(400, f"'mode' must be one of {', '.join(_MODES)}")
    return raw


def _bool_field(body: Dict[str, Any], key: str, default: bool) -> bool:
    raw = body.get(key, default)
    if not isinstance(raw, bool):
        raise RequestError(400, f"{key!r} must be true or false")
    return raw


def _int_field(
    body: Dict[str, Any],
    key: str,
    default: Optional[int],
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> Optional[int]:
    raw = body.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise RequestError(400, f"{key!r} must be an integer")
    if minimum is not None and raw < minimum:
        raise RequestError(400, f"{key!r} must be >= {minimum}")
    if maximum is not None and raw > maximum:
        raise RequestError(400, f"{key!r} must be <= {maximum}")
    return raw


def _float_field(
    body: Dict[str, Any],
    key: str,
    default: float,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    raw = body.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RequestError(400, f"{key!r} must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise RequestError(400, f"{key!r} must be a finite number")
    if minimum is not None and value < minimum:
        raise RequestError(400, f"{key!r} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise RequestError(400, f"{key!r} must be <= {maximum}")
    return value


def _parse_provider_options(body: Dict[str, Any]) -> Dict[str, str]:
    raw = body.get("provider_options")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RequestError(400, "'provider_options' must be an object of scalar values")
    parsed: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise RequestError(400, "provider option keys must be non-empty strings")
        if value is None:
            continue
        if isinstance(value, bool):
            parsed[key] = "1" if value else "0"
        elif isinstance(value, (str, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise RequestError(400, f"provider option {key!r} must be finite")
            parsed[key] = str(value)
        else:
            raise RequestError(400, f"provider option {key!r} must be a string, number or boolean")
    return parsed


def _array_to_json(array: np.ndarray) -> Any:
    arr = np.asarray(array)
    if arr.dtype == object:
        return arr.astype(str).tolist()
    if arr.dtype.name == "bfloat16":
        return arr.astype(np.float32).tolist()
    return arr.tolist()


def _response_format(body: Dict[str, Any], accept_header: str) -> str:
    raw = body.get("response_format")
    if raw is None:
        if "application/x-npz" in (accept_header or "").lower():
            return "npz"
        return "json"
    if not isinstance(raw, str) or raw.lower() not in ("json", "npz"):
        raise RequestError(400, "'response_format' must be 'json' or 'npz'")
    return raw.lower()


# ---------------------------------------------------------------------------
# Service layer
# ---------------------------------------------------------------------------


@dataclass
class _CachedSession:
    bundle: Any
    key: Tuple[str, Tuple[Any, ...]]
    created_at: float
    last_used: float
    hits: int = 0


class NPUService:
    """State and logic behind the HTTP API (usable directly in tests/apps)."""

    def __init__(
        self,
        models: Mapping[str, str] | Sequence[str],
        *,
        driver: Optional[NPUDriver] = None,
        default_provider: Optional[str] = None,
        default_mode: str = "latency",
        strict_npu: bool = False,
        cache_dir: Optional[Path] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        token: Optional[str] = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        quiet: bool = False,
    ) -> None:
        if isinstance(models, Mapping):
            if not models:
                raise ValueError("At least one model is required")
            parsed: Dict[str, str] = {}
            for name, raw_path in models.items():
                path = Path(str(raw_path)).expanduser()
                if path.is_dir() and read_manifest(path) is not None:
                    try:
                        resolved = resolve_onnx_model_path(path)
                    except ModelError as exc:
                        raise ValueError(str(exc)) from exc
                    if isinstance(resolved, (str, os.PathLike)) and Path(resolved).is_file():
                        parsed[str(name)] = str(Path(resolved).resolve())
                        continue
                if not path.is_file():
                    raise ValueError(f"Model file for {name!r} not found: {path}")
                parsed[str(name)] = str(path.resolve())
        else:
            parsed = parse_model_specs(list(models))
        if default_mode not in _MODES:
            raise ValueError(f"default_mode must be one of {', '.join(_MODES)}")
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        if max_body_bytes < 1024:
            raise ValueError("max_body_bytes must be at least 1024")
        if token is not None and not isinstance(token, str):
            raise ValueError("token must be a string")
        self.models: Dict[str, str] = parsed
        self.driver = driver if driver is not None else NPUDriver()
        self.default_provider = default_provider
        self.default_mode = default_mode
        self.strict_npu = bool(strict_npu)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.provider_options: Dict[str, str] = {}
        for key, value in (provider_options or {}).items():
            if value is None:
                continue
            if isinstance(value, bool):
                self.provider_options[str(key)] = "1" if value else "0"
            else:
                self.provider_options[str(key)] = str(value)
        self.max_sessions = int(max_sessions)
        self.token = token or None
        self.max_body_bytes = int(max_body_bytes)
        self.quiet = bool(quiet)

        self._infer_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._started_at = time.time()
        self._sessions: "OrderedDict[Tuple[str, Tuple[Any, ...]], _CachedSession]" = OrderedDict()
        self._signatures: Dict[str, Tuple[int, int]] = {}
        self._model_hashes: Dict[str, str] = {}
        self._loaded_counts: Dict[str, int] = {name: 0 for name in self.models}
        self._stats: Dict[str, int] = {
            "requests_total": 0,
            "errors_total": 0,
            "runs_total": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "evictions": 0,
            "invalidations": 0,
            "unloaded_total": 0,
            "fallbacks": 0,
            "benches_total": 0,
            "tunes_total": 0,
        }
        for name, path in self.models.items():
            st = os.stat(path)
            self._signatures[name] = (st.st_size, st.st_mtime_ns)

    # -- stats / payload helpers ------------------------------------------
    def increment(self, name: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[name] = self._stats.get(name, 0) + int(delta)

    def _adjust_loaded(self, model_name: str, delta: int) -> None:
        with self._stats_lock:
            self._loaded_counts[model_name] = max(0, self._loaded_counts.get(model_name, 0) + delta)

    def snapshot_stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            stats: Dict[str, Any] = dict(self._stats)
            stats["sessions_loaded"] = sum(self._loaded_counts.values())
        stats["uptime_s"] = round(time.time() - self._started_at, 3)
        stats["max_sessions"] = self.max_sessions
        return stats

    def _model_summaries(self) -> List[Dict[str, Any]]:
        with self._stats_lock:
            counts = dict(self._loaded_counts)
        summaries: List[Dict[str, Any]] = []
        for name, path in self.models.items():
            try:
                st = os.stat(path)
                size: Optional[int] = st.st_size
                exists = True
            except OSError:
                size = None
                exists = False
            summaries.append(
                {
                    "name": name,
                    "file": Path(path).name,
                    "path": path,
                    "exists": exists,
                    "size_bytes": size,
                    "loaded_sessions": counts.get(name, 0),
                }
            )
        return summaries

    def server_snapshot(self) -> Dict[str, Any]:
        return {
            "default_provider": self.default_provider,
            "default_mode": self.default_mode,
            "strict_npu": self.strict_npu,
            "cache_enabled": self.cache_dir is not None,
            "auth_required": bool(self.token),
            "max_sessions": self.max_sessions,
            "tuning_cache": str(tuning_cache_path()),
            "stats": self.snapshot_stats(),
            "models": self._model_summaries(),
        }

    def health(self) -> Dict[str, Any]:
        stats = self.snapshot_stats()
        return {
            "status": "ok",
            "anynpu_version": __version__,
            "uptime_s": stats["uptime_s"],
            "models": len(self.models),
            "sessions_loaded": stats["sessions_loaded"],
            "requests_total": stats["requests_total"],
        }

    def models_payload(self) -> Dict[str, Any]:
        return {"models": self._model_summaries()}

    def status(self) -> Dict[str, Any]:
        report = build_doctor_report(self.driver, include_training=False)
        report["server"] = self.server_snapshot()
        return report

    # -- internals (callers hold _infer_lock except where noted) ----------
    def _resolve_model(self, value: Any) -> str:
        if value is None or value == "":
            if len(self.models) == 1:
                return next(iter(self.models))
            raise RequestError(
                400,
                "'model' is required when multiple models are configured. "
                f"Configured models: {', '.join(self.models)}.",
            )
        if not isinstance(value, str):
            raise RequestError(400, "'model' must be a string")
        if value in self.models:
            return value
        for name, path in self.models.items():
            if value == path:
                return name
        raise RequestError(404, f"Unknown model {value!r}. Configured models: {', '.join(self.models)}.")

    def _ensure_fresh(self, model_name: str) -> None:
        path = self.models[model_name]
        try:
            st = os.stat(path)
        except OSError as exc:
            raise ModelError(f"Model file for {model_name!r} is not accessible: {path} ({exc})") from exc
        signature = (st.st_size, st.st_mtime_ns)
        old = self._signatures.get(model_name)
        if old is not None and old != signature:
            dropped = self._drop_model_sessions(model_name)
            self._signatures[model_name] = signature
            self._model_hashes.pop(model_name, None)
            if dropped:
                self.increment("invalidations", dropped)
        if model_name not in self._model_hashes:
            # Hash once per model version so the tuning-cache lookup does not
            # re-read a large model file on every request.
            try:
                self._model_hashes[model_name] = sha256_file(path)
            except OSError as exc:
                raise ModelError(f"Could not read model {model_name!r}: {exc}") from exc

    def _drop_model_sessions(self, model_name: Optional[str]) -> int:
        keys = [key for key in self._sessions if model_name is None or key[0] == model_name]
        for key in keys:
            entry = self._sessions.pop(key, None)
            if entry is not None:
                self._adjust_loaded(key[0], -1)
        return len(keys)

    def _params(self, body: Dict[str, Any], model_name: str) -> Dict[str, Any]:
        provider = _provider_field(body, self.default_provider)
        mode = _mode_field(body, self.default_mode)
        strict_npu = _bool_field(body, "strict_npu", self.strict_npu)
        allow_fallback = _bool_field(body, "allow_fallback", True)
        options = dict(self.provider_options)
        options.update(_parse_provider_options(body))
        effective_provider = provider
        if effective_provider is None:
            model_hash = self._model_hashes.get(model_name)
            if model_hash:
                effective_provider = lookup_tuned_provider_for_hash(self.driver, model_hash, mode=mode)
        key = (
            model_name,
            (
                effective_provider or "auto",
                mode,
                strict_npu,
                allow_fallback,
                tuple(sorted(options.items())),
            ),
        )
        return {
            "provider": effective_provider,
            "mode": mode,
            "strict_npu": strict_npu,
            "allow_fallback": allow_fallback,
            "options": options,
            "cache_key": key,
        }

    def _session_for(self, model_name: str, params: Dict[str, Any]) -> Tuple[_CachedSession, bool]:
        key = params["cache_key"]
        cached = self._sessions.get(key)
        if cached is not None:
            cached.last_used = time.time()
            cached.hits += 1
            self._sessions.move_to_end(key)
            self.increment("cache_hits")
            return cached, True
        self.increment("cache_misses")
        bundle = self.driver.create_session(
            self.models[model_name],
            provider=params["provider"],
            mode=params["mode"],
            cache_dir=self.cache_dir,
            provider_options=params["options"] or None,
            allow_fallback=params["allow_fallback"],
            strict_npu=params["strict_npu"],
        )
        entry = _CachedSession(bundle=bundle, key=key, created_at=time.time(), last_used=time.time())
        self._sessions[key] = entry
        self._sessions.move_to_end(key)
        self._adjust_loaded(model_name, 1)
        if any(not attempt.success for attempt in bundle.attempts):
            self.increment("fallbacks")
        while len(self._sessions) > self.max_sessions:
            old_key, _ = self._sessions.popitem(last=False)
            self._adjust_loaded(old_key[0], -1)
            self.increment("evictions")
        return entry, False

    @staticmethod
    def _provider_payload(bundle: Any) -> Dict[str, Any]:
        return {
            "id": bundle.provider_id,
            "name": bundle.provider_name,
            "tier": bundle.tier,
            "ep_name": bundle.ep_name,
            "ep_used": list(bundle.ep_used),
            "mode": bundle.mode,
        }

    def _session_payload(
        self, model_name: str, bundle: Any, warm: bool, queue_ms: float
    ) -> Dict[str, Any]:
        return {
            "model": model_name,
            "warm": bool(warm),
            "queue_ms": round(queue_ms, 3),
            "session_load_ms": round(float(bundle.load_ms), 3),
            "mode": bundle.session_mode,
            "provider": self._provider_payload(bundle),
            "attempts": [attempt.to_dict() for attempt in bundle.attempts],
            "cache_retry": bool(bundle.cache_retry),
        }

    # -- operations --------------------------------------------------------
    def run(self, body: Dict[str, Any], response_format: str = "json") -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        """Run one inference request. Returns (payload, arrays)."""
        body = _require_object(body)
        if response_format not in ("json", "npz"):
            raise RequestError(400, "'response_format' must be 'json' or 'npz'")
        model_name = self._resolve_model(body.get("model"))
        inputs = body.get("inputs")
        if inputs is None:
            inputs = {}
        if not isinstance(inputs, dict):
            raise RequestError(400, "'inputs' must be an object mapping input names to tensors")
        seed = _int_field(body, "seed", 0) or 0
        batch_size = _int_field(body, "batch_size", None, minimum=1)
        wait_started = time.perf_counter()
        with self._infer_lock:
            queue_ms = (time.perf_counter() - wait_started) * 1000.0
            self._ensure_fresh(model_name)
            params = self._params(body, model_name)
            entry, warm = self._session_for(model_name, params)
            bundle = entry.bundle
            try:
                feeds, random_names = build_feeds_from_values(
                    bundle,
                    inputs,
                    seed=seed,
                    batch_size=batch_size,
                    fill_random=True,
                )
            except ModelError as exc:
                raise RequestError(400, str(exc), kind="InvalidInputs") from exc
            run_started = time.perf_counter()
            try:
                outputs = bundle.run(feeds)
            except Exception as exc:
                raise AnyNPUError(
                    f"Inference failed on {bundle.provider_id}: {truncate(str(exc), 500)}"
                ) from exc
            inference_ms = (time.perf_counter() - run_started) * 1000.0
            self.increment("runs_total")
            output_metas = bundle.outputs
            arrays: Dict[str, np.ndarray] = {}
            for index, value in enumerate(outputs):
                name = output_metas[index].name if index < len(output_metas) else f"output_{index}"
                arrays[name] = np.asarray(value)
            payload = self._session_payload(model_name, bundle, warm, queue_ms)
            payload.update(
                {
                    "inference_ms": round(inference_ms, 3),
                    "random_inputs": random_names,
                    "inputs": describe_inputs(bundle),
                    "outputs": {},
                }
            )
            if response_format == "json":
                payload["outputs"] = {
                    name: {
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "data": _array_to_json(arr),
                    }
                    for name, arr in arrays.items()
                }
            return payload, arrays

    def warm(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Create (or reuse) a warm session for a model and return its info."""
        body = _require_object(body)
        model_name = self._resolve_model(body.get("model"))
        wait_started = time.perf_counter()
        with self._infer_lock:
            queue_ms = (time.perf_counter() - wait_started) * 1000.0
            self._ensure_fresh(model_name)
            params = self._params(body, model_name)
            entry, warm = self._session_for(model_name, params)
            payload = self._session_payload(model_name, entry.bundle, warm, queue_ms)
            payload["inputs"] = describe_inputs(entry.bundle)
            payload["outputs"] = describe_outputs(entry.bundle)
            return payload

    def unload(self, body: Dict[str, Any]) -> Dict[str, Any]:
        body = _require_object(body)
        raw_model = body.get("model")
        model_name = self._resolve_model(raw_model) if raw_model not in (None, "") else None
        with self._infer_lock:
            removed = self._drop_model_sessions(model_name)
            if removed:
                self.increment("unloaded_total", removed)
            return {"unloaded": removed, "remaining": self.snapshot_stats()["sessions_loaded"]}

    def _bench_params(self, body: Dict[str, Any], model_name: str, tuning: bool) -> Dict[str, Any]:
        provider = _provider_field(body, self.default_provider)
        mode = _mode_field(body, self.default_mode)
        strict_npu = _bool_field(body, "strict_npu", self.strict_npu)
        options = dict(self.provider_options)
        options.update(_parse_provider_options(body))
        default_runs = 10 if tuning else 20
        default_warmup = 3 if tuning else 5
        return {
            "provider": provider,
            "mode": mode,
            "strict_npu": strict_npu,
            "options": options,
            "runs": _int_field(body, "runs", default_runs, minimum=1, maximum=100000) or default_runs,
            "warmup": _int_field(body, "warmup", default_warmup, minimum=0, maximum=100000),
            "atol": _float_field(body, "atol", 1e-2, minimum=0.0),
            "rtol": _float_field(body, "rtol", 1e-2, minimum=0.0),
            "seed": _int_field(body, "seed", 0) or 0,
            "batch_size": _int_field(body, "batch_size", None, minimum=1),
        }

    def bench(self, body: Dict[str, Any]) -> Dict[str, Any]:
        body = _require_object(body)
        model_name = self._resolve_model(body.get("model"))
        params = self._bench_params(body, model_name, tuning=False)
        wait_started = time.perf_counter()
        with self._infer_lock:
            queue_ms = (time.perf_counter() - wait_started) * 1000.0
            self._ensure_fresh(model_name)
            results = benchmark_model(
                self.driver,
                self.models[model_name],
                provider=params["provider"],
                strict_npu=params["strict_npu"],
                mode=params["mode"],
                cache_dir=self.cache_dir,
                provider_options=params["options"] or None,
                runs=int(params["runs"]),
                warmup=int(params["warmup"]),
                atol=float(params["atol"]),
                rtol=float(params["rtol"]),
                seed=int(params["seed"]),
                batch_size=params["batch_size"],
            )
            self.increment("benches_total")
            return {
                "model": model_name,
                "queue_ms": round(queue_ms, 3),
                "mode": params["mode"],
                "runs": params["runs"],
                "warmup": params["warmup"],
                "results": [result.to_dict() for result in results],
            }

    def tune(self, body: Dict[str, Any]) -> Dict[str, Any]:
        body = _require_object(body)
        model_name = self._resolve_model(body.get("model"))
        params = self._bench_params(body, model_name, tuning=True)
        write_cache = _bool_field(body, "write_cache", True)
        wait_started = time.perf_counter()
        with self._infer_lock:
            queue_ms = (time.perf_counter() - wait_started) * 1000.0
            self._ensure_fresh(model_name)
            outcome = tune_model(
                self.driver,
                self.models[model_name],
                provider=params["provider"],
                strict_npu=params["strict_npu"],
                mode=params["mode"],
                cache_dir=self.cache_dir,
                provider_options=params["options"] or None,
                runs=int(params["runs"]),
                warmup=int(params["warmup"]),
                atol=float(params["atol"]),
                rtol=float(params["rtol"]),
                seed=int(params["seed"]),
                batch_size=params["batch_size"],
                cache_path=tuning_cache_path(),
                write_cache=write_cache,
            )
            # Drop warm sessions for this model so the next run picks up the
            # newly tuned provider selection.
            dropped = self._drop_model_sessions(model_name)
            if dropped:
                self.increment("invalidations", dropped)
            self.increment("tunes_total")
            payload = {"model": model_name, "queue_ms": round(queue_ms, 3), **outcome.to_dict()}
            return payload


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


def _map_exception(exc: Exception) -> Tuple[int, str, str]:
    if isinstance(exc, RequestError):
        return exc.status, exc.kind, str(exc)
    if isinstance(exc, (ProviderUnavailableError, NoProviderAvailableError)):
        return 503, type(exc).__name__, str(exc)
    if isinstance(exc, ProviderNotFoundError):
        return 400, "UnknownProvider", str(exc)
    if isinstance(exc, SessionCreationError):
        return 500, "SessionCreationError", str(exc)
    if isinstance(exc, ModelError):
        return 400, "ModelError", str(exc)
    if isinstance(exc, ProviderError):
        return 500, type(exc).__name__, str(exc)
    if isinstance(exc, AnyNPUError):
        return 500, type(exc).__name__, str(exc)
    if isinstance(exc, ValueError):
        return 400, "ValueError", str(exc)
    return 500, type(exc).__name__, truncate(str(exc), 500)


class _Handler(BaseHTTPRequestHandler):
    server_version = f"AnyNPU/{__version__}"
    protocol_version = "HTTP/1.1"

    @property
    def service(self) -> NPUService:
        return self.server.service  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.service.quiet:
            return
        sys.stderr.write(
            "%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), fmt % args)
        )

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-AnyNPU-Version", __version__)
        for key, value in (extra_headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: Any,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=True, default=str).encode("utf-8")
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            status = 500
            body = json.dumps({"error": f"could not serialise response: {exc}", "type": "SerializationError"}).encode("utf-8")
        self._send(status, body, extra_headers=extra_headers)

    def _authorized(self) -> bool:
        token = self.service.token
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        parts = header.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return hmac.compare_digest(parts[1].strip().encode("utf-8"), token.encode("utf-8"))

    def _read_json(self) -> Dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return {}
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestError(400, "Invalid Content-Length header") from exc
        if length < 0:
            raise RequestError(400, "Invalid Content-Length header")
        if length > self.service.max_body_bytes:
            self.close_connection = True
            raise RequestError(
                413,
                f"Request body exceeds the {self.service.max_body_bytes} byte limit "
                "(raise it with anynpu serve --max-body-mb).",
                kind="PayloadTooLarge",
            )
        raw = self.rfile.read(length) if length else b""
        if not raw.strip():
            return {}
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RequestError(400, "Request body is not valid UTF-8") from exc
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise RequestError(400, f"Request body is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise RequestError(400, "Request body must be a JSON object")
        return data

    def _handle_error(self, exc: Exception, extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.service.increment("errors_total")
        status, kind, message = _map_exception(exc)
        headers: Dict[str, str] = dict(extra_headers or {})
        if isinstance(exc, RequestError):
            headers.update(exc.headers)
        if self.close_connection:
            headers.setdefault("Connection", "close")
        try:
            self._send_json(status, {"error": message, "type": kind}, extra_headers=headers or None)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _unauthorized(self) -> RequestError:
        return RequestError(
            401,
            "Missing or invalid bearer token. Send 'Authorization: Bearer <token>'.",
            kind="Unauthorized",
            headers={"WWW-Authenticate": 'Bearer realm="anynpu"'},
        )

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            service = self.service
            if path == "/health":
                self._send_json(200, service.health())
                return
            if not path.startswith("/v1/"):
                raise RequestError(404, f"Unknown endpoint {path}")
            service.increment("requests_total")
            if not self._authorized():
                raise self._unauthorized()
            if path == "/v1/status":
                self._send_json(200, service.status())
                return
            if path == "/v1/models":
                self._send_json(200, service.models_payload())
                return
            raise RequestError(404, f"Unknown endpoint {path}")
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self._handle_error(exc)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            service = self.service
            if not path.startswith("/v1/"):
                raise RequestError(404, f"Unknown endpoint {path}")
            service.increment("requests_total")
            if not self._authorized():
                self.close_connection = True  # request body may be unread
                raise self._unauthorized()
            routes = {
                "/v1/run": None,
                "/v1/warm": service.warm,
                "/v1/unload": service.unload,
                "/v1/bench": service.bench,
                "/v1/tune": service.tune,
            }
            if path not in routes:
                self.close_connection = True
                raise RequestError(404, f"Unknown endpoint {path}")
            body = self._read_json()
            if path == "/v1/run":
                fmt = _response_format(body, self.headers.get("Accept", ""))
                payload, arrays = service.run(body, response_format=fmt)
                if fmt == "npz":
                    buffer = io.BytesIO()
                    np.savez(buffer, **arrays)
                    extra = {
                        "X-AnyNPU-Provider": payload["provider"]["id"],
                        "X-AnyNPU-Tier": payload["provider"]["tier"],
                        "X-AnyNPU-Mode": payload["mode"],
                        "X-AnyNPU-Warm": "1" if payload["warm"] else "0",
                        "X-AnyNPU-Inference-Ms": f"{payload['inference_ms']:.3f}",
                    }
                    self._send(200, buffer.getvalue(), "application/x-npz", extra_headers=extra)
                else:
                    self._send_json(200, payload)
                return
            result = routes[path](body)
            self._send_json(200, result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self._handle_error(exc)


class NPUServer(ThreadingHTTPServer):
    """Threading HTTP server carrying an :class:`NPUService`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], service: NPUService) -> None:
        self.service = service
        super().__init__(server_address, _Handler)


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    models: Mapping[str, str] | Sequence[str] = (),
    *,
    service: Optional[NPUService] = None,
    **service_kwargs: Any,
) -> NPUServer:
    """Build a ready-to-serve ``NPUServer`` bound to ``host:port``.

    Pass ``port=0`` to let the OS pick a free port; read the chosen port from
    ``server.server_address[1]``. ``service_kwargs`` are forwarded to
    :class:`NPUService` (driver, cache_dir, token, max_sessions, ...).
    """
    svc = service if service is not None else NPUService(models, **service_kwargs)
    return NPUServer((host, int(port)), svc)


# ---------------------------------------------------------------------------
# Python client
# ---------------------------------------------------------------------------


def _to_wire(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _to_wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_wire(v) for v in value]
    return value


def _compact(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: _to_wire(value) for key, value in payload.items() if value is not None}


class NPUClient:
    """Small synchronous client for an AnyNPU server."""

    def __init__(
        self,
        base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        token: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        url = base_url.rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        self.base_url = url
        self.token = token if token is not None else (os.environ.get("ANYNPU_SERVER_TOKEN") or None)
        self.timeout = float(timeout)

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Mapping[str, Any]] = None,
        *,
        accept: str = "application/json",
    ) -> Tuple[int, bytes, Dict[str, str]]:
        data: Optional[bytes] = None
        headers: Dict[str, str] = {"Accept": accept}
        if payload is not None:
            data = json.dumps(_compact(payload), ensure_ascii=False, allow_nan=True).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urlrequest.Request(
            self.base_url + path, data=data, headers=headers, method=method.upper()
        )
        try:
            with urlrequest.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                response_headers = {key.lower(): value for key, value in response.headers.items()}
                return int(response.status), body, response_headers
        except urlerror.HTTPError as exc:
            raw = exc.read()
            message = raw.decode("utf-8", errors="replace")[:300]
            parsed: Any = None
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict) and parsed.get("error"):
                    message = str(parsed["error"])
            except Exception:
                pass
            raise NPUClientError(
                f"AnyNPU server returned HTTP {exc.code}: {message}", status=exc.code, payload=parsed
            ) from exc
        except urlerror.URLError as exc:
            raise NPUClientError(
                f"Could not reach AnyNPU server at {self.base_url}: {exc.reason}"
            ) from exc
        except (TimeoutError, OSError) as exc:
            raise NPUClientError(f"Request to {self.base_url} failed: {exc}") from exc

    def _json(self, method: str, path: str, payload: Optional[Mapping[str, Any]] = None) -> Any:
        _, body, _ = self._request(method, path, payload)
        return json.loads(body.decode("utf-8"))

    def health(self) -> Dict[str, Any]:
        return self._json("GET", "/health")

    def status(self) -> Dict[str, Any]:
        return self._json("GET", "/v1/status")

    def models(self) -> Dict[str, Any]:
        return self._json("GET", "/v1/models")

    def _run_payload(
        self,
        model: Optional[str],
        inputs: Optional[Mapping[str, Any]],
        provider: Optional[str],
        mode: Optional[str],
        strict_npu: Optional[bool],
        allow_fallback: Optional[bool],
        provider_options: Optional[Mapping[str, Any]],
        seed: Optional[int],
        batch_size: Optional[int],
        response_format: Optional[str],
    ) -> Dict[str, Any]:
        return _compact(
            {
                "model": model,
                "inputs": _to_wire(inputs) if inputs is not None else None,
                "provider": provider,
                "mode": mode,
                "strict_npu": strict_npu,
                "allow_fallback": allow_fallback,
                "provider_options": _to_wire(provider_options) if provider_options is not None else None,
                "seed": seed,
                "batch_size": batch_size,
                "response_format": response_format,
            }
        )

    def run(
        self,
        model: Optional[str] = None,
        inputs: Optional[Mapping[str, Any]] = None,
        *,
        provider: Optional[str] = None,
        mode: Optional[str] = None,
        strict_npu: Optional[bool] = None,
        allow_fallback: Optional[bool] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run inference and return the JSON response (outputs as nested lists)."""
        payload = self._run_payload(
            model, inputs, provider, mode, strict_npu, allow_fallback, provider_options, seed,
            batch_size, "json",
        )
        return self._json("POST", "/v1/run", payload)

    def run_npz(
        self,
        model: Optional[str] = None,
        inputs: Optional[Mapping[str, Any]] = None,
        *,
        provider: Optional[str] = None,
        mode: Optional[str] = None,
        strict_npu: Optional[bool] = None,
        allow_fallback: Optional[bool] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
        """Run inference and return ``(arrays, metadata_headers)`` from an NPZ response."""
        payload = self._run_payload(
            model, inputs, provider, mode, strict_npu, allow_fallback, provider_options, seed,
            batch_size, "npz",
        )
        _, body, headers = self._request("POST", "/v1/run", payload, accept="application/x-npz")
        arrays: Dict[str, np.ndarray] = {}
        with np.load(io.BytesIO(body), allow_pickle=False) as data:
            for name in data.files:
                arrays[name] = np.array(data[name])
        return arrays, headers

    def warm(
        self,
        model: Optional[str] = None,
        *,
        provider: Optional[str] = None,
        mode: Optional[str] = None,
        strict_npu: Optional[bool] = None,
        allow_fallback: Optional[bool] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = _compact(
            {
                "model": model,
                "provider": provider,
                "mode": mode,
                "strict_npu": strict_npu,
                "allow_fallback": allow_fallback,
                "provider_options": _to_wire(provider_options) if provider_options is not None else None,
            }
        )
        return self._json("POST", "/v1/warm", payload)

    def unload(self, model: Optional[str] = None) -> Dict[str, Any]:
        return self._json("POST", "/v1/unload", _compact({"model": model}))

    def bench(
        self,
        model: Optional[str] = None,
        *,
        provider: Optional[str] = None,
        mode: Optional[str] = None,
        strict_npu: Optional[bool] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
        runs: Optional[int] = None,
        warmup: Optional[int] = None,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload = _compact(
            {
                "model": model,
                "provider": provider,
                "mode": mode,
                "strict_npu": strict_npu,
                "provider_options": _to_wire(provider_options) if provider_options is not None else None,
                "runs": runs,
                "warmup": warmup,
                "atol": atol,
                "rtol": rtol,
                "seed": seed,
                "batch_size": batch_size,
            }
        )
        return self._json("POST", "/v1/bench", payload)

    def tune(
        self,
        model: Optional[str] = None,
        *,
        provider: Optional[str] = None,
        mode: Optional[str] = None,
        strict_npu: Optional[bool] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
        runs: Optional[int] = None,
        warmup: Optional[int] = None,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
        write_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        payload = _compact(
            {
                "model": model,
                "provider": provider,
                "mode": mode,
                "strict_npu": strict_npu,
                "provider_options": _to_wire(provider_options) if provider_options is not None else None,
                "runs": runs,
                "warmup": warmup,
                "atol": atol,
                "rtol": rtol,
                "seed": seed,
                "batch_size": batch_size,
                "write_cache": write_cache,
            }
        )
        return self._json("POST", "/v1/tune", payload)
