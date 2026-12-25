"""ctypes bridge to the Rust core (`anynpu-python` cdylib).

The Python package remains fully usable without the Rust library; native
features report availability through :func:`native_status`. The FFI boundary is
kept small on purpose: every exported function returns JSON strings or numeric
ids and supports panic isolation on the Rust side.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .errors import NativeRuntimeError

_LOCK = threading.RLock()
_INSTANCE: Optional["NativeBridge"] = None
_TRIED = False

_LIB_NAMES = {
    "darwin": ("libanynpu_python.dylib",),
    "linux": ("libanynpu_python.so",),
    "win32": ("anynpu_python.dll",),
}

_ABI_VERSION = 1


def _candidate_paths() -> List[Path]:
    paths: List[Path] = []
    override = os.environ.get("ANYNPU_RUST_LIB")
    if override:
        paths.append(Path(override).expanduser())
    package_dir = Path(__file__).resolve().parent
    for name in _LIB_NAMES.get(sys.platform, ()):  # type: ignore[arg-type]
        paths.append(package_dir / name)
    project_root = package_dir.parents[1]
    names = _LIB_NAMES.get(sys.platform, ("libanynpu_python.so",))
    for profile in ("release", "debug"):
        for name in names:
            paths.append(project_root / "rust" / "target" / profile / name)
    return paths


class NativeBridge:
    """Loaded ctypes functions for the Rust core."""

    def __init__(self, path: Path) -> None:
        try:
            self.lib = ctypes.CDLL(str(path))
        except OSError as exc:
            raise NativeRuntimeError(f"Could not load Rust library {path}: {exc}") from exc
        self.path = str(path)
        c_char_p = ctypes.c_char_p
        c_void_p = ctypes.c_void_p
        c_size_t = ctypes.c_size_t
        c_u64 = ctypes.c_uint64
        c_int = ctypes.c_int
        c_int64 = ctypes.c_int64
        c_double = ctypes.c_double
        c_uint32 = ctypes.c_uint32

        self.lib.anynpu_rust_abi_version.argtypes = []
        self.lib.anynpu_rust_abi_version.restype = c_uint32
        self.lib.anynpu_rust_string_free.argtypes = [ctypes.POINTER(ctypes.c_char)]
        self.lib.anynpu_rust_string_free.restype = None
        self.lib.anynpu_rust_info_json.argtypes = []
        self.lib.anynpu_rust_info_json.restype = c_void_p
        self.lib.anynpu_rust_capabilities_json.argtypes = []
        self.lib.anynpu_rust_capabilities_json.restype = c_void_p
        self.lib.anynpu_rust_memory_selftest_json.argtypes = []
        self.lib.anynpu_rust_memory_selftest_json.restype = c_void_p
        self.lib.anynpu_rust_last_error_json.argtypes = []
        self.lib.anynpu_rust_last_error_json.restype = c_void_p
        self.lib.anynpu_rust_llm_info_json.argtypes = []
        self.lib.anynpu_rust_llm_info_json.restype = c_void_p
        self.lib.anynpu_rust_bench_compare_json.argtypes = [
            ctypes.POINTER(c_double),
            c_size_t,
            ctypes.POINTER(c_double),
            c_size_t,
            c_double,
            c_size_t,
            c_u64,
        ]
        self.lib.anynpu_rust_bench_compare_json.restype = c_void_p

        self.lib.anynpu_rust_memory_create.argtypes = [c_u64]
        self.lib.anynpu_rust_memory_create.restype = c_void_p
        self.lib.anynpu_rust_memory_alloc.argtypes = [c_void_p, c_u64]
        self.lib.anynpu_rust_memory_alloc.restype = c_int64
        self.lib.anynpu_rust_memory_free.argtypes = [c_void_p, c_u64]
        self.lib.anynpu_rust_memory_free.restype = c_int
        self.lib.anynpu_rust_memory_record_transfer.argtypes = [c_void_p, c_int, c_u64]
        self.lib.anynpu_rust_memory_record_transfer.restype = c_int
        self.lib.anynpu_rust_memory_synchronize.argtypes = [c_void_p]
        self.lib.anynpu_rust_memory_synchronize.restype = c_int64
        self.lib.anynpu_rust_memory_stats_json.argtypes = [c_void_p]
        self.lib.anynpu_rust_memory_stats_json.restype = c_void_p
        self.lib.anynpu_rust_memory_destroy.argtypes = [c_void_p]
        self.lib.anynpu_rust_memory_destroy.restype = None

        self.lib.anynpu_rust_llm_create.argtypes = [
            c_char_p,
            c_int,
            c_size_t,
            c_size_t,
            c_size_t,
            c_size_t,
            c_size_t,
        ]
        self.lib.anynpu_rust_llm_create.restype = c_void_p
        self.has_llm_create_options = hasattr(
            self.lib, "anynpu_rust_llm_create_with_options"
        )
        if self.has_llm_create_options:
            self.lib.anynpu_rust_llm_create_with_options.argtypes = [
                c_char_p,
                c_int,
                c_uint32,
                ctypes.c_float,
                c_size_t,
                c_size_t,
                c_size_t,
                c_size_t,
                c_size_t,
            ]
            self.lib.anynpu_rust_llm_create_with_options.restype = c_void_p
        self.lib.anynpu_rust_llm_stats_json.argtypes = [c_void_p]
        self.lib.anynpu_rust_llm_stats_json.restype = c_void_p
        self.lib.anynpu_rust_llm_generate_tokens_json.argtypes = [
            c_void_p,
            ctypes.POINTER(c_uint32),
            c_size_t,
            c_size_t,
            c_double,
            c_int,
            c_double,
            c_u64,
        ]
        self.lib.anynpu_rust_llm_generate_tokens_json.restype = c_void_p
        self.has_llm_streaming = hasattr(
            self.lib, "anynpu_rust_llm_generate_tokens_streaming_json"
        )
        if self.has_llm_streaming:
            self.lib.anynpu_rust_llm_generate_tokens_streaming_json.argtypes = [
                c_void_p,
                ctypes.POINTER(c_uint32),
                c_size_t,
                c_size_t,
                c_double,
                c_int,
                c_double,
                c_u64,
                c_void_p,
                c_void_p,
                c_void_p,
            ]
            self.lib.anynpu_rust_llm_generate_tokens_streaming_json.restype = c_void_p
        self.lib.anynpu_rust_llm_generate_text_json.argtypes = [
            c_void_p,
            c_char_p,
            c_size_t,
            c_double,
            c_int,
            c_double,
            c_u64,
        ]
        self.lib.anynpu_rust_llm_generate_text_json.restype = c_void_p
        self.lib.anynpu_rust_llm_destroy.argtypes = [c_void_p]
        self.lib.anynpu_rust_llm_destroy.restype = None

        self.abi_version = int(self.lib.anynpu_rust_abi_version())
        if self.abi_version != _ABI_VERSION:
            raise NativeRuntimeError(
                f"Rust library ABI version {self.abi_version} does not match expected {_ABI_VERSION}"
            )

    def _take(self, pointer: int) -> Dict[str, Any]:
        if not pointer:
            return {"ok": False, "error": "native function returned a null pointer"}
        try:
            raw = ctypes.string_at(pointer).decode("utf-8", errors="replace")
        finally:
            self.lib.anynpu_rust_string_free(ctypes.cast(pointer, ctypes.POINTER(ctypes.c_char)))
        try:
            data = json.loads(raw)
        except ValueError:
            return {"ok": False, "error": f"native library returned invalid JSON: {raw[:200]}"}
        return data if isinstance(data, dict) else {"ok": True, "value": data}

    def _last_error(self) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_last_error_json()))

    def info(self) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_info_json()))

    def capabilities(self) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_capabilities_json()))

    def memory_selftest(self) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_memory_selftest_json()))

    def llm_info(self) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_llm_info_json()))

    def bench_compare(
        self,
        baseline: Sequence[float],
        candidate: Sequence[float],
        min_improvement: float = 0.05,
        resamples: int = 2000,
        seed: int = 1,
    ) -> Dict[str, Any]:
        base_len = len(baseline)
        cand_len = len(candidate)
        if base_len == 0 or cand_len == 0:
            raise NativeRuntimeError("benchmark sample lists must not be empty")
        base_array = (ctypes.c_double * base_len)(*[float(v) for v in baseline])
        cand_array = (ctypes.c_double * cand_len)(*[float(v) for v in candidate])
        pointer = self.lib.anynpu_rust_bench_compare_json(
            base_array,
            base_len,
            cand_array,
            cand_len,
            float(min_improvement),
            int(resamples),
            int(seed),
        )
        return self._take(int(pointer))

    # -- native memory handle ------------------------------------------------
    def memory_create(self, total_bytes: int) -> int:
        pointer = self.lib.anynpu_rust_memory_create(int(total_bytes))
        if not pointer:
            raise NativeRuntimeError("anynpu_rust_memory_create returned null")
        return int(pointer)

    def memory_alloc(self, handle: int, size: int) -> int:
        allocation = int(self.lib.anynpu_rust_memory_alloc(handle, int(size)))
        if allocation <= 0:
            error = self._last_error()
            raise NativeRuntimeError(str(error.get("error") or "native allocation failed"))
        return allocation

    def memory_free(self, handle: int, allocation_id: int) -> None:
        if int(self.lib.anynpu_rust_memory_free(handle, int(allocation_id))) != 0:
            error = self._last_error()
            raise NativeRuntimeError(str(error.get("error") or "native free failed"))

    def memory_record_transfer(self, handle: int, direction: int, bytes_count: int) -> None:
        if int(self.lib.anynpu_rust_memory_record_transfer(handle, int(direction), int(bytes_count))) != 0:
            error = self._last_error()
            raise NativeRuntimeError(str(error.get("error") or "native transfer record failed"))

    def memory_synchronize(self, handle: int) -> int:
        pending = int(self.lib.anynpu_rust_memory_synchronize(handle))
        if pending < 0:
            error = self._last_error()
            raise NativeRuntimeError(str(error.get("error") or "native synchronize failed"))
        return pending

    def memory_stats(self, handle: int) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_memory_stats_json(handle)))

    def memory_destroy(self, handle: int) -> None:
        self.lib.anynpu_rust_memory_destroy(handle)

    # -- native LLM engine handle -------------------------------------------
    def llm_create(
        self,
        model_dir: str,
        *,
        quantize_q8: bool = False,
        quantize_q4: bool = False,
        threads: int = 0,
        repeat_penalty: float = 1.0,
        kv_blocks: int = 256,
        kv_block_size: int = 16,
        chunked_prefill_tokens: int = 128,
        max_batch_tokens: int = 256,
        max_num_seqs: int = 8,
    ) -> int:
        if quantize_q8 and quantize_q4:
            raise ValueError("enable either quantize_q8 or quantize_q4, not both")
        if int(threads) < 0:
            raise ValueError("threads must be >= 0")
        if self.has_llm_create_options:
            mode = 2 if quantize_q4 else (1 if quantize_q8 else 0)
            handle = self.lib.anynpu_rust_llm_create_with_options(
                str(model_dir).encode("utf-8"),
                mode,
                int(threads),
                float(repeat_penalty),
                int(kv_blocks),
                int(kv_block_size),
                int(chunked_prefill_tokens),
                int(max_batch_tokens),
                int(max_num_seqs),
            )
        else:
            if quantize_q4 or int(threads) > 0:
                raise NativeRuntimeError(
                    "native library predates quantize_q4/threads options; rebuild with "
                    "`cd rust && cargo build --release --workspace`"
                )
            handle = self.lib.anynpu_rust_llm_create(
                str(model_dir).encode("utf-8"),
                1 if quantize_q8 else 0,
                int(kv_blocks),
                int(kv_block_size),
                int(chunked_prefill_tokens),
                int(max_batch_tokens),
                int(max_num_seqs),
            )
        if not handle:
            error = self._last_error()
            raise NativeRuntimeError(str(error.get("error") or "native LLM engine creation failed"))
        return int(handle)

    def llm_stats(self, handle: int) -> Dict[str, Any]:
        return self._take(int(self.lib.anynpu_rust_llm_stats_json(handle)))

    def llm_generate_tokens(
        self,
        handle: int,
        tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
    ) -> Dict[str, Any]:
        count = len(tokens)
        if count == 0:
            raise NativeRuntimeError("prompt token list must not be empty")
        array = (ctypes.c_uint32 * count)(*[int(t) for t in tokens])
        pointer = self.lib.anynpu_rust_llm_generate_tokens_json(
            handle,
            array,
            count,
            int(max_new_tokens),
            float(temperature),
            int(top_k or 0),
            float(top_p) if top_p is not None else 0.0,
            int(seed),
        )
        result = self._take(int(pointer))
        if result.get("ok") is False and "error" in result and "tokens" not in result:
            # Error payloads use {"ok": false, "error": ...}; outputs never set "ok".
            raise NativeRuntimeError(str(result.get("error")))
        return result

    def llm_generate_text(
        self,
        handle: int,
        prompt: str,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
    ) -> Dict[str, Any]:
        pointer = self.lib.anynpu_rust_llm_generate_text_json(
            handle,
            prompt.encode("utf-8"),
            int(max_new_tokens),
            float(temperature),
            int(top_k or 0),
            float(top_p) if top_p is not None else 0.0,
            int(seed),
        )
        result = self._take(int(pointer))
        if result.get("ok") is False and "error" in result and "tokens" not in result:
            raise NativeRuntimeError(str(result.get("error")))
        return result

    def llm_generate_tokens_streaming(
        self,
        handle: int,
        tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        on_token: Optional[Any] = None,
        cancel_event: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if not self.has_llm_streaming:
            raise NativeRuntimeError("native library does not expose streaming LLM generation")
        count = len(tokens)
        if count == 0:
            raise NativeRuntimeError("prompt token list must not be empty")
        array = (ctypes.c_uint32 * count)(*[int(t) for t in tokens])
        callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)
        callback_arg: Any = None
        if on_token is not None:
            def _callback(_userdata: Any, token: int) -> None:
                on_token(int(token))

            callback_arg = callback_type(_callback)
        cancel_flag = ctypes.c_uint8(0)
        cancel_pointer: Any = None
        watcher_stop = None
        watcher_thread = None
        if cancel_event is not None:
            if cancel_event.is_set():
                cancel_flag.value = 1
            import threading as _threading
            import time as _time

            watcher_stop = _threading.Event()

            def _watch() -> None:
                while not watcher_stop.is_set():
                    if cancel_event.is_set():
                        cancel_flag.value = 1
                        return
                    _time.sleep(0.001)

            watcher_thread = _threading.Thread(target=_watch, daemon=True)
            watcher_thread.start()
            cancel_pointer = ctypes.addressof(cancel_flag)
        try:
            pointer = self.lib.anynpu_rust_llm_generate_tokens_streaming_json(
                handle,
                array,
                count,
                int(max_new_tokens),
                float(temperature),
                int(top_k or 0),
                float(top_p) if top_p is not None else 0.0,
                int(seed),
                cancel_pointer,
                ctypes.cast(callback_arg, ctypes.c_void_p) if callback_arg is not None else None,
                None,
            )
        finally:
            if watcher_stop is not None:
                watcher_stop.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=1.0)
        result = self._take(int(pointer))
        if result.get("ok") is False and "error" in result and "tokens" not in result:
            raise NativeRuntimeError(str(result.get("error")))
        return result

    def llm_destroy(self, handle: int) -> None:
        self.lib.anynpu_rust_llm_destroy(handle)


def load_native() -> Optional[NativeBridge]:
    """Load (once) the Rust bridge, returning None when the library is absent."""
    global _INSTANCE, _TRIED
    with _LOCK:
        if _INSTANCE is not None:
            return _INSTANCE
        if _TRIED:
            return None
        _TRIED = True
        override = os.environ.get("ANYNPU_RUST_LIB")
        paths = _candidate_paths()
        if override:
            # Explicit override failures should be reported, not silently ignored.
            explicit = Path(override).expanduser()
            if not explicit.is_file():
                raise NativeRuntimeError(
                    f"ANYNPU_RUST_LIB points to a missing file: {explicit}"
                )
            try:
                _INSTANCE = NativeBridge(explicit)
            except NativeRuntimeError:
                raise
            return _INSTANCE
        for path in paths:
            if path.is_file():
                try:
                    _INSTANCE = NativeBridge(path)
                    return _INSTANCE
                except NativeRuntimeError:
                    continue
        return None


def native_status() -> Dict[str, Any]:
    """Return availability and metadata for the Rust native core."""
    try:
        bridge = load_native()
    except NativeRuntimeError as exc:
        return {"available": False, "error": str(exc), "abi_version": None, "path": None}
    if bridge is None:
        return {
            "available": False,
            "error": "Rust core library not built (run `cargo build --release --workspace` in rust/)",
            "abi_version": None,
            "path": None,
        }
    return {
        "available": True,
        "path": bridge.path,
        "abi_version": bridge.abi_version,
    }


def native_info() -> Dict[str, Any]:
    bridge = load_native()
    if bridge is None:
        return {"available": False}
    info = bridge.info()
    info["available"] = True
    info["path"] = bridge.path
    return info


def native_memory_selftest() -> Optional[Dict[str, Any]]:
    bridge = load_native()
    return bridge.memory_selftest() if bridge is not None else None
