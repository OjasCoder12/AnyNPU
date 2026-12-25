"""Python interface to the Rust `anynpu-llm` inference engine.

The dedicated LLM runtime lives in the Rust workspace (`rust/crates/anynpu-llm`)
and is reached through the small ctypes C ABI. It implements:

* Llama/Mistral/Qwen2/SmolLM-style transformer detection and execution
  (RMSNorm, RoPE, grouped-query attention, SwiGLU),
* paged KV cache with reference-counted prefix sharing and admission control,
* continuous batching scheduler with chunked prefill,
* greedy/temperature/top-k/top-p sampling,
* token-level streaming and cancellation (via the native streaming callback),
* optional Q8 quantized weights.

Build the native library with::

    cd rust && cargo build --release --workspace

Hugging Face BPE tokenizers are loaded in Python through `transformers` and
token ids are passed to the Rust engine; when no tokenizer is available the
Rust engine's byte tokenizer is used.
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from ._native import NativeBridge, load_native, native_status
from .errors import LLMError, NativeRuntimeError


def _require_bridge() -> NativeBridge:
    try:
        bridge = load_native()
    except NativeRuntimeError as exc:
        raise NativeRuntimeError(str(exc)) from exc
    if bridge is None:
        raise NativeRuntimeError(
            "Rust LLM engine is unavailable. Build it with: "
            "`cd rust && cargo build --release --workspace` in the project root, "
            "or set ANYNPU_RUST_LIB to libanynpu_python.{dylib,so,dll}."
        )
    return bridge


def llm_info() -> Dict[str, Any]:
    """Capability/feature summary of the Rust LLM subsystem (honest statuses)."""
    try:
        bridge = load_native()
    except NativeRuntimeError as exc:
        return {"available": False, "error": str(exc)}
    if bridge is None:
        return {
            "available": False,
            "error": "Rust LLM engine library not built",
            "build": "cd rust && cargo build --release --workspace",
        }
    info = dict(bridge.llm_info())
    info["available"] = True
    info["native_library"] = bridge.path
    info["abi_version"] = bridge.abi_version
    return info


def load_hf_tokenizer(model_dir: Any) -> Optional[Any]:
    """Load a local Hugging Face tokenizer with transformers when available."""
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    except Exception:
        try:
            return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)
        except Exception:
            return None


def _encode_with_tokenizer(tokenizer: Any, text: str) -> List[int]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(token) for token in encoded]


def _decode_with_tokenizer(tokenizer: Any, tokens: Sequence[int]) -> str:
    decoded = tokenizer.decode(list(tokens), skip_special_tokens=False)
    return str(decoded)


class RustLlmEngine:
    """Persistent handle to the Rust LLM engine with paged KV cache."""

    def __init__(
        self,
        model_dir: Any,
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
        bridge: Optional[NativeBridge] = None,
    ) -> None:
        if quantize_q8 and quantize_q4:
            raise LLMError("enable either quantize_q8 or quantize_q4, not both")
        self.bridge = bridge if bridge is not None else _require_bridge()
        self.model_dir = str(model_dir)
        self._handle: Optional[int] = self.bridge.llm_create(
            self.model_dir,
            quantize_q8=quantize_q8,
            quantize_q4=quantize_q4,
            threads=threads,
            repeat_penalty=repeat_penalty,
            kv_blocks=kv_blocks,
            kv_block_size=kv_block_size,
            chunked_prefill_tokens=chunked_prefill_tokens,
            max_batch_tokens=max_batch_tokens,
            max_num_seqs=max_num_seqs,
        )

    def _require_handle(self) -> int:
        if self._handle is None:
            raise LLMError("LLM engine handle is closed")
        return self._handle

    def stats(self) -> Dict[str, Any]:
        return self.bridge.llm_stats(self._require_handle())

    def close(self) -> None:
        if self._handle is not None:
            self.bridge.llm_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "RustLlmEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def generate_tokens(
        self,
        tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        handle = self._require_handle()
        token_list = [int(t) for t in tokens]
        if not token_list:
            raise LLMError("prompt token list must not be empty")
        if on_token is not None or cancel_event is not None:
            return self.bridge.llm_generate_tokens_streaming(
                handle,
                token_list,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        return self.bridge.llm_generate_tokens(
            handle,
            token_list,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )

    def generate(
        self,
        prompt: Any,
        max_new_tokens: int,
        *,
        tokenizer: Optional[Any] = None,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        on_token: Optional[Callable[[int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        decode: bool = True,
        use_hf_tokenizer: bool = True,
    ) -> Dict[str, Any]:
        """Generate from text or token ids.

        Text prompts use an explicit ``tokenizer`` if given, otherwise a local
        Hugging Face tokenizer from the model directory when ``transformers``
        can load it, otherwise the engine's native tokenizer (byte tokenizer
        when no JSON byte/word tokenizer is present).
        """
        handle = self._require_handle()
        streaming = on_token is not None or cancel_event is not None
        if not isinstance(prompt, str):
            token_ids = [int(token) for token in prompt]
            output = self.generate_tokens(
                token_ids,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                on_token=on_token,
                cancel_event=cancel_event,
            )
            if tokenizer is not None and decode:
                output = dict(output)
                output["text"] = _decode_with_tokenizer(tokenizer, output.get("tokens", []))
                output["tokenizer"] = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
            return output

        active_tokenizer = tokenizer
        if active_tokenizer is None and use_hf_tokenizer:
            active_tokenizer = load_hf_tokenizer(self.model_dir)
        if active_tokenizer is not None:
            token_ids = _encode_with_tokenizer(active_tokenizer, prompt)
            if not token_ids:
                raise LLMError("tokenizer produced no tokens for the prompt")
            output = self.generate_tokens(
                token_ids,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                on_token=on_token,
                cancel_event=cancel_event,
            )
            result = dict(output)
            if decode:
                result["text"] = _decode_with_tokenizer(
                    active_tokenizer, result.get("tokens", [])
                )
            result["tokenizer"] = getattr(
                active_tokenizer, "name_or_path", type(active_tokenizer).__name__
            )
            return result

        # No Python tokenizer: use the engine's native tokenizer. For streaming
        # with the byte tokenizer, pass UTF-8 byte ids through the streaming C ABI.
        stats = self.stats()
        native_tokenizer = str(stats.get("tokenizer", "byte"))
        if streaming and native_tokenizer == "byte":
            token_ids = list(prompt.encode("utf-8"))
            output = self.generate_tokens(
                token_ids,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                on_token=on_token,
                cancel_event=cancel_event,
            )
            result = dict(output)
            if decode:
                result["text"] = bytes(int(tok) & 0xFF for tok in result.get("tokens", [])).decode(
                    "utf-8", errors="replace"
                )
            result["tokenizer"] = "byte"
            return result
        if streaming and cancel_event is not None and not cancel_event.is_set():
            # Streaming callback with a non-byte native tokenizer is not
            # exposed through the text FFI; fall back to blocking generation.
            pass
        output = self.bridge.llm_generate_text(
            handle,
            prompt,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        result = dict(output)
        result["tokenizer"] = native_tokenizer
        return result


def benchmark_generation(
    engine: RustLlmEngine,
    prompt_tokens: Sequence[int],
    max_new_tokens: int,
    *,
    runs: int = 3,
    warmup: int = 1,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Repeatedly generate tokenized prompts and return honest latency stats."""
    if int(runs) < 1:
        raise ValueError("runs must be at least 1")
    tokens = [int(t) for t in prompt_tokens]
    for _ in range(max(0, int(warmup))):
        engine.generate_tokens(
            tokens,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
    rows: List[Dict[str, Any]] = []
    decode_samples: List[float] = []
    total_samples: List[float] = []
    tokens_per_s_samples: List[float] = []
    last_output: Dict[str, Any] = {}
    for _ in range(int(runs)):
        started = time.perf_counter()
        output = engine.generate_tokens(
            tokens,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        wall_ms = (time.perf_counter() - started) * 1000.0
        last_output = dict(output)
        decode_ms = float(output.get("decode_ms") or 0.0)
        generated = int(output.get("generated_tokens") or len(output.get("tokens", [])))
        tokens_s = (
            (generated / (decode_ms / 1000.0))
            if decode_ms > 0.0 and generated > 0
            else (generated / (wall_ms / 1000.0) if wall_ms > 0 else 0.0)
        )
        decode_samples.append(decode_ms)
        total_samples.append(wall_ms)
        tokens_per_s_samples.append(tokens_s)
        rows.append(
            {
                "wall_ms": round(wall_ms, 4),
                "prefill_ms": round(float(output.get("prefill_ms") or 0.0), 4),
                "decode_ms": round(decode_ms, 4),
                "generated_tokens": generated,
                "tokens_per_s": round(tokens_s, 3),
                "finish_reason": output.get("finish_reason"),
            }
        )

    def _median(values: List[float]) -> float:
        return float(statistics.median(values)) if values else 0.0

    def _p95(values: List[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return float(ordered[min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)])

    return {
        "runs": int(runs),
        "warmup": int(warmup),
        "prompt_tokens": len(tokens),
        "max_new_tokens": int(max_new_tokens),
        "median_decode_ms": _median(decode_samples),
        "p95_decode_ms": _p95(decode_samples),
        "median_total_ms": _median(total_samples),
        "p95_total_ms": _p95(total_samples),
        "median_tokens_per_s": _median(tokens_per_s_samples),
        "results": rows,
        "last_output": last_output,
        "engine": engine.stats(),
    }


__all__ = [
    "RustLlmEngine",
    "benchmark_generation",
    "llm_info",
    "load_hf_tokenizer",
    "native_status",
]
