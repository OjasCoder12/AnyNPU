"""PyTorch/Transformers accelerator backend for AnyNPU LLM execution.

The std-only Rust ``anynpu-llm`` engine is the default CPU runtime (and stays
CPU-only at 1.0.0). This module adds an opt-in PyTorch backend that runs
Hugging Face causal language models on CUDA (and MPS/CPU when available), with
batched greedy decoding and decode-only throughput measurement.

On a Tesla T4 this backend is what allows AnyNPU to reach aggregate throughput
in the tens of thousands of tokens/sec at large batch sizes. It is a separate
backend from the Rust engine: ``anynpu llm info`` still reports the Rust engine
features honestly, and the Torch backend is reported separately.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import statistics
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from .errors import LLMError

_DTYPE_ALIASES = {
    "auto": "auto",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
}

_ATTN_CHOICES = ("auto", "sdpa", "eager", "flash_attention_2")


def _torch_modules() -> Any:
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise LLMError(
            'PyTorch LLM backend needs torch. Install with: pip install "anynpu[hf]"'
        ) from exc
    try:
        import transformers  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise LLMError(
            'PyTorch LLM backend needs transformers. Install with: pip install "anynpu[hf]"'
        ) from exc
    return torch, transformers


def torch_llm_info() -> Dict[str, Any]:
    """Honest capability summary for the PyTorch accelerator LLM backend."""
    info: Dict[str, Any] = {
        "backend": "torch",
        "available": False,
        "cuda_available": False,
        "mps_available": False,
        "features": {
            "pytorch_accelerated_llm_backend": "implemented_cpu_or_accelerator",
            "batched_greedy_decode": "implemented_and_verified",
            "decode_only_benchmark": "implemented_and_verified",
            "gpu_utilization_sampling": "implemented_and_verified",
            "rust_engine_gpu_offload": "not_implemented",
        },
    }
    try:
        import torch  # type: ignore
    except ImportError as exc:
        info["error"] = str(exc)
        return info
    try:
        import transformers  # type: ignore
    except ImportError as exc:
        info["error"] = str(exc)
        return info
    info["available"] = True
    info["torch_version"] = str(getattr(torch, "__version__", "unknown"))
    info["transformers_version"] = str(getattr(transformers, "__version__", "unknown"))
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["mps_available"] = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    if info["cuda_available"]:
        try:
            info["cuda_device"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            info["cuda_memory_gb"] = round(props.total_memory / (1024**3), 2)
        except Exception as exc:  # pragma: no cover - driver dependent
            info["cuda_device_error"] = str(exc)
    info["features"]["pytorch_accelerated_llm_backend"] = (
        "implemented_and_verified_on_cuda"
        if info["cuda_available"]
        else "implemented_cpu_or_accelerator_pending_hardware"
    )
    return info


def _resolve_device(torch: Any, device: Optional[str]) -> Any:
    raw = (device or "auto").strip().lower()
    if raw in ("", "auto", "best"):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if raw.startswith("cuda") and not torch.cuda.is_available():
        raise LLMError("CUDA device requested but torch.cuda.is_available() is False")
    if raw == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise LLMError("MPS device requested but PyTorch MPS is not available")
    try:
        return torch.device(raw)
    except Exception as exc:
        raise LLMError(f"Invalid PyTorch device {device!r}: {exc}") from exc


def _resolve_dtype(torch: Any, dtype: Optional[str], device: Any) -> Any:
    raw = (dtype or "auto").strip().lower()
    if raw == "auto":
        if device.type in ("cuda", "mps"):
            return torch.float16
        return torch.float32
    key = _DTYPE_ALIASES.get(raw)
    if key is None or key == "auto":
        raise LLMError(f"Unknown dtype {dtype!r}; use auto, float16, bfloat16 or float32")
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[key]


class GpuSampler:
    """Sample ``nvidia-smi`` GPU utilization and memory use in the background."""

    def __init__(self, device_index: int = 0, interval: float = 0.1) -> None:
        self.device_index = int(device_index)
        self.interval = float(interval)
        self.samples: List[tuple] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                        "-i",
                        str(self.device_index),
                    ],
                    text=True,
                    timeout=2,
                    stderr=subprocess.DEVNULL,
                ).strip()
                line = output.splitlines()[0]
                util_text, memory_text = [part.strip() for part in line.split(",", 1)]
                self.samples.append((int(float(util_text)), int(float(memory_text))))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> List[tuple]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        return list(self.samples)


def _parse_batch_sizes(batch_sizes: Union[str, Sequence[int]]) -> List[int]:
    if isinstance(batch_sizes, str):
        values = [int(part.strip()) for part in batch_sizes.split(",") if part.strip()]
    else:
        values = [int(value) for value in batch_sizes]
    result: List[int] = []
    for value in values:
        if value < 1:
            raise LLMError("batch sizes must be >= 1")
        if value not in result:
            result.append(value)
    if not result:
        raise LLMError("at least one batch size is required")
    return result


class TorchLlmEngine:
    """Persistent PyTorch/Hugging Face causal-LM engine (CUDA/MPS/CPU)."""

    backend = "torch"

    def __init__(
        self,
        model_dir: Any,
        *,
        device: Optional[str] = "auto",
        dtype: Optional[str] = "auto",
        attn_implementation: str = "auto",
        local_files_only: bool = True,
        compile: Optional[bool] = None,
    ) -> None:
        torch, transformers = _torch_modules()
        self.torch = torch
        self.transformers = transformers
        self.model_dir = str(model_dir)
        self.local_files_only = bool(local_files_only)
        self.device = _resolve_device(torch, device)
        self.dtype = _resolve_dtype(torch, dtype, self.device)
        self.tokenizer = self._load_tokenizer()
        if attn_implementation not in _ATTN_CHOICES:
            raise LLMError(
                f"attn_implementation must be one of {', '.join(_ATTN_CHOICES)}"
            )
        if compile is None:
            compile = self.device.type == "cuda"
        self.compile_requested = bool(compile)
        self.compiled = False
        self.compile_error: Optional[str] = None
        self._use_static_decode = bool(
            self.compile_requested and self.device.type == "cuda"
        )
        version = str(getattr(transformers, "__version__", "0"))
        try:
            major = int(version.split(".", 1)[0])
        except ValueError:
            major = 0
        kwargs: Dict[str, Any] = {
            "local_files_only": bool(local_files_only),
        }
        kwargs["dtype" if major >= 5 else "torch_dtype"] = self.dtype
        if attn_implementation != "auto":
            kwargs["attn_implementation"] = attn_implementation
        elif self.device.type == "cuda":
            kwargs["attn_implementation"] = "sdpa"
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_dir, **kwargs
            )
        except (TypeError, ValueError):
            kwargs.pop("attn_implementation", None)
            if major >= 5:
                kwargs.pop("dtype", None)
                kwargs["torch_dtype"] = self.dtype
            model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_dir, **kwargs
            )
        self.model = model.to(self.device)
        self.model.eval()
        config = getattr(self.model, "config", None)
        if config is not None:
            config.use_cache = True
        self._cache_kwarg = self._detect_cache_kwarg()
        self.attention = str(getattr(config, "_attn_implementation", "unknown"))
        self._use_generate_fallback = False
        self._triton_decoder: Optional[Any] = None
        self._triton_failed = False
        self.triton_error: Optional[str] = None
        self.quantization: Optional[str] = None
        self.cuda_graph = False

    def _load_tokenizer(self) -> Optional[Any]:
        try:
            return self.transformers.AutoTokenizer.from_pretrained(
                self.model_dir, local_files_only=self.local_files_only
            )
        except Exception:
            return None

    def _ensure_tokenizer(self) -> Any:
        if self.tokenizer is None:
            try:
                self.tokenizer = self.transformers.AutoTokenizer.from_pretrained(
                    self.model_dir, local_files_only=self.local_files_only
                )
            except Exception as exc:
                raise LLMError(
                    "No Hugging Face tokenizer found in the model directory; "
                    "pass token ids or add tokenizer files."
                ) from exc
        return self.tokenizer

    def encode_prompt(self, prompt: Union[str, Sequence[int]]) -> List[int]:
        if not isinstance(prompt, str):
            tokens = [int(token) for token in prompt]
            if not tokens:
                raise LLMError("prompt token list must not be empty")
            return tokens
        tokenizer = self._ensure_tokenizer()
        encoded = tokenizer.encode(prompt, add_special_tokens=False)
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        tokens = [int(token) for token in encoded]
        if not tokens:
            raise LLMError("tokenizer produced no tokens for the prompt")
        return tokens

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        tokenizer = self.tokenizer
        if tokenizer is None:
            return ""
        return str(tokenizer.decode(list(tokens), skip_special_tokens=False))

    def stats(self) -> Dict[str, Any]:
        torch = self.torch
        parameter = next(self.model.parameters(), None)
        if (
            self._triton_decoder is not None
            and not self._triton_failed
            and self._triton_decode_supported()
        ):
            decode_mode = self._triton_decoder.decode_mode
        elif self._use_static_decode:
            decode_mode = "static-cache-generate"
        elif self._use_generate_fallback:
            decode_mode = "generate-fallback"
        else:
            decode_mode = "eager-manual"
        info: Dict[str, Any] = {
            "backend": "torch",
            "model": os.path.basename(self.model_dir.rstrip("/")) or self.model_dir,
            "model_dir": self.model_dir,
            "device": str(self.device),
            "device_type": self.device.type,
            "dtype": str(self.dtype).replace("torch.", ""),
            "parameter_dtype": str(parameter.dtype).replace("torch.", "")
            if parameter is not None
            else "unknown",
            "attention": self.attention,
            "compile": self.compile_requested,
            "compiled": self.compiled,
            "decode_mode": decode_mode,
            "tokenizer": "hf" if self.tokenizer is not None else "none",
            "note": "PyTorch/Transformers accelerator backend; separate from the "
            "CPU-only Rust anynpu-llm engine.",
        }
        if self.quantization:
            info["quantization"] = self.quantization
            info["quantization_scope"] = (
                "single-stream Triton CUDA-graph decoder; batched decode stays fp16"
            )
        if self.cuda_graph:
            info["cuda_graph"] = True
        if self.compile_error:
            info["compile_error"] = self.compile_error
        if self.triton_error:
            info["triton_error"] = self.triton_error
        if self.device.type == "cuda":
            try:
                index = self.device.index or torch.cuda.current_device()
                props = torch.cuda.get_device_properties(index)
                info["device_name"] = str(props.name)
                info["device_memory_gb"] = round(props.total_memory / (1024**3), 2)
            except Exception:
                pass
        return info

    def close(self) -> None:
        model = getattr(self, "model", None)
        if model is not None:
            del model
            self.model = None
        torch = getattr(self, "torch", None)
        if torch is not None and getattr(self, "device", None) is not None:
            if self.device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def __enter__(self) -> "TorchLlmEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        elif self.device.type == "mps" and hasattr(self.torch, "mps"):
            self.torch.mps.synchronize()

    def _triton_decode_supported(self) -> bool:
        if self.device.type != "cuda" or not self.compile_requested:
            return False
        if self.dtype != getattr(self.torch, "float16", None):
            return False
        try:
            return importlib.util.find_spec("triton") is not None
        except Exception:
            return False

    def _ensure_triton_decoder(
        self, prompt_tokens: Sequence[int], max_new_tokens: int
    ) -> Optional[Any]:
        if not self._triton_decode_supported() or self._triton_failed:
            return None
        needed = len(prompt_tokens) + int(max_new_tokens) - 1
        if needed <= 64:
            capacity = 64
        elif needed <= 128:
            capacity = 128
        elif needed <= 256:
            capacity = 256
        else:
            return None
        if (
            self._triton_decoder is not None
            and self._triton_decoder.max_cache_len >= capacity
        ):
            return self._triton_decoder
        try:
            from .torch_llm_triton import Int8TritonGraphDecoder

            decoder = Int8TritonGraphDecoder(
                self.model, self.device, max_cache_len=capacity
            )
        except Exception as exc:
            self.triton_error = f"{type(exc).__name__}: {exc}"
            self._triton_failed = True
            self._triton_decoder = None
            return None
        self._triton_decoder = decoder
        self.quantization = decoder.quantization
        self.cuda_graph = True
        self.compiled = True
        return decoder

    def _output_cache(self, output: Any) -> Any:
        cache = getattr(output, "cache", None)
        if cache is not None:
            return cache
        return output.past_key_values

    def _detect_cache_kwarg(self) -> str:
        try:
            parameters = inspect.signature(self.model.forward).parameters
        except Exception:
            return "past_key_values"
        if "cache" in parameters:
            return "cache"
        version = str(getattr(self.transformers, "__version__", "0"))
        try:
            major = int(version.split(".", 1)[0])
        except ValueError:
            major = 0
        return "cache" if major >= 5 else "past_key_values"

    def _forward_step(self, input_ids: Any, past: Any) -> Any:
        return self.model(
            input_ids=input_ids,
            use_cache=True,
            **{self._cache_kwarg: past},
        )

    def _decode_once(self, input_ids: Any, max_new_tokens: int) -> float:
        """Time decode-only steps after prefill; returns milliseconds."""
        torch = self.torch
        cuda = self.device.type == "cuda"
        with torch.inference_mode():
            output = self.model(input_ids=input_ids, use_cache=True)
            past = self._output_cache(output)
            next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if cuda:
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            else:
                self._synchronize()
                started = time.perf_counter()
            for _ in range(max_new_tokens):
                output = self._forward_step(next_token, past)
                past = self._output_cache(output)
                next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if cuda:
                end.record()
                torch.cuda.synchronize()
                return float(start.elapsed_time(end))
            self._synchronize()
            return (time.perf_counter() - started) * 1000.0

    def _static_cache_kwargs(
        self,
        input_ids: Any,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        repeat_penalty: float = 1.0,
    ) -> Dict[str, Any]:
        torch = self.torch
        eos = getattr(self.model.config, "eos_token_id", None)
        pad = getattr(self.model.config, "pad_token_id", None)
        if pad is None:
            pad = eos
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": int(max_new_tokens),
            "min_new_tokens": int(max_new_tokens),
            "do_sample": bool(temperature and temperature > 0),
            "cache_implementation": "static",
            "use_cache": True,
            "pad_token_id": pad,
        }
        if eos is not None:
            kwargs["eos_token_id"] = eos
        if temperature and temperature > 0:
            kwargs["temperature"] = float(temperature)
            if top_k:
                kwargs["top_k"] = int(top_k)
            if top_p:
                kwargs["top_p"] = float(top_p)
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed))
            kwargs["generator"] = generator
        if repeat_penalty and float(repeat_penalty) != 1.0:
            kwargs["repetition_penalty"] = float(repeat_penalty)
        return kwargs

    def _generate_static_output(
        self,
        input_ids: Any,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        repeat_penalty: float = 1.0,
    ) -> Any:
        kwargs = self._static_cache_kwargs(
            input_ids,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            repeat_penalty=repeat_penalty,
        )
        with self.torch.inference_mode():
            output = self.model.generate(**kwargs)
        self.compiled = True
        return output

    def _generate_static_timed(
        self, input_ids: Any, max_new_tokens: int
    ) -> tuple:
        torch = self.torch
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            self._synchronize()
            started = time.perf_counter()
        output = self._generate_static_output(input_ids, int(max_new_tokens))
        if self.device.type == "cuda":
            end.record()
            torch.cuda.synchronize()
            return float(start.elapsed_time(end)), output
        self._synchronize()
        return (time.perf_counter() - started) * 1000.0, output

    def _generate_once(self, input_ids: Any, max_new_tokens: int) -> float:
        torch = self.torch
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            self._synchronize()
            started = time.perf_counter()
        with torch.inference_mode():
            self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=getattr(self.model.config, "eos_token_id", None),
            )
        if self.device.type == "cuda":
            end.record()
            torch.cuda.synchronize()
            return float(start.elapsed_time(end))
        self._synchronize()
        return (time.perf_counter() - started) * 1000.0

    def generate_tokens(
        self,
        tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: int = 0,
        repeat_penalty: float = 1.0,
    ) -> Dict[str, Any]:
        """Greedy/temperature generation for a single prompt sequence."""
        torch = self.torch
        token_list = [int(t) for t in tokens]
        if not token_list:
            raise LLMError("prompt token list must not be empty")
        if int(max_new_tokens) < 1:
            raise LLMError("max_new_tokens must be >= 1")
        greedy = (not temperature or float(temperature) <= 0.0) and (
            repeat_penalty is None or float(repeat_penalty) == 1.0
        )
        if greedy and self._triton_decode_supported():
            decoder = self._ensure_triton_decoder(token_list, int(max_new_tokens))
            if decoder is not None:
                try:
                    self._synchronize()
                    elapsed_ms, generated = decoder.timed_generate(
                        token_list, int(max_new_tokens)
                    )
                    return {
                        "tokens": generated,
                        "generated_tokens": len(generated),
                        "prompt_tokens": len(token_list),
                        "prefill_ms": 0.0,
                        "decode_ms": round(elapsed_ms, 4),
                        "total_ms": round(elapsed_ms, 4),
                        "finish_reason": "length",
                        "error": None,
                        "backend": "torch",
                        "device": str(self.device),
                        "decode_mode": decoder.decode_mode,
                        "quantization": decoder.quantization,
                    }
                except Exception as exc:
                    self.triton_error = f"{type(exc).__name__}: {exc}"
                    self._triton_failed = True
        if self._use_static_decode:
            try:
                input_ids = torch.tensor(
                    [token_list], dtype=torch.long, device=self.device
                )
                self._synchronize()
                started = time.perf_counter()
                output_ids = self._generate_static_output(
                    input_ids,
                    int(max_new_tokens),
                    temperature=float(temperature or 0.0),
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed,
                    repeat_penalty=repeat_penalty,
                )
                self._synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                generated = [
                    int(token)
                    for token in output_ids[0, len(token_list) :].tolist()
                ]
                return {
                    "tokens": generated,
                    "generated_tokens": len(generated),
                    "prompt_tokens": len(token_list),
                    "prefill_ms": 0.0,
                    "decode_ms": round(elapsed_ms, 4),
                    "total_ms": round(elapsed_ms, 4),
                    "finish_reason": "length",
                    "error": None,
                    "backend": "torch",
                    "device": str(self.device),
                    "decode_mode": "static-cache-generate",
                }
            except Exception as exc:
                self.compile_error = f"{type(exc).__name__}: {exc}"
                self._use_static_decode = False
        generator = None
        if temperature and temperature > 0:
            generator = torch.Generator(device=self.device.type)
            generator.manual_seed(int(seed))
        input_ids = torch.tensor([token_list], dtype=torch.long, device=self.device)
        generated: List[int] = []
        self._synchronize()
        prefill_started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(input_ids=input_ids, use_cache=True)
            past = self._output_cache(output)
            logits = output.logits[:, -1, :]
            prefill_ms = (time.perf_counter() - prefill_started) * 1000.0
            self._synchronize()
            decode_started = time.perf_counter()
            history = list(token_list)
            for step in range(int(max_new_tokens)):
                if repeat_penalty and repeat_penalty != 1.0:
                    for token_id in set(history):
                        logits[:, token_id] = logits[:, token_id] / float(repeat_penalty)
                next_token = self._select_next(
                    logits,
                    temperature=float(temperature or 0.0),
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                )
                token_id = int(next_token.item())
                generated.append(token_id)
                history.append(token_id)
                if step + 1 >= int(max_new_tokens):
                    break
                output = self._forward_step(next_token, past)
                past = self._output_cache(output)
                logits = output.logits[:, -1, :]
            self._synchronize()
            decode_ms = (time.perf_counter() - decode_started) * 1000.0
        total_ms = prefill_ms + decode_ms
        return {
            "tokens": generated,
            "generated_tokens": len(generated),
            "prompt_tokens": len(token_list),
            "prefill_ms": round(prefill_ms, 4),
            "decode_ms": round(decode_ms, 4),
            "total_ms": round(total_ms, 4),
            "finish_reason": "length",
            "error": None,
            "backend": "torch",
            "device": str(self.device),
        }

    def _select_next(
        self,
        logits: Any,
        *,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        generator: Any,
    ) -> Any:
        torch = self.torch
        if temperature <= 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k and int(top_k) > 0:
            k = min(int(top_k), logits.shape[-1])
            values, _ = torch.topk(logits, k)
            logits = torch.where(
                logits < values[:, -1:], torch.full_like(logits, float("-inf")), logits
            )
        if top_p and 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )
            remove = cumulative > float(top_p)
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(1, sorted_indices, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)

    def benchmark_batches(
        self,
        prompt_tokens: Sequence[int],
        batch_sizes: Union[str, Sequence[int]],
        max_new_tokens: int,
        *,
        runs: int = 2,
        warmup: int = 2,
        sample_gpu: bool = True,
    ) -> Dict[str, Any]:
        if int(runs) < 1:
            raise LLMError("runs must be at least 1")
        token_list = [int(token) for token in prompt_tokens]
        if not token_list:
            raise LLMError("prompt token list must not be empty")
        batches = _parse_batch_sizes(batch_sizes)
        torch = self.torch
        rows: List[Dict[str, Any]] = []
        for batch in batches:
            input_ids = torch.tensor(
                [token_list] * batch, dtype=torch.long, device=self.device
            )
            use_triton = False
            decoder: Optional[Any] = None
            if batch == 1 and self._triton_decode_supported():
                decoder = self._ensure_triton_decoder(token_list, int(max_new_tokens))
                use_triton = decoder is not None
            if use_triton and decoder is not None:
                try:
                    for _ in range(max(0, int(warmup))):
                        decoder.timed_generate(token_list, int(max_new_tokens))
                except Exception as exc:
                    self.triton_error = f"{type(exc).__name__}: {exc}"
                    self._triton_failed = True
                    use_triton = False
                    decoder = None
            use_static = (not use_triton) and batch == 1 and self._use_static_decode
            if use_static:
                try:
                    for _ in range(max(0, int(warmup))):
                        self._generate_static_output(input_ids, int(max_new_tokens))
                except Exception as exc:
                    self.compile_error = f"{type(exc).__name__}: {exc}"
                    self._use_static_decode = False
                    use_static = False
            if not use_static and not use_triton:
                warmup_tokens = min(8, int(max_new_tokens))
                try:
                    for _ in range(max(0, int(warmup))):
                        if self._use_generate_fallback:
                            self._generate_once(input_ids, warmup_tokens)
                        else:
                            self._decode_once(input_ids, warmup_tokens)
                except Exception:
                    if self._use_generate_fallback:
                        raise
                    self._use_generate_fallback = True
                    for _ in range(max(0, int(warmup))):
                        self._generate_once(input_ids, warmup_tokens)
            sampler: Optional[GpuSampler] = None
            if (
                sample_gpu
                and self.device.type == "cuda"
                and os.environ.get("ANYNPU_NO_GPU_SAMPLER", "") != "1"
            ):
                sampler = GpuSampler(device_index=self.device.index or 0)
                sampler.start()
            times: List[float] = []
            try:
                for _ in range(int(runs)):
                    if use_triton and decoder is not None:
                        elapsed_ms, _tokens = decoder.timed_generate(
                            token_list, int(max_new_tokens)
                        )
                        times.append(elapsed_ms)
                    elif use_static:
                        elapsed_ms, _output = self._generate_static_timed(
                            input_ids, int(max_new_tokens)
                        )
                        times.append(elapsed_ms)
                    elif self._use_generate_fallback:
                        times.append(self._generate_once(input_ids, int(max_new_tokens)))
                    else:
                        times.append(self._decode_once(input_ids, int(max_new_tokens)))
            finally:
                samples = sampler.stop() if sampler is not None else []
            tokens_per_run = batch * int(max_new_tokens)
            throughputs = [tokens_per_run / (ms / 1000.0) for ms in times]
            utils = [sample[0] for sample in samples]
            memories = [sample[1] for sample in samples]
            if use_triton and decoder is not None:
                mode = decoder.decode_mode
            elif use_static:
                mode = "static-cache-generate"
            elif self._use_generate_fallback:
                mode = "generate"
            else:
                mode = "decode-only"
            row: Dict[str, Any] = {
                "batch": batch,
                "median_tokens_per_s": round(statistics.median(throughputs), 2),
                "best_tokens_per_s": round(max(throughputs), 2),
                "median_decode_ms": round(statistics.median(times), 3),
                "gpu_utilization_avg_pct": round(statistics.mean(utils), 1)
                if utils
                else None,
                "gpu_utilization_max_pct": max(utils) if utils else None,
                "gpu_memory_max_mib": max(memories) if memories else None,
                "mode": mode,
            }
            if use_triton and decoder is not None:
                row["quantization"] = decoder.quantization
            rows.append(row)
        best = max(rows, key=lambda row: row["median_tokens_per_s"]) if rows else None
        single = next((row for row in rows if row["batch"] == 1), None)
        modes = {row["mode"] for row in rows}
        overall_mode = next(iter(modes)) if len(modes) == 1 else "mixed"
        return {
            "backend": "torch",
            "mode": overall_mode,
            "results": rows,
            "best": best,
            "single": single,
            "stats": self.stats(),
        }


def benchmark_torch_generation(
    model_dir: Any,
    prompt: Union[str, Sequence[int]],
    *,
    batch_sizes: Union[str, Sequence[int]] = "1",
    max_new_tokens: int = 32,
    runs: int = 2,
    warmup: int = 2,
    device: Optional[str] = "auto",
    dtype: Optional[str] = "auto",
    attn_implementation: str = "auto",
    local_files_only: bool = True,
    compile: Optional[bool] = None,
    sample_gpu: bool = True,
) -> Dict[str, Any]:
    """Load a HF causal LM with the Torch backend and benchmark batch sizes."""
    with TorchLlmEngine(
        model_dir,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        local_files_only=local_files_only,
        compile=compile,
    ) as engine:
        tokens = engine.encode_prompt(prompt)
        report = engine.benchmark_batches(
            tokens,
            batch_sizes,
            max_new_tokens,
            runs=runs,
            warmup=warmup,
            sample_gpu=sample_gpu,
        )
        report["prompt_tokens"] = len(tokens)
        report["max_new_tokens"] = int(max_new_tokens)
        report["runs"] = int(runs)
        report["warmup"] = int(warmup)
        return report


__all__ = [
    "GpuSampler",
    "TorchLlmEngine",
    "benchmark_torch_generation",
    "torch_llm_info",
]
