#!/usr/bin/env python3
"""Benchmark AnyNPU and SmolLM-135M on a Google Colab T4 (or any CUDA host).

Two separate measurements are reported because the Rust ``anynpu-llm`` engine
at 0.5.0 is CPU-only (GPU/NPU offload is not implemented yet):

1. AnyNPU Rust LLM CPU benchmark: Q4 block-64, greedy, repeat penalty 1.1,
   swept over CPU thread counts.
2. T4 GPU baseline using the same SmolLM-135M checkpoint with PyTorch +
   Transformers in float16, swept over batch sizes. Decode-only tokens/s are
   measured with CUDA events; this is the GPU max-throughput reference, not
   AnyNPU's Rust LLM engine. Optionally ``--anynpu-hf-gpu`` also times
   AnyNPU's universal Hugging Face pipeline on ``cuda:0``.

Run on Colab after cloning the repository and building Rust::

    PYTHONPATH=src python scripts/colab_t4_benchmark.py \
      --model /content/SmolLM-135M \
      --output /content/t4_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _parse_int_list(text: str) -> List[int]:
    return sorted({int(part.strip()) for part in text.split(",") if part.strip()})


def _cpu_candidates(spec: str) -> List[int]:
    available = os.cpu_count() or 1
    if spec.strip().lower() == "auto":
        return sorted({1, min(2, available), min(4, available), min(8, available)})
    values = _parse_int_list(spec)
    return [max(1, min(value, available)) for value in values]


class GpuSampler:
    """Sample ``nvidia-smi`` GPU utilization in the background."""

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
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
                        "0",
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


def _prompt_ids(model_dir: str, prompt: str) -> List[int]:
    from anynpu.llm import load_hf_tokenizer

    tokenizer = load_hf_tokenizer(model_dir)
    if tokenizer is None:
        return [19556]
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(value) for value in encoded]


def benchmark_anynpu_cpu(args: argparse.Namespace, ids: List[int]) -> Dict[str, Any]:
    from anynpu.llm import RustLlmEngine, benchmark_generation

    threads_list = _cpu_candidates(args.cpu_threads)
    print("\n=== AnyNPU Rust LLM engine (CPU-only at 0.5.0) ===")
    print(
        f"model={args.model} quant=q4_block64 max_tokens={args.cpu_max_tokens} "
        f"runs={args.cpu_runs} warmup={args.cpu_warmup} prompt_ids={ids}"
    )
    rows = []
    for threads in threads_list:
        with RustLlmEngine(
            args.model,
            quantize_q4=True,
            threads=threads,
            repeat_penalty=1.1,
        ) as engine:
            result = benchmark_generation(
                engine,
                ids,
                args.cpu_max_tokens,
                runs=args.cpu_runs,
                warmup=args.cpu_warmup,
                temperature=0.0,
            )
            values = [row["tokens_per_s"] for row in result["results"]]
            row = {
                "threads": threads,
                "median_tokens_per_s": round(result["median_tokens_per_s"], 2),
                "mean_tokens_per_s": round(statistics.mean(values), 2),
                "best_tokens_per_s": round(max(values), 2),
                "median_decode_ms": round(result["median_decode_ms"], 3),
                "p95_decode_ms": round(result["p95_decode_ms"], 3),
            }
            rows.append(row)
            print(
                f"  threads={threads}: median={row['median_tokens_per_s']:.1f} tok/s "
                f"best={row['best_tokens_per_s']:.1f} tok/s "
                f"decode_ms={row['median_decode_ms']:.2f}"
            )
    best = max(rows, key=lambda row: row["median_tokens_per_s"]) if rows else None
    if best is not None:
        print(
            f"  -> AnyNPU CPU peak median: {best['median_tokens_per_s']:.1f} tok/s "
            f"at threads={best['threads']}"
        )
    print(
        "  note: this Rust LLM path uses CPU only; T4 GPU is not used by "
        "anynpu-llm (gpu_offload_and_hybrid_execution is not_implemented)."
    )
    return {"results": rows, "best": best}


class _GpuTiming:
    def __init__(self, torch_module: Any) -> None:
        self.torch = torch_module

    def decode_once(self, model: Any, input_ids: Any, max_tokens: int) -> float:
        torch = self.torch
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=True)
            past = output.past_key_values
            next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(max_tokens):
                output = model(
                    input_ids=next_token,
                    past_key_values=past,
                    use_cache=True,
                )
                past = output.past_key_values
                next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            end.record()
            torch.cuda.synchronize()
            return float(start.elapsed_time(end))

    def generate_once(self, model: Any, input_ids: Any, max_tokens: int) -> float:
        torch = self.torch
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=getattr(model.config, "eos_token_id", None),
            )
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end))


def benchmark_t4(args: argparse.Namespace, ids: List[int]) -> Dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        print(f"\n=== T4 GPU baseline skipped: torch not installed ({exc}) ===")
        return {"skipped": "torch not installed"}
    if not torch.cuda.is_available():
        print("\n=== T4 GPU baseline skipped: CUDA not available ===")
        return {"skipped": "CUDA not available"}
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(f"\n=== T4 GPU baseline skipped: transformers not installed ({exc}) ===")
        return {"skipped": "transformers not installed"}

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(0)
    total_gb = properties.total_memory / (1024**3)
    print("\n=== T4 GPU baseline (PyTorch + Transformers, not AnyNPU Rust LLM) ===")
    print(
        f"device={properties.name} vram={total_gb:.1f} GB "
        f"torch={torch.__version__} dtype={args.gpu_dtype}"
    )

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.gpu_dtype]
    local_only = Path(args.model).exists()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=local_only,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = True
    if args.compile:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("torch.compile enabled (reduce-overhead); first call may take a while")
        except Exception as exc:
            print(f"torch.compile unavailable, continuing eager: {exc}")

    timing = _GpuTiming(torch)
    sampler = GpuSampler()
    rows = []
    use_generate_fallback = False
    for batch in _parse_int_list(args.gpu_batches):
        input_ids = torch.tensor([ids] * batch, dtype=torch.long, device=device)
        warmup_tokens = min(16, args.gpu_max_tokens)
        try:
            for _ in range(args.gpu_warmup):
                if use_generate_fallback:
                    timing.generate_once(model, input_ids, warmup_tokens)
                else:
                    timing.decode_once(model, input_ids, warmup_tokens)
        except Exception as exc:
            if use_generate_fallback:
                raise
            print(f"  manual decode failed ({type(exc).__name__}: {exc}); falling back to model.generate")
            use_generate_fallback = True
            for _ in range(args.gpu_warmup):
                timing.generate_once(model, input_ids, warmup_tokens)

        sampler.start()
        times = []
        try:
            for _ in range(args.gpu_runs):
                if use_generate_fallback:
                    times.append(timing.generate_once(model, input_ids, args.gpu_max_tokens))
                else:
                    times.append(timing.decode_once(model, input_ids, args.gpu_max_tokens))
        finally:
            samples = sampler.stop()
        tokens_per_run = batch * args.gpu_max_tokens
        throughputs = [tokens_per_run / (elapsed_ms / 1000.0) for elapsed_ms in times]
        utils = [sample[0] for sample in samples]
        memories = [sample[1] for sample in samples]
        row = {
            "batch": batch,
            "median_tokens_per_s": round(statistics.median(throughputs), 2),
            "best_tokens_per_s": round(max(throughputs), 2),
            "median_decode_ms": round(statistics.median(times), 3),
            "gpu_utilization_avg_pct": round(statistics.mean(utils), 1) if utils else None,
            "gpu_utilization_max_pct": max(utils) if utils else None,
            "gpu_memory_max_mib": max(memories) if memories else None,
            "mode": "generate" if use_generate_fallback else "decode-only",
        }
        rows.append(row)
        util_text = (
            f"gpu_util avg={row['gpu_utilization_avg_pct']}% max={row['gpu_utilization_max_pct']}%"
            if utils
            else "gpu_util=n/a"
        )
        print(
            f"  batch={batch}: median={row['median_tokens_per_s']:.1f} tok/s "
            f"best={row['best_tokens_per_s']:.1f} tok/s "
            f"decode_ms={row['median_decode_ms']:.1f} {util_text}"
        )
    del model
    torch.cuda.empty_cache()
    if rows:
        fastest = max(rows, key=lambda row: row["median_tokens_per_s"])
        single = next((row for row in rows if row["batch"] == 1), None)
        print(
            f"  -> GPU peak aggregate median: {fastest['median_tokens_per_s']:.1f} tok/s "
            f"(batch={fastest['batch']})"
        )
        if single is not None:
            print(
                f"  -> GPU single-stream (batch=1) median: "
                f"{single['median_tokens_per_s']:.1f} tok/s"
            )
    return {"results": rows, "mode": "generate" if use_generate_fallback else "decode-only"}


def benchmark_anynpu_hf_gpu(args: argparse.Namespace) -> Dict[str, Any]:
    """Time AnyNPU's universal Hugging Face pipeline on cuda:0 (slower path)."""
    try:
        import torch
    except ImportError as exc:
        return {"skipped": f"torch not installed ({exc})"}
    if not torch.cuda.is_available():
        return {"skipped": "CUDA not available"}
    try:
        from transformers import AutoTokenizer
        from anynpu.universal import AutoModel
    except ImportError as exc:
        return {"skipped": f"missing dependency ({exc})"}
    print("\n=== AnyNPU universal Hugging Face pipeline on cuda:0 ===")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModel.load(args.model, task="text-generation", device="cuda:0")
        for _ in range(2):
            model.predict(args.prompt, max_new_tokens=8, do_sample=False)
        start = time.perf_counter()
        result = model.predict(
            args.prompt, max_new_tokens=args.hf_max_tokens, do_sample=False
        )
        elapsed = time.perf_counter() - start
        generated = 0
        text = ""
        if isinstance(result, list) and result and isinstance(result[0], dict):
            text = str(result[0].get("generated_text", ""))
        if text:
            output_ids = tokenizer.encode(text, add_special_tokens=False)
            generated = max(0, len(output_ids) - len(_prompt_ids(args.model, args.prompt)))
        if generated == 0:
            generated = args.hf_max_tokens
        tokens_per_s = generated / elapsed if elapsed > 0 else 0.0
        print(
            f"  approx={tokens_per_s:.1f} tok/s generated~{generated} "
            f"elapsed={elapsed:.3f}s (universal HF pipeline, not the Rust engine)"
        )
        return {
            "approx_tokens_per_s": round(tokens_per_s, 2),
            "generated_tokens": generated,
            "elapsed_s": round(elapsed, 3),
        }
    except Exception as exc:
        print(f"  AnyNPU HF GPU path failed: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/content/SmolLM-135M")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--cpu-threads", default="auto")
    parser.add_argument("--cpu-runs", type=int, default=5)
    parser.add_argument("--cpu-warmup", type=int, default=2)
    parser.add_argument("--cpu-max-tokens", type=int, default=32)
    parser.add_argument("--gpu-batches", default="1,8,32,64,128")
    parser.add_argument("--gpu-runs", type=int, default=3)
    parser.add_argument("--gpu-warmup", type=int, default=2)
    parser.add_argument("--gpu-max-tokens", type=int, default=128)
    parser.add_argument(
        "--gpu-dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Try torch.compile(reduce-overhead) for the GPU baseline (may take time).",
    )
    parser.add_argument(
        "--anynpu-hf-gpu",
        action="store_true",
        help="Also time AnyNPU's universal HF pipeline on cuda:0 (not the Rust LLM).",
    )
    parser.add_argument("--hf-max-tokens", type=int, default=32)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    try:
        import anynpu
        from anynpu.llm import llm_info
    except Exception as exc:
        print(f"Could not import anynpu: {exc}")
        print("Run from the repo root with PYTHONPATH=src (or pip install -e .).")
        return 2

    report: Dict[str, Any] = {
        "platform": {
            "system": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "anynpu_version": getattr(anynpu, "__version__", "unknown"),
            "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        },
        "model": args.model,
        "prompt": args.prompt,
    }
    info = llm_info()
    features = info.get("features") or {}
    report["anynpu_llm_features"] = {
        "available": info.get("available"),
        **{
            key: features.get(key)
            for key in (
                "gpu_offload_and_hybrid_execution",
                "device_resident_weight_management",
                "flash_attention",
                "q4_quantized_weight_execution",
                "simd_optimized_cpu_kernels",
            )
        },
    }
    print("AnyNPU version:", report["platform"]["anynpu_version"])
    print("CPU count:", report["platform"]["cpu_count"])
    print("AnyNPU LLM features:", report["anynpu_llm_features"])

    if not args.skip_cpu:
        ids = _prompt_ids(args.model, args.prompt)
        report["anynpu_cpu"] = benchmark_anynpu_cpu(args, ids)
    if not args.skip_gpu:
        ids = _prompt_ids(args.model, args.prompt)
        report["t4_gpu_baseline"] = benchmark_t4(args, ids)
    if args.anynpu_hf_gpu:
        report["anynpu_hf_gpu"] = benchmark_anynpu_hf_gpu(args)

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
