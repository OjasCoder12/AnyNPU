#!/usr/bin/env python3
"""Benchmark AnyNPU LLM backends for SmolLM-135M on a Colab T4 (or any CUDA host).

Two AnyNPU backends are measured:

1. Rust ``anynpu-llm`` CPU engine (Q4 block-64, greedy, repeat penalty 1.1),
   swept over CPU thread counts. It remains CPU-only at 0.5.0.
2. AnyNPU's PyTorch accelerator backend (``anynpu.torch_llm.TorchLlmEngine``),
   using PyTorch + Transformers on CUDA/MPS/CPU. On CUDA with default
   ``--compile``, batch 1 uses the Triton int8 CUDA-graph single-stream decoder
   and larger batches use the fp16 batched decode loop, swept with decode-only
   tokens/s and sampled GPU utilization.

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
import time
from pathlib import Path
from typing import Any, Dict, List


def _parse_int_list(text: str) -> List[int]:
    return sorted({int(part.strip()) for part in text.split(",") if part.strip()})


def _cpu_candidates(spec: str) -> List[int]:
    available = os.cpu_count() or 1
    if spec.strip().lower() == "auto":
        return sorted({1, min(2, available), min(4, available), min(8, available)})
    values = _parse_int_list(spec)
    return [max(1, min(value, available)) for value in values]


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
    print("\n=== AnyNPU Rust LLM engine (CPU-only at 0.5.0) ===", flush=True)
    print(
        f"model={args.model} quant=q4_block64 max_tokens={args.cpu_max_tokens} "
        f"runs={args.cpu_runs} warmup={args.cpu_warmup} prompt_ids={ids}",
        flush=True,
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
                f"decode_ms={row['median_decode_ms']:.2f}",
                flush=True,
            )
    best = max(rows, key=lambda row: row["median_tokens_per_s"]) if rows else None
    if best is not None:
        print(
            f"  -> AnyNPU CPU peak median: {best['median_tokens_per_s']:.1f} tok/s "
            f"at threads={best['threads']}",
            flush=True,
        )
    print(
        "  note: this Rust LLM path uses CPU only; use the Torch backend for CUDA.",
        flush=True,
    )
    return {"results": rows, "best": best}


def benchmark_anynpu_torch(args: argparse.Namespace, ids: List[int]) -> Dict[str, Any]:
    """Run AnyNPU's PyTorch accelerator backend (CUDA/MPS/CPU)."""
    from anynpu.errors import LLMError
    from anynpu.torch_llm import benchmark_torch_generation, torch_llm_info

    info = torch_llm_info()
    if not info.get("available"):
        print(
            f"\n=== AnyNPU Torch backend skipped: {info.get('error', 'unavailable')} ===",
            flush=True,
        )
        return {"skipped": info.get("error", "torch backend unavailable")}
    if not info.get("cuda_available") and not info.get("mps_available"):
        print(
            "\n=== AnyNPU Torch backend (no CUDA/MPS; running on CPU) ===",
            flush=True,
        )
    else:
        print(
            "\n=== AnyNPU PyTorch accelerator backend (TorchLlmEngine) ===",
            flush=True,
        )
    try:
        report = benchmark_torch_generation(
            args.model,
            ids,
            batch_sizes=args.gpu_batches,
            max_new_tokens=args.gpu_max_tokens,
            runs=args.gpu_runs,
            warmup=args.gpu_warmup,
            device=args.device,
            dtype=args.gpu_dtype,
            attn_implementation=args.gpu_attn_implementation,
            local_files_only=Path(args.model).expanduser().exists(),
            compile=args.compile,
        )
    except LLMError as exc:
        print(f"\n=== AnyNPU Torch backend skipped: {exc} ===", flush=True)
        return {"skipped": str(exc)}
    stats = report.get("stats", {})
    print(
        f"  device={stats.get('device')} device_name={stats.get('device_name', 'n/a')} "
        f"dtype={stats.get('dtype')} attention={stats.get('attention')} "
        f"compiled={stats.get('compiled')} mode={report.get('mode')}",
        flush=True,
    )
    for row in report.get("results", []):
        util = (
            f"gpu_util avg={row['gpu_utilization_avg_pct']}% "
            f"max={row['gpu_utilization_max_pct']}% mem={row['gpu_memory_max_mib']} MiB"
            if row.get("gpu_utilization_avg_pct") is not None
            else "gpu_util=n/a"
        )
        print(
            f"  batch={row['batch']}: median={row['median_tokens_per_s']:.1f} tok/s "
            f"best={row['best_tokens_per_s']:.1f} tok/s "
            f"decode_ms={row['median_decode_ms']:.1f} {util}",
            flush=True,
        )
    best = report.get("best")
    single = report.get("single")
    if best is not None:
        print(
            f"  -> AnyNPU Torch peak aggregate median: {best['median_tokens_per_s']:.1f} tok/s "
            f"(batch={best['batch']})",
            flush=True,
        )
    if single is not None:
        print(
            f"  -> AnyNPU Torch single-stream (batch=1) median: "
            f"{single['median_tokens_per_s']:.1f} tok/s",
            flush=True,
        )
    return report


def benchmark_anynpu_hf_gpu(args: argparse.Namespace) -> Dict[str, Any]:
    """Time AnyNPU's universal Hugging Face pipeline on cuda:0 (slower path)."""
    try:
        import torch  # type: ignore
    except ImportError as exc:
        return {"skipped": f"torch not installed ({exc})"}
    if not torch.cuda.is_available():
        return {"skipped": "CUDA not available"}
    try:
        from transformers import AutoTokenizer  # type: ignore
        from anynpu.universal import AutoModel
    except ImportError as exc:
        return {"skipped": f"missing dependency ({exc})"}
    print("\n=== AnyNPU universal Hugging Face pipeline on cuda:0 ===", flush=True)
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
            f"elapsed={elapsed:.3f}s (universal HF pipeline, not TorchLlmEngine)",
            flush=True,
        )
        return {
            "approx_tokens_per_s": round(tokens_per_s, 2),
            "generated_tokens": generated,
            "elapsed_s": round(elapsed, 3),
        }
    except Exception as exc:
        print(f"  AnyNPU HF GPU path failed: {type(exc).__name__}: {exc}", flush=True)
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
    parser.add_argument("--gpu-batches", default="1,8,32,64,128,256,512,1024,1536")
    parser.add_argument("--gpu-runs", type=int, default=3)
    parser.add_argument("--gpu-warmup", type=int, default=2)
    parser.add_argument("--gpu-max-tokens", type=int, default=32)
    parser.add_argument(
        "--gpu-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--gpu-attn-implementation",
        choices=("auto", "sdpa", "eager", "flash_attention_2"),
        default="auto",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch backend device: auto, cuda, cuda:0, mps, cpu.",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fast compiled decode on CUDA (Triton int8 single-stream graph, with compiled static-cache fallback; default: on for CUDA; use --no-compile to disable).",
    )
    parser.add_argument(
        "--anynpu-hf-gpu",
        action="store_true",
        help="Also time AnyNPU's universal HF pipeline on cuda:0 (slower path).",
    )
    parser.add_argument("--hf-max-tokens", type=int, default=32)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    try:
        import anynpu
        from anynpu.llm import llm_info
        from anynpu.torch_llm import torch_llm_info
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
    report["torch_backend"] = torch_llm_info()
    print("AnyNPU version:", report["platform"]["anynpu_version"])
    print("CPU count:", report["platform"]["cpu_count"])
    print("AnyNPU Rust LLM features:", report["anynpu_llm_features"])
    print("AnyNPU Torch backend:", report["torch_backend"].get("available"), flush=True)

    ids = _prompt_ids(args.model, args.prompt)
    if not args.skip_cpu:
        report["anynpu_cpu"] = benchmark_anynpu_cpu(args, ids)
    if not args.skip_gpu:
        report["anynpu_torch"] = benchmark_anynpu_torch(args, ids)
    if args.anynpu_hf_gpu:
        report["anynpu_hf_gpu"] = benchmark_anynpu_hf_gpu(args)

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
