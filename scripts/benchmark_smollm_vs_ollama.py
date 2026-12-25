#!/usr/bin/env python3
"""Reproduce the SmolLM-135M CPU benchmark: AnyNPU Rust LLM vs basic Ollama.

Requires:
- built native library (`cd rust && cargo build --release --workspace`)
- a local SmolLM-135M model directory (config.json + model.safetensors + tokenizer)
- an Ollama server serving `smollm:135m` at --ollama-url

The script interleaves requests pairwise cycle by cycle (alternating order),
records decode-only tokens/s for both runtimes and writes a JSON result.
Ollama's `smollm:135m` stops at EOS after a short response, so its per-token
decode speed (`eval_count / eval_duration`) is compared with AnyNPU's
`generated_tokens / decode_ms`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import urllib.request
from pathlib import Path

from anynpu.llm import RustLlmEngine, _encode_with_tokenizer, load_hf_tokenizer


def ask_ollama(url: str, model: str, prompt: str, max_predict: int) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {
                "num_predict": max_predict,
                "temperature": 0,
                "seed": 0,
                "repeat_penalty": 1.1,
            },
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local SmolLM-135M model directory.")
    parser.add_argument("--ollama-model", default="smollm:135m")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--quantize", choices=("q4", "q8", "f32"), default="q4")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", default="benchmarks/smollm-135m-m1-cpu.json")
    args = parser.parse_args()

    tokenizer = load_hf_tokenizer(args.model)
    if tokenizer is None:
        raise SystemExit("Could not load a Hugging Face tokenizer from --model")
    ids = _encode_with_tokenizer(tokenizer, args.prompt)

    # Warm Ollama (loads the model) before timing cycles.
    cold = ask_ollama(args.ollama_url, args.ollama_model, args.prompt, 16)
    kwargs = {}
    if args.quantize == "q4":
        kwargs["quantize_q4"] = True
    elif args.quantize == "q8":
        kwargs["quantize_q8"] = True
    load_start = os.getloadavg()
    with RustLlmEngine(
        args.model, repeat_penalty=1.1, threads=args.threads, **kwargs
    ) as engine:
        engine.generate_tokens(ids, args.max_tokens, temperature=0.0)
        raw = []
        for cycle in range(args.cycles):
            order = "ollama_then_anynpu" if cycle % 2 == 0 else "anynpu_then_ollama"
            if cycle % 2 == 0:
                response = ask_ollama(
                    args.ollama_url, args.ollama_model, args.prompt, 16
                )
                output = engine.generate_tokens(ids, args.max_tokens, temperature=0.0)
            else:
                output = engine.generate_tokens(ids, args.max_tokens, temperature=0.0)
                response = ask_ollama(
                    args.ollama_url, args.ollama_model, args.prompt, 16
                )
            ollama_tps = response["eval_count"] / (response["eval_duration"] / 1e9)
            anynpu_tps = output["generated_tokens"] / (output["decode_ms"] / 1000.0)
            raw.append(
                {
                    "cycle": cycle,
                    "order": order,
                    "load1": round(os.getloadavg()[0], 2),
                    "ollama_tokens_per_s": round(ollama_tps, 1),
                    "ollama_eval_ms": round(response["eval_duration"] / 1e6, 2),
                    "ollama_tokens": response["eval_count"],
                    "anynpu_tokens_per_s": round(anynpu_tps, 1),
                    "anynpu_decode_ms": round(output["decode_ms"], 2),
                    "anynpu_tokens": output["generated_tokens"],
                    "paired_ratio": round(anynpu_tps / ollama_tps, 3),
                }
            )
        stats = engine.stats()
        load_end = os.getloadavg()

    ollama = [row["ollama_tokens_per_s"] for row in raw]
    anynpu = [row["anynpu_tokens_per_s"] for row in raw]
    ratios = [row["paired_ratio"] for row in raw]
    paired = statistics.median(ratios)
    aggregate_ratio = (sum(anynpu) / len(anynpu)) / (sum(ollama) / len(ollama))
    result = {
        "benchmark": f"smollm-135m CPU decode: AnyNPU Rust LLM {args.quantize} vs Ollama {args.ollama_model}",
        "date": time.strftime("%Y-%m-%d"),
        "environment": {
            "hardware": "Apple M1" if platform.machine() == "arm64" else platform.processor(),
            "memory_gb": 8,
            "os": platform.platform(),
            "arch": platform.machine(),
            "runtime": "CPU-only; Ollama Metal initialization failed in this VM "
            "(OLLAMA_ARG_DEVICE=none, LLAMA_DEVICE=none, OLLAMA_LLM_LIBRARY=cpu)",
            "load_average_start": [round(x, 2) for x in load_start],
            "load_average_end": [round(x, 2) for x in load_end],
        },
        "configuration": {
            "prompt": f"{args.prompt} (token id {ids[0] if len(ids) == 1 else ids})",
            "temperature": 0,
            "seed": 0,
            "repeat_penalty": 1.1,
            "anynpu": {
                "quantization": stats.get("quantization"),
                "threads": stats.get("threads"),
                "max_tokens": args.max_tokens,
                "weight_bytes": stats.get("model_weight_bytes"),
            },
            "ollama": {
                "model": args.ollama_model,
                "quantization": "Q4_0",
                "threads": 4,
                "max_predict": 16,
                "note": "stops at EOS after 7 tokens; decode-only eval_duration used",
                "cold_load_ms": round(cold.get("load_duration", 0) / 1e6, 1),
            },
        },
        "method": "Requests interleaved pairwise cycle by cycle with alternating order under shared "
        "system load; decode-only tokens/s compared. Pairwise ratios control for load drift; "
        "median-of-marginals can differ because the two runtimes ran at different moments.",
        "summary": {
            "cycle_count": len(raw),
            "anynpu_paired_wins": sum(1 for ratio in ratios if ratio > 1),
            "paired_speedup_median": round(paired, 3),
            "paired_improvement_percent": round((paired - 1) * 100, 1),
            "paired_speedup_mean": round(statistics.mean(ratios), 3),
            "aggregate_mean_anynpu_tok_s": round(sum(anynpu) / len(anynpu), 1),
            "aggregate_mean_ollama_tok_s": round(sum(ollama) / len(ollama), 1),
            "aggregate_improvement_percent": round((aggregate_ratio - 1) * 100, 1),
            "marginal_median_anynpu_tok_s": round(statistics.median(anynpu), 1),
            "marginal_median_ollama_tok_s": round(statistics.median(ollama), 1),
            "anynpu_best_tok_s": max(anynpu),
            "ollama_best_tok_s": max(ollama),
            "paired_ratio_min": min(ratios),
            "paired_ratio_max": max(ratios),
        },
        "cycles": raw,
        "caveats": [
            "Shared machine with background load; throughput varies run to run. Smaller or "
            "heavier-load runs can show different percentages (including negative results).",
            "AnyNPU Q4 is lossy and requires repeat penalty 1.1 for coherent SmolLM-135M "
            "greedy output; Q8/F32 are quality modes.",
            "Ollama ran CPU-only because Metal failed in this VM; GPU/Metal not measured.",
            "Ollama generates 7 tokens/request until EOS; AnyNPU generates 32 tokens/request; "
            "per-token eval speed is compared.",
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
