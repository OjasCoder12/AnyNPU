#!/usr/bin/env python3
"""Benchmark basic Ollama smollm:135m generation on a CUDA host (Colab T4).

This is the Ollama side of the T4 comparison. It uses Ollama's default
runtime settings (GPU when available) and only caps ``num_predict`` so the
request finishes; no batching or multi-stream tuning is applied.

Example::

    python scripts/benchmark_ollama_t4.py \
      --output /content/ollama_t4_basic.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _ask_ollama(
    url: str,
    model: str,
    prompt: str,
    num_predict: int,
    temperature: Optional[float],
    seed: Optional[int],
    repeat_penalty: Optional[float],
) -> Dict[str, Any]:
    options: Dict[str, Any] = {"num_predict": int(num_predict)}
    if temperature is not None:
        options["temperature"] = float(temperature)
    if seed is not None:
        options["seed"] = int(seed)
    if repeat_penalty is not None:
        options["repeat_penalty"] = float(repeat_penalty)
    payload = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "options": options,
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.loads(response.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - started) * 1000.0
    return {
        "response": data,
        "wall_ms": wall_ms,
        "options": options,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="smollm:135m")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--num-predict", type=int, default=32)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--repeat-penalty", type=float, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cold = _ask_ollama(
        args.ollama_url,
        args.ollama_model,
        args.prompt,
        args.num_predict,
        args.temperature,
        args.seed,
        args.repeat_penalty,
    )
    load_ms = float(cold["response"].get("load_duration", 0)) / 1e6
    options = cold["options"]
    for _ in range(max(0, int(args.warmup))):
        _ask_ollama(
            args.ollama_url,
            args.ollama_model,
            args.prompt,
            args.num_predict,
            args.temperature,
            args.seed,
            args.repeat_penalty,
        )

    rows: List[Dict[str, Any]] = []
    for cycle in range(int(args.cycles)):
        result = _ask_ollama(
            args.ollama_url,
            args.ollama_model,
            args.prompt,
            args.num_predict,
            args.temperature,
            args.seed,
            args.repeat_penalty,
        )
        response = result["response"]
        eval_count = int(response.get("eval_count", 0) or 0)
        eval_duration = float(response.get("eval_duration", 0) or 0)
        tokens_per_s = eval_count / (eval_duration / 1e9) if eval_duration > 0 else 0.0
        rows.append(
            {
                "cycle": cycle,
                "eval_count": eval_count,
                "eval_ms": round(eval_duration / 1e6, 3),
                "tokens_per_s": round(tokens_per_s, 2),
                "prompt_eval_count": int(response.get("prompt_eval_count", 0) or 0),
                "wall_ms": round(float(result["wall_ms"]), 2),
                "load_ms": round(float(response.get("load_duration", 0) or 0) / 1e6, 2),
                "response_preview": str(response.get("response", ""))[:120],
            }
        )
    values = [row["tokens_per_s"] for row in rows]
    report = {
        "benchmark": "Ollama basic generation on CUDA host",
        "model": args.ollama_model,
        "prompt": args.prompt,
        "options": options,
        "warmup": int(args.warmup),
        "cycles": int(args.cycles),
        "cold_load_ms": round(load_ms, 2),
        "summary": {
            "cycle_count": len(rows),
            "median_tokens_per_s": round(statistics.median(values), 2) if values else 0.0,
            "mean_tokens_per_s": round(statistics.mean(values), 2) if values else 0.0,
            "best_tokens_per_s": round(max(values), 2) if values else 0.0,
            "median_eval_tokens": round(
                statistics.median([row["eval_count"] for row in rows]), 2
            )
            if rows
            else 0.0,
            "median_wall_ms": round(
                statistics.median([row["wall_ms"] for row in rows]), 2
            )
            if rows
            else 0.0,
        },
        "results": rows,
    }
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}", flush=True)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print("first response preview:", rows[0]["response_preview"] if rows else "", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
