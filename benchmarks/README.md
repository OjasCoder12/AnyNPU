# Public benchmark result: SmolLM-135M CPU, AnyNPU vs basic Ollama

**Result: in a 30-cycle counterbalanced CPU benchmark on Apple M1, AnyNPU Q4
block-64 was ~10–12% faster than basic Ollama `smollm:135m` Q4_0 in paired
decode throughput**:

| Metric | AnyNPU Q4 block-64 | Ollama Q4_0 | Improvement |
|---|---|---|---|
| Paired speedup (median of per-cycle ratios) | — | — | **1.123× (+12.3%)** |
| Aggregate mean decode throughput | **441.5 tok/s** | 396.2 tok/s | **+11.5%** |
| Marginal median throughput | 473.7 tok/s | 413.5 tok/s | +14.6% |
| Best observed cycle | 551.3 tok/s | 490.6 tok/s | +12.4% |
| Paired cycles won | **22 / 30** | 8 / 30 | — |

Raw cycles, environment and configuration: [`smollm-135m-m1-cpu.json`](smollm-135m-m1-cpu.json).
Reproduce with [`scripts/benchmark_smollm_vs_ollama.py`](../scripts/benchmark_smollm_vs_ollama.py).

## Charts

![Cycle-by-cycle decode throughput: AnyNPU vs Ollama](charts/throughput_by_cycle.png)

![Paired speedup per cycle: AnyNPU ÷ Ollama](charts/paired_speedup_by_cycle.png)

![Summary comparison: AnyNPU vs Ollama](charts/summary_comparison.png)

Charts are rendered directly from the raw JSON by
[`scripts/plot_smollm_benchmark.py`](../scripts/plot_smollm_benchmark.py)
(requires `matplotlib`):

```bash
python3 scripts/plot_smollm_benchmark.py \
  --input benchmarks/smollm-135m-m1-cpu.json \
  --out-dir benchmarks/charts
```

## Configuration

- Machine: Apple M1, 8 GB RAM, macOS arm64, shared/background-loaded
  environment (load average ~5–6 during the 30-cycle run).
- Runtime: **CPU-only** for both. Ollama's Metal initialization fails in this
  VM, so Ollama 0.32.3 ran with `OLLAMA_ARG_DEVICE=none
  LLAMA_ARG_DEVICE=none OLLAMA_LLM_LIBRARY=cpu` (llama.cpp, 4 threads,
  Accelerate BLAS, Q4_0 weights, FlashAttention auto, graph reuse).
- AnyNPU: Rust `anynpu-llm` engine on `HuggingFaceTB/SmolLM-135M` safetensors,
  Q4 block-64 weights, default 3 worker threads on Apple Silicon,
  `--repeat-penalty 1.1`, 32 generated tokens per request.
- Ollama: `smollm:135m` (Q4_0 GGUF, 85.8 MiB), `num_predict 16` (stops at EOS
  after 7 tokens), `repeat_penalty 1.1`, `temperature 0`, `seed 0`.
- Prompt: `Hello` (token id 19556), greedy; decode-only tokens/s compared
  (Ollama `eval_count / eval_duration`, AnyNPU `generated_tokens / decode_ms`).
- Method: 30 pairwise cycles with requests interleaved cycle by cycle and
  request order alternating each cycle to control for load drift. Paired
  speedup is the median of per-cycle AnyNPU/Ollama ratios; aggregate throughput
  is the mean across cycles.

## Honest caveats

- The machine is shared: per-cycle ratios ranged from 0.649 to 1.876. A
  smaller 7-cycle run under different load measured +3.5% median, and an
  earlier heavy-load run measured about −10%. Treat the public result as
  **10–12% faster under the measured moderate-load conditions**, with
  parity-to-slower possible under heavy background contention — not a
  guaranteed win on every run.
- AnyNPU Q4 is lossy on this 135M model: plain greedy sampling degenerates
  into repetition; `--repeat-penalty 1.1` produces coherent text. Q8/F32 are
  the quality-preserving modes.
- Ollama ran CPU-only because Metal failed in this VM; GPU/Metal performance
  was not measured for either runtime.

## Further optimization included in this result

After the first optimized Q4 release (~393 tok/s median vs Ollama 350 in an
earlier alternating run), the engine gained:

- NEON-vectorized int8 activation quantization with optional Q4 bias
  correction (`quantize_block64_neon`), avoiding scalar per-element loops on
  the main thread.
- NEON RMSNorm.
- Fused three-query-head attention helpers (`dot3`/`axpy3`) and KV-block
  restructure so each KV block/slot is walked once per layer instead of once
  per KV head; query/key slices are reused in place without per-layer copies.
- A 4-row Q4 decode path with precomputed `8 * sum(qx)` bias correction.

Controlled single-thread CPU-time measurements on 128 tokens showed about a
5% reduction versus the previous optimized build; the latest 30-cycle run
measured AnyNPU at 441.5 tok/s aggregate vs 396.2 tok/s for Ollama.

## Reproduce

```bash
# 1. Build the native library
cd rust && cargo build --release --workspace && cd ..

# 2. Start CPU-only Ollama (model already pulled)
OLLAMA_MODELS=/tmp/anynpu-ollama-models OLLAMA_HOST=127.0.0.1:11434 \
  OLLAMA_ARG_DEVICE=none LLAMA_ARG_DEVICE=none OLLAMA_LLM_LIBRARY=cpu ollama serve

# 3. Run the 30-cycle benchmark against a local SmolLM-135M model directory
PYTHONPATH=src python3 scripts/benchmark_smollm_vs_ollama.py \
  --model /path/to/SmolLM-135M \
  --output benchmarks/smollm-135m-m1-cpu.json
```
