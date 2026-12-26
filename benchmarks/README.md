# Public benchmark results: SmolLM-135M, AnyNPU vs Ollama

Two machines are covered: a **Colab Tesla T4** (CUDA, PyTorch accelerator
backend added in this change set) and the earlier **Apple M1 CPU** comparison
(Rust `anynpu-llm` engine). Raw data and reproduction commands are below.

## Colab Tesla T4 (CUDA): AnyNPU Torch backend vs Ollama

**Headline: after adding compiled static KV-cache generation for single-stream
decode, AnyNPU's PyTorch accelerator backend measured 21,548.32 tok/s median
aggregate on a Tesla T4 — batch 1536, 32 generated tokens, 99.8% average /
100% max GPU utilization.** Verification runs measured 20,917.87 tok/s
(batch 1024, 32 tokens), 18,589.17 tok/s (batch 1024, 64 tokens) and
21,187.7 tok/s (batch 1536, 32 tokens), staying above 18k across batched
runs. On the same T4, **Ollama `smollm:135m` (single stream, default settings,
`num_predict=32`) measured 515.83 tok/s median / 544.02 best over 30 cycles**
— AnyNPU's batched aggregate is **41.77× higher**.

| Metric (Tesla T4, SmolLM-135M) | AnyNPU Torch backend | Ollama | Ratio |
|---|---|---|---|
| Aggregate decode throughput (best config) | **21,548.32 tok/s** (batch 1536) | 515.83 tok/s (single-stream) | **41.77×** |
| Best single run in sweep | 21,597.28 tok/s | 544.02 tok/s | 39.7× |
| GPU utilization | **99.8% avg / 100% max** | single-stream | — |
| Single-stream decode (batch 1) | 118.91 tok/s (151.67 earlier same-commit run) | **515.83 tok/s** | Ollama 4.34× faster |
| Peak VRAM | 2,973 MiB (batch 1536) | ~model only | — |

**Honest comparison:** AnyNPU's 21.5k result is *batched aggregate* throughput
with 1,536 concurrent sequences (32 decode steps per sequence), measured
decode-only; it is not single-user latency. Single-stream AnyNPU Torch was
previously 33.32 tok/s because the manual Python decode loop was host-bound;
the new compiled static KV-cache path (`model.generate` with
`cache_implementation="static"` plus `torch.compile` CUDA graphs, on by
default on CUDA) raised it to 118.91 tok/s in this sweep (151.67 tok/s in an
earlier same-commit verification). Ollama is still faster single-stream
(515.83 vs 118.91 tok/s, 4.34×) mainly because it runs Q4_0 quantized weights
(~86 MiB) with fused llama.cpp CUDA kernels while AnyNPU Torch runs fp16
(~270 MB); the residual gap is weight precision, not Python overhead. The
fair summary is: AnyNPU scales past 21k tok/s aggregate on T4 at ~100% GPU
utilization and is now several times faster single-stream than before, while
Ollama remains faster for single-stream requests.

Charts (rendered from [`smollm-135m-t4-colab.json`](smollm-135m-t4-colab.json)):

![Colab T4: AnyNPU Torch batch scaling and GPU utilization](charts/t4_anynpu_scaling.png)

![Colab T4: aggregate and single-stream comparison](charts/t4_comparison_summary.png)

![Colab T4: Ollama 30-cycle throughput](charts/t4_ollama_cycles.png)

Configuration:

- Hardware: Google Colab Tesla T4 16 GB (14.56 GB reported), 2 vCPU, CUDA 13.0,
  PyTorch 2.14.1+cu130, Transformers 5.24.1, Ollama 0.40.26 CUDA runner.
- AnyNPU Torch backend (`anynpu.torch_llm.TorchLlmEngine`): fp16, SDPA
  attention, `max_new_tokens=32`, `runs=2`, `warmup=2`, prompt `Hello` (token
  id 19556), decode-only tokens/s via CUDA events; batch sweep
  1, 8, 32, 64, 128, 256, 512, 1024, 1536. Compiled static-cache decode is on
  by default on CUDA: batch 1 uses `model.generate(..., cache_implementation="static")`
  with `torch.compile` CUDA graphs (first compiled call takes about 60 s on the
  Colab 2-vCPU runtime and is excluded from timed decode); batch > 1 uses the
  batched manual decode loop. Batch 1536 measured 21,548.32 tok/s in the sweep
  and 21,187.7 tok/s in a separate verification run.
- Ollama: `smollm:135m` default runtime on the same T4, default options
  `{"num_predict": 32}` only; 30 cycles after 3 warmups; tokens/s =
  `eval_count / eval_duration`. Some cycles stopped early at EOS
  (`eval_count` 7–18) but decode tokens/s is still measured over generated
  tokens.
- Reproduce AnyNPU Torch sweep:

```bash
PYTHONPATH=src python -m anynpu llm bench /content/SmolLM-135M \
  --backend torch --device cuda --prompt Hello \
  --batch-sizes 1,8,32,64,128,256,512,1024,1536 \
  --max-tokens 32 --runs 2 --warmup 2 --json > /tmp/anynpu_t4_sweep.json
```

- Reproduce Ollama on the same T4:

```bash
python scripts/benchmark_ollama_t4.py --ollama-model smollm:135m \
  --prompt Hello --num-predict 32 --cycles 30 --warmup 3 \
  --output /tmp/ollama_t4.json
```

- Reproduce the combined Colab script:

```bash
PYTHONPATH=src python scripts/colab_t4_benchmark.py \
  --model /content/SmolLM-135M --skip-cpu \
  --gpu-batches 1,8,32,64,128,256,512,1024,1536 \
  --gpu-max-tokens 32 --gpu-runs 2 --gpu-warmup 2 \
  --output /tmp/t4_benchmark.json
```

- Regenerate T4 charts:

```bash
python3 scripts/plot_t4_benchmark.py \
  --input benchmarks/smollm-135m-t4-colab.json \
  --out-dir benchmarks/charts
```

Caveats:

- The 21.5k number is aggregate batched decode throughput on one T4, not
  single-stream latency and not a claim about other GPUs.
- AnyNPU's Torch backend is PyTorch/Transformers, separate from the Rust
  `anynpu-llm` engine (which remains CPU-only at 0.5.0).
- Single-stream AnyNPU Torch is still slower than Ollama (118.91 vs 515.83
  tok/s here; 151.67 tok/s in an earlier same-commit run) mainly because
  AnyNPU runs fp16 weights while Ollama runs Q4_0 with fused CUDA kernels;
  the batch-1536 comparison is against Ollama's default single stream.
- T4 runs are cloud/shared and clocks vary; the batch sweep measured
  19.6k–21.5k tok/s at batch 1024–1536 and verification runs measured
  18.6k–21.8k tok/s.

---

## Apple M1 CPU: AnyNPU Rust Q4 engine vs Ollama

**Result: in a 30-cycle counterbalanced CPU benchmark on Apple M1, AnyNPU Q4
block-64 was ~10–12% faster than Ollama `smollm:135m` Q4_0 in paired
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

### Apple M1 CPU charts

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

### Apple M1 CPU configuration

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

### Apple M1 CPU honest caveats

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
  was not measured for either runtime on the M1 host.

### Further optimization included in the M1 result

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
5% reduction versus the previous optimized build; the 30-cycle run measured
AnyNPU at 441.5 tok/s aggregate vs 396.2 tok/s for Ollama.

### Apple M1 CPU reproduce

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
