# Benchmarking and tuning methodology

`anynpu bench` and `anynpu tune` measure candidates instead of trusting
provider names. This document describes the dimensions, statistics, selection
rule and cache invalidation.

## Workload dimensions

Every tuning profile is keyed and validated against the workload it was
measured on (`anynpu.workload.WorkloadDimensions`, mirrored by
`anynpu-bench::WorkloadDimensions` in Rust):

| Dimension | Source |
|---|---|
| `model_hash` | SHA-256 of the model file |
| `model_architecture` | bundle/`anynpu.json` or `config.json`, else `onnx-generic`/`unknown` |
| `backend` | `onnxruntime` |
| `hardware_model` | detected platform/hardware fingerprint |
| `driver_version` | `ANYNPU_DRIVER_VERSION` or `unknown` |
| `firmware_version` | `ANYNPU_FIRMWARE_VERSION` or `unknown` |
| `runtime_versions` | installed ONNX Runtime / provider package versions |
| `batch_size` | `--batch-size` (default `1`) |
| `input_sequence_length` | `input_sequence_length=` Python API argument, else `unknown` |
| `output_sequence_length` | `output_sequence_length=` Python API argument, else `unknown` |
| `dtype` | Python API `dtype=` argument or inferred, else `unspecified` |
| `quantization` | manifest/config/ONNX metadata or Python API argument, else `unknown` |
| `concurrency` | `--concurrency` (default `1`) |
| `power_state` | `ANYNPU_POWER_STATE`, macOS `pmset`, Linux sysfs, else `unknown` |

The cache key is the canonical string from `WorkloadDimensions.cache_key(mode)`
and includes the mode. Changing hardware, driver/firmware, runtime version,
batch, sequence lengths, dtype, quantization, concurrency or power state
produces a different key, so stale measurements are not reused across
different conditions.

## Measurements

`BenchmarkResult` reports per candidate:

- `load_ms` (session creation) and `cold_start_ms` (first measured run)
- warmup count, `warmup_mean_ms`, trial count, per-trial medians and samples
- `mean_ms`, `median_ms`, `p95_ms`, `stddev_ms`, min/max
- bootstrap confidence interval for the median (`median_ci_low_ms`,
  `median_ci_high_ms`)
- `peak_memory_mb` (process RSS delta when `psutil` is available),
  `cpu_utilization_pct` (when `psutil` is available)
- `accelerator_utilization_pct`, `transfer_overhead_ms`, `energy_joules`
  (only when actually measured; currently `null` — not fabricated)
- parity `max_abs_diff`, `max_rel_diff`, `verified`, error/fallback attempts
- `execution_state` and `execution_verified` (false unless an execution
  profile supplied attribution)
- `workload` dimensions and `trials`

`anynpu bench` and `anynpu tune` default to `--trials 3`; `--warmup` defaults
to 5 for `bench` and 3 for `tune`. Samples are real wall-clock timings. In
tests or deliberate smoke runs you can lower `--trials`, but a single sample is
never treated as statistically significant.

## Confidence-aware selection

The bootstrap comparison lives in Rust (`anynpu-bench`) and has an identical
Python fallback (`anynpu.bench_stats`). It resamples the two sample arrays
(default 2000 resamples, deterministic seed), computes the median baseline /
candidate latency ratio and a 95% confidence interval.

Selection rules in `anynpu.tuning`:

1. Candidates whose outputs fail parity (`verified == false`) or that error are
   not eligible.
2. If an accelerated candidate is statistically significantly faster than the
   CPU baseline (CI lower bound of the speedup ratio > `1 + min_improvement`,
   default `min_improvement = 0.05`), the fastest significant accelerated
   candidate wins.
3. Otherwise the CPU baseline wins if it is eligible.
4. An explicit-only primary provider (for example `--provider qnn
   --no-fallback`) is still selected as requested, with its measured data.
5. Fewer than 2 samples can never be significant, so conservative selection
   keeps the CPU baseline.

`anynpu tune --min-improvement X` changes the margin. `TuningOutcome` records
the workload, selection reason, trials, execution verification and every
candidate's statistics; the cache entry stores the same fields plus a system
fingerprint and measured workload.

## Cost of the statistics

For 20-sample arrays and 2000 bootstrap resamples, the Rust implementation
(`anynpu_rust_bench_compare_json`, including ctypes overhead) took a median of
**1.37 ms** versus **45.2 ms** for the pure-Python fallback over 5 runs on
Apple M1 — about **32.9× faster** with the same decision (differences limited to
floating-point rounding of the mean). This is the measured speedup for the
statistics layer; LLM CPU improvements are measured separately below.

## SmolLM-135M cross-check (CPU, Apple M1, 8 GB)

A real comparison was run between Ollama and the AnyNPU Rust LLM runtime on the
same 135M Llama-architecture model and prompt (`Hello`, raw token id 19556,
greedy, `repeat_penalty=1.1`, 32 generated tokens for AnyNPU; Ollama stops at
EOS after 7 tokens, so decode-only tokens/s is compared). Requests were
interleaved cycle by cycle under the same system load:

| Runtime | Weights / traffic | Median tok/s | Best tok/s | Notes |
|---|---|---|---|---|
| Ollama `smollm:135m` Q4_0 (llama.cpp, 4 threads) | 85.8 MiB GGUF, ~190 MiB buffers | 350.4 | 426.6 | CPU-only (`--device none`; Metal fails in this VM) |
| AnyNPU Q4 block-64 (default 3 threads) | 189.0 MB reported (≈76 MB read/token) | **393.2** | **475.2** | 32 tokens/request; +12% in this run |
| AnyNPU Q8 block-64 (3 threads) | 256.3 MB reported (≈143 MB read/token) | ~289 | ~300 | coherent quality mode |
| AnyNPU F32 (3 threads) | 538.1 MB | ~29–46 | — | exact reference; memory-bound |

Load sensitivity: on the same machine at load average ~3.3 AnyNPU Q4 measured
458.8 vs Ollama 416.2 tok/s (+10%); under heavy background load (~7) it
measured 358.8 vs Ollama 398.7 tok/s (-10%). Treat this as parity-to-slightly
faster under moderate load, not a guaranteed win; single-thread AnyNPU Q4 was
~242 tok/s (previous scalar F32 engine was 6.57 tok/s). Q4 is a lossy format:
with plain greedy sampling on SmolLM-135M it degenerates into repetition; with
repeat penalty 1.1 it is coherent. Q8 is the quality-preserving reduced-memory
mode.

Environment notes: Ollama 0.32.3 runs CPU-only because Metal command-queue
initialization fails in this VM; llama.cpp uses 4 threads, Accelerate BLAS,
graph reuse and Q4_0 weights. AnyNPU uses a NEON SDOT Q4/Q8 block-64 engine,
fused QKV/gate-up projections, cached RoPE tables, vectorized SiLU/softmax and
a persistent worker pool. Full methodology, samples and caveats are in
[LLM_RUNTIME.md](LLM_RUNTIME.md).
