# AnyNPU Rust workspace

This directory contains the native core of AnyNPU. It is a std-only Rust 2021
workspace (no third-party crates) with 12 crates. The Python package keeps the
production ONNX Runtime orchestration path and calls into the native library
through a small versioned C ABI (`src/anynpu/_native.py`).

```bash
cd rust
cargo test --workspace          # 81 tests
cargo build --release --workspace
```

The release build produces:

- `rust/target/release/anynpu-rs` — standalone CLI (`info`, `capabilities`,
  `memory-selftest`, `bench-compare`, `llm-info`, `llm-generate`, `llm-bench`)
- `rust/target/release/libanynpu_python.{dylib,so,dll}` — C ABI used by Python

Python finds the library automatically under `rust/target/{release,debug}/`, or
through `ANYNPU_RUST_LIB=/path/to/libanynpu_python.dylib`. Every Python module
that uses it has a pure-Python fallback where a fallback is meaningful (memory
manager, bootstrap statistics); the LLM engine deliberately reports itself
unavailable if the native library is not built.

## Crates

| Crate | Purpose |
|---|---|
| `anynpu-core` | Errors, JSON parser/writer, versioned backend contract (`BACKEND_API_VERSION = 1`, `C_ABI_VERSION = 1`), device identity, capability declarations, health reports, execution-state classification (`NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`, `UNKNOWN`), and a persistent per-thread-count CPU worker pool (`parallel`). |
| `anynpu-api` | Small high-level `Runtime` used by the CLI and C ABI: info, capabilities, memory self-test, benchmark comparison. |
| `anynpu-cli` | `anynpu-rs` binary (LLM flags include `--quantize-q4`, `--quantize-q8`, `--threads`, `--repeat-penalty`). |
| `anynpu-device` | `CpuBackend` implementing the backend contract, and `BackendRegistry` with contract-version validation, duplicate rejection and panic isolation (`catch_unwind`). The CPU backend is inference-only; training is declared unsupported rather than guessed. |
| `anynpu-memory` | Bounded memory manager: offset free-list allocator, best-fit reuse, coalescing, fragmentation ratio, RAII allocation handles (`Drop`), out-of-memory errors, transfer accounting and synchronization counters. |
| `anynpu-tensor` | Dense `f32` tensor and kernels: matmul/linear (scalar + NEON parallel), RMSNorm, vectorized SiLU with fast polynomial exp, GELU, vectorized NEON softmax, RoPE and argmax. |
| `anynpu-quant` | Q8 and Q4 block-64 quantization, per-channel Q8, dequantization, quantization error metrics, and ARMv8.2 SDOT kernels (activation int8 quantization, Q4 +8-bias correction with precomputed `8*sum(qx)`, 4-row paired decode path, threaded row splitting). |
| `anynpu-model` | Pure-Rust SHA-256, on-demand SafeTensors reader (F32/F16/BF16 tensors), artifact manifest integrity verification. |
| `anynpu-scheduler` | Continuous-batching scheduler with waiting/running queues, token budget, chunked prefill, priorities and arrival order, memory-admission callback, and a bounded request queue for backpressure. |
| `anynpu-llm` | Transformer architecture detection (Llama/Mistral/Qwen2/SmolLM), config validation, tokenizers (byte, word JSON), sampling (greedy/temperature/top-k/top-p with deterministic RNG, repeat penalty), paged KV cache with prefix caching and reference counts, Llama-style transformer execution with fused QKV/gate-up projections, cached RoPE tables, F32/Q8/Q4 block-64 weights, and the continuous-batching `LlmEngine` with streaming and cancellation. |
| `anynpu-bench` | Sample summaries, deterministic bootstrap median confidence intervals, confidence-aware latency comparison and workload-dimension cache keys. |
| `anynpu-python` | `cdylib`/`rlib` exposing the C ABI to Python, with panic isolation on every entry point. |

## C ABI

All functions return JSON strings or status codes; callers must release strings
with `anynpu_rust_string_free`. Every entry point catches panics and stores a
last-error JSON object retrievable with `anynpu_rust_last_error_json`.

```text
anynpu_rust_abi_version() -> u32
anynpu_rust_string_free(char *)
anynpu_rust_info_json() -> char *
anynpu_rust_capabilities_json() -> char *
anynpu_rust_memory_selftest_json() -> char *
anynpu_rust_bench_compare_json(samples_a, n_a, samples_b, n_b, min_improvement, resamples, seed) -> char *
anynpu_rust_last_error_json() -> char *
anynpu_rust_llm_info_json() -> char *

anynpu_rust_memory_create(total_bytes) -> handle
anynpu_rust_memory_alloc(handle, size) -> allocation id or negative error
anynpu_rust_memory_free(handle, id)
anynpu_rust_memory_record_transfer(handle, direction_code, bytes)
anynpu_rust_memory_synchronize(handle)
anynpu_rust_memory_stats_json(handle) -> char *
anynpu_rust_memory_destroy(handle)

anynpu_rust_llm_create(model_dir, quantize_q8, kv_blocks, kv_block_size, chunked_prefill_tokens, max_batch_tokens, max_num_seqs) -> handle
anynpu_rust_llm_create_with_options(model_dir, quantize_mode, threads, repeat_penalty, kv_blocks, kv_block_size, chunked_prefill_tokens, max_batch_tokens, max_num_seqs) -> handle
anynpu_rust_llm_stats_json(handle) -> char *
anynpu_rust_llm_generate_tokens_json(handle, ids, n_ids, max_new_tokens, temperature, top_k, top_p, seed) -> char *
anynpu_rust_llm_generate_text_json(handle, prompt, max_new_tokens, temperature, top_k, top_p, seed) -> char *
anynpu_rust_llm_generate_tokens_streaming_json(handle, ids, n_ids, max_new_tokens, temperature, top_k, top_p, seed, callback, context, cancel_flag_ptr) -> char *
anynpu_rust_llm_destroy(handle)
```

`direction_code` is `0` host-to-device, `1` device-to-host, `2` host-to-host,
`3` device-to-device. `quantize_mode` is `0` (none/F32), `1` (Q8) or `2` (Q4);
`threads` 0 selects the auto worker count (3 on Apple Silicon macOS, logical
CPU count elsewhere); `repeat_penalty` 1.0 disables repetition penalty.
`cancel_flag_ptr` points to an 8-byte mutable integer; the engine checks it
between tokens and stops with `finish_reason = "cancelled"`.

## Scope and honesty

The Rust core ships a **CPU backend** and an **optimized CPU LLM engine**:
NEON SDOT Q4/Q8 block-64 kernels, fused QKV/gate-up projections, cached RoPE
tables, vectorized SiLU/softmax, repeat-penalty sampling and a persistent
worker pool. Everything claimed as `implemented_and_verified` is exercised by
`cargo test --workspace` and, for the LLM engine, by real SmolLM-135M
F32/Q8/Q4 generation runs on Apple M1 CPU. The public 30-cycle counterbalanced
benchmark measured AnyNPU Q4 at 441.5 tok/s aggregate mean vs basic Ollama CPU
Q4_0 396.2 tok/s (+11.5% aggregate, +12.3% paired median speedup, 22/30 paired
cycles won; best 551.3 vs 490.6 tok/s), with shared-load variance documented in
`benchmarks/README.md` and `docs/LLM_RUNTIME.md`. Q4 is lossy and requires
repeat penalty 1.1 for coherent SmolLM greedy output; Q8 is the
quality-preserving reduced-memory mode; F32 is the reference.

Features not implemented are listed explicitly in `llm_public_info_json()` and
in `docs/LLM_RUNTIME.md` (FlashAttention, GPU/hybrid offload, device-resident
weight management, tiled batched GEMM/prefill, Rust-native BPE tokenizer, GPT-2
execution). No physical NPU or GPU backend is implemented in this workspace
yet; vendor acceleration still goes through ONNX Runtime execution providers
in the Python layer, with capabilities marked hardware-validation-pending.
