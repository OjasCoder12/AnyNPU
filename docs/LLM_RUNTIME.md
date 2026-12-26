# AnyNPU LLM runtime (`anynpu-llm`)

`anynpu-llm` is a dedicated transformer inference engine in the Rust workspace.
It is independent from the ONNX Runtime execution-provider path: ORT remains the
general ML runtime, while transformer generation uses paged KV cache, a
continuous-batching scheduler, streaming and cancellation. The Python wrapper
`anynpu.llm` and the `anynpu llm` CLI command expose it through the versioned C
ABI.

Build the native library first:

```bash
cd rust && cargo build --release --workspace
cd .. && PYTHONPATH=src python3 -m anynpu llm info
```

The paged KV cache, prefix caching, continuous batching, chunked prefill,
sampling and transformer kernels are implemented from scratch in std-only Rust
following published design ideas from vLLM, SGLang and llama.cpp. No upstream
code is vendored, so there are no new third-party license obligations or
dependencies.

## Architecture

```
model directory (config.json + model.safetensors)
        │
        ▼
anynpu-model: SafeTensors on-demand reader (F32/F16/BF16) + SHA-256/manifest
        │
        ▼
anynpu-llm::arch        detect llama / mistral / qwen2 / smollm (gpt2 detected, not executed)
        │
        ▼
anynpu-llm::transformer LlamaModel: fused QKV → RMSNorm → RoPE (cached tables) →
        │                GQA attention → fused gate/up SwiGLU MLP
        │                F32, Q8 block-64 or Q4 block-64 weights
        ▼
anynpu-llm::engine      LlmEngine
  ├─ anynpu-scheduler:  waiting/running queues, token budget, chunked prefill,
  │                      priorities, max_waiting backpressure, memory admission
  ├─ kv_cache:          fixed blocks, logical→physical tables, refcounts,
  │                      content-addressed prefix cache, worst-case reservation
  ├─ sampling:          greedy / temperature / top-k / top-p, deterministic RNG,
  │                      repeat penalty over the last 64 unique tokens
  └─ tokenizer:         byte, word JSON (HF BPE via Python transformers adapter)
        │
        ▼
anynpu-python C ABI ──> anynpu.llm.RustLlmEngine ──> `anynpu llm ...` CLI
```

### Components

- **Architecture detection and validation** (`arch.rs`): parses `config.json`
  (Llama-style fields, rope theta, GQA `num_key_value_heads`, tied embeddings),
  rejects unsupported architectures and validates tensor layouts. Supported
  execution: `llama`, `mistral`, `qwen2`, `smollm`. `gpt2` is detected but not
  executed.
- **Weight loading** (`anynpu-model` + `transformer.rs`): SafeTensors reader
  with per-tensor reads and F32/F16/BF16 decoding; forward pass covers
  embedding lookup, RMSNorm, RoPE, grouped-query attention with causal mask,
  SwiGLU MLP, final norm and tied or untied LM head. Weight formats:
  - F32 (reference accuracy),
  - **Q8 block-64** (`--quantize-q8`, `q8_block64`): signed int8 weights with
    one f32 scale per 64 weights; activation quantized to int8 per 64-value
    block during execution,
  - **Q4 block-64** (`--quantize-q4`, `q4_block64`): 4-bit weights packed into
    32 bytes per 64 weights, two nibbles per byte (low nibble = weights 0..31,
    high nibble = weights 32..63, offset +8) plus one f32 scale per block.
    Block size 64 divides SmolLM-135M's 576/192/1536/49152 dimensions without
    padding and halves scale overhead versus block 32.
- **CPU kernels**:
  - ARMv8.2 `SDOT` dot-product kernels on aarch64 when the CPU reports
    `dotprod` (Apple M1 does); portable scalar fallback otherwise.
  - Q4 execution passes packed 0..=15 bytes directly to `SDOT` and removes the
    +8 bias with a precomputed per-block correction (`8 * sum(qx)`), avoiding
    per-nibble subtraction. The decode path processes four output rows at once
    to share activation loads, corrections and scales.
  - Persistent per-thread-count worker pool (`anynpu-core::parallel`); default
    3 threads on Apple Silicon macOS (measured optimum for 4-bit decode under
    background load; override with `--threads N`), logical CPU count elsewhere.
  - Fused Q/K/V and gate/up projections (one kernel dispatch and one
    activation quantization per fused matrix).
  - RoPE inverse frequencies are computed once at load; sin/cos tables are
    computed once per token position and reused across all heads and layers.
    SiLU and softmax use a range-reduced degree-6 vectorized polynomial exp
    (relative error < 1e-6). Attention dot/axpy helpers are inlined NEON.
  - Repeat-penalty sampling (llama.cpp style over the last 64 unique generated
    tokens) is available via `--repeat-penalty` (default 1.0 disables it; 1.1
    is Ollama-like).
- **Paged KV cache** (`kv_cache.rs`): fixed physical blocks
  (default 256 blocks × 16 tokens), per-sequence logical→physical block tables,
  refcounted sharing for cached prompt prefixes via a parent FNV hash chain,
  immediate reclamation when the last reference is released, worst-case
  admission reservation (`prompt + max_new_tokens`) so decode cannot run out of
  KV cache mid-generation, and stats for block utilization, fragmentation,
  reserved slack, prefix hits and shared blocks. Attention iterates physical
  blocks through a cloned block table instead of a hash lookup per token.
- **Scheduler** (`anynpu-scheduler`): waiting and running queues, priority then
  arrival ordering, dynamic token budget per step, continuous batching,
  chunked prefill, `max_waiting` queue limit for backpressure and a
  `MemoryAdmission` hook backed by the KV cache.
- **Decoding** (`sampling.rs`, `engine.rs`): greedy, temperature, top-k and
  top-p sampling with a deterministic XorShift64 RNG; token-level streaming
  (`GenerationEvent::Token`), chunk events, finish events and cancellation
  checked between tokens (including a pre-set cancel flag before generation
  starts).
- **Tokenizer**: Rust-native byte tokenizer and byte/word JSON loader; the
  SmolLM-135M comparison uses a Hugging Face BPE tokenizer loaded by
  `transformers` in Python (`--tokenizer auto|hf`) and token ids are passed to
  Rust. A Rust-native BPE tokenizer is not implemented yet.
- **Engine statistics**: running/finished sequences, tokenizer note, model and
  weight byte counts, quantization format (`none`, `q8_block64`, `q4_block64`),
  effective thread count, KV cache statistics and prefix hits.

## Python and CLI usage

```bash
# Inspect honest feature status
PYTHONPATH=src python3 -m anynpu llm info

# Maximum tokens on CPU: Q4 weights, 3 threads (default on Apple Silicon), repeat penalty
PYTHONPATH=src python3 -m anynpu llm bench MODEL_DIR \
  --prompt "Hello" --max-tokens 32 --runs 3 --warmup 1 \
  --quantize-q4 --repeat-penalty 1.1 --json

# Quality-preserving reduced-memory mode: Q8 weights
PYTHONPATH=src python3 -m anynpu llm generate MODEL_DIR \
  --prompt "Hello" --max-tokens 32 --quantize-q8 --repeat-penalty 1.1

# Explicit thread control
PYTHONPATH=src python3 -m anynpu llm bench MODEL_DIR \
  --prompt "Hello" --max-tokens 32 --quantize-q4 --threads 3 --json
```

```python
from anynpu.llm import RustLlmEngine, benchmark_generation, load_hf_tokenizer

tokenizer = load_hf_tokenizer("/path/to/model")
ids = tokenizer.encode("Hello", add_special_tokens=False)
with RustLlmEngine(
    "/path/to/model",
    quantize_q4=True,       # or quantize_q8=True for higher-quality reduced memory
    threads=3,
    repeat_penalty=1.1,
    kv_blocks=256,
    kv_block_size=16,
) as engine:
    out = engine.generate("Hello", 32, tokenizer=tokenizer, temperature=0.0)
    stats = benchmark_generation(engine, ids, 32, runs=3, warmup=1)
```

Streaming and cancellation from Python:

```python
engine.generate(
    "Hello",
    64,
    tokenizer=tokenizer,
    on_token=lambda token_id: print(token_id),
    cancel_event=threading.Event(),
)
```

## Quantization quality notes (measured on SmolLM-135M)

- **F32** is the accuracy reference.
- **Q8 block-64** produces coherent text close to F32 on the test prompt (for
  example F32 starts `", I'm new here and I'm trying to understand..."` while Q8
  starts `", I'm a newbie in the world of programming..."`); recommended when
  output quality matters more than speed.
- **Q4 block-64** is much faster but lossy on this 135M model: with plain
  greedy sampling it degenerates into repetition (`"\n\ngithubgithub..."`). With
  repeat penalty 1.1 (the same default Ollama uses) it produces coherent text
  (`"\nWorld and my name is World and I am a student of the University..."`).
  Q4 is a speed mode; verify quality on your model and use Q8/F32 when in doubt.

## SmolLM-135M benchmark (CPU, Apple M1, 8 GB)

Environment: Apple M1, 8 GB RAM, macOS, CPU only — Metal initialization fails
in this VM, so both runtimes ran on CPU. Ollama 0.32.3 used `smollm:135m`
(Q4_0 GGUF, 85.8 MiB, 4 threads, llama.cpp with Accelerate BLAS and Q4_0
repacked weights) with `OLLAMA_ARG_DEVICE=none LLAMA_ARG_DEVICE=none
OLLAMA_LLM_LIBRARY=cpu`. AnyNPU used `HuggingFaceTB/SmolLM-135M` safetensors
(538.1 MB F32), same prompt token id 19556 (`Hello`, raw, greedy,
`repeat_penalty=1.1`) and 32 generated tokens.

Public 30-cycle counterbalanced benchmark (same prompt, requests interleaved
cycle by cycle with alternating order; system load average ~5–6; token/s is
decode-only; raw data in
[`benchmarks/smollm-135m-m1-cpu.json`](../benchmarks/smollm-135m-m1-cpu.json)):

| Metric | AnyNPU Q4 block-64 | Ollama Q4_0 | Improvement |
|---|---|---|---|
| Paired speedup (median of per-cycle ratios) | — | — | **1.123× (+12.3%)** |
| Aggregate mean decode throughput | **441.5 tok/s** | 396.2 tok/s | **+11.5%** |
| Marginal median throughput | 473.7 tok/s | 413.5 tok/s | +14.6% |
| Best observed cycle | 551.3 tok/s | 490.6 tok/s | +12.4% |
| Paired cycles won | **22 / 30** | 8 / 30 | — |

The machine is shared and throughput is sensitive to CPU contention: per-cycle
paired ratios ranged from 0.649 to 1.876. A smaller 7-cycle run under different
load measured +3.5% median, and an earlier heavy-load run measured about −10%.
**Conclusion: AnyNPU Q4 is ~10–12% faster than Ollama/llama.cpp CPU
decode under the measured moderate-load conditions (441.5 vs 396.2 tok/s
aggregate; +12.3% paired median; 22/30 wins), with parity-to-slower possible
under heavy background contention — not a guaranteed win on every run.** It is
a fair CPU-only comparison (neither used Metal/GPU); GPU/Metal was not
measurable in this VM.

Other measured numbers on the same machine (varies with system load):

| Mode | Weight bytes (reported) | Decode throughput | Notes |
|---|---|---|---|
| AnyNPU F32 | 538.1 MB | ~29–46 tok/s | exact reference; memory-bound |
| AnyNPU Q8 block-64 | 256.3 MB (≈143 MB read/token; 113 MB embedding kept F32) | ~240–300 tok/s | coherent output |
| AnyNPU Q4 block-64 | 189.0 MB (≈76 MB read/token; 113 MB embedding kept F32) | ~441.5 tok/s aggregate mean (public 30-cycle run); previous optimized build ~242 tok/s single-thread | ~67× faster than the previous scalar F32 engine (6.57 tok/s); further NEON kernels reduced single-thread CPU time ~5% in controlled 128-token runs |
| Ollama Q4_0 | 85.8 MiB file, ~190 MiB runtime buffers | ~396.2 tok/s aggregate mean (public 30-cycle run) | llama.cpp 4 threads |

Longer generation slows down as attention grows with KV-cache length (32
tokens is faster than 128 tokens). Model load: F32 ~0.6–1.7 s; Q8/Q4 include
quantization on load (~0.9–4.8 s depending on system load); Python Hugging
Face tokenizer import takes ~6–8 s cold.

Further optimization after the first optimized Q4 build: NEON-vectorized int8
activation quantization with optional Q4 bias correction, NEON RMSNorm, fused
three-query-head attention helpers (`dot3`/`axpy3`) with KV blocks walked once
per layer instead of once per head, and in-place query/key slices in QKV
output. Controlled single-thread CPU-time measurements on 128 tokens showed
about a 5% reduction versus the previous optimized build.

Reproduce (AnyNPU):

```bash
PYTHONPATH=src python3 -m anynpu llm bench /tmp/anynpu-smollm \
  --prompt "Hello" --tokenizer auto --max-tokens 32 --runs 3 --warmup 1 \
  --quantize-q4 --repeat-penalty 1.1 --json
```

Reproduce the paired 30-cycle comparison with
`scripts/benchmark_smollm_vs_ollama.py` (see
[`benchmarks/README.md`](../benchmarks/README.md)).

Reproduce (Ollama, CPU-only in a VM without working Metal):

```bash
OLLAMA_MODELS=/tmp/anynpu-ollama-models OLLAMA_HOST=127.0.0.1:11434 \
  OLLAMA_ARG_DEVICE=none LLAMA_ARG_DEVICE=none OLLAMA_LLM_LIBRARY=cpu ollama serve
curl -s http://127.0.0.1:11434/api/generate -d \
  '{"model":"smollm:135m","prompt":"Hello","raw":true,"stream":false,
    "options":{"num_predict":16,"temperature":0,"seed":0,"repeat_penalty":1.1}}'
```

Caveats: Ollama's Q4_0 weights and tokenizer produce a different greedy
continuation; AnyNPU's Q4 block-64 is also a lossy format; comparison is about
tokens/s under identical conditions, not token-for-token quality. Ollama ran
CPU-only because Metal fails in this VM; GPU/Metal performance was not
measured for either runtime. The machine was shared and loaded (load average
3–7); results vary run to run and the best/median spread is reported above.

## PyTorch accelerator backend (`anynpu.torch_llm`)

The Rust engine above is CPU-only at 1.0.0. AnyNPU also provides a separate
PyTorch/Transformers backend, `anynpu.torch_llm.TorchLlmEngine`, selected
automatically by `anynpu llm bench` when CUDA is available (or explicitly with
`--backend torch --device cuda|mps|cpu`). It loads Hugging Face causal LMs,
runs batched decode with CUDA events / GPU utilization sampling and reports
decode-only throughput. It does not change the honest Rust feature status
(`gpu_offload_and_hybrid_execution: not_implemented` for the Rust engine).

Measured on a Google Colab Tesla T4 16 GB (SmolLM-135M, prompt `Hello`,
`max_new_tokens=32`, decode-only tokens/s):

| Backend / setting | Median tok/s | Best tok/s | Notes |
|---|---|---|---|
| AnyNPU Torch, batch 1 (single stream) | **708.84** | **717.14** | Triton int8 CUDA-graph decoder (group-64 weight-only), 100% GPU util; 5-run verification 709.15 / 713.68 |
| AnyNPU Torch, batch 1024, 32 tokens | **19,519.67** | **19,527.49** | fp16 batched path, 99.9% avg / 100% max GPU utilization, 3,255 MiB VRAM |
| AnyNPU Torch, batch 1536, 32 tokens | 19,425.83 | 19,495.58 | fp16 batched path, 99.8–100% GPU util; earlier same-day runs reached 21.5k tok/s |
| Ollama `smollm:135m` on same T4 | 521.82 | 528.93 | 30 cycles, default runtime, `num_predict=32`, all cycles 32 tokens |

**Honest comparison:** AnyNPU Torch is **1.36× faster than Ollama
single-stream** (708.84 vs 521.82 tok/s) using int8 weight-only quantization,
which is higher precision than Ollama's Q4_0; batched aggregate reaches
19,519.67 tok/s at batch 1024 (37.41× Ollama single-stream). The single-stream
Triton path is greedy and limited to 256 cache positions; other sampling
settings or longer sequences fall back to the fp16 static-cache/manual path,
and batch > 1 stays fp16. Reproduce with
`PYTHONPATH=src python -m anynpu llm bench /content/SmolLM-135M --backend torch --device cuda --prompt Hello --batch-sizes 1,8,32,64,128,256,512,1024,1536 --max-tokens 32 --runs 2 --warmup 2 --json`.
See [docs/COLAB_T4.md](COLAB_T4.md) and
[benchmarks/README.md](../benchmarks/README.md) for the full method, Ollama
comparison, raw data and charts.

## Feature status

| Feature | Status | Evidence |
|---|---|---|
| PyTorch accelerator backend (`anynpu.torch_llm`, CUDA/MPS/CPU) | `IMPLEMENTED AND VERIFIED` on Tesla T4 CUDA and CPU | Real SmolLM-135M T4 run: 708.84 tok/s single-stream (Triton int8 CUDA graph) and 19,519.67 tok/s aggregate at batch 1024 (fp16); CLI/tests cover CPU path |
| Triton int8 single-stream CUDA-graph decoder (`anynpu.torch_llm_triton`) | `IMPLEMENTED AND VERIFIED` on Tesla T4 CUDA | Greedy SmolLM-135M batch 1 708.84 tok/s vs Ollama 521.82; tokens match PyTorch int8 reference; fallback on unsupported configs |
| Transformer architecture detection (`llama`/`mistral`/`qwen2`/`smollm`) | `IMPLEMENTED AND VERIFIED` | `cargo test --workspace`; real SmolLM-135M config |
| SafeTensors F32/F16/BF16 loading, SHA-256 manifest | `IMPLEMENTED AND VERIFIED` | Rust unit tests, SmolLM-135M load |
| Llama-style prefill/decode (RMSNorm, RoPE, GQA, SwiGLU, causal mask) | `IMPLEMENTED AND VERIFIED` | Incremental decode equals full forward test; SmolLM-135M CPU generation on Apple M1 |
| Paged KV cache, refcounts, prefix caching, admission, fragmentation stats | `IMPLEMENTED AND VERIFIED` | Rust unit tests (prefix sharing, reclamation, admission rejection) |
| Continuous batching scheduler, priorities, token budget, chunked prefill, backpressure | `IMPLEMENTED AND VERIFIED` | Rust scheduler/engine tests; chunked-prefill equivalence test |
| Sampling (greedy, temperature, top-k, top-p), deterministic seed, repeat penalty | `IMPLEMENTED AND VERIFIED` | Rust sampling tests, SmolLM-135M Q4 coherence with penalty 1.1 |
| Streaming and cancellation (token callback, cancel flag) | `IMPLEMENTED AND VERIFIED` | Rust engine tests, Python C ABI callback/cancel tests |
| Q8 block-64 weights + int8 activation quantization | `IMPLEMENTED AND VERIFIED` | Rust kernel tests; coherent SmolLM-135M Q8 output |
| Q4 block-64 weights + bias-corrected int4×int8 SDOT | `IMPLEMENTED AND VERIFIED` | Rust kernel comparison tests; SmolLM-135M Q4 generation (public 30-cycle benchmark 441.5 vs Ollama 396.2 tok/s aggregate mean) |
| ARMv8.2 SDOT/NEON kernels, 4-row decode unrolling, fused QKV/gate-up, group-3 fused attention, NEON activation quantization/RMSNorm, cached RoPE, vectorized SiLU/softmax | `IMPLEMENTED AND VERIFIED` on Apple M1 aarch64 | Unit tests + measured throughput; scalar fallback elsewhere |
| Multithreaded CPU execution (persistent worker pool) | `IMPLEMENTED AND VERIFIED` | Thread-count determinism tests; scaling measured (single-thread to default 3-thread pool) |
| Byte/word JSON tokenizers | `IMPLEMENTED AND VERIFIED` | Rust tokenizer tests |
| Hugging Face BPE tokenizer in Rust | `PARTIALLY IMPLEMENTED` | Python `transformers` adapter used; Rust-native BPE absent |
| Optimized batched GEMM kernels | `PARTIALLY IMPLEMENTED` | Row×seq parallel loop; no tiled multi-token GEMM; prefill runs token-by-token |
| FlashAttention | `NOT IMPLEMENTED` | Scalar/NEON attention over paged KV; not claimed |
| Rust engine GPU/NPU offload and hybrid execution | `NOT IMPLEMENTED` | Rust `anynpu-llm` is CPU-only; PyTorch accelerator backend runs on CUDA/MPS/CPU |
| Device-resident weight management | `NOT IMPLEMENTED` | Host Vec weights |
| GPT-2 family execution | `NOT IMPLEMENTED` | Detected and rejected clearly |
| Multi-token parallel decode across concurrent sequences | `PARTIALLY IMPLEMENTED` | Scheduler batches sequences, scalar forward per sequence |

These statuses are also returned by `anynpu_rust_llm_info_json` /
`anynpu llm info`.

## Roadmap

1. Parallel/tiled attention and FlashAttention-style kernels; longer-context
   speed (128-token decode currently ~334 tok/s vs ~462 tok/s at 32 tokens).
2. Batched prefill GEMM (prefill currently processes prompt tokens one by one).
3. Higher-quality 4-bit quantization (AWQ/GPTQ-style activation-aware scaling
   or mixed Q4/Q8 layers) so Q4 stays coherent without relying on repeat penalty.
4. GPU/NPU backend behind the `anynpu-core` backend contract with honest
   capability declarations and device-resident weights.
5. Native BPE tokenizer in Rust (load `tokenizer.json` without Python).
6. GPT-2 family execution and broader architecture coverage.
7. Remove the Python mutex around long generations once C ABI handles are
   multi-client safe.
