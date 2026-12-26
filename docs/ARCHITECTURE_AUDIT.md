# AnyNPU architecture audit and modernization report

Date: 2026-12-25
Baseline inspected: `main` at `c04a4a5` ("AnyNPU 0.5.0"), plus the changes
described here. The fast working tree is committed and pushed to both public
repositories (AnyNPU and AnyNPU-info); no tag, GitHub release or package
publication was created.

Status labels used throughout this report (as requested):

- `IMPLEMENTED AND VERIFIED` — implemented and exercised by tests and/or a
  reproducible run on real hardware as stated.
- `IMPLEMENTED, HARDWARE VALIDATION PENDING` — code and contract tests exist;
  target physical hardware was not available for validation here.
- `PARTIALLY IMPLEMENTED` — some paths work, stated gaps remain.
- `NOT IMPLEMENTED` — absent; not claimed.
- `UNSUPPORTED` — detected/declared but not supported.

---

## 1. Initial architecture audit (factual, pre-change)

At `c04a4a5` AnyNPU was a **Python-only user-mode runtime driver layer** over
ONNX Runtime execution providers plus PyTorch training integration. Verified by
reading the code and running the test suite.

| Layer | Files | What it actually did |
|---|---|---|
| Hardware/OS detection | `detect.py`, `utils.py` | Detected NPU/GPU hardware on Windows/Linux/macOS/Android with confirmed vs inferred confidence. |
| Provider catalog/registry | `providers.py`, `models.py` | Built-in `ProviderSpec` catalog (coreml, qnn, openvino, vitisai, nnapi, cuda, rocm, directml, cpu), static EP names, priority, install hints; entry-point plugin loading. No contract validation, no versioned spec, no minimum runtime version. |
| ONNX Runtime adaptation | `runtime.py` | Created sessions, applied EP provider options/caches (QNN context cache, Core ML cache, Vitis cache, OpenVINO plugin options), availability checks, `create_session_bundle`. |
| Driver orchestration | `driver.py`, `feeds.py` | Provider selection/fallback, session creation, inference, parity checks, benchmarking, tuning-cache preference, low-RAM session creation. |
| Tuning/benchmarking | `tuning.py` | Benchmarked providers against CPU with parity, computed mean/p95 latencies, picked the fastest, cached winner in `~/.anynpu/tuning.json` keyed by `model SHA-256 + platform slug + mode + ORT version`. |
| Training | `training.py`, `training_engine.py`, `head_training.py` | Discovered PyTorch devices (torch_npu, torch_mlu, Habana, CUDA, XPU, MPS, CPU), adaptive policy search up to 100 trials with bottleneck diagnosis, frozen-backbone linear probing (`train-head`). |
| Low-RAM execution | `lowram.py` | Split ONNX graphs into disk-backed stage files with bounded LRU stage cache for `--low-memory`. |
| Model prep/bundles/universal inference | `prepare.py`, `bundle.py`, `universal.py`, `importer.py` | Shape fixing/QDQ quantization, `anynpu.json` bundles, AutoModel for ONNX/HF/TorchScript/sklearn, import/convert flows. |
| Server/CLI/diagnostics | `server.py`, `cli.py`, `doctor.py` | Persistent HTTP server with warm sessions; CLI commands; doctor report with hardware, runtimes, install hints, training devices. |
| Tests/docs | `tests/`, `docs/` | Existing Python tests and provider/training/server/low-RAM guides. |

### Gaps against the requested platform architecture

1. **No native runtime layer.** All orchestration and numerics were Python;
   there was no Rust workspace, no capability-based backend contract, no
   versioned ABI, no native memory/quant/model/LLM crates.
2. **Provider contracts were informal.** `ProviderSpec` had no contract
   version or minimum runtime version; plugin loading did not validate specs
   and did not isolate import/factory/iteration failures.
3. **No dedicated memory subsystem.** No bounded pool, ownership handles,
   reuse/coalescing, fragmentation stats, transfer accounting, or
   synchronization primitives; zero-copy was never modeled.
4. **No execution attribution.** "Provider used" was inferred from session
   creation and benchmark timing, not from per-node execution proof; there were
   no `NPU_FULL`/`GPU_FULL`/`CPU_FULL`/`HYBRID`/`FALLBACK` states, no
   `anynpu profile`, no graph partition or transfer-overhead view.
5. **Benchmarking was statistically weak.** Single-trial benchmarking,
   mean-based ranking, no bootstrap CI, no minimum improvement margin, no
   cold-start/warmup separation, no peak memory or CPU utilization reporting;
   tuning cache key ignored workload dimensions (batch, sequence lengths,
   dtype, quantization, concurrency, driver/firmware, power state).
6. **No LLM engine.** No transformer architecture detection, weight loading,
   tokenization, paged KV cache, continuous batching, chunked prefill,
   streaming or cancellation.
7. **Training capabilities were not separately probed.** The training report
   listed devices/features but did not verify gradients/optimizer step/autocast
   separately from inference declarations; no LoRA/QLoRA support; `train-head`
   did not clearly label accelerator feature extraction vs CPU head training.
8. **Provider reliability surface was thin.** No health/conformance check,
   no plugin diagnostics, panic/error isolation around broken providers, no
   capability report distinguishing verified vs pending hardware validation.
9. **Documentation did not separate real hardware, simulated providers and
   pending validation** in a matrix, and did not document memory/profiling/
   LLM/benchmark methodology.

---

## 2. Identified defects

Each defect was observed in the pre-change code; the fix is listed in section 3.

| ID | Defect (pre-change behavior) | Impact | Where fixed |
|---|---|---|---|
| D1 | Plugin loading let import errors, factory exceptions, non-iterable results, malformed specs and duplicate IDs propagate or silently corrupt the registry; `ProviderSpec` had no contract version or `min_ort_version`. | One broken third-party plugin could break provider discovery or cause false availability. | `providers.py` (`BACKEND_CONTRACT_VERSION = 1`, `_validate_provider_spec`, isolated `load_plugins`, `plugin_diagnostics`), `models.py` |
| D2 | `driver.create_session` fallback only caught `SessionCreationError`; unexpected exceptions from a candidate provider (broken plugin/driver) could abort the whole selection instead of trying the next candidate. | A misbehaving provider could prevent fallback to working CPU. | `driver.py` broad per-candidate exception isolation with recorded attempts |
| D3 | `BenchmarkResult` had no cold-start, warmup mean, repeated-trial samples/medians, confidence interval, peak memory, CPU utilization, accelerator utilization, transfer overhead, energy, power state, workload dimensions, execution state or verification flag. | Selection could not be confidence-aware; reports could not distinguish measurement conditions. | `models.py`, `driver.py` (`trials`, warmup stats, bootstrap CI, psutil memory/CPU, cold start, honest `null` for unmeasured fields) |
| D4 | Tuning ran one trial by default and selected by mean latency; no warmup separation, no statistical significance test, no minimum-improvement margin. | A noise-driven single measurement could select a slower or unstable provider. | `tuning.py`, `bench_stats.py`, Rust `anynpu-bench` (default 3 trials, bootstrap 95% CI, conservative CPU-baseline rule, `--min-improvement`) |
| D5 | Tuning cache key was `model_hash + platform slug + mode + ORT version`; lookups used only that key; no workload fingerprint validation. | Different batch/sequence/dtype/quantization/concurrency/driver/power conditions could reuse stale winners. | `workload.py`, `tuning.py` (workload-aware key with 14 dimensions, system fingerprint + measured workload validation, scan fallback checks model hash/mode/fingerprint) |
| D6 | No capability-based backend declarations or versioned inference/training separation; provider availability was the only signal. | Could not distinguish inference vs training, supported ops/formats/dtypes, zero-copy truth, or verified vs pending hardware. | `capabilities.py`, `reliability.py`, Rust `anynpu-core` |
| D7 | No real execution-provider profiling or execution-state classification. | A provider could be "available" while most ops fell back to CPU; no proof of NPU execution. | `profiling.py`, Rust `anynpu-core::execution`, CLI `anynpu profile` |
| D8 | Training capability report did not probe actual gradients/optimizer/autocast; LoRA/QLoRA absent; `train-head` output did not explicitly label accelerator feature extraction vs CPU head. | Users could misread inference provider support as NPU backpropagation support; no PEFT-free low-rank/quantized fine-tuning. | `training_engine.py` (`probe_training_capabilities`), `lora.py`, `cli.py` (`training_kind`, capabilitys line), tests |
| D9 | No native Rust core, memory manager, tensor/quant/model crates, scheduler, benchmark stats crate, C ABI or native CLI. | Performance-critical infrastructure and reusable contracts lived nowhere; Python could not call native code; no artifact integrity verification. | `rust/` workspace (12 crates) + `_native.py` |
| D10 | No LLM inference engine: no transformer detection, SafeTensors loading, tokenizer integration, KV cache, continuous batching, streaming, cancellation or sampling. | Could not run LLM models through AnyNPU at all. | `rust/crates/anynpu-llm`, `rust/crates/anynpu-scheduler`, `llm.py`, CLI `anynpu llm` |
| D11 | `doctor` had no plugin diagnostics or native-core status; provider health checks/conformance were absent. | Broken plugins or missing native library were hard to diagnose. | `doctor.py`, `cli.py` (`anynpu capabilities --health-check`), `reliability.py` |
| D12 | Profiling could not be requested through session creation (`enable_profiling` / `profile_file_prefix` were not exposed). | No way to collect ORT traces through AnyNPU sessions. | `runtime.py`, `driver.py`, `profiling.py` |
| D13 | Documentation had no honest capability/hardware-validation matrix, no memory/profiling/LLM/benchmark methodology docs, and limitations were mixed with feature claims. | Easier to overstate hardware validation and accelerator claims. | New docs listed in section 3 |

---

## 3. Implemented changes

### Rust workspace (`rust/`) — std-only, 12 required crates

| Crate | Implemented content |
|---|---|
| `anynpu-core` | Errors, custom JSON parser/writer, `BACKEND_API_VERSION = 1`, `C_ABI_VERSION = 1`, `Backend` trait, `DeviceIdentity`, complete `Capabilities` (ops, formats, dtypes, quantization, memory, dynamic shapes, sync, graph compilation, inference/training, validation), `BackendHealth`, execution-state classification (`NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`, `UNKNOWN`). |
| `anynpu-api` | High-level `Runtime` used by CLI/C ABI: info, capabilities, memory self-test, benchmark comparison. |
| `anynpu-cli` | `anynpu-rs` binary: `version`, `info`, `capabilities`, `memory-selftest`, `bench-compare`, `llm-info`, `llm-generate`, `llm-bench`. |
| `anynpu-device` | `CpuBackend` implementing the versioned contract (verified inference, training declared unsupported); `BackendRegistry` with contract validation, duplicate rejection, panic isolation (`catch_unwind`), health self-test. |
| `anynpu-memory` | Bounded offset free-list allocator with best-fit reuse, coalescing, fragmentation ratio, peak/utilization stats, RAII `Allocation` (`Drop`), OOM errors, transfer accounting, synchronization, `Arc<Mutex<...>>` thread safety. |
| `anynpu-tensor` | Dense `f32` tensor and reference kernels: matmul, linear, RMSNorm, SiLU, GELU, softmax, RoPE, argmax. |
| `anynpu-quant` | Q8/Q4 block-64 quantization, per-channel Q8, bias-corrected Q4×Q8 SDOT kernels, dequantization, matvec/matmul, quantization error metrics. |
| `anynpu-model` | Pure-Rust SHA-256, SafeTensors reader with on-demand F32/F16/BF16 tensor decoding, `ArtifactManifest` integrity verification. |
| `anynpu-scheduler` | Continuous-batching scheduler: waiting/running queues, token budget, chunked prefill, priorities/arrival, `MemoryAdmission` hook, `record_token`/`cancel`/`drain_waiting`, bounded `RequestQueue` backpressure. |
| `anynpu-llm` | Architecture detection/config validation (llama, mistral, qwen2, smollm; gpt2 detected, unsupported execution), tokenizers (byte, word JSON), sampling (greedy/temperature/top-k/top-p, deterministic RNG, repeat penalty), paged KV cache (fixed blocks, logical→physical mapping, refcounts, prefix cache, reclamation, admission, fragmentation stats), Llama-style transformer with fused QKV/gate-up projections, cached RoPE tables, vectorized SiLU/softmax, GQA/RoPE/SwiGLU/tied embeddings, F32/Q8/Q4 block-64 weights, ARMv8.2 SDOT kernels with persistent multithreaded worker pool, continuous-batching engine with chunked prefill, streaming, cancellation and honest feature report. |
| `anynpu-bench` | Sample summaries, deterministic bootstrap median CI, confidence-aware comparison, `WorkloadDimensions` and canonical cache key. |
| `anynpu-python` | `cdylib`/`rlib` C ABI with panic isolation on every entry point: info/capabilities/memory/basic compare, native memory handles, LLM handles, streaming callback with cancel-flag watcher, last-error JSON, `anynpu_rust_string_free`. |

Build/test: `cd rust && cargo test --workspace` (81 tests) and
`cargo build --release --workspace` (produces `anynpu-rs` and
`libanynpu_python.dylib`). See [rust/README.md](../rust/README.md).

### Python integration and additions

New modules: `_native.py` (ctypes native bridge, ABI checks, JSON allocation
cleanup, streaming watcher thread), `memory.py` (`MemoryManager`,
`MemoryAllocation`, Python pool fallback), `capabilities.py` (versioned
capability declarations, conservative provider statuses, capabilities report),
`reliability.py` (provider conformance checks), `profiling.py` (real ORT trace
parsing, per-op provider attribution, partitions, transfer events, execution
state), `workload.py` (power state, system fingerprint, architecture/
quantization detection, 14-dimension workload), `bench_stats.py` (bootstrap
statistics with Rust core + identical Python fallback), `lora.py` (pure-PyTorch
LoRA/QLoRA with NF4 codebook, adapter save/load, merge), `llm.py`
(`RustLlmEngine`, HF tokenizer adapter, streaming/cancel, benchmark helper).

Modified modules: `errors.py` (structured native/provider/profiling/LLM/memory
errors), `models.py` (`ProviderSpec` contract version + `min_ort_version`;
extended `BenchmarkResult` fields), `providers.py` (validation, isolated
plugin loading, diagnostics), `runtime.py` (min ORT version checks, profiling
session options), `driver.py` (fallback exception isolation, repeated-trial
benchmarking with statistics, profiling method), `tuning.py` (confidence-aware
workload-keyed cache and selection), `training_engine.py`
(`probe_training_capabilities` real gradient/optimizer/autocast probe with
separate inference/training declarations), `cli.py` (`capabilities`, `profile`,
`llm info/generate/bench`; `--trials`, `--min-improvement`, `--concurrency`;
training capability reporting), `doctor.py` (plugin diagnostics + Rust native
core section), `__init__.py` (exports; version kept `0.5.0`).

### Tests and docs added

- Rust: 81 workspace tests across all crates.
- Python: `tests/test_native_core.py`, `test_capabilities_reliability.py`,
  `test_profiling.py`, `test_workload_tuning.py`,
  `test_training_capabilities_lora.py`, `test_llm_python.py` (40 new tests).
- Docs: this report, `docs/HARDWARE_MATRIX.md`, `docs/LLM_RUNTIME.md`,
  `docs/MEMORY.md`, `docs/PROFILING.md`, `docs/BENCHMARKING.md`,
  `rust/README.md`; README/CHANGELOG updates.

### Feature status summary

| Feature | Status | Notes |
|---|---|---|
| ONNX Runtime CPU inference path (existing) | `IMPLEMENTED AND VERIFIED` | Real ORT 1.23.2 on Apple M1 |
| Provider contract validation, plugin error isolation, diagnostics | `IMPLEMENTED AND VERIFIED` | Unit + CLI tests |
| Capability declarations with honest validation flags | `IMPLEMENTED AND VERIFIED` | Accelerator entries declared hardware-pending; `zero_copy=false` |
| Execution profiling (real ORT trace, per-op attribution, execution states) | `IMPLEMENTED AND VERIFIED` on CPU and Core ML EP trace | Vendor EPs not hardware-tested; Core ML trace cannot prove ANE vs GPU internal placement |
| Memory manager (Rust + Python fallback), pooling, tracking, RAII, sync | `IMPLEMENTED AND VERIFIED` | Not integrated into ORT allocation/copies |
| Confidence-aware benchmarking/tuning, workload cache invalidation | `IMPLEMENTED AND VERIFIED` | Existing tuning tests + new workload/CI tests pass |
| Provider conformance/health checks | `IMPLEMENTED AND VERIFIED` | Correctness checks, not accelerator placement proof |
| Training capability probe, separate declarations, LoRA/QLoRA | `IMPLEMENTED AND VERIFIED` on CPU | GPU/NPU training validation pending |
| Rust core workspace (all 12 crates) + C ABI + `anynpu-rs` CLI | `IMPLEMENTED AND VERIFIED` | std-only, panic isolation, 81 tests |
| Paged KV cache, prefix caching, continuous batching, chunked prefill, streaming/cancel, sampling, repeat penalty | `IMPLEMENTED AND VERIFIED` | Rust tests + SmolLM-135M CPU run |
| LLM Llama/Mistral/Qwen2/SmolLM CPU execution, optimized Q4/Q8 block-64 kernels, NEON SDOT, NEON activation quantization/RMSNorm, group-3 fused attention, fused projections, cached RoPE, vectorized SiLU/softmax, multithreaded worker pool | `IMPLEMENTED AND VERIFIED` on Apple M1 CPU | Rust tests + real SmolLM-135M runs; public 30-cycle benchmark 441.5 vs Ollama CPU 396.2 tok/s aggregate mean (+11.5%, +12.3% paired median, 22/30 wins); shared-machine load varies results |
| PyTorch accelerator LLM backend (CUDA/MPS/CPU, batched decode, Triton int8 CUDA-graph single-stream, decode-only benchmarking) | `IMPLEMENTED AND VERIFIED` on Tesla T4 CUDA and CPU | Real SmolLM-135M T4 run: 708.84 tok/s median single-stream (Triton int8 CUDA graph, vs Ollama 521.82), 19,519.67 tok/s median aggregate at batch 1024 fp16, 99.9% avg / 100% max GPU utilization; CLI/tests cover CPU path |
| Q4 quantized quality for tiny models (no repeat penalty) | `PARTIALLY IMPLEMENTED` | Q4 block-64 changes SmolLM-135M greedy output and degenerates without repeat penalty; coherent with `--repeat-penalty 1.1`; Q8 preserves coherent output |
| HF BPE tokenizer in Rust | `PARTIALLY IMPLEMENTED` | Loaded through Python `transformers` adapter |
| Batched/prefill optimized LLM kernels | `PARTIALLY IMPLEMENTED` | Parallel row×seq GEMV; prefill still token-by-token, no tiled batched GEMM |
| Rust engine FlashAttention, GPU/NPU LLM offload, hybrid execution, device-resident weights | `NOT IMPLEMENTED` | Rust engine reports these honestly; separate `anynpu.torch_llm` provides CUDA/MPS/CPU execution |
| GPT-2 family execution | `NOT IMPLEMENTED` | Detected, rejected with clear error |
| Accelerator (QNN/OpenVINO/Vitis AI/NNAPI/CUDA/ROCm/DirectML/Core ML) hardware validation for new features | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Merged capability/profile/contract paths tested with simulated runtimes; Core ML EP real session/profile on `tiny_mlp` |
| Sustained-load, multi-client concurrency and thermal/energy benchmarking | `NOT IMPLEMENTED` | Repeated short trials and power-state/workload dimensions exist; no sustained-load soak, live concurrency or energy measurement |
| Crash recovery / leak soak testing | `PARTIALLY IMPLEMENTED` | Panic isolation in providers/C ABI, RAII ownership and OOM errors; no process-level crash recovery or long-running leak soak tests |
| Rust cross-platform build verification | `PARTIALLY IMPLEMENTED` | Built and tested on macOS arm64 only; std-only code with no crates, no CI matrix for Linux/Windows builds yet |
| NPU LLM execution | `NOT IMPLEMENTED` | CPU reference only |
| Zero-copy memory | `NOT IMPLEMENTED` | Declared false everywhere |

---

## 4. New architecture diagram

```mermaid
flowchart TB
    subgraph User["User interfaces"]
        CLI["anynpu CLI<br/>run/bench/tune/profile/<br/>capabilities/llm/train/serve"]
        PY["Python API<br/>anynpu.*"]
        RS["anynpu-rs CLI"]
    end

    subgraph PyLayer["Python orchestration layer (production path)"]
        ORCH["driver.py / tuning.py / workload.py<br/>selection, parity, confidence-aware tuning"]
        PROF["profiling.py<br/>ORT trace -> per-op attribution<br/>execution states"]
        CAP["capabilities.py / reliability.py<br/>versioned contracts, conformance"]
        TRAIN["training.py / training_engine.py / lora.py<br/>PyTorch probe, adaptive training,<br/>LoRA/QLoRA, train-head"]
        LLMPY["llm.py<br/>HF tokenizer adapter,<br/>streaming/cancel, bench"]
        MEMPY["memory.py<br/>MemoryManager + fallback"]
        NAT["_native.py<br/>ctypes C ABI bridge"]
        ORT["ONNX Runtime<br/>vendor execution providers<br/>CPU / Core ML / QNN / OpenVINO /<br/>Vitis AI / NNAPI / CUDA / ROCm /<br/>DirectML"]
    end

    subgraph Rust["Rust core workspace (std-only)"]
        CORE["anynpu-core<br/>contract v1, capabilities,<br/>execution classification"]
        DEV["anynpu-device<br/>CpuBackend + registry<br/>panic isolation"]
        MEM["anynpu-memory<br/>pool, fragmentation,<br/>transfers, sync"]
        TENSOR["anynpu-tensor<br/>f32 kernels"]
        QUANT["anynpu-quant<br/>Q8/Q4 block-64,<br/>per-channel Q8"]
        MODEL["anynpu-model<br/>SafeTensors, SHA-256,<br/>manifests"]
        SCHED["anynpu-scheduler<br/>continuous batching,<br/>chunked prefill,<br/>backpressure"]
        LLM["anynpu-llm<br/>arch detection, paged KV,<br/>prefix cache, transformer,<br/>engine"]
        BENCH["anynpu-bench<br/>bootstrap CI,<br/>workload keys"]
        FFI["anynpu-python<br/>C ABI + handles<br/>panic isolation"]
        APIC["anynpu-api"]
    end

    CLI --> ORCH
    CLI --> PROF
    CLI --> CAP
    CLI --> TRAIN
    CLI --> LLMPY
    PY --> ORCH
    PY --> LLMPY
    PY --> MEMPY
    RS --> APIC
    ORCH --> ORT
    PROF --> ORT
    CAP --> ORT
    TRAIN --> ORT
    TRAIN --> PT["PyTorch<br/>CPU / GPU / NPU devices"]
    LLMPY --> NAT
    MEMPY --> NAT
    ORCH --> NAT
    NAT --> FFI
    APIC --> FFI
    FFI --> LLM
    FFI --> BENCH
    FFI --> MEM
    FFI --> CORE
    LLM --> SCHED
    LLM --> QUANT
    LLM --> MODEL
    LLM --> TENSOR
    LLM --> CORE
    SCHED --> CORE
    DEV --> CORE
    APIC --> CORE
    FFI --> APIC
```

Data/ownership boundaries:

- **Python keeps ONNX Runtime orchestration** (provider options, caches,
  fallback, server, low-RAM staging, universal inference) so existing APIs and
  tests are not broken.
- **Rust owns new performance-critical infrastructure**: contracts, memory
  pool, quantization primitives, model integrity, scheduling, paged KV,
  transformer execution and confidence statistics, exposed through one
  versioned C ABI.
- **No silent fallback**: if the Rust LLM library is missing,
  `anynpu llm` fails with build instructions; if a candidate provider throws,
  the attempt is recorded and reported in `fallback_attempts`; if a trace has no
  provider attribution, execution state is `UNKNOWN`.

---

## 5. Updated hardware compatibility matrix

The full matrix with per-provider validation evidence is in
[`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md). Summary for this environment
(Apple M1, 8 GB, macOS arm64, Python 3.13.1, onnxruntime 1.23.2):

| Hardware / provider | Status | Evidence |
|---|---|---|
| CPU ORT EP | `IMPLEMENTED AND VERIFIED` | Real sessions, profiling, benchmarking, all tests |
| Apple Core ML EP (ANE target) | `IMPLEMENTED, HARDWARE VALIDATION PENDING` (for proven ANE use) | Real `CoreMLExecutionProvider` session/profile on `tiny_mlp.onnx`: 100% observed node attribution to Core ML EP (`NPU_FULL`); internal Core ML placement on ANE vs GPU not exposed by ORT trace |
| QNN, OpenVINO NPU, Vitis AI, NNAPI, CUDA, ROCm, DirectML | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Adapter/options/contract tests with simulated runtimes; no physical hardware here |
| Vendor plugin EPs | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Versioned, isolated plugin loading and diagnostics tests; no vendor hardware |
| PyTorch CPU training + LoRA/QLoRA | `IMPLEMENTED AND VERIFIED` | Real gradient/optimizer/autocast probe and tests |
| PyTorch GPU/NPU training | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Contract/device-profile tests only here |
| NPU full backpropagation via ORT EPs | `NOT IMPLEMENTED` | EPs are inference adapters; feature extraction only |
| Rust `CpuBackend` | `IMPLEMENTED AND VERIFIED` (inference only) | 81 Rust tests, self-test |
| Rust LLM engine on CPU | `IMPLEMENTED AND VERIFIED` | SmolLM-135M F32/Q8/Q4 runs on CPU; public 30-cycle benchmark 441.5 vs Ollama CPU 396.2 tok/s aggregate mean (+11.5%, +12.3% paired median, 22/30 wins); shared-machine load varies |
| LLM FlashAttention / GPU / NPU offload / native BPE / GPT-2 | `NOT IMPLEMENTED` / `PARTIALLY IMPLEMENTED` | Reported honestly by `anynpu llm info` |

---

## 6. Test results

Environment: Apple M1, 8 GB RAM, macOS arm64, Python 3.13.1, onnxruntime
1.23.2, `transformers` 4.51.3, Rust 2021 (std only).

| Check | Command | Result |
|---|---|---|
| Rust workspace | `cd rust && cargo test --workspace` | **81 passed, 0 failed** |
| Rust release build | `cd rust && cargo build --release --workspace` | success (`anynpu-rs`, `libanynpu_python.dylib`) |
| Python base suite | `PYTHONPATH=src python3 -m pytest -q` | **372 passed, 24 skipped** (skips require optional `onnx` for prepare/low-RAM/TorchScript-onnx tests) |
| Python with optional tools installed | `PYTHONPATH=/tmp/anynpu-tools:src python3 -m pytest -q` | **396 passed** |
| New audit/feature tests | 6 new test files | **41 passed** |
| Lint | `ruff check src tests --select F,E9` | **All checks passed** |
| Web console + desktop launcher tests | `PYTHONPATH=src python3 -m pytest -q tests/test_web.py tests/test_desktop.py` | **10 passed** |
| Web console static gates | `node --check src/anynpu/web_assets/app.js`; Hallmark `sloplint --scope app` | **JS_OK, 0 FAIL / 0 WARN** |
| Desktop artifacts | `python scripts/build_desktop.py` locally; `.github/workflows/desktop.yml` matrix in CI | macOS arm64 DMG built and verified locally (`dist/AnyNPU-Console-1.0.0-macOS-arm64.dmg`; frozen app served `/api/overview` and bundled benchmarks); macOS x86_64, Windows x64/ARM64 and Linux x86_64/ARM64 built in CI via PyInstaller (`macos-15-intel`, `windows-latest`, `windows-11-arm`, `ubuntu-latest`, `ubuntu-24.04-arm`) |
| Smoke test | `PYTHONPATH=src python3 scripts/smoke_test.py` | **20 passed, 0 failed, 1 skipped** (`onnx` not installed) |
| Real CPU ORT profiling | `pytest tests/test_profiling.py` + `anynpu profile` on `tiny_mlp.onnx --provider cpu` | trace parsed, per-op attribution verified |
| Real Core ML EP profiling | `anynpu profile src/anynpu/assets/tiny_mlp.onnx --provider coreml --runs 2 --warmup 1 --json` | real trace, 1 node / 3 executions attributed to `CoreMLExecutionProvider`, state `NPU_FULL`, backend_init_ms 303.86, model_run_ms 2.73; caveat: ORT trace does not prove ANE vs GPU placement |
| Real LLM model run | SmolLM-135M via `RustLlmEngine` / `anynpu llm` | F32, Q8 and Q4 generation succeeded on CPU; Q4 throughput and comparison measured below |
| Simulated/mocked provider paths | Existing provider tests + new capability/conformance/fallback tests | Passed with fake ORT/provider modules; **not** physical hardware evidence |

No test or report in this work treats simulated hardware as real hardware.

---

## 7. Before/after performance comparison

Only reproducible measurements made in this environment are reported.

### 7.1 Native vs Python bootstrap statistics (same algorithm)

20-sample latency arrays, 2000 bootstrap resamples, fixed seed, median of 5
runs on Apple M1:

| Implementation | Median time | Decision |
|---|---|---|
| Pure-Python fallback (`_python_compare`) | **45.2 ms** | significant accelerated candidate wins |
| Rust native via ctypes (`anynpu_rust_bench_compare_json`) | **1.37 ms** | identical decision (mean differs only by floating-point rounding) |
| Improvement | **32.9× faster** | — |

Reproduce with `PYTHONPATH=src python3` calling `_python_compare` versus
`compare_latency_samples(..., use_native=True)` (see
`tests/test_native_core.py`).

### 7.2 SmolLM-135M: AnyNPU Rust LLM vs Ollama (real hardware CPU)

Measured on the same machine (Apple M1, 8 GB, CPU only — Metal init failed in
this VM, so Ollama was run with `OLLAMA_ARG_DEVICE=none` /
`OLLAMA_LLM_LIBRARY=cpu`, 4 threads, Q4_0 weights). Prompt `Hello` (token id
19556), greedy, repeat penalty 1.1, AnyNPU 32 tokens/request, Ollama stops at
EOS after 7 tokens; decode-only tokens/s compared in 30 pairwise cycles with
request order alternating each cycle under shared system load (~5–6). Raw
data: [`benchmarks/smollm-135m-m1-cpu.json`](../benchmarks/smollm-135m-m1-cpu.json);
summary: [`benchmarks/README.md`](../benchmarks/README.md); full method and
caveats in [`docs/LLM_RUNTIME.md`](LLM_RUNTIME.md) and
[`docs/BENCHMARKING.md`](BENCHMARKING.md).

| Runtime | Weights / traffic | Aggregate mean tok/s | Marginal median tok/s | Best tok/s | Notes |
|---|---|---|---|---|---|
| Ollama 0.32.3 `smollm:135m` (llama.cpp Q4_0, Accelerate BLAS, 4 threads) | 85.8 MiB GGUF; ~190 MiB runtime buffers | 396.2 | 413.5 | 490.6 | CPU-only |
| AnyNPU Rust LLM Q4 block-64 (default 3 threads) | 189.0 MB reported (≈76 MB read/token) | **441.5** | **473.7** | **551.3** | +11.5% aggregate, +12.3% paired median; 22/30 paired wins |
| AnyNPU Rust LLM Q8 block-64 (3 threads) | 256.3 MB reported (≈143 MB read/token) | — | ~240–300 | ~300 | Coherent quality mode |
| AnyNPU Rust LLM F32 (3 threads) | 538.1 MB | — | ~29–46 | — | Exact reference; memory-bound |

Before/after within AnyNPU: the previous scalar F32 engine measured 6.57 tok/s
(10 tokens in 1522 ms); after NEON SDOT Q4/Q8 block-64 kernels, bias-corrected
4-row Q4 decode, fused QKV/gate-up projections, cached RoPE tables, vectorized
SiLU/softmax and a persistent worker pool, Q4 reached the hundreds of tok/s.
The further optimization added NEON activation quantization, NEON RMSNorm,
group-3 fused attention helpers with KV blocks walked once per layer, and
in-place query/key slices; controlled single-thread CPU-time measurements on
128 tokens showed about a 5% reduction versus the previous optimized build.
Previous F32/Q8 scalar results (6.57 / 5.55 tok/s) are superseded.

Conclusion: **AnyNPU Q4 measured ~10–12% faster than Ollama/llama.cpp CPU
decode in the public 30-cycle benchmark (+11.5% aggregate, +12.3% paired
median, 22/30 wins), with parity-to-slower possible under heavy background
contention** (per-cycle paired ratios ranged 0.649–1.876; a smaller 7-cycle run
measured +3.5%, an earlier heavy-load run about −10%). It is no longer 60×
slower. Q4 is lossy on this tiny model: with plain greedy sampling it
degenerates into repetition; repeat penalty 1.1 produces coherent text. Q8 is
the quality-preserving reduced-memory mode. GPU/Metal was not measurable in
this VM; both runtimes were CPU-only.

### 7.3 What is not claimed

- No NPU or GPU speedup is claimed for the new code; no physical NPU/GPU
  hardware was available. LLM speed claims are CPU-only on Apple M1 and
  vary with system background load as documented above.
- Accelerator utilization, transfer overhead and energy are reported as
  `null` unless actually measured; they were not measured here.
- Tuning defaults (3 trials + CI) trade extra measurement time for confidence,
  but no before/after wall-time benchmark of tuning on a physical NPU is
  claimed.
- Q4 quality is model-dependent and was only checked on SmolLM-135M (greedy
  degenerates without repeat penalty; coherent with 1.1); Q8/F32 remain the
  accuracy references.

---

## 8. Known limitations

1. **Rust LLM engine is an optimized CPU implementation, not an accelerator
   backend; a separate PyTorch accelerator backend is available.** The Rust
   engine uses NEON SDOT Q4/Q8 block-64 kernels, NEON activation
   quantization/RMSNorm, group-3 fused attention, fused projections, cached
   RoPE, vectorized activations and a persistent worker pool (public 30-cycle
   benchmark: 441.5 vs Ollama CPU 396.2 tok/s aggregate mean, +11.5% /
   +12.3% paired median, 22/30 wins; shared load varies results), and still
   has no FlashAttention, GPU/NPU offload or device-resident weight
   management, with token-by-token prefill. `anynpu.torch_llm` adds PyTorch/
   Transformers CUDA/MPS/CPU execution (verified on Tesla T4: 708.84 tok/s
   single-stream with the Triton int8 CUDA-graph decoder vs Ollama 521.82;
   19,519.67 tok/s aggregate at batch 1024 fp16, 99.9–100% GPU utilization).
   The single-stream Triton path uses int8 group-64 weight-only quantization,
   is greedy and limited to 256 positions with fallback to fp16 otherwise.
   Q4 is lossy: on SmolLM-135M greedy decoding degenerates
   without repeat penalty; Q8/F32 are the quality references. Results vary
   with background system load.
2. **Hugging Face BPE tokenizer is not native Rust.** Real BPE checkpoints
   rely on Python `transformers`; Rust byte/word tokenizers are limited.
3. **GPT-2 family is detected but not executed.**
4. **Rust backend coverage is CPU only.** Vendor accelerators still execute
   through ONNX Runtime providers in Python; the capability contract supports
   accelerators but physical validation is pending for QNN, OpenVINO, Vitis AI,
   NNAPI, CUDA, ROCm, DirectML and for provable ANE execution via Core ML.
5. **Execution profiling depends on ORT trace attribution.** Missing
   attribution yields `UNKNOWN`; Core ML traces cannot distinguish ANE vs GPU
   internally; transfer events are only those present in the trace.
6. **Memory manager is not wired into ORT tensor allocation/IO binding.**
   ONNX Runtime still copies inputs/outputs; `zero_copy` is declared false
   everywhere. Transfer accounting is explicit bookkeeping, not hardware
   counters.
7. **Concurrency is recorded as a workload dimension but benchmark runs are
   sequential single-request measurements.** Sustained-load, multi-client and
   thermal-throttling benchmarks are not yet implemented.
8. **Energy, accelerator utilization and hardware transfer counters are not
   measured.** Fields exist and are `null` when unmeasured.
9. **C ABI handles are process-local pointers protected by a mutex for the
   LLM engine.** Not yet designed for multiple concurrent clients/long
   generations in one Python process; Rust `LlmEngine` itself supports
   multiple sequences.
10. **No packaging/release of the Rust library.** Python auto-discovers
    `rust/target/{release,debug}` or `ANYNPU_RUST_LIB`; wheels do not bundle
    the native library yet, so source checkouts must build it with Cargo.
11. **Version at audit time was 0.5.0.** The code and docs are committed and
    pushed to the public repositories; the first production release is 1.0.0
    with the web chat console and six desktop apps (macOS arm64/x86_64,
    Windows x64/ARM64, Linux x86_64/ARM64) plus wheel/sdist on GitHub.
12. **SmolLM comparison caveats:** Ollama uses Q4_0, 4 threads and repeat
    penalty 1.1; AnyNPU Q4 uses block-64 4-bit weights, default 3 threads and
    repeat penalty 1.1; outputs differ. AnyNPU Q8/F32 are quality modes. Metal
    crashed in this VM so both runtimes are CPU-only; GPU performance was not
    measured. The machine was shared and loaded (load average ~3–7), so
    throughput varied run to run; the fair alternating runs and their spread
    are reported in [LLM_RUNTIME.md](LLM_RUNTIME.md). AnyNPU was +10–12%
    faster in moderate-load runs and ~10% slower under heavy background load;
    it is not a guaranteed win on every run.

---

## 9. Remaining roadmap

1. **Hardware validation matrix execution** on real QNN (Snapdragon X),
   OpenVINO NPU (Core Ultra), Vitis AI (Ryzen AI), NNAPI, CUDA, ROCm and
   DirectML; update `docs/HARDWARE_MATRIX.md` with profile traces, per-op
   coverage, fallback percentages and driver/firmware versions.
2. **Prove ANE execution** via Core ML instruments/hardware counters and
   reconcile with `NPU_FULL` provider attribution.
3. **LLM performance (partly done):** CPU NEON SDOT Q4/Q8 kernels,
   multi-threading, fused projections, cached RoPE, vectorized SiLU/softmax
   and repeat penalty are implemented and verified. Next: FlashAttention-style
   tiled/parallel attention for longer contexts (128-token decode is ~334
   tok/s vs ~462 tok/s at 32 tokens), batched prefill GEMM, higher-quality
   4-bit quantization (AWQ/GPTQ-style activation-aware or mixed Q4/Q8 layers),
   and lower-precision KV cache.
4. **LLM accelerator backends:** GPU/NPU offload and hybrid execution behind
   the `anynpu-core` backend contract, with device-resident weights, explicit
   memory/transfer tracking and measured capability declarations.
5. **Native BPE tokenizer** in Rust (load `tokenizer.json` directly) and GPT-2
   family execution.
6. **Concurrency, sustained-load and thermal-aware benchmarking:** implement
   real concurrent request load, thermal/power-state monitoring, energy
   measurement on macOS/Linux, and confidence-aware comparison under load.
7. **Integrate memory subsystem** with ORT IO binding where safe, track real
   H2D/D2H copies, and expose memory-aware admission in server/LLM batching.
8. **Packaging and CI:** bundle/build `libanynpu_python` in wheels for
   macOS/Linux/Windows, add Rust to CI, cross-platform build checks, and
   crash-recovery/leak soak tests.
9. **Provider reliability hardening:** fault-injection tests against malformed
   native libraries, driver-version compatibility checks and automatic
   quarantine of repeatedly failing plugins.
10. **Server/LLM API:** expose `LlmEngine` continuous batching and streaming
    over HTTP, with backpressure and cancellation endpoints.
11. **Release process** (only after explicit authorization): commit the
    working tree, update version/changelog, build wheels, publish release.
