# Changelog

All notable changes to AnyNPU are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions use
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-26

### Added

- **PyTorch accelerator LLM backend (`anynpu.torch_llm`, `anynpu llm bench --backend torch|auto`)**: `TorchLlmEngine` and `benchmark_torch_generation` run Hugging Face causal LMs on CUDA/MPS/CPU with fp16/bf16/fp32 dtypes, SDPA attention, batched decode, CUDA-event timing and `nvidia-smi` GPU utilization sampling. `anynpu llm bench` auto-selects Torch CUDA when available (and Torch CPU on non-ARM x86 hosts instead of the portable Rust scalar path), falls back to Rust on ARM, and reports the Torch backend separately in `anynpu llm info`. Verified on a Colab Tesla T4: **708.84 tok/s median single-stream** / 717.14 best (5-run verification 709.15 / 713.68) with the Triton int8 CUDA-graph decoder, **1.36× faster than Ollama's 521.82 tok/s**, and **19,519.67 tok/s median aggregate** at batch 1024, 32 tokens, 99.9% avg / 100% max GPU utilization (fp16 batched path; earlier same-day runs reached 21.5k tok/s). Ollama `smollm:135m` on the same T4 measured 521.82 tok/s median / 528.93 best single-stream over 30 cycles (all cycles 32 tokens). The single-stream Triton decoder uses int8 group-64 weight-only quantization (higher precision than Ollama Q4_0), is greedy and limited to 256 cache positions; other sampling settings/sequences fall back to the fp16 path, and batched decode stays fp16. Raw data: `benchmarks/smollm-135m-t4-colab.json`; scripts: `scripts/colab_t4_benchmark.py`, `scripts/benchmark_ollama_t4.py`, `scripts/plot_t4_benchmark.py`; docs: `docs/COLAB_T4.md`, `benchmarks/README.md`.
- **Triton int8 single-stream decoder (`anynpu.torch_llm_triton`)**: fused int8 weight-only GEMV, RMSNorm/residual fusion, RoPE + static KV cache + GQA attention kernels and a CUDA-graph decode step for greedy Llama-family single-stream generation on CUDA. Used automatically by `TorchLlmEngine` for batch 1 when compiled fast paths are enabled on CUDA with fp16 weights and a compatible Llama config; falls back to the existing fp16 static-cache/manual path on unsupported configs or settings.
- **Local web console (`anynpu web`)**: stdlib-only loopback HTTP server and app shell for viewing committed Colab T4/M1 benchmark data, generating from a local model directory through the Torch or Rust LLM engine, and inspecting live backend/system status. Includes `/api/overview`, `/api/benchmarks`, `/api/generate` and `/api/bench` (live benchmark runner), input validation, engine caching, loading/empty/error/full UI states and URL-hash tab routing. The console UI adds a metric-switchable scaling chart, a searchable/sortable/paginated results table with CSV/JSON export, a keyboard-accessible model combobox with recent model suggestions, an auto-growing prompt composer, copy/download output actions, browser-local session history, backend status cards and diagnostics export. Docs: `docs/WEB.md`.
- **Local model auto-detection (`anynpu.model_discovery`, `GET /api/models`)**: the web console and desktop app scan `./models`, `~/models`, `~/Models`, `~/.anynpu/models`, the Hugging Face hub cache and extra `--models-dir` / `ANYNPU_MODELS_DIRS` roots for folders with `config.json` plus safetensors/PyTorch weights (including HF cache snapshots), pre-fill empty model fields with the default/first detected model, and expose detected models in the chat, generate and live-benchmark pickers. Scans are shallow and bounded.
- **Web console chat (`anynpu web` chat tab, `POST /api/chat`)**: multi-turn conversations through the Torch or Rust engine with per-conversation system prompt, backend, max tokens, temperature and repeat penalty; conversation sidebar (new/rename/delete), automatic titles, safe markdown-lite rendering with copy buttons and fenced code blocks, regenerate last reply, Markdown export, browser-local storage, and automatic context trimming using the model `max_position_embeddings` (tokenizer chat template when available, role-labelled fallback).
- **Desktop app (`anynpu-desktop`)**: stdlib launcher that starts the loopback web console, opens it in the browser and shows an optional tkinter control window. Adds PyInstaller packaging for macOS `.app`/`.dmg`, Windows `.exe` and Linux `.tar.gz` (`scripts/build_desktop.py`, `packaging/anynpu_desktop.spec`) and `.github/workflows/desktop.yml` to build artifacts for macOS arm64/x86_64, Windows x64/ARM64 and Linux x86_64/ARM64 with the bundled native Rust LLM library. Docs: `docs/DESKTOP.md`.
- **Versioned capability-based backend architecture (`anynpu.capabilities`, `anynpu capabilities`)**:
  - `ProviderSpec` now carries `contract_version` (1) and optional `min_ort_version`; built-in providers declare minimum ONNX Runtime versions; plugin specs are validated and loaded with error isolation plus `plugin_diagnostics()`.
  - Per-backend `BackendCapabilities` declarations (ops, tensor formats, dtypes, quantization, memory, dynamic shapes, synchronization, graph compilation/cache, separate inference/training status, validation evidence) with honest `implemented_and_verified` vs `implemented_hardware_validation_pending` labels; `zero_copy` is declared `false` everywhere.
  - `run_provider_conformance()` and `anynpu capabilities --health-check` check availability, session creation, execution and CPU parity.
- **Real execution-provider profiling (`anynpu.profiling`, `anynpu profile`)**:
  - Extended ORT session creation with profiling options; parses real traces into per-op provider attribution, graph partitions, transfer events, backend init/model run timings.
  - Execution-state classification `NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`, `UNKNOWN`; missing provider attribution reports `UNKNOWN` instead of guessing.
- **Workload-aware confidence benchmarking and tuning (`anynpu.workload`, `anynpu.bench_stats`)**:
  - `WorkloadDimensions` with model hash/architecture, backend, hardware, driver/firmware, runtime versions, batch, input/output sequence lengths, dtype, quantization, concurrency and power state; workload-aware cache keys, system fingerprint and measured-workload validation.
  - `BenchmarkResult` extended with cold start, warmup mean, repeated trials/samples, bootstrap median CI, peak memory, CPU utilization, honest nullable accelerator/transfer/energy fields, execution state and verification flag.
  - Tuning defaults to 3 trials with bootstrap 95% CI and `--min-improvement` (default 0.05); conservative selection keeps CPU unless an accelerated candidate is significantly faster; existing cache format version 1 remains readable.
- **Native Rust workspace (`rust/`, 12 crates, std-only)**:
  - `anynpu-core`, `anynpu-api`, `anynpu-cli` (`anynpu-rs`), `anynpu-device`, `anynpu-memory`, `anynpu-tensor`, `anynpu-scheduler`, `anynpu-model`, `anynpu-llm`, `anynpu-bench`, `anynpu-quant`, `anynpu-python` (C ABI with panic isolation and handles).
  - Versioned C ABI bridge `anynpu._native`; Python `MemoryManager` uses the Rust pool via C ABI with a pure-Python fallback (bounded pool, reuse/coalescing, fragmentation/utilization stats, RAII ownership, transfer tracking, synchronization).
- **Dedicated LLM runtime (`anynpu-llm`, `anynpu.llm`, `anynpu llm`)**: architecture detection (llama/mistral/qwen2/smollm; gpt2 rejected), SafeTensors F32/F16/BF16 loading, F32/Q8 block-64/Q4 block-64 linear weights, fused QKV/gate-up projections, cached RoPE tables, vectorized SiLU/softmax, ARMv8.2 SDOT kernels (including bias-corrected 4-row Q4 decode), persistent multithreaded worker pool (`--threads`, default 3 on Apple Silicon), RMSNorm/RoPE/GQA/SwiGLU forward, paged KV cache with fixed blocks/refcounts/prefix caching/worst-case admission, continuous-batching scheduler with priorities/chunked prefill/backpressure, greedy/temperature/top-k/top-p sampling with repeat penalty (`--repeat-penalty`), streaming and cancellation, honest feature report (`anynpu llm info`). Python wrapper supports local Hugging Face tokenizers via `transformers`, streaming/cancel, Q4/Q8/threads/repeat-penalty options and repeated benchmark helper.
- **Training capability separation and LoRA/QLoRA (`anynpu.training_engine`, `anynpu.lora`)**:
  - `probe_training_capabilities()` performs real gradient/optimizer/autocast probes and reports inference and training support separately (`native_accelerator_training`, `cpu_training`, `unavailable`); `anynpu train` reports these capabilities.
  - Pure-PyTorch `LoRALinear`/`QLoRALinear` with NF4 codebook, injection, merging and adapter save/load (`anynpu-lora-adapter-v1`); `train-head` now labels accelerator feature extraction vs CPU head training.
- Docs: `docs/ARCHITECTURE_AUDIT.md`, `docs/HARDWARE_MATRIX.md`, `docs/LLM_RUNTIME.md`, `docs/MEMORY.md`, `docs/PROFILING.md`, `docs/BENCHMARKING.md`, `rust/README.md`.
- Tests: Rust workspace tests (81) and Python tests for native core, capabilities/reliability, profiling, workload tuning, training capabilities/LoRA and LLM wrapper (41 new tests).

### Fixed

- **Single-stream Torch decode latency**: backends now use a Triton int8-weight CUDA-graph decoder for batch 1 on CUDA (greedy, up to 256 positions; `--compile/--no-compile`; automatic fallback to compiled static-cache/fp16 manual paths). Single-stream throughput rose from 33.32 tok/s to 708.84 tok/s median (709.15 in a 5-run verification), 1.36× faster than Ollama's 521.82 tok/s Q4_0 run on the same T4, while batch > 1 keeps the fp16 batched manual decode loop; Triton compilation, graph capture and warmup replays are excluded from timed decode.
- `anynpu llm bench` Torch backend compatibility: handles Transformers 4.x/5.x `torch_dtype` vs `dtype` and `past_key_values` vs `cache` API differences, and removes the duplicate model load in the Torch benchmark CLI path.
- `scripts/benchmark_ollama_t4.py` correctly reports the request options instead of raising `KeyError: 'options'` after measuring cycles.
- Colab T4 benchmark script now uses `TorchLlmEngine` instead of a duplicate PyTorch baseline implementation and defaults to auto dtype (fp16 on CUDA, fp32 on CPU) and peak batch sizes.
- Provider fallback in `NPUDriver.create_session` now isolates unexpected exceptions from a broken candidate provider and records the attempt instead of aborting selection.
- Plugin discovery isolates import, factory, iteration, contract-validation and duplicate-id errors into diagnostics so one broken plugin cannot crash discovery.
- `anynpu doctor` now reports plugin diagnostics and native Rust core availability.

### Changed

- LLM CPU performance on SmolLM-135M (Apple M1, CPU-only): previous scalar F32 engine 6.57 tok/s decode. The optimized Q4 block-64 engine (NEON SDOT, bias-corrected 4-row decode, NEON activation quantization/RMSNorm, group-3 fused attention, fused projections, cached RoPE, vectorized SiLU/softmax, 3-thread default worker pool) measured in the public 30-cycle counterbalanced benchmark: 441.5 tok/s aggregate mean vs Ollama `smollm:135m` Q4_0 (CPU llama.cpp, 4 threads) 396.2 tok/s — +11.5% aggregate, +12.3% paired median speedup, 22/30 paired cycles won, best 551.3 vs 490.6 tok/s. Raw data: `benchmarks/smollm-135m-m1-cpu.json`; reproduce with `scripts/benchmark_smollm_vs_ollama.py`. Shared-machine load varies results (a smaller 7-cycle run measured +3.5%, an earlier heavy-load run about −10%); Q4 is lossy and requires repeat penalty 1.1 for coherent greedy SmolLM output; GPU/Metal was not measured.
- Provider selection/benchmark reports distinguish measured values from unmeasured nullable fields and no longer imply accelerator execution from provider availability; `anynpu tune` prints an execution-attribution note pointing to `anynpu profile`.
- README documents new commands, workload-aware tuning, Rust core/LLM status and honest hardware-validation limitations.
- Bumped to 1.0.0 as the first production release. The GitHub release ships the wheel and source archive plus prebuilt desktop apps for macOS (`.dmg`, arm64 and x86_64), Windows (`.exe`, x64 and ARM64) and Linux (`.tar.gz`, x86_64 and ARM64) with checksums.

## [0.5.0] - 2026-12-25

### Added

- **Adaptive Training Engine (`anynpu.training_engine`, `anynpu train --demo --trials N`)**:
  - Device profiling (`DeviceProfile`, `probe_device_profile`): supported precisions (fp32/bf16/fp16), CUDA TF32 flags, fused/foreach/legacy AdamW probing, CPU threads, oneDNN/MKLDNN toggle, channels_last, `torch.compile`, GradScaler and pinned-memory capability.
  - Policy search (`generate_candidates`, `autotune_training`): up to N distinct policies over precision, micro-batch × gradient accumulation at a fixed effective batch, optimizer mode, CPU threads, oneDNN, TF32, fp16 reduced-precision reduction, channels_last and optional compile; deterministic candidate ordering, zero-measurement heuristic policy, baseline measurement, successive-halving screening + finalist re-measurement, time budget and 0.5% selection margin.
  - Diagnosis (`Diagnosis`): measured bottleneck classification (`compute-precision`, `optimizer-overhead`, `cpu-thread-scaling`, `step-granularity`, `cpu-kernel-library`, `matmul-tf32`, `fp16-reduction`, `memory-layout`, `kernel-fusion`, `multi-factor`, `baseline-optimal`), evidence (best ms per knob, failures) and recommendations.
  - Execution (`AcceleratedTrainer`): autocast bf16/fp16, CUDA fp16 GradScaler, gradient accumulation, gradient clipping, scheduler, non-finite loss check, checkpoint save/load with optimizer/scheduler/scaler and deterministic data-stream position restore.
  - Saved acceleration policies (`anynpu-training-policy-v1`, `save_policy`/`load_policy`/`validate_policy`) and full search reports (`anynpu-training-search-report-v1`).
  - CLI: `anynpu train --demo` now uses the engine; new `--trials`, `--search-budget`, `--trial-steps`, `--finalist-steps`, `--policy`, `--save-policy`, `--search-report`; `anynpu train --json` and text report include device acceleration capabilities.
  - Public API exports: `AcceleratedTrainer`, `TrainingPolicy`, `TrainingTask`, `DeviceProfile`, `AutoTuneReport`, `TrialResult`, `Diagnosis`, `autotune_training`, `generate_candidates`, `probe_device_profile`, `heuristic_policy`, `baseline_policy`, `save_policy`, `load_policy`.
- **Low-RAM staged ONNX execution (`anynpu.lowram`, `anynpu lowram`, `--low-memory`)**:
  - `prepare_lowram` partitions an ONNX graph at safe typed tensor boundaries into disk-backed stage models (`lowram.json` format `anynpu-lowram-plan-v1` + `stages/stage_NNN.onnx`), each containing only its own nodes and weights; skip connections and outer-scope subgraph captures are handled; stage budget configurable with `--stage-mb`, `--stage-bytes` or `--max-nodes-per-stage`.
  - `LowRAMSession` implements the ONNX Runtime session interface (`get_inputs`, `get_outputs`, `run`) over staged execution, loads stages on demand through `NPUDriver` (provider selection/fallback/caches apply per stage), releases intermediate activations after their last consumer stage, and reports memory/load statistics.
  - Bounded LRU stage cache: default one loaded stage; `--memory-budget-mb` and/or `--max-loaded-stages` cache more; first stage preloaded at session creation.
  - Automatic plan cache under `~/.anynpu/lowram/<model>-<hash>/` for `--low-memory`; plan directories auto-detected by `NPUDriver.create_session`, `AutoModel.load`, `anynpu run` and `anynpu infer`.
  - CLI: `anynpu lowram prepare`, `anynpu lowram info`, `anynpu run --low-memory`, `anynpu infer --low-memory` with `--stage-mb`, `--memory-budget-mb`, `--max-loaded-stages`; text and JSON output include low-memory stats.
  - `AutoModel(..., low_memory=True)` stages ONNX models and uses joblib `mmap_mode="r"` best-effort for scikit-learn; public exports `LowRAMPlan`, `LowRAMSession`, `LowRAMError`, `prepare_lowram`, `load_lowram_plan`, `is_lowram_plan`, `create_lowram_bundle`.
- Optional extra `lowram` (`onnx`).
- Documentation: `docs/TRAINING_ENGINE.md`, `docs/LOWRAM.md`.
- Tests: `tests/test_training_engine.py`, `tests/test_lowram.py`, CLI tests for policy save/reuse, 100-trial autotune JSON/text, low-RAM prepare/info/run/infer and error paths.

### Changed

- `DemoResult` now reports selected policy fields and nested `autotune` search details; the demo training loop uses `AcceleratedTrainer` and deterministic chunk-size-invariant batch streams.
- Bumped to 0.5.0; smoke test now exercises the Adaptive Training Engine and low-RAM staging path.

## [0.4.0] - 2026-12-25

### Added

- **Universal model interface (`AutoModel`, `anynpu infer`)** across four model families:
  - ONNX files and AnyNPU ONNX bundles through the NPU driver (NPU selection, fallback, tuning-cache preference, caches).
  - Hugging Face Transformers pipelines (local directories, bundles, or Hub repo ids) on the best PyTorch accelerator.
  - TorchScript models on the best PyTorch accelerator.
  - scikit-learn / joblib models on CPU, including `predict_proba`.
- **Portable AnyNPU model bundles** (`anynpu.json`, format `anynpu-model-bundle-v1`) with path-confinement checks and staging builds.
- **`anynpu import`** supporting local `.onnx` files, direct `.onnx` URLs, Hugging Face ONNX repos (primary model + external data + tokenizer/config companions), Hugging Face pipeline bundles, Hugging Face → ONNX export through Optimum, TorchScript bundles, TorchScript → ONNX export with static dummy shapes, and scikit-learn / joblib models.
- **ONNX bundle support throughout the core**: `run`, `bench`, `tune`, `serve`, `prepare`, `inspect` and `train-head` accept ONNX bundle directories; fingerprints hash the actual model file; server resolves bundles and tracks model changes.
- Optional extras: `hf` (transformers + huggingface-hub + torch), `sklearn` (scikit-learn + joblib).
- `scripts/smoke_test.py` end-to-end smoke test for an installed package.
- GitHub Actions CI (Ubuntu/macOS/Windows × Python 3.9/3.11/3.13 plus an optional-extras job) and tag-driven release workflow with checksums.
- Public documentation: `docs/UNIVERSAL.md`; issue templates, pull-request template, contributing guide, security policy and release guide.

### Changed

- CLI help and README document the universal model matrix and conversion paths.
- Importing a Hugging Face repo in auto mode falls back to a Transformers pipeline bundle when the repository contains no ONNX files.

## [0.3.0] - 2026-12-25

### Added

- **Persistent local NPU server (`anynpu serve`)** with warm-session LRU cache, HTTP JSON/NPZ API (`/v1/run`, `/v1/warm`, `/v1/unload`, `/v1/bench`, `/v1/tune`, `/v1/status`, `/v1/models`, public `/health`), optional bearer-token auth, model allowlist, body-size limits, model-change invalidation, serialized accelerator access and live stats.
- **Python client `anynpu.server.NPUClient`** with run/run_npz/warm/bench/tune/unload helpers.
- **Model preparation (`anynpu prepare`)**:
  - static shape fixing (`--batch-size`, `--shape`) with ONNX shape inference;
  - QDQ quantization (uint8/uint16 activations, uint8/int8 weights, per-channel) with real calibration data (`--calibration data.npz`) or synthetic calibration;
  - dynamic quantization and validation/reporting.
- Optional extra: `prepare` (`onnx`).
- **Automatic QNN EP context caching** with `--cache`: compile and embed context model on first session, reuse on later sessions, retry without context options when rejected, and remove stale/corrupt context models automatically.
- Session-config routing for `ep.context_*` provider options in addition to `session.*`.
- Documentation: `docs/SERVER.md`, `docs/PREPARE.md`; server, preparation and QNN-cache tests.

### Changed

- Bumped to 0.3.0; wheel metadata and package data verified.

## [0.2.0] - 2026-12-25

### Added

- Initial public codebase: cross-platform NPU detection (Windows/Linux/macOS/Android), provider catalog and ranking (Core ML, QNN, OpenVINO plugin + legacy, Vitis AI, NNAPI, CUDA, ROCm, DirectML, CPU), safe fallback, performance modes, provider compilation caches, parity-checked benchmarking and auto-tuning cache.
- CLI: `doctor`, `devices`, `providers`, `inspect`, `run`, `bench`, `tune`, `demo`, `tuning`.
- Accelerator-aware PyTorch training bridge (`anynpu train`) with `torch_npu`/`torch_mlu`/Habana/CUDA/XPU/MPS/DirectML/CPU discovery, built-in demo and script runner.
- Frozen-backbone linear probing (`anynpu train-head`) on any NPU provider with portable `LinearHead` files.
- Provider plugin registry via `anynpu.providers` entry points.
- Bundled offline demo models (`tiny_mlp.onnx`, `tiny_features.onnx`) and documentation.
