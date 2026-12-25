# Changelog

All notable changes to AnyNPU are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions use
[Semantic Versioning](https://semver.org/).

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
