# Changelog

All notable changes to AnyNPU are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions use
[Semantic Versioning](https://semver.org/).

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
