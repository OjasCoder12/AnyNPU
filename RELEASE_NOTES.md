# AnyNPU 0.4.0

**A cross-platform NPU runtime driver and universal model runtime: faster ONNX inference on NPU execution providers, auto-tuning, quantization, warm-session serving, accelerator-aware training, and one inference interface across ONNX, Hugging Face, TorchScript and scikit-learn models.**

## Highlights

- **NPU driver across runtimes**
  - Detects NPUs on Windows, Linux, macOS and Android: Qualcomm Hexagon, Intel AI Boost, AMD Ryzen AI, Apple Neural Engine, Huawei Ascend, Hailo, Rockchip RKNN and generic PCI/accelerator devices.
  - Configures and ranks ONNX Runtime execution providers: QNN (Qualcomm), OpenVINO (plugin EP and legacy, Intel), Vitis AI (AMD), Core ML (Apple), NNAPI (Android), plus CUDA, ROCm, DirectML and CPU fallbacks.
  - Safe fallback chain with recorded attempts, `--strict-npu` / `--no-fallback` controls, and provider-specific latency/throughput/efficiency modes.
  - Compilation caches for Core ML, OpenVINO, Vitis AI and QNN (automatic EP context model generation/reuse with self-healing on stale files).

- **Measure, don't guess**
  - `anynpu bench` compares every usable provider against the CPU reference and reports latency, speedups and numerical parity.
  - `anynpu tune` selects the fastest provider whose outputs pass `--atol/--rtol`, then caches the winner per model, machine and mode.
  - `anynpu run` uses the tuning winner, falls back safely, and reports exactly which provider ran.

- **Model preparation**
  - `anynpu prepare` fixes dynamic shapes (`--batch-size`, `--shape`) and quantizes models: QDQ with uint8/uint16 activations, uint8/int8 weights, per-channel option, real `.npz` calibration data or synthetic calibration; plus weight-only dynamic quantization.
  - Validated with real ONNX Runtime on bundled test models.

- **Persistent local NPU server**
  - `anynpu serve` keeps compiled sessions warm in memory and exposes JSON/NPZ HTTP endpoints: `/v1/run`, `/v1/warm`, `/v1/unload`, `/v1/bench`, `/v1/tune`, `/v1/status`, `/v1/models`, public `/health`.
  - Optional bearer-token auth (`ANYNPU_SERVER_TOKEN`), loopback default, model allowlist, body-size limit, LRU session cache, automatic invalidation when a model file changes, serialized accelerator access and live stats.
  - `anynpu.server.NPUClient` for Python; any language can call the HTTP API.

- **Universal models and portable bundles**
  - `anynpu import` builds portable `.anynpu` bundles from local ONNX files, `.onnx` URLs, Hugging Face ONNX repos (model + external data + tokenizer/config companions), Hugging Face pipeline directories/repos, TorchScript (`--format onnx --input-shape ...` export), and scikit-learn/joblib models.
  - ONNX bundles work directly with `run`, `bench`, `tune`, `serve`, `prepare`, `inspect` and `train-head`.
  - `anynpu infer` / `AutoModel` run ONNX and ONNX bundles on the NPU driver, Hugging Face Transformers pipelines on the best PyTorch accelerator, TorchScript on the best PyTorch accelerator, and scikit-learn on CPU (including `predict_proba`).

- **Training**
  - `anynpu train` discovers native PyTorch NPU plugins (`torch_npu`, `torch_mlu`), Habana Gaudi, CUDA/ROCm, Intel XPU, Apple MPS, DirectML and CPU; runs a real training demo and user training scripts with the chosen device exported.
  - `anynpu train-head` trains a linear classifier head on features extracted by any NPU provider (frozen-backbone linear probing) and saves a portable `.npz` head.

- **Extensible and scriptable**
  - Provider plugins through the `anynpu.providers` entry-point group.
  - Structured `--json` output across commands; Python APIs for every subsystem.

## Install

Pick **one** ONNX Runtime build for your accelerator plus any optional extras:

```bash
# Apple Silicon Mac (Core ML / Neural Engine)
pip install "anynpu-0.4.0-py3-none-any.whl[coreml]"

# Windows on Snapdragon (official onnxruntime-qnn wheel currently targets Python 3.11 on ARM64)
pip install "anynpu-0.4.0-py3-none-any.whl[qnn]"

# Intel Core Ultra (Windows x64 / Linux x86_64)
pip install "anynpu-0.4.0-py3-none-any.whl[openvino]"

# CPU-only / generic
pip install "anynpu-0.4.0-py3-none-any.whl[ort]"

# Optional capabilities (combine with an inference extra):
#   [prepare]  onnx: quantization, shape fixing, TorchScript->ONNX import
#   [hf]       transformers + huggingface-hub + torch: HF pipelines, TorchScript inference, HF ONNX downloads
#   [sklearn]  scikit-learn + joblib: sklearn bundles and inference
#   [train]    torch: accelerator-aware training bridge
pip install "anynpu-0.4.0-py3-none-any.whl[prepare]"
```

Or install from source: `pip install "anynpu-0.4.0.tar.gz[ort]"`.

Vendor NPU drivers/runtimes must be installed at the OS level (Intel NPU driver, Qualcomm Snapdragon NPU driver, AMD Ryzen AI Software/driver, macOS 12+ on Apple Silicon, Android vendor driver). AnyNPU does not install drivers or change system settings.

## Quick verification

```bash
anynpu doctor            # NPU hardware, runtime EPs, provider readiness, training devices
anynpu demo              # benchmark the bundled tiny model on every usable provider
anynpu train --demo      # built-in PyTorch training test (needs [train])
anynpu train-head --demo # frozen-backbone linear probe on NPU-extracted features
python scripts/smoke_test.py   # end-to-end smoke test of the installed package

anynpu import model.onnx -o model.anynpu
anynpu prepare model.anynpu -o model.npu.onnx --format qdq --samples 32
anynpu tune model.npu.onnx --cache
anynpu serve model=model.npu.onnx --cache --preload
```

## Verification performed for this release

- Full test suite: 315 tests pass when optional `onnx`, PyTorch, Transformers and scikit-learn extras are available; in a base environment without `onnx`, 301 pass and 14 optional tests skip.
- Smoke test passes end-to-end: doctor, bundled model inference, import → run/inspect/infer/tune, warm HTTP server (JSON + NPZ + bearer auth), TorchScript, scikit-learn, QDQ preparation (with `onnx`), training demo and head training.
- Real end-to-end runs on Apple Silicon macOS: ONNX Runtime CPU and Core ML execution provider, PyTorch CPU training, local Hugging Face pipeline (tiny BERT), TorchScript, scikit-learn.
- Qualcomm QNN, Intel OpenVINO (plugin and legacy), AMD Vitis AI, Android NNAPI, CUDA, ROCm and DirectML paths follow the official execution-provider contracts and are covered by unit tests with simulated runtimes. They were not tested on physical hardware for this release.
- Hugging Face → ONNX export through Optimum is implemented via the Optimum CLI and covered by a simulated CLI test; it was not run against a real Optimum install in this release.
- Server and preparation were tested over real local HTTP/ONNX files.

## Known limitations

- AnyNPU is a user-mode runtime layer, not a kernel-mode driver; vendor drivers and runtimes are still required.
- NPU-accelerated inference is ONNX/bundle based. Hugging Face pipelines, TorchScript and scikit-learn run on their native runtimes (PyTorch accelerator or CPU); use `anynpu import` (/`prepare`) to move models into ONNX for NPU EPs.
- Full end-to-end NPU training depends on vendor PyTorch plugins (`torch_npu`, `torch_mlu`, Habana); `train-head` provides frozen-backbone linear probing on any NPU provider.
- NPUs are not always faster than CPU for small models; `anynpu tune` verifies parity and measures before choosing.
- QNN/Vitis AI/OpenVINO NPU models usually need static shapes and quantization; `anynpu inspect` and `anynpu prepare` help, and unsupported ops may still fall back to CPU per node.
- `anynpu serve` serializes accelerator jobs, has no built-in TLS and serves ONNX/bundles only; use a token and TLS reverse proxy for remote access.
- Synthetic/custom calibration quality determines quantization accuracy; validate prepared outputs against the original float model on your validation set.
- Hugging Face→ONNX export needs Optimum and may need `--task`; TorchScript→ONNX export requires static input shapes and float32 dummy inputs.
- TorchScript archives, joblib/scikit-learn pickles and ONNX models are code-like input; only load models from trusted sources.

## Checksums

`SHA256SUMS` lists the SHA-256 checksums of the wheel and source archive:

```bash
sha256sum -c SHA256SUMS
```

## License

MIT. See `LICENSE`. AnyNPU is not affiliated with or endorsed by Apple, Qualcomm, Intel, AMD, Microsoft, Huawei, Google or other vendors; all trademarks belong to their owners.
