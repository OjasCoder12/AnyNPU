# AnyNPU

**A cross-platform NPU runtime driver for faster AI inference and accelerator-aware training.**

AnyNPU sits between your models and every vendor NPU stack, and makes them behave like one accelerator:

- **Finds the NPU** on Windows, Linux, macOS and Android (Qualcomm Hexagon, Intel AI Boost, AMD Ryzen AI, Apple Neural Engine, Huawei Ascend, Hailo, Rockchip RKNN, plus generic PCI/accel devices).
- **Finds the matching runtime** (ONNX Runtime execution providers and the newer plugin EPs) and tells you exactly what to install when something is missing.
- **Creates configured sessions** with NPU-specific performance options, then falls back cleanly to GPU or CPU if the NPU rejects a model.
- **Measures instead of guessing**: `anynpu bench` and `anynpu tune` run repeated trials with warmup, verify numerical parity, compare confidence intervals and require a minimum improvement margin before preferring an accelerator over CPU; tuning winners are cached per workload (model, hardware, driver/firmware, runtime versions, batch, sequence lengths, dtype, quantization, concurrency, power state). `anynpu profile` reads the real ONNX Runtime trace to show which ops executed on which provider (`NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`) instead of assuming availability equals execution.
- **Capability contracts, not guesses**: `anynpu capabilities` declares each backend's versioned contract, ops, formats, dtypes, quantization, memory, dynamic shapes, synchronization, graph compilation, and separate inference/training support, with explicit `implemented_and_verified` vs `implemented_hardware_validation_pending` labels. `zero_copy` is declared `false` everywhere it is not proven.
- **Bridges training** to accelerator-aware PyTorch devices (native NPU plugins first, then GPU/MPS/CPU), with a built-in training demo and script runner.
- **Optimizes training, not just picks a device**: the **Adaptive Training Engine** profiles the device, measures up to 100 GPU/CPU acceleration policies (mixed precision, micro-batch × gradient accumulation, threads, fused/foreach AdamW, TF32/oneDNN, channels_last, compile), diagnoses the bottleneck and trains with the winning measured policy — with saved/reusable policies and explainable reports ([docs/TRAINING_ENGINE.md](docs/TRAINING_ENGINE.md)).
- **Runs large models with low RAM**: `--low-memory` splits ONNX models into disk-backed stages and loads only the part being executed into RAM, with an LRU stage cache, memory budget and intermediate activation release ([docs/LOWRAM.md](docs/LOWRAM.md)).
- **Trains on NPUs that cannot backpropagate** with frozen-backbone linear probing: `anynpu train-head` extracts features on any NPU provider and trains a portable classifier head on CPU.
- **Serves the NPU to any process** with a persistent warm-session HTTP server: `anynpu serve` keeps compiled sessions in memory, exposes a JSON/NPZ API, token auth, LRU cache, health/status metrics, and falls back/serialises safely.
- **Makes models NPU-ready** with `anynpu prepare`: static shape fixing and QDQ/dynamic quantization with synthetic or real calibration data.
- **Works across model families** with `anynpu infer` / `AutoModel`: ONNX and ONNX bundles on NPU EPs, Hugging Face Transformers pipelines (text/vision/audio), TorchScript, and scikit-learn models; `anynpu import` converts/imports models into portable AnyNPU bundles.
- **Native Rust core and LLM runtime**: the `rust/` workspace (`anynpu-core`, `anynpu-api`, `anynpu-cli`, `anynpu-device`, `anynpu-memory`, `anynpu-tensor`, `anynpu-scheduler`, `anynpu-model`, `anynpu-llm`, `anynpu-bench`, `anynpu-quant`, `anynpu-python`) provides the versioned backend contract, bounded memory manager, quantization primitives (Q8/Q4 block-64 + ARMv8.2 SDOT kernels), SafeTensors model integrity, confidence statistics, and an optimized CPU transformer engine with paged KV cache, prefix caching, continuous batching, chunked prefill, streaming, cancellation, repeat-penalty sampling and a persistent worker pool. Python reaches it through a versioned C ABI; see [docs/LLM_RUNTIME.md](docs/LLM_RUNTIME.md) and [rust/README.md](rust/README.md).
- **Honest validation labels**: [docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md) separates real-hardware verification (CPU ONNX Runtime, Core ML EP trace, CPU Rust/PyTorch) from simulated-provider contract tests and hardware-validation-pending accelerator paths.
- **Extends to new silicon** through an execution-provider plugin registry.

> AnyNPU is a **user-mode runtime driver layer**, not a kernel-mode OS driver. It automates and unifies the vendor drivers and runtimes you already have installed (Qualcomm QNN, Intel OpenVINO, AMD Vitis AI / Ryzen AI, Apple Core ML, Android NNAPI, ONNX Runtime).

---

## Quick start

```bash
# from the project root
python -m venv .venv && source .venv/bin/activate

# Apple Silicon Mac
pip install -e ".[coreml]"

# Windows on Snapdragon (use Python 3.11 for the current official QNN wheel)
pip install -e ".[qnn]"

# Intel Core Ultra on Windows x64 or Linux x86_64
pip install -e ".[openvino]"

# CPU-only first look (works everywhere ONNX Runtime installs)
pip install -e ".[ort]"

anynpu doctor            # what NPU/runtime/training device does this PC have?
anynpu capabilities      # versioned capability declarations + plugin/native diagnostics
anynpu profile model.onnx # real ORT trace: which ops ran on which provider
anynpu train --demo      # built-in PyTorch training test on the best device
anynpu train --demo --trials 100   # search+measure 100 acceleration policies, then train
anynpu train-head --demo # train a classifier head on NPU-extracted features (linear probing)
anynpu demo              # benchmark the bundled tiny model on every usable provider
anynpu llm info          # Rust LLM runtime feature status (see docs/LLM_RUNTIME.md)
```

Then point it at one of your own ONNX models:

```bash
anynpu inspect model.onnx
anynpu prepare model.onnx -o model.npu.onnx --format qdq --samples 32   # or --calibration calib.npz
anynpu tune    model.npu.onnx  # picks the fastest provider with verified outputs and caches it
anynpu run     model.npu.onnx --input x=@input.npy --output result.npz

# Persistent local API: warm sessions + JSON/NPZ for any language
anynpu serve model=model.npu.onnx --cache --preload

# Local web console: chat, benchmark dashboard, local LLM generation, backend status
anynpu web --model /path/to/SmolLM-135M

# Same console as a desktop launcher (opens the browser + control window)
anynpu-desktop --model /path/to/SmolLM-135M

# Large model on a small-RAM machine: weights stay in disk-backed stages,
# only the stage being executed is loaded into RAM
anynpu lowram prepare model.npu.onnx -o model.lowram --stage-mb 64
anynpu run model.lowram --provider qnn
anynpu run model.npu.onnx --low-memory --memory-budget-mb 256
```

Any model family, one interface:

```bash
# Import/convert into a portable bundle (ONNX, ONNX URL, Hugging Face ONNX repo/dir, TorchScript, sklearn)
anynpu import model.onnx -o model.anynpu
anynpu import hf:org/onnx-repo -o hfmodel.anynpu
anynpu import model.pt --format onnx --input-shape x=1,3,224,224 -o vision.anynpu

# Run ONNX bundles on the NPU, or HF pipelines / TorchScript / sklearn on their native runtimes
anynpu infer model.anynpu --input x=@input.npy
anynpu infer hf:org/text-model "this movie was great" --task text-classification
anynpu infer ts-model.anynpu --input x='[[1,2,3,4]]' --device cpu
anynpu infer clf.anynpu '[[0,0],[3,3]]' --proba
```

`anynpu run` automatically uses the tuning winner, falls back safely if it cannot start, and prints (or emits as JSON with `--json`) which provider actually ran.

---

## What makes it different

| Capability | What AnyNPU does |
|---|---|
| **One driver, many NPUs** | Qualcomm QNN, Intel OpenVINO (modern plugin EP and legacy EP), AMD Vitis AI, Apple Core ML, Android NNAPI, plus CUDA / ROCm / DirectML GPU fallbacks and CPU. |
| **Auto-tuning, not blind selection** | `anynpu tune` benchmarks each candidate with repeated warmup+trial measurements and rejects any provider whose outputs differ from the CPU reference beyond `--atol/--rtol`. Selection uses bootstrap confidence intervals and a minimum improvement margin; winners are cached per workload in `~/.anynpu/tuning.json`. |
| **Safe fallback chain** | If an NPU EP is missing, fails at session creation, or is silently dropped by ONNX Runtime, AnyNPU records the attempt and moves to the next provider. `--strict-npu` and `--no-fallback` let you opt out. |
| **Provider-specific performance profiles** | `--mode latency / throughput / efficiency` maps to QNN HTP performance modes and graph-finalization levels, OpenVINO performance hints, Core ML compute units, and more. |
| **Model & runtime diagnostics** | `anynpu doctor` explains which NPU was found (confirmed vs inferred), which runtimes are present, why a provider is not ready, and the exact install hint for your OS/arch. |
| **Model readiness** | `anynpu inspect` flags dynamic shapes and float32 inputs that QNN HTP / Ryzen AI NPUs handle poorly. |
| **Compilation caches** | `--cache` enables Core ML, OpenVINO, Vitis AI and QNN (context model) caches under `~/.anynpu/cache`; if a driver rejects cache options, AnyNPU retries without them instead of losing the NPU. |
| **Persistent NPU server** | `anynpu serve` keeps warm sessions in memory and serves them over HTTP with JSON/NPZ responses, optional bearer-token auth, LRU eviction, model-change invalidation, concurrency serialisation and live stats. Any language can call it. See [docs/SERVER.md](docs/SERVER.md). |
| **Model preparation** | `anynpu prepare` fixes dynamic shapes, QDQ-quantizes with uint8/uint16 activations and real or synthetic calibration data, and validates the result. See [docs/PREPARE.md](docs/PREPARE.md). |
| **Any model family** | `anynpu import` / `anynpu infer` and `AutoModel` cover ONNX and ONNX bundles, Hugging Face Transformers pipelines, TorchScript and scikit-learn. Convert TorchScript/Hugging Face models to ONNX bundles when you want full NPU execution-provider execution. See [docs/UNIVERSAL.md](docs/UNIVERSAL.md). |
| **Training built in** | `anynpu train` discovers native PyTorch NPU plugins (`torch_npu`, `torch_mlu`, Habana HPU) before CUDA / XPU / MPS / DirectML / CPU, runs a real training demo, and runs your training scripts with the chosen device exported. |
| **Adaptive Training Engine** | Profiles the device (bf16/fp16, TF32, fused/foreach AdamW, threads, oneDNN, channels_last, compile), searches up to 100 policies for the fastest measured optimizer step (successive-halving screen + finalist re-measurement), explains the bottleneck, and executes with AMP, gradient accumulation, clipping and resumable checkpoints. Policies and search reports are saved as JSON. See [docs/TRAINING_ENGINE.md](docs/TRAINING_ENGINE.md). |
| **Low-RAM staged inference** | `anynpu lowram prepare` splits an ONNX model into disk-backed stage files. At run time only the stage being executed is loaded (default one-stage LRU cache), intermediate activations are freed after their last consumer, and `--memory-budget-mb` / `--max-loaded-stages` trade RAM for fewer reloads. Works through `run`, `infer`, `AutoModel` and `NPUDriver`. See [docs/LOWRAM.md](docs/LOWRAM.md). |
| **Training on inference-only NPUs** | `anynpu train-head` freezes an ONNX backbone, extracts features on the NPU (Core ML, QNN, OpenVINO, Vitis AI, CUDA, ...), trains a linear head on CPU and saves a portable `.npz` head. |
| **Extensible** | Register new ONNX Runtime EPs, or publish them through the `anynpu.providers` entry-point group. |
| **Scriptable** | Every command supports `--json`; every error is structured; all core APIs are importable Python. |
| **Zero-download demo** | A tiny ONNX MLP ships inside the package so you can verify the whole pipeline offline. |

---

## Supported accelerators

| Hardware | Provider id | OS / arch | Required runtime | Status |
|---|---|---|---|---|
| Apple Neural Engine (M-series) | `coreml` | macOS arm64 | official `onnxruntime` macOS wheel (CoreML EP included) | Inference via Core ML. Apple does not expose the ANE to PyTorch training; training uses MPS/CPU. |
| Qualcomm Hexagon NPU | `qnn` | Windows ARM64 (Linux/Android with vendor ORT builds) | `onnxruntime-qnn` (official wheel: Windows ARM64, Python 3.11) | Inference via QNN HTP. Quantized QDQ models with static shapes are strongly recommended. |
| Intel AI Boost NPU (Core Ultra) | `openvino` | Windows x64, Linux x86_64 | `onnxruntime` ≥ 1.23 + `onnxruntime-ep-openvino` (or Intel's legacy `onnxruntime-openvino`) | Inference via OpenVINO plugin EP bound to the NPU device. |
| AMD Ryzen AI NPU | `vitisai` | Windows x64, Linux (vendor stack) | AMD Ryzen AI Software / Vitis AI runtime | Inference via Vitis AI EP. First load compiles the model (can take minutes); INT8/BF16 static models are the target. |
| Android NPUs (vendor-dependent) | `nnapi` | Android | ONNX Runtime Android build with NNAPI EP | Best-effort NPU tier; verified by tuning before it wins. |
| Huawei Ascend, Hailo, Rockchip RKNN | plugin (see [PLUGINS.md](docs/PLUGINS.md)) | Windows/Linux | Vendor ONNX Runtime EP (e.g. Ascend CANN EP) | Detected automatically in `doctor`; register the vendor EP as a provider plugin. Ascend training works natively through `torch_npu`. |
| NVIDIA GPU | `cuda` | Windows/Linux x64 | `onnxruntime-gpu` | Accelerated fallback. |
| AMD GPU | `rocm` | Linux | ONNX Runtime ROCm/MIGraphX build | Accelerated fallback. |
| Any DirectX 12 device | `directml` | Windows | `onnxruntime-directml` | Fallback (not a vendor NPU stack). |
| CPU | `cpu` | everywhere | `onnxruntime` | Reference and last-resort fallback. |

> Do **not** install two ONNX Runtime distributions in the same environment: `onnxruntime`, `onnxruntime-gpu`, `onnxruntime-qnn`, `onnxruntime-directml`, and `onnxruntime-openvino` all provide the `onnxruntime` module. Pick the one matching your accelerator.

Training accelerators discovered by `anynpu train`:

| Device | Backend | Kind | Notes |
|---|---|---|---|
| Huawei Ascend NPU | `torch_npu` (`npu:0`) | NPU, native training | Needs Ascend CANN/runtime + matching `torch_npu`. |
| Cambricon MLU | `torch_mlu` (`mlu:0`) | NPU, native training | Needs Cambricon driver + matching `torch_mlu`. |
| Habana Gaudi | `habana_frameworks` (`hpu:0`) | AI accelerator, native training | Needs SynapseAI + `habana_frameworks`. |
| NVIDIA / AMD GPU | `torch` CUDA/ROCm (`cuda:0`) | GPU | Standard PyTorch accelerator. |
| Intel GPU | `torch_xpu` (`xpu:0`) | GPU | PyTorch with XPU support. |
| Apple GPU | `mps` | GPU | On Apple Silicon, PyTorch training uses MPS, not the ANE. |
| DirectML GPU | `torch_directml` | GPU | Windows fallback. |
| CPU | `torch_cpu` | CPU | Always available. |

See [docs/PROVIDERS.md](docs/PROVIDERS.md) for per-vendor setup details and model requirements.

---

## Installation details

Requirements: Python ≥ 3.9, NumPy. Choose **one** inference extra:

| Extra | Installs | Use when |
|---|---|---|
| `.[coreml]` or `.[ort]` | `onnxruntime` | Apple Silicon Mac (CoreML EP) or CPU-only. |
| `.[qnn]` | `onnxruntime-qnn` | Windows on Snapdragon (Python 3.11 for the official wheel). |
| `.[openvino]` | `onnxruntime>=1.23`, `onnxruntime-ep-openvino` | Intel Core Ultra on Windows x64 / Linux x86_64. The plugin wheel bundles OpenVINO and TBB. |
| `.[directml]` | `onnxruntime-directml` | Windows GPU fallback. |
| `.[cuda]` | `onnxruntime-gpu` | NVIDIA GPU fallback. |
| `.[prepare]` | `onnx` | Model shape fixing and quantization for `anynpu prepare`, plus TorchScript→ONNX import. Combine it with your inference extra, e.g. `pip install -e ".[coreml,prepare]"`. |
| `.[lowram]` | `onnx` | Low-RAM staged ONNX preparation (`anynpu lowram prepare`, `run/infer --low-memory`). Combine with your inference extra, e.g. `pip install -e ".[coreml,lowram]"`. |
| `.[hf]` | `transformers`, `huggingface-hub`, `torch` | Hugging Face pipeline inference (`anynpu infer`), HF repo ONNX downloads and TorchScript inference. Hugging Face → ONNX export additionally needs `optimum[exporters]`. |
| `.[sklearn]` | `scikit-learn`, `joblib` | scikit-learn / joblib model bundles and inference. |
| `.[train]` | `torch` | Adds PyTorch for `anynpu train` if it is not already installed. |

AMD Ryzen AI: install [AMD Ryzen AI Software](https://ryzenai.docs.amd.com/en/latest/inst.html) (it provides the Vitis AI ONNX Runtime EP), then install AnyNPU into that environment (`pip install -e .`). Confirm with `anynpu doctor`.

You also need the vendor's NPU device driver installed at the OS level (Intel NPU driver, Qualcomm Snapdragon NPU driver, AMD Ryzen AI driver, macOS 12+ on Apple Silicon, Android vendor driver). AnyNPU never installs drivers or changes system settings.

For development: `pip install -e ".[dev]"` then `pytest -q`.

---

## Command reference

All commands accept `--json` where noted and print plain, script-friendly text otherwise.

| Command | Purpose |
|---|---|
| `anynpu doctor [--json] [--no-training]` | Full capability report: platform, NPU hardware (confirmed/inferred), installed EPs, provider readiness, install hints, recommended provider, training devices, plugin diagnostics and native Rust core status. |
| `anynpu capabilities [--provider ID] [--health-check] [--json]` | Versioned capability declarations per backend (ops, formats, dtypes, quantization, memory, shapes, sync, compilation, inference/training) with explicit verified vs hardware-validation-pending labels; `--health-check` runs provider conformance checks. |
| `anynpu profile MODEL [options]` | Run a real ONNX Runtime profile and report per-op provider attribution, CPU/other-accelerator fallback, partitions, transfer events, init/run times and execution state (`NPU_FULL`/`GPU_FULL`/`CPU_FULL`/`HYBRID`/`FALLBACK`/`UNKNOWN`). |
| `anynpu llm info` / `anynpu llm generate MODEL ...` / `anynpu llm bench MODEL ...` | Rust LLM runtime feature status, generation (streaming-capable in Python API) and repeated-token benchmark with honest throughput stats. Requires the Rust library to be built. See [docs/LLM_RUNTIME.md](docs/LLM_RUNTIME.md). |
| `anynpu devices [--json]` | Just the detected NPU hardware. |
| `anynpu providers [--json]` | Every provider, its tier, availability, score and reason. |
| `anynpu inspect MODEL [--json]` | Model inputs/outputs, size/hash, dynamic-shape and float32 warnings. Accepts ONNX files and ONNX bundles. |
| `anynpu import SOURCE -o BUNDLE [--format auto\|onnx\|torchscript\|hf\|hf-onnx\|sklearn]` | Import/convert a local model, `.onnx` URL or Hugging Face repo/directory into a portable AnyNPU bundle. ONNX bundles work with all NPU commands; HF/TorchScript/sklearn bundles work with `infer`. |
| `anynpu infer MODEL [INPUTS...] [options]` | Universal inference: ONNX/bundles (NPU driver), Hugging Face pipelines (text/vision/audio), TorchScript, scikit-learn (with `--proba`). |
| `anynpu prepare MODEL -o OUT.onnx [--format qdq\|dynamic\|none]` | Make a model NPU-ready: fix dynamic shapes (`--batch-size`, `--shape`) and/or QDQ-quantize with `--calibration` or synthetic data. |
| `anynpu serve [NAME=]MODEL [...] [options]` | Run the persistent local NPU HTTP server with warm sessions, token auth and JSON/NPZ API. |
| `anynpu web [options]` | Run the local loopback web console: automatic detection of local model directories (with `--models-dir` overrides), multi-turn local model chat with conversations, system prompts, regenerate and Markdown export, benchmark dashboard with searchable/sortable results table and exports, live benchmark runner, local model generation (Torch/Rust) with model suggestions and session history, and system/backend status. See [docs/WEB.md](docs/WEB.md). |
| `anynpu-desktop [options]` | Start the same local console from a desktop launcher (opens the browser and a small control window), or run the packaged desktop app: macOS `.dmg` (arm64/x86_64), Windows `.exe` (x64/ARM64) or Linux `.tar.gz` (x86_64/ARM64). See [docs/DESKTOP.md](docs/DESKTOP.md). |
| `anynpu run MODEL [options]` | Run inference on the best provider with fallback and tuning-cache support. `--low-memory [--stage-mb N] [--memory-budget-mb N] [--max-loaded-stages N]` stages the model on disk and loads only the needed part. |
| `anynpu lowram prepare MODEL [-o DIR] [--stage-mb N] [--stage-bytes N]` | Split an ONNX model/bundle into disk-backed stage files for low-RAM execution (needs `onnx`). |
| `anynpu lowram info PLAN [--json]` | Show stages, sizes, inputs/outputs and notes of a low-RAM plan. |
| `anynpu bench MODEL [options]` | Benchmark all usable providers (plus CPU baseline), verify outputs against CPU, report speedups. |
| `anynpu tune MODEL [options]` | Benchmark, choose the fastest correct provider, and write the tuning cache. |
| `anynpu tuning [--clear] [--json]` | Show or clear cached tuning winners. |
| `anynpu demo [options]` | Benchmark the bundled tiny MLP on this machine. |
| `anynpu train --demo [--trials N]` | Run the built-in synthetic training demo on the best training device. `--trials N` searches up to N acceleration policies, explains the bottleneck, and trains with the fastest measured one. |
| `anynpu train [--device D] SCRIPT [script args...]` | Run a PyTorch training script with the selected device exported. Arguments after `SCRIPT` go to the script; put AnyNPU options before it. |
| `anynpu train [--json]` | Show the training capability report, including acceleration capabilities of the selected device. |
| `anynpu train-head MODEL DATA.npz [-o head.npz]` | Frozen-backbone training: extract features on the NPU, train a linear head on CPU (dataset `.npz` with `X` and `y`). |
| `anynpu train-head --demo` | Same pipeline with the bundled feature extractor and synthetic data. |

Common inference options:

```
--provider, -p ID       auto | coreml | qnn | openvino/intel | vitisai/amd | nnapi | cuda | rocm | directml | cpu
--mode MODE             latency (default) | throughput | efficiency
--cache                 enable provider compilation caches under ~/.anynpu/cache
--cache-dir DIR         custom cache directory (implies --cache)
--provider-option K=V   extra ONNX Runtime provider option (repeatable)
--strict-npu            only NPU-tier providers; fail instead of GPU/CPU fallback
--no-fallback           try only the chosen/top provider
--no-tune               ignore the tuning cache for this run
--json                  machine-readable output, including fallback attempts
```

`run` and `bench`/`tune` also accept `--atol` / `--rtol` (parity tolerances, default `0.01`), `--seed` and `--batch-size` for synthetic inputs. `bench` and `tune` accept `--runs` and `--warmup`; `run` accepts repeated `--input NAME=VALUE`, `--output FILE.npz` and the `--low-memory` options above. `infer` accepts `--low-memory [--stage-mb N] [--memory-budget-mb N] [--max-loaded-stages N]` for ONNX models.

### Running models

```bash
# Explicit tensor: inline JSON, comma-separated values, or @file (.npy/.json/.csv)
anynpu run model.onnx --input input=[[1,2,3,4,5,6,7,8]]
anynpu run model.onnx --input x=@input.npy --output result.npz

# No inputs given: valid random tensors are generated; --batch-size fills the
# first dynamic dimension.
anynpu run model.onnx --batch-size 8
anynpu run model.onnx --input x=@input.npy --json

# Force a provider, demand the NPU, or debug a vendor option
anynpu run model.onnx --provider cpu
anynpu run model.onnx --strict-npu
anynpu run model.onnx --provider qnn --provider-option htp_performance_mode=high_performance
anynpu run model.onnx --provider-option session.disable_cpu_ep_fallback=1
```

`--provider-option session.*=...` keys are routed to `SessionOptions.add_session_config_entry`; other keys are merged into the execution provider's options. User options override AnyNPU's defaults.

### Benchmarking and auto-tuning

```text
$ anynpu tune src/anynpu/assets/tiny_mlp.onnx
Auto-tune: ... | mode=latency | warmup=3 runs=10
Provider  Tier  Status  Mean     Median   P95      Load      vs CPU  Max diff  Sel
--------  ----  ------  -------  -------  -------  --------  ------  --------  ---
coreml    npu   ok      0.03 ms  0.03 ms  0.04 ms  84.1 ms   0.18x   5.96e-08
cpu       cpu   ok      0.005 ms 0.005 ms 0.006 ms 2.4 ms    1.00x   0.00e+00  *

Selected: cpu - CPU (ONNX Runtime), 1.00x vs CPU
Saved tuning winner to ~/.anynpu/tuning.json; `anynpu run` will prefer it ...
```

A tiny model on a fast CPU can genuinely beat an NPU after launch/copy overhead. Tuning measures the real result rather than assuming; larger models are where the NPU wins. The parity column guards against a fast-but-wrong backend (for example an NPU EP silently running fallback math with lower precision). `bench` and `tune` default to `--trials 3` with repeated warmup and timed samples; selection uses bootstrap 95% confidence intervals and requires the accelerated candidate to beat CPU by more than `--min-improvement` (default 5%). Fewer than 2 samples can never be significant, so conservative selection keeps the CPU baseline. Use `anynpu profile MODEL` when you need proof of where ops actually executed.

Cache key: workload-aware — `model SHA-256` plus architecture, backend, hardware, driver/firmware versions, runtime versions, mode, batch size, input/output sequence lengths, dtype, quantization, concurrency and power state (see [docs/BENCHMARKING.md](docs/BENCHMARKING.md)). Entries store system fingerprint, measured workload, every provider's statistics, parity and errors. If a cached provider is later unavailable or the workload fingerprint differs, `run` ignores the cache and falls back to normal ranking. Existing tuning caches remain readable (cache format version 1).

### Modes and provider options

| Mode | QNN HTP | Core ML compute units | OpenVINO hint |
|---|---|---|---|
| `latency` (default) | `htp_performance_mode=burst`, graph finalization `3` | `CPUAndNeuralEngine` | `LATENCY` |
| `throughput` | `htp_performance_mode=sustained_high_performance`, graph finalization `3` | `ALL` | `THROUGHPUT` |
| `efficiency` | `htp_performance_mode=power_saver`, graph finalization `2` | `CPUAndNeuralEngine` | `LATENCY` |

Additional defaults AnyNPU applies:

- **Core ML**: `ModelFormat=MLProgram`, `RequireStaticInputShapes=0`, `EnableOnSubgraphs=0`, and `ModelCacheDirectory=<cache>/coreml` with `--cache`.
- **OpenVINO plugin**: selects the `OrtEpDevice` whose `ov_device` metadata is `NPU`; passes `load_config` with `{"NPU": {"PERFORMANCE_HINT": ..., "CACHE_DIR": ...}}` when caching. If you pass your own `load_config`, it replaces AnyNPU's.
- **OpenVINO legacy**: `device_type=NPU`, `cache_dir` with `--cache`, and ORT graph optimization disabled as Intel recommends for the legacy EP.
- **Vitis AI**: `log_level=error`; `cache_dir` + `cache_key=<model hash>` with `--cache`.
- **DirectML**: sequential execution and memory-pattern disabled, as required by the DirectML EP.
- **QNN**: HTP remains the default backend; override with `--provider-option backend_type=htp` or `backend_path=...` if your build uses an explicit backend path. With `--cache`, the first session compiles and embeds a QNN EP context model at `<cache>/qnn/<model-hash>_ctx.onnx`; later sessions load that compiled context directly. A corrupt/stale context file is removed automatically and the session retries against the original model.

Cache retry: if a vendor runtime rejects AnyNPU's cache options, the session is retried once without them. `run --json` reports `"cache_retry": true` and text mode prints a note. Session-level options can be passed through `--provider-option session.*=...` or `--provider-option ep.context_enable=...` (QNN context cache entries are routed to session config).

---

## Persistent NPU server

Per-process inference pays session creation and vendor compilation every time it starts. `anynpu serve` keeps compiled sessions warm in one process and exposes them over HTTP so any language can use the NPU:

```bash
anynpu serve tiny=model_a.onnx detector=model_b.onnx --port 8765 --cache --preload
ANYNPU_SERVER_TOKEN="$(openssl rand -hex 24)" anynpu serve model.onnx --host 0.0.0.0
```

```bash
curl -s http://127.0.0.1:8765/v1/run -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny","provider":"qnn","inputs":{"input":[[1,2,3,4,5,6,7,8]]}}'
# → {"provider": {"id":"qnn", "tier":"npu", ...}, "warm": true, "inference_ms": ..., "outputs": {...}}
```

Endpoints: `GET /health` (public), `GET /v1/status`, `GET /v1/models`, `POST /v1/run` (JSON or NPZ), `POST /v1/warm`, `POST /v1/unload`, `POST /v1/bench`, `POST /v1/tune`. Sessions are cached by provider/mode/options, evicted LRU when over `--max-sessions`, invalidated automatically when the model file changes, and all accelerator work is serialised through one lock with `queue_ms` reported. The loopback default, optional bearer token, model allowlist and body-size limit keep it safe. Full API, curl, Python, Node and C# examples are in [docs/SERVER.md](docs/SERVER.md).

---

## Model preparation

```bash
# 1. Fix shapes only
anynpu prepare dynamic.onnx -o static.onnx --format none --batch-size 4

# 2. QDQ-quantize with real calibration data (recommended) and static shapes
anynpu prepare model.onnx -o model.npu.onnx --format qdq --calibration calib.npz \
  --batch-size 1 --activation uint16 --weight uint8

# 3. Or smoke-test the pipeline with synthetic calibration
anynpu prepare model.onnx -o model.qdq.onnx --format qdq --samples 64
```

Calibration `.npz` files hold one array per model input, named after the input, shaped `(N, *input shape without batch)`. `--shape INPUT=d0,d1,...` fixes non-batch dynamic dimensions. The report includes input/output shapes, sizes, calibration source, unresolved dynamic dimensions and next-step hints. Requires `pip install -e ".[prepare]"` plus your inference extra. Details and caveats are in [docs/PREPARE.md](docs/PREPARE.md).

---

## Any model, one interface

NPU execution providers speak ONNX, but not every model starts there. AnyNPU adds a universal layer:

| Model family | How to use it | Runtime / acceleration |
|---|---|---|
| ONNX file, `.onnx` URL, ONNX **bundle** (`anynpu.json` + model) | `import` → `run`, `bench`, `tune`, `serve`, `prepare`, `inspect`, `infer` | AnyNPU NPU driver (QNN, OpenVINO, Vitis AI, Core ML, NNAPI, CUDA/ROCm/DirectML/CPU). |
| Hugging Face repo already containing ONNX | `anynpu import hf:org/repo -o bundle` | Downloaded (model + external data + tokenizer/config companions) and used as an ONNX bundle on NPU EPs. |
| Hugging Face Transformers model (local dir or Hub repo) | `anynpu infer hf:org/repo "text"` or `import --format hf` / `--format onnx` (Optimum export) | Pipeline runs on the best PyTorch accelerator (torch_npu, CUDA, XPU, MPS, DirectML, CPU). Export to ONNX to run through NPU EPs. |
| TorchScript `.pt` / `.pth` / `.torchscript` | `anynpu infer model.pt <inputs>` or `import --format onnx --input-shape x=1,4` | TorchScript runs on the best PyTorch accelerator; ONNX export produces a bundle for the full NPU pipeline. |
| scikit-learn / joblib `.joblib` / `.pkl` | `anynpu infer clf.joblib '[[1,2,3,4]]' [--proba]` | CPU via joblib/scikit-learn. |
| Anything else | Export/convert to ONNX externally, then `anynpu import model.onnx -o bundle` | Full NPU pipeline. |

Examples:

```bash
# 1. Import a local or remote ONNX model
anynpu import model.onnx -o model.anynpu
anynpu import https://example.com/model.onnx -o remote.anynpu
anynpu import hf:onnx-community/some-onnx-repo -o hf_onnx.anynpu

# 2. Convert TorchScript to ONNX (needs onnx + torch) with static dummy input shapes
anynpu import vision.pt --format onnx --input-shape x=1,3,224,224 -o vision.anynpu

# 3. Hugging Face: pipeline bundle (copies local dir / references Hub repo) or Optimum ONNX export
anynpu import ./my-hf-model -o hf.anynpu
anynpu import hf:org/model -o hf.anynpu --format hf --task text-classification
anynpu import hf:org/model -o exported.anynpu --format onnx --task text-classification   # needs optimum[exporters]

# 4. Run any of them
anynpu infer model.anynpu --input x='[[1,2,3,4,5,6,7,8]]' --provider cpu
anynpu infer hf.anynpu "this movie is very good" --device cpu --json
anynpu infer hf:org/model "a sentence" --task text-classification --json
anynpu infer vision.anynpu --input x=@image.npy --device cpu
anynpu infer clf.joblib '[[0,0],[3,3]]' --proba --json
```

Python:

```python
from anynpu import AutoModel
from anynpu.universal import parse_numeric_input, to_jsonable

model = AutoModel.load("model.anynpu", provider="cpu")        # ONNX bundle → NPU driver
# model = AutoModel.load("hf:org/text-model", task="text-classification", device="cpu")
# model = AutoModel.load("vision.anynpu", device="auto")      # TorchScript bundle
# model = AutoModel.load("classifier.joblib")
print(model.describe())
outputs = model.predict("hello") if model.framework == "hf" else model.predict({"x": [[1, 2, 3, 4]]})
json_payload = model.predict_json(...)
```

Bundles are self-contained directories with an `anynpu.json` manifest (`format: anynpu-model-bundle-v1`) and the model file(s). ONNX bundle directories are accepted anywhere an ONNX path is accepted (`run`, `bench`, `tune`, `serve`, `prepare`, `inspect`, `train-head`). Full details, format table and limitations: [docs/UNIVERSAL.md](docs/UNIVERSAL.md).

---

## Training

Training is fragmented: every vendor exposes its accelerator through a different PyTorch plugin, and some NPUs (including Apple's ANE) are inference-only. AnyNPU gives training the same "best available device" treatment as inference.

```text
$ anynpu train
PyTorch 2.9.0 | selected training device: cpu
Device  Kind  Status  Backend     ...
cpu     cpu   READY   torch_cpu   ...
npu     npu   -       torch_npu   torch_npu is not installed.
...
```

```bash
anynpu train --demo                         # trains a small MLP on 2-D XOR
anynpu train --demo --device cpu --epochs 5
anynpu train --device npu:0 train.py --epochs 10 --lr 1e-3
```

Inside a training script, let AnyNPU pick and place the device:

```python
import torch
import anynpu.training as at

device = at.torch_device()          # honours ANYNPU_TRAINING_DEVICE set by `anynpu train`
model = MyModel().to(device)
batch = batch.to(device)
```

`anynpu train --device cpu my_script.py --foo` sets `ANYNPU_TRAINING_DEVICE=cpu`, `ANYNPU_DEVICE=cpu`, and `ANYNPU_TRAINING_BACKEND=torch_cpu` for the script, prints the selected device, and returns the script's exit code. Arguments after the script path are forwarded untouched.

**What is and is not NPU training today**

- Native NPU training works through PyTorch vendor plugins: `torch_npu` (Ascend), `torch_mlu` (Cambricon), Habana Gaudi. When present and available, they are selected before any GPU.
- Intel NPU, AMD Ryzen AI NPU and Qualcomm Hexagon NPU currently run **inference** through AnyNPU; for training, AnyNPU uses the best available PyTorch device (CUDA / XPU / MPS / DirectML / CPU) unless the vendor ships a PyTorch training plugin.
- Apple's Neural Engine is not exposed to PyTorch for training; Apple Silicon training uses MPS when available, otherwise CPU.
- Multi-device selection: `--device npu:1`, `cuda:1`, etc. are valid when the backend reports enough devices.

### Linear probing on any NPU (`train-head`)

When an NPU has no training kernels, AnyNPU can still accelerate transfer learning. Freeze a backbone that outputs embeddings/features as an ONNX model, then:

```bash
# Try it immediately with the bundled tiny feature extractor (runs on Core ML on Apple Silicon):
anynpu train-head --demo --output head.npz

# Your own backbone + dataset (NPZ with X shaped (N, *model input without batch) and y labels):
anynpu train-head backbone_features.onnx dataset.npz \
  --output head.npz --batch-size 32 --epochs 200 --val-fraction 0.2
```

What happens:

1. AnyNPU creates a session through the normal driver path — NPU preferred, fallback and cache rules apply — and runs the frozen backbone over the dataset in batches on that accelerator. Fixed-batch models are padded internally and the padded rows are dropped from the features.
2. A softmax linear classifier head is trained on the extracted features with NumPy on CPU (stratified train/validation split, feature standardisation fitted on the training split, full-batch Adam with L2).
3. With `--output head.npz`, the head is saved with its weights, bias, class labels and feature normalization. Load it with `anynpu.LinearHead.load("head.npz")` and call `.predict(features)` on features extracted from the same frozen backbone.

```text
$ anynpu train-head --demo --epochs 60
Frozen-backbone head training
Backbone: .../anynpu/assets/tiny_features.onnx (bundled tiny feature extractor)
Dataset: synthetic demo (384 samples; labels derived from the extracted features)
Features: 384 x 4 from output 'y' on coreml (Apple Neural Engine (Core ML), npu) in 23.9 ms
Head: 60 epochs | loss 0.6931 -> 0.1173 | train accuracy 98.4% | val accuracy 94.7% | trained in 5.25 ms
...
```

This is **training of the head** with NPU-accelerated feature extraction — standard linear probing / transfer learning. It is not end-to-end backpropagation through the NPU. For end-to-end training, use `anynpu train` with a vendor PyTorch NPU plugin where available.

### Adaptive Training Engine (GPU/CPU acceleration search)

Picking a device is only the first step. `anynpu train --demo --trials N` runs an
explainable optimisation loop before training:

1. **Profile** the selected device: supported precisions (fp32/bf16/fp16),
   CUDA TF32 flags, fused/foreach AdamW, CPU thread counts, oneDNN toggle,
   channels_last and `torch.compile`.
2. **Generate** up to N distinct acceleration policies at a fixed effective
   batch: micro-batch × gradient-accumulation splits (e.g. 64×1 … 4×16),
   optimizer modes, CPU threads, TF32, fp16 reduction and memory layout.
3. **Search** with a successive-halving style loop: measure a baseline, screen
   every candidate with warmup + short steps, then re-measure the best
   finalists. A searched policy replaces the baseline only if it is more than
   0.5% faster in median optimizer-step time.
4. **Diagnose** the bottleneck from measured evidence (`compute-precision`,
   `optimizer-overhead`, `cpu-thread-scaling`, `step-granularity`,
   `cpu-kernel-library`, `matmul-tf32`, `fp16-reduction`, `memory-layout`,
   `kernel-fusion`, `multi-factor`, `baseline-optimal`) with findings and
   recommendations.
5. **Execute** with `AcceleratedTrainer`: autocast bf16/fp16 (+ GradScaler for
   CUDA fp16), gradient accumulation, gradient clipping, optimizer modes, and
   checkpoint/resume that restores the data-stream position.

```bash
anynpu train --demo --trials 100 --save-policy policy.json --search-report report.json
anynpu train --demo --policy policy.json      # reuse a saved policy
anynpu train --json --device cpu              # acceleration capability report
```

On the development Apple Silicon CPU, the 100-trial demo evaluated 100/100
policies, selected `fp32,mb64x1,opt=fused,threads=1`, and improved median
optimizer-step time from 0.533 ms to 0.199 ms (2.68x) with the bottleneck
reported as `multi-factor` (fused AdamW + CPU threads). Timings vary by machine.
Full architecture, Python API, file formats and verification limits are in
[docs/TRAINING_ENGINE.md](docs/TRAINING_ENGINE.md).

---

## Low-RAM staged execution

Large models do not have to fit in RAM as a whole. With `--low-memory`,
AnyNPU splits an ONNX graph into **disk-backed stages** (each stage file holds
only its nodes and weights) and executes them one by one:

- **Only the needed part is loaded**: the default cache keeps one stage session
  in RAM at a time; `--memory-budget-mb` or `--max-loaded-stages` can keep more
  when RAM allows.
- **Activations are released**: intermediate tensors are freed after their last
  consumer stage instead of being kept for the whole model.
- **Works with every provider**: each stage is a normal ONNX model executed
  through the usual `NPUDriver` selection/fallback/cache path, so QNN, OpenVINO,
  Core ML, Vitis AI, CUDA and CPU are all supported.
- **Plan auto-cache**: `--low-memory` prepares and reuses a plan under
  `~/.anynpu/lowram/<model>-<hash>/`; `anynpu lowram prepare` writes one to an
  explicit directory that can be run directly (`anynpu run model.lowram`).

```bash
pip install -e ".[lowram,coreml]"                    # onnx needed for preparation
anynpu lowram prepare model.onnx -o model.lowram --stage-mb 64
anynpu lowram info model.lowram
anynpu run model.lowram --provider qnn
anynpu run model.onnx --low-memory --memory-budget-mb 256
anynpu infer model.onnx --low-memory --provider cpu
```

```python
from anynpu import AutoModel, NPUDriver, prepare_lowram

plan = prepare_lowram("model.onnx", "model.lowram", stage_mb=64)
driver = NPUDriver()
bundle = driver.create_session("model.lowram", provider="cpu")
outputs = bundle.run({"input": x})
print(bundle.session.stats())   # stage_count, peak_loaded_bytes, stage_loads, cache_hits

model = AutoModel.load("model.onnx", low_memory=True, provider="cpu",
                       stage_mb=64, memory_budget_mb=256)
```

Mechanism, plan format, memory accounting, measured fixture checks and limits
are documented in [docs/LOWRAM.md](docs/LOWRAM.md).

---

## Capabilities, profiling, memory and the Rust LLM runtime

The Python ONNX Runtime path remains the production inference path. Alongside
it, the `rust/` workspace provides the native core and a dedicated LLM runtime:

```bash
cd rust && cargo build --release --workspace && cd ..
python -m anynpu capabilities --json      # versioned contracts + validation labels
python -m anynpu profile model.onnx        # per-op attribution + execution state
python -m anynpu llm info                  # honest LLM feature statuses
python -m anynpu llm generate /path/to/model --prompt "Hello" --max-tokens 16
python -m anynpu llm generate /path/to/model --prompt "Hello" --max-tokens 32 --quantize-q8 --repeat-penalty 1.1
python -m anynpu llm bench /path/to/model --prompt "Hello" --max-tokens 32 --runs 3 --quantize-q4 --repeat-penalty 1.1 --json
```

- **Capabilities** ([docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md)): each
  provider declares ops, tensor formats, dtypes, quantization, memory
  (host/device/shared/unified, `zero_copy=false` unless proven), dynamic
  shapes, synchronization, graph compilation, cache support and separate
  inference/training capabilities. Provider availability is not treated as
  execution proof. `--health-check` runs session creation, execution and
  CPU-parity conformance checks.
- **Execution profiling** ([docs/PROFILING.md](docs/PROFILING.md)): parses a
  real ONNX Runtime profile into `NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`,
  `FALLBACK` or `UNKNOWN`, with per-op provider attribution, graph partitions,
  transfer events and init/run timings. Traces without attribution report
  `UNKNOWN` instead of guessing.
- **Memory** ([docs/MEMORY.md](docs/MEMORY.md)): `anynpu.MemoryManager` (Rust
  allocator via C ABI, with Python fallback) offers bounded allocation,
  pooling/reuse, coalescing, fragmentation/utilization/peak stats, explicit
  RAII ownership, transfer accounting and synchronization. It is not yet wired
  into ONNX Runtime copies; zero-copy is not claimed.
- **LLM runtime** ([docs/LLM_RUNTIME.md](docs/LLM_RUNTIME.md)): Llama-style
  transformer execution (llama/mistral/qwen2/smollm), SafeTensors F32/F16/BF16
  loading with SHA-256 manifest verification, paged KV cache with
  reference-counted prefix sharing and admission control, continuous-batching
  scheduler with chunked prefill and backpressure, greedy/temperature/top-k/
  top-p sampling with repeat penalty, Q4/Q8 block-64 weights with NEON SDOT
  kernels, fused QKV/gate-up projections, cached RoPE tables, vectorized
  SiLU/softmax, multithreaded CPU execution (`--threads`, default 3 on Apple
  Silicon), streaming and cancellation. Real pretrained BPE tokenizers are
  loaded through Python `transformers`; a Rust-native BPE tokenizer,
  FlashAttention, GPU/NPU offload and tiled prefill kernels are explicitly
  listed as partial/not implemented.
- **Measured honesty**: on Apple M1 CPU (CPU-only; Metal fails in this VM), the
  public 30-cycle counterbalanced benchmark measured AnyNPU Q4 block-64 at
  **441.5 tok/s aggregate mean** vs Ollama/llama.cpp Q4_0 **396.2 tok/s**
  (**+11.5% aggregate, +12.3% paired median speedup**, 22/30 paired cycles won;
  best 551.3 vs 490.6 tok/s), up from 6.57 tok/s for the previous scalar F32
  engine. Shared-machine load varies results (smaller/heavier-load runs ranged
  from +3.5% to about −10%), so treat this as ~10–12% faster under the measured
  moderate-load conditions, not a guaranteed win. Q4 is lossy (greedy output
  needs `--repeat-penalty 1.1` for coherence); Q8 is the quality-preserving
  reduced-memory mode. On a **Colab Tesla T4**, the new PyTorch accelerator
  backend (`anynpu llm bench --backend torch`, `anynpu.torch_llm`) measured
  **708.84 tok/s median single-stream** (best 717.14; 709.15 in a 5-run
  verification) with its Triton int8 CUDA-graph decoder, **1.36× faster than
  Ollama's 521.82 tok/s** on the same T4, and **19,519.67 tok/s median
  aggregate** at batch 1024 (99.9% avg / 100% max GPU utilization; fp16
  batched path). The 37.4× aggregate ratio is batched throughput, not
  single-user latency; single-stream uses int8 weights (higher precision than
  Ollama Q4_0) and greedy decoding. Raw data and reproduction:
  [benchmarks/README.md](benchmarks/README.md),
  [docs/COLAB_T4.md](docs/COLAB_T4.md),
  [docs/LLM_RUNTIME.md](docs/LLM_RUNTIME.md),
  [docs/BENCHMARKING.md](docs/BENCHMARKING.md). No NPU LLM speedup is claimed.
- **Benchmark charts** (old M1 CPU run and new Colab T4 run):
  [benchmarks/README.md](benchmarks/README.md).
- See [docs/ARCHITECTURE_AUDIT.md](docs/ARCHITECTURE_AUDIT.md) for the full
  audit, defects, changes, test results, performance comparison, known
  limitations and roadmap.

### Colab Tesla T4 benchmark charts: AnyNPU Torch backend vs Ollama

![Colab T4: AnyNPU Torch batch scaling and GPU utilization](benchmarks/charts/t4_anynpu_scaling.png)

![Colab T4: aggregate and single-stream comparison](benchmarks/charts/t4_comparison_summary.png)

![Colab T4: Ollama 30-cycle throughput](benchmarks/charts/t4_ollama_cycles.png)

### SmolLM-135M CPU benchmark charts: AnyNPU vs Ollama

![SmolLM-135M benchmark summary: AnyNPU vs Ollama](benchmarks/charts/summary_comparison.png)

![Cycle-by-cycle decode throughput: AnyNPU vs Ollama](benchmarks/charts/throughput_by_cycle.png)

![Paired speedup per cycle: AnyNPU ÷ Ollama](benchmarks/charts/paired_speedup_by_cycle.png)

Red bars are the 8/30 cycles where Ollama was faster under shared-machine load.
Configuration, load caveats and raw data are in
[benchmarks/README.md](benchmarks/README.md) and
[benchmarks/smollm-135m-m1-cpu.json](benchmarks/smollm-135m-m1-cpu.json).

---

## Python API

### Inference driver

```python
from pathlib import Path
from anynpu import NPUDriver
from anynpu.feeds import build_feeds, make_random_feeds

driver = NPUDriver()                  # detects hardware + runtime once
print(driver.hardware.npus)           # list[HardwareDevice]
for row in driver.statuses():
    print(row["spec"].id, row["availability"].available, row["availability"].reason)

# Best provider with automatic verification fallback:
bundle = driver.create_session(
    "model.onnx",
    mode="latency",
    cache_dir=Path.home() / ".anynpu" / "cache",   # optional
    provider=None,                                  # or "qnn", "intel", ...
    strict_npu=False,
)
print(bundle.provider_id, bundle.tier, bundle.ep_used, bundle.attempts)

feeds, generated = build_feeds(bundle, ["x=@input.npy"])   # or make_random_feeds(bundle)
outputs = bundle.run(feeds)                                 # list of numpy arrays
```

- `driver.plan(provider=None, allow_fallback=True, strict_npu=False)` returns the ordered candidates and any skipped providers.
- `driver.availability("intel")` explains one provider (with install hint).
- `driver.benchmark_bundle(bundle, runs=20, warmup=5)` returns a `BenchmarkResult`.
- `SessionBundle` exposes `session`, `provider_id`, `tier`, `ep_used`, `options`, `attempts`, `load_ms`, `cache_retry`, `inputs`, `outputs`, `run()`.

### Tuning

```python
from anynpu.tuning import tune_model, lookup_tuned_provider, benchmark_model

outcome = tune_model(driver, "model.onnx", mode="latency", runs=10, warmup=3)
print(outcome.selected_provider_id, outcome.speedup_vs_cpu)
print([r.to_dict() for r in outcome.results])

winner = lookup_tuned_provider(driver, "model.onnx", mode="latency")
results = benchmark_model(driver, "model.onnx", runs=20)
```

### Training

```python
import anynpu.training as at

report = at.training_report()
print(report.selected_device, [d.to_dict() for d in report.devices])

device = at.torch_device()             # torch.device for the selected accelerator
result = at.run_training_demo(epochs=5, verbose=False)
```

Frozen-backbone / linear probing:

```python
from anynpu import NPUDriver, LinearHead, extract_features, train_head

driver = NPUDriver()
outcome = train_head(
    driver,
    "backbone_features.onnx",
    X,                      # (N, *input shape without batch)
    y,                      # (N,) labels
    batch_size=32,
    epochs=200,
    val_fraction=0.2,
)
print(outcome.extraction.provider_id, outcome.training.val_accuracy)
outcome.head.save("head.npz")

# Later, predict from new raw features:
head = LinearHead.load("head.npz")
labels = head.predict(new_features)
```

`extract_features(driver, model, X, ...)` and `train_linear_head(features, labels, ...)` are exposed separately if you want to manage the pipeline yourself.

### Server client and model preparation

```python
from anynpu.server import NPUClient

client = NPUClient("http://127.0.0.1:8765", token="...")   # token defaults to $ANYNPU_SERVER_TOKEN
print(client.health())
result = client.run("model", {"input": [[1, 2, 3, 4, 5, 6, 7, 8]]}, provider="qnn")
arrays, headers = client.run_npz("model")                   # binary tensors + metadata headers
client.warm("model", provider="qnn")
client.bench("model", runs=20)
client.tune("model")
```

```python
from anynpu.prepare import prepare_model

report = prepare_model(
    "model.onnx", "model.npu.onnx",
    quantize="qdq", activation="uint16", weight="uint8",
    calibration="calib.npz", batch_size=1,
)
print(report.to_dict())
```

### Universal models (`AutoModel`)

```python
from anynpu import AutoModel

onnx_model = AutoModel.load("model.anynpu", provider="cpu")   # or .onnx / URL-imported bundle
print(onnx_model.describe())
result = onnx_model.predict({"input": [[1, 2, 3, 4, 5, 6, 7, 8]]})   # {name: np.ndarray}
onnx_model.predict_json(batch_size=4, seed=0)                      # JSON-friendly + random_inputs

hf_model = AutoModel.load("hf:org/text-model", task="text-classification", device="cpu")
print(hf_model.predict("this movie is great"))
```

`from anynpu import AutoModel` works; the helpers `parse_numeric_input` and `to_jsonable` live in `anynpu.universal`. See [docs/UNIVERSAL.md](docs/UNIVERSAL.md) for all frameworks and the `import` formats.

### Custom providers

Publish an entry point in the `anynpu.providers` group that returns a `ProviderSpec` (or list of them):

```python
# my_npu/plugin.py
from anynpu.models import NPU, ProviderSpec

def provider():
    return ProviderSpec(
        id="my-npu",
        name="My NPU (ONNX Runtime)",
        tier=NPU,
        priority=85,
        runtime="ort",                          # classic ORT EP name list
        ep_names=("MyNpuExecutionProvider",),
        vendors=("mynpu",),
        summary="My NPU via its ONNX Runtime execution provider.",
        install_hints=(("windows-*", "pip install my-npu-runtime"), ("*", "See vendor docs")),
    )
```

```toml
# pyproject.toml of the plugin package
[project.entry-points."anynpu.providers"]
my_npu = "my_npu.plugin:provider"
```

After installing the plugin, `anynpu doctor` lists it and auto-selection tries it whenever the EP is compiled into ONNX Runtime. For a brand-new vendor, either use `--provider my-npu` or construct `NPUDriver(hardware=your_hardware_report, runtime=...)` with your own detection. See [docs/PLUGINS.md](docs/PLUGINS.md) for the complete contract.

---

## How provider selection works

1. **Detect hardware** (`detect.py`): OS-specific read-only probes.
   - macOS: Apple Silicon → Apple Neural Engine (confirmed on arm64).
   - Windows: PowerShell CIM/PnP query for `AI Boost`, `Ryzen AI`, `Hexagon`, `Hailo`, `Ascend`, `NPU Compute Accelerator`, etc.; falls back to CPU-model inference (Core Ultra, Ryzen AI / Ryzen 7040/8040 family, Snapdragon).
   - Linux: `/sys/bus/pci/devices` (PCI class `0x1200` processing accelerators and known vendor IDs), `/sys/class/accel`, `/dev/rknpu`, plus CPU/SoC heuristics.
   - Android: build properties + `NNAPI` hint.
2. **Discover runtimes** (`runtime.py`): `onnxruntime.get_available_providers()`, and for OpenVINO the plugin package is registered and its `OrtEpDevice`s are enumerated.
3. **Score candidates**: provider priority + hardware-match bonus (confirmed +30, inferred +12, foreign NPU −45, no NPU detected −15; OpenVINO plugin with an enumerated NPU +25).
4. **Create a session**: first available candidate's EP options are applied; if creation fails (or ORT silently drops a classic EP), record the attempt and try the next candidate unless fallback is disabled.
5. **Verify and tune** (optional): parity vs CPU + latency → cache the winner.

A hardware NPU with no usable provider still appears in `doctor`, with install hints, and the recommended provider is clearly shown as CPU/GPU fallback.

---

## Configuration and state

| Variable | Effect |
|---|---|
| `ANYNPU_HOME` | Overrides the state directory (default `~/.anynpu`). Tuning cache: `$ANYNPU_HOME/tuning.json`; model caches: `$ANYNPU_HOME/cache`. |
| `ANYNPU_TRAINING_DEVICE` | Read by `anynpu.training.torch_device()`; set automatically by `anynpu train` for scripts. |

Provider options can also be passed programmatically via `create_session(..., provider_options={...})`. Booleans become `"1"`/`"0"`; `None` values are ignored.

---

## Limitations (read before judging)

- **Not a kernel driver.** AnyNPU is a user-mode orchestration/configuration layer over vendor drivers and runtimes. A PC with no vendor runtime installed gets clear install instructions, not magic acceleration.
- **NPU-accelerated inference is ONNX-based; other families run through their native runtimes.** ONNX files/bundles use the NPU driver. Hugging Face pipelines and TorchScript use PyTorch accelerators (torch_npu/CUDA/XPU/MPS/CPU), and scikit-learn runs on CPU. Use `anynpu import` (TorchScript→ONNX, Hugging Face→ONNX via Optimum, HF ONNX repo download) to move those models into the ONNX NPU pipeline. PyTorch training is supported through the training bridge; training from ONNX Runtime training graphs is not implemented.
- **Universal import needs the right optional tooling.** Hugging Face repo download needs `huggingface-hub`; Hugging Face→ONNX export needs Optimum (`optimum[exporters]` plus onnxscript on newer PyTorch); TorchScript→ONNX needs `onnx` and static `--input-shape` values (float32 dummy inputs only). Unsupported control flow/ops cannot be traced. Import error messages include install hints; the Optimum export path is covered with a simulated CLI in tests rather than a downloaded model.
- **NPU training is hardware- and plugin-dependent.** Ascend (`torch_npu`), Cambricon (`torch_mlu`) and Habana Gaudi are supported for end-to-end training when their PyTorch plugins are installed. Intel NPU, AMD Ryzen AI NPU, Qualcomm Hexagon and Apple ANE accelerate inference in AnyNPU; PyTorch training uses the best available device, and `train-head` (frozen-backbone linear probing) uses any NPU provider for feature extraction. Full backpropagation on those NPUs is not implemented here.
- **An NPU is not automatically faster.** Small models often lose to CPU after launch overhead. `anynpu tune` exists precisely because the fastest *correct* backend must be measured.
- **Model support varies by EP.** QNN HTP, Vitis AI and OpenVINO NPU want static shapes and quantized/low-precision models; unsupported ops fall back to CPU per node. `inspect`, `bench` and parity checks show what really happened.
- **QNN context caching is automated but unverified on physical Snapdragon hardware here.** With `--cache`, the QNN context model is generated/embedded and reused on the next session; it is exercised by simulated-runtime tests. Override with `--provider-option ep.context_enable=...` if your QNN build behaves differently.
- **Server scope.** `anynpu serve` serialises accelerator jobs through one lock (one NPU job at a time), has no built-in TLS, and accepts JSON inputs (use NPZ responses for large outputs). Use one server per device for multi-NPU hosts, a TLS reverse proxy for remote access, and a bearer token for anything beyond loopback.
- **Preparation needs `onnx` and real calibration for accuracy.** Synthetic calibration only smoke-tests the pipeline; compare prepared-model outputs with the original float model on your validation set to measure quantization accuracy, and use `anynpu bench` with suitable `--atol/--rtol` to verify provider parity. Dynamic quantization is not QDQ and is not a full NPU acceleration path.
- **Low-RAM staging is ONNX-only and trades disk/latency for RAM.** `anynpu lowram prepare` loads the whole ONNX model transiently and writes a second copy of the weights as stage files; the default one-stage cache reloads stages on each transition. `bench`/`tune` create provider sessions directly and expect the source ONNX model/bundle, not a low-RAM plan. Scikit-learn uses joblib memory-mapping best-effort; Hugging Face and TorchScript ignore `--low-memory`. See [docs/LOWRAM.md](docs/LOWRAM.md).
- **Training acceleration search was physically verified on CPU in this release.** The Adaptive Training Engine's CUDA/ROCm/XPU/MPS/NPU branches follow PyTorch's autocast/GradScaler/optimizer/TF32 contracts and are covered by unit tests with built-in device profiles, but were not run on physical GPU/NPU hardware here. Mixed precision can change convergence; validate loss curves. See [docs/TRAINING_ENGINE.md](docs/TRAINING_ENGINE.md).
- **The Rust LLM engine is an optimized CPU engine at 1.0.0, not an accelerator backend; a separate PyTorch accelerator backend is available.** The Rust `anynpu-llm` engine supports Llama-style architectures (verified on SmolLM-135M) with NEON SDOT Q4/Q8 block-64 kernels, fused QKV/gate-up projections, cached RoPE tables, vectorized activation quantization/RMSNorm/SiLU/softmax, group-3 fused attention, repeat-penalty sampling and a persistent thread pool. It still has no FlashAttention, GPU/NPU offload, device-resident weight management or Rust-native BPE tokenizer, and prefill runs token-by-token. `anynpu.torch_llm` / `anynpu llm bench --backend torch` (auto-selected on CUDA) adds PyTorch/Transformers CUDA/MPS/CPU execution; on a Tesla T4 it measured 708.84 tok/s single-stream with the Triton int8 CUDA-graph decoder (vs 521.82 tok/s Ollama Q4_0 single-stream) and 19,519.67 tok/s aggregate at batch 1024 with fp16 (99.9–100% GPU utilization). The single-stream Triton path uses int8 group-64 weight-only quantization, is greedy and limited to 256 positions; other settings fall back to fp16 static-cache/manual decoding. Q4 is lossy: on SmolLM-135M plain greedy sampling degenerates into repetition; use `--repeat-penalty 1.1` (Q8/F32 are the quality modes). CPU throughput varies with shared-machine load (public 30-cycle benchmark: +11.5% aggregate / +12.3% paired median vs Ollama; smaller or heavy-load runs ranged from +3.5% to −10%). GPT-2 is detected but not executed. See [docs/LLM_RUNTIME.md](docs/LLM_RUNTIME.md), [docs/COLAB_T4.md](docs/COLAB_T4.md) and [benchmarks/README.md](benchmarks/README.md).
- **New capability/profiling/memory features are hardware-validated on CPU (and Core ML EP trace) only.** QNN, OpenVINO NPU, Vitis AI, NNAPI, CUDA, ROCm, DirectML and vendor plugin paths are covered by simulated-runtime contract tests, not physical hardware here; their capability declarations say `implemented_hardware_validation_pending`. A Core ML trace shows assignment to `CoreMLExecutionProvider` but cannot prove whether Core ML internally ran on ANE or GPU. `zero_copy` is declared false everywhere. The memory manager is not integrated into ORT I/O binding yet. Accelerator utilization, transfer overhead and energy are `null` unless actually measured. See [docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md) and [docs/PROFILING.md](docs/PROFILING.md).
- **Testing scope.** End-to-end tests in this repository run on an Apple Silicon Mac with real ONNX Runtime CPU + Core ML, real PyTorch CPU, real TorchScript, real scikit-learn and real local Hugging Face pipelines; `prepare`/low-RAM/TorchScript→ONNX tests require the optional `onnx` package. The server, preparation and low-RAM staged execution pipelines are tested over real HTTP/ONNX files locally. Qualcomm, Intel, AMD, Android, CUDA and other vendor paths follow the official EP contracts and are covered by unit tests with simulated runtimes, not by physical hardware in CI. Please report the exact `anynpu doctor --json` output with any vendor-specific issue.
- **Trademarks** belong to their owners; AnyNPU is not affiliated with or endorsed by Apple, Qualcomm, Intel, AMD, Microsoft, Huawei or Google.

---

## Project layout

```
src/anynpu/
  detect.py     OS-specific NPU hardware detection
  providers.py  built-in provider catalog + entry-point registry (versioned contracts, isolated plugins)
  runtime.py    ONNX Runtime adapter, options, plugin EP handling, fallback, profiling options
  driver.py     NPUDriver: sessions, benchmarks (repeated trials), profiling, plans
  feeds.py      input parsing/generation, output summaries, parity
  tuning.py     workload-aware confidence tuning/cache logic
  capabilities.py  versioned backend capability declarations and reports
  reliability.py   provider conformance/health checks
  profiling.py  real ORT trace attribution, execution states
  workload.py   workload dimensions, system fingerprint, power state, arch/quant detection
  bench_stats.py  bootstrap statistics (Rust core + Python fallback)
  memory.py     MemoryManager (Rust allocator via C ABI + Python fallback)
  _native.py    ctypes bridge to the Rust C ABI
  llm.py        Rust LLM engine wrapper, tokenizer adapter, streaming/cancel
  torch_llm.py  PyTorch/Transformers CUDA/MPS/CPU accelerator LLM backend
  lora.py       pure-PyTorch LoRA/QLoRA (NF4) adapters
  training.py   PyTorch accelerator discovery, demo, script runner
  training_engine.py  Adaptive Training Engine: profile, probe, search, diagnose, train
  head_training.py  frozen-backbone feature extraction + linear-head training
  lowram.py     Low-RAM staged ONNX plan preparation + bounded stage cache runtime
  prepare.py    static-shape fixing, QDQ/dynamic quantization
  server.py     persistent HTTP NPU server + Python client
  bundle.py     portable anynpu.json model bundles + ONNX resolution
  universal.py  AutoModel: ONNX, Hugging Face, TorchScript, scikit-learn inference
  importer.py   import/convert ONNX, URLs, HF repos/dirs, TorchScript, sklearn
  doctor.py     capability report + text renderer
  cli.py        `anynpu` command line
  web.py        local loopback web console server
  desktop.py    desktop launcher for the web console (PyInstaller entry point)
  assets/       bundled tiny_mlp.onnx + tiny_features.onnx demo models
packaging/        PyInstaller spec + launcher for desktop bundles
scripts/          smoke test, benchmark, chart and desktop build scripts
rust/             Rust workspace (12 crates): core contracts, memory, tensor, quant,
                  model, scheduler, LLM engine, bench stats, API, CLI, python C ABI
tests/            380+ unit/integration tests (server, providers, training, tuning, prepare, universal, native, LLM)
docs/             provider setup, plugin authoring, server, web console, desktop app,
                  preparation, training engine, low-RAM, architecture audit, hardware matrix,
                  LLM runtime, memory, profiling, benchmarking guides
examples/         runnable inference and training script examples
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
cd rust && cargo test --workspace && cargo build --release --workspace && cd ..
python -m anynpu capabilities --json     # shows native C ABI + plugin diagnostics
```

Python tests that require the native library skip cleanly when it is not
built; `PYTHONPATH=src python3 -m pytest -q` runs the base suite and optional
extras add `onnx`/low-RAM/prepare tests. Rust tests are std-only (no network or
third-party crates).

Tests inject fake ONNX Runtime modules to cover every provider path (QNN, OpenVINO plugin/legacy, Vitis AI, Core ML, DirectML, NNAPI, CUDA, CPU), hardware detectors for each OS, tuning/parity rejection, cache behaviour and training selection without requiring physical NPU hardware. New capability, conformance, profiling, workload tuning, LoRA/QLoRA, native memory/statistics and LLM tests are in `tests/test_capabilities_reliability.py`, `test_profiling.py`, `test_workload_tuning.py`, `test_training_capabilities_lora.py`, `test_native_core.py` and `test_llm_python.py`.

## License

MIT. See [LICENSE](LICENSE).
