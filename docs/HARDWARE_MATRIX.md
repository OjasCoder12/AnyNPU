# Hardware compatibility matrix

This matrix separates what was actually run on physical hardware from what is
contract-tested with simulated runtimes. "Available" in ONNX Runtime does not
prove that a model's ops executed on the accelerator — use `anynpu profile`.

## Status labels

| Label | Meaning |
|---|---|
| `IMPLEMENTED AND VERIFIED` | Implemented and exercised by tests and, where stated, on real hardware in this repository's environment. |
| `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Code and contract tests exist; physical target hardware was not available for validation in this environment. |
| `PARTIALLY IMPLEMENTED` | Some paths work; stated gaps remain. |
| `NOT IMPLEMENTED` | Absent; not claimed. |
| `UNSUPPORTED` | Detected/declared but not supported. |

## Verification environment

- Apple M1, 8 GB RAM, macOS (Darwin 27.2.0), Python 3.13.1
- `onnxruntime` 1.23.2 with Core ML and CPU execution providers available
- Rust workspace: std-only, built and tested natively on arm64 macOS
- No physical Qualcomm, Intel NPU, AMD Ryzen AI, Android, Ascend, NVIDIA or
  ROCm hardware was available; those paths are contract/unit-tested with
  simulated runtimes, never reported as real hardware runs
- Metal command-queue initialization fails in this VM; Ollama had to run
  CPU-only for the SmolLM comparison. GPU/NPU numbers are not claimed

## ONNX Runtime inference providers

| Hardware / provider | OS / arch | Required runtime | AnyNPU support status | Validation evidence |
|---|---|---|---|---|
| CPU (`cpu`) | All | `onnxruntime` | `IMPLEMENTED AND VERIFIED` | Real ORT CPU sessions, benchmark, tuning, profiling and tests on this Mac |
| Apple Neural Engine via Core ML (`coreml`) | macOS arm64 | `onnxruntime` with Core ML EP (min 1.18.0 declared; tested 1.23.2) | `IMPLEMENTED, HARDWARE VALIDATION PENDING` for guaranteed ANE execution | Real Core ML EP session creation, execution and profiling verified on Apple M1 with `tiny_mlp.onnx` (the single profiled node was attributed to `CoreMLExecutionProvider`). ORT's trace cannot prove whether Core ML internally scheduled the partition on ANE or GPU, so ANE-specific acceleration remains hardware-validation-pending. |
| Qualcomm Hexagon NPU (`qnn`) | Windows ARM64 (vendor builds for Linux/Android) | `onnxruntime-qnn`, QNN driver | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Adapter/options/fallback/contracts covered by simulated-runtime tests; no Snapdragon hardware here |
| Intel AI Boost NPU (`openvino`) | Windows x64, Linux x86_64 | `onnxruntime` ≥ 1.23 + `onnxruntime-ep-openvino` or legacy Intel build | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Simulated EP contract tests; no Core Ultra hardware here |
| AMD Ryzen AI NPU (`vitisai`) | Windows x64, Linux with Ryzen AI stack | AMD Ryzen AI Software / Vitis AI EP | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Simulated EP contract tests; no Ryzen AI hardware here |
| Android NNAPI (`nnapi`) | Android | ORT Android build with NNAPI EP | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Simulated EP contract tests; no Android device here |
| NVIDIA GPU (`cuda`) | Windows/Linux x64 | `onnxruntime-gpu` | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Simulated EP contract tests; no NVIDIA GPU here |
| AMD GPU (`rocm`) | Linux | ORT ROCm/MIGraphX build | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Simulated EP contract tests; no AMD GPU here |
| Windows GPU (`directml`) | Windows | `onnxruntime-directml` | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Simulated EP contract tests; no Windows/DirectX hardware here |
| Vendor plugin EPs (Ascend, Hailo, RKNN, ...) | Vendor-dependent | Vendor ORT EP + plugin package | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Versioned plugin contract, isolation and diagnostics tested with fake/plugin EPs; no vendor hardware here |

Every provider declares versioned capabilities through
`anynpu capabilities`: inference status, ops (actually observed via profile
when available, otherwise `onnx_standard_ops` with evidence note), tensor
formats, dtypes, quantization formats, memory (host/device/shared/unified,
`zero_copy = false`), dynamic shapes, synchronization, graph compilation,
cache, and separate training declaration. Accelerator entries are deliberately
`implemented_hardware_validation_pending` with `zero_copy: false`; provider
availability is not execution proof.

## Training support

Training declarations are separate from inference declarations. The built-in
ORT providers declare `training.supported = false` (inference adapters only),
and PyTorch training capabilities are detected independently by
`anynpu.training_engine.probe_training_capabilities()` via a real gradient,
optimizer-step and autocast probe.

| Device / path | Declared mode | Status | Evidence |
|---|---|---|---|
| CPU PyTorch backpropagation (`torch_cpu`) | `cpu_training` | `IMPLEMENTED AND VERIFIED` | Real forward/backward/AdamW probe and AcceleratedTrainer tests on this Mac |
| CPU mixed precision (bf16/fp16 autocast) | `cpu_training` | `IMPLEMENTED AND VERIFIED` (probe reports what actually worked) | Real autocast probe; `probe_training_capabilities` does not claim unsupported precision |
| CPU LoRA / QLoRA (`anynpu.lora`) | `cpu_training` | `IMPLEMENTED AND VERIFIED` | Unit tests: gradients, merge, adapter save/load, NF4 roundtrip/storage, loss decrease |
| `train-head` frozen-backbone feature extraction + CPU linear head | `accelerator_feature_extraction_plus_cpu_linear_head` | CPU extraction path `IMPLEMENTED AND VERIFIED`; accelerator extraction `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Tests with simulated/fake providers and bundled demo; no physical NPU extraction here |
| CUDA / ROCm / XPU / MPS PyTorch training | `native_accelerator_training` | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Adaptive Training Engine policy/device branches contract-tested; no GPU hardware validation here |
| Native NPU PyTorch plugins (`torch_npu`, `torch_mlu`, Habana) | `native_accelerator_training` | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Discovery/selection logic tested; plugins not installed here |
| Full backpropagation through QNN / OpenVINO / Vitis AI / Core ML / NNAPI EPs | — | `NOT IMPLEMENTED` | AnyNPU uses these EPs for inference and feature extraction; training goes through PyTorch devices or CPU |

## Rust native backend and LLM engine

| Component | Status | Evidence / limitation |
|---|---|---|
| `anynpu-core` contract, `anynpu-api`, `anynpu-cli` | `IMPLEMENTED AND VERIFIED` | 81 Rust workspace tests; release build succeeds |
| Rust CPU backend (`anynpu-device::CpuBackend`) | `IMPLEMENTED AND VERIFIED` (inference only) | Discovery `cpu:0`, self-test, health check; training declared unsupported, gradients not implemented |
| Rust memory manager (`anynpu-memory`) | `IMPLEMENTED AND VERIFIED` | Allocation/reuse/coalescing/OOM/RAII/transfer/sync tests; exposed via C ABI and Python wrapper with Python fallback |
| Rust quantizer (`anynpu-quant`) | `IMPLEMENTED AND VERIFIED` | Q8/Q4 block-64, bias-corrected Q4×Q8 SDOT and per-channel Q8 tests; Q4/Q8 wired into LLM execution, per-channel Q8 not yet wired into the transformer |
| Rust model integrity (`anynpu-model`) | `IMPLEMENTED AND VERIFIED` | SafeTensors F32/F16/BF16 tests and SHA-256 manifest verification |
| Rust scheduler and benchmark stats | `IMPLEMENTED AND VERIFIED` | Continuous-batching, chunked prefill, priorities, backpressure, bootstrap CI tests |
| Rust LLM engine on CPU (`anynpu-llm`) | `IMPLEMENTED AND VERIFIED` on CPU | Rust tests plus real SmolLM-135M (Llama architecture, 30 layers) F32/Q8/Q4 forward/decode on Apple M1 CPU via the C ABI; public 30-cycle benchmark measured 441.5 vs Ollama CPU 396.2 tok/s aggregate mean (+11.5%, +12.3% paired median, 22/30 wins); shared-machine load varies results |
| PyTorch accelerator LLM backend (`anynpu.torch_llm`) | `IMPLEMENTED AND VERIFIED` on CUDA (Tesla T4) and CPU | Real SmolLM-135M run on Colab T4: 708.84 tok/s median single-stream with Triton int8 CUDA-graph decoder (vs Ollama 521.82 tok/s), and 19,519.67 tok/s median aggregate at batch 1024 fp16 (99.9% avg / 100% max GPU utilization); single-stream Triton path verified 709.15 in 5-run check |
| Rust LLM architectures `llama`, `mistral`, `qwen2`, `smollm` | `IMPLEMENTED AND VERIFIED` at CPU execution level | Tests cover architecture detection/config validation/forward; real SmolLM-135M run done |
| ARMv8.2 SDOT Q4/Q8 kernels + persistent worker pool | `IMPLEMENTED AND VERIFIED` on Apple M1 aarch64 | Kernel accuracy tests (4-row decode paths vs scalar reference), thread determinism, measured throughput; portable scalar fallback on other CPUs |
| Q4 accuracy on tiny models | `PARTIALLY IMPLEMENTED` | Q4 block-64 SmolLM-135M greedy output degenerates without repeat penalty; coherent with `--repeat-penalty 1.1`; Q8/F32 remain quality references |
| GPT-2 family execution | `NOT IMPLEMENTED` | Detected and rejected with clear error |
| LLM FlashAttention | `NOT IMPLEMENTED` | Scalar/NEON attention over paged KV; not claimed |
| LLM GPU / NPU offload, hybrid execution, device-resident weights | `NOT IMPLEMENTED` | CPU-only Vec weights |
| Rust-native Hugging Face BPE tokenizer | `PARTIALLY IMPLEMENTED` | HF BPE loaded via Python `transformers`; Rust byte/word tokenizers implemented and verified |
| Rust native accelerator backends (QNN/OpenVINO/CoreML/CUDA) | `NOT IMPLEMENTED` | Accelerator execution still via ONNX Runtime providers in Python |
| Rust `anynpu-bench` bootstrap vs Python fallback | `IMPLEMENTED AND VERIFIED` | Same decision within floating-point rounding; 1.37 ms vs 45.2 ms native for 20 samples × 2000 resamples (32.9× faster) |

## LLM runtime hardware summary

| Hardware | AnyNPU Rust LLM execution | Evidence |
|---|---|---|
| CPU (Apple M1 here) | `IMPLEMENTED AND VERIFIED` (optimized CPU engine: NEON SDOT Q4/Q8 block-64, NEON activation quantization/RMSNorm, group-3 fused attention, fused projections, cached RoPE, vectorized activations, 3-thread default worker pool) | SmolLM-135M F32/Q8/Q4 generation done; public 30-cycle benchmark: 441.5 vs Ollama CPU 396.2 tok/s aggregate mean (+11.5%, +12.3% paired median, 22/30 wins); shared-machine load can reverse the order |
| CPU (other architectures) | `IMPLEMENTED, HARDWARE VALIDATION PENDING` | Pure-Rust scalar fallback and generic paths exist; optimized kernels/tests run only on arm64 macOS here |
| GPU | `IMPLEMENTED AND VERIFIED` via PyTorch accelerator backend (`anynpu.torch_llm` + `anynpu.torch_llm_triton`) on Tesla T4 CUDA | Single-stream 708.84 tok/s with Triton int8 CUDA graph vs Ollama 521.82 tok/s; 19,519.67 tok/s aggregate at batch 1024 fp16 (99.9–100% GPU utilization); Rust `anynpu-llm` engine itself remains CPU-only |
| NPU | `NOT IMPLEMENTED` | No NPU LLM backend; ORT path handles ONNX models only |

## Known hardware compatibility caveats

- `onnxruntime` wheel selection matters: installing two distributions
  (`onnxruntime`, `onnxruntime-gpu`, `onnxruntime-qnn`, ...) in one environment
  conflicts because they share the `onnxruntime` module name.
- QNN, OpenVINO NPU, Vitis AI and NNAPI generally expect static shapes and
  quantized/low-precision models; `anynpu profile` shows CPU fallback per node
  when a provider rejects ops. Capability declarations list dynamic-shape
  support conservatively (`partial` for those EPs).
- `zero_copy` is `false` for every provider; transfers may be hidden inside
  vendor runtimes and are not claimed as measured hardware counters.
- `anynpu capabilities --health-check` runs provider conformance (session
  creation, execution, parity vs CPU) when a model is available; it is a
  correctness check, not proof of accelerator placement — use `anynpu profile`.
- Core ML attribution: ORT trace shows `CoreMLExecutionProvider` execution of a
  partition; the trace does not expose whether the Core ML framework chose ANE,
  GPU or CPU internally. Treat `NPU_FULL` from a Core ML trace as
  "all observed partitions were assigned to the Core ML EP", not as a hardware
  ANE counter measurement.
