# AnyNPU 0.5.0

**A cross-platform NPU runtime driver and universal model runtime: faster ONNX inference on NPU execution providers, low-RAM staged execution, adaptive training acceleration, auto-tuning, quantization, warm-session serving, and one inference interface across ONNX, Hugging Face, TorchScript and scikit-learn models.**

## New in 0.5.0

### Adaptive Training Engine (GPU/CPU acceleration search)

- **Profiles the selected PyTorch device** (`DeviceProfile`): supported precisions (fp32/bf16/fp16), CUDA BF16/TF32 flags, probed fused/foreach/legacy AdamW support, CPU logical/physical cores and thread count, oneDNN/MKLDNN toggle, `channels_last`, `torch.compile`, GradScaler and pinned memory.
- **Searches up to N acceleration policies** (for example `anynpu train --demo --trials 100`):
  - precision (fp32/bf16/fp16),
  - micro-batch × gradient accumulation at a fixed effective batch (up to 5 divisor splits),
  - optimizer mode, CPU threads, oneDNN, TF32, fp16 reduced-precision reduction,
  - `channels_last` for conv tasks, optional `torch.compile` (`allow_compile=True`).
  - Deterministic candidate generation without duplicates; zero-measurement heuristic policy included first; exactly the requested number of distinct trials (capped by the candidate space).
- **Successive-halving style search**: baseline measurement, short screening pass, then finalist re-measurement with longer runs; median step time decides; the baseline stays selected unless a searched policy beats it by more than 0.5%; failed trials are reported and skipped; optional time budget.
- **Bottleneck diagnosis** from measured evidence: `compute-precision`, `optimizer-overhead`, `cpu-thread-scaling`, `step-granularity`, `cpu-kernel-library`, `matmul-tf32`, `fp16-reduction`, `memory-layout`, `kernel-fusion`, `multi-factor`, `baseline-optimal`, with findings, recommendations and best step time per knob.
- **AcceleratedTrainer**: autocast bf16/fp16, CUDA fp16 GradScaler, gradient accumulation (normalized micro-loss), gradient clipping, scheduler, non-finite loss check, optimizer modes, and checkpoint/resume including optimizer/scheduler/scaler state and deterministic batch-stream position restore.
- **Saved policies and reports**: `anynpu-training-policy-v1` JSON (`--save-policy`, `--policy`) validated against the selected device/precision/batch; `anynpu-training-search-report-v1` full trial report (`--search-report`).
- **CLI**: `anynpu train --demo --trials N [--search-budget S] [--trial-steps N] [--finalist-steps N] [--policy FILE] [--save-policy FILE] [--search-report FILE]`; `anynpu train --json` / text report now shows acceleration capabilities of the selected device.
- **Python API**: `AcceleratedTrainer`, `TrainingTask`, `TrainingPolicy`, `DeviceProfile`, `AutoTuneReport`, `TrialResult`, `Diagnosis`, `autotune_training`, `generate_candidates`, `probe_device_profile`, `heuristic_policy`, `baseline_policy`, `save_policy`, `load_policy`, `validate_policy`.

### Low-RAM staged ONNX execution

- **Disk-backed stages**: `anynpu lowram prepare MODEL -o PLAN [--stage-mb 64] [--stage-bytes N] [--max-nodes-per-stage N]` splits an ONNX graph at safe typed tensor boundaries into small stage models (`lowram.json` format `anynpu-lowram-plan-v1` + `stages/stage_NNN.onnx`), each containing only its own nodes and initializers. Skip connections and outer-scope subgraph captures are handled; shared weights are duplicated per using stage.
- **Load only what is needed**: `LowRAMSession` executes stages in order and loads each stage through the normal `NPUDriver` path (NPU selection, fallback, provider caches apply per stage). Default cache keeps **one stage** in memory; `--memory-budget-mb` and/or `--max-loaded-stages` allow an LRU cache within a RAM budget. Intermediate activations are released after their last consumer stage.
- **Plan auto-cache and auto-detection**: `anynpu run MODEL --low-memory`, `anynpu infer MODEL --low-memory`, `AutoModel.load(..., low_memory=True)` and `NPUDriver.create_session(..., low_memory=True)` prepare and reuse plans under `~/.anynpu/lowram/<model>-<hash>/`. A plan directory works directly with `anynpu run PLAN`, `anynpu infer PLAN`, `AutoModel.load(PLAN)` and `NPUDriver.create_session(PLAN)`.
- **CLI**: `anynpu lowram prepare`, `anynpu lowram info PLAN [--json]`; `run --low-memory [--stage-mb N] [--memory-budget-mb N] [--max-loaded-stages N]`; `infer --low-memory ...`; text and JSON output include low-memory statistics (`stage_count`, `peak_loaded_bytes`, `stage_loads`, `stage_unloads`, `cache_hits`).
- **Python API**: `LowRAMPlan`, `LowRAMSession`, `LowRAMError`, `prepare_lowram`, `load_lowram_plan`, `is_lowram_plan`, `create_lowram_bundle`.
- **Optional extra**: `lowram` (`onnx`) for plan preparation; running a prepared plan needs only ONNX Runtime and your inference extra.
- `AutoModel(..., low_memory=True)` also uses joblib `mmap_mode="r"` best-effort for scikit-learn models.

### Everything from 0.4.0 remains

- Cross-platform NPU detection (Windows/Linux/macOS/Android) and ONNX Runtime provider catalog/ranking/fallback (QNN, OpenVINO plugin + legacy, Vitis AI, Core ML, NNAPI, CUDA, ROCm, DirectML, CPU), provider plugins, compilation caches, QNN context caching, warm-session HTTP server, quantization/preparation, portable bundles, universal `AutoModel` inference and frozen-backbone `train-head`.

## Install

Pick **one** ONNX Runtime build for your accelerator plus any optional extras:

```bash
# Apple Silicon Mac (Core ML / Neural Engine)
pip install "anynpu-0.5.0-py3-none-any.whl[coreml]"

# Windows on Snapdragon (official onnxruntime-qnn wheel currently targets Python 3.11 on ARM64)
pip install "anynpu-0.5.0-py3-none-any.whl[qnn]"

# Intel Core Ultra (Windows x64 / Linux x86_64)
pip install "anynpu-0.5.0-py3-none-any.whl[openvino]"

# CPU-only / generic
pip install "anynpu-0.5.0-py3-none-any.whl[ort]"

# Optional capabilities (combine with an inference extra):
#   [prepare]  onnx: quantization, shape fixing, TorchScript->ONNX import
#   [lowram]   onnx: low-RAM staged ONNX plan preparation
#   [hf]       transformers + huggingface-hub + torch: HF pipelines, TorchScript inference, HF ONNX downloads
#   [sklearn]  scikit-learn + joblib: sklearn bundles and inference
#   [train]    torch: accelerator-aware training bridge
pip install "anynpu-0.5.0-py3-none-any.whl[coreml,lowram,train]"
```

Or install from source: `pip install "anynpu-0.5.0.tar.gz[ort]"`.

Vendor NPU drivers/runtimes must be installed at the OS level (Intel NPU driver, Qualcomm Snapdragon NPU driver, AMD Ryzen AI Software/driver, macOS 12+ on Apple Silicon, Android vendor driver). AnyNPU does not install drivers or change system settings.

## Quick verification

```bash
anynpu doctor                 # NPU hardware, runtime EPs, provider readiness, training devices
anynpu demo                   # benchmark the bundled tiny model on every usable provider
anynpu train --demo --trials 100   # Adaptive Training Engine search + demo training (needs [train])
anynpu train-head --demo      # frozen-backbone linear probe on NPU-extracted features
anynpu lowram prepare model.onnx -o model.lowram --stage-mb 64   # needs [lowram]/onnx
anynpu run model.lowram --provider cpu
python scripts/smoke_test.py  # end-to-end smoke test of the installed package
```

## Verification performed for this release

- Full test suite: **342 tests pass** with optional `onnx`, PyTorch, Transformers and scikit-learn extras installed; in the base environment without `onnx`, **318 pass and 24 optional tests skip**.
- Smoke test: **25 passed, 0 failed, 0 skipped** with extras; **20 passed, 0 failed, 1 skipped** without `onnx`.
- **Adaptive Training Engine** verified with real PyTorch 2.9 on Apple Silicon CPU: device profiling, 100-trial policy search (100/100 distinct policies evaluated from the candidate space), gradient-accumulation equivalence against a full-batch step, checkpoint save/load/resume with batch-stream position, runtime-knob restoration, policy save/load/validation and CLI/JSON/search-report paths. Example measured run on the development machine: baseline 0.533 ms/step → best 0.199 ms/step (2.68x), policy `fp32,mb64x1,opt=fused,threads=1`, bottleneck `multi-factor` (fused AdamW + CPU threads), search ~0.64 s; timings vary.
- **Low-RAM staged execution** verified with real ONNX + ONNX Runtime 1.23.2 CPU EP: plan preparation with multiple stages, manifest round-trip, output parity with a normal session on the bundled MLP and on a synthetic residual/skip-connection model (budgets 100/500/2000 bytes), default one-stage cache peak accounting, LRU cache hits with `max_loaded_stages`, memory-budget eviction, intermediate release, auto-cache reuse under `ANYNPU_HOME`, AutoModel/driver/CLI integration and error paths. Fixture scale is small (hundreds to ~1,300 bytes); no multi-gigabyte model RSS benchmark was run.
- Existing release verification still applies: ONNX Runtime CPU + Core ML, PyTorch CPU, local Hugging Face pipeline, TorchScript, scikit-learn, QDQ preparation, server JSON/NPZ/token auth, bundles/import, all exercised on Apple Silicon macOS.
- CUDA, ROCm, Intel XPU, Apple MPS (built but unavailable in the VM), vendor NPU execution providers and vendor PyTorch training plugins follow their official runtime contracts and are covered by unit tests with simulated runtimes / synthetic device profiles, not by physical hardware for this release. Hugging Face → ONNX export through Optimum remains covered by a simulated CLI test.

## Known limitations

- AnyNPU is a user-mode runtime layer, not a kernel-mode driver; vendor drivers and runtimes are still required.
- NPU-accelerated inference is ONNX/bundle based. Hugging Face pipelines, TorchScript and scikit-learn run on their native runtimes; use `anynpu import`/`prepare` to move models into ONNX for NPU EPs.
- Full end-to-end NPU training depends on vendor PyTorch plugins (`torch_npu`, `torch_mlu`, Habana); `train-head` provides frozen-backbone linear probing on any NPU provider. Training acceleration search is verified on CPU here; validate accuracy when using bf16/fp16/TF32 on GPUs.
- Low-RAM staging is ONNX-only: preparation transiently loads the whole model and writes a second full copy of weights as stage files; default one-stage caching trades reload latency for RAM; `bench`/`tune` expect the source ONNX model/bundle rather than a plan; Hugging Face/TorchScript ignore `--low-memory`; scikit-learn mmap is best-effort. `peak_loaded_bytes` accounts for stage file sizes, not full process RSS or ORT allocator overhead.
- NPUs are not always faster than CPU for small models; `anynpu tune` verifies parity and measures before choosing.
- QNN/Vitis AI/OpenVINO NPU models usually need static shapes and quantization; unsupported ops may still fall back to CPU per node.
- `anynpu serve` serializes accelerator jobs, has no built-in TLS and serves ONNX/bundles only; use a token and TLS reverse proxy for remote access.
- Synthetic/custom calibration quality determines quantization accuracy; validate prepared outputs against the original float model.
- Hugging Face→ONNX export needs Optimum and may need `--task`; TorchScript→ONNX export requires static input shapes and float32 dummy inputs.
- TorchScript archives, joblib/scikit-learn pickles and ONNX models are code-like input; only load models from trusted sources.

## Checksums

`SHA256SUMS` lists the SHA-256 checksums of the wheel and source archive:

```bash
sha256sum -c SHA256SUMS
```

## License

MIT. See `LICENSE`. AnyNPU is not affiliated with or endorsed by Apple, Qualcomm, Intel, AMD, Microsoft, Huawei, Google, Hugging Face or other vendors; all trademarks belong to their owners.
