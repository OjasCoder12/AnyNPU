# AnyNPU 1.0.0

**First production release of AnyNPU: a cross-platform NPU runtime driver and universal model runtime with accelerated ONNX inference, low-RAM staged execution, adaptive training acceleration, a Rust CPU LLM engine, a PyTorch/Triton accelerator LLM backend, a local web console with multi-turn chat, and desktop apps for macOS (arm64 and Intel), Windows (x64 and ARM64) and Linux (x86_64 and ARM64).**

## Download assets

| Asset | Platform |
|---|---|
| `AnyNPU-Console-1.0.0-macOS-arm64.dmg` | macOS Apple Silicon (arm64) desktop app |
| `AnyNPU-Console-1.0.0-macOS-x86_64.dmg` | macOS Intel (x86_64) desktop app |
| `AnyNPU-Console-1.0.0-windows-x86_64.exe` | Windows x86_64 desktop app |
| `AnyNPU-Console-1.0.0-windows-arm64.exe` | Windows ARM64 desktop app |
| `AnyNPU-Console-1.0.0-linux-x86_64.tar.gz` | Linux x86_64 desktop app (standalone executable + `.desktop` entry) |
| `AnyNPU-Console-1.0.0-linux-arm64.tar.gz` | Linux ARM64 desktop app (standalone executable + `.desktop` entry) |
| `anynpu-1.0.0-py3-none-any.whl` | Python wheel |
| `anynpu-1.0.0.tar.gz` | Python source archive |
| `SHA256SUMS` | SHA-256 checksums for the wheel and source archive |
| `SHA256SUMS-desktop.txt` | SHA-256 checksums for all six desktop apps |

The desktop bundle starts the local console on `127.0.0.1:8766` (or a free port), opens it in the browser and shows a small control window. It bundles the web assets, the committed benchmark results, numpy and the native Rust LLM library; Torch/transformers are excluded to keep downloads small. The macOS DMG is ad-hoc signed and not notarized, so the first launch on another Mac may need right-click → Open (or `xattr -dr com.apple.quarantine "/Applications/AnyNPU Console.app"`).

## Highlights

### Local web console and desktop app

- `anynpu web` — stdlib-only loopback HTTP console with four tabs:
  - **Local model auto-detection**: scans `./models`, `~/models`, `~/Models`, `~/.anynpu/models`, the Hugging Face cache and `--models-dir`/`ANYNPU_MODELS_DIRS` locations, fills empty model fields with the default or first detected model, and lists detected models in the chat, generate and live-benchmark pickers (`GET /api/models`).
  - **Chat**: multi-turn conversations with a local model through the Torch/Rust engine, per-conversation system prompt and sampling controls, conversation sidebar (new/rename/delete), auto titles, safe markdown-lite rendering with copy buttons and fenced code blocks, regenerate last reply, Markdown export, browser-local history, and automatic context trimming (`POST /api/chat`).
  - **Benchmarks**: committed Colab T4 and Apple M1 results, single-stream comparison, metric-switchable batch-scaling chart, searchable/sortable/paginated results table with CSV/JSON export, and a **live benchmark** runner (`POST /api/bench`) that measures a local model on the current machine.
  - **Generate**: keyboard-accessible model directory combobox with recent model suggestions, auto-growing prompt composer, backend/token/repeat-penalty controls, copy/download output, and browser-local session history (`POST /api/generate`).
  - **System**: live environment and backend status, backend cards, HTTP API reference and diagnostics export.
- `anynpu-desktop` — same console wrapped in a tiny native launcher (browser + control window), packaged with PyInstaller for macOS, Windows and Linux.
- Security: loopback-only by default, no authentication, validated request bodies capped at 1 MiB, serialised generation with a 3-engine warm cache.

### Fast LLM execution

- **PyTorch accelerator backend (`anynpu.torch_llm`)**: Hugging Face causal LMs on CUDA/MPS/CPU with fp16/bf16/fp32, SDPA attention, batched greedy decode, CUDA-event timing and GPU utilization sampling.
- **Triton int8 single-stream decoder (`anynpu.torch_llm_triton`)**: fused int8 weight-only GEMV (group 64), RMSNorm/residual fusion, RoPE + static KV cache + GQA attention and CUDA-graph decode for greedy batch-1 Llama-family generation (up to 256 positions).
- **Verified on a Colab Tesla T4** (SmolLM-135M, 32 tokens, prompt Hello):
  - AnyNPU single-stream: **708.84 tok/s median**, 717.14 best (5-run verification 709.15 / 713.68), using int8 group-64 weight-only quantization (higher precision than Ollama Q4_0), greedy decode, ≤256 positions.
  - Ollama `smollm:135m` on the same runtime: **521.82 tok/s median**, 528.93 best over 30 cycles → AnyNPU is **1.36× faster single-stream**.
  - AnyNPU batched aggregate (fp16 batched path): **19,519.67 tok/s median** at batch 1024 (best 19,527.49, 99.9% avg / 100% max GPU utilization, 37.41× Ollama single-stream); batch 1536 measured 19,425.83 tok/s. Earlier same-day runs reached ~21.5k tok/s.
- **Optimized Rust CPU LLM engine (`anynpu-llm`)**: F32/Q8/Q4 block-64 weights, ARMv8.2 SDOT kernels (bias-corrected 4-row Q4 decode), NEON activation quantization/RMSNorm, group-3 fused attention, fused QKV/gate-up projections, cached RoPE, vectorized SiLU/softmax, paged KV cache with prefix caching, continuous batching/chunked prefill, streaming/cancellation and repeat penalty.
- **Verified on Apple M1 (CPU-only)**: AnyNPU Q4 block-64 **441.5 tok/s aggregate mean** vs Ollama Q4_0 **396.2 tok/s** over a public 30-cycle counterbalanced run (**+11.5% aggregate, +12.3% paired median**, 22/30 paired wins, best 551.3 vs 490.6 tok/s). Shared-machine load varies results.

### Platform and runtime foundations

- **Capability contracts**: versioned `ProviderSpec` (contract v1, optional `min_ort_version`), validated plugin loading with isolated failures, per-backend `BackendCapabilities` with honest `implemented_and_verified` vs `implemented_hardware_validation_pending` labels, provider conformance checks and `anynpu capabilities --health-check`.
- **Execution proof**: `anynpu profile` parses real ONNX Runtime traces into per-op provider attribution, partitions, transfer events and `NPU_FULL`/`GPU_FULL`/`CPU_FULL`/`HYBRID`/`FALLBACK`/`UNKNOWN` states (unknown stays `UNKNOWN`).
- **Confidence-aware benchmarking/tuning**: 14 workload dimensions, repeated trials with warmup, bootstrap 95% median CI, `--min-improvement` margin and workload-keyed cache invalidation.
- **Adaptive Training Engine (`anynpu train --demo --trials N`)**: profiles the device, searches up to 100 acceleration policies (precision, micro-batch × accumulation, optimizer mode, CPU threads, oneDNN, TF32, fp16 reduction, channels_last, compile), diagnoses bottlenecks and trains with the winning policy; policies and search reports saved as JSON.
- **LoRA/QLoRA (`anynpu.lora`)**: pure-PyTorch `LoRALinear`/`QLoRALinear` with NF4 codebook, injection, merging and adapter save/load; training capability probes separate inference and training support.
- **Low-RAM staged ONNX execution (`anynpu lowram`, `--low-memory`)**: disk-backed stage plans, one-stage default LRU cache, memory budgets, activation release and automatic plan reuse.
- **Universal model interface**: ONNX/bundles, Hugging Face pipelines, TorchScript and scikit-learn through `AutoModel`/`anynpu infer`, plus `anynpu import`, `prepare`, `serve` with warm sessions, bearer-token auth and JSON/NPZ API.

## Install

From the release assets (pick one ONNX Runtime extra plus any optional capabilities):

```bash
# Apple Silicon Mac (Core ML / Neural Engine)
pip install "anynpu-1.0.0-py3-none-any.whl[coreml]"

# Windows on Snapdragon (official onnxruntime-qnn wheel currently targets Python 3.11 on ARM64)
pip install "anynpu-1.0.0-py3-none-any.whl[qnn]"

# Intel Core Ultra (Windows x64 / Linux x86_64)
pip install "anynpu-1.0.0-py3-none-any.whl[openvino]"

# CPU-only / generic
pip install "anynpu-1.0.0-py3-none-any.whl[ort]"
# Or from source:
pip install "anynpu-1.0.0.tar.gz[ort]"
```

Optional extras: `prepare`/`lowram` (`onnx`), `hf` (transformers + huggingface-hub + torch), `sklearn`, `train` (torch), `cuda`, `directml`.

```bash
anynpu doctor
anynpu demo
anynpu web --model /path/to/SmolLM-135M
anynpu-desktop
anynpu llm info
python scripts/smoke_test.py
```

Verify downloads before use:

```bash
sha256sum -c SHA256SUMS                 # wheel + source archive
sha256sum -c SHA256SUMS-desktop.txt     # desktop apps
```

## Verification performed for this release

- Python base suite: **372 passed, 24 skipped** (skips require optional `onnx` or torch extras); optional-tools suite: **396 passed**.
- Rust workspace: **81 passed**; release build succeeds; native library bundled into all desktop apps.
- Smoke test: **20 passed, 0 failed, 1 skipped** without `onnx`.
- Web console: `node --check` and Hallmark `sloplint --scope app` clean; browser-tested auto-detected model pickers, chat, generation, output/history and live benchmark flows; web/desktop tests **10 passed**; ruff clean.
- Desktop builds: macOS arm64 DMG built locally and verified (`hdiutil verify`); all six desktop jobs (macOS arm64/x86_64, Windows x64/ARM64, Linux x86_64/ARM64) passed in GitHub Actions; SHA-256 checksums verified for every artifact. Windows, Linux and Intel macOS apps were built in CI (not executed on those operating systems here).
- Benchmarks: raw T4 data in `benchmarks/smollm-135m-t4-colab.json`; M1 CPU data in `benchmarks/smollm-135m-m1-cpu.json`; full method/caveat notes in `docs/COLAB_T4.md` and `benchmarks/README.md`.

## Known limitations

- Single-stream Triton decode is greedy-only and limited to 256 cache positions; other sampling settings and longer sequences fall back to fp16 paths; batched decode stays fp16.
- Single-stream AnyNPU uses int8 group-64 weights (higher precision than Ollama's Q4_0), so that comparison is not bit-for-bit quantization-equivalent; exact measurements and caveats are documented.
- CPU throughput varies with shared-machine load; Q4 is lossy and SmolLM-135M greedy output needs repeat penalty 1.1 (Q8/F32 are quality modes).
- The desktop bundle uses the Rust CPU LLM engine and reports the Torch backend unavailable; use the Python package with `anynpu[hf]` for CUDA/Torch generation or chat. Chat conversations are stored only in the browser; long chats are trimmed server-side to the model context window and trimmed turns are reported in the response.
- NPU acceleration depends on vendor runtime/EP support; multiple vendor EP/training paths are declared `implemented_hardware_validation_pending` and covered by simulated-runtime contract tests rather than physical vendor hardware here. Core ML EP trace attribution does not prove ANE-vs-GPU placement.
- AnyNPU is a user-mode runtime layer, not a kernel-mode driver; vendor drivers/runtimes must be installed separately. TorchScript/sklearn/ONNX models are code-like inputs; load only trusted models.

## License

MIT. See `LICENSE`. AnyNPU is not affiliated with or endorsed by Apple, Qualcomm, Intel, AMD, Microsoft, Huawei, Google, Hugging Face, NVIDIA or other vendors; all trademarks belong to their owners.
