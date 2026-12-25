# Provider setup guide

This page explains, per accelerator family, what AnyNPU expects to find on the
machine, what it configures, and what to do when an NPU is detected but the
provider is not ready. Run `anynpu doctor` and `anynpu doctor --json` first;
the install hints you see there are generated for your exact OS/architecture.

> Only install **one** ONNX Runtime distribution per environment. They all
> provide the `onnxruntime` Python module: `onnxruntime`, `onnxruntime-qnn`,
> `onnxruntime-openvino`, `onnxruntime-directml`, `onnxruntime-gpu`.

---

## Apple Neural Engine (`coreml`)

**Platform:** macOS on Apple Silicon (M1/M2/M3/M4 families). Intel Macs have no ANE.

**Install**

```bash
pip install -e ".[coreml]"     # installs onnxruntime; CoreML EP is in the official macOS wheel
anynpu doctor
```

**What AnyNPU does**

- Detects the ANE as confirmed hardware on macOS arm64 (inferred from the CPU
  string on other hosts).
- Configures `CoreMLExecutionProvider` with:
  - `ModelFormat=MLProgram`
  - `MLComputeUnits=CPUAndNeuralEngine` for `latency`/`efficiency`, `ALL` for `throughput`
  - `RequireStaticInputShapes=0`, `EnableOnSubgraphs=0`
  - `ModelCacheDirectory=<cache>/coreml` when `--cache` / `--cache-dir` is used
- Falls back to CPU if Core ML rejects the session.

**Model notes**

- Core ML partitions unsupported operators back to CPU. `anynpu tune` verifies
  outputs and times the real result, so a model with many unsupported ops may
  legitimately select CPU.
- Apple does not expose the ANE to PyTorch for training. `anynpu train` uses
  MPS when available, otherwise CPU; inference uses the ANE through Core ML.

**Troubleshooting**

- `CoreMLExecutionProvider` missing from `onnxruntime.get_available_providers()`:
  you are probably using a non-macOS or custom ONNX Runtime build. Reinstall
  `onnxruntime` on macOS.
- Session creation fails on an Intel Mac with `CPUAndNeuralEngine`: fallback to
  CPU is automatic; use `--provider cpu` to skip the Core ML attempt.

---

## Qualcomm Hexagon NPU (`qnn`)

**Platform:** Windows on Snapdragon (ARM64) is the primary Python wheel target.
Linux and Android require an ONNX Runtime build with `--use_qnn` and the QNN SDK
or a vendor-provided runtime.

**Install (Windows ARM64)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e ".[qnn]"       # onnxruntime-qnn
anynpu doctor
```

Per ONNX Runtime's documentation, the official `onnxruntime-qnn` wheel targets
Windows ARM64 with Python 3.11 and NumPy ≥ 1.26.4. On Windows x64 the same
package is used for quantizing models; inference happens on the Snapdragon
device. Install the latest Qualcomm NPU driver from Windows Update or your PC
vendor.

**What AnyNPU does**

- Detects `QNNExecutionProvider` in ONNX Runtime.
- Leaves QNN's default HTP backend in place (the NPU path) and applies:
  - `latency`: `htp_performance_mode=burst`, `htp_graph_finalization_optimization_mode=3`
  - `throughput`: `htp_performance_mode=sustained_high_performance`, `htp_graph_finalization_optimization_mode=3`
  - `efficiency`: `htp_performance_mode=power_saver`, `htp_graph_finalization_optimization_mode=2`
- Any option can be overridden with `--provider-option`. For example:

  ```bash
  anynpu run model.onnx --provider qnn \
    --provider-option htp_performance_mode=high_performance
  anynpu run model.onnx --provider qnn \
    --provider-option session.disable_cpu_ep_fallback=1
  ```

**Model requirements**

- HTP is built for quantized (QDQ) models with static shapes. Use ONNX Runtime
  quantization tools or Qualcomm AI Hub / QAIRT to produce a QDQ model before
  benchmarking. `anynpu inspect` warns about dynamic dimensions and float32
  inputs.
- Unsupported operators are not offloaded to the HTP. With
  `session.disable_cpu_ep_fallback=1` AnyNPU/session creation fails instead of
  silently running part of the graph on CPU — useful for verifying true NPU
  coverage.
- QNN HTP Subsystem Restart (SSR) errors can happen at run time; recreate the
  session if your application sees such an error.

**Caching**

With `--cache`, AnyNPU automates QNN's EP context binary cache. On the first
session it sets `ep.context_enable=1`, `ep.context_file_path=<cache>/qnn/<model-hash>_ctx.onnx`
and `ep.context_embed_mode=1`; QNN compiles the graph and writes an embedded
context model. Later sessions load that compiled context model directly. If
QNN rejects the context options, AnyNPU retries without them; if a cached
context becomes unreadable (driver/runtime change), the stale file is removed
and the session falls back to the original model for that run.

You can still control context caching yourself with `--provider-option
ep.context_enable=...`, `ep.context_file_path=...`, or `ep.context_embed_mode=...`
(these keys are routed to ORT session config).

**Troubleshooting**

- Provider "not available": `QNNExecutionProvider` is not in your ONNX Runtime
  build. Install `onnxruntime-qnn` in a clean environment (remove other
  `onnxruntime*` distributions first).
- Wheel requires Python 3.11 on Windows ARM64; using another Python version may
  make pip fall back to another package or fail to find a compatible wheel.
- `doctor` shows the NPU as inferred if the Windows PnP probe did not return a
  device. Check Device Manager → Neural processors and update the Qualcomm driver.

Reference: [ONNX Runtime QNN EP](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html).

---

## Intel NPU / AI Boost (`openvino`)

**Platform:** Intel Core Ultra PCs. Modern prebuilt plugin wheels cover Windows
x64 and Linux x86_64 (glibc 2.28+). Intel's legacy OpenVINO EP is also
recognized.

**Install**

```bash
pip install -e ".[openvino]"  # onnxruntime>=1.23 + onnxruntime-ep-openvino
anynpu doctor
```

Install the Intel NPU driver for your platform (Windows Update / Intel driver
package; on Linux the `intel_vpu` kernel driver and NPU firmware). The plugin
wheel bundles the OpenVINO and TBB runtime libraries.

To verify what the runtime sees:

```bash
anynpu doctor --json
# runtime.openvino_plugin_devices should include "NPU"
```

**What AnyNPU does**

- If `onnxruntime_ep_openvino` is installed, AnyNPU registers the plugin EP,
  enumerates its `OrtEpDevice`s, and requires a device whose `ov_device`
  metadata is `NPU`.
- The session is created with `add_provider_for_devices([npu_device], options)`.
- Options include `load_config` with:

  ```json
  {"NPU": {"PERFORMANCE_HINT": "LATENCY"}}
  ```

  plus `"CACHE_DIR": "<cache>/openvino"` when caching is enabled.
- A user-supplied `load_config` via `--provider-option` replaces AnyNPU's
  default. Other plugin options (`reshape_input`, `enable_causallm`, ...) are
  passed through.
- If the legacy `OpenVINOExecutionProvider` is present without the plugin,
  AnyNPU sets `device_type=NPU`, adds `cache_dir` when caching, and disables
  ONNX Runtime graph optimization for that session as Intel's legacy guide
  recommends.
- If the plugin is loaded but enumerates only CPU/GPU (no NPU), the provider is
  reported as unavailable with the reason "no NPU"; it is not silently treated
  as NPU acceleration.

**Model notes**

- Static shapes and FP16 are preferred. Bound dynamic dimensions with
  `--provider-option reshape_input=input[1,8]` (plugin syntax: `name[dims]`,
  ranges like `input[1..8,3,224,224]`).
- Unsupported ops stay on the CPU EP.

**Troubleshooting**

- Plugin wheel not available for your OS/arch: use Intel's legacy
  `onnxruntime-openvino` wheel or build ONNX Runtime with `--use_openvino`.
- `onnxruntime-ep-openvino` import/registration error: check that
  `onnxruntime>=1.23.0` is installed and that no other ONNX Runtime wheel is
  shadowing it.
- NPU driver missing: the plugin may enumerate CPU/GPU only. Install the Intel
  NPU driver and re-run `anynpu doctor`.

Reference: [ONNX Runtime OpenVINO EP](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)
and the [OpenVINO plugin EP user guide](https://github.com/onnxruntime/onnxruntime-ep-openvino/blob/main/docs/UserGuide.md).

---

## AMD Ryzen AI NPU (`vitisai`)

**Platform:** AMD Ryzen AI PCs (Ryzen 7040/8040/200/300 series and newer with
an XDNA NPU). AMD distributes the Vitis AI EP through Ryzen AI Software.

**Install**

1. Install AMD Ryzen AI Software for Windows (or the Linux equivalent) and the
   Ryzen AI NPU driver.
2. Install AnyNPU into the Python environment that has the Ryzen AI ONNX Runtime:

   ```bash
   pip install -e .
   anynpu doctor
   ```

3. `VitisAIExecutionProvider` must appear in `anynpu providers`.

**What AnyNPU does**

- Detects `VitisAIExecutionProvider`.
- Passes `log_level=error`.
- With `--cache`, passes `cache_dir=<cache>/vitisai` and a deterministic
  `cache_key` derived from the model SHA-256, so later session creations reuse
  the compiled executable.
- If the runtime rejects cache options, the session is retried without them.

**Model notes**

- The model is compiled for the NPU when the session is created; this can take
  minutes for the first run. Keep `--cache` enabled for repeated runs.
- INT8 or BF16 quantized models with static shapes are the intended workload;
  see AMD Quark, Vitis AI Quantizer or Olive in AMD's documentation.
- If the session cannot be compiled, AnyNPU falls back to GPU/CPU depending on
  what other EPs are installed.

Reference: [ONNX Runtime Vitis AI EP](https://onnxruntime.ai/docs/execution-providers/Vitis-AI-ExecutionProvider.html).

---

## Android NNAPI (`nnapi`)

NNAPI is Android's unified accelerator API; the vendor driver decides whether
an op runs on the NPU, DSP, GPU or CPU.

Python wheels for desktop OSes do not normally include `NNAPIExecutionProvider`.
Use an ONNX Runtime Android package built with NNAPI (for example the Maven
`com.microsoft.onnxruntime` AAR in an Android app, or a Python build with NNAPI
inside Termux/Chaquopy). When `NNAPIExecutionProvider` is present, AnyNPU treats
it as an NPU-tier provider, benchmarks it and verifies parity before it can win
auto-tuning.

`anynpu devices` on Android reports NNAPI accelerators as inferred when the
specific NPU cannot be identified; Qualcomm SoCs are reported as Hexagon NPUs.

---

## Other NPU silicon (Huawei Ascend, Hailo, Rockchip RKNN)

AnyNPU's hardware detector recognizes Huawei Ascend, Hailo and Rockchip RKNN
accelerators (see `anynpu devices`). Dedicated PyPI execution-provider builds
for these are not bundled as built-in providers, so `anynpu doctor` reports the
hardware and recommends CPU/GPU until you supply a vendor ONNX Runtime build
and register its EP through a [provider plugin](PLUGINS.md). For example, with
Huawei's ONNX Runtime build that includes the CANN EP:

```python
from anynpu.models import NPU, ProviderSpec
from anynpu.providers import register

register(ProviderSpec(
    id="cann", name="Huawei Ascend NPU (CANN)", tier=NPU, priority=88,
    # Use the exact name printed by onnxruntime.get_available_providers() in
    # your vendor build (for example "CANNExecutionProvider" in some Ascend builds).
    ep_names=("CANNExecutionProvider",), vendors=("huawei",),
    summary="Ascend NPU via the CANN execution provider.",
    install_hints=(("*", "Use the Ascend ONNX Runtime build with CANN EP and install the CANN driver."),),
))
```

Huawei Ascend also has first-class **training** support in AnyNPU: install
`torch_npu` and `anynpu train` selects `npu:0` ahead of every GPU.

---

## GPU fallbacks (`cuda`, `rocm`, `directml`) and CPU

These are not required for NPU inference but make AnyNPU useful on machines
without a usable NPU EP, and they serve as fallback steps when an NPU session
fails.

- **CUDA**: `pip install -e ".[cuda]"` (`onnxruntime-gpu`) on Windows/Linux x64
  with an NVIDIA driver. AnyNPU also reads extra options from
  `--provider-option`.
- **ROCm / MIGraphX**: use an ONNX Runtime ROCm build on Linux. AnyNPU checks
  for `MIGraphXExecutionProvider` then `ROCMExecutionProvider`.
- **DirectML**: `pip install -e ".[directml]"` on Windows 10 1903+. AnyNPU
  configures sequential execution and disables memory-pattern optimization as
  the DirectML EP requires. DirectML supports opsets up to 20.
- **CPU**: always present in ONNX Runtime; used as the parity reference by
  `bench` and `tune`.

---

## Model readiness checklist

1. `anynpu inspect model.onnx`
   - Static input shapes? Dynamic dimensions are flagged; QNN HTP, Vitis AI and
     Intel NPU prefer fixed shapes.
   - Float32 inputs? Qualcomm HTP and AMD Ryzen AI NPUs give their best
     performance with quantized (QDQ INT8/INT16) models. OpenVINO/Core ML can
     often use FP16 automatically.
2. `anynpu bench model.onnx --runs 30 --warmup 5`
   - Look at the `Status` and `Max diff` columns.
   - A provider that fails parity is not selected by `tune`.
   - For quantized models, loosen tolerance if accuracy is acceptable, e.g.
     `--atol 0.05 --rtol 0.05`.
3. `anynpu tune model.onnx --cache`
   - Cache compiled models (where supported) and the winning provider.
4. `anynpu run model.onnx --json`
   - Check `provider.id`, `provider.ep_used`, `attempts`, and `cache_retry`.

Provider-level debugging tips:

- `--strict-npu` fails when no NPU-tier provider can run; this separates
  "silently fell back to CPU" from "the NPU actually ran".
- `--no-fallback --json` surfaces session-creation errors for the top candidate.
- `--provider-option session.disable_cpu_ep_fallback=1` (where supported) makes
  ORT reject partial CPU fallback for unsupported ops.
