# Writing an AnyNPU provider plugin

AnyNPU ships built-in support for Core ML, QNN, OpenVINO (plugin and legacy),
Vitis AI, NNAPI and the common GPU/CPU EPs. New ONNX Runtime execution
providers can be added without modifying AnyNPU by publishing a provider spec
through the `anynpu.providers` entry-point group.

## 1. Implement the provider spec

```python
# my_npu/plugin.py
from anynpu.models import NPU, ProviderSpec

def provider():
    return ProviderSpec(
        id="my-npu",                              # CLI uses this id / alias-free name
        name="My NPU (ONNX Runtime)",
        tier=NPU,                                 # "npu" | "gpu" | "cpu"
        priority=85,                              # base score; built-ins: 96..10
        runtime="ort",                            # classic ORT execution provider
        ep_names=("MyNpuExecutionProvider",),     # names from ort.get_available_providers()
        vendors=("mynpu",),                       # hardware vendor ids it accelerates
        summary="My NPU via its ONNX Runtime execution provider.",
        install_hints=(
            ("windows-*", "pip install my-npu-runtime"),
            ("linux-*", "Install my-npu-runtime and the kernel driver"),
            ("*", "See https://vendor.example/docs"),
        ),
        homepage="https://vendor.example/docs",
        notes="Models must be static-shaped.",
        quantized_model_hint=True,
    )
```

### Field reference

| Field | Meaning |
|---|---|
| `id` | Unique identifier used by `--provider`, tuning cache and JSON. Must not collide with built-ins unless you intend to replace one (`register(spec, replace=True)`). |
| `name` | Human-readable display name. |
| `tier` | `"npu"`, `"gpu"` or `"cpu"`. NPU-tier providers are preferred by ranking and are the only ones allowed under `--strict-npu`. |
| `priority` | Base ranking score. Built-ins use: Core ML 96, QNN 93, OpenVINO 92, Vitis AI 90, CUDA 82, ROCm 79, DirectML 76, NNAPI 60, CPU 10. |
| `runtime` | `"ort"` uses classic `providers=[(ep_name, options)]`; `"openvino"` is reserved for AnyNPU's OpenVINO plugin/legacy handling. |
| `ep_names` | Tuple of `get_available_providers()` names to look for, in preference order. First match wins. |
| `vendors` | Hardware vendor ids (`intel`, `amd`, `qualcomm`, `apple`, `hailo`, ...) used for the hardware-match bonus. Leave empty for vendor-neutral providers. |
| `install_hints` | Tuple of `(platform_key, hint)`. Keys are checked in order: exact `system-arch` (e.g. `windows-arm64`, `linux-x64`, `macos-arm64`), then `system-*`, then `*`. Architectures are normalized (`amd64` → `x64`, `aarch64` → `arm64`). |
| `summary`, `homepage`, `notes` | Documentation surfaced in `doctor --json` and reports. |
| `quantized_model_hint` | Informational flag. |
| `contract_version` | Must equal the current backend contract version (`1`); `register()` validates it and raises `ProviderContractError` on mismatch. |
| `min_ort_version` | Optional minimum ONNX Runtime version; the provider is reported unavailable with a clear reason when the installed runtime is older. |

## 2. Register the entry point

In the plugin package's `pyproject.toml`:

```toml
[project.entry-points."anynpu.providers"]
my_npu = "my_npu.plugin:provider"
```

The entry point may return a single `ProviderSpec` or an iterable of them.
`anynpu doctor`, `anynpu providers`, ranking and the Python API load it
automatically. Plugin load failures are recorded and shown at the bottom of
`anynpu doctor` instead of crashing the CLI.

Programmatic registration is also available:

```python
from anynpu.providers import register, unregister
register(my_spec)                 # or register(spec, replace=True)
unregister("my-npu")
```

## 3. How your provider is used

- `doctor` / `providers` list it with its install hint and readiness.
- Availability: any `ep_names` entry present in `ort.get_available_providers()`
  makes it a candidate; session creation is the final validator.
- Ranking adds the hardware-match bonus:
  - matching confirmed NPU vendor: +30
  - matching inferred NPU vendor: +12
  - a different NPU vendor was detected: −45
  - no NPU detected at all: −15 (the EP is still tried, because detection may
    be incomplete on exotic systems)
- Under auto-tuning, your provider is benchmarked like any other candidate and
  must match the CPU reference outputs within `--atol`/`--rtol` before it can
  be selected.
- Session creation passes AnyNPU's default options (none for unknown
  providers) merged with any `--provider-option key=value` overrides. Keys
  beginning with `session.` are applied through
  `SessionOptions.add_session_config_entry`; the rest are passed to your EP.

## 4. Hardware detection for a brand-new NPU

Built-in detection recognizes Apple Silicon, Intel Core Ultra / AI Boost,
Qualcomm Snapdragon / Hexagon, AMD Ryzen AI / XDNA, Hailo, Huawei Ascend and
Rockchip RKNN. A third-party plugin can still be selected automatically when no
other NPU is detected, or explicitly with `--provider my-npu`. For full
integration (confirmed hardware detection and scoring bonus), construct the
driver with your own report:

```python
from anynpu import NPUDriver
from anynpu.models import NPU, HardwareDevice, HardwareReport
from anynpu.runtime import discover_runtime

hardware = HardwareReport(
    system="Linux", release="...", machine="aarch64", processor="My SoC",
    devices=[HardwareDevice(
        kind=NPU, vendor="mynpu", name="My NPU", confidence="confirmed",
        source="vendor sysfs probe", runtime_hint="my-npu",
    )],
)
driver = NPUDriver(hardware=hardware, runtime=discover_runtime())
```

## 5. Notes and limits of the plugin contract

- Plugins add **ONNX Runtime execution providers** (classic provider lists).
  A non-ORT inference engine would need a core backend adapter — it is not
  covered by this entry-point contract yet.
- Plugin loading is isolated: an import error, factory exception, non-iterable
  result, invalid `ProviderSpec` or duplicate provider id is recorded in
  `plugin_diagnostics()` (shown by `anynpu doctor` and
  `anynpu capabilities --json`) instead of crashing discovery. A broken plugin
  also cannot abort fallback during session creation; each failed attempt is
  recorded.
- Capability declarations for plugin providers are conservative
  (`implemented_hardware_validation_pending` when available) and never claim
  zero-copy or training support without evidence.
- OpenVINO-style plugin EPs that require `OrtEpDevice` binding
  (`add_provider_for_devices`) are handled specifically for OpenVINO in
  `runtime.py`; other device-bound plugin EPs need similar handling.
- Custom training plugins are currently detected by PyTorch namespace
  (`torch_npu`, `torch_mlu`, `habana_frameworks`); a generic training-plugin
  registry is not yet exposed.
- Provider ids beginning with `session.` or containing `:` are discouraged;
  ids are used as CLI provider names and cache values.

## 6. Testing checklist

1. Simulate the runtime without hardware: create a fake ONNX Runtime module
   exposing `get_available_providers()` containing your EP and an
   `InferenceSession` that records `providers`/options. The test suite in
   `tests/test_session.py` shows a complete fake.
2. Verify ranking with `rank_candidates(runtime, hardware, requested="my-npu")`.
3. Verify option merging: defaults → `--provider-option` overrides →
   `session.*` routing.
4. Verify install hints for each OS/arch combination.
5. Run `anynpu doctor --json` and confirm your provider appears with the
   expected reason and score.
