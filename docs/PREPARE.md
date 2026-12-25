# Model preparation for NPUs (`anynpu prepare`)

NPU execution providers give their best performance with **static shapes** and
**quantized** models, and several of them (QNN HTP, Vitis AI, OpenVINO NPU)
require or strongly prefer them. `anynpu prepare` turns a float ONNX model (or an ONNX bundle directory created
by `anynpu import`) into an NPU-ready one:

1. **Fix dynamic dimensions** to concrete shapes (`--batch-size`, `--shape`).
2. **Quantize** to QDQ (`--format qdq`, static quantization with calibration
   data) or weight-only dynamic quantization (`--format dynamic`).
3. Validate the result, report its inputs/outputs, sizes and any remaining
   dynamic dimensions.

Requires the optional `onnx` package:

```bash
pip install -e ".[prepare,ort]"     # or .[prepare,coreml] / .[prepare,qnn] / ...
```

The base package works without it; only `prepare` needs `onnx`.

## Static shapes

```bash
# Fix/override the batch dimension of every input
anynpu prepare dynamic.onnx -o static.onnx --format none --batch-size 4

# Full shape override for specific inputs (wins over --batch-size for that input)
anynpu prepare model.onnx -o static.onnx --format none \
  --shape images=1,3,224,224 --shape masks=1,1,224,224
```

- `--batch-size N` sets the first dimension of every input to `N`, including
  inputs whose batch dimension was already fixed (so you can change a
  batch-1 model to batch 8).
- `--shape INPUT=d0,d1,...` (or `d0xd1x...`) sets a complete shape for that
  input and takes precedence over `--batch-size`.
- Dynamic non-batch dimensions must be supplied with `--shape INPUT=...`;
  otherwise preparation stops with an explicit message naming the input.
- AnyNPU runs ONNX shape inference after fixing inputs so intermediate and
  output shapes become static too. If a custom op prevents inference, the
  report lists remaining dynamic dimensions in `unresolved_dynamic_dims`.

## QDQ quantization

`--format qdq` (the default) uses ONNX Runtime static quantization with
`QuantFormat.QDQ`: `QuantizeLinear`/`DequantizeLinear` pairs wrap weights and
activations, which is the format QNN HTP and Vitis AI consume.

```bash
# Quick smoke run with synthetic calibration data (default 32 samples)
anynpu prepare model.onnx -o model.qdq.onnx --format qdq --samples 64

# Recommended: quantize with representative real inputs
anynpu prepare model.onnx -o model.qdq.onnx --format qdq --calibration calib.npz \
  --batch-size 1 --activation uint16
```

Options:

| Option | Default | Notes |
|---|---|---|
| `--format qdq` | default | Static QDQ quantization. |
| `--activation uint8\|uint16` | `uint8` | Activation quantization type. QNN documentation often recommends `uint16` activations for accuracy; on opsets < 21 this uses `com.microsoft` QDQ ops, which QNN supports. |
| `--weight uint8\|int8` | `uint8` | Weight quantization type. `int8` is also common for other runtimes. |
| `--per-channel` | off | Per-channel weight scales (usually more accurate; verify your EP supports it). |
| `--samples N` | `32` | Synthetic calibration batches count, rounded up to whole batches. Ignored when `--calibration` is given. |
| `--calibration DATA.npz` | none | Real calibration inputs (format below). |
| `--seed N` | `0` | Seed for synthetic calibration data. |
| `--batch-size`, `--shape` | none | Also fixes shapes in the saved model. |

### Calibration data format

`--calibration` takes an `.npz` file with one numeric array per model input,
named exactly like the input. Each array has a leading sample dimension
followed by the input shape **without its batch dimension**:

```python
import numpy as np

# Model input "x" has shape ["N", 8] (or [1, 8])  ->  calibration array shape (N, 8)
calibration = np.load("my_images.npy")            # e.g. shape (128, 3, 224, 224)
np.savez("calib.npz", x=calibration)

# Multiple inputs: one array per input, all with the same sample count N
np.savez("calib.npz", images=images, masks=masks)
```

- If the model's first dimension is fixed to `B` (or `--batch-size B` is
  given), samples are grouped into batches of `B`; a partial final batch is
  zero-padded for calibration only and the reported sample count stays exact.
- If the model's batch dimension is dynamic and no `--batch-size` is given,
  samples are fed one at a time and the saved model keeps its dynamic batch
  dimension (the report warns about remaining dynamic dimensions).
- Fixed non-batch dimensions in the calibration arrays are validated against
  the model; mismatches fail before quantization starts.

Real calibration data matters: random tensors calibrate activation ranges
poorly, which can cost accuracy. Synthetic calibration is a fast way to check
that the pipeline works and to produce a structurally valid QDQ model.

## Dynamic quantization

```bash
anynpu prepare model.onnx -o model.dynamic.onnx --format dynamic --weight int8
```

Dynamic quantization needs no calibration data and is fast, but it is **not**
QDQ (weights are quantized dynamically at runtime while activations stay
float). It is useful for CPU/GPU transformer MatMul speedups and as a fallback;
prefer `--format qdq` for QNN/Vitis AI NPUs. Shapes can be fixed at the same
time with `--batch-size` / `--shape`.

## What gets reported

`anynpu prepare ... --json` (and the Python API) returns:

```json
{
  "input_model": "...", "output_model": "...",
  "format": "qdq", "quantized": true, "shapes_fixed": true,
  "activation": "uint16", "weight": "uint8", "per_channel": false,
  "calibration": "file", "calibration_samples": 128,
  "original_size_bytes": 123456, "result_size_bytes": 34567,
  "inputs": [{"name": "x", "shape": [1, 8], "type": "float32"}],
  "outputs": [{"name": "y", "shape": [1, 4]}],
  "shapes": {"x": [1, 8]},
  "unresolved_dynamic_dims": [],
  "notes": ["Calibration data loaded from calib.npz.", "Validate accuracy after quantization: ..."]
}
```

Python API:

```python
from anynpu.prepare import prepare_model

report = prepare_model(
    "model.onnx", "model.qdq.onnx",
    quantize="qdq",
    activation="uint16", weight="uint8", per_channel=False,
    calibration="calib.npz",
    batch_size=1,
)
print(report.to_dict())
```

## Recommended workflow

```bash
anynpu prepare model.onnx -o model.npu.onnx --format qdq --calibration calib.npz --batch-size 1
anynpu inspect model.npu.onnx
# Compare the prepared model's outputs with the original float model on validation data,
# then verify provider parity and speed:
anynpu bench model.npu.onnx --atol 0.05 --rtol 0.05
anynpu tune  model.npu.onnx --cache --atol 0.05 --rtol 0.05
anynpu serve model=model.npu.onnx --cache --preload
```

Tune tolerance (`--atol`/`--rtol`) to your model's acceptable accuracy change.
`bench`/`tune` compare execution providers against the CPU reference of the
**same prepared model**; they catch broken NPU execution, not calibration
accuracy. Compare prepared-model outputs against the original float model on
your own validation set to measure quantization error.

## Limitations

- Quantization quality depends entirely on calibration data and model
  architecture. Always benchmark accuracy before deploying; the report tells
  you whether random or real calibration was used.
- `onnxruntime.quantization` quantizes supported operators only; unsupported
  ops remain float. Some models need preprocessing/exclusions from ONNX
  Runtime's quantization guidance.
- `uint16` activations on opsets < 21 require `com.microsoft` QDQ ops. QNN
  supports them; other EPs/runtimes may not. Run `anynpu bench` to verify.
- Shape fixing relies on ONNX shape inference. Custom/unknown ops can leave
  output dimensions dynamic; `unresolved_dynamic_dims` lists them.
- Dynamic quantization is not QDQ and generally will not give full NPU
  acceleration on QNN/Vitis AI.
- Input/output data types are not converted; the model must already use types
  supported by your target EP.
