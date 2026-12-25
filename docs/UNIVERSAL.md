# Any model, one interface

NPU execution providers run ONNX graphs, but real projects start from many
formats. AnyNPU handles both sides:

- **ONNX files and bundles** run on the NPU through `NPUDriver` (QNN,
  OpenVINO, Vitis AI, Core ML, NNAPI, CUDA/ROCm/DirectML/CPU).
- **Hugging Face Transformers pipelines**, **TorchScript** models and
  **scikit-learn / joblib** models run through `anynpu infer` / `AutoModel`.
- **`anynpu import`** turns models into portable **AnyNPU bundles**, and can
  convert Hugging Face and TorchScript models to ONNX so they join the full
  NPU pipeline (`run`, `bench`, `tune`, `serve`, `prepare`).
- **Low-RAM staged execution** (`--low-memory` / `AutoModel.load(..., low_memory=True)`)
  splits ONNX models into disk-backed stages and loads one part at a time; see
  [LOWRAM.md](LOWRAM.md).

## Format support matrix

| Source | Auto-detected as | Run command | Accelerator |
|---|---|---|---|
| `.onnx` file | `onnx` | `run`, `infer`, `bench`, `tune`, `serve`, `prepare` | NPU driver |
| AnyNPU ONNX bundle directory | `onnx` | same as above, plus `inspect` / `train-head` | NPU driver |
| `http(s)://.../model.onnx` | `onnx` (via `import`) | `import` then `run` / `infer` / `serve` | NPU driver |
| Hugging Face repo with ONNX files (`hf:org/repo`) | `onnx` (via `import`) | `import` then `run` / `infer` / `serve` | NPU driver |
| Hugging Face Transformers dir / repo | `hf` (pipeline) | `infer`, `AutoModel` | PyTorch accelerator (torch_npu, CUDA, XPU, MPS, DirectML, CPU) |
| Hugging Face → ONNX (`import --format onnx`) | `onnx` via Optimum | all ONNX/NPU commands | NPU driver |
| TorchScript `.pt` / `.pth` / `.torchscript` | `torchscript` | `infer`, `AutoModel` | PyTorch accelerator |
| TorchScript → ONNX (`import --format onnx --input-shape ...`) | `onnx` | all ONNX/NPU commands | NPU driver |
| `.joblib` / `.pkl` (scikit-learn) | `sklearn` | `infer`, `AutoModel` | CPU |

Optional extras:

```bash
pip install -e ".[hf]"          # transformers + huggingface-hub + torch (pipelines, TorchScript, HF downloads)
pip install -e ".[sklearn]"     # scikit-learn + joblib
pip install -e ".[prepare]"     # onnx (shape fixing, quantization, TorchScript→ONNX export)
pip install -e ".[lowram]"      # onnx (low-RAM staged ONNX execution)
pip install -e ".[hf,prepare]"  # pipeline support + ONNX conversion
```

Hugging Face → ONNX export additionally requires Optimum
(`pip install "optimum[exporters]"`; newer PyTorch exporters may also need
`onnxscript`). AnyNPU prints an install hint if it is missing.

## AnyNPU bundles

A bundle is a directory with an `anynpu.json` manifest and the files it
references:

```json
{
  "format": "anynpu-model-bundle-v1",
  "name": "resnet50",
  "framework": "onnx",
  "model": "model.onnx",
  "task": null,
  "source": "hf:org/resnet50-onnx",
  "created_at": "2026-01-01T00:00:00+00:00",
  "anynpu_version": "0.5.0",
  "inputs": [{"name": "input", "shape": [1, 3, 224, 224], "type": "tensor(float)"}],
  "outputs": [{"name": "logits", "shape": [1, 1000], "type": "tensor(float)"}],
  "notes": ["..."]
}
```

Frameworks: `onnx`, `torchscript`, `hf`, `sklearn`.

- ONNX bundles are accepted anywhere an ONNX path is accepted: `run`,
  `bench`, `tune`, `serve`, `prepare`, `inspect`, `train-head`. The model path
  is resolved from the manifest, and tuning/cache fingerprints hash the actual
  ONNX file.
- `model` is a relative path inside the bundle (ONNX, TorchScript, sklearn),
  a local directory reference (`hf` local copy), or a Hugging Face repo id
  (`hf` Hub reference).
- Paths in manifests are confined to the bundle directory; `..` escapes are
  rejected.
- `--force` replaces an existing non-empty output directory. Without it,
  `anynpu import` refuses to overwrite. Builds happen in a staging directory
  and are moved into place only on success.

## `anynpu import`

```bash
anynpu import SOURCE -o BUNDLE [--format auto|onnx|torchscript|hf|hf-onnx|sklearn]
                 [--task TASK] [--input-shape [ARG=]d0,d1,...] [--name NAME] [--force] [--json]
```

Auto-detection:

| Source | Default format | Notes |
|---|---|---|
| local `.onnx` | `onnx` | Copies the model plus ONNX external-data sidecars. |
| local `.pt` / `.pth` / `.torchscript` | `torchscript`, or `onnx` if `--input-shape` is given | TorchScript bundle runs via `infer`; with shapes it is exported to ONNX for NPU execution. |
| local `.joblib` / `.pkl` | `sklearn` | CPU inference. |
| local directory with `config.json` + weights | `hf` | Copies the Transformers directory into the bundle (pipeline inference). |
| local directory with ONNX files (`onnx/model.onnx` or `model.onnx`) | `onnx` | Copies model(s), external data and tokenizer/config companions. |
| `http(s)://.../model.onnx` | `onnx` | Downloads the model; ONNX external-data locations are resolved relative to the URL. |
| `hf:org/repo` or `org/repo` | `hf-onnx` | Lists the repo, downloads the primary ONNX model + external data + companion tokenizer/config files. If the repo has no ONNX files, auto mode falls back to an `hf` pipeline bundle (requires `huggingface-hub`). |
| `hf:org/repo` with `--format hf` | `hf` | Pipeline bundle: stores the repo id and task; weights download on first `infer`. |
| `hf:org/repo` or local HF dir with `--format onnx` | `onnx` | Runs Optimum ONNX export, then creates an ONNX bundle. |

### Converting TorchScript to ONNX

```bash
anynpu import model.pt --format onnx --input-shape x=1,3,224,224 -o vision.anynpu
# multi-input models: repeat --input-shape for each forward() argument
anynpu import two_in.pt --format onnx --input-shape a=1,8 --input-shape b=1,8 -o two.anynpu
```

- Input shapes are static dummy tensors of type float32 used only to trace
  the graph. Dynamic shapes can still be changed later with
  `anynpu prepare BUNDLE -o NEW_BUNDLE --batch-size ...` (if the exported graph
  supports it).
- Without shapes, `.pt` files are bundled as TorchScript and run with
  `anynpu infer` instead.
- The exporter validates the result with ONNX Runtime and records input/output
  shapes in the manifest.

### Hugging Face ONNX repos

```bash
anynpu import hf:onnx-community/example-model -o hf_model.anynpu
anynpu inspect hf_model.anynpu
anynpu tune hf_model.anynpu --cache
anynpu run hf_model.anynpu --input input_ids=@ids.npy
anynpu serve hf_model=hf_model.anynpu --cache --preload
```

- Primary model preference: `onnx/model.onnx`, then `model.onnx`, then the
  shallowest `.onnx` file. Other ONNX files in the same directory (for example
  encoder/decoder splits) are kept.
- Companion files (`config.json`, tokenizer files, processor configs, label
  files, generation config) are downloaded when present.
- External-data files referenced by the downloaded model are fetched when
  listed in the repo.
- Authentication for gated repos: set `HF_TOKEN` in the environment for
  `huggingface_hub`; no token is stored in bundles or manifests.

### Hugging Face → ONNX with Optimum

```bash
anynpu import hf:org/model -o model.anynpu --format onnx --task text-classification
anynpu import ./local-transformers-dir -o model.anynpu --format onnx --task text-classification
```

Runs `optimum-cli export onnx --model SOURCE OUTDIR [--task TASK]` and bundles
the exported files. Use `--task` when the task cannot be inferred; some
architectures require the task explicitly. If Optimum is not installed the
error includes the install command. Export time and memory depend on the model.

## `anynpu infer` and `AutoModel`

`AutoModel` gives every family one Python interface: `describe()`,
`predict(...)`, `predict_json(...)`, and `predict_proba(...)` for scikit-learn.

```python
from anynpu import AutoModel

model = AutoModel.load("model.anynpu", provider="qnn", mode="latency", cache_dir="~/.anynpu/cache")
model = AutoModel.load("hf:org/text-model", task="text-classification", device="cpu")
model = AutoModel.load("vision.anynpu", device="auto")     # TorchScript
model = AutoModel.load("classifier.joblib")
print(model.describe())
```

| Framework | `predict(...)` inputs | `predict(...)` returns |
|---|---|---|
| `onnx` | mapping `{input_name: values}`, positional arrays in model-input order, or nothing for synthetic random inputs (`seed`, `batch_size` kwargs). Missing mapping inputs are filled randomly. | `{output_name: numpy.ndarray}` |
| `hf` | Positional arguments passed to `transformers.pipeline` (one string, a batch list, question + context, image/audio path, ...). | JSON-friendly pipeline output |
| `torchscript` | One numeric array/pytorch tensor per `forward()` tensor argument (float64 inputs are cast to float32, integers to int64, booleans to bool). | NumPy arrays / nested Python values |
| `sklearn` | One array (2-D batch, or 1-D single sample auto-reshaped when `n_features_in_` matches). | Predictions; `predict_proba=True` or `predict_proba(...)` for probabilities |

`predict_json(...)` wraps results for JSON/CLI use:

- ONNX: `{"provider": {...}, "outputs": {name: {"shape", "dtype", "data"}}, "random_inputs": [...]}`
- others: `{"outputs": <JSON-friendly native output>}`

CLI equivalents:

```bash
# ONNX / ONNX bundle
anynpu infer model.anynpu --input x='[[1,2,3,4]]' --provider cpu --json
anynpu infer model.anynpu --input x=@input.npy --batch-size 4
anynpu infer model.anynpu                                  # synthetic random inputs

# Hugging Face pipeline (local dir, bundle, or Hub id)
anynpu infer hf_model.anynpu "this movie is very good" --device cpu --json
anynpu infer hf:org/model "a sentence" --task text-classification --json
anynpu infer ./local-hf-dir "a sentence" --task text-classification

# TorchScript
anynpu infer ts.anynpu --input x='[[1,2,3,4]]' --device cpu --json
anynpu infer ts.anynpu '[[1,2,3,4]]' --device cpu

# scikit-learn
anynpu infer clf.joblib '[[0,0],[3,3]]' --json
anynpu infer clf.joblib '[[0,0],[3,3]]' --proba --json
```

Inputs for numeric models accept inline JSON (`[[1,2,3]]`),
comma-separated lists (`1,2,3`), `.npy` files (`@input.npy` or a bare path),
and `.csv`/`.json` files. For ONNX `run`/`infer`, **numel** and dtypes are
validated against the model; missing inputs are synthesized and reported in
`random_inputs`.

### Device selection for PyTorch-backed families

Hugging Face and TorchScript models use `anynpu.training.select_training_device`:
native NPU training plugins (`torch_npu` → `npu:0`, `torch_mlu`), then
CUDA/ROCm, XPU, MPS, DirectML, CPU. Override with `--device cpu|mps|cuda:0|
npu:0|xpu:0|...`. Transformers pipeline loading prints its device line to
stderr; AnyNPU prints the selected device in its own summary/JSON.

## Why not every model is NPU-accelerated automatically

- NPU execution providers are ONNX Runtime plugins. A Hugging Face pipeline or
  TorchScript model run directly through PyTorch uses whatever PyTorch
  accelerator is available (often CPU on machines without a vendor PyTorch
  plugin), not the ONNX NPU EP.
- Convert to ONNX (`anynpu import --format onnx ...` or external export) to use
  QNN/OpenVINO/Vitis AI/Core ML/NNAPI acceleration.
- Hugging Face pipelines need the task and their tokenizer/processor
  dependencies; `anynpu infer` handles tokenization and post-processing for
  text/vision/audio tasks supported by Transformers.
- AutoModel is not integrated into `anynpu serve` yet: serve ONNX/ONNX bundles
  with `anynpu serve`; for HF/TorchScript/sklearn use `anynpu infer` or embed
  `AutoModel` in your own service.
- scikit-learn execution is CPU-only.
- TorchScript→ONNX export uses static dummy shapes and float32 inputs;
  data-dependent control flow/unsupported ops may fail to export. Prefer
  scripting/tracing the model for export.

## Security notes

- `anynpu import` downloads only from the URL/Hugging Face repo you specify.
  Bundle paths are confined to the bundle directory.
- Imported bundles can contain pickled scikit-learn/joblib objects and
  TorchScript archives. Only load bundles from sources you trust, as with any
  pickle/TorchScript file.
- ONNX models with external data keep those sidecar files next to the model
  inside the bundle. Copy the whole bundle directory when moving it.
