# Low-RAM staged execution

A normal ONNX Runtime session loads every weight tensor into RAM before it can
run. `anynpu run --low-memory` (and `anynpu infer --low-memory`,
`AutoModel(..., low_memory=True)`, `NPUDriver.create_session(...,
low_memory=True)`) instead splits the ONNX graph into **disk-backed stages** and
loads only the stage it is currently executing. Other stages stay on disk until
needed; the default cache holds **one stage at a time**.

This is a runtime-level technique (graph partitioning + bounded stage cache +
activation release), not a kernel-level memory-mapping driver. It works with
every execution provider AnyNPU already supports because each stage is a normal
small ONNX model executed through the normal `NPUDriver` session path.

## Quick start

Preparation needs the optional `onnx` package:

```bash
pip install -e ".[lowram]"     # installs onnx; combine with your inference extra, e.g. ".[coreml,lowram]"

# 1. Split a model into stages stored on disk (default: 64 MiB per stage)
anynpu lowram prepare big_model.onnx -o big_model.lowram --stage-mb 64

# Inspect the plan and stage sizes
anynpu lowram info big_model.lowram
anynpu lowram info big_model.lowram --json

# 2. Run the plan on any provider (auto-detected plan directory)
anynpu run big_model.lowram --provider qnn
anynpu run big_model.lowram --provider cpu --json

# Or let `run` prepare and cache a plan automatically on first use
anynpu run big_model.onnx --low-memory --stage-mb 64
anynpu run big_model.onnx --low-memory --memory-budget-mb 256

# Universal interface
anynpu infer big_model.onnx --low-memory --provider cpu
```

Python:

```python
from anynpu import AutoModel, NPUDriver, prepare_lowram

plan = prepare_lowram("big_model.onnx", "big_model.lowram", stage_mb=64)
print(plan.stage_count, plan.total_weight_bytes, plan.total_size_bytes)

driver = NPUDriver()
bundle = driver.create_session("big_model.lowram", provider="cpu")  # auto-detected
outputs = bundle.run({"input": x})
print(bundle.session.stats())          # peak_loaded_bytes, stage_loads, cache_hits, ...

model = AutoModel.load("big_model.onnx", low_memory=True, provider="cpu",
                       stage_mb=64, memory_budget_mb=256)
print(model.describe()["low_memory"])
```

## How it works

### Plan directory

```
big_model.lowram/
  lowram.json          # format: anynpu-lowram-plan-v1
  stages/
    stage_000.onnx     # graph slice + only the initializers it needs
    stage_001.onnx
    ...
```

`lowram.json` stores:

- model input/output metadata (`name`, `shape`, `type`) so feeds can be built
  without loading any stage;
- for every stage: file path, node count, input/output tensor names, weight
  bytes and file size;
- total weight/size bytes, source file name/hash, stage budget, notes and
  AnyNPU version.

### Partitioning (`prepare_lowram`)

1. The ONNX model is loaded with external data (if any) and passed through ONNX
   shape inference (`strict_mode=False`) to learn tensor shapes/types for
   intermediate values.
2. Nodes are scanned in topological order. Each node's weight cost is the size
   of initializers it reads (including tensors captured from outer scope by
   `If`/`Loop` subgraphs) plus tensor attributes such as `Constant` values.
3. A stage is cut after a node when the accumulated weight budget is reached
   **and** every tensor crossing the cut boundary (used by a later node, or a
   graph output) has known ValueInfo type information. Cuts are only made at
   safe graph boundaries; skip connections stay live as runner-held
   intermediate values, while unrelated tensors are not carried.
4. Each stage is saved as a small self-contained ONNX model containing only the
   nodes and initializers it needs. Shared weights are duplicated in each stage
   that uses them.
5. Plans store weights embedded in stage files (portable plan directories).
   Models with sparse initializers are rejected with a clear error.

`--stage-bytes N` sets an exact byte budget (useful for small models/tests);
`--max-nodes-per-stage N` also cuts after a fixed node count.

### Execution (`LowRAMSession`)

`LowRAMSession` implements the same `get_inputs()`, `get_outputs()` and
`run(output_names, feeds)` interface as an ONNX Runtime session, so it works
through `SessionBundle`, `NPUDriver.run_once`, `AutoModel`, feed builders and
compaction/benchmark helpers.

For each `run()`:

1. Stage sessions are loaded in order through `driver.create_session(...)`, so
   provider ranking, fallback and compilation caches are applied per stage.
2. Inputs are taken from the initial feeds or from earlier stage outputs; only
   the tensors the stage declares are passed to it.
3. After a stage finishes, tensors whose last consumer stage has completed are
   released (`activations_released: true`), and graph outputs are collected.
4. Results are returned in model-output order (or in the requested output-name
   order).

**Cache policy**:

- Default: keep at most **1 stage session** loaded (`max_loaded_stages=1`).
  Before loading the next stage, the least-recently-used loaded stage is
  dropped, so weight RAM is bounded by the largest stage instead of the whole
  model.
- `--memory-budget-mb N` / `memory_budget_mb=N`: keep as many recently used
  stages as fit within the byte budget (at least one stage is always loaded even
  if a single stage exceeds the budget). Combined with a stage count cap, both
  limits apply.
- `--max-loaded-stages N` / `max_loaded_stages=N`: keep at most N stage
  sessions loaded (LRU). If N covers all stages, repeated runs are served from
  the stage cache without reloading weights.

The first stage is preloaded when the session is created (so provider errors
surface immediately and the first inference needs no extra stage load).

`session.stats()` returns:

```json
{
  "format": "anynpu-lowram-stats-v1",
  "mode": "low-memory-staged",
  "stage_count": 2,
  "stage_bytes_budget": 300,
  "total_weight_bytes": 848,
  "total_size_bytes": 1331,
  "max_loaded_stages": 1,
  "loaded_stage_indices": [1],
  "loaded_bytes": 526,
  "peak_loaded_stages": 1,
  "peak_loaded_bytes": 805,
  "stage_loads": 2,
  "stage_unloads": 1,
  "cache_hits": 1,
  "runs": 1,
  "activations_released": true,
  "notes": ["..."]
}
```

`peak_loaded_bytes` measures stage file sizes of concurrently loaded stages, a
proxy for weight RAM; it does not include ORT allocator overhead or activation
memory for the current stage.

### Automatic plan cache

When `--low-memory` (or `low_memory=True`) is used with an `.onnx` file or
ONNX bundle, AnyNPU prepares a plan under:

```
~/.anynpu/lowram/<model-stem>-<sha256[:16]>/
```

and reuses it when the source hash matches. Use `anynpu lowram prepare MODEL -o
DIR` for an explicit location, or delete the cache directory to force a
rebuild. A plan directory can be passed anywhere `--low-memory` is not needed:
`anynpu run PLAN`, `anynpu infer PLAN`, `AutoModel.load(PLAN)` and
`NPUDriver.create_session(PLAN)` auto-detect it.

## Measured mechanism check (development machine)

On the development macOS ARM64 machine with real ONNX Runtime 1.23.2 CPU EP:

- Bundled `tiny_mlp.onnx` (848 initializer bytes): prepared with
  `stage_bytes=300` → **2 stages**; peak loaded **805 bytes** of 1,331 total
  stage bytes with the default one-stage cache; outputs matched the normal
  session exactly (`allclose`).
- A synthetic residual model with a skip connection (1,100+ bytes, tested at
  budgets 100/500/2000) matched the normal ORT session for every budget; the
  100-byte budget produced **4 stages** with a peak of **415 bytes** of 1,257
  total stage bytes, and intermediate release kept the skip tensor alive until
  its last consumer stage.
- Stage cache test with `max_loaded_stages = stage_count`: second run added
  **zero** stage loads (cache hits), while the default one-stage cache reloaded
  stages each run.

These small fixtures verify the partitioning/eviction/parity mechanism. No
multi-gigabyte model RSS benchmark was run for this release; the reported
figures are stage byte accounting, not OS RSS.

## Limitations

- **ONNX only**: staged low-RAM execution is implemented for ONNX models and
  ONNX bundles. `AutoModel(..., low_memory=True)` passes the flag to ONNX;
  scikit-learn/joblib uses `joblib.load(..., mmap_mode="r")` best-effort
  (falling back to normal load if unsupported by the file format); Hugging
  Face pipelines and TorchScript currently ignore the flag and use their
  framework's normal loading.
- **Preparation needs `onnx`** (`pip install "anynpu[lowram]"`) and loads the
  whole model in RAM transiently while splitting and writing stages. The plan
  directory is approximately the model's weight size again (plus shared-weight
  duplication and protobuf overhead); the original model is not needed after
  preparation.
- **Reload latency**: the default one-stage cache trades RAM for session
  creation time on every stage transition/repeated run. Use
  `--memory-budget-mb` or `--max-loaded-stages` to cache more stages when RAM
  allows.
- **Stage boundaries**: a cut is only made where crossing tensors have known
  types/shapes. If shape inference cannot type a boundary, stages stay larger;
  models with sparse initializers are rejected. Custom/unsupported operators
  still follow the provider's normal support rules per stage.
- **Compilation caches** are keyed per stage model file when provider caches
  are enabled, not per original model.
- **`bench` and `tune`** currently operate on the source ONNX model/bundle and
  create candidate sessions directly; use `run`, `infer` or `AutoModel` to
  execute a low-RAM plan.
- Per-stage provider latency and activation memory are not reduced beyond the
  stage boundary; low-RAM targets weight RAM and retained intermediates, not
  peak activation memory inside a single large stage. Set `--stage-mb` to
  control the trade-off.
