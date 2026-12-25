# Execution-provider profiling and execution attribution

Provider availability is not proof of execution. A model can be assigned to
QNN or Core ML and still have most nodes run on CPU. `anynpu profile` runs a
real ONNX Runtime profile and attributes node executions to the providers that
actually ran them.

## Command

```bash
anynpu profile model.onnx --provider coreml --runs 3 --warmup 1 --json
anynpu profile model.onnx --provider cpu --output ort-profile.json
```

Options: `--provider/-p`, `--mode`, `--runs`, `--warmup`, `--seed`,
`--batch-size`, `--output` (save the raw ORT trace), `--cache`/`--cache-dir`,
repeated `--provider-option K=V`, `--strict-npu`, `--no-fallback`, `--json`.
Profiling creates a fresh session with ORT profiling enabled and requires the
session to expose `end_profiling()`; sessions that cannot produce a trace fail
with a clear error instead of returning a fabricated result.

## What is measured

`ExecutionProfile` (also returned by `NPUDriver.profile(...)`) contains:

- provider id/name, tier, EP name and EPs used, requested provider match
- `execution_state`: `NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK`
  or `UNKNOWN`
- unique node count, total node executions, nodes per provider, target CPU and
  other-accelerator node counts, target coverage percent
- `cpu_fallback` and `fallback_to_other_accelerator` flags
- graph partitions (grouped by `node_index`) and per-operation rows with op
  name, provider, node count, execution count, total/mean/max duration
- backend initialization time (`backend_init_ms`), model run time
  (`model_run_ms`), session load and profile elapsed time
- transfer events observed in the trace and transfer overhead (ms)
- trace event count and optional saved trace path, runs/warmup and notes

Classification rules (mirrored in Rust `anynpu-core::classify_execution_state`
and `anynpu.profiling.classify_execution_state`):

| Target tier | All target | Some target, some other | None target |
|---|---|---|---|
| `npu` | `NPU_FULL` | `HYBRID` | `FALLBACK` |
| `gpu` | `GPU_FULL` | `HYBRID` | `FALLBACK` |
| `cpu` | `CPU_FULL` | `HYBRID` | `FALLBACK` |

If the trace contains no provider attribution, the state is `UNKNOWN` and the
report says so; absence of evidence is not treated as full accelerator use.

## Limitations

- Profiling requires ONNX Runtime's profiling-enabled session and works on the
  real ORT CPU EP in tests. Vendor EPs may emit partial or non-standard trace
  events; missing attribution yields `UNKNOWN` rather than a guess.
- The real Core ML EP trace on this Mac (`tiny_mlp.onnx`) attributed the
  observed node to `CoreMLExecutionProvider` (`NPU_FULL`), but ORT does not
  expose whether the Core ML framework internally scheduled that partition on
  the Neural Engine or GPU. Treat Core ML `NPU_FULL` as "all observed
  partitions were assigned to the Core ML EP", not as a hardware ANE counter
  measurement.
- Kernel-level per-op durations come from ORT's trace; AnyNPU does not yet
  measure hardware PMU counters, energy, or vendor NPU execution time directly.
- `anynpu bench`/`tune` report `execution_verified` as `false` when attribution
  was not collected for that run; use `anynpu profile` to prove where ops ran.
- There is no GPU/NPU hardware in this repository's verification environment;
  accelerator execution states are implemented and contract-tested, hardware
  validation is pending.
