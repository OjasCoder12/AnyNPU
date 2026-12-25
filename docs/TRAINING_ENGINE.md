# Adaptive Training Engine (ATE)

AnyNPU's training layer used to pick a PyTorch device and stop there. The
Adaptive Training Engine adds an **explainable optimisation loop** for training on
CPU, GPU (CUDA/ROCm), Intel XPU, Apple MPS and vendor NPU PyTorch plugins: it
profiles what the device actually supports, searches acceleration policies by
measuring real optimizer-step time, diagnoses the bottleneck from that evidence,
and then executes training with the winning policy.

Every decision is backed by measured step times stored in a report. It makes no
claim of universal optimality: a policy is optimal only for the measured
workload, device, runtime and shape on this machine.

## Architecture

```
           ┌────────────────┐
           │  1. PROFILE    │  DeviceProfile: precisions, TF32, fused/foreach
           │  the device    │  AdamW, threads, oneDNN, channels_last, compile
           └───────┬────────┘
                   │
           ┌───────▼────────┐    consistent sample order via deterministic
           │  2. GENERATE   │    batch stream; fixed effective batch
           │  candidates    │    (micro_batch × grad_accum stays constant)
           └───────┬────────┘
                   │  up to N distinct policies (e.g. 100)
           ┌───────▼────────┐
           │  3. SEARCH     │  1) measure baseline (plain AdamW, fp32, full batch)
           │  successive    │  2) screen every candidate briefly (warmup + trial steps)
           │  halving       │  3) re-measure top finalists with more steps
           └───────┬────────┘  → fastest median step wins only if >0.5% over baseline
                   │
           ┌───────▼────────┐   bottleneck: compute-precision, optimizer-overhead,
           │  4. DIAGNOSE   │   cpu-thread-scaling, step-granularity,
           │  the problem   │   cpu-kernel-library, matmul-tf32, fp16-reduction,
           └───────┬────────┘   memory-layout, kernel-fusion, multi-factor,
                   │            baseline-optimal
           ┌───────▼────────┐
           │  5. EXECUTE    │  AcceleratedTrainer: AMP (+GradScaler for CUDA fp16),
           │  and resume    │  gradient accumulation, grad clipping, schedule,
           └────────────────┘  checkpoint/resume with data-stream position
```

Implementation: `src/anynpu/training_engine.py`; CLI wiring in
`src/anynpu/training.py` (`run_training_demo`) and `src/anynpu/cli.py`.

### 1. Profile (`probe_device_profile`)

`DeviceProfile` records what the runtime can actually do rather than assuming
by device name:

- CUDA: bf16 via `torch.cuda.is_bf16_supported()` (or compute capability), fp16,
  TF32 support, GradScaler, pinned memory.
- Intel XPU / Apple MPS / vendor plugins (`torch_npu`, `torch_mlu`, Habana HPU,
  DirectML): precision candidates and optimizer modes are probed and validated
  by trials; unsupported combinations fail gracefully and are counted.
- CPU: logical/physical core counts, current thread count, bf16 autocast,
  oneDNN/MKLDNN toggle availability, `channels_last`, `torch.compile`.
- Optimizer modes (`fused`, `foreach`, `legacy`) are probed by constructing a
  tiny AdamW optimizer on the target device instead of trusting a version list.

### 2. Candidate generation (`generate_candidates`)

Search dimensions:

| Knob | Values |
|---|---|
| precision | `fp32`, `bf16`, `fp16` (whichever the profile supports) |
| micro-batch × accumulation | up to 5 largest divisors of the effective batch (e.g. 64 → `64×1`, `32×2`, `16×4`, `8×8`, `4×16`) |
| optimizer mode | `fused`, `foreach`, `legacy` when probed supported, else `default` |
| CPU threads | up to 4 distinct values from 1, 2, physical/2, physical, logical |
| oneDNN/MKLDNN | on/off when controllable (CPU) |
| TF32 | on/off (CUDA) |
| fp16 reduced-precision reduction | on/off (CUDA) |
| channels_last | off/on when the task declares convolution support |
| compile | off/on when enabled via `allow_compile=True` (default off) |

The cartesian space is deterministic and sampled without replacement using a
seed; the zero-measurement heuristic policy is always included first. The
function returns exactly the requested number of distinct policies, capped by
the candidate-space size. Example: an 8-core CPU with 2 precisions, 5 batch
splits, 3 optimizer modes, 4 thread choices and a 2-way oneDNN toggle has 240
possible policies; `trials=100` evaluates 100 distinct ones.

### 3. Search (`autotune_training`)

1. **Baseline**: `fp32`, full effective batch, plain AdamW, default threads is
   measured first (warmup + screening steps).
2. **Screening**: every candidate policy is built from the same seed and the
   same deterministic batch stream (micro-batches are slices of one index
   stream, so batch content does not depend on how it is split), warmed up, and
   timed for `trial_steps` optimizer steps. Median step time is recorded.
3. **Finalists**: the fastest `top_k` policies are re-measured with
   `finalist_steps` steps; the final median is used, not the noisy screen one.
4. **Selection margin**: a searched policy replaces the baseline only when its
   final median step time is at least 0.5% faster than the baseline. This
   avoids selecting noise. Failed trials are skipped and reported (for example
   an optimizer mode the device rejects at runtime).
5. **Safety/limits**: the global PyTorch runtime knobs (thread count, oneDNN,
   TF32 flags) are snapshotted before the search and restored in a `finally`
   block, so a failed or partial search never leaves the process mutated.
   `time_budget_s` stops the search early and records `budget_exhausted`.

Why successive halving: measuring every candidate with long runs would be slow;
a short screen rejects clearly slow policies, and only finalists get accurate
re-measurement. The result is a small, bounded search cost (for the tiny XOR
demo, 100 trials take roughly 0.6 s on a laptop CPU).

### 4. Diagnosis (`_diagnose`)

The engine compares the winning policy against the baseline and reports the
changed knobs as the measured bottleneck:

- `compute-precision` — lower precision (bf16/fp16 autocast) won.
- `optimizer-overhead` — fused/foreach AdamW execution time mattered.
- `cpu-thread-scaling` — thread count change won (often fewer threads on tiny
  models reduce synchronization/oversubscription; more threads help large work).
- `step-granularity` — a different micro-batch × accumulation split at the same
  effective batch won (per-step launch overhead vs. larger fused batches).
- `cpu-kernel-library` — oneDNN/MKLDNN toggle mattered.
- `matmul-tf32` / `fp16-reduction` — CUDA precision flags mattered.
- `memory-layout` — `channels_last` helped (convolution workloads).
- `kernel-fusion` — `torch.compile` helped despite compile warm-up.
- `multi-factor` / `other` — several knobs or an unattributed combination won.
- `baseline-optimal` — no searched policy beat the baseline by the margin.

The diagnosis also includes:

- `evidence`: baseline/best step times, speedup, policy labels, failed-trial
  counts, and `best_ms_by_knob` (the best measured median per value of each
  knob — measured evidence, not proof of independent causal effect);
- `findings`: failed candidate count and the most common failure class;
- `recommendations`: concrete next steps from the winning changes.

### 5. Execution (`AcceleratedTrainer`)

The trainer applies the selected policy with:

- **Mixed precision**: `torch.autocast` for bf16/fp16, plus `GradScaler` for
  CUDA fp16 (scale, backward, unscale before clipping, step, update).
- **Gradient accumulation**: the loss for each micro-batch is divided by
  `grad_accum_steps` before backward, and the optimizer steps once per
  effective batch. For a sample-mean loss this produces the same gradient as a
  single full-batch step: with effective batch `B = b × k`, the sum of
  `k` micro-gradients each scaled by `1/k` equals the mean gradient over `B`
  samples. This equivalence is covered by a numerical test.
- **Optimizer modes**: fused/foreach/legacy AdamW via `make_adamw_optimizer`
  with strict validation (a configured mode that fails raises instead of
  silently falling back when `strict=True`).
- **Stability controls**: optional gradient clipping (`grad_clip`), scheduler
  step, non-finite loss detection.
- **Checkpoint/resume**: `save_checkpoint` / `load_checkpoint` store model,
  optimizer, scheduler, scaler, policy, step/sample counters and the
  deterministic batch-stream position (`feeder_position`); loading seeks the
  feeder forward so resumed training continues on the same data sequence.

## CLI

```bash
# Search 100 acceleration policies on the selected device for the built-in demo
anynpu train --demo --trials 100 --save-policy policy.json --search-report report.json

# Run with a saved policy (zero search overhead; validates device/precision/batch)
anynpu train --demo --policy policy.json

# Search budget and trial length controls
anynpu train --demo --trials 100 --trial-steps 2 --finalist-steps 6 --search-budget 30

# Machine-readable training capability report now includes acceleration fields
anynpu train --json --device cpu
```

`anynpu train --demo --json` reports `precision`, `micro_batch_size`,
`grad_accum_steps`, `threads`, `optimizer_mode`, `policy_label`,
`policy_source`, `policy`, `saved_policy`, `search_report` and an `autotune`
object containing requested/evaluated trials, speedup vs. baseline, elapsed
search time, bottleneck, diagnosis, failed trials and top trials.

### Measured example (development machine)

On the development Apple Silicon VM (8 logical/physical CPU cores, PyTorch
2.9.0 CPU, ONNX Runtime not involved), `anynpu train --demo --device cpu
--trials 100` evaluated 100 of 100 requested trials and selected:

```
fp32,mb64x1,opt=fused,threads=1
```

Baseline (fp32, plain AdamW, default threads): **0.533 ms/step**.
Best policy: **0.199 ms/step** (**2.68x** median optimizer-step speedup).
Diagnosis: `multi-factor` — winning changes: optimizer mode `default` → `fused`;
CPU threads default → `1`. Search elapsed time: ~0.64 s.
Timings vary per machine and run; this example validates the mechanism on the
demo workload, not a promise for every model.

## Python API

```python
import torch
import torch.nn as nn
from anynpu.training_engine import (
    TrainingTask,
    AcceleratedTrainer,
    autotune_training,
    make_adamw_optimizer,
    probe_device_profile,
    heuristic_policy,
    save_policy,
    load_policy,
)

device = torch.device("cuda:0")  # or "cpu", "mps", "xpu:0", "npu:0" ...

task = TrainingTask(
    make_model=lambda: MyModel(),
    make_optimizer=lambda model, policy: make_adamw_optimizer(model, policy, lr=3e-4, strict=True),
    loss_fn=nn.CrossEntropyLoss(),
    make_batches=lambda micro_batch, seed: my_dataloader(micro_batch, seed),
    effective_batch_size=64,
    supports_channels_last=True,   # for convnets
    name="my-task",
)

report = autotune_training(task, device, trials=100, trial_steps=2, finalist_steps=6)
print(report.best_policy.label, report.speedup_vs_baseline, report.diagnosis.bottleneck)
save_policy("policy.json", report.best_policy)

trainer = AcceleratedTrainer.from_task(task, device, report.best_policy, seed=0, strict=True)
metrics = trainer.train_steps(50)
trainer.save_checkpoint("ckpt.pt", epoch=1)
```

`TrainingTask.make_batches(micro_batch_size, seed)` must return a fresh
iterable of `(inputs, targets)` pairs. Finite iterables restart when exhausted.
Deterministic streams make trial timings comparable and checkpoint resume exact.

## Saved policy and report files

Policy JSON (format `anynpu-training-policy-v1`):

```json
{
  "format": "anynpu-training-policy-v1",
  "policy": {
    "device_id": "cpu",
    "device_type": "cpu",
    "precision": "fp32",
    "micro_batch_size": 64,
    "grad_accum_steps": 1,
    "threads": 1,
    "optimizer_mode": "fused",
    "mkldnn": null,
    "allow_tf32": null,
    "fp16_reduced_precision_reduction": null,
    "channels_last": false,
    "compile": false,
    "source": "search",
    "effective_batch_size": 64,
    "label": "fp32,mb64x1,opt=fused,threads=1"
  }
}
```

The search report (`anynpu-training-search-report-v1`) contains the device
profile, policy, demo settings and the full autotune report with every trial's
policy, status, median/mean/min step time, samples/s, peak memory (CUDA),
loss, error and selection flag, plus diagnosis evidence and notes.

## Training capability probe and LoRA/QLoRA

Inference and training declarations are separate. Inference providers
(`anynpu capabilities`) declare `training.supported = false` unless they are a
PyTorch training path; `anynpu train` and `anynpu.training_engine.probe_training_capabilities()`
perform a real forward/backward/AdamW step and autocast probe on the selected
device and report:

- `mode`: `native_accelerator_training`, `cpu_training`, or `unavailable`
- gradient support (`verified` / `not_implemented`), mixed-precision probe
  result and dtype, optimizer compatibility
- LoRA/QLoRA support flags and status, with notes explaining what was measured

A device is not described as supporting NPU training unless the probe passed on
that device. `train-head` reports
`training_kind = accelerator_feature_extraction_plus_cpu_linear_head`
explicitly: the backbone runs inference on the provider and the linear head
trains on CPU.

`anynpu.lora` provides pure-PyTorch LoRA and QLoRA without adding PEFT or
bitsandbytes dependencies:

```python
from anynpu.lora import LoRAConfig, inject_lora, merge_lora, inject_qlora

model = inject_lora(model, LoRAConfig(rank=8, alpha=16, target_modules=["q_proj", "v_proj"]))
# train only lora_parameters(model); merge_lora(model) folds adapters back
qmodel = inject_qlora(model, LoRAConfig(rank=8, alpha=16))
```

NF4 quantization uses a 16-value codebook (`NF4_CODEBOOK`); QLoRA keeps frozen
NF4 weights as buffers and trains only LoRA parameters. Adapters serialize as
`anynpu-lora-adapter-v1`. CPU paths are verified by unit tests; GPU/NPU
training and QLoRA on physical accelerator hardware remain hardware-validation
pending.

## Limitations and what was verified

- **Verified on physical CPU** (Apple Silicon macOS, PyTorch 2.9): profiling,
  100-trial search, candidate generation (CPU and synthetic CUDA profiles),
  gradient accumulation equivalence, checkpoint resume and CLI/JSON paths.
- **CUDA, ROCm, Intel XPU, Apple MPS and vendor NPU plugin branches** follow
  PyTorch's documented autocast/GradScaler/optimizer/TF32 contracts and are
  exercised with hand-built device profiles in tests, but were not run on
  physical GPU/NPU hardware for this release (MPS was built into the VM's
  PyTorch but unavailable in the VM).
- Optimizing step time does not by itself validate model accuracy under
  bf16/fp16/TF32. Check loss/accuracy curves and adjust LR when using reduced
  precision.
- The built-in demo optimizes a tiny MLP; for your own model, call
  `autotune_training` with your `TrainingTask` (or run your job under the
  engine) so the policy reflects your workload.
- `torch.compile` is disabled by default (`allow_compile=True` enables it in
  the API) because compile warm-up can dominate short runs.
- Trial timings are noisy on shared machines; the finalist re-measurement and
  the 0.5% selection margin reduce but do not eliminate measurement noise.
- `channels_last` is only tried when the task declares convolution support;
  the demo MLP does not.
