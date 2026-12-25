# Google Colab T4 benchmark (AnyNPU + SmolLM-135M)

This page gives copy-paste Colab cells for a Tesla T4 16 GB runtime.

**What runs where:** AnyNPU now has two LLM backends:

- `rust` — the std-only Rust `anynpu-llm` engine, CPU-only at 0.5.0.
- `torch` — the PyTorch/Transformers accelerator backend
  (`anynpu.torch_llm.TorchLlmEngine`) for CUDA/MPS/CPU. `anynpu llm bench`
  defaults to `--backend auto`, which chooses Torch CUDA when a GPU is
  available, Rust on ARM CPUs, and Torch on other CPUs.

On a Colab Tesla T4, the Torch backend measured **20,238.96 tok/s median
aggregate decode throughput at batch 1024 and 32 generated tokens, 97.0%
average / 100% max GPU utilization** (best 20,526.27; verification runs
reached 21,885, 22,123 and 22,220 tok/s). Basic Ollama on the same T4 measured
**521.51 tok/s median single-stream** over 30 cycles. See
[`benchmarks/README.md`](../benchmarks/README.md) and
[`benchmarks/smollm-135m-t4-colab.json`](../benchmarks/smollm-135m-t4-colab.json).

The 20k figure is batched aggregate throughput, not single-user latency:
single-stream (batch 1) measured 33.32 tok/s for AnyNPU Torch vs 521.51 tok/s
for Ollama basic.

## 1. Check the runtime and GPU

```python
!nvidia-smi
!python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

## 2. Clone AnyNPU, install Python deps and build the Rust core

```python
!git clone https://github.com/OjasCoder12/AnyNPU.git
%cd /content/AnyNPU
!pip -q install -e . "transformers>=4.40" huggingface_hub safetensors
```

Install Rust (needed for the Rust CPU backend; the Torch backend only needs
Python packages):

```python
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
!source "$HOME/.cargo/env" && cargo --version && cd /content/AnyNPU/rust && cargo build --release --workspace
```

## 3. Download SmolLM-135M locally

```python
!python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("HuggingFaceTB/SmolLM-135M", local_dir="/content/SmolLM-135M")
PY
```

## 4. AnyNPU 20k+ benchmark on the T4

The command below runs the Torch accelerator backend and sweeps batch sizes;
batch 1 shows single-stream speed and batch 1024/1536 show saturated aggregate
throughput:

```python
!cd /content/AnyNPU && PYTHONPATH=src python -m anynpu llm bench /content/SmolLM-135M \
  --backend torch --device cuda --prompt Hello \
  --batch-sizes 1,8,32,64,128,256,512,1024,1536 \
  --max-tokens 32 --runs 2 --warmup 2 \
  --json
```

`--backend auto` selects this same Torch CUDA path automatically on Colab.
For the Rust CPU engine explicitly use `--backend rust --quantize-q4
--repeat-penalty 1.1 --threads 0`.

Combined benchmark script (CPU Rust + Torch CUDA + optional universal HF
pipeline):

```python
!cd /content/AnyNPU && PYTHONPATH=src python scripts/colab_t4_benchmark.py \
  --model /content/SmolLM-135M --skip-cpu \
  --gpu-batches 1,8,32,64,128,256,512,1024,1536 \
  --gpu-max-tokens 32 --gpu-runs 2 --gpu-warmup 2 \
  --output /content/t4_benchmark.json
```

## 5. Basic Ollama on the same T4 (comparison)

Install `zstd` and Ollama, start the server, and pull `smollm:135m`:

```python
!apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd
!curl -fsSL https://ollama.com/install.sh | sh
```

```python
import subprocess, os, time
env = dict(os.environ)
env["OLLAMA_HOST"] = "127.0.0.1:11434"
log = open("/tmp/ollama.log", "w")
subprocess.Popen(["/usr/local/bin/ollama", "serve"], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
time.sleep(5)
!OLLAMA_HOST=127.0.0.1:11434 /usr/local/bin/ollama pull smollm:135m
```

Run the 30-cycle basic benchmark (only `num_predict=32` is set; default Ollama
runtime settings):

```python
!cd /content/AnyNPU && python scripts/benchmark_ollama_t4.py \
  --ollama-model smollm:135m --prompt Hello \
  --num-predict 32 --cycles 30 --warmup 3 \
  --output /content/ollama_t4_basic.json
```

## 6. Regenerate the comparison charts

```python
!cd /content/AnyNPU && python scripts/plot_t4_benchmark.py \
  --input benchmarks/smollm-135m-t4-colab.json --out-dir benchmarks/charts
```

## Notes and caveats

- AnyNPU's Rust `anynpu-llm` engine remains CPU-only (`gpu_offload_and_hybrid_execution:
  not_implemented`); the GPU execution comes from the separate PyTorch backend
  (`anynpu.torch_llm`).
- The 20k+ number is aggregate tokens/s across 1,024 concurrent sequences in
  decode-only timing, not a single-stream latency claim.
- On a single stream, Ollama basic is faster than AnyNPU Torch (521.5 vs
  33.3 tok/s) because AnyNPU's Python decode loop is host-bound.
- Ollama basic sometimes stops early at EOS (`eval_count` 7–18 instead of 32);
  its tokens/s is still computed from `eval_count / eval_duration`.
- Colab T4 clocks/load vary; repeated AnyNPU runs measured 20.0k–22.4k tok/s
  at batch 1024–1536.
