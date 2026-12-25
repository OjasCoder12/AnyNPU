# Google Colab T4 benchmark (AnyNPU + SmolLM-135M)

This page gives copy-paste Colab cells for a Tesla T4 16 GB runtime.

**Honest scope:** AnyNPU's optimized Rust LLM engine (`anynpu-llm`) is
**CPU-only at 0.5.0** (`gpu_offload_and_hybrid_execution: not_implemented`).
On Colab it benchmarks AnyNPU's CPU decode speed; the T4 GPU is exercised by a
separate PyTorch + Transformers baseline for the same SmolLM-135M model, which
reports the T4's max token throughput and sampled GPU utilization. AnyNPU's
universal Hugging Face pipeline can also run on `cuda:0`
(`--anynpu-hf-gpu` / `anynpu infer ... --device cuda:0`), but it is not the
Rust LLM engine and is slower than the dedicated baseline.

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

Install Rust (Colab images usually do not include Cargo):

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

## 4. Run the full benchmark (AnyNPU CPU sweep + T4 GPU max-throughput sweep)

```python
!cd /content/AnyNPU && PYTHONPATH=src python scripts/colab_t4_benchmark.py \
  --model /content/SmolLM-135M \
  --cpu-threads auto \
  --gpu-batches 1,8,32,64,128 \
  --gpu-max-tokens 128 \
  --gpu-runs 3 \
  --output /content/t4_benchmark.json
```

The script prints:

- AnyNPU Rust LLM Q4 decode tokens/s per CPU thread count and its best median.
- T4 fp16 decode-only tokens/s per batch size (single-stream at batch 1 and
  aggregate peak across batch sizes), plus sampled `nvidia-smi` GPU utilization
  and memory.

To also test AnyNPU's universal Hugging Face pipeline on the T4 (slower path,
not the Rust engine):

```python
!cd /content/AnyNPU && PYTHONPATH=src python scripts/colab_t4_benchmark.py \
  --model /content/SmolLM-135M --skip-cpu --skip-gpu --anynpu-hf-gpu
```

Or through the CLI:

```python
!cd /content/AnyNPU && PYTHONPATH=src python -m anynpu infer /content/SmolLM-135M "Hello" \
  --task text-generation --device cuda:0 --json
```

## 5. Optional: direct AnyNPU Rust LLM benchmark command

```python
!cd /content/AnyNPU && PYTHONPATH=src python -m anynpu llm bench /content/SmolLM-135M \
  --prompt "Hello" --tokenizer auto --max-tokens 32 --runs 10 --warmup 2 \
  --quantize-q4 --repeat-penalty 1.1 --threads 0 --json
```

`--threads 0` uses each platform's default (all logical CPUs on Linux); the
Colab runtime typically has 2 vCPUs, so the sweep is quick.

## 6. Pushing the T4 harder (optional)

- Increase `--gpu-batches` (for example `32,64,128,256`) to raise aggregate
  tokens/s and GPU utilization; batch 1 shows single-stream speed.
- Try `--gpu-max-tokens 32` for short-burst peak speed and
  `--gpu-max-tokens 128` (default) for sustained decode speed.
- `--compile` enables `torch.compile(..., mode="reduce-overhead")` (CUDA
  graphs); the first call can take minutes on Colab's vCPUs. Use a single batch
  size with it, for example `--compile --gpu-batches 64`.
- Keep the Colab runtime on GPU (`Runtime -> Change runtime type -> T4 GPU`).

Remember: GPU numbers from the Transformers baseline are **not** AnyNPU's Rust
LLM engine performance. AnyNPU's LLM path currently runs on CPU only; GPU/NPU
offload for `anynpu-llm` is future work.
