"""Triton int8-weight CUDA-graph decoder for single-stream Llama generation.

This module is the optional CUDA fast path used by
:class:`anynpu.torch_llm.TorchLlmEngine` for greedy single-stream decoding.
It quantizes the linear weights of a Llama-family model to symmetric int8
per group of 64 weights, fuses RMSNorm/residual updates, RoPE, static KV cache
updates and GQA attention into Triton kernels, and captures one decode step in
a CUDA graph. Batched decoding still uses the PyTorch fp16 path.

The implementation requires PyTorch with CUDA and Triton, fp16 model weights
and a Llama-compatible architecture (no linear biases, no sliding-window or
scaled RoPE). ``TorchLlmEngine`` falls back to the regular PyTorch/Transformers
path when any of these conditions is not met.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

try:  # pragma: no cover - optional CUDA/Triton dependency
    import torch
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "anynpu.torch_llm_triton needs torch and triton (installed with CUDA PyTorch)"
    ) from exc


_GROUP_SIZE = 64
_MAX_CACHE_LEN = 256


@triton.jit
def _gemv_int8_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    N,
    K,
    NG,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, GROUP * UNROLL):
        for u in tl.static_range(0, UNROLL):
            offs_k = k0 + u * GROUP + tl.arange(0, GROUP)
            mask_k = offs_k < K
            gidx = (k0 // GROUP) + u
            w = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            x = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            sc = tl.load(
                s_ptr + offs_n * NG + gidx,
                mask=mask_n & (gidx < NG),
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1) * sc
    tl.store(y_ptr + offs_n, acc.to(tl.float16), mask=mask_n)


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, N, eps, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    inv = 1.0 / tl.sqrt(ms + eps)
    tl.store(y_ptr + offs, (x * inv * w).to(tl.float16), mask=mask)


@triton.jit
def _add_rmsnorm_kernel(
    x_ptr,
    d_ptr,
    w_ptr,
    y_ptr,
    r_ptr,
    N,
    eps,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = x + d
    tl.store(r_ptr + offs, r.to(tl.float16), mask=mask)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(r * r, axis=0) / N
    inv = 1.0 / tl.sqrt(ms + eps)
    tl.store(y_ptr + offs, (r * inv * w).to(tl.float16), mask=mask)


@triton.jit
def _silu_mul_kernel(
    gate_up_ptr,
    out_ptr,
    N,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(gate_up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gate_up_ptr + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    y = g / (1.0 + tl.exp(-g)) * u
    tl.store(out_ptr + offs, y.to(tl.float16), mask=mask)


@triton.jit
def _attention_rope_cache_kernel(
    qkv_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    sm_scale,
    NH: tl.constexpr,
    NKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    h = tl.program_id(0)
    GROUP_H: tl.constexpr = NH // NKV
    kv_head = h // GROUP_H
    offs_d = tl.arange(0, D)
    p = tl.load(pos_ptr).to(tl.int32)
    cos = tl.load(cos_ptr + p * D + offs_d).to(tl.float32)
    sin = tl.load(sin_ptr + p * D + offs_d).to(tl.float32)
    swap_idx = tl.where(offs_d < D // 2, offs_d + D // 2, offs_d - D // 2)
    sign = tl.where(offs_d < D // 2, -1.0, 1.0)
    q = tl.load(qkv_ptr + h * D + offs_d).to(tl.float32)
    q_swap = tl.load(qkv_ptr + h * D + swap_idx).to(tl.float32)
    q_rot = q * cos + sign * q_swap * sin
    k_base = NH * D + kv_head * D
    v_base = NH * D + NKV * D + kv_head * D
    k_raw = tl.load(qkv_ptr + k_base + offs_d).to(tl.float32)
    k_swap = tl.load(qkv_ptr + k_base + swap_idx).to(tl.float32)
    k_rot = k_raw * cos + sign * k_swap * sin
    v_raw = tl.load(qkv_ptr + v_base + offs_d).to(tl.float32)
    if (h % GROUP_H) == 0:
        cache_offset = (kv_head * BLOCK_L + p) * D + offs_d
        tl.store(k_cache_ptr + cache_offset, k_rot.to(tl.float16))
        tl.store(v_cache_ptr + cache_offset, v_raw.to(tl.float16))
    offs_t = tl.arange(0, BLOCK_L)
    mask_t = offs_t < p
    cache_rows = (kv_head * BLOCK_L + offs_t[:, None]) * D + offs_d[None, :]
    k_tile = tl.load(k_cache_ptr + cache_rows, mask=mask_t[:, None], other=0.0)
    scores = tl.sum(k_tile.to(tl.float32) * q_rot[None, :], axis=1) * sm_scale
    scores = tl.where(mask_t, scores, float("-inf"))
    max_past = tl.max(scores, axis=0)
    cur_score = tl.sum(k_rot * q_rot, axis=0) * sm_scale
    max_score = tl.where(max_past > cur_score, max_past, cur_score)
    w_past = tl.where(mask_t, tl.exp(scores - max_score), 0.0)
    w_cur = tl.exp(cur_score - max_score)
    denom = tl.sum(w_past, axis=0) + w_cur
    v_tile = tl.load(v_cache_ptr + cache_rows, mask=mask_t[:, None], other=0.0)
    acc = tl.sum(w_past[:, None] * v_tile.to(tl.float32), axis=0) + w_cur * v_raw
    tl.store(out_ptr + h * D + offs_d, (acc / denom).to(tl.float16))


def _quantize_int8_group(weight: Any, group: int = _GROUP_SIZE) -> Tuple[Any, Any]:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if k % group != 0:
        raise ValueError(f"weight inner dimension {k} is not divisible by {group}")
    wf = weight.detach().float().reshape(n, k // group, group)
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8).reshape(n, k)
    scales = scale.squeeze(-1).to(torch.float16)
    return q.contiguous(), scales.contiguous()


def _next_power_of_two(value: int) -> int:
    result = 1
    while result < value:
        result *= 2
    return result


class Int8TritonGraphDecoder:
    """Single-stream greedy decoder with int8 Triton GEMV and a CUDA graph."""

    quantization = "int8_weight_only_group64"
    decode_mode = "triton-int8-cuda-graph"

    def __init__(
        self,
        model: Any,
        device: Any,
        *,
        max_cache_len: int = 64,
    ) -> None:
        if not torch.cuda.is_available():
            raise ValueError("Triton int8 decoder requires CUDA")
        if int(max_cache_len) < 1 or int(max_cache_len) > _MAX_CACHE_LEN:
            raise ValueError(f"max_cache_len must be in 1..{_MAX_CACHE_LEN}")
        self.max_cache_len = _next_power_of_two(int(max_cache_len))
        if self.max_cache_len > _MAX_CACHE_LEN:
            raise ValueError(f"max_cache_len must be <= {_MAX_CACHE_LEN}")
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Triton int8 decoder requires a CUDA device")
        config = getattr(model, "config", None)
        if config is None:
            raise ValueError("model has no config")
        model_type = str(getattr(config, "model_type", "")).lower()
        if model_type not in ("llama", "smollm"):
            raise ValueError(f"unsupported model_type {model_type!r}")
        if getattr(config, "sliding_window", None) is not None:
            raise ValueError("sliding-window attention is not supported")
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling:
            if not isinstance(rope_scaling, dict):
                raise ValueError("scaled RoPE is not supported")
            rope_type = str(
                rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
            ).lower()
            factor = rope_scaling.get("factor")
            identity_factor = factor is None or float(factor) == 1.0
            if rope_type != "default" and not (
                rope_type in ("linear", "dynamic") and identity_factor
            ):
                raise ValueError("scaled RoPE is not supported")
        self.hidden = int(config.hidden_size)
        self.inter = int(config.intermediate_size)
        self.n_heads = int(config.num_attention_heads)
        self.n_kv = int(
            getattr(config, "num_key_value_heads", None) or self.n_heads
        )
        self.head_dim = int(
            getattr(config, "head_dim", None) or self.hidden // self.n_heads
        )
        self.vocab = int(config.vocab_size)
        self.layers_count = int(config.num_hidden_layers)
        self.eps = float(getattr(config, "rms_norm_eps", 1e-5))
        if self.hidden % _GROUP_SIZE != 0 or self.inter % _GROUP_SIZE != 0:
            raise ValueError("hidden_size and intermediate_size must be divisible by 64")
        if self.head_dim <= 0 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError("head_dim must be a power of two")
        if self.head_dim > 256:
            raise ValueError("head_dim > 256 is not supported")
        if self.n_kv <= 0 or self.n_heads % self.n_kv != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.hidden != self.n_heads * self.head_dim:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        self.block_hidden = _next_power_of_two(self.hidden)
        if self.block_hidden > 2048:
            raise ValueError("hidden_size > 2048 is not supported")
        base = getattr(model, "model", None)
        layers = getattr(base, "layers", None)
        if layers is None or len(layers) != self.layers_count:
            raise ValueError("model.model.layers is missing or incomplete")
        embed_weight = getattr(getattr(base, "embed_tokens", None), "weight", None)
        lm_head = getattr(model, "lm_head", None)
        lm_weight = getattr(lm_head, "weight", None)
        final_norm = getattr(getattr(base, "norm", None), "weight", None)
        if embed_weight is None or lm_weight is None or final_norm is None:
            raise ValueError("model is missing embed/lm_head/final norm weights")
        if getattr(lm_head, "bias", None) is not None:
            raise ValueError("lm_head bias is not supported")
        if tuple(lm_weight.shape) != (self.vocab, self.hidden):
            raise ValueError("unexpected lm_head weight shape")
        quantized_layers: List[Dict[str, Any]] = []
        weight_bytes = 0
        with torch.no_grad():
            for layer in layers:
                attn = getattr(layer, "self_attn", None)
                mlp = getattr(layer, "mlp", None)
                ln1 = getattr(getattr(layer, "input_layernorm", None), "weight", None)
                ln2 = getattr(
                    getattr(layer, "post_attention_layernorm", None), "weight", None
                )
                if attn is None or mlp is None or ln1 is None or ln2 is None:
                    raise ValueError("unexpected Llama layer layout")
                q_proj = getattr(attn, "q_proj", None)
                k_proj = getattr(attn, "k_proj", None)
                v_proj = getattr(attn, "v_proj", None)
                o_proj = getattr(attn, "o_proj", None)
                gate_proj = getattr(mlp, "gate_proj", None)
                up_proj = getattr(mlp, "up_proj", None)
                down_proj = getattr(mlp, "down_proj", None)
                projections = (
                    q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
                )
                if any(proj is None for proj in projections):
                    raise ValueError("unexpected Llama projection layout")
                if any(getattr(proj, "bias", None) is not None for proj in projections):
                    raise ValueError("linear biases are not supported")
                if q_proj.weight.dtype != torch.float16:
                    raise ValueError("model weights must be float16")
                qkv_weight = torch.cat(
                    [
                        q_proj.weight.detach(),
                        k_proj.weight.detach(),
                        v_proj.weight.detach(),
                    ],
                    dim=0,
                )
                gate_up_weight = torch.cat(
                    [gate_proj.weight.detach(), up_proj.weight.detach()], dim=0
                )
                qkv_q, qkv_s = _quantize_int8_group(qkv_weight)
                o_q, o_s = _quantize_int8_group(o_proj.weight.detach())
                gu_q, gu_s = _quantize_int8_group(gate_up_weight)
                dn_q, dn_s = _quantize_int8_group(down_proj.weight.detach())
                weight_bytes += (
                    qkv_q.numel()
                    + o_q.numel()
                    + gu_q.numel()
                    + dn_q.numel()
                    + 2 * (qkv_s.numel() + o_s.numel() + gu_s.numel() + dn_s.numel())
                )
                quantized_layers.append(
                    {
                        "qkv_q": qkv_q,
                        "qkv_s": qkv_s,
                        "o_q": o_q,
                        "o_s": o_s,
                        "gu_q": gu_q,
                        "gu_s": gu_s,
                        "dn_q": dn_q,
                        "dn_s": dn_s,
                        "ln1": ln1.detach().contiguous(),
                        "ln2": ln2.detach().contiguous(),
                        "kc": torch.zeros(
                            self.n_kv,
                            self.max_cache_len,
                            self.head_dim,
                            dtype=torch.float16,
                            device=self.device,
                        ),
                        "vc": torch.zeros(
                            self.n_kv,
                            self.max_cache_len,
                            self.head_dim,
                            dtype=torch.float16,
                            device=self.device,
                        ),
                    }
                )
            lm_q, lm_s = _quantize_int8_group(lm_weight.detach())
            weight_bytes += lm_q.numel() + 2 * lm_s.numel()
            self.layers = quantized_layers
            self.lm_q = lm_q
            self.lm_s = lm_s
            self.final_norm = final_norm.detach().contiguous()
            self.embed = embed_weight.detach().contiguous()
        self.weight_bytes = int(weight_bytes)
        self.hidden_bytes = self.hidden * 2
        self._buffers = self._make_buffers(config)
        self._capture_graph()

    def _make_buffers(self, config: Any) -> Dict[str, Any]:
        n_qkv = (self.n_heads + 2 * self.n_kv) * self.head_dim
        dtype = torch.float16
        buffers: Dict[str, Any] = {
            "hidden": torch.empty(1, self.hidden, dtype=dtype, device=self.device),
            "normed": torch.empty(self.hidden, dtype=dtype, device=self.device),
            "qkv": torch.empty(n_qkv, dtype=dtype, device=self.device),
            "attn": torch.empty(self.hidden, dtype=dtype, device=self.device),
            "o": torch.empty(self.hidden, dtype=dtype, device=self.device),
            "gate_up": torch.empty(2 * self.inter, dtype=dtype, device=self.device),
            "act": torch.empty(self.inter, dtype=dtype, device=self.device),
            "down": torch.empty(self.hidden, dtype=dtype, device=self.device),
            "logits": torch.empty(1, self.vocab, dtype=dtype, device=self.device),
            "inp": torch.zeros(1, dtype=torch.long, device=self.device),
            "pos": torch.zeros(1, dtype=torch.long, device=self.device),
            "out_tokens": torch.zeros(
                1, self.max_cache_len, dtype=torch.long, device=self.device
            ),
        }
        inv_freq = 1.0 / (
            float(getattr(config, "rope_theta", 10000.0))
            ** (
                torch.arange(
                    0, self.head_dim, 2, device=self.device, dtype=torch.float32
                )
                / self.head_dim
            )
        )
        positions = torch.arange(
            self.max_cache_len, device=self.device, dtype=torch.float32
        )
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        buffers["cos"] = emb.cos().to(dtype).contiguous()
        buffers["sin"] = emb.sin().to(dtype).contiguous()
        buffers["sm_scale"] = float(self.head_dim) ** -0.5
        return buffers

    def _step(self) -> None:
        b = self._buffers
        hidden = self.hidden
        n_qkv = (self.n_heads + 2 * self.n_kv) * self.head_dim
        ng_hidden = hidden // _GROUP_SIZE
        ng_inter = self.inter // _GROUP_SIZE
        grid_qkv = (triton.cdiv(n_qkv, 16),)
        grid_hidden = (triton.cdiv(hidden, 16),)
        grid_gate_up = (triton.cdiv(2 * self.inter, 16),)
        grid_down = (triton.cdiv(hidden, 8),)
        grid_lm = (triton.cdiv(self.vocab, 32),)
        torch.index_select(self.embed, 0, b["inp"], out=b["hidden"])
        _rmsnorm_kernel[(1,)](
            b["hidden"],
            self.layers[0]["ln1"],
            b["normed"],
            hidden,
            self.eps,
            BLOCK=self.block_hidden,
        )
        for i, layer in enumerate(self.layers):
            _gemv_int8_kernel[grid_qkv](
                b["normed"],
                layer["qkv_q"],
                layer["qkv_s"],
                b["qkv"],
                n_qkv,
                hidden,
                ng_hidden,
                GROUP=_GROUP_SIZE,
                BLOCK_N=16,
                UNROLL=3,
                num_warps=4,
            )
            _attention_rope_cache_kernel[(self.n_heads,)](
                b["qkv"],
                layer["kc"],
                layer["vc"],
                b["cos"],
                b["sin"],
                b["pos"],
                b["attn"],
                b["sm_scale"],
                NH=self.n_heads,
                NKV=self.n_kv,
                D=self.head_dim,
                BLOCK_L=self.max_cache_len,
                num_warps=4,
            )
            _gemv_int8_kernel[grid_hidden](
                b["attn"],
                layer["o_q"],
                layer["o_s"],
                b["o"],
                hidden,
                hidden,
                ng_hidden,
                GROUP=_GROUP_SIZE,
                BLOCK_N=16,
                UNROLL=3,
                num_warps=4,
            )
            _add_rmsnorm_kernel[(1,)](
                b["hidden"],
                b["o"],
                layer["ln2"],
                b["normed"],
                b["hidden"],
                hidden,
                self.eps,
                BLOCK=self.block_hidden,
            )
            _gemv_int8_kernel[grid_gate_up](
                b["normed"],
                layer["gu_q"],
                layer["gu_s"],
                b["gate_up"],
                2 * self.inter,
                hidden,
                ng_hidden,
                GROUP=_GROUP_SIZE,
                BLOCK_N=16,
                UNROLL=3,
                num_warps=4,
            )
            _silu_mul_kernel[(triton.cdiv(self.inter, 1024),)](
                b["gate_up"],
                b["act"],
                self.inter,
                INTER=self.inter,
                BLOCK=1024,
            )
            _gemv_int8_kernel[grid_down](
                b["act"],
                layer["dn_q"],
                layer["dn_s"],
                b["down"],
                hidden,
                self.inter,
                ng_inter,
                GROUP=_GROUP_SIZE,
                BLOCK_N=8,
                UNROLL=3,
                num_warps=4,
            )
            next_weight = (
                self.layers[i + 1]["ln1"] if i + 1 < len(self.layers) else self.final_norm
            )
            _add_rmsnorm_kernel[(1,)](
                b["hidden"],
                b["down"],
                next_weight,
                b["normed"],
                b["hidden"],
                hidden,
                self.eps,
                BLOCK=self.block_hidden,
            )
        _gemv_int8_kernel[grid_lm](
            b["normed"],
            self.lm_q,
            self.lm_s,
            b["logits"],
            self.vocab,
            hidden,
            ng_hidden,
            GROUP=_GROUP_SIZE,
            BLOCK_N=32,
            UNROLL=3,
            num_warps=4,
        )
        next_token = torch.argmax(b["logits"], dim=-1)
        b["inp"].copy_(next_token)
        b["pos"].add_(1)

    def _capture_graph(self) -> None:
        with torch.inference_mode():
            self._buffers["pos"].zero_()
            self._buffers["inp"].zero_()
            self._step()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            self._buffers["pos"].zero_()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                self._step()
            torch.cuda.synchronize()
            self.graph = graph
            # Warm the Triton kernels and GPU clocks before any timed call.
            warmup_steps = 256
            for _ in range(max(1, warmup_steps // self.max_cache_len)):
                self._buffers["pos"].zero_()
                for _ in range(self.max_cache_len):
                    self.graph.replay()
            torch.cuda.synchronize()

    def timed_generate(
        self, prompt_tokens: Sequence[int], max_new_tokens: int
    ) -> Tuple[float, List[int]]:
        tokens = [int(token) for token in prompt_tokens]
        count = int(max_new_tokens)
        if not tokens:
            raise ValueError("prompt token list must not be empty")
        if count < 1:
            raise ValueError("max_new_tokens must be >= 1")
        needed = len(tokens) + count - 1
        if needed > self.max_cache_len:
            raise ValueError(
                f"sequence needs {needed} positions but max_cache_len is {self.max_cache_len}"
            )
        b = self._buffers
        b["pos"].zero_()
        b["inp"].copy_(
            torch.tensor([tokens[0]], dtype=torch.long, device=self.device)
        )
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.inference_mode():
            start.record()
            self.graph.replay()
            for token in tokens[1:]:
                b["inp"].copy_(
                    torch.tensor([token], dtype=torch.long, device=self.device)
                )
                self.graph.replay()
            b["out_tokens"][:, 0].copy_(b["inp"])
            for index in range(1, count):
                self.graph.replay()
                b["out_tokens"][:, index].copy_(b["inp"])
            end.record()
            torch.cuda.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
        generated = [int(x) for x in b["out_tokens"][0, :count].tolist()]
        return elapsed_ms, generated

    def generate(self, prompt_tokens: Sequence[int], max_new_tokens: int) -> List[int]:
        _, generated = self.timed_generate(prompt_tokens, max_new_tokens)
        return generated


def triton_decode_available() -> bool:
    """Return True when torch and Triton are importable."""
    try:
        return triton is not None and torch is not None
    except Exception:
        return False


__all__ = [
    "Int8TritonGraphDecoder",
    "triton_decode_available",
]
