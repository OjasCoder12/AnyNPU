//! Llama/Mistral/Qwen2-style transformer execution over the paged KV cache.
//!
//! Supported graph: token embedding, per-layer RMSNorm, grouped-query attention
//! with split-half RoPE, SwiGLU MLP, final RMSNorm and tied or untied LM head.
//! Linear layers can be quantized to Q8 blocks in memory (`quantize_q8`).

use crate::arch::{detect_architecture, LlamaConfig};
use crate::kv_cache::KvCacheManager;
use anynpu_core::parallel::default_threads;
use anynpu_core::{Error, Json, Result};
use anynpu_model::SafeTensors;
use anynpu_quant::{
    matmul_q4, matmul_q4_fast, matmul_q8, matmul_q8_fast, quantize_q4, quantize_q8, Q4Matrix,
    Q8Matrix,
};
use anynpu_scheduler::SequenceId;
use anynpu_tensor::{
    linear, linear_parallel, rmsnorm, silu_in_place, softmax_in_place,
};
use std::path::Path;

/// Dense projections below this size (in_dim * seq) use the simple scalar
/// kernels to avoid parallel dispatch overhead; real model layers are much
/// larger and take the SIMD/threaded path.
const FAST_LINEAR_MIN_IN_DIM: usize = 64;

#[inline]
fn dot3_f32(q0: &[f32], q1: &[f32], q2: &[f32], k: &[f32]) -> (f32, f32, f32) {
    debug_assert_eq!(q0.len(), k.len());
    debug_assert_eq!(q1.len(), k.len());
    debug_assert_eq!(q2.len(), k.len());
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe {
            dot3_f32_neon(
                q0.as_ptr(),
                q1.as_ptr(),
                q2.as_ptr(),
                k.as_ptr(),
                k.len(),
            )
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (dot_f32(q0, k), dot_f32(q1, k), dot_f32(q2, k))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot3_f32_neon(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    k: *const f32,
    len: usize,
) -> (f32, f32, f32) {
    use std::arch::aarch64::*;
    let mut a0 = vdupq_n_f32(0.0);
    let mut b0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut b1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut b2 = vdupq_n_f32(0.0);
    let mut index = 0usize;
    while index + 8 <= len {
        let k0 = vld1q_f32(k.add(index));
        let k1 = vld1q_f32(k.add(index + 4));
        a0 = vfmaq_f32(a0, vld1q_f32(q0.add(index)), k0);
        b0 = vfmaq_f32(b0, vld1q_f32(q0.add(index + 4)), k1);
        a1 = vfmaq_f32(a1, vld1q_f32(q1.add(index)), k0);
        b1 = vfmaq_f32(b1, vld1q_f32(q1.add(index + 4)), k1);
        a2 = vfmaq_f32(a2, vld1q_f32(q2.add(index)), k0);
        b2 = vfmaq_f32(b2, vld1q_f32(q2.add(index + 4)), k1);
        index += 8;
    }
    let mut s0 = vaddvq_f32(vaddq_f32(a0, b0));
    let mut s1 = vaddvq_f32(vaddq_f32(a1, b1));
    let mut s2 = vaddvq_f32(vaddq_f32(a2, b2));
    while index < len {
        let kv = *k.add(index);
        s0 += *q0.add(index) * kv;
        s1 += *q1.add(index) * kv;
        s2 += *q2.add(index) * kv;
        index += 1;
    }
    (s0, s1, s2)
}

#[inline]
fn axpy3_f32(
    a0: &mut [f32],
    a1: &mut [f32],
    a2: &mut [f32],
    v: &[f32],
    w0: f32,
    w1: f32,
    w2: f32,
) {
    debug_assert_eq!(a0.len(), v.len());
    debug_assert_eq!(a1.len(), v.len());
    debug_assert_eq!(a2.len(), v.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            axpy3_f32_neon(
                a0.as_mut_ptr(),
                a1.as_mut_ptr(),
                a2.as_mut_ptr(),
                v.as_ptr(),
                w0,
                w1,
                w2,
                v.len(),
            );
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..v.len() {
        let value = v[i];
        a0[i] += w0 * value;
        a1[i] += w1 * value;
        a2[i] += w2 * value;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn axpy3_f32_neon(
    a0: *mut f32,
    a1: *mut f32,
    a2: *mut f32,
    v: *const f32,
    w0: f32,
    w1: f32,
    w2: f32,
    len: usize,
) {
    use std::arch::aarch64::*;
    let w0v = vdupq_n_f32(w0);
    let w1v = vdupq_n_f32(w1);
    let w2v = vdupq_n_f32(w2);
    let mut index = 0usize;
    while index + 4 <= len {
        let vv = vld1q_f32(v.add(index));
        let x0 = vld1q_f32(a0.add(index));
        let x1 = vld1q_f32(a1.add(index));
        let x2 = vld1q_f32(a2.add(index));
        vst1q_f32(a0.add(index), vfmaq_f32(x0, w0v, vv));
        vst1q_f32(a1.add(index), vfmaq_f32(x1, w1v, vv));
        vst1q_f32(a2.add(index), vfmaq_f32(x2, w2v, vv));
        index += 4;
    }
    while index < len {
        let value = *v.add(index);
        *a0.add(index) += w0 * value;
        *a1.add(index) += w1 * value;
        *a2.add(index) += w2 * value;
        index += 1;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), a.len()) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            sum += x * y;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut index = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    while index + 8 <= len {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(index)), vld1q_f32(b.add(index)));
        acc1 = vfmaq_f32(
            acc1,
            vld1q_f32(a.add(index + 4)),
            vld1q_f32(b.add(index + 4)),
        );
        index += 8;
    }
    let mut combined = vaddq_f32(acc0, acc1);
    let mut sum = 0.0f32;
    while index + 4 <= len {
        combined = vfmaq_f32(
            combined,
            vld1q_f32(a.add(index)),
            vld1q_f32(b.add(index)),
        );
        index += 4;
    }
    let mut lane_sum = vaddvq_f32(combined);
    while index < len {
        lane_sum += *a.add(index) * *b.add(index);
        index += 1;
    }
    sum += lane_sum;
    sum
}

#[inline]
fn axpy_f32(acc: &mut [f32], x: &[f32], alpha: f32) {
    debug_assert_eq!(acc.len(), x.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            axpy_f32_neon(acc.as_mut_ptr(), x.as_ptr(), alpha, acc.len());
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (destination, value) in acc.iter_mut().zip(x.iter()) {
            *destination += alpha * value;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn axpy_f32_neon(acc: *mut f32, x: *const f32, alpha: f32, len: usize) {
    use std::arch::aarch64::*;
    let alpha_vec = vdupq_n_f32(alpha);
    let mut index = 0usize;
    while index + 4 <= len {
        let current = vld1q_f32(acc.add(index));
        let updated = vfmaq_f32(current, alpha_vec, vld1q_f32(x.add(index)));
        vst1q_f32(acc.add(index), updated);
        index += 4;
    }
    while index < len {
        *acc.add(index) += alpha * *x.add(index);
        index += 1;
    }
}

#[derive(Debug, Clone)]
pub struct Linear {
    pub out_dim: usize,
    pub in_dim: usize,
    weight: Vec<f32>,
    q8: Option<Q8Matrix>,
    q4: Option<Q4Matrix>,
}

impl Linear {
    fn new(out_dim: usize, in_dim: usize, weight: Vec<f32>) -> Result<Self> {
        if weight.len() != out_dim * in_dim {
            return Err(Error::Model(format!(
                "linear weight has {} values, expected {out_dim}x{in_dim}",
                weight.len()
            )));
        }
        Ok(Self {
            out_dim,
            in_dim,
            weight,
            q8: None,
            q4: None,
        })
    }

    fn from_tensor(
        st: &SafeTensors,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Self> {
        let tensor = st.tensor_f32(name)?;
        if tensor.shape() != [expected_out, expected_in] {
            return Err(Error::Model(format!(
                "tensor {name:?} has shape {:?}, expected [{expected_out}, {expected_in}]",
                tensor.shape()
            )));
        }
        Self::new(expected_out, expected_in, tensor.data().to_vec())
    }

    /// Concatenate multiple row blocks (for example Q, K and V projections)
    /// into one fused linear layer so they execute in a single parallel kernel
    /// dispatch. Row order is preserved: the output is the concatenation of
    /// each input projection's output.
    fn from_tensors_fused(
        st: &SafeTensors,
        parts: &[(&str, usize)],
        in_dim: usize,
    ) -> Result<Self> {
        let total_out: usize = parts.iter().map(|(_, rows)| *rows).sum();
        let mut weight = Vec::with_capacity(total_out * in_dim);
        for (name, expected_out) in parts {
            let tensor = st.tensor_f32(name)?;
            if tensor.shape() != [*expected_out, in_dim] {
                return Err(Error::Model(format!(
                    "tensor {name:?} has shape {:?}, expected [{expected_out}, {in_dim}]",
                    tensor.shape()
                )));
            }
            weight.extend_from_slice(tensor.data());
        }
        Self::new(total_out, in_dim, weight)
    }

    pub fn forward(&self, x: &[f32], seq: usize, threads: usize) -> Result<Vec<f32>> {
        let use_fast = self.in_dim >= FAST_LINEAR_MIN_IN_DIM;
        let out = if let Some(q4) = &self.q4 {
            if use_fast {
                matmul_q4_fast(q4, x, seq, threads)?
            } else {
                matmul_q4(q4, x, seq)?
            }
        } else if let Some(q8) = &self.q8 {
            if use_fast {
                matmul_q8_fast(q8, x, seq, threads)?
            } else {
                matmul_q8(q8, x, seq)?
            }
        } else if use_fast {
            linear_parallel(x, seq, self.in_dim, &self.weight, self.out_dim, None, threads)?
        } else {
            linear(x, seq, self.in_dim, &self.weight, self.out_dim, None)?
        };
        Ok(out)
    }

    fn quantize_q8(&mut self) -> Result<()> {
        let quantized = quantize_q8(&self.weight, self.out_dim, self.in_dim)?;
        self.weight.clear();
        self.weight.shrink_to_fit();
        self.q8 = Some(quantized);
        self.q4 = None;
        Ok(())
    }

    fn quantize_q4(&mut self) -> Result<()> {
        let quantized = quantize_q4(&self.weight, self.out_dim, self.in_dim)?;
        self.weight.clear();
        self.weight.shrink_to_fit();
        self.q8 = None;
        self.q4 = Some(quantized);
        Ok(())
    }

    fn weight_bytes(&self) -> usize {
        self.weight.len() * 4
            + self.q8.as_ref().map(|q| q.byte_len()).unwrap_or(0)
            + self.q4.as_ref().map(|q| q.byte_len()).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Vec<f32>,
}

impl RmsNorm {
    fn from_tensor(st: &SafeTensors, name: &str, hidden: usize) -> Result<Self> {
        let tensor = st.tensor_f32(name)?;
        if tensor.shape() != [hidden] {
            return Err(Error::Model(format!(
                "norm tensor {name:?} has shape {:?}, expected [{hidden}]",
                tensor.shape()
            )));
        }
        Ok(Self {
            weight: tensor.data().to_vec(),
        })
    }

    fn forward(&self, x: &[f32], hidden: usize, eps: f32) -> Result<Vec<f32>> {
        rmsnorm(x, 1, hidden, &self.weight, eps)
    }
}

#[derive(Debug, Clone)]
pub struct TransformerLayer {
    input_norm: RmsNorm,
    post_attention_norm: RmsNorm,
    /// Fused Q/K/V projection: rows `[q (hidden), k (kv_dim), v (kv_dim)]`.
    qkv_proj: Linear,
    o_proj: Linear,
    /// Fused gate/up projection: rows `[gate (intermediate), up (intermediate)]`.
    gate_up_proj: Linear,
    down_proj: Linear,
}

impl TransformerLayer {
    fn load(st: &SafeTensors, config: &LlamaConfig, layer: usize) -> Result<Self> {
        let prefix = format!("model.layers.{layer}");
        let hidden = config.hidden_size;
        let kv_dim = config.kv_dim();
        let intermediate = config.intermediate_size;
        let q_name = format!("{prefix}.self_attn.q_proj.weight");
        let k_name = format!("{prefix}.self_attn.k_proj.weight");
        let v_name = format!("{prefix}.self_attn.v_proj.weight");
        let gate_name = format!("{prefix}.mlp.gate_proj.weight");
        let up_name = format!("{prefix}.mlp.up_proj.weight");
        Ok(Self {
            input_norm: RmsNorm::from_tensor(
                st,
                &format!("{prefix}.input_layernorm.weight"),
                hidden,
            )?,
            post_attention_norm: RmsNorm::from_tensor(
                st,
                &format!("{prefix}.post_attention_layernorm.weight"),
                hidden,
            )?,
            qkv_proj: Linear::from_tensors_fused(
                st,
                &[(&q_name, hidden), (&k_name, kv_dim), (&v_name, kv_dim)],
                hidden,
            )?,
            o_proj: Linear::from_tensor(
                st,
                &format!("{prefix}.self_attn.o_proj.weight"),
                hidden,
                hidden,
            )?,
            gate_up_proj: Linear::from_tensors_fused(
                st,
                &[(&gate_name, intermediate), (&up_name, intermediate)],
                hidden,
            )?,
            down_proj: Linear::from_tensor(
                st,
                &format!("{prefix}.mlp.down_proj.weight"),
                hidden,
                intermediate,
            )?,
        })
    }

    fn quantize_q8(&mut self) -> Result<()> {
        for linear in [
            &mut self.qkv_proj,
            &mut self.o_proj,
            &mut self.gate_up_proj,
            &mut self.down_proj,
        ] {
            linear.quantize_q8()?;
        }
        Ok(())
    }

    fn quantize_q4(&mut self) -> Result<()> {
        for linear in [
            &mut self.qkv_proj,
            &mut self.o_proj,
            &mut self.gate_up_proj,
            &mut self.down_proj,
        ] {
            linear.quantize_q4()?;
        }
        Ok(())
    }

    fn weight_bytes(&self) -> usize {
        self.qkv_proj.weight_bytes()
            + self.o_proj.weight_bytes()
            + self.gate_up_proj.weight_bytes()
            + self.down_proj.weight_bytes()
            + (self.input_norm.weight.len() + self.post_attention_norm.weight.len()) * 4
    }
}

#[derive(Debug)]
pub struct LlamaModel {
    config: LlamaConfig,
    embed_tokens: Vec<f32>,
    layers: Vec<TransformerLayer>,
    norm_weight: Vec<f32>,
    lm_head: Option<Linear>,
    tied_q8_head: Option<Q8Matrix>,
    tied_q4_head: Option<Q4Matrix>,
    quantized: bool,
    quantization: &'static str,
    threads: usize,
    rope_inv_freq: Vec<f32>,
}

impl LlamaModel {
    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn quantized(&self) -> bool {
        self.quantized
    }

    /// Weight format currently used: `none`, `q8_block64` or `q4_block64`.
    pub fn quantization(&self) -> &'static str {
        self.quantization
    }

    /// Effective worker thread count used by the dense kernels.
    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    pub fn load_from_safetensors(
        st: &SafeTensors,
        config: LlamaConfig,
        quantize_weights_q8: bool,
    ) -> Result<Self> {
        config.validate()?;
        let names = st.names();
        let architecture = detect_architecture(None, &names)?;
        if !architecture.supported {
            return Err(Error::Unsupported(architecture.reason));
        }
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let embed_tensor = st.tensor_f32("model.embed_tokens.weight")?;
        if embed_tensor.shape() != [vocab, hidden] {
            return Err(Error::Model(format!(
                "embed_tokens has shape {:?}, expected [{vocab}, {hidden}]",
                embed_tensor.shape()
            )));
        }
        let embed_tokens = embed_tensor.data().to_vec();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_index in 0..config.num_hidden_layers {
            layers.push(TransformerLayer::load(st, &config, layer_index)?);
        }
        let norm = st.tensor_f32("model.norm.weight")?;
        if norm.shape() != [hidden] {
            return Err(Error::Model(format!(
                "model.norm.weight has shape {:?}, expected [{hidden}]",
                norm.shape()
            )));
        }
        let norm_weight = norm.data().to_vec();
        let lm_head = if st.contains("lm_head.weight") {
            Some(Linear::from_tensor(st, "lm_head.weight", vocab, hidden)?)
        } else if config.tie_word_embeddings {
            None
        } else {
            return Err(Error::Model(
                "lm_head.weight is missing and config.tie_word_embeddings is false".into(),
            ));
        };
        let head_dim = config.head_dim();
        let rope_inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / config.rope_theta.powf((2.0 * i as f32) / head_dim as f32))
            .collect();
        let mut model = Self {
            config,
            embed_tokens,
            layers,
            norm_weight,
            lm_head,
            tied_q8_head: None,
            tied_q4_head: None,
            quantized: false,
            quantization: "none",
            threads: default_threads(),
            rope_inv_freq,
        };
        if quantize_weights_q8 {
            model.quantize_q8()?;
        }
        Ok(model)
    }

    /// Quantize all projection matrices (and an untied LM head) to Q8 blocks in
    /// memory. Embedding lookup remains f32; a tied head is quantized into a
    /// separate Q8 matrix to preserve tied-weight semantics without duplicating
    /// a dense f32 head.
    pub fn quantize_q8(&mut self) -> Result<()> {
        if self.quantized {
            return Ok(());
        }
        for layer in self.layers.iter_mut() {
            layer.quantize_q8()?;
        }
        if let Some(head) = self.lm_head.as_mut() {
            head.quantize_q8()?;
        } else {
            let q8 = quantize_q8(
                &self.embed_tokens,
                self.config.vocab_size,
                self.config.hidden_size,
            )?;
            self.tied_q8_head = Some(q8);
        }
        self.quantized = true;
        self.quantization = "q8_block64";
        Ok(())
    }

    /// Quantize all projection matrices (and an untied LM head) to Q4 block-32
    /// weights. This is the fastest CPU format: half the memory traffic of Q8
    /// with a small accuracy trade-off.
    pub fn quantize_q4(&mut self) -> Result<()> {
        if self.quantized {
            return Ok(());
        }
        for layer in self.layers.iter_mut() {
            layer.quantize_q4()?;
        }
        if let Some(head) = self.lm_head.as_mut() {
            head.quantize_q4()?;
        } else {
            let q4 = quantize_q4(
                &self.embed_tokens,
                self.config.vocab_size,
                self.config.hidden_size,
            )?;
            self.tied_q4_head = Some(q4);
        }
        self.quantized = true;
        self.quantization = "q4_block64";
        Ok(())
    }

    pub fn approximate_weight_bytes(&self) -> usize {
        let mut total = self.embed_tokens.len() * 4 + self.norm_weight.len() * 4;
        if let Some(head) = &self.lm_head {
            total += head.weight_bytes();
        }
        if let Some(q8) = &self.tied_q8_head {
            total += q8.byte_len();
        }
        if let Some(q4) = &self.tied_q4_head {
            total += q4.byte_len();
        }
        for layer in &self.layers {
            total += layer.weight_bytes();
        }
        total
    }

    fn logits_for_hidden(&self, hidden_vec: &[f32], threads: usize) -> Result<Vec<f32>> {
        let hidden = self.config.hidden_size;
        if let Some(head) = &self.lm_head {
            return head.forward(hidden_vec, 1, threads);
        }
        let use_fast = hidden >= FAST_LINEAR_MIN_IN_DIM;
        if let Some(q8) = &self.tied_q8_head {
            return if use_fast {
                matmul_q8_fast(q8, hidden_vec, 1, threads)
            } else {
                matmul_q8(q8, hidden_vec, 1)
            };
        }
        if let Some(q4) = &self.tied_q4_head {
            return if use_fast {
                matmul_q4_fast(q4, hidden_vec, 1, threads)
            } else {
                matmul_q4(q4, hidden_vec, 1)
            };
        }
        if use_fast {
            linear_parallel(
                hidden_vec,
                1,
                hidden,
                &self.embed_tokens,
                self.config.vocab_size,
                None,
                threads,
            )
        } else {
            linear(
                hidden_vec,
                1,
                hidden,
                &self.embed_tokens,
                self.config.vocab_size,
                None,
            )
        }
    }

    fn token_embedding(&self, token: u32) -> Result<Vec<f32>> {
        let vocab = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        let index = token as usize;
        if index >= vocab {
            return Err(Error::InvalidArgument(format!(
                "token id {token} out of range for vocabulary size {vocab}"
            )));
        }
        Ok(self.embed_tokens[index * hidden..(index + 1) * hidden].to_vec())
    }

    /// Run `tokens` at absolute positions starting at `start_position`,
    /// writing new K/V entries into the paged cache. Returns the logits for the
    /// last token in `tokens`.
    pub fn forward_tokens(
        &self,
        kv: &mut KvCacheManager,
        sequence_id: SequenceId,
        tokens: &[u32],
        start_position: usize,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "forward_tokens requires at least one token".into(),
            ));
        }
        if start_position + tokens.len() > self.config.max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "sequence positions exceed max_position_embeddings {}",
                self.config.max_position_embeddings
            )));
        }
        let hidden = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let num_kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let kv_dim = self.config.kv_dim();
        let group = num_heads / num_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let eps = self.config.rms_norm_eps;
        let threads = self.threads;
        let block_table = kv.sequence_block_table(sequence_id)?.to_vec();
        let block_size = kv.config().block_size;
        let mut last_logits = Vec::new();
        let mut attention = vec![0.0f32; hidden];
        let mut scores: Vec<f32> = Vec::new();
        let mut rope_cos = vec![0.0f32; head_dim / 2];
        let mut rope_sin = vec![0.0f32; head_dim / 2];

        for (offset, token) in tokens.iter().enumerate() {
            let position = start_position + offset;
            for (i, inv_freq) in self.rope_inv_freq.iter().enumerate() {
                let angle = position as f32 * inv_freq;
                let (sin, cos) = angle.sin_cos();
                rope_cos[i] = cos;
                rope_sin[i] = sin;
            }
            let mut x = self.token_embedding(*token)?;
            for (layer_index, layer) in self.layers.iter().enumerate() {
                let normed = layer.input_norm.forward(&x, hidden, eps)?;
                let mut qkv = layer.qkv_proj.forward(&normed, 1, threads)?;
                let (q_part, rest) = qkv.split_at_mut(hidden);
                let (k_part, v_part) = rest.split_at_mut(kv_dim);
                for head in 0..num_heads {
                    let start = head * head_dim;
                    rope_apply_table(
                        &mut q_part[start..start + head_dim],
                        &rope_cos,
                        &rope_sin,
                    );
                }
                for head in 0..num_kv_heads {
                    let start = head * head_dim;
                    rope_apply_table(
                        &mut k_part[start..start + head_dim],
                        &rope_cos,
                        &rope_sin,
                    );
                }
                if k_part.len() != kv_dim || v_part.len() != kv_dim {
                    return Err(Error::Execution(format!(
                        "K/V projection produced {} / {} dims, expected {kv_dim}",
                        k_part.len(),
                        v_part.len()
                    )));
                }
                kv.write_kv_at(sequence_id, layer_index, position, k_part, v_part)?;
                let q: &[f32] = q_part;

                // Attention: grouped query heads share each KV head. K and V
                // passes walk physical KV blocks once per layer/position and
                // process all query heads (specialized three-head NEON helpers
                // for GQA group=3 models such as SmolLM/Llama) instead of
                // repeating block lookups per KV head.
                attention.fill(0.0);
                let positions = position + 1;
                scores.clear();
                scores.resize(num_heads * positions, 0.0);
                let mut pos_base = 0usize;
                for &block_id in &block_table {
                    if pos_base >= positions {
                        break;
                    }
                    let (k_block, _) = kv.layer_block_slices(block_id, layer_index)?;
                    let count = block_size.min(positions - pos_base);
                    for slot in 0..count {
                        let pos = pos_base + slot;
                        let k_all = &k_block[slot * kv_dim..slot * kv_dim + kv_dim];
                        for kv_head in 0..num_kv_heads {
                            let kv_start = kv_head * head_dim;
                            let k_vec = &k_all[kv_start..kv_start + head_dim];
                            let first_head = kv_head * group;
                            if group == 3 {
                                let q0 = first_head * head_dim;
                                let q1 = (first_head + 1) * head_dim;
                                let q2 = (first_head + 2) * head_dim;
                                let (d0, d1, d2) = dot3_f32(
                                    &q[q0..q0 + head_dim],
                                    &q[q1..q1 + head_dim],
                                    &q[q2..q2 + head_dim],
                                    k_vec,
                                );
                                scores[first_head * positions + pos] = d0 * scale;
                                scores[(first_head + 1) * positions + pos] = d1 * scale;
                                scores[(first_head + 2) * positions + pos] = d2 * scale;
                            } else {
                                for g in 0..group {
                                    let q_head = first_head + g;
                                    let q_vec = &q[q_head * head_dim..(q_head + 1) * head_dim];
                                    scores[q_head * positions + pos] =
                                        dot_f32(q_vec, k_vec) * scale;
                                }
                            }
                        }
                    }
                    pos_base += count;
                }
                for head in 0..num_heads {
                    softmax_in_place(&mut scores[head * positions..(head + 1) * positions]);
                }
                let mut pos_base = 0usize;
                for &block_id in &block_table {
                    if pos_base >= positions {
                        break;
                    }
                    let (_, v_block) = kv.layer_block_slices(block_id, layer_index)?;
                    let count = block_size.min(positions - pos_base);
                    for slot in 0..count {
                        let pos = pos_base + slot;
                        let v_all = &v_block[slot * kv_dim..slot * kv_dim + kv_dim];
                        for kv_head in 0..num_kv_heads {
                            let kv_start = kv_head * head_dim;
                            let v_vec = &v_all[kv_start..kv_start + head_dim];
                            let first_head = kv_head * group;
                            if group == 3 {
                                let w0 = scores[first_head * positions + pos];
                                let w1 = scores[(first_head + 1) * positions + pos];
                                let w2 = scores[(first_head + 2) * positions + pos];
                                if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 {
                                    continue;
                                }
                                let base = first_head * head_dim;
                                let (prefix, rest) =
                                    attention.split_at_mut(base + head_dim);
                                let head0 = &mut prefix[base..base + head_dim];
                                let (head1, tail) = rest.split_at_mut(head_dim);
                                let head2 = &mut tail[..head_dim];
                                axpy3_f32(head0, head1, head2, v_vec, w0, w1, w2);
                            } else {
                                for g in 0..group {
                                    let weight = scores[(first_head + g) * positions + pos];
                                    if weight == 0.0 {
                                        continue;
                                    }
                                    let q_head = first_head + g;
                                    let out_head = &mut attention
                                        [q_head * head_dim..(q_head + 1) * head_dim];
                                    axpy_f32(out_head, v_vec, weight);
                                }
                            }
                        }
                    }
                    pos_base += count;
                }
                let projected = layer.o_proj.forward(&attention, 1, threads)?;
                for i in 0..hidden {
                    x[i] += projected[i];
                }
                let normed_mlp = layer.post_attention_norm.forward(&x, hidden, eps)?;
                let mut gate_up = layer.gate_up_proj.forward(&normed_mlp, 1, threads)?;
                let intermediate = gate_up.len() / 2;
                let (gate, up) = gate_up.split_at_mut(intermediate);
                silu_in_place(gate);
                for i in 0..intermediate {
                    gate[i] *= up[i];
                }
                let down = layer.down_proj.forward(gate, 1, threads)?;
                for i in 0..hidden {
                    x[i] += down[i];
                }
            }
            let final_hidden = rmsnorm(&x, 1, hidden, &self.norm_weight, eps)?;
            last_logits = self.logits_for_hidden(&final_hidden, threads)?;
        }
        if last_logits.iter().any(|value| !value.is_finite()) {
            return Err(Error::Execution(
                "non-finite logits produced by transformer forward".into(),
            ));
        }
        Ok(last_logits)
    }
}

#[inline]
fn rope_apply_table(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let x1 = head[i];
        let x2 = head[i + half];
        head[i] = x1 * cos[i] - x2 * sin[i];
        head[i + half] = x2 * cos[i] + x1 * sin[i];
    }
}

/// Load `config.json` + a single `model.safetensors` from a model directory.
pub fn load_model_directory(
    directory: &Path,
    quantize_weights_q8: bool,
) -> Result<(LlamaModel, LlamaConfig)> {
    if !directory.is_dir() {
        return Err(Error::NotFound(format!(
            "model directory not found: {}",
            directory.display()
        )));
    }
    let config_path = directory.join("config.json");
    if !config_path.is_file() {
        return Err(Error::Model(format!(
            "config.json not found in {} (required for head/dimension configuration)",
            directory.display()
        )));
    }
    let config_text = std::fs::read_to_string(&config_path)?;
    let config_json = Json::parse(&config_text)?;
    let config = LlamaConfig::from_json(&config_json)?;
    let weights_path = if directory.join("model.safetensors").is_file() {
        directory.join("model.safetensors")
    } else {
        let shards: Vec<_> = std::fs::read_dir(directory)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect();
        match shards.len() {
            1 => shards[0].clone(),
            0 => {
                return Err(Error::Model(format!(
                    "no .safetensors weights found in {}",
                    directory.display()
                )))
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "{} contains {} safetensors shards; sharded weight loading is not implemented yet",
                    directory.display(),
                    shards.len()
                )))
            }
        }
    };
    let st = SafeTensors::open(&weights_path)?;
    let names = st.names();
    let architecture = detect_architecture(Some(&config_json), &names)?;
    if !architecture.supported {
        return Err(Error::Unsupported(architecture.reason));
    }
    let model = LlamaModel::load_from_safetensors(&st, config.clone(), quantize_weights_q8)?;
    Ok((model, config))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kv_cache::{KvCacheConfig, KvCacheManager};
    use anynpu_core::Json;
    use std::collections::BTreeMap;

    pub(crate) fn test_config() -> LlamaConfig {
        LlamaConfig {
            vocab_size: 256,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: false,
        }
    }

    pub(crate) fn write_test_model(
        directory: &Path,
        config: &LlamaConfig,
        seed: u64,
        tied: bool,
    ) -> Result<()> {
        std::fs::create_dir_all(directory)?;
        let mut config_json = config.to_json();
        if let Some(map) = match &mut config_json {
            Json::Object(map) => Some(map),
            _ => None,
        } {
            map.insert("model_type".into(), "llama".into());
            map.insert(
                "architectures".into(),
                Json::Array(vec![Json::String("LlamaForCausalLM".into())]),
            );
        }
        std::fs::write(
            directory.join("config.json"),
            config_json.to_string_pretty(),
        )?;
        let mut rng_state = seed.max(1);
        let mut next = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            ((rng_state % 1000) as f32 / 1000.0 - 0.5) * 0.08
        };
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| {
            tensors.insert(name, (shape, data));
        };
        let hidden = config.hidden_size;
        let kv_dim = config.kv_dim();
        let intermediate = config.intermediate_size;
        put(
            "model.embed_tokens.weight".into(),
            vec![config.vocab_size, hidden],
            (0..config.vocab_size * hidden).map(|_| next()).collect(),
        );
        for layer in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");
            for (suffix, shape) in [
                ("self_attn.q_proj.weight", vec![hidden, hidden]),
                ("self_attn.k_proj.weight", vec![kv_dim, hidden]),
                ("self_attn.v_proj.weight", vec![kv_dim, hidden]),
                ("self_attn.o_proj.weight", vec![hidden, hidden]),
                ("mlp.gate_proj.weight", vec![intermediate, hidden]),
                ("mlp.up_proj.weight", vec![intermediate, hidden]),
                ("mlp.down_proj.weight", vec![hidden, intermediate]),
            ] {
                let count: usize = shape.iter().product();
                put(
                    format!("{prefix}.{suffix}"),
                    shape,
                    (0..count).map(|_| next()).collect(),
                );
            }
            for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                put(
                    format!("{prefix}.{suffix}"),
                    vec![hidden],
                    (0..hidden).map(|i| 1.0 + (i as f32) * 0.001).collect(),
                );
            }
        }
        put(
            "model.norm.weight".into(),
            vec![hidden],
            (0..hidden).map(|i| 1.0 + (i as f32) * 0.001).collect(),
        );
        if !tied {
            put(
                "lm_head.weight".into(),
                vec![config.vocab_size, hidden],
                (0..config.vocab_size * hidden).map(|_| next()).collect(),
            );
        }
        let mut header = BTreeMap::new();
        let mut data = Vec::new();
        let mut offset = 0usize;
        for (name, (shape, values)) in &tensors {
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut entry = BTreeMap::new();
            entry.insert("dtype".into(), Json::String("F32".into()));
            entry.insert(
                "shape".into(),
                Json::Array(shape.iter().map(|d| Json::from(*d)).collect()),
            );
            entry.insert(
                "data_offsets".into(),
                Json::Array(vec![Json::from(offset), Json::from(offset + raw.len())]),
            );
            header.insert(name.clone(), Json::Object(entry));
            offset += raw.len();
            data.extend_from_slice(&raw);
        }
        let header_text = Json::Object(header).to_string_compact();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_text.as_bytes());
        bytes.extend_from_slice(&data);
        std::fs::write(directory.join("model.safetensors"), bytes)?;
        Ok(())
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "anynpu-llm-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(crate) fn cache_for(config: &LlamaConfig, blocks: usize) -> KvCacheManager {
        KvCacheManager::new(KvCacheConfig {
            num_layers: config.num_hidden_layers,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim(),
            block_size: 4,
            num_blocks: blocks,
        })
        .unwrap()
    }

    #[test]
    fn incremental_decode_matches_full_sequence_forward() {
        let config = test_config();
        let dir = temp_dir("incremental");
        write_test_model(&dir, &config, 42, false).unwrap();
        let (model, loaded) = load_model_directory(&dir, false).unwrap();
        assert_eq!(loaded, config);
        let tokens = vec![1u32, 5, 2, 9, 4, 7];

        // Full forward at once.
        let mut full_cache = cache_for(&config, 8);
        full_cache.reserve_sequence(1, &tokens, tokens.len() + 4).unwrap();
        let full_logits = model.forward_tokens(&mut full_cache, 1, &tokens, 0).unwrap();

        // Incremental: feed one token at a time through the same paged cache.
        let mut inc_cache = cache_for(&config, 8);
        inc_cache.reserve_sequence(2, &tokens, tokens.len() + 4).unwrap();
        let mut last = Vec::new();
        for (position, token) in tokens.iter().enumerate() {
            last = model
                .forward_tokens(&mut inc_cache, 2, &[*token], position)
                .unwrap();
        }
        assert_eq!(full_logits.len(), config.vocab_size);
        let max_diff = full_logits
            .iter()
            .zip(last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "incremental vs full diff {max_diff}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn q8_quantized_weights_approximate_f32_logits() {
        let config = test_config();
        let dir = temp_dir("q8");
        write_test_model(&dir, &config, 9, false).unwrap();
        let (f32_model, _) = load_model_directory(&dir, false).unwrap();
        let (q8_model, _) = load_model_directory(&dir, true).unwrap();
        assert!(q8_model.quantized());
        assert_eq!(q8_model.quantized(), true);
        let tokens = vec![3u32, 1, 4];
        let mut cache_a = cache_for(&config, 4);
        cache_a.reserve_sequence(1, &tokens, 8).unwrap();
        let logits_a = f32_model.forward_tokens(&mut cache_a, 1, &tokens, 0).unwrap();
        let mut cache_b = cache_for(&config, 4);
        cache_b.reserve_sequence(1, &tokens, 8).unwrap();
        let logits_b = q8_model.forward_tokens(&mut cache_b, 1, &tokens, 0).unwrap();
        let mean_abs = logits_a
            .iter()
            .zip(logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / logits_a.len() as f32;
        let max_abs = logits_a
            .iter()
            .zip(logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mean_abs < 0.05, "mean abs diff {mean_abs}");
        assert!(max_abs < 0.5, "max abs diff {max_abs}");
        // Quantized model holds fewer weight bytes than the f32 model.
        assert!(q8_model.approximate_weight_bytes() < f32_model.approximate_weight_bytes());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tied_embeddings_head_works_without_lm_head_tensor() {
        let config = LlamaConfig {
            tie_word_embeddings: true,
            ..test_config()
        };
        let dir = temp_dir("tied");
        write_test_model(&dir, &config, 5, true).unwrap();
        let (model, _) = load_model_directory(&dir, false).unwrap();
        assert!(model.lm_head.is_none());
        let tokens = vec![2u32, 3];
        let mut cache = cache_for(&config, 4);
        cache.reserve_sequence(1, &tokens, 8).unwrap();
        let logits = model.forward_tokens(&mut cache, 1, &tokens, 0).unwrap();
        assert_eq!(logits.len(), config.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unsupported_architecture_and_missing_files_error() {
        let dir = temp_dir("bad");
        std::fs::write(dir.join("config.json"), r#"{"model_type":"gpt2","vocab_size":8,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":1}"#).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"not-a-real-file").unwrap();
        let error = load_model_directory(&dir, false).unwrap_err();
        assert_eq!(error.kind(), "model");
        let missing = temp_dir("missing");
        assert!(load_model_directory(&missing, false).is_err());
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&missing).ok();
    }
}
