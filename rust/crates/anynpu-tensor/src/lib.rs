//! Dense f32 tensor storage and CPU reference kernels used by the Rust runtime.
//!
//! The reference kernels favor clarity and correctness over peak throughput:
//! they are the conformance baseline for future optimized and vendor kernels.

use anynpu_core::parallel::parallel_for_range;
use anynpu_core::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(Error::InvalidArgument(format!(
                "tensor shape {:?} expects {expected} values, got {}",
                shape,
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let expected: usize = shape.iter().product();
        Ok(Self {
            shape,
            data: vec![0.0; expected],
        })
    }

    pub fn from_vec(data: Vec<f32>) -> Result<Self> {
        let len = data.len();
        Self::new(vec![len], data)
    }

    pub fn from_2d(data: Vec<f32>, rows: usize, cols: usize) -> Result<Self> {
        Self::new(vec![rows, cols], data)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn get(&self, index: &[usize]) -> Result<f32> {
        if index.len() != self.shape.len() {
            return Err(Error::InvalidArgument(format!(
                "index rank {} does not match tensor rank {}",
                index.len(),
                self.shape.len()
            )));
        }
        let mut offset = 0usize;
        for (position, (&dim_index, &dim_size)) in index.iter().zip(self.shape.iter()).enumerate()
        {
            if dim_index >= dim_size {
                return Err(Error::InvalidArgument(format!(
                    "index {dim_index} out of bounds for axis {position} of size {dim_size}"
                )));
            }
            offset = offset * dim_size + dim_index;
        }
        Ok(self.data[offset])
    }
}

/// Row-major matrix multiplication `A [m, k] * B [k, n] -> [m, n]`.
pub fn matmul(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Result<Vec<f32>> {
    if a.len() != m * k || b.len() != k * n {
        return Err(Error::InvalidArgument(format!(
            "matmul shape mismatch: A len {} for {m}x{k}, B len {} for {k}x{n}",
            a.len(),
            b.len()
        )));
    }
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        for kk in 0..k {
            let av = a_row[kk];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[kk * n..(kk + 1) * n];
            for j in 0..n {
                out_row[j] += av * b_row[j];
            }
        }
    }
    Ok(out)
}

/// Linear projection for `seq` tokens: `x [seq, in_dim] * weight^T [out_dim, in_dim]`.
pub fn linear(
    x: &[f32],
    seq: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    if x.len() != seq * in_dim {
        return Err(Error::InvalidArgument(format!(
            "linear input has {} values, expected {seq}x{in_dim}",
            x.len()
        )));
    }
    if weight.len() != out_dim * in_dim {
        return Err(Error::InvalidArgument(format!(
            "linear weight has {} values, expected {out_dim}x{in_dim}",
            weight.len()
        )));
    }
    if let Some(b) = bias {
        if b.len() != out_dim {
            return Err(Error::InvalidArgument(format!(
                "linear bias has {} values, expected {out_dim}",
                b.len()
            )));
        }
    }
    let mut out = vec![0.0f32; seq * out_dim];
    for t in 0..seq {
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let out_row = &mut out[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            let mut sum = 0.0f32;
            for i in 0..in_dim {
                sum += x_row[i] * w_row[i];
            }
            if let Some(b) = bias {
                sum += b[o];
            }
            out_row[o] = sum;
        }
    }
    Ok(out)
}

/// Parallel/SIMD linear projection for `seq` tokens. Mathematically equivalent
/// to [`linear`]; uses NEON FMA on aarch64 and splits output rows across the
/// persistent worker pool. Used by the LLM engine for large dense layers.
pub fn linear_parallel(
    x: &[f32],
    seq: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    threads: usize,
) -> Result<Vec<f32>> {
    if x.len() != seq * in_dim {
        return Err(Error::InvalidArgument(format!(
            "linear input has {} values, expected {seq}x{in_dim}",
            x.len()
        )));
    }
    if weight.len() != out_dim * in_dim {
        return Err(Error::InvalidArgument(format!(
            "linear weight has {} values, expected {out_dim}x{in_dim}",
            weight.len()
        )));
    }
    if let Some(b) = bias {
        if b.len() != out_dim {
            return Err(Error::InvalidArgument(format!(
                "linear bias has {} values, expected {out_dim}",
                b.len()
            )));
        }
    }
    let total = seq * out_dim;
    let mut out = vec![0.0f32; total];
    if total == 0 {
        return Ok(out);
    }
    let x_ptr = x.as_ptr() as usize;
    let weight_ptr = weight.as_ptr() as usize;
    let bias_ptr = bias.map(|values| values.as_ptr() as usize).unwrap_or(0);
    let out_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "aarch64")]
    {
        parallel_for_range(threads, total, |start, end| unsafe {
            linear_range_neon(x_ptr, weight_ptr, bias_ptr, out_ptr, start, end, in_dim, out_dim);
        });
        Ok(out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        parallel_for_range(threads, total, |start, end| unsafe {
            linear_range_scalar(
                x_ptr, weight_ptr, bias_ptr, out_ptr, start, end, in_dim, out_dim,
            );
        });
        Ok(out)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(x: *const f32, weight: *const f32, len: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut index = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    while index + 16 <= len {
        acc0 = vfmaq_f32(acc0, vld1q_f32(x.add(index)), vld1q_f32(weight.add(index)));
        acc1 = vfmaq_f32(
            acc1,
            vld1q_f32(x.add(index + 4)),
            vld1q_f32(weight.add(index + 4)),
        );
        acc2 = vfmaq_f32(
            acc2,
            vld1q_f32(x.add(index + 8)),
            vld1q_f32(weight.add(index + 8)),
        );
        acc3 = vfmaq_f32(
            acc3,
            vld1q_f32(x.add(index + 12)),
            vld1q_f32(weight.add(index + 12)),
        );
        index += 16;
    }
    let mut combined = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while index + 4 <= len {
        combined = vfmaq_f32(
            combined,
            vld1q_f32(x.add(index)),
            vld1q_f32(weight.add(index)),
        );
        index += 4;
    }
    let mut sum = vaddvq_f32(combined);
    while index < len {
        sum += *x.add(index) * *weight.add(index);
        index += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn linear_range_neon(
    x_ptr: usize,
    weight_ptr: usize,
    bias_ptr: usize,
    out_ptr: usize,
    start: usize,
    end: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let x = x_ptr as *const f32;
    let weight = weight_ptr as *const f32;
    let out = out_ptr as *mut f32;
    for index in start..end {
        let token = index / out_dim;
        let row = index - token * out_dim;
        let mut sum = dot_f32_neon(x.add(token * in_dim), weight.add(row * in_dim), in_dim);
        if bias_ptr != 0 {
            sum += *(bias_ptr as *const f32).add(row);
        }
        *out.add(index) = sum;
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn linear_range_scalar(
    x_ptr: usize,
    weight_ptr: usize,
    bias_ptr: usize,
    out_ptr: usize,
    start: usize,
    end: usize,
    in_dim: usize,
    out_dim: usize,
) {
    let x = x_ptr as *const f32;
    let weight = weight_ptr as *const f32;
    let out = out_ptr as *mut f32;
    for index in start..end {
        let token = index / out_dim;
        let row = index - token * out_dim;
        let x_row = std::slice::from_raw_parts(x.add(token * in_dim), in_dim);
        let w_row = std::slice::from_raw_parts(weight.add(row * in_dim), in_dim);
        let mut acc = [0.0f32; 4];
        let mut i = 0usize;
        while i + 4 <= in_dim {
            acc[0] += x_row[i] * w_row[i];
            acc[1] += x_row[i + 1] * w_row[i + 1];
            acc[2] += x_row[i + 2] * w_row[i + 2];
            acc[3] += x_row[i + 3] * w_row[i + 3];
            i += 4;
        }
        let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        while i < in_dim {
            sum += x_row[i] * w_row[i];
            i += 1;
        }
        if bias_ptr != 0 {
            sum += *(bias_ptr as *const f32).add(row);
        }
        *out.add(index) = sum;
    }
}

pub fn rmsnorm(x: &[f32], seq: usize, dim: usize, weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    if x.len() != seq * dim || weight.len() != dim {
        return Err(Error::InvalidArgument(format!(
            "rmsnorm expects x[{seq}x{dim}] and weight[{dim}]"
        )));
    }
    if eps <= 0.0 {
        return Err(Error::InvalidArgument("rmsnorm eps must be positive".into()));
    }
    let mut out = vec![0.0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    if dim >= 16 && dim % 4 == 0 {
        unsafe {
            rmsnorm_neon(x, seq, dim, weight, eps, &mut out);
        }
        return Ok(out);
    }
    for t in 0..seq {
        let row = &x[t * dim..(t + 1) * dim];
        let mean_square = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (mean_square + eps).sqrt();
        for i in 0..dim {
            out[t * dim + i] = row[i] * inv * weight[i];
        }
    }
    Ok(out)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rmsnorm_neon(
    x: &[f32],
    seq: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let weight_ptr = weight.as_ptr();
    let x_ptr = x.as_ptr();
    let out_ptr = out.as_mut_ptr();
    for t in 0..seq {
        let row = x_ptr.add(t * dim);
        let dst = out_ptr.add(t * dim);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut index = 0usize;
        while index + 8 <= dim {
            let v0 = vld1q_f32(row.add(index));
            let v1 = vld1q_f32(row.add(index + 4));
            acc0 = vfmaq_f32(acc0, v0, v0);
            acc1 = vfmaq_f32(acc1, v1, v1);
            index += 8;
        }
        let mut sum_sq = vaddvq_f32(vaddq_f32(acc0, acc1));
        while index < dim {
            let value = *row.add(index);
            sum_sq += value * value;
            index += 1;
        }
        let inv = 1.0 / ((sum_sq / dim as f32) + eps).sqrt();
        let inv_vec = vdupq_n_f32(inv);
        let mut i = 0usize;
        while i + 4 <= dim {
            let values = vld1q_f32(row.add(i));
            let weights = vld1q_f32(weight_ptr.add(i));
            let scaled = vmulq_f32(vmulq_f32(values, weights), inv_vec);
            vst1q_f32(dst.add(i), scaled);
            i += 4;
        }
        while i < dim {
            *dst.add(i) = *row.add(i) * *weight_ptr.add(i) * inv;
            i += 1;
        }
    }
}

pub fn silu_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            silu_neon(values);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for value in values.iter_mut() {
            let x = *value;
            *value = x / (1.0 + (-x).exp());
        }
    }
}

/// NEON SiLU using a degree-6 range-reduced polynomial for exp(-x)
/// (relative error below ~1e-6 on the reduced interval).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silu_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = values.len();
    let ptr = values.as_mut_ptr();
    let one = vdupq_n_f32(1.0);
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2 = vdupq_n_f32(std::f32::consts::LN_2);
    let c6 = vdupq_n_f32(1.0 / 720.0);
    let c5 = vdupq_n_f32(1.0 / 120.0);
    let c4 = vdupq_n_f32(1.0 / 24.0);
    let c3 = vdupq_n_f32(1.0 / 6.0);
    let c2 = vdupq_n_f32(0.5);
    let low = vdupq_n_f32(-87.0);
    let high = vdupq_n_f32(87.0);
    let bias = vdupq_n_s32(127);
    let mut index = 0usize;
    while index + 4 <= len {
        let x = vld1q_f32(ptr.add(index));
        let neg = vnegq_f32(x);
        let clamped = vminq_f32(vmaxq_f32(neg, low), high);
        let n_i = vcvtnq_s32_f32(vmulq_f32(clamped, log2e));
        let n_f = vcvtq_f32_s32(n_i);
        let r = vsubq_f32(clamped, vmulq_f32(n_f, ln2));
        let mut p = c6;
        p = vfmaq_f32(c5, p, r);
        p = vfmaq_f32(c4, p, r);
        p = vfmaq_f32(c3, p, r);
        p = vfmaq_f32(c2, p, r);
        p = vfmaq_f32(one, p, r);
        p = vfmaq_f32(one, p, r);
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n_i, bias), 23));
        let exp_neg = vmulq_f32(p, pow2);
        let result = vdivq_f32(x, vaddq_f32(one, exp_neg));
        vst1q_f32(ptr.add(index), result);
        index += 4;
    }
    while index < len {
        let x = *ptr.add(index);
        *ptr.add(index) = x / (1.0 + (-x).exp());
        index += 1;
    }
}

pub fn gelu_in_place(values: &mut [f32]) {
    // Exact GELU using the error function approximation from Abramowitz-Stegun.
    for value in values.iter_mut() {
        let x = *value;
        let cdf = 0.5 * (1.0 + erf(x / std::f32::consts::SQRT_2));
        *value = x * cdf;
    }
}

fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fast_exp_f32x4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2 = vdupq_n_f32(std::f32::consts::LN_2);
    let c6 = vdupq_n_f32(1.0 / 720.0);
    let c5 = vdupq_n_f32(1.0 / 120.0);
    let c4 = vdupq_n_f32(1.0 / 24.0);
    let c3 = vdupq_n_f32(1.0 / 6.0);
    let c2 = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let low = vdupq_n_f32(-87.0);
    let high = vdupq_n_f32(87.0);
    let bias = vdupq_n_s32(127);
    let clamped = vminq_f32(vmaxq_f32(x, low), high);
    let n_i = vcvtnq_s32_f32(vmulq_f32(clamped, log2e));
    let n_f = vcvtq_f32_s32(n_i);
    let r = vsubq_f32(clamped, vmulq_f32(n_f, ln2));
    let mut p = c6;
    p = vfmaq_f32(c5, p, r);
    p = vfmaq_f32(c4, p, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);
    let pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n_i, bias), 23));
    vmulq_f32(p, pow2)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn softmax_exp_neon(values: &mut [f32], max: f32) {
    use std::arch::aarch64::*;
    let len = values.len();
    let ptr = values.as_mut_ptr();
    let max_vec = vdupq_n_f32(max);
    let mut index = 0usize;
    while index + 4 <= len {
        let x = vld1q_f32(ptr.add(index));
        let shifted = vsubq_f32(x, max_vec);
        let exp = fast_exp_f32x4(shifted);
        vst1q_f32(ptr.add(index), exp);
        index += 4;
    }
    while index < len {
        *ptr.add(index) = (*ptr.add(index) - max).exp();
        index += 1;
    }
}

pub fn softmax_in_place(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        softmax_exp_neon(values, max);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for value in values.iter_mut() {
        *value = (*value - max).exp();
    }
    let sum: f32 = values.iter().sum();
    if sum > 0.0 {
        for value in values.iter_mut() {
            *value /= sum;
        }
    }
}

/// Hugging Face Llama-style split-half rotary embedding for one head vector.
/// `position` is the token position, `theta` the RoPE base.
pub fn rope_in_place(head: &mut [f32], position: usize, theta: f32) {
    let dim = head.len();
    if dim == 0 || dim % 2 != 0 {
        return;
    }
    let half = dim / 2;
    let pos = position as f32;
    for i in 0..half {
        let exponent = (2.0 * i as f32) / dim as f32;
        let inv_freq = 1.0 / theta.powf(exponent);
        let angle = pos * inv_freq;
        let (sin, cos) = angle.sin_cos();
        let x1 = head[i];
        let x2 = head[i + half];
        head[i] = x1 * cos - x2 * sin;
        head[i + half] = x2 * cos + x1 * sin;
    }
}

pub fn argmax(values: &[f32]) -> Option<usize> {
    if values.is_empty() || values.iter().any(|v| v.is_nan()) {
        return None;
    }
    let mut best_index = 0usize;
    let mut best = values[0];
    for (index, value) in values.iter().enumerate().skip(1) {
        if *value > best {
            best = *value;
            best_index = index;
        }
    }
    Some(best_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_and_linear_are_correct() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let product = matmul(&a, 2, 3, &b, 2).unwrap();
        assert_eq!(product, vec![58.0, 64.0, 139.0, 154.0]);

        // Linear weight is stored [out, in] like Hugging Face Linear layers.
        let weight = vec![1.0, 2.0, 3.0, 4.0]; // out_dim 2, in_dim 2
        let out = linear(&[2.0, 1.0], 1, 2, &weight, 2, Some(&[0.5, -0.5])).unwrap();
        assert_eq!(out, vec![4.5, 9.5]);
    }

    #[test]
    fn shape_validation_rejects_bad_inputs() {
        assert!(Tensor::new(vec![2, 2], vec![1.0, 2.0]).is_err());
        assert!(matmul(&[1.0, 2.0], 2, 2, &[1.0, 2.0, 3.0, 4.0], 2).is_err());
        assert!(linear(&[1.0], 1, 2, &[1.0, 2.0], 1, None).is_err());
    }

    #[test]
    fn softmax_and_norms_behave() {
        let mut logits = vec![1.0, 2.0, 3.0];
        softmax_in_place(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);

        let normalized = rmsnorm(&[1.0, 1.0], 1, 2, &[1.0, 2.0], 1e-6).unwrap();
        assert!((normalized[0] - 1.0).abs() < 1e-5);
        assert!((normalized[1] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn rope_preserves_norm_and_rotates_position_zero_identity() {
        let original = vec![0.5, -0.25, 0.75, 0.1];
        let mut at_zero = original.clone();
        rope_in_place(&mut at_zero, 0, 10000.0);
        for (a, b) in at_zero.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        let mut rotated = original.clone();
        rope_in_place(&mut rotated, 3, 10000.0);
        let norm_before: f32 = original.iter().map(|v| v * v).sum();
        let norm_after: f32 = rotated.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-5);
        assert!(rotated != original);
    }

    #[test]
    fn linear_parallel_matches_reference_across_threads() {
        let in_dim = 96usize;
        let out_dim = 64usize;
        let x: Vec<f32> = (0..in_dim * 2)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let weight: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i as f32) * 0.11).cos() * 0.2)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.001).collect();
        let reference = linear(&x, 2, in_dim, &weight, out_dim, Some(&bias)).unwrap();
        for threads in [1usize, 2, 4] {
            let parallel =
                linear_parallel(&x, 2, in_dim, &weight, out_dim, Some(&bias), threads).unwrap();
            assert_eq!(reference.len(), parallel.len());
            let max_diff = reference
                .iter()
                .zip(parallel.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "threads={threads} max_diff={max_diff}");
        }
        assert!(linear_parallel(&[1.0], 1, 2, &weight, out_dim, None, 2).is_err());
    }

    #[test]
    fn silu_vector_path_matches_scalar_exp() {
        let inputs: Vec<f32> = (0..64).map(|i| -8.0 + i as f32 * 0.25).collect();
        let mut outputs = inputs.clone();
        silu_in_place(&mut outputs);
        for (input, output) in inputs.iter().zip(outputs.iter()) {
            let expected = input / (1.0 + (-input).exp());
            assert!(
                (output - expected).abs() < 1e-4,
                "silu({input}) = {output}, expected {expected}"
            );
        }
    }

    #[test]
    fn activations_and_argmax() {
        let mut x = vec![-1.0, 0.0, 1.0];
        silu_in_place(&mut x);
        assert!(x[0] < 0.0 && x[1] == 0.0 && x[2] > 0.7);
        let mut g = vec![0.0];
        gelu_in_place(&mut g);
        assert_eq!(g[0], 0.0);
        assert_eq!(argmax(&[0.1, 0.9, 0.2]), Some(1));
        assert_eq!(argmax(&[]), None);
    }
}
