//! Dependency-free quantization kernels: symmetric Q8 block matrices, Q4
//! block matrices and per-channel Q8. Quantization stores one f32 scale per
//! fixed-size block and integer weights; matvec operates directly on the
//! quantized values without materializing a dense f32 matrix.

use anynpu_core::{Error, Result};

/// Q8 block size 64 divides the hidden dimensions of common small LLMs
/// (576/192/1536/49152 for SmolLM-135M) without padding and halves scale
/// overhead compared with block size 32.
pub const Q8_BLOCK_SIZE: usize = 64;
/// Q4 block size 64 divides the hidden dimensions of common small LLMs
/// (576/192/1536/49152 for SmolLM-135M) without padding while halving the
/// number of block scales relative to block size 32.
pub const Q4_BLOCK_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    /// One f32 scale per weight block.
    pub scales: Vec<f32>,
    /// Signed int8 weights padded to whole blocks, row-major.
    pub data: Vec<i8>,
}

impl Q8Matrix {
    pub fn byte_len(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    /// One f32 scale per 64-weight block, stored separately so packed weights
    /// stay contiguous and aligned in memory.
    pub scales: Vec<f32>,
    /// Packed 4-bit weights: 32 bytes per 64-weight block. In each byte, the
    /// low nibble is weight `i` (0..31) and the high nibble is weight `i + 32`
    /// (32..63), offset by +8.
    pub packed: Vec<u8>,
}

impl Q4Matrix {
    pub fn byte_len(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone)]
pub struct PerChannelQ8 {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantError {
    pub max_abs: f32,
    pub rmse: f32,
    pub snr_db: f32,
}

fn quantize_block_q8(values: &[f32], out: &mut [i8; Q8_BLOCK_SIZE]) -> f32 {
    let max_abs = values.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv_scale = 1.0 / scale;
    for i in 0..Q8_BLOCK_SIZE {
        let value = values.get(i).copied().unwrap_or(0.0);
        out[i] = (value * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

pub fn quantize_q8(matrix: &[f32], rows: usize, cols: usize) -> Result<Q8Matrix> {
    if matrix.len() != rows * cols || rows == 0 || cols == 0 {
        return Err(Error::InvalidArgument(format!(
            "Q8 quantization expects {rows}x{cols} values, got {}",
            matrix.len()
        )));
    }
    let blocks_per_row = cols.div_ceil(Q8_BLOCK_SIZE);
    let mut scales = Vec::with_capacity(rows * blocks_per_row);
    let mut data = vec![0i8; rows * cols];
    for row in 0..rows {
        for block_index in 0..blocks_per_row {
            let base = block_index * Q8_BLOCK_SIZE;
            let end = (base + Q8_BLOCK_SIZE).min(cols);
            let slice = &matrix[row * cols + base..row * cols + end];
            let mut values = [0i8; Q8_BLOCK_SIZE];
            let scale = quantize_block_q8(slice, &mut values);            scales.push(scale);
            let dest = row * cols + base;
            data[dest..dest + (end - base)].copy_from_slice(&values[..end - base]);
        }
    }
    Ok(Q8Matrix {
        rows,
        cols,
        blocks_per_row,
        scales,
        data,
    })
}

pub fn dequantize_q8(matrix: &Q8Matrix) -> Vec<f32> {
    let mut out = vec![0.0f32; matrix.rows * matrix.cols];
    for row in 0..matrix.rows {
        for col in 0..matrix.cols {
            let block = row * matrix.blocks_per_row + col / Q8_BLOCK_SIZE;
            out[row * matrix.cols + col] =
                matrix.data[row * matrix.cols + col] as f32 * matrix.scales[block];
        }
    }
    out
}

/// Matrix-vector products for `seq` input rows: `x [seq, cols] -> out [seq, rows]`.
pub fn matmul_q8(matrix: &Q8Matrix, x: &[f32], seq: usize) -> Result<Vec<f32>> {
    if x.len() != seq * matrix.cols {
        return Err(Error::InvalidArgument(format!(
            "Q8 matmul expects {seq}x{} inputs, got {}",
            matrix.cols,
            x.len()
        )));
    }
    let mut out = vec![0.0f32; seq * matrix.rows];
    for t in 0..seq {
        let x_row = &x[t * matrix.cols..(t + 1) * matrix.cols];
        for row in 0..matrix.rows {
            let mut sum = 0.0f32;
            for block_index in 0..matrix.blocks_per_row {
                let block = row * matrix.blocks_per_row + block_index;
                let scale = matrix.scales[block];
                let base = block_index * Q8_BLOCK_SIZE;
                let end = (base + Q8_BLOCK_SIZE).min(matrix.cols);
                let data_base = row * matrix.cols + base;
                for i in 0..(end - base) {
                    sum += x_row[base + i]
                        * (matrix.data[data_base + i] as f32 * scale);
                }
            }
            out[t * matrix.rows + row] = sum;
        }
    }
    Ok(out)
}

pub fn quantize_q4(matrix: &[f32], rows: usize, cols: usize) -> Result<Q4Matrix> {
    if matrix.len() != rows * cols || rows == 0 || cols == 0 {
        return Err(Error::InvalidArgument(format!(
            "Q4 quantization expects {rows}x{cols} values, got {}",
            matrix.len()
        )));
    }
    let blocks_per_row = cols.div_ceil(Q4_BLOCK_SIZE);
    let mut scales = Vec::with_capacity(rows * blocks_per_row);
    let mut packed = Vec::with_capacity(rows * blocks_per_row * (Q4_BLOCK_SIZE / 2));
    for row in 0..rows {
        for block_index in 0..blocks_per_row {
            let start = row * cols + block_index * Q4_BLOCK_SIZE;
            let end = (start + Q4_BLOCK_SIZE).min((row + 1) * cols);
            let slice = if start < (row + 1) * cols {
                &matrix[start..end]
            } else {
                &[]
            };
            let max_abs = slice.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            // Signed 4-bit range is -7..=7 so values never wrap.
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
            scales.push(scale);
            let inv_scale = 1.0 / scale;
            let mut quantized = [0i8; Q4_BLOCK_SIZE];
            for i in 0..Q4_BLOCK_SIZE {
                let value = slice.get(i).copied().unwrap_or(0.0);
                quantized[i] = (value * inv_scale).round().clamp(-7.0, 7.0) as i8;
            }
            for i in 0..(Q4_BLOCK_SIZE / 2) {
                let low = (quantized[i] + 8).clamp(0, 15) as u8;
                let high = (quantized[i + Q4_BLOCK_SIZE / 2] + 8).clamp(0, 15) as u8;
                packed.push(low | (high << 4));
            }
        }
    }
    Ok(Q4Matrix {
        rows,
        cols,
        blocks_per_row,
        scales,
        packed,
    })
}

pub fn dequantize_q4(matrix: &Q4Matrix) -> Vec<f32> {
    let half = Q4_BLOCK_SIZE / 2;
    let mut out = vec![0.0f32; matrix.rows * matrix.cols];
    for row in 0..matrix.rows {
        for block_index in 0..matrix.blocks_per_row {
            let block = row * matrix.blocks_per_row + block_index;
            let scale = matrix.scales[block];
            let packed_base = block * half;
            let base = row * matrix.cols + block_index * Q4_BLOCK_SIZE;
            for i in 0..Q4_BLOCK_SIZE {
                let index = base + i;
                if index >= (row + 1) * matrix.cols {
                    break;
                }
                let byte = matrix.packed[packed_base + (i % half)];
                let encoded = if i < half { byte & 0x0F } else { byte >> 4 };
                let q = encoded as i8 - 8;
                out[index] = q as f32 * scale;
            }
        }
    }
    out
}

pub fn matmul_q4(matrix: &Q4Matrix, x: &[f32], seq: usize) -> Result<Vec<f32>> {
    if x.len() != seq * matrix.cols {
        return Err(Error::InvalidArgument(format!(
            "Q4 matmul expects {seq}x{} inputs, got {}",
            matrix.cols,
            x.len()
        )));
    }
    let half = Q4_BLOCK_SIZE / 2;
    let mut out = vec![0.0f32; seq * matrix.rows];
    for t in 0..seq {
        let x_row = &x[t * matrix.cols..(t + 1) * matrix.cols];
        for row in 0..matrix.rows {
            let mut sum = 0.0f32;
            for block_index in 0..matrix.blocks_per_row {
                let block = row * matrix.blocks_per_row + block_index;
                let scale = matrix.scales[block];
                let packed_base = block * half;
                let base = block_index * Q4_BLOCK_SIZE;
                let end = (base + Q4_BLOCK_SIZE).min(matrix.cols);
                for i in 0..(end - base) {
                    let byte = matrix.packed[packed_base + (i % half)];
                    let encoded = if i < half { byte & 0x0F } else { byte >> 4 };
                    let q = encoded as i8 - 8;
                    sum += x_row[base + i] * (q as f32 * scale);
                }
            }
            out[t * matrix.rows + row] = sum;
        }
    }
    Ok(out)
}

/// Symmetric per-row (output-channel) int8 quantization.
pub fn quantize_per_channel_q8(matrix: &[f32], rows: usize, cols: usize) -> Result<PerChannelQ8> {
    if matrix.len() != rows * cols || rows == 0 || cols == 0 {
        return Err(Error::InvalidArgument(format!(
            "per-channel Q8 expects {rows}x{cols} values, got {}",
            matrix.len()
        )));
    }
    let mut scales = Vec::with_capacity(rows);
    let mut data = vec![0i8; rows * cols];
    for row in 0..rows {
        let slice = &matrix[row * cols..(row + 1) * cols];
        let max_abs = slice.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales.push(scale);
        for col in 0..cols {
            data[row * cols + col] =
                (slice[col] / scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok(PerChannelQ8 {
        rows,
        cols,
        scales,
        data,
    })
}

pub fn dequantize_per_channel_q8(matrix: &PerChannelQ8) -> Vec<f32> {
    let mut out = vec![0.0f32; matrix.rows * matrix.cols];
    for row in 0..matrix.rows {
        let scale = matrix.scales[row];
        for col in 0..matrix.cols {
            out[row * matrix.cols + col] = matrix.data[row * matrix.cols + col] as f32 * scale;
        }
    }
    out
}

pub fn matmul_per_channel_q8(matrix: &PerChannelQ8, x: &[f32], seq: usize) -> Result<Vec<f32>> {
    if x.len() != seq * matrix.cols {
        return Err(Error::InvalidArgument(format!(
            "per-channel Q8 matmul expects {seq}x{} inputs, got {}",
            matrix.cols,
            x.len()
        )));
    }
    let mut out = vec![0.0f32; seq * matrix.rows];
    for t in 0..seq {
        let x_row = &x[t * matrix.cols..(t + 1) * matrix.cols];
        for row in 0..matrix.rows {
            let mut sum = 0.0f32;
            let base = row * matrix.cols;
            for col in 0..matrix.cols {
                sum += x_row[col] * matrix.data[base + col] as f32;
            }
            out[t * matrix.rows + row] = sum * matrix.scales[row];
        }
    }
    Ok(out)
}

pub fn quantization_error(original: &[f32], reconstructed: &[f32]) -> Result<QuantError> {
    if original.len() != reconstructed.len() {
        return Err(Error::InvalidArgument(
            "quantization_error inputs must have equal length".into(),
        ));
    }
    if original.is_empty() {
        return Err(Error::InvalidArgument(
            "quantization_error requires at least one value".into(),
        ));
    }
    let mut max_abs = 0.0f32;
    let mut squared = 0.0f64;
    let mut signal = 0.0f64;
    for (a, b) in original.iter().zip(reconstructed.iter()) {
        let diff = (*a - *b).abs();
        max_abs = max_abs.max(diff);
        squared += (diff as f64) * (diff as f64);
        signal += (*a as f64) * (*a as f64);
    }
    let rmse = (squared / original.len() as f64).sqrt() as f32;
    let noise = squared / original.len() as f64;
    let snr_db = if noise > 0.0 {
        (10.0 * ((signal / original.len() as f64) / noise).log10()) as f32
    } else {
        f32::INFINITY
    };
    Ok(QuantError {
        max_abs,
        rmse,
        snr_db,
    })
}

// ---------------------------------------------------------------------------
// Fast CPU execution path (SIMD + persistent worker pool)
// ---------------------------------------------------------------------------

use anynpu_core::parallel::parallel_for_range;

struct QuantizedActivations {
    data: Vec<i8>,
    scales: Vec<f32>,
    /// Per block: `[8 * sum(qx), 0, 0, 0]` used to correct the +8 offset of
    /// packed Q4 weights without subtracting 8 from every nibble.
    corrections: Vec<i32>,
    blocks_per_row: usize,
}

/// Symmetric int8 activation quantization per block. Blocks are zero-padded to
/// a multiple of `block_size` so quantized weight and activation blocks line up
/// for SIMD dot products.
fn quantize_activations(
    x: &[f32],
    seq: usize,
    cols: usize,
    block_size: usize,
    compute_corrections: bool,
) -> Result<QuantizedActivations> {
    if x.len() != seq * cols {
        return Err(Error::InvalidArgument(format!(
            "activation tensor has {} values, expected {seq}x{cols}",
            x.len()
        )));
    }
    let blocks_per_row = cols.div_ceil(block_size);
    let padded = blocks_per_row * block_size;
    let mut data = vec![0i8; seq * padded];
    let mut scales = vec![1.0f32; seq * blocks_per_row];
    let mut corrections = if compute_corrections {
        vec![0i32; seq * blocks_per_row * 4]
    } else {
        Vec::new()
    };
    for t in 0..seq {
        let source = &x[t * cols..(t + 1) * cols];
        for block_index in 0..blocks_per_row {
            let base = block_index * block_size;
            let end = (base + block_size).min(cols);
            let slice = &source[base..end.max(base)];
            let dest = (t * blocks_per_row + block_index) * block_size;
            let correction_index = (t * blocks_per_row + block_index) * 4;
            #[cfg(target_arch = "aarch64")]
            if block_size == 64 && slice.len() == 64 {
                let (scale, sum) = unsafe {
                    if compute_corrections {
                        quantize_block64_neon::<true>(slice.as_ptr(), data.as_mut_ptr().add(dest))
                    } else {
                        quantize_block64_neon::<false>(slice.as_ptr(), data.as_mut_ptr().add(dest))
                    }
                };
                scales[t * blocks_per_row + block_index] = scale;
                if compute_corrections {
                    corrections[correction_index] = 8 * sum;
                }
                continue;
            }
            let max_abs = slice.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            scales[t * blocks_per_row + block_index] = scale;
            let inv_scale = 1.0 / scale;
            let mut sum = 0i32;
            for (offset, value) in slice.iter().enumerate() {
                let quantized = (value * inv_scale).round().clamp(-127.0, 127.0) as i8;
                data[dest + offset] = quantized;
                if compute_corrections {
                    sum += quantized as i32;
                }
            }
            if compute_corrections {
                corrections[correction_index] = 8 * sum;
            }
        }
    }
    Ok(QuantizedActivations {
        data,
        scales,
        corrections,
        blocks_per_row,
    })
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn quantize_block64_neon<const SUMS: bool>(src: *const f32, dst: *mut i8) -> (f32, i32) {
    use std::arch::aarch64::*;
    let mut vmax = vdupq_n_f32(0.0);
    let mut index = 0usize;
    while index < 64 {
        let value = vld1q_f32(src.add(index));
        vmax = vmaxq_f32(vmax, vabsq_f32(value));
        index += 4;
    }
    let max_abs = vmaxvq_f32(vmax);
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 1.0 };
    let v_inv = vdupq_n_f32(inv);
    let v_max_i = vdupq_n_s32(127);
    let v_min_i = vdupq_n_s32(-127);
    let mut sum_vec = vdupq_n_s32(0);
    let mut offset = 0usize;
    while offset < 64 {
        let x0 = vld1q_f32(src.add(offset));
        let x1 = vld1q_f32(src.add(offset + 4));
        let q0 = vmaxq_s32(
            vminq_s32(vcvtnq_s32_f32(vmulq_f32(x0, v_inv)), v_max_i),
            v_min_i,
        );
        let q1 = vmaxq_s32(
            vminq_s32(vcvtnq_s32_f32(vmulq_f32(x1, v_inv)), v_max_i),
            v_min_i,
        );
        let low = vqmovn_s32(q0);
        let high = vqmovn_s32(q1);
        let combined = vcombine_s16(low, high);
        let bytes = vqmovn_s16(combined);
        vst1_s8(dst.add(offset), bytes);
        if SUMS {
            let widened = vmovl_s8(bytes);
            let lo32 = vmovl_s16(vget_low_s16(widened));
            let hi32 = vmovl_s16(vget_high_s16(widened));
            sum_vec = vaddq_s32(sum_vec, vaddq_s32(lo32, hi32));
        }
        offset += 8;
    }
    let sum = if SUMS { vaddvq_s32(sum_vec) } else { 0 };
    (scale, sum)
}

#[inline]
fn validate_fast_q8(matrix: &Q8Matrix, x: &[f32], seq: usize) -> Result<()> {
    if x.len() != seq * matrix.cols {
        return Err(Error::InvalidArgument(format!(
            "Q8 matmul expects {seq}x{} inputs, got {}",
            matrix.cols,
            x.len()
        )));
    }
    if matrix.rows == 0
        || matrix.cols == 0
        || matrix.scales.len() != matrix.rows * matrix.blocks_per_row
        || matrix.data.len() != matrix.rows * matrix.cols
    {
        return Err(Error::InvalidArgument(
            "Q8 matrix metadata is inconsistent".into(),
        ));
    }
    Ok(())
}

#[inline]
fn validate_fast_q4(matrix: &Q4Matrix, x: &[f32], seq: usize) -> Result<()> {
    if x.len() != seq * matrix.cols {
        return Err(Error::InvalidArgument(format!(
            "Q4 matmul expects {seq}x{} inputs, got {}",
            matrix.cols,
            x.len()
        )));
    }
    if matrix.rows == 0
        || matrix.cols == 0
        || matrix.scales.len() != matrix.rows * matrix.blocks_per_row
        || matrix.packed.len()
            != matrix.rows * matrix.blocks_per_row * (Q4_BLOCK_SIZE / 2)
    {
        return Err(Error::InvalidArgument(
            "Q4 matrix metadata is inconsistent".into(),
        ));
    }
    Ok(())
}

unsafe fn q8_range_scalar(
    matrix_ptr: usize,
    act_ptr: usize,
    out_ptr: usize,
    seq: usize,
    start: usize,
    end: usize,
) {
    let matrix = &*(matrix_ptr as *const Q8Matrix);
    let act = &*(act_ptr as *const QuantizedActivations);
    let rows = matrix.rows;
    let blocks = matrix.blocks_per_row;
    let out = out_ptr as *mut f32;
    for index in start..end {
        let (t, row) = if seq == 1 {
            (0, index)
        } else {
            let t = index / rows;
            (t, index - t * rows)
        };
        let weight_base = row * blocks;
        let scale_base = t * act.blocks_per_row;
        let x_base = t * act.blocks_per_row * Q8_BLOCK_SIZE;
        let mut total = 0.0f32;
        for b in 0..blocks {
            let block_index = weight_base + b;
            let scale = *matrix.scales.get_unchecked(block_index);
            let weights = matrix.data.as_ptr().add(block_index * Q8_BLOCK_SIZE);
            let xq = act.data.as_ptr().add(x_base + b * Q8_BLOCK_SIZE);
            let mut dot = 0i32;
            for i in 0..Q8_BLOCK_SIZE {
                dot += (*xq.add(i) as i32) * (*weights.add(i) as i32);
            }
            total += dot as f32 * scale * act.scales.get_unchecked(scale_base + b);
        }
        *out.add(index) = total;
    }
}

unsafe fn q4_range_scalar(
    matrix_ptr: usize,
    act_ptr: usize,
    out_ptr: usize,
    seq: usize,
    start: usize,
    end: usize,
) {
    let matrix = &*(matrix_ptr as *const Q4Matrix);
    let act = &*(act_ptr as *const QuantizedActivations);
    let rows = matrix.rows;
    let blocks = matrix.blocks_per_row;
    let half = Q4_BLOCK_SIZE / 2;
    let out = out_ptr as *mut f32;
    for index in start..end {
        let (t, row) = if seq == 1 {
            (0, index)
        } else {
            let t = index / rows;
            (t, index - t * rows)
        };
        let weight_base = row * blocks;
        let scale_base = t * act.blocks_per_row;
        let x_base = t * act.blocks_per_row * Q4_BLOCK_SIZE;
        let mut total = 0.0f32;
        for b in 0..blocks {
            let block_index = weight_base + b;
            let scale = *matrix.scales.get_unchecked(block_index);
            let packed = matrix.packed.as_ptr().add(block_index * half);
            let xq = act.data.as_ptr().add(x_base + b * Q4_BLOCK_SIZE);
            let mut dot = 0i32;
            for i in 0..Q4_BLOCK_SIZE {
                let byte = *packed.add(i % half);
                let nibble = if i < half { byte & 0x0F } else { byte >> 4 };
                let weight = nibble as i32 - 8;
                dot += weight * (*xq.add(i) as i32);
            }
            total += dot as f32 * scale * act.scales.get_unchecked(scale_base + b);
        }
        *out.add(index) = total;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_range_dotprod(
    matrix_ptr: usize,
    act_ptr: usize,
    out_ptr: usize,
    seq: usize,
    start: usize,
    end: usize,
) {
    use std::arch::aarch64::*;
    let matrix = &*(matrix_ptr as *const Q8Matrix);
    let act = &*(act_ptr as *const QuantizedActivations);
    let rows = matrix.rows;
    let blocks = matrix.blocks_per_row;
    let out = out_ptr as *mut f32;
    let zero = vdupq_n_s32(0);
    for index in start..end {
        let (t, row) = if seq == 1 {
            (0, index)
        } else {
            let t = index / rows;
            (t, index - t * rows)
        };
        let weight_base = row * blocks;
        let weight_data = matrix.data.as_ptr().add(weight_base * Q8_BLOCK_SIZE);
        let weight_scales = matrix.scales.as_ptr().add(weight_base);
        let scales = act.scales.as_ptr().add(t * act.blocks_per_row);
        let activations = act.data.as_ptr().add(t * act.blocks_per_row * Q8_BLOCK_SIZE);
        let mut total0 = vdupq_n_f32(0.0);
        let mut total1 = vdupq_n_f32(0.0);
        let mut b = 0usize;
        while b + 1 < blocks {
            let p0 = weight_data.add(b * Q8_BLOCK_SIZE);
            let xq0 = activations.add(b * Q8_BLOCK_SIZE);
            let mut acc0 = vdotq_s32(zero, vld1q_s8(p0), vld1q_s8(xq0));
            acc0 = vdotq_s32(acc0, vld1q_s8(p0.add(16)), vld1q_s8(xq0.add(16)));
            acc0 = vdotq_s32(acc0, vld1q_s8(p0.add(32)), vld1q_s8(xq0.add(32)));
            acc0 = vdotq_s32(acc0, vld1q_s8(p0.add(48)), vld1q_s8(xq0.add(48)));
            let scale0 = *weight_scales.add(b) * *scales.add(b);
            total0 = vfmaq_n_f32(total0, vcvtq_f32_s32(acc0), scale0);

            let p1 = weight_data.add((b + 1) * Q8_BLOCK_SIZE);
            let xq1 = activations.add((b + 1) * Q8_BLOCK_SIZE);
            let mut acc1 = vdotq_s32(zero, vld1q_s8(p1), vld1q_s8(xq1));
            acc1 = vdotq_s32(acc1, vld1q_s8(p1.add(16)), vld1q_s8(xq1.add(16)));
            acc1 = vdotq_s32(acc1, vld1q_s8(p1.add(32)), vld1q_s8(xq1.add(32)));
            acc1 = vdotq_s32(acc1, vld1q_s8(p1.add(48)), vld1q_s8(xq1.add(48)));
            let scale1 = *weight_scales.add(b + 1) * *scales.add(b + 1);
            total1 = vfmaq_n_f32(total1, vcvtq_f32_s32(acc1), scale1);
            b += 2;
        }
        if b < blocks {
            let p0 = weight_data.add(b * Q8_BLOCK_SIZE);
            let xq0 = activations.add(b * Q8_BLOCK_SIZE);
            let mut acc = vdotq_s32(zero, vld1q_s8(p0), vld1q_s8(xq0));
            acc = vdotq_s32(acc, vld1q_s8(p0.add(16)), vld1q_s8(xq0.add(16)));
            acc = vdotq_s32(acc, vld1q_s8(p0.add(32)), vld1q_s8(xq0.add(32)));
            acc = vdotq_s32(acc, vld1q_s8(p0.add(48)), vld1q_s8(xq0.add(48)));
            let scale = *weight_scales.add(b) * *scales.add(b);
            total0 = vfmaq_n_f32(total0, vcvtq_f32_s32(acc), scale);
        }
        *out.add(index) = vaddvq_f32(vaddq_f32(total0, total1));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q4_range_dotprod(
    matrix_ptr: usize,
    act_ptr: usize,
    out_ptr: usize,
    seq: usize,
    start: usize,
    end: usize,
) {
    use std::arch::aarch64::*;
    let matrix = &*(matrix_ptr as *const Q4Matrix);
    let act = &*(act_ptr as *const QuantizedActivations);
    let rows = matrix.rows;
    let blocks = matrix.blocks_per_row;
    let half = Q4_BLOCK_SIZE / 2;
    let out = out_ptr as *mut f32;
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);

    if seq == 1 {
        // Fast decode path: process up to four output rows per pass so the
        // activation vectors, per-block offset corrections and activation
        // scales are loaded once for the whole row group. Packed Q4 bytes are
        // positive i8 values 0..=15 consumed directly by SDOT; the +8 bias is
        // removed by subtracting 8 * sum(qx) from the integer accumulator.
        macro_rules! row_block {
            ($packed:expr, $scales:expr, $b:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr, $corr:expr, $act_scale:expr, $total:expr) => {{
                let bytes0 = vld1q_u8($packed.add($b * half));
                let w00 = vreinterpretq_s8_u8(vandq_u8(bytes0, mask));
                let w01 = vreinterpretq_s8_u8(vshrq_n_u8(bytes0, 4));
                let bytes1 = vld1q_u8($packed.add($b * half + 16));
                let w02 = vreinterpretq_s8_u8(vandq_u8(bytes1, mask));
                let w03 = vreinterpretq_s8_u8(vshrq_n_u8(bytes1, 4));
                let mut acc = vdotq_s32(zero, w00, $x0);
                acc = vdotq_s32(acc, w01, $x2);
                acc = vdotq_s32(acc, w02, $x1);
                acc = vdotq_s32(acc, w03, $x3);
                acc = vsubq_s32(acc, $corr);
                let scale = *$scales.add($b) * $act_scale;
                $total = vfmaq_n_f32($total, vcvtq_f32_s32(acc), scale);
            }};
        }
        let packed_all = matrix.packed.as_ptr();
        let scales_all = matrix.scales.as_ptr();
        let act_data = act.data.as_ptr();
        let act_scales = act.scales.as_ptr();
        let corrections = act.corrections.as_ptr();
        let mut row = start;
        while row + 3 < end {
            let p0 = packed_all.add(row * blocks * half);
            let p1 = packed_all.add((row + 1) * blocks * half);
            let p2 = packed_all.add((row + 2) * blocks * half);
            let p3 = packed_all.add((row + 3) * blocks * half);
            let s0 = scales_all.add(row * blocks);
            let s1 = scales_all.add((row + 1) * blocks);
            let s2 = scales_all.add((row + 2) * blocks);
            let s3 = scales_all.add((row + 3) * blocks);
            let mut total0 = vdupq_n_f32(0.0);
            let mut total1 = vdupq_n_f32(0.0);
            let mut total2 = vdupq_n_f32(0.0);
            let mut total3 = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let xq = act_data.add(b * Q4_BLOCK_SIZE);
                let x0 = vld1q_s8(xq);
                let x1 = vld1q_s8(xq.add(16));
                let x2 = vld1q_s8(xq.add(32));
                let x3 = vld1q_s8(xq.add(48));
                let corr = vld1q_s32(corrections.add(b * 4));
                let act_scale = *act_scales.add(b);
                row_block!(p0, s0, b, x0, x1, x2, x3, corr, act_scale, total0);
                row_block!(p1, s1, b, x0, x1, x2, x3, corr, act_scale, total1);
                row_block!(p2, s2, b, x0, x1, x2, x3, corr, act_scale, total2);
                row_block!(p3, s3, b, x0, x1, x2, x3, corr, act_scale, total3);
            }
            *out.add(row) = vaddvq_f32(total0);
            *out.add(row + 1) = vaddvq_f32(total1);
            *out.add(row + 2) = vaddvq_f32(total2);
            *out.add(row + 3) = vaddvq_f32(total3);
            row += 4;
        }
        while row + 1 < end {
            let p0 = packed_all.add(row * blocks * half);
            let p1 = packed_all.add((row + 1) * blocks * half);
            let s0 = scales_all.add(row * blocks);
            let s1 = scales_all.add((row + 1) * blocks);
            let mut total0 = vdupq_n_f32(0.0);
            let mut total1 = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let xq = act_data.add(b * Q4_BLOCK_SIZE);
                let x0 = vld1q_s8(xq);
                let x1 = vld1q_s8(xq.add(16));
                let x2 = vld1q_s8(xq.add(32));
                let x3 = vld1q_s8(xq.add(48));
                let corr = vld1q_s32(corrections.add(b * 4));
                let act_scale = *act_scales.add(b);
                row_block!(p0, s0, b, x0, x1, x2, x3, corr, act_scale, total0);
                row_block!(p1, s1, b, x0, x1, x2, x3, corr, act_scale, total1);
            }
            *out.add(row) = vaddvq_f32(total0);
            *out.add(row + 1) = vaddvq_f32(total1);
            row += 2;
        }
        if row < end {
            let p0 = packed_all.add(row * blocks * half);
            let s0 = scales_all.add(row * blocks);
            let mut total = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let xq = act_data.add(b * Q4_BLOCK_SIZE);
                let x0 = vld1q_s8(xq);
                let x1 = vld1q_s8(xq.add(16));
                let x2 = vld1q_s8(xq.add(32));
                let x3 = vld1q_s8(xq.add(48));
                let corr = vld1q_s32(corrections.add(b * 4));
                let act_scale = *act_scales.add(b);
                row_block!(p0, s0, b, x0, x1, x2, x3, corr, act_scale, total);
            }
            *out.add(row) = vaddvq_f32(total);
        }
        return;
    }

    let eight = vdupq_n_s8(8);
    for index in start..end {
        let t = index / rows;
        let row = index - t * rows;
        let packed_base = matrix.packed.as_ptr().add(row * blocks * half);
        let weight_scales = matrix.scales.as_ptr().add(row * blocks);
        let scales = act.scales.as_ptr().add(t * act.blocks_per_row);
        let activations = act.data.as_ptr().add(t * act.blocks_per_row * Q4_BLOCK_SIZE);
        let mut total0 = vdupq_n_f32(0.0);
        let mut total1 = vdupq_n_f32(0.0);
        let mut b = 0usize;
        while b + 1 < blocks {
            let p0 = packed_base.add(b * half);
            let xq0 = activations.add(b * Q4_BLOCK_SIZE);
            let bytes0 = vld1q_u8(p0);
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes0, mask)), eight);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes0, 4)), eight);
            let mut acc0 = vdotq_s32(zero, w0, vld1q_s8(xq0));
            acc0 = vdotq_s32(acc0, w1, vld1q_s8(xq0.add(32)));
            let bytes1 = vld1q_u8(p0.add(16));
            let w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes1, mask)), eight);
            let w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes1, 4)), eight);
            acc0 = vdotq_s32(acc0, w2, vld1q_s8(xq0.add(16)));
            acc0 = vdotq_s32(acc0, w3, vld1q_s8(xq0.add(48)));
            let scale0 = *weight_scales.add(b) * *scales.add(b);
            total0 = vfmaq_n_f32(total0, vcvtq_f32_s32(acc0), scale0);

            let p1 = packed_base.add((b + 1) * half);
            let xq1 = activations.add((b + 1) * Q4_BLOCK_SIZE);
            let bytes2 = vld1q_u8(p1);
            let w4 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes2, mask)), eight);
            let w5 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes2, 4)), eight);
            let mut acc1 = vdotq_s32(zero, w4, vld1q_s8(xq1));
            acc1 = vdotq_s32(acc1, w5, vld1q_s8(xq1.add(32)));
            let bytes3 = vld1q_u8(p1.add(16));
            let w6 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes3, mask)), eight);
            let w7 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes3, 4)), eight);
            acc1 = vdotq_s32(acc1, w6, vld1q_s8(xq1.add(16)));
            acc1 = vdotq_s32(acc1, w7, vld1q_s8(xq1.add(48)));
            let scale1 = *weight_scales.add(b + 1) * *scales.add(b + 1);
            total1 = vfmaq_n_f32(total1, vcvtq_f32_s32(acc1), scale1);
            b += 2;
        }
        if b < blocks {
            let p0 = packed_base.add(b * half);
            let xq0 = activations.add(b * Q4_BLOCK_SIZE);
            let bytes0 = vld1q_u8(p0);
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes0, mask)), eight);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes0, 4)), eight);
            let mut acc = vdotq_s32(zero, w0, vld1q_s8(xq0));
            acc = vdotq_s32(acc, w1, vld1q_s8(xq0.add(32)));
            let bytes1 = vld1q_u8(p0.add(16));
            let w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes1, mask)), eight);
            let w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes1, 4)), eight);
            acc = vdotq_s32(acc, w2, vld1q_s8(xq0.add(16)));
            acc = vdotq_s32(acc, w3, vld1q_s8(xq0.add(48)));
            let scale = *weight_scales.add(b) * *scales.add(b);
            total0 = vfmaq_n_f32(total0, vcvtq_f32_s32(acc), scale);
        }
        *out.add(index) = vaddvq_f32(vaddq_f32(total0, total1));
    }
}

/// Optimized Q8 matrix multiplication: quantizes activations per block, uses
/// ARMv8.2 dot-product instructions on supporting aarch64 CPUs and splits rows
/// across the persistent worker pool. Results match the reference path up to
/// activation quantization error.
pub fn matmul_q8_fast(
    matrix: &Q8Matrix,
    x: &[f32],
    seq: usize,
    threads: usize,
) -> Result<Vec<f32>> {
    validate_fast_q8(matrix, x, seq)?;
    if matrix.cols % Q8_BLOCK_SIZE != 0 {
        return matmul_q8(matrix, x, seq);
    }
    let mut out = vec![0.0f32; seq * matrix.rows];
    if seq == 0 {
        return Ok(out);
    }
    let act = quantize_activations(x, seq, matrix.cols, Q8_BLOCK_SIZE, false)?;
    let matrix_ptr = matrix as *const Q8Matrix as usize;
    let act_ptr = &act as *const QuantizedActivations as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        parallel_for_range(threads, seq * matrix.rows, |start, end| unsafe {
            q8_range_dotprod(matrix_ptr, act_ptr, out_ptr, seq, start, end);
        });
        return Ok(out);
    }
    parallel_for_range(threads, seq * matrix.rows, |start, end| unsafe {
        q8_range_scalar(matrix_ptr, act_ptr, out_ptr, seq, start, end);
    });
    Ok(out)
}

/// Optimized Q4 block-64 matrix multiplication (weights unpacked on the fly,
/// Q8 activations, ARMv8.2 dot-product kernels when available).
pub fn matmul_q4_fast(
    matrix: &Q4Matrix,
    x: &[f32],
    seq: usize,
    threads: usize,
) -> Result<Vec<f32>> {
    validate_fast_q4(matrix, x, seq)?;
    let mut out = vec![0.0f32; seq * matrix.rows];
    if seq == 0 {
        return Ok(out);
    }
    let act = quantize_activations(x, seq, matrix.cols, Q4_BLOCK_SIZE, true)?;
    let matrix_ptr = matrix as *const Q4Matrix as usize;
    let act_ptr = &act as *const QuantizedActivations as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        parallel_for_range(threads, seq * matrix.rows, |start, end| unsafe {
            q4_range_dotprod(matrix_ptr, act_ptr, out_ptr, seq, start, end);
        });
        return Ok(out);
    }
    parallel_for_range(threads, seq * matrix.rows, |start, end| unsafe {
        q4_range_scalar(matrix_ptr, act_ptr, out_ptr, seq, start, end);
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_matrix(rows: usize, cols: usize) -> Vec<f32> {
        let mut values = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            let x = (i as f32) * 0.37;
            values.push((x.sin() * 1.7) + ((i % 11) as f32 - 5.0) * 0.05);
        }
        values
    }

    #[test]
    fn q8_roundtrip_and_matvec_match_dequantized_reference() {
        let rows = 5;
        let cols = 48; // non-multiple of 32 exercises padding
        let matrix = deterministic_matrix(rows, cols);
        let q = quantize_q8(&matrix, rows, cols).unwrap();
        let deq = dequantize_q8(&q);
        let error = quantization_error(&matrix, &deq).unwrap();
        assert!(error.rmse < 0.02, "rmse {}", error.rmse);
        assert!(error.snr_db > 25.0, "snr {}", error.snr_db);

        let x = vec![0.25f32, -0.5, 0.75, 0.1, -0.3, 0.6, 0.2, -0.4];
        let x_row: Vec<f32> = (0..cols).map(|i| x[i % x.len()]).collect();
        let direct = matmul_q8(&q, &x_row, 1).unwrap();
        let reference: Vec<f32> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| deq[r * cols + c] * x_row[c])
                    .sum()
            })
            .collect();
        for (a, b) in direct.iter().zip(reference.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn q4_roundtrip_has_bounded_error() {
        let rows = 4;
        let cols = 40;
        let matrix = deterministic_matrix(rows, cols);
        let q = quantize_q4(&matrix, rows, cols).unwrap();
        let deq = dequantize_q4(&q);
        let error = quantization_error(&matrix, &deq).unwrap();
        assert!(error.rmse < 0.25, "rmse {}", error.rmse);
        assert!(error.snr_db > 10.0, "snr {}", error.snr_db);
        let x = vec![0.5f32; cols];
        let direct = matmul_q4(&q, &x, 1).unwrap();
        assert_eq!(direct.len(), rows);
        assert!(direct.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn per_channel_q8_scales_per_row() {
        let matrix = vec![1.0f32, -1.0, 0.5, 100.0, -50.0, 25.0];
        let q = quantize_per_channel_q8(&matrix, 2, 3).unwrap();
        assert!(q.scales[0] < q.scales[1]);
        let deq = dequantize_per_channel_q8(&q);
        let error = quantization_error(&matrix, &deq).unwrap();
        assert!(error.rmse < 0.5);
        let out = matmul_per_channel_q8(&q, &[1.0, 1.0, 1.0], 1).unwrap();
        assert!((out[0] - 0.5).abs() < 0.1);
        assert!((out[1] - 75.0).abs() < 1.0);
    }

    #[test]
    fn invalid_shapes_and_empty_inputs_error() {
        assert!(quantize_q8(&[1.0, 2.0], 2, 2).is_err());
        assert!(matmul_q8(&quantize_q8(&[1.0], 1, 1).unwrap(), &[1.0, 2.0], 1).is_err());
        assert!(quantization_error(&[], &[]).is_err());
        let q = quantize_q8(&[1.0; 64], 1, 64).unwrap();
        assert!(matmul_q8_fast(&q, &[1.0], 1, 2).is_err());
        let q4 = quantize_q4(&[1.0; 64], 1, 64).unwrap();
        assert!(matmul_q4_fast(&q4, &[1.0], 1, 2).is_err());
    }

    #[test]
    fn fast_q8_and_q4_paths_match_reference_and_thread_counts() {
        let rows = 65usize;
        let cols = 128usize;
        let matrix = deterministic_matrix(rows, cols);
        let x1: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.19).sin() * 0.8) + ((i % 7) as f32 - 3.0) * 0.06)
            .collect();
        let x2: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.31).cos() * 0.6) + ((i % 5) as f32 - 2.0) * 0.08)
            .collect();
        let x_seq = [x1.clone(), x2.clone()].concat();
        let q8 = quantize_q8(&matrix, rows, cols).unwrap();
        let q4 = quantize_q4(&matrix, rows, cols).unwrap();

        for (label, reference, fast_1, fast_4) in [
            (
                "q8-seq2",
                matmul_q8(&q8, &x_seq, 2).unwrap(),
                matmul_q8_fast(&q8, &x_seq, 2, 1).unwrap(),
                matmul_q8_fast(&q8, &x_seq, 2, 4).unwrap(),
            ),
            (
                "q4-seq2",
                matmul_q4(&q4, &x_seq, 2).unwrap(),
                matmul_q4_fast(&q4, &x_seq, 2, 1).unwrap(),
                matmul_q4_fast(&q4, &x_seq, 2, 4).unwrap(),
            ),
            (
                "q4-seq1-paired",
                matmul_q4(&q4, &x1, 1).unwrap(),
                matmul_q4_fast(&q4, &x1, 1, 1).unwrap(),
                matmul_q4_fast(&q4, &x1, 1, 4).unwrap(),
            ),
            (
                "q8-seq1",
                matmul_q8(&q8, &x1, 1).unwrap(),
                matmul_q8_fast(&q8, &x1, 1, 1).unwrap(),
                matmul_q8_fast(&q8, &x1, 1, 4).unwrap(),
            ),
        ] {
            assert_eq!(fast_1.len(), reference.len());
            assert_eq!(fast_1, fast_4, "{label}: thread count changed result");
            assert!(fast_4.iter().all(|v| v.is_finite()), "{label}: non-finite output");
            let mean_ref = reference.iter().map(|v| v.abs()).sum::<f32>() / reference.len() as f32;
            let mean_diff = reference
                .iter()
                .zip(fast_4.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / reference.len() as f32;
            assert!(
                mean_diff <= mean_ref * 0.03 + 1e-4,
                "{label}: activation quantization error too high: mean_ref={mean_ref} mean_diff={mean_diff}"
            );
        }
    }
}
