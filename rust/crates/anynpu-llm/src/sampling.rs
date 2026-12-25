//! Token sampling for autoregressive decoding.

use anynpu_core::{Error, Result};
use anynpu_tensor::argmax;

#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// 0 or negative means greedy decoding.
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub seed: u64,
    /// Multiplicative penalty applied to tokens already generated in the
    /// current sequence (1.0 disables it).
    pub repeat_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: 0,
            repeat_penalty: 1.0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn sampled(temperature: f32, top_k: Option<usize>, top_p: Option<f32>, seed: u64) -> Result<Self> {
        let params = Self {
            temperature,
            top_k,
            top_p,
            seed,
            repeat_penalty: 1.0,
        };
        params.validate()?;
        Ok(params)
    }

    pub fn with_repeat_penalty(mut self, penalty: f32) -> Result<Self> {
        self.repeat_penalty = penalty;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() {
            return Err(Error::InvalidArgument(
                "temperature must be finite".into(),
            ));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return Err(Error::InvalidArgument(
                "repeat_penalty must be a positive finite number".into(),
            ));
        }
        if let Some(k) = self.top_k {
            if k == 0 {
                return Err(Error::InvalidArgument("top_k must be >= 1".into()));
            }
        }
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(Error::InvalidArgument("top_p must be in (0, 1]".into()));
            }
        }
        Ok(())
    }
}

/// Apply a llama.cpp-style repetition penalty to the last 64 unique tokens of
/// the current sequence in place.
pub fn apply_repeat_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if !(penalty > 1.0001) || history.is_empty() || logits.is_empty() {
        return;
    }
    let window = history.len().saturating_sub(64);
    let mut seen: Vec<u32> = Vec::with_capacity(64);
    for &token in history[window..].iter().rev() {
        if seen.contains(&token) {
            continue;
        }
        seen.push(token);
        let index = token as usize;
        if index < logits.len() {
            if logits[index] > 0.0 {
                logits[index] /= penalty;
            } else {
                logits[index] *= penalty;
            }
        }
    }
}

pub fn sample_token(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut XorShift64,
) -> Result<u32> {
    params.validate()?;
    if logits.is_empty() {
        return Err(Error::InvalidArgument("logits must not be empty".into()));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "logits contain non-finite values".into(),
        ));
    }
    if params.temperature <= 1e-6 {
        return argmax(logits)
            .map(|index| index as u32)
            .ok_or_else(|| Error::Execution("argmax failed".into()));
    }
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_by(|a, b| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    if let Some(k) = params.top_k {
        if k < indices.len() {
            indices.truncate(k);
        }
    }
    let max_logit = indices
        .iter()
        .map(|i| logits[*i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f64> = indices
        .iter()
        .map(|i| {
            (((logits[*i] - max_logit) / params.temperature) as f64).exp()
        })
        .collect();
    let mut total: f64 = weights.iter().sum();
    if !(total > 0.0) {
        return Ok(indices[0] as u32);
    }
    if let Some(top_p) = params.top_p {
        let mut cumulative = 0.0f64;
        let mut keep = 0usize;
        for weight in weights.iter() {
            cumulative += weight / total;
            keep += 1;
            if cumulative >= top_p as f64 {
                break;
            }
        }
        weights.truncate(keep.max(1));
        indices.truncate(keep.max(1));
        total = weights.iter().sum();
    }
    let mut draw = rng.next_f64() * total;
    for (weight, index) in weights.iter().zip(indices.iter()) {
        if draw < *weight {
            return Ok(*index as u32);
        }
        draw -= *weight;
    }
    Ok(*indices.last().unwrap() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_deterministic_argmax() {
        let params = SamplingParams::greedy();
        let mut rng = XorShift64::new(1);
        assert_eq!(sample_token(&[0.1, 2.0, 0.5], &params, &mut rng).unwrap(), 1);
        assert_eq!(sample_token(&[3.0, 2.0, 0.5], &params, &mut rng).unwrap(), 0);
    }

    #[test]
    fn repeat_penalty_changes_repeated_token_choice() {
        let mut logits = [2.0f32, 1.8, 0.1];
        apply_repeat_penalty(&mut logits, &[0], 2.0);
        assert!(logits[0] < logits[1]);
        let mut greedy_logits = [2.0f32, 1.8, 0.1];
        apply_repeat_penalty(&mut greedy_logits, &[0], 1.0);
        assert_eq!(greedy_logits, [2.0f32, 1.8, 0.1]);
    }

    #[test]
    fn top_k_and_top_p_restrict_support() {
        let logits = [5.0, 4.0, 3.0, -10.0];
        let params = SamplingParams::sampled(1.0, Some(1), None, 7).unwrap();
        let mut rng = XorShift64::new(7);
        assert_eq!(sample_token(&logits, &params, &mut rng).unwrap(), 0);

        let params = SamplingParams::sampled(1.0, None, Some(0.5), 7).unwrap();
        let mut rng = XorShift64::new(7);
        for _ in 0..20 {
            let token = sample_token(&logits, &params, &mut rng).unwrap();
            assert!(token < 3);
        }
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let logits = [0.5, 0.4, 0.3, 0.2];
        let params = SamplingParams::sampled(1.0, None, None, 42).unwrap();
        let mut rng_a = XorShift64::new(42);
        let mut rng_b = XorShift64::new(42);
        let a: Vec<u32> = (0..8)
            .map(|_| sample_token(&logits, &params, &mut rng_a).unwrap())
            .collect();
        let b: Vec<u32> = (0..8)
            .map(|_| sample_token(&logits, &params, &mut rng_b).unwrap())
            .collect();
        assert_eq!(a, b);
    }

    #[test]
    fn invalid_params_and_logits_error() {
        assert!(SamplingParams::sampled(f32::NAN, None, None, 0).is_err());
        assert!(SamplingParams::sampled(1.0, Some(0), None, 0).is_err());
        assert!(SamplingParams::sampled(1.0, None, Some(0.0), 0).is_err());
        let mut rng = XorShift64::new(1);
        assert!(sample_token(&[], &SamplingParams::default(), &mut rng).is_err());
        assert!(sample_token(&[f32::NAN], &SamplingParams::default(), &mut rng).is_err());
    }
}
