//! Workload-aware benchmarking, confidence-aware comparison and persistent
//! tuning profile keys.
//!
//! Selection never relies on availability or a single measurement: candidates
//! are compared using repeated samples, bootstrap confidence intervals and an
//! explicit minimum improvement margin. A single sample can be described but
//! is marked as not statistically significant.

use anynpu_core::{Error, Json, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub struct SampleStats {
    pub count: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub stddev: f64,
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let weight = position - lower as f64;
        sorted[lower] * (1.0 - weight) + sorted[upper] * weight
    }
}

pub fn summarize(samples: &[f64]) -> Result<SampleStats> {
    if samples.is_empty() {
        return Err(Error::InvalidArgument(
            "at least one sample is required".into(),
        ));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "samples must be finite".into(),
        ));
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let count = sorted.len();
    let mean = sorted.iter().sum::<f64>() / count as f64;
    let variance = if count > 1 {
        sorted
            .iter()
            .map(|v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (count - 1) as f64
    } else {
        0.0
    };
    Ok(SampleStats {
        count,
        min: sorted[0],
        max: sorted[count - 1],
        mean,
        median: percentile(&sorted, 0.5),
        p95: percentile(&sorted, 0.95),
        stddev: variance.sqrt(),
    })
}

impl SampleStats {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("count".into(), self.count.into());
        map.insert("min".into(), self.min.into());
        map.insert("max".into(), self.max.into());
        map.insert("mean".into(), self.mean.into());
        map.insert("median".into(), self.median.into());
        map.insert("p95".into(), self.p95.into());
        map.insert("stddev".into(), self.stddev.into());
        Json::Object(map)
    }
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_index(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

fn median_of_resample(samples: &[f64], rng: &mut XorShift64, buffer: &mut Vec<f64>) -> f64 {
    buffer.clear();
    for _ in 0..samples.len() {
        let index = rng.next_index(samples.len());
        buffer.push(samples[index]);
    }
    buffer.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile(buffer, 0.5)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub baseline: SampleStats,
    pub candidate: SampleStats,
    pub speedup: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub min_improvement: f64,
    pub significant: bool,
    /// True when the candidate is confidently faster by the margin, OR the
    /// caller explicitly prefers it as the only eligible provider.
    pub decision: bool,
    pub reason: String,
}

impl Comparison {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("baseline".into(), self.baseline.to_json());
        map.insert("candidate".into(), self.candidate.to_json());
        map.insert("speedup".into(), self.speedup.into());
        map.insert("ci_low".into(), self.ci_low.into());
        map.insert("ci_high".into(), self.ci_high.into());
        map.insert("min_improvement".into(), self.min_improvement.into());
        map.insert("significant".into(), self.significant.into());
        map.insert("decision".into(), self.decision.into());
        map.insert("reason".into(), self.reason.clone().into());
        Json::Object(map)
    }
}

/// Compare candidate latency samples against a baseline (lower is better).
///
/// `speedup = baseline_median / candidate_median`. A bootstrap over medians
/// produces a confidence interval for the ratio. The candidate is selected
/// only when the lower bound of the ratio exceeds `1 + min_improvement`
/// (and at least two samples exist). A single sample never yields a
/// statistically significant win.
pub fn compare_samples(
    baseline: &[f64],
    candidate: &[f64],
    min_improvement: f64,
    resamples: usize,
    seed: u64,
) -> Result<Comparison> {
    if !(0.0..1.0).contains(&min_improvement) {
        return Err(Error::InvalidArgument(
            "min_improvement must be in [0, 1)".into(),
        ));
    }
    let baseline_stats = summarize(baseline)?;
    let candidate_stats = summarize(candidate)?;
    if baseline_stats.median <= 0.0 || candidate_stats.median <= 0.0 {
        return Err(Error::InvalidArgument(
            "latencies must be positive".into(),
        ));
    }
    let speedup = baseline_stats.median / candidate_stats.median;
    if baseline.len() < 2 || candidate.len() < 2 {
        return Ok(Comparison {
            baseline: baseline_stats,
            candidate: candidate_stats,
            speedup,
            ci_low: speedup,
            ci_high: speedup,
            min_improvement,
            significant: false,
            decision: false,
            reason: "single sample per provider; repeat trials are required for a confidence decision"
                .into(),
        });
    }
    let iterations = resamples.max(200);
    let mut rng = XorShift64::new(seed);
    let mut ratios = Vec::with_capacity(iterations);
    let mut buffer = Vec::new();
    for _ in 0..iterations {
        let base_median = median_of_resample(baseline, &mut rng, &mut buffer);
        let cand_median = median_of_resample(candidate, &mut rng, &mut buffer);
        if base_median > 0.0 && cand_median > 0.0 {
            ratios.push(base_median / cand_median);
        }
    }
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ci_low = percentile(&ratios, 0.025);
    let ci_high = percentile(&ratios, 0.975);
    let threshold = 1.0 + min_improvement;
    let significant = ci_low > threshold;
    let decision = significant;
    let reason = if significant {
        format!(
            "candidate is faster with 95% CI [{:.3}, {:.3}] above threshold {:.3}",
            ci_low, ci_high, threshold
        )
    } else if speedup <= threshold {
        format!(
            "speedup {:.3} does not beat the {:.1}% improvement requirement",
            speedup,
            min_improvement * 100.0
        )
    } else {
        format!(
            "point estimate {:.3} beats the threshold but 95% CI [{:.3}, {:.3}] overlaps it",
            speedup, ci_low, ci_high
        )
    };
    Ok(Comparison {
        baseline: baseline_stats,
        candidate: candidate_stats,
        speedup,
        ci_low,
        ci_high,
        min_improvement,
        significant,
        decision,
        reason,
    })
}

/// Workload dimensions required for workload-aware tuning profiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadDimensions {
    pub model_hash: String,
    pub model_architecture: String,
    pub backend: String,
    pub hardware_model: String,
    pub driver_version: String,
    pub firmware_version: String,
    pub runtime_versions: String,
    pub batch_size: String,
    pub input_sequence_length: String,
    pub output_sequence_length: String,
    pub dtype: String,
    pub quantization: String,
    pub concurrency: u32,
    pub power_state: String,
}

impl WorkloadDimensions {
    /// Canonical durable key used for persistent tuning profiles. Any change to
    /// hardware model, driver/firmware, runtime versions or workload shape
    /// produces a different key; stale profiles cannot be reused silently.
    pub fn cache_key(&self, mode: &str) -> String {
        format!(
            "{}:arch={}:backend={}:hw={}:drv={}:fw={}:rt={}:mode={}:bs={}:in={}:out={}:dtype={}:quant={}:conc={}:power={}",
            self.model_hash,
            sanitize(&self.model_architecture),
            sanitize(&self.backend),
            sanitize(&self.hardware_model),
            sanitize(&self.driver_version),
            sanitize(&self.firmware_version),
            sanitize(&self.runtime_versions),
            sanitize(mode),
            sanitize(&self.batch_size),
            sanitize(&self.input_sequence_length),
            sanitize(&self.output_sequence_length),
            sanitize(&self.dtype),
            sanitize(&self.quantization),
            self.concurrency,
            sanitize(&self.power_state),
        )
    }

    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("model_hash".into(), self.model_hash.clone().into());
        map.insert(
            "model_architecture".into(),
            self.model_architecture.clone().into(),
        );
        map.insert("backend".into(), self.backend.clone().into());
        map.insert("hardware_model".into(), self.hardware_model.clone().into());
        map.insert("driver_version".into(), self.driver_version.clone().into());
        map.insert(
            "firmware_version".into(),
            self.firmware_version.clone().into(),
        );
        map.insert("runtime_versions".into(), self.runtime_versions.clone().into());
        map.insert("batch_size".into(), self.batch_size.clone().into());
        map.insert(
            "input_sequence_length".into(),
            self.input_sequence_length.clone().into(),
        );
        map.insert(
            "output_sequence_length".into(),
            self.output_sequence_length.clone().into(),
        );
        map.insert("dtype".into(), self.dtype.clone().into());
        map.insert("quantization".into(), self.quantization.clone().into());
        map.insert("concurrency".into(), self.concurrency.into());
        map.insert("power_state".into(), self.power_state.clone().into());
        Json::Object(map)
    }

    pub fn from_json(value: &Json) -> Result<Self> {
        let text = |key: &str| -> Result<String> {
            value
                .get(key)
                .and_then(Json::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| Error::Parse(format!("missing string field {key:?}")))
        };
        let concurrency = value
            .get("concurrency")
            .and_then(Json::as_u64)
            .ok_or_else(|| Error::Parse("missing numeric field \"concurrency\"".into()))?
            as u32;
        Ok(Self {
            model_hash: text("model_hash")?,
            model_architecture: text("model_architecture")?,
            backend: text("backend")?,
            hardware_model: text("hardware_model")?,
            driver_version: text("driver_version")?,
            firmware_version: text("firmware_version")?,
            runtime_versions: text("runtime_versions")?,
            batch_size: text("batch_size")?,
            input_sequence_length: text("input_sequence_length")?,
            output_sequence_length: text("output_sequence_length")?,
            dtype: text("dtype")?,
            quantization: text("quantization")?,
            concurrency,
            power_state: text("power_state")?,
        })
    }
}

fn sanitize(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "unknown".into()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_match_known_values() {
        let stats = summarize(&[1.0, 2.0, 3.0, 4.0, 100.0]).unwrap();
        assert_eq!(stats.count, 5);
        assert_eq!(stats.min, 1.0);
        assert_eq!(stats.max, 100.0);
        assert_eq!(stats.median, 3.0);
        assert!(stats.p95 >= 60.0 && stats.p95 <= 100.0);
        assert!(stats.stddev > 0.0);
        assert!(summarize(&[]).is_err());
        assert!(summarize(&[f64::NAN]).is_err());
    }

    #[test]
    fn clearly_faster_candidate_wins_with_confidence() {
        let baseline = [10.0, 10.2, 9.8, 10.1, 9.9, 10.05, 9.95, 10.0];
        let candidate = [2.0, 2.1, 1.9, 2.0, 2.05, 1.98, 2.02, 2.0];
        let comparison = compare_samples(&baseline, &candidate, 0.05, 2000, 7).unwrap();
        assert!(comparison.speedup > 4.5);
        assert!(comparison.significant);
        assert!(comparison.decision);
        assert!(comparison.ci_low > 1.05);
    }

    #[test]
    fn noisy_overlapping_samples_do_not_trigger_selection() {
        let baseline = [10.0, 12.0, 9.0, 11.0, 10.5, 9.5];
        let candidate = [9.8, 11.5, 9.2, 10.8, 10.1, 9.6];
        let comparison = compare_samples(&baseline, &candidate, 0.05, 2000, 9).unwrap();
        assert!(!comparison.significant);
        assert!(!comparison.decision);
    }

    #[test]
    fn single_sample_is_never_significant() {
        let comparison = compare_samples(&[10.0], &[1.0], 0.05, 500, 1).unwrap();
        assert!(!comparison.significant);
        assert!(!comparison.decision);
        assert!(comparison.reason.contains("single sample"));
        assert!(compare_samples(&[10.0], &[1.0], 1.5, 500, 1).is_err());
    }

    #[test]
    fn workload_key_changes_with_hardware_runtime_and_shape() {
        let base = WorkloadDimensions {
            model_hash: "abc".into(),
            model_architecture: "llama".into(),
            backend: "ort".into(),
            hardware_model: "Apple M1".into(),
            driver_version: "1.0".into(),
            firmware_version: "1.0".into(),
            runtime_versions: "ort-1.23".into(),
            batch_size: "1".into(),
            input_sequence_length: "128".into(),
            output_sequence_length: "64".into(),
            dtype: "fp32".into(),
            quantization: "none".into(),
            concurrency: 1,
            power_state: "ac".into(),
        };
        let key = base.cache_key("latency");
        assert!(key.contains("hw=Apple_M1") || key.contains("hw=Apple M1"));
        let mut changed = base.clone();
        changed.batch_size = "8".into();
        assert_ne!(key, changed.cache_key("latency"));
        let mut runtime_changed = base.clone();
        runtime_changed.runtime_versions = "ort-1.24".into();
        assert_ne!(key, runtime_changed.cache_key("latency"));
        assert_eq!(key, WorkloadDimensions::from_json(&base.to_json()).unwrap().cache_key("latency"));
        assert_ne!(key, base.cache_key("throughput"));
    }
}
