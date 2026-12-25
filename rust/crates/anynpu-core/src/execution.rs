//! Execution-state classification derived from observed per-node execution,
//! not from provider availability.
//!
//! Availability of an NPU provider is not proof that operations executed on
//! the NPU. Profiling assigns every executed node a provider; this module turns
//! that attribution into explicit states:
//! `NPU_FULL`, `GPU_FULL`, `CPU_FULL`, `HYBRID`, `FALLBACK` or `UNKNOWN`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionState {
    NpuFull,
    GpuFull,
    CpuFull,
    Hybrid,
    Fallback,
    Unknown,
}

impl ExecutionState {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExecutionState::NpuFull => "NPU_FULL",
            ExecutionState::GpuFull => "GPU_FULL",
            ExecutionState::CpuFull => "CPU_FULL",
            ExecutionState::Hybrid => "HYBRID",
            ExecutionState::Fallback => "FALLBACK",
            ExecutionState::Unknown => "UNKNOWN",
        }
    }
}

/// Classify observed node-provider counts relative to the provider that was
/// selected for the session.
///
/// `target_tier` is `npu`, `gpu`, `cpu` (or another label), `target_provider`
/// is the provider id chosen by the driver, `target_ep` the execution provider
/// name, `target_ep_aliases` any additional EP names that belong to the same
/// provider, and `node_counts` observed `(provider_id, node_count)` pairs.
pub fn classify_execution_state(
    target_tier: &str,
    target_provider: &str,
    target_ep: &str,
    target_ep_aliases: &[&str],
    node_counts: &[(String, usize)],
) -> ExecutionState {
    let total: usize = node_counts.iter().map(|(_, count)| *count).sum();
    if total == 0 {
        return ExecutionState::Unknown;
    }
    let mut target = 0usize;
    for (name, count) in node_counts {
        let matches_ep = name == target_ep
            || target_ep_aliases.iter().any(|alias| alias.eq_ignore_ascii_case(name));
        let matches_provider = name == target_provider;
        if matches_ep || matches_provider {
            target += *count;
        }
    }
    let tier = target_tier.to_ascii_lowercase();
    let other = total.saturating_sub(target);
    match tier.as_str() {
        "npu" | "gpu" => {
            if target == total {
                if tier == "npu" {
                    ExecutionState::NpuFull
                } else {
                    ExecutionState::GpuFull
                }
            } else if target > 0 && other > 0 {
                ExecutionState::Hybrid
            } else {
                // Accelerator was selected but zero nodes executed on it.
                ExecutionState::Fallback
            }
        }
        "cpu" => {
            if target == total {
                ExecutionState::CpuFull
            } else if target > 0 {
                ExecutionState::Hybrid
            } else {
                ExecutionState::Fallback
            }
        }
        _ => {
            if target == total {
                ExecutionState::Hybrid
            } else {
                ExecutionState::Fallback
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(items: &[(&str, usize)]) -> Vec<(String, usize)> {
        items.iter().map(|(n, c)| ((*n).to_string(), *c)).collect()
    }

    #[test]
    fn full_accelerator_and_cpu_states() {
        assert_eq!(
            classify_execution_state(
                "npu",
                "qnn",
                "QNNExecutionProvider",
                &[],
                &counts(&[("QNNExecutionProvider", 12)])
            ),
            ExecutionState::NpuFull
        );
        assert_eq!(
            classify_execution_state(
                "gpu",
                "cuda",
                "CUDAExecutionProvider",
                &[],
                &counts(&[("CUDAExecutionProvider", 12)])
            ),
            ExecutionState::GpuFull
        );
        assert_eq!(
            classify_execution_state(
                "cpu",
                "cpu",
                "CPUExecutionProvider",
                &[],
                &counts(&[("CPUExecutionProvider", 12)])
            ),
            ExecutionState::CpuFull
        );
    }

    #[test]
    fn partial_accelerator_execution_is_hybrid_not_full() {
        let state = classify_execution_state(
            "npu",
            "qnn",
            "QNNExecutionProvider",
            &[],
            &counts(&[("QNNExecutionProvider", 7), ("CPUExecutionProvider", 5)]),
        );
        assert_eq!(state, ExecutionState::Hybrid);
    }

    #[test]
    fn selected_accelerator_with_zero_nodes_is_fallback() {
        let state = classify_execution_state(
            "npu",
            "qnn",
            "QNNExecutionProvider",
            &[],
            &counts(&[("CPUExecutionProvider", 12)]),
        );
        assert_eq!(state, ExecutionState::Fallback);
    }

    #[test]
    fn missing_profiling_evidence_is_unknown() {
        assert_eq!(
            classify_execution_state("npu", "qnn", "QNNExecutionProvider", &[], &[]),
            ExecutionState::Unknown
        );
    }
}
