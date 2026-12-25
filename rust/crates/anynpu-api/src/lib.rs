//! High-level Rust runtime API combining backend registry, capability reports,
//! memory self-tests and benchmark comparison.

use anynpu_bench::{compare_samples, Comparison};
use anynpu_core::{
    Capabilities, Error, Json, Result, ANYNPU_CORE_VERSION, BACKEND_API_VERSION, C_ABI_VERSION,
};
use anynpu_device::{BackendRegistry, CpuBackend};
use anynpu_memory::{MemoryManager, TransferDirection};
use std::collections::BTreeMap;
use std::sync::Arc;

pub struct Runtime {
    pub registry: BackendRegistry,
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

impl Runtime {
    /// Runtime with the verified CPU reference backend registered.
    pub fn new() -> Self {
        let mut registry = BackendRegistry::new();
        // Registering the built-in CPU backend cannot fail with a valid contract;
        // propagate via expect is acceptable for a static built-in.
        registry
            .register(Arc::new(CpuBackend::new()))
            .expect("built-in CPU backend contract must be valid");
        Self { registry }
    }

    pub fn info_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("name".into(), "anynpu-rust".into());
        map.insert("core_version".into(), ANYNPU_CORE_VERSION.into());
        map.insert("backend_api_version".into(), BACKEND_API_VERSION.into());
        map.insert("c_abi_version".into(), C_ABI_VERSION.into());
        map.insert(
            "backends".into(),
            Json::Array(
                self.registry
                    .ids()
                    .into_iter()
                    .map(Json::from)
                    .collect(),
            ),
        );
        map.insert(
            "health".into(),
            Json::Array(
                self.registry
                    .health_all()
                    .into_iter()
                    .map(|(id, health)| {
                        let mut entry = BTreeMap::new();
                        entry.insert("backend".into(), id.into());
                        entry.insert("health".into(), health.to_json());
                        Json::Object(entry)
                    })
                    .collect(),
            ),
        );
        map.insert(
            "migration_status".into(),
            Json::String(
                "Rust core implements capability contracts, device registry, memory subsystem, \
                 benchmark statistics, quantization kernels and the LLM reference engine; \
                 Python ONNX Runtime orchestration remains the production inference path and \
                 calls into Rust for capabilities/benchmark/memory/LLM via the C ABI."
                    .into(),
            ),
        );
        Json::Object(map)
    }

    pub fn capabilities_json(&self) -> Result<Json> {
        let mut entries = Vec::new();
        for (backend_id, device) in self.registry.devices() {
            let caps: Capabilities = self.registry.capabilities(&backend_id, &device.id)?;
            let mut map = BTreeMap::new();
            map.insert("device".into(), device.to_json());
            map.insert("capabilities".into(), caps.to_json());
            entries.push(Json::Object(map));
        }
        let mut root = BTreeMap::new();
        root.insert("backend_api_version".into(), BACKEND_API_VERSION.into());
        root.insert("devices".into(), Json::Array(entries));
        Ok(Json::Object(root))
    }

    pub fn memory_selftest_json(&self) -> Result<Json> {
        let manager = MemoryManager::new("selftest-host", "host", 4096);
        let mut stats = Vec::new();
        {
            let first = manager.allocate(1024, "weights")?;
            let second = manager.allocate(512, "activations")?;
            assert_ne!(first.id(), second.id());
            stats.push(manager.stats()?.to_json());
        }
        manager.record_transfer(TransferDirection::HostToDevice, 1536)?;
        let pending = manager.synchronize()?;
        let after = manager.stats()?;
        let mut root = BTreeMap::new();
        root.insert("ok".into(), (after.used_bytes == 0 && after.free_bytes == 4096).into());
        root.insert("pending_synchronized".into(), pending.into());
        root.insert("final_stats".into(), after.to_json());
        root.insert("during".into(), Json::Array(stats));
        Ok(Json::Object(root))
    }
}

/// Compare benchmark samples using the shared Rust statistical engine.
pub fn compare_benchmark(
    baseline: &[f64],
    candidate: &[f64],
    min_improvement: f64,
    resamples: usize,
    seed: u64,
) -> Result<Comparison> {
    compare_samples(baseline, candidate, min_improvement, resamples, seed)
}

/// JSON wrapper used by the C ABI and CLI.
pub fn compare_json(
    baseline: &[f64],
    candidate: &[f64],
    min_improvement: f64,
    resamples: usize,
    seed: u64,
) -> Json {
    match compare_samples(baseline, candidate, min_improvement, resamples, seed) {
        Ok(comparison) => {
            let mut map = BTreeMap::new();
            map.insert("ok".into(), true.into());
            map.insert("comparison".into(), comparison.to_json());
            Json::Object(map)
        }
        Err(error) => error_json(&error),
    }
}

pub fn error_json(error: &Error) -> Json {
    let mut map = BTreeMap::new();
    map.insert("ok".into(), false.into());
    map.insert("error".into(), error.to_string().into());
    map.insert("kind".into(), error.kind().into());
    Json::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_reports_backends_and_verified_cpu_capabilities() {
        let runtime = Runtime::new();
        let info = runtime.info_json();
        assert_eq!(
            info.get("backend_api_version").unwrap().as_u64(),
            Some(BACKEND_API_VERSION as u64)
        );
        let caps = runtime.capabilities_json().unwrap();
        let devices = caps.get("devices").unwrap().as_array().unwrap();
        assert_eq!(devices.len(), 1);
        let device = devices[0].get("capabilities").unwrap();
        assert_eq!(
            device.get("inference").unwrap().as_str(),
            Some("implemented_and_verified")
        );
        assert_eq!(
            device.get("training").unwrap().get("supported").unwrap().as_bool(),
            Some(false)
        );
    }

    #[test]
    fn memory_selftest_reclaims_and_reports_transfers() {
        let runtime = Runtime::new();
        let report = runtime.memory_selftest_json().unwrap();
        assert_eq!(report.get("ok").unwrap().as_bool(), Some(true));
        assert_eq!(report.get("pending_synchronized").unwrap().as_u64(), Some(1));
    }

    #[test]
    fn compare_json_wraps_statistics_and_errors() {
        let report = compare_json(
            &[10.0, 10.1, 9.9],
            &[2.0, 2.1, 1.9],
            0.05,
            500,
            3,
        );
        assert_eq!(report.get("ok").unwrap().as_bool(), Some(true));
        assert!(report
            .get("comparison")
            .unwrap()
            .get("significant")
            .unwrap()
            .as_bool()
            .unwrap());
        let error = compare_json(&[], &[1.0], 0.05, 500, 3);
        assert_eq!(error.get("ok").unwrap().as_bool(), Some(false));
    }
}
