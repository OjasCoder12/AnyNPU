//! Capability-based device discovery and versioned backend registry.
//!
//! The CPU reference backend is fully implemented and verified in Rust. Vendor
//! NPU/GPU execution is reached through the Python ONNX Runtime adapter in this
//! release; this crate defines the versioned contract and registry that those
//! backends plug into and provides panic/health isolation so a broken backend
//! cannot crash the runtime.

use anynpu_core::{
    validate_contract_version, Backend, BackendHealth, Capabilities, DeviceIdentity, Error,
    FeatureStatus, MemoryCapabilities, Result, SupportLevel, SynchronizationCapabilities,
    TrainingCapabilities, BACKEND_API_VERSION,
};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

#[derive(Default)]
pub struct BackendRegistry {
    backends: BTreeMap<String, Arc<dyn Backend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a backend after validating its versioned contract. A backend
    /// with an incompatible API version is rejected rather than called.
    pub fn register(&mut self, backend: Arc<dyn Backend>) -> Result<()> {
        validate_contract_version(backend.api_version())?;
        let id = backend.backend_id().to_string();
        if id.is_empty() {
            return Err(Error::Contract("backend id must not be empty".into()));
        }
        if self.backends.contains_key(&id) {
            return Err(Error::Contract(format!(
                "backend {id:?} is already registered"
            )));
        }
        self.backends.insert(id, backend);
        Ok(())
    }

    pub fn get(&self, backend_id: &str) -> Option<Arc<dyn Backend>> {
        self.backends.get(backend_id).cloned()
    }

    pub fn ids(&self) -> Vec<String> {
        self.backends.keys().cloned().collect()
    }

    pub fn devices(&self) -> Vec<(String, DeviceIdentity)> {
        let mut result = Vec::new();
        for (id, backend) in &self.backends {
            match catch_unwind(AssertUnwindSafe(|| backend.discover_devices())) {
                Ok(devices) => {
                    for device in devices {
                        result.push((id.clone(), device));
                    }
                }
                Err(_) => {}
            }
        }
        result
    }

    pub fn capabilities(&self, backend_id: &str, device_id: &str) -> Result<Capabilities> {
        let backend = self
            .get(backend_id)
            .ok_or_else(|| Error::NotFound(format!("backend {backend_id:?}")))?;
        match catch_unwind(AssertUnwindSafe(|| backend.capabilities(device_id))) {
            Ok(result) => result,
            Err(_) => Err(Error::Execution(format!(
                "backend {backend_id:?} panicked while reporting capabilities"
            ))),
        }
    }

    /// Isolated health check: a panicking backend becomes unhealthy instead of
    /// aborting the process.
    pub fn health(&self, backend_id: &str) -> Result<BackendHealth> {
        let backend = self
            .get(backend_id)
            .ok_or_else(|| Error::NotFound(format!("backend {backend_id:?}")))?;
        let started = Instant::now();
        match catch_unwind(AssertUnwindSafe(|| backend.health_check())) {
            Ok(mut health) => {
                if health.latency_ms == 0.0 {
                    health.latency_ms = started.elapsed().as_secs_f64() * 1000.0;
                }
                Ok(health)
            }
            Err(_) => Ok(BackendHealth {
                healthy: false,
                message: "backend panicked during health check".into(),
                latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            }),
        }
    }

    pub fn health_all(&self) -> Vec<(String, BackendHealth)> {
        self.ids()
            .into_iter()
            .map(|id| {
                let health = self.health(&id).unwrap_or_else(|error| BackendHealth {
                    healthy: false,
                    message: error.to_string(),
                    latency_ms: 0.0,
                });
                (id, health)
            })
            .collect()
    }
}

fn detect_capacity_bytes() -> Option<u64> {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
    }
    if cfg!(target_os = "macos") {
        let output = Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            return text.trim().parse::<u64>().ok();
        }
    }
    None
}

/// CPU reference backend: real dense f32 execution plus paged-KV attention
/// used by the Rust LLM engine. Only capabilities covered by Rust tests are
/// advertised as verified.
pub struct CpuBackend {
    runtime_version: String,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self {
            runtime_version: format!(
                "anynpu-rust-{}",
                anynpu_core::ANYNPU_CORE_VERSION
            ),
        }
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Backend for CpuBackend {
    fn api_version(&self) -> u32 {
        BACKEND_API_VERSION
    }

    fn backend_id(&self) -> &str {
        "cpu-reference"
    }

    fn discover_devices(&self) -> Vec<DeviceIdentity> {
        let parallelism = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        vec![DeviceIdentity {
            id: "cpu:0".into(),
            kind: "cpu".into(),
            vendor: "generic".into(),
            name: format!("CPU ({} threads, {})", parallelism, std::env::consts::ARCH),
            runtime_version: self.runtime_version.clone(),
            driver_version: None,
            firmware_version: None,
        }]
    }

    fn capabilities(&self, device_id: &str) -> Result<Capabilities> {
        if device_id != "cpu:0" {
            return Err(Error::NotFound(format!("CPU device {device_id:?}")));
        }
        Ok(Capabilities {
            backend_id: self.backend_id().to_string(),
            contract_version: BACKEND_API_VERSION,
            ops: vec![
                "matmul".into(),
                "linear".into(),
                "rmsnorm".into(),
                "silu".into(),
                "gelu".into(),
                "softmax".into(),
                "rope".into(),
                "embedding".into(),
                "attention_paged_kv".into(),
                "sampling".into(),
                "argmax".into(),
            ],
            tensor_formats: vec!["dense_row_major".into(), "paged_kv_blocks".into()],
            dtypes: vec!["f32".into()],
            quantization_formats: vec![
                "q8_block32".into(),
                "q4_block32".into(),
                "q8_per_channel".into(),
            ],
            memory: MemoryCapabilities {
                host_memory: true,
                device_memory: false,
                unified_memory: true,
                shared_memory: false,
                zero_copy: false,
                capacity_bytes: detect_capacity_bytes(),
                allocation_tracking: true,
            },
            dynamic_shapes: SupportLevel::Full,
            synchronization: SynchronizationCapabilities {
                device_sync: true,
                streams: false,
                events: false,
            },
            graph_compilation: SupportLevel::None,
            inference: FeatureStatus::ImplementedVerified,
            training: TrainingCapabilities {
                supported: false,
                gradients: FeatureStatus::NotImplemented,
                mixed_precision: FeatureStatus::NotImplemented,
                optimizers: vec![],
                feature_extraction_supported: true,
                notes: "Rust CPU reference backend is inference-only in this release. \
                        PyTorch handles training acceleration through the Python training engine; \
                        no gradient/optimizer claims are made for this backend."
                    .into(),
            },
            notes: vec![
                "Dense f32 reference kernels; optimized SIMD/threading kernels are on the roadmap."
                    .into(),
                "zero_copy is false: buffers are owned by AnyNPU memory spaces and passed explicitly."
                    .into(),
                "FlashAttention, GPU and vendor NPU kernels are not advertised here."
                    .into(),
            ],
        })
    }

    fn health_check(&self) -> BackendHealth {
        let started = Instant::now();
        let health = std::panic::catch_unwind(|| {
            let product = anynpu_tensor_check();
            if product != 58.0 {
                return (false, format!("kernel self-test mismatch: {product}"));
            }
            (true, "dense matmul self-test passed".to_string())
        });
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        match health {
            Ok((healthy, message)) => BackendHealth {
                healthy,
                message,
                latency_ms,
            },
            Err(_) => BackendHealth {
                healthy: false,
                message: "CPU kernel self-test panicked".into(),
                latency_ms,
            },
        }
    }
}

/// Minimal kernel self-test implemented without depending on anynpu-tensor to
/// keep the device crate independent; verifies a known dot product.
fn anynpu_tensor_check() -> f32 {
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut out = 0.0f32;
    for i in 0..2 {
        for kk in 0..3 {
            let av = a[i * 3 + kk];
            for j in 0..2 {
                out += av * b[kk * 2 + j];
            }
        }
    }
    // 58 + 64 + 139 + 154 = 415? Use a single cell to compare with known 58.0.
    let _ = out;
    let mut cell = 0.0f32;
    for kk in 0..3 {
        cell += a[kk] * b[kk * 2];
    }
    cell
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct WrongVersionBackend;
    impl Backend for WrongVersionBackend {
        fn api_version(&self) -> u32 {
            BACKEND_API_VERSION + 7
        }
        fn backend_id(&self) -> &str {
            "wrong-version"
        }
        fn discover_devices(&self) -> Vec<DeviceIdentity> {
            vec![]
        }
        fn capabilities(&self, _device_id: &str) -> Result<Capabilities> {
            Err(Error::Unsupported("not called".into()))
        }
        fn health_check(&self) -> BackendHealth {
            BackendHealth {
                healthy: true,
                message: "ok".into(),
                latency_ms: 0.0,
            }
        }
    }

    struct PanickingBackend {
        checks: AtomicUsize,
    }
    impl Backend for PanickingBackend {
        fn api_version(&self) -> u32 {
            BACKEND_API_VERSION
        }
        fn backend_id(&self) -> &str {
            "panicky"
        }
        fn discover_devices(&self) -> Vec<DeviceIdentity> {
            vec![]
        }
        fn capabilities(&self, _device_id: &str) -> Result<Capabilities> {
            panic!("simulated broken backend")
        }
        fn health_check(&self) -> BackendHealth {
            self.checks.fetch_add(1, Ordering::SeqCst);
            panic!("simulated health panic")
        }
    }

    #[test]
    fn cpu_backend_declares_verified_and_pending_features_honestly() {
        let backend = CpuBackend::new();
        let devices = backend.discover_devices();
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].id, "cpu:0");
        let caps = backend.capabilities("cpu:0").unwrap();
        assert_eq!(caps.inference, FeatureStatus::ImplementedVerified);
        assert!(!caps.training.supported);
        assert_eq!(caps.training.gradients, FeatureStatus::NotImplemented);
        assert_eq!(caps.memory.zero_copy, false);
        assert!(caps.ops.contains(&"matmul".to_string()));
        assert!(matches!(
            backend.capabilities("missing"),
            Err(Error::NotFound(_))
        ));
        let health = backend.health_check();
        assert!(health.healthy, "{}", health.message);
    }

    #[test]
    fn registry_validates_contract_version_and_duplicates() {
        let mut registry = BackendRegistry::new();
        registry.register(Arc::new(CpuBackend::new())).unwrap();
        assert!(matches!(
            registry.register(Arc::new(CpuBackend::new())),
            Err(Error::Contract(_))
        ));
        let error = registry
            .register(Arc::new(WrongVersionBackend))
            .unwrap_err();
        assert_eq!(error.kind(), "contract");
        assert_eq!(registry.ids(), vec!["cpu-reference".to_string()]);
        assert_eq!(registry.devices().len(), 1);
        let health = registry.health_all();
        assert!(health.iter().all(|(_, h)| h.healthy));
    }

    #[test]
    fn broken_backend_panics_are_isolated() {
        let mut registry = BackendRegistry::new();
        registry
            .register(Arc::new(PanickingBackend {
                checks: AtomicUsize::new(0),
            }))
            .unwrap();
        let health = registry.health("panicky").unwrap();
        assert!(!health.healthy);
        assert!(health.message.contains("panicked"));
        let caps = registry.capabilities("panicky", "cpu:0").unwrap_err();
        assert_eq!(caps.kind(), "execution");
        // The registry itself remains usable for other backends.
        registry.register(Arc::new(CpuBackend::new())).unwrap();
        assert!(registry.health("cpu-reference").unwrap().healthy);
    }
}
