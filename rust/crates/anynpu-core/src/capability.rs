//! Versioned capability-based backend contract.
//!
//! Every backend must expose discovery, identity, supported operations,
//! tensor formats, data types, quantization formats, memory capabilities,
//! dynamic-shape support, synchronization, graph compilation, and separate
//! inference/training declarations. Feature statuses distinguish verified
//! functionality from pending hardware validation so nothing is advertised
//! before it is implemented and tested.

use crate::{Error, Json, Result, BACKEND_API_VERSION};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportLevel {
    Full,
    Partial,
    None,
    Unknown,
    PendingHardwareValidation,
}

impl SupportLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            SupportLevel::Full => "full",
            SupportLevel::Partial => "partial",
            SupportLevel::None => "none",
            SupportLevel::Unknown => "unknown",
            SupportLevel::PendingHardwareValidation => "pending_hardware_validation",
        }
    }
}

impl From<SupportLevel> for Json {
    fn from(value: SupportLevel) -> Self {
        Json::String(value.as_str().to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureStatus {
    ImplementedVerified,
    ImplementedHardwareValidationPending,
    PartiallyImplemented,
    NotImplemented,
    Unsupported,
}

impl FeatureStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            FeatureStatus::ImplementedVerified => "implemented_and_verified",
            FeatureStatus::ImplementedHardwareValidationPending => {
                "implemented_hardware_validation_pending"
            }
            FeatureStatus::PartiallyImplemented => "partially_implemented",
            FeatureStatus::NotImplemented => "not_implemented",
            FeatureStatus::Unsupported => "unsupported",
        }
    }
}

impl From<FeatureStatus> for Json {
    fn from(value: FeatureStatus) -> Self {
        Json::String(value.as_str().to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub id: String,
    pub kind: String,
    pub vendor: String,
    pub name: String,
    pub runtime_version: String,
    pub driver_version: Option<String>,
    pub firmware_version: Option<String>,
}

impl DeviceIdentity {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("id".into(), self.id.clone().into());
        map.insert("kind".into(), self.kind.clone().into());
        map.insert("vendor".into(), self.vendor.clone().into());
        map.insert("name".into(), self.name.clone().into());
        map.insert("runtime_version".into(), self.runtime_version.clone().into());
        map.insert("driver_version".into(), self.driver_version.clone().into());
        map.insert(
            "firmware_version".into(),
            self.firmware_version.clone().into(),
        );
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryCapabilities {
    pub host_memory: bool,
    pub device_memory: bool,
    pub unified_memory: bool,
    pub shared_memory: bool,
    /// True only when data can be used by the accelerator without a copy.
    pub zero_copy: bool,
    pub capacity_bytes: Option<u64>,
    pub allocation_tracking: bool,
}

impl MemoryCapabilities {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("host_memory".into(), self.host_memory.into());
        map.insert("device_memory".into(), self.device_memory.into());
        map.insert("unified_memory".into(), self.unified_memory.into());
        map.insert("shared_memory".into(), self.shared_memory.into());
        map.insert("zero_copy".into(), self.zero_copy.into());
        map.insert("capacity_bytes".into(), self.capacity_bytes.into());
        map.insert("allocation_tracking".into(), self.allocation_tracking.into());
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynchronizationCapabilities {
    pub device_sync: bool,
    pub streams: bool,
    pub events: bool,
}

impl SynchronizationCapabilities {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("device_sync".into(), self.device_sync.into());
        map.insert("streams".into(), self.streams.into());
        map.insert("events".into(), self.events.into());
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingCapabilities {
    pub supported: bool,
    pub gradients: FeatureStatus,
    pub mixed_precision: FeatureStatus,
    pub optimizers: Vec<String>,
    pub feature_extraction_supported: bool,
    pub notes: String,
}

impl TrainingCapabilities {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("supported".into(), self.supported.into());
        map.insert("gradients".into(), self.gradients.into());
        map.insert("mixed_precision".into(), self.mixed_precision.into());
        map.insert(
            "optimizers".into(),
            Json::Array(self.optimizers.iter().cloned().map(Json::from).collect()),
        );
        map.insert(
            "feature_extraction_supported".into(),
            self.feature_extraction_supported.into(),
        );
        map.insert("notes".into(), self.notes.clone().into());
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    pub backend_id: String,
    pub contract_version: u32,
    pub ops: Vec<String>,
    pub tensor_formats: Vec<String>,
    pub dtypes: Vec<String>,
    pub quantization_formats: Vec<String>,
    pub memory: MemoryCapabilities,
    pub dynamic_shapes: SupportLevel,
    pub synchronization: SynchronizationCapabilities,
    pub graph_compilation: SupportLevel,
    pub inference: FeatureStatus,
    pub training: TrainingCapabilities,
    pub notes: Vec<String>,
}

impl Capabilities {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("backend_id".into(), self.backend_id.clone().into());
        map.insert(
            "contract_version".into(),
            Json::Number(self.contract_version as f64),
        );
        let list = |items: &[String]| {
            Json::Array(items.iter().cloned().map(Json::from).collect())
        };
        map.insert("ops".into(), list(&self.ops));
        map.insert("tensor_formats".into(), list(&self.tensor_formats));
        map.insert("dtypes".into(), list(&self.dtypes));
        map.insert(
            "quantization_formats".into(),
            list(&self.quantization_formats),
        );
        map.insert("memory".into(), self.memory.to_json());
        map.insert("dynamic_shapes".into(), self.dynamic_shapes.into());
        map.insert("synchronization".into(), self.synchronization.to_json());
        map.insert("graph_compilation".into(), self.graph_compilation.into());
        map.insert("inference".into(), self.inference.into());
        map.insert("training".into(), self.training.to_json());
        map.insert("notes".into(), list(&self.notes));
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackendHealth {
    pub healthy: bool,
    pub message: String,
    pub latency_ms: f64,
}

impl BackendHealth {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("healthy".into(), self.healthy.into());
        map.insert("message".into(), self.message.clone().into());
        map.insert("latency_ms".into(), self.latency_ms.into());
        Json::Object(map)
    }
}

/// Versioned backend interface. Backends with an incompatible API version are
/// rejected by the registry instead of being called with unknown semantics.
pub trait Backend: Send + Sync {
    fn api_version(&self) -> u32;
    fn backend_id(&self) -> &str;
    fn discover_devices(&self) -> Vec<DeviceIdentity>;
    fn capabilities(&self, device_id: &str) -> Result<Capabilities>;
    fn health_check(&self) -> BackendHealth;
}

pub fn validate_contract_version(version: u32) -> Result<()> {
    if version == BACKEND_API_VERSION {
        Ok(())
    } else {
        Err(Error::Contract(format!(
            "backend API version {version} is incompatible with supported version {BACKEND_API_VERSION}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_validation_accepts_current_and_rejects_unknown_versions() {
        assert!(validate_contract_version(BACKEND_API_VERSION).is_ok());
        let error = validate_contract_version(BACKEND_API_VERSION + 1).unwrap_err();
        assert_eq!(error.kind(), "contract");
    }

    #[test]
    fn capability_json_is_structured() {
        let caps = Capabilities {
            backend_id: "test".into(),
            contract_version: BACKEND_API_VERSION,
            ops: vec!["matmul".into()],
            tensor_formats: vec!["dense_row_major".into()],
            dtypes: vec!["f32".into()],
            quantization_formats: vec!["q8_block32".into()],
            memory: MemoryCapabilities {
                host_memory: true,
                device_memory: false,
                unified_memory: true,
                shared_memory: false,
                zero_copy: false,
                capacity_bytes: Some(1024),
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
                notes: "inference only".into(),
            },
            notes: vec![],
        };
        let json = caps.to_json();
        assert_eq!(
            json.get("memory")
                .unwrap()
                .get("zero_copy")
                .unwrap()
                .as_bool(),
            Some(false)
        );
        assert_eq!(
            json.get("training").unwrap().get("supported").unwrap().as_bool(),
            Some(false)
        );
    }
}
