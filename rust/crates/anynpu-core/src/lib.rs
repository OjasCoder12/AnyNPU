//! Core types, errors, JSON support, capability contracts and execution-state
//! classification shared by every AnyNPU Rust crate.
//!
//! The provider/backend contract is versioned with [`BACKEND_API_VERSION`];
//! every backend must advertise the same API version and expose its full
//! capability set (operations, formats, dtypes, quantization, memory, sync,
//! graph compilation, inference and training support).

pub mod capability;
pub mod execution;
pub mod json;
pub mod parallel;

pub use capability::{
    validate_contract_version, Backend, BackendHealth, Capabilities, DeviceIdentity,
    FeatureStatus, MemoryCapabilities, SupportLevel, SynchronizationCapabilities,
    TrainingCapabilities,
};
pub use execution::{classify_execution_state, ExecutionState};
pub use json::Json;

use std::fmt;

pub const ANYNPU_CORE_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Version of the Rust backend contract. Breaking trait/capability changes bump this.
pub const BACKEND_API_VERSION: u32 = 1;
/// C ABI version exported by anynpu-python.
pub const C_ABI_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    InvalidArgument(String),
    Contract(String),
    Unsupported(String),
    OutOfMemory { requested: usize, available: usize },
    Parse(String),
    Io(String),
    Model(String),
    Execution(String),
    Cancelled,
    NotFound(String),
}

impl Error {
    pub fn kind(&self) -> &'static str {
        match self {
            Error::InvalidArgument(_) => "invalid_argument",
            Error::Contract(_) => "contract",
            Error::Unsupported(_) => "unsupported",
            Error::OutOfMemory { .. } => "out_of_memory",
            Error::Parse(_) => "parse",
            Error::Io(_) => "io",
            Error::Model(_) => "model",
            Error::Execution(_) => "execution",
            Error::Cancelled => "cancelled",
            Error::NotFound(_) => "not_found",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Error::Contract(msg) => write!(f, "backend contract error: {msg}"),
            Error::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Error::OutOfMemory {
                requested,
                available,
            } => write!(
                f,
                "out of memory: requested {requested} bytes, {available} bytes available"
            ),
            Error::Parse(msg) => write!(f, "parse error: {msg}"),
            Error::Io(msg) => write!(f, "io error: {msg}"),
            Error::Model(msg) => write!(f, "model error: {msg}"),
            Error::Execution(msg) => write!(f, "execution error: {msg}"),
            Error::Cancelled => write!(f, "cancelled"),
            Error::NotFound(msg) => write!(f, "not found: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Error::Io(value.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
