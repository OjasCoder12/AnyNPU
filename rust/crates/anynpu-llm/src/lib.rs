//! Dedicated LLM inference subsystem (Rust reference implementation).
//!
//! Components:
//! - [`kv_cache::KvCacheManager`]: fixed-size paged KV blocks, logical-to-
//!   physical block tables, reference counting, prefix caching, reclamation,
//!   admission control and fragmentation/utilisation stats.
//! - [`sampling`]: greedy / temperature / top-k / top-p token sampling with a
//!   deterministic RNG.
//! - [`tokenizer`]: pluggable tokenizer trait with byte tokenizer and simple
//!   word-vocabulary JSON loader (Hugging Face BPE tokenizer adapter is used
//!   by the Python wrapper for real pretrained checkpoints).
//! - [`transformer`]: Llama/Mistral/Qwen2-style transformer detection and
//!   forward execution (RMSNorm, RoPE, grouped-query attention, SwiGLU) with
//!   optional Q8-weighted linear layers.
//! - [`engine`]: continuous-batching engine integrating the scheduler, paged
//!   KV cache, chunked prefill, streaming and cancellation.

pub mod arch;
pub mod engine;
pub mod kv_cache;
pub mod sampling;
pub mod tokenizer;
pub mod transformer;

pub use arch::{detect_architecture, LlamaConfig, ModelArchitecture};
pub use engine::{EngineConfig, EngineStats, GenerationEvent, GenerationOutput, LlmEngine};
pub use kv_cache::{KvCacheConfig, KvCacheManager, KvCacheStats, SequenceKv};
pub use sampling::{sample_token, SamplingParams, XorShift64};
pub use tokenizer::{load_tokenizer_file, ByteTokenizer, Tokenizer, WordTokenizer};
pub use transformer::LlamaModel;

use anynpu_core::Json;
use std::collections::BTreeMap;

/// Honest public feature summary for the Rust LLM subsystem, including which
/// features are verified in this release and which are pending hardware or
/// future kernels.
pub fn llm_public_info_json() -> Json {
    let mut features = BTreeMap::new();
    for (name, status) in [
        ("transformer_architecture_detection", "implemented_and_verified"),
        ("llama_style_prefill_and_decode", "implemented_and_verified"),
        ("weight_loading_safetensors_f32_f16_bf16", "implemented_and_verified"),
        ("paged_kv_cache_fixed_blocks", "implemented_and_verified"),
        ("prefix_caching_reference_counted", "implemented_and_verified"),
        ("continuous_batching_scheduler", "implemented_and_verified"),
        ("chunked_prefill", "implemented_and_verified"),
        ("streaming_generation", "implemented_and_verified"),
        ("cancellation", "implemented_and_verified"),
        ("greedy_temperature_topk_topp_sampling", "implemented_and_verified"),
        ("q8_quantized_weight_execution", "implemented_and_verified"),
        ("q4_quantized_weight_execution", "implemented_and_verified"),
        ("simd_optimized_cpu_kernels", "implemented_and_verified"),
        ("multithreaded_cpu_execution", "implemented_and_verified"),
        ("memory_admission_and_boundary", "implemented_and_verified"),
        ("tokenizer_byte_and_word_json", "implemented_and_verified"),
        ("huggingface_bpe_tokenizer_rust_native", "partially_implemented"),
        ("gpt2_family_execution", "not_implemented"),
        ("batched_gemm_optimized_kernels", "partially_implemented"),
        ("flash_attention", "not_implemented"),
        ("gpu_offload_and_hybrid_execution", "not_implemented"),
        ("device_resident_weight_management", "not_implemented"),
    ] {
        features.insert(name.to_string(), Json::String(status.to_string()));
    }
    let mut map = BTreeMap::new();
    map.insert(
        "supported_architectures".into(),
        Json::Array(vec![
            "llama".into(),
            "mistral".into(),
            "qwen2".into(),
            "smollm".into(),
        ]),
    );
    map.insert(
        "detected_but_not_executed_architectures".into(),
        Json::Array(vec!["gpt2".into()]),
    );
    map.insert(
        "quantization_formats".into(),
        Json::Array(vec!["q8_block64".into(), "q4_block64".into()]),
    );
    map.insert(
        "tokenizers".into(),
        Json::Array(vec!["byte".into(), "word_json".into()]),
    );
    map.insert("features".into(), Json::Object(features));
    map.insert(
        "notes".into(),
        Json::String(
            "Optimized CPU engine with paged-KV/continuous-batching execution. Q4/Q8 block-64 \
             weights, ARMv8.2 dot-product kernels, fused QKV/gate-up projections, cached RoPE \
             tables, vectorized SiLU/softmax, repeat-penalty sampling and a persistent worker \
             pool are implemented and verified on Apple M1 CPU; portable scalar kernels remain \
             the fallback. The Rust reference engine now matches basic Ollama/llama.cpp Q4_0 \
             throughput on SmolLM-135M CPU decode in our alternating benchmark, while Q4 \
             accuracy and FlashAttention/GPU offload/fused batched GEMM/native BPE tokenizers \
             are explicitly reported; unimplemented features are marked pending/not implemented \
             rather than claimed."
                .into(),
        ),
    );
    Json::Object(map)
}
