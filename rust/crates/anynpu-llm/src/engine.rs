//! Continuous-batching LLM engine integrating the scheduler, paged KV cache,
//! chunked prefill, streaming tokens and cancellation.
//!
//! Execution model: the scheduler produces per-step token-level work
//! (decode tokens + chunked prefill chunks). Each scheduled item runs through
//! the shared transformer weights using the sequence's paged KV table. The CPU
//! reference engine processes scheduled items sequentially per step; a batched
//! GEMM kernel is a future optimization and is not claimed here.

use crate::arch::LlamaConfig;
use crate::kv_cache::{KvAdmission, KvCacheConfig, KvCacheManager, KvCacheStats};
use crate::sampling::{
    apply_repeat_penalty, sample_token, SamplingParams, XorShift64,
};
use crate::tokenizer::{load_tokenizer_file, ByteTokenizer, Tokenizer};
use crate::transformer::{load_model_directory, LlamaModel};
use anynpu_core::parallel::default_threads;
use anynpu_core::{Error, Json, Result};
use anynpu_scheduler::{
    FinishReason, ScheduledKind, Scheduler, SchedulerConfig, SchedulerError, SequenceId,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub max_batch_tokens: usize,
    pub max_num_seqs: usize,
    pub chunked_prefill_tokens: usize,
    pub max_waiting: usize,
    pub kv_block_size: usize,
    pub kv_blocks: usize,
    pub quantize_q8: bool,
    pub quantize_q4: bool,
    /// Worker threads for dense kernels; 0 means auto-detect.
    pub threads: usize,
    /// Default repetition penalty applied to generated tokens (1.0 disables).
    pub repeat_penalty: f32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_batch_tokens: 256,
            max_num_seqs: 16,
            chunked_prefill_tokens: 128,
            max_waiting: 1024,
            kv_block_size: 16,
            kv_blocks: 256,
            quantize_q8: false,
            quantize_q4: false,
            threads: 0,
            repeat_penalty: 1.0,
        }
    }
}

impl EngineConfig {
    pub fn scheduler_config(&self) -> SchedulerConfig {
        SchedulerConfig {
            max_batch_tokens: self.max_batch_tokens,
            max_num_seqs: self.max_num_seqs,
            chunked_prefill_tokens: self.chunked_prefill_tokens,
            max_waiting: self.max_waiting,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.kv_block_size == 0 || self.kv_blocks == 0 {
            return Err(Error::InvalidArgument(
                "kv_block_size and kv_blocks must be > 0".into(),
            ));
        }
        if self.max_batch_tokens == 0
            || self.max_num_seqs == 0
            || self.chunked_prefill_tokens == 0
            || self.max_waiting == 0
        {
            return Err(Error::InvalidArgument(
                "scheduler token/sequence limits must be > 0".into(),
            ));
        }
        if self.quantize_q8 && self.quantize_q4 {
            return Err(Error::InvalidArgument(
                "enable either quantize_q8 or quantize_q4, not both".into(),
            ));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return Err(Error::InvalidArgument(
                "repeat_penalty must be a positive finite number".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenerationEvent {
    Token {
        id: SequenceId,
        token: u32,
    },
    Finished {
        id: SequenceId,
        reason: FinishReason,
        tokens: Vec<u32>,
        error: Option<String>,
        prompt_tokens: usize,
        prefill_ms: f64,
        decode_ms: f64,
        total_ms: f64,
    },
    PrefillChunk {
        id: SequenceId,
        tokens_processed: usize,
        finished: bool,
    },
}

impl GenerationEvent {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        match self {
            GenerationEvent::Token { id, token } => {
                map.insert("event".into(), "token".into());
                map.insert("id".into(), (*id).into());
                map.insert("token".into(), (*token).into());
            }
            GenerationEvent::Finished {
                id,
                reason,
                tokens,
                error,
                prompt_tokens,
                prefill_ms,
                decode_ms,
                total_ms,
            } => {
                map.insert("event".into(), "finished".into());
                map.insert("id".into(), (*id).into());
                map.insert("reason".into(), reason.as_str().into());
                map.insert(
                    "tokens".into(),
                    Json::Array(tokens.iter().map(|t| Json::from(*t)).collect()),
                );
                map.insert("error".into(), error.clone().into());
                map.insert("prompt_tokens".into(), (*prompt_tokens).into());
                map.insert("prefill_ms".into(), (*prefill_ms).into());
                map.insert("decode_ms".into(), (*decode_ms).into());
                map.insert("total_ms".into(), (*total_ms).into());
            }
            GenerationEvent::PrefillChunk {
                id,
                tokens_processed,
                finished,
            } => {
                map.insert("event".into(), "prefill_chunk".into());
                map.insert("id".into(), (*id).into());
                map.insert("tokens_processed".into(), (*tokens_processed).into());
                map.insert("finished".into(), (*finished).into());
            }
        }
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationOutput {
    pub id: SequenceId,
    pub tokens: Vec<u32>,
    pub text: String,
    pub finish_reason: FinishReason,
    pub error: Option<String>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

impl GenerationOutput {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("id".into(), self.id.into());
        map.insert(
            "tokens".into(),
            Json::Array(self.tokens.iter().map(|t| Json::from(*t)).collect()),
        );
        map.insert("text".into(), self.text.clone().into());
        map.insert("finish_reason".into(), self.finish_reason.as_str().into());
        map.insert("error".into(), self.error.clone().into());
        map.insert("prompt_tokens".into(), self.prompt_tokens.into());
        map.insert("generated_tokens".into(), self.generated_tokens.into());
        map.insert("prefill_ms".into(), self.prefill_ms.into());
        map.insert("decode_ms".into(), self.decode_ms.into());
        map.insert("total_ms".into(), self.total_ms.into());
        Json::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineStats {
    pub model: String,
    pub quantized: bool,
    pub quantization: String,
    pub threads: usize,
    pub tokenizer: String,
    pub tokenizer_note: Option<String>,
    pub model_weight_bytes: usize,
    pub waiting_requests: usize,
    pub running_sequences: usize,
    pub finished_sequences: u64,
    pub kv_cache: KvCacheStats,
}

impl EngineStats {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("model".into(), self.model.clone().into());
        map.insert("quantized".into(), self.quantized.into());
        map.insert("quantization".into(), self.quantization.clone().into());
        map.insert("threads".into(), self.threads.into());
        map.insert("tokenizer".into(), self.tokenizer.clone().into());
        map.insert("tokenizer_note".into(), self.tokenizer_note.clone().into());
        map.insert("model_weight_bytes".into(), self.model_weight_bytes.into());
        map.insert("waiting_requests".into(), self.waiting_requests.into());
        map.insert("running_sequences".into(), self.running_sequences.into());
        map.insert("finished_sequences".into(), self.finished_sequences.into());
        map.insert("kv_cache".into(), self.kv_cache.to_json());
        Json::Object(map)
    }
}

struct LiveSequence {
    prompt_len: usize,
    kv_len: usize,
    last_token: Option<u32>,
    generated: Vec<u32>,
    sampling: SamplingParams,
    rng: XorShift64,
    created_at: Instant,
    first_token_at: Option<Instant>,
    prefill_ms: f64,
    decode_ms: f64,
}

pub struct LlmEngine {
    model: LlamaModel,
    kv: KvCacheManager,
    scheduler: Scheduler,
    tokenizer: Box<dyn Tokenizer>,
    tokenizer_note: Option<String>,
    live: HashMap<SequenceId, LiveSequence>,
    next_id: SequenceId,
    model_name: String,
    repeat_penalty: f32,
}

impl LlmEngine {
    pub fn from_model_dir(directory: &Path, config: EngineConfig) -> Result<Self> {
        config.validate()?;
        let (mut model, llama_config) = load_model_directory(directory, config.quantize_q8)?;
        if config.quantize_q4 {
            model.quantize_q4()?;
        }
        let threads = if config.threads == 0 {
            default_threads()
        } else {
            config.threads
        };
        model.set_threads(threads);
        let kv_config = KvCacheConfig {
            num_layers: llama_config.num_hidden_layers,
            num_kv_heads: llama_config.num_key_value_heads,
            head_dim: llama_config.head_dim(),
            block_size: config.kv_block_size,
            num_blocks: config.kv_blocks,
        };
        let kv = KvCacheManager::new(kv_config)?;
        let scheduler = Scheduler::new(config.scheduler_config())?;
        let tokenizer_path = directory.join("tokenizer.json");
        let mut tokenizer_note = None;
        let tokenizer: Box<dyn Tokenizer> = if tokenizer_path.is_file() {
            match load_tokenizer_file(&tokenizer_path) {
                Ok(tokenizer) => tokenizer,
                Err(error) => {
                    tokenizer_note = Some(format!(
                        "tokenizer.json is not supported by the Rust tokenizer loader ({error}); \
                         using byte tokenizer. Use token-id APIs or the Python Hugging Face \
                         tokenizer adapter for pretrained BPE models."
                    ));
                    Box::new(ByteTokenizer::new())
                }
            }
        } else {
            Box::new(ByteTokenizer::new())
        };
        let model_name = directory
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model")
            .to_string();
        Ok(Self {
            model,
            kv,
            scheduler,
            tokenizer,
            tokenizer_note,
            live: HashMap::new(),
            next_id: 1,
            model_name,
            repeat_penalty: config.repeat_penalty,
        })
    }

    pub fn config(&self) -> &LlamaConfig {
        self.model.config()
    }

    pub fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            model: self.model_name.clone(),
            quantized: self.model.quantized(),
            quantization: self.model.quantization().to_string(),
            threads: self.model.threads(),
            tokenizer: self.tokenizer.name().to_string(),
            tokenizer_note: self.tokenizer_note.clone(),
            model_weight_bytes: self.model.approximate_weight_bytes(),
            waiting_requests: self.scheduler.waiting_len(),
            running_sequences: self.scheduler.running_len(),
            finished_sequences: self.scheduler.finished_count(),
            kv_cache: self.kv.stats(),
        }
    }

    /// Submit already-tokenized input. The returned id can be used with
    /// [`LlmEngine::step`], [`LlmEngine::cancel`] and concurrent requests.
    pub fn submit_tokens(
        &mut self,
        tokens: Vec<u32>,
        max_new_tokens: usize,
        priority: i32,
        mut sampling: SamplingParams,
    ) -> Result<SequenceId> {
        if sampling.repeat_penalty <= 1.0 && self.repeat_penalty > 1.0 {
            sampling.repeat_penalty = self.repeat_penalty;
        }
        sampling.validate()?;
        if tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "prompt token list must not be empty".into(),
            ));
        }
        if max_new_tokens == 0 {
            return Err(Error::InvalidArgument(
                "max_new_tokens must be at least 1".into(),
            ));
        }
        if tokens.len() + max_new_tokens > self.model.config().max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "prompt ({} tokens) + max_new_tokens ({max_new_tokens}) exceeds \
                 max_position_embeddings {}",
                tokens.len(),
                self.model.config().max_position_embeddings
            )));
        }
        for token in &tokens {
            if *token as usize >= self.model.config().vocab_size {
                return Err(Error::InvalidArgument(format!(
                    "prompt token {token} is out of vocabulary range {}",
                    self.model.config().vocab_size
                )));
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        let report = std::time::Instant::now();
        let request = anynpu_scheduler::SequenceRequest {
            id,
            prompt: tokens.clone(),
            max_new_tokens,
            priority,
            arrival_order: id,
        };
        self.scheduler
            .add_request(request)
            .map_err(|error| match error {
                SchedulerError::QueueFull { .. } => Error::Execution(error.to_string()),
                other => Error::InvalidArgument(other.to_string()),
            })?;
        self.live.insert(
            id,
            LiveSequence {
                prompt_len: tokens.len(),
                kv_len: 0,
                last_token: None,
                generated: Vec::with_capacity(max_new_tokens),
                sampling: sampling.clone(),
                rng: XorShift64::new(sampling.seed.wrapping_add(id)),
                created_at: report,
                first_token_at: None,
                prefill_ms: 0.0,
                decode_ms: 0.0,
            },
        );
        Ok(id)
    }

    pub fn submit_text(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        priority: i32,
        sampling: SamplingParams,
    ) -> Result<SequenceId> {
        let tokens = self.tokenizer.encode(prompt)?;
        self.submit_tokens(tokens, max_new_tokens, priority, sampling)
    }

    /// Cancel a waiting or running request and reclaim its KV cache.
    pub fn cancel(&mut self, id: SequenceId) -> bool {
        let (removed, _was_active) = self.scheduler.cancel(id);
        if removed {
            self.kv.free_sequence(id);
            self.live.remove(&id);
        }
        removed
    }

    fn finish_sequence(
        &mut self,
        id: SequenceId,
        reason: FinishReason,
        error: Option<String>,
        events: &mut Vec<GenerationEvent>,
    ) {
        self.kv.free_sequence(id);
        if let Some(live) = self.live.remove(&id) {
            events.push(GenerationEvent::Finished {
                id,
                reason,
                tokens: live.generated,
                error,
                prompt_tokens: live.prompt_len,
                prefill_ms: live.prefill_ms,
                decode_ms: live.decode_ms,
                total_ms: live.created_at.elapsed().as_secs_f64() * 1000.0,
            });
        }
    }

    /// Execute one scheduler step. Returns token/finish/prefill events for any
    /// sequences that made progress. Model errors on one sequence finish that
    /// sequence with `FinishReason::Error` without crashing other sequences.
    pub fn step(&mut self) -> Result<Vec<GenerationEvent>> {
        let mut events = Vec::new();
        let batch;
        let admission_error;
        {
            let mut admission = KvAdmission::new(&mut self.kv);
            batch = self.scheduler.step(&mut admission);
            admission_error = admission.error;
        }
        if let Some(error) = admission_error {
            // Admission mismatch or unrecoverable allocation error: surface it
            // to the caller after the affected request is cleaned up.
            return Err(error);
        }
        for item in batch.items {
            let id = item.id;
            let Some(_) = self.live.get(&id) else {
                continue;
            };
            match item.kind {
                ScheduledKind::Prefill {
                    tokens,
                    finished_prefill,
                } => {
                    let start_position = self.live[&id].kv_len;
                    let started = Instant::now();
                    let logits = match self
                        .model
                        .forward_tokens(&mut self.kv, id, &tokens, start_position)
                    {
                        Ok(logits) => logits,
                        Err(error) => {
                            self.finish_sequence(
                                id,
                                FinishReason::Error,
                                Some(error.to_string()),
                                &mut events,
                            );
                            continue;
                        }
                    };
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    if let Some(live) = self.live.get_mut(&id) {
                        live.kv_len += tokens.len();
                        live.prefill_ms += elapsed_ms;
                    }
                    events.push(GenerationEvent::PrefillChunk {
                        id,
                        tokens_processed: tokens.len(),
                        finished: finished_prefill,
                    });
                    if finished_prefill {
                        self.emit_sampled_token(id, &logits, &mut events);
                    }
                }
                ScheduledKind::Decode => {
                    let (input_token, position) = match self.live.get(&id) {
                        Some(live) => {
                            let Some(token) = live.last_token else {
                                self.finish_sequence(
                                    id,
                                    FinishReason::Error,
                                    Some("decode scheduled before a token was sampled".into()),
                                    &mut events,
                                );
                                continue;
                            };
                            (token, live.kv_len)
                        }
                        None => continue,
                    };
                    if position >= self.model.config().max_position_embeddings {
                        self.finish_sequence(
                            id,
                            FinishReason::Length,
                            None,
                            &mut events,
                        );
                        continue;
                    }
                    let started = Instant::now();
                    let logits = match self.model.forward_tokens(
                        &mut self.kv,
                        id,
                        &[input_token],
                        position,
                    ) {
                        Ok(logits) => logits,
                        Err(error) => {
                            self.finish_sequence(
                                id,
                                FinishReason::Error,
                                Some(error.to_string()),
                                &mut events,
                            );
                            continue;
                        }
                    };
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    if let Some(live) = self.live.get_mut(&id) {
                        live.kv_len += 1;
                        live.decode_ms += elapsed_ms;
                    }
                    self.emit_sampled_token(id, &logits, &mut events);
                }
            }
        }
        Ok(events)
    }

    fn emit_sampled_token(
        &mut self,
        id: SequenceId,
        logits: &[f32],
        events: &mut Vec<GenerationEvent>,
    ) {
        let sampled = {
            let Some(live) = self.live.get_mut(&id) else {
                return;
            };
            let adjusted: Vec<f32>;
            let logits_to_use = if live.sampling.repeat_penalty > 1.0001
                && !live.generated.is_empty()
            {
                let mut copy = logits.to_vec();
                apply_repeat_penalty(
                    &mut copy,
                    &live.generated,
                    live.sampling.repeat_penalty,
                );
                adjusted = copy;
                adjusted.as_slice()
            } else {
                logits
            };
            match sample_token(logits_to_use, &live.sampling, &mut live.rng) {
                Ok(token) => {
                    live.generated.push(token);
                    live.last_token = Some(token);
                    if live.first_token_at.is_none() {
                        live.first_token_at = Some(Instant::now());
                    }
                    token
                }
                Err(error) => {
                    self.finish_sequence(
                        id,
                        FinishReason::Error,
                        Some(error.to_string()),
                        events,
                    );
                    return;
                }
            }
        };
        events.push(GenerationEvent::Token {
            id,
            token: sampled,
        });
        match self.scheduler.record_token(id, sampled) {
            Ok(Some(reason)) => {
                self.finish_sequence(id, reason, None, events);
            }
            Ok(None) => {}
            Err(error) => {
                self.finish_sequence(
                    id,
                    FinishReason::Error,
                    Some(error.to_string()),
                    events,
                );
            }
        }
    }

    /// Run a single tokenized request to completion (single-threaded steps).
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<GenerationOutput> {
        let id = self.submit_tokens(prompt_tokens, max_new_tokens, 0, sampling)?;
        loop {
            let events = self.step()?;
            for event in events {
                if let GenerationEvent::Finished {
                    id: finished_id,
                    reason,
                    tokens,
                    error,
                    prompt_tokens,
                    prefill_ms,
                    decode_ms,
                    total_ms,
                } = event
                {
                    if finished_id == id {
                        let text = self.tokenizer.decode(&tokens).unwrap_or_default();
                        let generated_tokens = tokens.len();
                        return Ok(GenerationOutput {
                            id,
                            tokens,
                            text,
                            finish_reason: reason,
                            error,
                            prompt_tokens,
                            generated_tokens,
                            prefill_ms,
                            decode_ms,
                            total_ms,
                        });
                    }
                }
            }
        }
    }

    /// Run tokenized input with a token callback and cancellation flag.
    /// Used by the Python FFI for Hugging Face tokenizer integration and by
    /// callers that need token-level streaming.
    pub fn generate_tokens_streaming(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
        mut on_token: Option<&mut dyn FnMut(u32)>,
    ) -> Result<GenerationOutput> {
        let id = self.submit_tokens(prompt_tokens.clone(), max_new_tokens, 0, sampling)?;
        let started = Instant::now();
        loop {
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    let (tokens, prompt_len, prefill_ms, decode_ms) = match self.live.get(&id) {
                        Some(live) => (
                            live.generated.clone(),
                            live.prompt_len,
                            live.prefill_ms,
                            live.decode_ms,
                        ),
                        None => (Vec::new(), prompt_tokens.len(), 0.0, 0.0),
                    };
                    self.cancel(id);
                    let text = self.tokenizer.decode(&tokens).unwrap_or_default();
                    let generated_tokens = tokens.len();
                    return Ok(GenerationOutput {
                        id,
                        tokens,
                        text,
                        finish_reason: FinishReason::Cancelled,
                        error: None,
                        prompt_tokens: prompt_len,
                        generated_tokens,
                        prefill_ms,
                        decode_ms,
                        total_ms: started.elapsed().as_secs_f64() * 1000.0,
                    });
                }
            }
            let events = self.step()?;
            for event in events {
                match event {
                    GenerationEvent::Token { id: event_id, token } if event_id == id => {
                        if let Some(callback) = on_token.as_deref_mut() {
                            callback(token);
                        }
                    }
                    GenerationEvent::Finished {
                        id: finished_id,
                        reason,
                        tokens,
                        error,
                        prompt_tokens,
                        prefill_ms,
                        decode_ms,
                        total_ms,
                    } if finished_id == id => {
                        let text = self.tokenizer.decode(&tokens).unwrap_or_default();
                        let generated_tokens = tokens.len();
                        return Ok(GenerationOutput {
                            id,
                            tokens,
                            text,
                            finish_reason: reason,
                            error,
                            prompt_tokens,
                            generated_tokens,
                            prefill_ms,
                            decode_ms,
                            total_ms,
                        });
                    }
                    _ => {}
                }
            }
        }
    }

    /// Run a text prompt to completion with optional streaming callback and
    /// cancellation flag. The callback receives each generated token id as it
    /// is produced; checking `cancel` between steps stops generation promptly
    /// and reclaims the KV cache.
    pub fn generate_text_streaming(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        sampling: SamplingParams,
        cancel: Option<&AtomicBool>,
        on_token: Option<&mut dyn FnMut(u32)>,
    ) -> Result<GenerationOutput> {
        let prompt_tokens = self.tokenizer.encode(prompt)?;
        let mut output = self.generate_tokens_streaming(
            prompt_tokens,
            max_new_tokens,
            sampling,
            cancel,
            on_token,
        )?;
        output.text = self.tokenizer.decode(&output.tokens).unwrap_or_default();
        Ok(output)
    }

    /// Convenience wrapper returning text output only.
    pub fn generate_text(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<GenerationOutput> {
        self.generate_text_streaming(prompt, max_new_tokens, sampling, None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::tests::{cache_for, test_config, write_test_model};
    use crate::transformer::load_model_directory;
    use std::path::PathBuf;

    fn model_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "anynpu-engine-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        write_test_model(&dir, &test_config(), 123, false).unwrap();
        dir
    }

    fn small_engine(dir: &Path, blocks: usize) -> LlmEngine {
        LlmEngine::from_model_dir(
            dir,
            EngineConfig {
                max_batch_tokens: 32,
                max_num_seqs: 4,
                chunked_prefill_tokens: 32,
                max_waiting: 8,
                kv_block_size: 4,
                kv_blocks: blocks,
                quantize_q8: false,
                quantize_q4: false,
                threads: 0,
                repeat_penalty: 1.0,
            },
        )
        .unwrap()
    }

    #[test]
    fn engine_generates_deterministically_with_kv_cache() {
        let dir = model_dir("single");
        let mut engine = small_engine(&dir, 16);
        let prompt = "hello".as_bytes().iter().map(|b| (*b % 20) as u32).collect::<Vec<_>>();
        let first = engine
            .generate_tokens(prompt.clone(), 4, SamplingParams::greedy())
            .unwrap();
        assert_eq!(first.tokens.len(), 4);
        assert_eq!(first.finish_reason, FinishReason::Length);
        assert!(first.error.is_none());
        let second = engine
            .generate_tokens(prompt, 4, SamplingParams::greedy())
            .unwrap();
        assert_eq!(first.tokens, second.tokens);
        assert_eq!(engine.stats().finished_sequences, 2);
        assert_eq!(engine.stats().kv_cache.used_blocks, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn continuous_batching_runs_two_requests_concurrently() {
        let dir = model_dir("batch");
        let mut engine = small_engine(&dir, 32);
        let prompt_a: Vec<u32> = vec![1, 2, 3];
        let prompt_b: Vec<u32> = vec![4, 5];
        let id_a = engine
            .submit_tokens(prompt_a, 3, 0, SamplingParams::greedy())
            .unwrap();
        let id_b = engine
            .submit_tokens(prompt_b, 2, 0, SamplingParams::greedy())
            .unwrap();
        let mut tokens_a = Vec::new();
        let mut tokens_b = Vec::new();
        let mut finished = 0usize;
        for _ in 0..10 {
            let events = engine.step().unwrap();
            for event in events {
                match event {
                    GenerationEvent::Token { id, token } => {
                        if id == id_a {
                            tokens_a.push(token);
                        } else if id == id_b {
                            tokens_b.push(token);
                        }
                    }
                    GenerationEvent::Finished { id, .. } => {
                        if id == id_a || id == id_b {
                            finished += 1;
                        }
                    }
                    _ => {}
                }
            }
            if finished == 2 {
                break;
            }
        }
        assert_eq!(finished, 2);
        assert_eq!(tokens_a.len(), 3);
        assert_eq!(tokens_b.len(), 2);
        let stats = engine.stats();
        assert_eq!(stats.finished_sequences, 2);
        assert_eq!(stats.kv_cache.used_blocks, 0);
        assert_eq!(stats.kv_cache.prefix_hits, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn identical_prompts_share_prefix_cache_blocks() {
        let dir = model_dir("prefix");
        let mut engine = small_engine(&dir, 32);
        let prompt = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        let id_a = engine
            .submit_tokens(prompt.clone(), 2, 0, SamplingParams::greedy())
            .unwrap();
        let id_b = engine
            .submit_tokens(prompt.clone(), 2, 0, SamplingParams::greedy())
            .unwrap();
        let mut out_a = Vec::new();
        let mut out_b = Vec::new();
        let mut finished = 0;
        for _ in 0..12 {
            for event in engine.step().unwrap() {
                match event {
                    GenerationEvent::Token { id, token } if id == id_a => out_a.push(token),
                    GenerationEvent::Token { id, token } if id == id_b => out_b.push(token),
                    GenerationEvent::Finished { id, .. } if id == id_a || id == id_b => {
                        finished += 1
                    }
                    _ => {}
                }
            }
            if finished == 2 {
                break;
            }
        }
        assert_eq!(finished, 2);
        assert_eq!(out_a, out_b);
        assert!(engine.stats().kv_cache.prefix_hits > 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn chunked_prefill_matches_single_chunk_output() {
        let dir = model_dir("chunked");
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut single = LlmEngine::from_model_dir(
            &dir,
            EngineConfig {
                max_batch_tokens: 64,
                max_num_seqs: 4,
                chunked_prefill_tokens: 64,
                max_waiting: 8,
                kv_block_size: 4,
                kv_blocks: 32,
                quantize_q8: false,
                quantize_q4: false,
                threads: 0,
                repeat_penalty: 1.0,
            },
        )
        .unwrap();
        let expected = single
            .generate_tokens(prompt.clone(), 3, SamplingParams::greedy())
            .unwrap();
        let mut chunked = LlmEngine::from_model_dir(
            &dir,
            EngineConfig {
                max_batch_tokens: 4,
                max_num_seqs: 4,
                chunked_prefill_tokens: 3,
                max_waiting: 8,
                kv_block_size: 4,
                kv_blocks: 32,
                quantize_q8: false,
                quantize_q4: false,
                threads: 0,
                repeat_penalty: 1.0,
            },
        )
        .unwrap();
        let id = chunked
            .submit_tokens(prompt, 3, 0, SamplingParams::greedy())
            .unwrap();
        let mut chunks = 0usize;
        let mut tokens = Vec::new();
        let mut finished_reason = None;
        for _ in 0..20 {
            let events = chunked.step().unwrap();
            let mut done = false;
            for event in events {
                match event {
                    GenerationEvent::PrefillChunk { id: cid, .. } if cid == id => chunks += 1,
                    GenerationEvent::Token { id: tid, token } if tid == id => tokens.push(token),
                    GenerationEvent::Finished { id: fid, reason, .. } if fid == id => {
                        finished_reason = Some(reason);
                        done = true;
                    }
                    _ => {}
                }
            }
            if done {
                break;
            }
        }
        assert!(chunks >= 3, "chunks={chunks}");
        assert_eq!(finished_reason, Some(FinishReason::Length));
        assert_eq!(tokens, expected.tokens);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn streaming_callback_and_cancellation() {
        let dir = model_dir("cancel");
        let mut engine = small_engine(&dir, 16);
        let mut streamed = Vec::new();
        let output = engine
            .generate_text_streaming(
                "abc",
                3,
                SamplingParams::greedy(),
                None,
                Some(&mut |token| streamed.push(token)),
            )
            .unwrap();
        assert_eq!(streamed, output.tokens);
        assert_eq!(output.tokens.len(), 3);

        let cancel = AtomicBool::new(false);
        let mut count = 0usize;
        let mut callback = |_token: u32| {
            count += 1;
            cancel.store(true, Ordering::Relaxed);
        };
        let cancelled = engine
            .generate_text_streaming(
                "abc",
                10,
                SamplingParams::greedy(),
                Some(&cancel),
                Some(&mut callback),
            )
            .unwrap();
        assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
        assert_eq!(cancelled.tokens.len(), count);
        assert!(cancelled.tokens.len() < 10);
        assert_eq!(engine.stats().running_sequences, 0);
        // Engine remains usable after cancellation.
        let after = engine
            .generate_text("xyz", 2, SamplingParams::greedy())
            .unwrap();
        assert_eq!(after.tokens.len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn admission_control_and_validation_in_engine() {
        let dir = model_dir("admission");
        // 2 blocks of size 4: one sequence with prompt len 4 + 4 new tokens needs 2 blocks.
        let mut engine = small_engine(&dir, 2);
        let id1 = engine
            .submit_tokens(vec![1, 2, 3, 4], 4, 0, SamplingParams::greedy())
            .unwrap();
        let id2 = engine
            .submit_tokens(vec![5, 6, 7, 8], 4, 0, SamplingParams::greedy())
            .unwrap();
        let batch = engine.step().unwrap();
        let first_tokens: Vec<_> = batch
            .iter()
            .filter_map(|event| match event {
                GenerationEvent::Token { id, token } => Some((*id, *token)),
                _ => None,
            })
            .collect();
        assert_eq!(first_tokens.len(), 1);
        assert_eq!(first_tokens[0].0, id1);
        // Second request waits for memory; finish first then it is admitted.
        let mut finished_first = false;
        for _ in 0..8 {
            let events = engine.step().unwrap();
            if events
                .iter()
                .any(|event| matches!(event, GenerationEvent::Finished { id, .. } if *id == id1))
            {
                finished_first = true;
            }
            if finished_first
                && events
                    .iter()
                    .any(|event| matches!(event, GenerationEvent::Finished { id, .. } if *id == id2))
            {
                break;
            }
        }
        assert!(finished_first);
        assert_eq!(engine.stats().finished_sequences, 2);
        assert!(engine
            .submit_tokens(vec![], 1, 0, SamplingParams::greedy())
            .is_err());
        assert!(engine
            .submit_tokens(vec![1], 1, 0, SamplingParams::default())
            .is_ok());
        assert!(engine.submit_tokens(vec![1000], 1, 0, SamplingParams::default()).is_err());
        assert!(engine.submit_text("a", 1, 0, SamplingParams::default()).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn q8_engine_runs_and_reports_stats() {
        let dir = model_dir("q8engine");
        let mut engine = LlmEngine::from_model_dir(
            &dir,
            EngineConfig {
                max_batch_tokens: 16,
                max_num_seqs: 2,
                chunked_prefill_tokens: 16,
                max_waiting: 4,
                kv_block_size: 4,
                kv_blocks: 8,
                quantize_q8: true,
                quantize_q4: false,
                threads: 0,
                repeat_penalty: 1.0,
            },
        )
        .unwrap();
        assert!(engine.stats().quantized);
        let out = engine
            .generate_text("ab", 2, SamplingParams::greedy())
            .unwrap();
        assert_eq!(out.tokens.len(), 2);
        let json = engine.stats().to_json().to_string_compact();
        assert!(json.contains("prefix_hits"));
        assert!(json.contains("kv_cache"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn q4_engine_with_threads_and_repeat_penalty_runs() {
        let dir = model_dir("q4engine");
        let mut config = EngineConfig::default();
        config.max_batch_tokens = 16;
        config.max_num_seqs = 2;
        config.chunked_prefill_tokens = 16;
        config.max_waiting = 4;
        config.kv_block_size = 4;
        config.kv_blocks = 8;
        config.quantize_q4 = true;
        config.threads = 2;
        config.repeat_penalty = 1.1;
        let mut engine = LlmEngine::from_model_dir(&dir, config.clone()).unwrap();
        assert!(engine.stats().quantized);
        assert_eq!(engine.stats().quantization, "q4_block64");
        assert_eq!(engine.stats().threads, 2);
        let out = engine
            .generate_text("ab", 3, SamplingParams::greedy())
            .unwrap();
        assert_eq!(out.tokens.len(), 3);
        assert!(out.tokens.iter().all(|token| *token < 256));
        let mut invalid = config;
        invalid.repeat_penalty = 0.0;
        assert!(LlmEngine::from_model_dir(&dir, invalid).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn auxiliary_transformer_helpers_are_exercised() {
        let config = test_config();
        let mut cache = cache_for(&config, 4);
        cache.reserve_sequence(1, &[1, 2], 6).unwrap();
        assert!(cache.write_kv_at(1, 0, 0, &[0.0; 8], &[0.0; 8]).is_ok());
        let dir = model_dir("helpers");
        let (model, _) = load_model_directory(&dir, false).unwrap();
        let error = model.forward_tokens(&mut cache, 1, &[999], 0).unwrap_err();
        assert_eq!(error.kind(), "invalid_argument");
        std::fs::remove_dir_all(&dir).ok();
    }
}
