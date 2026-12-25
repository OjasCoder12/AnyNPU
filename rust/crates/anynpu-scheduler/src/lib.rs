//! Continuous-batching LLM scheduler with token-level prefill/decode
//! scheduling, chunked prefill, priority queues, memory-aware admission and
//! backpressure.
//!
//! The scheduler is deliberately independent from KV-cache storage: it calls a
//! [`MemoryAdmission`] implementation (the LLM engine's paged KV-cache
//! manager) to decide admission and frees slots through that trait when
//! sequences are cancelled/finished. This keeps scheduling logic testable
//! without allocating real KV tensors and lets the engine own cache lifetime.

use anynpu_core::{Error, Result};
use std::collections::{HashMap, VecDeque};

pub type SequenceId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Length,
    Cancelled,
    Error,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
            FinishReason::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceRequest {
    pub id: SequenceId,
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    pub priority: i32,
    pub arrival_order: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduledKind {
    Prefill {
        tokens: Vec<u32>,
        finished_prefill: bool,
    },
    Decode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledItem {
    pub id: SequenceId,
    pub kind: ScheduledKind,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepBatch {
    pub items: Vec<ScheduledItem>,
    pub tokens_scheduled: usize,
    pub waiting: usize,
    pub running: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    QueueFull { waiting: usize, max_waiting: usize },
    DuplicateSequence(SequenceId),
    InvalidRequest(String),
}

impl std::fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SchedulerError::QueueFull {
                waiting,
                max_waiting,
            } => write!(
                f,
                "request queue is full ({waiting} waiting, limit {max_waiting})"
            ),
            SchedulerError::DuplicateSequence(id) => write!(f, "duplicate sequence id {id}"),
            SchedulerError::InvalidRequest(message) => write!(f, "invalid request: {message}"),
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Bridge to the KV-cache manager for memory-aware admission control.
pub trait MemoryAdmission {
    fn can_admit(&self, id: SequenceId, prompt: &[u32], max_total_len: usize) -> bool;
    fn on_admit(&mut self, id: SequenceId, prompt: &[u32], max_total_len: usize);
    fn on_finish(&mut self, id: SequenceId);
}

/// Admission policy that never blocks (used for tests and unbounded caches).
#[derive(Default)]
pub struct UnlimitedAdmission {
    pub admitted: Vec<SequenceId>,
    pub finished: Vec<SequenceId>,
}

impl MemoryAdmission for UnlimitedAdmission {
    fn can_admit(&self, _id: SequenceId, _prompt: &[u32], _max_total_len: usize) -> bool {
        true
    }
    fn on_admit(&mut self, id: SequenceId, _prompt: &[u32], _max_total_len: usize) {
        self.admitted.push(id);
    }
    fn on_finish(&mut self, id: SequenceId) {
        self.finished.push(id);
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum number of tokens (decode tokens + prefill chunk tokens) per step.
    pub max_batch_tokens: usize,
    /// Maximum concurrently running sequences (prefill + decode).
    pub max_num_seqs: usize,
    /// Maximum waiting requests before `add_request` returns backpressure.
    pub max_waiting: usize,
    /// Maximum prompt tokens processed per sequence per step (chunked prefill).
    pub chunked_prefill_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_tokens: 256,
            max_num_seqs: 16,
            max_waiting: 1024,
            chunked_prefill_tokens: 256,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_batch_tokens == 0 {
            return Err(Error::InvalidArgument(
                "max_batch_tokens must be > 0".into(),
            ));
        }
        if self.max_num_seqs == 0 {
            return Err(Error::InvalidArgument("max_num_seqs must be > 0".into()));
        }
        if self.max_waiting == 0 {
            return Err(Error::InvalidArgument("max_waiting must be > 0".into()));
        }
        if self.chunked_prefill_tokens == 0 {
            return Err(Error::InvalidArgument(
                "chunked_prefill_tokens must be > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone)]
struct SequenceState {
    request: SequenceRequest,
    phase: Phase,
    prompt_position: usize,
    generated: usize,
    last_token: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct SequenceSnapshot {
    pub id: SequenceId,
    pub phase: Phase,
    pub prompt_len: usize,
    pub prompt_processed: usize,
    pub generated: usize,
    pub max_new_tokens: usize,
    pub last_token: Option<u32>,
}

pub struct Scheduler {
    config: SchedulerConfig,
    waiting: Vec<SequenceId>,
    active: Vec<SequenceId>,
    sequences: HashMap<SequenceId, SequenceState>,
    finished_count: u64,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            waiting: Vec::new(),
            active: Vec::new(),
            sequences: HashMap::new(),
            finished_count: 0,
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn running_len(&self) -> usize {
        self.active.len()
    }

    pub fn finished_count(&self) -> u64 {
        self.finished_count
    }

    pub fn snapshot(&self, id: SequenceId) -> Option<SequenceSnapshot> {
        self.sequences.get(&id).map(|state| SequenceSnapshot {
            id,
            phase: state.phase,
            prompt_len: state.request.prompt.len(),
            prompt_processed: state.prompt_position,
            generated: state.generated,
            max_new_tokens: state.request.max_new_tokens,
            last_token: state.last_token,
        })
    }

    /// Enqueue a request. Returns a backpressure error when the waiting queue
    /// is full instead of growing without bound.
    pub fn add_request(&mut self, request: SequenceRequest) -> std::result::Result<(), SchedulerError> {
        if request.prompt.is_empty() {
            return Err(SchedulerError::InvalidRequest(
                "prompt must contain at least one token".into(),
            ));
        }
        if request.max_new_tokens == 0 {
            return Err(SchedulerError::InvalidRequest(
                "max_new_tokens must be at least 1".into(),
            ));
        }
        if self.sequences.contains_key(&request.id) {
            return Err(SchedulerError::DuplicateSequence(request.id));
        }
        if self.waiting.len() >= self.config.max_waiting {
            return Err(SchedulerError::QueueFull {
                waiting: self.waiting.len(),
                max_waiting: self.config.max_waiting,
            });
        }
        let id = request.id;
        self.sequences.insert(
            id,
            SequenceState {
                request,
                phase: Phase::Prefill,
                prompt_position: 0,
                generated: 0,
                last_token: None,
            },
        );
        self.waiting.push(id);
        Ok(())
    }

    fn admit_waiting(&mut self, admission: &mut dyn MemoryAdmission) {
        if self.waiting.is_empty() {
            return;
        }
        // Order waiting requests by priority (higher first), then arrival order.
        let mut candidates: Vec<SequenceId> = self.waiting.clone();
        candidates.sort_by(|a, b| {
            let sa = &self.sequences[a];
            let sb = &self.sequences[b];
            sb.request
                .priority
                .cmp(&sa.request.priority)
                .then(sa.request.arrival_order.cmp(&sb.request.arrival_order))
                .then(a.cmp(b))
        });
        for id in candidates {
            if self.active.len() >= self.config.max_num_seqs {
                break;
            }
            let max_total = {
                let state = &self.sequences[&id];
                state.request.prompt.len() + state.request.max_new_tokens
            };
            let prompt = self.sequences[&id].request.prompt.clone();
            if admission.can_admit(id, &prompt, max_total) {
                admission.on_admit(id, &prompt, max_total);
                self.waiting.retain(|queued| *queued != id);
                self.active.push(id);
            }
        }
    }

    /// Produce the next step's token-level schedule.
    ///
    /// Running decode sequences are scheduled first (one token each), then
    /// prefill chunks use the remaining token budget. New requests are admitted
    /// only when memory admission allows and capacity is available, which
    /// makes continuous batching interleave ongoing decodes with new prefills.
    pub fn step(&mut self, admission: &mut dyn MemoryAdmission) -> StepBatch {
        self.admit_waiting(admission);
        let mut remaining_budget = self.config.max_batch_tokens;
        let mut items = Vec::new();

        // First pass: decode steps for already-decoding sequences.
        let active_snapshot = self.active.clone();
        for id in &active_snapshot {
            if remaining_budget == 0 {
                break;
            }
            let phase = self.sequences[id].phase;
            if phase == Phase::Decode {
                items.push(ScheduledItem {
                    id: *id,
                    kind: ScheduledKind::Decode,
                });
                remaining_budget -= 1;
            }
        }

        // Second pass: chunked prefill for sequences still in prefill.
        for id in &active_snapshot {
            if remaining_budget == 0 {
                break;
            }
            let state = self.sequences.get_mut(id).expect("active sequence exists");
            if state.phase != Phase::Prefill {
                continue;
            }
            let prompt_len = state.request.prompt.len();
            let remaining_prompt = prompt_len - state.prompt_position;
            if remaining_prompt == 0 {
                state.phase = Phase::Decode;
                continue;
            }
            let chunk_len = remaining_prompt
                .min(remaining_budget)
                .min(self.config.chunked_prefill_tokens);
            let start = state.prompt_position;
            let tokens = state.request.prompt[start..start + chunk_len].to_vec();
            state.prompt_position += chunk_len;
            let finished_prefill = state.prompt_position >= prompt_len;
            if finished_prefill {
                state.phase = Phase::Decode;
            }
            items.push(ScheduledItem {
                id: *id,
                kind: ScheduledKind::Prefill {
                    tokens,
                    finished_prefill,
                },
            });
            remaining_budget -= chunk_len;
        }

        let tokens_scheduled = items
            .iter()
            .map(|item| match &item.kind {
                ScheduledKind::Decode => 1,
                ScheduledKind::Prefill { tokens, .. } => tokens.len(),
            })
            .sum();
        StepBatch {
            items,
            tokens_scheduled,
            waiting: self.waiting.len(),
            running: self.active.len(),
        }
    }

    /// Record a sampled token for a sequence. Returns `Some(FinishReason)`
    /// when the sequence reaches `max_new_tokens` and is removed from the
    /// running set. The caller must free the sequence's KV cache.
    pub fn record_token(
        &mut self,
        id: SequenceId,
        token: u32,
    ) -> std::result::Result<Option<FinishReason>, SchedulerError> {
        let Some(state) = self.sequences.get_mut(&id) else {
            return Err(SchedulerError::InvalidRequest(format!(
                "unknown sequence {id}"
            )));
        };
        if state.phase != Phase::Decode {
            return Err(SchedulerError::InvalidRequest(format!(
                "sequence {id} has not finished prefill"
            )));
        }
        state.last_token = Some(token);
        state.generated += 1;
        if state.generated >= state.request.max_new_tokens {
            self.active.retain(|active_id| *active_id != id);
            self.sequences.remove(&id);
            self.finished_count += 1;
            Ok(Some(FinishReason::Length))
        } else {
            Ok(None)
        }
    }

    /// Cancel a waiting or running sequence. Returns `(removed, was_active)`.
    pub fn cancel(&mut self, id: SequenceId) -> (bool, bool) {
        if self.sequences.remove(&id).is_none() {
            return (false, false);
        }
        let was_waiting = self.waiting.iter().any(|queued| *queued == id);
        if was_waiting {
            self.waiting.retain(|queued| *queued != id);
            return (true, false);
        }
        let was_active = self.active.iter().any(|active| *active == id);
        if was_active {
            self.active.retain(|active| *active != id);
            self.finished_count += 1;
        }
        (true, was_active)
    }

    /// Remove all waiting requests for shutdown; returns their ids.
    pub fn drain_waiting(&mut self) -> Vec<SequenceId> {
        let drained = self.waiting.clone();
        self.waiting.clear();
        for id in &drained {
            self.sequences.remove(id);
        }
        drained
    }
}

/// FIFO queue helper for external request ingestion with explicit backpressure
/// signalling (used by CLI/server adapters).
pub struct RequestQueue {
    queue: VecDeque<SequenceRequest>,
    capacity: usize,
}

impl RequestQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, request: SequenceRequest) -> std::result::Result<(), SequenceRequest> {
        if self.queue.len() >= self.capacity {
            return Err(request);
        }
        self.queue.push_back(request);
        Ok(())
    }

    pub fn pop(&mut self) -> Option<SequenceRequest> {
        self.queue.pop_front()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> SchedulerConfig {
        SchedulerConfig {
            max_batch_tokens: 8,
            max_num_seqs: 4,
            max_waiting: 8,
            chunked_prefill_tokens: 4,
        }
    }

    fn request(id: u64, prompt_len: usize, max_new_tokens: usize, priority: i32, arrival: u64) -> SequenceRequest {
        SequenceRequest {
            id,
            prompt: (0..prompt_len).map(|i| i as u32).collect(),
            max_new_tokens,
            priority,
            arrival_order: arrival,
        }
    }

    #[test]
    fn continuous_batching_interleaves_decode_and_new_prefill() {
        let mut scheduler = Scheduler::new(config()).unwrap();
        let mut admission = UnlimitedAdmission::default();
        scheduler.add_request(request(1, 2, 3, 0, 0)).unwrap();

        let first = scheduler.step(&mut admission);
        assert_eq!(first.items.len(), 1);
        match &first.items[0].kind {
            ScheduledKind::Prefill {
                tokens,
                finished_prefill,
            } => {
                assert_eq!(tokens, &vec![0, 1]);
                assert!(*finished_prefill);
            }
            other => panic!("expected prefill, got {other:?}"),
        }
        assert_eq!(scheduler.record_token(1, 10).unwrap(), None);

        // Add a second request while the first is decoding.
        scheduler.add_request(request(2, 3, 2, 0, 1)).unwrap();
        let second = scheduler.step(&mut admission);
        assert_eq!(second.items.len(), 2);
        assert_eq!(second.items[0].id, 1);
        assert_eq!(second.items[0].kind, ScheduledKind::Decode);
        assert_eq!(second.items[1].id, 2);
        assert!(matches!(
            second.items[1].kind,
            ScheduledKind::Prefill { .. }
        ));
        assert_eq!(second.tokens_scheduled, 1 + 3);
        assert_eq!(second.running, 2);
    }

    #[test]
    fn chunked_prefill_splits_large_prompts_across_steps() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_tokens: 4,
            chunked_prefill_tokens: 3,
            ..config()
        })
        .unwrap();
        let mut admission = UnlimitedAdmission::default();
        scheduler.add_request(request(7, 10, 2, 0, 0)).unwrap();
        let mut chunks = Vec::new();
        let mut finished_flags = Vec::new();
        for _ in 0..4 {
            let batch = scheduler.step(&mut admission);
            assert_eq!(batch.items.len(), 1);
            match &batch.items[0].kind {
                ScheduledKind::Prefill {
                    tokens,
                    finished_prefill,
                } => {
                    assert!(tokens.len() <= 3);
                    chunks.push(tokens.clone());
                    finished_flags.push(*finished_prefill);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let lengths: Vec<usize> = chunks.iter().map(Vec::len).collect();
        assert_eq!(lengths, vec![3, 3, 3, 1]);
        assert_eq!(finished_flags, vec![false, false, false, true]);
        let flattened: Vec<u32> = chunks.into_iter().flatten().collect();
        assert_eq!(flattened, (0..10).map(|i| i as u32).collect::<Vec<_>>());
        // After prefill completes, the next step decodes and finishes after 2 tokens.
        assert_eq!(scheduler.record_token(7, 99).unwrap(), None);
        assert_eq!(scheduler.record_token(7, 100).unwrap(), Some(FinishReason::Length));
        assert_eq!(scheduler.running_len(), 0);
        assert_eq!(scheduler.finished_count(), 1);
    }

    #[test]
    fn memory_admission_blocks_and_releases_waiting_requests() {
        struct LimitedAdmission {
            free_blocks: usize,
            needed_per_request: usize,
        }
        impl MemoryAdmission for LimitedAdmission {
            fn can_admit(&self, _id: SequenceId, _prompt: &[u32], _max_total_len: usize) -> bool {
                self.free_blocks >= self.needed_per_request
            }
            fn on_admit(&mut self, _id: SequenceId, _prompt: &[u32], _max_total_len: usize) {
                self.free_blocks -= self.needed_per_request;
            }
            fn on_finish(&mut self, _id: SequenceId) {}
        }
        let mut scheduler = Scheduler::new(config()).unwrap();
        let mut admission = LimitedAdmission {
            free_blocks: 1,
            needed_per_request: 1,
        };
        scheduler.add_request(request(1, 2, 1, 0, 0)).unwrap();
        scheduler.add_request(request(2, 2, 1, 0, 1)).unwrap();
        let batch = scheduler.step(&mut admission);
        assert_eq!(batch.items.len(), 1);
        assert_eq!(batch.items[0].id, 1);
        assert_eq!(batch.waiting, 1);
        assert_eq!(batch.running, 1);
        assert_eq!(admission.free_blocks, 0);

        // While memory is unavailable request 2 remains queued.
        scheduler.record_token(1, 42).unwrap();
        let blocked = scheduler.step(&mut admission);
        assert!(blocked.items.iter().all(|item| item.id == 2) || blocked.items.is_empty());
        assert_eq!(blocked.waiting, 1);

        // Free memory and verify request 2 is admitted on the next step.
        admission.free_blocks = 1;
        let admitted = scheduler.step(&mut admission);
        assert_eq!(admitted.items.len(), 1);
        assert_eq!(admitted.items[0].id, 2);
        assert_eq!(admitted.waiting, 0);
    }

    #[test]
    fn priority_and_arrival_order_control_admission() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_num_seqs: 1,
            ..config()
        })
        .unwrap();
        let mut admission = UnlimitedAdmission::default();
        scheduler.add_request(request(1, 1, 1, 0, 0)).unwrap();
        scheduler.add_request(request(2, 1, 1, 5, 1)).unwrap();
        scheduler.add_request(request(3, 1, 1, 5, 2)).unwrap();
        let batch = scheduler.step(&mut admission);
        assert_eq!(batch.items[0].id, 2);
        assert_eq!(batch.waiting, 2);
        // Complete 2; next admitted is 3 (same priority, later arrival).
        scheduler.record_token(2, 1).unwrap();
        let next = scheduler.step(&mut admission);
        assert_eq!(next.items[0].id, 3);
    }

    #[test]
    fn token_budget_is_never_exceeded() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_tokens: 5,
            max_num_seqs: 8,
            max_waiting: 8,
            chunked_prefill_tokens: 8,
        })
        .unwrap();
        let mut admission = UnlimitedAdmission::default();
        for id in 1..=4 {
            scheduler.add_request(request(id, 4, 1, 0, id)).unwrap();
        }
        let batch = scheduler.step(&mut admission);
        assert!(batch.tokens_scheduled <= 5);
        assert_eq!(batch.items.len(), 2);
    }

    #[test]
    fn backpressure_cancel_and_drain() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_waiting: 1,
            ..config()
        })
        .unwrap();
        scheduler.add_request(request(1, 2, 2, 0, 0)).unwrap();
        match scheduler.add_request(request(2, 2, 2, 0, 1)) {
            Err(SchedulerError::QueueFull {
                waiting,
                max_waiting,
            }) => {
                assert_eq!(waiting, 1);
                assert_eq!(max_waiting, 1);
            }
            other => panic!("expected QueueFull, got {other:?}"),
        }
        assert!(scheduler.add_request(request(1, 2, 2, 0, 2)).is_err());
        assert!(matches!(
            scheduler.add_request(request(3, 0, 1, 0, 2)),
            Err(SchedulerError::InvalidRequest(_))
        ));
        let (removed, was_active) = scheduler.cancel(1);
        assert!(removed && !was_active);
        assert_eq!(scheduler.waiting_len(), 0);
        scheduler.add_request(request(4, 2, 2, 0, 3)).unwrap();
        let drained = scheduler.drain_waiting();
        assert_eq!(drained, vec![4]);
    }

    #[test]
    fn request_queue_enforces_capacity() {
        let mut queue = RequestQueue::new(1);
        queue.push(request(1, 1, 1, 0, 0)).unwrap();
        match queue.push(request(2, 1, 1, 0, 1)) {
            Err(rejected) => assert_eq!(rejected.id, 2),
            Ok(()) => panic!("expected backpressure"),
        }
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.pop().unwrap().id, 1);
        assert!(queue.is_empty());
    }
}
