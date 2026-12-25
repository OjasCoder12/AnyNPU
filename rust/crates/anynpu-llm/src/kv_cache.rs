//! Paged KV-cache manager with reference-counted blocks and prefix caching.
//!
//! - Fixed-size physical blocks are allocated from a bounded pool.
//! - Each sequence has a logical-to-physical block table.
//! - Full prompt blocks are content-addressed by a parent hash chain, so
//!   identical prompt prefixes share physical blocks via reference counting
//!   (copy-on-write is unnecessary because prompt KV content is read-only).
//! - Blocks return to the pool when their last referencing sequence finishes;
//!   KV storage is released immediately so memory reclamation is observable.
//! - Admission control reserves blocks for the worst-case sequence length
//!   (`prompt + max_new_tokens`) before execution, so decode cannot fail
//!   midway from a full cache; callers check `can_admit` from the scheduler.

use anynpu_core::{Error, Json, Result};
use anynpu_scheduler::{MemoryAdmission, SequenceId};
use std::collections::{BTreeMap, HashMap, VecDeque};

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn fnv_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn block_hash(parent: u64, tokens: &[u32]) -> u64 {
    let mut hash = fnv_update(parent, b"blk");
    for token in tokens {
        hash = fnv_update(hash, &token.to_le_bytes());
    }
    hash
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCacheConfig {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub num_blocks: usize,
}

impl KvCacheConfig {
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.block_size == 0
            || self.num_blocks == 0
        {
            return Err(Error::InvalidArgument(
                "KV cache dimensions, block size and block count must be > 0".into(),
            ));
        }
        Ok(())
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn floats_per_block(&self) -> usize {
        self.num_layers * 2 * self.block_size * self.kv_dim()
    }

    pub fn bytes_per_block(&self) -> usize {
        self.floats_per_block() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone)]
struct PhysicalBlock {
    /// Per-layer K then V layout:
    /// `[layer][0=K,1=V][slot][kv_head * head_dim]`.
    kv: Vec<f32>,
    parent_hash: u64,
    tokens: Vec<u32>,
    cached: bool,
    refcount: usize,
}

impl PhysicalBlock {
    fn empty() -> Self {
        Self {
            kv: Vec::new(),
            parent_hash: 0,
            tokens: Vec::new(),
            cached: false,
            refcount: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SequenceKv {
    pub block_table: Vec<usize>,
    pub prompt_len: usize,
    pub reserved_tokens: usize,
    pub filled_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KvCacheStats {
    pub total_blocks: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
    pub shared_blocks: usize,
    pub prefix_cached_blocks: usize,
    pub prefix_hits: u64,
    pub sequences: usize,
    pub block_size: usize,
    pub reserved_tokens: usize,
    pub filled_tokens: usize,
    pub reserved_slack_ratio: f64,
    pub block_utilization_percent: f64,
    /// Uniform fixed-size blocks have no external fragmentation by construction.
    pub external_fragmentation_ratio: f64,
    pub allocated_bytes: usize,
    pub capacity_bytes: usize,
}

impl KvCacheStats {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("total_blocks".into(), self.total_blocks.into());
        map.insert("used_blocks".into(), self.used_blocks.into());
        map.insert("free_blocks".into(), self.free_blocks.into());
        map.insert("shared_blocks".into(), self.shared_blocks.into());
        map.insert(
            "prefix_cached_blocks".into(),
            self.prefix_cached_blocks.into(),
        );
        map.insert("prefix_hits".into(), self.prefix_hits.into());
        map.insert("sequences".into(), self.sequences.into());
        map.insert("block_size".into(), self.block_size.into());
        map.insert("reserved_tokens".into(), self.reserved_tokens.into());
        map.insert("filled_tokens".into(), self.filled_tokens.into());
        map.insert("reserved_slack_ratio".into(), self.reserved_slack_ratio.into());
        map.insert(
            "block_utilization_percent".into(),
            self.block_utilization_percent.into(),
        );
        map.insert(
            "external_fragmentation_ratio".into(),
            self.external_fragmentation_ratio.into(),
        );
        map.insert("allocated_bytes".into(), self.allocated_bytes.into());
        map.insert("capacity_bytes".into(), self.capacity_bytes.into());
        Json::Object(map)
    }
}

pub struct KvCacheManager {
    config: KvCacheConfig,
    blocks: Vec<PhysicalBlock>,
    free_blocks: VecDeque<usize>,
    prefix_table: HashMap<u64, usize>,
    sequences: HashMap<SequenceId, SequenceKv>,
    prefix_hits: u64,
    prefix_misses: u64,
}

impl KvCacheManager {
    pub fn new(config: KvCacheConfig) -> Result<Self> {
        config.validate()?;
        let mut blocks = Vec::with_capacity(config.num_blocks);
        let mut free_blocks = VecDeque::with_capacity(config.num_blocks);
        for index in 0..config.num_blocks {
            blocks.push(PhysicalBlock::empty());
            free_blocks.push_back(index);
        }
        Ok(Self {
            config,
            blocks,
            free_blocks,
            prefix_table: HashMap::new(),
            sequences: HashMap::new(),
            prefix_hits: 0,
            prefix_misses: 0,
        })
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    fn total_blocks_for(&self, max_total_len: usize) -> usize {
        max_total_len.div_ceil(self.config.block_size)
    }

    fn prefix_reuse_count(&self, prompt: &[u32], total_blocks: usize) -> usize {
        let full_blocks = (prompt.len() / self.config.block_size).min(total_blocks);
        let mut parent = FNV_OFFSET;
        let mut reused = 0usize;
        for block_index in 0..full_blocks {
            let start = block_index * self.config.block_size;
            let chunk = &prompt[start..start + self.config.block_size];
            let hash = block_hash(parent, chunk);
            match self.prefix_table.get(&hash) {
                Some(block_id) => {
                    let block = &self.blocks[*block_id];
                    if block.refcount > 0 && block.cached && block.tokens == chunk && block.parent_hash == parent {
                        reused += 1;
                        parent = hash;
                    } else {
                        break;
                    }
                }
                None => break,
            }
        }
        reused
    }

    /// Check whether enough free blocks exist to admit a sequence with the
    /// given prompt and worst-case total length (`prompt + max_new_tokens`),
    /// taking reusable prefix blocks into account.
    pub fn can_admit(&self, prompt: &[u32], max_total_len: usize) -> bool {
        if prompt.is_empty() || max_total_len < prompt.len() || max_total_len == 0 {
            return false;
        }
        let total_blocks = self.total_blocks_for(max_total_len);
        if total_blocks > self.blocks.len() {
            return false;
        }
        let reused = self.prefix_reuse_count(prompt, total_blocks);
        let needed_new = total_blocks.saturating_sub(reused);
        needed_new <= self.free_blocks.len()
    }

    fn allocate_block(&mut self) -> Result<usize> {
        let block_id = self
            .free_blocks
            .pop_front()
            .ok_or_else(|| Error::Execution("KV cache has no free blocks".into()))?;
        let block = &mut self.blocks[block_id];
        let needed = self.config.floats_per_block();
        if block.kv.len() != needed {
            block.kv = vec![0.0f32; needed];
        }
        block.parent_hash = 0;
        block.tokens.clear();
        block.cached = false;
        block.refcount = 1;
        Ok(block_id)
    }

    /// Reserve blocks for the full worst-case sequence length. Fails without
    /// side effects when admission control says there is not enough memory.
    pub fn reserve_sequence(
        &mut self,
        id: SequenceId,
        prompt: &[u32],
        max_total_len: usize,
    ) -> Result<()> {
        if self.sequences.contains_key(&id) {
            return Err(Error::InvalidArgument(format!(
                "sequence {id} already has a KV cache reservation"
            )));
        }
        if prompt.is_empty() || max_total_len < prompt.len() {
            return Err(Error::InvalidArgument(format!(
                "sequence {id}: max_total_len {max_total_len} must be >= prompt length {}",
                prompt.len()
            )));
        }
        if !self.can_admit(prompt, max_total_len) {
            return Err(Error::OutOfMemory {
                requested: self.total_blocks_for(max_total_len) * self.config.bytes_per_block(),
                available: self.free_blocks.len() * self.config.bytes_per_block(),
            });
        }
        let total_blocks = self.total_blocks_for(max_total_len);
        let block_size = self.config.block_size;
        let full_prompt_blocks = prompt.len() / block_size;
        let mut block_table = Vec::with_capacity(total_blocks);
        let mut parent = FNV_OFFSET;
        for block_index in 0..total_blocks {
            if block_index < full_prompt_blocks {
                let start = block_index * block_size;
                let chunk = prompt[start..start + block_size].to_vec();
                let hash = block_hash(parent, &chunk);
                let existing = self.prefix_table.get(&hash).copied().filter(|block_id| {
                    let block = &self.blocks[*block_id];
                    block.refcount > 0 && block.cached && block.tokens == chunk && block.parent_hash == parent
                });
                if let Some(block_id) = existing {
                    self.blocks[block_id].refcount += 1;
                    self.prefix_hits += 1;
                    block_table.push(block_id);
                } else {
                    self.prefix_misses += 1;
                    let block_id = self.allocate_block()?;
                    let block = &mut self.blocks[block_id];
                    block.parent_hash = parent;
                    block.tokens = chunk;
                    block.cached = true;
                    self.prefix_table.insert(hash, block_id);
                    block_table.push(block_id);
                }
                parent = hash;
            } else {
                let block_id = self.allocate_block()?;
                block_table.push(block_id);
            }
        }
        self.sequences.insert(
            id,
            SequenceKv {
                block_table,
                prompt_len: prompt.len(),
                reserved_tokens: max_total_len,
                filled_tokens: 0,
            },
        );
        Ok(())
    }

    /// Free all blocks referenced by a sequence. Shared blocks survive while
    /// other sequences still reference them; blocks whose refcount reaches zero
    /// release their KV storage immediately and return to the free list.
    pub fn free_sequence(&mut self, id: SequenceId) -> usize {
        let Some(sequence) = self.sequences.remove(&id) else {
            return 0;
        };
        let mut released = 0usize;
        for block_id in sequence.block_table {
            let block = &mut self.blocks[block_id];
            if block.refcount == 0 {
                continue;
            }
            block.refcount -= 1;
            if block.refcount == 0 {
                if block.cached {
                    let parent = block.parent_hash;
                    let tokens = block.tokens.clone();
                    let hash = block_hash(parent, &tokens);
                    if self.prefix_table.get(&hash) == Some(&block_id) {
                        self.prefix_table.remove(&hash);
                    }
                }
                block.kv.clear();
                block.kv.shrink_to_fit();
                block.tokens.clear();
                block.cached = false;
                block.parent_hash = 0;
                self.free_blocks.push_back(block_id);
                released += 1;
            }
        }
        released
    }

    fn locate(&self, id: SequenceId, layer: usize, position: usize) -> Result<(usize, usize)> {
        let sequence = self.sequences.get(&id).ok_or_else(|| {
            Error::NotFound(format!("no KV reservation for sequence {id}"))
        })?;
        if layer >= self.config.num_layers {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for {} layers",
                self.config.num_layers
            )));
        }
        if position >= sequence.reserved_tokens {
            return Err(Error::InvalidArgument(format!(
                "KV position {position} exceeds reserved length {} for sequence {id}",
                sequence.reserved_tokens
            )));
        }
        let block_index = position / self.config.block_size;
        let slot = position % self.config.block_size;
        let block_id = sequence.block_table[block_index];
        if self.blocks[block_id].refcount == 0 {
            return Err(Error::Execution(format!(
                "sequence {id} references released block {block_id}"
            )));
        }
        Ok((block_id, slot))
    }

    /// Write K/V vectors for one layer and token position.
    pub fn write_kv_at(
        &mut self,
        id: SequenceId,
        layer: usize,
        position: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        let kv_dim = self.config.kv_dim();
        if k.len() != kv_dim || v.len() != kv_dim {
            return Err(Error::InvalidArgument(format!(
                "KV vectors must have length {kv_dim}, got {} and {}",
                k.len(),
                v.len()
            )));
        }
        let (block_id, slot) = self.locate(id, layer, position)?;
        let block_size = self.config.block_size;
        let floats_per_block = self.config.floats_per_block();
        {
            let block = &mut self.blocks[block_id];
            if block.kv.len() != floats_per_block {
                return Err(Error::Execution(format!(
                    "block {block_id} has no allocated KV storage"
                )));
            }
            let layer_stride = 2 * block_size * kv_dim;
            let k_base = layer * layer_stride + slot * kv_dim;
            let v_base = layer * layer_stride + block_size * kv_dim + slot * kv_dim;
            block.kv[k_base..k_base + kv_dim].copy_from_slice(k);
            block.kv[v_base..v_base + kv_dim].copy_from_slice(v);
        }
        if let Some(sequence) = self.sequences.get_mut(&id) {
            sequence.filled_tokens = sequence.filled_tokens.max(position + 1);
            let block = &mut self.blocks[block_id];
            let _ = block;
        }
        Ok(())
    }

    /// Borrow the K and V slices for one layer/position from physical storage.
    pub fn kv_at(&self, id: SequenceId, layer: usize, position: usize) -> Result<(&[f32], &[f32])> {
        let (block_id, slot) = self.locate(id, layer, position)?;
        let block = &self.blocks[block_id];
        let kv_dim = self.config.kv_dim();
        let block_size = self.config.block_size;
        if block.kv.len() != self.config.floats_per_block() {
            return Err(Error::Execution(format!(
                "block {block_id} has no allocated KV storage"
            )));
        }
        let layer_stride = 2 * block_size * kv_dim;
        let k_base = layer * layer_stride + slot * kv_dim;
        let v_base = layer * layer_stride + block_size * kv_dim + slot * kv_dim;
        Ok((
            &block.kv[k_base..k_base + kv_dim],
            &block.kv[v_base..v_base + kv_dim],
        ))
    }

    /// Borrow the sequence's logical-to-physical block table. The table is
    /// fixed for the lifetime of a reservation, so callers may clone it once
    /// and use it for the whole decode/prefill step without repeated lookups.
    pub fn sequence_block_table(&self, id: SequenceId) -> Result<&[usize]> {
        self.sequences
            .get(&id)
            .map(|sequence| sequence.block_table.as_slice())
            .ok_or_else(|| Error::NotFound(format!("no KV reservation for sequence {id}")))
    }

    /// Borrow contiguous K and V slices for one layer inside a physical block.
    /// Each returned slice has length `block_size * kv_dim` laid out as
    /// `[slot][kv_head * head_dim]`.
    pub fn layer_block_slices(
        &self,
        block_id: usize,
        layer: usize,
    ) -> Result<(&[f32], &[f32])> {
        if block_id >= self.blocks.len() {
            return Err(Error::InvalidArgument(format!(
                "KV block {block_id} out of range for {} blocks",
                self.blocks.len()
            )));
        }
        if layer >= self.config.num_layers {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for {} layers",
                self.config.num_layers
            )));
        }
        let block = &self.blocks[block_id];
        if block.refcount == 0 || block.kv.len() != self.config.floats_per_block() {
            return Err(Error::Execution(format!(
                "block {block_id} has no allocated KV storage"
            )));
        }
        let span = self.config.block_size * self.config.kv_dim();
        let layer_stride = 2 * span;
        let k_start = layer * layer_stride;
        let v_start = k_start + span;
        Ok((
            &block.kv[k_start..k_start + span],
            &block.kv[v_start..v_start + span],
        ))
    }

    pub fn sequence_len(&self, id: SequenceId) -> Option<usize> {
        self.sequences.get(&id).map(|s| s.filled_tokens)
    }

    pub fn reservation(&self, id: SequenceId) -> Option<&SequenceKv> {
        self.sequences.get(&id)
    }

    pub fn stats(&self) -> KvCacheStats {
        let used_blocks = self
            .blocks
            .iter()
            .filter(|block| block.refcount > 0)
            .count();
        let shared_blocks = self
            .blocks
            .iter()
            .filter(|block| block.refcount > 1)
            .count();
        let prefix_cached_blocks = self
            .blocks
            .iter()
            .filter(|block| block.refcount > 0 && block.cached)
            .count();
        let allocated_bytes = self
            .blocks
            .iter()
            .filter(|block| !block.kv.is_empty())
            .count()
            * self.config.bytes_per_block();
        let reserved_tokens: usize = self
            .sequences
            .values()
            .map(|sequence| sequence.reserved_tokens)
            .sum();
        let filled_tokens: usize = self
            .sequences
            .values()
            .map(|sequence| sequence.filled_tokens.min(sequence.reserved_tokens))
            .sum();
        let reserved_slack_ratio = if reserved_tokens > 0 {
            (reserved_tokens - filled_tokens) as f64 / reserved_tokens as f64
        } else {
            0.0
        };
        let block_utilization_percent = if self.config.num_blocks > 0 {
            (used_blocks as f64 / self.config.num_blocks as f64) * 100.0
        } else {
            0.0
        };
        KvCacheStats {
            total_blocks: self.config.num_blocks,
            used_blocks,
            free_blocks: self.free_blocks.len(),
            shared_blocks,
            prefix_cached_blocks,
            prefix_hits: self.prefix_hits,
            sequences: self.sequences.len(),
            block_size: self.config.block_size,
            reserved_tokens,
            filled_tokens,
            reserved_slack_ratio,
            block_utilization_percent,
            external_fragmentation_ratio: 0.0,
            allocated_bytes,
            capacity_bytes: self.config.num_blocks * self.config.bytes_per_block(),
        }
    }

    pub fn prefix_misses(&self) -> u64 {
        self.prefix_misses
    }
}

/// Adapter implementing the scheduler's memory-admission contract using a KV
/// cache manager. Any admission failure is stored so the engine can surface it
/// instead of silently dropping a request.
pub struct KvAdmission<'a> {
    pub kv: &'a mut KvCacheManager,
    pub error: Option<Error>,
}

impl<'a> KvAdmission<'a> {
    pub fn new(kv: &'a mut KvCacheManager) -> Self {
        Self { kv, error: None }
    }
}

impl MemoryAdmission for KvAdmission<'_> {
    fn can_admit(&self, _id: SequenceId, prompt: &[u32], max_total_len: usize) -> bool {
        self.kv.can_admit(prompt, max_total_len)
    }

    fn on_admit(&mut self, id: SequenceId, prompt: &[u32], max_total_len: usize) {
        if let Err(error) = self.kv.reserve_sequence(id, prompt, max_total_len) {
            self.error = Some(error);
        }
    }

    fn on_finish(&mut self, id: SequenceId) {
        self.kv.free_sequence(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config(blocks: usize) -> KvCacheConfig {
        KvCacheConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 4,
            block_size: 4,
            num_blocks: blocks,
        }
    }

    #[test]
    fn write_and_read_kv_across_block_boundaries() {
        let mut cache = KvCacheManager::new(small_config(4)).unwrap();
        let prompt: Vec<u32> = (0..4).collect();
        cache.reserve_sequence(1, &prompt, 8).unwrap();
        for layer in 0..2 {
            for pos in 0..8 {
                let k: Vec<f32> = (0..4).map(|i| (layer * 100 + pos * 10 + i) as f32).collect();
                let v: Vec<f32> = (0..4).map(|i| -((layer * 100 + pos * 10 + i) as f32)).collect();
                cache.write_kv_at(1, layer, pos, &k, &v).unwrap();
                let (rk, rv) = cache.kv_at(1, layer, pos).unwrap();
                assert_eq!(rk, k.as_slice());
                assert_eq!(rv, v.as_slice());
            }
        }
        assert_eq!(cache.sequence_len(1), Some(8));
        assert_eq!(cache.stats().used_blocks, 2);
        assert_eq!(cache.stats().filled_tokens, 8);
        assert!(cache.kv_at(1, 2, 0).is_err());
        assert!(cache.kv_at(1, 0, 10).is_err());
        assert!(cache.write_kv_at(1, 0, 0, &[0.0; 3], &[0.0; 4]).is_err());
    }

    #[test]
    fn prefix_caching_shares_full_prompt_blocks_and_reference_counts() {
        let mut cache = KvCacheManager::new(small_config(8)).unwrap();
        let prompt: Vec<u32> = vec![11, 22, 33, 44, 55, 66, 77, 88];
        cache.reserve_sequence(1, &prompt, 12).unwrap();
        // Fill KV for the shared prompt.
        for pos in 0..8 {
            cache
                .write_kv_at(1, 0, pos, &[pos as f32; 4], &[1.0; 4])
                .unwrap();
        }
        let before = cache.stats();
        assert_eq!(before.used_blocks, 3); // 8 prompt tokens = 2 blocks + 1 reserved
        assert_eq!(before.prefix_hits, 0);

        cache.reserve_sequence(2, &prompt, 12).unwrap();
        let after = cache.stats();
        assert_eq!(after.prefix_hits, 2);
        assert_eq!(after.shared_blocks, 2);
        assert_eq!(after.used_blocks, 4); // 2 shared + 2 new reserved blocks
        let seq1 = cache.reservation(1).unwrap().block_table.clone();
        let seq2 = cache.reservation(2).unwrap().block_table.clone();
        assert_eq!(seq1[0], seq2[0]);
        assert_eq!(seq1[1], seq2[1]);
        // Shared KV is readable through sequence 2.
        let (k, _) = cache.kv_at(2, 0, 3).unwrap();
        assert_eq!(k, &[3.0; 4]);

        // Freeing sequence 1 must not release blocks still used by sequence 2.
        let released_first = cache.free_sequence(1);
        assert_eq!(released_first, 1);
        assert_eq!(cache.reservation(2).unwrap().block_table.len(), 3);
        let (k, _) = cache.kv_at(2, 0, 0).unwrap();
        assert_eq!(k, &[0.0; 4]);

        // Freeing sequence 2 releases shared blocks and clears prefix entries.
        let released_second = cache.free_sequence(2);
        assert_eq!(released_second, 3);
        let stats = cache.stats();
        assert_eq!(stats.used_blocks, 0);
        assert_eq!(stats.free_blocks, 8);
        assert_eq!(stats.shared_blocks, 0);
        assert_eq!(stats.allocated_bytes, 0);
    }

    #[test]
    fn admission_control_blocks_when_blocks_are_exhausted() {
        let mut cache = KvCacheManager::new(small_config(2)).unwrap();
        let prompt: Vec<u32> = vec![1, 2, 3, 4];
        // Requires ceil(12/4)=3 blocks > 2 total.
        assert!(!cache.can_admit(&prompt, 12));
        assert!(cache.can_admit(&prompt, 8));
        cache.reserve_sequence(1, &prompt, 8).unwrap();
        assert_eq!(cache.free_blocks.len(), 0);
        assert!(!cache.can_admit(&prompt, 8));
        let error = cache.reserve_sequence(2, &prompt, 8).unwrap_err();
        assert_eq!(error.kind(), "out_of_memory");
        // Freeing restores capacity; prefix caching would also reduce new blocks
        // if the prompt blocks were still alive, but all blocks are reclaimed here.
        cache.free_sequence(1);
        assert!(cache.can_admit(&prompt, 8));
        cache.reserve_sequence(2, &prompt, 8).unwrap();
    }

    #[test]
    fn fragmentation_stats_and_json_reporting() {
        let mut cache = KvCacheManager::new(small_config(4)).unwrap();
        let prompt = vec![9, 8, 7, 6, 5];
        cache.reserve_sequence(1, &prompt, 10).unwrap();
        cache.write_kv_at(1, 0, 0, &[1.0; 4], &[2.0; 4]).unwrap();
        let stats = cache.stats();
        assert_eq!(stats.total_blocks, 4);
        assert_eq!(stats.used_blocks, 3);
        assert_eq!(stats.free_blocks, 1);
        assert_eq!(stats.external_fragmentation_ratio, 0.0);
        assert!(stats.reserved_slack_ratio > 0.0);
        assert!(stats.block_utilization_percent > 0.0);
        let json = stats.to_json().to_string_compact();
        for key in [
            "used_blocks",
            "prefix_hits",
            "reserved_slack_ratio",
            "allocated_bytes",
            "capacity_bytes",
        ] {
            assert!(json.contains(key), "missing {key}");
        }
        assert!(!cache.can_admit(&[], 4));
    }

    #[test]
    fn kv_admission_bridge_reserves_and_frees() {
        let mut cache = KvCacheManager::new(small_config(4)).unwrap();
        let prompt = vec![1, 2, 3, 4];
        let mut admission = KvAdmission::new(&mut cache);
        assert!(MemoryAdmission::can_admit(&admission, 1, &prompt, 8));
        MemoryAdmission::on_admit(&mut admission, 1, &prompt, 8);
        assert!(admission.error.is_none());
        assert_eq!(admission.kv.reservation(1).unwrap().block_table.len(), 2);
        MemoryAdmission::on_finish(&mut admission, 1);
        assert!(admission.kv.reservation(1).is_none());
    }
}
