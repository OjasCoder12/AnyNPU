//! Dedicated memory subsystem: bounded host/device memory spaces, buffer
//! pooling with reuse, coalescing free lists, fragmentation monitoring,
//! transfer accounting, synchronization primitives, allocation failure
//! handling and explicit RAII ownership.
//!
//! One `MemoryManager` represents one memory space (for example host RAM or a
//! device allocation pool). Multiple managers can be used for host/device
//! tracking; transfers between spaces are recorded explicitly so runtime code
//! cannot hide copies behind a "zero-copy" claim.

use anynpu_core::{Error, Json, Result};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferDirection {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
    HostToHost,
}

impl TransferDirection {
    pub fn as_str(&self) -> &'static str {
        match self {
            TransferDirection::HostToDevice => "host_to_device",
            TransferDirection::DeviceToHost => "device_to_host",
            TransferDirection::DeviceToDevice => "device_to_device",
            TransferDirection::HostToHost => "host_to_host",
        }
    }
}

#[derive(Debug, Clone, Default)]
struct TransferStats {
    count: u64,
    bytes: u64,
    host_to_device_bytes: u64,
    device_to_host_bytes: u64,
    device_to_device_bytes: u64,
    host_to_host_bytes: u64,
}

#[derive(Debug, Clone)]
struct AllocationInfo {
    offset: usize,
    size: usize,
    tag: String,
}

#[derive(Debug, Clone)]
struct FreeBlock {
    size: usize,
    /// True when this block came from a previous free (pool reuse eligible).
    reusable: bool,
}

#[derive(Debug)]
struct State {
    total_bytes: usize,
    used_bytes: usize,
    peak_used_bytes: usize,
    next_id: u64,
    allocations: BTreeMap<u64, AllocationInfo>,
    free_blocks: BTreeMap<usize, FreeBlock>,
    alloc_count: u64,
    free_count: u64,
    reuse_count: u64,
    failed_allocations: u64,
    transfers: TransferStats,
    pending_ops: u64,
    sync_count: u64,
}

#[derive(Debug)]
struct Shared {
    label: String,
    space_kind: String,
    state: Mutex<State>,
}

/// Memory manager handle. Cloning shares the same underlying memory space.
#[derive(Debug, Clone)]
pub struct MemoryManager {
    shared: Arc<Shared>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryStats {
    pub label: String,
    pub space_kind: String,
    pub total_bytes: usize,
    pub used_bytes: usize,
    pub free_bytes: usize,
    pub peak_used_bytes: usize,
    pub largest_free_block_bytes: usize,
    pub fragmentation_ratio: f64,
    pub utilization_percent: f64,
    pub live_allocations: usize,
    pub alloc_count: u64,
    pub free_count: u64,
    pub reuse_count: u64,
    pub failed_allocations: u64,
    pub transfers_count: u64,
    pub transfer_bytes: u64,
    pub host_to_device_bytes: u64,
    pub device_to_host_bytes: u64,
    pub device_to_device_bytes: u64,
    pub host_to_host_bytes: u64,
    pub pending_ops: u64,
    pub sync_count: u64,
}

impl MemoryStats {
    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("label".into(), self.label.clone().into());
        map.insert("space_kind".into(), self.space_kind.clone().into());
        map.insert("total_bytes".into(), self.total_bytes.into());
        map.insert("used_bytes".into(), self.used_bytes.into());
        map.insert("free_bytes".into(), self.free_bytes.into());
        map.insert("peak_used_bytes".into(), self.peak_used_bytes.into());
        map.insert(
            "largest_free_block_bytes".into(),
            self.largest_free_block_bytes.into(),
        );
        map.insert("fragmentation_ratio".into(), self.fragmentation_ratio.into());
        map.insert("utilization_percent".into(), self.utilization_percent.into());
        map.insert("live_allocations".into(), self.live_allocations.into());
        map.insert("alloc_count".into(), self.alloc_count.into());
        map.insert("free_count".into(), self.free_count.into());
        map.insert("reuse_count".into(), self.reuse_count.into());
        map.insert("failed_allocations".into(), self.failed_allocations.into());
        map.insert("transfers_count".into(), self.transfers_count.into());
        map.insert("transfer_bytes".into(), self.transfer_bytes.into());
        map.insert("host_to_device_bytes".into(), self.host_to_device_bytes.into());
        map.insert("device_to_host_bytes".into(), self.device_to_host_bytes.into());
        map.insert(
            "device_to_device_bytes".into(),
            self.device_to_device_bytes.into(),
        );
        map.insert("host_to_host_bytes".into(), self.host_to_host_bytes.into());
        map.insert("pending_ops".into(), self.pending_ops.into());
        map.insert("sync_count".into(), self.sync_count.into());
        Json::Object(map)
    }
}

impl MemoryManager {
    pub fn new(label: impl Into<String>, space_kind: impl Into<String>, total_bytes: usize) -> Self {
        let mut free_blocks = BTreeMap::new();
        if total_bytes > 0 {
            free_blocks.insert(
                0,
                FreeBlock {
                    size: total_bytes,
                    reusable: false,
                },
            );
        }
        Self {
            shared: Arc::new(Shared {
                label: label.into(),
                space_kind: space_kind.into(),
                state: Mutex::new(State {
                    total_bytes,
                    used_bytes: 0,
                    peak_used_bytes: 0,
                    next_id: 1,
                    allocations: BTreeMap::new(),
                    free_blocks,
                    alloc_count: 0,
                    free_count: 0,
                    reuse_count: 0,
                    failed_allocations: 0,
                    transfers: TransferStats::default(),
                    pending_ops: 0,
                    sync_count: 0,
                }),
            }),
        }
    }

    pub fn label(&self) -> &str {
        &self.shared.label
    }

    pub fn space_kind(&self) -> &str {
        &self.shared.space_kind
    }

    /// Allocate `size` bytes. Returns an RAII [`Allocation`] that frees itself
    /// on drop. Uses a best-fit search over coalesced free blocks so freed
    /// regions are reused instead of growing memory.
    pub fn allocate(&self, size: usize, tag: impl Into<String>) -> Result<Allocation> {
        let tag = tag.into();
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        if size == 0 {
            return Err(Error::InvalidArgument(
                "allocation size must be greater than zero".into(),
            ));
        }
        let mut chosen: Option<(usize, FreeBlock)> = None;
        for (&offset, block) in state.free_blocks.iter() {
            if block.size >= size {
                let better = match &chosen {
                    Some((_, best)) => block.size < best.size,
                    None => true,
                };
                if better {
                    chosen = Some((offset, block.clone()));
                }
            }
        }
        let Some((offset, block)) = chosen else {
            state.failed_allocations += 1;
            let available = state.total_bytes.saturating_sub(state.used_bytes);
            return Err(Error::OutOfMemory {
                requested: size,
                available,
            });
        };
        state.free_blocks.remove(&offset);
        let remainder = block.size - size;
        if remainder > 0 {
            state.free_blocks.insert(
                offset + size,
                FreeBlock {
                    size: remainder,
                    reusable: block.reusable,
                },
            );
        }
        let id = state.next_id;
        state.next_id += 1;
        state.allocations.insert(
            id,
            AllocationInfo {
                offset,
                size,
                tag: tag.clone(),
            },
        );
        state.used_bytes += size;
        state.peak_used_bytes = state.peak_used_bytes.max(state.used_bytes);
        state.alloc_count += 1;
        if block.reusable {
            state.reuse_count += 1;
        }
        Ok(Allocation {
            manager: self.clone(),
            id,
            size,
            tag,
            released: false,
        })
    }

    fn free_by_id(&self, id: u64) -> bool {
        let Ok(mut state) = self.shared.state.lock() else {
            return false;
        };
        let Some(info) = state.allocations.remove(&id) else {
            return false;
        };
        state.used_bytes = state.used_bytes.saturating_sub(info.size);
        state.free_count += 1;
        // Insert the freed block and coalesce with neighboring free blocks.
        let mut start = info.offset;
        let mut size = info.size;
        let next_key = state
            .free_blocks
            .range(start..)
            .next()
            .map(|(offset, block)| (*offset, block.size));
        if let Some((next_offset, next_size)) = next_key {
            if next_offset == start + size {
                state.free_blocks.remove(&next_offset);
                size += next_size;
            }
        }
        let prev_key = state.free_blocks.range(..start).next_back().map(|(offset, block)| (*offset, block.size));
        if let Some((prev_offset, prev_size)) = prev_key {
            if prev_offset + prev_size == start {
                state.free_blocks.remove(&prev_offset);
                start = prev_offset;
                size += prev_size;
            }
        }
        state.free_blocks.insert(
            start,
            FreeBlock {
                size,
                reusable: true,
            },
        );
        true
    }

    fn read_by_id(&self, id: u64) -> Result<(usize, String)> {
        let state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        let info = state
            .allocations
            .get(&id)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown allocation id {id}")))?;
        Ok((info.offset, info.tag.clone()))
    }

    pub fn record_transfer(&self, direction: TransferDirection, bytes: usize) -> Result<()> {
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        state.transfers.count += 1;
        state.transfers.bytes += bytes as u64;
        match direction {
            TransferDirection::HostToDevice => {
                state.transfers.host_to_device_bytes += bytes as u64
            }
            TransferDirection::DeviceToHost => {
                state.transfers.device_to_host_bytes += bytes as u64
            }
            TransferDirection::DeviceToDevice => {
                state.transfers.device_to_device_bytes += bytes as u64
            }
            TransferDirection::HostToHost => state.transfers.host_to_host_bytes += bytes as u64,
        }
        state.pending_ops += 1;
        Ok(())
    }

    pub fn submit_async_op(&self) -> Result<()> {
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        state.pending_ops += 1;
        Ok(())
    }

    /// Synchronize the memory space: completes all pending operations and
    /// returns how many were pending.
    pub fn synchronize(&self) -> Result<u64> {
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        let pending = state.pending_ops;
        state.pending_ops = 0;
        state.sync_count += 1;
        Ok(pending)
    }

    pub fn pending_ops(&self) -> Result<u64> {
        let state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        Ok(state.pending_ops)
    }

    pub fn stats(&self) -> Result<MemoryStats> {
        let state = self
            .shared
            .state
            .lock()
            .map_err(|_| Error::Execution("memory manager lock poisoned".into()))?;
        let free_bytes: usize = state.free_blocks.values().map(|block| block.size).sum();
        let largest_free = state
            .free_blocks
            .values()
            .map(|block| block.size)
            .max()
            .unwrap_or(0);
        let fragmentation_ratio = if free_bytes > 0 {
            (free_bytes - largest_free) as f64 / free_bytes as f64
        } else {
            0.0
        };
        let utilization_percent = if state.total_bytes > 0 {
            (state.used_bytes as f64 / state.total_bytes as f64) * 100.0
        } else {
            0.0
        };
        Ok(MemoryStats {
            label: self.shared.label.clone(),
            space_kind: self.shared.space_kind.clone(),
            total_bytes: state.total_bytes,
            used_bytes: state.used_bytes,
            free_bytes,
            peak_used_bytes: state.peak_used_bytes,
            largest_free_block_bytes: largest_free,
            fragmentation_ratio,
            utilization_percent,
            live_allocations: state.allocations.len(),
            alloc_count: state.alloc_count,
            free_count: state.free_count,
            reuse_count: state.reuse_count,
            failed_allocations: state.failed_allocations,
            transfers_count: state.transfers.count,
            transfer_bytes: state.transfers.bytes,
            host_to_device_bytes: state.transfers.host_to_device_bytes,
            device_to_host_bytes: state.transfers.device_to_host_bytes,
            device_to_device_bytes: state.transfers.device_to_device_bytes,
            host_to_host_bytes: state.transfers.host_to_host_bytes,
            pending_ops: state.pending_ops,
            sync_count: state.sync_count,
        })
    }
}

/// Explicit-ownership buffer allocation. Dropping it returns memory to the pool.
#[derive(Debug)]
pub struct Allocation {
    manager: MemoryManager,
    id: u64,
    size: usize,
    tag: String,
    released: bool,
}

impl Allocation {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn tag(&self) -> &str {
        &self.tag
    }

    pub fn offset(&self) -> Result<usize> {
        Ok(self.manager.read_by_id(self.id)?.0)
    }

    pub fn is_released(&self) -> bool {
        self.released
    }

    /// Release early; subsequent `Drop` is a no-op.
    pub fn free(mut self) {
        self.release();
    }

    fn release(&mut self) {
        if !self.released {
            self.released = true;
            self.manager.free_by_id(self.id);
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_failure_reports_requested_and_available() {
        let manager = MemoryManager::new("host", "host", 64);
        let error = manager.allocate(65, "too-big").unwrap_err();
        match error {
            Error::OutOfMemory {
                requested,
                available,
            } => {
                assert_eq!(requested, 65);
                assert_eq!(available, 64);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let stats = manager.stats().unwrap();
        assert_eq!(stats.failed_allocations, 1);
        assert_eq!(stats.used_bytes, 0);
    }

    #[test]
    fn raii_free_and_pool_reuse_work() {
        let manager = MemoryManager::new("device", "device", 1024);
        let first = manager.allocate(256, "weights").unwrap();
        let offset = first.offset().unwrap();
        drop(first);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.used_bytes, 0);
        assert_eq!(stats.free_count, 1);
        assert_eq!(stats.free_bytes, 1024);

        let second = manager.allocate(128, "activations").unwrap();
        assert_eq!(second.offset().unwrap(), offset);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.reuse_count, 1);
        assert_eq!(stats.live_allocations, 1);
        assert_eq!(manager.stats().unwrap().peak_used_bytes, 256);
    }

    #[test]
    fn coalescing_and_fragmentation_are_reported() {
        let manager = MemoryManager::new("device", "device", 1024);
        let a = manager.allocate(256, "a").unwrap();
        let b = manager.allocate(256, "b").unwrap();
        let c = manager.allocate(256, "c").unwrap();
        drop(b);
        let fragmented = manager.stats().unwrap();
        assert_eq!(fragmented.used_bytes, 512);
        assert_eq!(fragmented.free_bytes, 512);
        assert_eq!(fragmented.largest_free_block_bytes, 256);
        assert!((fragmented.fragmentation_ratio - 0.5).abs() < 1e-9);
        drop(a);
        // The freed 256-byte regions around live block c merge into one
        // contiguous 512-byte region; c still separates the remaining tail.
        let merged = manager.stats().unwrap();
        assert_eq!(merged.largest_free_block_bytes, 512);
        assert!((merged.fragmentation_ratio - (1.0 / 3.0)).abs() < 1e-9);
        drop(c);
        let fully_free = manager.stats().unwrap();
        assert_eq!(fully_free.used_bytes, 0);
        assert_eq!(fully_free.fragmentation_ratio, 0.0);
    }

    #[test]
    fn transfers_and_synchronization_are_tracked() {
        let manager = MemoryManager::new("host", "host", 512);
        manager
            .record_transfer(TransferDirection::HostToDevice, 128)
            .unwrap();
        manager
            .record_transfer(TransferDirection::DeviceToHost, 64)
            .unwrap();
        manager.submit_async_op().unwrap();
        assert_eq!(manager.pending_ops().unwrap(), 3);
        let stats = manager.stats().unwrap();
        assert_eq!(stats.transfers_count, 2);
        assert_eq!(stats.transfer_bytes, 192);
        assert_eq!(stats.host_to_device_bytes, 128);
        assert_eq!(stats.device_to_host_bytes, 64);
        let pending = manager.synchronize().unwrap();
        assert_eq!(pending, 3);
        assert_eq!(manager.pending_ops().unwrap(), 0);
        assert_eq!(manager.stats().unwrap().sync_count, 1);
        assert!(manager.stats().unwrap().to_json().get("fragmentation_ratio").is_some());
    }

    #[test]
    fn json_stats_contains_all_metrics() {
        let manager = MemoryManager::new("host", "host", 16);
        let stats = manager.stats().unwrap();
        let json = stats.to_json().to_string_compact();
        for key in [
            "total_bytes",
            "used_bytes",
            "fragmentation_ratio",
            "peak_used_bytes",
            "pending_ops",
            "utilization_percent",
        ] {
            assert!(json.contains(key), "missing {key}");
        }
    }
}
