"""Memory subsystem for host/device buffers, pooling, transfers and sync.

When the Rust native core is available (``cargo build --release --workspace``
in ``rust/``) this module delegates allocation, coalescing free lists,
fragmentation monitoring and transfer accounting to the Rust
``anynpu-memory`` crate through the small ctypes bridge. Otherwise an
equivalent pure-Python pool is used so the API works everywhere.

The ONNX Runtime production path still owns its internal device memory; this
subsystem provides explicit AnyNPU-managed buffers, transfer accounting and
synchronization primitives and is used by the Rust core/LLM runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ._native import NativeBridge, load_native
from .errors import MemoryAllocationError

TRANSFER_DIRECTIONS = {
    "host_to_device": 0,
    "device_to_host": 1,
    "device_to_device": 2,
    "host_to_host": 3,
}


class _PythonPool:
    """Pure-Python fallback with the same semantics as the Rust memory pool."""

    def __init__(self, label: str, space_kind: str, total_bytes: int) -> None:
        if total_bytes <= 0:
            raise ValueError("total_bytes must be > 0")
        self.label = label
        self.space_kind = space_kind
        self.total_bytes = int(total_bytes)
        self._next_id = 1
        self._allocations: Dict[int, tuple] = {}
        self._free_blocks: Dict[int, list] = {0: [self.total_bytes, False]}
        self._used = 0
        self._peak = 0
        self._alloc_count = 0
        self._free_count = 0
        self._reuse_count = 0
        self._failed = 0
        self._transfers = {
            "count": 0,
            "bytes": 0,
            "host_to_device_bytes": 0,
            "device_to_host_bytes": 0,
            "device_to_device_bytes": 0,
            "host_to_host_bytes": 0,
        }
        self._pending = 0
        self._sync_count = 0

    def allocate(self, size: int, tag: str = "") -> int:
        if size <= 0:
            raise MemoryAllocationError("allocation size must be > 0")
        chosen = None
        for offset in sorted(self._free_blocks):
            block_size, reusable = self._free_blocks[offset]
            if block_size >= size and (chosen is None or block_size < chosen[1]):
                chosen = (offset, block_size, reusable)
        if chosen is None:
            self._failed += 1
            available = self.total_bytes - self._used
            raise MemoryAllocationError(
                f"out of memory: requested {size} bytes, {available} bytes available"
            )
        offset, block_size, reusable = chosen
        del self._free_blocks[offset]
        remainder = block_size - size
        if remainder > 0:
            self._free_blocks[offset + size] = [remainder, reusable]
        allocation_id = self._next_id
        self._next_id += 1
        self._allocations[allocation_id] = (offset, size, tag)
        self._used += size
        self._peak = max(self._peak, self._used)
        self._alloc_count += 1
        if reusable:
            self._reuse_count += 1
        return allocation_id

    def free(self, allocation_id: int) -> bool:
        info = self._allocations.pop(allocation_id, None)
        if info is None:
            return False
        offset, size, _tag = info
        self._used = max(0, self._used - size)
        self._free_count += 1
        start = offset
        total = size
        next_offset = None
        for existing in sorted(self._free_blocks):
            if existing >= start:
                next_offset = existing
                break
        if next_offset is not None and next_offset == start + total:
            total += self._free_blocks[next_offset][0]
            del self._free_blocks[next_offset]
        prev_offset = None
        for existing in sorted(self._free_blocks):
            if existing < start:
                prev_offset = existing
        if prev_offset is not None:
            prev_size = self._free_blocks[prev_offset][0]
            if prev_offset + prev_size == start:
                del self._free_blocks[prev_offset]
                start = prev_offset
                total += prev_size
        self._free_blocks[start] = [total, True]
        return True

    def record_transfer(self, direction: str, bytes_count: int) -> None:
        key = f"{direction}_bytes"
        self._transfers["count"] += 1
        self._transfers["bytes"] += int(bytes_count)
        self._transfers[key] = self._transfers.get(key, 0) + int(bytes_count)
        self._pending += 1

    def synchronize(self) -> int:
        pending = self._pending
        self._pending = 0
        self._sync_count += 1
        return pending

    def stats(self) -> Dict[str, Any]:
        free_bytes = sum(block[0] for block in self._free_blocks.values())
        largest_free = max((block[0] for block in self._free_blocks.values()), default=0)
        fragmentation = (
            (free_bytes - largest_free) / free_bytes if free_bytes > 0 else 0.0
        )
        utilization = (
            (self._used / self.total_bytes) * 100.0 if self.total_bytes > 0 else 0.0
        )
        return {
            "label": self.label,
            "space_kind": self.space_kind,
            "total_bytes": self.total_bytes,
            "used_bytes": self._used,
            "free_bytes": free_bytes,
            "peak_used_bytes": self._peak,
            "largest_free_block_bytes": largest_free,
            "fragmentation_ratio": fragmentation,
            "utilization_percent": utilization,
            "live_allocations": len(self._allocations),
            "alloc_count": self._alloc_count,
            "free_count": self._free_count,
            "reuse_count": self._reuse_count,
            "failed_allocations": self._failed,
            "transfers_count": self._transfers["count"],
            "transfer_bytes": self._transfers["bytes"],
            "host_to_device_bytes": self._transfers["host_to_device_bytes"],
            "device_to_host_bytes": self._transfers["device_to_host_bytes"],
            "device_to_device_bytes": self._transfers["device_to_device_bytes"],
            "host_to_host_bytes": self._transfers["host_to_host_bytes"],
            "pending_ops": self._pending,
            "sync_count": self._sync_count,
        }


class MemoryAllocation:
    """Explicit-ownership allocation handle. `free()` or context exit releases it."""

    def __init__(self, manager: "MemoryManager", allocation_id: int, size: int, tag: str) -> None:
        self.manager = manager
        self.id = allocation_id
        self.size = size
        self.tag = tag
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def free(self) -> None:
        if not self._released:
            self._released = True
            self.manager._free(self.id)

    def __enter__(self) -> "MemoryAllocation":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.free()

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


@dataclass
class TransferRecord:
    direction: str
    bytes: int


class MemoryManager:
    """Bounded memory space with pooling, transfer tracking and synchronization.

    ``native=True`` uses the Rust memory manager when the native library is
    available; ``backend`` reports which implementation is active.
    """

    def __init__(
        self,
        label: str = "host",
        space_kind: str = "host",
        total_bytes: int = 64 * 1024 * 1024,
        *,
        prefer_native: bool = True,
        native_bridge: Optional[NativeBridge] = None,
    ) -> None:
        if total_bytes <= 0:
            raise ValueError("total_bytes must be > 0")
        self.label = label
        self.space_kind = space_kind
        self.total_bytes = int(total_bytes)
        bridge = native_bridge if native_bridge is not None else (load_native() if prefer_native else None)
        self._bridge = bridge
        self._native_handle: Optional[int] = bridge.memory_create(self.total_bytes) if bridge else None
        self._python_pool: Optional[_PythonPool] = None
        if self._native_handle is None:
            self._python_pool = _PythonPool(label, space_kind, self.total_bytes)
        self.backend = "rust" if self._native_handle is not None else "python"
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise MemoryAllocationError("memory manager is closed")

    def allocate(self, size: int, tag: str = "") -> MemoryAllocation:
        self._ensure_open()
        if self._native_handle is not None and self._bridge is not None:
            try:
                allocation_id = self._bridge.memory_alloc(self._native_handle, size)
            except Exception as exc:
                raise MemoryAllocationError(str(exc)) from exc
            return MemoryAllocation(self, allocation_id, int(size), tag)
        assert self._python_pool is not None
        allocation_id = self._python_pool.allocate(size, tag)
        return MemoryAllocation(self, allocation_id, int(size), tag)

    def _free(self, allocation_id: int) -> None:
        if self._closed:
            return
        if self._native_handle is not None and self._bridge is not None:
            try:
                self._bridge.memory_free(self._native_handle, allocation_id)
            except Exception:
                pass
        elif self._python_pool is not None:
            self._python_pool.free(allocation_id)

    def record_transfer(self, direction: str, bytes_count: int) -> None:
        self._ensure_open()
        if direction not in TRANSFER_DIRECTIONS:
            raise ValueError(
                f"direction must be one of {', '.join(TRANSFER_DIRECTIONS)}"
            )
        if bytes_count < 0:
            raise ValueError("bytes_count must be >= 0")
        if self._native_handle is not None and self._bridge is not None:
            self._bridge.memory_record_transfer(
                self._native_handle, TRANSFER_DIRECTIONS[direction], int(bytes_count)
            )
        else:
            assert self._python_pool is not None
            self._python_pool.record_transfer(direction, int(bytes_count))

    def synchronize(self) -> int:
        self._ensure_open()
        if self._native_handle is not None and self._bridge is not None:
            return int(self._bridge.memory_synchronize(self._native_handle))
        assert self._python_pool is not None
        return int(self._python_pool.synchronize())

    def stats(self) -> Dict[str, Any]:
        if self._closed:
            return {"closed": True, "backend": self.backend, "label": self.label}
        if self._native_handle is not None and self._bridge is not None:
            data = dict(self._bridge.memory_stats(self._native_handle))
            data["backend"] = self.backend
            return data
        assert self._python_pool is not None
        data = dict(self._python_pool.stats())
        data["backend"] = self.backend
        return data

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._native_handle is not None and self._bridge is not None:
            try:
                self._bridge.memory_destroy(self._native_handle)
            except Exception:
                pass
            self._native_handle = None

    def __enter__(self) -> "MemoryManager":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
