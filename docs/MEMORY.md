# Memory subsystem

AnyNPU separates memory identity, ownership and accounting from the ONNX
Runtime session path. The memory manager is a native Rust allocator
(`anynpu-memory`) reached through the C ABI, with a pure-Python fallback
(`anynpu.memory._PythonPool`) that implements the same semantics when the
native library is not built.

## What it provides

- **Explicit spaces.** A `MemoryManager` is created for a `space_kind` of
  `host`, `device`, `shared` or `unified`, with a fixed `total_bytes` capacity.
  Capabilities report `host_memory`, `device_memory`, `unified_memory`,
  `shared_memory` and `zero_copy` per backend (`anynpu.capabilities`).
  `zero_copy` is currently `false` everywhere because ONNX Runtime providers
  may copy inputs/outputs; AnyNPU does not claim true zero-copy on any vendor
  driver yet.
- **Bounded allocation and pooling.** Allocation is an offset free-list
  allocator: best-fit selection, block reuse, and coalescing of adjacent free
  blocks on release. Allocations fail explicitly (`MemoryAllocationError` /
  native error) when no block fits; the manager tracks failed requests.
- **Explicit ownership and lifetime.** `MemoryAllocation` is an RAII handle:
  `free()` or leaving a `with` block releases the block once, and `__del__`
  releases it best-effort if the caller forgets. The Rust side stores
  `(offset, size, tag)` per allocation id; double-free is a no-op.
- **Transfer accounting.** `record_transfer(direction, bytes)` records
  `host_to_device`, `device_to_host`, `device_to_device` and `host_to_host`
  transfers, cumulative counts/bytes, and pending work. `synchronize()` drains
  pending work and increments the synchronization counter.
- **Utilization and fragmentation reporting.** `stats()` returns total/used/
  free bytes, peak usage, allocation/reuse/free/failed counts, largest free
  block, fragmentation ratio `(free - largest_free) / free`, utilization
  percent, transfer totals and synchronized state.
- **Failure handling.** Out-of-memory is an error, never a silent fallback to
  a larger buffer. Native handle errors are isolated by the C ABI and surfaced
  as `NativeRuntimeError`.
- **Memory-aware LLM admission.** The LLM KV cache uses the same principles:
  fixed-size blocks, logical→physical tables, reference counts, a worst-case
  admission check (`max_total_len`) and a `MemoryAdmission` hook used by the
  scheduler before a request starts. See [LLM_RUNTIME.md](LLM_RUNTIME.md).

## API

```python
from anynpu import MemoryManager

with MemoryManager("activation-pool", "host", total_bytes=64 * 1024 * 1024) as mem:
    with mem.allocate(1024 * 1024, tag="input") as alloc:
        mem.record_transfer("host_to_device", alloc.size)
        mem.synchronize()
        print(mem.stats()["fragmentation_ratio"])
```

`mem.backend` reports `"rust"` or `"python"` so tests and reports never present
the fallback as the native allocator. The memory self-test can also be run with
`anynpu capabilities --json` (`native_core.memory_selftest`) or
`anynpu-rs memory-selftest`.

## Scope and limitations

- This allocator manages AnyNPU's own pools and accounting. It does not replace
  vendor allocators or intercept ONNX Runtime allocations; `zero_copy` and
  device-resident weight management remain unimplemented.
- ONNX Runtime inputs/outputs are still copied through Python/NumPy buffers;
  transfer accounting is explicit bookkeeping, not hardware performance-counter
  measurement.
- The Python fallback is not as fast as the Rust pool and exists for
  availability; `PYTHONPATH=src python3 -m anynpu capabilities` shows which
  backend was detected.
