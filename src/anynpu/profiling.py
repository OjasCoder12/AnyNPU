"""Execution-provider profiling and explicit execution-state attribution.

Provider availability is never treated as proof that operations executed on an
accelerator. This module enables ONNX Runtime's profiler, parses the resulting
per-node trace, and reports:

* which operations executed on which execution provider,
* which operations fell back to CPU or another accelerator,
* per-operation timing,
* graph partitioning across providers (contiguous regions by node index),
* backend initialization time and transfer events reported by the runtime,
* an explicit execution state: ``NPU_FULL``, ``GPU_FULL``, ``CPU_FULL``,
  ``HYBRID``, ``FALLBACK`` or ``UNKNOWN``.

If the runtime does not report provider attribution, the state is ``UNKNOWN``
rather than assumed. Zero-copy is not inferred from transfer events.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .errors import AnyNPUError, ProfilingError
from .feeds import make_random_feeds
from .providers import get_provider, resolve_provider_id
from .utils import truncate


@dataclass
class ExecutionProfile:
    provider_id: str
    provider_name: str
    tier: str
    ep_name: str
    ep_used: List[str] = field(default_factory=list)
    requested_provider: Optional[str] = None
    requested_provider_matched: Optional[bool] = None
    execution_state: str = "UNKNOWN"
    attribution_available: bool = False
    unique_nodes: int = 0
    node_executions: int = 0
    nodes_by_provider: Dict[str, int] = field(default_factory=dict)
    target_nodes: int = 0
    cpu_nodes: int = 0
    other_accelerator_nodes: int = 0
    target_coverage_percent: float = 0.0
    cpu_fallback: bool = False
    fallback_to_other_accelerator: bool = False
    partition_count: Optional[int] = None
    operations: List[Dict[str, Any]] = field(default_factory=list)
    verified_ops: List[str] = field(default_factory=list)
    backend_init_ms: Optional[float] = None
    model_run_ms: Optional[float] = None
    session_load_ms: Optional[float] = None
    profile_elapsed_ms: Optional[float] = None
    transfer_overhead_ms: float = 0.0
    transfer_event_count: int = 0
    trace_events: int = 0
    trace_path: Optional[str] = None
    runs: int = 0
    warmup: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "tier": self.tier,
            "ep_name": self.ep_name,
            "ep_used": list(self.ep_used),
            "requested_provider": self.requested_provider,
            "requested_provider_matched": self.requested_provider_matched,
            "execution_state": self.execution_state,
            "attribution_available": self.attribution_available,
            "unique_nodes": self.unique_nodes,
            "node_executions": self.node_executions,
            "nodes_by_provider": dict(self.nodes_by_provider),
            "target_nodes": self.target_nodes,
            "cpu_nodes": self.cpu_nodes,
            "other_accelerator_nodes": self.other_accelerator_nodes,
            "target_coverage_percent": round(self.target_coverage_percent, 2),
            "cpu_fallback": self.cpu_fallback,
            "fallback_to_other_accelerator": self.fallback_to_other_accelerator,
            "partition_count": self.partition_count,
            "operations": list(self.operations),
            "verified_ops": list(self.verified_ops),
            "backend_init_ms": None
            if self.backend_init_ms is None
            else round(self.backend_init_ms, 4),
            "model_run_ms": None if self.model_run_ms is None else round(self.model_run_ms, 4),
            "session_load_ms": None
            if self.session_load_ms is None
            else round(self.session_load_ms, 4),
            "profile_elapsed_ms": None
            if self.profile_elapsed_ms is None
            else round(self.profile_elapsed_ms, 4),
            "transfer_overhead_ms": round(self.transfer_overhead_ms, 4),
            "transfer_event_count": self.transfer_event_count,
            "trace_events": self.trace_events,
            "trace_path": self.trace_path,
            "runs": self.runs,
            "warmup": self.warmup,
            "notes": list(self.notes),
        }


def classify_execution_state(
    target_tier: str,
    target_provider_id: str,
    target_ep: str,
    node_counts: Dict[str, int],
) -> str:
    """Classify observed node-provider counts (same rules as the Rust core)."""
    total = sum(count for count in node_counts.values() if count > 0)
    if total <= 0:
        return "UNKNOWN"
    target = 0
    for provider_name, count in node_counts.items():
        if not count:
            continue
        if (
            provider_name == target_ep
            or provider_name == target_provider_id
            or provider_name.lower() == target_ep.lower()
        ):
            target += count
    tier = (target_tier or "").strip().lower()
    other = total - target
    if tier in ("npu", "gpu"):
        if target == total:
            return "NPU_FULL" if tier == "npu" else "GPU_FULL"
        if target > 0 and other > 0:
            return "HYBRID"
        return "FALLBACK"
    if tier == "cpu":
        if target == total:
            return "CPU_FULL"
        if target > 0:
            return "HYBRID"
        return "FALLBACK"
    if target == total:
        return "HYBRID"
    return "FALLBACK"


def parse_ort_profile(
    events: Sequence[Dict[str, Any]],
    *,
    target_tier: str,
    target_provider_id: str,
    target_ep: str,
    requested_provider: Optional[str] = None,
    requested_provider_matched: Optional[bool] = None,
    session_load_ms: Optional[float] = None,
    profile_elapsed_ms: Optional[float] = None,
    trace_path: Optional[str] = None,
    runs: int = 0,
    warmup: int = 0,
    provider_name: str = "",
    ep_used: Optional[Sequence[str]] = None,
) -> ExecutionProfile:
    """Parse ONNX Runtime profile events into an :class:`ExecutionProfile`."""
    profile = ExecutionProfile(
        provider_id=target_provider_id,
        provider_name=provider_name or target_provider_id,
        tier=target_tier,
        ep_name=target_ep,
        ep_used=list(ep_used or []),
        requested_provider=requested_provider,
        requested_provider_matched=requested_provider_matched,
        session_load_ms=session_load_ms,
        profile_elapsed_ms=profile_elapsed_ms,
        trace_path=trace_path,
        runs=runs,
        warmup=warmup,
        trace_events=len(events),
    )
    if not events:
        profile.notes.append("profile trace contains no events; execution state is UNKNOWN")
        return profile

    node_providers: Dict[str, str] = {}
    node_provider_by_index: Dict[str, str] = {}
    providers_reported = False
    operations: Dict[tuple, Dict[str, Any]] = {}
    executions = 0
    session_init_us = 0.0
    model_run_us_values: List[float] = []
    transfer_us = 0.0
    transfer_count = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        category = str(event.get("cat", ""))
        name = str(event.get("name", ""))
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        dur = event.get("dur")
        dur_us = float(dur) if isinstance(dur, (int, float)) else 0.0
        if category == "Node":
            executions += 1
            provider = args.get("provider") or args.get("execution_provider") or ""
            if provider:
                providers_reported = True
            else:
                provider = "unknown"
            op_name = str(args.get("op_name") or name or "unknown")
            node_index = args.get("node_index")
            unique_key = f"{node_index}:{op_name}" if node_index is not None else f"{op_name}:{len(node_providers)}"
            node_providers[unique_key] = str(provider)
            if node_index is not None:
                node_provider_by_index[str(node_index)] = str(provider)
            key = (op_name, str(provider))
            entry = operations.setdefault(
                key,
                {
                    "op_name": op_name,
                    "provider": str(provider),
                    "executions": 0,
                    "total_ms": 0.0,
                    "max_ms": 0.0,
                },
            )
            entry["executions"] += 1
            entry["total_ms"] += dur_us / 1000.0
            entry["max_ms"] = max(entry["max_ms"], dur_us / 1000.0)
        elif category == "Session":
            lowered = name.lower()
            if "session_initialization" in lowered:
                session_init_us += dur_us
            elif "model_run" == lowered:
                model_run_us_values.append(dur_us)
        elif category.lower() in ("datatransfer", "memcpy", "copy", "memory") or "memcpy" in name.lower():
            transfer_us += dur_us
            transfer_count += 1

    profile.attribution_available = providers_reported and bool(node_providers)
    profile.node_executions = executions
    profile.unique_nodes = len(node_providers)
    node_counts: Dict[str, int] = {}
    for provider in node_providers.values():
        node_counts[provider] = node_counts.get(provider, 0) + 1
    profile.nodes_by_provider = dict(sorted(node_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    target_nodes = 0
    cpu_nodes = 0
    other_nodes = 0
    for provider, count in node_counts.items():
        if provider == target_ep or provider == target_provider_id or provider.lower() == target_ep.lower():
            target_nodes += count
        elif provider == "CPUExecutionProvider":
            cpu_nodes += count
        else:
            other_nodes += count
    profile.target_nodes = target_nodes
    profile.cpu_nodes = cpu_nodes
    profile.other_accelerator_nodes = other_nodes
    total_unique = profile.unique_nodes
    profile.target_coverage_percent = (
        (target_nodes / total_unique) * 100.0 if total_unique > 0 else 0.0
    )
    tier_lower = (target_tier or "").lower()
    profile.cpu_fallback = bool(
        cpu_nodes > 0 and (tier_lower != "cpu" or (target_nodes == 0 and total_unique > 0))
    )
    profile.fallback_to_other_accelerator = bool(other_nodes > 0)

    operations_list: List[Dict[str, Any]] = []
    verified_ops = set()
    for entry in operations.values():
        mean_ms = entry["total_ms"] / entry["executions"] if entry["executions"] else 0.0
        verified_ops.add(entry["op_name"])
        operations_list.append(
            {
                "op_name": entry["op_name"],
                "provider": entry["provider"],
                "executions": entry["executions"],
                "total_ms": round(entry["total_ms"], 4),
                "mean_ms": round(mean_ms, 4),
                "max_ms": round(entry["max_ms"], 4),
            }
        )
    operations_list.sort(key=lambda item: (-item["total_ms"], item["op_name"]))
    profile.operations = operations_list
    profile.verified_ops = sorted(verified_ops)

    if profile.attribution_available:
        profile.execution_state = classify_execution_state(
            target_tier, target_provider_id, target_ep, node_counts
        )
    else:
        profile.execution_state = "UNKNOWN"
        profile.notes.append(
            "runtime trace did not include per-node provider attribution; "
            "execution state is UNKNOWN (availability is not treated as execution proof)"
        )

    if node_provider_by_index:
        def index_key(item: tuple) -> tuple:
            text = item[0]
            try:
                return (0, int(text))
            except ValueError:
                return (1, text)

        ordered = [provider for _, provider in sorted(node_provider_by_index.items(), key=index_key)]
        partitions = 1 if ordered else 0
        for previous, current in zip(ordered, ordered[1:]):
            if current != previous:
                partitions += 1
        profile.partition_count = partitions
    elif node_providers:
        profile.partition_count = 1

    if session_init_us > 0.0:
        profile.backend_init_ms = session_init_us / 1000.0
    if model_run_us_values:
        profile.model_run_ms = (sum(model_run_us_values) / len(model_run_us_values)) / 1000.0
    profile.transfer_overhead_ms = transfer_us / 1000.0
    profile.transfer_event_count = transfer_count
    if transfer_count == 0:
        profile.notes.append(
            "runtime trace reported no transfer events; hidden provider copies cannot be ruled out"
        )
    profile.notes.append(
        "execution state is derived from observed per-node provider attribution, not from provider availability"
    )
    if requested_provider is not None and requested_provider_matched is False:
        profile.notes.append(
            f"requested provider {requested_provider!r} was not used; session ran on "
            f"{target_provider_id!r} ({target_ep})"
        )
    return profile


def profile_provider_execution(
    driver: Any,
    model: Any,
    provider: Optional[str] = None,
    *,
    strict_npu: bool = False,
    allow_fallback: bool = True,
    mode: str = "latency",
    cache_dir: Optional[Any] = None,
    provider_options: Optional[Dict[str, Any]] = None,
    runs: int = 3,
    warmup: int = 1,
    seed: int = 0,
    batch_size: Optional[int] = None,
    output_path: Optional[Any] = None,
) -> ExecutionProfile:
    """Profile per-operation execution on a real ONNX Runtime session."""
    if int(runs) < 1:
        raise ProfilingError("runs must be at least 1")
    if int(warmup) < 0:
        raise ProfilingError("warmup must not be negative")
    requested_resolved = resolve_provider_id(provider) if provider else None
    with tempfile.TemporaryDirectory(prefix="anynpu-profile-") as tmp:
        prefix = str(Path(tmp) / "anynpu_profile")
        try:
            bundle = driver.create_session(
                model,
                provider=provider,
                mode=mode,
                cache_dir=Path(cache_dir) if cache_dir else None,
                provider_options=provider_options,
                allow_fallback=allow_fallback,
                strict_npu=strict_npu,
                enable_profiling=True,
                profile_prefix=prefix,
            )
        except AnyNPUError:
            raise
        except Exception as exc:
            raise ProfilingError(f"could not create profiling session: {truncate(str(exc), 400)}") from exc
        session = bundle.session
        if not hasattr(session, "end_profiling"):
            raise ProfilingError(
                "the active session has no end_profiling() method (ONNX Runtime profiling "
                "is unavailable; low-RAM staged sessions are not supported by `anynpu profile` yet)"
            )
        try:
            feeds = make_random_feeds(bundle, seed=seed, batch_size=batch_size)
        except Exception as exc:
            raise ProfilingError(f"could not build profile inputs: {truncate(str(exc), 300)}") from exc
        started = time.perf_counter()
        try:
            for _ in range(int(warmup)):
                session.run(None, feeds)
            for _ in range(int(runs)):
                session.run(None, feeds)
        except Exception as exc:
            raise ProfilingError(f"profiled execution failed: {truncate(str(exc), 400)}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            raw_path = session.end_profiling()
        except Exception as exc:
            raise ProfilingError(f"could not finish profiling trace: {truncate(str(exc), 300)}") from exc
        trace_file = Path(str(raw_path))
        if not trace_file.is_file():
            raise ProfilingError(f"ONNX Runtime profiling did not produce a trace file: {raw_path}")
        try:
            payload = json.loads(trace_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProfilingError(f"could not parse ORT profile trace: {exc}") from exc
        events = payload.get("traceEvents", []) if isinstance(payload, dict) else payload
        if not isinstance(events, list):
            raise ProfilingError("ORT profile trace is not a list of events")
        saved_trace: Optional[str] = None
        if output_path is not None:
            target = Path(output_path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(trace_file, target)
            saved_trace = str(target)
        spec = get_provider(bundle.provider_id)
        provider_name = spec.name if spec is not None else bundle.provider_name
        requested_matched: Optional[bool] = None
        if provider is not None:
            requested_matched = requested_resolved == bundle.provider_id
        return parse_ort_profile(
            events,
            target_tier=bundle.tier,
            target_provider_id=bundle.provider_id,
            target_ep=bundle.ep_name,
            requested_provider=provider,
            requested_provider_matched=requested_matched,
            session_load_ms=bundle.load_ms,
            profile_elapsed_ms=elapsed_ms,
            trace_path=saved_trace,
            runs=int(runs),
            warmup=int(warmup),
            provider_name=provider_name,
            ep_used=bundle.ep_used,
        )
