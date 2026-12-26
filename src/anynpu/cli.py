"""Command-line interface for AnyNPU."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .capabilities import capabilities_report
from .detect import detect_hardware
from .doctor import build_doctor_report, render_doctor_text
from .driver import NPUDriver, parse_provider_options
from .errors import AnyNPUError, HeadTrainingError, ModelError, UniversalModelError
from .feeds import build_feeds, describe_inputs, describe_outputs, summarize_outputs
from .head_training import (
    HeadTrainingOutcome,
    extract_features,
    train_head,
    train_linear_head,
)
from .importer import import_model
from .llm import RustLlmEngine, benchmark_generation, llm_info, load_hf_tokenizer
from .torch_llm import (
    TorchLlmEngine,
    benchmark_torch_generation,
    torch_llm_info,
)
from .lowram import load_lowram_plan, prepare_lowram
from .models import BenchmarkResult
from .prepare import prepare_model
from .profiling import profile_provider_execution
from .reliability import run_provider_conformance
from .server import NPUServer, NPUService, parse_model_specs
from .training import (
    acceleration_report,
    run_training_demo,
    run_training_script,
    training_report,
)
from .training_engine import probe_training_capabilities
from .tuning import (
    benchmark_model,
    clear_tuning_cache,
    load_tuning_cache,
    lookup_tuned_provider,
    tune_model,
)
from .utils import (
    default_cache_dir,
    format_ms,
    format_table,
    json_dumps,
    model_fingerprint,
    tiny_features_model_path,
    tiny_model_path,
    truncate,
    tuning_cache_path,
)
from .universal import AutoModel, parse_numeric_input


# ---------------------------------------------------------------------------
# Shared CLI helpers
# ---------------------------------------------------------------------------


def _cache_dir_from_args(args: argparse.Namespace) -> Optional[Path]:
    cache_dir = getattr(args, "cache_dir", None)
    if cache_dir:
        return Path(cache_dir).expanduser()
    if getattr(args, "cache", False):
        return default_cache_dir()
    return None


def _options_from_args(args: argparse.Namespace) -> Dict[str, str]:
    return parse_provider_options(getattr(args, "provider_option", []) or [])


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        "-p",
        default=None,
        help="Provider id or alias (auto, cpu, coreml, qnn, openvino/intel, vitisai/amd, cuda, directml, nnapi).",
    )
    parser.add_argument(
        "--mode",
        choices=("latency", "throughput", "efficiency"),
        default="latency",
        help="Performance profile (default: latency). Efficiency lowers QNN HTP power where supported.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable provider compilation caches under ~/.anynpu/cache (speeds up later session loads).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Custom cache directory (implies --cache).",
    )
    parser.add_argument(
        "--provider-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra ONNX Runtime provider option, e.g. htp_performance_mode=burst. Repeatable.",
    )
    parser.add_argument(
        "--strict-npu",
        action="store_true",
        help="Only use NPU-tier providers; fail instead of falling back to GPU/CPU.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-2,
        help="Absolute tolerance for NPU-vs-CPU output parity checks (default: 0.01).",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-2,
        help="Relative tolerance for NPU-vs-CPU output parity checks (default: 0.01).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for synthetic inputs.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size used for dynamic first dimensions when generating synthetic inputs.",
    )


def _error(message: str, as_json: bool = False) -> int:
    if as_json:
        print(json.dumps({"error": message}, default=str))
    else:
        print(f"error: {message}", file=sys.stderr)
    return 1


def _load_driver() -> NPUDriver:
    return NPUDriver()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_benchmark_table(results: Sequence[BenchmarkResult]) -> str:
    baseline = next((r for r in results if r.provider_id == "cpu" and r.ok), None)
    rows: List[List[str]] = []
    for result in results:
        if result.error:
            status = "failed"
        elif result.parity is not None and not result.parity.ok:
            status = "parity FAIL"
        else:
            status = "ok"
        speedup = "-"
        if baseline and baseline.mean_ms and result.ok and result.mean_ms:
            speedup = f"{baseline.mean_ms / result.mean_ms:.2f}x"
        elif result.provider_id == "cpu" and result.ok:
            speedup = "1.00x"
        max_diff = "-"
        if result.parity is not None:
            if result.parity.max_abs_diff is not None:
                max_diff = f"{result.parity.max_abs_diff:.2e}"
            else:
                max_diff = "0" if result.parity.ok else "n/a"
        rows.append(
            [
                result.provider_id,
                result.tier,
                status,
                format_ms(result.mean_ms) if result.ok else "-",
                format_ms(result.median_ms) if result.ok else "-",
                format_ms(result.p95_ms) if result.ok else "-",
                format_ms(result.load_ms) if result.load_ms is not None else "-",
                speedup,
                max_diff,
                "*" if result.selected else "",
            ]
        )
    table = format_table(
        ["Provider", "Tier", "Status", "Mean", "Median", "P95", "Load", "vs CPU", "Max diff", "Sel"],
        rows,
    )
    notes: List[str] = []
    for result in results:
        if result.error:
            notes.append(f"  {result.provider_id}: {truncate(result.error, 400)}")
        elif result.parity is not None and not result.parity.ok and result.parity.detail:
            notes.append(f"  {result.provider_id}: {truncate(result.parity.detail, 300)}")
    if notes:
        table += "\n\nFailures / parity notes:\n" + "\n".join(notes)
    return table


def _format_bytes(value: Any) -> str:
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if size < 1024:
        return f"{int(size)} B"
    for unit in ("KiB", "MiB", "GiB"):
        size /= 1024.0
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}"
    return f"{size:.1f} GiB"


def _lowram_line(stats: Dict[str, Any]) -> str:
    return (
        f"Low-RAM: {stats.get('stage_count')} stage(s) | peak loaded "
        f"{_format_bytes(stats.get('peak_loaded_bytes'))} of {_format_bytes(stats.get('total_size_bytes'))} | "
        f"{stats.get('stage_loads')} stage load(s), {stats.get('stage_unloads')} unload(s), "
        f"{stats.get('cache_hits')} cache hit(s)"
    )


def _attempts_lines(attempts: Sequence[Any]) -> List[str]:
    lines: List[str] = []
    for attempt in attempts:
        if attempt.success:
            lines.append(
                f"  used {attempt.provider_id} ({attempt.provider_name}) in {format_ms(attempt.elapsed_ms)}"
            )
        else:
            lines.append(
                f"  skipped/failed {attempt.provider_id}: {truncate(attempt.error, 240)}"
            )
    return lines


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    driver = _load_driver()
    report = build_doctor_report(driver, include_training=not args.no_training)
    if args.json:
        print(json_dumps(report))
    else:
        print(render_doctor_text(report))
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    hardware = detect_hardware()
    if args.json:
        print(json_dumps(hardware.to_dict()))
        return 0
    proc = hardware.processor or "unknown CPU"
    print(f"{hardware.system} {hardware.release} ({hardware.machine}) | {proc}")
    if hardware.npus:
        print("NPUs detected:")
        for device in hardware.npus:
            print(
                f"  - {device.name} [{device.confidence}] vendor={device.vendor} "
                f"source={device.source or 'n/a'}"
            )
            if device.detail:
                print(f"    detail: {device.detail}")
            if device.runtime_hint:
                print(f"    preferred provider: {device.runtime_hint}")
    else:
        print("No NPU detected.")
    for note in hardware.notes:
        print(f"note: {note}")
    return 0


def cmd_providers(args: argparse.Namespace) -> int:
    driver = _load_driver()
    statuses = driver.statuses()
    if args.json:
        payload = []
        for row in statuses:
            spec = row["spec"]
            payload.append({**spec.to_dict(), "available": row["availability"].available,
                            "score": row["score"], "reason": row["availability"].reason,
                            "devices": row["availability"].devices,
                            "install_hint": row["availability"].install_hint,
                            "hardware_match": row["availability"].hardware_match})
        print(json_dumps({"providers": payload}))
        return 0
    rows = []
    for row in statuses:
        spec = row["spec"]
        avail = row["availability"]
        rows.append(
            [
                spec.id,
                spec.tier,
                "READY" if avail.available else "-",
                str(row["score"]),
                avail.ep_name or "-",
                truncate(avail.reason, 90),
            ]
        )
    print(format_table(["Provider", "Tier", "Status", "Score", "EP", "Reason"], rows))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    driver = _load_driver()
    from .bundle import resolve_onnx_model_path

    requested = Path(args.model).expanduser()
    resolved = resolve_onnx_model_path(requested)
    model = Path(resolved) if isinstance(resolved, (str, os.PathLike)) else requested
    if not model.is_file():
        raise ModelError(f"Model file not found: {model}")
    bundle = driver.create_session(model, provider="cpu", allow_fallback=False)
    inputs = describe_inputs(bundle)
    outputs = describe_outputs(bundle)
    dynamic_inputs = [
        item["name"]
        for item in inputs
        if any(not isinstance(dim, int) or dim <= 0 for dim in item["shape"])
    ]
    info = {
        "model": str(model),
        "requested": str(args.model),
        "size_bytes": model.stat().st_size,
        "sha256": model_fingerprint(str(model)),
        "inputs": inputs,
        "outputs": outputs,
        "dynamic_inputs": dynamic_inputs,
        "notes": [],
    }
    if dynamic_inputs:
        info["notes"].append(
            "Dynamic input shapes detected in: "
            + ", ".join(dynamic_inputs)
            + ". QNN HTP, Vitis AI and Intel NPU prefer static shapes; use fixed shapes or tune with a fixed batch."
        )
    if any(item["type"] == "tensor(float)" for item in inputs) and driver.hardware.has_npu:
        info["notes"].append(
            "Float32 inputs detected. Qualcomm HTP and AMD Ryzen AI NPUs give their best performance with "
            "quantized (QDQ INT8/INT16) models; use --atol/--rtol when verifying quantized outputs."
        )
    if args.json:
        print(json_dumps(info))
        return 0
    print(f"Model: {model}")
    print(f"Size: {info['size_bytes']} bytes | SHA-256: {info['sha256'][:16]}...")
    print("Inputs:")
    print(
        format_table(
            ["Name", "Shape", "Type"],
            [[i["name"], str(i["shape"]), i["type"]] for i in inputs],
        )
    )
    print("Outputs:")
    print(
        format_table(
            ["Name", "Shape", "Type"],
            [[o["name"], str(o["shape"]), o["type"]] for o in outputs],
        )
    )
    for note in info["notes"]:
        print(f"note: {note}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    driver = _load_driver()
    options = _options_from_args(args)
    cache_dir = _cache_dir_from_args(args)
    tuned_preference: Optional[str] = None
    if args.provider is None and not args.no_tune:
        tuned_preference = lookup_tuned_provider(driver, args.model, mode=args.mode)
    effective_provider = args.provider or tuned_preference
    bundle = driver.create_session(
        args.model,
        provider=effective_provider,
        mode=args.mode,
        cache_dir=cache_dir,
        provider_options=options or None,
        allow_fallback=not args.no_fallback,
        strict_npu=args.strict_npu,
        low_memory=bool(args.low_memory),
        stage_mb=float(args.stage_mb),
        memory_budget_mb=args.memory_budget_mb,
        max_loaded_stages=args.max_loaded_stages,
    )
    feeds, random_names = build_feeds(
        bundle,
        input_args=args.input,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    outputs = driver.run_once(bundle, feeds)
    summaries = summarize_outputs(outputs, bundle)
    lowram_stats = bundle.session.stats() if getattr(bundle.session, "is_lowram", False) else None
    saved_path: Optional[str] = None
    if args.output:
        out_path = Path(args.output)
        if out_path.suffix.lower() != ".npz":
            out_path = out_path.with_suffix(out_path.suffix + ".npz") if out_path.suffix else out_path.with_suffix(".npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        names = [meta.name for meta in bundle.session.get_outputs()]
        np.savez(out_path, **{name: np.asarray(value) for name, value in zip(names, outputs)})
        saved_path = str(out_path)

    payload = {
        "model": str(args.model),
        "requested_provider": args.provider,
        "tuned_provider_preference": tuned_preference,
        "provider": {
            "id": bundle.provider_id,
            "name": bundle.provider_name,
            "tier": bundle.tier,
            "ep_name": bundle.ep_name,
            "ep_used": bundle.ep_used,
            "mode": bundle.mode,
        },
        "session_mode": bundle.session_mode,
        "provider_options": bundle.options,
        "cache_retry": bundle.cache_retry,
        "attempts": [a.to_dict() for a in bundle.attempts],
        "random_inputs": random_names,
        "outputs": summaries,
        "saved_output": saved_path,
    }
    if lowram_stats is not None:
        payload["low_memory"] = lowram_stats
    if args.json:
        print(json_dumps(payload))
        return 0

    print(f"Model: {args.model}")
    print(
        f"Provider: {bundle.provider_id} - {bundle.provider_name} [{bundle.tier}] "
        f"(EP: {bundle.ep_name}, in use: {', '.join(bundle.ep_used) or 'unknown'})"
    )
    print(f"Mode: {bundle.session_mode} | loaded in {format_ms(bundle.load_ms)}")
    if lowram_stats is not None:
        print(_lowram_line(lowram_stats))
    if bundle.cache_retry:
        print("Note: the provider rejected cache options; the session was created without provider cache.")
    if tuned_preference:
        print(f"Tuning cache preference: {tuned_preference}")
    if len(bundle.attempts) > 1 or any(not a.success for a in bundle.attempts):
        print("Selection attempts:")
        for line in _attempts_lines(bundle.attempts):
            print(line)
    if random_names:
        print("Synthetic random inputs used for: " + ", ".join(random_names) + f" (seed={args.seed})")
    print("Outputs:")
    for item in summaries:
        stats = ""
        if "min" in item:
            stats = f" | min={item['min']:.5g} max={item['max']:.5g} mean={item['mean']:.5g}"
        print(f"  - {item['name']}: shape={item['shape']} dtype={item['dtype']}{stats}")
        if "preview" in item:
            print(f"    preview: {item['preview']}")
    if saved_path:
        print(f"Saved outputs to {saved_path}")
    return 0


def _validate_runs_warmup(runs: int, warmup: int) -> None:
    if runs < 1:
        raise ValueError("--runs must be at least 1")
    if warmup < 0:
        raise ValueError("--warmup must not be negative")


def _validate_trials(trials: int) -> None:
    if trials < 1:
        raise ValueError("--trials must be at least 1")


def cmd_bench(args: argparse.Namespace) -> int:
    _validate_runs_warmup(args.runs, args.warmup)
    _validate_trials(getattr(args, "trials", 3))
    driver = _load_driver()
    options = _options_from_args(args)
    trials = getattr(args, "trials", 3)
    concurrency = getattr(args, "concurrency", 1)
    results = benchmark_model(
        driver,
        args.model,
        provider=args.provider,
        strict_npu=args.strict_npu,
        mode=args.mode,
        cache_dir=_cache_dir_from_args(args),
        provider_options=options or None,
        runs=args.runs,
        warmup=args.warmup,
        atol=args.atol,
        rtol=args.rtol,
        seed=args.seed,
        batch_size=args.batch_size,
        trials=trials,
        concurrency=concurrency,
    )
    payload = {
        "model": str(args.model),
        "mode": args.mode,
        "runs": args.runs,
        "warmup": args.warmup,
        "trials": trials,
        "concurrency": concurrency,
        "results": [r.to_dict() for r in results],
    }
    if args.json:
        print(json_dumps(payload))
        return 0
    print(
        f"Benchmark: {args.model} | mode={args.mode} | warmup={args.warmup} "
        f"runs={args.runs} trials={trials}"
    )
    print(_render_benchmark_table(results))
    eligible = [r for r in results if r.ok and (r.parity is None or r.parity.ok)]
    if eligible:
        fastest = min(eligible, key=lambda r: r.median_ms or float("inf"))
        baseline = next((r for r in results if r.provider_id == "cpu" and r.ok), None)
        if baseline and baseline.median_ms and fastest.median_ms and fastest.provider_id != "cpu":
            print(
                f"\nFastest verified provider: {fastest.provider_id} "
                f"({baseline.median_ms / fastest.median_ms:.2f}x vs CPU, median)."
            )
        else:
            print("\nFastest verified provider: cpu (no accelerator beat the CPU on this model).")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    _validate_runs_warmup(args.runs, args.warmup)
    _validate_trials(getattr(args, "trials", 3))
    driver = _load_driver()
    options = _options_from_args(args)
    trials = getattr(args, "trials", 3)
    min_improvement = getattr(args, "min_improvement", 0.05)
    concurrency = getattr(args, "concurrency", 1)
    outcome = tune_model(
        driver,
        args.model,
        provider=args.provider,
        strict_npu=args.strict_npu,
        mode=args.mode,
        cache_dir=_cache_dir_from_args(args),
        provider_options=options or None,
        runs=args.runs,
        warmup=args.warmup,
        atol=args.atol,
        rtol=args.rtol,
        seed=args.seed,
        batch_size=args.batch_size,
        write_cache=not args.no_cache_write,
        trials=trials,
        min_improvement=min_improvement,
        concurrency=concurrency,
    )
    payload = {"model": str(args.model), **outcome.to_dict()}
    if args.json:
        print(json_dumps(payload))
        return 0 if outcome.selected is not None else 1
    print(
        f"Auto-tune: {args.model} | mode={args.mode} | warmup={args.warmup} "
        f"runs={args.runs} trials={trials} min_improvement={min_improvement}"
    )
    print(_render_benchmark_table(outcome.results))
    if outcome.selection:
        print(f"\nSelection method: {outcome.selection.get('method')} - {outcome.selection.get('reason')}")
    if outcome.selected is not None:
        speedup = outcome.speedup_vs_cpu
        speedup_text = f", {speedup:.2f}x vs CPU" if speedup is not None else ""
        print(f"\nSelected: {outcome.selected.provider_id} - {outcome.selected.provider_name}{speedup_text}")
        print(
            "Execution attribution: unverified by timing; run `anynpu profile MODEL` to "
            "confirm NPU_FULL/GPU_FULL/CPU_FULL/HYBRID/FALLBACK."
        )
        if outcome.cache_written and outcome.cache_path:
            print(f"Saved tuning winner to {outcome.cache_path}; `anynpu run` will prefer it for this model/machine/mode.")
        elif outcome.cache_error:
            print(f"Could not write tuning cache: {outcome.cache_error}")
        elif args.no_cache_write:
            print("Tuning cache write disabled (--no-cache-write).")
    else:
        print("\nNo candidate produced outputs within tolerance; nothing was cached.")
    return 0 if outcome.selected is not None else 1


def cmd_capabilities(args: argparse.Namespace) -> int:
    driver = _load_driver()
    provider_ids = [args.provider] if getattr(args, "provider", None) else None
    report = capabilities_report(driver, provider_ids)
    conformance = []
    if getattr(args, "health_check", False):
        if provider_ids:
            targets = provider_ids
        else:
            targets = [
                row["spec"].id
                for row in driver.statuses()
                if row["availability"].available
            ]
        for provider_id in targets:
            conformance.append(
                run_provider_conformance(driver, provider_id, runs=1, warmup=0)
            )
    payload = {**report, "conformance": conformance}
    if args.json:
        print(json_dumps(payload))
        return 0
    rows = []
    for cap in report.get("providers", []):
        validation = cap.get("validation", {})
        rows.append(
            [
                cap["provider_id"],
                cap["tier"],
                cap["inference_status"],
                ",".join(cap.get("dtypes", [])),
                ",".join(cap.get("quantization_formats", [])) or "-",
                str(cap.get("dynamic_shapes")),
                str(cap.get("graph_compilation")),
                "yes" if cap.get("training", {}).get("supported") else "no",
                validation.get("execution_attribution", "requires_profile"),
            ]
        )
    print(
        format_table(
            ["Provider", "Tier", "Inference", "Dtypes", "Quantization", "Dynamic", "Compile", "Backend training", "Attribution"],
            rows,
        )
    )
    for cap in report.get("providers", []):
        for note in cap.get("notes", []):
            print(f"note ({cap['provider_id']}): {note}")
    native = report.get("native_core") or {}
    if native.get("available"):
        print(f"Rust native core: available (ABI {native.get('abi_version')}) at {native.get('path')}")
    else:
        print(f"Rust native core: unavailable ({native.get('error', 'not built')})")
    for item in report.get("plugin_diagnostics", []) or []:
        print(
            f"plugin diagnostic: {item.get('plugin')} [{item.get('stage')}] "
            f"{item.get('error_type')}: {item.get('error')}"
        )
    for entry in conformance:
        print(
            f"conformance {entry.get('provider_id')}: {entry.get('status')} "
            f"({entry.get('elapsed_ms')} ms)"
        )
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    _validate_runs_warmup(args.runs, args.warmup)
    driver = _load_driver()
    options = _options_from_args(args)
    profile = profile_provider_execution(
        driver,
        args.model,
        provider=args.provider,
        strict_npu=args.strict_npu,
        allow_fallback=not args.no_fallback,
        mode=args.mode,
        cache_dir=_cache_dir_from_args(args),
        provider_options=options or None,
        runs=args.runs,
        warmup=args.warmup,
        seed=args.seed,
        batch_size=args.batch_size,
        output_path=args.output,
    )
    payload = {"model": str(args.model), **profile.to_dict()}
    if args.json:
        print(json_dumps(payload))
        return 0
    print(f"Profile: {args.model}")
    print(
        f"Provider: {profile.provider_id} ({profile.provider_name}, {profile.tier}) | "
        f"EP: {profile.ep_name} | state: {profile.execution_state}"
    )
    print(
        f"Nodes: {profile.unique_nodes} unique / {profile.node_executions} executions | "
        f"target coverage {profile.target_coverage_percent:.1f}% | partitions: {profile.partition_count}"
    )
    if profile.nodes_by_provider:
        print("Nodes by provider: " + ", ".join(f"{k}={v}" for k, v in profile.nodes_by_provider.items()))
    print(
        f"CPU fallback: {profile.cpu_fallback} | other accelerator fallback: "
        f"{profile.fallback_to_other_accelerator} | attribution available: {profile.attribution_available}"
    )
    print(
        f"Session load: {profile.session_load_ms} ms | backend init: {profile.backend_init_ms} ms | "
        f"mean model_run: {profile.model_run_ms} ms | transfer overhead: {profile.transfer_overhead_ms} ms "
        f"({profile.transfer_event_count} events)"
    )
    if profile.operations:
        rows = [
            [
                item["op_name"],
                item["provider"],
                str(item["executions"]),
                str(item["mean_ms"]),
                str(item["total_ms"]),
            ]
            for item in profile.operations[:25]
        ]
        print(format_table(["Op", "Provider", "Execs", "Mean ms", "Total ms"], rows))
    for note in profile.notes:
        print(f"note: {note}")
    if profile.trace_path:
        print(f"Raw trace: {profile.trace_path}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    _validate_runs_warmup(args.runs, args.warmup)
    driver = _load_driver()
    model = tiny_model_path()
    options = _options_from_args(args)
    results = benchmark_model(
        driver,
        str(model),
        provider=args.provider,
        strict_npu=args.strict_npu,
        mode=args.mode,
        cache_dir=_cache_dir_from_args(args),
        provider_options=options or None,
        runs=args.runs,
        warmup=args.warmup,
        atol=args.atol,
        rtol=args.rtol,
        seed=args.seed,
    )
    payload = {
        "model": str(model),
        "bundled_demo_model": "tiny_mlp (2-layer MLP: 8 -> 16 -> 4)",
        "mode": args.mode,
        "results": [r.to_dict() for r in results],
    }
    if args.json:
        print(json_dumps(payload))
        return 0
    print("AnyNPU bundled demo: a tiny 8 -> 16 -> 4 MLP with static shapes.")
    print(f"Benchmark: mode={args.mode} | warmup={args.warmup} runs={args.runs}")
    print(_render_benchmark_table(results))
    print(
        "\nTiny models often favour CPU after launch overhead; run `anynpu tune <your_model.onnx>` "
        "on real workloads to see where the NPU wins."
    )
    print("Next: anynpu doctor | anynpu tune <your_model.onnx> | anynpu train --demo")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    if args.demo:
        result = run_training_demo(
            requested_device=args.device,
            epochs=args.epochs,
            steps_per_epoch=args.steps,
            batch_size=args.batch_size_train,
            verbose=not args.json,
            trials=args.trials,
            search_budget_s=args.search_budget,
            trial_steps=args.trial_steps,
            finalist_steps=args.finalist_steps,
            policy_path=args.policy,
            save_policy_path=args.save_policy,
            search_report_path=args.search_report,
        )
        if args.json:
            print(json_dumps(result.to_dict()))
        else:
            print("")
            print(
                f"Demo result: {result.device_id} ({result.device_name}) | "
                f"loss {result.initial_loss:.4f} -> {result.final_loss:.4f} | "
                f"val accuracy {result.val_accuracy * 100:.1f}% | {result.total_steps} steps | "
                f"{result.elapsed_s:.2f}s ({result.samples_per_s:.0f} samples/s) | policy {result.policy_label}"
            )
            if result.saved_policy:
                print(f"Saved policy: {result.saved_policy}")
            if result.search_report:
                print(f"Search report: {result.search_report}")
            if result.kind != "npu":
                print(
                    "Note: this demo ran on the best available PyTorch device, which is not an NPU. "
                    "Native NPU training needs a PyTorch NPU plugin (torch_npu for Ascend, torch_mlu for Cambricon); "
                    "on Apple Silicon the ANE is used by AnyNPU inference, while PyTorch training uses MPS/CPU."
                )
        return 0
    if args.script:
        code = run_training_script(args.script, args.script_args, requested_device=args.device)
        return int(code)
    report = training_report()
    acceleration: Optional[Dict[str, Any]] = None
    training_capabilities: Optional[Dict[str, Any]] = None
    if report.torch_available:
        try:
            acceleration = acceleration_report(requested_device=args.device)
        except Exception:
            acceleration = None
        try:
            training_capabilities = probe_training_capabilities(args.device).to_dict()
        except Exception:
            training_capabilities = None
    if args.json:
        payload = report.to_dict()
        if acceleration is not None:
            payload["acceleration"] = acceleration
        if training_capabilities is not None:
            payload["training_capabilities"] = training_capabilities
        print(json_dumps(payload))
        return 0
    if not report.torch_available:
        for note in report.notes:
            print(note)
        return 0
    print(f"PyTorch {report.torch_version} | selected training device: {report.selected_device}")
    rows = []
    for device in report.devices:
        rows.append(
            [
                device.id,
                device.kind,
                "READY" if device.available else "-",
                device.backend,
                truncate(device.reason, 70) if device.reason else device.name,
            ]
        )
    print(format_table(["Device", "Kind", "Status", "Backend", "Name / reason"], rows))
    for note in report.notes:
        print(f"note: {note}")
    if acceleration is not None:
        precisions = "/".join(acceleration.get("precision_options") or [])
        flags = []
        for key, label in (
            ("supports_fused_optimizer", "fused AdamW"),
            ("supports_optimizer_foreach", "foreach AdamW"),
            ("supports_tf32", "TF32"),
            ("supports_mkldnn_control", "oneDNN toggle"),
            ("supports_channels_last", "channels_last"),
            ("supports_compile", "torch.compile"),
            ("supports_grad_scaler", "GradScaler"),
        ):
            flags.append(f"{label}={'yes' if acceleration.get(key) else 'no'}")
        print(
            f"Acceleration ({acceleration.get('device_id')}): precision={precisions} | "
            f"threads={acceleration.get('cpu_threads')} "
            f"(logical {acceleration.get('logical_cores')}, physical {acceleration.get('physical_cores')}) | "
            + " | ".join(flags)
        )
    if training_capabilities is not None:
        print(
            f"Training capabilities ({training_capabilities['device_id']}): "
            f"mode={training_capabilities['training_mode']} | "
            f"gradients={'verified' if training_capabilities['gradient_support_verified'] else 'not verified'} | "
            f"mixed precision={'verified (' + str(training_capabilities['mixed_precision_dtype']) + ')' if training_capabilities['mixed_precision_verified'] else 'not verified'} | "
            f"LoRA={training_capabilities['lora_status']} | "
            f"inference and training declarations are separate"
        )
    print(
        "\nRun `anynpu train --demo` for a built-in training test, "
        "`anynpu train --demo --trials 100` to search acceleration policies, or `anynpu train script.py`."
    )
    return 0


def cmd_train_head(args: argparse.Namespace) -> int:
    """Train a linear classifier head on NPU-extracted frozen-backbone features."""
    driver = _load_driver()
    options = _options_from_args(args)
    cache_dir = _cache_dir_from_args(args)
    batch_size = int(args.batch_size) if args.batch_size else 32

    if args.demo:
        model_path: Path = tiny_features_model_path()
        dataset_text = "<synthetic demo>"
        X = np.random.default_rng(args.seed).standard_normal((384, 8)).astype(np.float32)
        extraction = extract_features(
            driver,
            str(model_path),
            X,
            batch_size=batch_size,
            provider=args.provider,
            mode=args.mode,
            cache_dir=cache_dir,
            provider_options=options or None,
            strict_npu=args.strict_npu,
            output_index=args.output_index,
        )
        # Labels are a linear rule over the extracted features so a linear head
        # can learn them; this is a smoke demo of the plumbing, not a benchmark.
        if extraction.feature_dim >= 2:
            labels = (extraction.features[:, 0] + extraction.features[:, 1] > 0).astype(np.int64)
        else:
            labels = (extraction.features[:, 0] > 0).astype(np.int64)
        training = train_linear_head(
            extraction.features,
            labels,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        outcome = HeadTrainingOutcome(extraction=extraction, training=training)
    else:
        if not args.model or not args.data:
            raise HeadTrainingError(
                "train-head needs MODEL and DATA.npz (with arrays 'X' and 'y'), or use --demo."
            )
        model_path = Path(args.model).expanduser()
        data_path = Path(args.data).expanduser()
        dataset_text = str(data_path)
        if not data_path.is_file():
            raise HeadTrainingError(f"Dataset file not found: {data_path}")
        try:
            with np.load(str(data_path), allow_pickle=True) as data:
                if "X" not in data.files or "y" not in data.files:
                    raise HeadTrainingError(
                        f"Dataset {data_path} must be an .npz containing arrays 'X' and 'y' "
                        f"(found: {', '.join(data.files) or 'nothing'})."
                    )
                X = np.asarray(data["X"])
                y = np.asarray(data["y"])
        except HeadTrainingError:
            raise
        except Exception as exc:
            raise HeadTrainingError(f"Could not read dataset {data_path}: {truncate(str(exc), 300)}") from exc
        outcome = train_head(
            driver,
            str(model_path),
            X,
            y,
            batch_size=batch_size,
            provider=args.provider,
            mode=args.mode,
            cache_dir=cache_dir,
            provider_options=options or None,
            strict_npu=args.strict_npu,
            output_index=args.output_index,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )

    saved_path: Optional[str] = None
    if args.output:
        target = Path(args.output).expanduser()
        if not target.suffix:
            target = target.with_suffix(".npz")
        outcome.head.save(target)
        saved_path = str(target)

    payload = {
        "model": str(model_path),
        "dataset": dataset_text,
        "demo": bool(args.demo),
        "training_kind": "accelerator_feature_extraction_plus_cpu_linear_head",
        **outcome.to_dict(),
        "saved_head": saved_path,
    }
    if args.json:
        print(json_dumps(payload))
        return 0

    extraction = outcome.extraction
    training = outcome.training
    print("Frozen-backbone head training")
    print(
        "Mode: accelerator feature extraction (frozen backbone) + CPU linear-head training; "
        "not end-to-end accelerator backpropagation."
    )
    print(f"Backbone: {model_path}" + (" (bundled tiny feature extractor)" if args.demo else ""))
    if args.demo:
        print(f"Dataset: synthetic demo ({extraction.samples} samples; labels derived from the extracted features)")
    else:
        print(f"Dataset: {dataset_text} ({extraction.samples} samples)")
    print(
        f"Features: {extraction.samples} x {extraction.feature_dim} from output {extraction.output_name!r} "
        f"on {extraction.provider_id} ({extraction.provider_name}, {extraction.tier}) "
        f"in {format_ms(extraction.extract_ms)}"
    )
    if extraction.cache_retry:
        print("Note: the provider rejected cache options; features were extracted without provider cache.")
    val_text = (
        f"{training.val_accuracy * 100:.1f}%" if training.val_accuracy is not None else "n/a (no holdout)"
    )
    print(
        f"Head: {training.epochs} epochs | loss {training.initial_loss:.4f} -> {training.final_loss:.4f} | "
        f"train accuracy {training.train_accuracy * 100:.1f}% | val accuracy {val_text} | "
        f"trained in {format_ms(training.train_ms)}"
    )
    print(f"Classes: {training.head.classes}")
    if saved_path:
        print(f"Saved head to {saved_path}")
    else:
        print("Head not saved (pass --output head.npz to save it).")
    print(
        "Note: the backbone ran frozen on the accelerator; only the linear head was optimized (on CPU). "
        "This is transfer learning / linear probing, not end-to-end NPU backpropagation."
    )
    return 0


def _parse_shape_overrides(items: Sequence[str]) -> Dict[str, List[int]]:
    shapes: Dict[str, List[int]] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--shape {item!r} must use INPUT=d0,d1,... (e.g. input=1,3,224,224)")
        name, raw = item.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"--shape {item!r} has an empty input name")
        shapes[name] = _parse_dim_list(raw, item)
    return shapes


def _parse_dim_list(raw: str, label: str) -> List[int]:
    text = raw.strip().lower().replace("x", ",").replace(" ", ",")
    parts = [part for part in text.split(",") if part]
    if not parts:
        raise ValueError(f"{label!r} has no dimensions")
    try:
        dims = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"{label!r} dimensions must be integers") from exc
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"{label!r} dimensions must be positive")
    return dims


def _parse_import_shapes(items: Sequence[str]) -> Dict[str, List[int]]:
    shapes: Dict[str, List[int]] = {}
    for item in items or []:
        if "=" in item:
            name, raw = item.split("=", 1)
            name = name.strip()
            if not name:
                raise ValueError(f"--input-shape {item!r} has an empty argument name")
            shapes[name] = _parse_dim_list(raw, item)
        else:
            if "" in shapes:
                raise ValueError(
                    "Only one bare --input-shape is allowed; use --input-shape NAME=d0,d1,... for multi-input models."
                )
            shapes[""] = _parse_dim_list(item, item)
    return shapes


def cmd_import(args: argparse.Namespace) -> int:
    """Import or convert a model into a portable AnyNPU bundle directory."""
    input_shapes = _parse_import_shapes(args.input_shape)
    report = import_model(
        args.source,
        args.output,
        fmt=args.format,
        task=args.task,
        input_shapes=input_shapes or None,
        name=args.name,
        force=args.force,
    )
    payload = report.to_dict()
    steps = [step.replace("BUNDLE", report.output_dir) for step in report.next_steps]
    payload["next_steps"] = steps
    if args.json:
        print(json_dumps(payload))
        return 0
    print("Model imported into AnyNPU bundle")
    print(f"Bundle: {report.output_dir}")
    print(f"Name: {report.name} | framework: {report.framework} | entry: {report.model}")
    print(f"Source: {report.source}")
    if report.task:
        print(f"Task: {report.task}")
    print(f"Size: {report.size_bytes} bytes in {len(report.files)} file(s)")
    if report.inputs:
        print("Inputs:")
        print(
            format_table(
                ["Name", "Shape", "Type"],
                [[item.get("name"), str(item.get("shape")), str(item.get("type", ""))] for item in report.inputs],
            )
        )
    if report.outputs:
        print("Outputs:")
        print(
            format_table(
                ["Name", "Shape"],
                [[item.get("name"), str(item.get("shape"))] for item in report.outputs],
            )
        )
    for note in report.notes:
        print(f"note: {note}")
    print("Next steps:")
    for step in steps:
        print(f"  {step}")
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    """Run any supported model: ONNX/bundle, Hugging Face pipeline, TorchScript, sklearn."""
    cache_dir = _cache_dir_from_args(args)
    options = _options_from_args(args)
    model = AutoModel.load(
        args.model,
        task=args.task,
        device=args.device,
        provider=args.provider,
        mode=args.mode,
        cache_dir=cache_dir,
        provider_options=options or None,
        strict_npu=args.strict_npu,
        low_memory=bool(args.low_memory),
        stage_mb=float(args.stage_mb),
        memory_budget_mb=args.memory_budget_mb,
        max_loaded_stages=args.max_loaded_stages,
    )
    desc = model.describe()
    framework = desc["framework"]
    named_items: List[tuple] = []
    for item in args.input or []:
        if "=" in item:
            name, value = item.split("=", 1)
            name = name.strip()
            if not name:
                raise ValueError(f"--input {item!r} has an empty name")
            named_items.append((name, value))
        else:
            named_items.append((None, item))

    if framework == "hf":
        raw_values: List[Any] = []
        for _, value in named_items:
            raw_values.append(value)
        raw_values.extend(args.inputs)
        if not raw_values:
            raise UniversalModelError(
                "Hugging Face pipeline models need at least one input, e.g. "
                'anynpu infer MODEL "your text or file path" (use --task if the task cannot be inferred).'
            )
        result = model.predict_json(*raw_values)
    elif framework == "sklearn":
        texts = [value for _, value in named_items] + list(args.inputs)
        if not texts:
            raise UniversalModelError(
                "scikit-learn models need a numeric input, e.g. anynpu infer MODEL '[[1,2,3,4]]' or @samples.npy."
            )
        arrays = [parse_numeric_input(value) for value in texts]
        if len(arrays) == 1:
            data_input: Any = arrays[0]
        else:
            try:
                data_input = np.stack(arrays, axis=0)
            except Exception as exc:
                raise UniversalModelError(f"Could not stack multiple inputs into a batch: {exc}") from exc
        result = model.predict_json(data_input, predict_proba=args.proba)
    elif framework == "torchscript":
        arg_names = [item.get("name") for item in desc.get("inputs") or []]
        if named_items and any(name is None for name, _ in named_items):
            raise UniversalModelError(
                "For TorchScript use either --input NAME=VALUE for every argument or positional numeric values, not both."
            )
        if named_items:
            mapping = {name: parse_numeric_input(value) for name, value in named_items}
            unknown = [name for name in mapping if name not in arg_names]
            if unknown:
                raise UniversalModelError(
                    f"Unknown TorchScript input(s): {', '.join(unknown)}. Arguments: {', '.join(str(n) for n in arg_names)}."
                )
            missing = [name for name in arg_names if name not in mapping]
            if missing:
                raise UniversalModelError(
                    "Missing TorchScript input(s): "
                    + ", ".join(f"--input {name}=..." for name in missing)
                )
            values = [mapping[name] for name in arg_names]
        else:
            values = [parse_numeric_input(value) for value in args.inputs]
        if not values:
            raise UniversalModelError(
                "TorchScript models need numeric inputs, e.g. anynpu infer MODEL '[[1,2,3,4]]' or @input.npy."
            )
        result = model.predict_json(*values)
    elif framework == "onnx":
        input_names = [item["name"] for item in desc.get("inputs") or []]
        values_map: Dict[str, Any] = {}
        positional: List[Any] = []
        for name, value in named_items:
            parsed = parse_numeric_input(value)
            if name is None:
                positional.append(parsed)
            else:
                values_map[name] = parsed
        for value in args.inputs:
            positional.append(parse_numeric_input(value))
        if positional:
            if values_map:
                remaining = [name for name in input_names if name not in values_map]
                if len(positional) > len(remaining):
                    raise UniversalModelError(
                        f"Too many positional inputs; model inputs are: {', '.join(input_names)}."
                    )
                for name, value in zip(remaining, positional):
                    values_map[name] = value
            elif len(positional) == 1 and len(input_names) == 1:
                values_map[input_names[0]] = positional[0]
            elif len(positional) == len(input_names):
                for name, value in zip(input_names, positional):
                    values_map[name] = value
            else:
                raise UniversalModelError(
                    f"Provide --input NAME=VALUE, or {len(input_names)} positional array(s) for: {', '.join(input_names)}."
                )
        result = model.predict_json(values_map or None, seed=args.seed, batch_size=args.batch_size)
    else:  # pragma: no cover
        raise UniversalModelError(f"Unsupported framework {framework!r}")

    payload = {
        "model": desc.get("name") or str(args.model),
        "requested": str(args.model),
        **desc,
        **result,
    }
    if args.json:
        print(json_dumps(payload))
        return 0
    print(f"Model: {payload['model']} | framework: {framework} | device: {desc.get('device', '?')}")
    if desc.get("task"):
        print(f"Task: {desc['task']}")
    provider_info = desc.get("provider")
    if isinstance(provider_info, dict):
        print(
            f"Provider: {provider_info.get('id')} ({provider_info.get('tier')}) | "
            f"EPs in use: {', '.join(provider_info.get('ep_used') or []) or 'unknown'}"
        )
    lowram_info = desc.get("low_memory")
    if isinstance(lowram_info, dict):
        print(_lowram_line(lowram_info))
    if payload.get("random_inputs"):
        print("Synthetic random inputs used for: " + ", ".join(payload["random_inputs"]))
    print("Outputs:")
    rendered = json.dumps(payload.get("outputs"), indent=2, ensure_ascii=False, default=str)
    print(rendered if len(rendered) <= 6000 else rendered[:6000] + "\n... (truncated; use --json for full output)")
    return 0


def _resolve_llm_backend(requested: str, rust_info: Dict[str, Any]) -> str:
    requested = (requested or "auto").strip().lower()
    if requested in ("rust", "torch"):
        return requested
    torch_info = torch_llm_info()
    if torch_info.get("available") and torch_info.get("cuda_available"):
        return "torch"
    machine = platform.machine().lower()
    arm = machine.startswith("arm") or machine in ("aarch64", "arm64")
    if rust_info.get("available") and arm:
        return "rust"
    if torch_info.get("available"):
        return "torch"
    if rust_info.get("available"):
        return "rust"
    return "torch"


def _cmd_llm_torch(args: argparse.Namespace, action: str) -> int:
    """Handle llm generate/bench using the PyTorch accelerator backend."""
    model_dir = str(args.model)
    local_only = Path(model_dir).expanduser().exists()
    prompt_ids_text = getattr(args, "prompt_ids", None)
    prompt: Any
    if prompt_ids_text:
        prompt = [
            int(part.strip()) for part in prompt_ids_text.split(",") if part.strip()
        ]
        if not prompt:
            raise ValueError("--prompt-ids is empty")
    else:
        prompt_text = getattr(args, "prompt", None)
        if not prompt_text:
            raise ValueError("Provide --prompt TEXT or --prompt-ids ID,ID,...")
        prompt = str(prompt_text)
    if action == "generate":
        with TorchLlmEngine(
            model_dir,
            device=getattr(args, "device", "auto"),
            dtype=getattr(args, "dtype", "auto"),
            attn_implementation=getattr(args, "attn_implementation", "auto"),
            local_files_only=local_only,
            compile=getattr(args, "compile", None),
        ) as engine:
            tokens = engine.encode_prompt(prompt)
            output = engine.generate_tokens(
                tokens,
                args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k or None,
                top_p=args.top_p or None,
                seed=args.seed,
                repeat_penalty=getattr(args, "repeat_penalty", 1.0),
            )
            if engine.tokenizer is not None:
                output["text"] = engine.decode_tokens(output["tokens"])
            output["tokenizer"] = "hf" if engine.tokenizer is not None else "none"
            output["engine"] = engine.stats()
            if args.json:
                print(json_dumps(output))
            else:
                print(f"text: {output.get('text', '')}")
                print(f"tokens: {output.get('tokens')}")
                print(
                    f"finish={output.get('finish_reason')} prompt_tokens={output.get('prompt_tokens')} "
                    f"generated_tokens={output.get('generated_tokens')} "
                    f"prefill_ms={output.get('prefill_ms')} decode_ms={output.get('decode_ms')} "
                    f"total_ms={output.get('total_ms')} tokenizer={output.get('tokenizer')} "
                    f"backend=torch device={output.get('device')}"
                )
        return 0
    report = benchmark_torch_generation(
        model_dir,
        prompt,
        batch_sizes=getattr(args, "batch_sizes", "1"),
        max_new_tokens=args.max_tokens,
        runs=args.runs,
        warmup=args.warmup,
        device=getattr(args, "device", "auto"),
        dtype=getattr(args, "dtype", "auto"),
        attn_implementation=getattr(args, "attn_implementation", "auto"),
        local_files_only=local_only,
        compile=getattr(args, "compile", None),
    )
    payload = {
        "model": model_dir,
        "tokenizer": "hf" if report.get("stats", {}).get("tokenizer") == "hf" else "none",
        **report,
    }
    if args.json:
        print(json_dumps(payload))
    else:
        stats = report.get("stats", {})
        print(
            f"LLM bench (torch): {model_dir} | backend=torch device={stats.get('device')} "
            f"dtype={stats.get('dtype')} attention={stats.get('attention')} "
            f"max_tokens={args.max_tokens} runs={args.runs} warmup={args.warmup}"
        )
        for row in report.get("results", []):
            util = (
                f"gpu_util={row['gpu_utilization_avg_pct']}%/max={row['gpu_utilization_max_pct']}%"
                if row.get("gpu_utilization_avg_pct") is not None
                else "gpu_util=n/a"
            )
            print(
                f"  batch={row['batch']}: median tokens/s={row['median_tokens_per_s']:.2f} "
                f"best={row['best_tokens_per_s']:.2f} decode_ms={row['median_decode_ms']:.2f} {util}"
            )
        best = report.get("best")
        if best:
            print(
                f"best: batch={best['batch']} median tokens/s={best['median_tokens_per_s']:.2f} "
                f"best_run={best['best_tokens_per_s']:.2f} mode={report.get('mode')}"
            )
    return 0


def cmd_llm(args: argparse.Namespace) -> int:
    action = getattr(args, "llm_command", None)
    info = llm_info()
    torch_info = torch_llm_info()
    if action == "info":
        if args.json:
            print(json_dumps({**info, "torch_backend": torch_info}))
            return 0 if info.get("available") else 1
        print(f"Rust LLM runtime: {'available' if info.get('available') else 'unavailable'}")
        if info.get("error"):
            print(f"error: {info['error']}")
        if info.get("supported_architectures"):
            print("Supported architectures: " + ", ".join(info["supported_architectures"]))
        for name, status in sorted((info.get("features") or {}).items()):
            print(f"  {name}: {status}")
        if info.get("notes"):
            print(f"note: {info['notes']}")
        torch_state = "available" if torch_info.get("available") else "unavailable"
        if torch_info.get("cuda_available"):
            torch_state += f" (CUDA: {torch_info.get('cuda_device', 'gpu')})"
        elif torch_info.get("mps_available"):
            torch_state += " (MPS)"
        print(f"PyTorch accelerator LLM backend: {torch_state}")
        if torch_info.get("error"):
            print(f"torch backend error: {torch_info['error']}")
        return 0 if info.get("available") else 1
    if action not in ("generate", "bench"):
        raise ValueError("Use `anynpu llm info`, `anynpu llm generate MODEL ...` or `anynpu llm bench MODEL ...`.")
    backend = _resolve_llm_backend(getattr(args, "backend", "auto"), info)
    if backend == "torch":
        return _cmd_llm_torch(args, action)
    if not info.get("available"):
        raise ValueError(f"Rust LLM runtime is unavailable: {info.get('error')}")
    if getattr(args, "quantize_q8", False) and getattr(args, "quantize_q4", False):
        raise ValueError("Use either --quantize-q8 or --quantize-q4, not both.")
    # parse prompt ids if given
    prompt = getattr(args, "prompt", None)
    prompt_ids_text = getattr(args, "prompt_ids", None)
    tokenizer = None
    if prompt_ids_text:
        prompt_input: Any = [
            int(part.strip()) for part in prompt_ids_text.split(",") if part.strip()
        ]
        if not prompt_input:
            raise ValueError("--prompt-ids is empty")
    else:
        if not prompt:
            raise ValueError("Provide --prompt TEXT or --prompt-ids ID,ID,...")
        prompt_input = prompt
        if getattr(args, "tokenizer", "auto") != "byte":
            tokenizer = load_hf_tokenizer(args.model)
            if tokenizer is None and getattr(args, "tokenizer", "auto") == "hf":
                raise ValueError(
                    "Could not load a Hugging Face tokenizer from the model directory"
                )
    with RustLlmEngine(
        args.model,
        quantize_q8=getattr(args, "quantize_q8", False),
        quantize_q4=getattr(args, "quantize_q4", False),
        threads=getattr(args, "threads", 0),
        repeat_penalty=getattr(args, "repeat_penalty", 1.0),
        kv_blocks=getattr(args, "kv_blocks", 256),
        kv_block_size=getattr(args, "kv_block_size", 16),
        chunked_prefill_tokens=getattr(args, "chunked_prefill", 128),
        max_batch_tokens=getattr(args, "batch_tokens", 256),
        max_num_seqs=getattr(args, "max_seqs", 8),
    ) as engine:
        if action == "generate":
            if isinstance(prompt_input, str):
                output = engine.generate(
                    prompt_input,
                    args.max_tokens,
                    tokenizer=tokenizer,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    seed=args.seed,
                    use_hf_tokenizer=getattr(args, "tokenizer", "auto") != "byte",
                )
            else:
                output = engine.generate(
                    prompt_input,
                    args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    seed=args.seed,
                )
            if args.json:
                print(json_dumps(output))
            else:
                print(f"text: {output.get('text', '')}")
                print(f"tokens: {output.get('tokens')}")
                print(
                    f"finish={output.get('finish_reason')} prompt_tokens={output.get('prompt_tokens')} "
                    f"generated_tokens={output.get('generated_tokens')} "
                    f"prefill_ms={output.get('prefill_ms')} decode_ms={output.get('decode_ms')} "
                    f"total_ms={output.get('total_ms')} tokenizer={output.get('tokenizer', 'native')}"
                )
            return 0
        # bench
        if isinstance(prompt_input, str):
            if tokenizer is None and getattr(args, "tokenizer", "auto") != "byte":
                tokenizer = load_hf_tokenizer(args.model)
            if tokenizer is not None:
                ids = tokenizer.encode(prompt_input, add_special_tokens=False)
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                token_ids = [int(v) for v in ids]
            elif getattr(args, "tokenizer", "auto") == "byte":
                token_ids = list(prompt_input.encode("utf-8"))
            else:
                raise ValueError(
                    "Could not load a Hugging Face tokenizer; use --prompt-ids or --tokenizer byte"
                )
        else:
            token_ids = list(prompt_input)
        result = benchmark_generation(
            engine,
            token_ids,
            args.max_tokens,
            runs=args.runs,
            warmup=args.warmup,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        payload = {"model": str(args.model), "tokenizer": "hf" if tokenizer is not None else "native", **result}
        if args.json:
            print(json_dumps(payload))
        else:
            print(
                f"LLM bench: {args.model} | prompt_tokens={len(token_ids)} max_tokens={args.max_tokens} "
                f"runs={args.runs} warmup={args.warmup}"
            )
            print(
                f"median decode={result['median_decode_ms']:.2f} ms p95={result['p95_decode_ms']:.2f} ms "
                f"median tokens/s={result['median_tokens_per_s']:.2f}"
            )
            print(
                f"engine: quantization={result['engine'].get('quantization', 'none')} "
                f"threads={result['engine'].get('threads')} "
                f"quantized={result['engine'].get('quantized')} "
                f"kv_used_blocks={result['engine'].get('kv_cache', {}).get('used_blocks')} "
                f"prefix_hits={result['engine'].get('kv_cache', {}).get('prefix_hits')}"
            )
        return 0


def cmd_lowram(args: argparse.Namespace) -> int:
    """Prepare or inspect low-RAM disk-backed ONNX plans."""
    action = getattr(args, "lowram_action", None)
    if action == "prepare":
        plan = prepare_lowram(
            args.model,
            args.output,
            stage_mb=args.stage_mb,
            stage_bytes=args.stage_bytes,
            max_nodes_per_stage=args.max_nodes_per_stage,
            force=args.force,
        )
    elif action == "info":
        plan = load_lowram_plan(args.plan)
    else:
        raise ValueError("Use `anynpu lowram prepare MODEL -o DIR` or `anynpu lowram info PLAN`.")
    if args.json:
        print(json_dumps(plan.to_dict(include_directory=True)))
        return 0
    print(f"Low-RAM plan: {plan.directory}")
    print(
        f"Model: {plan.name} | stages: {plan.stage_count} | budget/stage: {_format_bytes(plan.stage_bytes)} | "
        f"total weights: {_format_bytes(plan.total_weight_bytes)} | total stage size: {_format_bytes(plan.total_size_bytes)}"
    )
    rows = []
    for stage in plan.stages:
        rows.append(
            [
                str(stage.index),
                str(stage.node_count),
                _format_bytes(stage.weight_bytes),
                _format_bytes(stage.size_bytes),
                ",".join(stage.inputs) or "-",
                ",".join(stage.outputs) or "-",
            ]
        )
    print(format_table(["Stage", "Nodes", "Weights", "File", "Inputs", "Outputs"], rows))
    print("Model inputs: " + (", ".join(plan.input_names) or "-"))
    print("Model outputs: " + (", ".join(plan.output_names) or "-"))
    for note in plan.notes:
        print(f"note: {note}")
    if action == "prepare":
        print(
            f"Next: anynpu run {plan.directory} --provider cpu "
            f"(or anynpu run MODEL --low-memory; stages load on demand, one at a time by default)."
        )
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    """Fix dynamic shapes and/or quantize an ONNX model for NPU deployment."""
    output = Path(args.output).expanduser()
    if not output.suffix:
        output = output.with_suffix(".onnx")
    report = prepare_model(
        args.model,
        str(output),
        quantize=args.format,
        activation=args.activation,
        weight=args.weight,
        per_channel=args.per_channel,
        samples=args.samples,
        calibration=args.calibration,
        batch_size=args.batch_size,
        shapes=_parse_shape_overrides(args.shape),
        seed=args.seed,
    )
    payload = report.to_dict()
    if args.json:
        print(json_dumps(payload))
        return 0
    print("Model preparation complete")
    print(f"Input:  {report.input_model} ({report.original_size_bytes} bytes)")
    print(f"Output: {report.output_model} ({report.result_size_bytes} bytes)")
    print(
        f"Format: {report.format} | quantized: {'yes' if report.quantized else 'no'} | "
        f"shapes fixed: {'yes' if report.shapes_fixed else 'no'}"
    )
    if report.quantized:
        print(
            f"Quantization: activation={report.activation or '-'} weight={report.weight or '-'} "
            f"per_channel={report.per_channel} | calibration={report.calibration} "
            f"({report.calibration_samples} samples)"
        )
    if report.shapes:
        print("Static input shapes: " + ", ".join(f"{name}={shape}" for name, shape in report.shapes.items()))
    if report.inputs:
        print("Inputs:")
        print(
            format_table(
                ["Name", "Shape", "Elem type"],
                [[item["name"], str(item["shape"]), item["type"]] for item in report.inputs],
            )
        )
    if report.outputs:
        print("Outputs:")
        print(
            format_table(
                ["Name", "Shape"],
                [[item["name"], str(item["shape"])] for item in report.outputs],
            )
        )
    for note in report.notes:
        print(f"note: {note}")
    print(f"Next: anynpu inspect {report.output_model} && anynpu tune {report.output_model} --cache")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the persistent local NPU HTTP server with warm session caching."""
    models = parse_model_specs(args.models)
    token = args.token if args.token is not None else os.environ.get("ANYNPU_SERVER_TOKEN")
    token = token or None
    options = _options_from_args(args)
    cache_dir = _cache_dir_from_args(args)
    driver = _load_driver()
    max_body_bytes = int(float(args.max_body_mb) * 1024 * 1024)
    service = NPUService(
        models,
        driver=driver,
        default_provider=args.provider,
        default_mode=args.mode,
        strict_npu=args.strict_npu,
        cache_dir=cache_dir,
        provider_options=options or None,
        max_sessions=args.max_sessions,
        token=token,
        max_body_bytes=max_body_bytes,
        quiet=args.quiet,
    )
    server = NPUServer((args.host, int(args.port)), service)
    host, port = server.server_address[0], server.server_address[1]
    if args.preload:
        for name in models:
            try:
                info = service.warm({"model": name})
                print(
                    f"Preloaded {name}: {info['provider']['id']} ({info['provider']['tier']}) "
                    f"in {format_ms(info['session_load_ms'])}",
                    flush=True,
                )
            except Exception as exc:
                print(f"warning: could not preload {name}: {truncate(str(exc), 300)}", file=sys.stderr, flush=True)
    print(f"AnyNPU server {__version__} listening on http://{host}:{port}", flush=True)
    print("Models: " + ", ".join(f"{name} ({Path(path).name})" for name, path in models.items()), flush=True)
    print(
        "Endpoints: GET /health, /v1/status, /v1/models | "
        "POST /v1/run, /v1/warm, /v1/bench, /v1/tune, /v1/unload",
        flush=True,
    )
    if token:
        print("Authentication: Bearer token required for /v1/* (health stays public).", flush=True)
    elif args.host not in ("127.0.0.1", "localhost"):
        print(
            "Warning: listening on a non-loopback address without a token; /v1/* is unauthenticated.",
            file=sys.stderr,
            flush=True,
        )
    print("Inference requests are serialised to keep the NPU safe and fast. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping AnyNPU server...", flush=True)
    finally:
        server.server_close()
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    """Run the local AnyNPU web console."""
    from .web import create_web_server

    server = create_web_server(
        host=args.host,
        port=args.port,
        model=args.model,
        benchmarks_dir=args.benchmarks_dir,
        models_dirs=args.models_dir,
        quiet=args.quiet,
    )
    host, port = server.server_address[0], server.server_address[1]
    print(f"AnyNPU web console {__version__} listening on http://{host}:{port}", flush=True)
    if args.host in ("127.0.0.1", "localhost"):
        print("Loopback only. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping AnyNPU web console...", flush=True)
    finally:
        server.server_close()
        try:
            server.console.close()
        except Exception:
            pass
    return 0


def cmd_tuning(args: argparse.Namespace) -> int:
    path = tuning_cache_path()
    if args.clear:
        clear_tuning_cache(path)
        if args.json:
            print(json_dumps({"cleared": str(path)}))
        else:
            print(f"Cleared tuning cache {path}")
        return 0
    cache = load_tuning_cache(path)
    entries = cache.get("entries", {})
    if args.json:
        print(json_dumps({"cache_path": str(path), "entries": entries}))
        return 0
    if not entries:
        print(f"No tuning entries in {path}. Run `anynpu tune <model.onnx>` first.")
        return 0
    rows = []
    for key, entry in sorted(entries.items(), key=lambda kv: str(kv[1].get("updated_at", "")), reverse=True):
        rows.append(
            [
                str(entry.get("model_name", "?")),
                str(entry.get("provider_id", "?")),
                str(entry.get("mode", "?")),
                format_ms(entry.get("mean_ms")) if entry.get("mean_ms") is not None else "-",
                f"{entry['speedup_vs_cpu']:.2f}x" if entry.get("speedup_vs_cpu") else "-",
                str(entry.get("updated_at", "?")),
            ]
        )
    print(f"Tuning cache: {path}")
    print(format_table(["Model", "Winner", "Mode", "Mean", "vs CPU", "Updated"], rows))
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anynpu",
        description=(
            "AnyNPU - cross-platform NPU runtime driver for faster ONNX inference and "
            "accelerator-aware AI training."
        ),
    )
    parser.add_argument("--version", action="version", version=f"anynpu {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("doctor", help="Show NPUs, installed runtimes, providers and training devices.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.add_argument("--no-training", action="store_true", help="Skip the PyTorch training probe.")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("devices", help="List NPU hardware detected on this PC.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("providers", help="List execution providers and whether they are ready.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_providers)

    p = sub.add_parser("inspect", help="Inspect an ONNX model's inputs/outputs and NPU readiness.")
    p.add_argument("model", help="Path to an .onnx model.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser(
        "import",
        help="Import or convert a model into a portable AnyNPU bundle directory.",
    )
    p.add_argument(
        "source",
        help="Model source: local .onnx/.pt/.joblib file, Hugging Face dir, http(s) .onnx URL, "
        "or Hugging Face repo id (hf:org/name or org/name).",
    )
    p.add_argument("--output", "-o", required=True, help="Bundle directory to create (must be empty or absent).")
    p.add_argument(
        "--format",
        choices=("auto", "onnx", "torchscript", "hf", "hf-onnx", "sklearn"),
        default="auto",
        help="Target bundle format. auto: .onnx/URL -> onnx; TorchScript with --input-shape -> onnx else torchscript; "
        ".joblib -> sklearn; HF dir -> hf; HF repo -> ONNX download if available else hf pipeline.",
    )
    p.add_argument("--task", default=None, help="Hugging Face pipeline task (e.g. text-classification) for hf/Optimum export.")
    p.add_argument(
        "--input-shape",
        action="append",
        default=[],
        metavar="[ARG=]d0,d1,...",
        help="Static dummy input shape for TorchScript to ONNX export (repeatable; NAME=... for multi-input forward()).",
    )
    p.add_argument("--name", default=None, help="Bundle display name (default: output directory name).")
    p.add_argument("--force", action="store_true", help="Replace a non-empty output directory.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser(
        "infer",
        help="Run any supported model: ONNX/bundles, Hugging Face pipelines, TorchScript or scikit-learn.",
    )
    p.add_argument("model", help="Model/bundle path, Hugging Face directory, or Hugging Face repo id (org/name or hf:org/name).")
    p.add_argument(
        "inputs",
        nargs="*",
        help="Inputs: raw text / file paths for Hugging Face pipelines; JSON/literal/@file.npy arrays for numeric models.",
    )
    p.add_argument(
        "--input",
        "-i",
        action="append",
        default=[],
        metavar="[NAME=]VALUE",
        help="Named or unnamed input value (ONNX/TorchScript/sklearn numeric; raw string for Hugging Face). Repeatable.",
    )
    p.add_argument("--task", default=None, help="Hugging Face pipeline task (inferred from config when possible).")
    p.add_argument("--device", default=None, help="Torch-backed models: auto, cpu, mps, cuda:0, xpu:0, npu:0 ...")
    p.add_argument("--provider", "-p", default=None, help="ONNX models: provider id or alias (auto, qnn, intel, coreml, cpu ...).")
    p.add_argument("--mode", choices=("latency", "throughput", "efficiency"), default="latency")
    p.add_argument("--cache", action="store_true", help="ONNX models: enable provider compilation caches.")
    p.add_argument("--cache-dir", default=None, help="ONNX models: custom provider cache directory.")
    p.add_argument("--provider-option", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--strict-npu", action="store_true", help="ONNX models: only use NPU-tier providers.")
    p.add_argument("--proba", action="store_true", help="scikit-learn models: return predict_proba instead of predict.")
    p.add_argument("--seed", type=int, default=0, help="ONNX models: random seed when generating missing inputs.")
    p.add_argument("--batch-size", type=int, default=None, help="ONNX models: batch size for dynamic first dimensions.")
    p.add_argument(
        "--low-memory",
        action="store_true",
        help="ONNX models: stage the model on disk and load only the needed part into RAM at a time.",
    )
    p.add_argument("--stage-mb", type=float, default=64.0, help="Low-RAM: target stage weight budget in MiB (default: 64).")
    p.add_argument("--memory-budget-mb", type=float, default=None, help="Low-RAM: cache cap for loaded stages in MiB.")
    p.add_argument("--max-loaded-stages", type=int, default=None, help="Low-RAM: maximum stage sessions kept loaded.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser(
        "prepare",
        help="Make an ONNX model NPU-ready: fix dynamic shapes and/or quantize (QDQ, dynamic).",
    )
    p.add_argument("model", help="Input float ONNX model.")
    p.add_argument("--output", "-o", required=True, help="Output ONNX model path (use a different path).")
    p.add_argument(
        "--format",
        choices=("qdq", "dynamic", "none"),
        default="qdq",
        help="qdq: static QDQ quantization with calibration (default, best for QNN/Vitis AI). "
        "dynamic: weight-only dynamic quantization. none: shape fixing only.",
    )
    p.add_argument("--activation", choices=("uint8", "uint16"), default="uint8", help="QDQ activation type (default: uint8).")
    p.add_argument("--weight", choices=("uint8", "int8"), default="uint8", help="QDQ/dynamic weight type (default: uint8).")
    p.add_argument(
        "--per-channel",
        action="store_true",
        help="Use per-channel weight quantization (usually more accurate; check EP support).",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=32,
        help="Synthetic calibration samples when --calibration is omitted (default: 32).",
    )
    p.add_argument(
        "--calibration",
        default=None,
        metavar="DATA.npz",
        help="Real calibration inputs: .npz with one array per model input named after it, shaped "
        "(N, *input shape without batch).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Fix/override the batch (first) dimension of every input.",
    )
    p.add_argument(
        "--shape",
        action="append",
        default=[],
        metavar="INPUT=d0,d1,...",
        help="Full static shape override for one input (repeatable; overrides --batch-size for that input).",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for synthetic calibration.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="Run an ONNX model on the best available NPU/accelerator with fallback.")
    p.add_argument("model", help="Path to an .onnx model.")
    p.add_argument(
        "--input",
        "-i",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Input tensor as inline JSON/literal or @file.npy / @file.json. Missing inputs are random.",
    )
    p.add_argument("--output", "-o", default=None, help="Save outputs to an .npz file.")
    p.add_argument("--no-fallback", action="store_true", help="Do not fall back if the selected provider fails.")
    p.add_argument("--no-tune", action="store_true", help="Ignore the tuning cache preference for this run.")
    p.add_argument(
        "--low-memory",
        action="store_true",
        help="Run with disk-backed stages: only the stage being executed is loaded into RAM.",
    )
    p.add_argument("--stage-mb", type=float, default=64.0, help="Low-RAM: target stage weight budget in MiB (default: 64).")
    p.add_argument("--memory-budget-mb", type=float, default=None, help="Low-RAM: cache cap for loaded stages in MiB.")
    p.add_argument("--max-loaded-stages", type=int, default=None, help="Low-RAM: maximum stage sessions kept loaded.")
    _add_common_run_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "llm",
        help="Dedicated Rust LLM runtime: model info, token generation and throughput benchmarks.",
    )
    llm_sub = p.add_subparsers(dest="llm_command")
    li = llm_sub.add_parser("info", help="Show Rust LLM runtime architectures and feature statuses.")
    li.add_argument("--json", action="store_true")
    li.set_defaults(func=cmd_llm)

    def _add_llm_common(lp: argparse.ArgumentParser) -> None:
        lp.add_argument("--prompt", default=None, help="Text prompt (uses HF tokenizer when available).")
        lp.add_argument("--prompt-ids", default=None, help="Comma-separated token ids.")
        lp.add_argument("--max-tokens", type=int, default=32, help="Maximum new tokens (default: 32).")
        lp.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature; 0 = greedy.")
        lp.add_argument("--top-k", type=int, default=0, help="Top-k filter (0 = disabled).")
        lp.add_argument("--top-p", type=float, default=0.0, help="Top-p filter (0 = disabled).")
        lp.add_argument("--seed", type=int, default=0, help="Sampling seed.")
        lp.add_argument("--tokenizer", choices=("auto", "hf", "byte"), default="auto")
        lp.add_argument("--quantize-q8", action="store_true", help="Quantize linear weights to Q8 blocks.")
        lp.add_argument(
            "--quantize-q4",
            action="store_true",
            help="Quantize linear weights to Q4 block-32 (fastest CPU path).",
        )
        lp.add_argument(
            "--threads",
            type=int,
            default=0,
            help="CPU worker threads for dense kernels (0 = auto-detect).",
        )
        lp.add_argument(
            "--repeat-penalty",
            type=float,
            default=1.0,
            help="Repetition penalty for generated tokens (1.0 disables; Ollama-like 1.1).",
        )
        lp.add_argument("--kv-blocks", type=int, default=256, help="Number of KV-cache blocks.")
        lp.add_argument("--kv-block-size", type=int, default=16, help="Tokens per KV-cache block.")
        lp.add_argument("--chunked-prefill", type=int, default=128, help="Max prefill tokens per chunk.")
        lp.add_argument("--batch-tokens", type=int, default=256, help="Scheduler max tokens per step.")
        lp.add_argument("--max-seqs", type=int, default=8, help="Scheduler max concurrent sequences.")
        lp.add_argument(
            "--backend",
            choices=("auto", "rust", "torch"),
            default="auto",
            help="LLM backend: auto (CUDA Torch when available, else Rust), "
            "rust (CPU Rust engine), torch (PyTorch CUDA/MPS/CPU).",
        )
        lp.add_argument(
            "--device",
            default="auto",
            help="Torch backend device: auto, cpu, cuda, cuda:0, mps (default: auto).",
        )
        lp.add_argument(
            "--dtype",
            choices=("auto", "float16", "bfloat16", "float32"),
            default="auto",
            help="Torch backend model dtype (default: auto -> float16 on CUDA/MPS).",
        )
        lp.add_argument(
            "--attn-implementation",
            choices=("auto", "sdpa", "eager", "flash_attention_2"),
            default="auto",
            help="Torch backend attention implementation (default: auto -> sdpa on CUDA).",
        )
        lp.add_argument(
            "--compile",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Torch backend: fast compiled decode on CUDA (Triton int8 CUDA-graph "
            "single-stream decoder for compatible Llama models, with compiled static "
            "KV-cache fallback; first call builds/captures). Default: on for CUDA.",
        )
        lp.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    lg = llm_sub.add_parser("generate", help="Generate tokens/text from a local model directory.")
    lg.add_argument("model", help="Local model directory (config.json + model.safetensors).")
    _add_llm_common(lg)
    lg.set_defaults(func=cmd_llm)

    lb = llm_sub.add_parser("bench", help="Repeated generation benchmark with prefill/decode timings.")
    lb.add_argument("model", help="Local model directory (config.json + model.safetensors).")
    lb.add_argument("--runs", type=int, default=3, help="Measured runs (default: 3).")
    lb.add_argument("--warmup", type=int, default=1, help="Warmup runs (default: 1).")
    lb.add_argument(
        "--batch-sizes",
        default="1",
        help="Torch backend: comma-separated batch sizes to sweep (default: 1).",
    )
    _add_llm_common(lb)
    lb.set_defaults(func=cmd_llm)
    p.set_defaults(func=cmd_llm)

    p = sub.add_parser(
        "lowram",
        help="Prepare/inspect low-RAM staged ONNX plans (weights stay on disk, one stage loads at a time).",
    )
    lowram_sub = p.add_subparsers(dest="lowram_action")
    lp = lowram_sub.add_parser("prepare", help="Split an ONNX model (or ONNX bundle) into disk-backed stages.")
    lp.add_argument("model", help="Path to an .onnx model or ONNX AnyNPU bundle.")
    lp.add_argument("--output", "-o", default=None, help="Plan directory (default: MODEL.lowram next to the model).")
    lp.add_argument("--stage-mb", type=float, default=64.0, help="Target stage weight budget in MiB (default: 64).")
    lp.add_argument("--stage-bytes", type=int, default=None, help="Exact stage byte budget (overrides --stage-mb).")
    lp.add_argument("--max-nodes-per-stage", type=int, default=None, help="Also cut after this many nodes per stage.")
    lp.add_argument("--force", action="store_true", help="Replace an existing plan.")
    lp.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    lp.set_defaults(func=cmd_lowram)
    li = lowram_sub.add_parser("info", help="Show stages, sizes and metadata of a low-RAM plan.")
    li.add_argument("plan", help="Low-RAM plan directory.")
    li.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    li.set_defaults(func=cmd_lowram)
    p.set_defaults(func=cmd_lowram)

    p = sub.add_parser("bench", help="Benchmark NPU/GPU/CPU providers on a model and verify parity.")
    p.add_argument("model", help="Path to an .onnx model.")
    p.add_argument("--runs", type=int, default=20, help="Timed runs per provider per trial (default: 20).")
    p.add_argument("--warmup", type=int, default=5, help="Warmup runs per provider (default: 5).")
    p.add_argument("--trials", type=int, default=3, help="Repeated measurement trials (default: 3).")
    p.add_argument("--concurrency", type=int, default=1, help="Recorded concurrency dimension (default: 1).")
    _add_common_run_args(p)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("tune", help="Benchmark, verify and cache the fastest correct provider for a model.")
    p.add_argument("model", help="Path to an .onnx model.")
    p.add_argument("--runs", type=int, default=10, help="Timed runs per provider per trial (default: 10).")
    p.add_argument("--warmup", type=int, default=3, help="Warmup runs per provider (default: 3).")
    p.add_argument("--trials", type=int, default=3, help="Repeated measurement trials (default: 3).")
    p.add_argument(
        "--min-improvement",
        type=float,
        default=0.05,
        help="Minimum relative speedup required with 95% confidence (default: 0.05).",
    )
    p.add_argument("--concurrency", type=int, default=1, help="Recorded concurrency dimension (default: 1).")
    p.add_argument("--no-cache-write", action="store_true", help="Do not write the tuning cache.")
    _add_common_run_args(p)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser(
        "capabilities",
        help="Show capability-based backend declarations and optionally run provider conformance checks.",
    )
    p.add_argument("--provider", "-p", default=None, help="Limit to one provider id/alias.")
    p.add_argument("--health-check", action="store_true", help="Run end-to-end conformance checks.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_capabilities)

    p = sub.add_parser(
        "profile",
        help="Profile per-operation execution and classify NPU_FULL/GPU_FULL/CPU_FULL/HYBRID/FALLBACK.",
    )
    p.add_argument("model", help="Path to an ONNX model or ONNX bundle.")
    p.add_argument("--provider", "-p", default=None, help="Provider id or alias (auto if omitted).")
    p.add_argument("--mode", choices=("latency", "throughput", "efficiency"), default="latency")
    p.add_argument("--runs", type=int, default=3, help="Profiled runs after warmup (default: 3).")
    p.add_argument("--warmup", type=int, default=1, help="Warmup runs before profiling (default: 1).")
    p.add_argument("--seed", type=int, default=0, help="Random seed for synthetic inputs.")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size for dynamic first dimensions.")
    p.add_argument("--output", "-o", default=None, help="Save the raw ONNX Runtime profile trace JSON.")
    p.add_argument("--cache", action="store_true", help="Enable provider compilation caches.")
    p.add_argument("--cache-dir", default=None, help="Custom provider cache directory.")
    p.add_argument("--provider-option", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--strict-npu", action="store_true", help="Only NPU-tier providers.")
    p.add_argument("--no-fallback", action="store_true", help="Do not fall back to another provider.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("demo", help="Benchmark the bundled tiny model on every usable provider.")
    p.add_argument("--runs", type=int, default=20, help="Timed runs per provider (default: 20).")
    p.add_argument("--warmup", type=int, default=5, help="Warmup runs per provider (default: 5).")
    _add_common_run_args(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser(
        "train",
        help="Train with the best accelerator-aware PyTorch device (--demo or a training script).",
    )
    p.add_argument("--demo", action="store_true", help="Run the built-in synthetic training demo.")
    p.add_argument("--device", default=None, help="Training device, e.g. auto, npu:0, mps, cuda:0, xpu:0, cpu.")
    p.add_argument("--epochs", type=int, default=12, help="Demo epochs (default: 12).")
    p.add_argument("--steps", type=int, default=8, help="Demo steps per epoch (default: 8).")
    p.add_argument("--batch-size", dest="batch_size_train", type=int, default=64, help="Demo batch size (default: 64).")
    p.add_argument(
        "--trials",
        type=int,
        default=0,
        help="Search up to N acceleration policies before the demo trains (e.g. 100). 0 uses the heuristic policy.",
    )
    p.add_argument("--search-budget", type=float, default=None, help="Optional time budget in seconds for policy search.")
    p.add_argument("--trial-steps", type=int, default=2, help="Optimizer steps per screening trial (default: 2).")
    p.add_argument(
        "--finalist-steps",
        type=int,
        default=6,
        help="Optimizer steps per finalist re-measurement (default: 6).",
    )
    p.add_argument("--policy", default=None, metavar="FILE", help="Reuse a saved acceleration policy JSON.")
    p.add_argument("--save-policy", default=None, metavar="FILE", help="Write the selected acceleration policy JSON.")
    p.add_argument("--search-report", default=None, metavar="FILE", help="Write a full autotune search report JSON.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON (demo/training report).")
    p.add_argument("script", nargs="?", default=None, help="PyTorch training script to run.")
    p.add_argument("script_args", nargs=argparse.REMAINDER, help="Arguments passed to the training script.")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser(
        "train-head",
        help="Train a linear head on frozen-backbone features extracted by the NPU (linear probing).",
    )
    p.add_argument("--demo", action="store_true", help="Use the bundled feature extractor and synthetic data.")
    p.add_argument("model", nargs="?", default=None, help="ONNX backbone model that outputs features/embeddings.")
    p.add_argument("data", nargs="?", default=None, help=".npz dataset with arrays X (samples, ...) and y (labels).")
    p.add_argument("--output", "-o", default=None, help="Save the trained head to this .npz file.")
    p.add_argument("--output-index", type=int, default=0, help="Which model output holds the features (default: 0).")
    p.add_argument("--epochs", type=int, default=200, help="Head training epochs (default: 200).")
    p.add_argument("--lr", type=float, default=0.05, help="Head learning rate (default: 0.05).")
    p.add_argument("--l2", type=float, default=1e-3, help="L2 weight decay for the head (default: 0.001).")
    p.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Stratified holdout fraction for validation accuracy (default: 0.2; 0 disables).",
    )
    p.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=32,
        help="Extraction batch size for dynamic-batch backbones (default: 32).",
    )
    p.add_argument("--provider", "-p", default=None, help="Provider id or alias for feature extraction.")
    p.add_argument("--mode", choices=("latency", "throughput", "efficiency"), default="latency")
    p.add_argument("--cache", action="store_true", help="Enable provider compilation caches during extraction.")
    p.add_argument("--cache-dir", default=None, help="Custom provider cache directory.")
    p.add_argument("--provider-option", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--strict-npu", action="store_true", help="Extract features only on an NPU-tier provider.")
    p.add_argument("--seed", type=int, default=0, help="Random seed for the split and synthetic demo data.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_train_head)

    p = sub.add_parser(
        "serve",
        help="Run a persistent local NPU server (HTTP JSON API, warm sessions, token auth).",
    )
    p.add_argument(
        "models",
        nargs="+",
        metavar="[NAME=]MODEL",
        help="ONNX model(s) to serve. Use NAME=PATH to choose the API model name; bare paths use the file stem.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1, loopback only).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765; 0 picks a free port).")
    p.add_argument(
        "--token",
        default=None,
        help="Require 'Authorization: Bearer TOKEN' on /v1/* (default: $ANYNPU_SERVER_TOKEN if set).",
    )
    p.add_argument("--provider", "-p", default=None, help="Default provider for run/warm/bench/tune (auto if omitted).")
    p.add_argument("--mode", choices=("latency", "throughput", "efficiency"), default="latency")
    p.add_argument("--strict-npu", action="store_true", help="Default strict NPU mode for requests.")
    p.add_argument("--cache", action="store_true", help="Enable provider compilation caches for server sessions.")
    p.add_argument("--cache-dir", default=None, help="Custom provider cache directory (implies --cache).")
    p.add_argument("--provider-option", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--max-sessions", type=int, default=8, help="Maximum warm sessions kept in memory (default: 8).")
    p.add_argument("--max-body-mb", type=float, default=64.0, help="Maximum JSON request body size in MiB (default: 64).")
    p.add_argument("--preload", action="store_true", help="Create warm sessions for every model before serving.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-request log lines.")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser(
        "web",
        help="Run the local AnyNPU web console (benchmarks, local generation, backend status).",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1, loopback only).")
    p.add_argument("--port", type=int, default=8766, help="Bind port (default: 8766; 0 picks a free port).")
    p.add_argument("--model", default=None, help="Default local model directory for the generate tab.")
    p.add_argument(
        "--benchmarks-dir",
        default=None,
        help="Directory holding benchmark JSON files (default: auto-detect benchmarks/).",
    )
    p.add_argument(
        "--models-dir",
        action="append",
        default=[],
        metavar="PATH",
        help="Directory to scan for local model folders (repeatable; default: ./models, ~/models, ~/Models, ~/.anynpu/models and the Hugging Face cache).",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress per-request log lines.")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("tuning", help="Show or clear the auto-tuning cache.")
    p.add_argument("--clear", action="store_true", help="Delete the tuning cache.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.set_defaults(func=cmd_tuning)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except AnyNPUError as exc:
        return _error(str(exc), as_json=bool(getattr(args, "json", False)))
    except (ValueError, OSError) as exc:
        return _error(str(exc), as_json=bool(getattr(args, "json", False)))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
