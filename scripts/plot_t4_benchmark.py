#!/usr/bin/env python3
"""Render charts for the Colab T4 comparison (AnyNPU Torch vs Ollama).

Reads benchmarks/smollm-135m-t4-colab.json and writes PNG charts to
benchmarks/charts/ next to the existing Apple M1 CPU charts.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "anynpu-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ANYNPU_COLOR = "#0f766e"
OLLAMA_COLOR = "#d97706"
TEXT_COLOR = "#111827"
MUTED_COLOR = "#6b7280"
GRID_COLOR = "#e5e7eb"
BLUE_COLOR = "#2563eb"


def style_axis(ax, title: str, subtitle: str) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d1d5db")
    ax.tick_params(colors=MUTED_COLOR, labelsize=9)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=22)
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.5,
        color=MUTED_COLOR,
        va="bottom",
    )


def plot_scaling(data: dict, output: Path) -> None:
    rows = data["anynpu_torch"]["results"]
    ollama = data["ollama"]["summary"]["median_tokens_per_s"]
    batches = [row["batch"] for row in rows]
    median = [row["median_tokens_per_s"] for row in rows]
    util_avg = [row["gpu_utilization_avg_pct"] or 0 for row in rows]
    util_max = [row["gpu_utilization_max_pct"] or 0 for row in rows]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.4), dpi=160, gridspec_kw={"height_ratios": [2.1, 1.0]}
    )
    style_axis(
        ax,
        "Colab Tesla T4: AnyNPU Torch accelerator backend batch scaling",
        "SmolLM-135M, decode-only, max_tokens=32; batch 1 Triton int8 CUDA graph, batch >1 fp16 batched decode; dashed = Ollama single-stream",
    )
    ax.plot(
        batches,
        median,
        color=ANYNPU_COLOR,
        linewidth=2.0,
        marker="o",
        markersize=6,
        label="AnyNPU Torch median tok/s",
        zorder=4,
    )
    ax.axhline(
        ollama,
        color=OLLAMA_COLOR,
        linestyle="--",
        linewidth=1.5,
        label=f"Ollama median {ollama:.1f} tok/s (single-stream)",
        zorder=3,
    )
    for batch, value in zip(batches, median):
        if batch in (1, 8, 64, 512):
            ax.annotate(
                f"{value:,.0f}",
                (batch, value),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
                color=TEXT_COLOR,
                fontweight="bold",
            )
    best = data["anynpu_torch"]["best"]
    ax.annotate(
        f"peak {best['median_tokens_per_s']:,.0f} tok/s at batch {best['batch']}\n"
        f"GPU util {best['gpu_utilization_avg_pct']}% avg / {best['gpu_utilization_max_pct']}% max",
        xy=(best["batch"], best["median_tokens_per_s"]),
        xytext=(12, 11200),
        textcoords="data",
        fontsize=9,
        color=ANYNPU_COLOR,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": ANYNPU_COLOR, "linewidth": 1.2},
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(batch) for batch in batches])
    ax.set_xlabel("Batch size (concurrent sequences)", color=MUTED_COLOR, fontsize=10)
    ax.set_ylabel("Decode throughput (tokens/s)", color=MUTED_COLOR, fontsize=10)
    ax.set_ylim(0, max(median) * 1.18)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_COLOR)

    style_axis(
        ax2,
        "GPU utilization during the same batch sweep",
        "Sampled with nvidia-smi every 0.1 s during timed decode runs",
    )
    width = 0.36
    positions = list(range(len(batches)))
    ax2.bar(
        [p - width / 2 for p in positions],
        util_avg,
        width,
        color=BLUE_COLOR,
        label="avg GPU util %",
        zorder=3,
    )
    ax2.bar(
        [p + width / 2 for p in positions],
        util_max,
        width,
        color="#93c5fd",
        label="max GPU util %",
        zorder=3,
    )
    ax2.axhline(100, color=TEXT_COLOR, linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([str(batch) for batch in batches])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("GPU util (%)", color=MUTED_COLOR, fontsize=10)
    ax2.set_xlabel("Batch size", color=MUTED_COLOR, fontsize=10)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT_COLOR, ncol=2)
    fig.text(
        0.01,
        0.01,
        "Data: benchmarks/smollm-135m-t4-colab.json · AnyNPU Torch backend is PyTorch/Transformers; "
        "the Rust anynpu-llm engine remains CPU-only.",
        fontsize=8,
        color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def plot_comparison(data: dict, output: Path) -> None:
    anynpu = data["anynpu_torch"]
    best = anynpu["best"]["median_tokens_per_s"]
    best_batch = anynpu["best"]["batch"]
    single = anynpu["single"]["median_tokens_per_s"]
    ollama = data["ollama"]["summary"]["median_tokens_per_s"]
    ratio = data["comparison"]["aggregate_peak_ratio_anynpu_over_ollama"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    style_axis(
        ax1,
        "Batched / aggregate throughput",
        f"Peak AnyNPU (batch {best_batch}, 32 tokens, fp16) vs Ollama single-stream",
    )
    bars = ax1.bar(
        [f"AnyNPU Torch\nbatch {best_batch}", "Ollama\nsingle-stream"],
        [best, ollama],
        color=[ANYNPU_COLOR, OLLAMA_COLOR],
        width=0.55,
        zorder=3,
    )
    for bar, value in zip(bars, [best, ollama]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            value + best * 0.02,
            f"{value:,.0f} tok/s",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_COLOR,
        )
    ax1.text(
        0.5,
        0.90,
        f"{ratio:.1f}× higher aggregate",
        transform=ax1.transAxes,
        ha="center",
        fontsize=11,
        color=ANYNPU_COLOR,
        fontweight="bold",
    )
    ax1.set_ylim(0, best * 1.38)
    ax1.set_ylabel("Decode throughput (tokens/s)", color=MUTED_COLOR, fontsize=10)

    style_axis(
        ax2,
        "Single-stream throughput",
        "Same model, batch 1: AnyNPU Triton int8 CUDA graph vs Ollama Q4_0 runtime",
    )
    bars2 = ax2.bar(
        ["AnyNPU Torch\nbatch 1 (int8)", "Ollama\nsingle-stream (Q4_0)"],
        [single, ollama],
        color=[ANYNPU_COLOR, OLLAMA_COLOR],
        width=0.55,
        zorder=3,
    )
    for bar, value in zip(bars2, [single, ollama]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(single, ollama) * 0.02,
            f"{value:,.1f} tok/s",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_COLOR,
        )
    anynpu_single_speedup = single / ollama if ollama > 0 else 0.0
    if anynpu_single_speedup >= 1.0:
        single_label = f"AnyNPU {anynpu_single_speedup:.2f}× faster single-stream"
        single_label_color = ANYNPU_COLOR
    else:
        single_label = f"Ollama {1.0 / anynpu_single_speedup:.1f}× faster single-stream"
        single_label_color = OLLAMA_COLOR
    ax2.text(
        0.5,
        0.90,
        single_label,
        transform=ax2.transAxes,
        ha="center",
        fontsize=11,
        color=single_label_color,
        fontweight="bold",
    )
    ax2.set_ylim(0, max(single, ollama) * 1.4)
    ax2.set_ylabel("Decode throughput (tokens/s)", color=MUTED_COLOR, fontsize=10)
    fig.text(
        0.01,
        0.01,
        "Data: benchmarks/smollm-135m-t4-colab.json · Colab T4, SmolLM-135M (AnyNPU single-stream int8 Triton CUDA graph, batched fp16; Ollama Q4_0), prompt Hello, 32 generated tokens",
        fontsize=8,
        color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def plot_ollama_cycles(data: dict, output: Path) -> None:
    ollama = data["ollama"]
    values = ollama["cycle_tokens_per_s"]
    median = ollama["summary"]["median_tokens_per_s"]
    best = ollama["summary"]["best_tokens_per_s"]
    cycles = list(range(1, len(values) + 1))

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
    style_axis(
        ax,
        "Ollama on Colab T4: 30-cycle single-stream decode",
        f"smollm:135m on Tesla T4, default runtime, num_predict=32 · median {median:.1f} tok/s · best {best:.1f} tok/s",
    )
    ax.plot(
        cycles,
        values,
        color=OLLAMA_COLOR,
        linewidth=1.6,
        marker="o",
        markersize=3.5,
        label="Ollama tokens/s",
        zorder=3,
    )
    ax.axhline(median, color=OLLAMA_COLOR, linestyle="--", linewidth=1.2, label=f"median {median:.1f}")
    ax.axhline(best, color=MUTED_COLOR, linestyle=":", linewidth=1.0, label=f"best {best:.1f}")
    ax.set_xlim(0.5, len(cycles) + 0.5)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_xlabel("Request cycle", color=MUTED_COLOR, fontsize=10)
    ax.set_ylabel("Decode throughput (tokens/s)", color=MUTED_COLOR, fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT_COLOR)
    fig.text(
        0.01,
        0.01,
        "Ollama 0.40.26 CUDA runner on Tesla T4 (compute 7.5); data in benchmarks/smollm-135m-t4-colab.json",
        fontsize=8,
        color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="benchmarks/smollm-135m-t4-colab.json")
    parser.add_argument("--out-dir", default="benchmarks/charts")
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    outputs = {
        "t4_anynpu_scaling.png": plot_scaling,
        "t4_comparison_summary.png": plot_comparison,
        "t4_ollama_cycles.png": plot_ollama_cycles,
    }
    for name, plot in outputs.items():
        path = out_dir / name
        plot(data, path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
