#!/usr/bin/env python3
"""Render charts for the SmolLM-135M CPU benchmark (AnyNPU vs basic Ollama).

Reads the raw JSON written by scripts/benchmark_smollm_vs_ollama.py and writes
PNG charts to benchmarks/charts/. Requires matplotlib.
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
WIN_COLOR = "#0f766e"
LOSS_COLOR = "#dc2626"
TEXT_COLOR = "#111827"
MUTED_COLOR = "#6b7280"
GRID_COLOR = "#e5e7eb"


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


def plot_throughput(data: dict, output: Path) -> None:
    cycles = data["cycles"]
    x = [row["cycle"] + 1 for row in cycles]
    anynpu = [row["anynpu_tokens_per_s"] for row in cycles]
    ollama = [row["ollama_tokens_per_s"] for row in cycles]
    summary = data["summary"]

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
    style_axis(
        ax,
        "SmolLM-135M CPU decode throughput per cycle",
        "Pairwise interleaved cycles, request order alternating; higher is better",
    )
    ax.plot(
        x,
        ollama,
        color=OLLAMA_COLOR,
        linewidth=1.6,
        marker="o",
        markersize=3.5,
        label=f"Ollama Q4_0 (aggregate mean {summary['aggregate_mean_ollama_tok_s']:.1f})",
        zorder=3,
    )
    ax.plot(
        x,
        anynpu,
        color=ANYNPU_COLOR,
        linewidth=1.8,
        marker="o",
        markersize=3.5,
        label=f"AnyNPU Q4 block-64 (aggregate mean {summary['aggregate_mean_anynpu_tok_s']:.1f})",
        zorder=4,
    )
    ax.axhline(
        summary["aggregate_mean_ollama_tok_s"],
        color=OLLAMA_COLOR,
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
    )
    ax.axhline(
        summary["aggregate_mean_anynpu_tok_s"],
        color=ANYNPU_COLOR,
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
    )
    ax.set_xlim(0.3, len(x) + 0.7)
    upper = max(max(anynpu), max(ollama)) * 1.12
    ax.set_ylim(0, upper)
    ax.set_xlabel("Pairwise cycle", color=MUTED_COLOR, fontsize=10)
    ax.set_ylabel("Decode throughput (tokens/s)", color=MUTED_COLOR, fontsize=10)
    ax.set_xticks(range(1, len(x) + 1, 2))
    ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=9,
        labelcolor=TEXT_COLOR,
        ncol=1,
    )
    fig.text(
        0.01,
        0.01,
        "CPU-only, Apple M1 8 GB, shared machine (load average ~5–6). "
        "Source: benchmarks/smollm-135m-m1-cpu.json",
        fontsize=8,
        color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def plot_paired_ratio(data: dict, output: Path) -> None:
    cycles = data["cycles"]
    summary = data["summary"]
    x = [row["cycle"] + 1 for row in cycles]
    ratios = [row["paired_ratio"] for row in cycles]
    colors = [WIN_COLOR if ratio >= 1.0 else LOSS_COLOR for ratio in ratios]

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
    style_axis(
        ax,
        "Paired speedup per cycle (AnyNPU ÷ Ollama)",
        f"Above 1.0 means AnyNPU faster · {summary['anynpu_paired_wins']}/{summary['cycle_count']} cycles won "
        f"· median {summary['paired_speedup_median']:.3f}× (+{summary['paired_improvement_percent']:.1f}%)",
    )
    ax.bar(x, ratios, color=colors, width=0.72, zorder=3)
    ax.axhline(1.0, color=TEXT_COLOR, linewidth=1.2, zorder=4)
    ax.axhline(
        summary["paired_speedup_median"],
        color=ANYNPU_COLOR,
        linestyle="--",
        linewidth=1.3,
        zorder=5,
        label=f"median {summary['paired_speedup_median']:.3f}×",
    )
    ax.set_xlim(0.3, len(x) + 0.7)
    ax.set_ylim(0, max(max(ratios), 1.0) * 1.15)
    ax.set_xlabel("Pairwise cycle", color=MUTED_COLOR, fontsize=10)
    ax.set_ylabel("Throughput ratio (AnyNPU / Ollama)", color=MUTED_COLOR, fontsize=10)
    ax.set_xticks(range(1, len(x) + 1, 2))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_COLOR)
    fig.text(
        0.01,
        0.01,
        f"Per-cycle ratios ranged {summary['paired_ratio_min']:.3f}–{summary['paired_ratio_max']:.3f}; "
        "shared machine load creates large cycle-to-cycle variance. "
        "Source: benchmarks/smollm-135m-m1-cpu.json",
        fontsize=8,
        color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def plot_summary(data: dict, output: Path) -> None:
    summary = data["summary"]
    labels = ["Aggregate mean", "Marginal median", "Best observed"]
    anynpu = [
        summary["aggregate_mean_anynpu_tok_s"],
        summary["marginal_median_anynpu_tok_s"],
        summary["anynpu_best_tok_s"],
    ]
    ollama = [
        summary["aggregate_mean_ollama_tok_s"],
        summary["marginal_median_ollama_tok_s"],
        summary["ollama_best_tok_s"],
    ]
    improvements = [
        summary["aggregate_improvement_percent"],
        (anynpu[1] / ollama[1] - 1) * 100,
        (anynpu[2] / ollama[2] - 1) * 100,
    ]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=160)
    style_axis(
        ax,
        "SmolLM-135M CPU benchmark summary",
        "30-cycle counterbalanced run · decode-only tokens/s · higher is better",
    )
    width = 0.34
    positions = range(len(labels))
    anynpu_x = [p - width / 2 for p in positions]
    ollama_x = [p + width / 2 for p in positions]
    bars_a = ax.bar(anynpu_x, anynpu, width, color=ANYNPU_COLOR, label="AnyNPU Q4 block-64", zorder=3)
    bars_o = ax.bar(ollama_x, ollama, width, color=OLLAMA_COLOR, label="Ollama Q4_0", zorder=3)
    for bars, values in ((bars_a, anynpu), (bars_o, ollama)):
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 8,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT_COLOR,
                fontweight="bold",
            )
    for pos, improvement in zip(positions, improvements):
        top = max(anynpu[pos], ollama[pos])
        ax.text(
            pos,
            top + 48,
            f"+{improvement:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            color=ANYNPU_COLOR,
            fontweight="bold",
        )
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, color=TEXT_COLOR, fontsize=10)
    ax.set_ylim(0, max(max(anynpu), max(ollama)) * 1.25)
    ax.set_ylabel("Decode throughput (tokens/s)", color=MUTED_COLOR, fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_COLOR)
    fig.text(
        0.01,
        0.01,
        "CPU-only, Apple M1 8 GB, shared machine (load average ~5–6). "
        "Source: benchmarks/smollm-135m-m1-cpu.json",
        fontsize=8,
        color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="benchmarks/smollm-135m-m1-cpu.json")
    parser.add_argument("--out-dir", default="benchmarks/charts")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    targets = {
        "throughput_by_cycle.png": plot_throughput,
        "paired_speedup_by_cycle.png": plot_paired_ratio,
        "summary_comparison.png": plot_summary,
    }
    for name, plot in targets.items():
        path = out_dir / name
        plot(data, path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
