#!/usr/bin/env python3
"""Generate the cross-arm API-cost trade-off figure used in the paper."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from localization_bench.stats.runs_stats.model_allocation_data import (  # type: ignore
        AllocationConfig,
        add_common_args,
        compute_allocation_rows,
        config_from_args,
    )
else:
    from .model_allocation_data import (
        AllocationConfig,
        add_common_args,
        compute_allocation_rows,
        config_from_args,
    )


PAPER_FIGURE_FILENAME = "cross_arm_quality_api_cost_tradeoff.png"
MODEL_LABELS = {
    "glm47": "GLM-4.7-Flash (30B-A3B)",
    "gemma-4-E4B-it": "Gemma-4-E4B",
    "Qwen3-30B-A3B-Instruct-2507": "Qwen3-30B-A3B",
    "Qwen3-Coder-30B-A3B-Instruct": "Qwen3-Coder-30B-A3B",
    "Qwen3-4B-Instruct-2507": "Qwen3-4B",
}
MODEL_COLORS = {
    "glm47": "#1b9e77",
    "gemma-4-E4B-it": "#d95f02",
    "Qwen3-30B-A3B-Instruct-2507": "#7570b3",
    "Qwen3-Coder-30B-A3B-Instruct": "#e7298a",
    "Qwen3-4B-Instruct-2507": "#666666",
}
MODEL_ORDER = (
    "glm47",
    "gemma-4-E4B-it",
    "Qwen3-30B-A3B-Instruct-2507",
    "Qwen3-Coder-30B-A3B-Instruct",
    "Qwen3-4B-Instruct-2507",
)


class _SideBySideMarkerHandler(HandlerBase):
    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        x_positions = [xdescent + width * 0.22, xdescent + width * 0.78]
        y = ydescent + height / 2
        artists = []
        for x, handle in zip(x_positions, orig_handle, strict=True):
            artists.append(
                Line2D(
                    [x],
                    [y],
                    marker=handle.get_marker(),
                    markersize=handle.get_markersize(),
                    linestyle="None",
                    markerfacecolor=handle.get_markerfacecolor(),
                    markeredgecolor=handle.get_markeredgecolor(),
                    markeredgewidth=handle.get_markeredgewidth(),
                    transform=trans,
                )
            )
        return artists


def _model_legend_handle(model: str) -> tuple[Line2D, Line2D]:
    common = {
        "color": "none",
        "markerfacecolor": "white",
        "markeredgecolor": MODEL_COLORS[model],
        "markeredgewidth": 2.4,
    }
    return (
        Line2D([0], [0], marker="o", markersize=8.8, **common),
        Line2D([0], [0], marker="s", markersize=8.4, **common),
    )


def make_paper_figure(config: AllocationConfig) -> Path:
    """Plot retained localization quality against estimated API-cost reduction."""
    tradeoff_threshold = 80
    x_min = -5
    x_max = 102
    arms = [
        ("transformed_swe_bench", "SWE"),
        ("test", "IssueLoc"),
    ]
    marker_by_split = {
        "transformed_swe_bench": "o",
        "test": "s",
    }
    marker_size_by_split = {
        "transformed_swe_bench": 210,
        "test": 165,
    }

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split, _label in arms:
        rows_by_split[split] = [
            {
                "model": "glm47",
                "hit3": 100.0,
                "f1": 100.0,
                "api_cost": 0.0,
            },
            *compute_allocation_rows(replace(config, split=split)),
        ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#94a3b8",
            "axes.labelcolor": "#0f172a",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.143333333333333, 6.456666666666667), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.81, bottom=0.23, wspace=0.065)

    for ax, (metric, title) in zip(
        axes,
        [
            ("hit3", "(a) Hit@3 retained vs. API cost"),
            ("f1", "(b) F1 retained vs. API cost"),
        ],
        strict=True,
    ):
        ax.add_patch(
            Rectangle(
                (tradeoff_threshold, tradeoff_threshold),
                x_max - tradeoff_threshold,
                103 - tradeoff_threshold,
                facecolor="#dcfce7",
                edgecolor="none",
                alpha=0.58,
                zorder=-2,
            )
        )
        for split, _arm_label in arms:
            for row in rows_by_split[split]:
                ax.scatter(
                    row["api_cost"],
                    row[metric],
                    s=marker_size_by_split[split],
                    marker=marker_by_split[split],
                    facecolors="white",
                    edgecolors=MODEL_COLORS.get(row["model"], "#666666"),
                    linewidths=3.0,
                    zorder=3,
                )

        ax.axhline(tradeoff_threshold, color="#5f6368", linestyle=(0, (5, 3)), linewidth=1.9, zorder=1)
        ax.axvline(tradeoff_threshold, color="#5f6368", linestyle=(0, (5, 3)), linewidth=1.9, zorder=1)
        ax.text(x_min + 1.5, tradeoff_threshold + 1.2, "80% quality", color="#666666", fontsize=14)
        ax.text(tradeoff_threshold + 1.5, 100.9, "80% cost", color="#666666", fontsize=14, ha="left")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(70, 103)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([70, 80, 90, 100])
        ax.set_xlabel("Estimated API cost reduction (%)", fontsize=17, labelpad=8)
        ax.set_title(title, fontsize=19, pad=7)
        ax.grid(True, color="#e5e5e5", linewidth=1.05)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=14, width=1.5, length=6)
        for spine in ax.spines.values():
            spine.set_linewidth(1.4)
            spine.set_color("black")

    axes[0].set_ylabel("Retained quality (%)", fontsize=17, labelpad=8)
    axes[1].tick_params(labelleft=False)

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=marker_by_split[split],
                color="none",
                markerfacecolor="white",
                markeredgecolor="#222222",
                markeredgewidth=2.4,
                markersize=10,
                label=label,
            )
            for split, label in arms
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=2,
        frameon=False,
        fontsize=16,
        handletextpad=0.35,
        columnspacing=1.9,
    )
    model_handles = [_model_legend_handle(model) for model in MODEL_ORDER]
    fig.legend(
        handles=model_handles,
        labels=[MODEL_LABELS[model] for model in MODEL_ORDER],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=len(model_handles),
        frameon=False,
        fontsize=15,
        handletextpad=0.45,
        columnspacing=1.5,
        handlelength=1.7,
        handler_map={tuple: _SideBySideMarkerHandler()},
    )

    config.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.out_dir / PAPER_FIGURE_FILENAME
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the API-cost trade-off figure used in the paper.")
    add_common_args(parser)
    return parser.parse_args()


def main() -> int:
    out_path = make_paper_figure(config_from_args(parse_args()))
    print(f"Wrote: {out_path}")
    return 0


__all__ = ["PAPER_FIGURE_FILENAME", "make_paper_figure"]


if __name__ == "__main__":
    raise SystemExit(main())
