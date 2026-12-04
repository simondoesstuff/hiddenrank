"""Render the emergence paper figures from the completed sweep summaries."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .summarize import Case, INTERVENTIONS, LINE_STYLES, METHODS, QUALITY

TASKS = {"flipflop": "Flip-flop", "inner_product": "Inner product"}
COLORS = ("#175a8b", "#ad5721", "#68529c")
MARKERS = ("o", "s", "^")
RANK_LABEL = "Structured rank per layer"
PCA_TRUNCATION = ("pca", "delete")


class SeedResult(NamedTuple):
    quality: float
    qualified: bool
    rank: int | None


type Summary = dict[Case, dict[tuple[str, str], SeedResult]]


def read_summary(path: Path, alpha: float) -> Summary:
    summary: Summary = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["layer"] != "all":
                continue
            if float(row["alpha"]) != alpha:
                raise ValueError(f"Unexpected integration step size in {path}")
            case = Case(row["task"], int(row["k"]), int(row["width"]), int(row["depth"]), int(row["seed"]))
            treatment = (row["method"], row["intervention"])
            quality = float(row["clean_quality"])
            qualified = quality >= QUALITY[case.task][1]
            rank = int(row["minimum_rank"]) if row["minimum_rank"] else None
            if row["qualified"] != str(qualified) or qualified != (rank is not None):
                raise ValueError(f"Inconsistent ranks or qualification in {path} for {case}, {treatment}")
            if treatment in summary[case]:
                raise ValueError(f"Duplicate summary row in {path} for {case}, {treatment}")
            summary[case][treatment] = SeedResult(quality, qualified, rank)
    if not summary:
        raise ValueError(f"No joint interventions found in {path}")
    return dict(summary)


def combine_architecture_sweeps(width: Summary, depth: Summary) -> dict[Case, SeedResult]:
    combined = {case: results[PCA_TRUNCATION] for case, results in width.items()}
    for case, results in depth.items():
        result = results[PCA_TRUNCATION]
        if combined.setdefault(case, result) != result:
            raise ValueError(f"Width and depth sweeps disagree on the PCA truncation result for {case}")
    return combined


def matched_ranks(
    discrete: dict[Case, SeedResult], euler: dict[Case, SeedResult], task: str,
) -> Counter[tuple[int, int]]:
    pairs: Counter[tuple[int, int]] = Counter()
    for case in discrete.keys() & euler.keys():
        if case.task != task:
            continue
        a, b = discrete[case], euler[case]
        if a.qualified and b.qualified and a.rank is not None and b.rank is not None:
            pairs[a.rank, b.rank] += 1
    return pairs


def counts(cases: Iterable[Case], summary: Summary) -> str:
    qualified = [summary[case][PCA_TRUNCATION].qualified for case in cases]
    return f"{sum(qualified)}/{len(qualified)}"


def scaling_figure(
    summary: Summary, sweep: str, xlabel: str, methods: tuple[str, ...],
) -> Figure:
    figure, axes = plt.subplots(len(methods), 2, figsize=(7.2, 2.05 * len(methods) + 0.75),
                               sharex="col", sharey=True, squeeze=False)
    figure.subplots_adjust(left=0.15, right=0.98, bottom=1.02 / figure.get_figheight(),
                           top=1 - 0.30 / figure.get_figheight(), wspace=0.16, hspace=0.19)
    cases_at: dict[tuple[str, int], list[Case]] = defaultdict(list)
    for case in summary:
        if case.k == 2:
            value = case.width if sweep == "width" else case.depth
            cases_at[case.task, value].append(case)
    for column, (task, title) in enumerate(TASKS.items()):
        values = sorted(value for name, value in cases_at if name == task)
        axes[0, column].set_title(title)
        for row, method in enumerate(methods):
            axis = axes[row, column]
            for (intervention, label), color, line, marker in zip(
                INTERVENTIONS.items(), COLORS, LINE_STYLES, MARKERS, strict=True,
            ):
                averages = []
                for value in values:
                    ranks = [summary[case][method, intervention].rank for case in cases_at[task, value]]
                    observed = [rank for rank in ranks if rank is not None]
                    averages.append(mean(observed) if observed else float("nan"))
                axis.plot(values, averages, linestyle=line, color=color, marker=marker, label=label,
                          markerfacecolor="white", markersize=4.6)
            if column == 0:
                axis.text(-0.19, 0.5, METHODS[method], transform=axis.transAxes,
                          ha="center", va="center", rotation=90, fontweight="bold")
        labels = [f"{value}\n({counts(cases_at[task, value], summary)})" for value in values]
        axes[-1, column].set_xticks(values, labels)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    figure.supylabel(f"Mean {RANK_LABEL.lower()}", x=0.029, y=0.56)
    figure.supxlabel(xlabel, x=0.565, y=0.38 / figure.get_figheight())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=3, frameon=False)
    return figure


def bit_figure(summary: Summary) -> Figure:
    figure, axis = plt.subplots(figsize=(4.0, 3.1), layout="constrained")
    by_bit: dict[int, list[Case]] = defaultdict(list)
    for case in summary:
        if (case.task, case.width, case.depth) == ("flipflop", 64, 1):
            by_bit[case.k].append(case)
    bits = sorted(by_bit)
    axis.plot(bits, bits, color="0.45", linestyle=":", label="Rank = $k$")
    averages = []
    for k in bits:
        ranks = [summary[case][PCA_TRUNCATION].rank for case in by_bit[k]]
        observed = [rank for rank in ranks if rank is not None]
        average = mean(observed) if observed else float("nan")
        averages.append(average)
        if observed:
            axis.errorbar(k, average, yerr=[[average - min(observed)], [max(observed) - average]],
                          fmt="none", color=COLORS[0], capsize=3)
    axis.plot(bits, averages, color=COLORS[0], marker="o", label="PCA truncation")
    axis.set_xticks(bits, [f"{k}\n({counts(by_bit[k], summary)})" for k in bits])
    axis.set(xlabel="Number of bits $k$", ylabel=RANK_LABEL, ylim=(0, None),
             title="Flip-flop (width 64, depth 1)")
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.legend(loc="upper left", frameon=False)
    return figure


def quality_bars(
    axis: Axes, results: dict[Case, SeedResult], task: str, architectures: list[tuple[int, int]],
) -> None:
    metric, cutoff, _ = QUALITY[task]
    for position, (width, depth) in enumerate(architectures):
        seeds = [
            results[case] for case in sorted(results)
            if (case.task, case.k, case.width, case.depth) == (task, 2, width, depth)
        ]
        if not seeds:
            continue
        spacing = 0.78 / len(seeds)
        axis.bar([position + spacing * (i - (len(seeds) - 1) / 2) for i in range(len(seeds))],
                 [seed.quality for seed in seeds], width=0.9 * spacing,
                 color=[COLORS[0] if seed.qualified else "#b9c2cb" for seed in seeds], zorder=3)
        axis.text(position, 1.035, f"{sum(seed.qualified for seed in seeds)}/{len(seeds)}",
                  ha="center", va="bottom", fontsize=8)
    axis.axhline(cutoff, color="0.25", linestyle="--", linewidth=1.0, zorder=4)
    axis.set(xlim=(-0.55, len(architectures) - 0.45), ylabel=metric.replace("Inner-product ", ""),
             ylim=(-0.1 if task == "inner_product" else 0, 1.13))
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])


def rank_scatter(axis: Axes, pairs: Counter[tuple[int, int]], extent: int) -> None:
    axis.plot([0, extent], [0, extent], color="0.45", linestyle=":", linewidth=1)
    for (discrete, euler), count in sorted(pairs.items()):
        axis.scatter(discrete, euler, s=34, color=COLORS[0], edgecolor="white", linewidth=0.6, zorder=3)
        if count > 1:
            axis.annotate(f"×{count}", (discrete, euler), xytext=(5, 5), textcoords="offset points",
                          color=COLORS[0], fontsize=8)
    axis.text(0.95, 0.08, f"$n={pairs.total()}$ pairs", transform=axis.transAxes, ha="right")
    axis.set(xlim=(0, extent), ylim=(0, extent), ylabel="Euler structured rank")
    axis.set_aspect("equal")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def integration_figure(discrete: dict[Case, SeedResult], euler: dict[Case, SeedResult]) -> Figure:
    width_group = sorted({(case.width, case.depth) for case in euler if case.k == 2 and case.depth == 1})
    depth_group = sorted({(case.width, case.depth) for case in euler if case.k == 2 and case.depth > 1},
                         key=lambda architecture: architecture[1])
    architectures = width_group + depth_group
    discrete = {case: result for case, result in discrete.items() if case.k == 2}
    euler = {case: result for case, result in euler.items() if case.k == 2}
    matches = {task: matched_ranks(discrete, euler, task) for task in TASKS}
    largest_rank = max((max(pair) for pairs in matches.values() for pair in pairs), default=0)
    extent = max(4, largest_rank + max(4, largest_rank // 8))
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), width_ratios=(2.6, 1), squeeze=False)
    figure.subplots_adjust(left=0.13, right=0.96, top=0.90, bottom=0.21, wspace=0.28, hspace=0.25)
    axes[0, 0].set_title("a  Euler baseline performance", loc="left", fontweight="bold")
    axes[0, 1].set_title("b  Matched ranks", loc="left", fontweight="bold")
    for (task, title), (bars, scatter) in zip(TASKS.items(), axes, strict=True):
        quality_bars(bars, euler, task, architectures)
        rank_scatter(scatter, matches[task], extent)
        bars.text(-0.22, 0.5, title, transform=bars.transAxes, ha="center", va="center",
                  rotation=90, fontweight="bold")
    axes[0, 0].set_xticks(range(len(architectures)), [""] * len(architectures))
    axes[0, 1].tick_params(labelbottom=False)
    bars = axes[1, 0]
    bars.set_xticks(range(len(architectures)), [f"({w}, {d})" for w, d in architectures])
    transform = bars.get_xaxis_transform()
    for start, end, label in (
        (0, len(width_group) - 1, "Fixed depth (1)"),
        (len(width_group), len(architectures) - 1, "Fixed width (64)"),
    ):
        bars.plot([start - 0.37, end + 0.37], [-0.18, -0.18], transform=transform,
                  color="0.4", linewidth=0.8, clip_on=False)
        bars.text((start + end) / 2, -0.22, label, transform=transform, ha="center", va="top", fontsize=8)
    bars.set_xlabel("Architecture (width, depth)", labelpad=28)
    axes[1, 1].set_xlabel("Discrete structured rank")
    figure.legend(handles=[
        Patch(facecolor=COLORS[0], label="Qualified seed"),
        Patch(facecolor="#b9c2cb", label="Below cutoff"),
        Line2D([], [], color="0.25", linestyle="--", label="Qualification cutoff"),
    ], loc="lower center", ncols=3, frameon=False)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--bits", type=Path, required=True)
    parser.add_argument("--euler-width", type=Path, required=True)
    parser.add_argument("--euler-depth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    width = read_summary(args.width, 1.0)
    depth = read_summary(args.depth, 1.0)
    bits = read_summary(args.bits, 1.0)
    discrete = combine_architecture_sweeps(width, depth)
    euler = combine_architecture_sweeps(
        read_summary(args.euler_width, 0.25), read_summary(args.euler_depth, 0.25),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.75, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e5e9ee", "grid.linewidth": 0.65,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
    }):
        figures = (
            scaling_figure(width, "width", "Width (depth 1, $k=2$)", ("pca", "svd")),
            scaling_figure(depth, "depth", "Depth (width 64, $k=2$)", ("pca",)),
            bit_figure(bits),
            integration_figure(discrete, euler),
        )
        for name, figure in zip(("01-width", "02-depth", "03-bits", "04-integration"), figures, strict=True):
            figure.savefig(args.output_dir / f"{name}.pdf")
            figure.savefig(args.output_dir / f"{name}.png", dpi=300)
            plt.close(figure)


if __name__ == "__main__":
    main()
