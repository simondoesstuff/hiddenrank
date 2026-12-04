"""Summarize effective recurrent ranks across experiment settings."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Literal, NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .analyze import QUALITY, SHUFFLES

METHODS = {"svd": "SVD", "pca": "PCA"}
COLORS = {"svd": "#2563a6", "pca": "#d2772d"}
INTERVENTIONS = dict(zip(
    ("delete", *SHUFFLES), ("Truncate", "Shuffle per sequence", "Shuffle per step"), strict=True,
))
LINE_STYLES: tuple[Literal["-", "--", "-."], ...] = ("-", "--", "-.")


class Case(NamedTuple):
    task: str
    k: int
    width: int
    depth: int
    seed: int


Row = dict[str, str]


def case_rows(paths: Iterable[Path]) -> dict[Case, list[Row]]:
    cases: dict[Case, list[Row]] = defaultdict(list)
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if "scale" in (reader.fieldnames or []):
                raise ValueError(f"Re-run the analysis for {path} to get both shuffle regimes")
            for row in reader:
                case = Case(
                    row["task"], int(row["k"]), int(row["width"]), int(row["depth"]), int(row["seed"]),
                )
                cases[case].append(row)
    return dict(cases)


def rank_summary(cases: dict[Case, list[Row]]) -> list[dict]:
    results = []
    for (task, k, width, depth, seed), rows in sorted(cases.items()):
        _, minimum_baseline, tolerance = QUALITY[task]
        clean = clean_quality(rows)
        qualified = clean >= minimum_baseline
        by_layer: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            by_layer[row["layer"]].append(row)
        for layer, layer_rows in by_layer.items():
            affected = depth if layer == "all" else 1
            for method in METHODS:
                candidates: dict[tuple[str, int], list[Row]] = defaultdict(list)
                for row in layer_rows:
                    if row["method"] == method and row["intervention"] in INTERVENTIONS:
                        candidates[row["intervention"], int(row["rank"])].append(row)
                for intervention in INTERVENTIONS:
                    result = {
                        "task": task, "k": k, "depth": depth, "width": width, "seed": seed,
                        "alpha": layer_rows[0].get("alpha"), "substeps": layer_rows[0].get("substeps"),
                        "layer": layer, "clean_quality": clean, "qualified": qualified,
                        "method": method, "intervention": intervention, "minimum_rank": None,
                        "quality_at_minimum_rank": None, "retained_weight_fraction": None,
                        "residual_energy_fraction": None, "state_relative_rmse": None,
                        "layer_state_relative_rmse": None,
                        "activity_rank_95": int(layer_rows[0]["activity_rank_95"]),
                    }
                    if qualified:
                        for rank in sorted({key[-1] for key in candidates}):
                            group = candidates.get((intervention, rank))
                            if rank == width:
                                group = candidates.get(("delete", rank))
                            if not group:
                                continue
                            quality = mean(float(row["quality"]) for row in group)
                            if not quality >= clean - tolerance:
                                continue
                            matrix_storage = width**2 if rank == width else 2 * rank * width
                            result.update(
                                minimum_rank=rank, quality_at_minimum_rank=quality,
                                retained_weight_fraction=None if intervention != "delete" else (
                                    ((depth - affected) * width**2 + affected * matrix_storage)
                                    / (depth * width**2)
                                ),
                                residual_energy_fraction=float(group[0]["residual_energy_fraction"]),
                                state_relative_rmse=mean(
                                    float(row["state_relative_rmse"]) for row in group
                                ),
                                layer_state_relative_rmse=mean(
                                    float(row["layer_state_relative_rmse"])
                                    for row in group
                                ),
                            )
                            break
                    results.append(result)
    return results


def plot_rank_scaling(cases: dict[Case, list[Row]], summary: list[dict], path: Path) -> None:
    tasks = sorted({case.task for case in cases}, key=list(QUALITY).index)
    figure, axes = plt.subplots(len(tasks), 3, figsize=(12, 3.5 * len(tasks)), sharey="row", squeeze=False)
    for task, axes_row in zip(tasks, axes, strict=True):
        _, minimum, _ = QUALITY[task]
        task_cases = {case: rows for case, rows in cases.items() if case.task == task}
        widths = sorted({case.width for case in task_cases})
        count = sum(clean_quality(rows) >= minimum for rows in task_cases.values())
        for (intervention, title), axis in zip(INTERVENTIONS.items(), axes_row, strict=True):
            axis.plot(widths, [width / 2 for width in widths], color="0.7", linestyle=":",
                      label="Half width")
            for method, label in METHODS.items():
                by_width: dict[int, list[int]] = defaultdict(list)
                for row in summary:
                    if (row["task"], row["layer"], row["method"], row["intervention"]) == (
                        task, "all", method, intervention
                    ) and row["minimum_rank"] is not None:
                        by_width[row["width"]].append(row["minimum_rank"])
                observed = sorted(by_width)
                axis.plot(observed, [mean(by_width[width]) for width in observed],
                          color=COLORS[method], marker="o", label=label)
            axis.set_xticks(widths)
            axis.set(title=f"{title} · {task.replace('_', ' ')} ({count}/{len(task_cases)})",
                     xlabel="Network width", ylabel="Mean effective rank")
            axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def clean_quality(rows: list[Row]) -> float:
    [baseline] = [row for row in rows if row["intervention"] == "baseline"]
    return float(baseline["quality"])


def plot_bit_scaling(cases: dict[Case, list[Row]], summary: list[dict], path: Path) -> None:
    architectures = sorted({(case.width, case.depth) for case in cases if case.task == "flipflop"})
    figure, axes = plt.subplots(len(architectures), 3, figsize=(12, 4 * len(architectures)), sharey="row", squeeze=False)
    _, minimum, _ = QUALITY["flipflop"]
    for (width, depth), axes_row in zip(architectures, axes, strict=True):
        matched = {
            case: rows for case, rows in cases.items()
            if (case.task, case.width, case.depth) == ("flipflop", width, depth)
        }
        bits = sorted({case.k for case in matched})
        tick_labels = []
        for k in bits:
            baselines = [clean_quality(rows) for case, rows in matched.items() if case.k == k]
            qualified = sum(quality >= minimum for quality in baselines)
            tick_labels.append(f"{k}\n({qualified}/{len(baselines)})")

        for (intervention, title), axis in zip(INTERVENTIONS.items(), axes_row, strict=True):
            axis.plot(bits, bits, color="0.6", linestyle=":", label="Rank = k")
            for method, label in METHODS.items():
                by_k: dict[int, list[int]] = defaultdict(list)
                for row in summary:
                    if (row["task"], row["width"], row["depth"], row["layer"]) != (
                        "flipflop", width, depth, "all"
                    ):
                        continue
                    if (row["method"] == method and row["intervention"] == intervention
                            and row["minimum_rank"] is not None):
                        by_k[row["k"]].append(row["minimum_rank"])
                observed = sorted(by_k)
                averages = [mean(by_k[k]) for k in observed]
                axis.errorbar(
                    observed, averages,
                    yerr=[[avg - min(by_k[k]) for k, avg in zip(observed, averages, strict=True)],
                          [max(by_k[k]) - avg for k, avg in zip(observed, averages, strict=True)]],
                    color=COLORS[method], marker="o", capsize=3, label=label,
                )
            axis.set_xticks(bits, tick_labels)
            axis.set(title=f"{title} · width {width}, depth {depth}",
                     ylim=(-0.03 * width, 1.04 * width),
                     xlabel="Number of bits k (qualified seeds)", ylabel="Effective rank")
            axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_depth(cases: dict[Case, list[Row]], summary: list[dict], path: Path) -> None:
    tasks = sorted({case.task for case in cases}, key=list(QUALITY).index)
    width = max(case.width for case in cases)
    depths = sorted({case.depth for case in cases if case.width == width})
    figure, axes = plt.subplots(
        len(tasks), len(METHODS), figsize=(10, 3.5 * len(tasks) + 0.6),
        sharey="row", squeeze=False,
    )
    layers = ["all", *(str(layer) for layer in range(1, max(depths) + 1))]
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {"all": "black", **{layer: palette[i % len(palette)] for i, layer in enumerate(layers[1:])}}
    lines = dict(zip(INTERVENTIONS, LINE_STYLES, strict=True))
    for task, axes_row in zip(tasks, axes, strict=True):
        _, minimum, _ = QUALITY[task]
        tick_labels = []
        for depth in depths:
            baselines = [
                clean_quality(rows) for case, rows in cases.items()
                if (case.task, case.width, case.depth) == (task, width, depth)
            ]
            qualified = sum(quality >= minimum for quality in baselines)
            tick_labels.append(f"{depth}\n({qualified}/{len(baselines)})")
        for (method, label), axis in zip(METHODS.items(), axes_row, strict=True):
            values: dict[tuple[str, str, int], list[int]] = defaultdict(list)
            for row in summary:
                if (row["task"], row["width"], row["method"]) == (task, width, method):
                    if row["minimum_rank"] is not None:
                        values[row["layer"], row["intervention"], row["depth"]].append(row["minimum_rank"])
            for layer in layers:
                for intervention, style in lines.items():
                    means = [
                        mean(values[layer, intervention, depth])
                        if (layer, intervention, depth) in values else float("nan")
                        for depth in depths
                    ]
                    axis.plot(depths, means, style, color=colors[layer],
                              marker=".", linewidth=2 if layer == "all" else 1)
            axis.set_xticks(depths, tick_labels)
            axis.set(title=f"{label} · {task.replace('_', ' ')} · width {width}",
                     xlabel="Depth (qualified seeds)", xlim=(depths[0] - 0.25, depths[-1] + 0.25),
                     ylim=(-0.03 * width, 1.04 * width))
        axes_row[0].set_ylabel("Mean effective rank per perturbed layer")
    legend = [
        Line2D([], [], color=colors[layer],
               label="All layers" if layer == "all" else f"Layer {layer}")
        for layer in layers
    ]
    legend += [
        Line2D([], [], color="0.4", linestyle=lines[intervention], label=title)
        for intervention, title in INTERVENTIONS.items()
    ]
    figure.legend(handles=legend, loc="lower center", ncols=min(4, len(legend)), fontsize=8)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, nargs="+")
    args = parser.parse_args()
    cases = case_rows(args.inputs)
    results = rank_summary(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    if len({case.k for case in cases if case.task == "flipflop"}) > 1:
        plot_bit_scaling(cases, results, args.plot)
    elif any(case.depth > 1 for case in cases):
        plot_depth(cases, results, args.plot)
    else:
        plot_rank_scaling(cases, results, args.plot)


if __name__ == "__main__":
    main()
