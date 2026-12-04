"""Summarize task-preserving ranks and held-out perturbation responses."""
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

from .analyze import QUALITY

METHODS = {"svd": "SVD", "pca": "PCA", "sensitivity": "Sensitivity"}
COLORS = {"svd": "#2563a6", "pca": "#d2772d", "sensitivity": "#28856c"}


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
            for row in csv.DictReader(stream):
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
                    if row["method"] == method and row["intervention"] in ("delete", "shuffle"):
                        candidates[row["intervention"], int(row["rank"])].append(row)
                for intervention in ("delete", "shuffle"):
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
                                retained_weight_fraction=None if intervention == "shuffle" else (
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
    figure, axes = plt.subplots(len(tasks), 3, figsize=(12, 3.5 * len(tasks)), squeeze=False)
    for task, (rank_ax, seq_ax, step_ax) in zip(tasks, axes, strict=True):
        quality_label, minimum, tolerance = QUALITY[task]
        task_cases = {case: rows for case, rows in cases.items() if case.task == task}
        width_max = max(case.width for case in task_cases)
        task_summary = [row for row in summary if row["task"] == task and row["layer"] == "all"]
        seq_ax.sharey(step_ax)
        rank_ax.plot([0, width_max], [0, width_max / 2], color="0.7", linestyle=":",
                     label="Half width")
        for method, label in METHODS.items():
            for intervention, marker in (("delete", "o"), ("shuffle", "D")):
                by_width: dict[int, list[int]] = defaultdict(list)
                for row in task_summary:
                    if (row["method"] == method and row["intervention"] == intervention
                            and row["minimum_rank"] is not None):
                        by_width[row["width"]].append(row["minimum_rank"])
                widths = sorted(by_width)
                rank_ax.plot(widths, [mean(by_width[width]) for width in widths],
                             color=COLORS[method], marker=marker,
                             linestyle="-" if intervention == "delete" else "--",
                             label=label if intervention == "delete" else None)
        selected = {
            (Case(row["task"], row["k"], row["width"], row["depth"], row["seed"]), row["method"]):
            (row["clean_quality"], row["minimum_rank"])
            for row in task_summary
            if row["intervention"] == "shuffle" and row["minimum_rank"] is not None
            and row["minimum_rank"] < row["width"]
        }
        for cadence, axis in (("sequence", seq_ax), ("step", step_ax)):
            for method in METHODS:
                by_scale: dict[float, list[float]] = defaultdict(list)
                for case, rows in task_cases.items():
                    selection = selected.get((case, method))
                    if case.width != width_max or selection is None:
                        continue
                    clean, rank = selection
                    by_scale[0].append(0)
                    for row in rows:
                        if (row["method"] == method and row["intervention"] == "add"
                                and row["cadence"] == cadence and int(row["rank"]) == rank):
                            by_scale[float(row["scale"])].append(float(row["quality"]) - clean)
                scales = sorted(by_scale)
                axis.plot(scales, [mean(by_scale[scale]) for scale in scales], color=COLORS[method])
            axis.axhline(-tolerance, color="0.7", linestyle=":")
            axis.set(title=f"Noise per {cadence}, width {width_max}",
                     xlabel="Noise RMS / residual RMS", ylabel=f"Change in {quality_label}")
        count = sum(clean_quality(rows) >= minimum for rows in task_cases.values())
        rank_ax.set(title=f"{task.replace('_', ' ').capitalize()} ({count}/{len(task_cases)} qualified)",
                    xlabel="Network width", ylabel="Mean smallest passing rank")
        rank_ax.legend(loc="best", fontsize=8)
    figure.suptitle("Retained rank (circles for delete, diamonds for shuffle) and Gaussian noise")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def clean_quality(rows: list[Row]) -> float:
    [baseline] = [row for row in rows if row["intervention"] == "baseline"]
    return float(baseline["quality"])


def plot_bit_scaling(cases: dict[Case, list[Row]], summary: list[dict], path: Path) -> None:
    architectures = sorted({(case.width, case.depth) for case in cases if case.task == "flipflop"})
    figure, axes = plt.subplots(len(architectures), 2, figsize=(9, 4 * len(architectures)), squeeze=False)
    _, minimum, _ = QUALITY["flipflop"]
    for (width, depth), pair in zip(architectures, axes, strict=True):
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

        for (intervention, title), axis in zip(
            (("delete", "Delete residual"), ("shuffle", "Shuffle residual")), pair, strict=True,
        ):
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
            axis.set(title=f"{title} · width {width}, depth {depth}", ylim=(0, None),
                     xlabel="Number of bits k (qualified seeds)", ylabel="Smallest passing rank")
            axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_depth(cases: dict[Case, list[Row]], path: Path) -> None:
    tasks = sorted({case.task for case in cases}, key=list(QUALITY).index)
    depths = sorted({case.depth for case in cases})
    width = max(case.width for case in cases)
    figure, axes = plt.subplots(
        len(tasks), len(depths), figsize=(3.8 * len(depths) + 0.6, 3.1 * len(tasks) + 0.8),
        sharex=True, sharey="row", squeeze=False,
    )
    layers = ["all", *(str(layer) for layer in range(1, max(depths) + 1))]
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {"all": "black", **{layer: palette[i % len(palette)] for i, layer in enumerate(layers[1:])}}
    lines: dict[str, Literal["-", "--"]] = {"delete": "-", "shuffle": "--"}
    for task, axes_row in zip(tasks, axes, strict=True):
        quality_name, minimum, tolerance = QUALITY[task]
        for depth, axis in zip(depths, axes_row, strict=True):
            matched = [
                rows for case, rows in cases.items()
                if (case.task, case.width, case.depth) == (task, width, depth)
            ]
            values: dict[tuple[str, str, int], list[float]] = defaultdict(list)
            qualified = 0
            for rows in matched:
                clean = clean_quality(rows)
                if not clean >= minimum:
                    continue
                qualified += 1
                seed_values: dict[tuple[str, str, int], list[float]] = defaultdict(list)
                for row in rows:
                    if row["method"] != "pca":
                        continue
                    layer, rank, intervention = row["layer"], int(row["rank"]), row["intervention"]
                    delta = float(row["quality"]) - clean
                    if intervention == "delete":
                        seed_values[layer, intervention, rank].append(delta)
                        if rank == width:
                            seed_values[layer, "shuffle", rank].append(delta)
                    elif intervention == "shuffle":
                        seed_values[layer, intervention, rank].append(delta)
                for condition, repeats in seed_values.items():
                    values[condition].append(mean(repeats))
            for layer in layers:
                for intervention, linestyle in lines.items():
                    points = sorted(
                        (rank, mean(changes))
                        for (scope, operation, rank), changes in values.items()
                        if scope == layer and operation == intervention
                    )
                    if points:
                        ranks, changes = zip(*points, strict=True)
                        axis.plot(ranks, changes, linestyle, color=colors[layer],
                                  marker=".", linewidth=2 if layer == "all" else 1)
            axis.axhline(-tolerance, color="0.6", linestyle=":", linewidth=1)
            axis.set_title(f"Depth {depth} ({qualified}/{len(matched)} qualified)", fontsize=10)
            axis.set_yscale("symlog", linthresh=tolerance)
        axes_row[0].set_ylabel(f"Change in {quality_name}")
    for axis in axes[-1]:
        axis.set_xlabel("Retained rank per perturbed layer")
    legend = [
        Line2D([], [], color=colors[layer],
               label="All layers" if layer == "all" else f"Layer {layer}")
        for layer in layers
    ]
    legend += [
        Line2D([], [], color="0.4", linestyle=lines["delete"], label="Delete"),
        Line2D([], [], color="0.4", linestyle=lines["shuffle"], label="Shuffle residual"),
        Line2D([], [], color="0.6", linestyle=":", label="Tolerance"),
    ]
    figure.suptitle(f"PCA of recurrent drive at width {width}")
    figure.legend(handles=legend, loc="lower center", ncols=min(4, len(legend)), fontsize=8)
    figure.tight_layout(rect=(0, 0.1, 1, 0.96))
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
        plot_depth(cases, args.plot)
    else:
        plot_rank_scaling(cases, results, args.plot)


if __name__ == "__main__":
    main()
