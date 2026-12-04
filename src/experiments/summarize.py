"""Summarize task-preserving ranks and held-out perturbation responses."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .analyze import QUALITY

METHODS = {"svd": "SVD", "pca": "PCA", "sensitivity": "Sensitivity"}
COLORS = {"svd": "#2563a6", "pca": "#d2772d", "sensitivity": "#28856c"}
DELETE = ("delete", "none", "none")
SHUFFLE = ("shuffle", "fixed", "permutation")
REPLACEMENTS = (
    ("replace", "sequence", "gaussian"),
    ("replace", "step", "gaussian"),
    ("replace", "sequence", "student_t"),
    ("replace", "step", "student_t"),
)
Case = tuple[str, int, int, float, int]
Row = dict[str, str]


def case_rows(paths: Iterable[Path]) -> dict[Case, list[Row]]:
    cases: dict[Case, list[Row]] = defaultdict(list)
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case = (
                    row["task"], int(row["width"]), int(row["seed"]),
                    float(row["init_gain"]), int(row.get("depth", "1")),
                )
                cases[case].append(row)
    return dict(cases)


def rank_summary(cases: dict[Case, list[Row]]) -> list[dict]:
    results = []
    for (task, width, seed, gain, depth), rows in sorted(cases.items()):
        _, minimum_baseline, tolerance = QUALITY[task]
        [baseline] = [row for row in rows if row["intervention"] == "baseline"]
        clean = float(baseline["quality"])
        qualified = clean >= minimum_baseline
        has_shuffle = any(row["intervention"] == "shuffle" for row in rows)
        conditions = (DELETE, SHUFFLE) if has_shuffle else (DELETE, *REPLACEMENTS)
        by_layer: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            by_layer[row.get("layer", "all")].append(row)
        for layer, layer_rows in by_layer.items():
            affected = depth if layer == "all" else 1
            for method in METHODS:
                candidates: dict[tuple[str, str, str, int], list[Row]] = defaultdict(list)
                for row in layer_rows:
                    if row["method"] == method:
                        key = (row["intervention"], row["cadence"], row["distribution"], int(row["rank"]))
                        candidates[key].append(row)
                for intervention, cadence, distribution in conditions:
                    result = {
                        "task": task, "depth": depth, "width": width, "seed": seed,
                        "init_gain": gain, "layer": layer, "clean_quality": clean,
                        "qualified": qualified, "method": method, "intervention": intervention,
                        "cadence": cadence, "distribution": distribution, "minimum_rank": None,
                        "quality_at_minimum_rank": None, "retained_weight_fraction": None,
                        "residual_energy_fraction": None, "state_relative_rmse": None,
                        "layer_state_relative_rmse": None,
                        "activity_rank_95": int(layer_rows[0]["activity_rank_95"]),
                    }
                    if qualified:
                        for rank in sorted({key[-1] for key in candidates}):
                            group = candidates.get((intervention, cadence, distribution, rank))
                            if rank == width:
                                group = candidates.get((*DELETE, rank))
                            if not group:
                                continue
                            quality = mean(float(row["quality"]) for row in group)
                            if not quality >= clean - tolerance:
                                continue
                            residual_gain = float(group[0]["residual_rms_gain"])
                            trained_gain = float(group[0]["trained_rms_gain"])
                            matrix_storage = (
                                width**2 if rank == width else
                                2 * rank * width + int(intervention == "replace")
                            )
                            result.update(
                                minimum_rank=rank, quality_at_minimum_rank=quality,
                                retained_weight_fraction=None if intervention == "shuffle" else (
                                    ((depth - affected) * width**2 + affected * matrix_storage)
                                    / (depth * width**2)
                                ),
                                residual_energy_fraction=(
                                    (residual_gain / trained_gain) ** 2 if trained_gain else 0.0
                                ),
                                state_relative_rmse=mean(
                                    float(row["state_relative_rmse"]) for row in group
                                ),
                                layer_state_relative_rmse=mean(
                                    float(row.get("layer_state_relative_rmse", row["state_relative_rmse"]))
                                    for row in group
                                ),
                            )
                            break
                    results.append(result)
    return results


def plot_rank_scaling(cases: dict[Case, list[Row]], summary: list[dict], path: Path) -> None:
    tasks = sorted({case[0] for case in cases}, key=list(QUALITY).index)
    has_shuffle = any(row["intervention"] == "shuffle" for row in summary)
    controls = ((DELETE, "o"), (SHUFFLE, "D")) if has_shuffle else (
        (DELETE, "o"), (REPLACEMENTS[0], "^"), (REPLACEMENTS[1], "s")
    )
    figure, axes = plt.subplots(len(tasks), 3, figsize=(12, 3.5 * len(tasks)), squeeze=False)
    for index, task in enumerate(tasks):
        quality_label, _, tolerance = QUALITY[task]
        rank_ax, seq_ax, step_ax = axes[index]
        task_cases = {case: rows for case, rows in cases.items() if case[0] == task}
        width_max = max(case[1] for case in task_cases)
        seq_ax.sharey(step_ax)
        rank_ax.plot([0, width_max], [0, width_max / 2], color="0.7", linestyle=":",
                     label="Half width")
        for method, label in METHODS.items():
            offset = {"svd": -1.2, "pca": 0, "sensitivity": 1.2}[method]
            for (intervention, cadence, distribution), marker in controls:
                by_width: dict[int, list[int]] = defaultdict(list)
                for row in summary:
                    if (row["task"] == task and row["method"] == method
                            and row["minimum_rank"] is not None
                            and row["intervention"] == intervention and row["cadence"] == cadence
                            and row["distribution"] == distribution):
                        by_width[row["width"]].append(row["minimum_rank"])
                widths = sorted(by_width)
                rank_ax.plot([width + offset for width in widths],
                             [mean(by_width[width]) for width in widths],
                             color=COLORS[method], marker=marker,
                             linestyle="-" if intervention == "delete" else "none",
                             label=label if intervention == "delete" else None)
        qualified = {
            (item["task"], item["width"], item["seed"], item["init_gain"], item["depth"])
            for item in summary if item["qualified"]
        }
        selected = {
            ((item["task"], item["width"], item["seed"], item["init_gain"], item["depth"]),
             item["method"]): (item["clean_quality"], item["minimum_rank"])
            for item in summary
            if item["layer"] == "all" and item["intervention"] == ("shuffle" if has_shuffle else "delete")
            and item["minimum_rank"] is not None and item["minimum_rank"] < item["width"]
        }
        for cadence, axis in (("sequence", seq_ax), ("step", step_ax)):
            for method in METHODS:
                for distribution, line in (("gaussian", "-"), ("student_t", "--")):
                    by_scale: dict[float, list[float]] = defaultdict(list)
                    for case, rows in task_cases.items():
                        if case not in qualified or case[1] != width_max:
                            continue
                        selection = selected.get((case, method))
                        if selection is None:
                            continue
                        clean, rank = selection
                        by_scale[0].append(0)
                        for row in rows:
                            if (row["method"] == method and row["intervention"] == "add"
                                    and row["cadence"] == cadence and row["distribution"] == distribution
                                    and int(row["rank"]) == rank):
                                by_scale[float(row["scale"])].append(float(row["quality"]) - clean)
                    scales = sorted(by_scale)
                    axis.plot(scales, [mean(by_scale[scale]) for scale in scales],
                              color=COLORS[method], linestyle=line)
            axis.axhline(-tolerance, color="0.7", linestyle=":")
            axis.set(title=f"Noise per {cadence}, width {width_max}",
                     xlabel="Noise RMS / residual RMS", ylabel=f"Change in {quality_label}")
        count = len(qualified.intersection(task_cases))
        rank_ax.set(title=f"{task.replace('_', ' ').capitalize()}  ({count}/{len(task_cases)} qualified)",
                    xlabel="Network width", ylabel="Mean smallest passing rank")
        rank_ax.legend(loc="best", fontsize=8)
    rank_key = ("circles = delete, diamonds = shuffle" if has_shuffle else
                "circles = delete, triangles = sequence replacement, squares = step replacement")
    figure.suptitle(f"Retained rank: {rank_key}\n"
                    "Additive noise: solid = Gaussian, dashed = Student t")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_depth(cases: dict[Case, list[Row]], path: Path) -> None:
    tasks = sorted({case[0] for case in cases}, key=list(QUALITY).index)
    depths = sorted({case[4] for case in cases})
    width = max(case[1] for case in cases)
    figure, axes = plt.subplots(
        len(tasks), len(depths), figsize=(3.8 * len(depths) + 0.6, 3.1 * len(tasks) + 0.8),
        sharex=True, sharey="row", squeeze=False,
    )
    layers = ["all", *(str(layer) for layer in range(1, max(depths) + 1))]
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {"all": "black", **{layer: palette[i % len(palette)] for i, layer in enumerate(layers[1:])}}
    has_shuffle = any(row["intervention"] == "shuffle" for rows in cases.values() for row in rows)
    comparison = "shuffle" if has_shuffle else "replace"
    lines: dict[str, Literal["-", "--"]] = {"delete": "-", comparison: "--"}
    for task, axes_row in zip(tasks, axes, strict=True):
        quality_name, minimum, tolerance = QUALITY[task]
        for depth, axis in zip(depths, axes_row, strict=True):
            matched = [
                rows for (case_task, case_width, _, _, case_depth), rows in cases.items()
                if (case_task, case_width, case_depth) == (task, width, depth)
            ]
            values: dict[tuple[str, str, int], list[float]] = defaultdict(list)
            qualified = 0
            for rows in matched:
                clean = next(float(row["quality"]) for row in rows if row["intervention"] == "baseline")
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
                            seed_values[layer, comparison, rank].append(delta)
                    elif intervention == comparison and (
                        has_shuffle or (row["cadence"] == "step" and row["distribution"] == "gaussian")
                    ):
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
        Line2D([], [], color="0.4", linestyle=lines[comparison],
               label="Shuffle residual" if has_shuffle else "Gaussian replacement per step"),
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
    if any(case[4] > 1 for case in cases):
        plot_depth(cases, args.plot)
    else:
        plot_rank_scaling(cases, results, args.plot)


if __name__ == "__main__":
    main()
