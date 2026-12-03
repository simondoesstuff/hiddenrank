"""Summarize task-preserving ranks and held-out perturbation responses."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

QUALITY = {
    "flipflop": ("Exact-vector accuracy", 0.95, 0.02),
    "inner_product": ("Inner-product R²", 0.80, 0.05),
}
METHODS = {"svd": "SVD", "pca": "PCA", "sensitivity": "Sensitivity"}
COLORS = {"svd": "#2563a6", "pca": "#d2772d", "sensitivity": "#28856c"}
RANK_CONDITIONS = (
    ("delete", "none", "none"),
    ("replace", "sequence", "gaussian"),
    ("replace", "step", "gaussian"),
    ("replace", "sequence", "student_t"),
    ("replace", "step", "student_t"),
)
Case = tuple[str, int, int, float]
Row = dict[str, str]


def case_rows(paths: Iterable[Path]) -> dict[Case, list[Row]]:
    cases: dict[Case, list[Row]] = defaultdict(list)
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case = (row["task"], int(row["width"]), int(row["seed"]), float(row["init_gain"]))
                cases[case].append(row)
    return dict(cases)


def rank_summary(cases: dict[Case, list[Row]]) -> list[dict]:
    results = []
    for (task, width, seed, gain), rows in sorted(cases.items()):
        _, minimum_baseline, tolerance = QUALITY[task]
        [baseline] = [row for row in rows if row["intervention"] == "baseline"]
        clean = float(baseline["quality"])
        qualified = clean >= minimum_baseline
        for method in METHODS:
            candidates: dict[tuple[str, str, str, int], list[Row]] = defaultdict(list)
            for row in rows:
                if row["method"] == method:
                    key = (row["intervention"], row["cadence"], row["distribution"], int(row["rank"]))
                    candidates[key].append(row)
            for intervention, cadence, distribution in RANK_CONDITIONS:
                result = {
                    "task": task, "width": width, "seed": seed, "init_gain": gain,
                    "clean_quality": clean, "qualified": qualified,
                    "method": method, "intervention": intervention, "cadence": cadence,
                    "distribution": distribution, "minimum_rank": None,
                    "quality_at_minimum_rank": None, "retained_weight_fraction": None,
                    "residual_energy_fraction": None, "state_relative_rmse": None,
                    "activity_rank_95": int(baseline["activity_rank_95"]),
                }
                if qualified:
                    # At full rank the replacement is identical to the dense control.
                    for rank in sorted({key[-1] for key in candidates}):
                        group = candidates.get((intervention, cadence, distribution, rank))
                        if rank == width:
                            group = candidates.get(("delete", "none", "none", rank))
                        if not group:
                            continue
                        quality = mean(float(row["quality"]) for row in group)
                        if quality >= clean - tolerance:
                            residual_gain = float(group[0]["residual_rms_gain"])
                            trained_gain = float(group[0]["trained_rms_gain"])
                            result.update(
                                minimum_rank=rank, quality_at_minimum_rank=quality,
                                retained_weight_fraction=(
                                    1.0 if rank == width else
                                    (2 * rank * width + int(intervention == "replace")) / width**2
                                ),
                                residual_energy_fraction=(
                                    (residual_gain / trained_gain) ** 2 if trained_gain else 0.0
                                ),
                                state_relative_rmse=mean(
                                    float(row["state_relative_rmse"]) for row in group
                                ),
                            )
                            break
                results.append(result)
    return results


def plot_results(cases: dict[Case, list[Row]], summary: list[dict], path: Path) -> None:
    tasks = sorted({case[0] for case in cases}, key=list(QUALITY).index)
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
            for intervention, cadence, marker in (
                ("delete", "none", "o"), ("replace", "sequence", "^"), ("replace", "step", "s")
            ):
                by_width: dict[int, list[int]] = defaultdict(list)
                for row in summary:
                    if (row["task"] == task and row["method"] == method
                            and row["minimum_rank"] is not None
                            and row["intervention"] == intervention and row["cadence"] == cadence
                            and row["distribution"] in ("none", "gaussian")):
                        by_width[row["width"]].append(row["minimum_rank"])
                widths = sorted(by_width)
                rank_ax.plot([width + offset for width in widths],
                             [mean(by_width[width]) for width in widths],
                             color=COLORS[method], marker=marker,
                             linestyle="-" if intervention == "delete" else "none",
                             label=label if intervention == "delete" else None)
        qualified = {
            (item["task"], item["width"], item["seed"], item["init_gain"])
            for item in summary if item["qualified"]
        }
        for cadence, axis in (("sequence", seq_ax), ("step", step_ax)):
            for method in METHODS:
                for distribution, line in (("gaussian", "-"), ("student_t", "--")):
                    by_scale: dict[float, list[float]] = defaultdict(list)
                    for case, rows in task_cases.items():
                        if case not in qualified or case[1] != width_max:
                            continue
                        match = next(item for item in summary if
                            (item["task"], item["width"], item["seed"], item["init_gain"]) == case
                            and item["method"] == method and item["intervention"] == "delete")
                        clean, rank = match["clean_quality"], match["minimum_rank"]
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
    figure.suptitle("Retained rank: circles = delete, triangles = sequence replacement, "
                    "squares = step replacement\nAdditive noise: solid = Gaussian, dashed = Student t")
    figure.tight_layout()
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
    plot_results(cases, results, args.plot)


if __name__ == "__main__":
    main()
