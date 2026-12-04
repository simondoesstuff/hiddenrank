"""Evaluate trained recurrent connectivity on unseen sequences."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .decompose import pca_basis, svd_basis
from .tasks import Task, sample_batch
from .train import LeakyRNN, load_checkpoint

Shuffle = Literal["shuffle_sequence", "shuffle_step"]
SHUFFLES: tuple[Shuffle, ...] = ("shuffle_sequence", "shuffle_step")
QUALITY = {
    "flipflop": ("Exact-vector accuracy", 0.95, 0.02),
    "inner_product": ("Inner-product R²", 0.80, 0.05),
}


@eqx.filter_jit
def residual_permutations(
    key: jax.Array, batch: int, depth: int, width: int, updates: int
) -> jax.Array:
    """Draw one permutation per update, sequence, and layer."""
    entries = jnp.arange(width**2, dtype=np.min_scalar_type(width**2 - 1))
    entries = jnp.broadcast_to(entries, (batch, depth, width**2))

    def permute(index):
        return jax.random.permutation(
            jax.random.fold_in(key, index), entries, axis=-1, independent=True
        )

    return jax.lax.map(permute, jnp.arange(updates))


def shuffle_residual(residual: jax.Array, permutation: jax.Array) -> jax.Array:
    flat = residual.reshape(1, residual.shape[0], -1)
    return jnp.take_along_axis(flat, permutation, axis=-1, mode="clip").reshape(
        permutation.shape[0], *residual.shape
    )


@eqx.filter_jit
def shuffled_rollout(
    model: LeakyRNN,
    inputs: jax.Array,
    structured: jax.Array,
    residual: jax.Array,
    permutations: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Hold one permutation for the sequence, or apply one at every update."""
    batch, steps, _ = inputs.shape

    def weights_at(index: jax.Array | int) -> jax.Array:
        shuffled = shuffle_residual(residual, permutations[index])
        return (structured + shuffled).reshape(batch, *model.recurrent.shape)

    sequence_weights = weights_at(0) if permutations.shape[0] == 1 else None
    advance = jax.vmap(model.advance)
    step = jax.vmap(model.step)

    def record(state, interval):
        inputs_t, index = interval
        if sequence_weights is not None:
            next_state = advance(state, inputs_t, sequence_weights)
        else:
            def substep(offset, current):
                weights = weights_at(index * model.substeps + offset)
                return step(current, inputs_t, weights)

            if model.substeps == 1:
                next_state = substep(0, state)
            else:
                next_state = jax.lax.fori_loop(0, model.substeps, substep, state)
        return next_state, next_state

    final, states = jax.lax.scan(
        record, model.initial_state(inputs), (inputs.swapaxes(0, 1), jnp.arange(steps))
    )
    return model.readout_state(final), states.swapaxes(0, 1)


@eqx.filter_jit
def deterministic_rollout(
    model: LeakyRNN, inputs: jax.Array, recurrent: jax.Array, substeps: int = 1
) -> tuple[jax.Array, jax.Array]:
    states = model.trajectory(inputs, recurrent, refinement=substeps)
    return model.readout_state(states[:, -1]), states[:, 1:]


def evaluate(
    task: Task,
    outputs: np.ndarray,
    targets: np.ndarray,
    states: np.ndarray,
    reference: np.ndarray,
    baseline_outputs: np.ndarray,
) -> dict[str, float]:
    if task == "flipflop":
        correct = (outputs >= 0) == (targets > 0)
        quality = np.mean(np.all(correct, axis=-1))
        secondary = np.mean(correct)
    else:
        squared_error = np.mean(np.square(outputs - targets))
        quality = 1 - squared_error / np.var(targets)
        secondary = np.sqrt(squared_error)
    return {
        "quality": float(quality),
        "bit_accuracy" if task == "flipflop" else "rmse": float(secondary),
        "output_rmse": float(np.sqrt(np.mean(np.square(outputs - baseline_outputs)))),
        "state_relative_rmse": float(
            np.linalg.norm(states - reference) / max(np.linalg.norm(reference), 1e-12)
        ),
    }


def analyze(
    checkpoint: Path,
    output: Path,
    samples: int,
    repeats: int,
    ranks: list[int],
) -> None:
    model, _, metadata = load_checkpoint(checkpoint)
    task: Task = metadata["task"]
    depth, width = model.depth, int(metadata["width"])
    matrix_shape = (depth, width, width)
    trained = np.asarray(model.recurrent).reshape(matrix_shape)
    steps, k = int(metadata["steps"]), int(metadata["k"])
    cal_x, _ = sample_batch(jax.random.key(38010), task, samples, steps, k)
    test_x, test_y = sample_batch(jax.random.key(38011), task, samples, steps, k)
    _, cal_states = deterministic_rollout(model, cal_x, model.recurrent)
    baseline = deterministic_rollout(model, test_x, model.recurrent)
    reference_outputs, reference_states = (np.asarray(array) for array in baseline)
    targets = np.asarray(test_y)

    def activity_rank(states: np.ndarray) -> int:
        centered = states - states.mean(axis=0)
        energy = np.linalg.svd(centered, compute_uv=False) ** 2
        total = energy.sum()
        return int(np.searchsorted(np.cumsum(energy), 0.95 * total) + 1) if total else 0

    state_samples = np.asarray(cal_states).reshape(-1, depth, width)
    cal_states = cal_states.reshape(samples, steps, depth, width)
    pre_step_states = jnp.concatenate(
        (jnp.zeros_like(cal_states[:, :1]), cal_states[:, :-1]), axis=1
    )
    cal_rates = np.asarray(jnp.tanh(pre_step_states))
    rows: list[dict[str, str | int | float]] = []
    common = {
        "task": task,
        "depth": depth,
        "width": width,
        "seed": int(metadata["seed"]),
        "k": k,
        "samples": samples,
        "alpha": model.alpha,
        "substeps": model.substeps,
    }
    scopes = {"all": tuple(range(depth))}
    if depth > 1:
        scopes.update({str(layer + 1): (layer,) for layer in range(depth)})
    activity_ranks = {
        scope: activity_rank(state_samples[:, layers].reshape(len(state_samples), -1))
        for scope, layers in scopes.items()
    }
    trained_energy = {scope: float(np.sum(trained[list(layers)]**2)) for scope, layers in scopes.items()}

    def measure(
        rollout: tuple[jax.Array, jax.Array],
        method: str,
        rank: int,
        intervention: str,
        residual_energy: float,
        scope: str = "all",
        repeat: int = 0,
    ) -> None:
        outputs, states = (np.asarray(array) for array in rollout)
        layers = scopes[scope]
        observed = states.reshape(samples, steps, depth, width)[:, :, layers]
        reference = reference_states.reshape(samples, steps, depth, width)[:, :, layers]
        metrics = evaluate(task, outputs, targets, states, reference_states, reference_outputs)
        rows.append(
            {
                **common,
                "activity_rank_95": activity_ranks[scope],
                "layer": scope,
                "method": method,
                "rank": rank,
                "intervention": intervention,
                "repeat": repeat,
                "residual_energy_fraction": (
                    residual_energy / trained_energy[scope] if trained_energy[scope] else 0.0
                ),
                "layer_state_relative_rmse": float(
                    np.linalg.norm(observed - reference) / max(np.linalg.norm(reference), 1e-12)
                ),
                **metrics,
            }
        )

    measure(baseline, "dense", width, "baseline", 0)

    def layer_bases(layer: int):
        weights = trained[layer]
        return {
            "svd": svd_basis(weights),
            "pca": pca_basis(weights, cal_rates[:, :, layer]),
        }

    bases = [layer_bases(layer) for layer in range(depth)]
    ranks = sorted({0, width, *(rank for rank in ranks if rank <= width)})
    # Reuse the seeded permutations across methods, ranks, and layer scopes.
    shuffle_cases: list[tuple[str, int, str, float, jax.Array, jax.Array]] = []
    for method in bases[0]:
        for rank in ranks:
            splits = [basis[method].split(rank) for basis in bases]
            for scope, layers in scopes.items():
                structured = trained.copy()
                residual = np.zeros_like(trained)
                for layer in layers:
                    structured[layer] = splits[layer].structured
                    residual[layer] = splits[layer].residual
                residual_energy = float(np.sum(residual**2))
                retained = jnp.asarray(structured)
                measure(
                    deterministic_rollout(model, test_x, retained.reshape(model.recurrent.shape)),
                    method, rank, "delete", residual_energy, scope,
                )
                if rank < width:
                    shuffle_cases.append(
                        (method, rank, scope, residual_energy, retained, jnp.asarray(residual))
                    )

    shuffle_keys = jax.random.split(jax.random.key(38013), repeats)
    for repeat, key in enumerate(shuffle_keys):
        permutations = residual_permutations(key, samples, depth, width, steps * model.substeps)
        for intervention, draws in zip(SHUFFLES, (permutations[:1], permutations), strict=True):
            for method, rank, scope, residual_energy, retained, discarded in shuffle_cases:
                rollout = shuffled_rollout(model, test_x, retained, discarded, draws)
                measure(rollout, method, rank, intervention, residual_energy, scope, repeat)
        del draws, permutations

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ranks", default="1,2,4,8,16,32,64")
    args = parser.parse_args()
    ranks = [int(item) for item in args.ranks.split(",")]
    if args.samples < 2 or args.repeats < 1 or min(ranks) < 0:
        parser.error("samples must be >=2, repeats >=1 and ranks nonnegative")
    jax.config.update("jax_platforms", "cpu")
    analyze(args.checkpoint, args.output, args.samples, args.repeats, ranks)


if __name__ == "__main__":
    main()
