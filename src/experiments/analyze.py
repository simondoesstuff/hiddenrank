"""Evaluate trained recurrent connectivity on unseen sequences."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from einx import dot  # pyright: ignore[reportPrivateImportUsage]

from .decompose import Decomposition, pca_basis, sensitivity_basis, svd_basis
from .tasks import Task, sample_batch
from .train import LeakyRNN, load_checkpoint

Cadence = Literal["sequence", "step"]
QUALITY = {
    "flipflop": ("Exact-vector accuracy", 0.95, 0.02),
    "inner_product": ("Inner-product R²", 0.80, 0.05),
}


def shuffled_recurrent(
    trained: np.ndarray,
    splits: list[Decomposition],
    layers: tuple[int, ...],
    permutations: np.ndarray,
) -> np.ndarray:
    """Permute the residual synapses independently within each targeted layer."""
    recurrent = trained.copy()
    for layer in layers:
        split = splits[layer]
        residual = split.residual.ravel()[permutations[layer]].reshape(split.residual.shape)
        recurrent[layer] = split.structured + residual
    return recurrent


@eqx.filter_jit
def stochastic_rollout(
    model: LeakyRNN,
    inputs: jax.Array,
    recurrent: jax.Array,
    tail_projector: jax.Array,
    coefficient_sd: jax.Array,
    key: jax.Array,
    cadence: Cadence,
) -> tuple[jax.Array, jax.Array]:
    """Return final outputs and post-update states for a perturbed rollout."""
    batch, steps, _ = inputs.shape
    width = recurrent.shape[-1]
    depth = model.depth
    initial = model.initial_state(inputs)
    projectors = tail_projector.reshape(depth, width, width)
    scales = coefficient_sd.reshape(depth)

    def layer_keys(key: jax.Array) -> jax.Array:
        return key[None] if depth == 1 else jax.random.split(key, depth)

    def draw_matrices(key: jax.Array) -> jax.Array:
        return jax.vmap(lambda k: jax.random.normal(k, (batch, width, width)))(layer_keys(key))

    if cadence == "sequence":
        sequence_matrices = draw_matrices(jax.random.fold_in(key, 0))

    def advance(
        state: jax.Array, step: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        inputs_t, key_t = step
        if cadence == "sequence":
            coefficients = sequence_matrices
        elif model.substeps > 1:
            # Hold the fresh matrix through the input interval in either integrator.
            coefficients = draw_matrices(key_t)
        else:
            coefficients = None

        def substep(_, current):
            rates = jnp.tanh(current).reshape(batch, depth, width)
            if coefficients is None:
                # A fresh Gaussian matrix applied once to fixed rates has this
                # exact conditional distribution.
                drive = jax.vmap(lambda k: jax.random.normal(k, (batch, width)))(
                    layer_keys(key_t)
                ).swapaxes(0, 1)
                drive *= jnp.linalg.norm(rates, axis=-1, keepdims=True)
            else:
                drive = dot("l b n h, b l h -> b l n", coefficients, rates)
            noise = scales[:, None] * dot("b l h, l n h -> b l n", drive, projectors)
            return model.step(current, inputs_t, recurrent, noise.reshape(current.shape))

        if model.substeps == 1:
            next_state = substep(0, state)
        else:
            next_state = jax.lax.fori_loop(0, model.substeps, substep, state)
        return next_state, next_state

    final, states = jax.lax.scan(
        advance, initial, (inputs.swapaxes(0, 1), jax.random.split(key, steps))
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
    amplitudes: list[float],
) -> None:
    model, _, metadata = load_checkpoint(checkpoint)
    task: Task = metadata["task"]
    depth, width = model.depth, int(metadata["width"])
    matrix_shape = (depth, width, width)
    trained = np.asarray(model.recurrent).reshape(matrix_shape)
    steps, k = int(metadata["steps"]), int(metadata["k"])
    cal_x, _ = sample_batch(jax.random.key(38010), task, samples, steps, k)
    test_x, test_y = sample_batch(jax.random.key(38011), task, samples, steps, k)
    cal_y, cal_states = deterministic_rollout(model, cal_x, model.recurrent)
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
        cadence: str = "none",
        scale: float = 0,
        repeat: int = 0,
    ) -> float:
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
                "cadence": cadence,
                "scale": scale,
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
        return metrics["quality"]

    clean_quality = measure(baseline, "dense", width, "baseline", 0)
    _, minimum_baseline, tolerance = QUALITY[task]

    def layer_bases(layer: int):
        def score(recurrent: np.ndarray) -> float:
            candidate = trained.copy()
            candidate[layer] = recurrent
            outputs, _ = deterministic_rollout(
                model, cal_x, jnp.asarray(candidate.reshape(model.recurrent.shape))
            )
            return -float(jnp.mean(jnp.square(outputs - cal_y)))

        weights = trained[layer]
        return {
            "svd": svd_basis(weights),
            "pca": pca_basis(weights, cal_rates[:, :, layer]),
            "sensitivity": sensitivity_basis(weights, score),
        }

    bases = [layer_bases(layer) for layer in range(depth)]
    ranks = sorted({0, width, *(rank for rank in ranks if rank <= width)})
    shuffle_rng = np.random.default_rng(38013)
    permutations = np.stack([
        np.stack([shuffle_rng.permutation(width**2) for _ in range(depth)])
        for _ in range(repeats)
    ])
    noise_keys = jax.random.split(jax.random.key(38012), repeats)
    for method in bases[0]:
        selected_ranks: dict[str, int] = {}
        for rank in ranks:
            splits = [basis[method].split(rank) for basis in bases]
            for scope, layers in scopes.items():
                structured = trained.copy()
                for layer in layers:
                    structured[layer] = splits[layer].structured
                residual_energy = sum(
                    float(np.sum(splits[layer].residual**2)) for layer in layers
                )
                measure(
                    deterministic_rollout(model, test_x, jnp.asarray(structured.reshape(model.recurrent.shape))),
                    method, rank, "delete", residual_energy, scope,
                )
                if rank == width:
                    continue
                scores = []
                for repeat, permutation in enumerate(permutations):
                    shuffled = shuffled_recurrent(trained, splits, layers, permutation)
                    rollout = deterministic_rollout(
                        model, test_x, jnp.asarray(shuffled.reshape(model.recurrent.shape))
                    )
                    scores.append(measure(
                        rollout, method, rank, "shuffle", residual_energy, scope,
                        "fixed", 1, repeat,
                    ))
                if clean_quality >= minimum_baseline and mean(scores) >= clean_quality - tolerance:
                    selected_ranks.setdefault(scope, rank)

        for scope, rank in selected_ranks.items():
            layers = scopes[scope]
            structured = trained.copy()
            projectors = np.zeros_like(trained)
            residual_norms = np.zeros(depth, dtype=trained.dtype)
            for layer in layers:
                split = bases[layer][method].split(rank)
                structured[layer] = split.structured
                residual_norms[layer] = np.linalg.norm(split.residual)
                projectors[layer] = split.tail_basis @ split.tail_basis.T
            retained = jnp.asarray(structured.reshape(model.recurrent.shape))
            residual_energy = float(np.sum(residual_norms**2))
            projector = jnp.asarray(projectors)
            unit_sd = jnp.asarray(residual_norms / np.sqrt(width * (width - rank)), dtype=trained.dtype)
            for cadence in ("sequence", "step"):
                for repeat, noise_key in enumerate(noise_keys):
                    for amplitude in amplitudes:
                        noisy = stochastic_rollout(
                            model, test_x, model.recurrent, projector, amplitude * unit_sd,
                            noise_key, cadence,
                        )
                        measure(noisy, method, rank, "add", residual_energy, scope, cadence,
                                amplitude, repeat)
                    replacement = stochastic_rollout(
                        model, test_x, retained, projector, unit_sd, noise_key, cadence,
                    )
                    measure(replacement, method, rank, "replace", residual_energy, scope,
                            cadence, 1, repeat)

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
    parser.add_argument("--noise", default="0,0.125,0.25,0.5,1")
    args = parser.parse_args()
    ranks = [int(item) for item in args.ranks.split(",")]
    amplitudes = sorted({float(item) for item in args.noise.split(",")} - {0.0})
    if args.samples < 2 or args.repeats < 1 or min(ranks) < 0:
        parser.error("samples must be >=2, repeats >=1 and ranks nonnegative")
    if any(not np.isfinite(level) or level < 0 for level in amplitudes):
        parser.error("noise amplitudes must be finite and nonnegative")
    jax.config.update("jax_platforms", "cpu")
    analyze(args.checkpoint, args.output, args.samples, args.repeats, ranks, amplitudes)


if __name__ == "__main__":
    main()
