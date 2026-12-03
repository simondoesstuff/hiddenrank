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

from experiments.decompose import pca_basis, sensitivity_basis, svd_basis
from experiments.tasks import Task, sample_batch
from experiments.train import LeakyRNN, load_checkpoint

Cadence = Literal["sequence", "step"]
Distribution = Literal["gaussian", "student_t"]


def draw_scale(key: jax.Array, samples: int, distribution: Distribution) -> jax.Array:
    if distribution == "gaussian":
        return jnp.ones((samples,))
    # A shared scale per matrix gives a Student t draw with df=5 and unit variance.
    return jnp.sqrt(3 / jax.random.chisquare(key, 5, shape=(samples,)))


@eqx.filter_jit
def stochastic_rollout(
    model: LeakyRNN,
    inputs: jax.Array,
    recurrent: jax.Array,
    tail_projector: jax.Array,
    coefficient_sd: jax.Array,
    key: jax.Array,
    cadence: Cadence,
    distribution: Distribution,
) -> tuple[jax.Array, jax.Array]:
    """Return final outputs and post-update states for a perturbed rollout."""
    batch, steps, _ = inputs.shape
    width = recurrent.shape[0]
    initial = jnp.zeros((batch, width), dtype=inputs.dtype)
    if cadence == "sequence":
        matrix_key, scale_key = jax.random.split(key)
        coefficients = jax.random.normal(matrix_key, (batch, width, width))
        coefficients *= draw_scale(scale_key, batch, distribution)[:, None, None]

    def advance(
        state: jax.Array, step: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        inputs_t, key_t = step
        rates = jnp.tanh(state)
        if cadence == "sequence":
            drive = (coefficients @ rates[..., None])[..., 0]
        else:
            vector_key, scale_key = jax.random.split(key_t)
            # An independent standard Gaussian matrix acting on a fixed
            # rate vector has this exact conditional distribution.
            drive = jax.random.normal(vector_key, (batch, width))
            drive *= jnp.linalg.norm(rates, axis=-1, keepdims=True)
            drive *= draw_scale(scale_key, batch, distribution)[:, None]
        noise = coefficient_sd * (drive @ tail_projector.T)
        next_state = model.step(state, inputs_t, recurrent, noise)
        return next_state, next_state

    final, states = jax.lax.scan(
        advance, initial, (inputs.swapaxes(0, 1), jax.random.split(key, steps))
    )
    return model.readout_state(final), states.swapaxes(0, 1)


@eqx.filter_jit
def deterministic_rollout(
    model: LeakyRNN, inputs: jax.Array, recurrent: jax.Array, substeps: int = 1
) -> tuple[jax.Array, jax.Array]:
    initial = jnp.zeros((inputs.shape[0], recurrent.shape[0]), dtype=inputs.dtype)

    def advance(state: jax.Array, inputs_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        def substep(_, current):
            updated = model.step(current, inputs_t, recurrent)
            return current + (updated - current) / substeps

        if substeps == 1:
            next_state = model.step(state, inputs_t, recurrent)
        else:
            next_state = jax.lax.fori_loop(0, substeps, substep, state)
        return next_state, next_state

    final, states = jax.lax.scan(advance, initial, inputs.swapaxes(0, 1))
    return model.readout_state(final), states.swapaxes(0, 1)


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
    model, initial, metadata = load_checkpoint(checkpoint)
    task: Task = metadata["task"]
    width = int(metadata["width"])
    trained = np.asarray(model.recurrent)
    key_calibration = jax.random.key(38010)
    key_test = jax.random.key(38011)
    key_noise = jax.random.key(38012)
    steps = int(metadata["steps"])
    k = int(metadata["k"])
    cal_x, _ = sample_batch(key_calibration, task, samples, steps, k)
    test_x, test_y = sample_batch(key_test, task, samples, steps, k)
    cal_y, cal_states = deterministic_rollout(model, cal_x, model.recurrent)
    test_baseline_y, test_baseline_states = deterministic_rollout(
        model, test_x, model.recurrent
    )
    targets = np.asarray(test_y)
    reference_states = np.asarray(test_baseline_states)
    reference_outputs = np.asarray(test_baseline_y)

    def score(recurrent: np.ndarray) -> float:
        outputs, _ = deterministic_rollout(model, cal_x, jnp.asarray(recurrent))
        return -float(jnp.mean(jnp.square(outputs - cal_y)))

    state_samples = np.asarray(cal_states).reshape(-1, width)
    state_samples = state_samples - state_samples.mean(axis=0)
    energy = np.linalg.svd(state_samples, compute_uv=False) ** 2
    rank_95 = int(np.searchsorted(np.cumsum(energy), 0.95 * energy.sum()) + 1)
    rank_95 = rank_95 if energy.sum() else 0
    pre_step_states = jnp.concatenate(
        (jnp.zeros_like(cal_states[:, :1]), cal_states[:, :-1]), axis=1
    )
    cal_rates = np.asarray(jnp.tanh(pre_step_states)).reshape(-1, width)
    rows: list[dict[str, str | int | float]] = []
    common = {
        "task": task,
        "width": width,
        "seed": int(metadata["seed"]),
        "init_gain": float(metadata["init_gain"]),
        "activity_rank_95": rank_95,
        "training_change_rms_gain": float(
            np.linalg.norm(trained - np.asarray(initial.recurrent)) / np.sqrt(width)
        ),
        "samples": samples,
        "trained_rms_gain": float(np.linalg.norm(trained) / np.sqrt(width)),
    }

    def measure(
        rollout: tuple[jax.Array, jax.Array],
        method: str,
        rank: int,
        intervention: str,
        residual_gain: float,
        cadence: str = "none",
        distribution: str = "none",
        scale: float = 0,
        repeat: int = 0,
        substeps: int = 1,
    ) -> None:
        outputs, states = (np.asarray(array) for array in rollout)
        rows.append(
            {
                **common,
                "method": method,
                "rank": rank,
                "intervention": intervention,
                "cadence": cadence,
                "distribution": distribution,
                "scale": scale,
                "repeat": repeat,
                "euler_substeps": substeps,
                "residual_rms_gain": residual_gain,
                "noise_rms_gain": residual_gain * scale,
                **evaluate(task, outputs, targets, states, reference_states, reference_outputs),
            }
        )

    measure((test_baseline_y, test_baseline_states), "dense", width, "baseline", 0)
    for substeps in (2, 4, 8):
        refined = deterministic_rollout(model, test_x, model.recurrent, substeps)
        measure(refined, "dense", width, "refine", 0, substeps=substeps)

    bases = {
        "svd": svd_basis(trained),
        "pca": pca_basis(trained, cal_rates),
        "sensitivity": sensitivity_basis(trained, score),
    }
    ranks = sorted({0, width, *(rank for rank in ranks if rank <= width)})
    noise_keys = jax.random.split(key_noise, repeats)
    for method, basis in bases.items():
        for rank in ranks:
            split = basis.split(rank)
            structured = jnp.asarray(split.structured)
            residual_norm = float(np.linalg.norm(split.residual))
            residual_gain = residual_norm / np.sqrt(width)
            measure(
                deterministic_rollout(model, test_x, structured),
                method, rank, "delete", residual_gain,
            )
            tail = split.tail_basis
            if tail.shape[1] == 0:
                continue
            projector = jnp.asarray(tail @ tail.T)
            unit_sd = residual_norm / np.sqrt(width * tail.shape[1])
            for cadence in ("sequence", "step"):
                for distribution in ("gaussian", "student_t"):
                    for repeat, noise_key in enumerate(noise_keys):
                        for amplitude in amplitudes:
                            noisy = stochastic_rollout(
                                model, test_x, model.recurrent, projector,
                                jnp.asarray(amplitude * unit_sd, dtype=trained.dtype),
                                noise_key, cadence, distribution,
                            )
                            measure(noisy, method, rank, "add", residual_gain, cadence,
                                    distribution, amplitude, repeat)
                        replacement = stochastic_rollout(
                            model, test_x, structured, projector,
                            jnp.asarray(unit_sd, dtype=trained.dtype),
                            noise_key, cadence, distribution,
                        )
                        measure(replacement, method, rank, "replace", residual_gain,
                                cadence, distribution, 1, repeat)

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
