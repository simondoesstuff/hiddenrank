from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.experiments.analyze import analyze, deterministic_rollout, stochastic_rollout
from src.experiments.summarize import case_rows, rank_summary
from src.experiments.train import LeakyRNN, save_checkpoint


@pytest.mark.parametrize("cadence", ["sequence", "step"])
@pytest.mark.parametrize("depth", [1, 3])
def test_zero_noise_matches_deterministic_rollout(cadence, depth):
    key = jax.random.key(1)
    model = LeakyRNN(2, 4, 1, alpha=0.5, key=key, depth=depth)
    inputs = jax.random.normal(key, (3, 5, 2))
    expected = deterministic_rollout(model, inputs, model.recurrent)
    actual = stochastic_rollout(
        model, inputs, model.recurrent, jnp.zeros_like(model.recurrent), jnp.ones(depth),
        key, cadence, "gaussian",
    )
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(observed, reference, atol=1e-6)


@pytest.mark.parametrize("distribution", ["gaussian", "student_t"])
def test_noise_resampling_cadence(distribution):
    key = jax.random.key(2)
    model = LeakyRNN(1, 1, 1, alpha=0.5, key=key)
    inputs = jnp.ones((3, 6, 1))
    weights = jnp.zeros_like(model.recurrent)
    for cadence in ("sequence", "step"):
        _, trajectory = stochastic_rollout(
            model, inputs, weights, jnp.ones((1, 1)), jnp.asarray(0.1),
            key, cadence, distribution,
        )
        before = trajectory[:, :-1]
        expected = model.step(before, inputs[:, 1:], weights)
        recovered = (trajectory[:, 1:] - expected) / (model.alpha * jnp.tanh(before))
        if cadence == "sequence":
            repeated = np.broadcast_to(recovered[:, :1], recovered.shape)
            np.testing.assert_allclose(recovered, repeated, atol=1e-5)
        else:
            assert np.all(np.std(recovered, axis=1) > 1e-3)


def test_euler_refinement_preserves_elapsed_time_and_input():
    key = jax.random.key(3)
    model = LeakyRNN(1, 1, 1, alpha=0.5, key=key)
    inputs = jnp.ones((1, 3, 1))
    weights = jnp.zeros_like(model.recurrent)
    _, refined = deterministic_rollout(model, inputs, weights, substeps=4)
    drive = model.input_weights[0, 0] + model.bias[0]
    expected = drive * (1 - (1 - model.alpha / 4) ** (4 * np.arange(1, 4)))
    np.testing.assert_allclose(refined[0, :, 0], expected, rtol=1e-6)


def test_rank_summary_gates_underfit_and_uses_mean_of_repeats():
    baseline = {"intervention": "baseline", "method": "dense", "activity_rank_95": "1"}
    policy = {"method": "svd", "distribution": "gaussian", "cadence": "step",
              "state_relative_rmse": "0.1", "trained_rms_gain": "2",
              "residual_rms_gain": "1", "intervention": "replace"}
    low_rank = {**policy, "rank": "1"}
    full_rank = {**policy, "rank": "8", "intervention": "delete", "cadence": "none",
                 "distribution": "none", "residual_rms_gain": "0", "quality": "0.99"}
    cases = {
        ("flipflop", 8, 0, 0.8, 1): [
            {**baseline, "quality": "0.99"}, full_rank,
            {**low_rank, "quality": "0.96"}, {**low_rank, "quality": "0.99"},
        ],
        ("flipflop", 8, 1, 0.8, 1): [{**baseline, "quality": "0.94"}],
        ("flipflop", 8, 0, 0.8, 2): [
            {**baseline, "quality": "0.99"},
            {**low_rank, "layer": "2", "activity_rank_95": "3", "quality": "0.99"},
        ],
    }
    results = rank_summary(cases)
    result = next(row for row in results if
                  row["seed"] == 0 and row["method"] == "svd"
                  and row["cadence"] == "step" and row["distribution"] == "gaussian")
    assert result["minimum_rank"] == 1
    assert result["retained_weight_fraction"] == 17 / 64
    assert result["residual_energy_fraction"] == 0.25
    assert all(row["minimum_rank"] is None for row in results if row["seed"] == 1)
    isolated = next(row for row in results if row["layer"] == "2" and row["minimum_rank"] == 1)
    assert isolated["retained_weight_fraction"] == (64 + 17) / 128
    assert isolated["activity_rank_95"] == 3


def test_depth_analysis_emits_isolated_and_joint_interventions(tmp_path: Path):
    key = jax.random.key(4)
    model = LeakyRNN(2, 4, 1, alpha=0.5, key=key, depth=2)
    checkpoint, output = tmp_path / "model.npz", tmp_path / "perturbations.csv"
    save_checkpoint(
        checkpoint, model, model,
        {"task": "inner_product", "width": 4, "k": 2, "steps": 4, "depth": 2,
         "alpha": 0.5, "seed": 0, "init_gain": 0.8},
    )
    analyze(checkpoint, output, samples=8, repeats=1, ranks=[1], amplitudes=[])
    cases = case_rows([output])
    [case] = cases
    assert case == ("inner_product", 4, 0, 0.8, 2)
    rows = [row for row in cases[case] if row["method"] == "pca"]
    assert {row["layer"] for row in rows} == {"1", "2", "all"}
    assert sum(row["intervention"] == "replace" and row["rank"] == "1" for row in rows) == 12
    assert all(float(row["output_rmse"]) == 0 for row in rows if row["rank"] == "4")
    [first, second] = [
        row for row in rows if row["rank"] == "0" and row["intervention"] == "delete"
        and row["layer"] in ("1", "2")
    ]
    assert first["layer"] == "1" and second["layer"] == "2"
    assert float(first["output_rmse"]) > 0 and float(second["output_rmse"]) > 0
    # Perturbing the top layer leaves lower-layer states unchanged.
    assert 0 < float(second["state_relative_rmse"]) < float(second["layer_state_relative_rmse"])
