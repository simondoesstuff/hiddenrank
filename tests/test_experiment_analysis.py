import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.analyze import deterministic_rollout, stochastic_rollout
from experiments.summarize import rank_summary
from experiments.train import LeakyRNN


@pytest.mark.parametrize("cadence", ["sequence", "step"])
def test_zero_noise_matches_deterministic_rollout(cadence):
    key = jax.random.key(1)
    model = LeakyRNN(2, 4, 1, alpha=0.5, key=key)
    inputs = jax.random.normal(key, (3, 5, 2))
    expected = deterministic_rollout(model, inputs, model.recurrent)
    actual = stochastic_rollout(
        model, inputs, model.recurrent, jnp.zeros((4, 4)), jnp.asarray(1.0),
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
        ("flipflop", 8, 0, 0.8): [
            {**baseline, "quality": "0.99"}, full_rank,
            {**low_rank, "quality": "0.96"}, {**low_rank, "quality": "0.99"},
        ],
        ("flipflop", 8, 1, 0.8): [{**baseline, "quality": "0.94"}],
    }
    results = rank_summary(cases)
    result = next(row for row in results if
                  row["seed"] == 0 and row["method"] == "svd"
                  and row["cadence"] == "step" and row["distribution"] == "gaussian")
    assert result["minimum_rank"] == 1
    assert result["retained_weight_fraction"] == 17 / 64
    assert result["residual_energy_fraction"] == 0.25
    assert all(row["minimum_rank"] is None for row in results if row["seed"] == 1)
