from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.experiments.analyze import (
    QUALITY,
    analyze,
    deterministic_rollout,
    shuffled_recurrent,
    stochastic_rollout,
)
from src.experiments.decompose import svd_basis
from src.experiments.summarize import Case, case_rows, rank_summary
from src.experiments.train import LeakyRNN, save_checkpoint


@pytest.mark.parametrize("cadence", ["sequence", "step"])
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("alpha, substeps", [(1.0, 1), (0.25, 4)])
def test_zero_noise_matches_deterministic_rollout(cadence, depth, alpha, substeps):
    key = jax.random.key(1)
    model = LeakyRNN(2, 4, 1, alpha=alpha, key=key, depth=depth, substeps=substeps)
    inputs = jax.random.normal(key, (3, 5, 2))
    expected = deterministic_rollout(model, inputs, model.recurrent)
    actual = stochastic_rollout(
        model, inputs, model.recurrent, jnp.zeros_like(model.recurrent), jnp.ones(depth),
        key, cadence,
    )
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(observed, reference, atol=1e-6)


def test_noise_resampling_cadence():
    key = jax.random.key(2)
    model = LeakyRNN(1, 1, 1, alpha=0.5, key=key)
    inputs = jnp.ones((3, 6, 1))
    weights = jnp.zeros_like(model.recurrent)
    for cadence in ("sequence", "step"):
        _, trajectory = stochastic_rollout(
            model, inputs, weights, jnp.ones((1, 1)), jnp.asarray(0.1),
            key, cadence,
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


def test_euler_noise_draws_are_held_for_the_input_interval():
    key = jax.random.key(4)
    model = LeakyRNN(1, 1, 1, alpha=0.25, key=key, substeps=4)
    inputs = jnp.ones((2, 3, 1))
    weights = jnp.zeros_like(model.recurrent)
    scale = jnp.asarray(0.1)
    projector = jnp.ones_like(weights)
    _, states = stochastic_rollout(model, inputs, weights, projector, scale, key, "step")

    expected = model.initial_state(inputs)
    for index, interval_key in enumerate(jax.random.split(key, inputs.shape[1])):
        coefficient = jax.random.normal(interval_key, (inputs.shape[0], 1, 1))[:, 0]
        for _ in range(model.substeps):
            noise = scale * coefficient * jnp.tanh(expected)
            expected = model.step(expected, inputs[:, index], weights, noise)
        np.testing.assert_allclose(states[:, index], expected, atol=1e-6)


def test_rank_summary_gates_underfit_and_uses_mean_of_repeats():
    baseline = {"intervention": "baseline", "method": "dense", "activity_rank_95": "1", "layer": "all"}
    policy = {"method": "svd", "state_relative_rmse": "0.1", "layer_state_relative_rmse": "0.1",
              "residual_energy_fraction": "0.25", "intervention": "shuffle", "layer": "all"}
    low_rank = {**policy, "rank": "1"}
    deletion = {**low_rank, "intervention": "delete", "quality": "0.99"}
    full_rank = {**deletion, "rank": "8", "residual_energy_fraction": "0"}
    cases = {
        Case("flipflop", 2, 8, 1, 0): [
            {**baseline, "quality": "0.99"}, full_rank, deletion,
            {**low_rank, "quality": "0.96"}, {**low_rank, "quality": "0.99"},
            {**low_rank, "rank": "0", "quality": "0.99"}, {**low_rank, "rank": "0", "quality": "0.91"},
        ],
        Case("flipflop", 4, 8, 1, 0): [{**baseline, "quality": "0.94"}],
        Case("flipflop", 2, 8, 2, 0): [
            {**baseline, "quality": "0.99"},
            {**deletion, "layer": "2", "activity_rank_95": "3"},
        ],
    }
    results = rank_summary(cases)
    result = next(row for row in results if
                  row["k"] == 2 and row["depth"] == 1 and row["method"] == "svd"
                  and row["intervention"] == "shuffle")
    assert result["minimum_rank"] == 1
    assert result["retained_weight_fraction"] is None
    assert result["residual_energy_fraction"] == 0.25
    assert all(row["minimum_rank"] is None for row in results if row["k"] == 4)
    isolated = next(row for row in results if row["layer"] == "2" and row["minimum_rank"] == 1)
    assert isolated["retained_weight_fraction"] == (64 + 16) / 128
    assert isolated["activity_rank_95"] == 3


def test_shuffle_preserves_residual_entries_in_targeted_layers():
    trained = np.arange(1, 28, dtype=float).reshape(3, 3, 3)
    splits = [svd_basis(matrix).split(1) for matrix in trained]
    permutations = np.array([np.roll(np.arange(9), layer + 1) for layer in range(3)])
    shuffled = shuffled_recurrent(trained, splits, (0, 2), permutations)
    np.testing.assert_array_equal(shuffled[1], trained[1])
    for layer in (0, 2):
        residual = (shuffled[layer] - splits[layer].structured).ravel()
        assert not np.allclose(residual, splits[layer].residual.ravel())
        np.testing.assert_allclose(np.sort(residual), np.sort(splits[layer].residual.ravel()))
        np.testing.assert_allclose(residual, splits[layer].residual.ravel()[permutations[layer]])


def test_depth_analysis_perturbs_the_shuffle_selected_rank(tmp_path: Path, monkeypatch):
    # This untrained fixture is only used to exercise the intervention plumbing.
    monkeypatch.setitem(QUALITY, "inner_product", ("Inner-product R²", -np.inf, np.inf))
    key = jax.random.key(4)
    model = LeakyRNN(3, 4, 1, alpha=0.5, key=key, depth=2)
    checkpoint, output = tmp_path / "model.npz", tmp_path / "perturbations.csv"
    save_checkpoint(
        checkpoint, model, model,
        {"task": "inner_product", "width": 4, "k": 3, "steps": 4, "depth": 2,
         "alpha": 0.5, "seed": 0},
    )
    analyze(checkpoint, output, samples=8, repeats=2, ranks=[1], amplitudes=[0.5])
    cases = case_rows([output])
    [case] = cases
    assert case == Case("inner_product", 3, 4, 2, 0)
    assert {row["method"] for row in cases[case]} == {"dense", "pca", "svd"}
    assert {row["intervention"] for row in cases[case]} == {"baseline", "delete", "shuffle", "add", "replace"}
    rows = [row for row in cases[case] if row["method"] == "pca"]
    assert {row["layer"] for row in rows} == {"1", "2", "all"}
    assert sum(row["intervention"] == "shuffle" for row in rows) == 12
    for intervention in ("add", "replace"):
        followups = [row for row in rows if row["intervention"] == intervention]
        assert len(followups) == 12
        assert {row["cadence"] for row in followups} == {"sequence", "step"}
        assert {row["rank"] for row in followups} == {"0"}
        assert {row["layer"] for row in followups} == {"1", "2", "all"}
    summary = rank_summary(cases)
    shuffle_ranks = [row for row in summary if row["intervention"] == "shuffle"]
    assert {row["method"] for row in summary} == {"pca", "svd"}
    assert len(shuffle_ranks) == 6
    assert all(row["minimum_rank"] == 0 and row["retained_weight_fraction"] is None
               for row in shuffle_ranks)
    assert all(float(row["output_rmse"]) == 0 for row in rows if row["rank"] == "4")
    [first, second] = [
        row for row in rows if row["rank"] == "0" and row["intervention"] == "delete"
        and row["layer"] in ("1", "2")
    ]
    assert first["layer"] == "1" and second["layer"] == "2"
    assert float(first["output_rmse"]) > 0 and float(second["output_rmse"]) > 0
    # Perturbing the top layer leaves lower-layer states unchanged.
    assert 0 < float(second["state_relative_rmse"]) < float(second["layer_state_relative_rmse"])
