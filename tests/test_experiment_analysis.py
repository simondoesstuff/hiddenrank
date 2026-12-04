from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.experiments.analyze import (
    QUALITY,
    SHUFFLES,
    analyze,
    deterministic_rollout,
    residual_permutations,
    shuffle_residual,
    shuffled_rollout,
)
from src.experiments.summarize import Case, case_rows, rank_summary
from src.experiments.train import LeakyRNN, save_checkpoint


@pytest.mark.parametrize("intervention", SHUFFLES)
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("alpha, substeps", [(1.0, 1), (0.25, 4)])
def test_shuffled_rollout_matches_explicit_updates(intervention, depth, alpha, substeps):
    key = jax.random.key(1)
    width = 4
    model = LeakyRNN(2, width, 1, alpha=alpha, key=key, depth=depth, substeps=substeps)
    inputs = jax.random.normal(key, (3, 5, 2))
    weights = model.recurrent.reshape(depth, width, width)
    residual = weights.at[1:].set(0) * 0.75
    structured = weights - residual
    updates = inputs.shape[1] * substeps if intervention == "shuffle_step" else 1
    permutations = residual_permutations(key, inputs.shape[0], depth, width, updates)
    outputs, states = shuffled_rollout(model, inputs, structured, residual, permutations)

    expected = model.initial_state(inputs)
    for interval in range(inputs.shape[1]):
        for substep in range(substeps):
            index = interval * substeps + substep if intervention == "shuffle_step" else 0
            flat = jnp.broadcast_to(residual.reshape(depth, -1), (inputs.shape[0], depth, width**2))
            shuffled = jax.random.permutation(
                jax.random.fold_in(key, index), flat, axis=-1, independent=True
            ).reshape(inputs.shape[0], depth, width, width)
            expected = jnp.stack([
                model.step(state, pulse, (structured + tail).reshape(model.recurrent.shape))
                for state, pulse, tail in zip(expected, inputs[:, interval], shuffled, strict=True)
            ])
        np.testing.assert_allclose(states[:, interval], expected, atol=1e-6)
    np.testing.assert_allclose(outputs, model.readout_state(expected), atol=1e-6)


def test_shuffle_preserves_each_layer_distribution_independently():
    residual = jnp.arange(16, dtype=float).reshape(1, 4, 4)
    residual = jnp.concatenate([residual, residual, jnp.zeros_like(residual)])
    [permutation] = residual_permutations(jax.random.key(2), 3, 3, 4, 1)
    shuffled = shuffle_residual(residual, permutation).reshape(3, 3, 16)

    np.testing.assert_array_equal(
        np.sort(shuffled, axis=-1), np.broadcast_to(residual.reshape(3, 16), shuffled.shape)
    )
    assert not np.array_equal(shuffled[0, 0], shuffled[1, 0])
    assert not np.array_equal(shuffled[0, 0], shuffled[0, 1])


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
    baseline = {"intervention": "baseline", "method": "dense", "activity_rank_95": "1", "layer": "all"}
    policy = {"method": "svd", "state_relative_rmse": "0.1", "layer_state_relative_rmse": "0.1",
              "residual_energy_fraction": "0.25", "intervention": "shuffle_sequence", "layer": "all"}
    low_rank = {**policy, "rank": "1"}
    deletion = {**low_rank, "intervention": "delete", "quality": "0.99"}
    full_rank = {**deletion, "rank": "8", "residual_energy_fraction": "0"}
    cases = {
        Case("flipflop", 2, 8, 1, 0): [
            {**baseline, "quality": "0.99"}, full_rank, deletion,
            {**low_rank, "quality": "0.96"}, {**low_rank, "quality": "0.99"},
            {**low_rank, "rank": "0", "quality": "0.99"}, {**low_rank, "rank": "0", "quality": "0.91"},
            {**low_rank, "intervention": "shuffle_step", "quality": "0.96"},
            {**low_rank, "intervention": "shuffle_step", "quality": "0.97"},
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
                  and row["intervention"] == "shuffle_sequence")
    assert result["minimum_rank"] == 1
    assert result["retained_weight_fraction"] is None
    assert result["residual_energy_fraction"] == 0.25
    assert all(row["minimum_rank"] is None for row in results if row["k"] == 4)
    step = next(row for row in results if row["depth"] == 1 and row["method"] == "svd"
                and row["k"] == 2 and row["intervention"] == "shuffle_step")
    assert step["minimum_rank"] == 8
    isolated = next(row for row in results if row["layer"] == "2" and row["minimum_rank"] == 1)
    assert isolated["retained_weight_fraction"] == (64 + 16) / 128
    assert isolated["activity_rank_95"] == 3


def test_depth_analysis_sweeps_both_shuffle_regimes(tmp_path: Path, monkeypatch):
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
    analyze(checkpoint, output, samples=8, repeats=2, ranks=[1])
    cases = case_rows([output])
    [case] = cases
    assert case == Case("inner_product", 3, 4, 2, 0)
    assert {row["method"] for row in cases[case]} == {"dense", "pca", "svd"}
    assert {row["intervention"] for row in cases[case]} == {"baseline", "delete", *SHUFFLES}
    rows = [row for row in cases[case] if row["method"] == "pca"]
    assert {row["layer"] for row in rows} == {"1", "2", "all"}
    for intervention in SHUFFLES:
        shuffles = [row for row in rows if row["intervention"] == intervention]
        assert len(shuffles) == 12
        assert {row["rank"] for row in shuffles} == {"0", "1"}
        assert {row["repeat"] for row in shuffles} == {"0", "1"}
        assert {row["layer"] for row in shuffles} == {"1", "2", "all"}
    summary = rank_summary(cases)
    assert {row["method"] for row in summary} == {"pca", "svd"}
    assert len(summary) == 18
    assert all(row["minimum_rank"] == 0 for row in summary)
    assert all(row["retained_weight_fraction"] is None
               for row in summary if row["intervention"] in SHUFFLES)
    assert all(float(row["output_rmse"]) == 0 for row in rows if row["rank"] == "4")
    [first, second] = [
        row for row in rows if row["rank"] == "0" and row["intervention"] == "delete"
        and row["layer"] in ("1", "2")
    ]
    assert first["layer"] == "1" and second["layer"] == "2"
    assert float(first["output_rmse"]) > 0 and float(second["output_rmse"]) > 0
    # Perturbing the top layer leaves lower-layer states unchanged.
    assert 0 < float(second["state_relative_rmse"]) < float(second["layer_state_relative_rmse"])
