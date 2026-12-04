from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.experiments.tasks import sample_batch
from src.experiments.train import LeakyRNN, TrainConfig, load_checkpoint, save_checkpoint, train


def test_flipflop_targets_are_parity_from_zero():
    inputs, targets = sample_batch(jax.random.key(0), "flipflop", 32, 12, 3)

    assert inputs.shape == (32, 12, 3)
    assert targets.shape == (32, 3)
    assert np.all(np.sum(inputs, axis=-1) <= 1)
    assert np.any(np.sum(inputs, axis=1) >= 2)
    np.testing.assert_array_equal(targets, np.sum(inputs, axis=1) % 2)


def test_flip_curriculum_keeps_final_shape_and_targets():
    key = jax.random.key(0)
    full, _ = sample_batch(key, "flipflop", 32, 12, 3)
    inputs, targets = sample_batch(
        key, "flipflop", 32, 12, 3, active_flip_steps=jnp.asarray(3)
    )

    np.testing.assert_array_equal(inputs[:, :-3], 0.0)
    np.testing.assert_array_equal(inputs[:, -3:], full[:, -3:])
    np.testing.assert_array_equal(targets, np.sum(inputs, axis=1) % 2)


def test_inner_product_targets_use_separated_pulses():
    inputs, targets = sample_batch(jax.random.key(0), "inner_product", 32, 12, 3)

    assert inputs.shape == (32, 12, 3)
    assert targets.shape == (32, 1)
    for sequence, target in zip(np.asarray(inputs), np.asarray(targets), strict=True):
        first, second = np.flatnonzero(np.any(sequence, axis=-1))
        assert second - first > 1
        assert second < len(sequence) - 1
        np.testing.assert_allclose(target[0], sequence[first] @ sequence[second], atol=1e-7)


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_leaky_rnn_uses_euler_drift_and_terminal_readout(alpha):
    model = LeakyRNN(2, 4, 1, alpha=alpha, key=jax.random.key(0))
    inputs = jnp.ones((3, 2, 2))
    states = model.trajectory(inputs)
    assert states.shape == (3, 3, 4)
    np.testing.assert_array_equal(states[:, 0], 0.0)

    first = model.alpha * (inputs[:, 0] @ model.input_weights.T + model.bias)
    second = first + model.alpha * (
        jnp.tanh(first) @ model.recurrent.T + inputs[:, 1] @ model.input_weights.T
        + model.bias - first
    )
    np.testing.assert_allclose(states[:, 1], first, atol=1e-7)
    np.testing.assert_allclose(states[:, 2], second, atol=1e-7)
    np.testing.assert_allclose(
        model(inputs), jnp.tanh(second) @ model.readout.T + model.readout_bias, atol=1e-7
    )


def test_stacked_rnn_passes_updated_rates_upward_at_each_step():
    model = LeakyRNN(2, 4, 1, alpha=0.5, key=jax.random.key(0), depth=3)
    inputs = jnp.ones((3, 2, 2))
    states = model.trajectory(inputs)
    assert states.shape == (3, 3, 3, 4)

    drive = inputs[:, 1] @ model.input_weights.T
    for layer in range(model.depth):
        prior = states[:, 1, layer]
        expected = prior + model.alpha * (
            jnp.tanh(prior) @ model.recurrent[layer].T + drive + model.bias[layer] - prior
        )
        np.testing.assert_allclose(states[:, 2, layer], expected, atol=1e-7)
        if layer < model.depth - 1:
            drive = jnp.tanh(expected) @ model.interlayer[layer].T
    np.testing.assert_allclose(
        model(inputs), jnp.tanh(states[:, -1, -1]) @ model.readout.T + model.readout_bias,
        atol=1e-7,
    )


@pytest.mark.parametrize("depth", [1, 3])
def test_checkpoint_round_trips_trained_and_initial_weights(tmp_path: Path, depth: int):
    config = TrainConfig(
        "inner_product", 4, steps=4, updates=1, batch_size=8, validation_size=16,
        depth=depth, alpha=0.25, substeps=4,
    )
    model, initial, metadata = train(config)
    checkpoint = tmp_path / "model.npz"
    save_checkpoint(checkpoint, model, initial, metadata)
    loaded_model, loaded_initial, loaded_metadata = load_checkpoint(checkpoint)

    assert loaded_metadata == metadata
    assert (loaded_model.alpha, loaded_model.substeps) == (0.25, 4)
    assert np.isfinite(metadata["metrics"]["r2"])
    assert not np.array_equal(loaded_model.recurrent, loaded_initial.recurrent)
    inputs, _ = sample_batch(jax.random.key(0), "inner_product", 8, 4, 2)
    np.testing.assert_array_equal(loaded_model(inputs), model(inputs))
    np.testing.assert_array_equal(loaded_initial(inputs), initial(inputs))
    if depth > 1:
        assert not np.array_equal(loaded_model.interlayer, loaded_initial.interlayer)


def test_small_euler_step_repeats_inputs_during_training_and_rollout():
    key = jax.random.key(0)
    model = LeakyRNN(2, 4, 1, alpha=0.25, key=key, depth=3, substeps=4)
    single_step = LeakyRNN(2, 4, 1, alpha=0.25, key=key, depth=3)
    inputs = jax.random.normal(key, (3, 4, 2))
    repeated = jnp.repeat(inputs, model.substeps, axis=1)

    np.testing.assert_allclose(model(inputs), single_step(repeated), atol=1e-6)
    np.testing.assert_allclose(
        model.trajectory(inputs), single_step.trajectory(repeated)[:, ::4], atol=1e-6,
    )
