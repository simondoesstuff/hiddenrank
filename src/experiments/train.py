"""Train a dense leaky RNN on CPU and save a reproducible checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from einx import dot  # pyright: ignore[reportPrivateImportUsage]

from .tasks import TASKS, Task, output_size, sample_batch


class LeakyRNN(eqx.Module):
    recurrent: jax.Array
    input_weights: jax.Array
    interlayer: jax.Array
    bias: jax.Array
    readout: jax.Array
    readout_bias: jax.Array
    alpha: float = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    substeps: int = eqx.field(static=True)

    def __init__(
        self,
        k: int,
        width: int,
        output_size: int,
        *,
        alpha: float,
        key: jax.Array,
        depth: int = 1,
        substeps: int = 1,
    ):
        if depth < 1:
            raise ValueError("Depth must be positive.")
        recurrent_key, input_key, bias_key, readout_key = jax.random.split(key, 4)
        hidden_shape = (width,) if depth == 1 else (depth, width)
        self.recurrent = jax.random.normal(recurrent_key, (*hidden_shape, width)) * (
            0.8 / width**0.5
        )
        self.input_weights = jax.random.normal(input_key, (width, k)) / k**0.5
        self.interlayer = jax.random.normal(
            jax.random.fold_in(key, 4), (depth - 1, width, width)
        ) / width**0.5
        self.bias = jax.random.normal(bias_key, hidden_shape) * 0.1
        self.readout = jax.random.normal(readout_key, (output_size, width)) / width**0.5
        self.readout_bias = jnp.zeros(output_size, dtype=self.recurrent.dtype)
        self.alpha = alpha
        self.depth = depth
        self.substeps = substeps

    def step(
        self,
        state: jax.Array,
        inputs: jax.Array,
        recurrent: jax.Array | None = None,
        recurrent_noise: jax.Array | None = None,
        *,
        alpha: float | None = None,
    ) -> jax.Array:
        alpha = self.alpha if alpha is None else alpha
        weights = self.recurrent if recurrent is None else recurrent
        if self.depth == 1:
            drive = dot("... h, n h -> ... n", jnp.tanh(state), weights)
        else:
            drive = dot("... l h, l n h -> ... l n", jnp.tanh(state), weights)
        incoming = dot("... k, n k -> ... n", inputs, self.input_weights)
        if self.depth == 1:
            drive += incoming
        if recurrent_noise is not None:
            drive += recurrent_noise
        if self.depth == 1:
            return state + alpha * (drive + self.bias - state)

        drive += self.bias
        layers = []
        for layer in range(self.depth):
            previous = state[..., layer, :]
            current = previous + alpha * (drive[..., layer, :] + incoming - previous)
            layers.append(current)
            if layer < self.depth - 1:
                incoming = dot("... h, n h -> ... n", jnp.tanh(current), self.interlayer[layer])
        return jnp.stack(layers, axis=-2)

    def advance(
        self,
        state: jax.Array,
        inputs: jax.Array,
        recurrent: jax.Array | None = None,
        *,
        refinement: int = 1,
    ) -> jax.Array:
        """Integrate over one input interval with the input held fixed."""
        substeps = self.substeps * refinement
        if substeps == 1:
            return self.step(state, inputs, recurrent)
        return jax.lax.fori_loop(
            0, substeps,
            lambda _, current: self.step(current, inputs, recurrent, alpha=self.alpha / refinement),
            state,
        )

    def initial_state(self, inputs: jax.Array) -> jax.Array:
        return jnp.zeros((inputs.shape[0], *self.bias.shape), dtype=inputs.dtype)

    def readout_state(self, state: jax.Array) -> jax.Array:
        if self.depth > 1:
            state = state[..., -1, :]
        return dot("... h, o h -> ... o", jnp.tanh(state), self.readout) + self.readout_bias

    def __call__(self, inputs: jax.Array) -> jax.Array:
        def advance(state, pulse):
            return self.advance(state, pulse), None

        initial_state = self.initial_state(inputs)
        final_state, _ = jax.lax.scan(advance, initial_state, jnp.swapaxes(inputs, 0, 1))
        return self.readout_state(final_state)

    def trajectory(
        self,
        inputs: jax.Array,
        recurrent: jax.Array | None = None,
        *,
        refinement: int = 1,
    ) -> jax.Array:
        """Return membrane states at the input boundaries, including the initial zero state."""
        def advance(state, pulse):
            next_state = self.advance(state, pulse, recurrent, refinement=refinement)
            return next_state, next_state

        initial_state = self.initial_state(inputs)
        _, states = jax.lax.scan(advance, initial_state, jnp.swapaxes(inputs, 0, 1))
        states = jnp.swapaxes(states, 0, 1)
        return jnp.concatenate((initial_state[:, None], states), axis=1)


def task_loss(task: Task, predictions: jax.Array, targets: jax.Array) -> jax.Array:
    if task == "flipflop":
        return jnp.mean(optax.sigmoid_binary_cross_entropy(predictions, targets))
    return jnp.mean(jnp.square(predictions - targets))


def task_metrics(
    task: Task, predictions: jax.Array, targets: jax.Array
) -> dict[str, jax.Array]:
    loss = task_loss(task, predictions, targets)
    if task == "flipflop":
        correct = (predictions >= 0) == (targets > 0)
        return {
            "loss": loss,
            "vector_accuracy": jnp.mean(jnp.all(correct, axis=-1)),
            "bit_accuracy": jnp.mean(correct),
        }
    return {
        "loss": loss,
        "rmse": jnp.sqrt(loss),
        "r2": 1.0 - loss / jnp.var(targets),
    }


@dataclass(frozen=True)
class TrainConfig:
    task: Task
    width: int
    k: int = 2
    steps: int = 12
    alpha: float = 1.0
    seed: int = 0
    updates: int = 1500
    batch_size: int = 64
    learning_rate: float = 0.004
    validation_size: int = 1024
    validation_seed: int = 31415
    flip_curriculum: bool = True
    depth: int = 1
    substeps: int = 1

    def __post_init__(self):
        if self.depth < 1:
            raise ValueError("Depth must be positive.")
        if min(self.width, self.k, self.steps, self.batch_size, self.substeps) < 1:
            raise ValueError("Width, input size, sequence length, batch size and substeps must be positive.")
        if self.updates < 1 or self.validation_size < 2:
            raise ValueError("Use at least one training update and two validation examples.")
        if not 0 < self.alpha <= 1 or self.learning_rate <= 0:
            raise ValueError("Require alpha in (0, 1] and a positive learning rate.")
        if self.task == "inner_product" and self.steps < 4:
            raise ValueError("The inner product task needs at least four time steps.")


def train(config: TrainConfig) -> tuple[LeakyRNN, LeakyRNN, dict[str, Any]]:
    model_key, data_key = jax.random.split(jax.random.key(config.seed))
    initial_model = LeakyRNN(
        config.k,
        config.width,
        output_size(config.task, config.k),
        alpha=config.alpha,
        key=model_key,
        depth=config.depth,
        substeps=config.substeps,
    )
    model = initial_model
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(config.learning_rate))
    optimizer_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_value_and_grad
    def loss(current_model, inputs, targets):
        return task_loss(config.task, current_model(inputs), targets)

    @eqx.filter_jit
    def update(current_model, state, step):
        active_flip_steps = None
        if config.task == "flipflop" and config.flip_curriculum:
            start = min(3, config.steps)
            ramp_updates = max(1, int(0.6 * config.updates))
            active_flip_steps = start + (config.steps - start) * jnp.minimum(
                step, ramp_updates
            ) // ramp_updates
        inputs, targets = sample_batch(
            jax.random.fold_in(data_key, step),
            config.task,
            config.batch_size,
            config.steps,
            config.k,
            active_flip_steps=active_flip_steps,
        )
        _, gradients = loss(current_model, inputs, targets)
        changes, state = optimizer.update(
            gradients, state, eqx.filter(current_model, eqx.is_inexact_array)
        )
        return eqx.apply_updates(current_model, changes), state

    for step in range(config.updates):
        model, optimizer_state = update(model, optimizer_state, jnp.asarray(step))

    validation_inputs, validation_targets = sample_batch(
        jax.random.key(config.validation_seed),
        config.task,
        config.validation_size,
        config.steps,
        config.k,
    )
    metrics = task_metrics(config.task, model(validation_inputs), validation_targets)
    metadata = asdict(config)
    metadata["metrics"] = {name: float(value) for name, value in metrics.items()}
    return model, initial_model, metadata


WEIGHT_FIELDS = ("recurrent", "input_weights", "bias", "readout", "readout_bias", "interlayer")


def save_checkpoint(
    path: Path, model: LeakyRNN, initial_model: LeakyRNN, metadata: dict[str, Any]
) -> None:
    arrays = {
        f"{prefix}{field}": np.asarray(getattr(network, field))
        for prefix, network in (("", model), ("initial_", initial_model))
        for field in WEIGHT_FIELDS
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        np.savez_compressed(output, allow_pickle=False, metadata=json.dumps(metadata), **arrays)


def load_checkpoint(path: str | Path) -> tuple[LeakyRNN, LeakyRNN, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as checkpoint:
        metadata = json.loads(checkpoint["metadata"].item())
        k, width = metadata["k"], metadata["width"]
        depth = metadata.get("depth", 1)
        template = LeakyRNN(
            k,
            width,
            output_size(metadata["task"], k),
            alpha=metadata["alpha"],
            key=jax.random.key(0),
            depth=depth,
            substeps=metadata.get("substeps", 1),
        )
        models = [
            eqx.tree_at(
                lambda model: tuple(getattr(model, field) for field in WEIGHT_FIELDS),
                template,
                tuple(
                    template.interlayer
                    if field == "interlayer" and depth == 1 and f"{prefix}{field}" not in checkpoint
                    else jnp.asarray(checkpoint[f"{prefix}{field}"])
                    for field in WEIGHT_FIELDS
                ),
            )
            for prefix in ("", "initial_")
        ]
    return models[0], models[1], metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    defaults = TrainConfig("flipflop", 32)
    parser.add_argument("--k", type=int, default=defaults.k)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--substeps", type=int, default=defaults.substeps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--updates", type=int, default=defaults.updates)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--validation-size", type=int, default=defaults.validation_size)
    parser.add_argument("--validation-seed", type=int, default=defaults.validation_seed)
    parser.add_argument("--flip-curriculum", action=argparse.BooleanOptionalAction, default=True)
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")

    jax.config.update("jax_platforms", "cpu")
    model, initial_model, metadata = train(TrainConfig(**arguments))
    save_checkpoint(output, model, initial_model, metadata)
    print(json.dumps(metadata["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
