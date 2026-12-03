"""On-the-fly training and evaluation sequences."""

from typing import Literal

import jax
import jax.numpy as jnp

Task = Literal["flipflop", "inner_product"]
TASKS: tuple[Task, ...] = ("flipflop", "inner_product")


def output_size(task: Task, k: int) -> int:
    return k if task == "flipflop" else 1


def sample_batch(
    key: jax.Array,
    task: Task,
    batch_size: int,
    steps: int,
    k: int,
    *,
    active_flip_steps: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return a batch of [sequence, time, input] and final [sequence, output] targets."""
    if min(batch_size, steps, k) < 1:
        raise ValueError("Batch size, sequence length and input size must be positive.")

    if task == "flipflop":
        bit_key, event_key = jax.random.split(key)
        bits = jax.random.randint(bit_key, (batch_size, steps), 0, k)
        flips = jax.random.bernoulli(event_key, 0.5, (batch_size, steps))
        if active_flip_steps is not None:
            flips &= jnp.arange(steps) >= steps - active_flip_steps
        inputs = jax.nn.one_hot(bits, k) * flips[..., None]
        targets = jnp.sum(inputs, axis=1) % 2
        return inputs, targets

    if task != "inner_product":
        raise ValueError(f"Unknown task {task!r}")
    if steps < 4:
        raise ValueError("The inner product task needs at least four time steps.")

    position_key, vector_key = jax.random.split(key)
    first_key, second_key = jax.random.split(position_key)
    first_window = max(1, steps // 3)
    first = jax.random.randint(first_key, (batch_size,), 0, first_window)
    second = jax.random.randint(
        second_key, (batch_size,), max(first_window + 1, steps // 2), steps - 1
    )
    vectors = jax.random.normal(vector_key, (batch_size, 2, k)) * k**-0.25
    indices = jnp.arange(batch_size)
    inputs = jnp.zeros((batch_size, steps, k), dtype=vectors.dtype)
    inputs = inputs.at[indices, first].set(vectors[:, 0])
    inputs = inputs.at[indices, second].set(vectors[:, 1])
    targets = jnp.sum(vectors[:, 0] * vectors[:, 1], axis=-1, keepdims=True)
    return inputs, targets
