"""Rank-constrained splits of a trained recurrent operator."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]


@dataclass(frozen=True)
class Decomposition:
    left: FloatArray
    right: FloatArray
    structured: FloatArray
    residual: FloatArray
    tail_basis: FloatArray


@dataclass(frozen=True)
class ModeBasis:
    """Output directions ordered from most to least important."""

    recurrent: FloatArray
    directions: FloatArray
    importance: FloatArray

    def split(self, rank: int) -> Decomposition:
        width = self.recurrent.shape[0]
        if not 0 <= rank <= width:
            raise ValueError(f"rank must be between zero and {width}")
        left = self.directions[:, :rank]
        right = left.T @ self.recurrent
        structured = self.recurrent if rank == width else left @ right
        return Decomposition(
            left=left,
            right=right,
            structured=structured,
            residual=self.recurrent - structured,
            tail_basis=self.directions[:, rank:],
        )


def _validate_recurrent(recurrent: FloatArray) -> None:
    if recurrent.ndim != 2 or recurrent.shape[0] != recurrent.shape[1] or not recurrent.size:
        raise ValueError("recurrent weights must be a nonempty square matrix")


def svd_basis(recurrent: FloatArray) -> ModeBasis:
    _validate_recurrent(recurrent)
    directions, singular_values, _ = np.linalg.svd(recurrent)
    return ModeBasis(recurrent, directions, singular_values)


def pca_basis(recurrent: FloatArray, rates: FloatArray) -> ModeBasis:
    """Order directions by the uncentered second moment of recurrent drives.

    Fitting through the origin lets the projected operator preserve the existing
    bias. Rows of rates are neuron activations entering the recurrent matrix.
    """
    _validate_recurrent(recurrent)
    width = recurrent.shape[0]
    if rates.ndim < 2 or rates.shape[-1] != width or not rates.size:
        raise ValueError("rates must contain one or more samples with the recurrent width")
    drives = rates.reshape(-1, width) @ recurrent.T
    covariance = (drives.T @ drives) / drives.shape[0]
    eigenvalues, directions = np.linalg.eigh(covariance)
    return ModeBasis(recurrent, directions[:, ::-1], np.maximum(eigenvalues[::-1], 0))


def sensitivity_basis(
    recurrent: FloatArray,
    score: Callable[[FloatArray], float],
    fractions: Sequence[float] = (0.25, 0.5, 1.0),
) -> ModeBasis:
    """Order SVD modes by mean score drop under progressively larger ablations.

    `score` should be deterministic across calls. Higher scores indicate better
    behavior. The ordering uses one mode at a time to keep calibration cheap.
    """
    _validate_recurrent(recurrent)
    if not fractions or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("provide one or more ablation fractions in (0, 1]")

    directions, singular_values, right_transposed = np.linalg.svd(recurrent)
    baseline = score(recurrent)
    damages = np.empty_like(singular_values)
    ablation_fractions = sorted(fractions)
    for index, singular_value in enumerate(singular_values):
        mode = np.outer(directions[:, index] * singular_value, right_transposed[index])
        ablated_scores = [score(recurrent - fraction * mode) for fraction in ablation_fractions]
        damages[index] = baseline - np.mean(ablated_scores)

    order = np.argsort(-damages, kind="stable")
    return ModeBasis(recurrent, directions[:, order], damages[order])
