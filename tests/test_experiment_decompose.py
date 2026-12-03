import numpy as np
import pytest

from src.experiments.decompose import pca_basis, sensitivity_basis, svd_basis


def test_svd_splits_into_retained_and_tail_modes():
    recurrent = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0]])
    basis = svd_basis(recurrent)
    split = basis.split(1)

    np.testing.assert_allclose(split.structured, [[0.0, 3.0, 0.0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(split.left @ split.right, split.structured)
    np.testing.assert_allclose(split.structured + split.residual, recurrent)
    np.testing.assert_allclose(split.tail_basis @ split.tail_basis.T @ split.residual, split.residual)
    np.testing.assert_array_equal(basis.split(0).structured, np.zeros_like(recurrent))
    np.testing.assert_array_equal(basis.split(3).residual, np.zeros_like(recurrent))


def test_drive_pca_prioritizes_recurrence_loaded_by_task_trajectories():
    recurrent = np.diag([4.0, 2.0, 1.0])
    rates = np.array([[[0.0, 0.2, 0.0], [0.0, 0.0, 0.8]]])
    split = pca_basis(recurrent, rates).split(1)

    np.testing.assert_allclose(split.structured, np.diag([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(split.left.T @ split.residual, 0.0)


def test_sensitivity_tests_growing_mode_ablations_and_reorders_by_damage():
    recurrent = np.diag([4.0, 2.0, 1.0])
    strongest_mode_weights = []

    def score(candidate: np.ndarray) -> float:
        strongest_mode_weights.append(float(candidate[0, 0]))
        return float(-0.25 * (4 - candidate[0, 0]) ** 2 - 9 * (1 - candidate[2, 2]) ** 2)

    basis = sensitivity_basis(recurrent, score, fractions=(1.0, 0.5))

    assert strongest_mode_weights == [4.0, 2.0, 0.0, 4.0, 4.0, 4.0, 4.0]
    np.testing.assert_allclose(basis.importance, [5.625, 2.5, 0.0])
    np.testing.assert_allclose(basis.split(1).structured, np.diag([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(basis.split(2).structured, np.diag([4.0, 0.0, 1.0]))


@pytest.mark.parametrize("fractions", [(), (0.0,), (-0.25,), (1.01,)])
def test_sensitivity_rejects_invalid_ablation_fractions(fractions: tuple[float, ...]):
    with pytest.raises(ValueError, match="ablation fractions"):
        sensitivity_basis(np.eye(2), lambda _: 0.0, fractions=fractions)
