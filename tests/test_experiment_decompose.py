import numpy as np

from src.experiments.decompose import pca_basis, svd_basis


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
