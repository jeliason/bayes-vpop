import numpy as np
import unittest

from bayes_vpop.reconstruction import complement, conditional_omitted, reconstruct_draw


def test_scalar_conditional_matches_conjugate_solution():
    mean, cov, root = conditional_omitted([3.], [[4.]], [[2.]])
    np.testing.assert_allclose(mean, [.75])
    np.testing.assert_allclose(cov, [[.5]])
    np.testing.assert_allclose(root @ root.T, cov)


def test_uninformed_directions_keep_prior_variance():
    mean, cov, _ = conditional_omitted([2.], [[1.]], [[0., 0.]])
    np.testing.assert_equal(mean, [0., 0.])
    np.testing.assert_equal(cov, np.eye(2))


def test_reconstruction_preserves_retained_coordinates():
    b = np.eye(2)[:, :1]
    basis = complement(b, b)
    q = np.array([1., 0., 2., 0.])
    result = reconstruct_draw(q, [1.], [0.], [[1.]],
                              np.ones((1, 4)), basis, [.3, -.4])
    np.testing.assert_equal(result[[0, 2]], q[[0, 2]])
    assert np.linalg.norm(result - q) > 0


def test_full_rank_basis_needs_no_reconstruction():
    basis = complement(np.eye(2), np.eye(2))
    q = np.arange(4.)
    np.testing.assert_equal(reconstruct_draw(
        q, [1.], [0.], [[1.]], np.ones((1, 4)), basis, np.empty(0)), q)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value)
                              for name, value in globals().items()
                              if name.startswith("test_"))
