"""Regression tests for coordinate interpolation and quadrature nodes."""

import unittest

import numpy as np
import torch as th

from BUCToolkit.BatchGenerate.coords_interp import (
    coords_interpolation_tens,
    gaussian_legendre_points,
    gauss_hermite_points,
    gauss_laguerre_points,
    interpolation_points,
    linear_interpolation_tens,
    lobatto_points,
)


class CoordsInterpTest(unittest.TestCase):
    def test_linear_points_include_endpoints(self):
        """Linear points are uniform and include both path endpoints."""
        points, weights = interpolation_points(5, 'linear')
        self.assertTrue(np.allclose(points, np.linspace(0., 1., 5)))
        self.assertIsNone(weights)

    def test_gaussian_legendre_roots_and_weights(self):
        """Gauss-Legendre points are the roots of P_n and weights sum to one."""
        n_points = 6
        points, weights = gaussian_legendre_points(n_points)
        coefs = np.zeros(n_points + 1)
        coefs[-1] = 1.0
        self.assertTrue(np.allclose(
            np.polynomial.legendre.legval(2.0 * points - 1.0, coefs),
            0.,
            atol=1e-12,
        ))
        self.assertAlmostEqual(float(np.sum(weights)), 1., places=12)

    def test_lobatto_includes_endpoints_and_sums_to_one(self):
        """Gauss-Lobatto-Legendre nodes include both endpoints."""
        points, weights = lobatto_points(5)
        self.assertAlmostEqual(float(points[0]), 0., places=12)
        self.assertAlmostEqual(float(points[-1]), 1., places=12)
        self.assertAlmostEqual(float(np.sum(weights)), 1., places=12)
        self.assertTrue(np.allclose(points, 1.0 - points[::-1], atol=1e-12))

    def test_hermite_and_laguerre_nodes_are_mapped_inside_unit_interval(self):
        """Gauss-Hermite and Gauss-Laguerre node ranges map to [0, 1]."""
        for points, weights in (
                gauss_hermite_points(5),
                gauss_laguerre_points(5),
        ):
            self.assertEqual(points.shape, (5,))
            self.assertEqual(weights.shape, (5,))
            self.assertTrue(np.all(points >= 0.))
            self.assertTrue(np.all(points <= 1.))
            self.assertTrue(np.all(weights > 0.))
            self.assertTrue(np.all(np.diff(points) > 0.))

    def test_chebyshev_nodes_are_interior(self):
        """Gauss-Chebyshev nodes exclude both endpoints."""
        points, weights = interpolation_points(5, 'chebyshev')
        self.assertIsNone(weights)
        self.assertTrue(np.all(points > 0.))
        self.assertTrue(np.all(points < 1.))
        self.assertTrue(np.all(np.diff(points) > 0.))

    def test_tensor_interpolation_shape_and_mask(self):
        """Generic tensor interpolation returns (n_points, n_atom, n_dim)."""
        coords1 = th.tensor([[0., 0., 0.], [1., 0., 0.]])
        coords2 = th.tensor([[2., 0., 0.], [3., 0., 0.]])
        mask = th.tensor([[1., 1., 1.], [0., 0., 0.]])
        points = th.linspace(0., 1., 3)
        generic = coords_interpolation_tens(coords1, coords2, points, mask)
        linear = linear_interpolation_tens(coords1, coords2, 3, mask)
        self.assertEqual(tuple(generic.shape), (3, 2, 3))
        self.assertTrue(th.allclose(generic, linear))
        self.assertTrue(th.allclose(generic[:, 1], coords1[1]))

    def test_invalid_methods_and_counts_raise(self):
        """Unsupported methods and invalid point counts are rejected."""
        with self.assertRaises(ValueError):
            interpolation_points(5, 'not-a-method')
        with self.assertRaises(ValueError):
            interpolation_points(1, 'lobatto')
        with self.assertRaises(ValueError):
            gaussian_legendre_points(0)


if __name__ == '__main__':
    unittest.main()
