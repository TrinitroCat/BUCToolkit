"""Regression tests for the image-set generation helpers."""

import unittest

import numpy as np
import torch as th

from BUCToolkit.BatchStructures import Data
from BUCToolkit.api.DataLoaders import ImageDataLoader
from BUCToolkit.api.DataLoaders.make_images import (
    make_blue_moon_points,
    make_neb_points,
    make_slow_growth_images,
)


def make_structure(x0, n_atom=2):
    pos = th.zeros((n_atom, 3), dtype=th.float32)
    pos[:, 0] = x0
    pos[:, 1] = th.arange(n_atom, dtype=th.float32)
    return Data(
        pos=pos,
        atomic_numbers=th.ones(n_atom, dtype=th.long),
        cell=th.eye(3, dtype=th.float32).view(1, 3, 3),
        velocity=th.zeros_like(pos),
        fixed=th.zeros(n_atom, dtype=th.float32),
        idx=f's{x0}',
    )


class MakeImagesTest(unittest.TestCase):
    def setUp(self):
        self.is_data = make_structure(0.0)
        self.fs_data = make_structure(2.0)
        self.cv = lambda X: X[:, 0].mean()

    def test_blue_moon_linear_weights(self):
        """Linear placement yields trapezoid weights scaled by the CV interval."""
        result = make_blue_moon_points(
            [self.is_data], [self.fs_data], self.cv, 3, method='linear'
        )
        image = result['data'][0]
        self.assertEqual(image.n_images, 3)
        self.assertEqual(image.n_atom, 2)
        self.assertTrue(np.allclose(
            image.integral_weights.numpy(), [0.5, 1.0, 0.5]
        ))
        self.assertTrue(np.allclose(
            image.pos[:, 0, 0].numpy(), [0.0, 1.0, 2.0]
        ))
        self.assertEqual(tuple(image.atomic_numbers.shape), (3, 2))
        self.assertEqual(tuple(image.cell.shape), (3, 3, 3))
        self.assertEqual(tuple(image.velocity.shape), (3, 2, 3))
        self.assertEqual(tuple(image.fixed.shape), (3, 2, 3))
        self.assertEqual(len(image.idx), 3)
        self.assertEqual(tuple(image.flat_graph().pos.shape), (6, 3))

    def test_blue_moon_gauss_legendre_weights(self):
        """Gauss-Legendre placement keeps the rule weights scaled by the interval."""
        result = make_blue_moon_points(
            [self.is_data], [self.fs_data], self.cv, 4,
            method='gaussian_legendre',
        )
        image = result['data'][0]
        self.assertEqual(image.n_images, 4)
        self.assertAlmostEqual(float(image.integral_weights.sum()), 2.0, places=12)
        self.assertTrue(np.all(image.pos[:, 0, 0].numpy() > 0.0))
        self.assertTrue(np.all(image.pos[:, 0, 0].numpy() < 2.0))

    def test_multiple_pairs(self):
        """One ImageData is produced for every IS/FS pair."""
        result = make_blue_moon_points(
            [self.is_data, make_structure(1.0)],
            [self.fs_data, make_structure(3.0)],
            self.cv,
            3,
            method='linear',
        )
        self.assertEqual(len(result['data']), 2)
        self.assertEqual(result['data'][0].n_images, 3)

    def test_slow_growth_copies(self):
        """Slow-growth copies share coordinates and carry no weights."""
        result = make_slow_growth_images([self.is_data], 4)
        image = result['data'][0]
        self.assertEqual(image.n_images, 4)
        self.assertIsNone(image.integral_weights)
        self.assertTrue(th.allclose(image.pos, image.pos[0].expand(4, -1, -1)))
        self.assertEqual(len(list(ImageDataLoader(result))), 1)

    def test_neb_includes_endpoints(self):
        """NEB image sets contain n_intermediate + 2 structures."""
        result = make_neb_points([self.is_data], [self.fs_data], 3)
        image = result['data'][0]
        self.assertEqual(image.n_images, 5)
        self.assertIsNone(image.integral_weights)
        self.assertTrue(th.allclose(image.pos[0], self.is_data.pos))
        self.assertTrue(th.allclose(image.pos[-1], self.fs_data.pos))

    def test_invalid_inputs_raise(self):
        """Wrong pair counts, zero intervals, and unsupported rules are rejected."""
        with self.assertRaises(ValueError):
            make_blue_moon_points(
                [self.is_data], [self.fs_data, self.fs_data], self.cv, 3
            )
        with self.assertRaises(ValueError):
            make_blue_moon_points([self.is_data], [self.fs_data], self.cv, 1)
        with self.assertRaises(ValueError):
            make_blue_moon_points(
                [self.is_data], [self.is_data], self.cv, 3, method='linear'
            )
        with self.assertRaises(NotImplementedError):
            make_blue_moon_points(
                [self.is_data],
                [self.fs_data],
                lambda X: th.stack([X[:, 0].mean(), X[:, 1].mean()]),
                3,
            )
        with self.assertRaises(ValueError):
            make_blue_moon_points(
                [self.is_data], [self.fs_data], self.cv, 3, method='chebyshev'
            )
        with self.assertRaises(ValueError):
            make_slow_growth_images([self.is_data], 0)
        with self.assertRaises(ValueError):
            make_neb_points([self.is_data], [self.fs_data], -1)


if __name__ == '__main__':
    unittest.main()
