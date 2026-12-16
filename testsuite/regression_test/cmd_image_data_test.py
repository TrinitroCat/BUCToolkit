"""Regression tests for the API-side ImageData unpacking."""

import types
import unittest

import numpy as np
import torch as th

from BUCToolkit.BatchStructures import Data
from BUCToolkit.api.ConstrainedMolecularDynamics import ConstrainedMolecularDynamics
from BUCToolkit.api.DataLoaders import (
    make_blue_moon_points,
    make_slow_growth_images,
)


def make_structure(x0, n_atom=2):
    pos = th.zeros((n_atom, 3), dtype=th.float32)
    pos[:, 0] = x0
    return Data(
        pos=pos,
        atomic_numbers=th.ones(n_atom, dtype=th.long),
        cell=th.eye(3, dtype=th.float32).view(1, 3, 3),
        velocity=th.zeros_like(pos),
        fixed=th.zeros(n_atom, dtype=th.float32),
        idx=f's{x0}',
    )


class CMDImageDataTest(unittest.TestCase):
    def test_unpack_slow_growth_sample(self):
        """Slow-growth copies unpack to one regular batch with no weights."""
        image = make_slow_growth_images([make_structure(0.0)], 3)['data'][0]
        X, elements, cell, velocity, fixed, idx, graph, weights = (
            ConstrainedMolecularDynamics._unpack_image_data(image, 'cpu')
        )
        self.assertEqual(tuple(X.shape), (3, 2, 3))
        self.assertEqual(len(elements), 3)
        self.assertEqual(tuple(cell.shape), (3, 3, 3))
        self.assertEqual(tuple(velocity.shape), (3, 2, 3))
        self.assertEqual(tuple(fixed.shape), (3, 2, 3))
        self.assertEqual(len(idx), 3)
        self.assertEqual(tuple(graph.pos.shape), (6, 3))
        self.assertIsNone(weights)

    def test_unpack_blue_moon_weights(self):
        """Blue-Moon samples expose their final integration weights."""
        image = make_blue_moon_points(
            [make_structure(0.0)],
            [make_structure(2.0)],
            lambda X: X[:, 0].mean(),
            3,
            method='linear',
        )['data'][0]
        X, elements, cell, velocity, fixed, idx, graph, weights = (
            ConstrainedMolecularDynamics._unpack_image_data(image, 'cpu')
        )
        self.assertEqual(tuple(X.shape), (3, 2, 3))
        self.assertTrue(np.allclose(weights.numpy(), [0.5, 1.0, 0.5]))

    def test_invalid_sample_raises(self):
        """A non-ImageData sample with a bad coordinate rank is rejected."""
        sample = types.SimpleNamespace(
            pos=th.zeros((2, 3)),
            atomic_numbers=th.ones((1, 2), dtype=th.long),
            cell=th.eye(3).view(1, 3, 3),
            velocity=None,
            fixed=None,
            idx=['x'],
            integral_weights=None,
            flat_graph=lambda: None,
        )
        with self.assertRaises(ValueError):
            ConstrainedMolecularDynamics._unpack_image_data(sample, 'cpu')


if __name__ == '__main__':
    unittest.main()
