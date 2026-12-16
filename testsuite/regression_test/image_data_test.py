"""Regression tests for the regular-batch ImageData container."""

import unittest

import torch as th

from BUCToolkit.BatchStructures import Data
from BUCToolkit.api.DataLoaders import ImageData


def make_image_data(n_images=2, n_atom=3, with_template=False):
    pos = th.arange(
        n_images * n_atom * 3, dtype=th.float32
    ).reshape(n_images, n_atom, 3)
    atomic_numbers = th.ones((n_images, n_atom), dtype=th.long)
    cell = th.eye(3, dtype=th.float32).expand(n_images, 3, 3).clone()
    velocity = th.zeros_like(pos)
    fixed = th.ones_like(pos)
    idx = [f'image{i}' for i in range(n_images)]
    weights = th.full((n_images,), 1.0 / n_images, dtype=th.float64)
    graph = None
    if with_template:
        graph = Data(
            pos=pos.reshape(-1, 3),
            atomic_numbers=atomic_numbers.reshape(-1),
            cell=cell,
            batch=th.repeat_interleave(th.arange(n_images), n_atom),
            ptr=th.arange(0, n_images * n_atom + 1, n_atom),
            pbc=th.ones((n_images, 3), dtype=th.bool),
        )
    return ImageData(
        pos=pos,
        atomic_numbers=atomic_numbers,
        cell=cell,
        velocity=velocity,
        fixed=fixed,
        idx=idx,
        integral_weights=weights,
        graph=graph,
    )


class ImageDataTest(unittest.TestCase):
    def test_shapes_and_metadata(self):
        """ImageData keeps the regular image batch layout and metadata."""
        data = make_image_data(n_images=2, n_atom=3)
        self.assertEqual(data.n_images, 2)
        self.assertEqual(data.n_atom, 3)
        self.assertEqual(data.num_nodes, 6)
        self.assertEqual(tuple(data.pos.shape), (2, 3, 3))
        self.assertEqual(tuple(data.atomic_numbers.shape), (2, 3))
        self.assertEqual(tuple(data.integral_weights.shape), (2,))
        self.assertEqual(data.idx, ['image0', 'image1'])

    def test_flat_graph_matches_regular_layout(self):
        """flat_graph concatenates images and builds batch/ptr assignments."""
        data = make_image_data(n_images=2, n_atom=3)
        graph = data.flat_graph()
        self.assertEqual(tuple(graph.pos.shape), (6, 3))
        self.assertEqual(tuple(graph.atomic_numbers.shape), (6,))
        self.assertEqual(graph.batch.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(graph.ptr.tolist(), [0, 3, 6])

    def test_template_graph_is_preserved(self):
        """A supplied model graph is returned unchanged."""
        data = make_image_data(with_template=True)
        self.assertIs(data.flat_graph(), data.graph)
        self.assertTrue(hasattr(data.flat_graph(), 'pbc'))

    def test_to_returns_self_and_keeps_metadata(self):
        """to() returns the same object on CPU and leaves non-tensors intact."""
        data = make_image_data()
        returned = data.to('cpu')
        self.assertIs(returned, data)
        self.assertEqual(data.idx, ['image0', 'image1'])

    def test_atomic_numbers_broadcast(self):
        """A single atomic-number row broadcasts over the image dimension."""
        pos = th.zeros((2, 3, 3))
        cell = th.eye(3).expand(2, 3, 3)
        data = ImageData(
            pos=pos,
            atomic_numbers=th.ones((1, 3), dtype=th.long),
            cell=cell,
        )
        self.assertEqual(tuple(data.atomic_numbers.shape), (2, 3))

    def test_clone_is_independent(self):
        """clone() copies tensors, weights, names, and the template graph."""
        data = make_image_data(with_template=True)
        cloned = data.clone()
        self.assertIsNot(cloned, data)
        self.assertIsNot(cloned.graph, data.graph)
        cloned.pos[0, 0, 0] = 99.0
        cloned.integral_weights[0] = 0.0
        cloned.idx[0] = 'changed'
        self.assertNotEqual(float(data.pos[0, 0, 0]), 99.0)
        self.assertNotEqual(float(data.integral_weights[0]), 0.0)
        self.assertNotEqual(data.idx[0], 'changed')

    def test_invalid_inputs_raise(self):
        """Invalid ranks, shapes, and weight counts are rejected."""
        pos = th.zeros((2, 3, 3))
        atomic_numbers = th.ones((2, 3), dtype=th.long)
        cell = th.eye(3).expand(2, 3, 3)
        with self.assertRaises(ValueError):
            ImageData(pos=pos[0], atomic_numbers=atomic_numbers, cell=cell)
        with self.assertRaises(ValueError):
            ImageData(
                pos=pos,
                atomic_numbers=atomic_numbers[:, :2],
                cell=cell,
            )
        with self.assertRaises(ValueError):
            ImageData(
                pos=pos,
                atomic_numbers=atomic_numbers,
                cell=cell,
                integral_weights=th.ones(3),
            )
        with self.assertRaises(ValueError):
            ImageData(
                pos=pos,
                atomic_numbers=atomic_numbers,
                cell=cell,
                idx=['only-one'],
            )
        with self.assertRaises(ValueError):
            ImageData(
                pos=pos,
                atomic_numbers=atomic_numbers,
                cell=cell,
                velocity=th.zeros((2, 2, 3)),
            )


if __name__ == '__main__':
    unittest.main()
