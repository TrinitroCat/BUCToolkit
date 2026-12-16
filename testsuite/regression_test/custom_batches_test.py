"""Regression tests for CLI explicit-image batch assembly."""

import unittest

import numpy as np
import torch as th

from BUCToolkit.BatchStructures import Data
from BUCToolkit.cli._custom_images import assemble_custom_batches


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


class CustomBatchesTest(unittest.TestCase):
    def setUp(self):
        self.batches = {
            'a': [make_structure(0.0), make_structure(0.5)],
            'b': [make_structure(0.0), make_structure(0.5), make_structure(1.0)],
            'c': [make_structure(0.0), make_structure(1.0)],
        }

    def _read(self, path):
        return self.batches[path]

    def test_flat_weights_apply_to_equal_batches(self):
        """A flat weight list is reused for every equally sized batch."""
        result = assemble_custom_batches(
            ['a', 'c'], self._read, [0.5, 0.5]
        )
        self.assertEqual(len(result['data']), 2)
        for image in result['data']:
            self.assertTrue(np.allclose(
                image.integral_weights.numpy(), [0.5, 0.5]
            ))

    def test_flat_weights_skip_mismatched_batch(self):
        """A batch whose structure count differs is skipped, not fatal."""
        with self.assertWarns(RuntimeWarning):
            result = assemble_custom_batches(
                ['a', 'b'], self._read, [0.5, 0.5]
            )
        self.assertEqual(len(result['data']), 1)
        self.assertEqual(result['data'][0].n_images, 2)

    def test_nested_weights_match_each_batch(self):
        """Nested weights provide one vector per equally sized batch."""
        weights = [[0.5, 0.5], [0.2, 0.8]]
        result = assemble_custom_batches(['a', 'c'], self._read, weights)
        self.assertEqual(len(result['data']), 2)
        self.assertTrue(np.allclose(
            result['data'][0].integral_weights.numpy(), weights[0]
        ))
        self.assertTrue(np.allclose(
            result['data'][1].integral_weights.numpy(), weights[1]
        ))

    def test_nested_outer_length_is_config_error(self):
        """Nested weights must have one entry per batch path."""
        with self.assertRaises(ValueError):
            assemble_custom_batches(['a', 'b'], self._read, [[0.5, 0.5]])

    def test_mixed_weights_are_rejected(self):
        """Mixing scalar and nested weight entries is rejected."""
        with self.assertRaises(ValueError):
            assemble_custom_batches(['a'], self._read, [0.5, [0.5, 0.5]])

    def test_batch_size_mismatch_is_skipped(self):
        """A valid batch with a different image count is skipped."""
        weights = [[0.5, 0.5], [0.2, 0.3, 0.5]]
        with self.assertWarns(RuntimeWarning):
            result = assemble_custom_batches(['a', 'b'], self._read, weights)
        self.assertEqual(len(result['data']), 1)
        self.assertEqual(result['data'][0].n_images, 2)

    def test_invalid_batch_is_skipped(self):
        """A batch with inconsistent atom counts is skipped."""
        self.batches['bad'] = [make_structure(0.0), make_structure(1.0, n_atom=3)]
        with self.assertWarns(RuntimeWarning):
            result = assemble_custom_batches(['bad', 'a'], self._read, None)
        self.assertEqual(len(result['data']), 1)
        self.assertIsNone(result['data'][0].integral_weights)

    def test_all_invalid_raises(self):
        """If every batch fails validation, assembly raises."""
        self.batches['bad'] = [make_structure(0.0), make_structure(1.0, n_atom=3)]
        with self.assertWarns(RuntimeWarning):
            with self.assertRaises(ValueError):
                assemble_custom_batches(['bad'], self._read, None)

    def test_none_weights(self):
        """No weights remain None on every accepted batch."""
        result = assemble_custom_batches(['a', 'c'], self._read, None)
        self.assertEqual(len(result['data']), 2)
        for image in result['data']:
            self.assertIsNone(image.integral_weights)


if __name__ == '__main__':
    unittest.main()
