"""Regression tests for registered shared graph attributes."""
import unittest

import torch as th

from BUCToolkit.BatchStructures.batch import Batch
from BUCToolkit.BatchStructures.data import Data
from BUCToolkit.utils.model_wrappers.multi_devices_wrappers_mp import (
    Model_Wrapper_pyg_MultiDevice,
    _slice_shared_attribute,
)


class _TinyModel(th.nn.Module):
    """Minimal PyG-compatible model used only for constructor validation tests."""

    def forward(self, data):
        """Return zero energy and forces for the input graph."""
        energy = th.zeros(data.num_graphs, dtype=data.pos.dtype, device=data.pos.device)
        forces = th.zeros_like(data.pos)
        return {'energy': energy, 'forces': forces}


class SharedAttrSliceTest(unittest.TestCase):
    """Check shared attribute slicing against PyG Batch subset semantics."""

    def setUp(self):
        self.atom_counts = [2, 3, 1]
        data_list = list()
        atom_offset = 0
        for structure_index, n_atom in enumerate(self.atom_counts):
            data_list.append(
                Data(
                    pos=th.zeros((n_atom, 3), dtype=th.float64),
                    cell=th.full((1, 3, 3), float(structure_index), dtype=th.float64),
                    charge=th.arange(
                        atom_offset * 2, (atom_offset + n_atom) * 2,
                        dtype=th.float64,
                    ).reshape(n_atom, 2),
                )
            )
            atom_offset += n_atom
        self.graph = Batch.from_data_list(data_list)

    def test_slices_cell_and_atom_tensor_like_pyg_batch(self):
        """Per-structure cell and per-atom tensors match a PyG Batch subset."""
        structure_indices = [2, 0]
        atom_indices = [5, 0, 1]
        subset = Batch.from_data_list(
            [self.graph.to_data_list()[index] for index in structure_indices]
        )
        cell = _slice_shared_attribute(
            self.graph.cell, 'cell', structure_indices, atom_indices,
            self.atom_counts,
        )
        charge = _slice_shared_attribute(
            self.graph.charge, 'charge', structure_indices, atom_indices,
            self.atom_counts,
        )
        self.assertTrue(th.equal(cell, subset.cell))
        self.assertTrue(th.equal(charge, subset.charge))

    def test_rejects_invalid_leading_dimension(self):
        """A tensor matching neither atom nor structure counts is rejected."""
        value = th.zeros((4, 4))
        with self.assertRaises(ValueError):
            _slice_shared_attribute(
                value, 'bad', [0], [0, 1], self.atom_counts,
            )

    def test_rejects_ambiguous_zero_atom_layout(self):
        """Equal atom and structure counts are ambiguous with zero-atom graphs."""
        with self.assertRaises(ValueError):
            _slice_shared_attribute(
                th.zeros((2, 3)), 'ambiguous', [0, 1], [1, 2], [0, 2],
            )


class SharedAttrValidationTest(unittest.TestCase):
    """Check that invalid shared_attr registrations fail before spawning."""

    def test_rejects_invalid_registrations(self):
        """Empty, duplicated, non-string, and missing-pos lists are rejected."""
        model = _TinyModel()
        with self.assertRaises(ValueError):
            Model_Wrapper_pyg_MultiDevice(model, shared_attr=[])
        with self.assertRaises(ValueError):
            Model_Wrapper_pyg_MultiDevice(model, shared_attr=['pos', 'pos'])
        with self.assertRaises(ValueError):
            Model_Wrapper_pyg_MultiDevice(model, shared_attr=['cell'])
        with self.assertRaises(TypeError):
            Model_Wrapper_pyg_MultiDevice(model, shared_attr=['pos', 1])


if __name__ == '__main__':
    unittest.main()
