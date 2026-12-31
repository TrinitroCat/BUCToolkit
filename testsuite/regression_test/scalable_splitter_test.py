"""Regression tests for the distributed partitioner splitter."""

import unittest

import numpy as np
import torch as th

from BUCToolkit.BatchStructures import Batch, Data
from BUCToolkit.model_wrappers.splitters.scalable_splitter import PygScalableSplitter


def make_graph(pos_list):
    """Build one PyG-like batch from per-structure coordinate arrays."""
    data_list = []
    for pos in pos_list:
        pos_tensor = th.as_tensor(pos, dtype=th.float32)
        n_atom = pos_tensor.shape[0]
        data_list.append(Data(
            pos=pos_tensor,
            atomic_numbers=th.ones(n_atom, dtype=th.long),
        ))
    return Batch.from_data_list(data_list)


def reference_lpt(atom_counts, n_active):
    """Independently recompute the deterministic greedy LPT assignment."""
    workloads = [count * 3 for count in atom_counts]
    tasks = sorted(
        range(len(atom_counts)), key=lambda index: (-workloads[index], index)
    )
    loads = [0] * n_active
    assignments = [[] for _ in range(n_active)]
    for structure_index in tasks:
        rank = min(
            range(n_active), key=lambda candidate: (loads[candidate], candidate)
        )
        loads[rank] += workloads[structure_index]
        assignments[rank].append(structure_index)
    return tuple(tuple(assignment) for assignment in assignments)


class ScalableSplitterTest(unittest.TestCase):
    """Unit checks for PygScalableSplitter (pure CPU, no distribution)."""

    def _batch(self, seed=17):
        th.manual_seed(seed)
        np.random.seed(seed)
        positions = [
            np.random.randn(1, 3), np.random.randn(7, 3), np.random.randn(2, 3),
            np.random.randn(5, 3), np.random.randn(3, 3), np.random.randn(9, 3),
        ]
        graph = make_graph(positions)
        X = th.as_tensor(np.concatenate(positions, axis=0), dtype=th.float32)
        atom_counts = [pos.shape[0] for pos in positions]
        return graph, X, atom_counts

    def _complete_round(self, splitter):
        """Push one synthetic energy per block and take the output."""
        for assignment in splitter.block_structure_indices:
            splitter.push(th.zeros(len(assignment), dtype=th.float32))
        return splitter.take_output()

    def test_lpt_assignment_matches_independent_reference(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=3, kind='structure')
        blocks = splitter.cut(X, None, (graph,))
        self.assertEqual(len(blocks), 3)
        self.assertEqual(
            tuple(tuple(assignment) for assignment in splitter.block_structure_indices),
            reference_lpt(atom_counts, 3),
        )
        # The assignment partitions every structure exactly once.
        flat = [
            index for assignment in splitter.block_structure_indices
            for index in assignment
        ]
        self.assertEqual(sorted(flat), list(range(len(atom_counts))))

    def test_leading_prefix_caps_active_ranks(self):
        positions = [np.random.randn(2, 3), np.random.randn(3, 3)]
        graph = make_graph(positions)
        X = th.as_tensor(np.concatenate(positions, axis=0), dtype=th.float32)
        splitter = PygScalableSplitter(world_size=4, kind='structure')
        blocks = splitter.cut(X, None, (graph,))
        self.assertEqual(len(blocks), 2)
        self.assertEqual(
            tuple(tuple(assignment) for assignment in splitter.block_structure_indices),
            reference_lpt([2, 3], 2),
        )

    def test_blocks_slice_coordinates_and_forward_arguments(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=2, kind='atom')
        blocks = splitter.cut(X, None, (graph, 'extra_arg'), {'key': 1})
        x_flat = X.reshape(-1, 3)
        for rank, (block_x, block_args, block_kwargs) in enumerate(blocks):
            atom_indices = th.as_tensor(
                splitter.block_atom_indices[rank], dtype=th.int64
            )
            self.assertTrue(th.equal(block_x, x_flat.index_select(0, atom_indices)))
            self.assertEqual(block_args[1:], ('extra_arg',))
            self.assertEqual(block_kwargs, {'key': 1})
            self.assertEqual(block_args[0].num_nodes, block_x.shape[0])

    def test_structure_take_output_scatters_in_original_order(self):
        graph, X, atom_counts = self._batch()
        n_structure = len(atom_counts)
        splitter = PygScalableSplitter(world_size=3, kind='structure')
        splitter.cut(X, None, (graph,))
        for assignment in splitter.block_structure_indices:
            splitter.push(th.as_tensor(
                [100.0 + index for index in assignment], dtype=th.float32
            ))
        output = splitter.take_output()
        self.assertEqual(output.shape, (n_structure,))
        expected = th.as_tensor(
            [100.0 + index for index in range(n_structure)], dtype=th.float32
        )
        self.assertTrue(th.equal(output, expected))

    def test_atom_take_output_scatters_in_original_order(self):
        graph, X, atom_counts = self._batch()
        n_atom = sum(atom_counts)
        splitter = PygScalableSplitter(world_size=3, kind='atom')
        splitter.cut(X, None, (graph,))
        x_flat = X.reshape(-1, 3) * 2.0
        for atom_indices in splitter.block_atom_indices:
            indices = th.as_tensor(atom_indices, dtype=th.int64)
            splitter.push(x_flat.index_select(0, indices))
        output = splitter.take_output()
        self.assertEqual(output.shape, (n_atom, 3))
        self.assertTrue(th.equal(output, x_flat))

    def test_cache_key_reuses_subgraphs_and_rebuilds_on_new_key(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=2, kind='structure')
        blocks_a = splitter.cut(X, None, (graph,), split_kwargs={'cache_key': 'sig-1'})
        subgraphs_a = [block[1][0] for block in blocks_a]
        assignments_a = tuple(
            tuple(assignment) for assignment in splitter.block_structure_indices
        )
        self._complete_round(splitter)
        blocks_b = splitter.cut(X, None, (graph,), split_kwargs={'cache_key': 'sig-1'})
        # Same key: the cached subgraph objects come back unchanged.
        self.assertIs(blocks_b[0][1][0], subgraphs_a[0])
        self.assertIs(blocks_b[1][1][0], subgraphs_a[1])
        self._complete_round(splitter)
        blocks_c = splitter.cut(X, None, (graph,), split_kwargs={'cache_key': 'sig-2'})
        # A new key rebuilds even though the assignment values coincide.
        self.assertIsNot(blocks_c[0][1][0], subgraphs_a[0])
        self.assertEqual(
            tuple(tuple(assignment) for assignment in splitter.block_structure_indices),
            assignments_a,
        )

    def test_missing_cache_key_rebuilds_every_round(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=2, kind='structure')
        blocks_a = splitter.cut(X, None, (graph,))
        subgraph_a = blocks_a[0][1][0]
        self._complete_round(splitter)
        blocks_b = splitter.cut(X, None, (graph,))
        self.assertIsNot(blocks_b[0][1][0], subgraph_a)

    def test_dynamic_workload_uses_all_ranks_then_shrinks(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(
            world_size=3, kind='structure', is_dynamic_workload=True
        )
        blocks = splitter.cut(X, None, (graph,))
        self.assertEqual(len(blocks), 3)
        self._complete_round(splitter)
        single_positions = [np.random.randn(4, 3)]
        single_graph = make_graph(single_positions)
        single_X = th.as_tensor(
            np.concatenate(single_positions, axis=0), dtype=th.float32
        )
        blocks_small = splitter.cut(single_X, None, (single_graph,))
        self.assertEqual(len(blocks_small), 1)

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            PygScalableSplitter(world_size=0, kind='structure')
        with self.assertRaises(ValueError):
            PygScalableSplitter(world_size=2, kind='energy')
        with self.assertRaises(TypeError):
            PygScalableSplitter(world_size=2, kind='atom', is_dynamic_workload='yes')

    def test_state_machine_errors(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=2, kind='structure')
        blocks = splitter.cut(X, None, (graph,))
        with self.assertRaises(RuntimeError):
            splitter.cut(X, None, (graph,))
        with self.assertRaises(RuntimeError):
            splitter.take_output()
        for assignment in splitter.block_structure_indices:
            splitter.push(th.zeros(len(assignment), dtype=th.float32))
        self.assertTrue(splitter.is_output_completed)
        with self.assertRaises(RuntimeError):
            splitter.push(th.zeros(1, dtype=th.float32))
        splitter.take_output()
        with self.assertRaises(RuntimeError):
            splitter.take_output()

    def test_input_validation_errors(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=2, kind='structure')
        with self.assertRaises(ValueError):  # X short of the graph's atoms
            splitter.cut(X[:-1], None, (graph,))
        splitter2 = PygScalableSplitter(world_size=2, kind='structure')
        with self.assertRaises(ValueError):  # no graph in func_args
            splitter2.cut(X, None, ())
        splitter3 = PygScalableSplitter(world_size=2, kind='structure')
        with self.assertRaises(TypeError):  # non-tensor batch_scatter
            splitter3.cut(X, None, (graph,), None, 'not-a-tensor')
        splitter4 = PygScalableSplitter(world_size=2, kind='structure')
        with self.assertRaises(TypeError):  # non-dict func_kwargs
            splitter4.cut(X, None, (graph,), 'not-a-dict')

    def test_batch_scatter_contradiction_warns_and_wins(self):
        positions = [np.random.randn(2, 3) for _ in range(4)]
        graph = make_graph(positions)
        X = th.as_tensor(np.concatenate(positions, axis=0), dtype=th.float32)
        # A manual scatter with the same structure count but different
        # boundaries: the warning fires and the scatter governs the offsets.
        scatter = th.tensor([0, 0, 0, 1, 1, 1, 2, 3], dtype=th.long)
        splitter = PygScalableSplitter(world_size=4, kind='structure')
        with self.assertWarns(RuntimeWarning):
            blocks = splitter.cut(X, None, (graph,), batch_scatter=scatter)
        self.assertEqual([block[0].shape[0] for block in blocks], [3, 3, 1, 1])

    def test_reset_clears_state_and_caches(self):
        graph, X, atom_counts = self._batch()
        splitter = PygScalableSplitter(world_size=2, kind='structure')
        blocks = splitter.cut(X, None, (graph,), split_kwargs={'cache_key': 'sig'})
        subgraph = blocks[0][1][0]
        splitter.reset()
        self.assertTrue(splitter.is_output_completed)
        self.assertEqual(splitter.block_structure_indices, [])
        # After the reset the caches are gone: a new cut under the old key
        # rebuilds instead of reusing.
        blocks2 = splitter.cut(X, None, (graph,), split_kwargs={'cache_key': 'sig'})
        self.assertIsNot(blocks2[0][1][0], subgraph)


if __name__ == '__main__':
    unittest.main()
