"""Regression tests for model-evaluation batch blocking."""

import os
import tempfile
import unittest

import numpy as np
import torch as th
import torch.nn as nn

from BUCToolkit.BatchStructures import Batch, Data
from BUCToolkit.api._io import _BaseAPI
from BUCToolkit.utils.function_utils import (
    _BaseWrapper,
    _BlockedWrapper,
    make_block_wrapper,
)
from BUCToolkit.model_wrappers.pyg_model_wrappers import Model_Wrapper_pyg
from BUCToolkit.model_wrappers.splitters import (
    RegularSplitter,
    PygSplitter,
    SPLITTER_PRESETS,
    get_splitter,
)


class LinearWrapper(_BaseWrapper):
    """Toy wrapper with per-structure energy and gradient and a scale argument."""

    _WRAPPER_TYPE = 'regular'

    def __init__(self) -> None:
        super().__init__(nn.Identity())
        self.energy_calls = 0
        self.grad_calls = 0

    def Energy(self, X, scale):
        self.energy_calls += 1
        return (X * scale[:, None, None]).sum(dim=(-1, -2))

    def Grad(self, X, scale):
        self.grad_calls += 1
        return X * scale[:, None, None]


class YDependentWrapper(_BaseWrapper):
    """Toy wrapper whose gradient needs the block energy y."""

    _WRAPPER_TYPE = 'regular'

    def __init__(self) -> None:
        super().__init__(nn.Identity())
        self.energy_calls = 0
        self.grad_calls = 0

    def Energy(self, X, scale):
        self.energy_calls += 1
        return (X * scale[:, None, None]).sum(dim=(-1, -2))

    def Grad(self, X, y, scale):
        self.grad_calls += 1
        return X * scale[:, None, None] * y[:, None, None]


class XOnlyWrapper(_BaseWrapper):
    """Toy wrapper whose Energy and Grad only take coordinates."""

    _WRAPPER_TYPE = 'regular'

    def __init__(self) -> None:
        super().__init__(nn.Identity())
        self.energy_calls = 0
        self.grad_calls = 0

    def Energy(self, X):
        self.energy_calls += 1
        return X.sum(dim=(-1, -2))

    def Grad(self, X):
        self.grad_calls += 1
        return X * 2.0


class FailOnceGradWrapper(XOnlyWrapper):
    """Toy wrapper whose first gradient evaluation raises."""

    def __init__(self) -> None:
        super().__init__()
        self.should_fail = True

    def Grad(self, X):
        if self.should_fail:
            self.should_fail = False
            raise RuntimeError('intentional gradient failure')
        return super().Grad(X)


class FakeGraphModel(nn.Module):
    """Minimal PyG model returning per-graph energy and per-atom forces."""

    def forward(self, graph):
        position = graph.pos
        n_graph = int(graph.batch.max().item()) + 1
        energy = th.zeros(n_graph, dtype=position.dtype, device=position.device)
        energy = energy.index_add(0, graph.batch, position.sum(dim=-1))
        forces = 2.0 * position
        return {'energy': energy, 'forces': forces}


def make_graph(pos_list):
    """Build one PyG-like batch from per-structure coordinate arrays."""
    data_list = []
    for pos in pos_list:
        pos_tensor = th.as_tensor(pos, dtype=th.float32)
        n_atom = pos_tensor.shape[0]
        data_list.append(Data(
            pos=pos_tensor,
            atomic_numbers=th.ones(n_atom, dtype=th.long),
            cell=th.eye(3, dtype=th.float32).view(1, 3, 3),
            fixed=th.ones(n_atom, dtype=th.float32),
        ))
    return Batch.from_data_list(data_list)


class _LinearSplitter:
    _SPLITTER_TYPE = 'regular'
    factor = 1.0

    def __init__(self, n_block):
        self.n_block = n_block
        self.reset()

    def reset(self):
        self.is_output_completed = True
        self._outputs = None
        self._n_blocks = 0
        self._ptr = 0

    def cut(self, X, y, func_args=(), func_kwargs=None, batch_scatter=None,
            *, split_args=(), split_kwargs=None):
        if not self.is_output_completed:
            raise RuntimeError('Cannot cut before output completion.')
        self.is_output_completed = False
        self._ptr = 0
        scale = func_args[0]
        blocks = []
        for start in range(0, X.shape[0], self.n_block):
            stop = min(start + self.n_block, X.shape[0])
            blocks.append(
                (X[start:stop], (self.factor * scale[start:stop],), {})
            )
        self._outputs = []
        self._n_blocks = len(blocks)
        return blocks

    def push(self, output):
        if self.is_output_completed:
            raise RuntimeError('Cannot push after output completion.')
        self._outputs.append(output)
        self._ptr += 1
        if self._ptr == self._n_blocks:
            self.is_output_completed = True

    def take_output(self, dim=0):
        if not self.is_output_completed or self._outputs is None:
            raise RuntimeError('No completed output is available.')
        if len(self._outputs) == 1:
            output = self._outputs[0]
        else:
            output = th.cat(self._outputs, dim=dim)
        self._outputs = None
        return output


class LinearEnergySplitter(_LinearSplitter):
    factor = 1.0


class LinearGradSplitter(_LinearSplitter):
    factor = 2.0


class MismatchedGradSplitter(_LinearSplitter):
    factor = 2.0

    def cut(self, X, y, func_args=(), func_kwargs=None, batch_scatter=None,
            *, split_args=(), split_kwargs=None):
        self.is_output_completed = False
        scale = func_args[0]
        return [
            (X[:3], (2.0 * scale[:3],), {}),
            (X[3:], (2.0 * scale[3:],), {}),
        ]


class SingleBlockSplitter(_LinearSplitter):
    factor = 1.0

    def cut(self, X, y, func_args=(), func_kwargs=None, batch_scatter=None,
            *, split_args=(), split_kwargs=None):
        self.is_output_completed = False
        scale = func_args[0]
        return [(X, (scale,), {})]


class BlockWrapperTest(unittest.TestCase):
    def test_factory_returns_blocked_wrapper(self):
        wrapper = LinearWrapper()
        blocked = make_block_wrapper(
            wrapper, LinearEnergySplitter, LinearGradSplitter, n_block=2
        )
        self.assertIsInstance(blocked, _BlockedWrapper)
        self.assertIs(blocked.input_wrapper, wrapper)
        self.assertIs(blocked._model, wrapper._model)
        self.assertIsInstance(blocked.splitter, LinearEnergySplitter)
        self.assertIsInstance(blocked.grad_splitter, LinearGradSplitter)
        self.assertIsNot(blocked.splitter, blocked.grad_splitter)
        self.assertIs(
            make_block_wrapper(wrapper, LinearEnergySplitter, n_block=0),
            wrapper,
        )

    def test_generic_splitters_evaluate_energy_and_grad_independently(self):
        th.manual_seed(7)
        X = th.randn(5, 3, 3)
        scale = th.randn(5)
        wrapper = LinearWrapper()
        blocked = make_block_wrapper(
            wrapper,
            LinearEnergySplitter,
            LinearGradSplitter,
            n_block=2,
        )
        energy = blocked.Energy(X, scale)
        self.assertEqual(wrapper.grad_calls, 0)
        grad = blocked.Grad(X, 3.0 * scale)

        expected_energy = LinearWrapper().Energy(X, scale)
        expected_grad = X * (6.0 * scale)[:, None, None]
        self.assertTrue(th.allclose(energy, expected_energy))
        self.assertTrue(th.allclose(grad, expected_grad))
        self.assertEqual(wrapper.energy_calls, 3)
        self.assertEqual(wrapper.grad_calls, 3)

    def test_failed_grad_resets_splitter_for_next_call(self):
        X = th.randn(4, 3, 3)
        wrapper = FailOnceGradWrapper()
        blocked = make_block_wrapper(
            wrapper, RegularSplitter, RegularSplitter, n_block=2
        )
        with self.assertRaises(RuntimeError):
            blocked.Grad(X)
        self.assertTrue(blocked.grad_splitter.is_output_completed)
        grad = blocked.Grad(X)
        self.assertTrue(th.allclose(grad, X * 2.0))

    def test_grad_recomputes_after_x_changes(self):
        th.manual_seed(13)
        X = th.randn(4, 3, 3)
        scale = th.randn(4)
        wrapper = LinearWrapper()
        blocked = make_block_wrapper(
            wrapper,
            LinearEnergySplitter,
            LinearGradSplitter,
            n_block=2,
        )
        blocked.Energy(X, scale)
        blocked.Grad(X, scale)
        changed = X + 1.0
        grad = blocked.Grad(changed, scale)
        self.assertTrue(th.allclose(
            grad, changed * (2.0 * scale)[:, None, None]
        ))

    def test_mismatched_x_block_shape_raises(self):
        X = th.randn(4, 3, 3)
        scale = th.randn(4)
        blocked = make_block_wrapper(
            YDependentWrapper(),
            LinearEnergySplitter,
            MismatchedGradSplitter,
            n_block=2,
            is_grad_func_contain_y=True,
        )
        with self.assertRaises(ValueError):
            blocked.Energy(X, scale)

    def test_mismatched_block_count_raises(self):
        X = th.randn(4, 3, 3)
        scale = th.randn(4)
        blocked = make_block_wrapper(
            YDependentWrapper(),
            LinearEnergySplitter,
            SingleBlockSplitter,
            n_block=2,
            is_grad_func_contain_y=True,
        )
        with self.assertRaises(ValueError) as context:
            blocked.Energy(X, scale)
        self.assertIn('block numbers of func and grad_func do not match',
                      str(context.exception))

    def test_y_dependent_grad_receives_block_energy(self):
        th.manual_seed(23)
        X = th.randn(4, 3, 3)
        scale = th.randn(4)
        wrapper = YDependentWrapper()
        blocked = make_block_wrapper(
            wrapper,
            LinearEnergySplitter,
            LinearGradSplitter,
            n_block=2,
            is_grad_func_contain_y=True,
        )
        energy = blocked.Energy(X, scale)
        expected_y = (X * scale[:, None, None]).sum(dim=(-1, -2))
        self.assertTrue(th.allclose(energy, expected_y))
        grad = blocked.Grad(X, scale)
        expected_grad = (
            X * (2.0 * scale)[:, None, None] * energy[:, None, None]
        )
        self.assertTrue(th.allclose(grad, expected_grad))

    def test_y_dependent_grad_recomputes_on_cache_miss(self):
        th.manual_seed(29)
        X = th.randn(4, 3, 3)
        scale = th.randn(4)
        blocked = make_block_wrapper(
            YDependentWrapper(),
            LinearEnergySplitter,
            LinearGradSplitter,
            n_block=2,
            is_grad_func_contain_y=True,
        )
        grad = blocked.Grad(X, scale)
        energy = (X * scale[:, None, None]).sum(dim=(-1, -2))
        expected_grad = (
            X * (2.0 * scale)[:, None, None] * energy[:, None, None]
        )
        self.assertTrue(th.allclose(grad, expected_grad))

    def test_basic_splitter_matches_full_wrapper(self):
        X = th.randn(5, 3, 3)
        wrapper = XOnlyWrapper()
        blocked = make_block_wrapper(
            wrapper, RegularSplitter, RegularSplitter, n_block=2
        )
        self.assertTrue(th.allclose(
            blocked.Energy(X), XOnlyWrapper().Energy(X)
        ))
        self.assertTrue(th.allclose(
            blocked.Grad(X), XOnlyWrapper().Grad(X)
        ))

    def test_basic_splitter_state_machine(self):
        X = th.randn(4, 3, 3)
        splitter = RegularSplitter(2)
        self.assertTrue(splitter.is_output_completed)
        blocks = splitter.cut(X, None)
        self.assertFalse(splitter.is_output_completed)
        with self.assertRaises(RuntimeError):
            splitter.cut(X, None)
        with self.assertRaises(RuntimeError):
            splitter.take_output()
        splitter.push(blocks[0][0] * 2.0)
        self.assertFalse(splitter.is_output_completed)
        splitter.push(blocks[1][0] * 2.0)
        self.assertTrue(splitter.is_output_completed)
        with self.assertRaises(RuntimeError):
            splitter.push(blocks[0][0])
        self.assertTrue(th.allclose(splitter.take_output(), X * 2.0))
        self.assertTrue(splitter.is_output_completed)
        with self.assertRaises(RuntimeError):
            splitter.take_output()

    def test_pyg_splitter_matches_full_wrapper(self):
        th.manual_seed(17)
        positions = [np.random.randn(2, 3) for _ in range(4)]
        X = th.stack([th.as_tensor(pos, dtype=th.float32) for pos in positions])
        graph_full = make_graph(positions)
        graph_blocked = make_graph(positions)

        full_wrapper = Model_Wrapper_pyg(FakeGraphModel())
        full_energy = full_wrapper.Energy(X, graph_full)
        full_grad = full_wrapper.Grad(X, graph_full)

        blocked = make_block_wrapper(
            Model_Wrapper_pyg(FakeGraphModel()),
            PygSplitter,
            PygSplitter,
            n_block=2,
        )
        blocked_energy = blocked.Energy(X, graph_blocked)
        blocked_grad = blocked.Grad(X, graph_blocked)

        self.assertTrue(th.allclose(blocked_energy, full_energy))
        self.assertTrue(th.allclose(blocked_grad, full_grad))

    def test_pyg_blocked_wrapper_handles_irregular_layout(self):
        th.manual_seed(31)
        positions = [
            np.random.randn(2, 3),
            np.random.randn(3, 3),
            np.random.randn(1, 3),
        ]
        X = th.as_tensor(
            np.concatenate(positions, axis=0), dtype=th.float32
        ).unsqueeze(0)
        full_wrapper = Model_Wrapper_pyg(FakeGraphModel())
        full_energy = full_wrapper.Energy(X, make_graph(positions))
        full_grad = full_wrapper.Grad(X, make_graph(positions))

        blocked = make_block_wrapper(
            Model_Wrapper_pyg(FakeGraphModel()),
            PygSplitter,
            PygSplitter,
            n_block=2,
        )
        blocked_energy = blocked.Energy(X, make_graph(positions))
        blocked_grad = blocked.Grad(X, make_graph(positions))

        self.assertTrue(th.allclose(blocked_energy, full_energy))
        self.assertEqual(blocked_grad.shape, X.shape)
        self.assertTrue(th.allclose(blocked_grad, full_grad))

    def test_pyg_splitter_handles_irregular_coordinates(self):
        positions = [
            np.random.randn(2, 3),
            np.random.randn(3, 3),
            np.random.randn(1, 3),
        ]
        graph = make_graph(positions)
        X = th.as_tensor(np.concatenate(positions, axis=0), dtype=th.float32)
        X = X.unsqueeze(0)
        splitter = PygSplitter(1)
        blocks = splitter.cut(X, None, (graph,))
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0][0].shape, (2, 3))
        self.assertEqual(blocks[1][0].shape, (3, 3))
        self.assertEqual(blocks[2][0].shape, (1, 3))
        self.assertEqual(blocks[0][1][0].num_nodes, 2)
        self.assertEqual(blocks[1][1][0].num_nodes, 3)
        self.assertEqual(blocks[2][1][0].num_nodes, 1)
        for block_x, _, _ in blocks:
            splitter.push(block_x * 2.0)
        self.assertTrue(th.allclose(
            splitter.take_output(dim=0), X.reshape(-1, 3) * 2.0
        ))

    def test_splitter_presets(self):
        self.assertIs(get_splitter('regular'), RegularSplitter)
        self.assertIs(get_splitter('pyg'), PygSplitter)
        self.assertIn('regular', SPLITTER_PRESETS)
        self.assertIn('pyg', SPLITTER_PRESETS)
        with self.assertRaises(ValueError):
            get_splitter('not-a-preset')
        for name in ('vasp', 'mace_training', 'regular_batch'):
            with self.assertRaises(ValueError):
                get_splitter(name)


class ModelWrapperFactoryTest(unittest.TestCase):
    def _api(self, **overrides):
        api = _BaseAPI.__new__(_BaseAPI)
        api.MODEL_WRAPPER_FILE = None
        api.MODEL_WRAPPER_NAME = None
        api._data_loader = None
        api._data_loader_configs = {}
        api.MODEL_CONFIG = {}
        api.MODEL_TYPE = 'pyg'
        api.MODEL_WRAPPER_CONFIG = {}
        api.N_BATCH_BLOCK = -1
        api.SPLITTER = 'auto'
        api.GRAD_SPLITTER = 'auto'
        api.SPLITTER_FILE = None
        api.SPLITTER_NAME = None
        api.GRAD_SPLITTER_FILE = None
        api.GRAD_SPLITTER_NAME = None
        for key, value in overrides.items():
            setattr(api, key, value)
        return api

    def _hyperparam(self, model_type):
        return {
            'MODEL_TYPE': model_type,
            'MODEL_WRAPPER_CONFIG': {},
            'MODEL_CONFIG': {},
        }

    def test_factory_blocks_default_pyg(self):
        th.manual_seed(19)
        positions = [np.random.randn(2, 3) for _ in range(4)]
        X = th.stack([th.as_tensor(pos, dtype=th.float32) for pos in positions])
        graph = make_graph(positions)
        api = self._api(N_BATCH_BLOCK=2)
        wrapper = api._build_model_wrapper(
            FakeGraphModel(), hyperparam=self._hyperparam('pyg')
        )
        self.assertIsInstance(wrapper, _BlockedWrapper)
        self.assertIsInstance(wrapper.splitter, PygSplitter)
        self.assertIsInstance(wrapper.grad_splitter, PygSplitter)
        self.assertIsNot(wrapper.splitter, wrapper.grad_splitter)
        self.assertEqual(wrapper.Energy(X, graph).shape, (4,))
        self.assertEqual(wrapper.Grad(X, graph).shape, X.shape)

    def test_factory_old_path_when_block_is_not_positive(self):
        wrapper = self._api(N_BATCH_BLOCK=0)._build_model_wrapper(
            FakeGraphModel(), hyperparam=self._hyperparam('pyg')
        )
        self.assertNotIsInstance(wrapper, _BlockedWrapper)

    def test_factory_blocks_custom_wrapper_with_preset_splitter(self):
        wrapper = self._api(
            N_BATCH_BLOCK=2,
            SPLITTER='regular',
            GRAD_SPLITTER='regular',
        )._build_model_wrapper(
            XOnlyWrapper(), hyperparam=self._hyperparam('custom')
        )
        self.assertIsInstance(wrapper, _BlockedWrapper)
        self.assertIsInstance(wrapper.splitter, RegularSplitter)
        self.assertIsInstance(wrapper.grad_splitter, RegularSplitter)
        self.assertIsNot(wrapper.splitter, wrapper.grad_splitter)
        X = th.randn(5, 3, 3)
        self.assertTrue(th.allclose(wrapper.Energy(X), XOnlyWrapper().Energy(X)))

    def test_factory_rejects_interface_mismatch(self):
        with self.assertRaises(TypeError):
            make_block_wrapper(
                LinearWrapper(), PygSplitter, n_block=2
            )

    def test_factory_custom_wrapper_without_splitter_warns_and_skips(self):
        with self.assertWarns(RuntimeWarning):
            wrapper = self._api(N_BATCH_BLOCK=2)._build_model_wrapper(
                XOnlyWrapper(), hyperparam=self._hyperparam('custom')
            )
        self.assertNotIsInstance(wrapper, _BlockedWrapper)

    def test_factory_custom_splitter_requires_file_and_name(self):
        with self.assertWarns(RuntimeWarning):
            wrapper = self._api(
                N_BATCH_BLOCK=2,
                SPLITTER='custom',
                SPLITTER_NAME='regular',
            )._build_model_wrapper(
                XOnlyWrapper(), hyperparam=self._hyperparam('custom')
            )
        self.assertNotIsInstance(wrapper, _BlockedWrapper)
        with self.assertWarns(RuntimeWarning):
            wrapper = self._api(
                N_BATCH_BLOCK=2,
                SPLITTER='regular',
                GRAD_SPLITTER='custom',
                GRAD_SPLITTER_NAME='regular',
            )._build_model_wrapper(
                XOnlyWrapper(), hyperparam=self._hyperparam('custom')
            )
        self.assertNotIsInstance(wrapper, _BlockedWrapper)

    def test_factory_custom_splitter_file(self):
        code = (
            'from BUCToolkit.model_wrappers.splitters.regular_splitter import '
            'RegularSplitter\n'
            'class custom_split(RegularSplitter):\n'
            '    _SPLITTER_TYPE = "regular"\n'
        )
        with tempfile.NamedTemporaryFile(
                mode='w', suffix='.py', delete=False
        ) as handle:
            handle.write(code)
            path = handle.name
        try:
            wrapper = self._api(
                N_BATCH_BLOCK=2,
                SPLITTER='custom',
                SPLITTER_FILE=path,
                SPLITTER_NAME='custom_split',
                GRAD_SPLITTER='custom',
                GRAD_SPLITTER_FILE=path,
                GRAD_SPLITTER_NAME='custom_split',
            )._build_model_wrapper(
                XOnlyWrapper(), hyperparam=self._hyperparam('custom')
            )
            self.assertIsInstance(wrapper, _BlockedWrapper)
            X = th.randn(5, 3, 3)
            self.assertTrue(th.allclose(
                wrapper.Energy(X), XOnlyWrapper().Energy(X)
            ))
        finally:
            os.unlink(path)

    def test_factory_rejects_block_for_vibration_regular_batch(self):
        with self.assertWarns(RuntimeWarning):
            wrapper = self._api(N_BATCH_BLOCK=2)._build_model_wrapper(
                FakeGraphModel(),
                regular_batch=True,
                hyperparam=self._hyperparam('pyg'),
            )
        self.assertNotIsInstance(wrapper, _BlockedWrapper)


if __name__ == '__main__':
    unittest.main()
