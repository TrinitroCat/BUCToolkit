"""Regression tests for the augmented coordinate/cell optimiser wrapper."""

import os
import tempfile
import unittest

import torch as th

from BUCToolkit.BatchOptim import CG, CellOpt
from BUCToolkit.BatchStructures import read_dump_arrays


class _CellOptTest(CellOpt):
    """Expose the wrapper with a concrete optimiser for the regression tests."""

    _opt_cls = CG


def _triclinic_cell(n_batch: int = 1) -> th.Tensor:
    """Return a well-conditioned triclinic cell for every structure."""
    base = th.tensor(
        [[5.0, 1.0, 0.2],
         [0.3, 6.0, 1.1],
         [0.4, 0.5, 7.0]],
        dtype=th.float32,
    )
    scales = th.arange(1, n_batch + 1, dtype=th.float32).reshape(-1, 1, 1)
    return (base.unsqueeze(0) * scales).clone()


def _make_wrapper(**kwargs) -> _CellOptTest:
    """Build a silent CPU wrapper that runs at most two iterations."""
    parameters = dict(
        E_threshold=0.0,
        F_threshold=0.0,
        Stress_threshold=0.0,
        maxiter=2,
        linesearch='None',
        steplength=0.01,
        use_bb=False,
        output_file=None,
        device='cpu',
        verbose=0,
    )
    parameters.update(kwargs)
    return _CellOptTest('PR+', **parameters)


def _prepare_joint_state(wrapper, X, cells, batch_indices=None) -> th.Tensor:
    """Prepare the joint tensors of a wrapper without entering the main loop."""
    wrapper.n_batch = len(batch_indices) if batch_indices is not None else X.shape[0]
    joint_X, _, _ = wrapper.prepare_augment_cell(
        cells, X, th.ones_like(X), th.ones_like(cells), batch_indices)
    return joint_X


def _initialize_wrapper(
        wrapper: _CellOptTest,
        X: th.Tensor,
        cells: th.Tensor,
        batch_indices: None | list[int] | tuple[int, ...] | th.Tensor = None,
) -> th.Tensor:
    """
    Prepare the joint state and initialize the wrapper through the normal path.

    Args:
        wrapper: Wrapper whose joint tensors are prepared before initialization.
        X: Coordinates of the batch.
        cells: Cell vectors of the batch.
        batch_indices: Optional split points for an irregular batch.

    Returns:
        The prepared joint coordinates.
    """
    joint_X = _prepare_joint_state(wrapper, X, cells, batch_indices)
    # The base `run` sets this before calling the wrapper's `initialize`.
    wrapper._opt.n_true_batch = wrapper.n_batch
    wrapper.initialize(
        func=lambda X_, cells_: th.zeros(
            X_.shape[0], dtype=X_.dtype, device=X_.device),
        X=X,
        grad_func=lambda X_, cells_: (
            th.zeros_like(X_), th.zeros_like(cells_)),
        func_args=(),
        func_kwargs={},
        grad_func_args=(),
        grad_func_kwargs={},
        is_grad_func_contain_y=False,
        require_grad=False,
        atom_masks=th.ones_like(X),
        batch_indices=batch_indices,
    )
    return joint_X


def _symmetric_stress(n_batch: int) -> th.Tensor:
    """Return a symmetric, structure-dependent stress tensor."""
    stresses = []
    for index in range(n_batch):
        shift = float(index)
        stresses.append(th.tensor(
            [[1.0 + shift, 0.3, 0.2],
             [0.3, 2.0 + shift, 0.4],
             [0.2, 0.4, 3.0 + shift]],
            dtype=th.float32,
        ))
    return th.stack(stresses)


def _atomic_coordinates() -> th.Tensor:
    """Return a small regular batch of Cartesian coordinates."""
    return th.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, 3.0]]])


class StressRoundTripTest(unittest.TestCase):
    """The recovered stress must invert the forward joint-gradient transform."""

    def _round_trip(self, X, cells, batch_indices):
        wrapper = _make_wrapper()
        joint_X = _prepare_joint_state(wrapper, X, cells, batch_indices)
        std_cell_vec = cells @ wrapper.Q  # cells = P Q^T for the lower-triangular P
        stress = _symmetric_stress(cells.shape[0])
        grad_cell_vec, _ = wrapper._grad_transform(
            th.zeros_like(X), stress, cells, wrapper.Q, std_cell_vec,
            wrapper._coo_batch_scatter,
        )
        joint_grad = th.zeros_like(joint_X)
        cell_args = wrapper._cell_to_args(grad_cell_vec)
        if batch_indices is not None:
            cell_args = cell_args.reshape(1, -1, 3)
        joint_grad.index_copy_(1, wrapper.cell_indx, cell_args)
        return cells, stress, wrapper._recover_from_joint_state(joint_X, joint_grad)

    def test_regular_batch_recovers_the_symmetric_stress(self):
        """A regular batch recovers the symmetric stress exactly."""
        X = _atomic_coordinates()
        cells, stress, (cell_vec, recovered) = self._round_trip(
            X, _triclinic_cell(1), None)
        self.assertTrue(th.allclose(cell_vec, cells, atol=1e-5, rtol=1e-5))
        self.assertTrue(th.allclose(recovered, stress, atol=1e-5, rtol=1e-5))
        self.assertTrue(th.allclose(recovered, recovered.mT, atol=1e-6, rtol=1e-6))

    def test_irregular_batch_recovers_the_symmetric_stress(self):
        """An irregular batch also recovers the symmetric stress exactly."""
        X = th.arange(15, dtype=th.float32).reshape(1, 5, 3) / 10.0
        cells, stress, (cell_vec, recovered) = self._round_trip(
            X, _triclinic_cell(2), [2, 3])
        self.assertTrue(th.allclose(cell_vec, cells, atol=1e-5, rtol=1e-5))
        self.assertTrue(th.allclose(recovered, stress, atol=1e-5, rtol=1e-5))
        self.assertTrue(th.allclose(recovered, recovered.mT, atol=1e-6, rtol=1e-6))


class ConversionSelectionTest(unittest.TestCase):
    """Log/dump conversions only read the columns they actually need."""

    def test_sparse_log_selection_without_joint_quantities(self):
        """A scalar-only log selection must not look up X or the gradient."""
        wrapper = _make_wrapper(log_quantities=('Energy',))
        converted = wrapper._convert_print_items((None, 0, [False], 0.0, th.zeros(1)))
        self.assertEqual(len(converted), 5)

    def test_cell_only_selections_do_not_require_a_gradient(self):
        """A Cell-only log/dump recovers the cell without a joint gradient."""
        X = _atomic_coordinates()
        cells = _triclinic_cell(1)
        wrapper = _make_wrapper(
            dump_quantities=('Energy', 'X', 'Cell'),
            log_quantities=('Energy', 'X', 'Cell'),
        )
        joint_X = _initialize_wrapper(wrapper, X, cells)

        log_names = tuple(wrapper._opt.get_log_vars())
        log_values = []
        for name in log_names:
            if name == 'X':
                log_values.append(joint_X)
            elif name == 'Cell':
                log_values.append(th.zeros((1, 3, 3)))
            else:
                log_values.append(th.zeros(1))
        converted = wrapper._convert_print_items(
            (None, 0, [False], 0.0, *log_values))
        logged_cell = converted[4 + log_names.index('Cell')]
        self.assertTrue(th.allclose(logged_cell, cells, atol=1e-5, rtol=1e-5))

        dump_names = tuple(wrapper._opt.get_dump_vars())
        dump_arrays = []
        for name in dump_names:
            if name == 'X':
                dump_arrays.append(joint_X)
            elif name == 'Cell':
                dump_arrays.append(th.zeros((1, 3, 3)))
            else:
                dump_arrays.append(th.zeros(1))
        converted = wrapper._convert_dump_items(
            (wrapper._opt.dumper, None, *dump_arrays))
        dumped_cell = converted[2 + dump_names.index('Cell')]
        self.assertTrue(th.allclose(dumped_cell, cells, atol=1e-5, rtol=1e-5))

    def test_force_without_x_is_rejected(self):
        """A conversion of X_grad/Force needs the joint X in the same selection."""
        with self.assertRaises(ValueError):
            _make_wrapper(log_quantities=('Energy', 'Force'))

    def test_stress_without_gradient_is_rejected(self):
        """Recovering the stress needs X_grad or Force."""
        with self.assertRaises(ValueError):
            _make_wrapper(log_quantities=('Energy', 'X', 'Stress'))

    def test_log_reports_the_cartesian_force_maximum(self):
        """The saved Cartesian maximum replaces the joint F_eps after the first step."""
        wrapper = _make_wrapper(
            log_quantities=('Energy', 'E_diff', 'F_eps', 'X', 'X_grad'))
        joint_X = _prepare_joint_state(wrapper, _atomic_coordinates(), _triclinic_cell(1))
        names = tuple(wrapper._opt.get_log_vars())
        values = []
        for name in names:
            if name == 'X':
                values.append(joint_X)
            elif name == 'X_grad':
                values.append(th.zeros_like(joint_X))
            elif name == 'F_eps':
                values.append(th.tensor([9.0]))
            else:
                values.append(th.zeros(1))

        # the first logged step keeps the joint value reported by the base loop
        converted = wrapper._convert_print_items((None, 0, [False], 0.0, *values))
        self.assertTrue(th.equal(
            converted[4 + names.index('F_eps')], th.tensor([9.0])))

        # later steps use the Cartesian maximum saved by `_update_algo_batches`
        wrapper._force_eps = th.tensor([0.25])
        converted = wrapper._convert_print_items((None, 1, [False], 0.0, *values))
        self.assertTrue(th.equal(
            converted[4 + names.index('F_eps')], th.tensor([0.25])))


class BatchUpdaterTailTest(unittest.TestCase):
    """The delegated batch updater must not drop the trailing joint batch state."""

    def setUp(self):
        from BUCToolkit.BatchStructures.batch import Batch
        from BUCToolkit.BatchStructures.data import Data
        from BUCToolkit.api._io import PygBatchUpdater

        self.batch = Batch.from_data_list([
            Data(pos=th.zeros((2, 3))),
            Data(pos=th.ones((3, 3))),
        ])
        self.updater = PygBatchUpdater()
        self.updater.initialize()

    def _check_tail(self, result, expected_counts):
        func_args = result[0]
        self.assertEqual(len(func_args), 2)
        self.assertEqual(func_args[0].num_graphs, 1)
        if expected_counts is None:
            self.assertIsNone(func_args[-1][0])
        else:
            self.assertEqual(func_args[-1][0].tolist(), expected_counts)
        self.assertEqual(func_args[-1][1].shape[0], 1)
        self.assertEqual(len(result[2]), 2)

    def test_main_updater_keeps_the_joint_tail(self):
        """`PygBatchUpdater` rebuilds the body; the tail is appended again."""
        wrapper = _make_wrapper()
        wrapper._orig_update_batch = self.updater
        mask = th.tensor([True, False])
        rotators = th.eye(3).unsqueeze(0).repeat(2, 1, 1)
        # regular and irregular tails; the second call hits the cached batch
        for tail, expected_counts in (
                ((None, rotators), None),
                ((th.tensor([4, 5]), rotators), [4]),
        ):
            args = (self.batch, tail)
            for _ in range(2):
                self._check_tail(
                    wrapper._update_batch(mask, args, {}, args, {}),
                    expected_counts,
                )

    def test_line_search_updater_keeps_the_joint_tail(self):
        """The line-search variant keeps the tail as well."""
        wrapper = _make_wrapper()
        wrapper._orig_line_search_update = self.updater
        mask = th.tensor([True, False])
        tail = (th.tensor([4, 5]), th.eye(3).unsqueeze(0).repeat(2, 1, 1))
        args = (self.batch, tail)
        self._check_tail(
            wrapper._update_line_search_batch(mask, args, {}, args, {}), [4])


class RepeatedRunTest(unittest.TestCase):
    """A wrapper instance must be reusable for a second `run` call."""

    @staticmethod
    def _func(X, cells):
        return th.sum(X * X, dim=(-2, -1))

    @staticmethod
    def _grad_func(X, cells):
        return 2.0 * X, th.zeros_like(cells)

    def _run_twice(self, wrapper):
        X = _atomic_coordinates()
        cells = _triclinic_cell(1)
        for _ in range(2):
            energies, X_out = wrapper.run(
                self._func, X, cell_vectors=cells, grad_func=self._grad_func,
                is_grad_func_contain_y=False,
            )
            self.assertEqual(tuple(energies.shape), (1,))
            self.assertEqual(tuple(X_out.shape), tuple(X.shape))

    def test_repeated_run_restores_the_batch_updaters(self):
        """The wrapper must not capture itself as its own delegate."""
        self._run_twice(_make_wrapper())

    def test_repeated_run_reparkes_atomic_numbers(self):
        """A restored atom-only element row is parked again before the next run."""
        X = _atomic_coordinates()
        wrapper = _make_wrapper()
        wrapper.set_system_info(_triclinic_cell(1), [[6, 6, 6]])
        self._run_twice(wrapper)

    def test_grad_func_none_is_rejected(self):
        """The autograd fallback is ambiguous and must be rejected explicitly."""
        wrapper = _make_wrapper()
        X = _atomic_coordinates()
        with self.assertRaises(ValueError):
            wrapper.run(
                self._func, X, cell_vectors=_triclinic_cell(1), grad_func=None,
                is_grad_func_contain_y=False,
            )


class CellMaskTest(unittest.TestCase):
    """2D and 3D fixed-cell masks are accepted and freeze the cell."""

    @staticmethod
    def _func(X, cells):
        volume = th.linalg.det(cells)
        return th.sum(X * X, dim=(-2, -1)) + 0.5 * (volume - 1.0) ** 2

    @staticmethod
    def _grad_func(X, cells):
        volume = th.linalg.det(cells)
        eye = th.eye(3, dtype=X.dtype, device=X.device).unsqueeze(0)
        stress = -(volume - 1.0).reshape(-1, 1, 1) * eye
        return 2.0 * X, stress

    def _run_with_mask(self, mask):
        wrapper = _make_wrapper(maxiter=1)
        X = _atomic_coordinates()
        cells = _triclinic_cell(1)
        wrapper.run(
            self._func,
            X,
            cell_vectors=cells,
            grad_func=self._grad_func,
            fixed_cell_tensor=mask,
            is_grad_func_contain_y=False,
        )
        self.assertTrue(
            th.allclose(wrapper.cell_vec_tensor, cells, atol=1e-5, rtol=1e-5)
        )

    def test_2d_fixed_cell_mask(self):
        """A shared (3, 3) mask is broadcast over the batch."""
        self._run_with_mask(th.zeros(3, 3))

    def test_3d_fixed_cell_mask(self):
        """A batched (1, 3, 3) mask is accepted directly."""
        self._run_with_mask(th.zeros(1, 3, 3))


class JointGradientTest(unittest.TestCase):
    """The joint gradient must match autograd of the augmented energy."""

    def _check(self, batch_indices=None):
        wrapper = _make_wrapper()
        if batch_indices is None:
            X = _atomic_coordinates().to(th.float64)
            cells = _triclinic_cell(1).to(th.float64)
        else:
            X = (
                th.arange(15, dtype=th.float64).reshape(1, 5, 3) / 10.0
            )
            cells = _triclinic_cell(len(batch_indices)).to(th.float64)
        wrapper.n_batch = len(batch_indices) if batch_indices is not None else X.shape[0]
        joint_X, _, _ = wrapper.prepare_augment_cell(
            cells, X, th.ones_like(X), th.ones_like(cells), batch_indices,
        )
        tail = wrapper._full_batch_tail()

        def energy(X_, cells_):
            if batch_indices is None:
                atom_energy = th.sum(X_ * X_, dim=(-2, -1))
            else:
                parts = th.split(X_[0], batch_indices, dim=0)
                atom_energy = th.stack([th.sum(part * part) for part in parts])
            volume = th.linalg.det(cells_)
            return atom_energy + 0.5 * (volume - 1.0) ** 2

        def gradient(X_, cells_):
            volume = th.linalg.det(cells_)
            eye = th.eye(3, dtype=X_.dtype, device=X_.device).unsqueeze(0)
            if batch_indices is None:
                atom_outer = th.einsum('bni,bnj->bij', X_, X_)
            else:
                parts = th.split(X_[0], batch_indices, dim=0)
                atom_outer = th.stack([part.mT @ part for part in parts])
            stress = (
                -2.0 * atom_outer / volume.reshape(-1, 1, 1)
                - (volume - 1.0).reshape(-1, 1, 1) * eye
            )
            return 2.0 * X_, stress

        aug_func = wrapper.make_aug_cell_func(energy)
        aug_grad = wrapper.make_aug_cell_grad_func(gradient)
        Z = joint_X.detach().clone().requires_grad_(True)
        energies = aug_func(Z, tail)
        auto_grad = th.autograd.grad(energies.sum(), Z)[0]
        joint_grad = aug_grad(Z.detach().clone(), tail)
        th.testing.assert_close(joint_grad, auto_grad, rtol=1e-8, atol=1e-8)

    def test_regular_batch_joint_gradient(self):
        """The regular-batch joint gradient matches autograd of the energy."""
        self._check()

    def test_irregular_batch_joint_gradient(self):
        """The irregular-batch joint gradient matches autograd of the energy."""
        self._check([2, 3])


class DumpOutputTest(unittest.TestCase):
    """Cell and Stress are written to the actual binary dump."""

    def test_dump_contains_cell_and_stress(self):
        """The dump reader exposes the recovered Cell and Stress columns."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'cell_opt.bin')
            wrapper = _make_wrapper(
                output_file=path,
                maxiter=1,
                dump_quantities=('Energy', 'X', 'Force', 'Cell', 'Stress'),
            )
            X = _atomic_coordinates()
            cells = _triclinic_cell(1)

            def func(X_, cells_):
                return th.sum(X_ * X_, dim=(-2, -1))

            def grad_func(X_, cells_):
                return 2.0 * X_, th.zeros_like(cells_)

            wrapper.run(
                func,
                X,
                cell_vectors=cells,
                grad_func=grad_func,
                is_grad_func_contain_y=False,
            )
            raw = read_dump_arrays(path)
            self.assertIn('Cell', raw)
            self.assertIn('Stress', raw)
            cell_dump = th.as_tensor(raw['Cell'][-1].copy())
            stress_dump = th.as_tensor(raw['Stress'][-1].copy())
            self.assertEqual(tuple(cell_dump.shape), (1, 3, 3))
            self.assertEqual(tuple(stress_dump.shape), (1, 3, 3))
            self.assertTrue(
                th.allclose(cell_dump, cells, atol=1e-5, rtol=1e-5)
            )
            self.assertTrue(
                th.allclose(stress_dump, th.zeros_like(cells), atol=1e-6, rtol=1e-6)
            )


class CudaConversionTest(unittest.TestCase):
    """CPU snapshots must be convertible while the optimiser lives on CUDA."""

    @unittest.skipUnless(th.cuda.is_available(), 'CUDA is required for this regression.')
    def test_print_conversion_accepts_cpu_snapshots_on_cuda(self):
        """The cached index tensors are moved to the snapshot device."""
        wrapper = _make_wrapper(device='cuda')
        X = _atomic_coordinates().to('cuda')
        cells = _triclinic_cell(1).to('cuda')
        joint_X = _initialize_wrapper(wrapper, X, cells)
        names = tuple(wrapper._opt.get_log_vars())
        cpu_joint_X = joint_X.detach().to('cpu')
        cpu_joint_grad = th.ones_like(cpu_joint_X)
        values = []
        for name in names:
            if name == 'X':
                values.append(cpu_joint_X)
            elif name == 'X_grad' or name == 'Force':
                values.append(cpu_joint_grad)
            else:
                values.append(th.zeros(1))
        converted = wrapper._convert_print_items(
            (None, 0, [False], 0.0, *values))
        self.assertEqual(
            tuple(converted[4 + names.index('X')].shape), (1, 3, 3))


if __name__ == '__main__':
    unittest.main()
