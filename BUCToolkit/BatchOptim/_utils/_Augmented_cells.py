"""Augmented coordinate/cell optimization wrapper.

Stress convention
-----------------
Cell matrices use row-vector lattice vectors, and ``V = det(cells)``. For a
symmetric infinitesimal strain ``eps`` applied at fixed fractional coordinates
as ``cells' = cells (I + eps)`` and ``X' = X (I + eps)``, the stress accepted by
``grad_func`` and reported as the ``Stress`` dump/log quantity is::

    sigma = -(1 / V) * dE / deps

The returned stress is a symmetric tensor with shape
``(n_structure, 3, 3)``. Positive values correspond to compression. Because the
strain is applied at fixed fractional coordinates, ``sigma`` must include both
the explicit cell-vector derivative and the affine Cartesian-coordinate
response of the atoms; it is not the cell derivative taken at fixed Cartesian
coordinates.
"""

from typing import Any, Callable, List, Dict, Sequence, Tuple, Literal
import inspect
import queue
import threading

import numpy as np
import torch as th
from torch import nn
from BUCToolkit.BatchOptim._BaseOpt import _BaseOpt, FLOAT_TYPE
from BUCToolkit.Bases.StdContainer import StdContainer
from BUCToolkit.utils.index_ops import index_reduce


class CellOpt:
    """
    The optimiser that contains both coords and cells.

    The wrapped optimiser (original _BaseOpt class) only sees a tensor `Z` and a response `func(Z)`: this class
    is a change of variables from the Cartesian coordinates and the cell vectors to
    `Z`, where every structure contributes 3N + 6 variables.

    The corresponding batch_updater/log/dumper are also wrapped with proper format.

    Note:
        `Cell` and `Stress` may be requested in `dump_quantities` / `log_quantities`.
        They are provided by this wrapper and always follow the native quantities.
        The stress convention is documented in the module docstring:
        ``sigma = -(1 / V) * dE / deps`` with ``cells' = cells (I + eps)`` and
        ``X' = X (I + eps)`` at fixed fractional coordinates.
    """
    _opt_cls = _BaseOpt

    #: Quantities provided by this wrapper, accepted by `dump_quantities`/`log_quantities`.
    EXTRA_QUANTITIES: Tuple[str, ...] = ('Cell', 'Stress')

    def __init__(
            self,
            iter_scheme: str,
            E_threshold: float = 1e-3,
            F_threshold: float = 0.05,
            Stress_threshold: float = 0.1,
            maxiter: int = 100,
            linesearch: Literal['Backtrack', 'B', 'Wolfe', 'W', 'MT', 'EXACT', 'None', 'N'] = 'Backtrack',
            linesearch_maxiter: int = 10,
            linesearch_thres: float = 0.02,
            linesearch_factor: float = 0.6,
            steplength: float = 0.5,
            use_bb: bool = True,
            output_file: str | None = None,
            device: str | th.device = 'cpu',
            verbose: int = 2,
            dump_quantities: Tuple[str, ...] | List[str] = ('Energy', 'X', 'Force', 'Cell', 'Stress'),
            log_quantities: Tuple[str, ...] | List[str] = (
                    'Energy', 'E_diff', 'F_eps', 'X', 'X_grad', 'Cell', 'Stress'),
    ):
        """
        A wrapper of _BaseOpt that replace the initialize/calc_EF/_init_check_y_grad.
        Arguments here have the same meaning of _BaseOpt.

        Args:
            Stress_threshold: threshold of the largest absolute stress component of each
                structure. The extra convergence gate requires both `F_threshold` and
                `Stress_threshold` to be satisfied.
            dump_quantities: in addition to the quantities of `_BaseOpt`, accepts `Cell`
                and `Stress`, which are provided by this wrapper.
            log_quantities: same extra names as `dump_quantities`.
        """
        # The extra quantities are provided by this wrapper, so the wrapped optimiser
        # only receives the native selection and keeps validating it by itself.
        _dump_selection = tuple(dump_quantities)
        _log_selection = tuple(log_quantities)
        self._should_dump_cell = 'Cell' in _dump_selection
        self._should_dump_stress = 'Stress' in _dump_selection
        self._should_log_cell = 'Cell' in _log_selection
        self._should_log_stress = 'Stress' in _log_selection
        native_dump_quantities = tuple(
            _name for _name in _dump_selection if _name not in self.EXTRA_QUANTITIES
        )
        native_log_quantities = tuple(
            _name for _name in _log_selection if _name not in self.EXTRA_QUANTITIES
        )
        for _kind, _selection, _native in (
                ('dump', _dump_selection, native_dump_quantities),
                ('log', _log_selection, native_log_quantities),
        ):
            if not any(_name in _selection for _name in self.EXTRA_QUANTITIES):
                continue
            if 'X' not in _native:
                raise ValueError(
                    f'`{_kind}_quantities` requests Cell/Stress but omits X, which is needed '
                    f'to recover them from the joint variables.'
                )
            if 'Stress' in _selection and not (
                    'X_grad' in _native or 'Force' in _native):
                raise ValueError(
                    f'`{_kind}_quantities` requests Stress but omits X_grad/Force, which is '
                    f'needed to recover it from the joint gradient.'
                )
        # The log conversion rewrites X_grad/Force starting from the joint X, so X must
        # travel in the same selection.
        if (
                ('X_grad' in native_log_quantities or 'Force' in native_log_quantities)
                and 'X' not in native_log_quantities
        ):
            raise ValueError(
                '`log_quantities` selects X_grad/Force but omits X, which is needed to '
                'recover the Cartesian quantities from the joint variables.'
            )
        object.__setattr__(
            self,
            "_opt",
            self._opt_cls(
                iter_scheme=iter_scheme,
                E_threshold=E_threshold,
                F_threshold=th.inf,  # Here to prohibit the joint variable grad check
                maxiter=maxiter,
                linesearch=linesearch,
                linesearch_maxiter=linesearch_maxiter,
                linesearch_thres=linesearch_thres,
                linesearch_factor=linesearch_factor,
                steplength=steplength,
                use_bb=use_bb,
                output_file=output_file,
                device=device,
                verbose=verbose,
                dump_quantities=native_dump_quantities,
                log_quantities=native_log_quantities
            )
        )
        self.Stress_threshold = Stress_threshold
        self.Cartesian_Force_threshold = F_threshold

        self.cell_indx = None
        self.coo_indx = None
        self.joint_batch_index = None
        self.joint_X = None
        self.joint_mask = None
        self.orig_batch_indices = None
        self.Q, self.Q_ex = None, None  # The rotators
        self.cell_vec_tensor: th.Tensor | None = None
        self.TRIL_INDEX = th.tensor([0, 3, 4, 6, 7, 8], device=self.device, dtype=th.int32)
        # element rows of the atoms only, parked by `set_system_info`
        self._atomic_numbers: List[List[int]] | None = None
        # atom -> structure map of the full batch (None for a regular batch)
        self._coo_batch_scatter: th.Tensor | None = None
        # batch updaters replaced by `run`: the outer one is called after the trailing
        # batch state has been updated
        self._orig_update_batch: Callable | None = None
        self._orig_line_search_update: Callable | None = None
        # Cartesian force maximum of the current step, filled by `_update_algo_batches`
        # and consumed by the log conversion
        self._force_eps: th.Tensor | None = None
        # cache of the last joint-point conversion, filled by the augmented objective
        self.__cache_Z: th.Tensor | None = None
        self.__cache_cell: th.Tensor | None = None
        self.__cache_X: th.Tensor | None = None
        self.__cache_std_cells: th.Tensor | None = None
        self.__cache_Q: th.Tensor | None = None
        self.__cache_coo_batch_scatter: th.Tensor | None = None
        self.__cache_cell_indx: th.Tensor | None = None
        self.__cache_coo_indx: th.Tensor | None = None

        # monkey patch to replace original obj methods
        object.__setattr__(self._opt, 'initialize', self.initialize)  # to avoid once OPT impl its own `__setattr__`
        object.__setattr__(self._opt, '_update_algo_batches', self._update_algo_batches)
        object.__setattr__(self._opt, '_do_async_dump', self._do_async_dump)
        object.__setattr__(self._opt, '_do_async_print', self._do_async_print)

    @classmethod
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if cls._opt_cls is not None:
            cls.__signature__ = inspect.signature(cls._opt_cls)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._opt, name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._opt, name, value)

    @staticmethod
    def _cell_transformer(
            X: th.Tensor,
            cells: th.Tensor,
            batch_scatter: th.Tensor | None,
    ):
        """
        Standardise the cell vectors by QR factorisation with positive diags of R.
        And apply the same transform to coordinates X.
        Args:
            X:
            cells:
            batch_scatter:

        Returns: std_cell_vec, std_frac_coo, Q, std_cell_vec_ex, Q_ex

        """
        n_batch = cells.shape[0]
        col_convention_cell = cells.mT
        Q, R = th.linalg.qr(col_convention_cell)
        # ensure all diag of R to be positive
        neg_diag_mask = th.diagonal(R, 0, -2, -1) < 0.  # (n_batch, 3)
        _sign = th.where(neg_diag_mask, -1., 1.)  # (n_batch, 3)
        R = R * _sign.unsqueeze(-1)
        Q = Q * _sign.unsqueeze(-2)
        std_cell_vec = R.mT  # (n_batch, 3, 3)  lower triangular
        # X: (1, sumN, 3) or (n_batch, n_atom, 3)
        if batch_scatter is not None:
            std_cell_vec_ex = std_cell_vec.index_select(0, batch_scatter)  # (sumN, 3, 3)
            Q_ex = Q.index_select(0, batch_scatter)  # (sumN, 3, 3)
            rotated_coo = th.einsum('bij, ijk -> bik', X, Q_ex)  # (1, sumN, 3) X (sumN, 3, 3) -> (1, sumN, 3)
            reformated_coo = rotated_coo[0].unsqueeze(1)  # (sumN, 1, 3)
            std_frac_coo = th.linalg.solve_triangular(
                std_cell_vec_ex, reformated_coo, upper=False, left=False
            ).squeeze(1).unsqueeze(0)  # (sumN, 1, 3) @ (sumN, 3, 3) -> (1, sumN, 3)
        else:
            rotated_coo = X @ Q  # (n_batch, n_atom, 3) @ (n_batch, 3, 3)
            std_frac_coo = th.linalg.solve_triangular(
                std_cell_vec, rotated_coo, upper=False, left=False
            )  # (n_batch, n_atom, 3) @ (n_batch, 3, 3) -> (n_batch, n_atom, 3)
            std_cell_vec_ex = std_cell_vec
            Q_ex = Q

        return std_cell_vec, std_frac_coo, Q, std_cell_vec_ex, Q_ex

    @staticmethod
    def _inv_cell_transform(
            std_frac_coo: th.Tensor,
            std_cell_vec: th.Tensor,
            std_cell_vec_ex: th.Tensor,
            Q: th.Tensor,
            Q_ex: th.Tensor,
            batch_scatter: th.Tensor | None,
    ):
        """
        Inverse transform to resume the original X, cells from the ones transformed by QR factorisation.
        Args:
            std_frac_coo:
            std_cell_vec:
            Q:
            batch_scatter:

        Returns: cell_vec, X

        """
        cell_vec = std_cell_vec @ Q.mT
        if batch_scatter is None:
            X = std_frac_coo @ std_cell_vec @ Q.mT
        else:
            # std_cell_vec: (n_batch, 3, 3); std_cell_vec_ex: (sumN, 3, 3)
            # std_frac_coo: (1, sumN, 3)
            # Q: (n_batch, 3, 3), Q_ex: (sumN, 3, 3)
            X = th.einsum("bij, ijk, iqk -> biq", std_frac_coo, std_cell_vec_ex, Q_ex)

        return cell_vec, X

    @staticmethod
    def _grad_transform(
            grad_coo: th.Tensor,
            stress: th.Tensor,
            cells: th.Tensor,  # (B, 3, 3)
            Q: th.Tensor,
            std_cell_vec: th.Tensor,  # R^T (B, 3, 3)
            batch_scatter: th.Tensor | None,
    ):
        """
        Transform the atomic forces and cell stresses to the grad of joint variables (coo, cell).

        The input ``stress`` follows the module-level convention
        ``sigma = -(1 / V) dE/deps`` with ``cells' = cells (I + eps)`` and
        ``X' = X (I + eps)`` at fixed fractional coordinates.

        Returns:
            grad_cell_vec, the lower triangular gradient with respect to the cell variables,
            and grad_frac_coo, the gradient with respect to the fractional coordinates.
        """
        # cell gradient, dE/dR^T = -V R^{-1} (Q^T sigma Q) with R = std_cell_vec^T
        volume = th.diagonal(std_cell_vec, dim1=-2, dim2=-1).prod(-1)  # (B, )
        QT_s_Q = Q.mT @ stress @ Q  # (B, 3, 3)
        grad_cell_vec = volume.reshape(-1, 1, 1) * th.linalg.solve_triangular(
            std_cell_vec.mT, QT_s_Q, upper=True
        ).neg_()  # (B, 3, 3)
        # coordinate gradient, dE/df = dE/dX A^T
        if batch_scatter is None:
            grad_frac_coo = grad_coo @ cells.mT  # (B, N, 3) @ (B, 3, 3)
        else:
            grad_frac_coo = th.einsum(
                'bij, ikj -> bik',
                grad_coo,
                cells.index_select(0, batch_scatter)  # (sumN, 3, 3)
            )  # (1, sumN, 3)

        return grad_cell_vec.tril(), grad_frac_coo

    def _cell_to_args(
            self,
            std_cell_vec: th.Tensor,
    ):
        """
        Transform the full b*3*3 triangular matrices to only 6-DOF b*2*3 flatten args
        Args:
            std_cell_vec:

        Returns:

        """
        _flat_cell = std_cell_vec.flatten(-2, -1)  # (B, 9)
        # select along the flattened matrix entries, keeping the structure dimension
        cell_args = _flat_cell[..., self.TRIL_INDEX].reshape(-1, 2, 3)  # choose the lower triangular parts

        return cell_args  # (B, 2, 3)

    def _args_to_cell(
            self,
            cell_args: th.Tensor,
    ):
        """
        Resume the full triangular matrices from 6-DOF args
        Args:
            cell_args:

        Returns:

        """
        cell_args = cell_args.reshape(-1, 6)  # (B, 6)
        std_cell_vec = cell_args.new_zeros((cell_args.shape[0], 3, 3))  # (B, 3, 3)
        # the six entries are the flattened lower triangular positions of `_cell_to_args`,
        # i.e. TRIL_INDEX = (0, 3, 4, 6, 7, 8) of the row major matrix
        std_cell_vec[:, 0, 0] = cell_args[:, 0]
        std_cell_vec[:, 1, 0] = cell_args[:, 1]
        std_cell_vec[:, 1, 1] = cell_args[:, 2]
        std_cell_vec[:, 2, 0] = cell_args[:, 3]
        std_cell_vec[:, 2, 1] = cell_args[:, 4]
        std_cell_vec[:, 2, 2] = cell_args[:, 5]

        return std_cell_vec


    def prepare_augment_cell(
            self,
            cells: th.Tensor,
            X: th.Tensor,
            atom_masks: th.Tensor,
            cell_mask: th.Tensor,
            batch_indices: None | List[int] | Tuple[int, ...] | th.Tensor = None,
    ) -> Tuple[th.Tensor, th.Tensor, List[int]|None]:
        """
        Prepare the augmented optimisation variables
        Args:
            X, atom_masks, cell_mask
        Returns:
            self.joint_X, self.joint_mask, self.joint_batch_index

        """
        # check vars
        (
            n_true_batch, batch_indices, batch_tensor, batch_scatter, batch_slice_indx
        ) = self._opt_cls.handle_batch_indices(
                batch_indices,
                X.shape[0],
                self.device
        )
        if batch_indices is not None and int(sum(batch_indices)) != int(X.shape[1]):
            raise ValueError(
                f'`batch_indices` sums to {int(sum(batch_indices))} atoms while `X` carries '
                f'{int(X.shape[1])} atoms. `batch_indices` must split the 2nd dimension of `X`.'
            )
        self._coo_batch_scatter = batch_scatter

        # transform cells and coo
        std_cell_vec, std_frac_coo, Q, std_cell_vec_ex, Q_ex = self._cell_transformer(X, cells, batch_scatter)
        self.Q, self.Q_ex = Q, Q_ex  # The rotators
        std_cell_args = self._cell_to_args(std_cell_vec)  # transform to lower trangular part with shape (B, 2, 3)
        std_cell_mask = self._cell_to_args(cell_mask)

        # initialise the joint variables
        self.orig_batch_indices = batch_indices
        _, n_atoms, n_dim = X.shape
        if batch_indices is None:
            self.joint_X = th.empty((self.n_batch, (n_atoms + 2), n_dim), device=X.device, dtype=X.dtype)
            self.joint_mask = th.empty((self.n_batch, (n_atoms + 2), n_dim), device=X.device, dtype=X.dtype)
            # build the index of cell variables
            self.coo_indx = th.arange(
                n_atoms, device=X.device, dtype=th.long
            )
            self.cell_indx = th.arange(
                n_atoms, n_atoms + 2, device=X.device, dtype=th.long
            )
            self.joint_batch_index = None
        else:
            self.joint_X = th.empty((1, 2 * self.n_batch + n_atoms, n_dim), device=X.device, dtype=X.dtype)
            self.joint_mask = th.empty((1, 2 * self.n_batch + n_atoms, n_dim), device=X.device, dtype=X.dtype)
            cell_indx_list = list()
            coo_indx_list = list()
            _old_ptr: int = 0
            for n_atm in batch_indices:
                coo_indx_list.extend(range(_old_ptr, _old_ptr + n_atm))
                cell_indx_list.extend([_old_ptr + n_atm, _old_ptr + n_atm + 1])
                _old_ptr += n_atm + 2
            self.joint_batch_index = [_ + 2 for _ in batch_indices]
            # build the index of cell variables
            self.cell_indx = th.tensor(
                cell_indx_list,
                device=X.device,
                dtype=th.int64
            )
            self.coo_indx = th.tensor(
                coo_indx_list,
                device=X.device,
                dtype=th.int64
            )
        # in an irregular batch the cell rows of the structures are concatenated in
        # structure order, so they are copied as one run of 2 rows per structure
        if batch_indices is None:
            joint_cell_args = std_cell_args
            joint_cell_mask = std_cell_mask
        else:
            joint_cell_args = std_cell_args.reshape(1, -1, 3)
            joint_cell_mask = std_cell_mask.reshape(1, -1, 3)
        # fill in
        self.joint_X.index_copy_(1, self.cell_indx, joint_cell_args)
        self.joint_X.index_copy_(1, self.coo_indx, std_frac_coo)
        self.joint_mask.index_copy_(1, self.cell_indx, joint_cell_mask)
        self.joint_mask.index_copy_(1, self.coo_indx, atom_masks)

        return self.joint_X, self.joint_mask, self.joint_batch_index


    def _joint_to_cell_frame(
            self,
            Z: th.Tensor,
            batch_tail: Tuple[th.Tensor | None, th.Tensor],
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor | None,
               th.Tensor, th.Tensor]:
        """
        Recover the standard cell and the Cartesian coordinates from the joint variables.

        Args:
            Z: the joint variables currently evaluated.
            batch_tail: the joint row counts of those structures (None for a regular
                batch) and their rotators, as carried by the objective arguments.

        Returns:
             std_cells, cell_vec, X, Q, coo_batch_scatter, cell_indx, coo_indx
            The standard cells, the cell vectors, the Cartesian coordinates, the rotators,
            the atom -> structure map (None for a regular batch), and the row indices of
            the cell and atom variables of the evaluated tensor.

        Note:
            The row layout is derived from the counts, so a shortened batch is decoded
            without any sync or extra state.
        """
        joint_counts, Q = batch_tail
        _device = Z.device
        Q = Q.to(_device)  # (n, 3, 3)
        if joint_counts is None:  # regular batch: every structure has the same width
            cell_indx = self.cell_indx.to(_device)  # (n, 2), the last two rows of each block
            coo_indx = self.coo_indx.to(_device)  # (N, )
            coo_batch_scatter = None
            Q_ex = Q
        else:
            # One block of joint_counts[i] rows per structure, of which the last two rows
            # are its cell variables; the split needs the counts only.
            _counts = joint_counts.to(_device)  # (n, )
            _n_frame = int(Q.shape[0])
            _rows = th.arange(int(Z.shape[1]), device=_device, dtype=th.int64)  # (rows, )
            _frame_of_row = th.repeat_interleave(
                th.arange(_n_frame, device=_device, dtype=th.int64), _counts, dim=0
            )  # (rows, ), structure index of every row
            _row_start = th.cumsum(_counts, 0) - _counts  # (n, ), first row of every block
            _offset = _rows - _row_start.index_select(0, _frame_of_row)  # (rows, ), offset in block
            _is_atom = _offset < (_counts - 2).index_select(0, _frame_of_row)  # (rows, )
            coo_indx = _rows[_is_atom]  # (sumN, )
            cell_indx = _rows[~_is_atom]  # (2n, )
            coo_batch_scatter = _frame_of_row[_is_atom]  # (sumN, )
            Q_ex = Q.index_select(0, coo_batch_scatter)  # (sumN, 3, 3)
        std_cells = self._args_to_cell(Z.index_select(1, cell_indx))  # (n, 3, 3) lower triangular
        frac_coo = Z.index_select(1, coo_indx)  # (B, N, 3) or (1, sumN, 3)
        if coo_batch_scatter is None:
            std_cells_ex = std_cells
        else:
            std_cells_ex = std_cells.index_select(0, coo_batch_scatter)  # (sumN, 3, 3)
        cell_vec, X = self._inv_cell_transform(
            frac_coo, std_cells, std_cells_ex, Q, Q_ex, coo_batch_scatter
        )

        return std_cells, cell_vec, X, Q, coo_batch_scatter, cell_indx, coo_indx

    def _joint_grad_to_cartesian(
            self,
            joint_grad: th.Tensor,
            cell_vec: th.Tensor,
    ) -> th.Tensor:
        """
        Convert the joint gradient into the Cartesian gradient of the atoms.

        Args:
            joint_grad: the gradient with respect to the joint variables.
            cell_vec: Tensor(n_structure, 3, 3), the cell vectors of that point.

        Returns:
            Tensor(n_structure, n_atom, 3) or (1, sumN, 3), the Cartesian gradient.

        Note:
            `dE/df = dE/dX A^T` for the fractional coordinates, so `dE/dX = dE/df A^{-T}`.
            The cached index tensors live on the optimiser device while the log/dump
            consumers pass CPU snapshots, so they are moved to the input device here.
        """
        # dE/dX = dE/df A^{-T}, i.e. X A^T = dE/df solved from the right
        _device = joint_grad.device
        grad_frac = joint_grad.index_select(1, self.coo_indx.to(_device))  # (B, N, 3) or (1, sumN, 3)
        if self._coo_batch_scatter is None:  # regular batch
            return th.linalg.solve_ex(cell_vec.mT, grad_frac, left=False)[0]  # (B, N, 3)
        else:
            cells_ex = cell_vec.index_select(
                0, self._coo_batch_scatter.to(cell_vec.device)
            )  # (sumN, 3, 3)
            return th.linalg.solve_ex(
                cells_ex.mT, grad_frac[0].unsqueeze(1), left=False
            )[0].squeeze(1).unsqueeze(0)  # (1, sumN, 3)

    def set_system_info(
            self,
            cell_vec: th.Tensor | np.ndarray | Sequence | None = None,
            atomic_numbers: List[List[str | int]] | None = None,
    ) -> None:
        """
        Register the cell vectors and the element metadata of a cell relaxation.

        Args:
            cell_vec: optional cell vectors with shape (n_structure, 3, 3).
            atomic_numbers: optional nested element symbols or atomic numbers.

        Returns:
            None.

        Note:
            The joint coordinates carry two extra cell rows per structure, so the atom
            count validation of the wrapped optimiser cannot see the atom-only rows.
            They are parked on this wrapper and restored in `initialize`, after that
            validation and before the dump header is built.
        """
        self._opt.set_system_info(cell_vec=cell_vec, atomic_numbers=atomic_numbers)
        self._atomic_numbers = self.atomic_numbers
        self.atomic_numbers = None

    def _update_algo_batches(
            self,
            select_indices: th.Tensor,
            select_indices_short: th.Tensor | None,
    ) -> None:
        """
        Refresh the extra quantities of the batch of one optimizer iteration.

        Args:
            select_indices: indices of the structures that were updated.
            select_indices_short: the same indices where the target function is defined.

        Returns:
            None.

        Note:
            The whole batch is read from the live state container, which keeps the two
            fixed-shape dump columns and the convergence gate independent of any
            shortened working batch, and costs no additional function evaluation.
        """
        type(self._opt)._update_algo_batches(self._opt, select_indices, select_indices_short)
        state = self._opt.s
        if state is None:
            return
        # thresholds of the Cartesian force and of the stress
        cell_vec, stress = self._recover_from_joint_state(state.X, state.X_grad)
        grad_X = self._joint_grad_to_cartesian(state.X_grad, cell_vec)
        if self._coo_batch_scatter is None:
            force_eps = th.amax(th.abs(grad_X), dim=(-2, -1))
        else:
            force_eps = index_reduce(
                th.max(th.abs(grad_X[0]), dim=-1).values,
                self._coo_batch_scatter,
                0,
                'amax',
                -1.,
                out_size=int(self._opt.n_true_batch),
            )
        # keep the Cartesian force maximum for the log consumer, which otherwise prints
        # the base loop's maximum over the joint gradient
        self._force_eps = force_eps.detach()
        stress_eps = th.amax(th.abs(stress), dim=(-2, -1))
        self._opt._extra_converge_mask = (
                (force_eps < self.Cartesian_Force_threshold) & (stress_eps < self.Stress_threshold)
        )

    def _full_batch_tail(self) -> Tuple[th.Tensor | None, th.Tensor]:
        """
        Build the batch state of the whole batch.

        Returns:
            The joint row counts (None for a regular batch) and the rotators.
        """
        return (
            None if self.joint_batch_index is None
            else th.as_tensor(self.joint_batch_index, device=self.device),
            self.Q,
        )

    def _update_batch(self, mask, func_args, func_kwargs, grad_func_args, grad_func_kwargs):
        """
        Update the argument bodies, then keep the trailing joint batch state.

        Args:
            mask: Boolean Tensor(n_structure,), selecting the retained samples.
            func_args: positional objective arguments, whose last entry is the batch state.
            func_kwargs: keyword objective arguments.
            grad_func_args: positional gradient arguments, whose last entry is the batch state.
            grad_func_kwargs: keyword gradient arguments.

        Returns:
            The updated objective and gradient arguments.

        Note:
            The delegated updater may rebuild the argument tuples, for example
            `PygBatchUpdater` returns ``(g_new,)``, so the trailing joint batch state is
            split off before delegation and appended back afterwards.
        """
        # Section: split the joint batch state from the argument bodies
        func_tail, grad_tail = func_args[-1], grad_func_args[-1]
        func_body, grad_body = tuple(func_args[:-1]), tuple(grad_func_args[:-1])
        # Section: hand the bodies to the updater replaced by `run`
        if self._orig_update_batch is not None:
            func_body, func_kwargs, grad_body, grad_func_kwargs = self._orig_update_batch(
                mask, func_body, func_kwargs, grad_body, grad_func_kwargs
            )
            func_body, grad_body = tuple(func_body), tuple(grad_body)
        # Section: restrict the joint batch state to the retained samples
        func_counts, func_rotators = func_tail
        grad_counts, grad_rotators = grad_tail
        func_tail = (None if func_counts is None else func_counts[mask], func_rotators[mask])
        grad_tail = (None if grad_counts is None else grad_counts[mask], grad_rotators[mask])
        return func_body + (func_tail,), func_kwargs, grad_body + (grad_tail,), grad_func_kwargs

    def _update_line_search_batch(
            self, mask, func_args, func_kwargs, grad_func_args, grad_func_kwargs):
        """
        Update the line-search argument bodies, then keep the trailing joint batch state.

        Args:
            mask: Boolean Tensor(n_structure,), selecting the settled samples.
            func_args: positional objective arguments, whose last entry is the batch state.
            func_kwargs: keyword objective arguments.
            grad_func_args: positional gradient arguments, whose last entry is the batch state.
            grad_func_kwargs: keyword gradient arguments.

        Returns:
            The updated objective and gradient arguments.

        Note:
            The delegated updater may rebuild the argument tuples, so the trailing joint
            batch state is split off before delegation and appended back afterwards.
        """
        # Section: split the joint batch state from the argument bodies
        func_tail, grad_tail = func_args[-1], grad_func_args[-1]
        func_body, grad_body = tuple(func_args[:-1]), tuple(grad_func_args[:-1])
        # Section: hand the bodies to the updater replaced by `run`
        if self._orig_line_search_update is not None:
            func_body, func_kwargs, grad_body, grad_func_kwargs = self._orig_line_search_update(
                mask, func_body, func_kwargs, grad_body, grad_func_kwargs
            )
            func_body, grad_body = tuple(func_body), tuple(grad_body)
        # Section: restrict the joint batch state to the retained samples
        func_counts, func_rotators = func_tail
        grad_counts, grad_rotators = grad_tail
        func_tail = (None if func_counts is None else func_counts[mask], func_rotators[mask])
        grad_tail = (None if grad_counts is None else grad_counts[mask], grad_rotators[mask])
        return func_body + (func_tail,), func_kwargs, grad_body + (grad_tail,), grad_func_kwargs

    def _recover_from_joint_state(
            self,
            joint_X: th.Tensor,
            joint_grad: th.Tensor,
    ) -> Tuple[th.Tensor, th.Tensor]:
        """
        Recover the cell vectors and the stress of a full joint state.

        Args:
            joint_X: the joint variables.
            joint_grad: the gradient with respect to the joint variables.

        Returns:
            The cell vectors and the stress. The stress follows the module-level
            convention ``sigma = -(1 / V) dE/deps`` with
            ``cells' = cells (I + eps)`` and ``X' = X (I + eps)`` at fixed
            fractional coordinates; it is symmetric and positive for compression.
        """
        _device = joint_X.device
        cell_indx = self.cell_indx.to(_device)
        rotators = self.Q.to(_device)
        std_cells = self._args_to_cell(joint_X.index_select(1, cell_indx))
        cell_vec = std_cells @ rotators.mT
        volume = th.diagonal(std_cells, dim1=-2, dim2=-1).prod(-1).reshape(-1, 1, 1)
        # dE/dR^T = -V R^-1 sigma_rot with R = std_cells^T. Only tril(dE/dR^T) is
        # optimised, while R @ tril(dE/dR^T) shares the lower triangle of the symmetric
        # -V sigma_rot; its upper triangle is the mirrored counterpart.
        grad_cells = self._args_to_cell(joint_grad.index_select(1, cell_indx))
        rot_grad = std_cells.mT @ grad_cells
        rot_grad = rot_grad.tril() + rot_grad.tril(-1).mT
        stress = rotators @ (-rot_grad / volume) @ rotators.mT

        return cell_vec, stress

    @staticmethod
    def _joint_grad_from_arrays(names: Tuple[str, ...], arrays: List[th.Tensor]) -> th.Tensor:
        """
        Read the joint gradient from a packed quantity tuple.

        Args:
            names: the quantity names, in payload order.
            arrays: the quantity values, in payload order.

        Returns:
            The gradient with respect to the joint variables.
        """
        if 'X_grad' in names:
            return arrays[names.index('X_grad')]
        return -arrays[names.index('Force')]

    def initialize(
            self,
            func: Callable,
            X: th.Tensor,
            grad_func: Callable,
            func_args: Tuple,
            func_kwargs: Dict,
            grad_func_args: Tuple,
            grad_func_kwargs: Dict,
            is_grad_func_contain_y: bool,
            require_grad: bool,
            atom_masks: th.Tensor,
            batch_indices: th.Tensor | None,
    ) -> None:

        # the first logged step has no Cartesian force maximum yet, so it keeps the
        # joint value reported by the base loop
        self._force_eps = None
        type(self._opt).initialize(
            self._opt,
            func=func,
            X=X,
            grad_func=grad_func,
            func_args=func_args,
            func_kwargs=func_kwargs,
            grad_func_args=grad_func_args,
            grad_func_kwargs=grad_func_kwargs,
            is_grad_func_contain_y=is_grad_func_contain_y,
            require_grad=require_grad,
            batch_indices=batch_indices,
            atom_masks=atom_masks,
        )

        # the atom-count validation of the base `run` is already done at this point
        self.atomic_numbers = self._atomic_numbers

        # The extra quantities are recovered by the asynchronous consumers from the
        # joint state, so their registered tensors only announce the column names and
        # shapes; they are never filled.
        _n_structure = int(self._opt.n_true_batch)
        self._cell_flag = th.zeros((_n_structure, 3, 3), device=X.device, dtype=X.dtype)
        self._stress_flag = th.zeros((_n_structure, 3, 3), device=X.device, dtype=X.dtype)
        extra_dump_vars: Dict[str, th.Tensor] = dict()
        extra_log_vars: Dict[str, th.Tensor] = dict()
        if self._should_dump_cell:
            extra_dump_vars['Cell'] = self._cell_flag
        if self._should_dump_stress:
            extra_dump_vars['Stress'] = self._stress_flag
        if self._should_log_cell:
            extra_log_vars['Cell'] = self._cell_flag
        if self._should_log_stress:
            extra_log_vars['Stress'] = self._stress_flag
        if len(extra_dump_vars) > 0:
            self._opt.register_extra_dump_vars(**extra_dump_vars)
        if len(extra_log_vars) > 0:
            self._opt.register_extra_print_vars(**extra_log_vars)
        # the transfer buffers take their shapes from the live state container
        state: StdContainer | None = self._opt.s
        if state is not None:
            if self._should_dump_cell or self._should_log_cell:
                state.Cell = self._cell_flag
            if self._should_dump_stress or self._should_log_stress:
                state.Stress = self._stress_flag

    def make_aug_cell_func(
            self,
            func: Callable,
    ) -> Callable:
        """Wrap an energy function of Cartesian coordinates and cell vectors.

        Args:
            func: Callable with signature ``func(X, cells, *args, **kwargs)``
                returning per-structure energies.

        Returns:
            Callable accepting the joint variables ``Z`` and the trailing
            batch state as the last positional argument.
        """
        def _cell_func(
                Z: th.Tensor,
                *args,
                **kwargs,
        ):
            """Evaluate the original objective at the decoded physical state.

            Args:
                Z: Joint coordinate/cell variables.
                *args: Objective arguments followed by the batch state.
                **kwargs: Objective keyword arguments.

            Returns:
                The per-structure energies returned by ``func``.
            """
            body, batch_tail = args[:-1], args[-1]
            std_cells, cell_vec, X, Q, coo_batch_scatter, cell_indx, coo_indx = (
                self._joint_to_cell_frame(Z, batch_tail))
            self.__cache_Z = Z
            self.__cache_cell = cell_vec
            self.__cache_X = X
            self.__cache_std_cells = std_cells
            self.__cache_Q = Q
            self.__cache_coo_batch_scatter = coo_batch_scatter
            self.__cache_cell_indx = cell_indx
            self.__cache_coo_indx = coo_indx
            y = func(X, cell_vec, *body, **kwargs)

            return y

        return _cell_func

    def make_aug_cell_grad_func(
            self,
            grad_func: Callable,
    ) -> Callable:
        """Wrap a Cartesian-gradient/stress function into the joint gradient.

        Args:
            grad_func: Callable with signature ``grad_func(X, cells, *args,
                **kwargs)`` returning ``(Cartesian gradient, stress)``.

        Returns:
            Callable accepting the joint variables ``Z`` and the trailing
            batch state as the last positional argument.
        """
        def _cell_grad_func(
                Z: th.Tensor,
                *args,
                **kwargs,
        ):
            """Convert the original gradient and stress to the joint layout.

            Args:
                Z: Joint coordinate/cell variables.
                *args: Gradient arguments followed by the batch state.
                **kwargs: Gradient keyword arguments.

            Returns:
                The gradient with respect to the joint variables ``Z``.
            """
            body, batch_tail = args[:-1], args[-1]
            if Z is self.__cache_Z:
                X = self.__cache_X
                cell_vec = self.__cache_cell
                std_cells = self.__cache_std_cells
                Q = self.__cache_Q
                coo_batch_scatter = self.__cache_coo_batch_scatter
                cell_indx = self.__cache_cell_indx
                coo_indx = self.__cache_coo_indx
                self.__cache_Z = None
                self.__cache_cell = None
                self.__cache_X = None
                self.__cache_std_cells = None
                self.__cache_Q = None
                self.__cache_coo_batch_scatter = None
                self.__cache_cell_indx = None
                self.__cache_coo_indx = None
            else:
                std_cells, cell_vec, X, Q, coo_batch_scatter, cell_indx, coo_indx = (
                    self._joint_to_cell_frame(Z, batch_tail))

            grad_coo, grad_cell = grad_func(X, cell_vec, *body, **kwargs)
            grad_cell_vec, grad_frac_coo = self._grad_transform(
                grad_coo,
                grad_cell,
                cell_vec,
                Q,
                std_cells,
                coo_batch_scatter
            )
            # make dZ on the layout of the evaluated tensor
            joint_cell_args = self._cell_to_args(grad_cell_vec)
            if coo_batch_scatter is not None:
                joint_cell_args = joint_cell_args.reshape(1, -1, 3)
            joint_grad = th.zeros_like(Z)
            joint_grad.index_copy_(1, cell_indx, joint_cell_args)
            joint_grad.index_copy_(1, coo_indx, grad_frac_coo)

            return joint_grad

        return _cell_grad_func


    def run(
            self,
            func: Any | nn.Module,
            X: th.Tensor,
            cell_vectors: th.Tensor | None = None,
            grad_func: Any | nn.Module = None,
            func_args: Tuple[Any] = tuple(),
            func_kwargs: Dict | None = None,
            grad_func_args: Tuple[Any] = tuple(),
            grad_func_kwargs: Dict | None = None,
            is_grad_func_contain_y: bool = True,
            require_grad: bool = False,
            output_grad: bool = False,
            fixed_atom_tensor: th.Tensor | None = None,
            fixed_cell_tensor: th.Tensor | None = None,
            batch_indices: None | List[int] | Tuple[int, ...] | th.Tensor = None,
    ) -> Tuple[th.Tensor, th.Tensor] | Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Run the Optimization Algorithm.

        Call :meth:`set_system_info` before this method to include validated
        cell vectors and element metadata in the dump header group.

        **Note**: The signature of the `func` and `grad_func` should be:
            func(X, cells, *func_args, **func_kwargs) -> th.Tensor and

            grad_func(X, cells, *grad_func_args, **grad_func_kwargs) -> Tuple[th.Tensor, th.Tensor] # grad, stress

            or

            grad_func(X, cells, y, *grad_func_args, **grad_func_kwargs) -> Tuple[th.Tensor, th.Tensor]
            if is_grad_func_contain_y == True.

        Note:
            The optimisation runs on the joint variables of the coordinates and the cell,
            so the Cartesian coordinates enter the loop with the precision selected by
            `BT_FLOAT_TYPE`, following the contract of the wrapped optimiser. The
            optimised cell vectors are available from `self.cell_vec_tensor` or from the
            `Cell` column of the dump.

        Note:
            Stress convention: with ``V = det(cells)``, a symmetric infinitesimal
            strain ``eps`` at fixed fractional coordinates transforms
            ``cells' = cells (I + eps)`` and ``X' = X (I + eps)``. The stress returned
            by ``grad_func`` and reported as the ``Stress`` dump/log quantity is
            ``sigma = -(1 / V) dE/deps`` (symmetric, positive for compression). It is
            the total strain derivative at fixed fractional coordinates, so it must
            include the affine Cartesian-coordinate response of the atoms, not only
            the cell-vector derivative at fixed Cartesian coordinates.

        Args:
            func: the main function of instantiated torch.nn.Module class.
            X: Tensor[n_batch, n_atom, 3], the atom coordinates that input to func.
            cell_vectors: Tensor[n_batch, 3, 3], the cell vectors of each sample. One can also use `set_system_info` to set it.
                Here passing tensor values will overwrite the value set by the `set_system_info`.
            grad_func: user-defined function that returns the func's Cartesian gradient
                and the cell stress at X. The stress convention is given in the Note
                below. It must be given explicitly; the autograd fallback is rejected
                because it cannot distinguish a lattice-fixed Cartesian gradient from
                the total derivative of the joint variables.
            func_args: optional, other input of func.
            func_kwargs: optional, other input of func.
            grad_func_args: optional, other input of grad_func.
            grad_func_kwargs: optional, other input of grad_func.
            is_grad_func_contain_y: bool, if True, grad_func contains output of func followed by X
                i.e., grad = grad_func(X, y, *grad_func_args, **grad_func_kwargs), else grad = grad_func(X, *grad_func_args, **grad_func_kwargs)
            require_grad: bool, if True, autograd will be turned on for func(X, *func_args, **func_kwargs) calculation.
            output_grad: bool, whether output gradient of last step.
            fixed_atom_tensor: Optional[th.Tensor], the indices of X that fixed.
            fixed_cell_tensor: Optional[th.Tensor], the indices of Cells that fixed.
            batch_indices: Sequence | th.Tensor | np.ndarray | None, the split points for given X, Element_list & V_init, must be 1D integer array_like.
                the format of batch_indices is the same as `split_size_or_sections` in torch.split:
                batch_indices = (n1, n2, ..., nN) will split X, Element_list & V_init into N parts, and ith parts has ni atoms. sum(n1, ..., nN) = X.shape[1]

        Returns:
            min func: Tensor(n_batch, ), the minimum of func.
            argmin func: Tensor(X.shape), the Cartesian coordinates of the minimum.
            grad of argmin func: Tensor(X.shape), only output when `output_grad` == True. The Cartesian gradient corresponding to the minimum.
        """
        # Section: gradient contract. The autograd fallback of the wrapped optimiser
        # cannot tell whether the returned tensor is the derivative at a fixed Cartesian
        # lattice or the total derivative of the joint variables, so it is rejected rather
        # than risking a silent convention error.
        if grad_func is None:
            raise ValueError(
                '`grad_func` must be given explicitly: the autograd fallback cannot '
                'distinguish a lattice-fixed Cartesian gradient from the total derivative '
                'of the joint variables, so it is rejected to avoid a silent error.'
            )
        # Section: input checks. The dtype contract of the wrapped optimiser keeps the
        # standard frame, the joint buffers and the optimised tensor in one precision.
        X = X.to(device=self.device, dtype=FLOAT_TYPE)
        # `cell_vectors` wins over the retained metadata
        if cell_vectors is not None:
            cell_source = cell_vectors
            self._opt.cell_vec = cell_vectors.numpy(force=True)  # synchronize the original obj attr
        else:
            cell_source = self.cell_vec
        if cell_source is None:
            raise RuntimeError(
                f"No cell vector is inputted. Cell vectors can be either passed at `run` "
                f"or explicitly set by calling `set_system_info`. "
                f"The passed args of `run` will overwrite the attr. set by `set_system_info`."
            )
        try:
            self.cell_vec_tensor = th.as_tensor(
                cell_source, device=self.device, dtype=X.dtype
            ).detach().clone()
        except Exception as e:
            raise RuntimeError(f"Failed to try converting cell vector to tensor: {e}") from e
        #   check validation of the cell vectors
        n_batch = len(batch_indices) if batch_indices is not None else X.shape[0]
        if self.cell_vec_tensor.shape != (n_batch, 3, 3):
            raise ValueError(
                f"The cell_vec tensor must be of shape ({n_batch}, 3, 3), but got {self.cell_vec_tensor.shape}"
            )
        is_all_finite = bool(th.all(th.isfinite(self.cell_vec_tensor)).item())
        if not is_all_finite:
            raise ValueError('`cell_vec` must contain only finite values.')
        vol = th.abs(th.linalg.det(self.cell_vec_tensor))
        has_degenerated_cell = bool(th.any(vol < 1.e-2).item())
        if has_degenerated_cell:
            raise ValueError(
                f'Detached nearly degenerated cell vector. Volumes are {vol.numpy(force=True)}. '
                f'Please check the input cell vector!'
            )
        # Section: masks. Zero freezes an atom or a cell entry.
        if fixed_cell_tensor is None:
            fixed_cell_tensor = th.ones_like(self.cell_vec_tensor)
        if fixed_cell_tensor.ndim == 2:
            fixed_cell_tensor = fixed_cell_tensor.unsqueeze(0)
        elif fixed_cell_tensor.ndim != 3:
            raise ValueError(f"`cell_mask` should be 2 or 3 dimensional but got {fixed_cell_tensor.ndim}")
        try:
            fixed_cell_tensor, cells = th.broadcast_tensors(fixed_cell_tensor, self.cell_vec_tensor)
        except Exception as e:
            raise ValueError(f"Invalid cell_mask shape {fixed_cell_tensor.shape}. ")
        fixed_atom_tensor = self._opt_cls.handle_motion_mask(X, fixed_atom_tensor)
        self.n_batch = len(batch_indices) if batch_indices is not None else X.shape[0]

        # Section: joint variables and batch state. `prepare_augment_cell` builds the
        # untransformed joint tensor, which `initialize` then reformats.
        self.joint_X, self.joint_mask, self.joint_batch_index = self.prepare_augment_cell(
            cells,
            X,
            fixed_atom_tensor,
            fixed_cell_tensor,
            batch_indices
        )
        # Section: objective arguments. The batch state travels as the last positional
        # argument: the structure row counts and their rotators. The batch updaters keep
        # it in step with every shortening of the batch.
        joint_batch_tail = self._full_batch_tail()
        # a previous run restored the atom-only rows onto the wrapped optimiser, whose
        # joint coordinates carry two extra cell rows; park them again so the base
        # atom-count validation of this run sees None
        if self.atomic_numbers is not None:
            self._atomic_numbers = self.atomic_numbers
            self.atomic_numbers = None
        self._orig_update_batch = self._opt._update_batch
        self._orig_line_search_update = self._opt._line_search._update_batch
        self._opt.set_batch_updater(
            method=self._update_batch,
            line_search_method=self._update_line_search_batch,
        )
        # Section: optimisation
        aug_func = self.make_aug_cell_func(func)
        aug_grad_func = self.make_aug_cell_grad_func(grad_func)

        try:
            _results = type(self._opt).run(
                self._opt,
                aug_func,
                self.joint_X,
                aug_grad_func,
                tuple(func_args) + (joint_batch_tail,),
                func_kwargs,
                tuple(grad_func_args) + (joint_batch_tail,),
                grad_func_kwargs,
                is_grad_func_contain_y=is_grad_func_contain_y,
                require_grad=require_grad,
                output_grad=output_grad,
                fixed_atom_tensor=self.joint_mask,
                batch_indices=self.joint_batch_index,
            )
        finally:
            # restore the delegated updaters, otherwise a later run would capture this
            # wrapper as its own delegate and recurse
            self._opt.set_batch_updater(
                method=self._orig_update_batch,
                line_search_method=self._orig_line_search_update,
            )
            self._orig_update_batch = None
            self._orig_line_search_update = None

        # Section: result recovery. The returned state always spans the whole batch.
        if output_grad:
            energies, joint_X, joint_grad = _results
        else:
            energies, joint_X = _results
            joint_grad = None
        _, cell_vec, X_out, _, _, _, _ = self._joint_to_cell_frame(
            joint_X, joint_batch_tail)
        self.cell_vec_tensor = cell_vec.detach().clone()
        results: List[th.Tensor] = [energies, X_out]
        if joint_grad is not None:
            results.append(self._joint_grad_to_cartesian(joint_grad, cell_vec))

        return tuple(results)

    def _do_async_dump(self, dump_queue: queue.Queue) -> None:
        """
        Recover the extra quantities and forward the stream to the wrapped consumer.

        Args:
            dump_queue: the queue written by the optimizer loop.

        Returns:
            None.

        Note:
            The wrapped consumer runs unchanged in a helper thread, so writing, the
            completion event and the back pressure are untouched. A conversion failure is
            logged and the raw item is forwarded, so the completion event is still set.
        """
        # Section: forward a converted stream to the wrapped consumer, which keeps its
        # writing, completion event and back pressure unchanged
        converted: queue.Queue = queue.Queue(maxsize=dump_queue.maxsize)
        consumer = threading.Thread(
            target=type(self._opt)._do_async_dump, args=(self._opt, converted), daemon=True)
        consumer.start()
        while True:
            items = dump_queue.get()
            if items is None:
                converted.put(None)
                break
            try:
                items = self._convert_dump_items(items)
            except Exception as error:
                self._opt.logger.error(
                    f'Failed to recover the dump quantities: {error}')
            converted.put(items)
        consumer.join()

    def _convert_dump_items(self, items: Tuple) -> Tuple:
        """
        Fill the cell and stress entries of a dump item.

        Args:
            items: `(dumper, sync_event, *arrays)` in `get_dump_vars` order.

        Returns:
            The item with the extra quantities recovered from the joint state.
        """
        dumper, sync, arrays = items[0], items[1], list(items[2:])
        if sync is not None:
            sync.synchronize()  # the CPU buffers are only valid after the copy event
        # Section: recover the extra quantities from the joint state of that step
        if self._should_dump_cell or self._should_dump_stress:
            names = tuple(self._opt.get_dump_vars())
            joint_X = arrays[names.index('X')]
            if self._should_dump_stress:
                joint_grad = self._joint_grad_from_arrays(names, arrays)
                cell_vec, stress = self._recover_from_joint_state(joint_X, joint_grad)
            else:
                # a Cell-only dump needs the cell vectors, not the joint gradient
                cell_vec = self._joint_to_cell_frame(
                    joint_X, self._full_batch_tail())[1]
            if self._should_dump_cell:
                arrays[names.index('Cell')] = cell_vec
            if self._should_dump_stress:
                arrays[names.index('Stress')] = stress
        return (dumper, None, *arrays)

    def _do_async_print(self, print_queue: queue.Queue) -> None:
        """
        Recover the extra quantities and forward the stream to the wrapped consumer.

        Args:
            print_queue: the queue written by the optimizer loop.

        Returns:
            None.

        Note:
            The wrapped consumer runs unchanged in a helper thread. A conversion failure
            is logged and the raw item is forwarded, so the completion event is still set.
        """
        # Section: forward a converted stream to the wrapped consumer, which keeps its
        # formatting, completion event and back pressure unchanged
        converted: queue.Queue = queue.Queue(maxsize=print_queue.maxsize)
        consumer = threading.Thread(
            target=type(self._opt)._do_async_print, args=(self._opt, converted), daemon=True)
        consumer.start()
        while True:
            items = print_queue.get()
            if items is None:
                converted.put(None)
                break
            try:
                items = self._convert_print_items(items)
            except Exception as error:
                self._opt.logger.error(
                    f'Failed to recover the printed quantities: {error}')
            converted.put(items)
        consumer.join()

    def _convert_print_items(self, items: Tuple) -> Tuple:
        """
        Replace the joint quantities of a log item by the physical ones.

        Args:
            items: `(sync_event, iteration, convergence, step_time, *values)` in
                `get_log_vars` order.

        Returns:
            The item with the Cartesian coordinates and forces, and the recovered cell
            and stress.
        """
        sync, iteration, convergence, step_time = items[0], items[1], items[2], items[3]
        values = list(items[4:])
        if sync is not None:
            sync.synchronize()  # the CPU buffers are only valid after the copy event
        # Section: replace the joint quantities by the physical ones
        names = tuple(self._opt.get_log_vars())
        has_x = 'X' in names
        has_grad = ('X_grad' in names) or ('Force' in names)
        if has_x or has_grad or self._should_log_cell or self._should_log_stress:
            joint_X = values[names.index('X')]
            _, cell_vec, X, _, _, _, _ = self._joint_to_cell_frame(
                joint_X, self._full_batch_tail())
        if has_x:
            values[names.index('X')] = X
        if has_grad:
            joint_grad = self._joint_grad_from_arrays(names, values)
            grad_X = self._joint_grad_to_cartesian(joint_grad, cell_vec)
            if 'X_grad' in names:
                # the consumer negates this entry when it prints the forces
                values[names.index('X_grad')] = grad_X
            if 'Force' in names:
                values[names.index('Force')] = -grad_X
        if self._should_log_cell:
            values[names.index('Cell')] = cell_vec
        if self._should_log_stress:
            _, stress = self._recover_from_joint_state(joint_X, joint_grad)
            values[names.index('Stress')] = stress
        if 'F_eps' in names and self._force_eps is not None:
            # the base loop reports the maximum over the joint gradient; substitute the
            # Cartesian force maximum saved by `_update_algo_batches`
            values[names.index('F_eps')] = self._force_eps.to('cpu')
        return (None, iteration, convergence, step_time, *values)
