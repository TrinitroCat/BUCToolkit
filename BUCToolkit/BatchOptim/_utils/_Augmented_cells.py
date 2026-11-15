"""


"""

from typing import Any, Callable, List, Dict, Tuple, Literal
import inspect

import numpy as np
import torch as th
from torch import nn
from BUCToolkit.BatchOptim._BaseOpt import _BaseOpt
from BUCToolkit.Bases.StdContainer import StdContainer


class CellOpt:
    """
    The optimiser that contains both coords and cells
    """
    _opt_cls = _BaseOpt

    def __init__(
            self,
            iter_scheme: str,
            E_threshold: float = 1e-3,
            F_threshold: float = 0.05,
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
            _hold_samples: bool = False,
            dump_quantities: Tuple[str, ...] | List[str] = ('Energy', 'X', 'Force'),
            log_quantities: Tuple[str, ...] | List[str] = ('Energy', 'E_diff', 'F_eps', 'X', 'X_grad'),
    ):
        """
        A wrapper of _BaseOpt that replace the initialize/calc_EF/_init_check_y_grad.
        Arguments here have the same meaning of _BaseOpt.
        """

        object.__setattr__(
            self, 
            "_opt", 
            self._opt_cls(
                iter_scheme,
                E_threshold,
                F_threshold,
                maxiter,
                linesearch,
                linesearch_maxiter,
                linesearch_thres,
                linesearch_factor,
                steplength,
                use_bb,
                output_file,
                device,
                verbose,
                _hold_samples=False,
                dump_quantities=dump_quantities,
                log_quantities=log_quantities
            )
        )

        self.cell_indx = None
        self.coo_indx = None
        self.joint_batch_index = None
        self.joint_X = None
        self.joint_mask = None
        self.joint_grad: th.Tensor | None = None
        self.orig_batch_indices = None
        self.Q, self.Q_ex = None, None  # The rotators
        self.cell_vec_tensor: th.Tensor | None = None
        self.TRIL_INDEX = th.tensor([0, 3, 4, 6, 7, 8], device=self.device, dtype=th.int32)

        # monkey patch to replace original obj methods
        object.__setattr__(self._opt, 'initialize', self.initialize)  # to avoid once OPT impl its own `__setattr__`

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
        Transform the atomic forces and cell stresses to the grad of joint variables (coo, cell)
        Returns:
            grad_cell_vec.tril(-1), grad_frac_coo
        """
        volume = th.diagonal(std_cell_vec, dim1=-2, dim2=-1).prod(-1)  # (B, )
        QT_s_Q = Q.mT @ stress @ Q
        grad_cell_vec = volume.reshape(-1, 1, 1) * th.linalg.solve_triangular(
            std_cell_vec.mT, QT_s_Q, upper=True
        ).neg_()  # (B, 3, 3)
        if batch_scatter is None:
            # grad: (B, N, 3)
            # stress: (B, 3, 3),
            grad_frac_coo = grad_coo @ cells.mT
        else:
            # grad: (1, sumN, 3)
            # stress: (B, 3, 3),
            # Q: (1, sumN, 3)
            grad_frac_coo = th.einsum(
                'bij, ikj -> bik',
                grad_coo,
                cells.index_select(0, batch_scatter)
            )  # (sumN, 3, 3)

        return grad_cell_vec.tril(-1), grad_frac_coo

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
        cell_args = _flat_cell[self.TRIL_INDEX].reshape(-1, 2, 3)  # choose the lower triangular parts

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
        cell_args = cell_args.reshape(-1, 6)
        self.ORIG_CELL_FRAME[:, 0, 0] = cell_args[:, 0]
        self.ORIG_CELL_FRAME[:, 1, 0] = cell_args[:, 1]
        self.ORIG_CELL_FRAME[:, 1, 1] = cell_args[:, 2]
        self.ORIG_CELL_FRAME[:, 2, 0] = cell_args[:, 3]
        self.ORIG_CELL_FRAME[:, 2, 1] = cell_args[:, 4]
        self.ORIG_CELL_FRAME[:, 2, 2] = cell_args[:, 5]

        return self.ORIG_CELL_FRAME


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
        # fill in
        self.joint_X.index_copy_(1, self.cell_indx, std_cell_args)
        self.joint_X.index_copy_(1, self.coo_indx, std_frac_coo)
        self.joint_grad = th.zeros_like(self.joint_X)
        self.joint_mask.index_copy_(1, self.cell_indx, std_cell_mask)
        self.joint_mask.index_copy_(1, self.coo_indx, atom_masks)

        return self.joint_X, self.joint_mask, self.joint_batch_index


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

        # handle the energy and forces buffer of pure external potentials
        self._cell_vec_buf = self.cell_vec_tensor
        self._opt.register_extra_dump_vars(
            ExternalEnergy=self._cell_vec_buf,
        )
        self._opt.register_extra_print_vars(
            ExternalEnergy=self._cell_vec_buf,
        )

    def make_aug_cell_func(
            self,
            func: Callable,
    ):
        """

        Args:
            func: the original func

        Returns:

        """
        def _cell_func(
                Z: th.Tensor,
                *args,
                **kwargs,
        ):
            """

            Args:
                Z: the joint variables
                *args:
                **kwargs:

            Returns:

            """
            tril_cells = Z.index_select(1, self.cell_indx)
            std_cells = self._args_to_cell(tril_cells)
            std_cells_ex = std_cells.index_select(0, self._opt.batch_scatter)
            frac_coo = Z.index_select(1, self.coo_indx)
            cell_vec, X = self._inv_cell_transform(
                frac_coo,
                std_cells,
                std_cells_ex,
                self.Q,
                self.Q_ex,
                self._opt.batch_scatter
            )
            self.__cache_Z = Z
            self.__cache_cell = cell_vec
            self.__cache_X = X
            self.__cache_std_cells = std_cells
            y = func(X, cell_vec, *args, **kwargs)

            return y

        return _cell_func

    def make_aug_cell_grad_func(
            self,
            grad_func: Callable,
    ):
        def _cell_grad_func(
                Z: th.Tensor,
                *args,
                **kwargs,
        ):
            """

            Args:
                Z: the joint variables
                *args:
                **kwargs:

            Returns:

            """
            if Z is self.__cache_Z:
                X = self.__cache_X
                cell_vec = self.__cache_cell_vec
                std_cells = self.__cache_std_cells
                self.__cache_Z = None
                self.__cache_cell = None
                self.__cache_X = None
                self.__cache_std_cells = None
            else:
                tril_cells = Z.index_select(1, self.cell_indx)
                std_cells = self._args_to_cell(tril_cells)
                std_cells_ex = std_cells.index_select(0, self._opt.batch_scatter)
                frac_coo = Z.index_select(1, self.coo_indx)
                cell_vec, X = self._inv_cell_transform(
                    frac_coo,
                    std_cells,
                    std_cells_ex,
                    self.Q,
                    self.Q_ex,
                    self._opt.batch_scatter
                )

            grad_coo, grad_cell = grad_func(X, cell_vec, *args, **kwargs)
            grad_cell_vec, grad_frac_coo = self._grad_transform(
                grad_coo,
                grad_cell,
                cell_vec,
                self.Q,
                std_cells,
                self._opt.batch_scatter
            )
            # make dZ
            g_args = self._cell_to_args(grad_cell_vec)
            self.joint_grad.index_copy_(1, self.cell_indx, g_args)
            self.joint_grad.index_copy_(1, self.coo_indx, grad_frac_coo)

            return self.joint_grad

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

        if grad_func is None, it will be set to:
            grad, stress = th.autograd.grad(func(X, cells, ...), (X, cells)).

        Args:
            func: the main function of instantiated torch.nn.Module class.
            X: Tensor[n_batch, n_atom, 3], the atom coordinates that input to func.
            cell_vectors: Tensor[n_batch, 3, 3], the cell vectors of each sample. One can also use `set_system_info` to set it.
                Here passing tensor values will overwrite the value set by the `set_system_info`.
            grad_func: user-defined function that grad_func(X, ...) returns the func's gradient at X. if None, grad_func(X, ...) = th.autograd.grad(func(X, ...), X).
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
            argmin func: Tensor(X.shape), the X corresponds to min func.
            grad of argmin func: Tensor(X.shape), only output when `output_grad` == True. The gradient of X corresponding to minimum.
        """
        # initialise the cell vectors
        if cell_vectors is not None: self._opt.cell_vec = cell_vectors
        if self.cell_vec is None:
            raise RuntimeError(
                f"No cell vector is inputted. Cell vectors can be either passed at `run` "
                f"or explicitly set by calling `set_system_info`. "
                f"The passed args of `run` will overwrite the attr. set by `set_system_info`."
            )
        elif not isinstance(self.cell_vec, th.Tensor):
            try:
                self.cell_vec_tensor = th.as_tensor(self.cell_vec).to(device=self.device, dtype=X.dtype)
            except Exception as e:
                raise RuntimeError(f"Failed to try converting cell vector to tensor: {e}")
        else:
            self.cell_vec_tensor = self.cell_vec.detach().clone().to(device=self.device, dtype=X.dtype)
        #   check validation of the cell vectors
        n_batch = len(batch_indices) if batch_indices is not None else X.shape[0]
        if self.cell_vec_tensor.shape != (n_batch, 3, 3):
            raise ValueError(
                f"The cell_vec tensor must be of shape ({n_batch}, 3, 3), but got {self.cell_vec_tensor.shape}"
            )
        if not th.all(th.isfinite(self.cell_vec_tensor)):
            raise ValueError('`cell_vec` must contain only finite values.')
        vol = th.abs(th.linalg.det(self.cell_vec_tensor))
        if th.any(vol < 1.e-2):
            raise ValueError(
                f'Detached nearly degenerated cell vector. Volumes are {vol.numpy(force=True)}. '
                f'Please check the input cell vector!'
            )
        self.ORIG_CELL_FRAME = th.zeros_like(self.cell_vec_tensor)  # the framework to reuse

        # handle the cell mask
        if fixed_cell_tensor is None:
            fixed_cell_tensor = th.ones_like(self.cell_vec_tensor)
        if fixed_cell_tensor.ndim == 2:
            fixed_cell_tensor = fixed_cell_tensor.unsqueeze(-1)
        elif fixed_cell_tensor.ndim != 3:
            raise ValueError(f"`cell_mask` should be 2 or 3 dimensional but got {fixed_cell_tensor.ndim}")
        try:
            fixed_cell_tensor, cells = th.broadcast_tensors(fixed_cell_tensor, self.cell_vec_tensor)
        except Exception as e:
            raise ValueError(f"Invalid cell_mask shape {fixed_cell_tensor.shape}. ")
        # handle the coo mask
        fixed_atom_tensor = self._opt_cls.handle_motion_mask(X, fixed_atom_tensor)
        self.n_batch = len(batch_indices) if batch_indices is not None else X.shape[0]

        # Here is the untransformed data. self.initialize would re-format the joint_X
        self.joint_X, self.joint_mask, self.joint_batch_index = self.prepare_augment_cell(
            cells,
            X,
            fixed_atom_tensor,
            fixed_cell_tensor,
            batch_indices
        )
        aug_func = self.make_aug_cell_func(func)
        aug_grad_func = self.make_aug_grad_func(grad_func)

        _results = type(self._opt).run(
            aug_func,
            self.joint_X,
            aug_grad_func,
            func_args,
            func_kwargs,
            grad_func_args,
            grad_func_kwargs,
            is_grad_func_contain_y=is_grad_func_contain_y,
            require_grad=require_grad,
            output_grad=output_grad,
            fixed_atom_tensor=self.joint_mask,
            batch_indices=self.joint_batch_index,
        )

        return _results


