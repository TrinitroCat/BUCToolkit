#  Copyright (c) 2025.7.4, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: CI_NEB.py
#  Environment: Python 3.12

from typing import Iterable, Dict, Any, List, Literal, Optional, Callable, Sequence, Tuple  # noqa: F401
import time
import warnings
import logging
import sys

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as Fn

from BUCToolkit.utils._print_formatter import GLOBAL_SCIENTIFIC_ARRAY_FORMAT, SCIENTIFIC_ARRAY_FORMAT
from BUCToolkit.BatchGenerate.coords_interp import linear_interpolation_tens
from ..minimize import CG, QN, FIRE

np.set_printoptions(**GLOBAL_SCIENTIFIC_ARRAY_FORMAT)


class CI_NEB:
    """
    Ref. TODO

    """

    def __init__(
            self,
            N_images: int,
            spring_const: float = 1.,
            optimizer: Literal['FIRE'] = 'FIRE',
            optimizer_configs: Optional[Dict[str, Any]] = None,
            steplength: float = 0.05,
            E_threshold: float = 1e-3,
            F_threshold: float = 0.05,
            maxiter: int = 100,
            device: str | th.device = 'cpu',
            verbose: int = 2
    ):
        if optimizer_configs is None:
            optimizer_configs = dict()
        warnings.filterwarnings('always')
        optimizer_dict = {'FIRE': FIRE}
        if optimizer not in optimizer_dict:
            raise NotImplementedError(f"Optimizer {optimizer} is not implemented yet. Now only `FIRE` is available.")
        self.Optimizer = optimizer_dict[optimizer](
            E_threshold = E_threshold,
            F_threshold = F_threshold,
            maxiter = maxiter,
            steplength = steplength,
            device = device,
            verbose = verbose,
            _hold_samples = True,  # important! To ensure that no sample will be removed during NEB process.
            **optimizer_configs
        )
        self.N_images = N_images
        self.spring_const = spring_const
        self.E_threshold = E_threshold
        self.F_threshold = F_threshold
        self.maxiter = maxiter
        self.device = device
        self.verbose = verbose
        # check
        if (not isinstance(self.maxiter, int)) or (self.maxiter <= 0):
            raise ValueError(f'Invalid value of maxiter: {self.maxiter}. It would be an integer greater than 0.')
        if self.N_images < 1:
            raise ValueError(f'`N_images` must be >= 1 for CI-NEB, but got {self.N_images}.')

        # logger
        self.logger = logging.getLogger('Main.OPT')
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(message)s')
        if not self.logger.hasHandlers():
            log_handler = logging.StreamHandler(sys.stdout, )
            log_handler.setLevel(logging.INFO)
            log_handler.setFormatter(formatter)
            self.logger.addHandler(log_handler)
        pass

    class __NebWrapper:
        """ function wrapper for NEB, Adding the elastic potential.

        NOTE: This wrapper relies on a strict calling-order contract:
        `energy()` must be called before `grad()`, because `energy()` caches
        the raw forces (self.F_ori) as a side effect.  The optimizer's main
        loop in _BaseOpt.run() already enforces this order (func, then
        grad_func), but any refactoring that swaps or decouples the two calls
        will need to restructure this class to avoid stale-force bugs.
        """
        def __init__(self, f: Callable, gf: Callable, k: float, require_grad: bool, is_grad_contain_y: bool):
            self.ener = None
            self.F_ori = None
            self.f = f
            self.gf = gf
            self.k = k
            self.is_grad_contain_y = is_grad_contain_y
            self.require_grad = require_grad

        def energy(self, X, *args, **kwargs):
            with th.set_grad_enabled(self.require_grad):
                X.requires_grad_(self.require_grad)
                y = self.f(X, *args, **kwargs)
                self.ener = y
                if self.is_grad_contain_y:  # here `X` is actually `y`
                    F_ori = - self.gf(y, X, *args, **kwargs)  # (n_i, n_atom, 3)
                else:
                    F_ori = - self.gf(X, *args, **kwargs)  # (n_i, n_atom, 3)
                self.F_ori = F_ori
            return y  # the true energy, only for exhibiting system energy, not involving into optimizing.

        def grad(self, X, *args, **kwargs):
            """
            Returns the gradient of the energy function
            Args:
                X: It is only a placeholder, a dummy variable.
                *args: args[0] is the true coordinates X
                **kwargs:

            Returns:

            """
            assert self.ener is not None, 'Energy is None now, please calculate energy first.'
            F_ori = self.F_ori  # (n_i, n_atom, 3)
            if self.is_grad_contain_y:
                X = args[0]
            else:
                X = X

            n_i, n_atom, n_dim = X.shape

            with th.no_grad():
                # projected direction
                _tau = th.diff(X, dim=0)  # (n_i - 1, n_atom, 3)
                ediff = th.diff(self.ener)  # (n_i - 1, )
                # *_back = E[i] - E[i - 1]
                ediff_back = ediff[:-1].unsqueeze(-1).unsqueeze(-1)  # (n_i - 2, 1, 1), E_(n) - E_(n-1), keep the same dim as `_tau`
                tau_back = _tau[:-1]  # set of image[0 : n_i - 1], X[i] - X[i - 1]
                # *_front  = E[i + 1] - E[i]
                ediff_front  = ediff[1:].unsqueeze(-1).unsqueeze(-1)   # (n_i - 2, 1, 1), E_(n+1) - E_(n)
                tau_front = _tau[1:]  # set of image[1 : n_i], X[i + 1] - X[i]
                tau_front_u = Fn.normalize(tau_front.flatten(-2, -1), dim=-1).reshape(n_i - 2, n_atom, -1)
                tau_back_u = Fn.normalize(tau_back.flatten(-2, -1), dim=-1).reshape(n_i - 2, n_atom, -1)
                # *_front - *_back: image[i + 1] - image[i] & deltaE[i + 1] - deltaE[i] for each i \in [0, n_i - 1]
                delta_Emax = th.where(th.abs(ediff_front) > th.abs(ediff_back), th.abs(ediff_front), th.abs(ediff_back))
                delta_Emin = th.where(th.abs(ediff_front) < th.abs(ediff_back), th.abs(ediff_front), th.abs(ediff_back))
                tau_extreme = th.where(
                    ediff_front + ediff_back > 0,  # (E_(n+1) > E_(n-1))
                    tau_front_u * delta_Emax + tau_back_u * delta_Emin,
                    tau_front_u * delta_Emin + tau_back_u * delta_Emax
                )
                tau = th.where(
                    (ediff_front > 0) * (ediff_back > 0),
                    tau_front_u,
                    th.where(
                        (ediff_front <= 0) * (ediff_back <= 0),
                        tau_back_u,
                        tau_extreme
                    )
                )# (n_i - 2, n_atom, n_dim)
                tau = Fn.normalize(tau.flatten(-2, -1), dim=-1)  # (n_i - 2, n_atom*n_dim)

                # forces
                F_ori[0] = 0.
                F_ori[-1] = 0.
                F_image = F_ori[1: -1].flatten(-2, -1)  # (n_i - 2, n_atom*n_dim)
                # climbing
                max_indx = th.argmax(self.ener[1:-1])
                maxF = F_image[max_indx].clone()  # (n_atom * n_dim, )
                maxF -= 2 * ((maxF.unsqueeze(0) @ tau[max_indx].unsqueeze(-1)).squeeze()) * tau[max_indx]
                # other NEB
                F_vert = F_image - ((F_image.unsqueeze(1) @ tau.unsqueeze(-1)).squeeze(-1)) * tau
                F_hori = self.k * (th.linalg.norm(tau_front, dim=(-2, -1)) - th.linalg.norm(tau_back, dim=(-2, -1))).unsqueeze(-1) * tau
                F_ori[1: -1] = (F_vert + F_hori).reshape(n_i-2, n_atom, n_dim)
                #print(f'NEB forces: {F_ori.tolist()}')
                F_ori[max_indx + 1] = maxF.reshape(n_atom, n_dim)

            return - F_ori

    def run(
            self,
            func: Any | nn.Module,
            X_init: th.Tensor,
            X_fin: th.Tensor,
            grad_func: Any | nn.Module = None,
            func_args: Tuple = tuple(),
            func_kwargs=None,
            grad_func_args: Tuple = tuple(),
            grad_func_kwargs=None,
            is_grad_func_contain_y: bool = True,
            require_grad = False,
            output_grad: bool = False,
            fixed_atom_tensor: Optional[th.Tensor] = None,
            X_pnts: Optional[th.Tensor] = None,
    ):
        """
        run CI-NEB algo.
        Args:
            func: function
            X_init: (n_atom, n_dim), initial structure coordinates
            X_fin: (n_atom, n_dim), finale structure coordinates
            grad_func: function of func's gradient
            func_args: function args
            func_kwargs: function kwargs
            grad_func_args: gradient function args
            grad_func_kwargs: gradient function kwargs
            is_grad_func_contain_y: whether gradient function contains dependent various y
            require_grad: bool, if True, autograd will be turned on for func(X, *func_args, **func_kwargs) calculation.
            output_grad: whether output gradient
            fixed_atom_tensor: (n_atom, n_dim), mask of fixed atoms
            X_pnts: optional pre-built image path with shape
                (N_images + 2, n_atom, n_dim). When omitted, a linear
                interpolation between X_init and X_fin is used.

        Returns:

        """
        # initialize
        if grad_func_kwargs is None:
            grad_func_kwargs = dict()
        if func_kwargs is None:
            func_kwargs = dict()
        if grad_func is None:
            is_grad_func_contain_y = True
            require_grad = True
            def grad_func_(y, x, grad_shape=None):
                if grad_shape is None:
                    grad_shape = th.ones_like(y)
                g = th.autograd.grad(y, x, grad_shape)
                return g[0]
        else:
            grad_func_ = grad_func

        # check
        if len(X_init.shape) != 2:
            X_init.squeeze_(0)
            X_fin.squeeze_(0)
        if isinstance(func, nn.Module):
            func = func.to(self.device)
            func.zero_grad()
        if isinstance(grad_func_, nn.Module):
            grad_func_ = grad_func_.to(self.device)
        if X_init.shape != X_fin.shape:
            raise ValueError(f'Shape of X_init {X_init.shape} and X_fin{X_fin.shape} does not match.')
        elif len(X_init.shape) != 2:
            raise ValueError(f'Invalid shape of X_init: {X_init.shape}, it mast be (n_atom, 3).')
        X_init = X_init.to(self.device)
        X_fin = X_fin.to(self.device)
        # Selective dynamics for interpolation
        if fixed_atom_tensor is None:
            atom_masks = th.ones_like(X_init, device=self.device)
        else:
            if fixed_atom_tensor.ndim != 2:
                fixed_atom_tensor = fixed_atom_tensor.squeeze(0)
            if fixed_atom_tensor.shape != X_init.shape:
                raise RuntimeError(
                    f'fixed_atom_tensor (shape: {fixed_atom_tensor.shape}) does '
                    f'not have the same shape of X (shape: {X_init.shape}).'
                )
            atom_masks = fixed_atom_tensor.to(self.device)

        # interpolation images
        if X_pnts is None:
            X_pnts = linear_interpolation_tens(
                X_init, X_fin, self.N_images + 2, atom_masks
            )  # (N_img, n_atom, n_dim)
        else:
            X_pnts = th.as_tensor(X_pnts, device=self.device)
            if X_pnts.ndim != 3 or tuple(X_pnts.shape[1:]) != tuple(X_init.shape):
                raise ValueError(
                    '`X_pnts` must have shape (N_images + 2, n_atom, n_dim), '
                    f'but got {tuple(X_pnts.shape)}.'
                )
            if X_pnts.shape[0] != self.N_images + 2:
                raise ValueError(
                    f'`X_pnts` contains {X_pnts.shape[0]} images, but '
                    f'`N_images + 2` is {self.N_images + 2}.'
                )
        #plist = list()  # TEST <<<<

        # Main Loop
        #X_pnts = X_pnts.flatten(0, 1)  # (N_img, n_atom, n_dim). NOTE: '_' means the flatten variables.
        f = self.__NebWrapper(func, grad_func_, self.spring_const, require_grad, is_grad_func_contain_y)
        self.Optimizer: FIRE
        with th.no_grad():
            oup = self.Optimizer.run(
                f.energy,
                X_pnts,
                f.grad,
                func_args,
                func_kwargs,
                grad_func_args,
                grad_func_kwargs,
                is_grad_func_contain_y,
                require_grad,
                output_grad,
                atom_masks.broadcast_to(X_pnts.shape)
            )
            if output_grad:
                _energy, _X, out_grad = oup
            else:
                _energy, _X = oup
        # final print
        if self.verbose > 0:
            max_ener, max_indx = th.max(_energy, dim=0)
            self.logger.info(
                f'-----------------------------------------------------\n'
                f'Final NEB path energy: {np.array2string(_energy.numpy(force=True), **SCIENTIFIC_ARRAY_FORMAT)}\n'
                f'Final CI-NEB max energy: {max_ener.item():< .8e}\n'
                f'Image index: {max_indx.item():< 3d}\n'
                f'-----------------------------------------------------\n'
            )

        return oup#, plist  # TEST <<<<<<

