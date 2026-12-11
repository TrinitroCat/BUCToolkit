#  Copyright (c) 2024-2025.7.4, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: MolecularDynamics.py
#  Environment: Python 3.12
import logging
import math
import os
import time
import traceback
from typing import Dict, Any, Literal, Callable, Tuple

import numpy as np
import torch as th
from torch import nn

from BUCToolkit.BatchMD import NVE, NVT
from ._io import _BaseAPI, _LoggingEnd, _Model_Wrapper_dgl
from BUCToolkit.utils._print_formatter import FLOAT_ARRAY_FORMAT


class ConstrainedMolecularDynamics(_BaseAPI):
    """
    Class of constrained molecular dynamics simulation.
    Users need to set the dataset, dataloader, and constraint functions manually.

    Args:
        config_file: path to input file.
        data_type: graph data type. 'pyg' for torch-geometric BatchData, 'dgl' for dgl DGLGraph.

    Input file parameters: (Under the section `MD` in input files)
        ENSEMBLE: Literal[NVE, NVT], the ensemble for MD.
        CONSTR_MD_SCHEME: Literal[BLUE_MOON, SLOW_GROWTH], the scheme of constrained MD.
        N_IMAGES: int, consumed by the image-set generator that builds the
                ``ImageData`` objects; the API itself derives the batch size
                from the data it receives.
        THERMOSTAT: Literal[Langevin, VR, CSVR, Nose-Hoover], the thermostat type. only used for ENSEMBLE=NVT.
                    'VR' is Velocity Rescaling and 'CSVR' is Canonical Sampling Velocity Rescaling by Bussi et al. [1].
        THERMOSTAT_CONFIG: Dict, the configs of thermostat.
                           * For 'Langevin', option key 'damping_coeff' (fs^-1) is to control the damping coefficient. Large damping_coeff lead to a strong coupling. Default: 0.01
                           * For 'CSVR', option key 'time_const' (fs) is to control the characteristic timescale. Large time_const leads to a weak coupling. Default: 10*TIME_STEP
        TIME_STEP: float, the time step (fs) for MD. Default: 1
        MAX_STEP: int, total time (fs) = TIME_STEP * MAX_STEP
        REQUIRE_GRAD: bool, if True, autograd will be turned on for func(X, *func_args, **func_kwargs). Default: False.
        T_INIT: float, initial Temperature (K). Default: 298.15
                * For ENSEMBLE=NVE, T_INIT is only used to generate ramdom initial velocities by Boltzmann dist if V_init was not given.
                * For ENSEMBLE=NVT, T_INIT is the target temperature of thermostat.
        OUTPUT_COORDS_PER_STEP: int, to control the frequency of outputting atom coordinates. If verbose = 3, atom velocities would also be outputted. Default: 1

    References:
        [1] J. Chem. Phys., 2007, 126, 014101.
    """

    def __init__(
            self,
            config_file: str,
            data_type: Literal['pyg', 'dgl'] = 'pyg',
    ) -> None:
        super().__init__(config_file)

        self.config_file = config_file
        self._set_data_type(data_type)
        self.reload_config(config_file)
        if type(self.BATCH_SIZE) is not int or self.BATCH_SIZE != 1:
            raise ValueError(
                '`BATCH_SIZE` must be the integer 1 for constrained molecular '
                f'dynamics, but got {self.BATCH_SIZE}. BATCH_SIZE > 1 for CMD is not supported yet.'
            )
        if self.VERBOSE: self.logger.info('Config File Was Successfully Read.')
        self.param = None
        self._has_load_data = False
        self._data_loader = None
        self.constr_func = None
        self.constr_val = None

        __ensembles = {'NVE': NVE, 'NVT': NVT}
        if self.MD is None:
            raise RuntimeError('Molecular Dynamics Configs was NOT Set.')
        self.MD: Dict

        try:
            self.MDType = __ensembles[self.MD['ENSEMBLE']]  # The Main Function of MD. MD_config is its parameters.
        except KeyError:
            raise NotImplementedError(f'Unknown Ensemble {self.MD["ENSEMBLE"]}.')
        self.require_grad = self.MD.get('REQUIRE_GRAD', False)

        self.MD_config = {
            'time_step': self.MD.get('TIME_STEP', 1),
            'max_step': self.MD.get('MAX_STEP'),
            'T_init': self.MD.get('T_INIT', 298.15),
            'constr_threshold': self.MD.get('CONSTR_THRESHOLD', 'auto'),
            'require_fixman': self.MD.get('REQUIRE_FIXMAN', 'auto'),  # 'auto' means True for blue-moon and False otherwise.
            'output_structures_per_step': self.MD.get('OUTPUT_COORDS_PER_STEP', 1),
            'device': self.DEVICE,
            'verbose': int(self.VERBOSE)
        }
        constr_threshold = self.MD_config['constr_threshold']
        if isinstance(constr_threshold, str) and constr_threshold != 'auto':
            # YAML may parse an exponent-only literal such as ``1e-5`` as a
            # string; accept it here so both input forms reach BaseConstr.
            try:
                self.MD_config['constr_threshold'] = float(constr_threshold)
            except ValueError as error:
                raise ValueError(
                    "CONSTR_THRESHOLD must be a positive float or 'auto', but "
                    f'got {constr_threshold!r}.'
                ) from error
        if isinstance(self.MD_config['require_fixman'], str) and (self.MD_config['require_fixman']).lower() != 'auto':
            raise ValueError(
                f"Invalid value of `require_fixman` of {self.MD_config['require_fixman']}. "
                f"It must be either boolean or 'str'. "
            )
        is_auto_fixman = (not isinstance(self.MD_config['require_fixman'], bool))
        if self.SAVE_PREDICTIONS:
            self.MD_config['output_file'] = self.PREDICTIONS_SAVE_FILE
        if self.MD['ENSEMBLE'] == 'NVT':
            self.MD_config['thermostat'] = self.MD.get('THERMOSTAT', 'CSVR')
            self.MD_config['thermostat_config'] = self.MD.get('THERMOSTAT_CONFIG', dict())

        # check modes. N_IMAGES is consumed by the image-set generator, not by
        # this API: the batch size comes from each ImageData object.
        self.CMD_MODE = self.MD['CONSTR_MD_SCHEME']
        if self.CMD_MODE == 'BLUE_MOON':
            if is_auto_fixman: self.MD_config['require_fixman'] = True # Blue-Moon ensemble require fixman term
        elif self.CMD_MODE == 'SLOW_GROWTH':
            if is_auto_fixman: self.MD_config['require_fixman'] = False  # Jarzynski needs not it
        else:
            raise NotImplementedError(f'Unknown Constrained MD Scheme {self.CMD_MODE}.')

    def set_constr_func(self, constr_func: Callable) -> None:
        r"""
        Set the constraint function for CMD api. Details see `constr_func` of _BaseConstr.
        Args:
            constr_func: Callable of the constraints function: X \in R^n -> c \in R^k

        Returns: None

        """
        self.constr_func = constr_func
        pass

    def set_constr_val(self, constr_val: Callable[..., th.Tensor|Tuple[th.Tensor]] | th.Tensor) -> None:
        """
        Set the constraint value for CMD api. Details see `constr_val` of _BaseConstr.
        Args:
            constr_val: A single value for static constraints, or a callable for time-dependent constraints.

        Returns:

        """
        self.constr_val = constr_val
        pass

    def run(self, model):
        """
        Parameters:
            model: the input model which is non-instantiated nn.Module class.
        """
        # check logger
        if not self.logger.hasHandlers(): self.logger.addHandler(self.log_handler)
        # check vars
        if self.START == 'resume' or self.START == 1 or self.START == 2:
            _chk_hyperparam, _chk_model_param, _chk_train_state = self._load_chk()
            hyperparam = self._checkpoint_hyperparameters(_chk_hyperparam)
        else:
            _chk_hyperparam, _chk_model_param, _chk_train_state = None, None, {}
            hyperparam = self._current_model_hyperparameters()
        _model = self._instantiate_model(model, hyperparam)
        if self.START == 'resume' or self.START == 1 or self.START == 2:
            if self.param is None:
                _model.load_state_dict(_chk_model_param, strict=False)
            else:
                _model.load_state_dict(self.param, self.is_strict, self.is_assign)
        elif self.START == 'from_scratch' or self.START == 0:
            self.logger.warning(
                'WARNING: The model was not read the trained parameters from checkpoint file. I HOPE YOU KNOW WHAT YOU ARE DOING!'
            )
            if self.param is not None:
                _model.load_state_dict(self.param, self.is_strict, self.is_assign)
        else:
            raise ValueError('Invalid START value. It should be "from_scratch" / 0 or "resume" / 1 ')
        # model vars
        _model = _model.to(self.DEVICE)

        # preprocessing data # TODO
        if self._data_loader is None: raise RuntimeError('Please Set the DataLoader.')
        if not self._has_load_data: raise RuntimeError('Please Set the Data to Predict.')
        #if self.constr_val is None: raise RuntimeError('Please Set the Constraint Values `constr_val`.')
        if self.constr_func is None: raise RuntimeError('Please Set the Constraint Function `constr_func`.')
        self.MD_config['constr_func'] = self.constr_func
        self.MD_config['constr_val'] = self.constr_val

        # initialize
        self.n_samp = len(self.TRAIN_DATA.get('data', self.TRAIN_DATA.get('dataIS', [])))  # sample number
        self.n_batch = math.ceil(self.n_samp / self.BATCH_SIZE)  # total batch number per epoch
        mole_dynam = None

        try:
            # PRINT TASK INFO
            if self.VERBOSE > 0:
                self.logout_task_information(_model, 'CMD', self.MD_config, self.n_samp, checkpoint_hyperparam=_chk_hyperparam, model_hyperparam=hyperparam)

            time_tol = time.perf_counter()
            _model.eval()
            # MAIN LOOP
            # define the model wrapper & batch size getter & cell vector getter for different data type
            if self.data_type != 'pyg':
                raise NotImplementedError(
                    'Constrained MD currently supports only `pyg` graph data.'
                )
            model_wrap = self._build_model_wrapper(_model, hyperparam=hyperparam)

            mole_dynam = self.MDType(**self.MD_config)
            if self.SAVE_PREDICTIONS:
                mole_dynam._HOLD_DUMPER = True
                # change dumping mode to 'a' to contiguously dumper within the whole for-loop
                mole_dynam.dumper.reset_args(self.PREDICTIONS_SAVE_FILE, mode='a', cache_size=4096, )

            self._run_images(mole_dynam, model_wrap)

            if self.VERBOSE:
                self.logger.info(
                    f'Constrained Molecular Dynamics Done. Total Time: {time.perf_counter() - time_tol:<.4f}'
                )

        except Exception as e:
            if th.cuda.is_available(): th.cuda.synchronize()
            excp = traceback.format_exc()
            self.logger.exception(f'An ERROR occurred:\n\t{e}\nTraceback:\n{excp}')

        finally:
            if th.cuda.is_available(): th.cuda.synchronize()
            if mole_dynam is not None:
                mole_dynam.dumper.close()
            self.logger.removeHandler(self.log_handler)
            if isinstance(self.log_handler, logging.FileHandler):
                self.log_handler.close()

    @staticmethod
    def _unpack_image_data(sample, device):
        """Normalize one ``ImageData`` sample for the low-level engine.

        Args:
            sample: Image data object exposing ``pos``, ``atomic_numbers``,
                ``cell``, ``velocity``, ``fixed``, ``idx``, ``flat_graph``, and
                ``integral_weights``.
            device: Target device for the returned tensors.

        Returns:
            A tuple ``(X, element_rows, cell, velocity, fixed, idx, graph,
            weights)``. ``X`` has shape ``(n_images, n_atom, 3)`` and
            ``element_rows`` contains one atomic-number row per image.

        Raises:
            ValueError: If ranks, leading dimensions, or the image count are
                inconsistent.
        """
        if not hasattr(sample, 'pos'):
            raise TypeError(
                f'Each image set must expose `pos`, but got {type(sample)}.'
            )
        X = th.as_tensor(sample.pos, device=device)
        if X.ndim != 3 or X.shape[-1] != 3:
            raise ValueError(
                f'`pos` must have shape (n_images, n_atom, 3), but got '
                f'{tuple(X.shape)}.'
            )
        n_images, n_atom = int(X.shape[0]), int(X.shape[1])
        if n_images <= 0 or n_atom <= 0:
            raise ValueError(
                f'`pos` must contain at least one image and one atom, but got '
                f'{tuple(X.shape)}.'
            )

        atomic_numbers = th.as_tensor(sample.atomic_numbers, device=device)
        if (
                atomic_numbers.ndim == 2
                and tuple(atomic_numbers.shape) == (1, n_atom)
                and n_images > 1
        ):
            atomic_numbers = atomic_numbers.expand(n_images, n_atom)
        if atomic_numbers.ndim != 2 or tuple(atomic_numbers.shape) != (n_images, n_atom):
            raise ValueError(
                f'`atomic_numbers` must have shape ({n_images}, {n_atom}) or '
                f'(1, {n_atom}), but got {tuple(atomic_numbers.shape)}.'
            )

        cell = th.as_tensor(sample.cell, device=device)
        if cell.ndim == 2:
            cell = cell.unsqueeze(0)
        if (
                cell.ndim != 3
                or tuple(cell.shape[-2:]) != (3, 3)
                or cell.shape[0] not in (1, n_images)
        ):
            raise ValueError(
                '`cell` must have shape (n_images, 3, 3) or (1, 3, 3), but got '
                f'{tuple(cell.shape)}.'
            )
        if cell.shape[0] == 1 and n_images > 1:
            cell = cell.expand(n_images, 3, 3)

        def _normalize_vector(name, value):
            if value is None:
                return None
            value = th.as_tensor(value, device=device)
            if value.ndim == 2:
                value = value.unsqueeze(0)
            if (
                    value.ndim != 3
                    or tuple(value.shape[-2:]) != (n_atom, 3)
                    or value.shape[0] not in (1, n_images)
            ):
                raise ValueError(
                    f'`{name}` must have shape (n_images, n_atom, 3) or '
                    f'(1, n_atom, 3), but got {tuple(value.shape)}.'
                )
            if value.shape[0] == 1 and n_images > 1:
                value = value.expand(n_images, n_atom, 3)
            return value

        velocity = _normalize_vector('velocity', sample.velocity)
        fixed = _normalize_vector('fixed', sample.fixed)

        idx = list(sample.idx) if sample.idx is not None else [
            f'Untitled{i}' for i in range(n_images)
        ]
        if len(idx) != n_images:
            raise ValueError(
                f'`idx` must contain {n_images} names, but got {len(idx)}.'
            )

        if not hasattr(sample, 'flat_graph'):
            raise TypeError(
                'Each image set must provide `flat_graph()` for model input.'
            )
        graph = sample.flat_graph()

        weights = sample.integral_weights
        if weights is not None:
            weights = th.as_tensor(weights, device=device)
            if weights.ndim != 1 or weights.numel() != n_images:
                raise ValueError(
                    '`integral_weights` must be one-dimensional with one weight '
                    f'per image ({n_images}), but got '
                    f'{tuple(weights.shape)}.'
                )
            if not bool(th.all(th.isfinite(weights))):
                raise ValueError('`integral_weights` must be finite.')

        return (
            X,
            atomic_numbers.tolist(),
            cell,
            velocity,
            fixed,
            idx,
            graph,
            weights,
        )

    def _run_images(self, mole_dynam, model_wrap) -> None:
        """Run every explicit image set through the constrained-MD engine.

        Args:
            mole_dynam: Instantiated constrained-MD engine.
            model_wrap: Wrapper exposing the model's ``Energy`` and ``Grad``.

        Returns:
            None.

        Note:
            The data loader is the only data source. Both ``BLUE_MOON`` and
            ``SLOW_GROWTH`` use the same path; the scheme only changes the
            engine configuration and constraint targets. A run must provide
            ``integral_weights`` for every image set or for none of them,
            because the dumped column set is fixed for the whole run.
        """
        val_set = self._data_loader(
            self.TRAIN_DATA, self.BATCH_SIZE,
            self.DEVICE, **self._data_loader_configs
        )
        loader_type = getattr(val_set, '_LOADER_TYPE', None)
        if loader_type != 'IMAGES':
            raise ValueError(
                'Constrained MD requires a loader with `_LOADER_TYPE = '
                f'"IMAGES"`, but got {loader_type!r}.'
            )

        weights_buf = None
        has_weights = None
        n_c = 1
        n_s = 0
        for sample in val_set:
            (
                X, element_rows, cell, velocity, fixed, idx, graph, weights,
            ) = self._unpack_image_data(sample, self.DEVICE)
            n_images = int(X.shape[0])

            if weights is not None:
                if has_weights is False:
                    raise RuntimeError(
                        'All image sets of one constrained-MD run must either '
                        'provide `integral_weights` or omit them.'
                    )
                has_weights = True
                if weights_buf is None:
                    weights_buf = th.zeros_like(weights)
                    mole_dynam.register_extra_dump_vars(
                        integral_weights=weights_buf
                    )
                elif tuple(weights_buf.shape) != tuple(weights.shape):
                    raise ValueError(
                        'All image sets of one constrained-MD run must use the '
                        f'same number of weights, but got {weights_buf.shape[0]} '
                        f'and {weights.shape[0]}.'
                    )
                weights_buf.copy_(weights)
            else:
                if has_weights is True:
                    raise RuntimeError(
                        'All image sets of one constrained-MD run must either '
                        'provide `integral_weights` or omit them.'
                    )
                has_weights = False

            if self.VERBOSE > 0:
                self.logger.info('*' * 89)
                self.logger.info(f'Running Batch {n_c} ({self.CMD_MODE}).')
                self.logger.info('*' * 89)
                cell_str = np.array2string(
                    cell.numpy(force=True), **FLOAT_ARRAY_FORMAT
                ).replace("[", " ").replace("]", " ")
                self.logger.info(f'Structure names: {idx}\n')
                self.logger.info(f'Cell Vectors:\n{cell_str}')

            mole_dynam.run(
                model_wrap.Energy, X, element_rows,
                Cell_vector=cell,
                V_init=velocity,
                grad_func=model_wrap.Grad,
                func_args=(graph,), grad_func_args=(graph,),
                is_grad_func_contain_y=False,
                require_grad=self.require_grad,
                fixed_atom_tensor=fixed,
                move_to_center_freq=int(self.MD.get('MOVE_TO_CENTER_FREQ', -1)),
            )

            n_s += n_images
            if self.VERBOSE > 0:
                self.logger.info(f'Batch {n_c} done.')
            n_c += 1
