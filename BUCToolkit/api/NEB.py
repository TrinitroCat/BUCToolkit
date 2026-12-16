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

from BUCToolkit.BatchOptim.TS.CI_NEB import CI_NEB
from ._io import _BaseAPI, _Model_Wrapper_dgl
from BUCToolkit.utils._print_formatter import FLOAT_ARRAY_FORMAT
from BUCToolkit.utils.AtomSelector import atom_fix_selector
from BUCToolkit.api.DataLoaders.image_data import unpack_image_data


class ClimbingImageNudgedElasticBand(_BaseAPI):
    """
    Class of Climbing Image Nudged Elastic Band algorithm to search transition state.
    Users need to set the dataset and dataloader manually.

    Args:
        config_file: path to input file.
        data_type: graph data type. 'pyg' for torch-geometric BatchData, 'dgl' for dgl DGLGraph.

    Input file parameters: (Under the section `MD` in input files)
        ALGO: Literal['CI-NEB'] = 'CI-NEB', the algorithm to use (now only supports CI-NEB).
        N_IMAGES: int, the number of intermediate images. The image set must
                contain N_IMAGES + 2 images, including both endpoints.
        SPRING_CONST: float = 1, the elastic (spring) constant.
        OPTIMIZER: Literal['FIRE'] = 'FIRE', the optimizer to use (now only support FIRE).
        OPTIMIZER_CONFIGS: Optional[Dict[str, Any]] = None, other kwargs of optimizer.
        STEPLENGTH: float = 0.05, the step length of the optimization.
        E_THRESHOLD: float = 1e-3, the energy threshold of convergence.
        F_THRESHOLD: float = 0.05, the force threshold of convergence.
        MAXITER: int = 100, the maximum number of optimization iterations.
        REQUIRE_GRAD: bool = False, bool, if True, autograd will be turned on for func(X, *func_args, **func_kwargs).
        DUMP_QUANTITIES: tuple/list of str or null, quantities written to the optimizer dump.
            Allowed: Energy, X, Force, E_diff, F_eps, X_grad. If omitted or null, defaults to ('Energy', 'X', 'Force').
        LOG_QUANTITIES: tuple/list of str or null, quantities printed by the logger.
            Allowed names are the same. If omitted or null, defaults to ('Energy', 'E_diff', 'F_eps', 'X', 'X_grad').

    References:
        [1] G. Henkelman and H. Jónsson, J. Chem. Phys. 2000, 113, 9901-9904.
    """

    def __init__(
            self,
            config_file: str,
            data_type: Literal['pyg', 'dgl'] = 'pyg',
    ) -> None:
        super().__init__(config_file)

        __algos = {'CI-NEB': CI_NEB}
        self.config_file = config_file
        self._set_data_type(data_type)
        self.reload_config(config_file)
        if self.VERBOSE: self.logger.info('Config File Was Successfully Read.')
        self.param = None
        self._has_load_data = False
        self._data_loader = None

        if self.NEB is None:
            raise RuntimeError('Nudged Elastic Band Configs was NOT Set.')
        self.NEB: Dict

        try:
            self.NEB_ALGO = __algos.get(self.NEB['ALGO'], CI_NEB)  # The Main Function of MD. MD_config is its parameters.
        except KeyError:
            raise NotImplementedError(f'Unknown Algorithm {self.NEB['ALGO']}.')
        self.require_grad = self.NEB.get('REQUIRE_GRAD', False)
        # check modes
        self.N_IMAGES = self.NEB['N_IMAGES']
        optimizer_configs = dict(self.NEB.get('OPTIMIZER_CONFIGS') or {})
        if self.NEB.get('DUMP_QUANTITIES') is not None:
            optimizer_configs['dump_quantities'] = self.NEB['DUMP_QUANTITIES']
        if self.NEB.get('LOG_QUANTITIES') is not None:
            optimizer_configs['log_quantities'] = self.NEB['LOG_QUANTITIES']
        if self.SAVE_PREDICTIONS:
            optimizer_configs['output_file'] = self.PREDICTIONS_SAVE_FILE
        self.NEB_config = {
            'N_images': self.NEB['N_IMAGES'],
            'spring_const': float(self.NEB.get('SPRING_CONST', 1.)),
            'optimizer': self.NEB.get('OPTIMIZER', 'FIRE'),
            'optimizer_configs': optimizer_configs,
            'steplength': self.NEB.get('STEPLENGTH', 0.2),
            'E_threshold': float(self.NEB.get('E_THRESHOLD', 1e-3)),
            'F_threshold': float(self.NEB.get('F_THRESHOLD', 0.05)),
            'maxiter': int(self.NEB.get('MAXITER', 100)),
            'device': self.DEVICE,
            'verbose': self.VERBOSE
        }

    def run(self, model):
        """
        Parameters:
            model: the input model which is non-instantiated nn.Module class.
        """
        # check logger
        if not self.logger.hasHandlers(): self.logger.addHandler(self.log_handler)
        # check vars
        if self.START == 'resume' or self.START == 1:
            _chk_hyperparam, _chk_model_param, _chk_train_state = self._load_chk()
            hyperparam = self._checkpoint_hyperparameters(_chk_hyperparam)
        else:
            _chk_hyperparam, _chk_model_param, _chk_train_state = None, None, {}
            hyperparam = self._current_model_hyperparameters()
        _model = self._instantiate_model(model, hyperparam)
        if self.START == 'resume' or self.START == 1:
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

        # preprocessing data
        if self._data_loader is None: raise RuntimeError('Please Set the DataLoader.')
        if not self._has_load_data: raise RuntimeError('Please Set the Data to Predict.')

        # initialize
        self.n_samp = len(self.TRAIN_DATA.get('data', []))  # sample number
        self.n_batch = math.ceil(self.n_samp / self.BATCH_SIZE)  # total batch number per epoch

        neb_ops = None
        try:
            # I/O
            if self.VERBOSE > 0:
                self.logout_task_information(_model, 'NEB', self.NEB_config, self.n_samp, checkpoint_hyperparam=_chk_hyperparam, model_hyperparam=hyperparam)

            time_tol = time.perf_counter()
            _model.eval()
            if self.data_type != 'pyg':
                raise NotImplementedError(
                    'NEB currently supports only `pyg` graph data.'
                )
            model_wrap = self._build_model_wrapper(_model, hyperparam=hyperparam)

            # Instantiate NEB ALGO class
            neb_ops = self.NEB_ALGO(**self.NEB_config)
            if self.SAVE_PREDICTIONS:
                neb_ops.Optimizer._HOLD_DUMPER = True
                neb_ops.Optimizer.dumper.reset_args(
                    self.PREDICTIONS_SAVE_FILE,
                    mode='a',
                    cache_size=4096,
                )

            val_set: Any = self._data_loader(
                self.TRAIN_DATA, self.BATCH_SIZE, self.DEVICE,
                **self._data_loader_configs
            )
            if getattr(val_set, '_LOADER_TYPE', None) != 'IMAGES':
                raise ValueError(
                    'NEB requires a loader with `_LOADER_TYPE = "IMAGES"`, '
                    f'but got {getattr(val_set, "_LOADER_TYPE", None)!r}.'
                )

            n_c = 1
            for sample in val_set:
                (
                    X, element_rows, cell, velocity, fixed, idx, graph, _weights,
                ) = unpack_image_data(sample, self.DEVICE)
                if int(X.shape[0]) != self.N_IMAGES + 2:
                    raise ValueError(
                        f'`N_IMAGES` is {self.N_IMAGES}, so the image set must '
                        f'contain {self.N_IMAGES + 2} images including both '
                        f'endpoints, but got {X.shape[0]}.'
                    )
                X_init = X[0].contiguous()
                X_fin = X[-1].contiguous()

                if self.FIXATIONS is not None:
                    fixed_atom_tensor = th.ones_like(X_init, dtype=th.int8)
                    origin_elem_tensor = th.as_tensor(element_rows[0])
                    for fix_info in self.fixation_resolve():
                        fixed_atom_tensor = atom_fix_selector(
                            fixed_atom_tensor,
                            origin_elem_tensor,
                            X_init,
                            **fix_info
                        )
                elif fixed is not None:
                    fixed_atom_tensor = fixed[0].contiguous()
                else:
                    fixed_atom_tensor = None

                if self.VERBOSE > 0:
                    self.logger.info('*' * 89)
                    self.logger.info(f'Running Batch {n_c}.')
                    self.logger.info(f'Structure names: {idx}\n')
                    cell_str = np.array2string(
                        cell.numpy(force=True), **FLOAT_ARRAY_FORMAT
                    ).replace("[", " ").replace("]", " ")
                    self.logger.info(f'Cell Vectors:\n{cell_str}')

                neb_ops.Optimizer.set_system_info(
                    cell.numpy(force=True),
                    element_rows,
                )
                _energy, _X, out_grad = neb_ops.run(
                    model_wrap.Energy,
                    X_init,
                    X_fin,
                    grad_func=model_wrap.Grad,
                    func_args=(graph,), grad_func_args=(graph,),
                    is_grad_func_contain_y=False,
                    require_grad=self.require_grad,
                    output_grad=True,
                    fixed_atom_tensor=fixed_atom_tensor,
                    X_pnts=X,
                )
                _energy.detach_()
                _X.detach_()
                out_grad.detach_()

                if self.VERBOSE > 0:
                    self.logger.info(f'Batch {n_c} done.')
                n_c += 1

            if self.VERBOSE:
                self.logger.info(
                    f'NEB Search Done. Total Time: {time.perf_counter() - time_tol:<.4f}'
                )

        except Exception as e:
            if th.cuda.is_available(): th.cuda.synchronize()
            excp = traceback.format_exc()
            self.logger.exception(f'An ERROR occurred:\n\t{e}\nTraceback:\n{excp}')

        finally:
            if th.cuda.is_available(): th.cuda.synchronize()
            self.logger.removeHandler(self.log_handler)
            if isinstance(self.log_handler, logging.FileHandler):
                self.log_handler.close()
            if neb_ops is not None:
                neb_ops.Optimizer.dumper.close()
