""" Input / Output Module """

#  Copyright (c) 2024-2025.7.4, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: _io.py
#  Environment: Python 3.12

import inspect
import logging
import os
import re
import sys
import time
import traceback
import warnings
from typing import Optional, Dict, Any, Literal, Sequence, List
import gc
import copy

import numpy as np
import torch as th
from torch import nn

from BUCToolkit.utils._CheckModules import check_module
from BUCToolkit.cli.print_logo import generate_display_art
from BUCToolkit.utils.setup_loggers import has_any_handler
from BUCToolkit.utils._Element_info import ATOMIC_NUMBER, ATOMIC_SYMBOL
from BUCToolkit.utils.function_utils import _BaseWrapper, compare_tensors
from BUCToolkit.utils.function_utils import make_block_wrapper, _BlockedWrapper
from BUCToolkit.utils.model_wrappers.splitters import get_splitter
from BUCToolkit.BatchStructures.StructuresIO import structures_io_dumper
from BUCToolkit.BatchStructures import Batch
from BUCToolkit.cli._config import (
    raise_output_backup_warning,
    backup_output,
    load_input_config,
)
from BUCToolkit.utils.model_wrappers.pyg_model_wrappers import (
    Model_Wrapper_pyg,
    Model_Wrapper_pyg_only_X,
    Model_Wrapper_regularBatch_pyg,
)
from BUCToolkit.utils.model_wrappers.dgl_model_wrappers import Model_Wrapper_dgl

# Compatibility aliases for older API imports. Implementations live in
# ``utils.model_wrappers`` so the CLI and API use one adapter definition.
_Model_Wrapper_pyg = Model_Wrapper_pyg
_Model_Wrapper_pyg_only_X = Model_Wrapper_pyg_only_X
_Model_Wrapper_regularBatch_pyg = Model_Wrapper_regularBatch_pyg
_Model_Wrapper_dgl = Model_Wrapper_dgl


# The default values of args, that are managed uniformly
CONFIG_DEFAULTS = {
    'TASK': 'PREDICT',
    'START': 0,
    'VERBOSE': 1,
    'DEVICE': 'cpu',
    'BATCH_SIZE': 1,
    'N_BATCH_BLOCK': -1,
    'SPLITTER': 'auto',
    'GRAD_SPLITTER': 'auto',
    'SPLITTER_FILE': None,
    'SPLITTER_NAME': None,
    'GRAD_SPLITTER_FILE': None,
    'GRAD_SPLITTER_NAME': None,
    'OUTPUT_ROOT': './output',
    'OUTPUT_POSTFIX': 'Untitled',
    'STRICT_LOAD': True,
    'REDIRECT': True,
    'SAVE_PREDICTIONS': True,
    'DATA_TYPE': 'BS',
    'DATA_NAME_SELECTOR': '.*$',
    'DATA_READER_KWARGS': {},
    'FSDATA_READER_KWARGS': {},
    'DISP_DATA_READER_KWARGS': {},
    'DATA_LOADER_KWARGS': {},
    'VAL_SPLIT_RATIO': 0.1,
    'IS_SHUFFLE': False,
    'MODEL_TYPE': 'pyg',
    'MODEL_WRAPPER_CONFIG': {},
}


class _LoggingEnd:
    """
    A Context Manager of Setting Terminator of Logger.
    Temporarily change the terminator of log handler into `end`, and reset to '\n' when it closed.

    Parameters:
        logger: the handler of logging.
        end: str, the set terminator of logger.
    """

    def __init__(self, logger: logging.StreamHandler, end: str = ''):
        self.handler = logger
        self.end = end

    def __enter__(self):
        self.handler.terminator = self.end

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.handler.terminator = '\n'


class _CONFIGS(object):
    r"""
    A base class of loading configs.
    """

    _CURRENT_MODEL_TYPES = frozenset({'pyg', 'pyg_multi', 'mace', 'vasp', 'custom'})

    def __init__(self, config_file: str) -> None:
        self.config_file = config_file
        self.logger = None
        self.config = dict()
        self.DEVICE = 'cpu'
        self.param = None
        self._has_load_data = False
        self._data_loader = None
        self._pending_output_warnings = []
        self.reload_config(config_file)
        self.reset_logger()
        for message in self._pending_output_warnings:
            self.logger.warning(message)
        self._pending_output_warnings.clear()

    def set_device(self, device: str | th.device) -> None:
        """ reset the device that model would train on """
        self.DEVICE = device

    def set_model_config(self, model_config: Dict[str, Any] | None = None) -> None:
        """
        Set the new configs (hyperparameters) of model.
        """
        self._MODEL_CONFIG_FROM_CHECKPOINT = model_config is None
        self.MODEL_CONFIG = model_config

    def set_output(self, output_path: str, prediction_path: str | None = None) -> None:
        """Set task output locations and rebuild the standard BUCToolkit logger.

        Args:
            output_path: Directory receiving task logs.
            prediction_path: Optional binary dumper path. If omitted, the
                current prediction path is retained.

        Returns:
            None.
        """
        self.OUTPUT_PATH = os.path.abspath(output_path)
        self.REDIRECT = True
        if prediction_path is not None:
            self.SAVE_PREDICTIONS = True
            self._PREDICTIONS_SAVE_FILE = os.path.abspath(prediction_path)
        self.reset_logger()

    def set_model_param(self, model_state_dict: Dict, is_strict: bool = True, is_assign: bool = False) -> None:
        """
        Set the trained model parameters from direct input.
        Parameters:
            model_state_dict: Dict, a dict containing parameters and persistent buffers.
            is_strict: bool,whether to strictly enforce that the keys in state_dict match the keys returned by this module's state_dict() function.
            is_assign: bool, When False, the properties of the tensors in the current module are preserved while when True,
            the properties of the Tensors in the state dict are preserved.
        """
        if isinstance(model_state_dict, Dict):
            self.param = model_state_dict
        else:
            raise TypeError(f'model_state_dict must be a Dict, but occurred {type(model_state_dict)}')
        self.is_strict = is_strict
        self.is_assign = is_assign

    def set_dataloader(self, DataLoader, DataLoader_configs: Dict | None = None) -> None:
        r"""
        Set the data loader which is :
            * DataLoader(data, batchsize, device, **kwargs) -> Iterable
            * next(iter( DataLoader(data) )) -> (data, label)
        The argument 'batchsize' and 'device' of DataLoader would be read from self.BATCH_SIZE and self.DEVICE respectively.
        """
        if DataLoader_configs is None: DataLoader_configs = dict()
        self._data_loader = DataLoader
        self._data_loader_configs = DataLoader_configs

    def set_dataset(
            self,
            train_data: Dict[Literal['data', 'labels', 'dataIS', 'dataFS'], Any],
            valid_data: Optional[Dict[Literal['data', 'labels'], Any]] = None
    ):
        r"""
        Load the data that put into DataLoader.
        Parameters:
            train_data: {'data': Any, 'labels':Any}, the Dict of training set.
            valid_data: {'data': Any, 'labels':Any}, the Dict of validation set.
        Both training and validation set data must implement __len__() method, and they are correspond to the input of dataloader.
        """
        self._has_load_data = True
        self.TRAIN_DATA = train_data
        if valid_data is not None:
            self.VALID_DATA = valid_data
        else:
            self.VALID_DATA = {'data': list(), 'label': list()}

    def logout_element_information(self, element_tensor, batch_indx):
        """
        Logout element information.
        Args:
            element_tensor: the atom-wise element tensor.
            batch_indx: the number of atoms in a sample within a batch.

        Returns:

        """
        element_list = element_tensor.tolist() if isinstance(element_tensor, th.Tensor) else list(element_tensor)
        elem_list = list()
        _element_list = list()
        if batch_indx is not None:
            indx_old = 0
            for indx in batch_indx:
                _element_list.append(element_list[0][indx_old: indx_old + indx])
                indx_old += indx
        else:
            _element_list = element_list
        for elements in _element_list:
            __element_now = ''
            __elem = ''
            elem_info = ''
            __elem_count = ''
            for i, elem in enumerate(elements, 1):
                # get element symbol
                if isinstance(elem, int):
                    __elem = ATOMIC_NUMBER[elem]
                else:
                    __elem = elem
                # count element number
                if __elem == __element_now:
                    __elem_count += 1
                else:
                    elem_info = elem_info + str(__elem_count) + '  '
                    elem_info = elem_info + __elem + ': '
                    __elem_count = 1
                    __element_now = __elem
            elem_info = elem_info + str(__elem_count)
            elem_list.append(elem_info)
        # log out
        for i, ee in enumerate(elem_list):
            self.logger.info(f'Structure {i:>5d}: {ee}')
        self.logger.info('*' * 89)

    def logout_task_information(
            self,
            _model: nn.Module,
            mode: str,
            algo_config: Dict[str, Any] | None,
            n_samp: int | None,
            checkpoint_hyperparam: Dict[str, Any] | None = None,
            model_hyperparam: Dict[str, Any] | None = None,
    ) -> None:
        """
        Logout task head information.
        Args:
            _model: nn.Module, a user-defind model to count & print parameter number.
            mode: task mode keyword.
            algo_config: Dict[str, Any], kwargs/configs of this task.
            n_samp: int, number of samples loaded in.
            checkpoint_hyperparam: Optional checkpoint metadata for display.
            model_hyperparam: Effective model hyperparameters used for this task.

        Returns: None

        """
        if algo_config is None: algo_config = dict()
        __time = time.strftime("%Y%m%d_%H:%M:%S")
        parameters = getattr(_model, 'parameters', None)
        para_count = sum(p.numel() for p in parameters()) if callable(parameters) else 0
        self.logger.info('\n' + generate_display_art())
        self.logger.info('\n' + '*' * 89 + f'\n TIME: {__time}')
        # parse mode
        algo_info = None
        if mode == 'OPT':
            self.logger.info(' TASK: Structure Optimization (minimize) <<')
            algo_info = self.RELAXATION["ALGO"]
        elif mode == 'TS':
            self.logger.info(' TASK: Structure Optimization (TS) <<')
            algo_info = self.TRANSITION_STATE["ALGO"]
        elif mode == 'MD':
            self.logger.info(' TASK: Molecular Dynamics <<')
            algo_info = f"{self.MD["ENSEMBLE"]} Ensemble"
        elif mode == 'NEB':
            self.logger.info(' TASK: Nudged Elastic Band Transition State Search <<')
            algo_info = self.NEB.get('ALGO', 'CI-NEB')
        elif mode == 'CMD':
            self.logger.info(' TASK: Constrained Molecular Dynamics <<')
            algo_info = f"{self.MD["ENSEMBLE"]} Ensemble"
        elif mode == 'VIB':
            self.logger.info(' TASK: Vibrational Analysis (Harmonic) <<')
            vibration_method = self.VIBRATION.get('METHOD', 'EnergyDiff')
            algo_info = {
                'EnergyDiff': 'Energy Finite Difference',
                'GradDiff': 'Gradient Finite Difference',
                'Autograd': 'Automatic Differentiation',
                'Coord': 'Energy Finite Difference',
                'Grad': 'Automatic Differentiation',
            }.get(vibration_method, vibration_method)
        elif mode == 'MC':
            self.logger.info(' TASK: Monte Carlo <<')
            algo_info = self.MC["TYPE"]
        elif mode == 'TRAIN':
            self.logger.info(' TASK: TRAINING & VALIDATION <<')
        elif mode == 'PREDICT':
            self.logger.info(' TASK: Predict <<')
        else:
            self.logger.info(' TASK: Unknown Mode <<')
        # mode end
        if (self.START == 0) or (self.START == 'from_scratch'):
            self.logger.info(' FROM_SCRATCH <<')
        elif (self.START == 1) or (self.START == 'resume'):
            self.logger.info(' RESUME <<')
        elif (self.START == 2) or (self.START == 'param_only'):
            self.logger.info(' LOAD_PARAMETER <<')
        self.logger.info(f' COMMENTS: {self.COMMENTS}')
        self.logger.info(f' I/O INFORMATION:')
        self.logger.info(f'\tVERBOSITY LEVEL: {self.VERBOSE}')
        if not self.REDIRECT:
            self.logger.info('\tLOG WILL OUTPUT TO STDOUT')
        else:
            output_file = os.path.join(self.OUTPUT_PATH, f'{time.strftime("%Y%m%d_%H_%M_%S")}_{self.OUTPUT_POSTFIX}.out')
            self.logger.info(f'\tLOG WILL OUTPUT TO {output_file}')  # type: ignore
        if (self.START == 2) or (self.START == 'param_only'):
            self.logger.info(f'\tMODEL PARAMETERS LOAD FROM: {self.LOAD_CHK_FILE_PATH}')
        elif (self.START == 1) or (self.START == 'resume'):
            self.logger.info(f'\tMODEL CHECKPOINT FILE LOAD FROM: {self.LOAD_CHK_FILE_PATH}')
        if mode == 'TRAIN': self.logger.info(f'\tCHECKPOINT FILE SAVE TO: {self.CHK_SAVE_PATH}_{self.CHK_SAVE_POSTFIX}')
        self.logger.info(f' MODEL NAME: {self.MODEL_NAME}')
        self.logger.info(f' MODEL INFORMATION:')
        self.logger.info(f'\tTOTAL PARAMETERS: {para_count}')
        if mode == 'TRAIN':
            parameters = getattr(_model, 'parameters', None)
            para_count_train = sum(p.numel() for p in parameters() if p.requires_grad) if callable(parameters) else 0
            self.logger.info(f'\tTOTAL TRAINABLE PARAMETERS: {para_count_train}')
        if self.VERBOSE > 1:
            self.logger.info(f'\tHYPER-PARAMETERS:')
            model_config = self.MODEL_CONFIG if model_hyperparam is None else model_hyperparam['MODEL_CONFIG']
            if model_config is None:
                model_config = dict()
            for hp, hpv in model_config.items():
                self.logger.info(f'\t\t{hp}: {hpv}')
            if isinstance(checkpoint_hyperparam, dict):
                checkpoint_train = checkpoint_hyperparam.get('TRAIN')
                if isinstance(checkpoint_train, dict):
                    self.logger.info('\tCHECKPOINT TRAINING HYPER-PARAMETERS (metadata only):')
                    for hp, hpv in checkpoint_train.items():
                        self.logger.info(f'\t\t{hp}: {hpv}')

        self.logger.info(f' TASK WILL RUN ON {self.DEVICE}')
        if mode == 'TRAIN':
            self.logger.info(f' LOSS FUNCTION: {self.loss_name}')
            if len(self.METRICS) > 0:
                self.logger.info(f" # note that `METRICS` only counts the data of last true batch instead of accumulated ones.")
                with _LoggingEnd(self.log_handler):
                    self.logger.info(f' METRICS: ')
                    for _name in self.METRICS.keys():
                        self.logger.info(f'{_name}  ')
                self.logger.info('')
            else:
                self.logger.info(' METRICS: None')
            self.logger.info(f' OPTIMIZER INFORMATION:')
            __opt_repr = re.split(
                r'\(\n|\)$|\s{2,}|\n',
                repr(self.OPTIMIZER(list(th.zeros(1)), **self.OPTIM_CONFIG))
            )
            self.logger.info(f'\tOPTIMIZER: {__opt_repr[0]}')
            if (self.VERBOSE > 1) and hasattr(self, '_layerwise_opt_configs'):
                if self._layerwise_opt_configs is not None:
                    _layer_grp_name = list(self._layerwise_opt_configs.keys())
                else:
                    _layer_grp_name = None
                kk = 0
                for __partt in __opt_repr[1:-2]:
                    if __partt.startswith('Parameter Group'):
                        self.logger.info(f'\t{__partt}')
                        if self._layerwise_opt_configs is not None:
                            self.logger.info(
                                f'\t\tcontaining layers: {
                                _layer_grp_name[kk].pattern if kk < len(_layer_grp_name) else "all remaining layers"
                                }'
                            )
                            kk += 1
                    else:
                        self.logger.info(f'\t\t{__partt}')
                del kk, _layer_grp_name
            if self.LR_SCHEDULER is not None:
                self.logger.info(f'\tLR_SCHEDULER: {str(self.LR_SCHEDULER)}')
                self.logger.info(f'\tLR_SCHEDULER CONFIG:')
                for hp, hpv in self.LR_SCHEDULER_CONFIG.items(): self.logger.info(f'\t\t{hp}: {hpv}')
            else:
                self.logger.info('\tLR_SCHEDULER: None')
            if self.GRAD_CLIP:
                self.logger.info(f'\tGRAD_CLIP: True')
                self.logger.info(f'\tGRAD_CLIP_MAX_NORM: {self.GRAD_CLIP_MAX_NORM:<.2f}')
                if len(self.GRAD_CLIP_CONFIG) > 0: self.logger.info(f'\tGRAD_CLIP_CONFIG: {self.GRAD_CLIP_CONFIG}')
            else:
                self.logger.info(f'\tGRAD_CLIP: False')
            if self.EMA:
                self.logger.info(f'\tEXPONENTIAL MOVING AVERAGE (EMA): True')
                self.logger.info(f'\tEMA_DECAY: {self.EMA_DECAY:<.5f}')
                self.logger.info(
                    f'\tNOTE: `best_checkpoint` will save with EMA parameters, while `checkpoint` and `stop_checkpoint` will not.'
                )
            else:
                self.logger.info(f'\tEXPONENTIAL MOVING AVERAGE (EMA): False')
            self.logger.info(f' ITERATION INFORMATION:')
            self.logger.info(f'\tEPOCH: {self.EPOCH}\n\tBATCH SIZE: {self.BATCH_SIZE}\n\tVALID BATCH SIZE: {self.VAL_BATCH_SIZE}' +
                             f'\n\tGRADIENT ACCUMULATION STEPS: {self.ACCUMULATE_STEP}\n\tEVAL PER {self.VAL_PER_STEP} STEPS\n' +
                             '*' * 89 + '\n' + 'ENTERING MAIN LOOP...')
        else:
            if self.SAVE_PREDICTIONS:
                self.logger.info(f' PREDICTIONS WILL SAVE TO {self.PREDICTIONS_SAVE_FILE}')
            else:
                self.logger.info(f' PREDICTIONS WILL SAVE IN MEMORY AND RETURN AS A VARIABLE.')
            self.logger.info(f' ITERATION INFORMATION:')
            # ALGORITHM PRINT
            if algo_info is not None:
                self.logger.info(f'\tALGORITHM: {algo_info}')
            for _algo_conf_name, _algo_conf in algo_config.items():
                self.logger.info(f'\t{_algo_conf_name}: {_algo_conf}')
            n_samp = 'Unknown' if n_samp is None else n_samp
            self.logger.info(f'\tBATCH SIZE: {self.BATCH_SIZE}' +
                             f'\n\tTOTAL SAMPLE NUMBER: {n_samp}\n' +
                             '*' * 89 + '\n' + 'ENTERING MAIN LOOP...')

    def fixation_resolve(self):
        """
        resolving fixation information.
        Returns:

        """
        if self.FIXATIONS is None:
            raise ValueError(f'No fixation information is available for fixation resolving.')

        MODE_DICT = {'FIX':'fix', 'INV_FIX':'inv_fix', 'FREE':'free'}
        SELECT_DICT = {'ELEMENT': 'select_element', 'HEIGHT': 'select_height', 'INDEX': 'atom_index'}

        fix_mode_list = list()
        for k, v in self.FIXATIONS.items():
            if k not in MODE_DICT:
                raise ValueError(f'Unknown fixation mode: {k}')
            key = MODE_DICT[k]
            _tmp_dict = dict()
            for fix_info, fix_val in v.items():
                if fix_info not in SELECT_DICT:
                    raise ValueError(f'Unknown fixation config: {fix_info}')
                _tmp_dict[SELECT_DICT[fix_info]] = fix_val
            _tmp_dict['select_mode'] = key
            # put the inv_fix to the 1st to avoiding overriding
            if key == 'inv_fix':
                fix_mode_list = [_tmp_dict, ] + fix_mode_list
            else:
                fix_mode_list.append(_tmp_dict)

        return fix_mode_list

    def reset_logger(self):
        """
        Reset logger & its handlers.
        Returns: None

        """
        # logging
        # logging.getLogger().disabled = True
        self.logger = logging.getLogger('Main')
        self.logger.propagate = False
        is_debug = getattr(self.logger, 'DEBUG_MODE', False)
        if is_debug:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)
        # remove existing handlers
        for _hdl in list(self.logger.handlers):
            self.logger.removeHandler(_hdl)
            try:
                _hdl.close()
            except Exception as ehdl:
                warnings.warn(f'Failed to close handler {_hdl}: {ehdl}', RuntimeWarning)
        formatter = logging.Formatter('%(message)s')
        if self.REDIRECT:
            output_file = os.path.join(self.OUTPUT_PATH, f'{time.strftime("%Y%m%d_%H_%M_%S")}_{self.OUTPUT_POSTFIX}.out')
            # check whether path exists
            if not os.path.isdir(self.OUTPUT_PATH): os.makedirs(self.OUTPUT_PATH)
            if os.path.lexists(output_file):
                backup_path = backup_output(output_file, 'file')
                message = raise_output_backup_warning(output_file, backup_path)
                self.logger.warning(message)
            # set log handler
            self.log_handler = logging.FileHandler(output_file, 'w', delay=True)
            self.log_handler.setLevel(logging.INFO)
            self.log_handler.setFormatter(formatter)
        else:
            self.log_handler = logging.StreamHandler(stream=sys.stdout)
            self.log_handler.setLevel(logging.INFO)
            self.log_handler.setFormatter(formatter)
        if not has_any_handler(self.logger): self.logger.addHandler(self.log_handler)

    def reload_config(self, config_file_path: str| None = None) -> None:
        """Reload and validate API configuration from a YAML input file.

        Known path fields are resolved relative to the input file by the same
        helper used by the command-line entry point.

        Args:
            config_file_path: Input path to load. ``None`` reuses
                ``self.config_file``.

        Returns:
            None.

        Raises:
            FileNotFoundError: If the selected input file does not exist.
            TypeError: If a typed configuration field has an invalid type.
            ValueError: If the YAML document or a configuration value is
                invalid.
        """
        # load config file
        config_file_path = self.config_file if config_file_path is None else config_file_path
        self.config = load_input_config(config_file_path)
        md_config = self.config.get('MD')
        if isinstance(md_config, dict):
            thermostat_config = md_config.get('THERMOSTAT_CONFIG')
            if isinstance(thermostat_config, dict):
                md_config['THERMOSTAT_CONFIG'] = {
                    str(key).lower(): value for key, value in thermostat_config.items()
                }

        # global information
        self.START = self.config.get('START', CONFIG_DEFAULTS['START'])
        if self.START != 'from_scratch' and self.START != 0:
            self.LOAD_CHK_FILE_PATH: str = self.config['LOAD_CHK_FILE_PATH']
            if not isinstance(self.LOAD_CHK_FILE_PATH, str): raise TypeError('LOAD_CHK_FILE_PATH must be a str.')
            self.STRICT_LOAD: bool = self.config.get('STRICT_LOAD', True)
            if not isinstance(self.STRICT_LOAD, bool): raise TypeError(f'STRICT_LOAD must be a boolean, but got {type(self.STRICT_LOAD)}')
        self.COMMENTS: str = self.config.get('COMMENTS', 'None.')
        self.VERBOSE: int = int(self.config.get('VERBOSE', CONFIG_DEFAULTS['VERBOSE']))
        self.DEVICE: str|th.device = self.config.get('DEVICE', CONFIG_DEFAULTS['DEVICE'])
        self.BATCH_SIZE: int = self.config.get('BATCH_SIZE', CONFIG_DEFAULTS['BATCH_SIZE'])
        self.N_BATCH_BLOCK = int(self.config.get(
            'N_BATCH_BLOCK', CONFIG_DEFAULTS['N_BATCH_BLOCK']
        ))
        self.SPLITTER = self.config.get('SPLITTER', CONFIG_DEFAULTS['SPLITTER'])
        self.GRAD_SPLITTER = self.config.get(
            'GRAD_SPLITTER', CONFIG_DEFAULTS['GRAD_SPLITTER']
        )
        self.SPLITTER_FILE = self.config.get(
            'SPLITTER_FILE', CONFIG_DEFAULTS['SPLITTER_FILE']
        )
        self.SPLITTER_NAME = self.config.get(
            'SPLITTER_NAME', CONFIG_DEFAULTS['SPLITTER_NAME']
        )
        self.GRAD_SPLITTER_FILE = self.config.get(
            'GRAD_SPLITTER_FILE', CONFIG_DEFAULTS['GRAD_SPLITTER_FILE']
        )
        self.GRAD_SPLITTER_NAME = self.config.get(
            'GRAD_SPLITTER_NAME', CONFIG_DEFAULTS['GRAD_SPLITTER_NAME']
        )

        # model info
        self.MODEL_NAME: str = self.config.get('MODEL_NAME', 'Untitled')
        if not isinstance(self.MODEL_NAME, str): raise TypeError('MODEL_NAME must be a str.')
        model_config = self.config.get('MODEL_CONFIG')
        self._MODEL_CONFIG_FROM_CHECKPOINT = model_config is None
        self.MODEL_CONFIG = model_config
        if self.MODEL_CONFIG is not None and not isinstance(self.MODEL_CONFIG, Dict):
            raise ValueError('MODEL_CONFIG must be a dictionary or null.')
        self.MODEL_TYPE = str(self.config.get('MODEL_TYPE', CONFIG_DEFAULTS['MODEL_TYPE'])).lower()
        if self.MODEL_TYPE not in self._CURRENT_MODEL_TYPES:
            raise ValueError(
                f"`MODEL_TYPE` must be one of {self._CURRENT_MODEL_TYPES}, "
                f"but got {self.MODEL_TYPE}."
            )
        self.MODEL_WRAPPER_CONFIG = self.config.get('MODEL_WRAPPER_CONFIG')
        if self.MODEL_WRAPPER_CONFIG is None:
            self.MODEL_WRAPPER_CONFIG = dict()
        if not isinstance(self.MODEL_WRAPPER_CONFIG, Dict):
            raise TypeError('`MODEL_WRAPPER_CONFIG` must be a dictionary.')
        self.MODEL_WRAPPER_FILE = self.config.get('MODEL_WRAPPER_FILE', None)
        self.MODEL_WRAPPER_NAME = self.config.get('MODEL_WRAPPER_NAME', None)
        if self.MODEL_WRAPPER_FILE is not None and not isinstance(self.MODEL_WRAPPER_FILE, str):
            raise TypeError('`MODEL_WRAPPER_FILE` must be a string or null.')
        if self.MODEL_WRAPPER_NAME is not None and not isinstance(self.MODEL_WRAPPER_NAME, str):
            raise TypeError('`MODEL_WRAPPER_NAME` must be a string or null.')
        if self.MODEL_TYPE != 'custom' and (self.MODEL_WRAPPER_FILE is not None or self.MODEL_WRAPPER_NAME is not None):
            warnings.warn(
                '`MODEL_WRAPPER_FILE` and `MODEL_WRAPPER_NAME` are only used with '
                '`MODEL_TYPE=custom`.',
                RuntimeWarning,
                stacklevel=2,
            )

        # output info
        self.REDIRECT = self.config.get('REDIRECT', True)
        self.SAVE_PREDICTIONS = self.config.get('SAVE_PREDICTIONS', True)
        if not isinstance(self.SAVE_PREDICTIONS, bool):
            raise TypeError(f'SAVE_PREDICTIONS must be a boolean, but got {type(self.SAVE_PREDICTIONS)}.')
        self._PREDICTIONS_SAVE_FILE = self.config.get('PREDICTIONS_SAVE_FILE')
        if self._PREDICTIONS_SAVE_FILE is None:
            self._PREDICTIONS_SAVE_FILE = os.path.join(
                self.config['OUTPUT_ROOT'], 'results', 'result'
            )
        if self.SAVE_PREDICTIONS:
            if not isinstance(self._PREDICTIONS_SAVE_FILE, str):
                raise TypeError(
                    f'`PREDICTIONS_SAVE_FILE` must be a string when `SAVE_PREDICTIONS` is true, '
                    f'but got {type(self._PREDICTIONS_SAVE_FILE)}.'
                )
            if os.path.lexists(self._PREDICTIONS_SAVE_FILE):
                old_path = self._PREDICTIONS_SAVE_FILE
                backup_path = backup_output(old_path, 'file')
                message = raise_output_backup_warning(old_path, backup_path)
                if self.logger is None:
                    self._pending_output_warnings.append(message)
                else:
                    self.logger.warning(message)
        else:
            self._PREDICTIONS_SAVE_FILE = None
        if self.SAVE_PREDICTIONS:
            os.makedirs(os.path.dirname(self.PREDICTIONS_SAVE_FILE) or '.', exist_ok=True)
        if not isinstance(self.REDIRECT, bool): raise TypeError('REDIRECT must be a boolean.')
        if self.REDIRECT:
            self.OUTPUT_PATH = self.config.get('OUTPUT_PATH')
            if self.OUTPUT_PATH is None:
                self.OUTPUT_PATH = os.path.join(self.config['OUTPUT_ROOT'], 'logs')
            self.OUTPUT_POSTFIX = self.config.get('OUTPUT_POSTFIX', CONFIG_DEFAULTS['OUTPUT_POSTFIX'])

        # debug mode
        self.DEBUG_MODE = self.config.get('DEBUG_MODE', False)
        if not isinstance(self.DEBUG_MODE, bool): raise TypeError('DEBUG_MODE must be a boolean.')
        self.CHECK_NAN = self.config.get('CHECK_NAN', True)
        if not isinstance(self.CHECK_NAN, bool): raise TypeError('CHECK_NAN must be a boolean.')

        # loading atoms fixation info.
        self.FIXATIONS = self.config.get('FIXATIONS', None)

        # If Train
        self.TRAIN = self.config.get('TRAIN', None)

        # If Structure opt.
        self.RELAXATION = self.config.get('RELAXATION', None)
        self.TRANSITION_STATE = self.config.get('TRANSITION_STATE', None)

        # If Molecular Dynamics
        self.MD = self.config.get('MD', None)

        # NEB Transition State Search
        self.NEB = self.config.get('NEB', None)

        # If Vibration Calc.
        self.VIBRATION = self.config.get('VIBRATION', None)

        # If Monte Carlo
        self.MC = self.config.get('MC', None)

    @property
    def PREDICTIONS_SAVE_FILE(self):
        return self._PREDICTIONS_SAVE_FILE


class _BaseAPI(_CONFIGS):
    """Shared model and data-protocol support for numerical APIs.

    The task classes retain their algorithms, while this base class owns the
    model lifecycle and the distinction between graph and direct function
    wrappers. DGL remains in the source tree for reference but is no longer an
    accepted execution backend.
    """

    @staticmethod
    def _validate_data_type(data_type: str) -> str:
        """Validate the supported graph data representation.

        Args:
            data_type: Graph container name supplied by a task API.

        Returns:
            The normalized lower-case data type.

        Raises:
            TypeError: If ``data_type`` is not a string.
            NotImplementedError: If the deprecated DGL representation is used.
            ValueError: If the data type is unknown.
        """
        if not isinstance(data_type, str):
            raise TypeError(f'`data_type` must be a string, but got {type(data_type)}.')
        normalized = data_type.lower()
        if normalized == 'dgl':
            raise NotImplementedError(
                'DGL support is deprecated and no longer available; use data_type="pyg".'
            )
        if normalized != 'pyg':
            raise ValueError(f'Unsupported `data_type` {data_type!r}; expected "pyg".')
        return normalized

    def _load_chk(self, path: str | None = None):
        """Load a checkpoint once and split metadata, model parameters, and training state."""
        load_path = self.LOAD_CHK_FILE_PATH if path is None else path
        chk_data = th.load(load_path, weights_only=True)
        if not isinstance(chk_data, dict):
            raise TypeError(f'Checkpoint must contain a dictionary, but got {type(chk_data)}.')
        if 'model_state_dict' not in chk_data:
            raise KeyError(f'Checkpoint `{load_path}` does not contain `model_state_dict`.')
        chk_hyperparam = chk_data.get('buctoolkit_hyperparameters', None)
        chk_model_param = chk_data['model_state_dict']
        chk_train_state = {
            key: chk_data.get(key)
            for key in ('epoch', 'val_loss', 'optimizer_state_dict', 'lr_scheduler_state_dict')
        }
        return chk_hyperparam, chk_model_param, chk_train_state

    @staticmethod
    def _merge_model_hyperparameters(input_config: Dict[str, Any], chk_config: Dict[str, Any], path: str = ''):
        merged = copy.deepcopy(input_config)
        conflicts = []
        union_notes = []
        for key, chk_value in chk_config.items():
            key_path = f'{path}.{key}' if path else str(key)
            if key not in input_config:
                merged[key] = copy.deepcopy(chk_value)
                union_notes.append(f'{key_path}: checkpoint-only, using checkpoint={chk_value!r}')
            elif isinstance(input_config[key], dict) and isinstance(chk_value, dict):
                merged[key], nested_conflicts, nested_notes = _BaseAPI._merge_model_hyperparameters(
                    input_config[key], chk_value, key_path
                )
                conflicts.extend(nested_conflicts)
                union_notes.extend(nested_notes)
            elif input_config[key] != chk_value:
                merged[key] = copy.deepcopy(chk_value)
                conflicts.append(f'{key_path}: input={input_config[key]!r}, checkpoint={chk_value!r}')
        for key, input_value in input_config.items():
            if key not in chk_config:
                key_path = f'{path}.{key}' if path else str(key)
                union_notes.append(f'{key_path}: input-only, using input={input_value!r}')
        return merged, conflicts, union_notes

    def _checkpoint_hyperparameters(self, chk_hyperparam):
        """Merge checkpoint MODEL metadata with input MODEL configuration.

        ``MODEL_CONFIG: null`` (or an omitted field) means that the model
        configuration is supplied by the checkpoint when available.  An
        explicitly provided mapping continues to use the normal recursive
        conflict-resolution strategy.
        """
        input_hyperparam = self._current_model_hyperparameters()
        if chk_hyperparam is None:
            self.logger.info('Checkpoint hyperparameters were not found; input MODEL configuration will be used.')
            return input_hyperparam
        if not isinstance(chk_hyperparam, dict):
            self.logger.warning('Checkpoint hyperparameters have an invalid format; input MODEL configuration will be used.')
            return input_hyperparam
        chk_model = chk_hyperparam.get('MODEL', {})
        if not isinstance(chk_model, dict):
            self.logger.warning('Checkpoint MODEL hyperparameters have an invalid format; input MODEL configuration will be used.')
            return input_hyperparam
        chk_model_for_merge = chk_model
        if self._MODEL_CONFIG_FROM_CHECKPOINT:
            checkpoint_model_config = chk_model.get('MODEL_CONFIG')
            if isinstance(checkpoint_model_config, dict):
                input_hyperparam['MODEL_CONFIG'] = copy.deepcopy(checkpoint_model_config)
            else:
                chk_model_for_merge = {
                    key: value for key, value in chk_model.items()
                    if key != 'MODEL_CONFIG'
                }
                if checkpoint_model_config is not None:
                    self.logger.warning(
                        'Checkpoint MODEL_CONFIG has an invalid format; input MODEL configuration will be used.'
                    )
        merged, conflicts, union_notes = self._merge_model_hyperparameters(input_hyperparam, chk_model_for_merge)
        if conflicts:
            self.logger.warning(
                'Checkpoint MODEL hyperparameters differ from input; checkpoint values will be used:\n'
                + '\n'.join(f'  {conflict}' for conflict in conflicts)
            )
        if union_notes and self.VERBOSE > 1:
            self.logger.info(
                'Checkpoint MODEL hyperparameters were merged by union:\n'
                + '\n'.join(f'  {note}' for note in union_notes)
            )
        return merged

    def _current_model_hyperparameters(self) -> Dict[str, Any]:
        return {
            'MODEL_TYPE': self.MODEL_TYPE,
            'MODEL_CONFIG': self.MODEL_CONFIG,
            'MODEL_WRAPPER_CONFIG': self.MODEL_WRAPPER_CONFIG,
        }

    def _instantiate_model(self, model: Any, hyperparam: Dict[str, Any] | None = None) -> Any:
        """Instantiate the configured model or the built-in VASP wrapper.

        Args:
            model: Uninstantiated model class used by graph/custom modes.

        Returns:
            An instantiated base model. For VASP this is already a wrapper.
        """
        if hyperparam is None:
            hyperparam = {
                'MODEL_TYPE': self.MODEL_TYPE,
                'MODEL_CONFIG': self.MODEL_CONFIG,
                'MODEL_WRAPPER_CONFIG': self.MODEL_WRAPPER_CONFIG,
            }
        model_type = hyperparam['MODEL_TYPE']
        model_config = hyperparam['MODEL_CONFIG']
        model_wrapper_config = hyperparam['MODEL_WRAPPER_CONFIG']
        if model_config is None:
            model_config = dict()
        if model_type == 'vasp':
            from BUCToolkit.utils.model_wrappers import VASP_PluginModel
            return VASP_PluginModel(**model_wrapper_config)
        if model_type == 'mace':
            from BUCToolkit.utils.model_wrappers import MACEWrapper
            return MACEWrapper(**model_config)
        return model(**model_config)

    def _build_model_wrapper(
            self,
            model: Any,
            regular_batch: bool = False,
            hyperparam: Dict[str, Any] | None = None,
    ) -> _BaseWrapper:
        """Create the configured function wrapper around an instantiated model.

        ``N_BATCH_BLOCK > 0`` wraps supported model evaluators with a blocked
        wrapper. Unsupported evaluators emit a warning and remain unblocked.

        Args:
            model: Instantiated base model, or the VASP wrapper itself.
            regular_batch: Select the vibration-analysis PyG batch adapter.
            hyperparam: Effective model hyperparameters.

        Returns:
            A wrapper exposing the standard ``Energy`` and ``Grad`` protocol.
        """
        if hyperparam is None:
            hyperparam = {
                'MODEL_TYPE': self.MODEL_TYPE,
                'MODEL_WRAPPER_CONFIG': self.MODEL_WRAPPER_CONFIG,
            }
        model_type = hyperparam['MODEL_TYPE']
        model_wrapper_config = hyperparam['MODEL_WRAPPER_CONFIG']
        n_batch_block = getattr(self, 'N_BATCH_BLOCK', -1)
        blocking_warning = (
            '`N_BATCH_BLOCK` is set but no supported splitter is available '
            'for this model wrapper; continuing without model-evaluation '
            'blocking.'
        )

        if model_type == 'vasp':
            # External calculators require a fresh process for each loader
            # batch.  The dedicated loader invokes this callback at its batch
            # boundary without adding cleanup code to every task API.
            from BUCToolkit.api.DataLoaders import ExtProcDataLoader, PyGDataLoader
            if self._data_loader is PyGDataLoader:
                self._data_loader = ExtProcDataLoader
            if self._data_loader is not ExtProcDataLoader:
                raise ValueError(
                    'VASP models require `ExtProcDataLoader` so each external '
                    'process is released before the next structure.'
                )
            self._data_loader_configs = {
                **self._data_loader_configs,
                'signal_function': model.close,
            }
            if n_batch_block > 0:
                try:
                    get_splitter('vasp')
                except ValueError:
                    warnings.warn(
                        blocking_warning, RuntimeWarning, stacklevel=2
                    )
            return model
        if model_type == 'custom':
            if self.MODEL_WRAPPER_FILE is None and self.MODEL_WRAPPER_NAME is None:
                if isinstance(model, _BaseWrapper):
                    wrapper = model
                else:
                    raise ValueError(
                        '`MODEL_TYPE=custom` requires both `MODEL_WRAPPER_FILE` and '
                        '`MODEL_WRAPPER_NAME`, unless the supplied model already '
                        'implements `_BaseWrapper`.'
                    )
            else:
                if self.MODEL_WRAPPER_FILE is None or self.MODEL_WRAPPER_NAME is None:
                    raise ValueError(
                        '`MODEL_WRAPPER_FILE` and `MODEL_WRAPPER_NAME` must be '
                        'provided together for a file-based custom wrapper.'
                    )
                from BUCToolkit.cli.main import load_model
                wrapper_class = load_model(self.MODEL_WRAPPER_FILE, self.MODEL_WRAPPER_NAME)
                wrapper = wrapper_class(model, **model_wrapper_config)
                if not isinstance(wrapper, _BaseWrapper):
                    raise TypeError(
                        'A custom model wrapper must inherit from `_BaseWrapper`, '
                        f'but got {type(wrapper)}.'
                    )
            if n_batch_block <= 0 or isinstance(wrapper, _BlockedWrapper):
                return wrapper
            # If the inner batch BLOCK is toggled on
            func_keyword = str(getattr(self, 'SPLITTER', 'auto')).lower()
            grad_keyword = str(getattr(self, 'GRAD_SPLITTER', 'auto')).lower()
            func_file = getattr(self, 'SPLITTER_FILE', None)
            func_name = getattr(self, 'SPLITTER_NAME', None)
            grad_file = getattr(self, 'GRAD_SPLITTER_FILE', None)
            grad_name = getattr(self, 'GRAD_SPLITTER_NAME', None)
            try:
                if func_keyword == 'custom':
                    if func_file is None or func_name is None:
                        raise ValueError(
                            '`SPLITTER=custom` requires both `SPLITTER_FILE` '
                            'and `SPLITTER_NAME`.'
                        )
                    func_splitter = get_splitter(func_name, func_file)
                else:
                    func_splitter = get_splitter(func_keyword)
                if grad_keyword in ('auto', ''):
                    grad_splitter = func_splitter
                elif grad_keyword == 'custom':
                    if grad_file is None and grad_name is None:
                        grad_splitter = func_splitter
                    elif grad_file is None or grad_name is None:
                        raise ValueError(
                            '`GRAD_SPLITTER=custom` requires both '
                            '`GRAD_SPLITTER_FILE` and `GRAD_SPLITTER_NAME`, '
                            'or neither to reuse `SPLITTER`.'
                        )
                    else:
                        grad_splitter = get_splitter(grad_name, grad_file)
                else:
                    grad_splitter = get_splitter(grad_keyword)
                return make_block_wrapper(
                    wrapper,
                    func_splitter,
                    grad_splitter,
                    n_batch_block,
                    False,
                )
            except (
                    AttributeError,
                    FileNotFoundError,
                    ImportError,
                    TypeError,
                    ValueError,
            ) as error:
                warnings.warn(
                    f'{blocking_warning} ({error})',
                    RuntimeWarning,
                    stacklevel=2,
                )
                return wrapper
        if model_type == 'mace' or (
                getattr(self._data_loader, '__name__', None) == 'MACEDataLoader'
        ):  # if one uses MACEDataloader, he must use MACE model
            from BUCToolkit.api.DataLoaders import MACEDataLoader
            if self._data_loader is MACEDataLoader:
                # MACEDataLoader builds the MACE neighbor graph lazily from the
                # resolved model configuration.  Inject it here, where the
                # checkpoint-merged hyperparameters are already available, so
                # task APIs do not require users to pass the configuration to
                # every DataLoader constructor.  PyGDataLoader-based tasks
                # (Opt/MD/MC/Predictor/Vib) must not receive this keyword: the
                # MACE model wrapper converts their PyG batches itself.
                model_config = hyperparam.get('MODEL_CONFIG')
                if model_config is None:
                    model_config = getattr(self, 'MODEL_CONFIG', None)
                self._data_loader_configs = {
                    **(self._data_loader_configs or {}),
                    'model_config': model_config,
                }
            from BUCToolkit.utils.model_wrappers import MACEModelWrapper
            wrapper = MACEModelWrapper(model)
            # check the block scheme
            if n_batch_block <= 0:
                return wrapper
            if self._data_loader is MACEDataLoader:
                # MACEDataLoader build a fixed graph in priori,
                # which is hard to split into blocks, so skipped now.
                splitter_name = 'mace_training'
            else:
                splitter_name = 'pyg'
            try:
                splitter = get_splitter(splitter_name)
            except ValueError:
                warnings.warn(
                    blocking_warning, RuntimeWarning, stacklevel=2
                )
                return wrapper
            return make_block_wrapper(
                wrapper, splitter, splitter, n_batch_block, False
            )
        if model_type == 'pyg_multi':
            from BUCToolkit.utils.model_wrappers import Model_Wrapper_pyg_MultiDevice
            wrapper = Model_Wrapper_pyg_MultiDevice(model, **model_wrapper_config)
            if n_batch_block <= 0:
                return wrapper
            pyg = get_splitter('pyg')
            return make_block_wrapper(
                wrapper, pyg, pyg, n_batch_block, False
            )
        if regular_batch:
            wrapper = Model_Wrapper_regularBatch_pyg(model, **model_wrapper_config)
            if n_batch_block <= 0:
                return wrapper
            # Now we have not implemented the block split scheme for this wrapper
            try:
                splitter = get_splitter('regular_batch')
            except ValueError:
                warnings.warn(
                    blocking_warning, RuntimeWarning, stacklevel=2
                )
                return wrapper
            return make_block_wrapper(
                wrapper, splitter, splitter, n_batch_block, False
            )
        # otherwise, as the default, use pyg wrapper
        wrapper = Model_Wrapper_pyg(model, **model_wrapper_config)
        if n_batch_block <= 0:
            return wrapper
        pyg = get_splitter('pyg')
        return make_block_wrapper(
                wrapper, pyg, pyg, n_batch_block, False
            )

    def _set_data_type(self, data_type: str) -> None:
        """Store a validated graph data type on a task instance."""
        self.data_type = self._validate_data_type(data_type)


class ExpMovingAverage:
    """Apply an exponential moving average to model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow: Dict[str, th.Tensor] = {}
        self.backup: Dict[str, th.Tensor] = {}

        with th.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = param.detach().clone()

    @th.no_grad()
    def step(self):
        """Update EMA after an optimizer step."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.shadow[name].lerp_(param.detach(), 1.0 - self.decay)

    @th.no_grad()
    def apply(self):
        """Replace model parameters with EMA parameters for evaluation."""
        if self.backup:
            raise RuntimeError("EMA parameters have already been applied.")

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.detach().clone()
                param.copy_(self.shadow[name])

    @th.no_grad()
    def restore(self):
        """Restore the model parameters saved by apply()."""
        if not self.backup:
            return

        try:
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    if name not in self.backup:
                        warnings.warn(f"Parameter {name} is not in backup!")
                        continue
                    param.copy_(self.backup[name])
        finally:
            self.backup.clear()


class DumpStructures:
    """
    Dump structures calculated by `Predictor`, `StructureOptimization`, etc.
    Use the `ArrayDumper` as the backend, which dump structure information into binary file.
    """
    def __init__(self, path:str|None=None):
        """
        Args:
            path: the path to dump structures. If None, structures will always store in memory.
        """
        self.dumper = structures_io_dumper(path, 'x', )
        self._step = self._first_step
        self._has_initialized = False

    def initialize(self):
        self.dumper.initialize()

    @staticmethod
    def _exit(errt = None, errv = None, tr = None):
        if errt is not None:
            raise errt(f'{errv}, {tr}')

    @staticmethod
    def _reformat(
            batch_indices: List,
            idx: List[str],
            elements: th.Tensor,
            cells: th.Tensor | np.ndarray,
            pos: th.Tensor,
            fixations: th.Tensor,
            energies: th.Tensor,
            forces: th.Tensor,
    ):
        """
        Reformat input into dumping format.
        Args:
            batch_indices:
            idx:
            elements:
            cells:
            pos:
            fixations:
            energies:
            forces:

        Returns:
            batch_indices, idx, cells, elements, pos, fixations, energies, forces
        """
        # Postprocessing & save TODO: reformat it in future to apply to all functions.
        n_batch = len(batch_indices)
        batch_indices = np.array(batch_indices, dtype=np.int64)
        # try to automatically convert
        cells = cells.numpy(force=True).astype(np.float32) if isinstance(cells, th.Tensor) else np.asarray(cells, dtype=np.float32)
        try:
            cells = cells.reshape(n_batch, 3, 3)
        except:
            raise ValueError(f'`cells` is expected to have 3 dimensions (n_batch, 3, 3), but got {cells.shape}.')
        if len(idx) != n_batch:
            raise ValueError(f'The number of `idx` is expected to be batch size {n_batch}, but got {len(idx)}.')
        idx = np.array(idx, dtype='<U128')
        if elements.ndim == 2:
            elements = elements.squeeze(0)
        elif elements.ndim != 1:
            raise ValueError(f'`elements` should be a 1D array, but got {elements.shape}')
        elements = elements.numpy(force=True).astype(np.int64) if isinstance(elements, th.Tensor) else np.asarray(elements, dtype=np.int64)
        # pos_type = np.array(pos_type)
        if pos.ndim == 3:
            pos = pos.squeeze(0)
        elif pos.ndim != 2:
            raise ValueError(f'`pos` should be a 2D array, but got {pos.shape}')
        pos = pos.numpy(force=True).astype(np.float32) if isinstance(pos, th.Tensor) else np.asarray(pos, dtype=np.float32)
        if forces.ndim == 3:
            forces = forces.squeeze(0)
        if forces.shape != pos.shape:
            raise ValueError(f'`forces` should have the same shape as `pos`, but got {forces.shape} rather than {pos.shape}.')
        forces = forces.numpy(force=True).astype(np.float32) if isinstance(forces, th.Tensor) else np.asarray(forces, dtype=np.float32)
        if energies.ndim == 2:
            energies = energies.squeeze(0)
        elif energies.ndim != 1:
            raise ValueError(f'`energies` should be a 1D array, but got {energies.shape}')
        energies = energies.numpy(force=True)
        if fixations.ndim == 3:
            fixations = fixations.squeeze(0)
        if fixations.shape != pos.shape:
            raise ValueError(f'`fixations` should have the same shape as `pos`, but got {fixations.shape} rather than {pos.shape}.')
        fixations = fixations.numpy(force=True).astype(np.float32) if isinstance(fixations, th.Tensor) else np.asarray(fixations, dtype=np.float32)

        return batch_indices, idx, cells, elements, pos, fixations, energies, forces

    def _first_step(
            self,
            batch_indices: List,
            idx: List[str],
            elements: th.Tensor,
            cells: th.Tensor | np.ndarray,
            pos: th.Tensor,
            fixations: th.Tensor,
            energies: th.Tensor,
            forces: th.Tensor,
    ):
        """
        First step to initialize
        Args:
            batch_indices:
            idx:
            elements:
            cells:
            pos:
            fixations:
            energies:
            forces:

        Returns:

        """
        if self._has_initialized:
            self.initialize()
        batch_indices, idx, cells, elements, pos, fixations, energies, forces = self._reformat(
            batch_indices,
            idx,
            elements,
            cells,
            pos,
            fixations,
            energies,
            forces,
        )
        self.dumper.start_from_arrays(
            1, batch_indices, idx, cells, elements, pos, fixations, energies, forces,
            names=(
                'batch_indices', 'structure_ids', 'cell_vec', 'atomic_numbers',
                'X', 'fixed_mask', 'Energy', 'Force',
            ),
        )
        self.dumper.step(
            batch_indices, idx, cells, elements, pos, fixations, energies, forces
        )
        self._step = self._continue_step

    def _continue_step(
            self,
            batch_indices: List,
            idx: List[str],
            elements: th.Tensor,
            cells: th.Tensor | np.ndarray,
            pos: th.Tensor,
            fixations: th.Tensor,
            energies: th.Tensor,
            forces: th.Tensor,
    ):
        batch_indices, idx, cells, elements, pos, fixations, energies, forces = self._reformat(
            batch_indices,
            idx,
            elements,
            cells,
            pos,
            fixations,
            energies,
            forces,
        )
        self.dumper.start_from_arrays(
            1, batch_indices, idx, cells, elements, pos, fixations, energies, forces,
            names=(
                'batch_indices', 'structure_ids', 'cell_vec', 'atomic_numbers',
                'X', 'fixed_mask', 'Energy', 'Force',
            ),
        )
        self.dumper.step(
            batch_indices, idx, cells, elements, pos, fixations, energies, forces
        )

    def collect(
            self,
            batch_indices: List,
            idx: List[str],
            elements: th.Tensor,
            cells: th.Tensor | np.ndarray,
            pos: th.Tensor,
            fixations: th.Tensor,
            energies: th.Tensor,
            forces: th.Tensor,
    ):
        """
        Store structures into a `Structures` instance in the ARRAY FORMAT (Mode = 'A') as `self._structres`.
        Args:
            batch_indices: List, the list of atom numbers in each sample.
            idx: List[str],
            elements: th.Tensor[int] | List[List[int]], the atom-wise elements sequence
            cells: th.Tensor | np.ndarray,
            pos: th.Tensor,
            fixations: th.Tensor,
            energies: th.Tensor,
            forces: th.Tensor,

        Returns: None

        """
        try:
            # Postprocessing & save TODO: reformat it in future to apply to all functions.
            self._step(
                batch_indices,
                idx,
                elements,
                cells,
                pos,
                fixations,
                energies,
                forces,
            )

        except Exception as e:
            warnings.warn(f'Failed to collect structures due to ERROR: {e}')

    def flush(self):
        """
        dump the collected structures in `self._structures` into disk as memory-mapped files.
        Returns:

        """
        try:
            self.dumper.flush()
        except Exception as e:
            warnings.warn(f'Failed to flush structures due to ERROR: {e}')

    def close(self):
        self.dumper.close()


class PygBatchUpdater:
    """
    batch updater for torch-geometric objects.
    It can be directly called after initialization.
    Examples:
        ```
        updater = PygBatchUpdater()
        updater.initialize()
        optimizer = CG(...)
        optimizer.set_batch_updater(updater)
        optimizer.run(...)
        ```
    One can use `self.initialize()` to reset this updater.
    """

    def __init__(self):
        self.__check_old = None
        self.pygData = Batch

    def initialize(self):
        self.__check_old = None

    def _reallocate(
            self,
            converge_check: th.Tensor,
            func_args,
            func_kwargs,
            grad_func_args,
            grad_func_kwargs
    ):
        # main
        g = func_args[0]
        g_list = g.index_select(converge_check)
        g_new = self.pygData.from_data_list(g_list)
        self.__check_old = converge_check
        self.__g_old = g_new
        return (g_new,), func_kwargs, (g_new,), grad_func_kwargs

    def __call__(
            self,
            converge_check: th.Tensor,
            func_args,
            func_kwargs,
            grad_func_args,
            grad_func_kwargs
    ):
        # adding a buffer
        is_new = (self.__check_old is None) or (converge_check.shape != self.__check_old.shape)
        if is_new:
            if th.all(converge_check):  # if all are unconverged. usually occurred for new ones.
                self.__check_old = None
                return func_args, func_kwargs, grad_func_args, grad_func_kwargs
            else:
                self.__check_old = converge_check
                self.__g_old = func_args[0]
                return self._reallocate(converge_check, func_args, func_kwargs, grad_func_args, grad_func_kwargs)

        elif th.all(th.eq(self.__check_old, converge_check)):
            return (self.__g_old,), func_kwargs, (self.__g_old,), grad_func_kwargs
        else:
            return self._reallocate(converge_check, func_args, func_kwargs, grad_func_args, grad_func_kwargs)
