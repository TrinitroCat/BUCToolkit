"""
utils used for functions and models, including wrapper, preloader, etc.
"""
#  Copyright (c) 2024-2025.7.4, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: function_utils.py
#  Environment: Python 3.12

from typing import Tuple, Dict, List, Any, Mapping, Sequence, Callable
from abc import ABC, abstractmethod

import torch as th
import torch.nn as nn

__all__ = ['MeanModel', 'preload_func', 'make_block_wrapper']

class MeanModel(nn.Module):
    """
    calculate the mean value of multiple models as new output.

    Args:
        models: sequence of models
        hyperparams: hyperparameters of models. if Dict, all models would share the same hyperparameters.
    """
    def __init__(self, models: Tuple[Any, ...] | List[Any], hyperparams: Tuple[Dict, ...] | Dict, model_output_key: Tuple[str, ...] | None = None):
        super().__init__()
        if isinstance(hyperparams, Sequence):
            if len(models) != len(hyperparams):
                raise RuntimeError(f'Number of hyperparameters {len(hyperparams)} and models {len(models)} does not match.')
            self.models = nn.ModuleList([(models[_])(**hparams) for _, hparams in enumerate(hyperparams)])
        elif isinstance(hyperparams, Dict):
            self.models = nn.ModuleList([_model(**hyperparams) for _model in models])
        self.output_key = model_output_key

    def load_state_tuple(self, state_dict: Tuple[Mapping[str, Any]] | Mapping[str, Any], strict: bool = True, assign: bool = False):
        """

        Args:
            state_dict:
            strict:
            assign:

        Returns:

        """
        if not isinstance(state_dict, Mapping):
            _state_dict = dict()
            for i, stdict in enumerate(state_dict):
                _state_dict.update({f'models.{i}.{key}': val for key, val in stdict.items()})
        else:
            _state_dict = state_dict
        self.load_state_dict(_state_dict, strict, assign)

    def forward(self, X: Any):
        if self.output_key is None:
            y = 0.
            if self.training:
                pred_list = list()
                for mod in self.models:
                    res = mod(X)
                    pred_list.append(res)
                return pred_list
            else:
                for mod in self.models:
                    y = y + mod(X)
        else:
            y = {key: 0. for key in self.output_key}
            if self.training:
                pred_list = list()
                for mod in self.models:
                    res = mod(X)
                    pred_list.append(res)
                return pred_list
            else:
                l = len(self.models)
                for mod in self.models:
                    y = {key: y[key] + mod(X)[key]/l for key in self.output_key}

        return y


class _BaseWrapper(ABC):

    def __init__(self, model):
        self._model = model
        self.forces = None
        self._X_check_cache = None

    @abstractmethod
    def Energy(self, *args, **kwargs) -> th.Tensor:
        pass

    @abstractmethod
    def Grad(self, *args, **kwargs) -> th.Tensor:
        pass

    def to(self, *args, **kwargs):
        """
        wrap the `to` method of wrapped model. If the wrapped model has not `to` method, simply passed.
        Args:
            *args:
            **kwargs:

        Returns: the obj that the wrapped model would return

        """
        if hasattr(self._model, 'to') and callable(self._model.to):
            self._model = self._model.to(*args, **kwargs)

        return self

    def eval(self):
        """
        wrap the `eval` method of wrapped model. If the wrapped model has not `eval` method, simply passed.
        Returns: self

        """
        if hasattr(self._model, 'eval') and callable(self._model.eval):
            self._model.eval()
        return self

    def load_state_dict(self, *args, **kwargs):
        """Forward checkpoint loading when the wrapped object supports it.

        Wrappers around external numerical engines do not have trainable
        parameters. They silently ignore checkpoint requests so API code can
        use one lifecycle protocol for neural and non-neural models.
        """
        method = getattr(self._model, 'load_state_dict', None)
        if callable(method):
            return method(*args, **kwargs)
        return None

    def requires_grad_(self, *args, **kwargs):
        """Forward ``requires_grad_`` when the wrapped object supports it.

        Returns:
            This wrapper, matching :class:`torch.nn.Module` chaining semantics.
        """
        method = getattr(self._model, 'requires_grad_', None)
        if callable(method):
            method(*args, **kwargs)
        return self


def preload_func(func: Callable, device: Any) -> Callable:
    """
    Apply the `func.to(device)` and `func.eval()` methods to the input function if it has such method.
    if `func` is just a subclass of torch.nn.Module, `func.zero_grad()` will be called, too.
    Args:
        func:
        device:

    Returns: callable, the function self.

    """
    if isinstance(func, nn.Module):
        func = func.to(device)
        func.eval()
        func.zero_grad()
    else:
        if hasattr(func, 'to'):
            _ = func.to(device)
            func = _ if _ is not None else func
        if hasattr(func, 'eval'):
            func.eval()
        if hasattr(func, 'zero_grad'):
            func.zero_grad()

    return func

def compare_tensors(X1: th.Tensor, X2: th.Tensor):
    """Compare two tensors. Return True if they are the same, False otherwise."""
    char1 = (X1.untyped_storage().data_ptr(),
             X1.storage_offset(),
             tuple(X1.shape),
             tuple(X1.stride()),
             X1.device,
             X1.dtype)
    char2 = (X2.untyped_storage().data_ptr(),
             X2.storage_offset(),
             tuple(X2.shape),
             tuple(X2.stride()),
             X2.device,
             X2.dtype)

    return char1 == char2



class _BlockedWrapper(_BaseWrapper):
    """Shared state and lifecycle for blocked model wrappers.

    The base class owns the inner wrapper, splitter instances, and the
    one-evaluation gradient cache. Concrete subclasses decide whether
    ``Energy`` and ``Grad`` evaluate independently or as one paired model call.
    ``Energy`` and ``Grad`` remain abstract here so generic behavior is not
    coupled to specific model-wrapper semantics.

    Args:
        input_wrapper: Ordinary wrapper whose Energy/Grad are evaluated per
            block.
        splitter: Splitter assembling func/Energy outputs.
        grad_splitter: Splitter assembling Grad outputs.
        n_block: Maximum number of structures in each block.
        is_grad_func_contain_y: Whether the inner Grad expects the block energy
            after X.

    Attributes:
        input_wrapper: The wrapped ordinary wrapper.
        n_block: Maximum number of structures in each block.
        splitter: Splitter assembling func/Energy outputs.
        grad_splitter: Splitter assembling Grad outputs.
    """

    def __init__(
            self,
            input_wrapper: _BaseWrapper,
            splitter: Any,
            grad_splitter: Any,
            n_block: int = 1,
            is_grad_func_contain_y: bool = False,
    ) -> None:
        if not isinstance(input_wrapper, _BaseWrapper):
            raise TypeError(
                '`input_wrapper` must be a `_BaseWrapper`, but got '
                f'{type(input_wrapper)}.'
            )
        if n_block <= 0:
            raise ValueError(f'`n_block` must be positive, but got {n_block}.')

        super().__init__(getattr(input_wrapper, '_model', input_wrapper))
        self.input_wrapper = input_wrapper
        self.n_block = n_block
        self.splitter = splitter
        self.grad_splitter = grad_splitter
        self._is_grad_contains_y = bool(is_grad_func_contain_y)
        self._cache_X: th.Tensor | None = None
        self._cache_energy: th.Tensor | None = None
        self._cache_grad: th.Tensor | None = None

    def to(self, *args, **kwargs):
        """Forward ``to`` to the input wrapper and refresh the model handle."""
        self.input_wrapper.to(*args, **kwargs)
        self._model = getattr(self.input_wrapper, '_model', self._model)
        return self

    def eval(self):
        """Forward ``eval`` to the input wrapper."""
        self.input_wrapper.eval()
        return self

    def load_state_dict(self, *args, **kwargs):
        """Forward checkpoint loading to the input wrapper."""
        return self.input_wrapper.load_state_dict(*args, **kwargs)

    def requires_grad_(self, *args, **kwargs):
        """Forward ``requires_grad_`` to the input wrapper."""
        self.input_wrapper.requires_grad_(*args, **kwargs)
        self._model = getattr(self.input_wrapper, '_model', self._model)
        return self

    def purge_cache(self) -> None:
        """Release all cached evaluation results.

        Returns:
            None.
        """
        self._cache_X = None
        self._cache_energy = None
        self._cache_grad = None

    def _reset_splitters(self) -> None:
        """Restore both splitters to their initial state.

        Returns:
            None.
        """
        self.splitter.reset()
        self.grad_splitter.reset()

    def _recover_after_failure(self) -> None:
        """Reset splitter state and cache after a failed evaluation.

        Returns:
            None.
        """
        try:
            self._reset_splitters()
        finally:
            self.purge_cache()


class _GenericBlockedWrapper(_BlockedWrapper):
    """Blocked wrapper evaluating Energy and Grad independently.

    This path never invokes Grad from Energy. It is used for ``basic`` and
    custom non-DL wrappers whose Energy evaluation is not paired with force
    evaluation.

    Args:
        input_wrapper: Ordinary wrapper whose Energy/Grad are evaluated per
            block.
        splitter: Splitter assembling func/Energy outputs.
        grad_splitter: Splitter assembling Grad outputs.
        n_block: Maximum number of structures in each block.
        is_grad_func_contain_y: Whether the inner Grad expects the block energy
            after X.
    """

    def Energy(self, X: th.Tensor, *args: Any, **kwargs: Any) -> th.Tensor:
        """Evaluate full-batch energy by calling the inner Energy per block.

        Args:
            X: Coordinate batch.
            *args: Positional arguments forwarded to the inner Energy.
            **kwargs: Keyword arguments forwarded to the inner Energy.

        Returns:
            The assembled full-batch energy tensor.

        Raises:
            RuntimeError: If the block output is incomplete after Energy.
        """
        try:
            blocks = self.splitter.cut(X, None, args, kwargs)
            for block_x, block_args, block_kwargs in blocks:
                block_energy = self.input_wrapper.Energy(
                    block_x, *block_args, **block_kwargs
                )
                self.splitter.push(block_energy)
            if not self.splitter.is_output_completed:
                raise RuntimeError(
                    'The block output is incomplete after Energy evaluation.'
                )
            energy = self.splitter.take_output(dim=0)
        except Exception:
            self._recover_after_failure()
            raise
        return energy

    def Grad(self, X: th.Tensor, *args: Any, **kwargs: Any) -> th.Tensor:
        """Evaluate full-batch gradient by calling the inner Grad per block.

        Args:
            X: Coordinate batch.
            *args: Positional arguments forwarded to the inner Grad.
            **kwargs: Keyword arguments forwarded to the inner Grad.

        Returns:
            The assembled full-batch gradient tensor.

        Raises:
            TypeError: If ``X`` is not a tensor.
            RuntimeError: If the block output is incomplete after Grad.
        """
        if not th.is_tensor(X):
            raise TypeError(f'`X` must be a torch.Tensor, but got {type(X)}.')
        try:
            blocks = self.grad_splitter.cut(X, None, args, kwargs)
            for block_x, block_args, block_kwargs in blocks:
                block_grad = self.input_wrapper.Grad(
                    block_x, *block_args, **block_kwargs
                )
                self.grad_splitter.push(block_grad)
            if not self.grad_splitter.is_output_completed:
                raise RuntimeError(
                    'The block output is incomplete after Grad evaluation.'
                )
            grad = self.grad_splitter.take_output(dim=0)
        except Exception:
            self._recover_after_failure()
            raise
        return grad


class _PygBlockedWrapper(_BlockedWrapper):
    """Blocked wrapper for DL wrappers whose Energy yields forces too.

    The inner wrapper's ``Energy`` and ``Grad`` are evaluated in the same
    per-block loop so each block's force cache stays aligned with its
    coordinates. PyG, MACE, and multi-device wrappers use this paired path;
    ``is_grad_func_contain_y`` also requests it because Grad needs block energy.
    The arguments passed to Energy and Grad must describe the same block.

    Args:
        input_wrapper: Ordinary wrapper whose Energy/Grad are evaluated per
            block.
        splitter: Splitter assembling func/Energy outputs.
        grad_splitter: Splitter assembling Grad outputs.
        n_block: Maximum number of structures in each block.
        is_grad_func_contain_y: Whether the inner Grad expects the block energy
            after X.
    """

    def Energy(self, X: th.Tensor, *args: Any, **kwargs: Any) -> th.Tensor:
        """Evaluate paired full-batch energy and gradient block-wise.

        Args:
            X: Coordinate batch.
            *args: Positional arguments shared by inner Energy and Grad.
            **kwargs: Keyword arguments shared by inner Energy and Grad.

        Returns:
            The assembled full-batch energy tensor.

        Raises:
            ValueError: If func and grad block counts or X shapes differ.
            RuntimeError: If either splitter output is incomplete.
        """
        try:
            # for pyg wrapper convention, arg[0] should be the PyG Batch object.
            batch_scatter = getattr(args[0], 'batch', None) if len(args) > 0 else None
            batch_scatter = batch_scatter if isinstance(batch_scatter, th.Tensor) else None
            func_blocks = self.splitter.cut(
                X, None, args, kwargs, batch_scatter
            )
            grad_blocks = self.grad_splitter.cut(
                X, None, args, kwargs, batch_scatter
            )
            if len(func_blocks) != len(grad_blocks):
                raise ValueError(
                    'The block numbers of func and grad_func do not match: '
                    f'{len(func_blocks)}, {len(grad_blocks)}.'
                )
            for func_block, grad_block in zip(func_blocks, grad_blocks):
                func_x, func_args, func_kwargs = func_block
                grad_x, grad_args, grad_kwargs = grad_block
                if func_x.shape != grad_x.shape:
                    raise ValueError(
                        f"The variable X of function block ({func_x.shape}) does not match "
                        f"it of gradient block ({grad_x.shape})."
                    )
                block_energy = self.input_wrapper.Energy(
                    func_x, *func_args, **func_kwargs
                )
                self.splitter.push(block_energy)
                # if grad requires y, such as auto-grad, here must cache the grad.
                if self._is_grad_contains_y:
                    block_grad = self.input_wrapper.Grad(
                        grad_x, block_energy, *grad_args, **grad_kwargs
                    )
                else:
                    block_grad = self.input_wrapper.Grad(
                        grad_x, *grad_args, **grad_kwargs
                    )
                self.grad_splitter.push(block_grad)
            if (
                    not self.splitter.is_output_completed
                    or not self.grad_splitter.is_output_completed
            ):
                raise RuntimeError(
                    'The block output is incomplete after Energy evaluation.'
                )
            full_energy = self.splitter.take_output(dim=0)
            full_grad = self.grad_splitter.take_output(dim=0).reshape(X.shape)
        except Exception:
            self._recover_after_failure()
            raise
        self._cache_X = X
        self._cache_energy = full_energy
        self._cache_grad = full_grad
        return full_energy

    def Grad(self, X: th.Tensor, *args: Any, **kwargs: Any) -> th.Tensor:
        """Return the cached gradient or evaluate Grad block-wise.

        Args:
            X: Coordinate batch.
            *args: Positional arguments shared by inner Energy and Grad.
            **kwargs: Keyword arguments shared by inner Energy and Grad.

        Returns:
            The assembled full-batch gradient tensor.

        Raises:
            TypeError: If ``X`` is not a tensor.
            RuntimeError: If the block output is incomplete after Grad.
        """
        if not th.is_tensor(X):
            raise TypeError(f'`X` must be a torch.Tensor, but got {type(X)}.')
        if self._cache_X is None or not compare_tensors(X, self._cache_X):
            self.purge_cache()
        if self._cache_grad is not None:
            grad = self._cache_grad
            self.purge_cache()
            return grad
        try:
            if self._is_grad_contains_y:
                self.Energy(X, *args, **kwargs)
                grad = self._cache_grad
                if grad is None:
                    raise RuntimeError(
                        'Energy evaluation did not produce a cached gradient.'
                    )
                self.purge_cache()
                return grad
            # cut to blocks
            #   get batch_scatter from pyg Data obj
            batch_scatter = getattr(args[0], 'batch', None) if len(args) > 0 else None
            batch_scatter = batch_scatter if isinstance(batch_scatter, th.Tensor) else None
            blocks = self.grad_splitter.cut(
                X, self._cache_energy, args, kwargs, batch_scatter
            )
            for block_x, block_args, block_kwargs in blocks:
                block_grad = self.input_wrapper.Grad(
                    block_x, *block_args, **block_kwargs
                )
                self.grad_splitter.push(block_grad)
            if not self.grad_splitter.is_output_completed:
                raise RuntimeError(
                    'The block output is incomplete after Grad evaluation.'
                )
            grad = self.grad_splitter.take_output(dim=0).reshape(X.shape)
        except Exception:
            self._recover_after_failure()
            raise
        self.purge_cache()
        return grad


def make_block_wrapper(
        wrapper: _BaseWrapper,
        splitter: type[Any],
        grad_splitter: type[Any] | None = None,
        n_block: int = 1,
        is_grad_func_contain_y: bool = False,
) -> _BaseWrapper:
    """Compose an ordinary wrapper with two independent block splitters.

    Args:
        wrapper: Ordinary wrapper to block.
        splitter: Splitter class for func/Energy outputs. Must accept
            ``n_block`` as its constructor argument and declare a
            ``_SPLITTER_TYPE`` matching the wrapper's ``_WRAPPER_TYPE``.
        grad_splitter: Splitter class for Grad outputs; defaults to
            ``splitter`` and must satisfy the same contract.
        n_block: Maximum number of structures per block. Values ``<= 0``
            return ``wrapper`` unchanged.
        is_grad_func_contain_y: Whether the inner wrapper's Grad expects the
            block energy y immediately after X.

    Returns:
        The original wrapper when ``n_block <= 0``, otherwise a
        :class:`_BlockedWrapper` with independent func and grad splitter
        instances. PyG wrappers and y-dependent Grad contracts use the paired
        subclass; other wrappers use the independent subclass.

    Raises:
        TypeError: If ``wrapper`` is not a ``_BaseWrapper``, the wrapper
            lacks a string ``_WRAPPER_TYPE``, a splitter is not a class, a
            splitter lacks ``_SPLITTER_TYPE``, or a splitter type does not
            match the wrapper's ``_WRAPPER_TYPE``.

    Note:
        For ``is_grad_func_contain_y=True``, the Energy and Grad calls must
        provide the same positional and keyword arguments because the paired
        path uses whichever call has to be evaluated first.
    """
    if not isinstance(wrapper, _BaseWrapper):
        raise TypeError(
            f'`wrapper` must be a `_BaseWrapper`, but got {type(wrapper)}.'
        )
    n_block = int(n_block)
    if n_block <= 0:
        return wrapper
    grad_cls = splitter if grad_splitter is None else grad_splitter
    wrapper_type = getattr(wrapper, '_WRAPPER_TYPE', None)
    if not isinstance(wrapper_type, str):
        raise TypeError(
            f'The model wrapper {type(wrapper).__name__} must declare a '
            f'string `_WRAPPER_TYPE`, but got {wrapper_type!r}.'
        )
    for param_name, splitter_cls in (
            ('splitter', splitter), ('grad_splitter', grad_cls)):
        if not isinstance(splitter_cls, type):
            raise TypeError(
                f'`{param_name}` must be a splitter class, but got '
                f'{type(splitter_cls)}.'
            )
        splitter_type = getattr(splitter_cls, '_SPLITTER_TYPE', None)
        if splitter_type is None:
            raise TypeError(
                f'`{param_name}` must define a `_SPLITTER_TYPE` class '
                f'attribute, but {splitter_cls.__name__} does not.'
            )
        if wrapper_type != splitter_type:
            raise TypeError(
                'The `_WRAPPER_TYPE` '
                f'{wrapper_type!r} of the model wrapper does not match the '
                f'`_SPLITTER_TYPE` {splitter_type!r} of `{param_name}`.'
            )
    blocked_cls = (
        _PygBlockedWrapper
        if wrapper_type == 'pyg' or is_grad_func_contain_y
        else _GenericBlockedWrapper
    )
    return blocked_cls(
        wrapper,
        splitter(n_block),
        grad_cls(n_block),
        n_block,
        is_grad_func_contain_y,
    )
