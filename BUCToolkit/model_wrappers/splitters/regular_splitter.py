#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: splitters/regular_splitter.py
#  Environment: Python 3.12
"""Splitter for wrappers whose only batch input is ``X``."""

from typing import Any, Dict, List, Tuple

import torch as th

from .base import _BaseSplitter


class RegularSplitter(_BaseSplitter):
    """Split a regular coordinate batch and assemble its outputs.

    Block outputs are collected in a list and concatenated once when
    ``take_output`` transfers the completed result.

    Args:
        n_block: Maximum number of structures per block.

    Attributes:
        _SPLITTER_TYPE: Private constant matched against the wrapper type.
        n_block: Maximum number of structures per block.
        is_output_completed: Whether all block outputs have been pushed.
    """

    _SPLITTER_TYPE = 'regular'

    def __init__(self, n_block: int) -> None:
        if n_block <= 0:
            raise ValueError(
                f'`n_block` must be positive, but got {n_block}.'
            )
        self.n_block = n_block
        self.reset()

    def reset(self) -> None:
        """Restore the splitter to its initial state.

        Returns:
            None.
        """
        self.is_output_completed = True
        self._outputs: List[th.Tensor] | None = None
        self._n_blocks = 0
        self._ptr = 0

    def cut(
            self,
            X: th.Tensor,
            y: Any,
            func_args: Tuple[Any, ...] = (),
            func_kwargs: Dict[str, Any] | None = None,
            batch_scatter: th.Tensor | None = None,
            *,
            split_args: Tuple[Any, ...] = (),
            split_kwargs: Dict[str, Any] | None = None,
    ) -> List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]]:
        """Create the next block partition.

        Args:
            X: Regular coordinate batch with structures on axis 0.
            y: Fixed energy/y protocol slot; ignored by the basic splitter.
            func_args: Arguments passed unchanged to every block.
            func_kwargs: Keyword arguments passed unchanged to every block.
            batch_scatter: Unused by the regular splitter; accepted for
                protocol uniformity.
            split_args: Unused; accepted for protocol uniformity.
            split_kwargs: Unused; accepted for protocol uniformity.

        Returns:
            A list of ``(block_x, block_args, block_kwargs)`` triples.

        Raises:
            RuntimeError: If the previous output was not completed.
            ValueError: If ``X`` contains no structure.
        """
        if not self.is_output_completed:
            raise RuntimeError(
                'Cannot cut before the previous output is completed.'
            )
        if X.shape[0] == 0:
            raise ValueError(
                f'`X` must contain at least one structure, but got shape '
                f'{tuple(X.shape)}.'
            )
        block_kwargs = dict(func_kwargs) if func_kwargs is not None else {}
        blocks: List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]] = []
        for start in range(0, X.shape[0], self.n_block):
            stop = min(start + self.n_block, X.shape[0])
            blocks.append((X[start:stop], func_args, block_kwargs))
        self.is_output_completed = False
        self._ptr = 0
        self._outputs = []
        self._n_blocks = len(blocks)
        return blocks

    def push(self, output: th.Tensor) -> None:
        """Collect one block output.

        Args:
            output: Block energy vector or gradient tensor.

        Returns:
            None. The collected output is retained until ``take_output``.

        Raises:
            RuntimeError: If the current output is already completed.
        """
        if self.is_output_completed:
            raise RuntimeError(
                'Cannot push after the output is already completed.'
            )
        self._outputs.append(output)
        self._ptr += 1
        if self._ptr == self._n_blocks:
            self.is_output_completed = True

    def take_output(self, dim: int = 0) -> th.Tensor:
        """Concatenate the collected outputs and clear the output list.

        Args:
            dim: Dimension passed to ``torch.cat``.

        Returns:
            The completed full-batch output tensor.

        Raises:
            RuntimeError: If the output is incomplete or no output list exists.
        """
        if not self.is_output_completed or self._outputs is None:
            raise RuntimeError('No completed output is available.')
        if len(self._outputs) == 1:
            output = self._outputs[0]
        else:
            output = th.cat(self._outputs, dim=dim)
        self._outputs = None
        return output
