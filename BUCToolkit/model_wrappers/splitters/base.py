#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: splitters/base.py
#  Environment: Python 3.12
"""Abstract base protocol for stateful batch splitters.

A splitter turns one evaluation round into blocks (``cut``), collects each
block output (``push``), reassembles the full result (``take_output``), and
restores its initial state (``reset``) before the next round.  This module
fixes only that contract; every splitting and reassembly strategy lives in a
concrete subclass.  ``_SPLITTER_TYPE`` is the tag that ``make_block_wrapper``
matches against a wrapper's ``_WRAPPER_TYPE``.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import torch as th


class _BaseSplitter(ABC):
    """Protocol shared by all batch splitters.

    Attributes:
        _SPLITTER_TYPE: Type tag matched against the wrapper's
            ``_WRAPPER_TYPE`` by ``make_block_wrapper``.

    Note:
        Splitters instantiated by ``make_block_wrapper`` must accept
        ``n_block`` as their constructor argument: it instantiates them as
        ``splitter(n_block)`` and no longer passes ``n_block`` to ``cut``.
        Other splitters — for example distributed partitioners constructed
        directly by their wrapper — take whatever shared construction
        metadata they need instead.
        Inheriting this base class is optional: any class implementing
        ``reset``, ``cut``, ``push``, and ``take_output`` with a matching
        ``_SPLITTER_TYPE`` satisfies the protocol.
    """

    _SPLITTER_TYPE: str

    @abstractmethod
    def reset(self) -> None:
        """Restore the splitter to its initial state.

        Returns:
            None.
        """

    @abstractmethod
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
        """Partition one batch into blocks for a single evaluation round.

        Args:
            X: Coordinate batch to partition.
            y: Fixed energy/y protocol slot; splitters that do not consume it
                ignore it.
            func_args: Positional arguments forwarded to the wrapped function
                for every block.  PyG splitters read the graph from
                ``func_args[0]``.
            func_kwargs: Keyword arguments forwarded to the wrapped function
                for every block.
            batch_scatter: Per-element batch indices in long form
                (``[0, 0, ..., 1, 1, ...]``); ``None`` denotes a regular batch.
            split_args: Splitter-specific positional configuration.
            split_kwargs: Splitter-specific keyword configuration.

        Returns:
            A list of ``(block_x, block_args, block_kwargs)`` triples.

        Raises:
            RuntimeError: If the previous round's output was not completed.
        """

    @abstractmethod
    def push(self, output: th.Tensor) -> None:
        """Collect one block output for the current round.

        Args:
            output: Block energy vector or gradient tensor.

        Returns:
            None. The collected output is retained until ``take_output``.

        Raises:
            RuntimeError: If the current round is already completed.
        """

    @abstractmethod
    def take_output(self, dim: int = 0) -> th.Tensor:
        """Reassemble and return the completed full-batch output.

        Args:
            dim: Reassembly dimension used by concatenating splitters.

        Returns:
            The completed full-batch output tensor.

        Raises:
            RuntimeError: If the output is incomplete.
        """
