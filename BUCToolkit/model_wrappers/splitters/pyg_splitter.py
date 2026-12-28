#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: splitters/pyg_splitter.py
#  Environment: Python 3.12
"""Splitter for wrappers whose first input argument is a PyG-like graph."""

import warnings
from itertools import accumulate
from typing import Any, Dict, List, Tuple

import torch as th

from BUCToolkit.BatchStructures import Batch

from .base import _BaseSplitter


class PygSplitter(_BaseSplitter):
    """Split a PyG graph batch and assemble its block outputs.

    The graph is always ``func_args[0]``; remaining arguments and keyword
    arguments are passed unchanged to every block. Block outputs are collected
    in a list and concatenated once when ``take_output`` transfers the
    completed result. The caller supplies the concatenation dimension through
    ``take_output(dim=...)``.

    Args:
        n_block: Maximum number of structures per block.

    Attributes:
        _SPLITTER_TYPE: Private constant matched against the wrapper type.
        n_block: Maximum number of structures per block.
        is_output_completed: Whether all block outputs have been pushed.
    """

    _SPLITTER_TYPE = 'pyg'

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
        """Create the next graph/coordinate block partition.

        Args:
            X: Coordinate batch in regular or irregular layout; sliced by the
                per-structure atom counts after flattening to atoms.
            y: Fixed energy/y protocol slot; ignored by the PyG splitter.
            func_args: Wrapper arguments; ``func_args[0]`` is the graph batch.
            func_kwargs: Keyword arguments passed unchanged to every block.
            batch_scatter: Long per-atom batch indices (the ``graph.batch``
                vector) and the authority for the partition. Pass a scatter
                differing from ``graph.batch`` to re-partition manually; it
                is then used as-is and the mismatch is warned. When ``None``,
                ``graph.batch`` is used.
            split_args: Unused; accepted for protocol uniformity.
            split_kwargs: Unused; accepted for protocol uniformity.

        Returns:
            A list of ``(block_x, block_args, block_kwargs)`` triples. Each
            ``block_x`` is flattened to shape ``(block_atoms, 3)``.

        Raises:
            RuntimeError: If the previous output was not completed.
            TypeError: If ``batch_scatter`` is provided but is not a tensor.
            ValueError: If ``func_args`` lacks the graph batch; the graph
                provides neither a tensor ``ptr`` nor ``batch`` and
                ``batch_scatter`` is None; the resolved structure count is
                zero; the resolved structure count disagrees with the number
                of structures in the graph; or ``X`` and the graph disagree
                on the atom count.
        """
        if not self.is_output_completed:
            raise RuntimeError(
                'Cannot cut before the previous output is completed.'
            )
        if len(func_args) == 0:
            raise ValueError(
                '`func_args` must provide the graph batch at `func_args[0]` according to the convention of pyg.'
            )
        graph = func_args[0]
        remaining_args = tuple(func_args[1:])
        ptr = getattr(graph, 'ptr', None)
        batch = getattr(graph, 'batch', None)
        # batch_scatter is the caller's authority for the partition: it may
        # deliberately differ from graph.batch (a manual re-partition), so the
        # graph's ptr/batch must never override it. Guard the type at this
        # public boundary, then fall back to graph.batch.
        if batch_scatter is not None and not th.is_tensor(batch_scatter):
            raise TypeError(
                '`batch_scatter` must be a torch Tensor or None, but got '
                f'{type(batch_scatter)}.'
            )
        if batch_scatter is None:
            batch_scatter = batch
        # batch_scatter identical to graph.batch (the wrapper's case) cannot
        # disagree with itself; skip the O(n_atoms) scan, else compare and warn.
        contradicts = False
        if (th.is_tensor(batch_scatter) and th.is_tensor(batch)
                and batch_scatter is not batch):
            contradicts = (not th.equal(batch_scatter, batch))
            if contradicts:
                warnings.warn(
                    '`batch_scatter` disagrees with `graph.batch`; using '
                    '`batch_scatter`.',
                    RuntimeWarning,
                    stacklevel=2,
                )
        # CONVENTIONS:
        #   batch_indices: per-structure atom counts (the batch_tensor list form)
        #   batch_slice_indx: the cumulative offsets (ptr form)
        # Prefer ptr (O(n_structure), no extra allocation) unless the caller's
        # scatter contradicts graph.batch. Every real Batch carries ptr (even a
        # single-structure one); bincount+accumulate is the fallback for a
        # degenerate or hand-built graph that lacks ptr.
        if th.is_tensor(ptr) and not contradicts:
            ptr_cpu = ptr.to('cpu')
            batch_indices = ptr_cpu.diff().tolist()
            batch_slice_indx = ptr_cpu.tolist()
        elif th.is_tensor(batch_scatter):
            batch_indices = th.bincount(batch_scatter.to('cpu')).tolist()
            batch_slice_indx = [0] + list(accumulate(batch_indices))
        else:
            raise ValueError(
                '`func_args[0]` must be a graph batch carrying a tensor '
                '`ptr` or `batch`, or `batch_scatter` must be provided, but '
                f'got {type(graph)}.'
            )
        n_structures = len(batch_indices)
        if n_structures == 0:
            raise ValueError(
                'The graph batch in `func_args[0]` contains no structure.'
            )
        x_flat = X.reshape(-1, 3)
        if x_flat.shape[0] != batch_slice_indx[-1]:
            raise ValueError(
                f'`X` has {x_flat.shape[0]} atoms, but the graph has '
                f'{batch_slice_indx[-1]} atoms.'
            )
        graph_list = list(graph.to_data_list())
        if len(graph_list) != n_structures:
            raise ValueError(
                f'The resolved structure count ({n_structures}) does not '
                f'match the {len(graph_list)} structures in the graph from '
                f'`func_args[0]`.'
            )
        from_data_list = getattr(type(graph), 'from_data_list', None)
        if not callable(from_data_list):  # To avoid that `from_data_list` is replaced.
            from_data_list = Batch.from_data_list

        block_kwargs = dict(func_kwargs) if func_kwargs is not None else {}
        blocks: List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]] = []
        for start in range(0, n_structures, self.n_block):
            stop = min(start + self.n_block, n_structures)
            subgraph = from_data_list(graph_list[start:stop])
            atom_start = batch_slice_indx[start]
            atom_stop = batch_slice_indx[stop]
            block_x = x_flat[atom_start:atom_stop]
            blocks.append((block_x, (subgraph, *remaining_args), block_kwargs))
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
