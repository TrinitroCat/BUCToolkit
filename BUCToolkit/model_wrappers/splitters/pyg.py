#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: splitters/pyg.py
#  Environment: Python 3.12
"""Splitter for wrappers whose first input argument is a PyG-like graph."""

from typing import Any, Dict, List, Tuple

import torch as th

from BUCToolkit.BatchStructures import Batch


class PygSplitter:
    """Split a PyG graph batch and assemble its block outputs.

    The graph is always ``args[0]``; remaining arguments and keyword arguments
    are passed unchanged to every block. Block outputs are collected in a list
    and concatenated once when ``take_output`` transfers the completed result.
    The caller supplies the concatenation dimension through
    ``take_output(dim=...)``.

    Attributes:
        _SPLITTER_TYPE: Private constant matched against the wrapper type.
        is_output_completed: Whether all block outputs have been pushed.
    """

    _SPLITTER_TYPE = 'pyg'

    def __init__(self) -> None:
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
            n_block: int,
            X: th.Tensor,
            y: Any,
            *args: Any,
            **kwargs: Any,
    ) -> List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]]:
        """Create the next graph/coordinate block partition.

        Args:
            n_block: Maximum number of structures per block.
            X: Coordinate batch in regular or irregular layout; sliced by the
                graph's per-structure atom counts after flattening to atoms.
            y: Fixed energy/y protocol slot; ignored by the PyG splitter.
            *args: Wrapper arguments; ``args[0]`` is the graph batch.
            **kwargs: Keyword arguments passed unchanged to every block.

        Returns:
            A list of ``(block_x, block_args, block_kwargs)`` triples. Each
            ``block_x`` is flattened to shape ``(block_atoms, 3)``.

        Raises:
            RuntimeError: If the previous output was not completed.
            ValueError: If the graph and X contain different numbers of atoms.
        """
        if not self.is_output_completed:
            raise RuntimeError(
                'Cannot cut before the previous output is completed.'
            )
        self.is_output_completed = False
        self._ptr = 0

        graph = args[0]
        remaining_args = tuple(args[1:])
        if hasattr(graph, 'batch') and th.is_tensor(graph.batch):
            atom_counts = th.bincount(graph.batch.to('cpu')).tolist()
        else:
            ptr = graph.ptr.to('cpu').tolist()
            atom_counts = [
                ptr[index + 1] - ptr[index]
                for index in range(len(ptr) - 1)
            ]
        n_structures = len(atom_counts)
        atom_offsets = [0]
        for count in atom_counts:
            atom_offsets.append(atom_offsets[-1] + count)
        x_flat = X.reshape(-1, 3)
        if x_flat.shape[0] != atom_offsets[-1]:
            raise ValueError(
                f'`X` has {x_flat.shape[0]} atoms, but the graph has '
                f'{atom_offsets[-1]} atoms.'
            )
        graph_list = list(graph.to_data_list())
        from_data_list = getattr(type(graph), 'from_data_list', None)
        if not callable(from_data_list):
            from_data_list = Batch.from_data_list

        blocks: List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]] = []
        for start in range(0, n_structures, n_block):
            stop = min(start + n_block, n_structures)
            subgraph = from_data_list(graph_list[start:stop])
            atom_start = atom_offsets[start]
            atom_stop = atom_offsets[stop]
            block_x = x_flat[atom_start:atom_stop]
            blocks.append((block_x, (subgraph, *remaining_args), dict(kwargs)))
        self._outputs = []
        self._n_blocks = len(blocks)
        return blocks

    def push(self, output: th.Tensor) -> None:
        """Collect one block output.

        Args:
            output: Block energy vector or gradient tensor.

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
