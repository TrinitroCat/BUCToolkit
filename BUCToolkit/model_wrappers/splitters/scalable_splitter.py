#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: splitters/scalable_splitter.py
#  Environment: Python 3.12
"""Partitioner splitter for flat rank-per-device distributed evaluation."""

import warnings
from itertools import accumulate
from typing import Any, Dict, List, Tuple

import torch as th

from BUCToolkit.BatchStructures import Batch

from .base import _BaseSplitter


# Reassembly kinds of the scalable splitter: per-structure outputs (energies)
# and per-atom outputs (forces).
_SCATTER_KINDS = ('structure', 'atom')


class PygScalableSplitter(_BaseSplitter):
    """Partition one PyG batch across flat device ranks and reassemble outputs.

    Unlike the contiguous ``PygSplitter`` blocks, the assignment here is a
    workload-balanced LPT over ranks — one rank equals one device with unit
    capacity — so a rank's structures are generally non-contiguous: blocks
    are built with ``index_select`` coordinate slices and
    ``Batch.from_data_list`` subgraphs, and ``take_output`` restores the
    original order with ``index_copy_``.

    A distributed wrapper holds two cooperating instances (energy and
    gradient use separate splitters so their arguments may differ):
    ``kind='structure'`` scatters per-structure energies and ``kind='atom'``
    scatters per-atom forces. Every ``cut`` stashes both index mappings;
    ``take_output`` uses the one matching ``kind``.

    Args:
        world_size: Number of ranks (devices) the batch is partitioned over.
        kind: Reassembly kind, ``'structure'`` or ``'atom'``.
        is_dynamic_workload: Whether the number of active ranks shrinks as
            the batch workload decreases; the first non-empty batch
            calibrates the target workload per rank once.
    """

    _SPLITTER_TYPE = 'scalable_pyg'

    def __init__(
            self,
            world_size: int,
            kind: str,
            is_dynamic_workload: bool = False,
    ) -> None:
        if world_size <= 0:
            raise ValueError(
                f'`world_size` must be positive, but got {world_size}.'
            )
        if kind not in _SCATTER_KINDS:
            raise ValueError(
                f'`kind` must be one of {sorted(_SCATTER_KINDS)}, but got '
                f'{kind!r}.'
            )
        if type(is_dynamic_workload) is not bool:
            raise TypeError(
                f'`is_dynamic_workload` must be a bool, but got '
                f'{type(is_dynamic_workload)}.'
            )
        self.world_size = world_size
        self.kind = kind
        self.is_dynamic_workload = is_dynamic_workload
        self.reset()

    def reset(self) -> None:
        """Restore the splitter to its initial state.

        Clears the round state and the cross-round caches together, so a
        failed round cannot leak stale assignments or subgraphs.
        """
        self.is_output_completed = True
        self._outputs: List[th.Tensor] | None = None
        self._n_blocks = 0
        self._ptr = 0
        # Cross-round caches, guarded by the caller-provided cache key.
        self._cache_key: Any = None
        self._structure_indices_cache: Tuple[Tuple[int, ...], ...] | None = None
        self._subgraph_cache: List[Tuple[Any, Tuple[int, ...], Any] | None] = (
            [None] * self.world_size
        )
        self._target_workload_per_device: float | None = None
        # Current-round scatter stashes.
        self._n_structures = 0
        self._n_atom = 0
        self._block_structure_indices: List[List[int]] = list()
        self._block_atom_indices: List[List[int]] = list()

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
        """Create the next per-rank graph/coordinate partition.

        Args:
            X: Coordinate batch in regular or irregular layout; the caller
                passes the detached CPU staging copy (blocks slice it with
                ``index_select`` because an LPT assignment is non-contiguous).
            y: Fixed energy/y protocol slot; ignored by this splitter.
            func_args: Wrapper arguments; ``func_args[0]`` is the graph batch,
                the rest pass unchanged to every rank behind its subgraph.
            func_kwargs: Keyword arguments passed unchanged to every rank.
            batch_scatter: The partition authority — long per-atom batch
                indices; a value differing from ``graph.batch`` re-partitions
                manually (warned). ``None`` uses ``graph.batch``.
            split_args: Unused; accepted for protocol uniformity.
            split_kwargs: Recognizes ``cache_key``: an opaque graph signature
                under which the LPT assignment and per-rank subgraphs are
                cached across rounds; ``None`` rebuilds every round.

        Returns:
            A list of ``(block_x, block_args, block_kwargs)`` triples indexed
            by rank; only a leading prefix of ranks is active. Each
            ``block_x`` is flattened to ``(block_atoms, 3)``.

        Raises:
            RuntimeError: If the previous round's output was not completed.
            TypeError: If ``func_kwargs``/``batch_scatter`` have invalid types.
            ValueError: If the graph batch is missing, carries neither tensor
                ``ptr`` nor ``batch``, resolves to zero structures, or
                disagrees with the graph or ``X`` on counts.
        """
        if not self.is_output_completed:
            raise RuntimeError(
                'Cannot cut before the previous output is completed.'
            )
        if len(func_args) == 0:
            raise ValueError(
                '`func_args` must provide the graph batch at `func_args[0]` according to the convention of pyg.'
            )
        if func_kwargs is not None and not isinstance(func_kwargs, dict):
            raise TypeError(
                f'`func_kwargs` must be a dict or None, but got '
                f'{type(func_kwargs)}.'
            )
        graph = func_args[0]
        remaining_args = tuple(func_args[1:])
        ptr = getattr(graph, 'ptr', None)
        batch = getattr(graph, 'batch', None)
        # batch_scatter is the caller's authority for the partition: it may
        # deliberately differ from graph.batch (a manual re-partition), so the
        # graph's ptr/batch must never override it. Guard the type at this
        # public boundary, then fall back to graph.batch. (Same arbitration
        # kernel as PygSplitter.)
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
        # Section: flat workload-balanced assignment (one rank = one device).
        # The workload metric is the per-structure position element count
        # (atom count times three), matching the legacy node-level LPT.
        cache_key = None
        if split_kwargs is not None:
            cache_key = split_kwargs.get('cache_key')
        structure_indices = self._assign_structure_indices(
            [n_atom * 3 for n_atom in batch_indices], cache_key
        )
        from_data_list = getattr(type(graph), 'from_data_list', None)
        if not callable(from_data_list):  # To avoid that `from_data_list` is replaced.
            from_data_list = Batch.from_data_list
        atom_offsets = [0]
        for n_atom in batch_indices:
            atom_offsets.append(atom_offsets[-1] + n_atom)
        # The structure list is materialized only when some rank actually
        # rebuilds its subgraph; a fully cached round never pays for it.
        graph_list = None
        block_kwargs = dict(func_kwargs) if func_kwargs is not None else {}
        blocks: List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]] = list()
        block_structure_indices: List[List[int]] = list()
        block_atom_indices: List[List[int]] = list()
        for rank in range(len(structure_indices)):
            indices = structure_indices[rank]
            atom_indices = list()
            for structure_index in indices:
                atom_indices.extend(
                    range(
                        atom_offsets[structure_index],
                        atom_offsets[structure_index + 1],
                    )
                )
            cache_entry = self._subgraph_cache[rank]
            if (cache_key is not None and cache_entry is not None
                    and cache_entry[0] == cache_key
                    and cache_entry[1] == tuple(indices)):
                subgraph = cache_entry[2]
            else:
                if graph_list is None:
                    graph_list = list(graph.to_data_list())
                    if len(graph_list) != n_structures:
                        raise ValueError(
                            f'The resolved structure count ({n_structures}) '
                            f'does not match the {len(graph_list)} structures '
                            f'in the graph from `func_args[0]`.'
                        )
                # Subgraphs are staged on CPU for the object channel; each
                # worker moves its configured graph to its own device.
                subgraph = from_data_list([graph_list[i] for i in indices]).to('cpu')
                self._subgraph_cache[rank] = (cache_key, tuple(indices), subgraph)
            block_x = x_flat.index_select(
                0, th.as_tensor(atom_indices, dtype=th.int64)
            )
            blocks.append((block_x, (subgraph, *remaining_args), block_kwargs))
            block_structure_indices.append(list(indices))
            block_atom_indices.append(atom_indices)
        # Commit the round state only after every block succeeded.
        self.is_output_completed = False
        self._outputs = list()
        self._ptr = 0
        self._n_blocks = len(blocks)
        self._n_structures = n_structures
        self._n_atom = batch_slice_indx[-1]
        self._block_structure_indices = block_structure_indices
        self._block_atom_indices = block_atom_indices
        return blocks

    def push(self, output: th.Tensor) -> None:
        """Collect one block output, retained until ``take_output``.

        Args:
            output: Block energy vector or force tensor.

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
        """Scatter the collected block outputs into the complete batch order.

        Args:
            dim: Accepted for protocol uniformity; reassembly always writes
                along dimension 0.

        Returns:
            A CPU tensor in the original batch order: ``(n_structure,)`` for
            ``kind='structure'``, ``(n_atom, 3)`` for ``kind='atom'``.

        Raises:
            RuntimeError: If the output is incomplete.
        """
        if not self.is_output_completed or self._outputs is None:
            raise RuntimeError('No completed output is available.')
        outputs = self._outputs
        dtype = outputs[0].dtype
        if self.kind == 'structure':
            output = th.empty(self._n_structures, dtype=dtype)
            index_lists = self._block_structure_indices
        else:
            output = th.empty((self._n_atom, 3), dtype=dtype)
            index_lists = self._block_atom_indices
        # Whole structures (or their atoms) are owned by exactly one rank, so
        # index_copy_ restores the original order without any numerical
        # reduction.
        for block_index, index_list in enumerate(index_lists):
            output.index_copy_(
                0, th.as_tensor(index_list, dtype=th.int64), outputs[block_index]
            )
        self._outputs = None
        return output

    @property
    def block_structure_indices(self) -> List[List[int]]:
        """Per-rank structure indices of the current round.

        Valid after ``cut`` until the next ``cut`` or ``reset``; the wrapper
        uses them to slice shared attributes and size the energy replies.
        """
        return self._block_structure_indices

    @property
    def block_atom_indices(self) -> List[List[int]]:
        """Per-rank atom indices of the current round.

        Valid after ``cut`` until the next ``cut`` or ``reset``; the wrapper
        uses them to slice shared attributes and size the force replies.
        """
        return self._block_atom_indices

    def _assign_structure_indices(
            self, workloads: List[int], cache_key: Any
    ) -> Tuple[Tuple[int, ...], ...]:
        """Return the deterministic per-rank structure assignment.

        Args:
            workloads: Per-structure workload in original structure order.
            cache_key: Opaque graph signature supplied through
                ``split_kwargs``; ``None`` disables the assignment cache.

        Returns:
            One tuple of structure indices per active rank; only a leading
            prefix of ranks participates.
        """
        n_structure = len(workloads)
        if (not self.is_dynamic_workload and cache_key is not None
                and cache_key == self._cache_key
                and self._structure_indices_cache is not None):
            return self._structure_indices_cache
        # Only leading ranks participate. Capping the count by the number of
        # structures prevents empty local batches.
        max_n_active = min(self.world_size, n_structure)
        tasks = [(workloads[index], index) for index in range(n_structure)]
        # LPT sorts larger structures first. Original index is the stable
        # secondary key for equal-size structures.
        tasks.sort(key=lambda item: (-item[0], item[1]))
        if not self.is_dynamic_workload:
            # Fixed mode: every available rank participates, subject only to
            # the structure-count cap.
            _, indices = self._lpt_greedy(tasks, max_n_active)
        elif self._target_workload_per_device is None:
            # The first complete, non-empty batch establishes one persistent
            # per-rank target and must use all currently available ranks.
            self._target_workload_per_device = sum(workloads) / max_n_active
            _, indices = self._lpt_greedy(tasks, max_n_active)
        else:
            target = self._target_workload_per_device
            candidates = list()
            for n_active in range(1, max_n_active + 1):
                loads, candidate_indices = self._lpt_greedy(tasks, n_active)
                # The lexicographic score first keeps every active rank close
                # to the calibrated target, then minimizes the longest rank,
                # and finally prefers fewer ranks for an exact tie.
                score = (
                    max(abs(load - target) for load in loads),
                    max(loads),
                    n_active,
                )
                candidates.append((score, candidate_indices))
            (_, indices) = min(candidates, key=lambda candidate: candidate[0])
        assignment = tuple(tuple(item) for item in indices)
        if not self.is_dynamic_workload:
            self._cache_key = cache_key
            self._structure_indices_cache = assignment
        return assignment

    @staticmethod
    def _lpt_greedy(
            tasks: List[Tuple[int, int]], n_active: int
    ) -> Tuple[List[int], List[List[int]]]:
        """Run deterministic greedy LPT over equal-capacity ranks.

        Args:
            tasks: ``(workload, structure_index)`` pairs, already sorted.
            n_active: Participating ranks (unit capacity: one per device).

        Returns:
            The per-rank loads and structure index lists.

        Note:
            ``min`` picks the lowest rank on equal loads; with the task
            ordering this makes the assignment deterministic.
        """
        loads = [0] * n_active
        indices = [[] for _ in range(n_active)]
        for workload, structure_index in tasks:
            rank = min(
                range(n_active),
                key=lambda candidate: (loads[candidate], candidate),
            )
            loads[rank] += workload
            indices[rank].append(structure_index)
        return loads, indices
