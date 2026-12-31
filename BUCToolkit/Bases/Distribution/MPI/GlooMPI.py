#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: GlooMPI.py
#  Environment: Python 3.12
"""Gloo backend of the ``BaseMPI`` protocol.

Binds the default torch.distributed process group and carries CPU staging
tensors on the tensor channel and pickled objects on the object channel.
Every launcher-environment and torch.distributed state detail lives inside
this backend subclass; the protocol layer and all callers stay neutral.
"""
import datetime
import os
from typing import List, Any, Dict, Tuple

import torch as th
from torch import distributed as dist

from BUCToolkit.Bases.Distribution.MPI.BaseMPI import (
    BaseMPI,
    _DEFAULT_TIMEOUT_SECONDS,
    _SingleRankComm,
)


_REDUCE_OPERATIONS = {
    'sum': dist.ReduceOp.SUM,
    # torch names the product member PRODUCT; the 'prod' key follows MPI's
    # MPI_PROD naming.
    'prod': dist.ReduceOp.PRODUCT,
    'max': dist.ReduceOp.MAX,
    'min': dist.ReduceOp.MIN,
}


class GlooMPI(BaseMPI):
    """Gloo backend implemented over ``torch.distributed``.

    The constructed instance is the world communicator; ``split`` derives
    sub-communicators (nested splits raise — group creation is a
    whole-main-group collective). The constructor absorbs the legacy
    ``_ensure_process_group`` semantics: non-Gloo backends are rejected, an
    initialized Gloo group is reused (its lifecycle stays with its creator),
    otherwise the group initializes from ``RANK``/``WORLD_SIZE`` plus
    optional ``master_addr``/``master_port``. The process group is never
    destroyed. All payloads are CPU staging tensors; device-specific
    backends (NCCL) are separate subclasses.
    """

    def __init__(
            self,
            backend: str = 'gloo',
            master_addr: str | None = None,
            master_port: int | str | None = None,
            timeout: float | None = None,
    ) -> None:
        """Ensure the default Gloo process group and bind to it.

        Args:
            backend: Requested backend name; only ``'gloo'`` is supported.
            master_addr: Optional rank-0 host address for TCP rendezvous.
            master_port: Optional rank-0 port; must accompany
                ``master_addr``.
            timeout: Optional rendezvous and operation timeout in seconds.

        Raises:
            ValueError: If a backend other than Gloo is requested.
            RuntimeError: If torch.distributed is unavailable, the launcher
                environment is incomplete, or rendezvous fails.
        """
        # All cross-node payloads are CPU staging tensors. Gloo is the only
        # PyTorch-native backend that carries them without binding the
        # consumer to one accelerator vendor.
        if backend != 'gloo':
            raise ValueError(
                'The GlooMPI backend carries CPU staging tensors and requires '
                f'the gloo backend, but got {backend!r}.'
            )
        timeout_seconds = _DEFAULT_TIMEOUT_SECONDS if timeout is None else float(timeout)
        if dist.is_initialized():
            if dist.get_backend() != 'gloo':
                raise RuntimeError(
                    'The default process group must use the gloo backend for '
                    f'CPU-staged communication, but got {dist.get_backend()!r}.'
                )
            # Reusing an existing group keeps ownership with the caller.
            self._setup(list(range(dist.get_world_size())), None, timeout_seconds)
            return
        if not dist.is_available():
            raise RuntimeError(
                'torch.distributed is not available in this PyTorch build.'
            )
        rank_env = os.environ.get('RANK')
        world_size_env = os.environ.get('WORLD_SIZE')
        if rank_env is None or world_size_env is None:
            raise RuntimeError(
                'torch.distributed is not initialized and the RANK/WORLD_SIZE '
                'environment variables are missing. Initialize the process '
                'group explicitly or launch nodes with torchrun/srun.'
            )
        try:
            rank = int(rank_env)
            world_size = int(world_size_env)
        except ValueError as exc:
            raise RuntimeError(
                f'RANK and WORLD_SIZE must be integers, but got {rank_env!r} '
                f'and {world_size_env!r}.'
            ) from exc
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise RuntimeError(
                f'Invalid distributed rank/world size: rank={rank}, '
                f'world_size={world_size}.'
            )
        if (master_addr is None) != (master_port is None):
            raise RuntimeError(
                'master_addr and master_port must be provided together or '
                'both omitted.'
            )
        timeout_delta = datetime.timedelta(seconds=timeout_seconds)
        if master_addr is not None and master_port is not None:
            dist.init_process_group(
                backend=backend,
                init_method=f'tcp://{master_addr}:{master_port}',
                rank=rank,
                world_size=world_size,
                timeout=timeout_delta,
            )
        else:
            # torchrun and most scheduler wrappers populate the standard
            # environment variables consumed by env://.
            dist.init_process_group(backend=backend, timeout=timeout_delta)
        self._setup(list(range(dist.get_world_size())), None, timeout_seconds)

    @classmethod
    def mpi_init(
            cls,
            master_addr: str | None = None,
            master_port: int | str | None = None,
            timeout: float | None = None,
    ) -> BaseMPI:
        """Join or reuse the gloo process group with three-state detection.

        1. Already initialized: bind to it (backend must be gloo; rendezvous
           arguments ignored — the group is not re-established).
        2. Launcher environment complete (``RANK``, ``WORLD_SIZE``,
           ``MASTER_ADDR`` — a stray ``RANK`` alone must never hang an
           ordinary import): join; an explicit ``master_addr``/``master_port``
           pair selects TCP rendezvous, otherwise ``env://``.
        3. Otherwise: return the neutral single-rank sentinel.

        Arguments and failure modes: documented at the ``mpi_init``
        configuration entry that dispatches here.
        """
        if dist.is_initialized():
            return cls(timeout=timeout)
        if (os.environ.get('RANK') is None
                or os.environ.get('WORLD_SIZE') is None
                or os.environ.get('MASTER_ADDR') is None):
            return _SingleRankComm()
        return cls(
            master_addr=master_addr,
            master_port=master_port,
            timeout=timeout,
        )

    @staticmethod
    def _resolve_reduce_operation(operation: str) -> dist.ReduceOp:
        """Map a string operation name to its ``torch.distributed`` enum.

        Raises:
            ValueError: If ``operation`` is not a supported name.
        """
        if operation not in _REDUCE_OPERATIONS:
            raise ValueError(
                f'`operation` must be one of {sorted(_REDUCE_OPERATIONS)}, '
                f'but got {operation!r}.'
            )
        return _REDUCE_OPERATIONS[operation]

    def _setup(self, ranks: List[int], group: Any, timeout_seconds: float) -> None:
        """Bind the communicator state shared by world and sub-communicators.

        Args:
            ranks: Global ranks of the members, in communicator order.
            group: The ``torch.distributed`` group handle; ``None`` selects
                the default group (the world communicator).
            timeout_seconds: Rendezvous and operation timeout in seconds.
        """
        self._global_rank = dist.get_rank()
        self._ranks = list(ranks)
        self._group = group
        self._rank = self._ranks.index(self._global_rank)
        self._size = len(self._ranks)
        self._timeout_seconds = timeout_seconds

    @classmethod
    def _from_group(
            cls, ranks: List[int], group: Any, timeout_seconds: float
    ) -> 'GlooMPI':
        """Build a sub-communicator bound to an existing group handle.

        Private factory for :meth:`split`: the group already exists, so the
        world bootstrap is bypassed and its lifecycle stays with its creator.
        """
        comm = cls.__new__(cls)
        comm._setup(ranks, group, timeout_seconds)
        return comm

    @property
    def rank(self) -> int:
        """Return this process's rank within this communicator."""
        return self._rank

    @property
    def size(self) -> int:
        """Return the total number of ranks in this communicator."""
        return self._size

    def split(self, color: int | None, key: int) -> BaseMPI | None:
        """Split the world communicator with ``MPI_Comm_split`` semantics.

        Ranks sharing one ``color`` form a new sub-communicator; within it
        ranks are ordered by ``key`` ascending, ties broken by the old world
        rank. Every rank of the world communicator must call ``split`` —
        including non-participants — so the internal exchanges and group
        creations stay collective; ``color=None`` joins no sub-communicator
        and receives ``None``.

        Gloo drives ``new_group(sort_ranks=False)`` so the key order becomes
        the sub-communicator rank order (``use_torchcomms`` must be off: its
        ``split_group`` path rejects ``sort_ranks=False``). Nested splits
        raise ``NotImplementedError``: group creation is a whole-main-group
        collective that a subset cannot drive.

        Args:
            color: The sub-communicator color; ``None`` marks a
                non-participant.
            key: The ordering key within the color, ascending.

        Returns:
            The new sub-communicator, or ``None`` for non-participants.

        Raises:
            TypeError: If ``color``/``key`` have invalid types.
            NotImplementedError: If called on a sub-communicator.
        """
        if color is not None and not isinstance(color, int):
            raise TypeError(
                f'`color` must be an int or None, but got {type(color)}.'
            )
        if not isinstance(key, int):
            raise TypeError(f'`key` must be an int, but got {type(key)}.')
        if self._group is not None:
            raise NotImplementedError(
                'Nested splits are not supported by the Gloo backend: group '
                'creation is a whole-main-group collective that a subset '
                'cannot drive. Derive sub-communicators from the world '
                'communicator.'
            )
        # Exchange every rank's (color, key) so all ranks compute identical
        # partitions and drive the same group-creation sequence.
        gathered = self.allgather_object((color, key))
        partitions: Dict[int, List[Tuple[int, int]]] = dict()
        for index, entry in enumerate(gathered):
            entry_color, entry_key = entry
            if entry_color is None:
                continue
            partitions.setdefault(entry_color, []).append(
                (entry_key, self._ranks[index])
            )
        # One new_group call per distinct color in a deterministic order
        # every rank computes identically; sort_ranks=False preserves the
        # key order as the sub-communicator rank order. A rank whose color
        # matches is a member of that partition by construction, so its
        # handle is always real.
        my_ranks = None
        my_group = None
        for split_color in sorted(partitions):
            member_ranks = [old for _, old in sorted(partitions[split_color])]
            handle = dist.new_group(
                ranks=member_ranks,
                sort_ranks=False,
                timeout=datetime.timedelta(seconds=self._timeout_seconds),
                group_desc=f'BUCToolkit split color={split_color}',
            )
            if color == split_color:
                my_ranks = member_ranks
                my_group = handle
        if color is None or my_group is None:
            return None
        return type(self)._from_group(my_ranks, my_group, self._timeout_seconds)

    def send(self, tensor: th.Tensor, dest: int) -> None:
        """Blocking tensor send to one rank."""
        dist.send(tensor, dst=self._ranks[dest], group=self._group)

    def recv(self, tensor: th.Tensor, source: int) -> None:
        """Blocking tensor receive from one rank, filling ``tensor`` in place."""
        dist.recv(tensor, src=self._ranks[source], group=self._group)

    def isend(self, tensor: th.Tensor, dest: int) -> Any:
        """Non-blocking tensor send to one rank (``Work`` handle)."""
        return dist.isend(tensor, dst=self._ranks[dest], group=self._group)

    def irecv(self, tensor: th.Tensor, source: int) -> Any:
        """Non-blocking tensor receive from one rank (``Work`` handle)."""
        return dist.irecv(tensor, src=self._ranks[source], group=self._group)

    def wait(self, request: Any) -> None:
        """Block until one point-to-point request completes."""
        request.wait()

    def waitall(self, requests: List[Any]) -> None:
        """Block until every point-to-point request completes."""
        for request in requests:
            request.wait()

    def test(self, request: Any) -> bool:
        """Report whether one point-to-point request has completed."""
        return bool(request.is_completed())

    def send_object(self, obj: Any, dest: int) -> None:
        """Blocking pickled-object send to one rank."""
        dist.send_object_list([obj], dst=self._ranks[dest], group=self._group)

    def recv_object(self, source: int) -> Any:
        """Blocking pickled-object receive from one rank."""
        object_list = [None]
        dist.recv_object_list(object_list, src=self._ranks[source], group=self._group)
        return object_list[0]

    def bcast(self, tensor: th.Tensor, root: int = 0) -> None:
        """Broadcast one tensor from ``root``, in place on every rank."""
        dist.broadcast(tensor, src=self._ranks[root], group=self._group)

    def bcast_object(self, obj: Any, root: int = 0) -> Any:
        """Broadcast one pickled object from ``root``."""
        object_list = [obj]
        dist.broadcast_object_list(object_list, src=self._ranks[root], group=self._group)
        return object_list[0]

    def allgather(self, tensor: th.Tensor) -> List[th.Tensor]:
        """Gather equal-shaped tensors from every rank, in rank order."""
        output_list = [th.empty_like(tensor) for _ in range(self.size)]
        dist.all_gather(output_list, tensor, group=self._group)
        return output_list

    def allgather_object(self, obj: Any) -> List[Any]:
        """Gather one pickled object from every rank, in rank order."""
        gathered = [None] * self.size
        dist.all_gather_object(gathered, obj, group=self._group)
        return gathered

    def reduce(self, tensor: th.Tensor, operation: str, root: int = 0) -> None:
        """Reduce one tensor into ``root``'s copy, in place."""
        dist.reduce(
            tensor,
            dst=self._ranks[root],
            op=self._resolve_reduce_operation(operation),
            group=self._group,
        )

    def allreduce(self, tensor: th.Tensor, operation: str) -> None:
        """Reduce one tensor across all ranks, in place."""
        dist.all_reduce(
            tensor, op=self._resolve_reduce_operation(operation), group=self._group
        )

    def reduce_scatter(
            self,
            output: th.Tensor,
            input_list: List[th.Tensor],
            operation: str,
    ) -> None:
        """Reduce the input lists and scatter one segment per rank."""
        dist.reduce_scatter(
            output,
            input_list,
            op=self._resolve_reduce_operation(operation),
            group=self._group,
        )

    def barrier(self) -> None:
        """Block until every rank reaches the barrier."""
        dist.barrier(group=self._group)
