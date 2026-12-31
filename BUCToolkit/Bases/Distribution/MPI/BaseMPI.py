#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: BaseMPI.py
#  Environment: Python 3.12
"""MPI-subset communication protocol and pluggable backends.

This module fixes one point-to-point and collective surface that every
communication backend implements, so model wrappers and other consumers stay
backend agnostic. Two channels are distinguished because backends differ
exactly along this axis:

- Tensor channel (``send``, ``recv``, ``isend``, ``irecv``, ``bcast``,
  ``allgather``, ``reduce``, ``allreduce``, ``reduce_scatter``): typed tensor
  payloads, the MPI buffer analogue. The Gloo backend carries CPU staging
  tensors; future NCCL/RCCL backends would carry GPU tensors.
- Object channel (``send_object``, ``recv_object``, ``bcast_object``,
  ``allgather_object``): pickled Python objects such as commands, graph
  batches, and status reports. Gloo and mpi4py backends carry objects;
  NCCL/RCCL cannot pickle and must leave these unimplemented.

Every implementation is a communicator in the MPI sense: it binds one
process group, and ``rank``/``size`` plus every ``dest``, ``source``, and
``root`` argument are relative to that communicator. The instance built
from a backend is the world communicator (the default process group);
sub-communicators derive from it via ``split(color, key)`` with
``MPI_Comm_split`` semantics.

Deliberate, minimal deviations from MPI:

- No tags. Matching uses explicit ``(source, destination)`` pairs plus
  generation-tagged payloads; MPI's tag space is not modelled.
- No ``destroy``/``finalize``. A process group's lifecycle belongs to its
  creator (launcher or explicit initializer); backends only borrow it and
  must never destroy it.
- The object channel is blocking only: Gloo provides no non-blocking object
  operations, so ``isend``/``irecv`` cover tensors only.
- ``waitany``, ``testany``, and ``testall`` are omitted: Gloo has no native
  primitives for them and generation barriers express the current need.
- ``sendrecv``, ``probe``/``iprobe``, and the uneven ``gather``/``scatter``/
  ``alltoall`` families are omitted: hub-and-spoke dispatch/collect uses
  explicit per-worker point-to-point operations whose sizes are already
  known from the workload assignment.

Backends implement the full surface and raise for operations their
transport cannot support.
"""
from abc import ABC, abstractmethod
from typing import Any, List

import torch as th


# The default bounds both the distributed rendezvous and every communication
# operation: it covers rank-0 model loading and worker construction while the
# other ranks wait, and is not a per-step command timeout. A worker left
# waiting for a master that never initializes exits cleanly at this deadline.
_DEFAULT_TIMEOUT_SECONDS = 15.0 * 60.0


class BaseMPI(ABC):
    """Abstract MPI-subset communicator protocol.

    Binds one process group and exposes the tensor and object channel
    operations documented at module level; ``rank``/``size`` and every
    ``dest``/``source``/``root`` are relative to this communicator. Request
    handles from ``isend``/``irecv`` are opaque and support ``wait()``/
    ``test()``.

    Attributes:
        rank: This process's rank within the communicator.
        size: Total number of ranks in the communicator.
    """

    @property
    @abstractmethod
    def rank(self) -> int:
        """Return this process's rank within this communicator."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Return the total number of ranks in this communicator."""

    @abstractmethod
    def split(self, color: int | None, key: int) -> 'BaseMPI | None':
        """Split the communicator with ``MPI_Comm_split`` semantics.

        Ranks sharing one ``color`` form a new sub-communicator; within it,
        ranks are ordered by ``key`` ascending, ties broken by the old rank.
        Every rank of this communicator must call ``split`` — including
        non-participants — so the internal group creation stays collective;
        ``color=None`` joins no sub-communicator and receives ``None``.

        Args:
            color: The sub-communicator color; ``None`` marks a
                non-participant.
            key: The ordering key within the color, ascending.

        Returns:
            The new sub-communicator, or ``None`` for non-participants.

        Raises:
            TypeError: If ``color``/``key`` have invalid types.
            NotImplementedError: If this backend cannot derive further
                sub-communicators.
        """

    @abstractmethod
    def send(self, tensor: th.Tensor, dest: int) -> None:
        """Blocking tensor send to one rank.

        Args:
            tensor: Contiguous tensor payload to send.
            dest: Destination rank within this communicator.
        """

    @abstractmethod
    def recv(self, tensor: th.Tensor, source: int) -> None:
        """Blocking tensor receive from one rank, filling ``tensor`` in place.

        The caller must pre-shape ``tensor``; the expected shape and dtype are
        announced out of band (for example by a command payload).

        Args:
            tensor: Pre-shaped destination tensor.
            source: Source rank within this communicator.
        """

    @abstractmethod
    def isend(self, tensor: th.Tensor, dest: int) -> Any:
        """Non-blocking tensor send to one rank.

        Args:
            tensor: Contiguous tensor payload to send.
            dest: Destination rank within this communicator.

        Returns:
            An opaque request handle supporting ``wait()`` and ``test()``.
        """

    @abstractmethod
    def irecv(self, tensor: th.Tensor, source: int) -> Any:
        """Non-blocking tensor receive from one rank.

        Args:
            tensor: Pre-shaped destination tensor filled in place.
            source: Source rank within this communicator.

        Returns:
            An opaque request handle supporting ``wait()`` and ``test()``.
        """

    @abstractmethod
    def wait(self, request: Any) -> None:
        """Block until one point-to-point request completes.

        Args:
            request: A handle returned by ``isend`` or ``irecv``.
        """

    @abstractmethod
    def waitall(self, requests: List[Any]) -> None:
        """Block until every point-to-point request completes.

        Args:
            requests: Handles returned by ``isend``/``irecv``.
        """

    @abstractmethod
    def test(self, request: Any) -> bool:
        """Report whether one point-to-point request has completed.

        Args:
            request: A handle returned by ``isend`` or ``irecv``.

        Returns:
            ``True`` if the request completed, ``False`` otherwise.
        """

    @abstractmethod
    def send_object(self, obj: Any, dest: int) -> None:
        """Blocking pickled-object send to one rank.

        Args:
            obj: Any picklable Python object.
            dest: Destination rank within this communicator.
        """

    @abstractmethod
    def recv_object(self, source: int) -> Any:
        """Blocking pickled-object receive from one rank.

        Args:
            source: Source rank within this communicator.

        Returns:
            The received Python object.
        """

    @abstractmethod
    def bcast(self, tensor: th.Tensor, root: int = 0) -> None:
        """Broadcast one tensor from ``root``, in place on every rank.

        Args:
            tensor: Tensor allocated on every rank with the root's shape.
            root: Broadcasting rank within this communicator.
        """

    @abstractmethod
    def bcast_object(self, obj: Any, root: int = 0) -> Any:
        """Broadcast one pickled object from ``root``.

        Args:
            obj: Object on the root rank; every rank receives a deserialized
                copy.
            root: Broadcasting rank within this communicator.

        Returns:
            The received object copy.
        """

    @abstractmethod
    def allgather(self, tensor: th.Tensor) -> List[th.Tensor]:
        """Gather equal-shaped tensors from every rank.

        Args:
            tensor: This rank's contribution; all ranks must match its shape
                and dtype.

        Returns:
            A list of ``size`` tensors in rank order.
        """

    @abstractmethod
    def allgather_object(self, obj: Any) -> List[Any]:
        """Gather one pickled object from every rank.

        Args:
            obj: This rank's contribution.

        Returns:
            A list of ``size`` deserialized objects in rank order.
        """

    @abstractmethod
    def reduce(self, tensor: th.Tensor, operation: str, root: int = 0) -> None:
        """Reduce one tensor into ``root``'s copy, in place.

        Args:
            tensor: Equal-shaped tensor on every rank; the result is valid at
                ``root``.
            operation: ``'sum'``, ``'prod'``, ``'max'``, or ``'min'``.
            root: Receiving rank within this communicator.
        """

    @abstractmethod
    def allreduce(self, tensor: th.Tensor, operation: str) -> None:
        """Reduce one tensor across all ranks, in place.

        Args:
            tensor: Equal-shaped tensor on every rank.
            operation: ``'sum'``, ``'prod'``, ``'max'``, or ``'min'``.
        """

    @abstractmethod
    def reduce_scatter(
            self,
            output: th.Tensor,
            input_list: List[th.Tensor],
            operation: str,
    ) -> None:
        """Reduce the input lists and scatter one segment per rank.

        Args:
            output: This rank's output segment.
            input_list: The per-rank input tensors to reduce.
            operation: ``'sum'``, ``'prod'``, ``'max'``, or ``'min'``.
        """

    @abstractmethod
    def barrier(self) -> None:
        """Block until every rank reaches the barrier."""


class _SingleRankComm(BaseMPI):
    """Sentinel communicator standing in for a process group that does not
    exist.

    ``mpi_init`` returns this neutral stand-in when no complete launcher
    environment is present, so ordinary single-process programs and tests
    run unchanged. It reports rank 0 of a world of one; every communication
    operation raises. The sentinel knows nothing about torch.distributed or
    launcher conventions: code requiring a live process group constructs
    its backend communicator directly.
    """

    @staticmethod
    def _raise_unsupported(operation: str) -> None:
        """Raise the sentinel's single failure mode."""
        raise RuntimeError(
            f'The single-process sentinel communicator cannot perform '
            f'{operation!r}: no launcher process group exists. Launch with '
            f'a distributed launcher (for example torchrun) to obtain a '
            f'real communicator.'
        )

    @property
    def rank(self) -> int:
        """Always ``0``."""
        return 0

    @property
    def size(self) -> int:
        """Always ``1``."""
        return 1

    def split(self, color: int | None, key: int) -> 'BaseMPI | None':
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('split')

    def send(self, tensor: th.Tensor, dest: int) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('send')

    def recv(self, tensor: th.Tensor, source: int) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('recv')

    def isend(self, tensor: th.Tensor, dest: int) -> Any:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('isend')

    def irecv(self, tensor: th.Tensor, source: int) -> Any:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('irecv')

    def wait(self, request: Any) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('wait')

    def waitall(self, requests: List[Any]) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('waitall')

    def test(self, request: Any) -> bool:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('test')

    def send_object(self, obj: Any, dest: int) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('send_object')

    def recv_object(self, source: int) -> Any:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('recv_object')

    def bcast(self, tensor: th.Tensor, root: int = 0) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('bcast')

    def bcast_object(self, obj: Any, root: int = 0) -> Any:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('bcast_object')

    def allgather(self, tensor: th.Tensor) -> List[th.Tensor]:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('allgather')

    def allgather_object(self, obj: Any) -> List[Any]:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('allgather_object')

    def reduce(self, tensor: th.Tensor, operation: str, root: int = 0) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('reduce')

    def allreduce(self, tensor: th.Tensor, operation: str) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('allreduce')

    def reduce_scatter(
            self,
            output: th.Tensor,
            input_list: List[th.Tensor],
            operation: str,
    ) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('reduce_scatter')

    def barrier(self) -> None:
        """Always raises — the sentinel has no peers."""
        self._raise_unsupported('barrier')

