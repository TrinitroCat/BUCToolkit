#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: basempi_test.py
#  Environment: Python 3.12
"""Integration tests for the BaseMPI communicator protocol over Gloo.

Standalone script (not ``unittest``): every session runs inside a fresh
4-rank ``torch.distributed`` process group launched as subprocesses with
``RANK``/``WORLD_SIZE``/``MASTER_PORT`` — deliberately without
``MASTER_ADDR``, so the package entry gate (installed at
``import BUCToolkit``) stays inert and each session joins the group
explicitly. A driver-side unit check runs first and covers the sentinel
communicator, the task base protocol, and the envelope format checker on
CPU.
Sessions:

- ``world``: the full tensor and object surface on the world communicator
  (blocking and non-blocking P2P, ``waitall``/``test``, ``bcast``,
  ``allgather``, ``reduce``, ``allreduce`` with ``'sum'`` and ``'prod'`` —
  the latter covering the ``ReduceOp.PRODUCT`` mapping —
  ``reduce_scatter``, ``barrier``, object P2P, and ``bcast_object``).
- ``split``: sub-communicator derivation (``color = rank % 2``),
  comm-relative rank/size, collective isolation between sub-communicators,
  sub P2P and object traffic, the nested-split ``NotImplementedError``
  boundary, and argument validation.
- ``key``: split key ordering with the old-rank tie-break, in-sub
  ordering verification, and mixed non-participation (``color=None``
  ranks still drive the group creation and receive ``None``).

The ``reduce_scatter`` payload is deliberately interpretation-robust:
every rank contributes a list of ``size`` unit tensors valued ``rank + 1``;
under both the concatenation-and-split and the per-element-reduce-and-
hand-out readings of the torch contract, the element-wise sum lands on
every rank, so the assertion pins the reduction, not a contested scatter
layout.

Run: ``python testsuite/regression_test/basempi_test.py``; exits nonzero
when the unit check or any session fails and prints each rank's captured
output.
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch as th

from BUCToolkit.Bases.Distribution.MPI import _SingleRankComm, mpi_init
from BUCToolkit.Bases.Distribution.MPI.GlooMPI import GlooMPI
from BUCToolkit.Bases.Distribution.WorkerTasks import (
    BaseWorkerTask,
    check_construction_info,
)

_SESSION_TIMEOUT_SECONDS = 600.0
_WORLD_SIZE = 4


def _session_world() -> None:
    """Exercise the full protocol surface on the world communicator."""
    comm = GlooMPI(
        master_addr='127.0.0.1', master_port=os.environ['MASTER_PORT'],
    )
    rank = comm.rank
    size = comm.size
    assert size == _WORLD_SIZE, f'world size mismatch: {size}'
    assert rank == int(os.environ['RANK']), f'rank mismatch: {rank}'

    # The mpi_init reuse state: the group is now initialized, so a second
    # initialization binds to it — the torchrun production path where the
    # wrapper is constructed without an explicit comm.
    reused = mpi_init()
    assert reused.rank == rank and reused.size == size, (
        f'mpi_init must reuse the initialized group, got rank '
        f'{reused.rank} of size {reused.size}'
    )

    # Blocking P2P: rank 0 -> rank 2 (the two ranks rendezvous; the rest
    # wait at the barrier).
    if rank == 0:
        comm.send(th.tensor([42.0]), dest=2)
    elif rank == 2:
        buffer = th.empty(1)
        comm.recv(buffer, source=0)
        assert float(buffer[0]) == 42.0, f'P2P payload mismatch: {buffer}'
    comm.barrier()

    # Non-blocking P2P: rank 1 -> rank 3, waited on both sides, then
    # polled through test().
    if rank == 1:
        request = comm.isend(th.tensor([7.5]), dest=3)
        comm.waitall([request])
    elif rank == 3:
        buffer = th.empty(1)
        request = comm.irecv(buffer, source=1)
        comm.waitall([request])
        assert float(buffer[0]) == 7.5, f'P2P payload mismatch: {buffer}'
        assert comm.test(request) is True, 'completed request must test True'
    comm.barrier()

    # bcast from rank 0.
    tensor = th.zeros(3)
    if rank == 0:
        tensor[:] = th.tensor([1.0, 2.0, 3.0])
    comm.bcast(tensor, root=0)
    assert th.equal(tensor, th.tensor([1.0, 2.0, 3.0])), f'bcast mismatch: {tensor}'

    # allgather (tensor): every rank contributes [rank]; results arrive in
    # rank order.
    parts = comm.allgather(th.tensor([float(rank)]))
    assert len(parts) == size, f'allgather length mismatch: {len(parts)}'
    assert all(
        float(parts[index][0]) == float(index) for index in range(size)
    ), f'allgather order mismatch: {parts}'

    # allgather_object.
    gathered = comm.allgather_object({'rank': rank})
    assert [item['rank'] for item in gathered] == list(range(size)), gathered

    # reduce into rank 0: 1 + 2 + 3 + 4 = 10.
    tensor = th.tensor([float(rank + 1)])
    comm.reduce(tensor, 'sum', root=0)
    if rank == 0:
        assert float(tensor[0]) == 10.0, f'reduce mismatch: {tensor}'

    # allreduce with 'sum' and with 'prod' (the PRODUCT enum mapping).
    tensor = th.tensor([float(rank)])
    comm.allreduce(tensor, 'sum')
    assert float(tensor[0]) == float(sum(range(size))), f'allreduce sum: {tensor}'
    tensor = th.tensor([float(rank + 1)])
    comm.allreduce(tensor, 'prod')
    assert float(tensor[0]) == 24.0, f'allreduce prod mismatch: {tensor}'

    # reduce_scatter with the interpretation-robust payload documented at
    # module level: every rank ends with the element-wise sum, 10.0.
    input_list = [th.ones(1) * float(rank + 1) for _ in range(size)]
    output = th.empty(1)
    comm.reduce_scatter(output, input_list, 'sum')
    assert th.allclose(output, th.tensor([10.0])), f'reduce_scatter mismatch: {output}'

    # Object P2P: rank 0 -> rank 1; bcast_object from rank 2.
    if rank == 0:
        comm.send_object({'cmd': 'ping', 'n': 7}, dest=1)
    elif rank == 1:
        message = comm.recv_object(source=0)
        assert message == {'cmd': 'ping', 'n': 7}, f'object mismatch: {message}'
    payload = {'msg': 'hello'} if rank == 2 else None
    payload = comm.bcast_object(payload, root=2)
    assert payload == {'msg': 'hello'}, f'bcast_object mismatch: {payload}'

    comm.barrier()


def _session_split() -> None:
    """Derive sub-communicators and verify their isolated semantics."""
    comm = GlooMPI(
        master_addr='127.0.0.1', master_port=os.environ['MASTER_PORT'],
    )
    rank = comm.rank
    size = comm.size

    # color = rank % 2 -> members [0, 2] and [1, 3]; key = rank orders
    # within each color (ascending global order here).
    sub = comm.split(rank % 2, rank)
    assert sub is not None, 'participating rank must receive a sub-communicator'
    assert sub.size == size // 2, f'sub size mismatch: {sub.size}'
    assert sub.rank == rank // 2, f'sub rank mismatch: {sub.rank}'

    # Collective isolation: the sum stays inside each sub-communicator.
    tensor = th.tensor([float(rank)])
    sub.allreduce(tensor, 'sum')
    expected = float(sum(r for r in range(size) if r % 2 == rank % 2))
    assert float(tensor[0]) == expected, f'sub allreduce mismatch: {tensor}'

    # Sub P2P and object traffic use comm-relative ranks.
    if sub.rank == 0:
        sub.send(th.tensor([11.0]), dest=1)
        sub.send_object({'s': sub.rank}, dest=1)
    elif sub.rank == 1:
        buffer = th.empty(1)
        sub.recv(buffer, source=0)
        assert float(buffer[0]) == 11.0, f'sub P2P mismatch: {buffer}'
        message = sub.recv_object(source=0)
        assert message == {'s': 0}, f'sub object mismatch: {message}'
    sub.barrier()

    # Nested split is the documented Gloo boundary: the protocol keeps the
    # operation and the backend raises before any collective.
    try:
        sub.split(0, 0)
    except NotImplementedError:
        pass
    else:
        raise AssertionError('nested split must raise NotImplementedError')

    # Argument validation happens before any collective, on every rank.
    for bad_color, bad_key in (('red', 0), (0, 'x')):
        try:
            comm.split(bad_color, bad_key)
        except TypeError:
            pass
        else:
            raise AssertionError(
                f'split({bad_color!r}, {bad_key!r}) must raise TypeError'
            )

    # The world communicator remains usable after every split.
    comm.barrier()


def _session_key() -> None:
    """Verify split key ordering, the tie-break, and non-participation."""
    comm = GlooMPI(
        master_addr='127.0.0.1', master_port=os.environ['MASTER_PORT'],
    )
    rank = comm.rank
    size = comm.size

    # Keys [2, 0, 2, 1] over world ranks 0..3 order the single color-0
    # group as [1, 3, 0, 2]: ascending key, ties broken by the old rank.
    keys = [2, 0, 2, 1]
    expected_order = [1, 3, 0, 2]
    sub = comm.split(0, keys[rank])
    assert sub is not None and sub.size == size, 'single-color split must cover all ranks'
    assert sub.rank == expected_order.index(rank), f'key order mismatch: {sub.rank}'

    # Verify the order from inside: allgather_object returns contributions
    # in sub-rank order.
    gathered = sub.allgather_object({'rank': rank})
    assert [item['rank'] for item in gathered] == expected_order, gathered
    sub.barrier()

    # Mixed non-participation: ranks 0..size-2 join color 1; the last rank
    # passes None (the MPI_COMM_NULL analogue) but still drives the
    # internal exchanges and group creation.
    color = 1 if rank < size - 1 else None
    sub2 = comm.split(color, rank)
    if color is None:
        assert sub2 is None, 'non-participant must receive None'
    else:
        assert sub2 is not None, 'participant must receive a sub-communicator'
        assert sub2.size == size - 1, f'sub2 size mismatch: {sub2.size}'
        assert sub2.rank == rank, f'sub2 rank mismatch: {sub2.rank}'

    comm.barrier()


def _check_local() -> None:
    """Run the CPU-only unit checks in the driver process.

    The driver has no launcher environment: the package entry gate returned
    the neutral sentinel at import, and ``mpi_init`` must keep doing so.
    The checks cover the sentinel surface, the task base protocol, and the
    public envelope format checker.

    Returns:
        None.

    Raises:
        AssertionError: On any violated expectation.
    """
    comm = mpi_init()
    if not isinstance(comm, _SingleRankComm):
        raise AssertionError(
            'the driver without a launcher environment must get the '
            f'sentinel, got {comm!r}'
        )
    assert comm.rank == 0 and comm.size == 1, (
        'sentinel must report rank 0 of one'
    )
    try:
        comm.barrier()
    except RuntimeError:
        pass
    else:
        raise AssertionError('sentinel operations must raise RuntimeError')

    try:
        BaseWorkerTask({}, comm)
    except TypeError:
        pass
    else:
        raise AssertionError('BaseWorkerTask must not be instantiable')

    valid = {
        'code': {
            'src': 'class FakeModel:\n    pass\n',
            'classes': ['FakeModel'],
        },
        'data': {'args': [()], 'kwargs': [{}]},
        'heap': {'state_dict': {}},
        'environ': {'devices_list': ['cpu']},
    }
    if check_construction_info(valid) is not None:
        raise AssertionError('a legal envelope must check out as None')

    def broken(mutate) -> None:
        case = {
            'code': dict(valid['code']),
            'data': dict(valid['data']),
            'heap': dict(valid['heap']),
            'environ': dict(valid['environ']),
        }
        mutate(case)
        result = check_construction_info(case)
        if not isinstance(result, str):
            raise AssertionError(
                f'the broken envelope must yield a message: {case!r}'
            )

    broken(lambda case: case.pop('heap'))
    broken(lambda case: case.update(code='not-a-dict'))
    broken(lambda case: case['code'].update(src=42))
    broken(lambda case: case['code'].update(classes=['FakeModel', 'Other']))
    broken(lambda case: case['data'].update(args=[(), ()]))
    broken(lambda case: case['data'].update(kwargs=5))
    if not isinstance(check_construction_info('nope'), str):
        raise AssertionError('a non-dict envelope must yield a message')


def _free_port() -> int:
    """Return a currently free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return int(probe.getsockname()[1])


def _run_session(session: str) -> bool:
    """Run one session in a fresh world-size process group.

    Args:
        session: One of ``'world'``, ``'split'``, or ``'key'``.

    Returns:
        ``True`` when every rank exited cleanly within the deadline.
    """
    port = _free_port()
    environment = dict(os.environ)
    # No MASTER_ADDR: the entry gate's stray-environment guard keeps the
    # session subprocesses inert; each session joins explicitly instead.
    environment.pop('MASTER_ADDR', None)
    environment.update({
        'MASTER_PORT': str(port),
        'WORLD_SIZE': str(_WORLD_SIZE),
    })
    script_path = str(Path(__file__).resolve())
    processes = [
        subprocess.Popen(
            [sys.executable, script_path, '--session', session],
            env=dict(environment, RANK=str(rank)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for rank in range(_WORLD_SIZE)
    ]
    outputs: list = []
    failed = False
    deadline = time.monotonic() + _SESSION_TIMEOUT_SECONDS
    for rank, process in enumerate(processes):
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, 0)
            output, _ = process.communicate(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate()
            output = (output or '') + (
                f'\n[session {session}] rank {rank} exceeded the session timeout'
            )
            failed = True
        outputs.append(output or '')
        if process.returncode != 0:
            failed = True
    for rank, output in enumerate(outputs):
        if output.strip():
            print(f'--- {session} rank {rank} output ---\n{output}')
    return not failed


def main() -> int:
    """Run the unit check and every session as a driver, or one session as
    a rank process.

    Returns:
        The process exit code: ``0`` on success, ``1`` on any failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--session',
        choices=('world', 'split', 'key'),
        default=None,
        help='internal: run a single session as one rank process',
    )
    args = parser.parse_args()
    if args.session is not None:
        sessions = {
            'world': _session_world,
            'split': _session_split,
            'key': _session_key,
        }
        sessions[args.session]()
        return 0
    try:
        _check_local()
        local_ok = True
    except AssertionError as exc:
        print(f'local unit checks failed: {exc}')
        local_ok = False
    session_failures = [
        session for session in ('world', 'split', 'key')
        if not _run_session(session)
    ]
    failures = ([] if local_ok else ['local']) + session_failures
    if len(failures) > 0:
        print(f'BASEMPI TEST FAILED: {failures}')
        return 1
    print('BASEMPI TEST PASS: local checks, world surface, split derivation, '
          'key ordering')
    return 0


if __name__ == '__main__':
    sys.exit(main())
