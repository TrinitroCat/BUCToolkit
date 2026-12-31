"""
MPI-style communication for distributed computation: the backend-neutral
protocol, the concrete backends, and the initialization entry.
"""
import os

from BUCToolkit.Bases.Distribution.MPI.BaseMPI import BaseMPI, _SingleRankComm
from BUCToolkit.Bases.Distribution.MPI.GlooMPI import GlooMPI

# Backend registry: the initialization entry dispatches by name, so the
# entry gate and every other consumer stay free of backend-specific
# knowledge. New backends (for example mpi4py or NCCL) join this mapping
# without touching any caller.
_MPI_BACKENDS = {'gloo': GlooMPI}


def mpi_init(
        backend: str | None = None,
        master_addr: str | None = None,
        master_port: int | str | None = None,
        timeout: float | None = None,
) -> BaseMPI:
    """Initialize a communicator through the named backend.

    The single backend configuration entry: the name comes from ``backend``
    or — when ``None`` — from ``BUCTOOLKIT_MPI_BACKEND``, falling back to
    ``'gloo'``. The backend decides the three states: reuse an initialized
    process group, join through the launcher environment, or return the
    neutral single-rank sentinel.

    Args:
        backend: Registered backend name; ``None`` reads the environment
            variable and falls back to ``'gloo'``.
        master_addr: Optional rank-0 host address for TCP rendezvous.
        master_port: Optional rank-0 port; must accompany ``master_addr``.
        timeout: Optional rendezvous and operation timeout in seconds.

    Returns:
        A bound backend communicator, or the single-rank sentinel.

    Raises:
        TypeError: If ``backend`` is not a str.
        ValueError: If the backend name is not registered.
    """
    if backend is None:
        backend = os.environ.get('BUCTOOLKIT_MPI_BACKEND')
        if backend is None or len(backend) == 0:
            backend = 'gloo'
    if not isinstance(backend, str):
        raise TypeError(f'`backend` must be a str, but got {type(backend)}.')
    backend_class = _MPI_BACKENDS.get(backend)
    if backend_class is None:
        raise ValueError(
            f'Unknown communication backend {backend!r}; registered backends: '
            f'{sorted(_MPI_BACKENDS)}.'
        )
    return backend_class.mpi_init(
        master_addr=master_addr,
        master_port=master_port,
        timeout=timeout,
    )


__all__ = ['BaseMPI', 'GlooMPI', 'mpi_init', '_SingleRankComm']
