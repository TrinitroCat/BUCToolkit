class FatalError(RuntimeError):
    """An unrecoverable error that requires aborting the current task."""


class IterationStuckError(RuntimeError):
    """Raised when an iterative algorithm cannot make a meaningful update."""


class WorkerProcessExit(SystemExit):
    """Terminate a worker process after its task flow completes.

    ``SystemExit`` is a ``BaseException``: ``except Exception`` blocks
    cannot swallow it, and unwinding runs every active ``finally`` section.
    """
