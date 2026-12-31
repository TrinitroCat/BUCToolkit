#  Copyright (c) 2026.12.30, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: WorkerTask.py
#  Environment: Python 3.12
"""Worker-task protocol, the envelope's wire vocabulary, the format checker, and the entry gate.

The entry gate diverts non-zero launcher ranks at import;
``check_construction_info`` validates the wire envelope; ``ArgsPointer``
and ``KwargsPointer`` are the envelope's dependency holes. Every
construction decision belongs to the concrete task subclass; the gate
protocol is documented in the package README.
"""
import sys
import traceback
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List

from BUCToolkit.Bases.Distribution.MPI import BaseMPI, mpi_init
from BUCToolkit.utils.exceptions import WorkerProcessExit


class ArgsPointer:
    """A positional dependency hole in the ``data.args`` wire payload.

    The worker refills the hole with the instances of the ``code.classes``
    entries that ``deps`` names (indices of preceding classes); the optional
    ``preprocessing`` (picklable) receives those instances — a list, in deps
    order — and returns the real argument. A pointer that is a whole
    ``args[i]`` entry expands into the positional arguments; a nested one
    fills its slot:

    ``'args': [tuple(), ArgsPointer([0])]`` — the evaluator takes the model
    ``'args': [(ArgsPointer([0, 1]),)]`` — ``ClassA([inst0, inst1])``
    ``'args': [ArgsPointer([0, 1], preprocessing=set)]`` — ``ClassA({inst0, inst1})``
    """

    def __init__(
            self,
            deps: List[int],
            preprocessing: Callable[[List[Any]], Any] | None = None,
    ) -> None:
        self.deps = list(deps)
        self.preprocessing = preprocessing

    def resolve(self, objects: List[Any]) -> Any:
        """Resolve ``deps`` against ``objects``; apply ``preprocessing`` when set."""
        resolved = [objects[dep] for dep in self.deps]
        if self.preprocessing is not None:
            return self.preprocessing(resolved)
        return resolved


class KwargsPointer:
    """A keyword dependency hole in the ``data.kwargs`` wire payload.

    The worker refills the hole with the instances of the ``code.classes``
    entries that ``deps`` names (each keyword maps to an index of a preceding
    class); the optional ``preprocessing`` (picklable) receives the resolved
    keyword → instance mapping and returns the real argument. A whole-entry
    pointer expands into the keywords; a nested one fills its keyword:
    ``{'model': KwargsPointer({'model': 0})}`` — ``ClassA(model=inst0)``.
    """

    def __init__(
            self,
            deps: Dict[str, int],
            preprocessing: Callable[[Dict[str, Any]], Any] | None = None,
    ) -> None:
        self.deps = dict(deps)
        self.preprocessing = preprocessing

    def resolve(self, objects: List[Any]) -> Any:
        """Resolve ``deps`` against ``objects``; apply ``preprocessing`` when set."""
        resolved = {name: objects[dep] for name, dep in self.deps.items()}
        if self.preprocessing is not None:
            return self.preprocessing(resolved)
        return resolved


class BaseWorkerTask(ABC):
    """Protocol base for one unit of distributed worker work.

    The base is a pure holder: it stores the ``construction_info`` envelope
    and the process-lifetime communicator and leaves every construction
    decision to the subclass. ``run`` serves the task's work over ``comm``;
    ``close`` releases its resources (the gate calls it on every exit path).
    """

    def __init__(self, construction_info: Dict[str, Any], comm: BaseMPI) -> None:
        self._construction_info = construction_info
        self._comm = comm

    @abstractmethod
    def run(self) -> None:
        """Run the task's work over ``self._comm``."""

    @abstractmethod
    def close(self) -> None:
        """Release the task's resources."""


def _check_pointer_deps(pointer: Any, index: int) -> str | None:
    """Check one pointer's deps: int indices referencing a preceding class only."""
    deps = pointer.deps
    if isinstance(pointer, KwargsPointer):
        if not isinstance(deps, dict):
            return (
                'A KwargsPointer deps must be a dict mapping keyword to '
                f'class index, but got {deps!r}.'
            )
        for name, dep in deps.items():
            if not isinstance(name, str):
                return f'A KwargsPointer deps key must be a str, but got {name!r}.'
            if isinstance(dep, bool) or not isinstance(dep, int):
                return (
                    'A KwargsPointer deps value must be an int class index, '
                    f'but got {dep!r} (keyword {name!r}).'
                )
            if not 0 <= dep < index:
                return (
                    'A KwargsPointer deps value must reference a preceding '
                    f'class, but got {dep} for keyword {name!r} at class '
                    f'index {index}.'
                )
    else:
        if not isinstance(deps, (list, tuple)):
            return (
                'An ArgsPointer deps must be a list of class indices, but '
                f'got {deps!r}.'
            )
        for dep in deps:
            if isinstance(dep, bool) or not isinstance(dep, int):
                return (
                    'An ArgsPointer deps entry must be an int class index, '
                    f'but got {dep!r}.'
                )
            if not 0 <= dep < index:
                return (
                    'An ArgsPointer deps entry must reference a preceding '
                    f'class, but got {dep} at class index {index}.'
                )
    return None


def check_construction_info(construction_info: Any) -> str | None:
    """Check the format legality of a construction_info envelope.

    Pure public function: the four top-level fields, the ``code``/``data``
    structure, per-class length agreement, and every dependency pointer's
    index discipline (``preprocessing`` is never called). Task-specific
    semantics belong to the task's construction.

    Args:
        construction_info: The envelope broadcast by rank 0.

    Returns:
        ``None`` when legal; otherwise the first violation as a message.
    """
    if not isinstance(construction_info, dict):
        return (
            f'construction_info must be a dict, but got '
            f'{type(construction_info)}.'
        )
    for field in ('code', 'data', 'heap', 'environ'):
        if field not in construction_info:
            return f'construction_info is missing the {field!r} field.'
    code = construction_info['code']
    data = construction_info['data']
    if not isinstance(code, dict):
        return f'`code` must be a dict, but got {type(code)}.'
    if not isinstance(data, dict):
        return f'`data` must be a dict, but got {type(data)}.'
    for field in ('src', 'classes'):
        if field not in code:
            return f'`code` is missing the {field!r} field.'
    for field in ('args', 'kwargs'):
        if field not in data:
            return f'`data` is missing the {field!r} field.'
    if not isinstance(code['src'], str):
        return f'`code.src` must be a str, but got {type(code["src"])}.'
    class_names = code['classes']
    if not isinstance(class_names, (list, tuple)) or any(
            not isinstance(name, str) for name in class_names):
        return f'`code.classes` must be a list of str, but got {class_names!r}.'
    args = data['args']
    kwargs = data['kwargs']
    if not isinstance(args, (list, tuple)) or not isinstance(kwargs, (list, tuple)):
        return (
            '`data.args` and `data.kwargs` must be sequences with one '
            'entry per declared class.'
        )
    if len(class_names) != len(args) or len(class_names) != len(kwargs):
        return (
            f'`code.classes`, `data.args`, and `data.kwargs` must have '
            f'equal lengths, but got {len(class_names)}, {len(args)}, and '
            f'{len(kwargs)}.'
        )
    # Pointer discipline: every hole the task resolution will visit must
    # carry well-formed deps — ints (bools are not indices) referencing
    # preceding classes only. The walk mirrors the worker's resolution
    # depth exactly: a whole entry or one nesting level (tuple elements /
    # dict values); the checker never calls `preprocessing`.
    for index in range(len(class_names)):
        entry = args[index]
        if isinstance(entry, ArgsPointer):
            violation = _check_pointer_deps(entry, index)
            if violation is not None:
                return violation
        elif isinstance(entry, (tuple, list)):
            for element in entry:
                if isinstance(element, (ArgsPointer, KwargsPointer)):
                    violation = _check_pointer_deps(element, index)
                    if violation is not None:
                        return violation
        entry = kwargs[index]
        if isinstance(entry, KwargsPointer):
            violation = _check_pointer_deps(entry, index)
            if violation is not None:
                return violation
        elif isinstance(entry, dict):
            for value in entry.values():
                if isinstance(value, (ArgsPointer, KwargsPointer)):
                    violation = _check_pointer_deps(value, index)
                    if violation is not None:
                        return violation
    return None


def handle_multiprocessing(task_class: type[BaseWorkerTask]) -> None:
    """Divert non-zero launcher ranks into the worker task flow.

    The package root calls this at import, before any program code loads.
    The worker flow is straight-line: block for the envelope, check its
    format, construct the task, report the status (failed workers included,
    so rank 0's collection never waits for a dead rank), run, and exit.
    Rank 0 — and every single-process run — returns immediately.

    Args:
        task_class: The concrete task class named by the composition root;
            the framework itself knows no task.

    Raises:
        TypeError: If ``task_class`` is not a ``BaseWorkerTask`` subclass.
        WorkerProcessExit: Always on a worker rank, after its status report
            and task close complete; the exit code is zero because a failed
            worker already reported its traceback.
    """
    if not (isinstance(task_class, type)
            and issubclass(task_class, BaseWorkerTask)):
        raise TypeError(
            f'`task_class` must be a BaseWorkerTask subclass, but got '
            f'{task_class!r}.'
        )
    comm = mpi_init()
    if comm.rank == 0:
        return
    rank = comm.rank
    print(
        f'[BUCToolkit] worker rank {rank}/{comm.size} started; waiting for '
        f'construction info from rank 0.',
        file=sys.stderr,
    )
    status: str | None = None
    task = None
    try:
        construction_info = comm.bcast_object(None, root=0)
        status = check_construction_info(construction_info)
        if status is None:
            task = task_class(construction_info, comm)
    except Exception:
        status = traceback.format_exc()
    # Every worker reports its construction status — including failed ones.
    try:
        comm.allgather_object({'status': status})
    except Exception:
        pass  # Rank 0 is unreachable; the exit below still runs.
    if status is not None:
        raise WorkerProcessExit
    try:
        task.run()
    except Exception:
        failure = traceback.format_exc()
        print(
            f'[BUCToolkit] worker rank {rank} task run failed:\n{failure}',
            file=sys.stderr,
        )
        # Best-effort report: rank 0 waits for a result status, and the
        # mismatched generation makes it fail fast with this traceback.
        try:
            comm.send_object(('result', -1, failure), 0)
        except Exception:
            pass
        raise WorkerProcessExit
    finally:
        task.close()
    raise WorkerProcessExit
