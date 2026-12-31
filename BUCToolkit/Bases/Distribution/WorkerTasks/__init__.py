"""
Worker-task layer: the task protocol, the envelope's wire vocabulary, the
format checker, the concrete tasks, and the package-level entry gate.

This package is the composition root: it names the concrete task classes
and binds them to the neutral gate, the way the MPI package names its
backends. The task comes from the ``BUCTOOLKIT_WORKER_TASK`` environment
family (built-in keyword, or the ``_FILE``/``_NAME`` pair for a custom
task); with neither set, the default built-in task binds.
"""
import hashlib
import importlib.util
import os
import sys
from functools import partial

from BUCToolkit.Bases.Distribution.WorkerTasks.WorkerTask import (
    ArgsPointer,
    BaseWorkerTask,
    check_construction_info,
    handle_multiprocessing as _handle_multiprocessing,
    KwargsPointer,
)
from BUCToolkit.Bases.Distribution.WorkerTasks.ScalableModelEvalTask import (
    ScalableModelEvalTask,
)

# Built-in task presets: keyword -> task class. The keyword is the
# deployment-side name mirroring the class; the wire protocol carries no
# task name.
_BUILTIN_WORKER_TASKS = {'scalable_model_eval': ScalableModelEvalTask}


def _load_worker_task(task_file: str, task_class_name: str) -> type:
    """Load a custom worker task class from a file.

    Follows the house user-defined loader idiom (``cli/main.py``): file
    existence check, ``spec_from_file_location`` under a content-hash
    module name, ``sys.modules`` registration with restoration on failure,
    and attribute lookup.

    Raises:
        FileNotFoundError: If ``task_file`` does not exist.
        ImportError: If Python cannot create an executable loader.
        AttributeError: If the named class is absent from the module.
        TypeError: If the named object is not a ``BaseWorkerTask`` subclass.
    """
    if not os.path.isfile(task_file):
        raise FileNotFoundError(f'File {task_file} not found.')
    realpath = os.path.realpath(task_file, strict=True)
    enc_path = hashlib.md5(realpath.encode()).hexdigest()
    module_name = f'udf_{enc_path}'
    spec = importlib.util.spec_from_file_location(module_name, task_file)
    if spec is None or spec.loader is None:
        raise ImportError(
            f'Cannot load module from {task_file}: no module loader is '
            f'available.'
        )
    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
        raise
    task_class = getattr(module, task_class_name, None)
    if task_class is None:
        raise AttributeError(
            f'Task class {task_class_name} not found in {task_file}.'
        )
    if not (isinstance(task_class, type)
            and issubclass(task_class, BaseWorkerTask)):
        raise TypeError(
            f'`{task_class_name}` from {task_file} must be a BaseWorkerTask '
            f'subclass, but got {task_class!r}.'
        )
    return task_class


_task_keyword = os.environ.get('BUCTOOLKIT_WORKER_TASK')
_task_file = os.environ.get('BUCTOOLKIT_WORKER_TASK_FILE')
_task_class_name = os.environ.get('BUCTOOLKIT_WORKER_TASK_NAME')
# An empty value means "unset", mirroring the mpi_init backend fallback.
if _task_keyword is not None and len(_task_keyword) == 0:
    _task_keyword = None
if _task_file is not None and len(_task_file) == 0:
    _task_file = None
if _task_class_name is not None and len(_task_class_name) == 0:
    _task_class_name = None

if (_task_keyword is not None
        and (_task_file is not None or _task_class_name is not None)):
    raise ValueError(
        '`BUCTOOLKIT_WORKER_TASK` and `BUCTOOLKIT_WORKER_TASK_FILE`/'
        '`BUCTOOLKIT_WORKER_TASK_NAME` are mutually exclusive.'
    )
if (_task_file is None) != (_task_class_name is None):
    raise ValueError(
        '`BUCTOOLKIT_WORKER_TASK_FILE` and `BUCTOOLKIT_WORKER_TASK_NAME` '
        'must be provided together.'
    )

if _task_keyword is not None:
    _worker_task = _BUILTIN_WORKER_TASKS.get(_task_keyword)
    if _worker_task is None:
        raise ValueError(
            f'Unknown `BUCTOOLKIT_WORKER_TASK` {_task_keyword!r}; built-in '
            f'task keywords: {sorted(_BUILTIN_WORKER_TASKS)}.'
        )
elif _task_file is not None:
    _worker_task = _load_worker_task(_task_file, _task_class_name)
else:
    _worker_task = ScalableModelEvalTask

handle_multiprocessing = partial(_handle_multiprocessing, _worker_task)

__all__ = [
    'ArgsPointer',
    'BaseWorkerTask',
    'check_construction_info',
    'handle_multiprocessing',
    'KwargsPointer',
    'ScalableModelEvalTask',
]
