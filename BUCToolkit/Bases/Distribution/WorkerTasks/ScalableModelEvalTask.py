#  Copyright (c) 2026.12.30, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: ScalableModelEvalTask.py
#  Environment: Python 3.12
"""The scalable model-evaluation worker task.

Construction is this task's own decision: execute the transmitted source
into a rank-determined namespace, build the classes in order with their
``data`` pointer holes resolved against the instances built so far, and
load the model's weights from ``heap``. ``run`` serves the scalable round
protocol until rank 0 sends ``close``; ``close`` releases the evaluator.

The ``_ScalablePygWrapper`` import is deferred into ``run``: a module-level
import would invert the dependency (and cycle) between ``Bases.Distribution``
and ``model_wrappers``.
"""
import sys
import traceback
from types import ModuleType
from typing import Any, Dict, List

import torch as th

from BUCToolkit.Bases.Distribution.MPI import BaseMPI
from BUCToolkit.Bases.Distribution.WorkerTasks.WorkerTask import (
    ArgsPointer,
    BaseWorkerTask,
    KwargsPointer,
)


class ScalableModelEvalTask(BaseWorkerTask):
    """Serve one distributed model-evaluation replica.

    The envelope: ``code`` carries the concatenated model and evaluator
    sources with both class names in construction order; ``data`` the
    per-class construction arguments (dependency holes refilled with the
    instances they name — the model is never sent, only pointed at);
    ``heap`` the ``state_dict`` plus the round configuration; ``environ``
    the per-rank ``devices_list``.
    """

    def __init__(self, construction_info: Dict[str, Any], comm: BaseMPI) -> None:
        """Rebuild the local evaluator from the envelope.

        Raises:
            TypeError: If ``heap`` or ``environ`` is not a dict.
            ValueError: If a consumed field is missing, or a declared class
                is absent from the transmitted source.
        """
        super().__init__(construction_info, comm)
        code = construction_info['code']
        data = construction_info['data']
        heap = construction_info['heap']
        environ = construction_info['environ']
        if not isinstance(heap, dict):
            raise TypeError(f'`heap` must be a dict, but got {type(heap)}.')
        if 'state_dict' not in heap:
            raise ValueError('`heap` must carry the `state_dict` field.')
        if not isinstance(environ, dict):
            raise TypeError(f'`environ` must be a dict, but got {type(environ)}.')
        if 'devices_list' not in environ:
            raise ValueError('`environ` must carry the `devices_list` field.')
        # Execute the transmitted source into a rank-determined namespace:
        # nothing is seeded (no __file__, no __package__), so module-level
        # path tricks fail with NameError (the bare-code contract) and
        # __main__ guards never fire.
        namespace = ModuleType(f'_buctoolkit_worker_ns_{comm.rank}')
        exec(code['src'], namespace.__dict__)
        # Pointer holes are refilled in place: a whole entry expands into
        # the call, a nested one fills its slot. The checker has validated
        # the index discipline, so the worker executes the envelope
        # literally.
        objects: List[Any] = []
        for index, class_name in enumerate(code['classes']):
            class_object = namespace.__dict__.get(class_name)
            if not isinstance(class_object, type):
                raise ValueError(
                    f'Class {class_name!r} was not found in the transmitted source text.'
                )
            class_args = data['args'][index]
            if isinstance(class_args, ArgsPointer):
                data['args'][index] = class_args.resolve(objects)
            else:
                data['args'][index] = tuple(
                    element.resolve(objects)
                    if isinstance(element, (ArgsPointer, KwargsPointer))
                    else element
                    for element in class_args
                )
            class_kwargs = data['kwargs'][index]
            if isinstance(class_kwargs, KwargsPointer):
                data['kwargs'][index] = class_kwargs.resolve(objects)
            else:
                data['kwargs'][index] = {
                    name: value.resolve(objects)
                    if isinstance(value, (ArgsPointer, KwargsPointer))
                    else value
                    for name, value in class_kwargs.items()
                }
            objects.append(
                class_object(*data['args'][index], **data['kwargs'][index])
            )
        model, evaluator = objects
        model.load_state_dict(heap['state_dict'])  # An implicit change. Once here loads, evaluator automatically updated.
        self._device = th.device(str(environ['devices_list'][comm.rank]))
        evaluator.to(self._device)
        self._evaluator = evaluator
        self._closed = False

    def run(self) -> None:
        """Serve the scalable round protocol until rank 0 sends ``close``.

        Whatever the round loop raises propagates to the gate, which
        reports and exits.
        """
        # Deferred collaborator import: see the module docstring.
        from BUCToolkit.model_wrappers.scalable_pyg_wrapper import _ScalablePygWrapper

        _ScalablePygWrapper.slave_calc(
            self._comm, self._evaluator, self._device,
            self._construction_info['heap'],
        )

    def close(self) -> None:
        """Release the local evaluator.

        A closable evaluator is released on every exit path; a failing
        release is reported on stderr and never raised, so cleanup cannot
        mask the exception that triggered it.
        """
        if self._closed:
            return
        self._closed = True
        close_method = getattr(self._evaluator, 'close', None)
        if callable(close_method):
            try:
                close_method()
            except Exception:
                print(
                    '[BUCToolkit] ScalableModelEvalTask evaluator close '
                    f'failed:\n{traceback.format_exc()}',
                    file=sys.stderr,
                )
