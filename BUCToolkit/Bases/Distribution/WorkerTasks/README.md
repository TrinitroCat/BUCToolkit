# WorkerTasks — the `construction_info` wire format

The package root gate diverts non-zero launcher ranks at import time; each
worker blocks until rank 0 broadcasts a `construction_info` envelope, hands
it to the task, and exits after the task completes. Backend-agnostic: any
`BaseMPI` communicator carries it. This README describes what the framework
does around the task; what a task does with its `comm` inside its hooks is
the implementer's own responsibility.

## Format

```python
{
    'code': {
        'src': str,             # model module source + evaluator module
                                 # source, concatenated; executed verbatim
        'classes': List[str],   # [model class, evaluator class], in construction order
    },
    'data': {
        'args': List[Tuple | ArgsPointer],     # the per-class positional
        'kwargs': List[Dict | KwargsPointer],  # arguments and keywords; an
    },                          # entry may be (or hold) a dependency
                                 # pointer — a hole refilled on the worker
                                 # with the instances it names, so the
                                 # evaluator wraps the model without any
                                 # instance riding the wire
    'heap': Any,                # state_dict + round configuration
    'environ': Any,             # devices_list (master configuration)
}
```

`check_construction_info(construction_info) -> str | None` — the public
pure format checker: four fields present, `code.src` a str, `classes` a
list of str, `args`/`kwargs` sequences length-aligned with `classes`, and
every dependency pointer's deps well formed (ints referencing preceding
classes; `preprocessing` is never called). `None` means legal; otherwise
the first violation as a message. Task-specific semantics (class
existence, `heap`/`environ` contents) are the task's business, checked
during construction.

## Dependency pointers

`data` entries may carry dependency pointers — holes refilled on every
worker during construction:

- `ArgsPointer(deps: List[int], preprocessing=None)` — positional hole;
  `deps` are indices into `code.classes` (preceding classes only).
- `KwargsPointer(deps: Dict[str, int], preprocessing=None)` — keyword
  hole; each keyword maps to a preceding class index.

The worker resolves `deps` against the instances built so far and refills
the hole in place: `preprocessing(resolved)` when set (the resolved
instances as a list, or the keyword → instance mapping), else the resolved
container itself. A pointer that is a whole entry expands into the call
(`ClassA(*resolved)` / `ClassA(**resolved)`); a nested pointer fills its
slot — `ClassA([i0, i1])` via `(ArgsPointer([0, 1]),)`,
`ClassA({i0, i1})` via `preprocessing=set`, `ClassA(mapping={'a': i0})`
via a nested `KwargsPointer({'a': 0})`.

Wire discipline: pointers pickle by reference — `preprocessing` must be a
builtin, a module-level function, or a `functools.partial` of one; lambdas
and closures die at rank 0's broadcast. It executes on every worker during
task construction, in the same trust domain as `code.src`, and its
exceptions join the worker's status report. A nested pointer fills its
keyword with the resolved container, not a bare instance: for a bare
instance beside literal keywords (`ClassA(model=i0, scale=2.0)`) use a
module-level one-line unwrap as `preprocessing`.

## Mechanism

1. **Wake-up**: rank 0 `bcast_object(info)`; workers
   `bcast_object(None, root=0)` — collective pairing, identical body.
2. **Check**: `check_construction_info`; a failure string becomes the
   worker's status directly.
3. **Construct**: the task subclass executes `code.src` into
   `ModuleType(f'_buctoolkit_worker_ns_{rank}')` — nothing seeded — and
   builds the classes in order, refilling each pointer hole with the
   instances it names. Bare-code contract: module-level `__file__`
   raises `NameError`; `__main__` guards never fire; absolute imports
   work.
4. **Report**: every worker — failed ones included — contributes
   `{'status': message_or_None}` to an `allgather_object`; rank 0 fails
   fast at construction when any status is not `None`.
5. **Run and exit**: `task.run()` (the round protocol served over the two
   `BaseMPI` channels), `task.close()` in a finally, then
   `WorkerProcessExit` (exit 0; failures were already reported).

## The current task: `ScalableModelEvalTask`

Rebuilds the model and evaluator pair and serves
`_ScalablePygWrapper.slave_calc`. Wire contents: `code` = both module sources
concatenated plus both class names; `data` = the per-class arguments (the
model config, then the evaluator's wrapper arguments); `heap` =
`state_dict` plus the round configuration (`pos_attr_name`, `shared_attr`);
`environ` = `devices_list`, indexed by `comm.rank`.

## Task hooks

Subclass `BaseWorkerTask`: `__init__(construction_info, comm)` (the base
is a pure holder), `run()`, `close()`. The framework polices nothing
inside the hooks — the gate protocol (the status report after construction,
the clean exit) is what surrounds them.
The package `__init__` is the composition root: it binds the concrete task
to the neutral gate through the `BUCTOOLKIT_WORKER_TASK` environment family
(built-in keyword, or the `_FILE`/`_NAME` pair for a custom task) — with
neither set, the default built-in task binds. `WorkerTask.py` itself knows
no task; all environment variables are centrally documented in the root
README.

Master-side assembler: `_ScalablePygWrapper.__init__`
(`../../../model_wrappers/scalable_pyg_wrapper.py`). Conventions:
`../../../../DEVELOPMENT.md`.
