# BUCToolkit Manual

This manual is a parameter-oriented companion to the project README. It
describes the supported input-file fields, public high-level APIs, and the
main low-level simulation and optimization classes. Detailed implementation
behavior remains in the source code and docstrings.

Workflow examples are collected in [Examples](examples.md). Sections below
link to an example that uses the relevant argument.

## Conventions

BUCToolkit does not perform automatic unit conversion. Normal units are
Angstrom for length, eV for energy, amu for mass, fs for time, and K for
temperature. A model's `func(X, ...)` returns energy and `grad_func(X, ...)`
returns the mathematical energy gradient; physical forces are the negative
gradient unless a model adapter performs that conversion.

Regular batches use `(batch_size, n_atom, 3)`. Irregular batches use
`(1, sum(n_atom), 3)` together with `batch_indices=(n_1, ..., n_N)`.

## YAML Input Reference

The executable CLI reads YAML with `buctoolkit -i input.yml` or
`buctoolkit input.yml`. Fields marked as
task-specific are only read by the corresponding task. Paths inside the YAML
file are resolved relative to that file.

### Global fields

| Field | Values / type | Default | Meaning |
| --- | --- | --- | --- |
| `TASK` | `TRAIN`, `PREDICT`, `OPT`, `TS`, `VIB`, `NEB`, `MD`, `CMD`, `MC` | CLI-required | Selects the high-level task. [CLI task example](examples.md#run-a-task-from-yaml) |
| `START` | `0`, `1`, `2`, `from_scratch`, `resume` | `0` | Start from scratch, resume a checkpoint, or load model weights only. [Checkpoint example](examples.md#configure-a-model-and-checkpoint) |
| `VERBOSE` | non-negative integer | `1` | Text output detail. `0` is silent; higher values print more arrays. [Output example](examples.md#read-and-convert-results) |
| `DEVICE` | Torch device string | `cpu` | Device used by model and calculation. [API setup](examples.md#common-api-setup) |
| `BATCH_SIZE` | positive integer | `1` | Structures per loader batch. CMD currently requires `1`. [Batch layout](examples.md#batch-layout) |
| `N_BATCH_BLOCK` | integer | `-1` | Maximum structures per inner model-evaluation block; non-positive disables blocking. [Blocked model evaluation](#blocked-model-evaluation) |

### I/O and data fields

| Field | Values / type | Meaning |
| --- | --- | --- |
| `LOAD_CHK_FILE_PATH` | path | Checkpoint loaded when `START` is `1` or `2`. |
| `OUTPUT_ROOT` | path | `./output` | Root directory for logs, results, and checkpoints. A missing root is created; a non-empty existing root is moved to a timestamped `.bak...` directory. |
| `OUTPUT_PATH` | path | Legacy or explicit log directory. With `OUTPUT_ROOT`, defaults to `OUTPUT_ROOT/logs`. |
| `OUTPUT_POSTFIX` | string | Suffix used in log names. |
| `PREDICTIONS_SAVE_FILE` | path | Binary output path when saving is enabled. |
| `STRICT_LOAD` | boolean | Passed to `load_state_dict`. |
| `REDIRECT` | boolean | Write logs to `OUTPUT_PATH` when true; otherwise print them. |
| `SAVE_PREDICTIONS` | boolean | Save predictions or trajectories to `PREDICTIONS_SAVE_FILE`. |
| `DATA_TYPE` | `POSCAR`, `OUTCAR`, `CIF`, `ASE_TRAJ`, `BS`, `OPT`, `MD`, `MC` | CLI input format. `BS` is BUCToolkit's binary structure format. [Load data](examples.md#load-and-convert-structures) |
| `DATA_PATH` | path | Initial or training data. |
| `DATA_NAME_SELECTOR` | regular-expression string | Selects structures by sample name. |
| `DATA_READER_KWARGS` | mapping | Extra keyword arguments for the reader of `DATA_PATH` and `VAL_SET_PATH`. It is not inherited by the other data paths. |
| `FSDATA_PATH` | path | Final-state data for paired tasks such as NEB and Blue-Moon CMD. [Blue-Moon CMD](examples.md#blue-moon-cmd) |
| `FSDATA_READER_KWARGS` | mapping | Extra keyword arguments for the reader of `FSDATA_PATH` only. |
| `IMAGES_DATA_PATH_LIST` | list of paths | CLI-only CMD batch paths. Each entry is one image set/batch; all structures read from it are merged. Mutually exclusive with `FSDATA_PATH`/`FSDATA_READER_KWARGS`; `N_IMAGES` is ignored. |
| `IMAGES_DATA_READER_KWARGS` | mapping | CLI-only reader keyword arguments for every `IMAGES_DATA_PATH_LIST` entry. |
| `IMAGES_WEIGHTS` | list | CLI-only final weights: a flat list reused for every batch, or a nested list with one weight list per batch. Mismatched batches are skipped with a warning. |
| `DISPDATA_PATH` | path | Initial direction/displacement data for DIMER, KRYLOV, and KRYDYN TS searches. |
| `DISP_DATA_READER_KWARGS` | mapping | Extra keyword arguments for the reader of `DISPDATA_PATH` only. |
| `VAL_SET_PATH` | path | Explicit training validation set. |
| `VAL_SPLIT_RATIO` | float in `[0, 1)` | Validation fraction when `VAL_SET_PATH` is absent. |
| `DATA_LOADER_KWARGS` | mapping | Extra keyword arguments for the selected API DataLoader. A legacy input with this field but no `DATA_READER_KWARGS` also passes it to the `DATA_PATH` reader with a deprecation warning. |
| `IS_SHUFFLE` | boolean | Shuffle unpaired calculation data. Paired tasks and CMD use deterministic order. |

### `TRAIN`

| Field | Values / type | Default | Meaning |
| --- | --- | --- | --- |
| `EPOCH` | positive integer | `0` | Training epochs. [Training](examples.md#train-a-model-with-the-api) |
| `SAVE_CHK` | boolean | `false` | Save checkpoints. |
| `CHK_SAVE_PATH` | path | `OUTPUT_ROOT/chk` | Checkpoint directory. |
| `CHK_SAVE_POSTFIX` | string | empty | Checkpoint filename suffix. |
| `VAL_BATCH_SIZE` | positive integer | `BATCH_SIZE` | Validation batch size. |
| `VAL_PER_STEP` | positive integer | `10` | Validation frequency. |
| `VAL_IF_TRN_LOSS_BELOW` | float | `inf` | Delay validation until training loss is below this value. |
| `ACCUMULATE_STEP` | positive integer | `1` | Gradient accumulation steps. |
| `LOSS` | `MSE`, `MAE`, `Hubber`, `CrossEntropy`, `Energy_Force_Loss`, `Energy_Loss` | `Energy_Force_Loss` | Built-in loss selection. |
| `LOSS_CONFIG` | mapping | `{}` | Loss options such as `loss_E`, `loss_F`, `coeff_E`, and `coeff_F`. |
| `METRICS` | metric names | implementation default | `E_MAE`, `F_MAE`, `F_MaxE`, `E_R2`, `MSE`, `MAE`, `R2`, `RMSE`. |
| `METRICS_CONFIG` | mapping | `{}` | Metric-specific options. |
| `OPTIM` | Torch optimizer name or `FIRE` | `AdamW` | Parameter optimizer. |
| `OPTIM_CONFIG` | mapping | `{}` | Optimizer arguments, such as `lr`. |
| `LAYERWISE_OPTIM_CONFIG` | regex-to-mapping | absent | Per-layer optimizer options. |
| `GRAD_CLIP` | boolean | `false` | Enable gradient clipping. |
| `GRAD_CLIP_MAX_NORM` | float | `100` | Maximum gradient norm. |
| `GRAD_CLIP_CONFIG` | mapping | `{}` | Extra clipping arguments. |
| `LR_SCHEDULER` | scheduler name or `None` | `None` | Learning-rate scheduler. |
| `LR_SCHEDULER_CONFIG` | mapping | `{}` | Scheduler arguments. |
| `EMA` | boolean | `false` | Use exponential moving average parameters. |
| `EMA_DECAY` | float | `0.999` | EMA decay coefficient. |

### `RELAXATION`

| Field | Values / type | Default | Meaning |
| --- | --- | --- | --- |
| `ALGO` | `CG`, `BFGS`, `FIRE` | `FIRE` | Minimization algorithm. [Optimization](examples.md#structure-optimization-with-the-api) |
| `ITER_SCHEME` | `PR+`, `FR`, `PR`,  | `PR+` | CG iteration scheme. |
| `E_THRES` | float | `1e4` | Energy-difference threshold. |
| `F_THRES` | float | `0.05` | Maximum-force threshold. |
| `MAXITER` | positive integer | `300` | Maximum outer iterations. |
| `STEPLENGTH` | float | `0.5` | Initial step length. |
| `USE_BB` | boolean | `true` | Use Barzilai-Borwein initial step length. |
| `LINESEARCH` | `B`, `Wolfe`, `Exact` | `B` | Line-search method. |
| `LINESEARCH_MAXITER` | positive integer | `8` | Line-search iterations per step. |
| `LINESEARCH_THRES` | float | `0.02` | Exact-line-search threshold. |
| `LINESEARCH_FACTOR` | float | `0.5` | Backtracking shrink factor. |
| `REQUIRE_GRAD` | boolean | `false` | Enable autograd for the energy function. |
| `DUMP_QUANTITIES`, `LOG_QUANTITIES` | list of str or `null` | `null` | Optimizer-dump and logger selections; null/omitted uses engine defaults (`Energy,X,Force` / `Energy,E_diff,F_eps,X,X_grad`). Allowed: `Energy`, `X`, `Force`, `E_diff`, `F_eps`, `X_grad`. |

### `TRANSITION_STATE`

`ALGO` selects `DIMER` (modified Dimer), `KRYLOV` (`KrylovNewton`), or
`KRYDYN` (`KrylovDynamics`). `X_DIFF_ATTR` names the data attribute used to
seed the initial direction; when it is absent or incompatible, a random
direction is generated. `StructureOptimization.set_dimer_init_direction(...)`
registers an explicit direction that takes precedence over this attribute.

| Field | Applies to | Default | Meaning |
| --- | --- | --- | --- |
| `ALGO` | all | `DIMER` | Transition-state algorithm. |
| `X_DIFF_ATTR` | all | `x_dimer` | Data attribute seeding the initial direction. |
| `E_THRES` | all | `1e-4` DIMER, `1e-3` KRYLOV/KRYDYN | Energy-difference threshold. |
| `TORQ_THRES` | all | `1e-2` | Maximum torque / eigenvector residual. |
| `F_THRES` | all | `0.05` | Maximum-force threshold. |
| `MAXITER_TRANS` | all | `300` | Maximum translation iterations. |
| `DX` | all | `1e-2` | Finite-difference displacement for Hessian-vector products. |
| `HVP_ALGO` | all | `forward` | Finite-difference Hessian-vector product scheme: `center` or `forward`. |
| `DUMP_QUANTITIES`, `LOG_QUANTITIES` | all | see API docstring | Optimizer-dump and logger selections. |
| `REQUIRE_GRAD` | all | `false` | Enable autograd for the energy function. |
| `CURVATURE_THRES` | DIMER | `-0.1` | Curvature threshold for rotation convergence. |
| `MAXITER_ROT` | DIMER | `10` | Maximum rotations per translation step. |
| `MAX_STEPLENGTH` | DIMER | `0.5` | Maximum translation step length. |
| `EIGEN_THRES` | KRYLOV, KRYDYN | `1e-2` | Eigen-solver residual threshold. |
| `MAXITER_EIG` | KRYLOV, KRYDYN | `10` | Maximum eigen-solver iterations; must exceed `MORSE_INDEX`. |
| `STEPLENGTH` | KRYLOV, KRYDYN | `0.5` | Initial translation step length; KRYDYN also uses it as the initial time step. |
| `MORSE_INDEX` | KRYLOV, KRYDYN | `1` | Number of unstable modes to follow. |
| `NEG_SPECTRA_CUTOFF`, `POS_SPECTRA_CUTOFF` | KRYLOV, KRYDYN | `1e-2` | Negative/positive spectral clamping cutoffs. |

`KRYLOV` fixes `steplength_sheme` to `trust_region`; the other schemes in the
low-level class remain experimental and are not exposed through the API.
For CLI TS inputs, `DISPDATA_PATH` is read with `DISP_DATA_READER_KWARGS`;
when it is absent, `FSDATA_PATH` is read with `FSDATA_READER_KWARGS`. The
direction read from either source is attached to the data attribute named by
`X_DIFF_ATTR`; when neither source is given, a random direction is used. See
[transition-state search](examples.md#transition-state-search).

### `VIBRATION`

| Field | Values / type | Default | Meaning |
| --- | --- | --- | --- |
| `METHOD` | `Coord`/`EnergyDiff`, `Grad`/`Autograd`, or `GradDiff` | `EnergyDiff` | Finite-difference or autograd route. |
| `BLOCK_SIZE` | positive integer | `1` | Displaced images evaluated together. |
| `DELTA` | positive float | `1e-2` | Coordinate displacement. |
| `SAVE_HESSIAN` | boolean | `false` | Save Hessian, frequencies, and modes. [Vibration](examples.md#vibrational-analysis) |

### `NEB`

| Field | Values / type | Default | Meaning |
| --- | --- | --- | --- |
| `ALGO` | `CI-NEB` | `CI-NEB` | NEB algorithm. |
| `N_IMAGES` | positive integer | `7` | Intermediate images; the image set contains `N_IMAGES + 2` images including both endpoints. |
| `SPRING_CONST` | float | `5.0` | Elastic spring constant. |
| `OPTIMIZER` | `FIRE` | `FIRE` | Image optimizer. |
| `OPTIMIZER_CONFIGS` | mapping | `{}` | Extra low-level optimizer options. |
| `STEPLENGTH` | float | `0.2` | Optimizer step length. |
| `E_THRESHOLD`, `F_THRESHOLD` | float | `1e-3`, `0.05` | Energy and force thresholds. |
| `MAXITER` | positive integer | `20` | Maximum NEB iterations. |
| `REQUIRE_GRAD` | boolean | `false` | Enable autograd. |
| `DUMP_QUANTITIES`, `LOG_QUANTITIES` | list of str or `null` | `null` | Optimizer-dump and logger selections; null/omitted uses engine defaults, and top-level values override `OPTIMIZER_CONFIGS`. Allowed: `Energy`, `X`, `Force`, `E_diff`, `F_eps`, `X_grad`. |

### `MD` and constrained MD

| Field                    | Values / type                           | Default                | Meaning                                                                                                                                                                                                                |
|--------------------------|-----------------------------------------|------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ENSEMBLE`               | `NVE`, `NVT`                            | `NVT`                  | MD ensemble. [MD](examples.md#molecular-dynamics-with-the-api)                                                                                                                                                         |
| `THERMOSTAT`             | `Langevin`, `VR`, `Nose-Hoover`, `CSVR` | `CSVR`                 | NVT thermostat.                                                                                                                                                                                                        |
| `THERMOSTAT_CONFIG`      | mapping                                 | `{}`                   | Use `damping_coeff`, `time_const`, or `virt_mass`; input parsing accepts case variants.                                                                                                                                |
| `TIME_STEP`              | positive float, fs                      | `1`                    | Integration time step.                                                                                                                                                                                                 |
| `MAX_STEP`               | positive integer                        | implementation default | Integration steps.                                                                                                                                                                                                     |
| `T_INIT`                 | positive float, K                       | `298.15`               | Initial/target temperature.                                                                                                                                                                                            |
| `OUTPUT_COORDS_PER_STEP` | positive integer                        | `1`                    | Coordinate dump interval.                                                                                                                                                                                              |
| `DUMP_QUANTITIES`, `LOG_QUANTITIES` | list of str or `null`         | `null`                 | Trajectory columns and logger fields; `null` uses the engine defaults. MD defaults are `Energy,X,V,Force` and `Energy,Ek,temperature,X,V`; CMD defaults also include `Fc` and enabled Fixman `G`,`w`. Allowed names follow the selected engine. |
| `MOVE_TO_CENTER_FREQ`    | integer                                 | `-1` low-level         | Centering interval; non-positive disables it.                                                                                                                                                                          |
| `CONSTRAINTS_FILE`       | path                                    | absent                 | Python file containing constraints.                                                                                                                                                                                    |
| `CONSTRAINTS_FUNC`       | function name                           | absent                 | Constraint function in that file.                                                                                                                                                                                      |
| `CONSTRAINTS_VAL_FUNC`   | function name or `null`                 | `null`                 | Optional `constr_val(t)` or `constr_val(t, c0)` target; `c0` is `constr_func(X_init)` for each initialization. `null` preserves the initial-value behaviour. [Constraint functions](examples.md#constraint-functions)  |
| `REQUIRE_GRAD`           | boolean                                 | `false`                | Enable autograd.                                                                                                                                                                                                       |
| `CONSTR_MD_SCHEME`       | `SLOW_GROWTH`, `BLUE_MOON`              | template value         | CMD scheme.                                                                                                                                                                                                            |
| `N_IMAGES`               | positive integer                        | `1` or template value  | Image count consumed by the image-set generator; Slow-growth parallel copies. Ignored for `IMAGES_DATA_PATH_LIST`. [Slow growth](examples.md#slow-growth-cmd)                                                          |
| `IMAGE_INTERP_METHOD`    | `linear`, `gaussian_legendre`, `gauss_hermite`, `gauss_laguerre`, `lobatto`, `chebyshev` | `gaussian_legendre` | BLUE_MOON image placement used when generating images. |
| `CONSTR_THRESHOLD`       | positive float or `'auto'`              | `'auto'`               | Constraints convergence threshold. Units are determined by specific constraints formulae. `'auto'` estimates the achievable floor at initialization.                                                                   |
| `REQUIRE_FIXMAN`         | boolean or "auto"                       | `"auto"`               | # `auto` means `True` for `BLUE_MOON` and False for `SLOW_GROWTH`. One may also set True/False manually.                                                                                                               |


For CLI CMD, `BLUE_MOON` reads paired `DATA_PATH`/`FSDATA_PATH` (with
`DATA_READER_KWARGS`/`FSDATA_READER_KWARGS`), builds the image sets with
`make_blue_moon_points`, and uses `ImageDataLoader`; `SLOW_GROWTH` reads only
`DATA_PATH`, copies the structures with `make_slow_growth_images`, and uses the
same loader. `N_IMAGES` configures the generator, not the API. Both paths
require `BATCH_SIZE: 1`. Alternatively, `IMAGES_DATA_PATH_LIST` (with
`IMAGES_DATA_READER_KWARGS` and optional `IMAGES_WEIGHTS`) supplies explicit
images for CMD and ignores `N_IMAGES`; it is mutually exclusive with the
`FSDATA_*` keys.

### `MC`

| Field                     | Values / type                                      | Default          | Meaning                                                                        |
|---------------------------|----------------------------------------------------|------------------|--------------------------------------------------------------------------------|
| `TYPE`                    | `Metropolis`                                       | `Metropolis`     | Monte Carlo engine.                                                            |
| `ITER_SCHEME`             | `Gaussian`, `Cauchy`, `Uniform`                    | `Gaussian`       | Coordinate perturbation distribution. [MC](examples.md#metropolis-monte-carlo) |
| `COORDINATE_UPDATE_PARAM` | positive float                                     | `0.2`            | Distribution scale/range.                                                      |
| `MAXITER`                 | positive integer                                   | `10000`          | MC steps.                                                                      |
| `T_INIT`                  | positive float, K                                  | `298.15`         | Initial temperature.                                                           |
| `T_SCHEME`                | `constant`, `linear`, `exponential`, `log`, `fast` | `constant`       | Temperature schedule.                                                          |
| `T_UPDATE_FREQ`           | positive integer                                   | `1`              | Temperature update interval.                                                   |
| `T_SCHEME_PARAM`          | float                                              | scheme-dependent | Schedule parameter.                                                            |
| `OUTPUT_COORDS_PER_STEP`  | positive integer                                   | `1`              | Output interval.                                                               |
| `MOVE_TO_CENTER_FREQ`     | integer                                            | `-1`             | Centering interval; non-positive disables it.                                  |
| `DUMP_QUANTITIES`, `LOG_QUANTITIES` | list of str or `null` | `null` | MC trajectory columns and logger fields; null/omitted uses engine defaults (`Energy,X` / `Energy,delta_E,is_accept,temperature,X`). Allowed: `Energy`, `X`, `delta_E`, `is_accept`, `temperature`. |

### Model fields

`MODEL_TYPE` selects the model path (`pyg_splitter.py`, `pyg_multi`, `mace`, `vasp`, or
`custom`). `pyg_splitter.py` and `pyg_multi` import a model class from `MODEL_FILE` and
`MODEL_NAME`; `MODEL_CONFIG` is passed to its constructor. `pyg_multi` selects
the multiprocessing PyG wrapper, configured with `MODEL_WRAPPER_CONFIG`.
`mace` constructs the built-in MACE model from `MODEL_CONFIG`. `vasp` uses the
external-process wrapper configured by `MODEL_WRAPPER_CONFIG`. Custom wrappers
are loaded from `MODEL_WRAPPER_FILE` and `MODEL_WRAPPER_NAME` and must inherit
from `_BaseWrapper`.
`START`, `LOAD_CHK_FILE_PATH`, and `STRICT_LOAD` control parameter loading.
See [model and checkpoint](examples.md#configure-a-model-and-checkpoint).

### Blocked model evaluation

`N_BATCH_BLOCK > 0` evaluates supported model wrappers in blocks of at most
that many structures while preserving the external batch protocol. Values
`<= 0` disable blocking. Built-in `pyg_splitter.py`, `pyg_multi`, and inference MACE
wrappers use the paired `pyg_splitter.py` path: each block evaluates Energy and Grad
together because model inference yields energy and forces together.

For `MODEL_TYPE: custom`, `SPLITTER` and `GRAD_SPLITTER` select splitters. A
custom wrapper must choose `regular_splitter.py`, `pyg_splitter.py`, or `custom`; the default `auto`
leaves the splitter unset and warns. `GRAD_SPLITTER: auto` reuses the function
splitter.

| Field | Values / type | Meaning |
| --- | --- | --- |
| `SPLITTER` | `auto`, `regular_splitter.py`, `pyg_splitter.py`, `custom` | Function-evaluation splitter for a custom wrapper. |
| `GRAD_SPLITTER` | `auto`, `regular_splitter.py`, `pyg_splitter.py`, `custom` | Gradient-evaluation splitter; `auto` reuses `SPLITTER`. |
| `SPLITTER_FILE`, `SPLITTER_NAME` | path, name | Load a custom function splitter when `SPLITTER=custom`; both are required. |
| `GRAD_SPLITTER_FILE`, `GRAD_SPLITTER_NAME` | path, name | Load a custom gradient splitter when `GRAD_SPLITTER=custom`; if both are omitted, reuse the function splitter. |

`regular_splitter.py` splits a regular structure batch along the first dimension of `X`.
`pyg_splitter.py` is the explicit PyG-like graph contract; its graph is always `args[0]`,
and structure boundaries come from the graph `batch`/`ptr` layout. It slices
the atom-flattened `X` into per-structure blocks, and the blocked wrapper
reshapes the assembled gradient back to the caller's `X` layout instead of
inferring layout from `X.shape`. Generic wrappers evaluate Energy and Grad
independently, so their extra args and kwargs may differ. PyG/DL wrappers use
the paired path and require the same call arguments for Energy and Grad. VASP,
the MACE training loader, the vibration regular-batch wrapper, and custom
wrappers without a valid splitter warn and continue unblocked. The unsupported
paths request the reserved names `vasp`, `mace_training`, and `regular_batch`,
which are not registered presets. Custom wrappers declare `_WRAPPER_TYPE`;
custom splitter classes declare a matching `_SPLITTER_TYPE`.

Splitter classes expose `_SPLITTER_TYPE`, `cut(...)`, `push(output)`,
`is_output_completed`, `take_output(dim=0)`, and `reset()`. `cut` returns
`(block_x, block_args, block_kwargs)` triples and prepares the output list;
`push` collects block outputs, `take_output` concatenates them once when the
list is complete, and `reset` restores the initial state after a failed
evaluation. `is_output_completed` is a plain instance attribute, initially
True. The wrapper creates separate energy and grad splitter instances.

Python callers can use
`make_block_wrapper(wrapper, splitter, grad_splitter=None, n_block=1, is_grad_func_contain_y=False)`
from `BUCToolkit.utils.function_utils`; `get_splitter(name, file_path=None)` from
`BUCToolkit.model_wrappers.splitters` returns a preset splitter class or
loads the named class from a file. `make_block_wrapper` selects the paired
subclass for `_WRAPPER_TYPE='pyg'` or `is_grad_func_contain_y=True`, and the
independent subclass otherwise. For y-dependent Grad, Energy and Grad must use
the same call arguments; high-level API integration passes `False`.

## High-level API Parameters

All high-level task classes receive `config_file` and optional `data_type`
(`pyg_splitter.py` or `dgl`). The common setup is:

```python
runner = Task(config_file)
runner.set_model_config(model_config)
runner.set_dataset(data, valid_data)
runner.set_dataloader(DataLoader, loader_kwargs)
runner.run(ModelClass)
```

| Method | Parameters | Meaning |
| --- | --- | --- |
| `set_device` | `device` | Override the configured Torch device. |
| `set_model_config` | `model_config` mapping or `None` | Model constructor keyword arguments. |
| `set_model_param` | `model_state_dict`, `is_strict`, `is_assign` | Load an in-memory state dictionary. |
| `set_dataset` | `train_data`, optional `valid_data` | Training dictionaries, calculation dictionaries, or paired `dataIS`/`dataFS`. |
| `set_dataloader` | loader class, optional mapping | Loader options; it receives configured batch size and device. |

Main task methods are `Trainer.train`, `Predictor.run/predict`,
`MolecularDynamics.run`, `ConstrainedMolecularDynamics.set_constr_func`,
`ConstrainedMolecularDynamics.set_constr_val`, `StructureOptimization.run` or
`relax`, `VibrationAnalysis.run`, `ClimbingImageNudgedElasticBand.run`, and
`MonteCarlo.run`. Complete signatures remain in the source docstrings.

## Low-level Function Parameters

Low-level engines operate directly on tensors. They do not load YAML files,
models, or structure files.

### Shared function protocol

`func(X, *func_args, **func_kwargs)` returns energy. An optional
`grad_func(X, *grad_func_args, **grad_func_kwargs)` returns the mathematical
energy gradient. If `is_grad_func_contain_y=True`, the call is
`grad_func(X, y, ...)`, where `y=func(X, ...)`. `require_grad` controls the
PyTorch autograd context.

### MD: `NVE`, `NVT`, `ConstrNVE`, `ConstrNVT`

Shared constructor parameters are `time_step`, `max_step`, `T_init`,
`output_file`, `output_structures_per_step`, `device`, `verbose`, `is_compile`,
`compile_kwargs`, `dump_quantities`, and `log_quantities`. `NVT` additionally
takes `thermostat` and `thermostat_config`. Constrained MD additionally takes
`constr_func`, `constr_val`, `constr_threshold`, and `require_fixman`.

The projection itself is implemented by `BaseConstr`, which can also be
constructed directly. `BaseConstr` additionally accepts `retraction_solver`,
either `'newton'` (default) or `'damped'`. The default Newton solver takes a
full step and is the cheapest option. The damped solver adds a backtracking
line search; it is more stable but computationally more expensive, and is meant
for constraints that are difficult to converge.

`constr_threshold` defaults to `'auto'`, which estimates the achievable
residual floor of the current floating-point type at initialization and uses
three times that value. The estimate is a guide, not a guarantee. An explicit
threshold is never replaced; a warning is emitted when it lies below half of
the estimated floor.

The common `run` parameters are `func`, `X`, `Element_list`, optional
`Cell_vector`, `V_init`, `grad_func`, function argument/keyword collections,
`is_grad_func_contain_y`, `require_grad`, `batch_scatter`,
`fixed_atom_tensor`, and `move_to_center_freq`. See [low-level MD](examples.md#low-level-md).

### Optimization: `CG`, `FIRE`, `QN`

The shared constructor options are `iter_scheme`, `E_threshold`,
`F_threshold`, `maxiter`, `linesearch`, `linesearch_maxiter`,
`linesearch_thres`, `linesearch_factor`, `steplength`, `use_bb`,
`output_file`, `device`, `verbose`, `dump_quantities`, and `log_quantities`.
`FIRE` instead uses `alpha`, `alpha_fac`, `fac_inc`, `fac_dec`, and `N_min`.
The common `run` call adds `output_grad`, `fixed_atom_tensor`, and
`batch_scatter`. See [low-level optimization](examples.md#low-level-optimization).

`CellOpt` wraps one of these optimizers to optimize Cartesian coordinates and
the cell jointly. Use a subclass with `_opt_cls` set to the wrapped optimizer
class (for example `class CellCG(CellOpt): _opt_cls = CG`). Its `run` accepts
`func(X, cells, ...)` and `grad_func(X, cells, ...) -> (Cartesian gradient,
stress)`, together with `cell_vectors`, `fixed_atom_tensor`,
`fixed_cell_tensor` (shared `(3, 3)` or per-structure `(n_structure, 3, 3)`),
and `batch_scatter`; `Cell` and `Stress` are valid `dump_quantities` and
`log_quantities` names. The stress convention is `sigma = -(1/V) dE/deps` with
`cells' = cells (I + eps)` and `X' = X (I + eps)` at fixed fractional coordinates
(`V = det(cells)`, symmetric stress positive under compression); because
coordinates deform affinely with the cell, `sigma` must include the Cartesian
coordinate response, not only the explicit cell-vector derivative. The autograd
fallback is rejected because a lattice-fixed Cartesian gradient is ambiguous.
See [low-level optimization](examples.md#low-level-optimization).

Transition-state low-level classes use the same function protocol. `Dimer`
adds `Torque_thres`, `Curvature_thres`, `maxiter_trans`, `maxiter_rot`,
`max_steplength`, and `dx`. `CI_NEB` takes `N_images`, `spring_const`,
`optimizer`, `optimizer_configs`, `steplength`, convergence thresholds,
`maxiter`, `device`, and `verbose`. `KrylovNewton` and `KrylovDynamics` add
`Torque_thres`, `Eigen_thres`, `maxiter_trans`, `maxiter_eig`, `steplength`,
`dx`, `morse_index`, and spectral cutoffs; both take `X_diff` in `run` to seed
the first eigensolve and accept `extra_krylov_dim`. `KrylovNewton` also accepts
`steplength_sheme`, where `trust_region` is the tested option. See [low-level
transition-state search](examples.md#low-level-transition-state-search).

The low-level `Frequency` calculator takes `method`, optional `block_size`,
finite-difference `delta`, optional `output_file`, and `dump_hessian`. Its
`normal_mode` call supplies an energy function, coordinates, optional masses,
function/gradient arguments, and an optional fixed-atom mask. See [low-level
frequency analysis](examples.md#low-level-frequency-analysis).

### Monte Carlo: `MMC`

`MMC` takes `iter_scheme`, `maxiter`, `temperature_init`,
`temperature_scheme`, `temperature_update_freq`,
`temperature_scheme_param`, `coordinate_update_param`, output/device/verbosity
options, and dump/log quantity selections. Its `run` call uses the shared
energy protocol and accepts `X`, `Element_list`, optional `Cell_vector`,
`V_init`, `batch_scatter`, and `fixed_atom_tensor`. See [low-level MC](examples.md#low-level-mc).

### Data and post-processing helpers

Main preprocessing readers are `POSCARs2Feat`, `OUTCAR2Feat`, `ExtXyz2Feat`,
`Cif2Feat`, and `ASETraj2Feat`. Their common options are `path`, `verbose`,
file selection, and format-specific tags. `CreatePygData`, `CreateDglData`,
and `CreateASE` convert the in-memory feature representation. `CreateLoadableData`
extends `CreatePygData` with helpers that assemble the existing PyG, MACE,
paired-state, and external-process loader mappings.

`PyGDataLoader` and `DglGraphLoader` take a `data` mapping, `batch_size`,
`device`, `shuffle`, `is_train`, and optional `data_names`.
`ImageDataLoader` takes `{'data': [ImageData, ...]}`, validates the items, and
yields one image set per iteration. `ISFSPyGDataLoader` is retained for legacy
paired data. MACE loaders use the same split with model-specific data.

`Postprocessing.MDTrajectory` takes a binary trajectory path, `indices`, and
`is_copy`; it reads every appended header/data segment independently and
exposes per-segment headers, columns, atomic numbers, masses, frame/image
selection, and stacking. `BlueMoonCalculator` consumes a trajectory and
selects image order, collective-variable values or columns, frame range,
temperature, Fixman weighting, and `integral_weights` read from the
trajectory or supplied explicitly; it does not infer an integration rule.
The free-energy path is reconstructed from an L2 Legendre fit of the mean
force using the supplied quadrature weights and analytic Legendre
integration. `BlueMoonResult.make_fep(fit_order=-1)` returns the analytic
path callable, and `BlueMoonResult.free_energy(n_points=50)` returns
`(cv_grid, free_energy)` on a uniform CV grid.
`ConstraintWorkCalculator` selects CV values/columns, temperature, frame
range, stride, integration rule, force sign, and common-protocol tolerance.
`VibrationalSpectrumCalculator` takes a trajectory and `sample_spacing_fs`;
its calculation accepts velocity columns, frame range, window, and
normalization options. Each calculator returns a list of results, one per
independent trajectory segment in file order. See
[post-processing examples](examples.md#postprocessing).

## Further reference

- [Parameter manual](manual.md)
- [中文参数手册](manual-zh.md)
- [中文示例](examples-zh.md)
- [README](../README.md)
