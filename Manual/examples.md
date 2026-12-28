# BUCToolkit Examples

These examples cover both high-level APIs and low-level engines. Parameter
definitions are in [manual.md](manual.md). Code snippets use the current public
module paths; model classes and data paths are placeholders.

## Common API Setup

High-level APIs read a YAML configuration for task settings, then receive the
model, data, and loader explicitly:

```python
import BUCToolkit as bt
from BUCToolkit.api.MolecularDynamics import MolecularDynamics
from BUCToolkit.api.DataLoaders import PyGDataLoader

structures = bt.load('./structures')
data_list = bt.preprocessing.CreatePygData().feat2data_list(structures, n_core=1)

runner = MolecularDynamics('./md.yml', data_type='pyg')
runner.set_model_config({'hidden_dim': 128})
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)                 # pass the class, not MyModel(...)
```

The same setup pattern applies to `Trainer`, `Predictor`,
`StructureOptimization`, `VibrationAnalysis`,
`ClimbingImageNudgedElasticBand`, and `MonteCarlo`.

## Batch Layout

Regular batches have coordinates shaped `(batch_size, n_atom, 3)`. For an
irregular batch, concatenate coordinates as `(1, sum(n_atom), 3)` and provide
`batch_indices=(n_1, ..., n_N)`. The same split describes atomic elements,
velocities, and fixed-atom masks.

```python
import torch

X = torch.zeros((1, 377, 3))
batch_indices = [64, 56, 72, 83, 102]
```

## Configure a Model and Checkpoint

`MODEL_CONFIG` is passed to the model constructor. `START: 0` starts from
scratch; `START: 1` or `resume` loads a checkpoint; `START: 2` loads model
parameters only. `STRICT_LOAD` controls `load_state_dict` behavior.

```yaml
TASK: MD
START: 2
DEVICE: cuda:0
LOAD_CHK_FILE_PATH: ./checkpoint.pt
STRICT_LOAD: true
MODEL_CONFIG:
  hidden_dim: 128
```

## Run a Task from YAML

The CLI resolves YAML paths relative to the input file:

```shell
buctoolkit -i ./md.yml
```

Set `OUTPUT_ROOT` to create logs, results, and checkpoints. An interactive CLI
is available when no arguments are provided:

```shell
buctoolkit
```

Limit model evaluation to blocks with:

```yaml
N_BATCH_BLOCK: 32
SPLITTER: pyg
GRAD_SPLITTER: pyg
```

`N_BATCH_BLOCK <= 0` disables blocking. Built-in wrappers use the `pyg_splitter.py`
splitter; the splitter fields apply to custom wrappers. See
[blocked model evaluation](manual.md#blocked-model-evaluation).

## Load and Convert Structures

```python
import BUCToolkit as bt

features = bt.io.ExtXyz2Feat('./dataset')
features.read(
    ['train.xyz'],
    lattice_tag='lattice',
    energy_tag='energy',
    column_info_tag='properties',
    element_tag='species',
    coordinates_tag='pos',
    forces_tag='forces',
)

pyg_data = bt.preprocessing.CreatePygData().feat2data_list(features, n_core=1)
ase_atoms = bt.preprocessing.CreateASE().feat2ase(features)
```

`POSCARs2Feat`, `OUTCAR2Feat`, `Cif2Feat`, and `ASETraj2Feat` use the same
reader pattern with format-specific options. CLI output can be converted with:

```shell
buctoolkit -c md ./md_output poscar ./poscars
```

## Train a Model with the API

Training data contains labels; calculation data normally does not:

```python
from BUCToolkit.api.Trainer import Trainer
from BUCToolkit.api.DataLoaders import PyGDataLoader

train_data = {
    'data': train_data_list,
    'labels': {'energy': energies, 'forces': forces},
}
valid_data = {
    'data': valid_data_list,
    'labels': {'energy': valid_energies, 'forces': valid_forces},
}

trainer = Trainer('./train.yml')
trainer.set_dataset(train_data, valid_data)
trainer.set_dataloader(PyGDataLoader, {'shuffle': True})
trainer.train(MyModel)
```

`Trainer.set_loss_fn`, `set_optimizer`, `set_lr_scheduler`, `set_metrics`, and
`set_layerwise_optim_config` are optional overrides for YAML settings.

## Predict with the API

```python
from BUCToolkit.api.Predictor import Predictor
from BUCToolkit.api.DataLoaders import PyGDataLoader

predictor = Predictor('./predict.yml')
predictor.set_dataset({'data': data_list})
predictor.set_dataloader(PyGDataLoader, {'shuffle': False})
result = predictor.run(MyModel, test_model=False, warm_up=False)
```

With `SAVE_PREDICTIONS: true`, results are written to the configured binary
path instead of returned in memory.

## Structure Optimization with the API

```python
from BUCToolkit.api.StructureOptimization import StructureOptimization
from BUCToolkit.api.DataLoaders import PyGDataLoader

optimizer = StructureOptimization('./opt.yml')
optimizer.set_dataset({'data': data_list})
optimizer.set_dataloader(PyGDataLoader, {'shuffle': False})
optimizer.run(MyModel, mode='minimize')
```

Transition-state searches use `mode='ts'`; `TRANSITION_STATE.ALGO` selects
`DIMER`, `KRYLOV`, or `KRYDYN`. Provide the initial direction with
`set_dimer_init_direction(...)` or an `X_DIFF_ATTR` data attribute.

## Molecular Dynamics with the API

```python
from BUCToolkit.api.MolecularDynamics import MolecularDynamics
from BUCToolkit.api.DataLoaders import PyGDataLoader

runner = MolecularDynamics('./md.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

`MD.ENSEMBLE` selects `NVE` or `NVT`; `MD.THERMOSTAT_CONFIG` uses
`damping_coeff`, `time_const`, or `virt_mass` depending on the thermostat.

## Constraint Functions

```python
import torch

def constr_func(X: torch.Tensor) -> torch.Tensor:
    # X has shape (n_atom, 3) inside one constraint evaluation.
    return torch.linalg.vector_norm(X[0] - X[1]).reshape(1)

def constr_val(t: torch.Tensor) -> torch.Tensor:
    # Slow growth target: (N_IMAGES, n_constraint).
    return (1.5 + 0.001 * t).reshape(1, 1)
```

The callback may also accept the initial constraint value computed for the
current run:

```python
def constr_val(t: torch.Tensor, c0: torch.Tensor) -> torch.Tensor:
    return c0 + 0.001 * t
```

Here `c0` is recomputed by every `initialize()` call and remains fixed for the
trajectory. The callback can be arbitrary and thus does not have to return `c0` at `t=0`.

A tensor target, or the value returned by the callback, must be two-dimensional
with shape `(n_batch, n_constraint)`. A single row `(1, n_constraint)` is
broadcast to every image of the batch, so the `reshape(1, 1)` above also works
for `N_IMAGES > 1`. One-dimensional targets (for example `reshape(1)`) are
rejected because their single axis cannot be distinguished between "one value
per image" and "one shared value per constraint".

Both functions must be differentiable with respect to coordinates. In the
CLI, omit `MD.CONSTRAINTS_VAL_FUNC` or set it to `null` to retain the initial
value behavior.

## Slow-growth CMD

Slow growth starts from one set of structures and makes `N_IMAGES` parallel
copies. The CLI needs only `DATA_PATH`:

```yaml
TASK: CMD
BATCH_SIZE: 1
DATA_PATH: ./initial.bs
MD:
  ENSEMBLE: NVT
  CONSTR_MD_SCHEME: SLOW_GROWTH
  N_IMAGES: 4
  CONSTRAINTS_FILE: ./constraints.py
  CONSTRAINTS_FUNC: constr_func
  CONSTRAINTS_VAL_FUNC: constr_val
```

The equivalent API data and loader are:

```python
from BUCToolkit.api.ConstrainedMolecularDynamics import ConstrainedMolecularDynamics
from BUCToolkit.api.DataLoaders import PyGDataLoader

runner = ConstrainedMolecularDynamics('./cmd.yml')
runner.set_constr_func(constr_func)
runner.set_constr_val(constr_val)
runner.set_dataset({'data': initial_data})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

## Blue-Moon CMD

Blue Moon pairs initial and final structures, builds `N_IMAGES` images with
`make_blue_moon_points`, and uses `ImageDataLoader`:

```yaml
TASK: CMD
BATCH_SIZE: 1
DATA_PATH: ./initial.bs
DATA_READER_KWARGS: {}      # reader options for initial.bs
FSDATA_PATH: ./final.bs
FSDATA_READER_KWARGS: {}    # reader options for final.bs
MD:
  ENSEMBLE: NVT
  CONSTR_MD_SCHEME: BLUE_MOON
  N_IMAGES: 8
  IMAGE_INTERP_METHOD: gaussian_legendre
  CONSTRAINTS_FILE: ./constraints.py
  CONSTRAINTS_FUNC: constr_func
```

```python
from BUCToolkit.api.ConstrainedMolecularDynamics import ConstrainedMolecularDynamics
from BUCToolkit.api.DataLoaders import ImageDataLoader, make_blue_moon_points

runner = ConstrainedMolecularDynamics('./cmd.yml')
runner.set_constr_func(constr_func)
images = make_blue_moon_points(
    initial_data, final_data, constr_func,
    n_points=8, method='gaussian_legendre',
)
runner.set_dataset(images)
runner.set_dataloader(ImageDataLoader)
runner.run(MyModel)
```

Initial and final pairs must have matching atom counts and atomic-number order.
The generated `ImageData` carries the final integration weights, which the CMD
API records in the `integral_weights` column. To supply explicit custom images,
use `IMAGES_DATA_PATH_LIST` with `IMAGES_WEIGHTS` (CLI) or pass an `ImageData`
list to `ImageDataLoader`. Each CLI path is one image set/batch; `IMAGES_WEIGHTS`
may be a flat list reused for every batch or a nested list with one weight list
per batch. Batches whose structure/weight counts or image counts disagree are
skipped with a warning. This path ignores `N_IMAGES` and is mutually exclusive
with `FSDATA_PATH`.

## Vibrational Analysis

```python
from BUCToolkit.api.VibrationAnalysis import VibrationAnalysis

runner = VibrationAnalysis('./vibration.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

`VIBRATION.METHOD`, `DELTA`, `BLOCK_SIZE`, and `SAVE_HESSIAN` control the
finite-difference/autograd route and output.

## Transition-state Search

```python
from BUCToolkit.api.NEB import ClimbingImageNudgedElasticBand
from BUCToolkit.api.DataLoaders import ImageDataLoader, make_neb_points

runner = ClimbingImageNudgedElasticBand('./neb.yml')
images = make_neb_points(initial_data, final_data, n_intermediate=3)
runner.set_dataset(images)
runner.set_dataloader(ImageDataLoader)
runner.run(MyModel)
```

For a transition-state search with `StructureOptimization`, use `mode='ts'` and
set `TRANSITION_STATE.ALGO` to `DIMER`, `KRYLOV`, or `KRYDYN`:

```python
from BUCToolkit.api.StructureOptimization import StructureOptimization
from BUCToolkit.api.DataLoaders import PyGDataLoader

runner = StructureOptimization('./ts.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.set_dimer_init_direction(X_diff)  # optional; X_DIFF_ATTR also works
runner.run(MyModel, mode='ts')
```

For CLI input files, select the algorithm with `TRANSITION_STATE.ALGO` and
`TASK: TS`. The initial direction comes from `DISPDATA_PATH` when provided,
otherwise from the interpolated IS/FS midpoint given by `FSDATA_PATH`, otherwise
a random direction is generated. A direction read from either source is attached
to the data attribute named by `TRANSITION_STATE.X_DIFF_ATTR` (default
`x_dimer`). `DISPDATA_PATH` uses `DISP_DATA_READER_KWARGS`; `FSDATA_PATH` uses
`FSDATA_READER_KWARGS`.

```yaml
TASK: TS
DATA_PATH: ./initial.bs
DISPDATA_PATH: ./direction.bs
TRANSITION_STATE:
  ALGO: KRYLOV
```

## Metropolis Monte Carlo

```python
from BUCToolkit.api.MonteCarlo import MonteCarlo

runner = MonteCarlo('./mc.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

`MC.ITER_SCHEME` controls coordinate perturbations and `T_SCHEME` controls
constant or changing temperature.

## Low-level MD

```python
from BUCToolkit import BatchMD

md = BatchMD.NVT(
    time_step=1.0,
    max_step=1000,
    thermostat='CSVR',
    thermostat_config={'time_const': 120.},
    T_init=298.15,
    output_file='./traj.bin',
    output_structures_per_step=10,
    device='cuda:0',
    verbose=1,
)
md.run(
    func=energy,
    X=X,
    Element_list=elements,
    Cell_vector=cell,
    V_init=velocities,
    grad_func=gradient,
    func_args=(),
    grad_func_args=(),
    is_grad_func_contain_y=False,
    require_grad=False,
    batch_indices=batch_indices,
    fixed_atom_tensor=fixed,
    move_to_center_freq=20,
)
```

Use `BatchMD.NVE` for microcanonical dynamics. `ConstrNVE` and `ConstrNVT`
add `constr_func`, `constr_val`, `constr_threshold`, and optionally
`require_fixman`.

## Low-level Optimization

```python
from BUCToolkit.BatchOptim.minimize import FIRE

opt = FIRE(
    E_threshold=1e-3,
    F_threshold=0.05,
    maxiter=300,
    steplength=0.5,
    device='cuda:0',
    verbose=1,
)
energy_min, coordinates_min = opt.run(
    func=energy,
    X=X,
    grad_func=gradient,
    is_grad_func_contain_y=False,
    batch_indices=batch_indices,
)
```

`CG` additionally selects `iter_scheme` and line-search parameters; `QN` uses
the same base convergence and output options. Request `output_grad=True` for
the final gradient.

For simultaneous coordinate and cell optimization, subclass `CellOpt` with the
wrapped optimizer:

```python
from BUCToolkit.BatchOptim import CellOpt, CG

class CellCG(CellOpt):
    _opt_cls = CG

opt = CellCG(
    'PR+',
    Stress_threshold=0.1,
    maxiter=200,
    dump_quantities=('Energy', 'X', 'Force', 'Cell', 'Stress'),
)
energies, coordinates = opt.run(
    func=energy,          # energy(X, cells, ...)
    X=X,
    cell_vectors=cells,
    grad_func=gradient,   # gradient(X, cells, ...) -> (dE/dX, stress)
    is_grad_func_contain_y=False,
)
```

`fixed_cell_tensor` accepts a shared `(3, 3)` mask or one `(n_structure, 3, 3)`
mask per structure. `opt.cell_vec_tensor` holds the final cell, and `Cell`/
`Stress` may be selected in `dump_quantities` or `log_quantities`.

The stress returned by `gradient` is `sigma = -(1/V) dE/deps` under
`cells' = cells (I + eps)` and `X' = X (I + eps)` at fixed fractional coordinates
(`V = det(cells)`, symmetric, positive under compression). Since atoms move
affinely with the cell, include the Cartesian-coordinate response in `sigma`.

## Low-level Transition-state Search

```python
from BUCToolkit.BatchOptim.TS import Dimer

dimer = Dimer(
    E_threshold=1e-3,
    Torque_thres=1e-2,
    Curvature_thres=-0.1,
    F_threshold=0.05,
    maxiter_trans=100,
    maxiter_rot=10,
    max_steplength=0.5,
    dx=1e-2,
)
dimer.run(
    func=energy,
    X=X,
    X_diff=X_diff,
    grad_func=gradient,
    batch_indices=batch_indices,
)
```

`CI_NEB` receives initial/final coordinates and uses `N_images`, `spring_const`,
`optimizer_configs`, convergence thresholds, and `maxiter`. `KrylovNewton` and
`KrylovDynamics` additionally configure the eigen solver with `Eigen_thres`,
`maxiter_eig`, `morse_index`, and the spectral cutoffs; both take `X_diff` to
seed the first eigensolve and accept `extra_krylov_dim` in `run`.
`KrylovNewton` also accepts `steplength_sheme`, where `trust_region` is the
tested option. Their complete method-specific signatures are in the source
docstrings.

## Low-level Frequency Analysis

```python
from BUCToolkit.BatchOptim.frequency import Frequency

frequency = Frequency(
    method='EnergyDiff',
    block_size=8,
    delta=1e-2,
    output_file='./frequency.bin',
    dump_hessian=True,
)
frequencies, normal_modes = frequency.normal_mode(
    func=energy,
    coords=X[0],
    masses=masses,
    func_args=(),
    func_kwargs={},
)
```

Use `method='GradDiff'` with a gradient callable or `method='Autograd'` for a
differentiable energy model.

## Low-level MC

```python
from BUCToolkit.BatchMC import MMC

mc = MMC(
    iter_scheme='Gaussian',
    maxiter=10000,
    temperature_init=298.15,
    temperature_scheme='constant',
    coordinate_update_param=0.2,
    output_file='./mc.bin',
)
mc.run(func=energy, X=X, Element_list=elements, Cell_vector=cell)
```

The same function forwarding and batch-layout rules apply to low-level MC.

## Read and Convert Results

```python
from BUCToolkit.io import read_md_traj, read_mc_traj, read_opt_structures

md_structures = read_md_traj('./traj.bin', indices=-1)
mc_structures = read_mc_traj('./mc.bin', indices=-1)
opt_structures = read_opt_structures('./opt.bin', indices=-1)
md_structures.write2text('./frames', file_format='POSCAR')
```

## Postprocessing

```python
from BUCToolkit.Postprocessing.trajectory import MDTrajectory
from BUCToolkit.Postprocessing.blue_moon import BlueMoonCalculator
from BUCToolkit.Postprocessing.constraint_work import ConstraintWorkCalculator
from BUCToolkit.Postprocessing.vibrational_spectrum import VibrationalSpectrumCalculator

trajectory = MDTrajectory('./cmd.bin', indices=-1, is_copy=True)
print(trajectory.available_columns)

# The CMD API stores the final `integral_weights` column. Pass
# `integral_weights=[...]` explicitly when the trajectory has no such column.
free_energies = BlueMoonCalculator(trajectory).calculate(
    cv_func=constr_func,
    temperature=298.15,
    use_fixman=False,
    image_order=None,
)
# Each BlueMoonResult exposes the analytic path and a uniform plotting grid.
cv_grid, fep_values = free_energies[0].free_energy(n_points=50)
works = ConstraintWorkCalculator(trajectory).calculate(
    cv_func=constr_func,
    temperature=298.15,
    start=0,
    stop=None,
    stride=1,
    integration='right',
)
spectra = VibrationalSpectrumCalculator(
    trajectory,
    sample_spacing_fs=10.,
).calculate()
```

Each calculator returns a list of results, one for every independent trajectory
segment (batch) in file order, even when the file contains only one segment.
These calculators can use dumped columns or supplied collective-variable
values. Frame ranges use `start`, exclusive `stop`, and positive `stride`; the
complete accepted options and result fields are documented in source
docstrings.

## Links

- [Parameter manual](manual.md)
- [中文参数手册](manual-zh.md)
- [中文示例](examples-zh.md)
- [README](../README.md)
