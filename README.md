![image](logo_cut.jpg)
# BUCToolkit
* [中文版](README-zh.md)

## Table of contents
- [BUCToolkit](#BUCToolkit)
  - [Table of contents](#table-of-contents)
  - [About BUCToolkit](#about-batch-upscaled-catalysis-toolkit)
  - [Installation](#installation)
    - [Requirements](#requirements)
    - [pip Installation](#pip-installation)
    - [Installation from the Source Codes](#installation-from-the-source-codes)
  - [Usage](#usage)
    - [Project Structure](#project-structure)
    - [Unit Convention](#unit-convention)
    - [Using as a Python Package](#using-as-a-python-package)
    - [Using as an Executable Program](#using-as-an-executable-program)
    - [Input File Template](#input-file-template)
    - [Post-processing](#post-processing)
  - [Environment variables](#environment-variables)
  - [Features](#features)
    - [Flexible Function Interfaces](#flexible-function-interfaces)
    - [Highly Customizable Algorithms](#highly-customizable-algorithms)
    - [Batch Parallelism Scheme](#batch-parallelism-scheme)
    - [Powerful Constraints Solver by Auto-gradient](#powerful-constraints-solver-by-auto-gradient)
  - [Contact Us](#contact-us)
  - [License](#license)

## About Batch-Upscaled Catalysis Toolkit
BUCToolkit is a PyTorch-based high-performance AI4Science software package of computational chemistry, 
which is capable of performing ***structural optimizations*** (both minimization and transition state search), 
***molecular dynamics*** with/without constraints, and ***Monte Carlo simulations*** by 
using any python function with an interface of `func(X, *args, **kwargs)` and `grad_func(X, *args, **kwargs)`
that return energy and energy gradient respectively (i.e., the negative forces).
The most typical input functions are PyTorch-based **deep-learning models** (of molecular or crystal potentials).
For them, BUCToolkit provides training and prediction APIs as well.

All the functions above support **multi-structure batch parallelism** for both **regular batches** 
(structures sharing the same atom numbers) and **irregular batches** (structures with different atom numbers).
These core functions are highly optimized by operator fusing, cudaGraphs replaying, 
asynchronized dumping/logging by cuda-stream pipelines, and in-place memory calculations.
(See section [Features](#features) for details).

Various tools capable of handling catalyst structure files and data formats for preprocessing and postprocessing are also included.

Manuals will be completed soon. The current manuals can be found in [Manual](Manual/).

BUCToolkit 1.0.0 is the first stable release. See [CHANGELOG.md](CHANGELOG.md) for the main changes since the beta series.

## Installation
### Requirements
These following third-party libraries are used:
- **Joblib** (BSD-3-Clause License), Copyright © 2008-2021, The joblib developers.
- **NumPy** (BSD-3-Clause License), Copyright © 2005-2025 NumPy Developers.
- **PyTorch** (BSD-3-Clause License), Copyright © 2016-present Facebook Inc.

These following third-party libraries are optional:
- **DGL** (Apache-2.3 License). DGL support is deprecated and no longer available.
- **torch-geometric** (MIT License). The basic `Data` and `Batch` object have been built-in.
For its other advanced functions, the whole torch-geometric can be installed.
- **[ASE (LGPL-v2.1 License)](https://gitlab.com/ase/ase/-/tree/master?ref_type=heads)**. Some functions involving `ase.Atoms` object, format transformation for instance.
- **prompt-toolkit** (BSD-3-Clause License). For a better experience of CLI.
Otherwise, the Python built-in `input(...)` will be used.

See [LICENSES/](LICENSES/) for full license texts of requirements.

### pip Installation
This is a recommended way to install BUCToolkit:
```shell
pip install --upgrade pip
pip install BUCToolkit
```
### Installation from the Source Codes
```shell
git clone https://github.com/TrinitroCat/BUCToolkit.git
pip install ./BUCToolkit
```

## Usage
### Project Structure
```shell
BUCToolkit
|-- __init__.py
|-- io.py
|-- StandardTemplate.py
|-- api
|   |-- ConstrainedMolecularDynamics.py
|   |-- DataLoaders.py
|   |-- __init__.py
|   |-- _io.py
|   |-- Losses.py
|   |-- Metrics.py
|   |-- ModelOptims.py
|   |-- MolecularDynamics.py
|   |-- MonteCarlo.py
|   |-- NEB.py
|   |-- Predictor.py
|   |-- StructureOptimization.py
|   |-- Trainer.py
|   `-- VibrationAnalysis.py
|-- cli/...
|-- Bases/...
|-- BatchGenerate/...
|-- BatchMC/...
|-- BatchMD/...
|-- BatchOptim/...
|-- BatchStructures/...
|-- Preprocessing/...
|-- utils/...
`-- _version.py
```

### Unit Convention
BUCToolkit does not provide automatic unit conversion. 
All units have made the following conventions:
* Length: Angstrom (`Å`)
* Energy: electron Volt (`eV`)
* Mass: atomic mass unit (`amu`), numerically equal to molar mass (`g/mol`)
* Time: femtosecond (`fs`)
* Temperature: Kelvin (`K`)

### Using as a Python Package

In BUCToolkit, the advanced APIs which can be called to execute end-to-end tasks 
are in the path `api/`, and the classes/functions in the directories of `Batch*/` 
are low-level methods.

#### Using APIs

The APIs can directly handle the structures of catalytic systems by converting
them from text files such as `POSCAR` `OUTCAR` `ExtXyz` and `cif` to a torch-geometric Data
format, and output text log files and binary database format files after running them. 
Users only need to import their own torch model class and prepare an input file 
(see [Input File Template](#input-file-template)).

An example of using the API functions to **train** a torch-geometric based model is shown as follows:

```python
"""
The example of model training & structure optimizations & molecular dynamics
"""
import torch as th

from BUCToolkit import Structures
from BUCToolkit.io import POSCARs2Feat, OUTCAR2Feat, ExtXyz2Feat, ASETraj2Feat, Cif2Feat
from BUCToolkit.Preprocessing.preprocessing import CreatePygData
from BUCToolkit.api.DataLoaders import PyGDataLoader
from BUCToolkit.api.Trainer import Trainer

# from YOUR_MODEL_PATH import YOUR_MODEL  # Here import your torch-based model file
# * The model would receive a `torch-geometric.Batch`-like object 
# * and return a dict of {'energy': torch.Tensor, 'forces': torch.Tensor, ...}
YOUR_MODEL = 'your imported model'

# -----------------------------------------------------
#          MODEL TRAINING & VALIDATION
# -----------------------------------------------------

# Set the data path
YOUR_DATA_PATH = '/your/data/path'

#############
# Load Data #
#############
#   Load the BatchStructure format data (a build-in format of BUCToolkit)   <<<<<<<
f = Structures()
f.load('/your/training/data/path')  # path of files saved by f.save(`path`)
g = Structures()
g.load('/your/training/data/path')
# g = g.contain_only_in(BUCToolkit.TRANSITION_P_METALS | {'C', 'H'})  # select by elements
# g = g.select_by_sample_id(r'[^_].*')  # select by file name, support regular expression

#   Load OUTCAR-format files in parallel   <<<<<<<
f = OUTCAR2Feat(YOUR_DATA_PATH)  # Here only input the path to OUTCARs
f.read(['OUTCAR1', '2OUTCAR2', 'OUTCAR3'], n_core=1)  # specific files to read, default to read all files in given path

#   Load extxyz-format files in parallel   <<<<<<<
f = ExtXyz2Feat(YOUR_DATA_PATH)  # only input the path to extxyz files.
# one may specify each following tag name at the head information line of extxyz files
f.read(
  ['1.xyz', '2.xyz', '3.xyz'],  # specific files to read, default to read all files in this path.
  lattice_tag='lattice',
  energy_tag='energy',
  column_info_tag='properties',
  element_tag='species',
  coordinates_tag='pos',
  forces_tag=None,
  fixed_atom_tag=None
)

#   Load cif files in parallel   <<<<<<<
f = Cif2Feat(YOUR_DATA_PATH)
f.read(['1.cif', '2.cif', '3.cif'], n_core=1)  # the same as above

#   Load ASE trajectory file (required installation of ASE)   <<<<<<<
f = ASETraj2Feat(YOUR_DATA_PATH)
f.read(['1.trj', '2.trj', '3.trj'], n_core=1)  # the same above

#   Load POSCAR files   <<<<<<<
# but for training, POSCAR has no Energy and forces information, that is not suitable.
f = POSCARs2Feat(YOUR_DATA_PATH)
f.read(['POSCAR1', 'POSCAR2', ...])

##############
# Load Model #
##############
model = YOUR_MODEL  # load by `import`
inp_file_for_train = './template_train.inp'  # Prepare an input file for training tasks. SEE BELOW.

################
# Convert Data #
################
# transfer to torch-geometric Data-like format
train_data_list = CreatePygData(1).feat2data_list(f, n_core=1)
val_data_list = CreatePygData(1).feat2data_list(g, n_core=1)

trn_ener = [f[atm.idx].Energies[0] for atm in train_data_list]
trn_forc = [f[atm.idx].Forces[0] for atm in train_data_list]
val_ener = [g[atm.idx].Energies[0] for atm in val_data_list]
val_forc = [g[atm.idx].Forces[0] for atm in val_data_list]
# Finally set data into such dictionary format to input
#   Format: Dict['data': List[Data], 'labels': Dict['energy': List[float], 'forces': List[numpy.ndarray]]]
train_data = {'data': train_data_list, 'labels': {'energy': trn_ener, 'forces': trn_forc}}
valid_data = {'data': val_data_list, 'labels': {'energy': val_ener, 'forces': val_forc}}

###################
# set data loader #
###################
dataloader = PyGDataLoader

###############
# set trainer #
###############
trainer = Trainer(inp_file_for_train)
trainer.set_dataset(train_data, valid_data)  # required, set dataset
trainer.set_dataloader(dataloader, {'shuffle': True})  # required, set dataloader
# trainer.set_loss_fn(Energy_Force_Loss, {'coeff_F':0.})  # optional, set custom loss manually
# trainer.set_lr_scheduler(lr_scheduler, lr_scheduler_config)  # optional, set custom scheduler manually
trainer.set_layerwise_optim_config(
  {'force_block.*': {'lr': 1.e-3}, 'energy_block.*': {'lr': 1.e-3}}
)  # optional, set different learning-rate for diff. layers; layer name input supports regular expression

############
# training #
############
trainer.train(model)  # Only input the class, DO NOT instantiate
```
Then, this trained model can be used to **structure optimizations** and
**molecular dynamics** simulations as follows:

```python
import BUCToolkit as bt
from BUCToolkit.Preprocessing import preprocessing
import your_model_file as your_model_class

YOUR_DATA_PATH = '/your/data/path'
# ----------------------------------
#   FOR STRUCTURE OPTIMIZATION
# ----------------------------------
from BUCToolkit.api.StructureOptimization import StructureOptimization

f = bt.io.POSCARs2Feat(YOUR_DATA_PATH)  # For example of POSCARs as the input
f.read(['POSCAR1', 'POSCAR2', ...])
data_list = preprocessing.CreatePygData().feat2data_list(f, n_core=1)
data_for_opt = {'data': data_list}  # only required the key of 'data'
inp_file_for_opt = './template_opt.inp'  # input file for optimization
dataloader = bt.api.DataLoaders.PyGDataLoader  # use the same dataloader

optimizer = StructureOptimization(inp_file_for_opt)
optimizer.set_dataset(data_for_opt)
optimizer.set_dataloader(dataloader)
optimizer.relax(your_model_class)  # Only input the class, DO NOT instantiate
# For a transition-state search, set `TRANSITION_STATE.ALGO` in the input file
# to DIMER, KRYLOV, or KRYDYN, then call `optimizer.run(your_model_class, mode='ts')`.

# ----------------------------------
#   FOR MOLECULAR DYNAMICS
# ----------------------------------
from BUCToolkit.api.MolecularDynamics import MolecularDynamics

f = bt.io.POSCARs2Feat(YOUR_DATA_PATH)  # Also use POSCARs as the example
f.read(['POSCAR1', 'POSCAR2', ...])
data_list = preprocessing.CreatePygData().feat2data_list(f, n_core=1)
data_for_md = {'data': data_list}  # only required the key of 'data'
inp_file_for_md = './template_md.inp'  # input file for MD
dataloader = bt.api.DataLoaders.PyGDataLoader  # use the same dataloader

runner = MolecularDynamics(inp_file_for_md)
runner.set_dataset(data_for_md)
runner.set_dataloader(dataloader)
runner.run(your_model_class)  # Only input the class, DO NOT instantiate
```

#### Using Low-level Functions

As for low-level methods, they are more like general algorithms for optimization, 
saddle point search, Newton dynamics evolution and Monte Carlo samplings. 
Hence, all arguments (such as the function, gradient function, 
target variables and other variables) should be set manually.
A typical low-level function of molecular dynamics is like:
```python
import BUCToolkit as bt

runner = bt.BatchMD.NVT(
    time_step=1.,
    max_step=10000,
    thermostat='CSVR',
    thermostat_config={'time_const': 100.},
    T_init=298.15,
    output_file='./nvt.log',
    output_structures_per_step=10,
    device='cuda:0',
    verbose=1,
)
runner.run(
    func=func,
    X=X,
    Element_list=elements,
    Cell_vector=None,
    V_init=init_velocity,
    grad_func=grad_func,
    func_args=[],
    func_kwargs={},
    grad_func_args=[],
    grad_func_kwargs={},
    is_grad_func_contain_y=False,
    require_grad=False,
    batch_indices=[64, 100, 107, 200, ...],
    fixed_atom_tensor=atoms_fixed,
    move_to_center_freq=10
)
```

For simultaneous coordinate and cell relaxation, `bt.BatchOptim.CellOpt` wraps
an existing optimizer; see the manual and
[low-level optimization examples](Manual/examples.md#low-level-optimization).

### Using as an Executable Program
BUCToolkit can also be directly applied as a normal executable program. 
By setting some additional args in the input file (see [Input File Template](#input-file-template))
to specify the data path, data type, model file, and task type, 
users can directly launch tasks in a shell like:
```shell
buctoolkit -i './input_file.inp'
# or
buctoolkit './input_file.inp'
```
`bct` is a short alias of `buctoolkit` and launches the same command-line interface.
Paths inside YAML input files are resolved relative to the input file's
directory. Command-line paths passed to `-i`, `-o`, or `--convert` remain
relative to the directory where the command is invoked.

The central source-checkout tests are available through the same CLI:

```shell
buctoolkit --test main     # strict scientific checks
buctoolkit --test fast     # short smoke checks
```

The `profile` test mode is temporarily unavailable because `torch.profiler`
perturbs CUDA-graph replay and the asynchronous custom kernels.

Iteration counts and convergence tolerances are maintained in
`testsuite/configs/main_test.yaml`; fast-mode overrides are in
`testsuite/configs/fast_test.yaml`. Standalone compatibility and regression
tests are kept under `testsuite/regression_test/` and are not selected by
these commands.

`OUTPUT_ROOT` defaults to `./output` (the legacy `OUTPUT_PATH` is used as
the root when `OUTPUT_ROOT` is absent). A missing root is created; a non-empty
existing root is moved to a timestamped `.bak...` directory. Logs default to
`OUTPUT_ROOT/logs`, results to `OUTPUT_ROOT/results/result`, and training
checkpoints to `OUTPUT_ROOT/chk`. Explicit `OUTPUT_PATH`,
`PREDICTIONS_SAVE_FILE`, and `TRAIN.CHK_SAVE_PATH` values take precedence.

#### Executable input rules

The executable path keeps model loading and model adaptation separate:

- `MODEL_TYPE: pyg` loads the class named by `MODEL_NAME` from `MODEL_FILE` and
  uses the standard PyG wrapper.
- `MODEL_TYPE: pyg_multi` uses the multiprocessing PyG wrapper. Its device and
  worker settings belong in `MODEL_WRAPPER_CONFIG`; this mode is selected
  explicitly and does not infer GPU settings from the model file.
- `MODEL_TYPE: mace` constructs the built-in MACE model from `MODEL_CONFIG`.
  MACE training uses the MACE data adapter and loader; other MACE tasks use
  the ordinary structure conversion path before the MACE wrapper evaluates it.
- `MODEL_TYPE: vasp` uses the external-process wrapper and
  `MODEL_WRAPPER_CONFIG`; it does not require a Python model constructor.
- `MODEL_TYPE: custom` loads `MODEL_WRAPPER_NAME` from `MODEL_WRAPPER_FILE`.
  The custom wrapper must inherit `_BaseWrapper`. The model file remains
  separate and is still selected by `MODEL_FILE` and `MODEL_NAME` when needed.

`N_BATCH_BLOCK` sets the maximum number of structures evaluated in one inner
model call; values `<= 0` disable blocking. `pyg_splitter.py`, `pyg_multi`, and MACE
inference use the paired `pyg_splitter.py` path, evaluating Energy and Grad together per
block because model inference yields energy and forces together. Custom
wrappers use the `SPLITTER` and `GRAD_SPLITTER` settings (`regular_splitter.py`, `pyg_splitter.py`, or
`custom`; `auto` leaves a custom splitter unset);
`custom` loads code through `SPLITTER_FILE`/`SPLITTER_NAME` and
`GRAD_SPLITTER_FILE`/`GRAD_SPLITTER_NAME`. Generic wrappers evaluate Energy
and Grad independently, so their extra args and kwargs may differ; PyG/DL
wrappers use the paired path with the same Energy and Grad call arguments.
VASP, the MACE training loader, the vibration regular-batch wrapper, and a
custom wrapper without a valid splitter emit a warning and continue unblocked.
Those paths request the reserved splitter names `vasp`, `mace_training`, and
`regular_batch`, which are not registered as presets. Custom wrappers declare
`_WRAPPER_TYPE`; custom splitter classes declare a matching `_SPLITTER_TYPE`.
A mismatch is treated as an invalid custom splitter and is skipped with a
warning.

`DATA_READER_KWARGS` is passed to the structure reader for `DATA_PATH` (and the
training validation set). `FSDATA_READER_KWARGS` and
`DISP_DATA_READER_KWARGS` independently configure the readers for
`FSDATA_PATH` and `DISPDATA_PATH`; they do not inherit
`DATA_READER_KWARGS`. `DATA_LOADER_KWARGS` is passed to the API `DataLoader`.
Older input files that only contain `DATA_LOADER_KWARGS` remain readable: that
mapping is also used for the `DATA_PATH` reader and a deprecation warning is
emitted. Paired tasks such as NEB and Blue-Moon CMD continue to use their
task-specific paired loaders.

The no-argument interactive CLI is a configuration editor and keyword lookup
tool. `task` creates a reference input file with the same runtime defaults as
the API; scientific model, data, and task values still need to be filled in by
the user before `run`.

An interactive command-line interface can be used as well by inputting no argument:
```
user@host:/some/path$ buctoolkit
+=======================================================================================+
|                                                                                       |
|                                                                                       |
|    BBBBBB  U     U  CCCCC  TTTTTTT  OOOOO   OOOOO  LL      K     K    II   TTTTTTT    |
|    B     B U     U C     C    T    O     O O     O LL      K   K      II      T       |
|    B     B U     U C          T    O     O O     O LL      K K        II      T       |
|    BBBBBB  U     U C          T    O     O O     O LL      KK         II      T       |
|    B     B U     U C          T    O     O O     O LL      K K        II      T       |
|    B     B U     U C     C    T    O     O O     O LL      K   K      II      T       |
|    BBBBBB   UUUUU   CCCCC     T     OOOOO   OOOOO  LLLLLLL K     K    II      T       |
|                                                                                       |
|                                                                                       |
|  BUCToolkit 1.0.0. Copyright (c) 2024-2026 Authors: Pu Pengxin, Song Xin, etc.        |
+=======================================================================================+
   |_________________________________________________________________________________| 
  |___________________________________________________________________________________|
Please type the content below. Type "help" to show all commands.
 
>>> help
help      : Show this help message.

exit      : Exit the cli program. One can also press "Ctrl+C" to exit.

verbose   : Reset the verbosity level. Available values: 'FATAL', 'ERROR', 'WARNING', 'INFO', 'DEBUG', 'NOTSET'

logto     : Usage: logto `logger`  - Reset where the log information is printed. If `None` is given, logs will be printed into stdout.

show      : Usage: `show [-v]`  - Show the current input file path. `-v` is to fully print the input file content.

edit      : Usage: `edit [path]`  - Edit current configuration file. if [path] is set, current file would try to change to the specified path.

task      : usage: task `task_name` [current input file path].  - Create or edit the configurations of a task. If [current input file path] is not given, default of './task.inp' will be used.
             Available task_name: TRAIN, PREDICT, OPT, STRUCTURE_OPTIMIZATION, STRUC_OPT, DIMER, TS, VIB, VIBRATIONAL_ANALYSIS, NEB, CINEB, CI_NEB, MD, MOLECULAR_DYNAMICS, CMD, CONSTRAINED_MOLECULAR_DYNAMICS, CONSTR_MD, MC, MONTE_CARLO

run       : Launch a task in the cli.

>>> 
```
Some prepared input file templates can be called by the `task` option, 
and existing input file can also be interactively inquired and modified 
in the sub-CLI of the `edit` option.

### Input File Template
The input file should be in YAML format.

Here is a completed input file template that contains all supported tasks.
The variables that start with "###" are the additional args only required by 
using BUCToolkit as an executable program, and those that start with "#" are normal comments.
```yaml

# input template

# global configs
###TASK: !!str MD          # task name. Options: 'OPT', 'TS', 'VIB', 'NEB', 'MD', 'CMD', 'MC', 'TRAIN', 'PREDICT'
START: !!int 0          # 0: from scratch; 1: load checkpoint from LOAD_CHK_FILE_PATH; 2: only load model parameters/weights
VERBOSE: !!int 1        # verbosity level for log output
DEVICE: !!str cpu       # the device on which the task would run
BATCH_SIZE: !!int 1     # the batch size of input data during calculation
N_BATCH_BLOCK: !!int -1  # maximum structures per model-evaluation block; <= 0 disables blocking
SPLITTER: !!str auto     # custom-wrapper func splitter: auto, regular, pyg, or custom
GRAD_SPLITTER: !!str auto  # custom-wrapper grad splitter: auto, regular, pyg, or custom
###SPLITTER_FILE: null   # custom func splitter source file; only for SPLITTER=custom
###SPLITTER_NAME: null   # custom func splitter name; only for SPLITTER=custom
###GRAD_SPLITTER_FILE: null  # custom grad splitter source file; only for GRAD_SPLITTER=custom
###GRAD_SPLITTER_NAME: null  # custom grad splitter name; only for GRAD_SPLITTER=custom

# I/O configs
LOAD_CHK_FILE_PATH: !!str your/model/checkpoint/file/path
OUTPUT_ROOT: !!str ./output
OUTPUT_POSTFIX: !!str your_logfile_suffix
# Optional overrides: OUTPUT_PATH, PREDICTIONS_SAVE_FILE, TRAIN.CHK_SAVE_PATH
STRICT_LOAD: !!bool true  # whether to strictly load model parameter
REDIRECT: !!bool true    # whether output training logs to `OUTPUT_PATH` or directly print on screen.
SAVE_PREDICTIONS: !!bool true  # only for predictions. Whether output predictions to a dump file.
###DATA_TYPE: !!str BS  # Literal['POSCAR', 'OUTCAR', 'CIF', 'ASE_TRAJ', 'BS', 'OPT', 'MD', 'MC']. BS is the build-in structures format obtained by `Structures().save(...)`

###DATA_PATH: !!str /your/data/path # the path of data used for calculation. if training, it will be viewed as the training set.
###DATA_NAME_SELECTOR: !!str ".*$"  # regular express to select data names. Only matched name will be finally load.
###FSDATA_PATH: !!str your/final/state/data/path  # used for calc. requiring both initial and final states, e.g., CI-NEB
###FSDATA_READER_KWARGS: {}     # keyword arguments for the structure reader of FSDATA_PATH only.
###IMAGES_DATA_PATH_LIST: !!null null  # CMD batch paths; each entry is one image set/batch; mutually exclusive with FSDATA_PATH
###IMAGES_DATA_READER_KWARGS: {}       # reader kwargs for every IMAGES_DATA_PATH_LIST entry
###IMAGES_WEIGHTS: !!null null         # flat weights reused for every batch, or nested one list per batch
###DISPDATA_PATH: !!str your/displacement/data/path  # used for calc. requiring initial guess of a direction, e.g., DIMER/KRYLOV/KRYDYN transition-state searches
###DISP_DATA_READER_KWARGS: {}  # keyword arguments for the structure reader of DISPDATA_PATH only.
###VAL_SET_PATH: !!str your/validation/set/path  # used for training that requires validation data
###VAL_SPLIT_RATIO: !!float 0.1  # the ratio of validation set in the total dataset. if `VAL_SET` is given, this arg will be ignored.
###DATA_READER_KWARGS: {}      # keyword arguments for the structure reader of DATA_PATH and VAL_SET_PATH.
###DATA_LOADER_KWARGS: {}      # keyword arguments for the API DataLoader.
###IS_SHUFFLE: !!bool false    # whether to randomly shuffle dataset before calculating.

# training
TRAIN:
  # epoches & val set
  EPOCH: !!int 10
  SAVE_CHK: !!bool true  # whether to save checkpoints during training.
  CHK_SAVE_PATH: !!str your/model/checkpoint/file/path/to/save  # path of saving checkpoints during training. 
  CHK_SAVE_POSTFIX: !!str your_saved_chk_file_suffix  # postfix of checkpoint file name.
  VAL_BATCH_SIZE: !!int 20  # batch size for validation. default is the same as BATCH_SIZE
  VAL_PER_STEP: !!int 100   # validate every `VAL_PER_STEP` steps. step = `BATCH_SIZE` * `ACCUMULATE_STEP`
  VAL_IF_TRN_LOSS_BELOW: !!float 1.e5  # only validating after training loss < `VAL_IF_TRN_LOSS_BELOW`
  ACCUMULATE_STEP: !!int 12  # gradient accumulation steps
  # loss configs
  LOSS: !!str Energy_Loss  # 'MSE': nn.MSELoss, 'MAE': nn.L1Loss, 'Hubber': nn.HuberLoss, 'CrossEntropy': nn.CrossEntropyLoss 'Energy_Force_Loss': Energy_Force_Loss, 'Energy_Loss': Energy_Loss
  LOSS_CONFIG:             # other kwargs for loss function
    loss_E: !!str SmoothMAE

  METRICS:  # tuple of ones in [E_MAE, F_MAE, F_MaxE, E_R2, MSE, MAE, R2, RMSE], F_MaxE is the max absolute error of forces.
    - !!str E_MAE
    - !!str E_R2
  METRICS_CONFIG: {}  # other kwargs for metrics
  #  - F_MaxE  # for example

  # optimizer configs
  OPTIM: !!str AdamW  # model optimizer. Available values:
                      # 'Adam': th.optim.Adam, 'SGD': th.optim.SGD, 'AdamW': th.optim.AdamW, 'Adadelta': th.optim.Adadelta,
                      # 'Adagrad': th.optim.Adagrad, 'ASGD': th.optim.ASGD, 'Adamax': th.optim.Adamax, 'FIRE': FIRELikeOptimizer,
  OPTIM_CONFIG:       # optimizer kwargs
    lr: !!float 2.e-4
    # ...
  LAYERWISE_OPTIM_CONFIG: # Supporting regular expression to selection layers and set them.
    'force_block.*': { 'lr': 5.e-4 }
    'energy_block.*': { 'lr': 2.e-4 }
    '.*_bias_layer.*': { 'lr': 2.e-4 }

  GRAD_CLIP: !!bool true  # whether to toggle on gradient clip
  GRAD_CLIP_MAX_NORM: !!float 10.  # maximum grad. norm to clip
  GRAD_CLIP_CONFIG: {}    # other kwargs for `nn.utils.clip_grad_norm_` function
  LR_SCHEDULER: !!str None  # learning rate scheduler. Available values:
                            # 'StepLR': StepLR, 'ExponentialLR': ExponentialLR, 'ChainedScheduler': ChainedScheduler,
                            # 'ConstantLR': ConstantLR, 'LambdaLR': LambdaLR, 'LinearLR': LinearLR,
                            # 'CosineAnnealingWarmRestarts': CosineAnnealingWarmRestarts, 'CyclicLR': CyclicLR,
                            # 'MultiStepLR': MultiStepLR, 'CosineAnnealingLR': CosineAnnealingLR, 'None': None,
  LR_SCHEDULER_CONFIG: {} # kwargs of above `LR_SCHEDULER`
  EMA: !!bool false       # whether to toggle on EMA (Exponential Moving Average)
  EMA_DECAY: !!float 0.999  # EMA decay rate

# relaxation
RELAXATION:
  ALGO: !!str 'FIRE'  # options: CG, BFGS, FIRE
  ITER_SCHEME: !!str 'PR+'  # only for ALGO=CG, options: 'PR+', 'FR', 'SD'
  E_THRES: !!float 1.e4  # threshold of Energy difference
  F_THRES: !!float 0.05  # threshold of max Force
  MAXITER: !!int 300     # maximum iteration
  STEPLENGTH: !!float 0.5  # initial steplength
  USE_BB: !!bool true    # whether to use Barzilai-Borwein I steplength as initial steplength
  LINESEARCH: !!str 'B'  # 'Backtrack' with Armijo's cond., 'Wolfe' for weak Wolfe cond. reached by M-T algo, 'Exact' for exact linear search
  LINESEARCH_MAXITER: !!int 8  # max iterations of linear search per outer iteration.
  LINESEARCH_THRES: !!float 0.02  # only for LINESEARCH = 'exact', threshold of exact line search.
  LINESEARCH_FACTOR: !!float 0.5  # Shrinkage factor for "Backtrack".
  REQUIRE_GRAD: !!bool False  # whether to toggle on auto-gradient during calculation.
  DUMP_QUANTITIES: null  # null uses engine defaults (Energy, X, Force)
  LOG_QUANTITIES: null   # null uses engine defaults (Energy, E_diff, F_eps, X, X_grad)

# transition state
TRANSITION_STATE:
  ALGO: !!str DIMER  # options: DIMER (modified Dimer), KRYLOV (KrylovNewton), KRYDYN (KrylovDynamics)
  X_DIFF_ATTR: !!str x_dimer  # data attribute seeding the initial direction; a random direction is used if absent
  # shared by DIMER, KRYLOV, and KRYDYN
  E_THRES: !!float 1.e-4    # energy difference threshold (DIMER default; KRYLOV/KRYDYN default: 1.e-3)
  TORQ_THRES: !!float 1.e-2  # torque threshold, i.e., the residuals of the eigen vector
  F_THRES: !!float 5.e-2    # see above
  MAXITER_TRANS: !!int 300  # maximum iteration number of translation steps
  DX: !!float 1.e-2         # length for finite difference to calc. Hessian-vector prod.
  HVP_ALGO: !!str forward   # finite difference Hessian-vector product scheme. Options: center, forward
  DUMP_QUANTITIES: null  # null uses engine defaults (Energy, X, Force)
  LOG_QUANTITIES: null   # null uses engine defaults (Energy, E_diff, F_eps, X, X_grad)
  REQUIRE_GRAD: !!bool False  # see above
  # DIMER only
  CURVATURE_THRES: !!float -0.1  # curvature threshold for rotation convergence
  MAXITER_ROT: !!int 10      # maximum iteration number of rotation steps
  MAX_STEPLENGTH: !!float 0.5  # limit of steplength
  # KRYLOV and KRYDYN only
  EIGEN_THRES: !!float 1.e-2  # residual threshold of the eigen solver
  MAXITER_EIG: !!int 10       # maximum iteration number of the eigen solver; must exceed MORSE_INDEX
  STEPLENGTH: !!float 0.5     # initial translation step length (KRYDYN also uses it as the initial time step)
  MORSE_INDEX: !!int 1        # number of unstable modes to follow
  NEG_SPECTRA_CUTOFF: !!float 1.e-2  # cutoff for clamping negative spectral modes
  POS_SPECTRA_CUTOFF: !!float 1.e-2  # cutoff for clamping positive spectral modes

# vibration analyses (harmonic)
VIBRATION:
  METHOD: !!str 'EnergyDiff'  # EnergyDiff / GradDiff / Autograd.
  BLOCK_SIZE: !!int 1    # block-size of tensor/vectorize parallelization
  DELTA: !!float 1e-2    # length for finite difference to calc. Hessian-vector prod.
  SAVE_HESSIAN: !!bool false  # dump the Hessian with frequencies and normal modes

# NEB transition state
NEB:
  ALGO: !!str 'CI-NEB'   # option: CI-NEB
  N_IMAGES: !!int 7      # intermediate images for CI-NEB; the image set has N_IMAGES + 2 structures
  SPRING_CONST: 5.0      # spring constant for NEB
  OPTIMIZER: !!str FIRE  # optimizer for CI-NEB. Now only support FIRE.
  #OPTIMIZER_CONFIGS: Optional[Dict[str, Any]] = None, other kwargs of optimizer.
  STEPLENGTH: !!float 0.2     # see args in section `RELAXATION`
  E_THRESHOLD: !!float 1.e-3  # see args in section `RELAXATION`
  F_THRESHOLD: !!float 0.05   # see args in section `RELAXATION`
  MAXITER: !!int 20           # see args in section `RELAXATION`
  REQUIRE_GRAD: !!bool False  # see args in section `RELAXATION`
  DUMP_QUANTITIES: null  # null uses engine defaults (Energy, X, Force)
  LOG_QUANTITIES: null   # null uses engine defaults (Energy, E_diff, F_eps, X, X_grad)

# molecular dynamics
MD:
  ENSEMBLE: !!str NVT     # MD ensemble. options: NVE, NVT
  THERMOSTAT: !!str CSVR  # only for ENSEMBLE=NVT, 'Langevin', 'VR', 'Nose-Hoover', 'CSVR'
  THERMOSTAT_CONFIG:      # thermostat configs
    DAMPING_COEFF: !!float 0.01  # damping coefficient for Langevin thermostat. unit: fs^-1
    TIME_CONST: !!float 120      # time constant for CSVR thermostat. unit: fs
  TIME_STEP: !!float 1  # MD time step. unit: fs
  MAX_STEP: !!int 100  # total time (fs) = TIME_STEP * MAX_STEP
  T_INIT: !!float 298.15  # Initial Temperature, Unit: K. For ENSEMBLE=NVE, T_INIT is only used to generate ramdom initial velocities by Boltzmann dist.
  OUTPUT_COORDS_PER_STEP: !!int 1  # To control the frequency of outputting atom coordinates. If verbose = 3, atom velocities would also be outputted.
  DUMP_QUANTITIES: null     # quantities written to the trajectory; null uses engine defaults (MD: Energy, X, V, Force; CMD adds Fc and enabled Fixman G/w)
  LOG_QUANTITIES: null      # quantities printed by the logger; null uses engine defaults
  MOVE_TO_CENTER_FREQ: !!int 20   # how many steps that move atoms to the barycenter and zeroize the bulk velocities
  
  # Followings are Constrained MD only  <<<
  CONSTR_MD_SCHEME: !!str BLUE_MOON  # CMD only: BLUE_MOON or SLOW_GROWTH. For SLOW_GROWTH, if not set the constr_val function, it will be a trivial CMD.
  N_IMAGES: !!int 3         # image count consumed by the generator; SLOW_GROWTH parallel copies. Ignored for IMAGES_DATA_PATH_LIST
  IMAGE_INTERP_METHOD: !!str gaussian_legendre  # BLUE_MOON placement: linear, gaussian_legendre, gauss_hermite, gauss_laguerre, lobatto, chebyshev
  CONSTR_THRESHOLD: !!float 1.e-5
  REQUIRE_FIXMAN: !!str auto  # `auto` means `True` for `BLUE_MOON` and False for `SLOW_GROWTH`. One may also set True/False manually.
  # Optional: constraints
  CONSTRAINTS_FILE: !!str ./constraints.py  # function file path of constraints. This function should receive torch.Tensors and support auto-grad.
  CONSTRAINTS_FUNC: !!str func              # the specific function name in `CONSTRAINTS_FILE`
  CONSTRAINTS_VAL_FUNC: null                # optional constr_val(t) or constr_val(t, c0), loaded from CONSTRAINTS_FILE; null keeps the initial-value default
  REQUIRE_GRAD: !!bool False  # see above

# Monte Carlo
MC:
  TYPE: !!str Metropolis  # now only `Metropolis` is supported.
  ITER_SCHEME: !!str 'Gaussian'  # Literal['Gaussian', 'Cauchy', 'Uniform'], the distribution for perturbing atoms.
  COORDINATE_UPDATE_PARAM: !!float 0.2  # the parameter to control atoms movement. It is the std for 'Gaussian', half interval length for 'Uniform', and the half width at half maximum for 'Cauchy'
  MAXITER: !!int 10000
  T_INIT: !!float 298.15    # initial temperature
  T_SCHEME: !!str constant  # Literal['constant', 'linear', 'exponential', 'log', 'fast'], the way to change MC temperature. See class `BatchMC.MetropolisMC.MMC` for details.
  T_UPDATE_FREQ: !!int 1    # how many time steps that updates temperature once
  T_SCHEME_PARAM: !!float 0.  # the parameter to control temperature updating. See class `BatchMC.MetropolisMC.MMC` for details.
  OUTPUT_COORDS_PER_STEP: !!int 1  # see `MD` section above
  MOVE_TO_CENTER_FREQ: !!int 20    # see `MD` section above
  DUMP_QUANTITIES: null  # null uses engine defaults (Energy, X)
  LOG_QUANTITIES: null   # null uses engine defaults (Energy, delta_E, is_accept, temperature, X)

# model configs
MODEL_TYPE: !!str pyg  # pyg, pyg_multi, mace, vasp, or custom
###MODEL_FILE: !!str your/model/file/path/template_model.py  # function file path of torch models
MODEL_NAME: !!str YourModel   # the specific name of the model in `MODEL_FILE`
MODEL_CONFIG:   # model hyperparameters used for `MODEL_NAME.__init__(**MODEL_CONFIG)`
  hyperparameter1: xxx
  hyperparameter2: xxx
  # ...
MODEL_WRAPPER_CONFIG: {}  # arguments passed to the selected model wrapper
###MODEL_WRAPPER_FILE: null  # custom wrapper source file; only for MODEL_TYPE=custom
###MODEL_WRAPPER_NAME: null  # custom wrapper name; only for MODEL_TYPE=custom

```

### Post-processing
There are two outputs of BUCToolkit tasks: a text log file and a binary database file.

#### Log Files
For API or executables, the output of a log file is set by `REDIRECT: true` with `OUTPUT_PATH` and `OUTPUT_POSTFIX`,
and the contents are controlled by `VERBOSE` in the input file. If `REDIRECT` is `false`, outputs will be printed to `sys.stdout`.

Low-level functions are controlled by the logger system. For details, see `BUCToolkit/utils/setup_loggers.py`.

Because of the large costs of string processing, high-level verbosity is NOT recommended. All information 
is included in the binary database file, so turning off the logger (by setting verbose = 0) is completely feasible.

#### Binary Database
This is a specially designed binary format to efficiently dump arrays. Memory-mapping is supported for both writing
and reading. Its specific format is shown in the class `ArrayDumper` of `BUCToolkit/BatchStructure/StructureIO.py`.

To control the binary file output, args of `SAVE_PREDICTIONS: true` with a `PREDICTIONS_SAVE_FILE` should
be set in the input file. For low-level functions, `output_file` is the related argument.

For the binary output files from structural optimization, molecular dynamics, and Monte Carlo simulations, 
one can load & convert them in shell as follows:
```shell
buctoolkit -c `$input_type` `$input_path` `$output_type` `$output_path`
# `$input_path` can be one of "bs", "md", "mc", "opt", "outcar", "poscar", "cif", and "ase_traj"
# `$output_type` can be one of "poscar", "cif", "xyz", "bs".
```
This command will convert all files in `$input_path` with assumed format of `$input_type` into 
`$output_path` in the format of `$output_type`.

Output targets are never silently overwritten. A non-empty `OUTPUT_ROOT`, an
existing `PREDICTIONS_SAVE_FILE`, or an output supplied with `-o` is moved to a
timestamped `.bakYYYYMMDD_HHMMSS` path before the new output is created. A
conversion destination is backed up as a whole directory with the same
suffix. Backup name collisions in the same second receive `_1`, `_2`, and so
on; files, directories, or symbolic links of the wrong kind are rejected.

`CreateLoadableData` is available when assembling data for the existing API
loaders from `BatchStructures` or ASE structures. It provides helpers for
ordinary PyG, paired PyG, MACE, paired MACE, and external-process loader
mappings; it does not introduce a new data protocol.

For a finer control, the following Python script can be used:
```python
import BUCToolkit as bt
from BUCToolkit.io import read_opt_structures, read_md_traj, read_mc_traj

# for output file of structure optimizations
bs1: bt.Structures = read_opt_structures('your_opt_output', indices=-1)

# for output file of MD
bs2: bt.Structures = read_md_traj("your_md_output", indices=-1)

# for output file of MC
bs3: bt.Structures = read_mc_traj("your_mc_output", indices=-1)

# bt.Structures is a class to manage batch structures. These read_* methods above will convert 
#   the output information into this `bt.Structures` format, and then structures can be converted
#   to other text files by:
bs1.write2text(output_path='./a/directory', indices=None, file_format='POSCAR', )

# Or they can be dumped into another binary files by:
bs2.save('./a/directory')

# Or they can be directly applied to other calculations
from BUCToolkit.Preprocessing.preprocessing import CreatePygData, CreateASE, CreateDglData

atoms = CreateASE().feat2ase(bs3)
data = CreatePygData().feat2data_list(bs3)
graph = CreateDglData().feat2graph_list(bs3)

```
Wherein, the args of `indices` specify the selected parts to read and write instead of all files.

## Environment variables

BUCToolkit reads the following environment variables; all are optional. `BUCTOOLKIT_MPI_BACKEND` and the `BUCTOOLKIT_WORKER_TASK` family are normalized at import time: an empty value means "unset", and a misconfiguration fails loudly on every rank. The remaining variables are read as-is by their consumers.

### BUCToolkit configuration

| Variable | Default | Read by | Meaning |
|---|---|---|---|
| `BT_FLOAT_TYPE` | `float32` | `BaseMotion`, `BaseConstraints`, `_BaseMD`, `NVT`, `_BaseMC`, `_BaseOpt` (import time) | Floating-point precision type (`float32` / `float64`) |
| `BUCTOOLKIT_KERNEL_BLOCKSIZE` | `auto` | `BatchMD/fused_ops` | Block size for fused kernels |
| `BUCTOOLKIT_MPI_BACKEND` | `gloo` | `mpi_init` (the single backend configuration entry) | Built-in MPI backend keyword. Custom backends are not configured here: implement `BaseMPI` and inject the instance as `comm` (API mode). |
| `BUCTOOLKIT_WORKER_TASK` | (unset) | `WorkerTasks` package (import time) | Built-in worker task keyword (`scalable_model_eval`); mutually exclusive with the `_FILE`/`_NAME` pair |
| `BUCTOOLKIT_WORKER_TASK_FILE` + `BUCTOOLKIT_WORKER_TASK_NAME` | (unset) | `WorkerTasks` package (import time) | Custom worker task: Python file path and class name, loaded with the user-defined loader idiom; both must be provided together |

## Features

BUCToolkit employs highly optimized PyTorch code including fused operators, CUDA graph replaying, 
asynchronized dumping/logging by cuda-stream pipelines, and in-place memory calculations.

### Flexible Function Interfaces
Major low-level functions use very flexible SciPy-style interfaces as follows 
(see also [Using Low-level Functions](#using-low-level-functions)):
```
function(
    func=func,
    X=X,
    grad_func=grad_func,
    func_args=[],
    func_kwargs=None,
    grad_func_args=[],
    grad_func_kwargs=None,
    is_grad_func_contain_y=False,
    require_grad=False,
    ...
)
```
where the `X` is the target variable to update (e.g., the atom positions in molecular dynamics 
and structural optimizations), `func_args` and `func_kwargs` are other necessary arguments and 
keyword arguments for the `func`. Hence, any `func`, as long as able to be wrapped as
`func(X, *args, **kwargs)`, is valid. For example, one may write a function that submits ab initio 
computations (e.g., VASP, Gaussian) and convert the results (energy and forces) into torch.Tensor format, 
and BUCToolkit functions will be executed with these inputs normally.

The `grad_func` has a similar design. 
`is_grad_func_contain_y` controls the signature used to invoke `grad_func`.
- If `True`, the program calls `grad_func(X, y, *grad_func_args, **grad_func_kwargs)`,
  where `y = func(X, ...)`. This enables gradient functions that need the function value
  (e.g., energies).
- If `False`, the program calls `grad_func(X, *grad_func_args, **grad_func_kwargs)` directly.

and `require_grad` controls the
gradient context of PyTorch. When `require_grad = False`, computation of `func` and `grad_func` is under
the context of `torch.no_grad` to reduce the memory cost. Otherwise, gradient will be turned on explicitly
by `torch.enable_grad`.

#### Function Protocol and Model Adapters

The low-level algorithms depend on the `func` / `grad_func` protocol rather than a particular model class.
High-level APIs and model adapters provide convenient paths to the same protocol, while users can call the
low-level engines directly with their own functions:

```text
High-level APIs / CLI -> model and data setup -> model adapters --+
                                                               |
PyG, VASP, and multi-device models -> model_wrappers ------------+-> func / grad_func protocol
                                                               |             |
User-defined functions and external calculators ----------------+             v
                                                     BatchOptim / BatchMD / BatchMC
```

Adapters under `BUCToolkit/model_wrappers/` translate common model interfaces into coordinate-based
energy and gradient calls. For example, a PyG adapter updates the graph coordinates, evaluates the model,
and presents its energy and forces through the protocol expected by the low-level algorithms. The adapter
layer provides convenience only; the numerical engines remain usable without a deep-learning model or a
specific graph framework.

For package callers, `make_block_wrapper` in
`BUCToolkit.utils.function_utils` composes an ordinary wrapper with two
splitter instances: one for func/Energy outputs and one for Grad outputs.
Pyg wrappers and y-dependent Grad contracts use the paired subclass, which
evaluates Energy and Grad in the same block loop and caches the full-batch
gradient; generic wrappers use the independent subclass, where Energy and
Grad receive their own args and kwargs. `is_grad_func_contain_y` requires the
same call arguments for Energy and Grad; the high-level API integration passes
`False`. Splitter classes expose `_SPLITTER_TYPE`, `cut(...)`, `push(output)`,
`is_output_completed`, `take_output(dim=0)`, and `reset()`. `cut` returns
`(block_x, block_args, block_kwargs)` triples and prepares the output list;
`push` collects each block output; `take_output` concatenates the collected
outputs once when the list is complete; `reset` restores the initial state
after a failed evaluation. `make_block_wrapper` checks that the wrapper
`_WRAPPER_TYPE` and splitter `_SPLITTER_TYPE` match at construction, then
creates separate energy/grad splitter instances. `PygSplitter` slices the
atom-flattened `X` by the graph `batch`/`ptr` counts, and the blocked wrapper
restores the assembled gradient to the caller's `X` shape. `get_splitter(name,
file_path=None)` in `BUCToolkit.model_wrappers.splitters` returns a
preset splitter class when `file_path` is `None`, or loads the named class
from the file otherwise. Custom wrappers declare `_WRAPPER_TYPE`; custom
splitter classes declare a matching `_SPLITTER_TYPE`.

For a recent VASP build with the official Python plugin support, use
`VASP_PluginModel`. On its first call it writes `vasp_plugin.py` in the working directory,
starts one long-lived VASP job through IPC, and keeps subsequent `Energy`/`Grad` requests
under BUCToolkit's control. It returns the real energy and forces from the VASP `structure`
plugin, does not parse OUTCAR, and does not create per-step calculation directories. Enable
`PLUGINS/STRUCTURE = T` in INCAR and install VASP's Python plugin support first. Use the
traditional `VASP_Model` for standard VASP installations without this plugin interface.

A matching Python call signature alone is not the complete contract. Inputs and outputs must also use the
expected tensor shapes, dtypes, devices, energy/gradient convention, and batch layout. In particular,
regular and irregular batches must follow the layouts described in [Batch Parallelism Scheme](#batch-parallelism-scheme),
and `grad_func` must return the mathematical gradient rather than the physical force unless an adapter
performs the sign conversion. These requirements allow analytic functions, machine-learning potentials,
and external electronic-structure calculators to share the same optimized algorithms.

### Highly Customizable Algorithms
All methods/algorithms are object-oriented modularized. They have `_Base*` abstract base classes 
that implement highly optimized main loop routines, and are specialized by modifying several methods like 
`self.initialize*(...)` and `self._update*(...)` in subclasses. All input data and states are transmitted
explicitly. Hence, one can develop and implement any 
custom new algorithm by simply overriding these polymorphism methods without modifying the main loop process.

### Batch Parallelism Scheme
Most functions, such as structural optimization, transition state search, molecular dynamics and 
Monte Carlo simulation, support the parallel computing of **both regular batched samples 
(stacked samples with the same atom numbers) and irregular batched samples 
(concatenated samples with different atom numbers)**. 
Input Tensors (of atom coordinates, forces, fixation masks, etc.) should be 3-dimensional. 
- For regular batches, their shapes are **(batch_size, n_atom, n_dim)**, where `n_dim` is usually 3. 
- For irregular batches, their shapes are **(1, $\sum_{i}$ n_atom $_{i}$, n_dim)**, 
where $i$ is the sample index, and users should provide another variable `batch_scatter` 
that records atom numbers of each sample. Note that here the 1st dim should keep "1".
For example, `batch_indices = [64, 56, 72, 83, 102]` means that 
the samples have 64, 56, 72, 83, 102 atoms, respectively, and 
corresponding shapes of atom coordinates should be `(1, 377, 3)`.

For structural optimization and transition state search, BUCToolkit applies a **dynamic samples approach**
which dynamically removes the converged samples in one batch before starting the next iteration step 
by maintaining a convergence mask and applying `indexed_select`/`indexed_copy_` functions. It could significantly reduce
the waste of repeatedly calculating the converged data.

### Powerful Constraints Solver by Auto-gradient
Based on PyTorch auto-gradient techniques, BUCToolkit implemented a very powerful constraints solver
that can be used in MD & structure optimization. 
Wherein, ***ANY PyTorch supported differentiable function*** *S*
can be used as the constraints in the form of 

$$
S(X) = q(t)
$$

where ***X*** is the (batched) atom coordinates, *q* is the constraints target values, 
and *t* is the accumulated simulation time. For time-independent constraints, 
q is a simple constant.

For instance, constraints can be defined as:
```python
import torch as th

def constr_func(X):
    y = list()
    # X: shape(N, D), Note the batch dimension would NOT be considered in constraints calculation of X.
    
    ################
    # CONSTRAINT 1 #
    ################
    # fix the distance between atoms (2, 4), (3, 7), (5, 8) to the value of `constr_val[:3]`
    y.append(th.linalg.norm(X[[2, 3, 5]] - X[[4, 7, 8]], dim=-1))

    ################
    # CONSTRAINT 2 #
    ################
    # fix the angle of atom7-atom5-atom8 and atom11-atom9-atom12 to the value of `constr_val[3:5]`
    x1 = X[[5, 9]]
    x2 = X[[7, 11]]
    x3 = X[[8, 12]]
    y.append(
        (
            th.sum((x2 - x1) * (x3 - x1))
        ) / (th.linalg.norm(x2 - x1) * th.linalg.norm(x3 - x1))
    )
    
    ################
    # CONSTRAINT 3 #
    ################
    # fix the soft coordination number for atoms No.14 and No.18 to the value of `constr_val[5:7]` 
    r0 = 1.5; sigma = 0.2
    # pairwise distance: (2, 1, D) - (1, N, D) -norm-> (2, N)
    r_ij = th.linalg.norm(X[[14, 18]].unsqueeze(1) - X.unsqueeze(0), dim=-1)
    s_i = th.sum(0.5 * (1 + th.erf( (r_ij - r0) / sigma )), dim=-1)
    y.append(s_i)
    
    ################
    # CONSTRAINT 4 #
    ################
    # fix the standard deviation of all bonds to `constr_val[7:8]`
    R_ij = th.linalg.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1)
    R_std = th.std(R_ij, unbiased=True).unsqueeze(0)
    y.append(R_std)
    
    ###############################
    # Concatenate all constraints #
    ###############################
    z = th.cat(y)
    
    return z

# Execute the constraint MD
import BUCToolkit as bt

DEVICE = 'cuda:0'  # or cpu

runner = bt.BatchMD.ConstrNVT(
  time_step=1.,
  max_step=10000,
  thermostat='CSVR',
  thermostat_config={'time_const': 100.},
  constr_func=constr_func,
  constr_val=th.full((7, ), 1.5, device=DEVICE),  # for example, all constraint targets value are 1.5
  constr_threshold=1.e-5,
  T_init=298.15,
  output_file='/your/dumped/file',
  output_structures_per_step=20,
  device=DEVICE,
  verbose=0
)
# `constr_val` can be `constr_val(t)` or `constr_val(t, c0)` for time-dependent
# constraints; `c0` is `constr_func(X_init)` for the current initialization.

runner.run(...)   # See the section `Using as a Python Package` above

```
All constraint functions are solved simultaneously by a thin QR factorization of the
mass-weighted constraint Jacobian (shape: `(n_constraint, n_atom * n_dim)`) instead of
iterating the constraints one by one. For each batch sample, flatten the coordinates to
`x`, write the constraints as `S(x) = q(t)`, and let `J = dS/dx`.

* Vectors of the (co)tangent bundle (e.g., velocities, gradients) are kept on the
  tangent space by **projection**:

$$
M^{-1/2} J^T = Q R, \qquad
P = I - M^{-1/2} Q Q^T M^{1/2}, \qquad
v = P \tilde{v},
$$

where `Q^T Q = I`, hence `J P v = 0`. For a time-dependent target the manifold itself
moves, so the projected velocity carries an additional normal component:

$$
v = P \tilde{v} + M^{-1/2} Q R^{-T} \dot{q}(t), \qquad J v = \dot{q}(t).
$$

* Points on the constraint manifold (e.g., atom positions) are brought back by a
  **Newton iteration in a fixed reference normal basis**. Let `X_ref` be the reference
  configuration and `t*` the constrained time. The basis

$$
M^{-1/2} J(X_{\mathrm{ref}})^T = Q_{\mathrm{ref}} R_{\mathrm{ref}},
\qquad B = M^{-1/2} Q_{\mathrm{ref}},
$$

restricts the correction to the affine set

$$
X(\mu) = \tilde{X} + B \mu, \qquad S(X(\mu)) = q(t_*),
$$

whose only unknown is the `n_constraint`-dimensional multiplier `mu`. Newton's method on
this reduced equation is

$$
A^{(k)} = J(X^{(k)}) B, \qquad r^{(k)} = S(X^{(k)}) - q(t_*), \qquad
\mu^{(k+1)} = \mu^{(k)} - \alpha_k \left( A^{(k)} \right)^{-1} r^{(k)},
$$

starting from `mu = 0`. The `'newton'` solver takes `alpha_k = 1`, while the `'damped'`
solver reduces `alpha_k` by backtracking until the maximum absolute residual decreases.
Only the basis `B` is fixed and `J` is evaluated again in every sub-iteration, so this is
a full Newton method on the reduced problem, locally quadratic for smooth constraints
when `J(X*) B` is nonsingular and the initial residual is small enough. The correction
`dX = B mu` is orthogonal to the reference tangent space in the mass metric,
`u^T M dX = 0` for every `u` with `J(X_ref) u = 0`, and the constraint force it
represents,

$$
F_c \propto M\, dX = J(X_{\mathrm{ref}})^T R_{\mathrm{ref}}^{-1} \mu
$$

is Euclidean-normal to the manifold. Hence `F_c · v = 0` for every velocity with
`J v = 0`: the constraint force performs no work and the step conserves energy.

#### Constrained geodesic (Christoffel) solver

As an alternative to alternating projection and retraction, the geodesic equation of the
constraint manifold can be integrated directly:

$$
\frac{dV}{dt} = -\Gamma(V, V) + M^{-1} F_{\mathrm{tan}},
\qquad
\Gamma(V, V) = M^{-1/2} Q R^{-T} \left[ (V \cdot \nabla) J \right] V,
$$

where `F_tan` is the tangent-projected physical force and `(V · ∇)J` is the directional
derivative of the constraint Jacobian, obtained by a batched Hessian-vector product. The
equation of motion is discretized with the implicit midpoint rule, and the Woodbury
identity reduces the `n_atom * n_dim`-order Newton matrix to an `n_constraint`-order
block, so the factorization cost follows the number of constraints rather than `3 N_atom`.
The velocity update is relaxed by a factor `omega <= 1`.

The solver is provided as the standalone entry `BaseConstr.christoffel_solver`.

Note that complicated constraint functions may be computationally expensive.

## Contact Us

If you have any questions, please contact us at **buctoolkit@163.com**

For bug reports or feature requests, please use [GitHub Issues](https://github.com/TrinitroCat/BUCToolkit/issues).

## License

The code of BUCToolkit is published and distributed under the **[MIT License](https://github.com/TrinitroCat/BUCToolkit/blob/main/LICENSE)**.
