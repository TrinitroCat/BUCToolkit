#  Copyright (c) 2026.4.1, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: input_stub.py
#  Environment: Python 3.12
from typing import Any
import copy

# The parameter dictionary in the format:
# key: (value, type, description)
CONFIG_STUB = {
    "TASK": ("MD", str, "task name. Options: 'OPT', 'TS', 'VIB', 'NEB', 'MD', 'CMD', 'MC'"),
    "START": (0, int, "0: from scratch; 1: load checkpoint from LOAD_CHK_FILE_PATH; 2: only load model parameters/weights"),
    "VERBOSE": (1, int, "verbosity level for log output"),
    "DEVICE": ("cpu", str, "the device on which the task would run"),
    "BATCH_SIZE": (1, int, "the batch size of input data during calculation"),
    "N_BATCH_BLOCK": (-1, int, "maximum number of structures in one model-evaluation block; <= 0 disables blocking"),
    "SPLITTER": ("auto", str, "func-evaluation batch splitter preset: auto, basic, pyg, or custom"),
    "GRAD_SPLITTER": ("auto", str, "grad-evaluation batch splitter preset: auto, basic, pyg, or custom"),
    "SPLITTER_FILE": (None, str, "path to custom func splitter source file"),
    "SPLITTER_NAME": (None, str, "name of custom func splitter in SPLITTER_FILE"),
    "GRAD_SPLITTER_FILE": (None, str, "path to custom grad splitter source file"),
    "GRAD_SPLITTER_NAME": (None, str, "name of custom grad splitter in GRAD_SPLITTER_FILE"),

    # I/O configs
    "LOAD_CHK_FILE_PATH": ("your/model/checkpoint/file/path", str, "path of model checkpoint to load"),
    "OUTPUT_ROOT": ("./output", str, "root directory that owns task outputs"),
    "OUTPUT_PATH": ("your/log/output/path", str, "path to save logs"),
    "OUTPUT_POSTFIX": ("your_logfile_suffix", str, "suffix for log file name"),
    "PREDICTIONS_SAVE_FILE": ("your/model/predictions/save/path", str, "path of saving predictions"),
    "STRICT_LOAD": (True, bool, "whether to strictly load model parameter"),
    "REDIRECT": (True, bool, "whether output training logs to OUTPUT_PATH or directly print on screen"),
    "SAVE_PREDICTIONS": (True, bool, "only for predictions. Whether output predictions to a dump file"),
    "DATA_TYPE": ("BS", str, "Data type. Options: 'POSCAR', 'OUTCAR', 'CIF', 'ASE_TRAJ', 'BS', 'OPT', 'MD', 'MC'"),
    "DATA_PATH": ("/your/data/path", str, "path of data used for calculation. If training, it is viewed as the training set"),
    "DATA_NAME_SELECTOR": (".*$", str, "regular expression to select data names. Only matched names will be loaded"),
    "FSDATA_PATH": ("your/final/state/data/path", str, "path for final state data, used for calculations requiring both initial and final states, e.g., CI-NEB"),
    "FSDATA_READER_KWARGS": ({}, dict, "keyword arguments for the structure reader of FSDATA_PATH"),
    "IMAGES_DATA_PATH_LIST": (None, list, "CLI-only CMD batch paths; each entry is one image set/batch. Mutually exclusive with FSDATA_PATH/FSDATA_READER_KWARGS; N_IMAGES is ignored"),
    "IMAGES_DATA_READER_KWARGS": ({}, dict, "CLI-only keyword arguments for the structure reader of each IMAGES_DATA_PATH_LIST entry"),
    "IMAGES_WEIGHTS": (None, list, "CLI-only flat weights reused for every batch, or a nested list with one weight list per batch"),
    "DISPDATA_PATH": ("your/displacement/data/path", str, "path for displacement data, used for calculations requiring initial guess of a direction, e.g., Dimer"),
    "DISP_DATA_READER_KWARGS": ({}, dict, "keyword arguments for the structure reader of DISPDATA_PATH"),
    "VAL_SET_PATH": ("your/validation/set/path", str, "path for validation set, used for training that requires validation data"),
    "VAL_SPLIT_RATIO": (0.1, float, "ratio of validation set in the total dataset. Ignored if VAL_SET_PATH is provided"),
    "DATA_READER_KWARGS": ({}, dict, "keyword arguments for the structure reader of DATA_PATH and VAL_SET_PATH"),
    "DATA_LOADER_KWARGS": ({}, dict, "keyword arguments for the API DataLoader"),
    "IS_SHUFFLE": (False, bool, "whether to randomly shuffle dataset before calculating"),

    # Training
    "TRAIN": {
        "EPOCH": (10, int, "number of training epochs"),
        "SAVE_CHK": (True, bool, "whether to save checkpoints during training."),
        "CHK_SAVE_PATH": ("./output/chk", str, "directory used to save training checkpoints"),
        "CHK_SAVE_POSTFIX": ("your_saved_chk_file_suffix", str, "postfix of checkpoint file name."),
        "VAL_BATCH_SIZE": (20, int, "batch size for validation. default is the same as BATCH_SIZE"),
        "VAL_PER_STEP": (100, int, "validate every VAL_PER_STEP steps. step = BATCH_SIZE * ACCUMULATE_STEP"),
        "VAL_IF_TRN_LOSS_BELOW": (1e5, float, "only validating after training loss < VAL_IF_TRN_LOSS_BELOW"),
        "ACCUMULATE_STEP": (12, int, "gradient accumulation steps"),
        "LOSS": ("Energy_Loss", str, "loss function name. Options: 'MSE', 'MAE', 'Hubber', 'CrossEntropy', 'Energy_Force_Loss', 'Energy_Loss'"),
        "LOSS_CONFIG": {
            "loss_E": ("SmoothMAE", str, "loss function for energy")
        },
        "METRICS": (["E_MAE", "E_R2"], list, "list of metrics to compute. Options: E_MAE, F_MAE, F_MaxE, E_R2, MSE, MAE, R2, RMSE"),
        "METRICS_CONFIG": ({}, dict, "other keyword arguments for metrics"),
        "OPTIM": ("AdamW", str, "optimizer name. Options: 'Adam', 'SGD', 'AdamW', 'Adadelta', 'Adagrad', 'ASGD', 'Adamax', 'FIRE'"),
        "OPTIM_CONFIG": {
            "lr": (2e-4, float, "learning rate")
        },
        "LAYERWISE_OPTIM_CONFIG": {
            "force_block.*": ({"lr": 5e-4}, dict, "learning rate for layers matching regex 'force_block.*'"),
            "energy_block.*": ({"lr": 2e-4}, dict, "learning rate for layers matching regex 'energy_block.*'"),
            ".*_bias_layer.*": ({"lr": 2e-4}, dict, "learning rate for layers matching regex '.*_bias_layer.*'")
        },
        "GRAD_CLIP": (True, bool, "whether to toggle on gradient clip"),
        "GRAD_CLIP_MAX_NORM": (10.0, float, "maximum grad. norm to clip"),
        "GRAD_CLIP_CONFIG": ({}, dict, "other kwargs for torch.nn.utils.clip_grad_norm_"),
        "LR_SCHEDULER": (None, str, "learning rate scheduler name. Options: 'StepLR', 'ExponentialLR', 'ChainedScheduler', 'ConstantLR', 'LambdaLR', 'LinearLR', 'CosineAnnealingWarmRestarts', 'CyclicLR', 'MultiStepLR', 'CosineAnnealingLR', None"),
        "LR_SCHEDULER_CONFIG": ({}, dict, "keyword arguments for the learning rate scheduler"),
        "EMA": (False, bool, "whether to toggle on EMA (Exponential Moving Average)"),
        "EMA_DECAY": (0.999, float, "EMA decay rate"),
    },

    # Relaxation
    "RELAXATION": {
        "ALGO": ("FIRE", str, "optimization algorithm. Options: CG, BFGS, FIRE"),
        "ITER_SCHEME": ("PR+", str, "conjugate gradient iteration scheme. Only for ALGO=CG. Options: 'PR+', 'FR', 'SD'"),
        "E_THRES": (1e4, float, "threshold of energy difference for convergence"),
        "F_THRES": (0.05, float, "threshold of max force for convergence"),
        "MAXITER": (300, int, "maximum number of iterations"),
        "STEPLENGTH": (0.5, float, "initial step length"),
        "USE_BB": (True, bool, "whether to use Barzilai-Borwein I steplength as initial steplength"),
        "LINESEARCH": ("B", str, "line search method. Options: 'Backtrack'/'B', 'Wolfe'/'W'/'MT', 'EXACT', 'None'/'N'"),
        "LINESEARCH_MAXITER": (8, int, "maximum iterations of line search per outer iteration"),
        "LINESEARCH_THRES": (0.02, float, "threshold for exact line search"),
        "LINESEARCH_FACTOR": (0.5, float, "shrinkage factor for backtracking"),
        "REQUIRE_GRAD": (False, bool, "whether to toggle on auto-gradient during calculation"),
        "DUMP_QUANTITIES": (None, list, "quantities written to the optimizer dump; null uses engine defaults (Energy, X, Force)"),
        "LOG_QUANTITIES": (None, list, "quantities printed by the logger; null uses engine defaults (Energy, E_diff, F_eps, X, X_grad)"),
    },

    # Transition state
    "TRANSITION_STATE": {
        "ALGO": ("DIMER", str, "algorithm for transition state search. Options: DIMER, KRYLOV, KRYDYN"),
        "X_DIFF_ATTR": ("x_dimer", str, "attribute name of the initial direction guess"),
        "E_THRES": (1e-4, float, "energy difference threshold for convergence (KRYLOV/KRYDYN default: 1e-3)"),
        "TORQ_THRES": (1e-2, float, "torque threshold, i.e., residuals of the eigen vector"),
        "F_THRES": (5e-2, float, "force threshold for convergence"),
        "MAXITER_TRANS": (300, int, "maximum number of translation steps"),
        "DX": (1e-2, float, "finite difference length for Hessian-vector product"),
        "HVP_ALGO": ("forward", str, "finite difference Hessian-vector product scheme. Options: center, forward"),
        "DUMP_QUANTITIES": (None, list, "quantities written to the optimizer dump; null uses engine defaults (Energy, X, Force)"),
        "LOG_QUANTITIES": (None, list, "quantities printed by the logger; null uses engine defaults (Energy, E_diff, F_eps, X, X_grad)"),
        "REQUIRE_GRAD": (False, bool, "whether to toggle on auto-gradient during calculation"),
        "CURVATURE_THRES": (-0.1, float, "DIMER only: curvature threshold for rotation convergence"),
        "MAXITER_ROT": (10, int, "DIMER only: maximum number of rotation steps"),
        "MAX_STEPLENGTH": (0.5, float, "DIMER only: maximum translation step length"),
        "EIGEN_THRES": (1e-2, float, "KRYLOV/KRYDYN only: residual threshold of the eigen solver"),
        "MAXITER_EIG": (10, int, "KRYLOV/KRYDYN only: maximum number of eigen solver iterations"),
        "STEPLENGTH": (0.5, float, "KRYLOV/KRYDYN only: initial step length (KRYDYN time step)"),
        "MORSE_INDEX": (1, int, "KRYLOV/KRYDYN only: number of unstable modes to follow"),
        "NEG_SPECTRA_CUTOFF": (1e-2, float, "KRYLOV/KRYDYN only: cutoff for negative spectral modes"),
        "POS_SPECTRA_CUTOFF": (1e-2, float, "KRYLOV/KRYDYN only: cutoff for positive spectral modes"),
    },

    # Vibration analyses
    "VIBRATION": {
        "METHOD": ("EnergyDiff", str, "Hessian method: EnergyDiff, GradDiff, or Autograd"),
        "BLOCK_SIZE": (1, int, "block size for tensor/vectorize parallelization"),
        "DELTA": (0.01, float, "finite difference length for Hessian-vector product"),
        "SAVE_HESSIAN": (False, bool, "whether to dump the Hessian with vibration results"),
    },

    # NEB transition state
    "NEB": {
        "ALGO": ("CI-NEB", str, "NEB algorithm. Options: CI-NEB"),
        "N_IMAGES": (7, int, "number of intermediate images for CI-NEB; the image set contains N_IMAGES + 2 images including both endpoints"),
        "SPRING_CONST": (5.0, float, "spring constant for NEB"),
        "OPTIMIZER": ("FIRE", str, "optimizer for CI-NEB. Currently only FIRE supported"),
        "STEPLENGTH": (0.2, float, "initial step length for optimizer"),
        "E_THRESHOLD": (1e-3, float, "energy difference threshold for convergence"),
        "F_THRESHOLD": (0.05, float, "force threshold for convergence"),
        "MAXITER": (20, int, "maximum number of iterations"),
        "REQUIRE_GRAD": (False, bool, "whether to toggle on auto-gradient during calculation"),
        "DUMP_QUANTITIES": (None, list, "quantities written to the optimizer dump; null uses engine defaults (Energy, X, Force)"),
        "LOG_QUANTITIES": (None, list, "quantities printed by the logger; null uses engine defaults (Energy, E_diff, F_eps, X, X_grad)"),
    },

    # Molecular dynamics
    "MD": {
        "ENSEMBLE": ("NVT", str, "MD ensemble. Options: NVE, NVT"),
        "THERMOSTAT": ("CSVR", str, "thermostat for NVT ensemble. Options: Langevin, VR, Nose-Hoover, CSVR"),
        "THERMOSTAT_CONFIG": {
            "DAMPING_COEFF": (0.01, float, "damping coefficient for Langevin thermostat. Unit: fs^-1"),
            "TIME_CONST": (120, float, "time constant for CSVR thermostat. Unit: fs"),
        },
        "TIME_STEP": (1, float, "MD time step. Unit: fs"),
        "MAX_STEP": (100, int, "total number of MD steps. Total time = TIME_STEP * MAX_STEP"),
        "T_INIT": (298.15, float, "initial temperature. Unit: K. For NVE, used to generate random initial velocities"),
        "OUTPUT_COORDS_PER_STEP": (1, int, "frequency of outputting atom coordinates. If verbose=3, velocities also output"),
        "DUMP_QUANTITIES": (None, list, "quantities written to the trajectory; null uses task defaults (MD: Energy,X,V,Force; CMD adds Fc and enabled Fixman fields). Allowed: Energy, Ek, temperature, X, V, Force, and CMD Fc/G/w"),
        "LOG_QUANTITIES": (None, list, "quantities printed by the logger; null uses task defaults. Allowed names match DUMP_QUANTITIES"),

        "CONSTR_MD_SCHEME": ("BLUE_MOON", str, "constrained MD scheme. Options: BLUE_MOON, SLOW_GROWTH"),
        "N_IMAGES": (3, int, "Image count consumed by the image-set generator; SLOW_GROWTH parallel copies. Ignored for IMAGES_DATA_PATH_LIST"),
        "IMAGE_INTERP_METHOD": ("gaussian_legendre", str, "BLUE_MOON image placement used when generating images. Options: linear, gaussian_legendre, gauss_hermite, gauss_laguerre, lobatto, chebyshev"),
        "CONSTR_THRESHOLD": ("auto", (str, float), "The threshold of constraints violated. A positive float, or 'auto' to estimate it at initialization"),
        "REQUIRE_FIXMAN": ("auto", str, "`auto` means `True` for `BLUE_MOON` and False for `SLOW_GROWTH`. One may also set True/False manually"),
        "CONSTRAINTS_FILE": ("./constraints.py", str, "path to constraints function file"),
        "CONSTRAINTS_FUNC": ("func", str, "name of constraints function in CONSTRAINTS_FILE"),
        "CONSTRAINTS_VAL_FUNC": (None, str, "optional name of constr_val(t) or constr_val(t, c0) in CONSTRAINTS_FILE, where c0 is constr_func(X_init).  `null` keeps the initial-value default"),
        "REQUIRE_GRAD": (False, bool, "whether to toggle on auto-gradient during calculation"),
    },

    # Monte Carlo
    "MC": {
        "TYPE": ("Metropolis", str, "Monte Carlo type. Currently supported: Metropolis"),
        "ITER_SCHEME": ("Gaussian", str, "coordinate proposal distribution. Options: Gaussian, Cauchy, Uniform"),
        "COORDINATE_UPDATE_PARAM": (0.2, float, "scale of coordinate proposals"),
        "MAXITER": (10000, int, "number of Monte Carlo iterations"),
        "T_INIT": (298.15, float, "initial temperature"),
        "T_SCHEME": ("constant", str, "temperature scheme. Options: constant, linear, exponential, log, fast"),
        "T_UPDATE_FREQ": (1, int, "frequency of temperature updates"),
        "T_SCHEME_PARAM": (0.0, float, "parameter passed to the temperature scheme"),
        "OUTPUT_COORDS_PER_STEP": (1, int, "frequency of writing coordinates"),
        "MOVE_TO_CENTER_FREQ": (20, int, "frequency of moving structures to their center"),
        "DUMP_QUANTITIES": (None, list, "quantities written to the MC trajectory; null uses engine defaults (Energy, X). Allowed: Energy, X, delta_E, is_accept, temperature"),
        "LOG_QUANTITIES": (None, list, "quantities printed by the logger; null uses engine defaults (Energy, delta_E, is_accept, temperature, X)"),
    },

    # Model configs
    "MODEL_TYPE": ("pyg", str, "Model path: pyg, pyg_multi, mace, vasp, or custom"),
    "MODEL_FILE": ("your/model/file/path/template_model.py", str, "path to model definition file"),
    "MODEL_NAME": ("YourModel", str, "name of the model class in MODEL_FILE"),
    "MODEL_CONFIG": {
        "hyperparameter1": ("xxx", Any, "Model hyperparameter"),
        "hyperparameter2": ("xxx", Any, "Model hyperparameter"),
    },
    "MODEL_WRAPPER_CONFIG": {},
    "MODEL_WRAPPER_FILE": (None, str, "path to custom model wrapper source file"),
    "MODEL_WRAPPER_NAME": (None, str, "name of custom model wrapper in MODEL_WRAPPER_FILE"),
}

def apply_runtime_defaults(stub: dict[str, Any] = CONFIG_STUB) -> dict[str, Any]:
    """Synchronize editable values with API defaults when the CLI is used.

    The import is intentionally delayed because ``api._io`` imports the CLI
    logging helpers while the package is being initialized.
    """
    from BUCToolkit.api._io import CONFIG_DEFAULTS
    for key, default in CONFIG_DEFAULTS.items():
        value = stub.get(key)
        if isinstance(value, tuple) and len(value) == 3:
            stub[key] = (copy.deepcopy(default), value[1], value[2])
    return stub
