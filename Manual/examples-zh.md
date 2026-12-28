# BUCToolkit 工作流示例

本页同时覆盖高级 API 和 low-level 引擎。参数定义见[manual-zh.md](manual-zh.md)。
代码中的模型类和数据路径是占位符，导入路径按当前公开接口书写。

## 一般API配置方法

高级 API 从 YAML 读取任务参数，然后显式设置模型、数据和 DataLoader：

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
runner.run(MyModel)                 # 传入类，不要传入 MyModel(...)
```

`Trainer`、`Predictor`、`StructureOptimization`、`VibrationAnalysis`、
`ClimbingImageNudgedElasticBand` 和 `MonteCarlo` 使用相同的设置模式。

## Batch布局

规则 batch 的坐标形状为 `(batch_size, n_atom, 3)`。不规则 batch 将坐标拼为
`(1, sum(n_atom), 3)`，并提供 `batch_indices=(n_1, ..., n_N)`。原子元素、
速度和 fixed mask 使用同样的结构划分。

```python
import torch

X = torch.zeros((1, 377, 3))
batch_indices = [64, 56, 72, 83, 102]
```

## 配置模型与读取已有参数

`MODEL_CONFIG` 会作为模型构造函数参数传入。`START: 0` 从头开始；
`START: 1` 或 `resume` 读取 checkpoint；`START: 2` 只读取模型参数。
`STRICT_LOAD` 控制 `load_state_dict` 行为。

```yaml
TASK: MD
START: 2
DEVICE: cuda:0
LOAD_CHK_FILE_PATH: ./checkpoint.pt
STRICT_LOAD: true
MODEL_CONFIG:
  hidden_dim: 128
```

## 通过YAML输入文件运行任务

CLI 会以 YAML 输入文件所在目录为基准解析其中的相对路径：

```shell
buctoolkit -i ./md.yml
```

设置 `OUTPUT_ROOT` 可统一管理日志、结果和 checkpoint。不带参数运行时进入
交互式 CLI：

```shell
buctoolkit
```

可将模型评估限制为多个块：

```yaml
N_BATCH_BLOCK: 32
SPLITTER: pyg
GRAD_SPLITTER: pyg
```

`N_BATCH_BLOCK <= 0` 关闭分块。内置 wrapper 使用 `pyg_splitter.py` 分块器；这两个分块器字段
仅对自定义 wrapper 生效。参见[模型分块评估](manual-zh.md#模型分块评估)。

## 加载与转换结构文件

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

`POSCARs2Feat`、`OUTCAR2Feat`、`Cif2Feat` 和 `ASETraj2Feat` 使用相同的读取
模式，但有各自格式标签。CLI 输出可以转换为其他结构格式：

```shell
buctoolkit -c md ./md_output poscar ./poscars
```

## APIs用法

### 通过APIs训练模型

训练数据需要标签，普通计算数据通常不需要：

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

`set_loss_fn`、`set_optimizer`、`set_lr_scheduler`、`set_metrics` 和
`set_layerwise_optim_config` 可用于覆盖 YAML 中的训练设置。

### 通过API预测/推理

```python
from BUCToolkit.api.Predictor import Predictor
from BUCToolkit.api.DataLoaders import PyGDataLoader

predictor = Predictor('./predict.yml')
predictor.set_dataset({'data': data_list})
predictor.set_dataloader(PyGDataLoader, {'shuffle': False})
result = predictor.run(MyModel, test_model=False, warm_up=False)
```

设置 `SAVE_PREDICTIONS: true` 时，结果写入配置的二进制路径，而不是保留在
内存返回值中。

### 通过API结构优化

```python
from BUCToolkit.api.StructureOptimization import StructureOptimization
from BUCToolkit.api.DataLoaders import PyGDataLoader

optimizer = StructureOptimization('./opt.yml')
optimizer.set_dataset({'data': data_list})
optimizer.set_dataloader(PyGDataLoader, {'shuffle': False})
optimizer.run(MyModel, mode='minimize')
```

过渡态搜索使用 `mode='ts'`；`TRANSITION_STATE.ALGO` 选择 `DIMER`、`KRYLOV`
或 `KRYDYN`。初始方向可通过 `set_dimer_init_direction(...)` 或 `X_DIFF_ATTR`
指定的数据属性提供。

### 通过API运行分子动力学模拟

```python
from BUCToolkit.api.MolecularDynamics import MolecularDynamics
from BUCToolkit.api.DataLoaders import PyGDataLoader

runner = MolecularDynamics('./md.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

`MD.ENSEMBLE` 选择 `NVE` 或 `NVT`；`MD.THERMOSTAT_CONFIG` 根据热浴使用
`damping_coeff`、`time_const` 或 `virt_mass`。

### 约束函数配置/约束动力学

```python
import torch

def constr_func(X: torch.Tensor) -> torch.Tensor:
    # 单次约束计算中 X 的形状为 (n_atom, 3)。
    return torch.linalg.vector_norm(X[0] - X[1]).reshape(1)

def constr_val(t: torch.Tensor) -> torch.Tensor:
    # slow growth 目标形状：(N_IMAGES, n_constraint)。
    return (1.5 + 0.001 * t).reshape(1, 1)
```

constr_val函数也可以接收本次运行初始坐标计算出的约束值：

```python
def constr_val(t: torch.Tensor, c0: torch.Tensor) -> torch.Tensor:
    return c0 + 0.001 * t
```

其中 `c0` 会在每次 `initialize()` 时重新计算，并在该轨迹中保持不变。
constr_val的返回值可以是任意的，并不要求在 `t=0` 时精确返回 `c0`。

`constr_val` 的张量目标（或回调返回值）必须是二维的 `(n_batch, n_constraint)`；
只写一行 `(1, n_constraint)` 时，该目标会广播到本批次的每个 image，因此上面的
`reshape(1, 1)` 在 `N_IMAGES > 1` 时同样适用。一维目标（如 `reshape(1)`）会被
拒绝，因为无法区分它表示"每个 image 一个值"还是"各约束共享一个值"。

两个函数都必须对坐标可微。CLI 中省略 `MD.CONSTRAINTS_VAL_FUNC` 或设为
`null`，即可保持初始约束值行为。

#### 慢增长约束动力学

Slow-growth 从一组初始结构出发，复制出 `N_IMAGES` 个并行副本。CLI 只需要
`DATA_PATH`：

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

对应的 API 数据和 loader 为：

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

#### Blue-Moon 约束动力学

Blue-Moon 将初态和终态配对，由 `make_blue_moon_points` 生成 `N_IMAGES`
个镜像，并使用 `ImageDataLoader`：

```yaml
TASK: CMD
BATCH_SIZE: 1
DATA_PATH: ./initial.bs
DATA_READER_KWARGS: {}      # initial.bs 的读取器参数
FSDATA_PATH: ./final.bs
FSDATA_READER_KWARGS: {}    # final.bs 的读取器参数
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

初态和终态必须具有匹配的原子数及原子序数排列。生成的 `ImageData` 自带最终
积分权重，CMD API 会把它写入轨迹的 `integral_weights` 列。若要显式给出镜像，
CLI 使用 `IMAGES_DATA_PATH_LIST` + `IMAGES_WEIGHTS`，Python API 直接向
`ImageDataLoader` 传入 `ImageData` 列表。CLI 的每个路径是一个镜像集/batch；
`IMAGES_WEIGHTS` 可以是复用于所有 batch 的平铺列表，也可以是每个 batch 一组
的嵌套列表；结构数/权重数或镜像数不一致的 batch 会警告并跳过。该路径忽略
`N_IMAGES`，且与 `FSDATA_PATH` 互斥。

### 通过API运行振动频率(简谐)计算

```python
from BUCToolkit.api.VibrationAnalysis import VibrationAnalysis

runner = VibrationAnalysis('./vibration.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

`VIBRATION.METHOD`、`DELTA`、`BLOCK_SIZE` 和 `SAVE_HESSIAN` 控制有限差分、
自动梯度路径以及输出内容。

### 通过API运行过渡态搜索

```python
from BUCToolkit.api.NEB import ClimbingImageNudgedElasticBand
from BUCToolkit.api.DataLoaders import ImageDataLoader, make_neb_points

runner = ClimbingImageNudgedElasticBand('./neb.yml')
images = make_neb_points(initial_data, final_data, n_intermediate=3)
runner.set_dataset(images)
runner.set_dataloader(ImageDataLoader)
runner.run(MyModel)
```

使用 `StructureOptimization` 进行过渡态搜索时，设置 `mode='ts'`，并将
`TRANSITION_STATE.ALGO` 设为 `DIMER`、`KRYLOV` 或 `KRYDYN`：

```python
from BUCToolkit.api.StructureOptimization import StructureOptimization
from BUCToolkit.api.DataLoaders import PyGDataLoader

runner = StructureOptimization('./ts.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.set_dimer_init_direction(X_diff)  # 可选；也可使用 X_DIFF_ATTR
runner.run(MyModel, mode='ts')
```

CLI 输入文件中，通过 `TASK: TS` 和 `TRANSITION_STATE.ALGO` 选择算法。初始
方向优先取 `DISPDATA_PATH`；没有时取 `FSDATA_PATH` 插值得到的 IS/FS 中点
方向；两者都没有时生成随机方向。从任一来源读入的方向都会挂到
`TRANSITION_STATE.X_DIFF_ATTR` 指定的数据属性上（默认 `x_dimer`）。
`DISPDATA_PATH` 使用 `DISP_DATA_READER_KWARGS` 读取，`FSDATA_PATH` 使用
`FSDATA_READER_KWARGS` 读取。

```yaml
TASK: TS
DATA_PATH: ./initial.bs
DISPDATA_PATH: ./direction.bs
TRANSITION_STATE:
  ALGO: KRYLOV
```

### 通过API运行 Metropolis 蒙特卡罗方法

```python
from BUCToolkit.api.MonteCarlo import MonteCarlo

runner = MonteCarlo('./mc.yml')
runner.set_dataset({'data': data_list})
runner.set_dataloader(PyGDataLoader, {'shuffle': False})
runner.run(MyModel)
```

`MC.ITER_SCHEME` 控制坐标扰动分布，`T_SCHEME` 控制恒温或变温方式。

## 底层函数调用

### Low-level MD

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

微正则系综使用 `BatchMD.NVE`。`ConstrNVE` 和 `ConstrNVT` 额外接收
`constr_func`、`constr_val`、`constr_threshold`，并可开启 `require_fixman`。

### Low-level Optimization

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

`CG` 还可选择 `iter_scheme` 和线搜索参数；`QN` 使用相同的基础收敛和
输出参数。设置 `output_grad=True` 可返回末步梯度。

若需同时优化坐标与晶胞，可通过子类指定 `CellOpt` 包装的优化器：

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

`fixed_cell_tensor` 接受共享的 `(3, 3)` mask 或逐结构的
`(n_structure, 3, 3)` mask。`opt.cell_vec_tensor` 保存最终晶胞，`Cell`/
`Stress` 可作为 `dump_quantities` 或 `log_quantities` 的名称。

`gradient` 返回的应力约定为 `sigma = -(1/V) dE/deps`：在保持分数坐标不变的
`cells' = cells (I + eps)`、`X' = X (I + eps)` 下定义，`V = det(cells)`，
应力对称且压缩为正。由于原子坐标会随晶胞仿射移动，`sigma` 需要包含笛卡尔
坐标的响应项。

### Low-level Transition-state Search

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

`CI_NEB` 接收初态/终态坐标，并使用 `N_images`、`spring_const`、
`optimizer_configs`、收敛阈值和 `maxiter`。`KrylovNewton` 与
`KrylovDynamics` 还通过 `Eigen_thres`、`maxiter_eig`、`morse_index` 及谱截断
参数配置 eigen solver；两者都在 `run` 中通过 `X_diff` 初始化第一次特征求解，
并接受 `extra_krylov_dim`。`KrylovNewton` 另外接受 `steplength_sheme`，其中
`trust_region` 是经过测试的选项。完整的专用签名见源码 docstring。

### Low-level 频率分析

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

有梯度函数时可使用 `method='GradDiff'`；能量可微时可使用
`method='Autograd'`。

### Low-level 蒙特卡罗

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

Low-level MC 同样遵循能量函数转发和 batch 形状约定。

## 读取与转换结果

```python
from BUCToolkit.io import read_md_traj, read_mc_traj, read_opt_structures

md_structures = read_md_traj('./traj.bin', indices=-1)
mc_structures = read_mc_traj('./mc.bin', indices=-1)
opt_structures = read_opt_structures('./opt.bin', indices=-1)
md_structures.write2text('./frames', file_format='POSCAR')
```

## 后处理

```python
from BUCToolkit.Postprocessing.trajectory import MDTrajectory
from BUCToolkit.Postprocessing.blue_moon import BlueMoonCalculator
from BUCToolkit.Postprocessing.constraint_work import ConstraintWorkCalculator
from BUCToolkit.Postprocessing.vibrational_spectrum import VibrationalSpectrumCalculator

trajectory = MDTrajectory('./cmd.bin', indices=-1, is_copy=True)
print(trajectory.available_columns)

# CMD API 会将最终权重写入 `integral_weights` 列；若轨迹没有该列，
# 需要显式传入 integral_weights=[...]。
free_energies = BlueMoonCalculator(trajectory).calculate(
    cv_func=constr_func,
    temperature=298.15,
    use_fixman=False,
    image_order=None,
)
# 每个 BlueMoonResult 可给出解析路径和用于画图的均匀网格曲线。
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

每个计算器都返回结果列表，按文件顺序为每个独立的轨迹 segment（batch）给出
一个结果；即使文件只有一个 segment，也返回列表。这些计算器可以使用轨迹中
已保存的列，也可以使用用户提供的 collective-variable 数值。帧范围使用
`start`、不包含 `stop` 的终点和正数 `stride`；完整参数和返回值见源码
docstring。

## Links

- [中文参数手册](manual-zh.md)
- [English manual](manual.md)
- [English examples](examples.md)
- [README-zh.md](../README-zh.md)
