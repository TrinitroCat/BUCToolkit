
![image](logo_cut.jpg)

# BUCToolkit

## 目录
- [关于 BUCToolkit](#关于-buctoolkit)
- [安装](#安装)
  - [依赖要求](#依赖要求)
  - [pip 安装](#pip-安装)
  - [从源码安装](#从源码安装)
- [使用说明](#使用说明)
  - [项目结构](#项目结构)
  - [单位约定](#单位约定)
  - [作为 Python 包使用](#作为-python-包使用)
  - [作为可执行程序使用](#作为可执行程序使用)
  - [输入文件模板](#输入文件模板)
  - [后处理](#后处理)
  - [环境变量](#环境变量)
- [功能特性](#功能特性)
  - [灵活的函数接口](#灵活的函数接口)
  - [高度可定制的算法](#高度可定制的算法)
  - [批量并行方案](#批量并行方案)
  - [基于自动微分的强大约束求解器](#基于自动微分的强大约束求解器)
- [联系我们](#联系我们)
- [许可证](#许可证)

## 关于 BUCToolkit

BUCToolkit 是一个基于 PyTorch 的高性能 AI4Science 计算化学软件包。
它能够执行***结构优化***（包括能量最小化和过渡态搜索）、***分子动力学***（带/不带约束）以及 ***蒙特卡洛模拟***，
可用于任何符合 `func(X, *args, **kwargs)` 和 `grad_func(X, *args, **kwargs)` 接口的 
Python 函数（返回能量及其梯度，即力的相反数）。
最典型的输入函数是基于 PyTorch 的 **深度学习模型**（用于分子或晶体势能）。对于这类模型，BUCToolkit 提供了专门的训练和预测 API。

上述所有功能都支持**多结构批量并行**，包括**规则批次**（原子数相同的结构）和**不规则批次**（原子数不同的结构）。
这些核心函数通过算子融合、CUDA Graph 回放、基于 CUDA 流管道的异步转储/日志记录以及原地内存计算等优化手段实现了高度性能优化
（详见[功能特性](#功能特性)一节）。

此外，软件还集成了多种工具，用于处理催化剂结构文件和不同格式的数据预处理/后处理。

完整文档将陆续完成。当前手册可在 [Manual](Manual) 目录下找到。

BUCToolkit 1.0.0 是首个正式版本。主要变更见 [CHANGELOG.md](CHANGELOG.md)。

## 安装

### 依赖要求
本软件使用了以下第三方库：
- **Joblib**（BSD-3-Clause 许可证），版权所有 © 2008-2021，The joblib developers。
- **NumPy**（BSD-3-Clause 许可证），版权所有 © 2005-2025 NumPy Developers。
- **PyTorch**（BSD-3-Clause 许可证），版权所有 © 2016-present Facebook Inc。

以下第三方库为可选项：
- **DGL**（Apache-2.3 许可证）。DGL 支持已弃用，当前不再提供。
- **torch-geometric**（MIT 许可证）。目前程序已经内置了基本的 `Data` 和 `Batch` 对象。
如需其他高级功能，可完整安装 torch-geometric。
- **[ASE](https://gitlab.com/ase/ase/-/tree/master?ref_type=heads)**（LGPL-v2.1 许可证）。用于涉及 `ase.Atoms` 对象的函数，例如格式转换。
- **prompt-toolkit**（BSD-3-Clause 许可证）。提供更好的命令行交互体验，否则将使用 Python 内置的 `input(...)`。

完整的许可证文本请参见 [LICENSES/](LICENSES) 目录。

### pip 安装
推荐使用以下方式安装 BUCToolkit：
```shell
pip install --upgrade pip
pip install BUCToolkit
```

### 从源码安装
```shell
git clone https://github.com/TrinitroCat/BUCToolkit.git
pip install ./BUCToolkit
```

## 使用说明

### 项目结构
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

### 单位约定
BUCToolkit 不提供自动单位转换，所有单位均遵循以下约定：
- 长度：埃（Å）
- 能量：电子伏特（eV）
- 质量：原子质量单位（amu），数值上等于摩尔质量（g/mol）
- 时间：飞秒（fs）
- 温度：开尔文（K）

### 作为 Python 包使用

BUCToolkit 中，能够执行端到端任务的高级 API 位于 `api/` 目录下，而 `Batch*/` 目录中的类/函数属于底层方法。

#### 使用高级 API

高级 API 可以直接处理催化剂结构系统，将它们从文本文件（如 `POSCAR`、`OUTCAR`、`ExtXyz`、`cif`）
转换为 torch‑geometric 的 Data 格式，并在运行后输出文本日志文件和二进制数据库文件。
用户只需导入自己的 torch 模型类并准备一个输入文件（参见[输入文件模板](#输入文件模板)）。

以下是一个使用 API 函数***训练***基于 torch‑geometric 的模型的示例：

```python
"""
模型训练 & 结构优化 & 分子动力学示例
"""
import torch as th

from BUCToolkit import Structures
from BUCToolkit.io import POSCARs2Feat, OUTCAR2Feat, ExtXyz2Feat, ASETraj2Feat, Cif2Feat
from BUCToolkit.Preprocessing.preprocessing import CreatePygData
from BUCToolkit.api.DataLoaders import PyGDataLoader
from BUCToolkit.api.Trainer import Trainer

# from YOUR_MODEL_PATH import YOUR_MODEL  # 在此导入您的基于 torch 的模型文件
# * 模型应接收一个 torch‑geometric.Batch 类对象
# * 并返回字典 {'energy': torch.Tensor, 'forces': torch.Tensor, ...}
YOUR_MODEL = '您导入的模型'

# -----------------------------------------------------
#          模型训练与验证
# -----------------------------------------------------

# 设置数据路径
YOUR_DATA_PATH = '/your/data/path'

#############
# 加载数据 #
#############
#   加载 Build‑in 结构格式数据（BUCToolkit 内置格式）   <<<<<<<
f = Structures()
f.load('/your/training/data/path')  # 由 f.save(`path`) 保存的文件路径
g = Structures()
g.load('/your/training/data/path')
# g = g.contain_only_in(BUCToolkit.TRANSITION_P_METALS | {'C', 'H'})  # 按元素筛选
# g = g.select_by_sample_id(r'[^_].*')  # 按文件名筛选，支持正则表达式

#   并行加载 OUTCAR 格式文件   <<<<<<<
f = OUTCAR2Feat(YOUR_DATA_PATH)  # 仅需提供 OUTCAR 所在路径
f.read(['OUTCAR1', '2OUTCAR2', 'OUTCAR3'], n_core=1)  # 指定要读取的文件，默认读取路径下所有文件

#   并行加载 extxyz 格式文件   <<<<<<<
f = ExtXyz2Feat(YOUR_DATA_PATH)
f.read(
  ['1.xyz', '2.xyz', '3.xyz'],
  lattice_tag='lattice',
  energy_tag='energy',
  column_info_tag='properties',
  element_tag='species',
  coordinates_tag='pos',
  forces_tag=None,
  fixed_atom_tag=None
)

#   并行加载 cif 格式文件   <<<<<<<
f = Cif2Feat(YOUR_DATA_PATH)
f.read(['1.cif', '2.cif', '3.cif'], n_core=1)

#   加载 ASE 轨迹文件（需要安装 ASE）   <<<<<<<
f = ASETraj2Feat(YOUR_DATA_PATH)
f.read(['1.trj', '2.trj', '3.trj'], n_core=1)

#   加载 POSCAR 文件   <<<<<<<
# 注意：训练时 POSCAR 不包含能量和力信息，因此不适用。
f = POSCARs2Feat(YOUR_DATA_PATH)
f.read(['POSCAR1', 'POSCAR2', ...])

##############
# 加载模型   #
##############
your_model_class = YOUR_MODEL  # 通过 import 导入
inp_file_for_train = './template_train.inp'  # 为训练任务准备输入文件，见下文

################
# 转换数据     #
################
# 转换为 torch‑geometric Data 格式
train_data_list = CreatePygData(1).feat2data_list(f, n_core=1)
val_data_list = CreatePygData(1).feat2data_list(g, n_core=1)

trn_ener = [f[atm.idx].Energies[0] for atm in train_data_list]
trn_forc = [f[atm.idx].Forces[0] for atm in train_data_list]
val_ener = [g[atm.idx].Energies[0] for atm in val_data_list]
val_forc = [g[atm.idx].Forces[0] for atm in val_data_list]
# 最终将数据组织为以下字典格式输入
#   格式: Dict['data': List[Data], 'labels': Dict['energy': List[float], 'forces': List[numpy.ndarray]]]
train_data = {'data': train_data_list, 'labels': {'energy': trn_ener, 'forces': trn_forc}}
valid_data = {'data': val_data_list, 'labels': {'energy': val_ener, 'forces': val_forc}}

###################
# 设置数据加载器  #
###################
dataloader = PyGDataLoader

###############
# 设置训练器  #
###############
trainer = Trainer(inp_file_for_train)
trainer.set_dataset(train_data, valid_data)  # 必需，设置数据集
trainer.set_dataloader(dataloader, {'shuffle': True})  # 必需，设置数据加载器
# trainer.set_loss_fn(Energy_Force_Loss, {'coeff_F':0.})  # 可选，手动设置自定义损失函数
# trainer.set_lr_scheduler(lr_scheduler, lr_scheduler_config)  # 可选，手动设置学习率调度器
trainer.set_layerwise_optim_config(
  {'force_block.*': {'lr': 1.e-3}, 'energy_block.*': {'lr': 1.e-3}}
)  # 可选，为不同层设置不同学习率；层名支持正则表达式

############
# 开始训练 #
############
trainer.train(your_model_class)  # 仅传入模型类而不要实例化
```

训练好的模型可以用于**结构优化**和**分子动力学**模拟，如下所示：

```python
import BUCToolkit as bt
from BUCToolkit.Preprocessing import preprocessing
import your_model_file as your_model_class

YOUR_DATA_PATH = '/your/data/path'
# ----------------------------------
#   结构优化
# ----------------------------------
from BUCToolkit.api.StructureOptimization import StructureOptimization

f = bt.io.POSCARs2Feat(YOUR_DATA_PATH)  # 以 POSCAR 为例
f.read(['POSCAR1', 'POSCAR2', ...])
data_list = preprocessing.CreatePygData().feat2data_list(f, n_core=1)
data_for_opt = {'data': data_list}  # 仅需 'data' 键
inp_file_for_opt = './template_opt.inp'  # 优化的输入文件
dataloader = bt.api.DataLoaders.PyGDataLoader

optimizer = StructureOptimization(inp_file_for_opt)
optimizer.set_dataset(data_for_opt)
optimizer.set_dataloader(dataloader)
optimizer.relax(your_model_class)  # 仅传入模型类而不要实例化
# 过渡态搜索：将输入文件中的 `TRANSITION_STATE.ALGO` 设为 DIMER、KRYLOV 或 KRYDYN，
# 然后调用 `optimizer.run(your_model_class, mode='ts')`。

# ----------------------------------
#   分子动力学
# ----------------------------------
from BUCToolkit.api.MolecularDynamics import MolecularDynamics

f = bt.io.POSCARs2Feat(YOUR_DATA_PATH)
f.read(['POSCAR1', 'POSCAR2', ...])
data_list = preprocessing.CreatePygData().feat2data_list(f, n_core=1)
data_for_md = {'data': data_list}
inp_file_for_md = './template_md.inp'  # MD 的输入文件
dataloader = bt.api.DataLoaders.PyGDataLoader

runner = MolecularDynamics(inp_file_for_md)
runner.set_dataset(data_for_md)
runner.set_dataloader(dataloader)
runner.run(your_model_class)  # 仅传入模型类而不要实例化
```

#### 使用底层函数

底层方法是一类通用算法引擎，如多元函数极小化、鞍点搜索、牛顿动力学方程积分和蒙特卡洛采样等。
因此，所有参数（函数、梯度函数、目标变量及其他变量）都需要手动设置。一个典型的底层 MD 函数示例如下：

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

若需同时优化坐标与晶胞，可使用 `bt.BatchOptim.CellOpt` 包装已有优化器；
参见手册和 [low-level 优化示例](Manual/examples-zh.md#low-level-optimization)。

### 作为可执行程序使用

BUCToolkit 也可以直接作为普通可执行程序使用。通过在输入文件中设置一些额外参数（见[输入文件模板](#输入文件模板)），指定数据路径、数据类型、模型文件和任务类型，用户可以在终端中直接启动任务：

```shell
buctoolkit -i './input_file.inp'
# 或
buctoolkit './input_file.inp'
```

`bct` 是 `buctoolkit` 的短别名，启动相同的命令行界面。

YAML 输入文件中的路径统一相对于输入文件所在目录解析；命令行参数 `-i`、
`-o` 和 `--convert` 中的路径仍相对于命令执行时的当前目录解析。

中心测试也集成在同一个 CLI 中（需要在源码目录运行）：

```shell
buctoolkit --test main     # 长时间测试, 严格科学正确性检查, 通过Virial定理检查MD/MC的统计力学性质
buctoolkit --test fast     # 短步数 smoke 检查, 只检查代码通过性
```

`profile` 测试模式暂时不可用，因为 `torch.profiler` 会干扰 CUDA Graph 重放和异步自定义内核。

迭代步数和收敛限统一维护在
`testsuite/configs/main_test.yaml`，fast 模式的覆盖值在
`testsuite/configs/fast_test.yaml`。独立的兼容性、压力和回归测试位于
`testsuite/regression_test/`，不会被上述中心命令自动选中。

`OUTPUT_ROOT` 默认是 `./output`；若未提供，则兼容地将旧
`OUTPUT_PATH` 视为根目录。根目录不存在时会创建；非空的已有目录会移至
带时间戳的 `.bak...` 备份目录。日志默认写入 `OUTPUT_ROOT/logs`，结果默认写入
`OUTPUT_ROOT/results/result`，训练检查点默认写入
`OUTPUT_ROOT/chk`。显式的 `OUTPUT_PATH`、`PREDICTIONS_SAVE_FILE` 和
`TRAIN.CHK_SAVE_PATH` 始终优先。

#### 可执行输入规则

可执行模式保持模型加载和模型适配分离：

- `MODEL_TYPE: pyg` 从 `MODEL_FILE` 导入 `MODEL_NAME` 指定的模型类，并使用普通 PyG wrapper。
- `MODEL_TYPE: pyg_multi` 使用多进程 PyG wrapper。设备和 worker 参数写在
  `MODEL_WRAPPER_CONFIG` 中；该模式必须显式选择，不会从模型文件推断 GPU 设置。
- `MODEL_TYPE: mace` 根据 `MODEL_CONFIG` 构造内置 MACE 模型。MACE 训练使用
  MACE 数据适配器和 loader；其他 MACE 任务仍先按普通结构路径转换数据，再由 MACE wrapper 计算。
- `MODEL_TYPE: vasp` 使用外部进程 wrapper，由 `MODEL_WRAPPER_CONFIG` 配置，
  不要求 Python 模型构造器。
- `MODEL_TYPE: custom` 从 `MODEL_WRAPPER_FILE` 导入 `MODEL_WRAPPER_NAME`。
  自定义 wrapper 必须继承 `_BaseWrapper`。模型文件仍与 wrapper 分离，必要时继续由
  `MODEL_FILE` 和 `MODEL_NAME` 指定。

`N_BATCH_BLOCK` 设置单次内层模型调用评估的最大结构数；`<= 0` 关闭分块。
`pyg_splitter.py`、`pyg_multi` 和 MACE 推理使用成对 `pyg_splitter.py` 路径，逐块同时评估 Energy 和 Grad，
因为此类模型推理会同时产出能量和力。自定义 wrapper 使用 `SPLITTER` 和
`GRAD_SPLITTER`（`regular_splitter.py`、`pyg_splitter.py` 或 `custom`；`auto` 表示未设置自定义分块器）；`custom` 通过
`SPLITTER_FILE`/`SPLITTER_NAME` 和 `GRAD_SPLITTER_FILE`/`GRAD_SPLITTER_NAME`
加载代码。通用 wrapper 独立评估 Energy 和 Grad，因此额外 args 和 kwargs 可以不同；
PyG/DL wrapper 使用成对路径，Energy 和 Grad 必须使用相同调用参数。VASP、MACE 训练 loader、
振动 regular-batch wrapper，以及没有有效分块器的自定义 wrapper 会发出警告并继续以未分块方式运行。
这些路径分别请求保留名字 `vasp`、`mace_training`、`regular_batch`；它们目前不在预设表中。
自定义 wrapper 声明 `_WRAPPER_TYPE`，自定义分块器类声明匹配的 `_SPLITTER_TYPE`；
不匹配按无效自定义分块器处理并警告跳过。

`DATA_READER_KWARGS` 传给 `DATA_PATH`（以及训练验证集）的结构读取器。
`FSDATA_READER_KWARGS` 和 `DISP_DATA_READER_KWARGS` 分别独立配置
`FSDATA_PATH` 和 `DISPDATA_PATH` 的读取器，不会继承 `DATA_READER_KWARGS`。
`DATA_LOADER_KWARGS` 传给 API `DataLoader`。只有旧输入文件包含
`DATA_LOADER_KWARGS` 而没有 `DATA_READER_KWARGS` 时，为保持兼容会同时将该
映射传给 `DATA_PATH` 的读取器，并发出弃用警告。NEB、Blue-Moon CMD 等成对
任务仍使用任务专用的 paired loader。

不带参数启动的交互式 CLI 是配置编辑器和关键词查询工具。`task` 创建的输入文件
使用与 API 相同的运行时默认值；科学模型、数据和任务参数仍需用户根据实际研究任务填写，
然后再执行 `run`。

如果不带任何参数运行，则进入交互式命令行界面：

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
请输入以下内容。输入 "help" 显示所有命令。
 
>>> help
help      : 显示本帮助信息。

exit      : 退出 CLI 程序，也可按 Ctrl+C 退出。

verbose   : 重新设置日志详细程度。可选值：'FATAL', 'ERROR', 'WARNING', 'INFO', 'DEBUG', 'NOTSET'

logto     : 用法: logto `logger`  - 重新设置日志输出的位置。如果为 None，日志将打印到 stdout。

show      : 用法: `show [-v]`  - 显示当前输入文件路径。使用 `-v` 将完整打印输入文件内容。

edit      : 用法: `edit [path]`  - 编辑当前配置文件。若指定 [path]，则将当前文件切换到该路径。

task      : 用法: task `task_name` [current input file path]  - 创建或编辑某任务的配置。若不指定路径，默认使用 './task.inp'。
             可用 task_name: TRAIN, PREDICT, OPT, STRUCTURE_OPTIMIZATION, STRUC_OPT, DIMER, TS, VIB, VIBRATIONAL_ANALYSIS, NEB, CINEB, CI_NEB, MD, MOLECULAR_DYNAMICS, CMD, CONSTRAINED_MOLECULAR_DYNAMICS, CONSTR_MD, MC, MONTE_CARLO

run       : 在 CLI 中启动一个任务。

>>> 
```

一些预置的输入文件模板可通过 `task` 选项调用，现有输入文件也可以通过 `edit` 选项的子 CLI 进行交互式查询和修改。

### 输入文件模板

输入文件采用 YAML 格式。以下是一个完整的模板，包含所有支持的任务。以 `###` 开头的变量是仅在使用 BUCToolkit 作为可执行程序时需要的额外参数，以 `#` 开头的是普通注释。

```yaml
# 输入文件模板

# 全局配置
###TASK: !!str MD          # 任务名称。可选：'OPT', 'TS', 'VIB', 'NEB', 'MD', 'CMD', 'MC', 'TRAIN', 'PREDICT'
START: !!int 0          # 0: 从头开始；1: 从 LOAD_CHK_FILE_PATH 加载检查点继续；2: 仅加载模型参数/权值
VERBOSE: !!int 1        # 日志输出的详细程度
DEVICE: !!str cpu       # 任务运行的设备
BATCH_SIZE: !!int 1     # 计算时输入数据的批大小
N_BATCH_BLOCK: !!int -1  # 单次模型评估块的最大结构数；<= 0 关闭分块
SPLITTER: !!str auto     # 自定义 wrapper 的 func 分块器：auto、regular、pyg 或 custom
GRAD_SPLITTER: !!str auto  # 自定义 wrapper 的 grad 分块器：auto、regular、pyg 或 custom
###SPLITTER_FILE: null   # 自定义 func 分块器源码文件；仅用于 SPLITTER=custom
###SPLITTER_NAME: null   # 自定义 func 分块器名称；仅用于 SPLITTER=custom
###GRAD_SPLITTER_FILE: null  # 自定义 grad 分块器源码文件；仅用于 GRAD_SPLITTER=custom
###GRAD_SPLITTER_NAME: null  # 自定义 grad 分块器名称；仅用于 GRAD_SPLITTER=custom

# I/O 配置
LOAD_CHK_FILE_PATH: !!str your/model/checkpoint/file/path
OUTPUT_ROOT: !!str ./output
OUTPUT_POSTFIX: !!str your_logfile_suffix
# 可选覆盖项：OUTPUT_PATH、PREDICTIONS_SAVE_FILE、TRAIN.CHK_SAVE_PATH
STRICT_LOAD: !!bool true  # 是否严格加载模型参数
REDIRECT: !!bool true    # 是否将训练日志重定向到 OUTPUT_PATH，还是直接打印到屏幕
SAVE_PREDICTIONS: !!bool true  # 仅用于预测。是否将预测结果输出到转储文件
###DATA_TYPE: !!str BS  # 可选值：'POSCAR', 'OUTCAR', 'CIF', 'ASE_TRAJ', 'BS', 'OPT', 'MD', 'MC'。BS 是 Structures().save(...) 保存的内置结构格式

###DATA_PATH: !!str /your/data/path # 用于计算的数据路径；如果是训练，将被视为训练集
###DATA_NAME_SELECTOR: !!str ".*$"  # 用于选择数据名称的正则表达式，仅加载匹配的名称
###FSDATA_PATH: !!str your/final/state/data/path  # 用于需要初态和终态的计算，如 CI‑NEB
###FSDATA_READER_KWARGS: {}     # 仅用于 FSDATA_PATH 的结构读取器关键字参数
###IMAGES_DATA_PATH_LIST: !!null null  # CMD 的 batch 路径列表；每个 entry 是一个镜像集/batch；与 FSDATA_PATH 互斥
###IMAGES_DATA_READER_KWARGS: {}       # 每个 IMAGES_DATA_PATH_LIST entry 的结构读取器关键字参数
###IMAGES_WEIGHTS: !!null null         # 平铺权重复用于所有 batch，或嵌套列表每个 batch 一组
###DISPDATA_PATH: !!str your/displacement/data/path  # 用于需要初始方向猜测的计算，如 DIMER/KRYLOV/KRYDYN 过渡态搜索
###DISP_DATA_READER_KWARGS: {}  # 仅用于 DISPDATA_PATH 的结构读取器关键字参数
###VAL_SET_PATH: !!str your/validation/set/path  # 训练时需要的验证集路径
###VAL_SPLIT_RATIO: !!float 0.1  # 验证集占总数据集的比例；若指定了 VAL_SET_PATH，此参数被忽略
###DATA_READER_KWARGS: {}      # 用于 DATA_PATH 和 VAL_SET_PATH 的结构读取器关键字参数
###DATA_LOADER_KWARGS: {}      # API DataLoader 的关键字参数
###IS_SHUFFLE: !!bool false    # 计算前是否随机打乱数据集

# 训练配置
TRAIN:
  # 轮次和验证集
  EPOCH: !!int 10
  SAVE_CHK: !!bool true  # 训练过程中是否保存检查点
  CHK_SAVE_PATH: !!str your/model/checkpoint/file/path/to/save  # 检查点保存路径
  CHK_SAVE_POSTFIX: !!str your_saved_chk_file_suffix  # 检查点文件后缀
  VAL_BATCH_SIZE: !!int 20  # 验证时的批大小，默认与 BATCH_SIZE 相同
  VAL_PER_STEP: !!int 100   # 每 VAL_PER_STEP 步验证一次。步数 = BATCH_SIZE * ACCUMULATE_STEP
  VAL_IF_TRN_LOSS_BELOW: !!float 1.e5  # 仅当训练损失低于该值时进行验证
  ACCUMULATE_STEP: !!int 12  # 梯度累积步数
  # 损失函数配置
  LOSS: !!str Energy_Loss  # 可选：'MSE'（nn.MSELoss）、'MAE'（nn.L1Loss）、'Hubber'（nn.HuberLoss）、'CrossEntropy'（nn.CrossEntropyLoss）、'Energy_Force_Loss'、'Energy_Loss'
  LOSS_CONFIG:             # 损失函数的其他参数
    loss_E: !!str SmoothMAE

  METRICS:  # 评价指标元组，可选：E_MAE, F_MAE, F_MaxE, E_R2, MSE, MAE, R2, RMSE。F_MaxE 是力的最大绝对误差
    - !!str E_MAE
    - !!str E_R2
  METRICS_CONFIG: {}  # 评价指标的其他参数
  #  - F_MaxE  # 示例

  # 优化器配置
  OPTIM: !!str AdamW  # 模型优化器。可选值：'Adam', 'SGD', 'AdamW', 'Adadelta', 'Adagrad', 'ASGD', 'Adamax', 'FIRE'
  OPTIM_CONFIG:       # 优化器参数
    lr: !!float 2.e-4
    # ...
  LAYERWISE_OPTIM_CONFIG: # 支持正则表达式选择层并设置学习率
    'force_block.*': { 'lr': 5.e-4 }
    'energy_block.*': { 'lr': 2.e-4 }
    '.*_bias_layer.*': { 'lr': 2.e-4 }

  GRAD_CLIP: !!bool true  # 是否开启梯度裁剪
  GRAD_CLIP_MAX_NORM: !!float 10.  # 梯度裁剪的最大范数
  GRAD_CLIP_CONFIG: {}    # 传递给 `nn.utils.clip_grad_norm_` 的其他参数
  LR_SCHEDULER: !!str None  # 学习率调度器。可选值：'StepLR', 'ExponentialLR', 'ChainedScheduler', 'ConstantLR', 'LambdaLR', 'LinearLR', 'CosineAnnealingWarmRestarts', 'CyclicLR', 'MultiStepLR', 'CosineAnnealingLR', 'None'
  LR_SCHEDULER_CONFIG: {} # 上述调度器的参数
  EMA: !!bool false       # 是否启用指数移动平均（EMA）
  EMA_DECAY: !!float 0.999  # EMA 衰减率

# 结构弛豫（优化）
RELAXATION:
  ALGO: !!str 'FIRE'  # 算法选项：CG, BFGS, FIRE
  ITER_SCHEME: !!str 'PR+'  # 仅当 ALGO=CG 时有效，选项：'PR+', 'FR', 'SD'
  E_THRES: !!float 1.e4  # 能量差阈值
  F_THRES: !!float 0.05  # 最大力阈值
  MAXITER: !!int 300     # 最大迭代次数
  STEPLENGTH: !!float 0.5  # 初始步长
  USE_BB: !!bool true    # 是否使用 Barzilai‑Borwein I 步长作为初始步长
  LINESEARCH: !!str 'B'  # 'Backtrack'（Armijo 条件）、'Wolfe'（弱 Wolfe 条件，M‑T 算法）、'Exact'（精确线搜索）
  LINESEARCH_MAXITER: !!int 8  # 每次外迭代中线搜索的最大迭代次数
  LINESEARCH_THRES: !!float 0.02  # 仅当 LINESEARCH = 'exact' 时有效，精确线搜索阈值
  LINESEARCH_FACTOR: !!float 0.5  # "Backtrack" 时的收缩因子
  REQUIRE_GRAD: !!bool False  # 是否在计算过程中启用自动梯度
  DUMP_QUANTITIES: null  # null 使用引擎默认值 (Energy, X, Force)
  LOG_QUANTITIES: null   # null 使用引擎默认值 (Energy, E_diff, F_eps, X, X_grad)

# 过渡态搜索
TRANSITION_STATE:
  ALGO: !!str DIMER  # 选项：DIMER（改进 Dimer）、KRYLOV（KrylovNewton）、KRYDYN（KrylovDynamics）
  X_DIFF_ATTR: !!str x_dimer  # 用于初始化方向猜测的数据属性；缺失时使用随机方向
  # DIMER、KRYLOV、KRYDYN 共用
  E_THRES: !!float 1.e-4    # 能量差阈值（DIMER 默认值；KRYLOV/KRYDYN 默认值为 1.e-3）
  TORQ_THRES: !!float 1.e-2  # 扭矩阈值，即特征向量残差
  F_THRES: !!float 5.e-2    # 最大力阈值
  MAXITER_TRANS: !!int 300  # 平移步最大迭代次数
  DX: !!float 1.e-2         # 有限差分计算 Hessian‑向量积的步长
  HVP_ALGO: !!str forward   # 有限差分 Hessian-向量积方案，可选 center 或 forward
  DUMP_QUANTITIES: null  # null 使用引擎默认值 (Energy, X, Force)
  LOG_QUANTITIES: null   # null 使用引擎默认值 (Energy, E_diff, F_eps, X, X_grad)
  REQUIRE_GRAD: !!bool False  # 是否在计算过程中启用自动梯度
  # 仅 DIMER
  CURVATURE_THRES: !!float -0.1  # 旋转收敛的曲率阈值
  MAXITER_ROT: !!int 10      # 旋转步最大迭代次数
  MAX_STEPLENGTH: !!float 0.5  # 步长限制
  # 仅 KRYLOV 和 KRYDYN
  EIGEN_THRES: !!float 1.e-2  # 特征求解器的残差阈值
  MAXITER_EIG: !!int 10       # 特征求解器最大迭代次数；必须大于 MORSE_INDEX
  STEPLENGTH: !!float 0.5     # 初始平移步长（KRYDYN 亦用作初始时间步长）
  MORSE_INDEX: !!int 1        # 需要跟踪的不稳定模式数
  NEG_SPECTRA_CUTOFF: !!float 1.e-2  # 负谱模式截断阈值
  POS_SPECTRA_CUTOFF: !!float 1.e-2  # 正谱模式截断阈值

# 振动分析（简谐近似）
VIBRATION:
  METHOD: !!str 'EnergyDiff'  # EnergyDiff / GradDiff / Autograd
  BLOCK_SIZE: !!int 1    # 张量/向量并行化的块大小
  DELTA: !!float 1e-2    # 有限差分计算 Hessian‑向量积的步长
  SAVE_HESSIAN: !!bool false  # 随频率和简正模式一同保存 Hessian

# NEB 过渡态
NEB:
  ALGO: !!str 'CI-NEB'   # 选项：CI-NEB
  N_IMAGES: !!int 7      # CI-NEB 的中间镜像数；镜像集共 N_IMAGES + 2 个结构
  SPRING_CONST: 5.0      # NEB 弹簧常数
  OPTIMIZER: !!str FIRE  # CI‑NEB 优化器，目前仅支持 FIRE
  #OPTIMIZER_CONFIGS: 可选，优化器的其他参数
  STEPLENGTH: !!float 0.2     # 参见 `RELAXATION` 中的参数说明
  E_THRESHOLD: !!float 1.e-3  # 同上
  F_THRESHOLD: !!float 0.05   # 同上
  MAXITER: !!int 20           # 同上
  REQUIRE_GRAD: !!bool False  # 同上
  DUMP_QUANTITIES: null  # null 使用引擎默认值 (Energy, X, Force)
  LOG_QUANTITIES: null   # null 使用引擎默认值 (Energy, E_diff, F_eps, X, X_grad)

# 分子动力学
MD:
  ENSEMBLE: !!str NVT     # MD 系综，可选：NVE, NVT
  THERMOSTAT: !!str CSVR  # 仅当 ENSEMBLE=NVT 时有效，可选：'Langevin', 'VR', 'Nose‑Hoover', 'CSVR'
  THERMOSTAT_CONFIG:      # 热浴参数
    DAMPING_COEFF: !!float 0.01  # Langevin 热浴的阻尼系数，单位：fs⁻¹
    TIME_CONST: !!float 120      # CSVR 热浴的时间常数，单位：fs
  TIME_STEP: !!float 1  # MD 时间步长，单位：fs
  MAX_STEP: !!int 100  # 总时间（fs）= TIME_STEP * MAX_STEP
  T_INIT: !!float 298.15  # 初始温度（K）。对于 NVE 系综，仅用于按玻尔兹曼分布生成随机初始速度
  OUTPUT_COORDS_PER_STEP: !!int 1  # 控制输出原子坐标的频率。若 verbose=3，还会输出原子速度
  DUMP_QUANTITIES: null     # 写入轨迹的量；null 使用引擎默认值（MD: Energy, X, V, Force；CMD 另含 Fc 及启用的 Fixman G/w）
  LOG_QUANTITIES: null      # 由 logger 打印的量；null 使用引擎默认值
  MOVE_TO_CENTER_FREQ: !!int 20   # 每多少步将原子平移到质心并将整体速度置零
  # 以下设置仅对 Constrained MD 生效  <<<
  CONSTR_MD_SCHEME: !!str BLUE_MOON  # 仅 CMD：BLUE_MOON 或 SLOW_GROWTH. 对SLOW_GROWTH, 若不设置约束值函数, 则为普通约束MD.
  N_IMAGES: !!int 3         # 由镜像生成器消费的镜像数；SLOW_GROWTH 并行副本数。IMAGES_DATA_PATH_LIST 存在时忽略
  IMAGE_INTERP_METHOD: !!str gaussian_legendre  # BLUE_MOON 布点方式：linear、gaussian_legendre、gauss_hermite、gauss_laguerre、lobatto、chebyshev
  CONSTR_THRESHOLD: !!float 1.e-5  # 约束收敛限, 单位与具体约束的广义坐标相同.
  REQUIRE_FIXMAN: !!str auto  # `auto` 意为 `BLUE_MOON` 设为 True, `SLOW_GROWTH` 设为False. 可手动设置 True/False.
  # 可选：约束
  CONSTRAINTS_FILE: !!str ./constraints.py  # 约束函数的文件路径，函数应接收 torch.Tensor 并支持自动梯度
  CONSTRAINTS_FUNC: !!str func              # CONSTRAINTS_FILE 中具体的函数名称
  CONSTRAINTS_VAL_FUNC: null                # 可选的时间约束目标 constr_val(t) 或 constr_val(t, c0)，从 CONSTRAINTS_FILE 加载；null 默认固定为初始构型的约束函数值
  REQUIRE_GRAD: !!bool False  # 同上

# 蒙特卡洛
MC:
  TYPE: !!str Metropolis  # 目前仅支持 Metropolis
  ITER_SCHEME: !!str 'Gaussian'  # 扰动原子的分布：'Gaussian', 'Cauchy', 'Uniform'
  COORDINATE_UPDATE_PARAM: !!float 0.2  # 控制原子移动的参数：高斯分布的标准差，均匀分布的半区间长度，柯西分布的半峰全宽
  MAXITER: !!int 10000
  T_INIT: !!float 298.15    # 初始温度
  T_SCHEME: !!str constant  # 温度变化方式：'constant', 'linear', 'exponential', 'log', 'fast'。详见类 `BatchMC.MetropolisMC.MMC`
  T_UPDATE_FREQ: !!int 1    # 每隔多少步更新一次温度
  T_SCHEME_PARAM: !!float 0.  # 温度更新控制参数，详见 `BatchMC.MetropolisMC.MMC`
  OUTPUT_COORDS_PER_STEP: !!int 1  # 同 MD 中说明
  MOVE_TO_CENTER_FREQ: !!int 20    # 同 MD 中说明
  DUMP_QUANTITIES: null  # null 使用引擎默认值 (Energy, X)
  LOG_QUANTITIES: null   # null 使用引擎默认值 (Energy, delta_E, is_accept, temperature, X)

# 模型配置
MODEL_TYPE: !!str pyg  # pyg、pyg_multi、mace、vasp 或 custom
###MODEL_FILE: !!str your/model/file/path/template_model.py  # torch 模型文件路径
MODEL_NAME: !!str YourModel   # MODEL_FILE 中具体的模型类名
MODEL_CONFIG:   # 模型超参数，将传递给 `YourModel.__init__(**MODEL_CONFIG)`
  hyperparameter1: xxx
  hyperparameter2: xxx
  # ...
MODEL_WRAPPER_CONFIG: {}  # 传给所选模型 wrapper 的参数
###MODEL_WRAPPER_FILE: null  # 自定义 wrapper 文件；仅用于 MODEL_TYPE=custom
###MODEL_WRAPPER_NAME: null  # 自定义 wrapper 名称；仅用于 MODEL_TYPE=custom
```

### 后处理

BUCToolkit 任务输出包括一个文本日志文件和一个二进制数据库文件。

#### 日志文件

对于 API 或可执行程序，通过设置 `REDIRECT: true` 以及 `OUTPUT_PATH` 和 `OUTPUT_POSTFIX` 来输出日志文件，内容详细程度由 `VERBOSE` 控制。若 `REDIRECT` 为 `false`，输出将打印到 `sys.stdout`。

底层函数通过日志系统控制，详见`BUCToolkit/Bases/BaseMotion.py`中的`BaseIO`类。

由于字符串处理开销较大，**不建议使用高详细程度的日志输出**。
所有信息均已包含在二进制数据库文件中，因此完全可以将详细程度设为 0（关闭日志）。

#### 二进制数据库

这是一种专门设计的二进制格式，用于高效转储数组。支持内存映射（memory‑mapping）读写。具体格式见类 `ArrayDumper`（位于 `BUCToolkit/BatchStructure/StructureIO.py`）。

要控制二进制文件输出，可在输入文件中设置 `SAVE_PREDICTIONS: true` 以及 `PREDICTIONS_SAVE_FILE`。对于底层函数，对应的参数为 `output_file`。

对于结构优化、分子动力学和蒙特卡洛模拟输出的二进制文件，可以在终端中按如下方式进行加载和转换：

```shell
buctoolkit -c `$input_type` `$input_path` `$output_type` `$output_path`
# `$input_type` 可以是 "bs", "md", "mc", "opt", "outcar", "poscar", "cif", "ase_traj" 之一
# `$output_type` 可以是 "poscar", "cif", "xyz", "bs" 之一
```

该命令会将 `$input_path` 下所有假定格式为 `$input_type` 的文件转换为 `$output_path` 中格式为 `$output_type` 的文件。

输出目标不会被静默覆盖。非空的 `OUTPUT_ROOT`、已有的
`PREDICTIONS_SAVE_FILE` 或 `-o` 指定的输出文件，都会先移动到带时间戳的
`.bakYYYYMMDD_HHMMSS` 路径，再创建新输出。转换目标会以相同后缀整体备份。
同一秒内发生重名时依次追加 `_1`、`_2`。类型不符的文件、目录或符号链接会被拒绝。

从 `BatchStructures` 或 ASE 结构为现有 API loader 组装输入时，可以使用
`CreateLoadableData`。它提供普通 PyG、成对 PyG、MACE、成对 MACE 以及外部进程
loader 所需映射的便捷方法，但不引入新的数据协议。

如需更精细的控制，可使用以下 Python 脚本：

```python
import BUCToolkit as bt
from BUCToolkit.io import read_opt_structures, read_md_traj, read_mc_traj

# 读取结构优化输出
bs1: bt.Structures = read_opt_structures('your_opt_output', indices=-1)

# 读取 MD 输出
bs2: bt.Structures = read_md_traj("your_md_output", indices=-1)

# 读取 MC 输出
bs3: bt.Structures = read_mc_traj("your_mc_output", indices=-1)

# bt.Structures 是管理批次结构的类。上述 read_* 方法将输出信息转换为此格式，之后可转换为其他文本文件：
bs1.write2text(output_path='./a/directory', indices=None, file_format='POSCAR')

# 或者转储到另一个二进制文件：
bs2.save('./a/directory')

# 或者直接用于其他计算：
from BUCToolkit.Preprocessing.preprocessing import CreatePygData, CreateASE, CreateDglData

atoms = CreateASE().feat2ase(bs3)
data = CreatePygData().feat2data_list(bs3)
graph = CreateDglData().feat2graph_list(bs3)
```

其中，参数 `indices` 用于指定读取或写入的部分，而非所有文件。

## 环境变量

BUCToolkit 读取以下环境变量，全部可选。`BUCTOOLKIT_MPI_BACKEND` 与 `BUCTOOLKIT_WORKER_TASK` 家族在导入时归一化：空值视为"未设置"，配置错误在每个 rank 上响亮报错；其余变量由各自的消费方原样读取。

### BUCToolkit 配置

| 变量 | 默认值 | 读取方 | 含义 |
|---|---|---|---|
| `BT_FLOAT_TYPE` | `float32` | `BaseMotion`、`BaseConstraints`、`_BaseMD`、`NVT`、`_BaseMC`、`_BaseOpt`（导入时） | 浮点精度类型（`float32` / `float64`） |
| `BUCTOOLKIT_KERNEL_BLOCKSIZE` | `auto` | `BatchMD/fused_ops` | 融合核的块大小 |
| `BUCTOOLKIT_MPI_BACKEND` | `gloo` | `mpi_init`（唯一的后端配置入口） | 内置 MPI 后端关键字。自定义后端不在此配置：实现 `BaseMPI` 并将实例作为 `comm` 注入（API 模式）。 |
| `BUCTOOLKIT_WORKER_TASK` | （未设置） | `WorkerTasks` 包（导入时） | 内置 worker 任务关键字（`scalable_model_eval`）；与 `_FILE`/`_NAME` 对互斥 |
| `BUCTOOLKIT_WORKER_TASK_FILE` + `BUCTOOLKIT_WORKER_TASK_NAME` | （未设置） | `WorkerTasks` 包（导入时） | 自定义 worker 任务：Python 文件路径与类名，按用户自定义加载器惯例载入；两者必须同时提供 |

## 功能特性

BUCToolkit 实现了高度优化的 PyTorch 代码，
采用了包括算子融合、CUDA Graph 回放、基于 CUDA 流的异步转储/日志记录流水线，以及原地内存计算等手段。

### 灵活的函数接口

主要底层函数采用灵活的 SciPy 风格接口，如下所示（另请参见[使用底层函数](#使用底层函数)）：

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

其中，`X` 是要更新的目标变量（例如分子动力学或结构优化中的原子位置），
`func_args` 和 `func_kwargs` 是传递给 `func` 的其他必要参数。
因此，任何能够封装为 `func(X, *args, **kwargs)` 形式的函数都是有效的。
例如，用户可以编写一个函数，其内部提交第一性原理计算（如 VASP、Gaussian等），
并将计算结果（能量和力）转换为 torch.Tensor 格式返回，然后 BUCToolkit 就可以正常使用这些输入。

`grad_func` 的设计类似。参数 `is_grad_func_contain_y` 控制两种梯度计算方式：
- 当 `is_grad_func_contain_y = True` 时，采用自动梯度格式，内部实际调用 
`grad_func(X, y, *grad_func_args, **grad_func_kwargs)`（注意：用户无需手动将 `y` 放入 `grad_func_args`）。
- 当 `is_grad_func_contain_y = False` 时，使用 `grad_func(X, *grad_func_args, **grad_func_kwargs)` 接口。

最后，`require_grad` 控制 PyTorch 的梯度上下文。当 `require_grad = False` 时，
`func` 和 `grad_func` 的计算在 `torch.no_grad` 上下文下进行，以降低内存开销；
否则，将显式通过 `torch.enable_grad` 开启梯度计算上下文。

#### 函数协议与模型适配器

底层算法依赖 `func` / `grad_func` 协议，而不依赖某一种特定的模型类。
高级 API 和模型适配器提供了接入同一协议的便捷路径，用户也可以使用自定义函数直接调用底层引擎：

```text
高级 API / CLI -> 模型与数据设置 -> 模型适配器 --------+
                                                   |
PyG、VASP 及多设备模型 -> model_wrappers ------------+-> func / grad_func 协议
                                                   |             |
用户自定义函数与外部计算程序 --------------------------+             v
                                         BatchOptim / BatchMD / BatchMC
```

`BUCToolkit/model_wrappers/` 中的适配器将常见模型接口转换为基于坐标的能量和梯度调用。
例如，PyG 适配器负责更新图对象中的坐标、执行模型，并通过底层算法所需的协议提供能量和力。
适配层只负责提供便利；数值引擎本身不依赖深度学习模型或某一种特定的图框架，因而仍可独立使用。

对于支持官方 Python plugin 的新版 VASP，可以使用 `VASP_PluginModel`。
它在首次调用时于工作目录生成 `vasp_plugin.py`，通过 IPC 启动一个长期存活的 VASP
作业，并由 BUCToolkit 主进程继续驱动后续 `Energy`/`Grad` 请求。该 wrapper 直接返回
VASP `structure` plugin 提供的真实能量和力，不读取 OUTCAR，也不会创建逐步计算子目录。
使用前应在 INCAR 中启用 `PLUGINS/STRUCTURE = T`，并确保 VASP 的 Python plugin
支持已安装；传统 VASP 或不支持该 plugin 的环境仍使用 `VASP_Model`。

仅具有相同的 Python 调用签名并不代表满足完整协议。输入与输出还必须符合约定的张量形状、
数据类型、设备、能量/梯度语义和批次布局。特别是，规则与不规则批次必须遵循
[批量并行方案](#批量并行方案)中描述的布局；除非适配器完成了符号转换，否则 `grad_func`
应返回数学意义上的梯度，而不是物理意义上的力。由此，解析函数、机器学习势函数和外部电子结构
计算程序可以复用同一组经过优化的底层算法。

对于 Python 包调用者，`BUCToolkit.utils.function_utils.make_block_wrapper` 使用两个
分块器实例包装普通 wrapper：一个组装 func/Energy 输出，另一个组装 Grad 输出。
PyG wrapper 和 y 依赖 Grad 契约使用成对子类，在同一块循环中评估 Energy 和 Grad，
并缓存整批梯度；通用 wrapper 使用独立子类，Energy 和 Grad 分别接收自己的 args 和 kwargs。
`is_grad_func_contain_y` 要求 Energy 和 Grad 使用相同调用参数；高级 API 集成固定传入 `False`。
分块器类提供 `_SPLITTER_TYPE`、`cut(...)`、
`push(output)`、`is_output_completed`、`take_output(dim=0)` 和 `reset()`。`cut` 返回 `(block_x, block_args, block_kwargs)` 三元组并准备输出列表；
`push` 收集每个块输出；列表完整后由 `take_output` 一次性拼接输出，`reset` 在评估失败后恢复初始状态。
`make_block_wrapper` 在构造时检查 wrapper 的 `_WRAPPER_TYPE` 与分块器的
`_SPLITTER_TYPE` 是否匹配，然后创建独立的 energy/grad 分块器实例。`PygSplitter` 按图的
`batch`/`ptr` 原子分组切分扁平化后的 `X`，blocked wrapper 再将组装后的梯度恢复为调用方的
`X` 形状。`get_splitter(name, file_path=None)` 在 `file_path`
为 `None` 时返回预设分块器类，否则从文件加载指定名称的类。自定义 wrapper 声明 `_WRAPPER_TYPE`，自定义分块器类声明匹配的
`_SPLITTER_TYPE`。

### 高度可定制的算法

所有方法/算法均采用面向对象的模块化设计。它们拥有 `_Base*` 抽象基类，实现了高度优化的主循环流程，
并在子类中通过覆写 `self.initialize*(...)`、`self._update*(...)` 等方法进行特化。
所有输入数据和状态都通过显式方式传递。因此，用户只需重写这些多态方法，就可以开发和实现任意自定义的新算法，而无需修改主循环过程。

### 批量并行方案

大多数功能（如结构优化、过渡态搜索、分子动力学、蒙特卡洛模拟）
均支持**规则批次样本**（原子数相同的样本堆叠）和**不规则批次样本**（原子数不同的样本拼接）的并行计算。

输入张量（原子坐标、力、固定掩码等）应为三维张量。
- 对于规则批次，形状为 **(batch_size, n_atom, n_dim)**，其中 `n_dim` 通常为 3。
- 对于不规则批次，形状为 **(1, $\sum_i$ n_atom $_i$ , n_dim)**，其中 $i$ 是样本索引。
用户需要额外提供 `batch_scatter` 变量，记录每个样本的原子数。
例如，`batch_indices = [64, 56, 72, 83, 102]` 表示各样本分别有 64、56、72、83、102 个原子，
此时原子坐标张量的形状应为 `(1, 377, 3)`。

对于结构优化和过渡态搜索，BUCToolkit 采用**动态样本**方法：
通过维护收敛掩码，在进入下一次迭代前动态移除批次中已收敛的样本，并利用 `indexed_select` / `indexed_copy_` 函数进行处理。
这能显著减少对已收敛样本的重复计算浪费，降低昂贵的函数评估次数。

### 基于自动微分的强大约束求解器
基于PyTorch的自动微分技术，BUCToolkit 实现了一个非常强大的约束求解器，可用于约束动力学和结构优化等任务。
其中，***任何PyTorch支持的可微分函数*** *S* 都能用于如下形式的约束：

$$
S(X) = q(t)
$$

其中***X***为（批量的）原子坐标，*q*是约束目标值，*t*是累计的模拟时间。对不含时约束，*q*是一个简单常数。

例如，约束函数可定义如下：
```python
import torch as th

def constr_func(X):
    y = list()
    # X: shape(N, D), 注意批处理维度（第一维）在这里定义约束函数时不被考虑。计算时将自动作用。
    ################
    # 约束函数 1     #
    ################
    # 固定原子对 (2, 4), (3, 7), (5, 8) 的键长为 `constr_val[:3]` 的值
    y.append(th.linalg.norm(X[[2, 3, 5]] - X[[4, 7, 8]], dim=-1))

    ################
    # 约束函数 2     #
    ################
    # 固定键角 atom7-atom5-atom8 和 atom11-atom9-atom12 为 `constr_val[3:5]` 的值
    x1 = X[[5, 9]]
    x2 = X[[7, 11]]
    x3 = X[[8, 12]]
    y.append(
        (
            th.sum((x2 - x1) * (x3 - x1))
        ) / (th.linalg.norm(x2 - x1) * th.linalg.norm(x3 - x1) + 1.e-20)
    )
    
    ################
    # 约束函数 3     #
    ################
    # 固定原子14和18的广义配位数为 `constr_val[5:7]` 的值
    r0 = 1.5; sigma = 0.2
    # pairwise distance: (2, 1, D) - (1, N, D) -norm-> (2, N)
    r_ij = th.linalg.norm(X[[14, 18]].unsqueeze(1) - X.unsqueeze(0), dim=-1)
    s_i = th.sum(0.5 * (1 + th.erf( (r_ij - r0) / sigma )), dim=-1)
    y.append(s_i)
    
    ################
    # 约束函数 4     #
    ################
    # 固定所有键长的标准差为 `constr_val[7:8]` 的值
    R_ij = th.linalg.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1)
    R_std = th.std(R_ij, unbiased=True).unsqueeze(0)
    y.append(R_std)
    
    ###############################
    # 拼接所有约束                  #
    ###############################
    z = th.cat(y)
    
    return z

# 执行约束动力学
import BUCToolkit as bt

DEVICE = 'cuda:0'  # or cpu

runner = bt.BatchMD.ConstrNVT(
  time_step=1.,
  max_step=10000,
  thermostat='CSVR',
  thermostat_config={'time_const': 100.},
  constr_func=constr_func,
  constr_val=th.full((7, ), 1.5, device=DEVICE),  # 用作示例, 所有约束目标值都设为 1.5
  constr_threshold=1.e-5,
  T_init=298.15,
  output_file='/your/dumped/file',
  output_structures_per_step=20,
  device=DEVICE,
  verbose=0
)
# `constr_val` 可以是 `constr_val(t)` 或 `constr_val(t, c0)` 以表示时变约束；
# `c0` 是本次初始化中 `constr_func(X_init)` 的结果。

runner.run(...)   # 见 `作为 Python 包使用` 一节

```
所有约束函数都通过对质量加权约束雅可比矩阵（形状：`(n_constraint, n_atom * n_dim)`）做薄 QR 分解来并行求解，
而不是逐约束串行循环迭代。对每个样本，将坐标展平为 `x`，约束写为 `S(x) = q(t)`，并记 `J = dS/dx`。

* 对（余）切丛上的向量（如速度、梯度），通过**切空间投影**来保持约束：

$$
M^{-1/2} J^T = Q R, \qquad
P = I - M^{-1/2} Q Q^T M^{1/2}, \qquad
v = P \tilde{v},
$$

其中 `Q^T Q = I`，故 `J P v = 0`。当约束目标随时间变化时，流形本身在移动，
投影速度还需要叠加法向分量：

$$
v = P \tilde{v} + M^{-1/2} Q R^{-T} \dot{q}(t), \qquad J v = \dot{q}(t).
$$

* 对约束流形上的点（如原子坐标），通过**固定参考法空间基的牛顿迭代**进行拉回映射。
设 `X_ref` 为参考构型，`t*` 为本次约束的时间。由基

$$
M^{-1/2} J(X_{\mathrm{ref}})^T = Q_{\mathrm{ref}} R_{\mathrm{ref}},
\qquad B = M^{-1/2} Q_{\mathrm{ref}},
$$

将修正限制在仿射集以确保约束力正交于速度

$$
X(\mu) = \tilde{X} + B \mu, \qquad S(X(\mu)) = q(t_*)
$$

未知量只有 `n_constraint` 维乘子 `mu`。对该降维方程的牛顿迭代为

$$
A^{(k)} = J(X^{(k)}) B, \qquad r^{(k)} = S(X^{(k)}) - q(t_*), \qquad
\mu^{(k+1)} = \mu^{(k)} - \alpha_k \left( A^{(k)} \right)^{-1} r^{(k)},
$$

初值取 `mu = 0`。`'newton'` 取 `alpha_k = 1`，`'damped'` 则通过回溯减小 `alpha_k`，
直到最大绝对残差下降。当 `J(X*) B` 非奇异且初值足够接近时，
对光滑约束牛顿法具有局部二次收敛速度。修正量 `dX = B mu` 在质量度量下与参考构型的
切空间正交，即对任意满足 `J(X_ref) u = 0` 的 `u` 都有 `u^T M dX = 0`；它所代表的约束力

$$
F_c \propto M\, dX = J(X_{\mathrm{ref}})^T R_{\mathrm{ref}}^{-1} \mu
$$

在欧氏意义下沿流形法向，故对任意满足 `J v = 0` 的速度都有 `F_c · v = 0`：
约束力不做功，该步保持能量守恒。

#### 约束测地线（Christoffel）求解器

除交替使用投影与拉回映射外，也可以直接积分约束流形的测地线方程：

$$
\frac{dV}{dt} = -\Gamma(V, V) + M^{-1} F_{\mathrm{tan}},
\qquad
\Gamma(V, V) = M^{-1/2} Q R^{-T} \left[ (V \cdot \nabla) J \right] V,
$$

其中 `F_tan` 为切空间投影后的物理力，`(V · ∇)J` 是约束雅可比沿速度的方向导数，
通过批量 Hessian-向量积求得。运动方程用隐式中点格式离散，并用 Woodbury 恒等式
把 `n_atom * n_dim` 阶牛顿矩阵的求解降为 `n_constraint` 阶小块的求解，
使分解代价随约束数而非 `3 N_atom` 增长。速度更新施加松弛因子 `omega <= 1`。

该求解器以独立入口 `BaseConstr.christoffel_solver` 提供。

注意：复杂约束函数的自动微分求解可能计算代价较高。

## 联系我们

如有任何问题，请联系 **buctoolkit@163.com**。

如需报告 Bug 或建议新功能，请使用 [GitHub Issues](https://github.com/TrinitroCat/BUCToolkit/issues)。

## 许可证

BUCToolkit 的代码在 **[MIT 许可证](https://github.com/TrinitroCat/BUCToolkit/blob/main/LICENSE)** 下发布和分发。
