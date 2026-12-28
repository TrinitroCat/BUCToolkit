# BUCToolkit 参数手册

本页是 README 的参数参考补充，集中说明输入文件字段、公开的高级 API
以及主要 low-level 模拟和优化类。更细的实现行为仍以源码和 docstring
为准。

完整工作流程见[中文示例](examples-zh.md)。每组参数会链接到使用该参数的
具体示例。

## 约定

BUCToolkit 不自动进行单位换算。通常使用 Angstrom（长度）、eV（能量）、
amu（质量）、fs（时间）和 K（温度）。模型的 `func(X, ...)` 返回能量，
`grad_func(X, ...)` 返回数学意义上的能量梯度；除非模型 adapter 已做转换，
物理力等于负梯度。

正规 batch 的坐标形状为 `(batch_size, n_atom, 3)`。不规则 batch 将坐标拼为
`(1, sum(n_atom), 3)`，并用 `batch_indices=(n_1, ..., n_N)` 描述每个结构的
原子数。

## YAML 输入参数

CLI 使用 `buctoolkit -i input.yml` 或 `buctoolkit input.yml` 读取 YAML。标注了任务的字段只在对应任务
中生效。YAML 内部的相对路径相对于输入文件所在目录解析。

### 全局参数

| 参数 | 取值/类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `TASK` | `TRAIN`、`PREDICT`、`OPT`、`TS`、`VIB`、`NEB`、`MD`、`CMD`、`MC` | CLI 必需 | 选择高级任务。[CLI 任务示例](examples-zh.md#run-a-task-from-yaml) |
| `START` | `0`、`1`、`2`、`from_scratch`、`resume` | `0` | 从头开始、恢复 checkpoint，或只读取模型权重。[checkpoint 示例](examples-zh.md#configure-a-model-and-checkpoint) |
| `VERBOSE` | 非负整数 | `1` | 文本输出详细程度；`0` 静默，更高值会输出更多数组。[输出示例](examples-zh.md#read-and-convert-results) |
| `DEVICE` | Torch device 字符串 | `cpu` | 模型和计算所用设备。[API 设置](examples-zh.md#common-api-setup) |
| `BATCH_SIZE` | 正整数 | `1` | DataLoader 每批结构数；当前 CMD 要求为 `1`。[batch 形状](examples-zh.md#batch-layout) |
| `N_BATCH_BLOCK` | 整数 | `-1` | 单次内层模型评估块的最大结构数；非正值关闭分块。[模型分块评估](#模型分块评估) |

### I/O 与数据参数

| 参数 | 取值/类型 | 说明 |
| --- | --- | --- |
| `LOAD_CHK_FILE_PATH` | 路径 | `START` 为 `1` 或 `2` 时读取的 checkpoint。 |
| `OUTPUT_ROOT` | 路径 | 日志、结果和 checkpoint 的根目录，默认 `./output`。缺失时创建；非空的已有目录会移至带时间戳的 `.bak...` 备份目录。 |
| `OUTPUT_PATH` | 路径 | 旧版或显式日志目录；设置 `OUTPUT_ROOT` 时默认是 `OUTPUT_ROOT/logs`。 |
| `OUTPUT_POSTFIX` | 字符串 | 日志文件名后缀。 |
| `PREDICTIONS_SAVE_FILE` | 路径 | 开启保存时的二进制输出路径。 |
| `STRICT_LOAD` | 布尔值 | 传给 `load_state_dict`。 |
| `REDIRECT` | 布尔值 | 为真时写入 `OUTPUT_PATH`，否则打印到屏幕。 |
| `SAVE_PREDICTIONS` | 布尔值 | 是否将预测或轨迹写入 `PREDICTIONS_SAVE_FILE`。 |
| `DATA_TYPE` | `POSCAR`、`OUTCAR`、`CIF`、`ASE_TRAJ`、`BS`、`OPT`、`MD`、`MC` | CLI 输入格式；`BS` 是 BUCToolkit 内置结构格式。[数据读取](examples-zh.md#load-and-convert-structures) |
| `DATA_PATH` | 路径 | 初态或训练数据路径。 |
| `DATA_NAME_SELECTOR` | 正则表达式 | 按样本名筛选结构。 |
| `DATA_READER_KWARGS` | 映射 | 传给 `DATA_PATH` 和 `VAL_SET_PATH` 对应结构读取器的额外关键字参数；不会被其他数据路径继承。 |
| `FSDATA_PATH` | 路径 | NEB、Blue-Moon CMD 等成对任务的终态数据。[Blue-Moon CMD](examples-zh.md#blue-moon-cmd) |
| `FSDATA_READER_KWARGS` | 映射 | 仅传给 `FSDATA_PATH` 对应结构读取器的额外关键字参数。 |
| `IMAGES_DATA_PATH_LIST` | 路径列表 | 仅 CLI：CMD 的 batch 路径；每个 entry 是一个镜像集/batch，读取其中全部结构并合并。与 `FSDATA_PATH`/`FSDATA_READER_KWARGS` 互斥，并忽略 `N_IMAGES`。 |
| `IMAGES_DATA_READER_KWARGS` | 映射 | 仅 CLI：`IMAGES_DATA_PATH_LIST` 每项结构读取器的关键字参数。 |
| `IMAGES_WEIGHTS` | 列表 | 仅 CLI：平铺权重会复用于所有 batch；嵌套列表则为每个 batch 单独给一组。结构数与权重数不匹配的 batch 会警告并跳过。 |
| `DISPDATA_PATH` | 路径 | DIMER、KRYLOV、KRYDYN 过渡态搜索的初始位移/方向数据。 |
| `DISP_DATA_READER_KWARGS` | 映射 | 仅传给 `DISPDATA_PATH` 对应结构读取器的额外关键字参数。 |
| `VAL_SET_PATH` | 路径 | 训练时显式指定验证集。 |
| `VAL_SPLIT_RATIO` | `[0, 1)` 的浮点数 | 未指定 `VAL_SET_PATH` 时的验证集比例。 |
| `DATA_LOADER_KWARGS` | 映射 | 传给 API DataLoader 的额外关键字参数。旧输入仅有此字段而没有 `DATA_READER_KWARGS` 时，为兼容性也会传给 `DATA_PATH` 的结构读取器并发出弃用警告。 |
| `IS_SHUFFLE` | 布尔值 | 是否打乱非成对计算数据；成对任务和 CMD 使用确定顺序。 |

### `TRAIN`

| 参数 | 取值/类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `EPOCH` | 正整数 | `0` | 训练 epoch 数。[训练示例](examples-zh.md#train-a-model-with-the-api) |
| `SAVE_CHK` | 布尔值 | `false` | 是否保存 checkpoint。 |
| `CHK_SAVE_PATH` | 路径 | `OUTPUT_ROOT/chk` | checkpoint 目录。 |
| `CHK_SAVE_POSTFIX` | 字符串 | 空 | checkpoint 文件名后缀。 |
| `VAL_BATCH_SIZE` | 正整数 | `BATCH_SIZE` | 验证 batch 大小。 |
| `VAL_PER_STEP` | 正整数 | `10` | 验证频率。 |
| `VAL_IF_TRN_LOSS_BELOW` | 浮点数 | `inf` | 训练损失低于此值后才验证。 |
| `ACCUMULATE_STEP` | 正整数 | `1` | 梯度累积步数。 |
| `LOSS` | `MSE`、`MAE`、`Hubber`、`CrossEntropy`、`Energy_Force_Loss`、`Energy_Loss` | `Energy_Force_Loss` | 内置损失选择。 |
| `LOSS_CONFIG` | 映射 | `{}` | `loss_E`、`loss_F`、`coeff_E`、`coeff_F` 等损失选项。 |
| `METRICS` | 指标名称 | 实现默认值 | `E_MAE`、`F_MAE`、`F_MaxE`、`E_R2`、`MSE`、`MAE`、`R2`、`RMSE`。 |
| `METRICS_CONFIG` | 映射 | `{}` | 指标专用参数。 |
| `OPTIM` | Torch 优化器名称或 `FIRE` | `AdamW` | 模型参数优化器。 |
| `OPTIM_CONFIG` | 映射 | `{}` | 优化器参数，如 `lr`。 |
| `LAYERWISE_OPTIM_CONFIG` | 正则表达式到映射 | 无 | 按层设置优化器参数。 |
| `GRAD_CLIP` | 布尔值 | `false` | 是否裁剪梯度。 |
| `GRAD_CLIP_MAX_NORM` | 浮点数 | `100` | 梯度最大范数。 |
| `GRAD_CLIP_CONFIG` | 映射 | `{}` | 梯度裁剪的额外参数。 |
| `LR_SCHEDULER` | scheduler 名称或 `None` | `None` | 学习率调度器。 |
| `LR_SCHEDULER_CONFIG` | 映射 | `{}` | 调度器参数。 |
| `EMA` | 布尔值 | `false` | 是否使用指数移动平均参数。 |
| `EMA_DECAY` | 浮点数 | `0.999` | EMA 衰减系数。 |

### `RELAXATION`

`ALGO` 可为 `CG`、`BFGS` 或 `FIRE`；`ITER_SCHEME` 选择 CG 迭代方案；
`E_THRES`、`F_THRES` 和 `MAXITER` 控制收敛；`STEPLENGTH`、`USE_BB`、
`LINESEARCH`、`LINESEARCH_MAXITER`、`LINESEARCH_THRES` 和
`LINESEARCH_FACTOR` 控制步长及线搜索；`REQUIRE_GRAD` 控制自动梯度。
`DUMP_QUANTITIES` 和 `LOG_QUANTITIES` 选择优化器 dump 与日志量；缺省或
`null` 使用引擎默认值，可取 `Energy`、`X`、`Force`、`E_diff`、`F_eps`、`X_grad`。
参见[结构优化示例](examples-zh.md#structure-optimization-with-the-api)。

### `TRANSITION_STATE`

`ALGO` 可选 `DIMER`（改进 Dimer）、`KRYLOV`（`KrylovNewton`）或 `KRYDYN`
（`KrylovDynamics`）。`X_DIFF_ATTR` 指定用于初始化方向猜测的数据属性；若该
属性缺失或形状不兼容，则使用随机方向。
`StructureOptimization.set_dimer_init_direction(...)` 注册的显式方向优先于
该属性。

| 参数 | 适用算法 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ALGO` | 全部 | `DIMER` | 过渡态算法。 |
| `X_DIFF_ATTR` | 全部 | `x_dimer` | 用于初始化方向猜测的数据属性。 |
| `E_THRES` | 全部 | DIMER 为 `1e-4`，KRYLOV/KRYDYN 为 `1e-3` | 能量差阈值。 |
| `TORQ_THRES` | 全部 | `1e-2` | 最大扭矩 / 特征向量残差。 |
| `F_THRES` | 全部 | `0.05` | 最大力阈值。 |
| `MAXITER_TRANS` | 全部 | `300` | 平移步最大迭代次数。 |
| `DX` | 全部 | `1e-2` | 有限差分计算 Hessian-向量积的步长。 |
| `HVP_ALGO` | 全部 | `forward` | 有限差分 Hessian-向量积方案：`center` 或 `forward`。 |
| `DUMP_QUANTITIES`、`LOG_QUANTITIES` | 全部 | 见 API docstring | 优化器 dump 与 logger 输出选择。 |
| `REQUIRE_GRAD` | 全部 | `false` | 是否对能量函数启用自动梯度。 |
| `CURVATURE_THRES` | DIMER | `-0.1` | 旋转收敛的曲率阈值。 |
| `MAXITER_ROT` | DIMER | `10` | 每个平移步的最大旋转次数。 |
| `MAX_STEPLENGTH` | DIMER | `0.5` | 最大平移步长。 |
| `EIGEN_THRES` | KRYLOV、KRYDYN | `1e-2` | 特征求解器残差阈值。 |
| `MAXITER_EIG` | KRYLOV、KRYDYN | `10` | 特征求解器最大迭代次数；必须大于 `MORSE_INDEX`。 |
| `STEPLENGTH` | KRYLOV、KRYDYN | `0.5` | 初始平移步长；KRYDYN 亦用作初始时间步长。 |
| `MORSE_INDEX` | KRYLOV、KRYDYN | `1` | 需要跟踪的不稳定模式数。 |
| `NEG_SPECTRA_CUTOFF`、`POS_SPECTRA_CUTOFF` | KRYLOV、KRYDYN | `1e-2` | 负/正谱模式截断阈值。 |

`KRYLOV` 内部将 `steplength_sheme` 固定为 `trust_region`；low-level 类中的其余
scheme 仍属实验路径，API 不暴露。CLI 的 TS 输入中，`DISPDATA_PATH` 使用
`DISP_DATA_READER_KWARGS` 读取；当它缺失时，`FSDATA_PATH` 使用
`FSDATA_READER_KWARGS` 读取。从任一来源读入的方向都会挂到 `X_DIFF_ATTR`
指定的数据属性上；两者均未提供时使用随机方向。参见[过渡态搜索](examples-zh.md#transition-state-search)。

### `VIBRATION`

| 参数 | 取值/类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `METHOD` | `Coord`/`EnergyDiff`、`Grad`/`Autograd` 或 `GradDiff` | `EnergyDiff` | 有限差分或自动梯度路径。 |
| `BLOCK_SIZE` | 正整数 | `1` | 一次并行计算的位移镜像数。 |
| `DELTA` | 正浮点数 | `1e-2` | 有限差分位移。 |
| `SAVE_HESSIAN` | 布尔值 | `false` | 是否保存 Hessian、频率和振动模式。[振动分析](examples-zh.md#vibrational-analysis) |

### `NEB`

`ALGO` 当前为 `CI-NEB`；`N_IMAGES` 是中间镜像数，镜像集共包含
`N_IMAGES + 2` 个结构（含两端点）；`SPRING_CONST` 是弹簧
常数；`OPTIMIZER` 当前为 `FIRE`，其额外参数放在 `OPTIMIZER_CONFIGS`；
`STEPLENGTH`、`E_THRESHOLD`、`F_THRESHOLD` 和 `MAXITER` 控制优化步长、
能量/力阈值及最大迭代数；`REQUIRE_GRAD` 控制自动梯度。
`DUMP_QUANTITIES` 和 `LOG_QUANTITIES` 可作为顶层字段传入内部 FIRE 优化器
（优先于 `OPTIMIZER_CONFIGS` 中的同名项）；缺省或 `null` 使用引擎默认值，
可取 `Energy`、`X`、`Force`、`E_diff`、`F_eps`、`X_grad`。

### `MD` 与 CMD

| 参数                     | 取值/类型                               | 默认值             | 说明                                                                                                                                                                                                   |
|--------------------------|-----------------------------------------|--------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ENSEMBLE`               | `NVE`、`NVT`                            | `NVT`              | MD 系综。[MD](examples-zh.md#molecular-dynamics-with-the-api)                                                                                                                                          |
| `THERMOSTAT`             | `Langevin`、`VR`、`Nose-Hoover`、`CSVR` | `CSVR`             | NVT 热浴。                                                                                                                                                                                             |
| `THERMOSTAT_CONFIG`      | 映射                                    | `{}`               | 根据热浴使用 `damping_coeff`、`time_const` 或 `virt_mass`；输入解析兼容大小写。                                                                                                                        |
| `TIME_STEP`              | 正浮点数，fs                            | `1`                | 积分时间步长。                                                                                                                                                                                         |
| `MAX_STEP`               | 正整数                                  | 实现默认值         | 积分步数。                                                                                                                                                                                             |
| `T_INIT`                 | 正浮点数，K                             | `298.15`           | 初始/目标温度。                                                                                                                                                                                        |
| `OUTPUT_COORDS_PER_STEP` | 正整数                                  | `1`                | 坐标输出间隔。                                                                                                                                                                                         |
| `DUMP_QUANTITIES`、`LOG_QUANTITIES` | 字符串列表或 `null`            | `null`             | 轨迹列与日志字段；`null` 使用引擎默认值。MD 默认为 `Energy,X,V,Force` 和 `Energy,Ek,temperature,X,V`；CMD 默认还包含 `Fc` 及启用的 Fixman `G`,`w`。允许的名称随所选引擎而定。 |
| `MOVE_TO_CENTER_FREQ`    | 整数                                    | low-level 为 `-1`  | 质心平移和整体速度清零的周期；非正数关闭。                                                                                                                                                             |
| `CONSTRAINTS_FILE`       | 路径                                    | 无                 | 约束函数所在 Python 文件。                                                                                                                                                                             |
| `CONSTRAINTS_FUNC`       | 函数名                                  | 无                 | 文件中的约束函数。                                                                                                                                                                                     |
| `CONSTRAINTS_VAL_FUNC`   | 函数名或 `null`                         | `null`             | 同文件中的可选时间目标函数 `constr_val(t)` 或 `constr_val(t, c0)`；`c0` 为每次初始化时的 `constr_func(X_init)`值。`null` 默认固定为初始构型约束函数值。[约束函数](examples-zh.md#constraint-functions) |
| `REQUIRE_GRAD`           | 布尔值                                  | `false`            | 是否开启自动梯度。                                                                                                                                                                                     |
| `CONSTR_MD_SCHEME`       | `SLOW_GROWTH`、`BLUE_MOON`              | 模板值             | CMD 模式。                                                                                                                                                                                             |
| `N_IMAGES`               | 正整数                                  | `1` 或模板值       | 由镜像生成器消费的镜像数；Slow-growth 并行副本数。`IMAGES_DATA_PATH_LIST` 存在时忽略。[Slow-growth](examples-zh.md#slow-growth-cmd)                                                                     |
| `IMAGE_INTERP_METHOD`    | `linear`、`gaussian_legendre`、`gauss_hermite`、`gauss_laguerre`、`lobatto`、`chebyshev` | `gaussian_legendre` | BLUE_MOON 生成镜像时使用的布点方式。 |
| `CONSTR_THRESHOLD`       | 正浮点数或 `'auto'`                     | `'auto'`           | 约束收敛限, 单位与具体约束的广义坐标相同. `'auto'` 在初始化时估计可达到的残差下界.                                                                                                                     |
| `REQUIRE_FIXMAN`         | 布尔值 or "auto"                        | `"auto"`           | `auto` 意为 `BLUE_MOON` 设为 True, `SLOW_GROWTH` 设为False. 可手动设置 True/False.                                                                                                                     |


CLI 的 `BLUE_MOON` 从 `DATA_PATH`/`FSDATA_PATH` 读取成对结构（分别使用
`DATA_READER_KWARGS`/`FSDATA_READER_KWARGS`），由 `make_blue_moon_points`
生成镜像并使用 `ImageDataLoader`；`SLOW_GROWTH` 只读取 `DATA_PATH`，由
`make_slow_growth_images` 复制结构并使用同一 loader。`N_IMAGES` 只配置生成器，
API 不再读取。两种 CMD 都要求 `BATCH_SIZE: 1`。也可以用
`IMAGES_DATA_PATH_LIST`（配合 `IMAGES_DATA_READER_KWARGS` 和可选的
`IMAGES_WEIGHTS`）直接给出 CMD 镜像，此时忽略 `N_IMAGES`，且与 `FSDATA_*`
互斥。

### `MC`

`TYPE` 当前为 `Metropolis`；`ITER_SCHEME` 可为 `Gaussian`、`Cauchy` 或
`Uniform`；`COORDINATE_UPDATE_PARAM` 是位移尺度；`MAXITER` 是步数；
`T_INIT`、`T_SCHEME`、`T_UPDATE_FREQ` 和 `T_SCHEME_PARAM` 控制温度；
`OUTPUT_COORDS_PER_STEP` 和 `MOVE_TO_CENTER_FREQ` 控制输出及质心处理。
`DUMP_QUANTITIES` 和 `LOG_QUANTITIES` 选择 MC 轨迹列与日志字段；缺省或
`null` 使用引擎默认值（`Energy,X` / `Energy,delta_E,is_accept,temperature,X`），
可取 `Energy`、`X`、`delta_E`、`is_accept`、`temperature`。
参见[Metropolis 示例](examples-zh.md#metropolis-monte-carlo)。

### 模型参数

`MODEL_TYPE` 选择模型路径（`pyg_splitter.py`、`pyg_multi`、`mace`、`vasp` 或
`custom`）。`pyg_splitter.py` 和 `pyg_multi` 使用 `MODEL_FILE` 与 `MODEL_NAME` 导入模型，
并将 `MODEL_CONFIG` 传给模型构造函数；`pyg_multi` 选择多进程 PyG 包装器，
由 `MODEL_WRAPPER_CONFIG` 配置。`mace` 根据 `MODEL_CONFIG` 构造内置 MACE 模型。
`vasp` 使用由 `MODEL_WRAPPER_CONFIG` 配置的外部进程包装器。自定义包装器通过
`MODEL_WRAPPER_FILE` 和 `MODEL_WRAPPER_NAME` 加载，且必须继承 `_BaseWrapper`。
`START`、`LOAD_CHK_FILE_PATH` 和 `STRICT_LOAD` 控制参数读取。参见[模型与 checkpoint](examples-zh.md#configure-a-model-and-checkpoint)。

### 模型分块评估

`N_BATCH_BLOCK > 0` 时，支持的模型 wrapper 会以不超过该值的结构数为块评估，外部 batch 协议不变。
非正值关闭分块。内置 `pyg_splitter.py`、`pyg_multi` 和推理 MACE wrapper 使用成对 `pyg_splitter.py` 路径：
逐块同时评估 Energy 和 Grad，因为此类模型推理会同时产出能量和力。

`MODEL_TYPE: custom` 使用 `SPLITTER` 和 `GRAD_SPLITTER`；自定义 wrapper 必须选择
`regular_splitter.py`、`pyg_splitter.py` 或 `custom`；默认的 `auto` 表示未选择分块器，会发出警告。`GRAD_SPLITTER: auto`
复用函数分块器。

| 参数 | 取值/类型 | 说明 |
| --- | --- | --- |
| `SPLITTER` | `auto`、`regular_splitter.py`、`pyg_splitter.py`、`custom` | 自定义 wrapper 的函数评估分块器。 |
| `GRAD_SPLITTER` | `auto`、`regular_splitter.py`、`pyg_splitter.py`、`custom` | 梯度评估分块器；`auto` 复用 `SPLITTER`。 |
| `SPLITTER_FILE`、`SPLITTER_NAME` | 路径、名称 | `SPLITTER=custom` 时加载自定义函数分块器；两者必须同时提供。 |
| `GRAD_SPLITTER_FILE`、`GRAD_SPLITTER_NAME` | 路径、名称 | `GRAD_SPLITTER=custom` 时加载自定义梯度分块器；两者都未提供时复用函数分块器。 |

`regular_splitter.py` 沿 `X` 第一维切分规则结构批次。`pyg_splitter.py` 是显式 PyG 风格图协议；其 graph 固定为
`args[0]`，结构边界来自图的 `batch`/`ptr` 布局。它按原子分组切分扁平化后的 `X`，
blocked wrapper 在组装后按调用方的原始 `X` 形状恢复梯度，不再根据 `X.shape` 推断布局。
通用 wrapper 独立评估 Energy 和 Grad，因此额外 args 和 kwargs 可以不同；PyG/DL wrapper
使用成对路径，Energy 和 Grad 必须使用相同的调用参数。VASP、MACE 训练 loader、振动
regular-batch wrapper，以及没有有效分块器的自定义 wrapper 会发出警告并以未分块方式运行。
不支持的路径会请求保留名字 `vasp`、`mace_training`、`regular_batch`；它们目前不在预设表中。
自定义 wrapper 声明 `_WRAPPER_TYPE`，自定义分块器类声明匹配的 `_SPLITTER_TYPE`。

分块器类提供 `_SPLITTER_TYPE`、`cut(...)`、`push(output)`、`is_output_completed`、
`take_output(dim=0)` 和 `reset()`。`cut` 返回 `(block_x, block_args, block_kwargs)` 三元组并准备输出列表；
`push` 收集块输出，列表完整后由 `take_output` 一次性拼接，`reset` 在评估失败后恢复初始状态；
`is_output_completed` 是普通实例属性，初始为 True。wrapper 分别为 energy 和 grad 创建独立的分块器实例。

Python 调用者可使用 `BUCToolkit.utils.function_utils.make_block_wrapper`，签名为
`make_block_wrapper(wrapper, splitter, grad_splitter=None, n_block=1, is_grad_func_contain_y=False)`。
`BUCToolkit.model_wrappers.splitters.get_splitter(name, file_path=None)` 用于获取预设分块器类，
或从文件加载指定名称的类。`make_block_wrapper` 对 `_WRAPPER_TYPE='pyg'` 或
`is_grad_func_contain_y=True` 选择成对子类，否则选择独立评估子类。y 依赖 Grad 要求
Energy 和 Grad 使用相同调用参数；高级 API 集成固定传入 `False`。

## 高级 API 参数

高级任务类接收 `config_file`，以及可选的 `data_type`（`pyg_splitter.py` 或 `dgl`）。
常见调用顺序如下：

```python
runner = Task(config_file)
runner.set_model_config(model_config)
runner.set_dataset(data, valid_data)
runner.set_dataloader(DataLoader, loader_kwargs)
runner.run(ModelClass)
```

| 方法 | 参数 | 说明 |
| --- | --- | --- |
| `set_device` | `device` | 覆盖配置中的 Torch 设备。 |
| `set_model_config` | `model_config` 映射或 `None` | 模型构造函数参数。 |
| `set_model_param` | `model_state_dict`、`is_strict`、`is_assign` | 读取内存中的状态字典。 |
| `set_dataset` | `train_data`、可选 `valid_data` | 训练字典、计算字典或成对的 `dataIS`/`dataFS`。 |
| `set_dataloader` | loader 类、可选映射 | loader 参数；batch 大小和设备由配置传入。 |

主要任务方法为 `Trainer.train`、`Predictor.run/predict`、
`MolecularDynamics.run`、`ConstrainedMolecularDynamics.set_constr_func`、
`set_constr_val`、`StructureOptimization.run/relax`、
`VibrationAnalysis.run`、`ClimbingImageNudgedElasticBand.run` 和
`MonteCarlo.run`。完整签名请查阅源码 docstring。

## Low-level 参数

Low-level 引擎直接处理 Tensor，不读取 YAML、模型或结构文件。

### 共享函数协议

`func(X, *func_args, **func_kwargs)` 返回能量；可选的
`grad_func(X, *grad_func_args, **grad_func_kwargs)` 返回数学上的能量梯度。
当 `is_grad_func_contain_y=True` 时，调用形式为
`grad_func(X, y, ...)`，其中 `y=func(X, ...)`。`require_grad` 控制
PyTorch 自动梯度上下文。

### MD：`NVE`、`NVT`、`ConstrNVE`、`ConstrNVT`

共同构造参数为 `time_step`、`max_step`、`T_init`、`output_file`、
`output_structures_per_step`、`device`、`verbose`、`is_compile`、
`compile_kwargs`、`dump_quantities` 和 `log_quantities`。`NVT` 另外需要
`thermostat`、`thermostat_config`；约束 MD 另外需要 `constr_func`、
`constr_val`、`constr_threshold` 和可选的 `require_fixman`。

约束投影由可直接构造的 `BaseConstr` 实现。`BaseConstr` 额外接受
`retraction_solver`，取值为 `'newton'`（默认）或 `'damped'`。默认的 Newton
法采用整步迭代，开销最小；damped 法增加回溯线搜索，更稳定但计算效率更低，
建议在约束很难收敛时使用。

`constr_threshold` 默认为 `'auto'`：初始化时估计当前浮点类型可达到的残差
下界，并取其三倍作为阈值。该估计只是量级参考，不是保证。显式给定的阈值不会
被替换，仅在低于估计下界的一半时发出警告。

共同 `run` 参数为 `func`、`X`、`Element_list`、可选 `Cell_vector`、
`V_init`、`grad_func`、函数参数/关键字参数、`is_grad_func_contain_y`、
`require_grad`、`batch_scatter`、`fixed_atom_tensor` 和
`move_to_center_freq`。参见[low-level MD](examples-zh.md#low-level-md)。

### 优化：`CG`、`FIRE`、`QN`

共同构造参数为 `iter_scheme`、`E_threshold`、`F_threshold`、`maxiter`、
`linesearch`、`linesearch_maxiter`、`linesearch_thres`、
`linesearch_factor`、`steplength`、`use_bb`、`output_file`、`device`、
`verbose`、`dump_quantities` 和 `log_quantities`。`FIRE` 改用 `alpha`、
`alpha_fac`、`fac_inc`、`fac_dec`、`N_min`。共同 `run` 还接受
`output_grad`、`fixed_atom_tensor` 和 `batch_scatter`。参见
[low-level 优化](examples-zh.md#low-level-optimization)。

`CellOpt` 可包装上述优化器并联合优化笛卡尔坐标与晶胞。使用时定义一个子类，
将其 `_opt_cls` 设为被包装的优化器类（例如
`class CellCG(CellOpt): _opt_cls = CG`）。其 `run` 接受
`func(X, cells, ...)` 与 `grad_func(X, cells, ...) -> (Cartesian gradient,
stress)`，并接受 `cell_vectors`、`fixed_atom_tensor`、`fixed_cell_tensor`
（共享 `(3, 3)` 或逐结构 `(n_structure, 3, 3)`）和 `batch_scatter`；
`Cell` 与 `Stress` 可作为 `dump_quantities`/`log_quantities` 的名称。应力约定为
`sigma = -(1/V) dE/deps`，其中 `cells' = cells (I + eps)`、`X' = X (I + eps)`
（保持分数坐标不变，`V = det(cells)`，对称应力且压缩为正）；由于坐标随晶胞
仿射变形，`sigma` 必须包含笛卡尔坐标的响应项，而不只是固定笛卡尔坐标下的
显式晶胞导数。由于 lattice-fixed 的笛卡尔梯度存在歧义，autograd 回退路径会被
拒绝。参见 [low-level 优化](examples-zh.md#low-level-optimization)。

过渡态 low-level 类使用相同的函数协议。`Dimer` 另外接受 `Torque_thres`、
`Curvature_thres`、`maxiter_trans`、`maxiter_rot`、`max_steplength` 和 `dx`。
`CI_NEB` 接受 `N_images`、`spring_const`、`optimizer`、`optimizer_configs`、
`steplength`、收敛阈值、`maxiter`、`device` 和 `verbose`。`KrylovNewton` 与
`KrylovDynamics` 还接受 `Torque_thres`、`Eigen_thres`、`maxiter_trans`、
`maxiter_eig`、`steplength`、`dx`、`morse_index` 及谱截断参数；两者在 `run`
中通过 `X_diff` 初始化第一次特征求解，并接受 `extra_krylov_dim`。
`KrylovNewton` 另外接受 `steplength_sheme`，其中 `trust_region` 是经过测试的
选项。参见[low-level 过渡态搜索](examples-zh.md#low-level-transition-state-search)。

low-level `Frequency` 计算器接受 `method`、可选 `block_size`、有限差分
`delta`、可选 `output_file` 和 `dump_hessian`；`normal_mode` 调用还需要能量
函数、坐标、可选质量、函数/梯度参数和可选 fixed-atom mask。参见
[low-level 频率分析](examples-zh.md#low-level-frequency-analysis)。

### Monte Carlo：`MMC`

`MMC` 接受 `iter_scheme`、`maxiter`、`temperature_init`、
`temperature_scheme`、`temperature_update_freq`、
`temperature_scheme_param`、`coordinate_update_param`、输出/设备/详细程度
参数以及 dump/log 字段选择。`run` 使用共享能量函数协议，并接受 `X`、
`Element_list`、可选 `Cell_vector`、`V_init`、`batch_scatter` 和
`fixed_atom_tensor`。参见[low-level MC](examples-zh.md#low-level-mc)。

### 数据和后处理辅助函数

主要预处理读取器为 `POSCARs2Feat`、`OUTCAR2Feat`、`ExtXyz2Feat`、
`Cif2Feat` 和 `ASETraj2Feat`；共同参数是 `path`、`verbose`、文件选择，
以及格式专用标签。`CreatePygData`、`CreateDglData` 和 `CreateASE` 用于
转换内存中的 feature 数据。`CreateLoadableData` 继承 `CreatePygData`，
用于组装现有 PyG、MACE、成对状态和外部进程 loader 所需的输入映射。

`PyGDataLoader` 和 `DglGraphLoader` 接受 `data` 映射、`batch_size`、
`device`、`shuffle`、`is_train` 和可选 `data_names`。
`ImageDataLoader` 接受 `{'data': [ImageData, ...]}`，检查条目类型并每次
产出一个镜像集；`ISFSPyGDataLoader` 仅为旧版成对数据保留。

`Postprocessing.MDTrajectory` 接受二进制轨迹路径、`indices` 和 `is_copy`，
按文件中的 header/data 分段独立读取每个 segment，并提供各段的 header、
列、原子序数、质量、帧/镜像选择和堆叠操作。
`BlueMoonCalculator` 接受轨迹，并可选择镜像顺序、collective-variable
数值或列、帧范围、温度和 Fixman 权重；`integral_weights` 从轨迹列读取或
显式传入，不再推断积分规则。自由能路径由平均力的 L2 勒让德拟合和勒让德
解析积分重建；`BlueMoonResult.make_fep(fit_order=-1)` 返回解析路径
Callable，`BlueMoonResult.free_energy(n_points=50)` 返回均匀 CV 网格上的
`(cv_grid, free_energy)`。
`ConstraintWorkCalculator` 可选择 CV 数值/列、温度、帧范围、stride、积分
规则、力符号和共同协议容差。`VibrationalSpectrumCalculator` 接受轨迹和
`sample_spacing_fs`，计算时可指定速度列、帧范围、窗口和归一化选项。每个
计算器按文件顺序返回结果列表，每个独立的轨迹 segment 对应一个结果。参见
[后处理示例](examples-zh.md#postprocessing)。

## 进一步参考

- [中文工作流示例](examples-zh.md)
- [English manual](manual.md)
- [English examples](examples.md)
- [README-zh.md](../README-zh.md)
