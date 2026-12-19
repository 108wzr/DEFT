# DEFT 阶段二环境报告

2026 年 12 月 15 日，Ubuntu 24.04.5 LTS，内核 6.8.0-155-generic。基线为 [roahmlab/DEFT 的 fe66a24](https://github.com/roahmlab/DEFT/commit/fe66a24058fc3e7ae8bf7a95a89a547775bea620)，本地分支为 `repro/bdlo1-baseline`。

**CPU 依赖、数据加载和模型参数检查通过。** 本阶段没有执行动力学递推、模型训练或 IPOPT 轨迹优化，不能据此判断预测精度、稳定性和实时性。复查方式见[中文说明](README_CN.md)。

## 本机与安装位置

- Intel Core i7-8700，6 核 12 线程，15.54 GiB 内存。安装后工作盘约剩 113 GiB。RTX 3050 8 GiB，驱动 595.112.07，本环境仅用 CPU。
- [Miniforge3 26.9.4-2](https://github.com/conda-forge/miniforge/releases/tag/26.9.4-2) 的 Linux x86_64 安装包已通过同版本发布的 SHA-256 校验，摘要为 `bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf`。
- 安装至 `~/miniforge3`，Conda 26.9.4，libmamba 求解器。目标环境 `~/miniforge3/envs/DEFT` 约 2.1 GiB。未运行 `conda init`，未更改系统 Python 3.12.3 或 shell 启动文件。
- 验收时使用 CPU、float64、单线程 PyTorch 和 MKL、Matplotlib Agg。`torch.version.cuda` 为 None，`torch.cuda.is_available()` 为 False，符合选定构建。

## 从官方清单到本机环境

核对了 [README](../README.md)、[作者清单](../environment.yml) 和 `deft/`、`scripts/`、`tests/` 下所有 Python 文件的导入。官方清单 SHA-256 为 `740ffbf0318f4e27eb58a54fc1813a2a06a527d1ed8fda928e32a2f8c501f9b4`。所有调整均在 `repro/` 和独立 Conda 环境中完成。

1. 执行 `conda env create --dry-run -f environment.yml`，收到 `LibMambaUnsatisfiableError`。原清单第 9 行固定 `3=2_zen3`，要求 `__archspec 1 zen3`。本机实际识别为 `__archspec=1=skylake`。按原样保留等级 3，放宽构建，实际解出 `3=3_skylake`。未伪造 CPU 架构。
2. 只取 conda-forge 的 CPU 构建。试算了保留大部分依赖的方案（311 包，约 628 MiB）和直接依赖方案（163 包，约 398 MiB）。在后者基础上恢复其依赖在作者清单中的精确版本及构建，初装 165 包，试算约 412 MiB。未纳入 CUDA 11.8、cuDNN、GPU 互斥包、Qt 桌面组件和无关多媒体依赖。此选择服务于 CPU 推理，原始求解明确报出的冲突只有 Zen 3。绘图沿用作者的 matplotlib-base，Agg 可用，未安装 FFmpeg。
3. 补入 [数据加载器](../deft/utils/util.py) 顶层直接导入的 Pandas 2.3.3，另带两个时区包。首次 `pip check` 还提示 Theseus 声明的 pytest 和 semantic-version 缺失。以冻结已有包的方式添加 pytest 8.4.2、semantic_version 2.10.0 和五项间接依赖。显式保留官方 OpenSSL 与证书包构建，实际未替换现有包。
4. 最终 172 个 Conda 包。与官方 340 项逐个对照，161 项版本和构建相同，1 项仅微架构构建改变，178 项未纳入，10 项新增。未改动任一保留包的版本号。清单、构建号和新增项见[全部 350 行对照](dependency_diff.csv)。
5. `conda doctor -n DEFT` 通过，未检出文件缺失、文件改动或 Conda 依赖不一致。`python -m pip check` 仍有 **1 项包名告警**。torchkin 0.1.1 的 Python 元数据要求 urdf-parser-py，Conda 元数据要求 urdfdom-py。官方选用的 urdfdom-py 1.2.1 已提供 `urdf_parser_py.urdf`，该模块、URDF 类和 torchkin 均已实际导入。未叠装同名模块，避免覆盖 Conda 文件。

## 关键运行库

| 用途 | 实装版本 | 验证结果 |
|---|---|---|
| Python 与张量计算 | Python 3.11.14、PyTorch / libtorch 2.8.0 CPU、MKL 2025.3.0 | MKL 可用，CPU 参数加载通过 |
| 旋转计算 | PyTorch3D 0.7.7、torchvision 0.24.0 | transforms、原生扩展和四元数运算通过 |
| 材料角求解依赖 | Theseus-AI 0.2.3、torchlie 0.1.0、torchkin 0.1.1、scikit-sparse 0.4.16 | Vector 构造、LevenbergMarquardt 接口与 CHOLMOD 导入通过 |
| 数值与编译 | NumPy 2.3.4、SciPy 1.16.3、Numba 0.62.1、llvmlite 0.45.1 | 官方四元数函数完成 nopython 编译并与 PyTorch3D 结果对照 |
| 数据与绘图 | Pandas 2.3.3、Matplotlib 3.10.7、tqdm 4.67.1 | 官方数据读取与真实主干初始帧三维画布绘制通过 |
| 选做规划依赖 | IPOPT 3.14.19、cyipopt 1.6.1 | 命令行和 Python 绑定版本一致，Problem 可导入，未执行求解 |

[最终 YAML](environment_cpu.yml) 用新环境名重做了试算，返回的 172 个构建全部与实装相同。[精确锁文件](conda-linux-64.lock) 已经离线试算，并逐项核对实装元数据、下载 URL 和本机缓存的 172 个安装包 SHA-256。没有创建第二套环境。[Python 清单](python-packages.txt) 记录 Python 识别的 62 个发行包。

## 真实数据与权重验收

- 加载前按照固定 Git 提交核对全部目标文件。24 个评估文件位于 `dataset/BDLO1/eval/`，每个 570,240 字节。完整预训练权重 `save_model/BDLO1/DEFT_ends_1_pretrained_full_model.pth` 为 1,659,557 字节，SHA-256 为 `8ce5d6c736edfd246506d0458efd95f852e0e6d2dd07fae01c798462209fbc9a`。本场景无需额外下载。
- 官方 `Eval_DEFTData` 返回 24 条轨迹。每条有前一帧、当前帧、目标帧三组切片，各为 `[498, 3, 13, 3]`，依次表示时间、分支、补齐后的节点槽位、XYZ。张量均为 float64，所有数值有限，相邻切片逐元素对齐。有效节点槽位为 13、5、4，分支根与主干连接点重合。500 帧只产生 498 个有真值对照的预测目标。
- 仅调用 [setup_deft_sim](../tests/shape_matching.py) 构造模型并加载完整权重。文件中全部 24 个键的值、精度和形状均与加载结果一致，所有可学习参数都有来源，无多余键。模型另有一个由 [GNN 构造函数](../deft/models/GNN_tree.py) 生成的 `GNN_tree.adjacency_batch` 缓冲区，未包含在权重文件中。与官方训练入口过滤批次邻接矩阵的处理一致。
- 已导入 `deft/` 中的 8 个实现模块。本次单独测试官方四元数函数，首次调用含 JIT 约 0.345 秒，只代表该函数在此进程的开销。完整仿真编译与稳态耗时需要另行计量。

## 派生量检查

[仿真构造函数](../deft/core/DEFT_sim.py) 和 [弹性杆构造函数](../deft/core/DEFT_func.py) 先根据初始参数计算中间张量。[官方初始化函数](../tests/shape_matching.py) 随后载入权重，并重新拼接 `bend_stiffness`。本机在这一流程结束后检查了 6 项派生量。下表为它们和所载入参数按对应下标对齐后的最大绝对差。这些数值属于内部参数检查，不能解释为位置 RMSE。

| 派生张量 | 最大绝对差 |
|---|---:|
| mass_matrix 的对角元素 | 0.04028373 |
| parent_MOI_matrix 的对角元素 | 0.03652351 |
| children_MOI_matrix 的对角元素 | 0.03815595 |
| bend_stiffness_last_unsq | 0.00034878 |
| bend_stiffness_next_unsq | 0.00034878 |
| twist_stiffness_unsq | 0.00067688 |

这说明权重键加载成功后，部分预计算张量和训练所得参数仍有差异。当前没有改写任何张量或官方物理模型。阶段三先核对官方训练评估入口和预测入口各自如何使用这些量，保留作者路径作为对照。若需比较重新计算派生量的效果，应单独标注实验条件。尚未测量这些差异对预测的影响。

## 核验记录

本地日志保存在 [outputs/stage2](outputs/stage2/)。重点文件为 [原清单求解错误](outputs/stage2/official.json)、[最终验收日志](outputs/stage2/check_environment.log)、[Conda 检查](outputs/stage2/conda-doctor.txt)、[pip 检查](outputs/stage2/pip-final.txt)、[锁文件校验](outputs/stage2/lock-verification.txt)。日志、数据和权重均未新增到 Git 提交。
