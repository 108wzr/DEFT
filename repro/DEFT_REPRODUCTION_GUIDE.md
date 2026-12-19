# DEFT 复现与代码学习指南

> 交接摘要 · 2026-12-19 阶段四更新。已完成阶段一至四，在单条轨迹上通过 500 步开环预测。第 5 节含运行命令、样本帧号、实测坐标和输出说明。24 条合批脚本口径为 1.435694 cm，两子支末端三维 RMS 为 6.73、5.52 cm，CPU 单轨稳态 55.81 Hz。未复现多种子统计，未进入阶段五。研究问题是给定多分支线束当前形状、速度与已知夹持运动，能否用预训练 DEFT 连续预测自由节点的位置。对象严格限定为 BDLO 1、Dataset 1、主干两端抓取。汽车线束装配是后续研究背景。此处只使用作者的 BDLO 数据在本机 CPU 离线计算，无实物装配结论。

## 1. 项目坐标和进度

- [论文 arXiv:2502.15037v6](https://arxiv.org/html/2502.15037v6) · [项目主页](https://roahmlab.github.io/DEFT/) · [官方仓库](https://github.com/roahmlab/DEFT) · [个人 Fork](https://github.com/108wzr/DEFT)
- 命令从 DEFT 仓库根目录运行。本地分支 `repro/bdlo1-baseline`，作者和个人仓库默认分支均为 `master`。作者代码基线 为 [fe66a24058fc3e7ae8bf7a95a89a547775bea620](https://github.com/roahmlab/DEFT/tree/fe66a24058fc3e7ae8bf7a95a89a547775bea620)。本次复现到阶段四结束。`origin` 指向个人 Fork，`upstream` 拉取官方，推送地址设为 `file:///dev/null`。
- **给其他对话**　下文路径和行号均从仓库根目录、1 起算。作者源码可在上述固定提交直接查看，网址模板为 `https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/<路径>#L<行号>`。[复现源码与说明](https://github.com/108wzr/DEFT/tree/repro/bdlo1-baseline/repro)位于个人 Fork。所有 outputs 链接均为本地生成结果，按第 5 节命令运行后可用。下文标明了本机实测、静态阅读和待分析的边界。
- 机器为 Ubuntu 24.04.5 LTS、Linux 6.8.0-155、i7-8700（6 核 12 线程）、15.54 GiB RAM、RTX 3050 8 GiB（驱动 595.112.07）。环境安装后磁盘余约 113 GiB。本次使用 CPU MKL，PyTorch 单线程，默认 float64。
- Miniforge 26.9.4-2，Conda 26.9.4，环境 `~/miniforge3/envs/DEFT`。Python 3.11.14、PyTorch 2.8.0、torchvision 0.24.0、PyTorch3D 0.7.7、Theseus-AI 0.2.3、NumPy 2.3.4、Numba 0.62.1、llvmlite 0.45.1、SciPy 1.16.3、Matplotlib 3.10.7、Pandas 2.3.3、IPOPT 3.14.19、cyipopt 1.6.1。完整版本见[环境记录](environment_report.md)及[锁文件](conda-linux-64.lock)。

| 阶段 | 状态 | 通过条件或剩余工作 |
|---|---|---|
| 1 本机与 Git | 已完成 | 925 个文件逐一核验，原始 master 保留 |
| 2 环境 | 已完成 | 172 包核对，真实数据、参数及算子通过，派生量差异见第 5 节 |
| 3 开环预测 | 已完成 | 轨迹 1244 的 8 步冒烟、498 步单块和 500 步扩展窗口均通过，已导出三维动画、逐帧图和坐标 |
| 4 评价 | 已完成 | 已核对 24 条轨迹及单轨，完成分支、末端、逐步误差和编译与稳态计时 |
| 5 方向约束 | 未执行 | 检查专门训练的权重。若共用权重，只能称敏感性测试 |
| 6 形状匹配 | 选做，未执行 | 仿真单样本，先核实脚本边界，禁止真实机器人操作 |
| 7 总结 | 已归档阶段一至四 | 各阶段结束后更新本指南和索引，最终汇总代码映射与局限性 |

## 2. 本地目录与职责

按实际检出的目录整理。省略 Git 内部文件、包标志文件、缓存、数据及模型明细。除 `repro/` 及仓库外阶段一报告外，以下均来自作者。

```text
DEFT/
├── README.md、environment.yml、.gitignore
├── assets/                       论文与项目展示图
├── dataset/
│   ├── BDLO1/{train,eval,test}/  训练、两端抓取预测评估、形状匹配测试
│   ├── BDLO2/ … BDLO6/           其他线束，此次不用
│   ├── BDLO1_mid_clamp/、BDLO3_mid_clamp/
│   ├── BDLO_child_branch_thread_insertion/
│   └── BDLO_main_branch_thread_insertion/
├── save_model/BDLO1/ … BDLO6/    已发布权重
├── deft/
│   ├── core/
│   │   ├── DEFT_sim.py            仿真器、力、积分、投影循环和预测
│   │   └── DEFT_func.py           杆的标架、曲率、材料角和导数
│   ├── models/GNN_tree.py         构图、图卷积与残差输出
│   ├── solvers/
│   │   ├── theta_solver.py        Torch 与 Theseus 材料角求解
│   │   ├── theta_solver_numpy.py  Numba 能量与梯度、Theseus 外层
│   │   ├── constraints_solver.py  Torch 约束
│   │   └── constraints_enforcement_numba.py  CPU 单批约束
│   └── utils/util.py              数据、几何、拓扑、夹持索引和绘图
├── scripts/
│   ├── DEFT_train.py              训练与穿插评估
│   └── read_results.py            读取训练日志绘图
├── training_record/               原始检出只有 .gitkeep
├── tests/
│   ├── shape_matching.py          BDLO 1 初始化与形状匹配
│   ├── parent_branch_thread_insertion.py  主干穿孔
│   ├── child_branch_thread_insertion.py   子分支穿孔
│   ├── run_*_grid.sh              两个穿孔批处理入口
│   ├── trajectories/              作者的规划轨迹目录
│   └── visualization/             作者的规划可视化目录
└── repro/                         本项目新增
    ├── DEFT_REPRODUCTION_GUIDE.md  本文
    ├── README_CN.md、stage1_report.md、environment_report.md
    ├── environment_cpu.yml、conda-linux-64.lock
    ├── dependency_diff.csv、python-packages.txt
    ├── check_environment.py       环境与模型验收
    ├── predict_bdlo1.py           单轨迹输入隔离、预测与数组导出
    ├── visualize_bdlo1.py         坐标表、三维图与 GIF
    ├── compare_table2.py、summarize_table2.py  表 2 批量评估与汇总
    ├── verify_bdlo1.py            数组、表格、图片交叉核对
    ├── benchmark_cpu.py           冷启动编译、预热与稳态测速
    ├── evaluate_stage4.py、plot_stage4.py   分支、末端、时间和绘图
    └── outputs/                   本地输出，未跟踪
        ├── stage2/                环境验收日志
        ├── comparison/            单权重批量评估、表格与图
        ├── stage4/                误差与计时数据、图表及日志
        └── stage3/                NPZ、CSV、输入指纹、日志、动画与 frames/
```

## 3. 从原始轨迹到预测结果

### 3.1 先看数据，区分不同的“节点数”

`deft/utils/util.py:1184–1257` 的 `Eval_DEFTData` 从 `../dataset/BDLO1/eval/` 枚举文件，相对路径以 `scripts/` 为工作目录。`Test_DEFTData:1260` 用于另一任务。`scripts/DEFT_train.py:46–111` 给出 BDLO 1 拓扑。索引从 0 起算。

- 文件按 `[3,500,20]` 解释后换轴为 `[500,20,3]`。每帧 13 个主干点，另有 4、3 个子支独有点，共 20 个不同测点。`construct_BDLOs_data:572` 把主干索引 4 和 8 复制到两子支的根，分支有效槽位变成 13、5、4，共 22 个，补齐为 39 个。补零与重复根要分别处理。代码坐标变换为 `(x,y,z) → (-z,-x,y)`。
- 每条返回 `previous/current/target` 三个 float64 张量，均为 `[498,3,13,3]`。它们对应原序列 `[0:498]`、`[1:499]`、`[2:500]`，冒号右端不含。0、1 帧初始化位置和速度，第一次输出对齐第 2 帧。时间步 0.01 s。500 帧对应 498 次递推。若要 500 次可评分递推，需 502 帧连续数据。
- 两端控制使用主干 `[0,1,11,12]` 的目标位置。两点描述一端的局部边。论文第 3.1 节的控制是两个末端的位置与姿态，代码可从实测夹持点轨迹构造边界。没有据此恢复独立的控制器指令或绕轴姿态。控制之外的目标位置只能用于事后对照。
- 记批次 B、递推步数 T、分支数 3、槽数 13、边数 12。外部位置、速度为 `[B,T,3,13,3]`，内部合并批次与分支为 `[3B,13,3]`，边向量及两根横向标架轴各 `[3B,12,3]`，材料角 `[3B,12]`。位置以 m、速度以 m/s、角度以 rad 表示。GNN 采用 `[B,39,16]`，邻接矩阵 `[B,39,39]`，输出 `[B,39,3]`。CPU 主状态用 float64，Numba 路径通过 NumPy 传递数据，`theta_solver_numpy.py:307,350–352` 的误差和雅可比有局部 float32 转换。

### 3.2 两条入口的差别

`scripts/DEFT_train.py:1273` 调用 `train:32`，其中 `961–983` 装载权重，`1166–1215` 保存并重新读入评估模型，调用 `iterative_sim`，`1263` 仍有优化器更新。`--load_model true` 不能保证只做预测。`scripts/read_results.py` 只读已有日志。

独立预测可复用 `tests/shape_matching.py:35–130` 的 `setup_deft_sim`。它构建 CPU 单批模型，返回仿真器、未变形坐标和三组夹持角索引。只调用该函数不会运行规划。`deft/core/DEFT_sim.py:914` 的 `iterative_sim` 接受完整目标并掩蔽 GNN 输入，返回位置损失和总损失。`iterative_predict:2107` 接受稀疏控制，返回逐帧预测位置和速度。**第 2142 行直接执行 `inputs = clamped_positions`，调用者必须提前把所有未夹持位置清零。**

```mermaid
flowchart TD
  A["predict_bdlo1.py 入口 main"] --> B["load_sequence 与 Eval_DEFTData"]
  A --> C["setup_deft_sim 与预训练权重"]
  B --> D["inputs 提取两帧初态和四个夹持点的控制序列"]
  B --> Z["真值单独保存"]
  C --> E["iterative_predict 与 Rod_Init"]
  D --> E
  E --> F["branch_forward 更新标架和材料角"]
  F --> G["恢复力与外力"]
  G --> H["先更新速度再更新位置"]
  H --> I["GNN 残差与夹持边界"]
  I --> J["方向、连接、不可伸长投影"]
  J --> K["用约束后的位置更新速度"]
  K -->|"携带预测状态进入下一步"| F
  K -->|"已满 T 步"| L["堆叠预测位置与速度"]
  L --> M["保存 NPZ"]
  Z --> M
  M --> N["visualize_bdlo1.py 导出坐标表、逐帧图和动画"]
  N --> O["verify_bdlo1.py 回读交叉核验"]
  M --> O
```

`repro/predict_bdlo1.py:24 load_sequence` 使用官方加载器恢复连续序列，返回 `[502,3,13,3]`。图中真值分支没有回到递推循环。四个夹持点的已知运动属于外部输入。训练、规划分别另有入口。

### 3.3 沿单步调用追踪物理量

下表按 BDLO 1、B=1 的源码展开。维度来自函数运算与索引，阶段三直接验收的是模型输入输出。除索引、掩码和局部求解器转换，主路径采用 CPU 上的 Torch float64。文件简写见第 4 节。

| 调用 | 主要输入 | 输出与去向 |
|---|---|---|
| `S:2168 → Rod_Init:515` | 参考位置 `[3,13,3]`、参考边长、初始方向 | 两组参考材料曲率 `[3,12,2]`。长序列内重复使用 |
| `S:835 → F:295 → F:141,396,439` | 当前节点 `[3,13,3]`、首轴 `[3,3]`、上步角 `[3,12]`、夹持角及掩码 | Bishop 双轴和曲率副法向各 `[3,12,3]`。求解 θ 后输出两根材料轴各 `[3,12,3]`，供内力计算 |
| `S:558,769,911–912` | 边、材料曲率、刚度、质量与夹持掩码 | 内外力合成并屏蔽受控点，得到总力 `[3,13,3]`，`branch_forward` 同时返回角 `[3,12]` |
| `S:805,2338–2347` | 力、前一速度、位置、质量、阻尼、时间步与积分比例 | 候选位置和速度各 `[3,13,3]`。位置还要经过学习补偿和投影 |
| `S:2350 → G:145` | 每槽 16 维，三组位置各 3 维、四个刚度特征、参考位置 3 维。控制槽以外的控制特征为零 | `[1,39,3]` 经缩放后重排为 `[3,13,3]`，受控点不加残差 |
| `S:2398–2426,2687–2765` | NumPy float64 主干 `[1,13,3]`、子支 `[1,2,13,3]`，主干边和子支根四元数 `[1,12,4]`、`[1,2,4]` | 方向修正更新坐标与四元数。连接和长度投影后转回 Torch，位置 `[3,13,3]` 参与速度差分，四元数继续传递 |

`S:2236–2244` 用零轴角初始化方向。两帧观测能给出初始节点速度，材料角和局部方向仍需模型初始化与求解。保存的坐标和速度可以画图与评分，不能直接当成包含全部内部状态的断点文件。

## 4. 论文公式与代码索引

以下定位依据 [v6 正文](https://arxiv.org/html/2502.15037v6)。本表是源码阅读记录，函数对应表示功能相关，尚未逐项证明公式等价。为缩短路径，S 为 `deft/core/DEFT_sim.py`，F 为 `deft/core/DEFT_func.py`，U 为 `deft/utils/util.py`，G 为 `deft/models/GNN_tree.py`，N 为 `deft/solvers/constraints_enforcement_numba.py`，C 为 `deft/solvers/constraints_solver.py`。其余求解器均在 `deft/solvers/`。

| 物理问题或算法 | 论文位置 | 源码与基本操作 |
|---|---|---|
| BDLO 结构 | 第 3.1、3.5 节 | U:375 `DEFT_initialization` 初始化质量和转动惯量，U:501 `construct_b_DLOs` 和 U:572 `construct_BDLOs_data` 分别组装参考构型和观测序列。U:726、770 `clamp_index/index_init` 给出夹持与连接索引 |
| DER | 第 2.1、2.2 节，式 (5)–(8) | S:27 `DEFT_sim`，S:515 `Rod_Init` 构造静止材料曲率，U:21、39、95 `computeEdges/computeLengths/computeKB` 从点求边、长度、曲率副法向，F:22 `DEFT_func` 类的 F:295 `updateCurrentState` 返回角、两根材料轴与曲率副法向 |
| Bishop 标架 | 第 2.2 节，式 (1)–(2) | F:118 `compute_u0` 定首轴，F:141 `computeBishopFrame` 沿边平行移动，F:231 `parallelTransportFrame` 在相邻时刻传递首轴 |
| Material 标架 | 第 2.2 节，式 (3)–(4) | F:268 `computeMaterialFrame` 把两根横向 Bishop 轴绕切向转过 θ，F:203 `computeMaterialCurvature` 输出两侧二维材料曲率 |
| 弹性势能和恢复力 | 第 2.2 节式 (6)，第 3.5 节式 (54)–(65) | `theta_solver.py:230` 的 `VectorDifference.error` 聚合弯曲、扭转能。F:443、500、568、623 处理曲率和扭转导数，S:558–767 `Internal_Force_Vectorize` 组装每节点三维力，S:769 `External_Force` 计算外力。角度梯度与位置梯度的自变量不同 |
| 材料角求解 | 式 (5)、(10)，第 3.5 节定理 4 | F:295–441 调 `theta_solver.py:424 theta_optimize` 或 `theta_solver_numpy.py:391 theta_optimize_numpy`。Numba 核 `compute_error_and_grad_np` 在后者第 16 行。每分支能量误差为 `[3B,1]`，雅可比为 `[3B,1,12]`，Theseus LM 上限 10 次，输出 θ |
| 半隐式欧拉 | 式 (7)–(8)，算法 1 第 4–5 行 | S:805 `Numerical_Integration` 使用阻尼、质量矩阵伪逆更新速度，再以新速度和 integration_ratio 更新位置。按运算顺序理解，注释写作 forward-Euler style |
| GNN 残差 | 第 3.3 节，式 (13)–(15) | G:12–24 `BatchedGCNLayer.forward` 做度归一化、线性映射和邻接聚合。G:26、145 `BatchedGNNModel.inference` 串联五层。S:2350–2385 拼接积分位置、历史位置、控制、四个刚度特征、参考坐标，乘学习系数与 dt，屏蔽夹持点残差 |
| 不可伸长 | 第 3.4 节定理 1，式 (16)–(17) | N:773 `Inextensibility_Constraint_Enforcement` → 6 `_numba_inextensibility_constraint_enforcement` 或 C:234。按参考边长、质量权重和有效边掩码修正相邻点 |
| 连接 | 第 3.4 节定理 2，式 (21)–(24) | N:794 `Inextensibility_Constraint_Enforcement_Coupling` → 103 `_numba_coupling_core` 或 C:291。依据连接索引和质量分配修正两个根点的位置差 |
| 方向 | 第 3.4 节定理 3，式 (50)、(53) | N:885 `Rotation_Constraints_Enforcement_Parent_Children` → 546、402 或 C:497、581。借助前后边方向、四元数和转动惯量分配旋转修正。S:2689、2708 分别处理连接点两侧的主干边 |
| 算法 1 | 第 3.2 节 | S:2216–3125 `iterative_predict` 循环，S:835 `branch_forward` 返回力和 θ，S:2333–2385 积分并施加控制与残差，S:3113–3125 更新速度、收集结果。方向是内部递推状态 |
| 算法 2 | 第 3.4 节末 | 论文以阈值为停止条件，先写长度再写连接与方向。S:2134、2424、2687–2766 的 BDLO 1 单批实现固定 20 轮，按两次方向、连接、长度处理。Torch 路径自 S:2767 起。投影后残差未必恰为零 |
| 轨迹优化 | 第 4.1–4.3 节，式 (66)–(69) | `tests/shape_matching.py:306` 的 `DEFTOptimizationProblem`，`objective:334` 把 6 个平移量扩展到四个夹持点，插值后递推并计算终态平方差，`gradient:389`、`trajectory_optimization_ipopt:425` 接 IPOPT。穿孔入口见 `tests/parent_branch_thread_insertion.py:523` 和 `tests/child_branch_thread_insertion.py:685`。穿孔代价细节、收敛与安全边界待分析 |
| 实验评价 | 第 5.2–5.6 节、表 2 | `scripts/DEFT_train.py:39,1023,1197–1215` 和 S:1960–1970 `iterative_sim`。逐步位置 MSE 累加，打印时除 total_time 再开方。式 (70) 是训练目标。速度、消融与规划的完整统计流程待分析 |

**三个阅读锚点**　以下为原文件中节选的非连续语句。

```python
# deft/core/DEFT_sim.py 2335, 2362, 3113
b_DLOs_velocity = (b_DLOs_vertices - prev_b_DLOs_vertices) / dt
delta_b_DLOs_vertices = self.GNN_tree.inference(gnn_input, current_input) * self.learning_weight * dt
b_DLOs_velocity = (b_DLOs_vertices - prev_b_DLOs_vertices_copy) / dt
```

第一句只在初始化时用观测差分。第二句给出位置补偿。末句把投影后的位移转换为下一步速度，投影因此也会影响后续动力学。

## 5. 复现记录

### 2026-12-15 · 环境和基线

在本机克隆个人 Fork 后，用 `git rev-parse HEAD master origin/master upstream/master`、`git fsck --full --strict --no-dangling` 检查，四个提交一致。详见[阶段一报告](stage1_report.md)。未向任何远端推送。

原始 `conda env create --dry-run -f environment.yml` 因 AMD Zen 3 约束失败。本机为 Skylake。独立 CPU 清单保留架构等级 3 和核心构建，补 Pandas、pytest、semantic_version 等，移除不使用的 CUDA 和图形界面依赖。Conda 检查通过。pip 对 torchkin 所要求的 URDF 包名仍告警，已实际导入 urdfdom-py 提供的模块。见[逐包差异](dependency_diff.csv)。

在仓库根目录运行，后续实验沿用此环境。

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate DEFT
export PYTHONNOUSERSITE=1
python -Bu repro/check_environment.py
```

`repro/check_environment.py:26,46` 校验全部 24 条评估序列和 `save_model/BDLO1/DEFT_ends_1_pretrained_full_model.pth`（SHA-256 `8ce5d6c736edfd246506d0458efd95f852e0e6d2dd07fae01c798462209fbc9a`）。文件内 24 个键全部匹配，缺少的 `GNN_tree.adjacency_batch` 是 G:115 构造的缓冲区。初始加载后学习系数为 0.22929060349431424。日志见 `repro/outputs/stage2/check_environment.log`。没有运行训练或预测，没有论文指标可比。

**派生量风险**　`setup_deft_sim` 加载后重新拼接 bend_stiffness，但未同时重建所有派生量。质量、父惯量、子惯量、前后弯曲刚度和扭转刚度共 6 项与权重对应值有差异。最大绝对差依次约 0.040284、0.036524、0.038156、0.000349、0.000349、0.000677。它们各有不同单位，不能当作预测误差。保留官方初始化行为，影响待专门验证。

### 2026-12-16 · 阶段三单条轨迹开环预测

**样本与时间对齐**　选用 `dataset/BDLO1/eval/` 内的同一双端抓取记录。先按文件名定位，再用 500 帧全部 20 个测点逐值匹配官方加载器的结果，避免依赖文件遍历顺序。权重与阶段二相同。

| 来源 | 取用范围 | 用途 |
|---|---|---|
| `BDLO_data_kinova_and_panda_track1244_block5_frames3915to4414.pkl` | 3915、3916 | 上一帧和当前帧。以 3916 为零时刻，速度为两帧位置差除以 0.01 s |
| 同上 | 3917–4414 | 第 1–498 步的夹持点输入和独立保存的实测形状 |
| `BDLO_data_kinova_and_panda_track1244_block6_frames4415to4914.pkl` | 4415、4416 | 第 499、500 步。其余帧仅用于文件识别和接缝检查 |

两个文件名的采集记录及帧号连续。对 20 个不同测点，跨界单帧位移最大 4.235 mm，段内第 99 百分位为 4.790 mm。跨界位置二阶差分范数最大 1.554 mm，段内第 99 百分位为 2.868 mm。检查支持按相邻帧使用，未独立核验采集时钟。扩展窗口从头递推 500 步，到 4414 后继续使用预测状态，不在接缝重置，无补帧、插值或平滑。另存原始单文件窗口供复核。

**可复跑命令**　在 DEFT 根目录执行。第二条预测命令也会先做 8 步检查，失败即停止。重复运行会更新同名输出。

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate DEFT
set -eo pipefail
mkdir -p repro/outputs/stage3
export PYTHONNOUSERSITE=1 MPLCONFIGDIR="$PWD/repro/outputs/stage3/mpl"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu repro/predict_bdlo1.py --smoke-only 2>&1 | tee repro/outputs/stage3/smoke.log
python -Bu repro/predict_bdlo1.py 2>&1 | tee repro/outputs/stage3/predict.log
python -Bu repro/visualize_bdlo1.py 2>&1 | tee repro/outputs/stage3/render.log
python -Bu repro/verify_bdlo1.py 2>&1 | tee repro/outputs/stage3/verify.log
```

**输入边界**　`repro/predict_bdlo1.py:91–116` 的 `main` 先把未来全部非夹持位置替换为 NaN，验证 `inputs:57` 前后输出完全一致。实际递推从这个遮蔽后的副本提取输入，模型从未收到未来自由节点的实测坐标。`predict:61–88` 仅接收两帧完整初态与已知的四点运动。每次重新构建模型，随机种子设为 1，单批 CPU，开启方向和连接约束，`eval()` 和 `torch.no_grad()`，无参数更新。以下为原脚本节选。

```python
# repro/predict_bdlo1.py:57–58,77–78,81–84
def inputs(seq):
    return seq[:2].clone(), seq[2:, 0, CLAMP].clone()

# predict 函数内，CLAMP = [0, 1, 11, 12]
sparse = initial.new_zeros(1, T, 3, 13, 3)
sparse[0, :, 0, CLAMP] = controls
with torch.no_grad():
    pos, vel = model.iterative_predict(
        T, initial[1:2][None].clone(), initial[:1][None].clone(), sparse,
        DT, parent, child1, child2, inference_1_batch=True)
```

`S:2216–2222` 只在第一次取两帧观测。调用时先传当前帧，再传上一帧，两者均为 `[1,1,3,13,3]`，时间轴只有一格。后续速度和内部角度状态在同一次调用中传递。`S:2353` 的历史位置变量在首步取 3915，之后由上一轮末尾缓存的预测位置赋值。

**验收结果**　以下结果来自本机日志，夹持点跟随检查仅针对强制输入的边界，不能反映自由节点精度。

| 调用 | 输出帧 | 时间 | 实际结果 |
|---|---|---|---|
| 独立 8 步冒烟 | 3917–3924 | 0.08 s | 位置、速度均有限，差分一致 |
| 主流程 8 → 498 | 3917–4414 | 4.98 s | 重新初始化后前 8 步位置逐值相等 |
| 主流程再调用 500 | 3917–4416 | 5.00 s | 前 498 步位置、速度与独立窗口逐值相等。全部 500 步四点位置与控制逐值相等 |

第 500 步的部分坐标如下，单位为 m，保留六位小数。子支 2 末端沿 Y 方向的偏离在俯视图更容易看出。单个时刻不能代表整条轨迹。

| 分支和局部节点 | 实测 (X, Y, Z) | 预测 (X, Y, Z) |
|---|---|---|
| 主干 6 | (0.228837, −0.326191, 0.359890) | (0.205822, −0.310013, 0.354052) |
| 子支 1 末端 4 | (0.474623, −0.118556, 0.227716) | (0.473975, −0.148723, 0.230964) |
| 子支 2 末端 3 | (−0.033270, −0.386493, 0.225688) | (−0.064877, −0.433363, 0.225951) |

**输出目录**　`repro/outputs/stage3/` 由本地 Git 忽略。无需把数据或图片放入源码提交。

- [完整数组](outputs/stage3/rollout_500.npz)、`rollout_8.npz`、`rollout_498.npz` 由预测脚本第 119–128 行保存。去掉批次轴后 `initial[2,3,13,3]`、`controls[T,4,3]`、`true/predicted/velocity[T,3,13,3]` 为 float64。`velocity` 是预测速度。`valid_mask[3,13]` 是布尔数组。`dt` 和 `time_s[T]` 以秒计，`frame_ids[T]`、`initial_frame_ids[2]` 和 `clamped_indices[4]` 为整数。第 k 步对应数组下标 k−1。
- [逐节点表](outputs/stage3/nodes_500.csv)由 `repro/visualize_bdlo1.py:18 coordinates` 写出，500 × 22 共 11,000 行。`branch=0/1/2` 依次为主干、子支 1、子支 2，`node` 是分支内零起始编号，`clamped` 标记边界。保留子支根，排除补零槽。若只看 20 个独立测点，排除两个子支的 `node=0`。正式评价如何加权留到阶段四。
- [三维动画](outputs/stage3/bdlo1_500.gif)与[第 500 步](outputs/stage3/frames/step_500.png)由同一文件 `render:30` 用 Matplotlib Agg 和 Pillow 12.0.0 绘制。蓝、橙、绿分别表示主干和两条子支，虚线空心为实测，实线实心为预测。固定视角，右侧为 XY 俯视。`frames/step_001.png` 至 `step_500.png` 每步一张。GIF 每四步取一帧，共 125 帧，每帧 40 ms。播放时长与模型计算耗时无关。
- [输入指纹](outputs/stage3/manifest_500.json)和 `manifest_8.json` 记录来源 SHA-256。日志有 [冒烟](outputs/stage3/smoke.log)、[预测](outputs/stage3/predict.log)、[绘图](outputs/stage3/render.log)、[回读](outputs/stage3/verify.log)。`repro/verify_bdlo1.py:10 verify` 核对两个短窗口、帧号、控制和每行坐标，校验全部 PNG 并将 GIF 逐帧与对应 PNG 的调色板转换结果逐像素比较，全部通过。初版指南快照为 `guide_before_stage3.md`。

**与论文的可比性**　[论文表 2](https://arxiv.org/html/2502.15037v6) 中 Dataset 1、BDLO 1 的 DEFT 为 1.44 ± 0.07 cm，跨评估轨迹及三个独立训练种子统计。本次一条轨迹、一个已发布权重、固定推理种子。500 步窗口跨文件，498 步才与训练脚本的单文件切片长度一致。`tests/shape_matching.py:118–127` 重建拼接弯曲刚度，`scripts/DEFT_train.py:1180–1184` 只读入状态字典，两条初始化路径尚未验证数值等价。阶段三保留作者工厂行为，六项派生量差异的影响仍待核实。未计算 RMSE、稳态耗时或论文差值，不能据此声称复现表 2。

### 2026-12-19 · 阶段四先行对比，单权重与论文表 2

在阶段三的 Conda 环境下，从仓库根目录执行以下命令。

```bash
set -eo pipefail
mkdir -p repro/outputs/comparison
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/repro/outputs/stage3/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu repro/compare_table2.py 2>&1 | tee repro/outputs/comparison/eval.log
python -Bu repro/summarize_table2.py 2>&1 | tee repro/outputs/comparison/summary.log
```

- 数据为 `dataset/BDLO1/eval/` 全部 24 个文件，无跨段扩展。沿用阶段三权重与推理种子。第一轮接入遇到作者模块依赖主程序全局变量及必传的 `vis_type`，已在复现入口显式提供。Theseus 提示默认未向量化，未改变其设置。
- `repro/compare_table2.py:15 build_eval` 临时拦截构造函数，取到训练脚本创建的评估模型即退出初始化，未执行训练循环或更新权重。直接加载完整检查点。按默认批量 24、Torch 路径调用 `iterative_sim`，损失钩子只读位置。S:967–983 仅提取受控点，S:1062–1066 仅首步读取实测初态，后续真值用于评分。阶段三的单条推理使用另一初始化入口和 Numba，因此另列同轨迹重算结果。
- `scripts/DEFT_train.py:39,769–772,1023,1212,1300` 和 S:1960–1970 的打印口径为每步对批次、39 个槽位及 XYZ 求位置均方误差，累加 498 步后除以 **500** 再开方。速度不参与。含 17 个填充槽和两个重复根。合批分数等于各轨迹分数的平方平均再开方，通常不同于逐条开方后算术平均。对保存坐标独立复算并与模型返回值核对。
- `repro/summarize_table2.py` 另算 20 个独立测点（含夹持点）的坐标 RMSE，分母用实际预测步数。三维距离均方根为它的 √3 倍。这两项只用于物理解读。500 步扩展窗口用 500 作分母。单权重轨迹间标准差采用总体定义，不能代替三个训练种子的统计。

| 样本及汇总 | 脚本口径 cm | 独立点坐标 cm | 独立点三维距离 cm |
|---|---:|---:|---:|
| 24 条合批 | 1.435694 | 1.954976 | 3.386118 |
| 24 条分别开方后取平均 | 1.341810 | 1.828024 | 3.166231 |
| track1244 第 5 段，批内提取 | 1.040600 | 1.416932 | 2.454198 |
| 同一段，阶段三单条 498 步 | 1.031100 | 1.404093 | 2.431960 |
| 阶段三单条扩展 500 步 | 1.033577 | 1.404588 | 2.432818 |

24 条各自分数范围 0.822063–2.621496 cm，轨迹间总体标准差 0.510651 cm。阶段三所用段在批量重算后按误差升序排第 9。合批分数比论文显示值 1.44 cm 低约 0.30%，保留两位小数相同。逐条算术平均低约 6.82%。论文表注涉及三个独立训练种子，本地仅一个两端抓取完整权重，无法核验作者未舍入的均值、原始汇总次序和 ±0.07 cm，不能据此认定逐帧预测相同。

结果见 [汇总](outputs/comparison/summary.csv)、[逐条](outputs/comparison/trajectories.csv)、[对比图](outputs/comparison/comparison.png)、[评估日志](outputs/comparison/eval.log)和[统计日志](outputs/comparison/summary.log)。完整批次预测与真值在同目录 eval24.npz。

### 2026-12-19 · 阶段四完成，分支误差、末端误差与 CPU 速度

**数据来源与复跑。** 精度评价直接使用阶段三 `rollout_500.npz`（track1244，Numba 单条，500 步）和上节 `eval24.npz`（Torch 批量，24 × 498 步）。原始权重、初态、控制和窗口定义见上两节。两类结果的样本范围、窗口长度、初始化和约束后端同时有别，不能把差值归因于单个因素。速度仅在单轨路径上重新实测。运行于 DEFT 根目录，复跑测速会刷新计时表，建议避免其他高负载程序并行。

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate DEFT
set -eo pipefail
mkdir -p repro/outputs/stage4
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/repro/outputs/stage4/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bu repro/benchmark_cpu.py 2>&1 | tee repro/outputs/stage4/cpu.log
python -Bu repro/evaluate_stage4.py 2>&1 | tee repro/outputs/stage4/evaluate.log
python -Bu repro/plot_stage4.py
```

**如何读数。** `repro/evaluate_stage4.py:13 measures` 对形状为 `[N,T,3,13,3]` 的预测减实测，先从 m 转 cm。对参与计算的 M 个节点，坐标 RMSE 为 √(Σ‖误差向量‖² / (N×T×M×3))。三维距离均方根去掉分母中的 3，是同一组点坐标 RMSE 的 √3 倍。逐帧固定步号，只沿轨迹、节点及对应坐标轴归约。末端取子支 1 的局部点 4、子支 2 的局部点 3。单轨逐步误差就是该点的欧氏距离。P95 将所选窗口内所有轨迹、时刻的距离合并后取第 95 百分位。相邻帧相关，P95 不能解释为装配成功率。

**分支和整体误差（cm）** 除首行脚本口径外，使用实际步数并排除补零槽。主干含连接根，子支只计独有节点。`errors.csv` 同时给出包含子支根的备选统计。`parent_free` 去除强制受控的 0、1、11、12，便于判断自由形变。

| 范围 | 单条坐标 RMSE | 24 条合批坐标 RMSE | 24 条合批三维距离 RMS |
|---|---:|---:|---:|
| 39 槽，按 500 作分母 | 1.034 | 1.436 | 不适用 |
| 20 个独立测点 | 1.405 | 1.955 | 3.386 |
| 主干全部 13 点 | 0.887 | 1.193 | 2.066 |
| 主干自由 9 点 | 1.066 | 1.433 | 2.483 |
| 子支 1 独有 4 点 | 1.937 | 3.071 | 5.319 |
| 子支 2 独有 3 点 | 2.176 | 2.596 | 4.497 |

**末端三维距离（cm）。** 最后一列取单条第 500 步，或 24 条第 498 步跨轨迹均方根。最大值为所有单帧中的最大距离。

| 轨迹和末端 | 平均 | RMS | P95 | 最大值 | 最后一步 |
|---|---:|---:|---:|---:|---:|
| 单条 1 | 4.209 | 4.708 | 7.666 | 8.089 | 3.035 |
| 单条 2 | 4.343 | 4.710 | 6.935 | 7.345 | 5.653 |
| 24 条末端 1 | 5.388 | 6.734 | 14.098 | 24.132 | 7.599 |
| 24 条末端 2 | 4.876 | 5.516 | 9.337 | 16.715 | 6.569 |

- 单轨两个末端峰值分别在 3.42 s 和 3.04 s。全批中最大个例分别出现在 `track34124123_block10` 第 358 步和 `track43213142_block7` 第 493 步。右侧时间曲线按步号跨轨迹汇总，峰值分别为 9.300 cm（3.04 s）和 6.636 cm（4.96 s），与单个极值分开理解。
- 沿子支从连接根到末端，24 条合批的逐点三维距离 RMS 依次为 2.72、3.48、4.49、5.96、6.73 cm 和 2.33、2.95、4.64、5.52 cm。主干四个受控点为零，自由点中最大为节点 5 的 3.22 cm。远端误差更突出，几何上局部转角偏差可在远端产生更大位移。当前实验无法区分根部平移、转动、弯曲或测量误差各自的贡献。
- `summarize:26` 每 100 步独立统计一次，批量最后一段 98 步。24 条的独立点坐标 RMSE 依次为 1.674、1.918、2.088、2.088、1.979 cm。末端 1 的距离 RMS 为 5.59、6.17、6.99、7.90、6.80 cm，末端 2 为 4.34、5.36、5.86、5.92、5.94 cm。误差总体随时域变长而上升，也会回落。各轨迹同一时刻对应的操作动作可能不同，不能据此确定漂移规律。

**CPU 计时。** `repro/benchmark_cpu.py:16 main` 在新进程内用阶段三的两帧初态和稀疏夹持输入，保持种子 1、CPU float64 主状态、批量 1 和 20 轮约束。Torch、Numba 和底层线程限制为 1。每轮重新加载模型，`perf_counter` 仅包围 `iterative_predict`，包含杆初始化、递推与输出堆叠，排除导入、权重加载、数据准备、校验和绘图。每轮预测均与阶段三相同长度的位置数组逐值一致。

- 冷启动 8 步耗时 12.469 s。`numba.core.event.TimingListener` 监听 `numba:compile`，按最外层事件区间累计 12.314 s，嵌套编译不重复相加。此数只覆盖模型调用内的 Numba 编译事件。随后 8 步、500 步预热分别为 0.135 s、8.833 s。以上三轮均排除。
- 5 轮稳态 × 500 步共 44.792 s，检测到的新增编译为 0 s。平均每步 17.917 ms，按总步数除总秒数为 55.81 Hz。各轮单步均值为 17.06–18.56 ms。平均预测 5 s 需 8.958 s。这里测的是连续递推的平均吞吐率，不能推出逐步最坏延迟。
- [论文 v6 表 2](https://arxiv.org/html/2502.15037v6) 的 BDLO 1 DEFT 时间列为 (0.825 ± 0.03) × 10⁻² s，即 8.25 ± 0.30 ms。按显示均值比较，本机耗时约 2.17 倍，超过 100 Hz 的 10 ms 预算。硬件、运行库、计时边界及重复方式未逐项对齐。论文跨训练种子，本机重复同一权重，不能把差距直接归因于算法。

**结果索引。** `analyze:41` 导出明细，`main:75` 复核前次汇总与独立节点加权恒等式。`repro/plot_stage4.py:26,53,73,91` 从 CSV 生成四图，未平滑曲线。

- [汇总](outputs/stage4/errors.csv) · [逐秒分窗](outputs/stage4/windows.csv) · [逐样本](outputs/stage4/batch_by_file.csv) · [分支及末端图](outputs/stage4/branches.png)
- [单条逐步](outputs/stage4/single_steps.csv) · [全批逐样本逐步](outputs/stage4/batch_steps.csv) · [按步号合批](outputs/stage4/batch_pooled_steps.csv) · [时间曲线](outputs/stage4/time_errors.png)。`dx/dy/dz` 为预测减实测的有符号分量。`slots_xyz_cm` 为真实步数分母下的槽位 RMSE，时间汇总后的 `script_cm` 才使用官方 500 分母。
- [单条逐点](outputs/stage4/single_nodes.csv) · [全批逐点](outputs/stage4/batch_nodes.csv) · [沿杆误差图](outputs/stage4/nodes.png)
- [计时明细](outputs/stage4/cpu_runs.csv) · [速度汇总](outputs/stage4/cpu_summary.csv) · [速度图](outputs/stage4/cpu.png) · [计时日志](outputs/stage4/cpu.log) · [精度日志](outputs/stage4/evaluate.log)

## 6. 修改和维护约定

| 日期 | 文件或配置 | 原因、影响与算法边界 |
|---|---|---|
| 12-15 | `.git/config`、`.git/info/exclude`、`.git/github_known_hosts` | 本机 SSH 443、上游推送保护、忽略输出。无算法变化 |
| 12-15 | `repro/environment_cpu.yml`、锁文件、依赖表、`check_environment.py`、`README_CN.md`、`environment_report.md` | 解决平台限制并验证预训练参数。只读检查，未改作者文件 |
| 12-16 | `repro/DEFT_REPRODUCTION_GUIDE.md` 初版 | 整理前两阶段、代码入口和论文对应。无算法变化 |
| 12-16 | `repro/predict_bdlo1.py` | 隔离训练，适配官方相对路径，屏蔽自由点真值，附加同一轨迹两帧。改变单条测试窗口长度，保留原 498 步对照。未改积分、GNN、约束或权重 |
| 12-16 | `repro/visualize_bdlo1.py`、`repro/verify_bdlo1.py` | 导出坐标和图形，首次绘图轴文字拥挤，调整缩放后重新渲染。回读检查，未改变预测数据 |
| 12-16 | 本指南和 `repro/README_CN.md` | 补齐阶段三命令、证据与协议差异，无算法变化 |
| 12-19 | compare_table2.py、summarize_table2.py、指南及 README_CN.md | 复用默认批量初始化与评估，读取预测和汇总，未改变作者算法 |
| 12-19 | benchmark_cpu.py、evaluate_stage4.py、plot_stage4.py、指南和 README_CN.md | 分离编译和稳态耗时，分解分支、末端及时域误差。只读预测数据与调用官方推理，未改模型或权重 |

后续每阶段结束先核对 Git 状态和源码行号，再更新第 1 节进度、第 2–4 节新增入口和映射、第 5 节实验与第 6 节修改记录。每次实验保留日期、命令、输入样本、权重、参数、输出路径、验收结果和与论文口径的差别。未经实测的内容明确标记待验证。新对话请先阅读本指南和对应阶段日志。

## 7. 面向机械工程研一的学习顺序

建议先打开第 500 步图，同时在 CSV 筛选 `step=500, branch=2, node=3`，对照第 5 节的实际坐标。然后读 `repro/predict_bdlo1.py:57–88`，试着说明为什么观察了四个夹持点仍然是开环预测。

1. 在纸上画出主干 0–12，标出两个连接点和四个夹持点。读 U:572、1184，解释为什么 20 个测点能组成 39 个槽位。
2. 跟踪一个自由节点。读 S:835、805、2333–2385、3113，写出受力、速度、位置、约束后速度的量纲。先掌握状态如何传递。
3. 追踪连接点 4。对照 N:103 和 546，解释为什么根部重合仍允许子支自由转动，再看惯量怎样分配转动修正。
4. 回头读 F:141、268、295。用两段杆区分弯曲和绕切线扭转，然后再看 Theseus 雅可比。现阶段可暂缓 IPOPT 和其他拓扑的特例。
