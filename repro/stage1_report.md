# DEFT 阶段一 · 本机环境与复现可行性

检查日期为 2026 年 12 月 15 日，时区为 Asia/Shanghai。目标是用本机 CPU 和官方预训练权重，在 BDLO 1、Dataset 1 的两端抓取场景做单条开环预测。

**本机具备用 CPU 做单条轨迹预测的硬件条件。** 程序入口明确使用 CPU，目标场景有对应的评估文件和完整模型。阶段一已完成，个人 Fork、官方仓库与本地复现分支的基线一致。独立软件环境留到阶段二配置。尚未运行 DEFT，不能由硬件规格推断实际频率、精度或规划耗时。

## 1. 本机实测

| 检查项 | 结果 | 对复现的影响 |
|---|---|---|
| 操作系统 | Ubuntu 24.04.5 LTS，Linux 6.8.0-155-generic，x86_64 | 与官方清单的 Linux 平台相符 |
| CPU | Intel Core i7-8700，3.20 GHz，6 物理核、12 线程，支持 AVX2、FMA 和 x86-64-v3 | 先按作者的单线程设置跑单条轨迹 |
| 内存 | 总计 15.54 GiB，检查时可用约 6.7 GiB，交换空间总计 2 GiB | 可用量会变化，避免一开始就加载全部训练窗口或并行跑多条轨迹 |
| 工作盘 | ext4，总容量约 162 GiB，检查时可用约 117 GiB | 有空间克隆仓库并创建独立环境 |
| GPU | GeForce RTX 3050，8192 MiB，驱动 595.112.07 | CPU 推理无需更换驱动 |
| CUDA | 宿主机驱动 API 初始化成功，枚举到 1 块 GPU。驱动报告支持到 13.2，未找到 `nvcc` 或常规 CUDA Toolkit 目录 | 未验证 PyTorch 的 CUDA 后端。驱动支持版本与 Toolkit 安装情况要分开记录，见 [NVIDIA 说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html) |
| Python 与包管理 | `/usr/bin/python3` 为 3.12.3。未发现 `python`、`pip`、`pip3`、Conda、Mamba 或 Micromamba 命令 | 计划在用户目录使用独立 Conda，保留系统 Python |
| 编译与辅助工具 | GCC/G++ 13.3.0，GNU Make 4.3，pkg-config 1.8.1，已装 build-essential 和 python3-dev。未发现 CMake、Ninja、FFmpeg 命令 | 优先预编译包。只有需要编译或导出相应视频格式时再补工具 |
| Git 与 SSH | Git 2.43.0，OpenSSH 9.6p1，Git 全局用户名和邮箱已设置，未发现 `gh` 或 `git-lfs` | GitHub 的 SSH 443 端口认证成功，未修改全局配置 |

系统 Python 的包元数据中未找到 torch、torchvision、pytorch3d、theseus-ai、numpy、numba、llvmlite、matplotlib、pandas、scipy、cyipopt。系统动态库缓存也未检出 IPOPT。本次未执行第三方库导入测试。

硬件结果来自 `/etc/os-release`、`uname`、`lscpu`、`nproc`、`/proc/meminfo`、`free`、`df`、`lspci`、`nvidia-smi` 和 CUDA 驱动 API。受限执行环境内 NVIDIA 驱动不可见，GitHub 域名解析失败。上表使用随后在同一台 Ubuntu 宿主机复核的结果。

## 2. Git 基线与验收结果

- 克隆前在工作目录、用户主目录、常用软件目录、共享盘及可读的 Windows 用户目录中按仓库名、Git 元数据和特征源文件检索，未发现已有 DEFT 工作副本。现有其他项目保持原样。
- 已用 `git ls-remote --symref https://github.com/roahmlab/DEFT.git HEAD` 核实[官方仓库](https://github.com/roahmlab/DEFT)。默认分支是 `master`，检查时的提交为 [`fe66a24058fc3e7ae8bf7a95a89a547775bea620`](https://github.com/roahmlab/DEFT/commit/fe66a24058fc3e7ae8bf7a95a89a547775bea620)。
- HTTPS 可读。SSH 22 端口连接被关闭，使用 `ssh.github.com:443` 并校验 [GitHub 公布的 Ed25519 主机公钥](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints) 后，认证到账户 `108wzr`。无需另建 SSH 密钥。
- 已在 GitHub 页面核实 [108wzr/DEFT](https://github.com/108wzr/DEFT) 的父仓库为 `roahmlab/DEFT`。个人远端仅有 `master`。已从个人 Fork 完整克隆到 [DEFT](../)，占用约 705 MiB。本报告原件保存在仓库外，方便保持初始工作区干净。

| 检查项 | 结果 |
|---|---|
| 默认分支与提交 | `origin/HEAD` 与 `upstream/HEAD` 均指向各自的 `master`。本地 `master` 跟踪 `origin/master`，保留原始代码 |
| 当前复现分支 | 本地已创建并切换到 `repro/bdlo1-baseline`。与 `master`、`origin/master`、`upstream/master` 四者提交完全相同。未发布复现分支 |
| 个人仓库 `origin` | 拉取地址为 `https://github.com/108wzr/DEFT.git`，推送地址为 `ssh://git@ssh.github.com:443/108wzr/DEFT.git`。已通过该 SSH 地址只读查询远端分支 |
| 官方仓库 `upstream` | 从 `https://github.com/roahmlab/DEFT.git` 拉取成功。另有 `upstream/web`，不参与基线。推送地址设置为本机无效仓库 `file:///dev/null`，防止通过该远程名误推 |
| 本地保护 | `remote.pushDefault=origin`，`push.default=simple`。SSH 主机公钥记录于本仓库的 `.git/github_known_hosts`，未改全局设置。通过 `.git/info/exclude` 在本地忽略 `repro/outputs/`，对模拟 CSV 路径的忽略检查已通过 |
| 完整性 | 非浅克隆，基线历史 124 个提交。严格模式 Git 对象校验通过。逐文件比对 925 个工作区文件的 Git 对象哈希，全部与基线一致，无 Git LFS 指针或待初始化子模块 |
| 工作区 | 暂存区和工作区均无变动。相对 `upstream/master` 领先、落后均为 0。未执行任何推送或新增提交 |

以下命令可在本地 `DEFT/` 目录复查，均不执行推送。

```bash
git status --short --branch
git branch -avv
git remote -v
git config --local --get remote.pushDefault
git rev-parse HEAD master origin/master upstream/master
git rev-list --left-right --count upstream/master...HEAD
git fsck --full --strict --no-dangling
git check-ignore -v repro/outputs/prediction.csv
```

## 3. 官方要求和本机风险

以下依据固定提交的 [README](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/README.md) 和 [environment.yml](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/environment.yml)。作者使用 `pytorch`、`nvidia`、`conda-forge` 三个渠道，环境名为 `DEFT`。README 给出 PyTorch 2.5.1 以上的要求，具体版本以清单和实际导入为准。

| 模块 | 作者清单固定的版本 | 阶段一判断 |
|---|---|---|
| Python 与 PyTorch | Python 3.11.14，PyTorch 2.8.0 CPU MKL，libtorch 2.8.0 CPU MKL | [训练与评估入口](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/scripts/DEFT_train.py#L1278-L1340) 指定 CPU，限制 PyTorch 和数学库线程数为 1 |
| 三维旋转与材料角求解 | PyTorch3D 0.7.7 CPU，Theseus-AI 0.2.3 CPU | [PyTorch3D](https://api.anaconda.org/release/conda-forge/pytorch3d/0.7.7) 和 [Theseus-AI](https://api.anaconda.org/release/conda-forge/theseus-ai/0.2.3) 的指定构建均声明支持 PyTorch 2.8 系列 |
| 数值计算 | NumPy 2.3.4，Numba 0.62.1，llvmlite 0.45.1，SciPy 1.16.3 | 指定 NumPy 和 llvmlite 在该 [Numba 构建](https://api.anaconda.org/release/conda-forge/numba/0.62.1) 的依赖范围内 |
| 数据与绘图 | Matplotlib 3.10.7，README 另列 Pandas | [util.py](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/deft/utils/util.py#L1-L14) 顶层导入 Pandas，YAML 未显式列出。必须检查最终环境能否导入并读取官方文件 |
| 形状匹配规划 | IPOPT 3.14.19，cyipopt 1.6.1 | [shape_matching.py](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/tests/shape_matching.py#L17-L29) 单独检查 cyipopt，基础预测优先 |

**最可能影响安装的是 CPU 构建锁定。** 清单第 9 行固定 `_x86_64-microarch-level=3=2_zen3`。[对应构建元数据](https://api.anaconda.org/release/conda-forge/_x86_64-microarch-level/3) 要求 `__archspec 1 zen3`，与本机 Intel CPU 不同。先检查 Conda 的实际识别和求解结果，若这一项阻塞，仅在复现副本中放宽此构建限制，保留架构等级 3。不要伪装 CPU 型号。

清单还同时固定了 CPU 版 PyTorch、PyTorch3D 和 Theseus，以及 CUDA 11.8、cuDNN、`pytorch-cuda`、`pytorch-mutex=cuda` 等。可能增加下载量和求解难度，尚未实际试算。清单里的 [torchvision 0.24.0 指定构建](https://api.anaconda.org/release/conda-forge/torchvision/0.24.0) 为 `cpu_py311_h1a467ce_2`，其元数据要求 PyTorch 2.8 系列，暂保留该组合。包元数据检查无法替代实际导入测试。

## 4. BDLO 1 两端抓取的关键边界

1. [官方评估目录](https://github.com/roahmlab/DEFT/tree/fe66a24058fc3e7ae8bf7a95a89a547775bea620/dataset/BDLO1/eval) 列出 24 个不同的 `.pkl` 文件，按文件名计算各含 500 个帧号。[权重目录](https://github.com/roahmlab/DEFT/tree/fe66a24058fc3e7ae8bf7a95a89a547775bea620/save_model/BDLO1) 列出 `DEFT_ends_1_pretrained_full_model.pth`，与[脚本选取的路径](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/scripts/DEFT_train.py#L961-L984)一致。本地已核对这 24 个评估文件，每个 570,240 字节，完整模型为 1,659,557 字节。均与基线 Git 对象一致。尚未反序列化数据或加载权重，张量维度和模型兼容性待阶段二验证。文件名中的 `wo_residual` 表示移除残差，不能用它代表关闭分支方向约束。
2. **500 帧与 500 次预测需要分别记录。** [官方入口](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/scripts/DEFT_train.py#L32-L39) 定义 `eval_time_horizon = total_time - 2`。[数据加载器](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/deft/utils/util.py#L1184-L1244) 用第 0、1 帧初始化，目标为第 2 至 499 帧，共 498 次递推，按 0.01 s 步长为 4.98 s。另需核对[评估日志的分母](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/scripts/DEFT_train.py#L1193-L1215)，脚本打印 RMSE 时除以 `total_time`。
3. 严格做 500 次有真值对照的递推需要至少 502 帧连续记录。两端抓取评估目录中，`kinova_and_panda_track1244` 的 block5 与 block6 帧号为 3915–4414 和 4415–4914，可作为候选。要先验证同次采集、坐标系、时间与夹持输入连续，再决定能否取连续窗口。若成立，应将这一扩展实验与作者默认的单文件评估分开报告。拒绝补帧、重复末帧或把初始化计入预测步数。
4. 现有 `scripts/DEFT_train.py` 即使加载权重仍进入训练流程，`scripts/read_results.py` 用于读已有日志。后续可优先验证 [DEFT_sim.iterative_predict](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/deft/core/DEFT_sim.py#L2107-L2142)。它将整个 `clamped_positions` 交给 GNN，须像 [iterative_sim](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/deft/core/DEFT_sim.py#L966-L984) 那样只填入主干两端夹持点，其余清零。后续自由节点真值只用于评分。还需注明控制来自数据中的夹持点轨迹，不能擅自称为独立的机器人指令日志。

## 5. 阶段二操作方案（尚未执行）

1. 在已核对的复现分支上检查完整依赖和实际导入，保留官方清单。用户目录安装 Miniforge，避免更改系统 Python 与全局 shell 配置。
2. 先以 `conda info` 确认架构，执行 `conda env create --dry-run -f environment.yml` [试算](https://docs.conda.io/projects/conda/en/stable/commands/env/create.html)，记录冲突、下载量和包构建。
3. 若有冲突，在 `repro/` 另存最小调整版清单并记录差异。优先处理 Zen 3 锁定和 Pandas，再根据求解结果判断是否精简 CUDA 或暂缓规划组件。保持数值库和核心模型版本稳定。
4. 创建独立 `DEFT` 环境。导入 torch、pytorch3d.transforms、theseus、numba、numpy、pandas、matplotlib 及官方加载器与仿真类，单独记录 cyipopt 和 IPOPT 状态。保存环境导出与失败日志。
5. 在已验证的官方文件上核实数据内容、张量维度和权重键，记录缺失键或多余键。阶段二结束时再汇报，预测留到阶段三。

### 本次核对用的 SHA-256

| 固定提交的文件 | SHA-256 |
|---|---|
| `README.md` | `6c632b282bee289f102697f2fd01940d75fa39dd78715185fab0faa3f85d70f0` |
| `environment.yml` | `740ffbf0318f4e27eb58a54fc1813a2a06a527d1ed8fda928e32a2f8c501f9b4` |
| `save_model/BDLO1/DEFT_ends_1_pretrained_full_model.pth` | `8ce5d6c736edfd246506d0458efd95f852e0e6d2dd07fae01c798462209fbc9a` |
