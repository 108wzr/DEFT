# DEFT 本地复现 · BDLO 1 两端抓取

截至 2026 年 12 月 19 日，已完成阶段四。单条轨迹已在 CPU 上连续预测 500 步，未训练或规划。项目交接、论文公式、函数行号、运行命令和实验记录统一维护在 [DEFT 复现与代码学习指南](DEFT_REPRODUCTION_GUIDE.md)。本次复现到阶段四结束。图表与数据链接需在本地运行相应程序后打开。

## 阶段四评价

[误差汇总](outputs/stage4/errors.csv) · [时间曲线](outputs/stage4/time_errors.png) · [逐节点图](outputs/stage4/nodes.png) · [CPU 测速](outputs/stage4/cpu_runs.csv)。双端抓取 24 条合批的末端三维距离均方根为 6.73、5.52 cm。单轨 CPU 平均 17.92 ms/步，55.81 Hz，已排除 12.314 s 首次编译和预热。复跑命令和计时边界见指南第 5 节。未进入阶段五。

## 阶段三结果和复跑

在本机打开[动画](outputs/stage3/bdlo1_500.gif)、[第 500 步三维图](outputs/stage3/frames/step_500.png)、[逐节点 CSV](outputs/stage3/nodes_500.csv) 或 [NPZ 数组](outputs/stage3/rollout_500.npz)。完整复跑命令见指南第 5 节。结果目录已忽略，重新克隆后需在本机生成。

使用官方轨迹 1244 的两帧初态和四个夹持点序列。原始单文件可递推 498 步，500 步窗口另取同一轨迹下一段开头两帧。两次递推前 498 步一致。2026 年 12 月 19 日补充[单权重 RMSE 对比](outputs/comparison/summary.csv)，24 条合批 1.435694 cm。见指南第 5 节，稳态计时见下。加载后六项派生张量与对应参数不完全一致，见[环境报告](environment_report.md#派生量检查)。

## 在当前电脑上复查

在 Ubuntu 的 Bash 终端运行以下命令。环境已安装，无需再次创建。

```bash
cd DEFT  # 从克隆目录的上一级进入
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate DEFT
mkdir -p repro/outputs/stage2
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="$PWD/repro/outputs/stage2/matplotlib"
set -o pipefail
python -Bu repro/check_environment.py 2>&1 | tee repro/outputs/stage2/recheck.log
```

[检查脚本](check_environment.py) 会比对指定提交的 Git 文件哈希，然后读取 24 个官方评估文件，加载预训练模型，测试三维离屏画布、PyTorch3D 和 Numba 四元数函数。脚本内部处理了官方数据加载器的相对路径。它只调用 `tests/shape_matching.py` 中的模型初始化函数，不启动规划、预热或训练循环。

日志末尾的 `PASS` 表示环境、数据、可学习参数和基础算子通过检查。`WARN` 记录派生张量差异。阶段三沿用官方初始化，差异对精度的影响仍待验证。运行原仓库的 `scripts/DEFT_train.py` 会进入训练流程，不用它验收环境。

## 需要重建时

在仓库根目录加载上面的 Conda shell 函数后，以下命令二选一即可。这里用另一个名称以免覆盖已有环境。本机没有执行第二次安装。

```bash
# 本机精确构建，包含 Skylake 架构选择
conda create -n DEFT_rebuild --file repro/conda-linux-64.lock
```

```bash
# Linux x86-64-v3 平台，允许 Conda 根据实际 CPU 选择对应的微架构构建
conda env create -n DEFT_rebuild -f repro/environment_cpu.yml
```

重建后执行 `conda activate DEFT_rebuild` 并运行同一检查脚本。所有依赖由 Conda 安装。[Python 包列表](python-packages.txt)仅供核对版本，不能作为 pip 重装清单。完整变更见[逐包对照表](dependency_diff.csv)。本地运行日志保存在 `repro/outputs/stage2/`，此目录已由本机 Git 忽略。
