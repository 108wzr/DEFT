"""阶段二验收。只加载官方 BDLO 1 两端抓取数据和权重，不训练、不递推动力学。"""
import hashlib
import importlib
import importlib.metadata as metadata
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "fe66a24058fc3e7ae8bf7a95a89a547775bea620"
CKPT = ROOT / "save_model/BDLO1/DEFT_ends_1_pretrained_full_model.pth"
EVAL = ROOT / "dataset/BDLO1/eval"
sys.path.insert(0, str(ROOT))
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_files():
    # Verify before reading any pickle. Eval_DEFTData uses glob('*').
    tree = subprocess.check_output(
        ["git", "ls-tree", "-rz", BASELINE, "--", "dataset/BDLO1/eval",
         str(CKPT.relative_to(ROOT))], cwd=ROOT)
    expected = {}
    for entry in tree.decode().strip("\0").split("\0"):
        attr, name = entry.split("\t", 1)
        expected[ROOT / name] = attr.split()[-1]
    paths = sorted(EVAL.glob("*.pkl"))
    require(len(paths) == 24 and set(EVAL.glob("*")) == set(paths), "评估目录不符合基线")
    require(set(expected) == set(paths + [CKPT]), "文件列表与基线不同")
    for path, sha in expected.items():
        data = path.read_bytes()
        require(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == sha,
                f"与指定提交不同，停止读取 {path}")
    print(f"Git 文件校验通过，{len(paths)} 个评估文件，权重 SHA-256",
          hashlib.sha256(CKPT.read_bytes()).hexdigest())


def main():
    print("Python", sys.version, sys.executable)
    check_files()
    for pkg, mod in [
        ("torch", "torch"), ("torchvision", "torchvision"),
        ("pytorch3d", "pytorch3d.transforms"), ("theseus-ai", "theseus"),
        ("numba", "numba"), ("llvmlite", "llvmlite"), ("numpy", "numpy"),
        ("scipy", "scipy"), ("pandas", "pandas"), ("matplotlib", "matplotlib.pyplot"),
        ("tqdm", "tqdm"), ("scikit-sparse", "sksparse.cholmod"),
        ("cyipopt", "cyipopt"), ("pytest", "pytest"),
        ("semantic-version", "semantic_version"), ("torchkin", "torchkin"),
        ("urdfdom-py", "urdf_parser_py.urdf"),
    ]:
        module = importlib.import_module(mod)
        try:
            version = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            version = getattr(module, "__version__", "见 Conda 清单")
        print("导入通过", mod, version)
    import numpy as np
    import torch
    import cyipopt
    from pytorch3d import _C
    from pytorch3d.transforms import axis_angle_to_quaternion
    from deft.solvers.constraints_enforcement_numba import _axis_angle_to_quaternion
    from deft.utils.util import Eval_DEFTData
    import theseus as th
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("Torch CUDA build", torch.version.cuda, "available", torch.cuda.is_available(),
          "MKL", torch.backends.mkl.is_available(), "IPOPT", cyipopt.IPOPT_VERSION)
    print("原生扩展及求解器接口", Path(_C.__file__).name,
          th.LevenbergMarquardt.__name__, cyipopt.Problem.__name__)
    require(torch.version.cuda is None and torch.backends.mkl.is_available(), "CPU MKL 构建不匹配")
    for source in sorted((ROOT / "deft").rglob("*.py")):
        if source.name == "__init__.py":
            continue
        name = ".".join(source.relative_to(ROOT).with_suffix("").parts)
        importlib.import_module(name)
        print("导入通过", name)

    # The upstream loader resolves ../dataset against the current directory.
    original = Path.cwd()
    try:
        os.chdir(ROOT / "scripts")
        dataset = Eval_DEFTData(1, 13, (5, 4), 3, [4, 8], 24, 500, 498, "cpu", bdlo5=False)
    finally:
        os.chdir(original)
    require(len(dataset) == 24, "评估文件数量错误")
    for previous, current, target in dataset:
        for x in (previous, current, target):
            require(x.shape == (498, 3, 13, 3) and x.dtype == torch.float64
                    and torch.isfinite(x).all(), "形状、精度或数值异常")
        require(torch.equal(previous[1:], current[:-1]) and
                torch.equal(current[1:], target[:-1]), "轨迹切片未对齐")
    print("Eval_DEFTData", len(dataset), "条，每条 3 个张量", tuple(target.shape), target.dtype)
    # Verify headless 3D rendering in memory with the first parent rod.
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.plot(*dataset[0][0][0, 0].numpy().T)
    fig.canvas.draw()
    print("Matplotlib 三维画布渲染通过", plt.get_backend())
    plt.close(fig)
    # Only use the factory. Never call the planning entry point or optimizer.
    setup = runpy.run_path(str(ROOT / "tests/shape_matching.py"))["setup_deft_sim"]
    model, *_ = setup(load_checkpoint=str(CKPT))
    model.eval()
    weights = torch.load(CKPT, map_location="cpu", weights_only=True)
    state = model.state_dict()
    missing, unused = set(state) - set(weights), set(weights) - set(state)
    print("权重键", len(weights), "缺少", sorted(missing), "多余", sorted(unused))
    require(not unused and missing <= {"GNN_tree.adjacency_batch"}, "权重键不兼容")
    require(set(dict(model.named_parameters())) <= set(weights), "存在未加载参数")
    for key, t in weights.items():
        require(t.device.type == "cpu" and t.dtype == state[key].dtype and
                torch.isfinite(t).all() and torch.equal(state[key], t), f"加载值异常 {key}")
    print("全部参数逐项一致，学习权重", model.learning_weight.item())
    # Read-only diagnostic: derived tensors are not state_dict entries.
    f = model.DEFT_func
    checks = {
        "mass_matrix": (model.mass_matrix[..., 0, 0], model.mass_diagonal),
        "parent_MOI_matrix": (model.parent_MOI_matrix.diagonal(dim1=-2, dim2=-1), model.p_DLO_diagonal),
        "children_MOI_matrix": (model.children_MOI_matrix.diagonal(dim1=-2, dim2=-1), model.c_DLO_diagonal),
        "bend_stiffness_last_unsq": (f.bend_stiffness_last_unsq.squeeze(-1), f.bend_stiffness[0, :, :-1]),
        "bend_stiffness_next_unsq": (f.bend_stiffness_next_unsq.squeeze(-1), f.bend_stiffness[0, :, 1:]),
        "twist_stiffness_unsq": (f.twist_stiffness_unsq, f.twist_stiffness[0, :, 1:]),
    }
    for name, (a, b) in checks.items():
        delta = (a.detach() - b.detach()).abs().max().item()
        print("WARN" if delta else "OK", "派生量与加载参数的最大绝对差", name, delta)
    # Exercise the repository's compiled math without taking a dynamics step.
    axis = model.rod_axis_angle.detach()[0].contiguous()
    v = th.Vector(tensor=axis.reshape(1, 3))
    expected = axis_angle_to_quaternion(v.tensor)[0].numpy()
    start = time.perf_counter()
    actual = _axis_angle_to_quaternion(axis.numpy())
    print("仅四元数函数首次调用含 JIT (s)", time.perf_counter() - start)
    require(bool(_axis_angle_to_quaternion.nopython_signatures), "Numba 未编译")
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    print("PASS 阶段二环境、数据、参数和基础运算检查完成，未运行预测或规划。")


if __name__ == "__main__":
    main()
