"""BDLO 1 Dataset 1 单轨迹开环预测。先短测，再核对原窗口与扩展窗口。"""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
import random
import runpy
import sys

from check_environment import BASELINE, CKPT, EVAL, ROOT, check_files, require
import numpy as np
import pandas as pd
import torch
from deft.utils.util import Eval_DEFTData

OUT = ROOT / "repro/outputs/stage3"
FILES = [EVAL / f"BDLO_data_kinova_and_panda_track1244_block{block}_frames{start}to{start+499}.pkl"
         for block, start in [(5, 3915), (6, 4415)]]
CLAMP = [0, 1, 11, 12]
DT = 0.01
VALID = np.arange(13)[None, :] < np.array([13, 5, 4])[:, None]


def load_sequence():
    check_files()
    with chdir(ROOT / "scripts"):
        data = Eval_DEFTData(1, 13, (5, 4), 3, [4, 8], 24, 500, 498, "cpu", bdlo5=False)
    chunks = []
    for prev, cur, target in data:
        require(torch.equal(prev[1:], cur[:-1]) and torch.equal(cur[1:], target[:-1]),
                "时间切片不一致")
        chunks.append(torch.cat((prev[:1], cur[:1], target)))
    selected = []
    for path in FILES:
        # Match by all 20 measured nodes. Never rely on glob order.
        raw = torch.tensor(pd.read_pickle(path)).view(3, 500, 20).permute(1, 2, 0)
        xyz = torch.stack((-raw[..., 2], -raw[..., 0], raw[..., 1]), dim=-1)
        matches = [x for x in chunks if torch.equal(
            torch.cat((x[:, 0], x[:, 1, 1:5], x[:, 2, 1:4]), dim=1), xyz)]
        require(len(matches) == 1, f"无法唯一确定轨迹 {path}")
        selected.append(matches[0])
        print("已匹配", path.name)
    seq = torch.cat(selected)
    require(torch.isfinite(seq).all() and seq.dtype == torch.float64, "输入异常")
    require(torch.equal(seq[:, 0, [4, 8]], seq[:, 1:, 0]), "子分支根不匹配")
    # Check the seam of two consecutive blocks. No smoothing or resampling.
    points = torch.cat((seq[:, 0], seq[:, 1, 1:5], seq[:, 2, 1:4]), dim=1).numpy()
    for order in (1, 2):
        delta = np.linalg.norm(np.diff(points, n=order, axis=0), axis=-1)
        seam = delta[500-order:500].max()
        within = np.delete(delta, np.s_[500-order:500], axis=0)
        print(f"{order} 阶差分范数 (m) 跨界最大 {seam:.9f} 段内 P99 {np.percentile(within,99):.9f} 最大 {within.max():.9f}")
        require(0 < seam <= within.max(), "跨段运动异常，暂停")
    return seq[:502].clone()


def inputs(seq):
    return seq[:2].clone(), seq[2:, 0, CLAMP].clone()


def predict(initial, controls):
    """Only two full observations and four points per command can enter here."""
    T = len(controls)
    require(initial.shape == (2, 3, 13, 3) and controls.shape == (T, 4, 3), "输入形状异常")
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    setup = runpy.run_path(str(ROOT / "tests/shape_matching.py"))["setup_deft_sim"]
    model, _, parent, child1, child2 = setup(load_checkpoint=str(CKPT))
    model.eval()
    weights = torch.load(CKPT, weights_only=True, map_location="cpu")
    state = model.state_dict()
    require(set(dict(model.named_parameters())) <= set(weights)
            and all(torch.equal(state[k], v) for k, v in weights.items()), "模型参数不匹配")
    require(model.clamp_parent and not model.clamp_child1 and not model.clamp_child2
            and (model.parent_clamped_selection % 13).tolist() == CLAMP, "夹持设置异常")
    sparse = initial.new_zeros(1, T, 3, 13, 3)
    sparse[0, :, 0, CLAMP] = controls
    require(torch.equal(sparse[0, :, 0, CLAMP], controls)
            and torch.count_nonzero(sparse) == torch.count_nonzero(controls), "非夹持点输入泄漏")
    with torch.no_grad():
        pos, vel = model.iterative_predict(
            T, initial[1:2][None].clone(), initial[:1][None].clone(), sparse,
            DT, parent, child1, child2, inference_1_batch=True)
    for x in (pos, vel):
        require(x.shape == (1, T, 3, 13, 3) and x.dtype == torch.float64
                and torch.isfinite(x).all(), "输出形状、类型或数值异常")
    return pos[0], vel[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    print("运行", sys.executable, *sys.argv, "torch", torch.__version__)
    seq = load_sequence()
    # Replace all future unobserved positions by NaN and check the two inputs.
    masked = seq.clone()
    masked[2:] = float("nan")
    masked[2:, 0, CLAMP] = seq[2:, 0, CLAMP]
    require(all(torch.equal(a, b) for a, b in zip(inputs(seq), inputs(masked))), "依赖未来自由点")
    print("未来非控制位置全部设为 NaN，输入一致")
    prefix = None
    for T in ([8] if args.smoke_only else [8, 498, 500]):
        print(f"开始 {T} 步，CPU float64，dt={DT} s")
        initial, controls = inputs(masked[:T+2])
        pos, vel = predict(initial, controls)
        diff_vel = torch.diff(torch.cat((initial[1:], pos)), dim=0) / DT
        torch.testing.assert_close(vel, diff_vel, rtol=1e-10, atol=1e-10)
        if prefix is not None:
            require(torch.equal(pos[:len(prefix)], prefix), "重复窗口预测不一致")
            print(f"前 {len(prefix)} 步位置逐值相等")
        prefix = pos.clone()
        gap = torch.linalg.vector_norm(pos[:, 0, CLAMP] - controls, dim=-1).max().item()
        path = OUT / f"rollout_{T}.npz"
        np.savez_compressed(path, initial=initial.numpy(), controls=controls.numpy(),
                            clamped_indices=CLAMP, true=seq[2:T+2].numpy(), predicted=pos.numpy(),
                            velocity=vel.numpy(), valid_mask=VALID, dt=DT,
                            time_s=np.arange(1, T+1)*DT, frame_ids=np.arange(3917, 3917+T),
                            initial_frame_ids=[3915, 3916])
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved["predicted"], pos.numpy())
            np.testing.assert_array_equal(saved["true"], seq[2:T+2].numpy())
        print(f"PASS {path.name} {tuple(pos.shape)} 速度差分通过，夹持位置最大偏差 {gap:.9g} m")
    meta = dict(baseline=BASELINE, seed=1, device="cpu", dt=DT, steps=T,
                source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                               for p in FILES + [CKPT]})
    (OUT / f"manifest_{T}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
