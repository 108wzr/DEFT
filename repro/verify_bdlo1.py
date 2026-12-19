"""单独回读阶段三文件，核实帧号、控制、坐标与渲染完整性。"""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageSequence

OUT = Path(__file__).resolve().parent / "outputs/stage3"


def verify():
    with np.load(OUT / "rollout_500.npz") as data:
        d = dict(data)
    equal = np.testing.assert_array_equal
    equal(d["initial_frame_ids"], [3915, 3916])
    equal(d["frame_ids"], np.arange(3917, 4417))
    equal(d["time_s"], np.arange(1, 501)*0.01)
    equal(d["clamped_indices"], [0, 1, 11, 12])
    equal(d["controls"], d["true"][:, 0, d["clamped_indices"]])
    equal(d["controls"], d["predicted"][:, 0, d["clamped_indices"]])
    for T in (8, 498):
        with np.load(OUT / f"rollout_{T}.npz") as shorter:
            equal(shorter["initial"], d["initial"])
            for key in ("predicted", "true", "controls", "velocity", "frame_ids", "time_s"):
                equal(shorter[key], d[key][:T])
    print("PASS 帧号、时间、夹持点及两组短窗口的全部位置和速度")
    with (OUT / "nodes_500.csv").open() as f:
        rows = np.array(list(csv.reader(f))[1:], dtype=float)
    equal(rows.shape, (11000, 12))
    i, b, j = np.nonzero(np.broadcast_to(d["valid_mask"], (500, 3, 13)))
    equal(rows[:, :6], np.column_stack((i+1, d["frame_ids"][i], np.round(d["time_s"][i], 2),
                                        b, j, (b == 0) & np.isin(j, d["clamped_indices"]))))
    equal(rows[:, 6:9], d["true"][i, b, j])
    equal(rows[:, 9:], d["predicted"][i, b, j])
    print("PASS 11000 行 CSV 与 NPZ 逐值匹配")
    for step in range(1, 501):
        with Image.open(OUT / f"frames/step_{step:03d}.png") as frame:
            equal(frame.size, (1200, 700))
            frame.verify()
    with Image.open(OUT / "bdlo1_500.gif") as gif:
        equal(gif.n_frames, 125)
        for n, frame in enumerate(ImageSequence.Iterator(gif), 1):
            equal(frame.info["duration"], 40)
            with Image.open(OUT / f"frames/step_{4*n:03d}.png") as png:
                quantized = png.quantize(128, method=Image.Quantize.FASTOCTREE)
                equal(np.asarray(frame.convert("RGB")), np.asarray(quantized.convert("RGB")))
    print("PASS 500 张 PNG，125 帧 GIF 对应第 4、8、…、500 步，每帧 40 ms")


if __name__ == "__main__":
    verify()
