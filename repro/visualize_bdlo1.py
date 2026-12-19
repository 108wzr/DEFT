"""从阶段三 NPZ 生成三维视图、俯视图和逐节点坐标表。"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "outputs/stage3"
COLORS = ("#2453ad", "#bf4e0c", "#00816b")
INK = "#172d48"
LENGTHS = (13, 5, 4)


def coordinates(d):
    with (OUT / "nodes_500.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "frame", "time_s", "branch", "node", "clamped",
                         "true_x_m", "true_y_m", "true_z_m", "pred_x_m", "pred_y_m", "pred_z_m"])
        for i, frame in enumerate(d["frame_ids"]):
            for b, j in zip(*np.nonzero(d["valid_mask"])):
                writer.writerow([i+1, frame, f'{d["time_s"][i]:.2f}', b, j,
                                 int(b == 0 and j in d["clamped_indices"]),
                                 *d["true"][i, b, j], *d["predicted"][i, b, j]])


def render(d):
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#94a5bb",
                         "xtick.color": "#456078", "ytick.color": "#456078", "font.size": 10})
    fig = plt.figure(figsize=(12, 7), dpi=100)
    ax = fig.add_axes([-.055, .049, .735, .88], projection="3d", proj_type="ortho")
    top = fig.add_axes([.665, .21, .305, .32])
    ax.view_init(elev=19, azim=-68)
    xyz = np.concatenate([d[key][:, d["valid_mask"]] for key in ("true", "predicted")])
    bounds = np.array([xyz.min((0, 1))-.035, xyz.max((0, 1))+.035])
    ax.set_box_aspect(bounds[1]-bounds[0], zoom=1.04)
    for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), "XYZ"):
        axis.set_label_text(label + "  (m)")
        axis.set_pane_color((.962, .976, .99, 1))
        axis._axinfo["grid"].update(color="#d4dfeb", linewidth=.65)
        axis.set_major_locator(MultipleLocator(.2))
    ax.set(xlim=bounds[:, 0], ylim=bounds[:, 1], zlim=bounds[:, 2])
    top.set(xlim=bounds[:, 0], ylim=bounds[:, 1], aspect="equal", xlabel="X  (m)", ylabel="Y  (m)")
    for axis in (top.xaxis, top.yaxis):
        axis.set_major_locator(MultipleLocator(.2))
    top.grid(color="#d4dfeb", linewidth=.65)
    top.set_axisbelow(True)
    fig.text(.038, .921, "BDLO 1    /    双端抓取开环预测", fontsize=20, weight="bold")
    fig.text(.04, .866, "Dataset 1     ·     轨迹 1244     ·     采样间隔 0.01 s", fontsize=12)
    stamp = fig.text(.963, .92, "", ha="right", fontsize=18, weight="bold")
    fig.text(.665, .545, "俯视图", fontsize=13, weight="bold")
    for j, (name, color) in enumerate(zip(("主干", "子支 1", "子支 2"), COLORS)):
        x = .665 + j*.108
        fig.text(x, .812, "●  " + name, color=color, fontsize=13, weight="bold")
    artists = []
    for key, label, style, ms, lw, y in [("true","实测", "--", 8, 1.8, .745),
                                           ("predicted","预测", "-", 4, 2.5, .685)]:
        def looks(color, scale):
            return dict(color=color, ls=style, lw=lw*scale, marker="o", ms=ms*scale,
                        mew=1.2*scale, mfc="white" if key=="true" else color)
        fig.add_artist(Line2D([.67, .737], [y, y], transform=fig.transFigure, **looks(INK, 1)))
        fig.text(.758, y, label, va="center", fontsize=12)
        for b, color in enumerate(COLORS):
            line, = ax.plot([], [], [], **looks(color, 1))
            plan, = top.plot([], [], **looks(color, .67))
            artists.append((d[key][:, b, :LENGTHS[b]], line, plan))
    fig.add_artist(Line2D([.04,.96], [.06,.06], lw=4, color="#dfe8f1", transform=fig.transFigure))
    bar = Line2D([], [], lw=4, color=COLORS[0], transform=fig.transFigure)
    fig.add_artist(bar)
    folder = OUT / "frames"
    folder.mkdir(exist_ok=True)
    gif = []
    for i, t in enumerate(d["time_s"]):
        stamp.set_text(f"{t:.2f} s     /     第 {i+1:03d} 步")
        bar.set_data([.04,.04+.92*t/5], [.06,.06])
        for xyz, line, plan in artists:
            line.set_data_3d(*xyz[i].T)
            plan.set_data(*xyz[i, :, :2].T)
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frame.save(folder / f"step_{i+1:03d}.png", compress_level=2)
        if (i+1) % 4 == 0:
            gif.append(frame.quantize(128, method=Image.Quantize.FASTOCTREE))
        if (i+1) % 100 == 0:
            print("已绘制", i+1)
    plt.close(fig)
    path = OUT / "bdlo1_500.gif"
    gif[0].save(path, save_all=True, append_images=gif[1:], loop=0, duration=40, optimize=False)
    with Image.open(path) as check:
        if check.n_frames != 125 or check.info["duration"] != 40:
            raise ValueError("GIF 帧数或帧间隔错误")
        print("PASS", path.name, check.n_frames, "帧，帧间隔 40 ms")


if __name__ == "__main__":
    with np.load(OUT / "rollout_500.npz", allow_pickle=False) as data:
        arrays = dict(data)
    if arrays["predicted"].shape != (500, 3, 13, 3) or not np.array_equal(
            arrays["valid_mask"], np.arange(13)[None, :] < np.array(LENGTHS)[:, None]):
        raise ValueError("轨迹形状或有效节点不符")
    coordinates(arrays)
    render(arrays)
