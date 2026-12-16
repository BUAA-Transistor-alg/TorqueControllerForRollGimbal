"""现场设备 roll 锁定模型的开环回放与原始记录对照图。

开环回放使用记录的力矩序列与记录初值，比较模型预测的关节角、角速度与原始记录；
同时用模型在记录轨迹上计算逆动力学力矩，与记录力矩对照。输出目录包含：
  * open_loop_angles_3s.png      每批地形取一个代表段，整段 3 s 关节角对照；
  * open_loop_angles_1s.png      同一批代表段的前 1 s 关节角对照；
  * open_loop_detail_segXXX.png  每个代表段的角度、角速度、力矩 3×3 详细对照；
  * open_loop_error_horizons.png 全部 96 段不同 horizon 的头部位置误差。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MPLCONFIGDIR = ROOT / "data" / ".mplconfig"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "identification"))

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Microsoft YaHei",
                                          "Noto Serif CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np

import gimbal_dynamics as gd
import identify_physical as ip
import roll_locked_fit as rlf

JOINT_LABELS = ("大 yaw", "小 yaw", "pitch")
CHUNKS = (
    ("平地 1", 0, 24),
    ("平地 2", 24, 48),
    ("倾斜 1", 48, 60),
    ("倾斜 2", 60, 72),
    ("倾斜 3", 72, 84),
    ("倾斜 4", 84, 96),
)
KINDS = ("static", "step", "multi")
HORIZONS = (5, 10, 25, 50, 100, 300)
COLORS = ("C0", "C1", "C2")


def simulate_open_loop(dataset, model, segment: int, context):
    q = dataset["q"]
    qdot = dataset["qdot"]
    tau = dataset["tau"]
    points = q.shape[1]
    terrain = gd.make_terrain(float(dataset["terrain"][segment, 0]),
                              float(dataset["terrain"][segment, 1]))
    base = gd.make_base(yaw=float(dataset["base_yaw"][segment]))
    state = gd.make_roll_locked_state(q[segment, 0], qdot[segment, 0])
    predicted_q = np.zeros((points, 3))
    predicted_v = np.zeros((points, 3))
    for k in range(points):
        predicted_q[k] = state.angle
        predicted_v[k] = state.velocity
        if k + 1 < points:
            state = context.roll_locked_forward_step(
                model, float(dataset["locked_angle"][segment]), terrain, base, state,
                tau[segment, k], float(dataset["dt"]), rlf.REFINEMENT)
    return predicted_q, predicted_v


def simulate_inverse_dynamics(dataset, model, segment: int, context):
    q = dataset["q"]
    qdot = dataset["qdot"]
    qdd = dataset["qdd"]
    terrain = gd.make_terrain(float(dataset["terrain"][segment, 0]),
                              float(dataset["terrain"][segment, 1]))
    base = gd.make_base(yaw=float(dataset["base_yaw"][segment]))
    torques = np.zeros_like(q[segment])
    for k in range(q.shape[1]):
        state = gd.make_roll_locked_state(q[segment, k], qdot[segment, k])
        torques[k] = context.roll_locked_inverse_dynamics(
            model, float(dataset["locked_angle"][segment]), terrain, base, state,
            qdd[segment, k])
    return torques


def plot_angles(dataset, model, selected, predictions, chunk_labels, steps, title, rank, output):
    time = np.arange(steps) * float(dataset["dt"])
    figure, axes = plt.subplots(len(selected), 1, figsize=(12.0, 2.5 * len(selected)),
                               sharex=True)
    axes = np.atleast_1d(axes)
    q = dataset["q"]
    for panel, segment in enumerate(selected):
        axis = axes[panel]
        label = chunk_labels[panel]
        slope, direction = dataset["terrain"][segment]
        kind = KINDS[segment % 3]
        for joint in range(3):
            axis.plot(time, q[segment, :steps, joint], color=COLORS[joint], linewidth=1.5,
                      label=JOINT_LABELS[joint] if panel == 0 else None)
            axis.plot(time, predictions[segment][0][:steps, joint], color=COLORS[joint],
                      linewidth=1.3, linestyle="--")
        error = predictions[segment][0][:steps] - q[segment, :steps]
        rmse_25 = np.sqrt(np.mean(error[:25] ** 2))
        rmse_100 = np.sqrt(np.mean(error[:100] ** 2))
        rmse_all = np.sqrt(np.mean(error ** 2))
        axis.set_title(f"段 {segment} · {label} · {kind} · 坡度 {slope:.3f} rad · "
                       f"坡向 {direction:+.2f} rad · RMSE 0.25s {rmse_25:.3f} / "
                       f"1s {rmse_100:.3f} / 3s {rmse_all:.3f} rad", fontsize=10)
        axis.set_ylabel("角度 (rad)")
        axis.grid(True, alpha=0.3)
        if panel == 0:
            axis.legend(loc="upper left", ncols=3)
    axes[-1].set_xlabel("时间 (s)")
    figure.suptitle(title + f"（模型秩 {rank}/44；实线：原始记录，虚线：开环模型）")
    figure.tight_layout()
    figure.subplots_adjust(top=0.93)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def plot_detail(dataset, model, segment, label, prediction, torque_model, output):
    q = dataset["q"][segment]
    qdot = dataset["qdot"][segment]
    tau = dataset["tau"][segment]
    time = np.arange(q.shape[0]) * float(dataset["dt"])
    slope, direction = dataset["terrain"][segment]
    kind = KINDS[segment % 3]
    figure, axes = plt.subplots(3, 3, figsize=(13.0, 8.2), sharex=True)
    rows = (
        ("关节角 (rad)", q, prediction[0], "原始记录", "开环回放"),
        ("关节角速度 (rad/s)", qdot, prediction[1], "原始记录", "开环回放"),
        ("力矩 (N·m)", tau, torque_model, "原始记录力矩", "模型逆动力学力矩"),
    )
    for row, (ylab, recorded, model_values, record_label, model_label) in enumerate(rows):
        for joint in range(3):
            axis = axes[row, joint]
            axis.plot(time, recorded[:, joint], color=COLORS[joint], linewidth=1.5,
                      label=record_label)
            axis.plot(time, model_values[:, joint], color=COLORS[joint], linewidth=1.3,
                      linestyle="--", label=model_label)
            axis.grid(True, alpha=0.3)
            if row == 0:
                axis.set_title(JOINT_LABELS[joint])
            if joint == 0:
                axis.set_ylabel(ylab)
            if row == 2:
                axis.set_xlabel("时间 (s)")
            if row == 0 and joint == 0:
                axis.legend(loc="best", fontsize=8)
    figure.suptitle(f"段 {segment} · {label} · {kind} · 坡度 {slope:.3f} rad · "
                    f"坡向 {direction:+.2f} rad：原始记录与模型开环/逆动力学对照")
    figure.tight_layout()
    figure.subplots_adjust(top=0.92)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="现场设备开环回放与原始记录对照图")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "roll_locked_data_real.npz")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "data" / "roll_locked_model_real.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "plots")
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = rlf.load_dataset(arguments.data)
    model_payload = np.load(arguments.model)
    raw = model_payload["model"]
    rank = int(model_payload["rank"])
    model = ip.build_model(raw)
    segments = dataset["q"].shape[0]
    context = gd.Context(1)
    predictions = {}
    errors = np.zeros_like(dataset["q"])
    try:
        for segment in range(segments):
            predicted_q, predicted_v = simulate_open_loop(dataset, model, segment, context)
            predictions[segment] = (predicted_q, predicted_v)
            errors[segment] = predicted_q - dataset["q"][segment]

        chunk_labels = []
        selected = []
        for label, start, end in CHUNKS:
            if end > segments:
                raise ValueError(f"数据只有 {segments} 段，{label} 超出范围")
            candidates = [index for index in range(start, end) if KINDS[index % 3] != "static"]
            candidates.sort(key=lambda index: np.sqrt(np.mean(errors[index, :25] ** 2)))
            chosen = candidates[len(candidates) // 2]
            selected.append(chosen)
            chunk_labels.append(label)
            print(f"{label}: 代表段 {chosen}（{KINDS[chosen % 3]}），"
                  f"0.25s RMSE {np.sqrt(np.mean(errors[chosen, :25] ** 2)):.4f} rad，"
                  f"1s RMSE {np.sqrt(np.mean(errors[chosen, :100] ** 2)):.4f} rad")

        plot_angles(dataset, model, selected, predictions, chunk_labels, 300,
                    "现场设备开环回放：整段 3 s 关节角对照", rank,
                    arguments.output_dir / "open_loop_angles_3s.png")
        plot_angles(dataset, model, selected, predictions, chunk_labels, 100,
                    "现场设备开环回放：前 1 s 关节角对照", rank,
                    arguments.output_dir / "open_loop_angles_1s.png")
        for segment, label in zip(selected, chunk_labels):
            torque_model = simulate_inverse_dynamics(dataset, model, segment, context)
            plot_detail(dataset, model, segment, label, predictions[segment], torque_model,
                        arguments.output_dir / f"open_loop_detail_seg{segment:03d}.png")
    finally:
        context.close()

    # 全部段的位置误差随 horizon 变化，按关节与总 RMSE 统计
    rmse = np.zeros((len(HORIZONS), 3))
    total = np.zeros(len(HORIZONS))
    for row, horizon in enumerate(HORIZONS):
        count = min(horizon, dataset["q"].shape[1])
        error = errors[:, :count, :]
        rmse[row] = np.sqrt(np.mean(error ** 2, axis=(0, 1)))
        total[row] = np.sqrt(np.mean(error ** 2))
    figure, axis = plt.subplots(figsize=(8.6, 5.2))
    for joint in range(3):
        axis.plot([h * dataset["dt"] for h in HORIZONS], rmse[:, joint],
                  marker="o", color=COLORS[joint], label=JOINT_LABELS[joint])
    axis.plot([h * dataset["dt"] for h in HORIZONS], total, marker="s", color="0.2",
              label="三轴合计")
    axis.set_yscale("log")
    axis.set_xlabel("开环时间 (s)")
    axis.set_ylabel("位置 RMSE (rad)")
    axis.set_title(f"全部 {dataset['q'].shape[0]} 段开环位置误差随 horizon 变化（模型秩 {rank}/44）")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(arguments.output_dir / "open_loop_error_horizons.png", dpi=170)
    plt.close(figure)
    print("已保存图像到", arguments.output_dir)


if __name__ == "__main__":
    main()
