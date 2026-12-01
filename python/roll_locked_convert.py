"""四自由度完整参数与锁定 roll 轴三自由度合并参数之间的双向转换。

56 维原始参数的顺序与 identification/identify_physical.py 的 build_model(x) 一致：
x[0:4] 四个刚体质量，x[4:16] 4×3 质心，x[16:40] 4×6 绕质心惯量
（顺序 xx, yy, zz, xy, xz, yz），x[40:52] 4×3 关节安装偏置 o1..o4，
x[52:56] 四个粘性阻尼 d1..d4。重力不在 56 维向量内，单独给出。

锁定第 2 个关节（roll 轴，固定角 θr）后 B1 与 B2 合并成 B12，得到广义坐标
顺序为大 yaw、小 yaw、pitch 的三自由度模型。full_to_roll_locked 调用
gimbal_dynamics 的 roll_locked_parameters 完成合并；roll_locked_to_full 反向
求一个 56 维完整模型，使 full_to_roll_locked(结果, θr) 与输入 merged 逐分量
相对误差小于 1e-10，并在这个约束下使加权平方欧氏距离到 reference 最小。

反向转换有 14 个不可辨识自由度：m2、o2、c2、I2 的 6 个对称分量与 d2。
其余参数直接取自 merged：o1、o4、d1、d3、d4 以及原刚体 B3、B4 的全部参数
（质量、质心、绕质心惯量）。d2 不进入合并模型，取 reference 的 d2。

约束参数化（F = Ry(θr)）取自由变量 x = (ξ, u, n, I_c2)：
  m2 = m12 * sigmoid(ξ)，u = o2，n = F c2，I_c2 为 I2 的 6 个对称分量，
并令 h12 = m12 c12、I_o12 = I12 + m12 [(c12·c12) I - c12 c12ᵀ]，由 x 构造
  m1 = m12 - m2
  o3 = Fᵀ (o3' - u)
  c2 = Fᵀ n，I2 = I_c2
  h1 = h12 - m2 (u + n)，c1 = h1 / m1
  I_o1 = I_o12 - F I_c2 Fᵀ - m2 [(|u+n|²) I - (u+n)(u+n)ᵀ]
  I1 = I_o1 - m1 [(c1·c1) I - c1 c1ᵀ]
其中 I_o1 与 I_o12 分别是 B1 与合并刚体绕 p1 的惯量。平行轴定理保证再合并回去
严格得到输入 merged；m2 的 sigmoid 参数化保证 0 < m2 < m12；d2 固定取
reference 的 d2，因此约束恒成立。

默认权重逐分量为 w_i = 1 / max(|reference_i|, floor_i)，floor 按参数类别取：
质量 0.05 kg、质心与安装偏置 0.01 m、惯量 1e-4 kg·m²、阻尼 2e-3 N·m·s/rad。

命令行：
  python3 python/roll_locked_convert.py full-to-roll --model 完整模型.npz --locked-angle 0.4 --save 合并.npz
  python3 python/roll_locked_convert.py roll-to-full --merged 合并.npz --reference 参考.npz --save 完整模型.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

import gimbal_dynamics as gd
from identification.identify_physical import build_model


PARAMETER_DIM = 56
FREE_DIM = 13

MASS_FLOOR = 0.05
POSITION_FLOOR = 0.01
INERTIA_FLOOR = 1.0e-4
DAMPING_FLOOR = 2.0e-3

MASS_SLICE = slice(0, 4)
COM_SLICE = slice(4, 16)
INERTIA_SLICE = slice(16, 40)
OFFSET_SLICE = slice(40, 52)
DAMPING_SLICE = slice(52, 56)

# 初值里 m2 / m12 的裁剪边界，保证 sigmoid 变换前的比值严格在 (0, 1) 内
RATIO_MARGIN = 1.0e-9

# ξ 的优化边界，避免 expit 在浮点下饱和成 1 而让 m1 变成 0
XI_LIMIT = 36.0


def parameter_floors() -> np.ndarray:
    """56 维参数的默认权重下限。"""
    floors = np.empty(PARAMETER_DIM)
    floors[MASS_SLICE] = MASS_FLOOR
    floors[COM_SLICE] = POSITION_FLOOR
    floors[INERTIA_SLICE] = INERTIA_FLOOR
    floors[OFFSET_SLICE] = POSITION_FLOOR
    floors[DAMPING_SLICE] = DAMPING_FLOOR
    return floors


def default_weights(reference: np.ndarray) -> np.ndarray:
    """默认权重 w_i = 1 / max(|reference_i|, floor_i)。"""
    reference = np.asarray(reference, dtype=float)
    return 1.0 / np.maximum(np.abs(reference), parameter_floors())


def relative_error(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """逐分量相对误差 |actual - expected| / max(|expected|, floor)。"""
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    return np.abs(actual - expected) / np.maximum(np.abs(expected), parameter_floors())


def merged_relative_error(actual: dict, expected: dict) -> float:
    """合并参数字段逐分量相对误差的最大值，按参数类别的 floor 归一化。"""
    categories = (
        ("mass", MASS_FLOOR),
        ("com", POSITION_FLOOR),
        ("inertia", INERTIA_FLOOR),
        ("joint_offsets", POSITION_FLOOR),
        ("damping", DAMPING_FLOOR),
    )
    worst = 0.0
    for key, floor in categories:
        difference = np.asarray(actual[key], dtype=float) - np.asarray(expected[key], dtype=float)
        worst = max(worst, float(np.max(np.abs(difference) / np.maximum(
            np.abs(np.asarray(expected[key], dtype=float)), floor))))
    return worst


def rotation_y(angle: float) -> np.ndarray:
    """绕 y 轴的旋转矩阵 Ry(angle)。"""
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def parallel_axis(mass: float, vector: np.ndarray) -> np.ndarray:
    """质量 mass、位置 vector 相对参考点的平行轴惯量 mass [(v·v) I - v vᵀ]。"""
    return mass * ((vector @ vector) * np.eye(3) - np.outer(vector, vector))


def inertia_matrix(components: np.ndarray) -> np.ndarray:
    """6 分量惯量（xx, yy, zz, xy, xz, yz）转 3×3 矩阵。"""
    xx, yy, zz, xy, xz, yz = components
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def inertia_components(matrix: np.ndarray) -> np.ndarray:
    """3×3 惯性矩阵转 6 分量（xx, yy, zz, xy, xz, yz）。"""
    return np.array([matrix[0, 0], matrix[1, 1], matrix[2, 2],
                     matrix[0, 1], matrix[0, 2], matrix[1, 2]])


def merged_arrays(merged: dict) -> tuple[np.ndarray, ...]:
    """把合并参数字段转成 numpy 数组，并检查锁定角与合并质量 m12。"""
    mass = np.asarray(merged["mass"], dtype=float).reshape(3)
    com = np.asarray(merged["com"], dtype=float).reshape(3, 3)
    inertia = np.asarray(merged["inertia"], dtype=float).reshape(3, 6)
    offsets = np.asarray(merged["joint_offsets"], dtype=float).reshape(3, 3)
    damping = np.asarray(merged["damping"], dtype=float).reshape(3)
    locked_angle = float(merged["locked_angle"])
    if not np.isfinite(locked_angle):
        raise RuntimeError("锁定角必须是有限值")
    if not (np.isfinite(mass[0]) and mass[0] > 0.0):
        raise RuntimeError("合并刚体质量 m12 必须为有限正值，当前为 %.6e" % float(mass[0]))
    return mass, com, inertia, offsets, damping, locked_angle


def assemble_full(merged: dict, free: np.ndarray, damping2: float) -> np.ndarray:
    """由 13 个自由变量构造满足合并约束的 56 维完整模型。

    free = (ξ, u(3), n(3), I_c2(6))，damping2 为原 roll 关节阻尼 d2。
    """
    mass, com, inertia, offsets, damping, locked_angle = merged_arrays(merged)
    free = np.asarray(free, dtype=float).reshape(FREE_DIM)
    F = rotation_y(locked_angle)
    m12 = mass[0]
    c12 = com[0]
    o3_merged = offsets[1]

    m2 = m12 * expit(free[0])
    u = free[1:4]
    n = free[4:7]
    I_c2 = inertia_matrix(free[7:13])

    m1 = m12 - m2
    h12 = m12 * c12
    h1 = h12 - m2 * (u + n)
    c1 = h1 / m1
    c2 = F.T @ n
    o3 = F.T @ (o3_merged - u)
    I_o12 = inertia_matrix(inertia[0]) + parallel_axis(m12, c12)
    I_o1 = I_o12 - F @ I_c2 @ F.T - parallel_axis(m2, u + n)
    I1 = I_o1 - parallel_axis(m1, c1)

    full = np.empty(PARAMETER_DIM)
    full[0:4] = [m1, m2, mass[1], mass[2]]
    full[4:7] = c1
    full[7:10] = c2
    full[10:13] = com[1]
    full[13:16] = com[2]
    full[16:22] = inertia_components(I1)
    full[22:28] = inertia_components(I_c2)
    full[28:34] = inertia[1]
    full[34:40] = inertia[2]
    full[40:43] = offsets[0]
    full[43:46] = u
    full[46:49] = o3
    full[49:52] = offsets[2]
    full[52] = damping[0]
    full[53] = damping2
    full[54] = damping[1]
    full[55] = damping[2]
    return full


def free_parameters(merged: dict, full: np.ndarray) -> np.ndarray:
    """由完整模型恢复 assemble_full 使用的 13 个自由变量。"""
    mass, com, inertia, offsets, damping, locked_angle = merged_arrays(merged)
    full = np.asarray(full, dtype=float).reshape(PARAMETER_DIM)
    ratio = np.clip(full[1] / mass[0], RATIO_MARGIN, 1.0 - RATIO_MARGIN)
    F = rotation_y(locked_angle)
    free = np.empty(FREE_DIM)
    free[0] = math.log(ratio / (1.0 - ratio))
    free[1:4] = full[43:46]
    free[4:7] = F @ full[7:10]
    free[7:13] = full[22:28]
    return free


def full_to_roll_locked(raw: np.ndarray, locked_angle: float, context=None) -> dict:
    """把 56 维完整参数向量转换成锁定 roll 轴的三自由度合并参数。"""
    raw = np.asarray(raw, dtype=float).reshape(PARAMETER_DIM)
    if not np.all(np.isfinite(raw)):
        raise ValueError("完整参数向量必须全部为有限值")
    model = build_model(raw)
    if context is None:
        with gd.Context(1) as created:
            return created.roll_locked_parameters(model, locked_angle)
    return context.roll_locked_parameters(model, locked_angle)


def initial_free(merged: dict, reference: np.ndarray) -> np.ndarray:
    """把参考模型的对应量变换成自由变量初值。"""
    mass, com, inertia, offsets, damping, locked_angle = merged_arrays(merged)
    reference = np.asarray(reference, dtype=float).reshape(PARAMETER_DIM)
    F = rotation_y(locked_angle)
    ratio = np.clip(reference[1] / mass[0], RATIO_MARGIN, 1.0 - RATIO_MARGIN)
    free = np.empty(FREE_DIM)
    free[0] = math.log(ratio / (1.0 - ratio))
    free[1:4] = reference[43:46]
    free[4:7] = F @ reference[7:10]
    free[7:13] = reference[22:28]
    return free


def check_physical(full: np.ndarray) -> None:
    """校验分解得到的 m1、m2 严格为正，I1 与 I2 正定。"""
    full = np.asarray(full, dtype=float).reshape(PARAMETER_DIM)
    m1, m2 = full[0], full[1]
    if not (m1 > 0.0 and m2 > 0.0):
        raise RuntimeError("最近的解不物理：m1 = %.6e kg，m2 = %.6e kg" % (m1, m2))
    for name, components in (("I1", full[16:22]), ("I2", full[22:28])):
        matrix = inertia_matrix(components)
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        if not np.all(eigenvalues > 0.0):
            raise RuntimeError("最近的解不物理：%s 的最小特征值为 %.6e kg·m²"
                               % (name, float(np.min(eigenvalues))))


def roll_locked_to_full(merged: dict, reference: np.ndarray,
                        weights: np.ndarray | None = None) -> np.ndarray:
    """由合并参数、锁定角与参考完整模型求 56 维完整模型。

    weights 为长度 56 的非负数组，None 时取 default_weights(reference)。
    求解结果再合并回去与 merged 逐分量相对误差小于 1e-10，并在这个约束下
    使加权平方欧氏距离 sum(weights_i (full_i - reference_i)^2) 最小。
    """
    merged_arrays(merged)
    reference = np.asarray(reference, dtype=float).reshape(PARAMETER_DIM)
    if not np.all(np.isfinite(reference)):
        raise ValueError("参考模型必须全部为有限值")
    if weights is None:
        weights = default_weights(reference)
    else:
        weights = np.asarray(weights, dtype=float).reshape(PARAMETER_DIM)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("weights 必须为长度 56 的非负有限数组")
    root_weights = np.sqrt(weights)
    damping2 = float(reference[53])

    def residual(free: np.ndarray) -> np.ndarray:
        return root_weights * (assemble_full(merged, free, damping2) - reference)

    start = initial_free(merged, reference)
    lower = np.full(FREE_DIM, -np.inf)
    upper = np.full(FREE_DIM, np.inf)
    lower[0] = -XI_LIMIT
    upper[0] = XI_LIMIT
    solution = least_squares(residual, start, bounds=(lower, upper), method="trf",
                             x_scale="jac", ftol=1.0e-15, xtol=1.0e-15, gtol=1.0e-15,
                             max_nfev=20000)
    full = assemble_full(merged, solution.x, damping2)
    check_physical(full)
    return full


def load_model(path: Path) -> np.ndarray:
    """读取 56 维完整模型：npy 直接读取，npz 读取 key model。"""
    content = np.load(path)
    values = content if isinstance(content, np.ndarray) else content["model"]
    return np.asarray(values, dtype=float).reshape(PARAMETER_DIM)


def main() -> None:
    parser = argparse.ArgumentParser(description="完整四自由度参数与锁定 roll 轴三自由度参数的双向转换")
    subparsers = parser.add_subparsers(dest="command", required=True)

    full_to_roll = subparsers.add_parser("full-to-roll", help="由 56 维完整模型生成合并参数")
    full_to_roll.add_argument("--model", type=Path, required=True,
                              help="含 key model 的 npz 或 56 维 npy")
    full_to_roll.add_argument("--locked-angle", type=float, required=True, help="锁定角 θr，弧度")
    full_to_roll.add_argument("--save", type=Path, default=Path("data/roll_locked_merged.npz"))

    roll_to_full = subparsers.add_parser("roll-to-full", help="由合并参数与参考完整模型反求 56 维完整模型")
    roll_to_full.add_argument("--merged", type=Path, required=True, help="full-to-roll 输出的 npz")
    roll_to_full.add_argument("--reference", type=Path, required=True, help="含 key model 的参考 npz 或 npy")
    roll_to_full.add_argument("--save", type=Path, default=Path("data/roll_locked_full.npz"))

    arguments = parser.parse_args()
    if arguments.command == "full-to-roll":
        raw = load_model(arguments.model)
        merged = full_to_roll_locked(raw, arguments.locked_angle)
        fields = {key: np.asarray(value, dtype=float) for key, value in merged.items()}
        np.savez_compressed(arguments.save, model=raw, **fields)
        print("m12 = %.6f kg，c12 = %s，锁定角 = %.6f rad"
              % (merged["mass"][0], np.array2string(np.asarray(merged["com"][0]), precision=6),
                 merged["locked_angle"]))
        print("合并参数已保存到", arguments.save)
        return

    merged = dict(np.load(arguments.merged))
    reference = load_model(arguments.reference)
    full = roll_locked_to_full(merged, reference)
    np.savez_compressed(arguments.save, model=full)
    roundtrip = merged_relative_error(full_to_roll_locked(full, float(merged["locked_angle"])), merged)
    print("再合并回合并参数的最大相对误差 = %.3e" % roundtrip)
    print("完整模型已保存到", arguments.save)


if __name__ == "__main__":
    main()
