"""roll 锁定三自由度模型参数辨识的校验。

运行：python3 tests/roll_locked_identification_check.py
用采集脚本的函数生成 6 段 × 300 点的小数据集（不同锁定角，输出到 build/ 内，
校验后删除），调用 python/identification/roll_locked_fit.py 的辨识流程，校验：
回归秩与残差、可辨识坐标、合并参数逐分量偏差、分 horizon 开环回放、
参考模型对不可辨识方向的影响，以及物理修复后的严格可行性。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "identification"))
sys.path.insert(0, str(ROOT / "python" / "acquisition"))

import gimbal_dynamics as gd
import identify_physical as ip
import param_basis as pb
import roll_locked_fit as rlf
import collect_roll_locked as collector

SEGMENTS = 6
POINTS = 300
SEED = 20261202
OUTPUT = ROOT / "build" / "roll_locked_fit_check.npz"

# 合并参数的逐分量偏差归一化尺度：质量 kg、长度 m、惯量 kg·m^2、阻尼 N·m·s/rad
MERGED_SCALES = np.concatenate([
    np.full(3, 1.0),
    np.full(9, 0.05),
    np.full(18, 0.01),
    np.full(9, 0.05),
    np.full(3, 0.05),
])
MERGED_LIMIT = 2.0e-2
RESIDUAL_LIMIT = 2.0e-3
IDENTIFIABLE_LIMIT = 1.0e-2
REPAIR_DEVIATION_LIMIT = 2.0e-2
HORIZON_LIMITS = {5: 1.0e-4, 10: 3.0e-4, 25: 1.0e-3, 50: 2.0e-3, 100: 5.0e-3}
NULL_REFERENCE_STEP = 1.0e-3


def merged_parameters(context, raw: np.ndarray, locked_angle: float) -> np.ndarray:
    """把 56 维原始模型按锁定角合并后拼成 42 维参数向量。"""
    parameters = context.roll_locked_parameters(ip.build_model(raw), float(locked_angle))
    return np.concatenate([
        parameters["mass"],
        np.array(parameters["com"]).reshape(-1),
        np.array(parameters["inertia"]).reshape(-1),
        np.array(parameters["joint_offsets"]).reshape(-1),
        parameters["damping"],
    ])


def check_regression(result: dict) -> None:
    """回归秩、奇异值结构与每关节残差。"""
    singular = result["singular_values"]
    rank = result["rank"]
    if not 0 < rank < rlf.INERTIAL_DIM:
        raise AssertionError(f"回归秩 {rank} 不在 0 到 {rlf.INERTIAL_DIM} 之间")
    if not singular[rank - 1] > singular[0] * rlf.DEFAULT_RANK_TOLERANCE:
        raise AssertionError("第 rank 个奇异值未超过相对阈值")
    if rank < len(singular) and singular[rank] > singular[0] * rlf.DEFAULT_RANK_TOLERANCE:
        raise AssertionError("零空间奇异值超过相对阈值")
    if not np.all(np.isfinite(result["residual_per_joint"])):
        raise AssertionError("回归残差出现非有限值")
    if np.max(result["residual_per_joint"]) > RESIDUAL_LIMIT:
        raise AssertionError(f"回归残差过大：{result['residual_per_joint']}")
    print(f"回归秩 {rank} / {rlf.INERTIAL_DIM}，最大奇异值 {singular[0]:.4e}，"
          f"第 {rank} 个 {singular[rank - 1]:.4e}，零空间最大 {singular[rank]:.4e}")
    print("每关节回归 RMS 残差（N·m）" + np.array2string(
        result["residual_per_joint"], precision=4))


def check_identifiable(dataset: dict, result: dict) -> None:
    """可辨识坐标与真值参数的可辨识坐标的相对偏差。"""
    truth_values = result["basis"].T @ pb.inertial_from_raw(dataset["truth"])
    final_values = result["identifiable_final"]
    deviation = float(np.linalg.norm(final_values - truth_values)
                      / np.linalg.norm(truth_values))
    if not deviation < IDENTIFIABLE_LIMIT:
        raise AssertionError(f"可辨识坐标相对偏差过大：{deviation:.4e}")
    print(f"可辨识坐标相对真值偏差 {deviation:.4e}")


def check_physical(dataset: dict, result: dict, context) -> None:
    """物理可行性、几何一致性以及按锁定角合并后的参数偏差。"""
    if not result["min_eigenvalue"] > 0.0:
        raise AssertionError(f"最小伪惯量特征值不为正：{result['min_eigenvalue']:.4e}")
    if not result["repair_deviation"] < REPAIR_DEVIATION_LIMIT:
        raise AssertionError(f"物理修复的可辨识坐标偏差过大：{result['repair_deviation']:.4e}")
    if not np.array_equal(result["raw"][rlf.OFFSET_SLICE], result["geometry"][rlf.OFFSET_SLICE]):
        raise AssertionError("最终模型的安装偏置与几何模型不一致")
    worst = 0.0
    for segment in range(dataset["q"].shape[0]):
        locked_angle = float(dataset["locked_angle"][segment])
        identified = merged_parameters(context, result["raw"], locked_angle)
        truth = merged_parameters(context, dataset["truth"], locked_angle)
        worst = max(worst, float(np.max(np.abs(identified - truth) / MERGED_SCALES)))
    if not worst < MERGED_LIMIT:
        raise AssertionError(f"合并参数逐分量偏差过大：{worst:.4e}")
    print(f"物理修复可辨识坐标偏差 {result['repair_deviation']:.4e}，"
          f"最小伪惯量特征值 {result['min_eigenvalue']:.4e}")
    print(f"合并参数逐分量最大归一化偏差 {worst:.4e}")


def check_open_loop(metrics: dict) -> None:
    """分 horizon 开环回放精度与整段回放有限性。"""
    if metrics["segments"] != SEGMENTS:
        raise AssertionError(f"开环回放段数为 {metrics['segments']}，应为 {SEGMENTS}")
    for horizon, limit in HORIZON_LIMITS.items():
        value = metrics["horizon_rmse"][horizon]
        if not np.isfinite(value) or not value < limit:
            raise AssertionError(f"{horizon} 步开环 RMSE 过大：{value:.4e}")
    for name in ("position_rmse", "velocity_rmse", "max_position_error"):
        if not np.all(np.isfinite(metrics[name])):
            raise AssertionError(f"整段开环指标 {name} 出现非有限值")
    print("分 horizon 开环位置 RMSE：" + "，".join(
        f"{horizon} 步 {metrics['horizon_rmse'][horizon]:.4e} rad" for horizon in rlf.HORIZONS))
    print(f"整段位置 RMSE 均值 {metrics['position_rmse_mean']:.4e} rad，"
          f"最大位置误差 {metrics['max_position_error_max']:.4e} rad（仅供参照）")


def check_reference(dataset: dict, geometry: np.ndarray, baseline: dict) -> None:
    """参考模型只影响不可辨识方向：可辨识坐标与再合并结果保持不变。"""
    # 一般惯性缩放：可辨识坐标只在小范围内变化，56 维参数明显不同
    scaled = np.array(geometry, dtype=float, copy=True)
    scaled[0:4] *= 1.05
    scaled[16:40] *= 1.05
    scaled_result = rlf.identify(dataset, geometry, scaled)
    identifiable_deviation = float(
        np.linalg.norm(scaled_result["identifiable_final"] - baseline["identifiable_final"])
        / np.linalg.norm(baseline["identifiable_final"]))
    if not identifiable_deviation < 2.0e-2:
        raise AssertionError(f"参考惯性缩放后可选辨识坐标偏差过大：{identifiable_deviation:.4e}")
    raw_difference = float(np.max(np.abs(scaled_result["raw"] - baseline["raw"])))
    if not raw_difference > 1.0e-2:
        raise AssertionError(f"参考惯性缩放后 56 维参数没有变化：{raw_difference:.4e}")
    if not scaled_result["min_eigenvalue"] > 0.0:
        raise AssertionError("参考惯性缩放的辨识结果不满足物理可行性")
    print(f"参考惯性缩放：可辨识坐标相对偏差 {identifiable_deviation:.4e}，"
          f"56 维参数最大变化 {raw_difference:.4e}")

    # 沿四自由度模型可辨识子空间的零空间改变参考模型：合并结果应保持不变
    basis, _, rank = pb.compute_basis(offsets=geometry[rlf.OFFSET_SLICE].reshape(4, 3),
                                      count=120)
    null_projector = np.eye(rlf.INERTIAL_DIM) - basis @ basis.T
    direction = null_projector @ np.array(
        [1.0 if index % 3 == 0 else 0.0 for index in range(rlf.INERTIAL_DIM)])
    direction = direction / np.linalg.norm(direction)
    null_reference = pb.raw_from_inertial(
        pb.inertial_from_raw(geometry) + NULL_REFERENCE_STEP * direction,
        geometry[rlf.OFFSET_SLICE])
    if not np.all(null_reference[0:4] > 0.0):
        raise AssertionError("零空间参考模型的质量不为正")
    null_result = rlf.identify(dataset, geometry, null_reference)
    raw_difference = float(np.max(np.abs(null_result["raw"] - baseline["raw"])))
    if not raw_difference > 1.0e-4:
        raise AssertionError(f"零空间参考模型没有改变 56 维参数：{raw_difference:.4e}")
    identifiable_deviation = float(
        np.linalg.norm(null_result["identifiable_final"] - baseline["identifiable_final"])
        / np.linalg.norm(baseline["identifiable_final"]))
    if not identifiable_deviation < 1.0e-2:
        raise AssertionError(f"零空间参考模型改变了可辨识坐标：{identifiable_deviation:.4e}")
    with gd.Context(1) as context:
        merged_difference = 0.0
        for segment in range(dataset["q"].shape[0]):
            locked_angle = float(dataset["locked_angle"][segment])
            merged_difference = max(
                merged_difference,
                float(np.max(np.abs(merged_parameters(context, null_result["raw"], locked_angle)
                                    - merged_parameters(context, baseline["raw"], locked_angle)))))
    if not merged_difference < 1.0e-2:
        raise AssertionError(f"零空间参考模型改变了合并参数：{merged_difference:.4e}")
    print(f"零空间参考：可辨识坐标相对偏差 {identifiable_deviation:.4e}，"
          f"56 维参数最大变化 {raw_difference:.4e}，合并参数最大变化 {merged_difference:.4e}")

    # 参考模型的安装偏置不参与：改变参考偏移不改变任何结果
    offset_reference = np.array(geometry, dtype=float, copy=True)
    offset_reference[rlf.OFFSET_SLICE] = (
        offset_reference[rlf.OFFSET_SLICE].reshape(4, 3)
        + np.array([[0.002, 0.001, -0.001], [0.0, 0.003, 0.0],
                    [0.001, 0.0, 0.002], [0.0, -0.001, 0.001]])).reshape(-1)
    offset_result = rlf.identify(dataset, geometry, offset_reference)
    if not np.array_equal(offset_result["raw"], baseline["raw"]):
        raise AssertionError("改变参考模型的安装偏置改变了辨识结果")
    if not np.array_equal(offset_result["raw"][rlf.OFFSET_SLICE], geometry[rlf.OFFSET_SLICE]):
        raise AssertionError("最终模型的安装偏置与几何模型不一致")
    print("参考模型偏移变化不影响辨识结果，最终偏置取自几何模型")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        collector.collect(SEGMENTS, SEED, POINTS, OUTPUT)
        dataset = rlf.load_dataset(OUTPUT)
        geometry = np.array(dataset["truth"], dtype=float, copy=True)
        result = rlf.identify(dataset, geometry)
        with gd.Context(1) as context:
            check_regression(result)
            check_identifiable(dataset, result)
            check_physical(dataset, result, context)
            metrics = rlf.validate_open_loop(dataset, result["raw"], context)
            check_open_loop(metrics)
        check_reference(dataset, geometry, result)
    finally:
        OUTPUT.unlink(missing_ok=True)
    print("roll 锁定模型参数辨识校验通过")


if __name__ == "__main__":
    main()
