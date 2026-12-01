"""完整四自由度参数与锁定 roll 轴三自由度参数双向转换的校验。

运行：python3 tests/roll_locked_convert_check.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import gimbal_dynamics as gd
import params
import roll_locked_convert as conv


def truth_model() -> np.ndarray:
    """由 params 拼成的 56 维真参数模型。"""
    model = np.empty(56)
    model[0:4] = params.MASSES
    model[4:16] = np.asarray(params.COM).reshape(-1)
    model[16:40] = np.asarray(params.INERTIA).reshape(-1)
    model[40:52] = np.asarray(params.JOINT_OFFSETS).reshape(-1)
    model[52:56] = params.DAMPING
    return model


def weighted_distance(full: np.ndarray, reference: np.ndarray) -> float:
    """默认权重下的加权平方欧氏距离。"""
    weights = conv.default_weights(reference)
    difference = np.asarray(full, dtype=float) - np.asarray(reference, dtype=float)
    return float(np.sum(weights * difference * difference))


def editable_merged(merged: dict) -> dict:
    """把合并参数 dict 的数组转成可修改的嵌套 list。"""
    result = {}
    for key, value in merged.items():
        if key in ("gravity", "locked_angle"):
            result[key] = float(value)
        else:
            result[key] = np.array(value, dtype=float).tolist()
    return result


def check_truth_roundtrip() -> None:
    truth = truth_model()
    rng = np.random.default_rng(20261201)
    angles = [0.0, math.pi / 2.0, math.pi] + list(rng.uniform(-math.pi, math.pi, 6))
    worst = 0.0
    with gd.Context(1) as context:
        for locked_angle in angles:
            merged = conv.full_to_roll_locked(truth, locked_angle, context)
            recovered = conv.roll_locked_to_full(merged, truth)
            error = float(conv.relative_error(recovered, truth).max())
            if not error < 1.0e-8:
                raise RuntimeError("锁定角 %+.4f 下参考真值的往返相对误差 %.3e 超过 1e-8"
                                   % (locked_angle, error))
            worst = max(worst, error)
    print("参考真值往返校验通过：%d 个锁定角最大逐分量相对误差 %.3e" % (len(angles), worst))


def check_perturbed_reference() -> None:
    truth = truth_model()
    rng = np.random.default_rng(20261202)
    floors = conv.parameter_floors()
    worst = 0.0
    for _ in range(4):
        locked_angle = float(rng.uniform(-math.pi, math.pi))
        reference = truth + 0.2 * floors * rng.standard_normal(56)
        merged = conv.full_to_roll_locked(truth, locked_angle)
        full = conv.roll_locked_to_full(merged, reference)
        again = conv.full_to_roll_locked(full, locked_angle)
        error = conv.merged_relative_error(again, merged)
        if not error < 1.0e-10:
            raise RuntimeError("锁定角 %+.4f 下再合并的逐分量相对误差 %.3e 超过 1e-10"
                               % (locked_angle, error))
        worst = max(worst, error)

        copied = np.concatenate([
            full[2:4],
            full[10:16],
            full[28:40],
            full[40:43],
            full[49:52],
            full[52:53],
            full[54:56],
        ])
        expected = np.concatenate([
            np.asarray(merged["mass"])[1:3],
            np.asarray(merged["com"])[1:3].reshape(-1),
            np.asarray(merged["inertia"])[1:3].reshape(-1),
            np.asarray(merged["joint_offsets"])[0],
            np.asarray(merged["joint_offsets"])[2],
            np.asarray(merged["damping"])[0:1],
            np.asarray(merged["damping"])[1:3],
        ])
        if not np.array_equal(copied, expected):
            raise RuntimeError("锁定角 %+.4f 下复制类参数与 merged 不一致" % locked_angle)
        if full[53] != reference[53]:
            raise RuntimeError("锁定角 %+.4f 下 d2 没有取参考值" % locked_angle)
    print("扰动参考校验通过：再合并最大逐分量相对误差 %.3e，复制类参数逐位一致，d2 取参考值"
          % worst)


def check_nearest() -> None:
    truth = truth_model()
    rng = np.random.default_rng(20261203)
    floors = conv.parameter_floors()
    locked_angle = 0.37
    merged = conv.full_to_roll_locked(truth, locked_angle)
    references = [truth, truth + 0.2 * floors * rng.standard_normal(56)]
    for reference in references:
        full = conv.roll_locked_to_full(merged, reference)
        base_value = weighted_distance(full, reference)
        free = conv.free_parameters(merged, full)
        damping2 = float(full[53])
        smallest_increase = np.inf
        largest_gradient = 0.0
        for index in range(free.size):
            step = 1.0e-5 * max(1.0, abs(free[index]))
            plus = free.copy()
            minus = free.copy()
            plus[index] += step
            minus[index] -= step
            plus_value = weighted_distance(conv.assemble_full(merged, plus, damping2), reference)
            minus_value = weighted_distance(conv.assemble_full(merged, minus, damping2), reference)
            increase = min(plus_value - base_value, minus_value - base_value)
            if increase < -1.0e-9:
                raise RuntimeError("第 %d 个自由变量方向上目标函数下降 %.3e，超过容差 1e-9"
                                   % (index, increase))
            smallest_increase = min(smallest_increase, increase)
            largest_gradient = max(largest_gradient,
                                   abs(plus_value - minus_value) / (2.0 * step))
        print("最近性校验通过：目标值 %.6e，13 个自由变量方向最小增量 %.3e，最大数值梯度 %.3e"
              % (base_value, smallest_increase, largest_gradient))


def check_reference_independence() -> None:
    truth = truth_model()
    locked_angle = 0.5
    merged = conv.full_to_roll_locked(truth, locked_angle)
    full_truth = conv.roll_locked_to_full(merged, truth)
    full_scaled = conv.roll_locked_to_full(merged, 1.1 * truth)
    difference = float(conv.relative_error(full_truth, full_scaled).max())
    if difference < 1.0e-2:
        raise RuntimeError("两种参考得到的完整模型最大相对差 %.3e 太小" % difference)
    for full in (full_truth, full_scaled):
        error = conv.merged_relative_error(conv.full_to_roll_locked(full, locked_angle), merged)
        if not error < 1.0e-10:
            raise RuntimeError("不同参考再合并的逐分量相对误差 %.3e 超过 1e-10" % error)
    print("参考无关性校验通过：真值与 1.1 倍真值参考的完整模型最大相对差 %.3e，再合并结果相同"
          % difference)


def check_invalid_inputs() -> None:
    truth = truth_model()
    locked_angle = 0.4
    merged = conv.full_to_roll_locked(truth, locked_angle)

    for mass in (0.0, -1.0):
        invalid = editable_merged(merged)
        invalid["mass"][0] = mass
        try:
            conv.roll_locked_to_full(invalid, truth)
        except RuntimeError as error:
            print("m12 = %.1f 抛出 RuntimeError：%s" % (mass, error))
        else:
            raise RuntimeError("m12 = %.1f 没有抛出 RuntimeError" % mass)

    extreme = editable_merged(merged)
    extreme["com"][0] = [0.0, 0.0, 0.0]
    extreme["inertia"][0] = [0.05, 0.05, -0.01, 0.0, 0.0, 0.0]
    try:
        conv.roll_locked_to_full(extreme, truth)
    except RuntimeError as error:
        print("惯量非正定的极端 merged 抛出 RuntimeError：%s" % error)
    else:
        raise RuntimeError("惯量非正定的极端 merged 没有抛出 RuntimeError")

    tiny_reference = truth.copy()
    tiny_reference[0:4] = 1.0e-6
    try:
        conv.roll_locked_to_full(merged, tiny_reference)
    except RuntimeError as error:
        print("质量极小的参考抛出 RuntimeError：%s" % error)
    else:
        raise RuntimeError("质量极小的参考没有抛出 RuntimeError")


def check_default_weights() -> None:
    truth = truth_model()
    floors = conv.parameter_floors()
    expected_floors = np.concatenate([np.full(4, 0.05), np.full(12, 0.01), np.full(24, 1.0e-4),
                                      np.full(12, 0.01), np.full(4, 2.0e-3)])
    if not np.array_equal(floors, expected_floors):
        raise RuntimeError("默认权重下限与文档不一致：%s" % floors)
    expected = 1.0 / np.maximum(np.abs(truth), floors)
    if not np.array_equal(conv.default_weights(truth), expected):
        raise RuntimeError("默认权重不是 1 / max(|reference|, floor)")
    print("默认权重校验通过：质量 0.05 kg、质心与偏置 0.01 m、惯量 1e-4 kg·m²、阻尼 2e-3 N·m·s/rad")


def main() -> None:
    check_truth_roundtrip()
    check_perturbed_reference()
    check_nearest()
    check_reference_independence()
    check_invalid_inputs()
    check_default_weights()
    print("roll 锁定参数双向转换校验通过")


if __name__ == "__main__":
    main()
