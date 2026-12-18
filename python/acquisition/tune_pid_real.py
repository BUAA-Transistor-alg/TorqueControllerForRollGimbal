"""现场设备 PID 逐轴阶跃整定。

对指定关节做一次阶跃：先在安全区间内保持，再给目标一个正（或负）向阶跃，
记录保持阶段与测试阶段的角度、角速度、力矩与时间戳，打印稳态误差、超调、
调节时间、位置范围与速度峰值。保持阶段与测试阶段都逐点检查小 yaw、pitch
的硬限位。越界立即交还控制权并中止，退出时保存已采数据。

PID 不含前馈；保持与阶跃使用同一组积分状态，积分限幅可单独指定。
大 yaw（--joint 1）没有位置限位；--step-deg 的绝对值不超过 90 度。

用法：
    python3 python/acquisition/tune_pid_real.py --joint 4 --step-deg 5 \
        --kp 4 --ki 0.5 --kd 0.2 --integral-limit 3
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import math
import time

import numpy as np

import params
from collect_roll_locked import JOINT_NAMES, JOINTS
from gimbal_env import DT, JOINT_LIMITS
from device_ipc import Device

SAFE_MARGIN = math.radians(5.0)
COLUMN = {1: 0, 3: 1, 4: 2}
# 小 yaw 与 pitch 的列号与四轴关节编号，硬限位检查覆盖这两个关节
LIMITED_COLUMNS = ((1, 2), (2, 3))
STAGE_PREP = "准备阶段"
STAGE_HOLD = "保持阶段"
STAGE_PRECHECK = "测试阶段开始前"
STAGE_TEST = "测试阶段"
TORQUE_LIMIT = np.array([params.AXIS_TORQUE_LIMIT[joint] for joint in JOINTS],
                        dtype=float)
BASE_KP = np.array([params.REAL_PID_KP[joint] for joint in JOINTS], dtype=float)
BASE_KI = np.array([params.REAL_PID_KI[joint] for joint in JOINTS], dtype=float)
BASE_KD = np.array([params.REAL_PID_KD[joint] for joint in JOINTS], dtype=float)


def joint_vector(frame, name: str) -> np.ndarray:
    values = getattr(frame, name)
    return np.array([values[joint] for joint in JOINTS], dtype=float)


def write_torque(device: Device, command: np.ndarray) -> None:
    device.write_torque([float(command[0]), 0.0, float(command[1]), float(command[2])])


def pace(deadline: float) -> float:
    now = time.monotonic()
    if now - deadline > DT:
        deadline = now
    elif deadline > now:
        time.sleep(deadline - now)
    return deadline + DT


def vector_text(values: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(value):.4f}" for value in values) + "]"


def gain_text(kp: np.ndarray, ki: np.ndarray, kd: np.ndarray,
              integral_limit: float) -> str:
    return (f"kp={vector_text(kp)} ki={vector_text(ki)} kd={vector_text(kd)} "
            f"integral_limit={integral_limit:.3f}")


def range_text(record: dict) -> str:
    """阶段内三个关节实际位置的最小值与最大值。"""
    count = int(record["count"])
    parts = []
    for column, name in enumerate(JOINT_NAMES):
        values = record["q"][:count, column]
        parts.append(f"{name} [{values.min():.4f}, {values.max():.4f}]")
    return "，".join(parts)


def fail(state: dict, stage: str, message: str) -> None:
    """记录失败阶段并抛出异常，退出时交还控制权并保存已采数据。"""
    state["failure"] = stage
    raise RuntimeError(message)


def new_phase(points: int) -> dict:
    return {
        "q": np.zeros((points, 3)),
        "qdot": np.zeros((points, 3)),
        "tau": np.zeros((points, 3)),
        "stamps": np.zeros(points),
        "count": 0,
        "integral": np.zeros(3),
    }


def limit_violation(current: np.ndarray):
    """返回第一个超出硬限位的 (列, 关节号, 当前值, 下限, 上限)，未越界返回 None。"""
    for column, joint in LIMITED_COLUMNS:
        low, high = JOINT_LIMITS[joint]
        if not low <= current[column] <= high:
            return column, joint, float(current[column]), low, high
    return None


def safe_bounds(joint: int):
    """安全区间为硬限位内侧收 SAFE_MARGIN；没有位置限位的关节返回 (None, None)。"""
    low, high = JOINT_LIMITS[joint]
    if low is None or high is None:
        return None, None
    return low + SAFE_MARGIN, high - SAFE_MARGIN


def check_held(held: np.ndarray, target: np.ndarray, state: dict,
               kp: np.ndarray, ki: np.ndarray, kd: np.ndarray,
               integral_limit: float) -> None:
    """测试阶段开始前检查小 yaw 与 pitch 的 held 位置在安全区间内。"""
    for column, joint in LIMITED_COLUMNS:
        low, high = JOINT_LIMITS[joint]
        safe_low, safe_high = safe_bounds(joint)
        if not safe_low <= held[column] <= safe_high:
            fail(state, STAGE_PRECHECK,
                 f"{STAGE_PRECHECK}检查失败：{JOINT_NAMES[column]} held 位置 "
                 f"{held[column]:.4f} rad 不在安全区间 [{safe_low:.4f}, {safe_high:.4f}] rad"
                 f"（硬限位 [{low:.4f}, {high:.4f}] rad 内侧收 {SAFE_MARGIN:.4f} rad）；"
                 f"失败阶段 {STAGE_PRECHECK}，保持阶段实际范围 "
                 f"{range_text(state['hold'])} rad；目标 {vector_text(target)} rad；"
                 f"{gain_text(kp, ki, kd, integral_limit)}")


def run_phase(device: Device, target: np.ndarray, record: dict, points: int,
              kp: np.ndarray, ki: np.ndarray, kd: np.ndarray, integral_limit: float,
              frame, integral: np.ndarray, stage: str, state: dict):
    """按固定目标推进一个阶段，逐点检查小 yaw 与 pitch 的硬限位。

    越界时立即交还控制权，记录越界采样点并中止。该点未发送力矩，tau 记为 NaN。
    count 为已记录点数，供退出时保存。
    """
    deadline = time.monotonic() + DT
    for k in range(points):
        current = joint_vector(frame, "angle")
        velocity = joint_vector(frame, "velocity")
        violation = limit_violation(current)
        if violation is not None:
            column, joint, value, low, high = violation
            device.release()
            record["q"][k] = current
            record["qdot"][k] = velocity
            record["tau"][k] = np.nan
            record["stamps"][k] = float(frame.server_time)
            record["count"] = k + 1
            record["integral"] = integral
            fail(state, stage,
                 f"{stage}检查失败：关节 {joint + 1}（{JOINT_NAMES[column]}）实际位置 "
                 f"{value:.4f} rad 超出硬限位 [{low:.4f}, {high:.4f}] rad，"
                 f"已交还控制权并中止，失败阶段 {stage}，"
                 f"本阶段实际范围 {range_text(record)} rad；"
                 f"目标 {vector_text(target)} rad；"
                 f"{gain_text(kp, ki, kd, integral_limit)}")
        error = target - current
        integral = np.clip(integral + error * DT, -integral_limit, integral_limit)
        command = np.clip(kp * error + ki * integral - kd * velocity,
                          -TORQUE_LIMIT, TORQUE_LIMIT)
        write_torque(device, command)
        record["q"][k] = current
        record["qdot"][k] = velocity
        record["tau"][k] = command
        record["stamps"][k] = float(frame.server_time)
        record["count"] = k + 1
        record["integral"] = integral
        deadline = pace(deadline)
        frame = device.update()
    return frame, integral


def save_result(path: Path, state: dict, arguments, kp: np.ndarray,
                ki: np.ndarray, kd: np.ndarray) -> None:
    """保存两阶段的采样、目标、积分状态、参数与失败阶段。"""
    hold = state["hold"]
    test = state["test"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        hold_q=hold["q"][:hold["count"]],
        hold_qdot=hold["qdot"][:hold["count"]],
        hold_tau=hold["tau"][:hold["count"]],
        hold_target=state["hold_target"],
        hold_stamps=hold["stamps"][:hold["count"]],
        hold_integral=hold["integral"],
        test_q=test["q"][:test["count"]],
        test_qdot=test["qdot"][:test["count"]],
        test_tau=test["tau"][:test["count"]],
        test_target=state["test_target"],
        test_stamps=test["stamps"][:test["count"]],
        test_integral=test["integral"],
        held=state["held"],
        dt=DT,
        joint=arguments.joint,
        kp=kp,
        ki=ki,
        kd=kd,
        integral_limit=arguments.integral_limit,
        hold_points=arguments.hold_points,
        test_points=arguments.test_points,
        step_deg=arguments.step_deg,
        direction=state["direction"],
        safe_margin=SAFE_MARGIN,
        torque_limit=TORQUE_LIMIT,
        failure=np.array(state["failure"]),
    )


def collect(arguments) -> None:
    column = COLUMN[arguments.joint]
    joint = arguments.joint - 1
    kp = np.array(BASE_KP, copy=True)
    ki = np.array(BASE_KI, copy=True)
    kd = np.array(BASE_KD, copy=True)
    kp[column] = arguments.kp
    ki[column] = arguments.ki
    kd[column] = arguments.kd

    device = Device(arguments.shm_name, arguments.sample_timeout)
    state = {
        "hold": new_phase(arguments.hold_points),
        "test": new_phase(arguments.test_points),
        "hold_target": np.full(3, np.nan),
        "test_target": np.full(3, np.nan),
        "held": np.full(3, np.nan),
        "direction": math.nan,
        "failure": "无",
        "stage": STAGE_PREP,
    }
    try:
        device.reset()
        first = device.update()
        device.set_roll_lock(float(first.angle[1]))
        start = joint_vector(first, "angle")
        target = np.array(start, copy=True)
        target[1] = 0.0
        target[2] = -0.1
        state["hold_target"] = target
        state["stage"] = STAGE_HOLD
        frame = first
        integral = np.zeros(3)
        frame, integral = run_phase(
            device, target, state["hold"], arguments.hold_points, kp, ki, kd,
            arguments.integral_limit, frame, integral, STAGE_HOLD, state)
        held = joint_vector(frame, "angle")
        state["held"] = held
        state["stage"] = STAGE_PRECHECK
        check_held(held, target, state, kp, ki, kd, arguments.integral_limit)

        safe_low, safe_high = safe_bounds(joint)
        step = math.radians(arguments.step_deg)
        direction = 1.0
        step_target = np.array(target, copy=True)
        if safe_high is None:
            # 大 yaw 没有位置限位，阶跃方向按 --step-deg 的符号
            direction = 1.0 if arguments.step_deg >= 0.0 else -1.0
            step_target[column] = held[column] + math.radians(arguments.step_deg)
        else:
            if held[column] + step > safe_high:
                direction = -1.0
            step_target[column] = held[column] + direction * step
        state["test_target"] = step_target
        state["direction"] = direction
        if safe_low is not None and (step_target[column] < safe_low
                                     or step_target[column] > safe_high):
            fail(state, STAGE_PRECHECK,
                 f"{STAGE_PRECHECK}检查失败：阶跃目标 {step_target[column]:.4f} rad "
                 f"超出安全区间 [{safe_low:.4f}, {safe_high:.4f}] rad，减小 --step-deg；"
                 f"失败阶段 {STAGE_PRECHECK}，held 位置 {held[column]:.4f} rad，"
                 f"保持阶段实际范围 {range_text(state['hold'])} rad；"
                 f"目标 {vector_text(step_target)} rad；"
                 f"{gain_text(kp, ki, kd, arguments.integral_limit)}")
        state["stage"] = STAGE_TEST
        frame, integral = run_phase(
            device, step_target, state["test"], arguments.test_points, kp, ki, kd,
            arguments.integral_limit, frame, integral, STAGE_TEST, state)
        device.release()
        violation = limit_violation(joint_vector(frame, "angle"))
        if violation is not None:
            axis, _, value, low, high = violation
            fail(state, STAGE_TEST,
                 f"测试末帧 {JOINT_NAMES[axis]} 实际位置 {value:.4f} rad 超出硬限位 "
                 f"[{low:.4f}, {high:.4f}] rad，已交还控制权")

        record = state["test"]
        q = record["q"][:record["count"]]
        qdot = record["qdot"][:record["count"]]
        tau = record["tau"][:record["count"]]
        final = float(np.mean(q[-50:, column]))
        peak = float(np.max(q[:, column])) if direction > 0 else float(np.min(q[:, column]))
        overshoot = (peak - step_target[column]) if direction > 0 else (step_target[column] - peak)
        error = q[:, column] - step_target[column]
        threshold = 0.05 * abs(step_target[column] - held[column])
        settled = record["count"]
        for index in range(record["count"] - 1, -1, -1):
            if abs(error[index]) > threshold:
                settled = index + 1
                break
        print(f"关节 {arguments.joint} {JOINT_NAMES[column]}")
        print(f"  kp={arguments.kp:.4f} ki={arguments.ki:.4f} kd={arguments.kd:.4f} "
              f"integral_limit={arguments.integral_limit:.3f}")
        print(f"  保持末位置 {held[column]:.4f} rad，阶跃目标 {step_target[column]:.4f} rad，"
              f"方向 {direction:+.0f}")
        print(f"  测试阶段被调关节实际位置范围 [{q[:, column].min():.4f}, "
              f"{q[:, column].max():.4f}] rad，"
              f"峰值速度 {np.max(np.abs(qdot[:, column])):.4f} rad/s")
        print(f"  末位置均值 {final:.4f} rad，稳态误差 {final - step_target[column]:.4f} rad")
        print(f"  超调 {overshoot:.4f} rad，调节时间 {settled * DT:.3f} s")
        print(f"  被调关节力矩范围 [{tau[:, column].min():.4f}, "
              f"{tau[:, column].max():.4f}] N·m，三轴力矩范围 "
              f"[{tau.min():.4f}, {tau.max():.4f}] N·m")
    finally:
        try:
            device.close()
        finally:
            if sys.exc_info()[0] is not None and state["failure"] == "无":
                state["failure"] = state["stage"]
            save_result(arguments.output, state, arguments, kp, ki, kd)
            if state["failure"] == "无":
                print(f"已保存到 {arguments.output}")
            else:
                print(f"已保存到 {arguments.output}（失败阶段：{state['failure']}）")


def main() -> None:
    parser = argparse.ArgumentParser(description="现场设备 PID 逐轴阶跃整定")
    parser.add_argument("--joint", type=int, choices=(1, 3, 4), required=True)
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--ki", type=float, default=None)
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--integral-limit", type=float, default=params.REAL_PID_INTEGRAL_LIMIT)
    parser.add_argument("--step-deg", type=float, default=5.0)
    parser.add_argument("--hold-points", type=int, default=200)
    parser.add_argument("--test-points", type=int, default=300)
    parser.add_argument("--shm-name", default="/bcl_serial_comm")
    parser.add_argument("--sample-timeout", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("data/pid_tune_real.npz"))
    arguments = parser.parse_args()
    column = COLUMN[arguments.joint]
    if arguments.kp is None:
        arguments.kp = float(BASE_KP[column])
    if arguments.ki is None:
        arguments.ki = float(BASE_KI[column])
    if arguments.kd is None:
        arguments.kd = float(BASE_KD[column])
    if arguments.hold_points <= 0 or arguments.test_points <= 0:
        raise ValueError("hold-points 与 test-points 必须为正")
    if not arguments.integral_limit > 0.0:
        raise ValueError("integral-limit 必须为正")
    if not 0.0 < abs(arguments.step_deg) <= 90.0:
        raise ValueError("step-deg 的绝对值必须在 (0, 90] 度之间")
    collect(arguments)


if __name__ == "__main__":
    main()
