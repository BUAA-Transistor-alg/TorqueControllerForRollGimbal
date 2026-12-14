"""实车 PID 逐轴阶跃整定。

对指定关节做一次阶跃：先在安全区间内保持，再给目标一个正（或负）向阶跃，
记录角度、角速度与力矩，打印稳态误差、超调、调节时间与速度峰值。

PID 不含前馈；保持与阶跃使用同一组积分状态，积分限幅可单独指定。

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
from robot_ipc import Robot

SAFE_MARGIN = math.radians(5.0)
COLUMN = {1: 0, 3: 1, 4: 2}
TORQUE_LIMIT = np.array([params.AXIS_TORQUE_LIMIT[joint] for joint in JOINTS],
                        dtype=float)
BASE_KP = np.array([params.REAL_PID_KP[joint] for joint in JOINTS], dtype=float)
BASE_KI = np.array([params.REAL_PID_KI[joint] for joint in JOINTS], dtype=float)
BASE_KD = np.array([params.REAL_PID_KD[joint] for joint in JOINTS], dtype=float)


def joint_vector(frame, name: str) -> np.ndarray:
    values = getattr(frame, name)
    return np.array([values[joint] for joint in JOINTS], dtype=float)


def write_torque(robot: Robot, command: np.ndarray) -> None:
    robot.write_torque([float(command[0]), 0.0, float(command[1]), float(command[2])])


def pace(deadline: float) -> float:
    now = time.monotonic()
    if now - deadline > DT:
        deadline = now
    elif deadline > now:
        time.sleep(deadline - now)
    return deadline + DT


def clamp_safe(target: np.ndarray) -> None:
    for column, joint in ((1, 2), (2, 3)):
        low, high = JOINT_LIMITS[joint]
        target[column] = min(max(target[column], low + SAFE_MARGIN),
                             high - SAFE_MARGIN)


def check_actual(current: np.ndarray) -> None:
    for column, joint in ((1, 2), (2, 3)):
        low, high = JOINT_LIMITS[joint]
        if current[column] < low or current[column] > high:
            raise RuntimeError(f"关节 {joint + 1} 超出限位：{current[column]:.4f}")


def run(robot: Robot, target: np.ndarray, points: int,
        kp: np.ndarray, ki: np.ndarray, kd: np.ndarray, integral_limit: float,
        frame, integral: np.ndarray, check: bool):
    """按固定目标推进，返回 (末帧, 积分, q, qdot, tau, 时间)。"""
    q = np.zeros((points, 3))
    qdot = np.zeros((points, 3))
    tau = np.zeros((points, 3))
    stamps = np.zeros(points)
    deadline = time.monotonic()
    for k in range(points):
        current = joint_vector(frame, "angle")
        velocity = joint_vector(frame, "velocity")
        if check:
            check_actual(current)
        error = target - current
        integral = np.clip(integral + error * DT, -integral_limit, integral_limit)
        command = np.clip(kp * error + ki * integral - kd * velocity,
                          -TORQUE_LIMIT, TORQUE_LIMIT)
        write_torque(robot, command)
        q[k] = current
        qdot[k] = velocity
        tau[k] = command
        stamps[k] = float(frame.server_time)
        deadline = pace(deadline)
        frame = robot.update()
    return frame, integral, q, qdot, tau, stamps


def collect(arguments) -> None:
    column = COLUMN[arguments.joint]
    joint = arguments.joint - 1
    kp = np.array(BASE_KP, copy=True)
    ki = np.array(BASE_KI, copy=True)
    kd = np.array(BASE_KD, copy=True)
    kp[column] = arguments.kp
    ki[column] = arguments.ki
    kd[column] = arguments.kd

    robot = Robot(arguments.shm_name, arguments.sample_timeout)
    try:
        robot.write_torque(np.zeros(4))
        robot.reset()
        first = robot.update()
        robot.set_roll_lock(float(first.angle[1]))
        start = joint_vector(first, "angle")
        target = np.array(start, copy=True)
        target[1] = 0.0
        target[2] = -0.1
        frame = first
        integral = np.zeros(3)
        frame, integral, _, _, _, _ = run(
            robot, target, arguments.hold_points, kp, ki, kd,
            arguments.integral_limit, frame, integral, check=False)
        held = joint_vector(frame, "angle")

        low, high = JOINT_LIMITS[joint]
        safe_low = low + SAFE_MARGIN
        safe_high = high - SAFE_MARGIN
        direction = 1.0
        if held[column] + math.radians(arguments.step_deg) > safe_high:
            direction = -1.0
        step_target = np.array(target, copy=True)
        step_target[column] = held[column] + direction * math.radians(arguments.step_deg)
        if step_target[column] < safe_low or step_target[column] > safe_high:
            raise RuntimeError("阶跃目标超出安全区间，减小 --step-deg")
        frame, integral, q, qdot, tau, stamps = run(
            robot, step_target, arguments.test_points, kp, ki, kd,
            arguments.integral_limit, frame, integral, check=True)

        q = q[: arguments.test_points]
        final = float(np.mean(q[-50:, column]))
        peak = float(np.max(q[:, column])) if direction > 0 else float(np.min(q[:, column]))
        overshoot = (peak - step_target[column]) if direction > 0 else (step_target[column] - peak)
        error = q[:, column] - step_target[column]
        threshold = 0.05 * abs(step_target[column] - held[column])
        settled = arguments.test_points
        for index in range(arguments.test_points - 1, -1, -1):
            if abs(error[index]) > threshold:
                settled = index + 1
                break
        print(f"关节 {arguments.joint} {JOINT_NAMES[column]}")
        print(f"  kp={arguments.kp:.4f} ki={arguments.ki:.4f} kd={arguments.kd:.4f} "
              f"integral_limit={arguments.integral_limit:.3f}")
        print(f"  保持末位置 {held[column]:.4f} rad，阶跃目标 {step_target[column]:.4f} rad，"
              f"方向 {direction:+.0f}")
        print(f"  末位置均值 {final:.4f} rad，稳态误差 {final - step_target[column]:.4f} rad")
        print(f"  超调 {overshoot:.4f} rad，调节时间 {settled * DT:.3f} s，"
              f"峰值速度 {np.max(np.abs(qdot[:, column])):.4f} rad/s")
        print(f"  力矩范围 [{tau.min():.4f}, {tau.max():.4f}] N·m")

        output = Path(arguments.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, q=q, qdot=qdot, tau=tau, target=step_target,
                            held=held, dt=DT, joint=arguments.joint, kp=kp, ki=ki, kd=kd,
                            integral_limit=arguments.integral_limit, stamps=stamps)
        print(f"已保存到 {output}")
    finally:
        try:
            robot.write_torque(np.zeros(4))
        finally:
            robot.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="实车 PID 逐轴阶跃整定")
    parser.add_argument("--joint", type=int, choices=(1, 3, 4), required=True)
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--ki", type=float, default=None)
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--integral-limit", type=float, default=params.REAL_PID_INTEGRAL_LIMIT)
    parser.add_argument("--step-deg", type=float, default=5.0)
    parser.add_argument("--hold-points", type=int, default=200)
    parser.add_argument("--test-points", type=int, default=300)
    parser.add_argument("--shm-name", default="/s2c_serial_comm")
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
    collect(arguments)


if __name__ == "__main__":
    main()
