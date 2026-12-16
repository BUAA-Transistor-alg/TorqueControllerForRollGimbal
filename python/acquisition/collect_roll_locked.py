"""roll 轴锁定三自由度数据采集（仿真）：限位内闭环 PID，按段轮换静态、阶跃与多正弦参考。

锁定 roll 轴后仿真只推进大 yaw、小 yaw、pitch 三个关节，roll 角固定且速度为零，
因此状态与力矩都是三自由度；每段记录该段的锁定角度，供后续辨识使用。
采集内容保存为 npz：
  q, qdot, tau        (segments, points, 3)，关节顺序大 yaw、小 yaw、pitch
  locked_angle        (segments,)
  terrain             (segments, 2)，slope_angle, slope_direction
  base_yaw            (segments,)
  initial_angle, initial_velocity (segments, 3)
  dt, points, gravity
  mass, com, inertia, joint_offsets, damping  真实四自由度参数

本脚本在仿真环境中按计算速度推进，不等待实时；现场设备采集使用
python/acquisition/collect_roll_locked_real.py。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math

import numpy as np

import gimbal_dynamics as gd
import params
from gimbal_env import GimbalEnv, JOINT_LIMITS

DT = 0.01
POINTS = 300
SEGMENTS = 24
TILT_LIMIT = 20.0 * math.pi / 180.0
# 锁定角度在 roll 限位内留 1 度余量，避免 reset 夹取改变该段的锁定角
ROLL_LOCK_MARGIN = 1.0 * math.pi / 180.0
LOCKED_ANGLE_RANGE = (JOINT_LIMITS[1][0] + ROLL_LOCK_MARGIN,
                      JOINT_LIMITS[1][1] - ROLL_LOCK_MARGIN)
# 锁定后只驱动大 yaw、小 yaw、pitch 三个关节
JOINTS = (0, 2, 3)
JOINT_NAMES = ("大 yaw", "小 yaw", "pitch")
KINDS = ("static", "step", "multi")


def multisine(rng: np.random.Generator, points: int, low: float, high: float,
              margin: float, modes: int, frequency_low: float, frequency_high: float):
    """在 [low, high] 内构造多正弦参考，按预测极值缩放幅值。"""
    time = np.arange(points) * DT
    center = rng.uniform(low + 0.35 * (high - low), high - 0.35 * (high - low))
    span = min(center - low, high - center) * margin
    angle = np.full(points, center)
    velocity = np.zeros(points)
    frequency_low = max(frequency_low, 0.3)
    frequency_high = max(frequency_high, frequency_low * 1.2)
    for _ in range(modes):
        frequency = rng.uniform(frequency_low, frequency_high)
        phase = rng.uniform(-math.pi, math.pi)
        weight = rng.uniform(0.4, 1.0)
        angle += weight * np.sin(frequency * time + phase)
        velocity += weight * frequency * np.cos(frequency * time + phase)
    deviation = np.max(np.abs(angle - center))
    if deviation > 1.0e-9:
        gain = span / deviation
        angle = center + gain * (angle - center)
        velocity = gain * velocity
    return angle, velocity


def step_reference(rng: np.random.Generator, points: int, low: float, high: float,
                   margin: float):
    """随机分段常值目标，形成阶跃与斜坡。"""
    span = (high - low) * 0.5 * margin
    center = rng.uniform(low + span, high - span)
    values = np.zeros(points)
    velocity = np.zeros(points)
    level = center
    k = 0
    safe_low = low + 0.12 * (high - low)
    safe_high = high - 0.14 * (high - low)
    while k < points:
        hold = int(rng.integers(15, 70))
        target = center + rng.uniform(-1.0, 1.0) * span
        target = float(np.clip(target, safe_low, safe_high))
        ramp = int(rng.integers(15, 40))
        count = max(0, min(ramp, points - k))
        values[k:k + ramp] = np.linspace(level, target, ramp)[:count]
        velocity[k:k + ramp] = (target - level) / (ramp * DT)
        k += ramp
        values[k:k + hold] = target
        level = target
        k += hold
    return values[:points], velocity[:points]


def reference(rng: np.random.Generator, points: int, kind: str, strength: float):
    """按参考类型生成四关节目标轨迹；roll 列不使用，由调用方设置锁定角。"""
    angle = np.zeros((points, 4))
    velocity = np.zeros((points, 4))
    # 大 yaw 不限位，但转速过高会通过耦合把其余关节甩出限位，因此频率上限取 3 rad/s
    angle[:, 0], velocity[:, 0] = multisine(rng, points, -1.1, 1.1, 0.95,
                                            int(rng.integers(2, 4)), 0.5, 3.0)
    for joint in (2, 3):
        low, high = JOINT_LIMITS[joint]
        if kind == "static":
            span = (high - low) * 0.22
            center = rng.uniform(low + span * 1.2, high - span * 1.2)
            angle[:, joint] = center
            velocity[:, joint] = 0.0
        elif kind == "step":
            angle[:, joint], velocity[:, joint] = step_reference(
                rng, points, low, high, 0.85 * strength)
        else:
            frequency_high = rng.uniform(2.5, 5.5)
            safe_low = low + 0.10 * (high - low)
            safe_high = high - 0.12 * (high - low)
            angle[:, joint], velocity[:, joint] = multisine(
                rng, points, safe_low, safe_high, rng.uniform(0.85, 0.97) * strength,
                int(rng.integers(2, 5)), 0.6, frequency_high * strength)
    return angle, velocity


def simulate_segment(rng: np.random.Generator, kind: str, strength: float, points: int,
                     slope: float, direction: float, yaw: float, locked_angle: float,
                     diagnostics: list):
    """锁定 roll 轴后做一次闭环仿真；返回数据或 None（超出限位或状态非法）。"""
    env = GimbalEnv(dt=DT, refinement=2)
    target_q, target_v = reference(rng, points, kind, strength)
    initial_angle = np.array(target_q[0], dtype=float)
    initial_angle[1] = locked_angle
    observation = env.reset({"angle": initial_angle, "velocity": np.zeros(4),
                             "terrain": {"slope_angle": slope,
                                         "slope_direction": direction},
                             "base": {"yaw": yaw}})
    env.lock_roll()
    observation = env.observation()
    actual_locked = float(observation["angle"][1])
    q = np.zeros((points, 3))
    qdot = np.zeros((points, 3))
    tau = np.zeros((points, 3))
    gains_kp = np.array([params.PID_KP[joint] for joint in JOINTS]) * rng.uniform(0.85, 1.2, 3)
    gains_ki = np.array([params.PID_KI[joint] for joint in JOINTS]) * rng.uniform(0.7, 1.3, 3)
    gains_kd = np.array([params.PID_KD[joint] for joint in JOINTS]) * rng.uniform(0.85, 1.15, 3)
    integral = np.zeros(3)
    for k in range(points):
        current = observation["angle"][list(JOINTS)]
        velocity = observation["velocity"][list(JOINTS)]
        q[k] = current
        qdot[k] = velocity
        error = target_q[k, list(JOINTS)] - current
        integral = np.clip(integral + error * DT, -params.PID_INTEGRAL_LIMIT,
                           params.PID_INTEGRAL_LIMIT)
        command = (gains_kp * error + gains_ki * integral
                   + gains_kd * (target_v[k, list(JOINTS)] - velocity))
        observation = env.step({"torque": [float(command[0]), 0.0,
                                           float(command[1]), float(command[2])]})
        tau[k] = observation["torque"][list(JOINTS)]
    env.close()
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qdot))):
        diagnostics.append((kind, strength, "状态出现非有限值"))
        return None
    if not (JOINT_LIMITS[1][0] <= actual_locked <= JOINT_LIMITS[1][1]):
        diagnostics.append((kind, strength, f"锁定角 {actual_locked:.4f} 超出 roll 限位"))
        return None
    for column, joint in enumerate(JOINTS):
        low, high = JOINT_LIMITS[joint]
        if low is None:
            # 大 yaw 无限位
            continue
        if np.any(q[:, column] < low) or np.any(q[:, column] > high):
            diagnostics.append((kind, strength,
                                f"关节 {joint + 1} 实际范围 {q[:, column].min():.4f} "
                                f"到 {q[:, column].max():.4f}"))
            return None
    return dict(q=q, qdot=qdot, tau=tau, locked_angle=actual_locked)


def collect(segments: int, seed: int, points: int, output: Path) -> None:
    print("仿真采集：按计算速度推进，不等待实时；现场设备采集使用 collect_roll_locked_real.py")
    rng = np.random.default_rng(seed)
    q = np.zeros((segments, points, 3))
    qdot = np.zeros((segments, points, 3))
    tau = np.zeros((segments, points, 3))
    locked_angle = np.zeros(segments)
    terrain = np.zeros((segments, 2))
    base_yaw = np.zeros(segments)
    initial_angle = np.zeros((segments, 3))
    initial_velocity = np.zeros((segments, 3))
    for segment in range(segments):
        kind = KINDS[segment % len(KINDS)]
        slope = rng.uniform(0.0, TILT_LIMIT)
        direction = rng.uniform(0.0, 2.0 * math.pi)
        yaw = rng.uniform(-math.pi, math.pi)
        lock = rng.uniform(LOCKED_ANGLE_RANGE[0], LOCKED_ANGLE_RANGE[1])
        strength = 1.0
        result = None
        diagnostics = []
        for _attempt in range(6):
            candidate = simulate_segment(rng, kind, strength, points, slope, direction,
                                         yaw, lock, diagnostics)
            if candidate is not None:
                result = candidate
                break
            strength *= 0.55
        if result is None:
            print("失败诊断：")
            for item in diagnostics:
                print("  类型 %s，强度 %.3f，%s" % item)
            raise RuntimeError(f"第 {segment} 段始终超出关节限位，请降低激励幅值")
        q[segment] = result["q"]
        qdot[segment] = result["qdot"]
        tau[segment] = result["tau"]
        locked_angle[segment] = result["locked_angle"]
        terrain[segment] = [slope, direction]
        base_yaw[segment] = yaw
        initial_angle[segment] = result["q"][0]
        initial_velocity[segment] = result["qdot"][0]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        q=q,
        qdot=qdot,
        tau=tau,
        locked_angle=locked_angle,
        terrain=terrain,
        base_yaw=base_yaw,
        initial_angle=initial_angle,
        initial_velocity=initial_velocity,
        dt=DT,
        points=points,
        gravity=params.GRAVITY,
        mass=np.array(params.MASSES),
        com=np.array(params.COM),
        inertia=np.array(params.INERTIA),
        joint_offsets=np.array(params.JOINT_OFFSETS),
        damping=np.array(params.DAMPING),
    )
    print(f"已保存 {segments} 段到 {output}")
    print(f"锁定角范围 [{locked_angle.min():.4f}, {locked_angle.max():.4f}] rad")
    for column, name in enumerate(JOINT_NAMES):
        print(f"{name} 位置范围 [{q[:, :, column].min():.4f}, "
              f"{q[:, :, column].max():.4f}] rad，速度范围 "
              f"[{qdot[:, :, column].min():.4f}, {qdot[:, :, column].max():.4f}] rad/s")
    print(f"力矩范围 [{tau.min():.4f}, {tau.max():.4f}] N·m")
    print(f"坡度范围 [0, {terrain[:, 0].max():.4f}] rad")


def main() -> None:
    parser = argparse.ArgumentParser(description="roll 轴锁定三自由度数据采集")
    parser.add_argument("--segments", type=int, default=SEGMENTS)
    parser.add_argument("--points", type=int, default=POINTS)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output", type=Path, default=Path("data/roll_locked_data.npz"))
    arguments = parser.parse_args()
    collect(arguments.segments, arguments.seed, arguments.points, arguments.output)


if __name__ == "__main__":
    main()
