"""roll 轴锁定三自由度数据采集（现场设备）。

拍摄车交付时 roll 已由机械锁定。本脚本通过 device_ipc 接管四轴纯力矩，用
set_roll_lock 打开姿态滤波的 roll 固定模式（IPC 同时屏蔽 roll 力矩），按
collect_roll_locked.py 的分段协议在三轴闭环采集，保存格式与仿真数据一致。

与仿真采集的区别：
  * 时间按 10 ms 实时节拍推进，24 段 × 300 点约 72 s，另加每段保持时间；
  * 初始状态取实测值，参考轨迹按实测首点平移；
  * roll 角取 reset() 后第一帧的原始测量，全部分段共用；
  * PID 不含前馈；
  * 小 yaw 与 pitch 的硬限位取手动遥控端点内侧 0.03 rad；采集目标在硬限位内侧再留 0.07 rad 并填满该区间；实际越界时丢弃该段重采；
  * 小 yaw 与 pitch 的目标位置经过速度、加速度受限的平滑，避免目标切换造成力矩饱和与机械冲击。

运行前确认拍摄车静止、roll 已机械锁定、串口通信服务端已启动。

用法：
    python3 python/acquisition/collect_roll_locked_real.py \
        --segments 24 --points 300 --output data/roll_locked_data_real.npz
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
from collect_roll_locked import JOINTS, JOINT_NAMES, KINDS, reference
from gimbal_env import DT, JOINT_LIMITS
from device_ipc import Device

SEGMENTS = 24
POINTS = 300
HOLD_POINTS = 300
MAX_ATTEMPTS = 6
TARGET_MARGIN = 0.07
# static 分段平移后目标与实测首点只差浮点舍入量，低于该阈值的偏差不参与范围缩放
TARGET_SCALE_TOLERANCE = 1.0e-9
# JOINTS 顺序为大 yaw、小 yaw、pitch；列 1 是小 yaw（关节 2），列 2 是 pitch（关节 3）
LIMITED_COLUMNS = ((1, 2), (2, 3))
# 小 yaw 与 pitch 目标平滑：限制目标速度与加速度，避免目标切换时力矩饱和与机械冲击
SMALL_YAW_COLUMN = 1
SMALL_YAW_JOINT = JOINTS[1]
PITCH_COLUMN = 2
PITCH_JOINT = JOINTS[2]
SMALL_YAW_TARGET_MAX_VELOCITY = 2.0
SMALL_YAW_TARGET_MAX_ACCELERATION = 30.0
SMALL_YAW_TARGET_TRACK_GAIN = 12.0
PITCH_TARGET_MAX_VELOCITY = 2.0
PITCH_TARGET_MAX_ACCELERATION = 30.0
PITCH_TARGET_TRACK_GAIN = 12.0

GAINS_KP = np.array([params.REAL_PID_KP[joint] for joint in JOINTS], dtype=float)
GAINS_KI = np.array([params.REAL_PID_KI[joint] for joint in JOINTS], dtype=float)
GAINS_KD = np.array([params.REAL_PID_KD[joint] for joint in JOINTS], dtype=float)
TORQUE_LIMIT = np.array([params.AXIS_TORQUE_LIMIT[joint] for joint in JOINTS],
                        dtype=float)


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


def pid_command(error: np.ndarray, integral: np.ndarray, target_velocity: np.ndarray,
                velocity: np.ndarray):
    integral = np.clip(integral + error * DT, -params.REAL_PID_INTEGRAL_LIMIT,
                       params.REAL_PID_INTEGRAL_LIMIT)
    command = (GAINS_KP * error + GAINS_KI * integral
               + GAINS_KD * (target_velocity - velocity))
    command = np.clip(command, -TORQUE_LIMIT, TORQUE_LIMIT)
    return command, integral


def smooth_joint_target(start: float, desired: np.ndarray, max_velocity: float,
                        max_acceleration: float, track_gain: float):
    """把期望的关节目标平滑成速度、加速度受限的目标轨迹。

    返回平滑后的目标位置与目标速度；起点取当前关节角，目标速度从零开始。
    """
    target = np.zeros(len(desired))
    velocity = np.zeros(len(desired))
    position = float(start)
    speed = 0.0
    for k in range(len(desired)):
        desired_speed = track_gain * (float(desired[k]) - position)
        desired_speed = min(max(desired_speed, -max_velocity), max_velocity)
        speed += min(max(desired_speed - speed, -max_acceleration * DT),
                     max_acceleration * DT)
        position += speed * DT
        target[k] = position
        velocity[k] = speed
    return target, velocity


def hold(device: Device, target_q: np.ndarray, target_v: np.ndarray, points: int,
         frame, initial_integral: np.ndarray):
    """沿保持目标轨迹做 PID 保持，返回末帧与积分状态。"""
    integral = np.array(initial_integral, dtype=float, copy=True)
    deadline = time.monotonic() + DT
    for k in range(points):
        current = joint_vector(frame, "angle")
        velocity = joint_vector(frame, "velocity")
        command, integral = pid_command(target_q[k] - current, integral, target_v[k],
                                        velocity)
        write_torque(device, command)
        deadline = pace(deadline)
        frame = device.update()
    return frame, integral


def hold_at_current(device: Device, points: int, initial_integral: np.ndarray):
    """大 yaw 保持当前角，小 yaw 平滑回到 0，pitch 到 -0.1，返回末帧与积分状态。"""
    frame = device.update()
    held = joint_vector(frame, "angle")
    target_q = np.tile(held, (points, 1))
    target_v = np.zeros((points, 3))
    target, velocity = smooth_joint_target(
        held[SMALL_YAW_COLUMN], np.zeros(points),
        SMALL_YAW_TARGET_MAX_VELOCITY, SMALL_YAW_TARGET_MAX_ACCELERATION,
        SMALL_YAW_TARGET_TRACK_GAIN)
    target_q[:, SMALL_YAW_COLUMN] = target
    target_v[:, SMALL_YAW_COLUMN] = velocity
    target, velocity = smooth_joint_target(
        held[PITCH_COLUMN], np.full(points, -0.1),
        PITCH_TARGET_MAX_VELOCITY, PITCH_TARGET_MAX_ACCELERATION,
        PITCH_TARGET_TRACK_GAIN)
    target_q[:, PITCH_COLUMN] = target
    target_v[:, PITCH_COLUMN] = velocity
    return hold(device, target_q, target_v, points, frame, initial_integral)


def fit_target(target_q: np.ndarray, target_v: np.ndarray,
               start_angle: np.ndarray) -> bool:
    """以实测首点为中心缩放小 yaw 与 pitch 的目标，使其填满安全区间。"""
    for column, joint in LIMITED_COLUMNS:
        low, high = JOINT_LIMITS[joint]
        lower = low + TARGET_MARGIN
        upper = high - TARGET_MARGIN
        start = float(start_angle[column])
        if start < lower or start > upper:
            return False
        deviation = target_q[:, joint] - start
        maximum = float(np.max(deviation))
        minimum = float(np.min(deviation))
        ratios = []
        if maximum > TARGET_SCALE_TOLERANCE:
            ratios.append((upper - start) / maximum)
        if minimum < -TARGET_SCALE_TOLERANCE:
            ratios.append((lower - start) / minimum)
        if not ratios:
            continue
        scale = min(ratios)
        target_q[:, joint] = start + scale * deviation
        target_v[:, joint] *= scale
    return True


def run_segment(device: Device, target_q: np.ndarray, target_v: np.ndarray,
                initial_frame, initial_integral: np.ndarray, points: int):
    """按目标轨迹推进一段；小 yaw 或 pitch 实际越界时返回 None。"""
    q = np.zeros((points, 3))
    qdot = np.zeros((points, 3))
    tau = np.zeros((points, 3))
    torque_readback = np.zeros((points, 3))
    server_time = np.zeros(points)
    mcu_age = np.zeros(points)
    imu_age = np.zeros(points)
    integral = np.array(initial_integral, dtype=float, copy=True)
    frame = initial_frame
    deadline = time.monotonic() + DT
    for k in range(points):
        current = joint_vector(frame, "angle")
        velocity = joint_vector(frame, "velocity")
        for column, joint in LIMITED_COLUMNS:
            low, high = JOINT_LIMITS[joint]
            if current[column] < low or current[column] > high:
                write_torque(device, np.zeros(3))
                return None
        command, integral = pid_command(
            target_q[k, list(JOINTS)] - current, integral,
            target_v[k, list(JOINTS)], velocity)
        write_torque(device, command)
        q[k] = current
        qdot[k] = velocity
        tau[k] = command
        torque_readback[k] = joint_vector(frame, "torque")
        server_time[k] = float(frame.server_time)
        mcu_age[k] = float(frame.mcu_age)
        imu_age[k] = float(frame.imu_age)
        deadline = pace(deadline)
        if k + 1 < points:
            frame = device.update()
    return dict(q=q, qdot=qdot, tau=tau, torque_readback=torque_readback,
                server_time=server_time, mcu_age=mcu_age, imu_age=imu_age,
                integral=integral)


def collect(arguments) -> None:
    rng = np.random.default_rng(arguments.seed)
    device = Device(arguments.shm_name, arguments.sample_timeout)
    try:
        device.write_torque(np.zeros(4))
        device.reset()
        first = device.update()
        locked_angle = float(first.angle[1])
        device.set_roll_lock(locked_angle)
        print(f"锁定角 {locked_angle:.4f} rad；接管四轴纯力矩，roll 力矩由 IPC 屏蔽")

        q = np.zeros((arguments.segments, arguments.points, 3))
        qdot = np.zeros_like(q)
        tau = np.zeros_like(q)
        locked_angle_all = np.zeros(arguments.segments)
        terrain = np.zeros((arguments.segments, 2))
        base_yaw = np.zeros(arguments.segments)
        initial_angle = np.zeros((arguments.segments, 3))
        initial_velocity = np.zeros((arguments.segments, 3))
        torque_readback = np.zeros_like(q)
        server_time = np.zeros((arguments.segments, arguments.points))
        mcu_age = np.zeros_like(server_time)
        imu_age = np.zeros_like(server_time)

        integral = np.zeros(3)
        for segment in range(arguments.segments):
            kind = KINDS[segment % len(KINDS)]
            record = None
            for _attempt in range(MAX_ATTEMPTS):
                settled, integral = hold_at_current(device, arguments.hold_points,
                                                    integral)
                start_angle = joint_vector(settled, "angle")
                target_q, target_v = reference(rng, arguments.points, kind, 1.0)
                offset = start_angle - target_q[0, list(JOINTS)]
                target_q[:, list(JOINTS)] += offset
                if not fit_target(target_q, target_v, start_angle):
                    print(f"第 {segment:2d} 段目标超出安全区间，丢弃重采")
                    continue
                for column, joint, max_velocity, max_acceleration, track_gain in (
                        (SMALL_YAW_COLUMN, SMALL_YAW_JOINT,
                         SMALL_YAW_TARGET_MAX_VELOCITY, SMALL_YAW_TARGET_MAX_ACCELERATION,
                         SMALL_YAW_TARGET_TRACK_GAIN),
                        (PITCH_COLUMN, PITCH_JOINT,
                         PITCH_TARGET_MAX_VELOCITY, PITCH_TARGET_MAX_ACCELERATION,
                         PITCH_TARGET_TRACK_GAIN)):
                    target, velocity = smooth_joint_target(
                        float(start_angle[column]), target_q[:, joint],
                        max_velocity, max_acceleration, track_gain)
                    target_q[:, joint] = target
                    target_v[:, joint] = velocity
                result = run_segment(device, target_q, target_v, settled, integral,
                                     arguments.points)
                if result is not None:
                    record = result
                    integral = record["integral"]
                    break
                print(f"第 {segment:2d} 段实际超出限位，丢弃重采")
            if record is None:
                raise RuntimeError(
                    f"第 {segment} 段连续 {MAX_ATTEMPTS} 次超出限位，检查初始姿态或保持时间")

            q[segment] = record["q"]
            qdot[segment] = record["qdot"]
            tau[segment] = record["tau"]
            torque_readback[segment] = record["torque_readback"]
            server_time[segment] = record["server_time"]
            mcu_age[segment] = record["mcu_age"]
            imu_age[segment] = record["imu_age"]
            locked_angle_all[segment] = locked_angle
            terrain[segment] = [float(settled.slope_angle), float(settled.slope_direction)]
            base_yaw[segment] = float(settled.base_yaw)
            initial_angle[segment] = q[segment, 0]
            initial_velocity[segment] = qdot[segment, 0]
            print(f"第 {segment:2d} 段 {kind:6s}，位置范围 " + "，".join(
                f"[{q[segment, :, column].min():.3f}, "
                f"{q[segment, :, column].max():.3f}]"
                for column in range(3)) + " rad")

        output = Path(arguments.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            q=q,
            qdot=qdot,
            tau=tau,
            locked_angle=locked_angle_all,
            terrain=terrain,
            base_yaw=base_yaw,
            initial_angle=initial_angle,
            initial_velocity=initial_velocity,
            dt=DT,
            points=arguments.points,
            gravity=params.GRAVITY,
            mass=np.array(params.MASSES),
            com=np.array(params.COM),
            inertia=np.array(params.INERTIA),
            joint_offsets=np.array(params.JOINT_OFFSETS),
            damping=np.array(params.DAMPING),
            torque_readback=torque_readback,
            server_time=server_time,
            mcu_age=mcu_age,
            imu_age=imu_age,
            version=np.array("collect_roll_locked_real/3"),
        )
        print(f"已保存 {arguments.segments} 段到 {output}")
        for column, name in enumerate(JOINT_NAMES):
            print(f"{name} 位置范围 [{q[:, :, column].min():.4f}, "
                  f"{q[:, :, column].max():.4f}] rad，速度范围 "
                  f"[{qdot[:, :, column].min():.4f}, "
                  f"{qdot[:, :, column].max():.4f}] rad/s")
        print(f"力矩范围 [{tau.min():.4f}, {tau.max():.4f}] N·m")
    finally:
        try:
            device.write_torque(np.zeros(4))
        finally:
            device.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="roll 轴锁定三自由度数据采集（现场设备）")
    parser.add_argument("--segments", type=int, default=SEGMENTS)
    parser.add_argument("--points", type=int, default=POINTS)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output", type=Path, default=Path("data/roll_locked_data_real.npz"))
    parser.add_argument("--shm-name", default="/bcl_serial_comm")
    parser.add_argument("--sample-timeout", type=float, default=0.5)
    parser.add_argument("--hold-points", type=int, default=HOLD_POINTS)
    arguments = parser.parse_args()
    if arguments.segments <= 0 or arguments.points <= 0:
        raise ValueError("segments 与 points 必须为正")
    if arguments.hold_points <= 0:
        raise ValueError("保持点数必须为正")
    if not arguments.sample_timeout > 0.0:
        raise ValueError("采样超时阈值必须为正")
    collect(arguments)


if __name__ == "__main__":
    main()
