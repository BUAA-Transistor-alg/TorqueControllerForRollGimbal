"""roll 轴锁定三自由度数据采集（实车）。

车辆交付时 roll 已由机械锁定。本脚本通过 robot_ipc 接管四轴纯力矩，用
set_roll_lock 打开姿态滤波的 roll 固定模式（IPC 同时屏蔽 roll 力矩），按
collect_roll_locked.py 的分段协议在三轴闭环采集，保存格式与仿真数据一致。

与仿真采集的区别：
  * 时间按 10 ms 实时节拍推进，24 段 × 300 点约 72 s，另加每段保持时间；
  * 初始状态取实测值，参考轨迹按实测首点平移；
  * roll 角取 reset() 后第一帧的原始测量，全部分段共用；
  * PID 不含前馈。

运行前确认车辆静止、roll 已机械锁定、串口通信服务端已启动。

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
import time

import numpy as np

import params
from collect_roll_locked import JOINTS, JOINT_NAMES, KINDS, reference
from gimbal_env import DT, JOINT_LIMITS
from robot_ipc import Robot

SEGMENTS = 24
POINTS = 300
HOLD_POINTS = 100
HOLD_ATTEMPTS = 3
MAX_ATTEMPTS = 6
STRENGTH_DECAY = 0.55
SETTLE_VELOCITY = 0.05
TARGET_MARGIN = 0.02
MAX_BASE_YAW_RATE = 0.1

GAINS_KP = np.array([params.PID_KP[joint] for joint in JOINTS], dtype=float)
GAINS_KI = np.array([params.PID_KI[joint] for joint in JOINTS], dtype=float)
GAINS_KD = np.array([params.PID_KD[joint] for joint in JOINTS], dtype=float)
TORQUE_LIMIT = np.array([params.AXIS_TORQUE_LIMIT[joint] for joint in JOINTS],
                        dtype=float)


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


def check_angle(angle: np.ndarray, big_yaw_limit: float) -> None:
    if abs(float(angle[0])) > big_yaw_limit:
        raise RuntimeError(f"大 yaw 超出可用行程：{angle[0]:.4f} rad")
    for column, joint in enumerate(JOINTS):
        low, high = JOINT_LIMITS[joint]
        if low is None:
            continue
        if angle[column] < low or angle[column] > high:
            raise RuntimeError(
                f"关节 {joint + 1} 超出限位：{angle[column]:.4f} rad，"
                f"限位 [{low:.4f}, {high:.4f}]")


def pid_command(error: np.ndarray, integral: np.ndarray, target_velocity: np.ndarray,
                velocity: np.ndarray):
    integral = np.clip(integral + error * DT, -params.PID_INTEGRAL_LIMIT,
                       params.PID_INTEGRAL_LIMIT)
    raw = (GAINS_KP * error + GAINS_KI * integral
           + GAINS_KD * (target_velocity - velocity))
    command = np.clip(raw, -TORQUE_LIMIT, TORQUE_LIMIT)
    return command, integral, bool(np.any(np.abs(raw) > TORQUE_LIMIT))


def hold(robot: Robot, target: np.ndarray, points: int, big_yaw_limit: float,
         frame):
    """在目标角度附近做 PID 保持，返回末帧与积分状态。"""
    integral = np.zeros(3)
    saturated = 0
    deadline = time.monotonic()
    for _ in range(points):
        current = joint_vector(frame, "angle")
        velocity = joint_vector(frame, "velocity")
        if not (np.all(np.isfinite(current)) and np.all(np.isfinite(velocity))):
            raise RuntimeError("保持阶段出现非有限状态")
        if abs(float(frame.base_yaw_rate)) > MAX_BASE_YAW_RATE:
            raise RuntimeError("底盘在转动，采集要求底盘静止")
        check_angle(current, big_yaw_limit)
        command, integral, limited = pid_command(target - current, integral,
                                                 np.zeros(3), velocity)
        saturated += int(limited)
        write_torque(robot, command)
        deadline = pace(deadline)
        frame = robot.update()
    if saturated > points // 10:
        raise RuntimeError("保持阶段力矩饱和，检查负载与 PID 增益")
    return frame, integral


def settle_at_current(robot: Robot, points: int, big_yaw_limit: float):
    """在当前角度保持若干轮，直到三轴速度低于阈值。"""
    frame = robot.update()
    target = joint_vector(frame, "angle")
    integral = np.zeros(3)
    for _ in range(HOLD_ATTEMPTS):
        frame, integral = hold(robot, target, points, big_yaw_limit, frame)
        velocity = joint_vector(frame, "velocity")
        if np.max(np.abs(velocity)) < SETTLE_VELOCITY:
            return frame, integral
    raise RuntimeError("保持结束仍有三轴速度超过阈值，检查负载与 PID 增益")


def target_in_limits(target_q: np.ndarray, big_yaw_limit: float) -> bool:
    allowed = big_yaw_limit - TARGET_MARGIN
    if allowed <= 0.0 or np.any(np.abs(target_q[:, 0]) > allowed):
        return False
    for joint in (2, 3):
        low, high = JOINT_LIMITS[joint]
        values = target_q[:, joint]
        if np.any(values < low + TARGET_MARGIN) or np.any(values > high - TARGET_MARGIN):
            return False
    return True


def limit_big_yaw(target_q: np.ndarray, target_v: np.ndarray,
                  big_yaw_limit: float) -> None:
    allowed = max(big_yaw_limit - TARGET_MARGIN, 1.0e-3)
    peak = float(np.max(np.abs(target_q[:, 0])))
    if peak > allowed:
        scale = allowed / peak
        target_q[:, 0] *= scale
        target_v[:, 0] *= scale


def run_segment(robot: Robot, target_q: np.ndarray, target_v: np.ndarray,
                initial_frame, initial_integral: np.ndarray, points: int,
                big_yaw_limit: float):
    """按目标轨迹推进一段，返回记录或 None（超限位或力矩饱和）。"""
    q = np.zeros((points, 3))
    qdot = np.zeros((points, 3))
    tau = np.zeros((points, 3))
    torque_readback = np.zeros((points, 3))
    server_time = np.zeros(points)
    mcu_age = np.zeros(points)
    imu_age = np.zeros(points)
    integral = np.array(initial_integral, dtype=float, copy=True)
    frame = initial_frame
    deadline = time.monotonic()
    for k in range(points):
        current = joint_vector(frame, "angle")
        velocity = joint_vector(frame, "velocity")
        if not (np.all(np.isfinite(current)) and np.all(np.isfinite(velocity))):
            raise RuntimeError("采集阶段出现非有限状态")
        if abs(float(frame.base_yaw_rate)) > MAX_BASE_YAW_RATE:
            raise RuntimeError("底盘在转动，采集要求底盘静止")
        try:
            check_angle(current, big_yaw_limit)
        except RuntimeError:
            write_torque(robot, np.zeros(3))
            return None
        command, integral, limited = pid_command(
            target_q[k, list(JOINTS)] - current, integral,
            target_v[k, list(JOINTS)], velocity)
        if limited:
            write_torque(robot, np.zeros(3))
            return None
        write_torque(robot, command)
        q[k] = current
        qdot[k] = velocity
        tau[k] = command
        torque_readback[k] = joint_vector(frame, "torque")
        server_time[k] = float(frame.server_time)
        mcu_age[k] = float(frame.mcu_age)
        imu_age[k] = float(frame.imu_age)
        deadline = pace(deadline)
        if k + 1 < points:
            frame = robot.update()
    return dict(q=q, qdot=qdot, tau=tau, torque_readback=torque_readback,
                server_time=server_time, mcu_age=mcu_age, imu_age=imu_age)


def collect(arguments) -> None:
    rng = np.random.default_rng(arguments.seed)
    robot = Robot(arguments.shm_name, arguments.sample_timeout)
    try:
        robot.write_torque(np.zeros(4))
        robot.reset()
        first = robot.update()
        locked_angle = float(first.angle[1])
        low, high = JOINT_LIMITS[1]
        if not (low <= locked_angle <= high):
            raise RuntimeError(f"锁定角 {locked_angle:.4f} rad 超出 roll 限位")
        robot.set_roll_lock(locked_angle)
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

        for segment in range(arguments.segments):
            kind = KINDS[segment % len(KINDS)]
            strength = 1.0
            result = None
            diagnostics = []
            for _attempt in range(MAX_ATTEMPTS):
                settled, integral = settle_at_current(robot, arguments.hold_points,
                                                      arguments.big_yaw_limit)
                start_angle = joint_vector(settled, "angle")
                target_q, target_v = reference(rng, arguments.points, kind, strength)
                limit_big_yaw(target_q, target_v, arguments.big_yaw_limit)
                offset = start_angle - target_q[0, list(JOINTS)]
                target_q[:, list(JOINTS)] += offset
                if not target_in_limits(target_q, arguments.big_yaw_limit):
                    diagnostics.append((kind, strength, "参考轨迹超出限位"))
                    strength *= STRENGTH_DECAY
                    continue
                record = run_segment(robot, target_q, target_v, settled, integral,
                                     arguments.points, arguments.big_yaw_limit)
                if record is not None:
                    result = record
                    break
                diagnostics.append((kind, strength, "运行中超出限位或力矩饱和"))
                strength *= STRENGTH_DECAY
            if result is None:
                for item in diagnostics:
                    print("  类型 %s，强度 %.3f，%s" % item)
                raise RuntimeError(f"第 {segment} 段始终无法完成，请降低激励或检查机械")

            q[segment] = result["q"]
            qdot[segment] = result["qdot"]
            tau[segment] = result["tau"]
            torque_readback[segment] = result["torque_readback"]
            server_time[segment] = result["server_time"]
            mcu_age[segment] = result["mcu_age"]
            imu_age[segment] = result["imu_age"]
            locked_angle_all[segment] = locked_angle
            terrain[segment] = [float(settled.slope_angle), float(settled.slope_direction)]
            base_yaw[segment] = float(settled.base_yaw)
            initial_angle[segment] = q[segment, 0]
            initial_velocity[segment] = qdot[segment, 0]
            print(f"第 {segment:2d} 段 {kind:6s} 强度 {strength:.2f}，"
                  f"位置范围 " + "，".join(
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
            version=np.array("collect_roll_locked_real/1"),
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
            robot.write_torque(np.zeros(4))
        finally:
            robot.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="roll 轴锁定三自由度数据采集（实车）")
    parser.add_argument("--segments", type=int, default=SEGMENTS)
    parser.add_argument("--points", type=int, default=POINTS)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output", type=Path, default=Path("data/roll_locked_data_real.npz"))
    parser.add_argument("--shm-name", default="/s2c_serial_comm")
    parser.add_argument("--sample-timeout", type=float, default=0.05)
    parser.add_argument("--hold-points", type=int, default=HOLD_POINTS)
    parser.add_argument("--big-yaw-limit", type=float, default=1.1,
                        help="大 yaw 可用行程的绝对值，rad")
    arguments = parser.parse_args()
    if arguments.segments <= 0 or arguments.points <= 0:
        raise ValueError("segments 与 points 必须为正")
    if arguments.hold_points <= 0:
        raise ValueError("保持点数必须为正")
    if not arguments.big_yaw_limit > TARGET_MARGIN:
        raise ValueError("大 yaw 可用行程必须大于目标余量")
    if not arguments.sample_timeout > 0.0:
        raise ValueError("采样超时阈值必须为正")
    collect(arguments)


if __name__ == "__main__":
    main()
