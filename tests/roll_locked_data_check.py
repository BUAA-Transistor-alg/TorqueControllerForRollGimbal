"""roll 轴锁定数据采集脚本的校验。

运行：python3 tests/roll_locked_data_check.py
先实际调用采集脚本生成一个 2 段、60 点的小数据集（输出到 build/ 内，校验后删除），
再校验字段与形状、关节限位、用记录力矩重放的仿真一致性、角加速度量级。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import gimbal_dynamics as gd
from gimbal_env import JOINT_LIMITS, TORQUE_LIMIT

SEGMENTS = 2
POINTS = 60
OUTPUT = ROOT / "build" / "roll_locked_data_check.npz"
ACCELERATION_LIMIT = 1000.0
REPLAY_TOLERANCE = 1e-10


def generate() -> None:
    """调用采集脚本生成小数据集。"""
    command = [sys.executable,
               str(ROOT / "python" / "acquisition" / "collect_roll_locked.py"),
               "--segments", str(SEGMENTS), "--points", str(POINTS),
               "--seed", "20261201", "--output", str(OUTPUT)]
    subprocess.run(command, check=True, cwd=str(ROOT))


def check_fields(data) -> None:
    """校验字段存在、形状正确与限位约束。"""
    q = data["q"]
    qdot = data["qdot"]
    tau = data["tau"]
    if q.shape != (SEGMENTS, POINTS, 3):
        raise AssertionError(f"q 形状错误：{q.shape}")
    if qdot.shape != (SEGMENTS, POINTS, 3):
        raise AssertionError(f"qdot 形状错误：{qdot.shape}")
    if tau.shape != (SEGMENTS, POINTS, 3):
        raise AssertionError(f"tau 形状错误：{tau.shape}")
    if data["locked_angle"].shape != (SEGMENTS,):
        raise AssertionError(f"locked_angle 形状错误：{data['locked_angle'].shape}")
    if data["terrain"].shape != (SEGMENTS, 2):
        raise AssertionError(f"terrain 形状错误：{data['terrain'].shape}")
    if data["base_yaw"].shape != (SEGMENTS,):
        raise AssertionError(f"base_yaw 形状错误：{data['base_yaw'].shape}")
    if data["initial_angle"].shape != (SEGMENTS, 3):
        raise AssertionError(f"initial_angle 形状错误：{data['initial_angle'].shape}")
    if data["initial_velocity"].shape != (SEGMENTS, 3):
        raise AssertionError(f"initial_velocity 形状错误：{data['initial_velocity'].shape}")
    if data["mass"].shape != (4,):
        raise AssertionError(f"mass 形状错误：{data['mass'].shape}")
    if data["com"].shape != (4, 3):
        raise AssertionError(f"com 形状错误：{data['com'].shape}")
    if data["inertia"].shape != (4, 6):
        raise AssertionError(f"inertia 形状错误：{data['inertia'].shape}")
    if data["joint_offsets"].shape != (4, 3):
        raise AssertionError(f"joint_offsets 形状错误：{data['joint_offsets'].shape}")
    if data["damping"].shape != (4,):
        raise AssertionError(f"damping 形状错误：{data['damping'].shape}")
    if int(data["points"]) != POINTS:
        raise AssertionError(f"points 字段错误：{int(data['points'])}")
    if float(data["dt"]) != 0.01:
        raise AssertionError(f"dt 字段错误：{float(data['dt'])}")
    if float(data["gravity"]) <= 0.0:
        raise AssertionError(f"gravity 字段错误：{float(data['gravity'])}")

    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qdot))
            and np.all(np.isfinite(tau))):
        raise AssertionError("数据出现非有限值")

    roll_low, roll_high = JOINT_LIMITS[1]
    locked = data["locked_angle"]
    if np.any(locked < roll_low) or np.any(locked > roll_high):
        raise AssertionError(f"锁定角超出 roll 限位：{locked}")
    # q 的列顺序为大 yaw、小 yaw、pitch，分别对应关节 1、3、4
    for column, joint in enumerate((0, 2, 3)):
        low, high = JOINT_LIMITS[joint]
        if low is None:
            if not np.all(np.isfinite(q[:, :, column])):
                raise AssertionError(f"关节 {joint + 1} 位置出现非有限值")
            continue
        if np.any(q[:, :, column] < low) or np.any(q[:, :, column] > high):
            raise AssertionError(f"关节 {joint + 1} 位置超出限位："
                                 f"[{q[:, :, column].min():.4f}, {q[:, :, column].max():.4f}]")
    if not np.all(np.isfinite(qdot)):
        raise AssertionError("关节角速度出现非有限值")
    if np.max(np.abs(qdot)) > 50.0:
        raise AssertionError(f"关节角速度量级异常：{np.max(np.abs(qdot)):.4f}")
    # tau 记录的是 env.step 之后限幅过的实际力矩
    if np.max(np.abs(tau)) > TORQUE_LIMIT:
        raise AssertionError(f"力矩超出环境限幅：{np.max(np.abs(tau)):.4f}")
    if not np.array_equal(q[:, 0], data["initial_angle"]):
        raise AssertionError("记录的 q[0] 与 initial_angle 不一致")
    if not np.array_equal(qdot[:, 0], data["initial_velocity"]):
        raise AssertionError("记录的 qdot[0] 与 initial_velocity 不一致")
    if np.any(np.abs(data["initial_velocity"]) > 1.0e-12):
        raise AssertionError("锁定段的初始速度不为零")
    print(f"字段与限位校验通过：{SEGMENTS} 段 × {POINTS} 点，tau 维度 3")


def check_replay(data) -> None:
    """用保存的真值参数与记录力矩逐步重放，比较第 k+1 点状态。"""
    model = gd.make_model(masses=data["mass"], com=data["com"],
                          inertia=data["inertia"],
                          joint_offsets=data["joint_offsets"],
                          damping=data["damping"],
                          gravity=float(data["gravity"]))
    dt = float(data["dt"])
    q = data["q"]
    qdot = data["qdot"]
    tau = data["tau"]
    max_error = 0.0
    # 与采集脚本的 GimbalEnv(dt=0.01, refinement=2) 保持一致
    refinement = 2
    with gd.Context(1) as context:
        for segment in range(SEGMENTS):
            terrain = gd.make_terrain(float(data["terrain"][segment, 0]),
                                      float(data["terrain"][segment, 1]))
            base = gd.make_base(yaw=float(data["base_yaw"][segment]))
            locked_angle = float(data["locked_angle"][segment])
            state = gd.make_roll_locked_state(data["initial_angle"][segment],
                                              data["initial_velocity"][segment])
            for k in range(POINTS - 1):
                state = context.roll_locked_forward_step(
                    model, locked_angle, terrain, base, state,
                    tau[segment, k], dt, refinement)
                for joint in range(3):
                    max_error = max(max_error,
                                    abs(float(state.angle[joint]) - q[segment, k + 1, joint]),
                                    abs(float(state.velocity[joint]) - qdot[segment, k + 1, joint]))
    print(f"重放最大绝对误差 = {max_error:.3e}")
    if max_error > REPLAY_TOLERANCE:
        raise AssertionError(f"重放误差过大：{max_error:.3e}")


def check_acceleration(data) -> None:
    """角加速度由角速度差分得到，量级需要合理（后续辨识依赖它）。"""
    dt = float(data["dt"])
    qdd = np.gradient(data["qdot"], dt, axis=1)
    if not np.all(np.isfinite(qdd)):
        raise AssertionError("角加速度出现非有限值")
    magnitude = float(np.max(np.abs(qdd)))
    print(f"角加速度绝对值最大 = {magnitude:.3f} rad/s²")
    if magnitude > ACCELERATION_LIMIT:
        raise AssertionError(f"角加速度量级异常：{magnitude:.3f}")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        generate()
        with np.load(OUTPUT) as data:
            check_fields(data)
            check_replay(data)
            check_acceleration(data)
    finally:
        OUTPUT.unlink(missing_ok=True)
    print("roll 锁定数据校验通过")


if __name__ == "__main__":
    main()
