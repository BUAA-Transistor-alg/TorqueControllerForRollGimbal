"""校验大 yaw 连续旋转角归一化：编码器角在 ±2π 外时目标与 MPC 输入仍使用 [-π, π) 内的等价角。"""
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import gimbal_dynamics as gd
from controllers import MpcController, wrap_big_yaw
from mpc import ui_mpc_config as cfg


def main() -> None:
    if abs(wrap_big_yaw(5.6708) - (5.6708 - 2.0 * np.pi)) > 1e-12:
        raise RuntimeError("5.6708 rad 没有归一到等价小角")
    if abs(wrap_big_yaw(-4.185) - (-4.185 + 2.0 * np.pi)) > 1e-12:
        raise RuntimeError("-4.185 rad 没有归一到等价小角")
    if abs(wrap_big_yaw(np.pi) + np.pi) > 1e-12:
        raise RuntimeError("π 没有归一到 -π")

    model = gd.make_model()
    controller = MpcController(model=model, lock_angle=0.0)
    context = gd.Context(1)
    terrain = gd.make_terrain(0.02, 0.5)
    base = gd.make_base(yaw=0.3)
    big_yaw = 5.6708
    angle = np.array([big_yaw, 0.01, -0.267])
    velocity = np.zeros(3)
    state = gd.make_roll_locked_state(angle, velocity)

    def observation():
        return {
            "angle": [float(angle[0]), 0.0, float(angle[1]), float(angle[2])],
            "velocity": [float(velocity[0]), 0.0, float(velocity[1]), float(velocity[2])],
            "slope_angle": float(terrain.slope_angle),
            "slope_direction": float(terrain.slope_direction),
            "base_yaw": float(base.yaw),
            "base_yaw_rate": 0.0,
            "base_yaw_acceleration": 0.0,
            "base_acceleration": [0.0, 0.0, 0.0],
        }

    controller.reset(observation())
    expected = wrap_big_yaw(big_yaw)
    if abs(controller.target[0] - expected) > 1e-9:
        raise RuntimeError(f"大 yaw 目标没有按等价角初始化：{controller.target[0]} 对 {expected}")
    if abs(controller.target[0]) > np.pi:
        raise RuntimeError("大 yaw 目标超出 ±π")
    queue = deque([np.zeros(3)])
    try:
        for _ in range(30):
            torque = np.asarray(controller.command(observation(), [], 0.01), dtype=float)
            command = np.array([torque[0], torque[2], torque[3]])
            applied = queue.popleft()
            queue.append(command.copy())
            state = context.roll_locked_forward_step(
                model, 0.0, terrain, base, state, applied, 0.01, 1)
            angle = np.asarray(state.angle, dtype=float)
            velocity = np.asarray(state.velocity, dtype=float)
    finally:
        controller.close()
        context.close()
    displacement = float(angle[0] - big_yaw)
    if abs(displacement) > 0.05:
        raise RuntimeError(f"大 yaw 归一化后保持时发生大幅转动：{displacement:.4f} rad")
    print("大 yaw 归一化校验通过：target=", round(float(controller.target[0]) if hasattr(controller, "target") else expected, 4),
          "30 拍位移", round(displacement, 5), "rad")


if __name__ == "__main__":
    main()
