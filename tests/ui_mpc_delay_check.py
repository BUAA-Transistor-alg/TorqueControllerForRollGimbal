"""校验 Smith 延迟补偿：一拍指令延迟下，打开补偿后阶跃收敛显著加快且稳态误差更小。"""
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import gimbal_dynamics as gd
from controllers import MpcController
from mpc import ui_mpc_config as cfg


def run_step(delay_compensation_steps: int):
    old_steps = cfg.DELAY_COMPENSATION_STEPS
    cfg.DELAY_COMPENSATION_STEPS = delay_compensation_steps
    model = gd.make_model()
    controller = MpcController(model=model, lock_angle=0.0)
    context = gd.Context(1)
    terrain = gd.make_terrain(0.02, 0.5)
    base = gd.make_base(yaw=0.3)
    angle = np.array([-2.4, 0.01, -0.10])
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
    controller.target[3] = 0.15
    queue = deque([np.zeros(3)])  # 一拍执行延迟
    errors = []
    speeds = []
    try:
        for _ in range(400):
            torque = np.asarray(controller.command(observation(), [], 0.01), dtype=float)
            command = np.array([torque[0], torque[2], torque[3]])
            applied = queue.popleft()
            queue.append(command.copy())
            state = context.roll_locked_forward_step(
                model, 0.0, terrain, base, state, applied, 0.01, 1)
            angle = np.asarray(state.angle, dtype=float)
            velocity = np.asarray(state.velocity, dtype=float)
            errors.append(controller.target[3] - float(angle[2]))
            speeds.append(velocity.copy())
    finally:
        controller.close()
        context.close()
        cfg.DELAY_COMPENSATION_STEPS = old_steps
    errors = np.asarray(errors)
    speeds = np.asarray(speeds)
    over = np.where(np.abs(errors) > 0.01)[0]
    settle = 0.0 if len(over) == 0 else float((over[-1] + 1) * 0.01)
    return {
        "tail_rms": float(np.sqrt(np.mean(errors[-100:] ** 2))),
        "tail_std": float(errors[-100:].std()),
        "settle": settle,
        "max_velocity": float(np.max(np.abs(speeds[:, 2]))),
        "final_error": float(errors[-1]),
    }


def main() -> None:
    without = run_step(0)
    with_smith = run_step(1)
    print("无延迟补偿：", {k: round(v, 5) for k, v in without.items()})
    print("一拍补偿：  ", {k: round(v, 5) for k, v in with_smith.items()})
    if with_smith["tail_rms"] > 0.25 * without["tail_rms"]:
        raise RuntimeError("Smith 补偿没有显著降低一拍延迟下的稳态误差")
    if with_smith["settle"] > 2.0 or without["settle"] < 2.5:
        raise RuntimeError("Smith 补偿没有显著加快一拍延迟下的阶跃收敛")
    if abs(with_smith["final_error"]) > 0.005 or abs(without["final_error"]) > 0.05:
        raise RuntimeError("延迟补偿后的稳态误差超出预期")
    if with_smith["max_velocity"] > 3.0:
        raise RuntimeError("Smith 补偿引入过大的速度峰值")
    print("Smith 延迟补偿校验通过")


if __name__ == "__main__":
    main()
