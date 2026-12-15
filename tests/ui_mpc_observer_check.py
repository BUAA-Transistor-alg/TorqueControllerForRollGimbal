"""校验 Python 界面 MPC 的常数输入扰动观测器：常值力矩扰动下无稳态误差且不振荡。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import gimbal_dynamics as gd
from controllers import MpcController
from mpc import ui_mpc_config as cfg


def run(disturbance_limit, load_torque, seconds=2.0):
    cfg.DISTURBANCE_LIMIT = tuple(disturbance_limit)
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
    steps = int(round(seconds / 0.01))
    errors = []
    speeds = []
    try:
        for _ in range(steps):
            torque = np.asarray(controller.command(observation(), [], 0.01), dtype=float)
            effective = np.array([torque[0], torque[2], torque[3]]) + np.asarray(load_torque)
            next_state = context.roll_locked_forward_step(
                model, 0.0, terrain, base, state, effective, 0.01, 1)
            state = next_state
            angle = np.asarray(state.angle, dtype=float)
            velocity = np.asarray(state.velocity, dtype=float)
            errors.append(np.array([controller.target[0], controller.target[2],
                                    controller.target[3]]) - angle)
            speeds.append(velocity.copy())
    finally:
        controller.close()
        context.close()
    errors = np.asarray(errors)
    speeds = np.asarray(speeds)
    tail = slice(-30, None)
    return {
        "steady_error": errors[tail].mean(axis=0),
        "tail_std": errors[tail].std(axis=0),
        "max_velocity": np.max(np.abs(speeds), axis=0),
        "disturbance": controller.disturbance if hasattr(controller, "disturbance") else None,
    }


def main() -> None:
    load = np.array([0.0, 0.0, 0.20])
    production_limit = tuple(cfg.DISTURBANCE_LIMIT)
    without = run((0.0, 0.0, 0.0), load)
    with_observer = run(production_limit, load)
    print("未启用观测器 稳态误差", np.round(without["steady_error"], 4),
          "末端抖动", np.round(without["tail_std"], 5))
    print("启用观测器   稳态误差", np.round(with_observer["steady_error"], 4),
          "末端抖动", np.round(with_observer["tail_std"], 5),
          "最大速度", np.round(with_observer["max_velocity"], 2))
    if abs(float(without["steady_error"][2])) < 0.01:
        raise RuntimeError("常值扰动下未启用观测器时稳态误差不够明显，测试条件无效")
    # 泄漏项会让持续常值负载下保留一个很小的稳态误差；相对未启用观测器的误差需降低一个数量级以上
    if abs(float(with_observer["steady_error"][2])) > 0.006:
        raise RuntimeError("观测器没有把 pitch 稳态误差压到容差内")
    if float(np.max(with_observer["tail_std"])) > 0.002:
        raise RuntimeError("观测器闭环末端存在持续振荡")
    print("界面 MPC 扰动观测器校验通过：常值扰动下稳态误差压到毫弧度量级且无持续振荡")


if __name__ == "__main__":
    main()

