"""UI 的 roll 锁定三自由度 MPC 校验：目标限幅、roll 目标固定、roll 力矩为零。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

from controllers import MpcController
from mpc import ui_mpc_config as mpc_config

DT = 0.01


def observation() -> dict:
    return {
        "angle": [0.1, 0.025, -0.2, 0.05],
        "velocity": [0.2, 0.0, -0.1, 0.03],
        "slope_angle": 0.0,
        "slope_direction": 0.0,
        "base_acceleration": [0.0, 0.0, 0.0],
        "base_yaw": 0.0,
        "base_yaw_rate": 0.0,
        "base_yaw_acceleration": 0.0,
    }


def main() -> None:
    controller = MpcController(target_rate=2.0, lock_angle=0.0)
    weights = controller.mpc.weights
    for key in ("angle_weights", "velocity_weights", "torque_weights",
                "torque_rate_weights", "limit_weights", "limit_lower",
                "limit_upper", "limit_margin"):
        if np.asarray(weights[key]).shape != (3,):
            raise RuntimeError(f"三自由度权重 {key} 形状错误")
    if not (weights["angle_weights"][2] == mpc_config.ANGLE_WEIGHTS[2]
            and weights["velocity_weights"][2] == mpc_config.VELOCITY_WEIGHTS[2]
            and weights["torque_weights"][2] == mpc_config.TORQUE_WEIGHTS[2]
            and weights["torque_rate_weights"][2] == mpc_config.TORQUE_RATE_WEIGHTS[2]):
        raise RuntimeError(f"pitch 阻尼权重不正确：{weights}")
    if not (controller.target_rate == 2.0
            and controller.lock_angle == mpc_config.LOCK_ANGLE):
        raise RuntimeError("控制器目标速度或锁定角没有按构造参数生效")
    try:
        controller.reset(observation())
        if controller.target[1] != 0.0:
            raise RuntimeError("MPC 复位后 roll 目标没有固定为锁定角")
        # 同时按 roll、小 yaw、pitch 的加键；roll 目标必须保持 0
        torque = controller.command(observation(), [(1, 1.0), (2, 1.0), (3, 1.0)], DT)
        if len(torque) != 4 or abs(torque[1]) > 1e-12:
            raise RuntimeError(f"三自由度 MPC 返回的 roll 力矩不为零：{torque}")
        if not np.all(np.isfinite(torque)):
            raise RuntimeError("三自由度 MPC 返回了非有限力矩")
        if controller.target[1] != 0.0:
            raise RuntimeError("roll 按键改变了 roll 目标")
        if not (controller.target[2] > -0.2 and controller.target[3] > 0.05):
            raise RuntimeError("小 yaw 或 pitch 目标没有随按键移动")
        info = controller.last_info
        if not np.isfinite(info["loss"]) or info["iterations"] <= 0:
            raise RuntimeError(f"三自由度 MPC 求解信息不合理：{info}")
        # 连续运行若干拍，roll 力矩始终为零且输出有限
        for _ in range(5):
            torque = controller.command(observation(), [], DT)
            if abs(torque[1]) > 1e-12 or not np.all(np.isfinite(torque)):
                raise RuntimeError(f"连续运行时 roll 力矩或数值异常：{torque}")
        print("roll 锁定三自由度 MPC 校验通过：roll 目标固定为 0，roll 力矩为零")
    finally:
        controller.close()


if __name__ == "__main__":
    main()
