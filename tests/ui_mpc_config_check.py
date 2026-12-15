"""校验界面默认 MPC 控制器的参数全部取自 mpc.ui_mpc_config，且配置没有多余项。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import gimbal_dynamics as gd
from controllers import MpcController
from mpc import ui_mpc_config as config

EXPECTED_NAMES = {
    "MODEL_PATH", "INERTIA_SOURCE", "LOCK_ANGLE", "TARGET_RATE", "CONTROL_DT",
    "REFINEMENT", "HORIZON", "MAX_ITER", "TOLERANCE", "TORQUE_LIMIT",
    "ANGLE_WEIGHTS", "VELOCITY_WEIGHTS", "TORQUE_WEIGHTS", "TORQUE_RATE_WEIGHTS",
    "LIMIT_WEIGHTS", "TARGET_BOUNDS", "LIMIT_MARGIN",
    "PITCH_TORQUE_BIAS", "INTEGRAL_GAIN", "INTEGRAL_LIMIT", "INTEGRAL_THRESHOLD",
}


def main() -> None:
    names = {name for name in dir(config) if name.isupper()}
    if names != EXPECTED_NAMES:
        raise RuntimeError(f"配置项不完全匹配：多出 {names - EXPECTED_NAMES}，缺少 {EXPECTED_NAMES - names}")

    controller = MpcController(model=gd.make_model())
    if controller.target_rate != config.TARGET_RATE:
        raise RuntimeError("MPC 目标速度没有取配置")
    if controller.lock_angle != config.LOCK_ANGLE:
        raise RuntimeError("MPC 锁定角没有取配置")
    if controller.dt != config.CONTROL_DT:
        raise RuntimeError("MPC 目标步长没有取配置")
    expected_bounds = [config.TARGET_BOUNDS[0], (config.LOCK_ANGLE, config.LOCK_ANGLE),
                       config.TARGET_BOUNDS[1], config.TARGET_BOUNDS[2]]
    if controller.bounds != expected_bounds:
        raise RuntimeError(f"MPC 目标限幅与配置不一致：{controller.bounds}")

    mpc = controller.mpc
    if (mpc.locked_angle != config.LOCK_ANGLE or mpc.horizon != config.HORIZON
            or mpc.max_iter != config.MAX_ITER or mpc.tolerance != config.TOLERANCE
            or mpc.refinement != config.REFINEMENT or mpc.dt != config.CONTROL_DT):
        raise RuntimeError("MPC 求解器参数没有取配置")
    if not np.allclose(mpc.torque_limit, config.TORQUE_LIMIT):
        raise RuntimeError("MPC 力矩上限没有取配置")

    weights = mpc.weights
    for key, expected in (
        ("angle_weights", config.ANGLE_WEIGHTS),
        ("velocity_weights", config.VELOCITY_WEIGHTS),
        ("torque_weights", config.TORQUE_WEIGHTS),
        ("torque_rate_weights", config.TORQUE_RATE_WEIGHTS),
        ("limit_weights", config.LIMIT_WEIGHTS),
    ):
        if not np.allclose(weights[key], expected):
            raise RuntimeError(f"MPC 权重 {key} 没有取配置")
    margin = np.full(3, config.LIMIT_MARGIN)
    lower = np.asarray([bound[0] for bound in config.TARGET_BOUNDS], dtype=float)
    upper = np.asarray([bound[1] for bound in config.TARGET_BOUNDS], dtype=float)
    if not (np.allclose(weights["limit_margin"], margin)
            and np.allclose(weights["limit_lower"], lower - margin)
            and np.allclose(weights["limit_upper"], upper + margin)):
        raise RuntimeError("MPC 软限位边界没有由目标限幅与边距计算")
    if (controller.pitch_torque_bias != config.PITCH_TORQUE_BIAS
            or not np.allclose(controller.integral_gain, config.INTEGRAL_GAIN)
            or not np.allclose(controller.integral_limit, config.INTEGRAL_LIMIT)
            or controller.integral_threshold != config.INTEGRAL_THRESHOLD
            or not np.allclose(controller.integral_bias, 0.0)):
        raise RuntimeError("MPC 偏置或积分参数没有取配置")
    print("界面默认 MPC 配置校验通过：全部参数来自 mpc.ui_mpc_config")


if __name__ == "__main__":
    main()
