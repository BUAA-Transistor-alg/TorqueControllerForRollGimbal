"""校验界面默认 MPC 控制器的参数全部取自 mpc.ui_mpc_config，且配置没有多余项。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import gimbal_dynamics as gd
from controllers import MpcController
from cpp_mpc import _config_struct
from mpc import ui_mpc_config as config

EXPECTED_NAMES = {
    "MODEL_PATH", "INERTIA_SOURCE", "LOCK_ANGLE", "TARGET_RATE", "CONTROL_DT",
    "REAL_PACE_DT", "REFINEMENT", "HORIZON", "MAX_ITER", "TOLERANCE", "TORQUE_LIMIT",
    "ANGLE_WEIGHTS", "VELOCITY_WEIGHTS", "TORQUE_WEIGHTS", "TORQUE_RATE_WEIGHTS",
    "LIMIT_WEIGHTS", "TARGET_BOUNDS", "LIMIT_MARGIN",
    "DISTURBANCE_TIME_CONSTANT", "DISTURBANCE_LIMIT", "DISTURBANCE_INCREMENT_LIMIT",
    "DISTURBANCE_LEAK_TIME_CONSTANT", "BASE_MOTION_TIME_CONSTANT", "ANGULAR_VELOCITY_LIMIT",
    "NOTCH_ENABLE", "NOTCH_FREQ_HZ", "NOTCH_Q", "NOTCH_DEPTH_DB", "NOTCH_ON_MEASUREMENT",
    "NOTCH_ON_TORQUE", "DELAY_COMPENSATION_STEPS", "PITCH_DEDICATED", "PREVIEW_CONTROL",
}


def main() -> None:
    names = {name for name in dir(config) if name.isupper()}
    if names != EXPECTED_NAMES:
        raise RuntimeError(f"配置项不完全匹配：多出 {names - EXPECTED_NAMES}，缺少 {EXPECTED_NAMES - names}")

    controller = MpcController(model=gd.make_model())
    try:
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
        for removed in ("integral_bias", "pitch_torque_bias", "mpc_high", "integral_gain"):
            if hasattr(controller, removed):
                raise RuntimeError(f"MPC 控制器仍保留已移除的字段：{removed}")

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

        if controller.disturbance_time_constant != config.DISTURBANCE_TIME_CONSTANT:
            raise RuntimeError("扰动观测器时间常数没有取配置")
        if not np.allclose(controller.disturbance_limit, config.DISTURBANCE_LIMIT):
            raise RuntimeError("扰动观测器限幅没有取配置")
        if controller.base_motion_time_constant != config.BASE_MOTION_TIME_CONSTANT:
            raise RuntimeError("底盘 yaw 运动输入滤波时间常数没有取配置")
        if controller.disturbance_leak_time_constant != config.DISTURBANCE_LEAK_TIME_CONSTANT:
            raise RuntimeError("扰动观测器泄漏时间常数没有取配置")
        if not np.allclose(controller.disturbance_increment_limit,
                           config.DISTURBANCE_INCREMENT_LIMIT):
            raise RuntimeError("扰动观测器变化率限幅没有取配置")
        if not (np.allclose(controller.disturbance, 0.0)
                and np.allclose(controller.observer_residual, 0.0)):
            raise RuntimeError("扰动观测器初始状态不是零")
        if controller.notch_enable != config.NOTCH_ENABLE:
            raise RuntimeError("结构模态陷波开关没有取配置")
        if controller.notch_on_measurement != bool(config.NOTCH_ENABLE and config.NOTCH_ON_MEASUREMENT):
            raise RuntimeError("测量陷波开关没有取配置")
        if controller.notch_on_torque != bool(config.NOTCH_ENABLE and config.NOTCH_ON_TORQUE):
            raise RuntimeError("力矩陷波开关没有取配置")
        if (controller._notch_angle is not None
                and len(controller._notch_angle.filters[0]) != len(config.NOTCH_FREQ_HZ)):
            raise RuntimeError("结构模态陷波阶数没有取配置")
        if controller.delay_compensation_steps != config.DELAY_COMPENSATION_STEPS:
            raise RuntimeError("Smith 延迟补偿拍数没有取配置")
        struct = _config_struct()
        if (struct.preview_control != int(config.PREVIEW_CONTROL)
                or struct.notch_enable != int(bool(config.NOTCH_ENABLE))
                or struct.notch_on_measurement != int(bool(config.NOTCH_ON_MEASUREMENT))
                or struct.notch_on_torque != int(bool(config.NOTCH_ON_TORQUE))
                or struct.delay_compensation_steps != int(config.DELAY_COMPENSATION_STEPS)
                or not np.allclose(list(struct.notch_freq_hz), config.NOTCH_FREQ_HZ)
                or abs(struct.notch_q - float(config.NOTCH_Q)) > 1e-12
                or abs(struct.notch_depth_db - float(config.NOTCH_DEPTH_DB)) > 1e-12
                or struct.pitch_dedicated != int(bool(config.PITCH_DEDICATED))):
            raise RuntimeError("C++ 配置结构的陷波、延迟补偿或 pitch 独立控制字段没有取配置")
    finally:
        controller.close()
    print("仿真 MPC 参数和现场 C++ 控制配置均通过校验")


if __name__ == "__main__":
    main()
