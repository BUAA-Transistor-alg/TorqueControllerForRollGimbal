"""界面控制器：直接力矩、PID 目标位置、策略网络目标位置。

控制器只读取观测字典（关节角、角速度、坡度、坡向、底盘状态）、按键输入与时间步，输出四维力矩；
不依赖仿真后端的具体实现，接真实环境时同一套控制器可以直接使用。
"""

from __future__ import annotations

import abc
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

import gimbal_dynamics as gd
import params
from mpc.controller import LIMITS as MPC_LIMITS
from mpc.controller import LIMIT_MARGIN as MPC_LIMIT_MARGIN
from mpc.controller import RollLockedMpcController
from mpc import ui_mpc_config as mpc_config
from target_sequence import TargetSequence


def target_bounds() -> list[tuple[float, float]]:
    """各轴目标位置的限幅：大 yaw 取 ±π，其余三轴取硬限位向内收 LIMIT_MARGIN。"""
    bounds = []
    for joint in range(4):
        lower, upper = MPC_LIMITS[joint]
        if lower is None:
            bounds.append((-math.pi, math.pi))
        else:
            bounds.append((float(lower) + MPC_LIMIT_MARGIN,
                           float(upper) - MPC_LIMIT_MARGIN))
    return bounds


def state_from(observation: dict):
    return gd.make_state(np.asarray(observation["angle"], dtype=float),
                         np.asarray(observation["velocity"], dtype=float))


def scenario_from(observation: dict):
    terrain = gd.make_terrain(float(observation["slope_angle"]),
                              float(observation["slope_direction"]))
    base = gd.make_base(
        acceleration=np.asarray(observation["base_acceleration"], dtype=float),
        yaw=float(observation["base_yaw"]),
        yaw_rate=float(observation["base_yaw_rate"]),
        yaw_acceleration=float(observation["base_yaw_acceleration"]),
    )
    return terrain, base


class Controller(abc.ABC):
    """控制器接口。target 只在带目标位置的控制器里存在。"""

    target: list[float] | None = None

    def reset(self, observation: dict) -> None:
        """按初始观测复位内部状态。"""

    @abc.abstractmethod
    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        """输入观测、按键（关节号与方向）与时间步，输出四维力矩。"""

    def close(self) -> None:
        """释放控制器占用的资源。"""


class TorqueController(Controller):
    """直接力矩：按住按键给对应关节 ±1 N·m。"""

    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        torque = [0.0, 0.0, 0.0, 0.0]
        for joint, sign in inputs:
            torque[joint] += sign
        return [max(-1.0, min(1.0, value)) for value in torque]


class TargetController(Controller):
    """带目标位置的控制器：按住按键以固定速度移动目标，目标按 bounds 限幅。"""

    def __init__(self, target_rate: float,
                 bounds: list[tuple[float, float]] | None = None):
        self.target_rate = float(target_rate)
        self.target = [0.0, 0.0, 0.0, 0.0]
        self.bounds = target_bounds() if bounds is None else bounds

    def reset(self, observation: dict) -> None:
        self.target = self.clamp([float(value) for value in observation["angle"]])

    def clamp(self, target: list[float]) -> list[float]:
        return [max(self.bounds[joint][0], min(self.bounds[joint][1], value))
                for joint, value in enumerate(target)]

    def move_target(self, inputs: list[tuple[int, float]], dt: float) -> None:
        for joint, sign in inputs:
            self.target[joint] += sign * self.target_rate * dt
        self.target = self.clamp(self.target)


class PidController(TargetController):
    """PID 目标位置：比例-积分-微分反馈，各轴力矩按 AXIS_TORQUE_LIMIT 限幅。

    目标位置限幅与 MPC 模式相同：大 yaw 取 ±π，其余三轴限制在硬限位内侧 0.07 rad。
    """

    def __init__(self, target_rate: float, real: bool = False):
        super().__init__(target_rate)
        self.integral = [0.0, 0.0, 0.0, 0.0]
        self.kp = np.asarray(params.REAL_PID_KP if real else params.PID_KP, dtype=float)
        self.ki = np.asarray(params.REAL_PID_KI if real else params.PID_KI, dtype=float)
        self.kd = np.asarray(params.REAL_PID_KD if real else params.PID_KD, dtype=float)
        self.integral_limit = (params.REAL_PID_INTEGRAL_LIMIT if real
                               else params.PID_INTEGRAL_LIMIT)

    def reset(self, observation: dict) -> None:
        super().reset(observation)
        self.integral = [0.0, 0.0, 0.0, 0.0]

    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        self.move_target(inputs, dt)
        angle = np.asarray(observation["angle"], dtype=float)
        velocity = np.asarray(observation["velocity"], dtype=float)
        torque = [0.0, 0.0, 0.0, 0.0]
        for joint in range(4):
            error = self.target[joint] - angle[joint]
            self.integral[joint] = max(
                -self.integral_limit,
                min(self.integral_limit, self.integral[joint] + error * dt),
            )
            value = (self.kp[joint] * error
                     + self.ki[joint] * self.integral[joint]
                     - self.kd[joint] * velocity[joint])
            limit = params.AXIS_TORQUE_LIMIT[joint]
            torque[joint] = max(-limit, min(limit, value))
        return torque


class RlController(TargetController):
    """策略网络目标位置：循环残差 SAC 控制器，目标范围与控制器内部的目标裁剪一致。

    每拍把当前目标压入 PolicyController 维护的滚动目标序列，参考目标与预瞄偏移都由该序列
    给出，已压入的目标点数值不再变化。
    """

    def __init__(self, target_rate: float, policy_path):
        from deploy import PolicyController, target_limits

        super().__init__(target_rate)
        self.policy = PolicyController(policy_path)
        self.bounds = target_limits()

    def reset(self, observation: dict) -> None:
        super().reset(observation)
        self.policy.reset(self.target)

    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        self.move_target(inputs, dt)
        terrain, base = scenario_from(observation)
        return self.policy.torque(state_from(observation), self.target, terrain, base)

    @property
    def load_estimate(self):
        return self.policy.load_estimate

    def close(self) -> None:
        self.policy.close()


class MpcController(TargetController):
    """roll 锁定三自由度滚动时域 MPC：按住按键移动当前目标，预测目标由滚动目标序列给出。

    求解器在原始四自由度模型上按 lock_angle 合并 roll 轴，只优化大 yaw、小 yaw、pitch
    三个关节；返回的四维力矩中 roll 分量固定为零。目标序列仍保持四维供界面显示，
    压入求解器的目标取大 yaw、小 yaw、pitch 三个分量。roll 目标始终等于 lock_angle。
    控制器的求解参数、目标限幅、pitch 固定力矩偏置与积分参数取自 mpc.ui_mpc_config；模型路径与惯量
    来源由界面从同一配置读取后传入模型。MPC 力矩之后叠加 pitch 固定偏置与积分项，误差超过阈值时积分清零。
    """

    def __init__(self, target_rate: float | None = None, model=None,
                 lock_angle: float | None = None):
        if target_rate is None:
            target_rate = mpc_config.TARGET_RATE
        if lock_angle is None:
            lock_angle = mpc_config.LOCK_ANGLE
        lock_angle = float(lock_angle)
        bounds = [mpc_config.TARGET_BOUNDS[0], (lock_angle, lock_angle),
                  mpc_config.TARGET_BOUNDS[1], mpc_config.TARGET_BOUNDS[2]]
        super().__init__(target_rate, bounds=bounds)
        self.model = gd.make_model() if model is None else model
        self.lock_angle = lock_angle
        self.dt = float(mpc_config.CONTROL_DT)
        lower = np.asarray([bound[0] for bound in mpc_config.TARGET_BOUNDS], dtype=float)
        upper = np.asarray([bound[1] for bound in mpc_config.TARGET_BOUNDS], dtype=float)
        margin = np.full(3, float(mpc_config.LIMIT_MARGIN))
        weights = {
            "angle_weights": np.asarray(mpc_config.ANGLE_WEIGHTS, dtype=float),
            "velocity_weights": np.asarray(mpc_config.VELOCITY_WEIGHTS, dtype=float),
            "torque_weights": np.asarray(mpc_config.TORQUE_WEIGHTS, dtype=float),
            "torque_rate_weights": np.asarray(mpc_config.TORQUE_RATE_WEIGHTS, dtype=float),
            "limit_weights": np.asarray(mpc_config.LIMIT_WEIGHTS, dtype=float),
            "limit_lower": lower - margin,
            "limit_upper": upper + margin,
            "limit_margin": margin,
        }
        self.mpc = RollLockedMpcController(
            self.model, locked_angle=self.lock_angle, horizon=mpc_config.HORIZON,
            torque_limit=mpc_config.TORQUE_LIMIT, weights=weights,
            max_iter=mpc_config.MAX_ITER, tolerance=mpc_config.TOLERANCE,
            refinement=mpc_config.REFINEMENT, dt=self.dt)
        self.pitch_torque_bias = float(mpc_config.PITCH_TORQUE_BIAS)
        self.integral_gain = np.asarray(mpc_config.INTEGRAL_GAIN, dtype=float)
        self.integral_limit = np.asarray(mpc_config.INTEGRAL_LIMIT, dtype=float)
        self.integral_threshold = float(mpc_config.INTEGRAL_THRESHOLD)
        self.integral_bias = np.zeros(3)
        self.targets = TargetSequence(self.mpc.horizon, self.target)

    def reset(self, observation: dict) -> None:
        super().reset(observation)
        self.target[1] = self.lock_angle
        self.targets.reset(self.target)
        self.mpc.reset()
        self.integral_bias[:] = 0.0

    def move_target(self, inputs: list[tuple[int, float]], dt: float) -> None:
        super().move_target([pair for pair in inputs if pair[0] != 1], dt)
        self.target[1] = self.lock_angle

    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        self.move_target(inputs, self.dt)
        self.targets.push(self.target)
        angle = np.asarray(observation["angle"], dtype=float)
        velocity = np.asarray(observation["velocity"], dtype=float)
        terrain, base = scenario_from(observation)
        target = self.targets.predictions[:, [0, 2, 3]]
        torque = self.mpc.command(angle[[0, 2, 3]], velocity[[0, 2, 3]], target,
                                  terrain, base)
        torque = np.asarray(torque, dtype=float).copy()
        torque[2] += self.pitch_torque_bias
        target3 = np.asarray([self.target[0], self.target[2], self.target[3]], dtype=float)
        error = target3 - angle[[0, 2, 3]]
        torque_limit = np.asarray(mpc_config.TORQUE_LIMIT, dtype=float)
        for index in range(3):
            if abs(error[index]) > self.integral_threshold:
                self.integral_bias[index] = 0.0
                continue
            candidate_bias = np.clip(
                self.integral_bias[index]
                + self.integral_gain[index] * error[index] * self.dt,
                -self.integral_limit[index], self.integral_limit[index])
            candidate_torque = torque[index] + candidate_bias
            if abs(candidate_torque) <= torque_limit[index] + 1e-12:
                self.integral_bias[index] = candidate_bias
        torque = torque + self.integral_bias
        torque = np.clip(torque, -torque_limit, torque_limit)
        return [float(torque[0]), 0.0, float(torque[1]), float(torque[2])]

    @property
    def last_info(self):
        return self.mpc.last_info

    def close(self) -> None:
        self.mpc.close()
