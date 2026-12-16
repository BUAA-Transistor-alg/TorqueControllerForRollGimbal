"""界面控制器：直接力矩、PID 目标位置、策略网络目标位置。

控制器只读取观测字典（关节角、角速度、坡度、坡向、底盘状态）、按键输入与时间步，输出四维力矩；
不依赖仿真后端的具体实现，接真实环境时同一套控制器可以直接使用。
"""

from __future__ import annotations

import abc
import math
import sys
from collections import deque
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


def wrap_big_yaw(angle: float) -> float:
    """大 yaw 是连续旋转关节，控制前把编码器角归一到 [-π, π)。"""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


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


class _BiquadNotch:
    """一个二阶陷波器，按深度与干信号混合；用于抑制辨识出的结构模态频段。"""

    def __init__(self, freq: float, q: float, fs: float, depth_db: float):
        w0 = 2.0 * math.pi * freq / fs
        alpha = math.sin(w0) / (2.0 * q)
        b0, b1, b2 = 1.0, -2.0 * math.cos(w0), 1.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * math.cos(w0), 1.0 - alpha
        self.b = np.array([b0 / a0, b1 / a0, b2 / a0])
        self.a = np.array([1.0, a1 / a0, a2 / a0])
        self.g = 10.0 ** (depth_db / 20.0)
        self.z = np.zeros(2)

    def step(self, x: float) -> float:
        y = self.b[0] * x + self.z[0]
        self.z[0] = self.b[1] * x - self.a[1] * y + self.z[1]
        self.z[1] = self.b[2] * x - self.a[2] * y
        return y + self.g * (x - y)

    def reset(self) -> None:
        self.z[:] = 0.0


class _NotchBank:
    """三轴各自串联两个结构模态陷波器。"""

    def __init__(self, freqs, q: float, fs: float, depth_db: float):
        self.filters = [[_BiquadNotch(float(f), q, fs, depth_db) for f in freqs]
                        for _ in range(3)]

    def step(self, values) -> np.ndarray:
        result = np.zeros(3)
        for axis in range(3):
            value = float(values[axis])
            for filt in self.filters[axis]:
                value = filt.step(value)
            result[axis] = value
        return result

    def reset(self) -> None:
        for row in self.filters:
            for filt in row:
                filt.reset()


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
    """roll 锁定三自由度滚动时域 MPC：按住按键移动当前目标，预测目标取当前目标常值。

    求解器在原始四自由度模型上按 lock_angle 合并 roll 轴，只优化大 yaw、小 yaw、pitch
    三个关节；返回的四维力矩中 roll 分量固定为零，roll 目标始终等于 lock_angle。
    控制器使用单一权重组，不含积分项、固定力矩偏置或高低目标权重切换。模型失配与摩擦由
    预测模型中的常数输入扰动状态补偿，扰动由一步预测速度残差观测并带泄漏时间常数，预测模型
    使用有效力矩 u+d；底盘 yaw 角速度与角加速度经一阶低通后进入模型，启动与复位用当前位形的
    模型静态重力矩初始化首拍力矩。求解参数、目标限幅、权重、观测器参数与预测目标都取自
    mpc.ui_mpc_config；模型路径与惯量来源由界面从同一配置读取后传入模型。现场设备 C++ worker
    实现同一套逻辑，本类用于仿真与测试。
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
        self.disturbance_time_constant = float(mpc_config.DISTURBANCE_TIME_CONSTANT)
        self.disturbance_limit = np.asarray(mpc_config.DISTURBANCE_LIMIT, dtype=float)
        self.disturbance_increment_limit = np.asarray(
            mpc_config.DISTURBANCE_INCREMENT_LIMIT, dtype=float)
        self.disturbance_leak_time_constant = float(
            mpc_config.DISTURBANCE_LEAK_TIME_CONSTANT)
        self.base_motion_time_constant = float(mpc_config.BASE_MOTION_TIME_CONSTANT)
        self.disturbance = np.zeros(3)
        self.observer_residual = np.zeros(3)
        self._filtered_base_yaw_rate = 0.0
        self._filtered_base_yaw_acceleration = 0.0
        self._base_filter_initialized = False
        self._solver_seeded = False
        self._context = gd.Context(1)
        self._previous_angle = None
        self._previous_velocity = None
        self._previous_terrain = None
        self._previous_base = None
        self._previous_command = np.zeros(3)
        self.delay_compensation_steps = int(mpc_config.DELAY_COMPENSATION_STEPS)
        if not 0 <= self.delay_compensation_steps <= 8:
            raise ValueError("DELAY_COMPENSATION_STEPS 必须在 0 到 8 之间")
        self._command_history = deque([np.zeros(3) for _ in range(8)], maxlen=8)
        self.notch_enable = bool(mpc_config.NOTCH_ENABLE)
        self.notch_on_measurement = self.notch_enable and bool(
            mpc_config.NOTCH_ON_MEASUREMENT)
        self.notch_on_torque = self.notch_enable and bool(mpc_config.NOTCH_ON_TORQUE)
        self._notch_angle = (_NotchBank(mpc_config.NOTCH_FREQ_HZ, mpc_config.NOTCH_Q,
                                       1.0 / self.dt, mpc_config.NOTCH_DEPTH_DB)
                             if self.notch_on_measurement else None)
        self._notch_velocity = (_NotchBank(mpc_config.NOTCH_FREQ_HZ, mpc_config.NOTCH_Q,
                                          1.0 / self.dt, mpc_config.NOTCH_DEPTH_DB)
                                if self.notch_on_measurement else None)
        self._notch_torque = (_NotchBank(mpc_config.NOTCH_FREQ_HZ, mpc_config.NOTCH_Q,
                                         1.0 / self.dt, mpc_config.NOTCH_DEPTH_DB)
                              if self.notch_on_torque else None)

    def reset(self, observation: dict) -> None:
        observation = dict(observation)
        wrapped_angle = list(observation["angle"])
        wrapped_angle[0] = wrap_big_yaw(wrapped_angle[0])
        observation["angle"] = wrapped_angle
        super().reset(observation)
        self.target[1] = self.lock_angle
        self.mpc.reset()
        self.disturbance[:] = 0.0
        self.observer_residual[:] = 0.0
        self._filtered_base_yaw_rate = 0.0
        self._filtered_base_yaw_acceleration = 0.0
        self._base_filter_initialized = False
        self._solver_seeded = False
        self._previous_angle = None
        self._previous_velocity = None
        self._previous_terrain = None
        self._previous_base = None
        self._previous_command = np.zeros(3)
        self._command_history = deque([np.zeros(3) for _ in range(8)], maxlen=8)
        for bank in (self._notch_angle, self._notch_velocity, self._notch_torque):
            if bank is not None:
                bank.reset()

    def move_target(self, inputs: list[tuple[int, float]], dt: float) -> None:
        super().move_target([pair for pair in inputs if pair[0] != 1], dt)
        self.target[1] = self.lock_angle

    def _filter_base_motion(self, base) -> None:
        """对模型输入的底盘 yaw 角速度与角加速度做一阶低通，抑制差分噪声。"""
        if not self._base_filter_initialized:
            self._filtered_base_yaw_rate = float(base.yaw_rate)
            self._filtered_base_yaw_acceleration = float(base.yaw_acceleration)
            self._base_filter_initialized = True
        else:
            alpha = 1.0 - np.exp(-self.dt / self.base_motion_time_constant)
            self._filtered_base_yaw_rate += alpha * (base.yaw_rate - self._filtered_base_yaw_rate)
            self._filtered_base_yaw_acceleration += alpha * (
                base.yaw_acceleration - self._filtered_base_yaw_acceleration)
        base.yaw_rate = self._filtered_base_yaw_rate
        base.yaw_acceleration = self._filtered_base_yaw_acceleration

    def _update_observer(self, angle3: np.ndarray, velocity3: np.ndarray,
                         terrain, base) -> None:
        """用上一拍状态、上一拍施加力矩与当前测量速度更新常数输入扰动。"""
        if self._previous_angle is None:
            return
        applied = self._previous_command
        effective = applied + self.disturbance
        previous_state = gd.make_roll_locked_state(self._previous_angle,
                                                   self._previous_velocity)
        predicted = self._context.roll_locked_forward_step(
            self.model, self.lock_angle, self._previous_terrain, self._previous_base,
            previous_state, effective, self.dt, mpc_config.REFINEMENT)
        predicted_velocity = np.asarray(predicted.velocity, dtype=float)
        residual = velocity3 - predicted_velocity
        acceleration = residual / self.dt
        current_static = gd.make_roll_locked_state(angle3, np.zeros(3))
        with_acceleration = np.asarray(self._context.roll_locked_inverse_dynamics(
            self.model, self.lock_angle, terrain, base, current_static, acceleration),
            dtype=float)
        without_acceleration = np.asarray(self._context.roll_locked_inverse_dynamics(
            self.model, self.lock_angle, terrain, base, current_static, np.zeros(3)),
            dtype=float)
        gamma = 1.0 - np.exp(-self.dt / self.disturbance_time_constant)
        leak = np.exp(-self.dt / self.disturbance_leak_time_constant)
        increment = np.clip(gamma * (with_acceleration - without_acceleration),
                            -self.disturbance_increment_limit,
                            self.disturbance_increment_limit)
        candidate = leak * self.disturbance + increment
        self.disturbance = np.clip(candidate, -self.disturbance_limit, self.disturbance_limit)
        self.observer_residual = residual

    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        self.move_target(inputs, self.dt)
        angle = np.asarray(observation["angle"], dtype=float).copy()
        angle[0] = wrap_big_yaw(angle[0])
        velocity = np.asarray(observation["velocity"], dtype=float)
        terrain, base = scenario_from(observation)
        self._filter_base_motion(base)
        angle3 = angle[[0, 2, 3]]
        velocity3 = velocity[[0, 2, 3]]
        if self._notch_angle is not None:
            angle3 = self._notch_angle.step(angle3)
        if self._notch_velocity is not None:
            velocity3 = self._notch_velocity.step(velocity3)
        if not self._solver_seeded:
            # 以当前位形的模型静态重力矩初始化冷启动的上一拍力矩，避免启动后力矩从零爬升
            static_state = gd.make_roll_locked_state(angle3, np.zeros(3))
            static_torque = self._context.roll_locked_inverse_dynamics(
                self.model, self.lock_angle, terrain, base, static_state, np.zeros(3))
            self.mpc.set_previous_torque(static_torque)
            self._solver_seeded = True
        self._update_observer(angle3, velocity3, terrain, base)
        # Smith 型延迟补偿：用已写入且在链路中的最近 D 拍指令把 MPC 初始状态前向预测 D 拍
        q_init, v_init = angle3, velocity3
        steps = self.delay_compensation_steps
        if steps > 0 and self._previous_angle is not None:
            history = list(self._command_history)
            if len(history) >= steps:
                q_predicted = angle3.copy()
                v_predicted = velocity3.copy()
                for queued in history[-steps:]:
                    state = gd.make_roll_locked_state(q_predicted, v_predicted)
                    prediction = self._context.roll_locked_forward_step(
                        self.model, self.lock_angle, terrain, base, state,
                        queued + self.disturbance, self.dt, mpc_config.REFINEMENT)
                    q_predicted = np.asarray(prediction.angle, dtype=float)
                    v_predicted = np.asarray(prediction.velocity, dtype=float)
                q_init, v_init = q_predicted, v_predicted
        target3 = np.asarray([self.target[0], self.target[2], self.target[3]], dtype=float)
        predictions = np.tile(target3, (self.mpc.horizon, 1))
        torque = self.mpc.command(q_init, v_init, predictions, terrain, base,
                                  torque_offset=self.disturbance)
        torque_limit = np.asarray(mpc_config.TORQUE_LIMIT, dtype=float)
        torque = np.clip(np.asarray(torque, dtype=float), -torque_limit, torque_limit)
        if self._notch_torque is not None:
            torque = self._notch_torque.step(torque)
            torque = np.clip(torque, -torque_limit, torque_limit)
        self._previous_angle = angle3.copy()
        self._previous_velocity = velocity3.copy()
        self._previous_terrain = terrain
        self._previous_base = base
        self._previous_command = torque.copy()
        self._command_history.append(torque.copy())
        return [float(torque[0]), 0.0, float(torque[1]), float(torque[2])]

    @property
    def last_info(self):
        return self.mpc.last_info

    def close(self) -> None:
        self.mpc.close()
        if getattr(self, "_context", None) is not None:
            self._context.close()
            self._context = None
