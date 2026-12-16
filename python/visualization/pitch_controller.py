"""Pitch 轴独立预览控制器（生产 Python 镜像，与 C++ include/gimbal_control/pitch_controller.h 同参数、同状态机）。

依赖：仅 Python 标准库；参数与预计算矩阵已写入本文件，运行时不依赖 scipy/numpy。
参数来源：research/pitch/control/params_real.json（2026-12-16 17:11 最终现场设备冻结版）与
research/pitch/control/cpp_params.json：模型、LQR 权重、P_N、K_LIST、G_LIST、Q/R 保持 15:11 高增益冻结值；
KF 采用 process_d=2e-5 对应稳态增益，KF_L 按 C++ 头文件 pitch_params.hpp 的 12 位有效数字冻结
（与 C++ 逐位一致；cpp_params.json 与原型计算的 L 为全精度，差 <1e-8）；torque_rate_limit=8.0、
delay_steps=1、integral_enable=false、notch_enable=false、preview_hold_ticks=2。
预计算矩阵由 research/pitch/control/pitch_model.py 的 build_discrete_matrices、design_lqr、design_kf
计算，与 C++ 头文件 pitch_params.hpp 逐项一致。重生成方法：修改 params_real.json 后运行
python3 research/pitch/control/export_cpp_params.py 生成 cpp_params.json；按最终冻结值人工替换本文件与
include/gimbal_control/pitch_params.hpp 中对应常量，重新生成测试参考值，再运行
tests/ui_mpc_pitch_check.py 与 pitch_controller_check 核对逐拍数值。

状态机：模态增广模型 + 稳态 KF 扰动观测 + Smith 延迟补偿 + 有限时域 preview LQR +
重力/库仑摩擦前馈 + 条件抗粘滞积分（冻结参数关闭）+ 力矩/速率限幅 + 可选内部 notch（默认关闭）。
外部 target 模式：target 由上层以固定 control_dt 推进后传入；首拍 target_moving 恒为 False。
applied_pitch_history 顺序旧到新，内部只保留最后 8 拍；KF 一步预测用 [-1-DELAY_STEPS]，
Smith 用最后 DELAY_STEPS 拍；速率限制参考内部上一拍输出 self.u_prev。
最终输出的 pitch 不经过生产全局 5.5/10.7 Hz notch（仅 yaw 两轴保留）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---- 1. 模型参数（来源 params_real.json model）----
MASS_PITCH = 0.01977577729724822
MODE_COUPLING = 0.08893992870977178
MODE_STIFFNESS = 796.8323809263503
MODE_DAMPING = 1.5305839408289472
MODE_FREQUENCY_HZ = 5.8
MODE_DAMPING_RATIO = 0.035
GRAVITY_MODE_HYBRID_FIT = True
GRAVITY_OFFSET = 0.1
GRAVITY_SLOPE = 0.7
GRAVITY_REFERENCE = 0.0
GRAVITY_POLY = (1.1391447524590799, 0.9807542760368761, -0.49557000734381296)
GRAVITY_SLOPE_LINEAR = 1.093546009708328
FRICTION_COULOMB = 0.12
FRICTION_VISCOUS = 0.14
FRICTION_VELOCITY_SCALE = 0.03
STATIC_FRICTION_LIMIT = 0.2
# J_eff = mass_pitch - mode_coupling^2 = 0.011865466378348934
INERTIA_EFF = MASS_PITCH - MODE_COUPLING * MODE_COUPLING

# ---- 2. 观测器参数 ----
DELAY_STEPS = 1
OBSERVER_DT = 0.01
SIGMA_Q = 0.00012
SIGMA_V = 0.06
PROCESS_Q = 1e-12
PROCESS_V = 2e-06
PROCESS_DELTA = 1e-08
PROCESS_DELTADOT = 2e-05
# 最终现场设备冻结：process_d=2e-5（与 params_real.json/cpp_params.json/header 一致）
PROCESS_D = 2e-05
USE_VELOCITY_MEASUREMENT = True
STEADY_STATE_GAIN = True

# ---- 3. 控制器参数 ----
HORIZON = 20
Q_WEIGHT = 40.0
V_WEIGHT = 0.25
DELTA_WEIGHT = 400.0
DELTADOT_WEIGHT = 4.0
U_WEIGHT = 0.01
TERMINAL_SCALE = 1.0
TARGET_RATE = 3.0
TARGET_LOWER = -0.4256
TARGET_UPPER = 0.198
PREVIEW_HOLD_TICKS = 2
PREVIEW_MODE_NONE = False
FRICTION_FEEDFORWARD = True
FRICTION_FEEDBACK = False
FRICTION_FEEDFORWARD_GATE = 0.08
FRICTION_FEEDFORWARD_GATE_WIDTH = 0.03
INTEGRAL_ENABLE = False
INTEGRAL_ENGAGE = 0.0035
INTEGRAL_RELEASE = 0.0015
INTEGRAL_VELOCITY = 0.03
INTEGRAL_VELOCITY_RELEASE = 0.06
INTEGRAL_GAIN = 60.0
INTEGRAL_LIMIT = 0.12
INTEGRAL_DECAY_TIME = 0.03
INTEGRAL_TARGET_MOVING_RESET = True
TORQUE_LIMIT = 3.992
# 最终现场设备冻结：torque_rate_limit=8.0（在 torque_limit=3.992 下不构成约束）
TORQUE_RATE_LIMIT = 8.0
ANGULAR_VELOCITY_LIMIT = 8.0
SOFT_VELOCITY_LIMIT = 0.0
SOFT_VELOCITY_GAIN = 0.0
LIMIT_MARGIN = 0.07
LIMIT_GAIN = 300.0
SOFT_LIMIT_ENABLE = True
NOTCH_ENABLE = False
NOTCH_FREQUENCIES = (5.5, 10.7)
NOTCH_Q = 8.0
NOTCH_DEPTH_DB = -15.0

# ---- 4. 预计算矩阵（dt = observer.dt；A_d4 用 gravity_slope=0，含粘性 D）----
A_D4 = (
    (1.0, 0.009436922571436827, 0.2816591785807413, 0.0014953350921793735),
    (0.0, 0.8902234586523675, 54.3790907502436, 0.38611246764316937),
    (0.0, 4.948629843011965e-05, 0.9358709496250268, 0.009660836452989466),
    (0.0, 0.00955417084855863, -12.534539767204548, 0.9117941604123924),
)

B_D4 = (0.004021981632594088, 0.784118152483089, -0.00035347356021513815, -0.0682440774897045)

Q_DIAG = (40.0, 0.25, 400.0, 4.0)

R_WEIGHT = 0.01

P_N = (
    (398.74188050220056, 5.37087650579282, 158.3178309140886, 39.89517093774268),
    (5.37087650579282, 0.6510847429963811, -25.672751465105016, 3.960312942869045),
    (158.3178309140886, -25.672751465105016, 34179.6300171703, -127.92496291297208),
    (39.89517093774268, 3.960312942869045, -127.92496291297208, 45.894508405158504),
)

K_LIST = (
    (13.172783543300463, 1.173135120376014, -34.857716849740164, 0.22410551418719704),
    (13.172783543300461, 1.1731351203760139, -34.85771684974018, 0.22410551418719726),
    (13.172783543300454, 1.173135120376014, -34.857716849740136, 0.2241055141871976),
    (13.172783543300469, 1.173135120376014, -34.85771684974014, 0.22410551418720026),
    (13.17278354330046, 1.173135120376014, -34.8577168497402, 0.2241055141871997),
    (13.172783543300474, 1.1731351203760143, -34.85771684974011, 0.22410551418720026),
    (13.172783543300461, 1.1731351203760143, -34.857716849740115, 0.22410551418720226),
    (13.172783543300465, 1.1731351203760145, -34.85771684974006, 0.22410551418720193),
    (13.172783543300469, 1.173135120376014, -34.857716849739994, 0.22410551418720026),
    (13.172783543300477, 1.173135120376014, -34.85771684974001, 0.2241055141871955),
    (13.17278354330046, 1.1731351203760139, -34.85771684974002, 0.2241055141871976),
    (13.172783543300465, 1.1731351203760134, -34.857716849740065, 0.22410551418719382),
    (13.172783543300465, 1.1731351203760139, -34.85771684974013, 0.2241055141871945),
    (13.172783543300465, 1.173135120376014, -34.85771684974017, 0.22410551418719793),
    (13.172783543300483, 1.1731351203760145, -34.857716849740214, 0.22410551418720126),
    (13.17278354330048, 1.173135120376015, -34.857716849740115, 0.22410551418720726),
    (13.172783543300488, 1.1731351203760148, -34.85771684973997, 0.22410551418720603),
    (13.172783543300502, 1.1731351203760152, -34.857716849739774, 0.2241055141872107),
    (13.172783543300499, 1.173135120376015, -34.85771684973958, 0.22410551418720837),
    (13.172783543300511, 1.1731351203760143, -34.8577168497398, 0.2241055141872036),
)

G_LIST = (
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.01744758017348889, 3.401548187109141, -0.0015333879774792588, -0.29604660640865155),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.0174475801734889, 3.401548187109143, -0.0015333879774792598, -0.2960466064086517),
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.017447580173488905, 3.4015481871091438, -0.00153338797747926, -0.29604660640865177),
    (0.017447580173488905, 3.4015481871091438, -0.00153338797747926, -0.29604660640865177),
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166),
    (0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516),
    (0.017447580173488936, 3.4015481871091495, -0.0015333879774792627, -0.29604660640865227),
)

# 最终现场设备冻结：process_d=2e-5 对应的稳态 KF 增益（与 header kKfL 逐位一致，12 位有效数字；
# cpp_params.json 与原型计算的 L 为全精度，单元素差 <5e-10）
KF_L = (
    (0.81160235217, 0.00026686291023),
    (66.715727558, 0.052756997169),
    (0.38382404764, 0.00043150646088),
    (2.8529357561, 0.010589927764),
    (13.684195948, 0.017319826801),
)

PREVIEW_LENGTH = HORIZON + 1
PREDICTION_LENGTH = HORIZON
APPLIED_HISTORY_CAPACITY = 8


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"PitchController: {name} 必须为有限值")
    return value


def _pitch_of(value, name: str) -> tuple[float, float]:
    """解析标量或 3 维向量输入：返回 (pitch 分量, 用于 8 rad/s 保护的最大速度)。"""
    if isinstance(value, (int, float)):
        element = _require_finite(float(value), name)
        return element, abs(element)
    items = [_require_finite(float(item), name) for item in value]
    if len(items) == 0:
        raise ValueError(f"PitchController: {name} 不能为空")
    pitch = items[2] if len(items) >= 3 else items[0]
    return pitch, max(abs(item) for item in items)


def _direction_of(direction) -> float:
    if isinstance(direction, (int, float)):
        value = float(direction)
    else:
        items = [float(item) for item in direction]
        if len(items) == 0:
            raise ValueError("PitchController: direction 不能为空")
        value = items[2] if len(items) >= 3 else items[0]
    _require_finite(value, "direction")
    return _clamp(value, -1.0, 1.0)


class _Notch:
    """二阶陷波器（直接 II 型转置），与 C++ Notch 及原型 Biquad 一致。"""

    def __init__(self, frequency: float, q: float, sample_rate: float, depth_db: float):
        w0 = 2.0 * math.pi * frequency / sample_rate
        alpha = math.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        self.b0 = 1.0 / a0
        self.b1 = -2.0 * math.cos(w0) / a0
        self.b2 = 1.0 / a0
        self.a1 = -2.0 * math.cos(w0) / a0
        self.a2 = (1.0 - alpha) / a0
        self.g = 10.0 ** (depth_db / 20.0)
        self.z0 = 0.0
        self.z1 = 0.0

    def step(self, value: float) -> float:
        y = self.b0 * value + self.z0
        self.z0 = self.b1 * value - self.a1 * y + self.z1
        self.z1 = self.b2 * value - self.a2 * y
        return y + self.g * (value - y)

    def reset(self) -> None:
        self.z0 = 0.0
        self.z1 = 0.0


@dataclass
class PitchStepResult:
    """单拍输出与诊断，字段与 C++ PitchStepResult 一一对应。"""

    torque: float = 0.0
    torque_raw: float = 0.0
    torque_limited: float = 0.0
    target: float = 0.0
    protection: bool = False
    target_moving: bool = False
    external_target: bool = True
    d_hat: float = 0.0
    q_hat: float = 0.0
    v_hat: float = 0.0
    q_pred: float = 0.0
    v_pred: float = 0.0
    mode_delta: float = 0.0
    mode_deltadot: float = 0.0
    integral: float = 0.0
    observer_residual_q: float = 0.0
    observer_residual_v: float = 0.0
    u_prev_used: float = 0.0
    e_act: float = 0.0
    preview: tuple[float, ...] = ()
    preview_length: int = 0
    predicted_pitch: tuple[float, ...] = ()
    predicted_torque: tuple[float, ...] = ()
    prediction_length: int = 0


class PitchController:
    """Pitch 轴独立预览控制器（生产 Python 镜像）。"""

    def __init__(self) -> None:
        self._notches = []
        if NOTCH_ENABLE:
            sample_rate = 1.0 / OBSERVER_DT
            self._notches = [
                _Notch(float(frequency), NOTCH_Q, sample_rate, NOTCH_DEPTH_DB)
                for frequency in NOTCH_FREQUENCIES
            ]
        self.target = 0.0
        self.previous_target = 0.0
        self._have_previous_target = False
        self.x_hat = [0.0, 0.0, 0.0, 0.0, 0.0]
        self._have_previous = False
        self.integral = 0.0
        self.u_prev = 0.0
        self._u_history: list[float] = []
        self.stopped = False
        self.step_count = 0
        self._last_preview: list[float] = []
        self.reset(0.0, 0.0)

    # ------------------------------------------------------------ 复位
    def reset(self, angle, velocity=0.0, target=None) -> None:
        angle_arr = [float(item) for item in angle] if not isinstance(angle, (int, float)) else [float(angle)]
        velocity_arr = ([float(item) for item in velocity]
                        if not isinstance(velocity, (int, float)) and velocity is not None
                        else [0.0 if velocity is None else float(velocity)])
        if len(angle_arr) == 0:
            raise ValueError("PitchController: angle 不能为空")
        for item in angle_arr:
            _require_finite(item, "angle")
        for item in velocity_arr:
            _require_finite(item, "velocity")
        q0 = angle_arr[2] if len(angle_arr) >= 3 else angle_arr[0]
        v0 = velocity_arr[2] if len(velocity_arr) >= 3 else velocity_arr[0]
        q0 = _clamp(q0, TARGET_LOWER, TARGET_UPPER)
        if target is None:
            initial_target = q0
        else:
            initial_target = _clamp(_require_finite(float(target), "target"), TARGET_LOWER, TARGET_UPPER)
        self.target = initial_target
        self.previous_target = initial_target
        self._have_previous_target = False
        self.x_hat = [q0, v0, 0.0, 0.0, 0.0]
        self._have_previous = False
        self.integral = 0.0
        self.u_prev = self._gravity(q0) + self._friction(v0)
        self._u_history = []
        self.stopped = False
        self.step_count = 0
        self._last_preview = []
        for notch in self._notches:
            notch.reset()

    # ------------------------------------------------------------ 模型辅助
    @staticmethod
    def _gravity(q: float) -> float:
        return (GRAVITY_POLY[0] + GRAVITY_POLY[1] * q) + GRAVITY_POLY[2] * (q * q)

    @staticmethod
    def _friction(v: float) -> float:
        return (FRICTION_COULOMB * math.tanh(v / max(FRICTION_VELOCITY_SCALE, 1e-9))
                + FRICTION_VISCOUS * v)

    @staticmethod
    def _friction_feedforward(v: float) -> float:
        if not FRICTION_FEEDFORWARD:
            return 0.0
        # 前馈只补偿库仑项（tanh 平滑）；粘性 D*v 保留在 LQR/A 矩阵与 KF 均值预测中
        value = FRICTION_COULOMB * math.tanh(v / max(FRICTION_VELOCITY_SCALE, 1e-6))
        if FRICTION_FEEDFORWARD_GATE > 0.0:
            gate = 0.5 * (1.0 + math.tanh((abs(v) - FRICTION_FEEDFORWARD_GATE)
                                          / max(FRICTION_FEEDFORWARD_GATE_WIDTH, 1e-6)))
            value *= gate
        return value

    @staticmethod
    def _mean_derivative(x: list[float], u: float) -> list[float]:
        q, v, delta, deltadot, d = x
        j = INERTIA_EFF
        c = MODE_COUPLING
        g = PitchController._gravity(q)
        ffr = PitchController._friction(v)
        qdd = (u + d - g - ffr + c * (MODE_DAMPING * deltadot + MODE_STIFFNESS * delta)) / j
        deltadd = -MODE_DAMPING * deltadot - MODE_STIFFNESS * delta - c * qdd
        return [v, qdd, deltadot, deltadd, 0.0]

    @staticmethod
    def _predict_mean(x: list[float], u: float, dt: float) -> list[float]:
        k1 = PitchController._mean_derivative(x, u)
        temp = [x[index] + 0.5 * dt * k1[index] for index in range(5)]
        k2 = PitchController._mean_derivative(temp, u)
        temp = [x[index] + 0.5 * dt * k2[index] for index in range(5)]
        k3 = PitchController._mean_derivative(temp, u)
        temp = [x[index] + dt * k3[index] for index in range(5)]
        k4 = PitchController._mean_derivative(temp, u)
        return [x[index] + (dt / 6.0) * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index])
                for index in range(5)]

    def _build_preview_sequence(self, target: float, direction: float, dt: float,
                                future_directions, reference_preview, steps: int) -> list[float]:
        seq = [0.0] * (steps + 1)
        seq[0] = target
        if reference_preview is not None:
            for s in range(1, steps + 1):
                if s - 1 < len(reference_preview):
                    seq[s] = _clamp(reference_preview[s - 1], TARGET_LOWER, TARGET_UPPER)
                else:
                    seq[s] = seq[s - 1]
            return seq
        if future_directions is not None:
            for s in range(1, steps + 1):
                d = future_directions[s - 1] if s - 1 < len(future_directions) else 0.0
                d = _clamp(d, -1.0, 1.0)
                seq[s] = _clamp(seq[s - 1] + d * TARGET_RATE * dt, TARGET_LOWER, TARGET_UPPER)
            return seq
        hold = 0 if PREVIEW_MODE_NONE else PREVIEW_HOLD_TICKS
        d_hold = _clamp(direction, -1.0, 1.0)
        for s in range(1, steps + 1):
            d = d_hold if s <= hold else 0.0
            seq[s] = _clamp(seq[s - 1] + d * TARGET_RATE * dt, TARGET_LOWER, TARGET_UPPER)
        return seq

    # ------------------------------------------------------------ 单拍
    def step(self, angle, velocity, target_pitch, direction, dt=0.01,
             applied_pitch_history=None, future_directions=None,
             pitch_reference_preview=None) -> PitchStepResult:
        q_obs, _ = _pitch_of(angle, "angle")
        v_obs, peak_velocity = _pitch_of(velocity, "velocity")
        target_value = _require_finite(float(target_pitch), "target_pitch")
        d_pitch = _direction_of(direction)
        dt_value = float(dt)
        if not (dt_value > 0.0) or not math.isfinite(dt_value):
            raise ValueError("PitchController: dt 必须为正有限值")

        # 实际指令历史：优先 applied（取最后最多 8 拍），否则内部输出历史；顺序旧到新
        if applied_pitch_history is not None:
            values = [_require_finite(float(item), "applied_pitch_history")
                      for item in applied_pitch_history]
            use_history = values[-APPLIED_HISTORY_CAPACITY:]
        else:
            use_history = list(self._u_history)
        use_len = len(use_history)

        # 可选预览输入解析（None 表示未提供；空序列表示提供空序列）
        future_pitch = None
        if future_directions is not None:
            future_pitch = []
            for item in future_directions:
                if isinstance(item, (int, float)):
                    item_value = float(item)
                else:
                    entries = [float(entry) for entry in item]
                    if len(entries) == 0:
                        raise ValueError("PitchController: future_directions 元素不能为空")
                    item_value = entries[-1]
                future_pitch.append(_require_finite(item_value, "future_directions"))
        reference_values = None
        if pitch_reference_preview is not None:
            reference_values = [_require_finite(float(item), "pitch_reference_preview")
                                for item in pitch_reference_preview]

        # 0) 全局角速度保护：8 rad/s 保护锁存，输出零力矩且不推进状态
        if self.stopped or peak_velocity > ANGULAR_VELOCITY_LIMIT:
            self.stopped = True
            return PitchStepResult(
                target=self.target, protection=True, external_target=True,
                preview=tuple(self._last_preview), preview_length=len(self._last_preview),
                predicted_pitch=(), predicted_torque=(), prediction_length=0)

        delay_steps = DELAY_STEPS

        # 1) 外部 target：直接采用并 clip；首拍 target_moving 为 False
        new_target = _clamp(target_value, TARGET_LOWER, TARGET_UPPER)
        target_moving = (self._have_previous_target
                         and abs(new_target - self.previous_target) > 1e-9)
        self.previous_target = new_target
        self._have_previous_target = True
        self.target = new_target

        # 2) KF 一步预测（RK4）与测量更新
        if self._have_previous:
            # 从 t_{k-1} 到 t_k 作用的指令是 u_{k-1-D}
            offset = -1 - delay_steps
            u_applied = use_history[use_len + offset] if use_len >= -offset else 0.0
            x_pred = self._predict_mean(self.x_hat, u_applied, dt_value)
        else:
            x_pred = list(self.x_hat)
        residual_q = q_obs - x_pred[0]
        residual_v = v_obs - x_pred[1]
        for index in range(5):
            correction = KF_L[index][0] * residual_q + KF_L[index][1] * residual_v
            self.x_hat[index] = x_pred[index] + correction
        self.x_hat[0] = _clamp(self.x_hat[0], TARGET_LOWER - 0.3, TARGET_UPPER + 0.3)
        self._have_previous = True

        # 3) Smith 预测：沿链路最近 D 拍已发指令前向，到当前 u 作用时刻
        x_control = list(self.x_hat)
        for step in range(delay_steps):
            history_index = use_len - delay_steps + step
            u_pipe = use_history[history_index] if history_index >= 0 else 0.0
            x_control = self._predict_mean(x_control, u_pipe, dt_value)
        q_pred = x_control[0]
        v_pred = x_control[1]
        delta_pred = x_control[2]
        deltadot_pred = x_control[3]
        d_hat = x_control[4]

        # 4) 参考轨迹预览：t_{k+D} 起 N 步 + 终端 + 差分所需 1 步
        horizon = HORIZON
        steps = delay_steps + horizon + 1
        seq = self._build_preview_sequence(self.target, d_pitch, dt_value, future_pitch,
                                           reference_values, steps)
        q_ref = [seq[delay_steps + index] for index in range(horizon + 1)]
        max_dt = max(dt_value, 1e-9)
        rate_limit = abs(TARGET_RATE)
        v_ref = []
        for index in range(horizon + 1):
            difference = seq[delay_steps + 1 + index] - seq[delay_steps + index]
            v_ref.append(_clamp(difference / max_dt, -rate_limit, rate_limit))
        self._last_preview = list(q_ref)

        # 5) preview LQR 反向递推
        s_stage = [[0.0, 0.0, 0.0, 0.0] for _ in range(horizon + 1)]
        for row in range(4):
            total = 0.0
            total += P_N[row][0] * q_ref[horizon]
            total += P_N[row][1] * v_ref[horizon]
            s_stage[horizon][row] = -total
        for stage in range(horizon - 1, 0, -1):
            reference_state = (q_ref[stage], v_ref[stage], 0.0, 0.0)
            gain = K_LIST[stage]
            for row in range(4):
                total = 0.0
                for column in range(4):
                    closed_loop = A_D4[column][row] - B_D4[column] * gain[row]
                    total += closed_loop * s_stage[stage + 1][column]
                s_stage[stage][row] = -Q_DIAG[row] * reference_state[row] + total
        x0 = (q_pred, v_pred, delta_pred, deltadot_pred)
        k_term = 0.0
        g_term = 0.0
        for index in range(4):
            k_term += K_LIST[0][index] * x0[index]
            g_term += G_LIST[0][index] * s_stage[1][index]
        w = -k_term - g_term

        # 6) 非线性前馈（重力 + 库仑摩擦门控）与扰动前馈
        u_ff = self._gravity(q_pred)
        if FRICTION_FEEDFORWARD:
            u_ff += self._friction_feedforward(v_pred)
        u = u_ff + w - d_hat

        # 7) 条件抗粘滞积分（冻结参数关闭）
        e_act = self.target - q_pred
        i_state = self.integral
        if INTEGRAL_ENABLE:
            if target_moving and INTEGRAL_TARGET_MOVING_RESET:
                i_state = 0.0
            elif abs(e_act) > INTEGRAL_ENGAGE and abs(v_pred) < INTEGRAL_VELOCITY:
                at_limit = ((u + i_state >= TORQUE_LIMIT - 1e-9 and e_act > 0.0)
                            or (u + i_state <= -TORQUE_LIMIT + 1e-9 and e_act < 0.0))
                if not at_limit:
                    i_state += INTEGRAL_GAIN * e_act * dt_value
                    i_state = _clamp(i_state, -INTEGRAL_LIMIT, INTEGRAL_LIMIT)
            else:
                if (abs(e_act) < INTEGRAL_RELEASE or abs(v_pred) > INTEGRAL_VELOCITY_RELEASE
                        or (i_state * e_act < 0.0)):
                    i_state *= math.exp(-dt_value / max(INTEGRAL_DECAY_TIME, 1e-6))
                    if abs(i_state) < 1e-7:
                        i_state = 0.0
        self.integral = i_state
        u += i_state

        # 8) 软速度限制与软限位（保护前）
        if SOFT_VELOCITY_LIMIT > 0.0 and abs(v_pred) > SOFT_VELOCITY_LIMIT:
            excess = abs(v_pred) - SOFT_VELOCITY_LIMIT
            u -= SOFT_VELOCITY_GAIN * excess * math.copysign(1.0, v_pred)
        if SOFT_LIMIT_ENABLE:
            upper = TARGET_UPPER + LIMIT_MARGIN
            lower = TARGET_LOWER - LIMIT_MARGIN
            if q_pred > upper:
                u -= LIMIT_GAIN * (q_pred - upper)
            elif q_pred < lower:
                u += LIMIT_GAIN * (lower - q_pred)
        u_raw = u

        # 9) 可选 pitch 指令陷波（冻结参数关闭）
        for notch in self._notches:
            u = notch.step(u)

        # 10) 硬限幅 + 速率限制（参考内部上一拍输出 self.u_prev）+ 硬限幅
        u_limited = _clamp(u, -TORQUE_LIMIT, TORQUE_LIMIT)
        u = u_limited
        u_prev_used = self.u_prev
        if math.isfinite(TORQUE_RATE_LIMIT) and TORQUE_RATE_LIMIT > 0.0:
            u = _clamp(u, u_prev_used - TORQUE_RATE_LIMIT, u_prev_used + TORQUE_RATE_LIMIT)
        u = _clamp(u, -TORQUE_LIMIT, TORQUE_LIMIT)
        u_final = u
        self.u_prev = u_final
        self._u_history.append(u_final)
        if len(self._u_history) > APPLIED_HISTORY_CAPACITY:
            del self._u_history[0]
        self.step_count += 1

        # 11) 预测轨迹：KF 后状态 -> pipeline 指令(D 拍) -> 当前 u -> preview LQR 规划指令
        predicted_pitch: list[float] = []
        predicted_torque: list[float] = []
        predicted_state = list(self.x_hat)
        for step in range(delay_steps):
            if len(predicted_pitch) >= horizon:
                break
            history_index = use_len - delay_steps + step
            command = use_history[history_index] if history_index >= 0 else 0.0
            predicted_state = self._predict_mean(predicted_state, command, dt_value)
            predicted_torque.append(command)
            predicted_pitch.append(predicted_state[0])
        if len(predicted_pitch) < horizon:
            predicted_state = self._predict_mean(predicted_state, u_final, dt_value)
            predicted_torque.append(u_final)
            predicted_pitch.append(predicted_state[0])
        previous_command = u_final
        for stage in range(1, horizon):
            if len(predicted_pitch) >= horizon:
                break
            state = (predicted_state[0], predicted_state[1], predicted_state[2], predicted_state[3])
            stage_k = 0.0
            stage_g = 0.0
            for index in range(4):
                stage_k += K_LIST[stage][index] * state[index]
                stage_g += G_LIST[stage][index] * s_stage[stage + 1][index]
            w_stage = -stage_k - stage_g
            u_ff_stage = self._gravity(predicted_state[0])
            if FRICTION_FEEDFORWARD:
                u_ff_stage += self._friction_feedforward(predicted_state[1])
            command = u_ff_stage + w_stage - d_hat
            command = _clamp(command, -TORQUE_LIMIT, TORQUE_LIMIT)
            if math.isfinite(TORQUE_RATE_LIMIT) and TORQUE_RATE_LIMIT > 0.0:
                command = _clamp(command, previous_command - TORQUE_RATE_LIMIT,
                                 previous_command + TORQUE_RATE_LIMIT)
            command = _clamp(command, -TORQUE_LIMIT, TORQUE_LIMIT)
            previous_command = command
            predicted_state = self._predict_mean(predicted_state, command, dt_value)
            predicted_torque.append(command)
            predicted_pitch.append(predicted_state[0])

        # 12) 输出
        return PitchStepResult(
            torque=u_final,
            torque_raw=u_raw,
            torque_limited=u_limited,
            target=self.target,
            protection=False,
            target_moving=target_moving,
            external_target=True,
            d_hat=d_hat,
            q_hat=self.x_hat[0],
            v_hat=self.x_hat[1],
            q_pred=q_pred,
            v_pred=v_pred,
            mode_delta=delta_pred,
            mode_deltadot=deltadot_pred,
            integral=i_state,
            observer_residual_q=residual_q,
            observer_residual_v=residual_v,
            u_prev_used=u_prev_used,
            e_act=e_act,
            preview=tuple(q_ref),
            preview_length=len(q_ref),
            predicted_pitch=tuple(predicted_pitch),
            predicted_torque=tuple(predicted_torque),
            prediction_length=len(predicted_pitch),
        )
