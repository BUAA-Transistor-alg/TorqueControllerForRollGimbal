"""界面默认 roll 锁定三自由度 MPC 的全部参数。

界面 MPC 的控制器、目标生成与模型加载只从这里读取参数；修改 MPC 参数时只改本文件。
大 yaw 目标限幅为 ±π，小 yaw 与 pitch 的目标限幅独立给出。软限位下界取目标下界减
LIMIT_MARGIN，上界取目标上界加 LIMIT_MARGIN。控制器使用单一权重组，不含积分项、固定力矩偏置
或高低目标权重切换；模型失配与摩擦由 MPC 预测模型中的常数输入扰动状态补偿，扰动由一步预测
速度残差观测（时间常数 DISTURBANCE_TIME_CONSTANT、泄漏时间常数
DISTURBANCE_LEAK_TIME_CONSTANT、各轴限幅 DISTURBANCE_LIMIT），预测模型使用有效力矩 u+d，
使预测轨迹与真实轨迹一致并把稳态误差压到毫弧度量级；泄漏项避免静摩擦下扰动估计持续累积后
出现缓慢粘滑极限环。底盘 yaw 角速度与角加速度经 BASE_MOTION_TIME_CONSTANT 一阶低通滤波后
作为模型输入，抑制角加速度数值差分噪声对求解与预测的干扰。实车 worker 以首帧观测的 roll 角
作为 LOCK_ANGLE 并开启 IPC roll 固定模式；LOCK_ANGLE 供仿真与 Python 控制器使用。
"""

from __future__ import annotations

import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "roll_locked_model_real.npz"
INERTIA_SOURCE = "cad"
LOCK_ANGLE = 0.0

TARGET_RATE = 3.0
# 控制周期 10 ms；实车求解耗时在 REFINEMENT=1 时约 4.6 ms，留出 100 Hz 定时裕量。
CONTROL_DT = 0.01
# GUI 主线程渲染会让 Python 控制线程的实际间隔多出约 0.8 ms；真实后端按此节拍补偿。
REAL_PACE_DT = 0.0092
# 单步 RK4 在 10 ms 步长下与 refinement=2 的 20 步开环位置差约 1e-7 rad；取 1 以稳定 100 Hz。
REFINEMENT = 1

HORIZON = 20
MAX_ITER = 12
TOLERANCE = 1e-4

TORQUE_LIMIT = (6.561, 2.000, 3.992)

ANGLE_WEIGHTS = (4.0, 3.0, 10.0)
VELOCITY_WEIGHTS = (0.08, 0.08, 0.15)
TORQUE_WEIGHTS = (0.02, 0.02, 0.01)
TORQUE_RATE_WEIGHTS = (1.2, 1.2, 1.5)
LIMIT_WEIGHTS = (0.0, 200.0, 200.0)

TARGET_BOUNDS = (
    (-math.pi, math.pi),
    (-0.9822, 0.9346),
    (-0.4256, 0.1980),
)
LIMIT_MARGIN = 0.07

# 常数输入扰动观测器：一阶低通时间常数（秒）、各轴扰动限幅（N·m）、每拍最大变化量（N·m/拍）
# 与防漂移泄漏时间常数（秒）。静摩擦下常值扰动在静止时不可观，泄漏把扰动估计缓慢拉向 0，
# 防止其累积到静摩擦边界后产生缓慢的粘滑极限环；取很大值近似关闭泄漏。变化率限幅抑制手动冲击、
# 静摩擦突破或力矩饱和时观测器快速饱和后参与形成振荡，同时保留小误差下的观测器带宽。
DISTURBANCE_TIME_CONSTANT = 0.12
DISTURBANCE_LIMIT = (0.8, 0.8, 1.2)
DISTURBANCE_INCREMENT_LIMIT = (0.05, 0.01, 0.01)
DISTURBANCE_LEAK_TIME_CONSTANT = 3.0
# 底盘 yaw 角速度与角加速度模型输入的滤波时间常数（秒）；原始角加速度噪声可达数十 rad/s²
BASE_MOTION_TIME_CONSTANT = 0.2
ANGULAR_VELOCITY_LIMIT = 8.0
