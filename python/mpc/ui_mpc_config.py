"""机械锁定云台的三轴位置控制配置。

现场界面的 PREVIEW_CONTROL 使用实测标定、200 Hz 反馈、重力与摩擦前馈、
有界积分和电机端阻尼。CONTROL_DT 表示提交和预测点间隔，HORIZON 表示点数。
三轴顺序为大 yaw、小 yaw、pitch。启动时按标定后的当前位置保持，roll 始终零力矩。
单次预览保持末点，连续预览在预测中估计窗口之后的目标走势。

仿真与关闭预览的现场控制使用 MPC 参数。PITCH_DEDICATED、NOTCH_*、
DELAY_COMPENSATION_STEPS 及 MPC 权重只作用于相应的 MPC 分支。
"""

from __future__ import annotations

import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "roll_locked_model_real.npz"
INERTIA_SOURCE = "cad"
LOCK_ANGLE = 0.0

TARGET_RATE = 3.0
# 现场预览的目标和预测点间隔为 10 ms，C++ 反馈控制间隔为 5 ms。
CONTROL_DT = 0.01
# 供 Python 现场控制循环调度使用。
REAL_PACE_DT = 0.0092
# 三自由度 MPC 每个模型步内的积分细分次数。
REFINEMENT = 1

HORIZON = 20
MAX_ITER = 12
TOLERANCE = 1e-4

TORQUE_LIMIT = (6.561, 2.000, 3.992)

# 以下代价权重用于三自由度 MPC。关闭现场预览且启用 PITCH_DEDICATED 时，
# pitch 力矩由独立控制器输出。
ANGLE_WEIGHTS = (12.0, 9.0, 22.0)
VELOCITY_WEIGHTS = (0.08, 0.08, 0.17)
TORQUE_WEIGHTS = (0.02, 0.02, 0.01)
TORQUE_RATE_WEIGHTS = (0.3, 1.0, 1.2)
LIMIT_WEIGHTS = (0.0, 200.0, 200.0)

TARGET_BOUNDS = (
    (-math.pi, math.pi),
    (-0.9822, 0.9346),
    # 预览控制的 pitch 使用标定坐标，覆盖小 yaw 变化后仍给原始上限留出制动距离。
    (-0.4256, 0.1530),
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
BASE_MOTION_TIME_CONSTANT = 0.03
ANGULAR_VELOCITY_LIMIT = 8.0

# MPC 分支的两级二阶陷波设置。测量与力矩指令可以分别启用。
NOTCH_ENABLE = True
NOTCH_FREQ_HZ = (5.5, 10.7)
NOTCH_Q = 8.0
NOTCH_DEPTH_DB = -15.0
# 测量陷波会给观测器与 MPC 引入额外相位，在 5.5/10.7 Hz 附近形成小极限环；默认只对力矩指令陷波。
NOTCH_ON_MEASUREMENT = False
NOTCH_ON_TORQUE = True

# 三自由度 MPC 按近期 D 拍指令推算执行延迟，0 表示关闭。采样和指令回读延迟会波动。
# 现场预览单独在首个 5 ms 模型步使用上一条指令。
DELAY_COMPENSATION_STEPS = 1

# pitch 轴独立预览控制器：pitch 力矩由独立控制器输出，yaw 两轴仍由三自由度 MPC 输出；
# pitch 指令不经过三轴全局陷波，yaw 陷波保持不变
PITCH_DEDICATED = True

# 三轴预览控制每 5 ms 反馈一次，目标和预测位置每 10 ms 一个点。
PREVIEW_CONTROL = True
