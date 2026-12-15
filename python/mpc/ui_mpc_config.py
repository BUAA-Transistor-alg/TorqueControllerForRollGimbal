"""界面默认 roll 锁定三自由度 MPC 的全部参数。

界面 MPC 的控制器、目标生成与模型加载只从这里读取参数；修改 MPC 参数时只改本文件。
大 yaw 目标限幅为 ±π，小 yaw 与 pitch 的目标限幅独立给出。软限位下界取目标下界减
LIMIT_MARGIN，上界取目标上界加 LIMIT_MARGIN。pitch 控制力矩先叠加固定偏置 PITCH_TORQUE_BIAS；
积分项在误差绝对值不超过 INTEGRAL_THRESHOLD 时累积，超过阈值时清零；积分力矩限制为 INTEGRAL_LIMIT。
"""

from __future__ import annotations

import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "roll_locked_model_real.npz"
INERTIA_SOURCE = "cad"
LOCK_ANGLE = 0.0

TARGET_RATE = 3.0
CONTROL_DT = 0.01
REFINEMENT = 2

HORIZON = 20
MAX_ITER = 12
TOLERANCE = 1e-4

TORQUE_LIMIT = (6.561, 2.000, 3.992)

ANGLE_WEIGHTS = (1.0, 1.0, 8.0)
VELOCITY_WEIGHTS = (0.01, 0.01, 0.05)
TORQUE_WEIGHTS = (0.02, 0.02, 0.01)
TORQUE_RATE_WEIGHTS = (1.5, 1.5, 2.5)
LIMIT_WEIGHTS = (0.0, 200.0, 200.0)

TARGET_BOUNDS = (
    (-math.pi, math.pi),
    (-0.9822, 0.9346),
    (-0.4256, 0.1980),
)
LIMIT_MARGIN = 0.07

PITCH_TORQUE_BIAS = 0.4
INTEGRAL_GAIN = (1.0, 2.0, 5.0)
INTEGRAL_LIMIT = (0.4, 0.4, 0.8)
INTEGRAL_THRESHOLD = 0.15
