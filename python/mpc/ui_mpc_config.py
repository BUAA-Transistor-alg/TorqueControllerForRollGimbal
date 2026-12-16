"""界面默认 roll 锁定三自由度 MPC 的全部参数。

界面 MPC 的控制器、目标生成与模型加载只从这里读取参数；修改 MPC 参数时只改本文件。
大 yaw 目标限幅为 ±π，小 yaw 与 pitch 的目标限幅独立给出。软限位下界取目标下界减
LIMIT_MARGIN，上界取目标上界加 LIMIT_MARGIN。控制器使用单一权重组，不含积分项、固定力矩偏置
或高低目标权重切换；模型失配与摩擦由 MPC 预测模型中的常数输入扰动状态补偿，扰动由一步预测
速度残差观测（时间常数 DISTURBANCE_TIME_CONSTANT、泄漏时间常数
DISTURBANCE_LEAK_TIME_CONSTANT、各轴限幅 DISTURBANCE_LIMIT），预测模型使用有效力矩 u+d，
使预测轨迹与真实轨迹一致并把稳态误差压到毫弧度量级；泄漏项避免静摩擦下扰动估计持续累积后
出现缓慢粘滑极限环。底盘 yaw 角速度与角加速度经 BASE_MOTION_TIME_CONSTANT 一阶低通滤波后
作为模型输入，抑制角加速度数值差分噪声对求解与预测的干扰。现场设备 worker 以首帧观测的 roll 角
作为 LOCK_ANGLE 并开启 IPC roll 固定模式；LOCK_ANGLE 供仿真与 Python 控制器使用。
预测与观测器保持三自由度刚性模型；现场设备脉冲与失败 trace 辨识出的两阶结构柔性模态由 NOTCH_* 参数
描述的力矩指令陷波抑制，模态模型与拟合质量见 research/flex/REPORT.md。现场设备力矩执行延迟由
DELAY_COMPENSATION_STEPS 设定的 Smith 预测补偿，控制链路的预测日志同步按已排队指令处理。
PITCH_DEDICATED 开启时 pitch 轴由独立预览控制器输出（参数冻结在 include/gimbal_control/pitch_params.hpp），
yaw 两轴仍由三自由度 MPC 输出，pitch 输出不经过全局 5.5/10.7 Hz 陷波；求解器只优化 yaw 两轴，pitch 实际
控制力矩与 3D 观测器 pitch 扰动作为已知 offset 进入预测。worker 在 pitch 目标前增加 a_max=15 rad/s²、v_max=2.0 rad/s 参考整形，预览方向
跟随整形参考速度，用户快速来回切换时避免 LQR 预览目标在 5-8 Hz 翻转。
大 yaw 为连续旋转关节，控制器与 worker 在控制前把大 yaw 观测角归一到 [-π, π)，目标初始化使用同一
等价角，避免编码器转角在 ±2π 外时目标被钳位到 +π 导致启动大幅转动。
"""

from __future__ import annotations

import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "roll_locked_model_real.npz"
INERTIA_SOURCE = "cad"
LOCK_ANGLE = 0.0

TARGET_RATE = 3.0
# 控制周期 10 ms；现场设备求解耗时在 REFINEMENT=1 时约 4.6 ms，留出 100 Hz 定时裕量。
CONTROL_DT = 0.01
# GUI 主线程渲染会让 Python 控制线程的实际间隔多出约 0.8 ms；真实后端按此节拍补偿。
REAL_PACE_DT = 0.0092
# 单步 RK4 在 10 ms 步长下与 refinement=2 的 20 步开环位置差约 1e-7 rad；取 1 以稳定 100 Hz。
REFINEMENT = 1

HORIZON = 20
MAX_ITER = 12
TOLERANCE = 1e-4

TORQUE_LIMIT = (6.561, 2.000, 3.992)

# 现场设备调参（2026-12-16）：pitch 角度权重 22 与 Td=0.12 使目标循环 0.83~0.91 s 收敛，
# 高位 2.2 N·m 脉冲稳定；2.5 N·m、0.2 s 脉冲会触发 8 rad/s 保护。
# 3DOF 权重：PITCH_DEDICATED 开启时 pitch 权重不参与求解；yaw 权重按 yaw-only 现场设备调参，
# 大 yaw 角度 12、速率 0.3；小 yaw 角度 9、速率 1.0（降低小 yaw 速率会引入 1 Hz 低频振荡）。
ANGLE_WEIGHTS = (12.0, 9.0, 22.0)
VELOCITY_WEIGHTS = (0.08, 0.08, 0.17)
TORQUE_WEIGHTS = (0.02, 0.02, 0.01)
TORQUE_RATE_WEIGHTS = (0.3, 1.0, 1.2)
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

# 结构模态陷波：现场设备模态脉冲与用户失败 trace 在 pitch 轴 5.5 Hz 附近、小 yaw/大 yaw 轴 10.7 Hz 附近
# 出现轻阻尼振荡；用每轴串联的两个二阶陷波器抑制力矩指令在模态频段的激励。中心频率 5.5/10.7 Hz、
# Q=8、深度 -15 dB 按 nominal、强耦合、频率偏移、一拍/两拍延迟与 Smith 预测的柔性 plant 仿真确定；
# 深度有限值保证低频与高频段增益基本不变。测量陷波会给观测器与 MPC 引入额外相位并在合成刚体测试中
# 形成毫弧度量级极限环，默认只对力矩指令陷波。测量陷波与力矩陷波可分别开关。
NOTCH_ENABLE = True
NOTCH_FREQ_HZ = (5.5, 10.7)
NOTCH_Q = 8.0
NOTCH_DEPTH_DB = -15.0
# 测量陷波会给观测器与 MPC 引入额外相位，在 5.5/10.7 Hz 附近形成小极限环；默认只对力矩指令陷波。
NOTCH_ON_MEASUREMENT = False
NOTCH_ON_TORQUE = True

# Smith 型力矩延迟补偿：MPC 初始状态沿最近写入且仍在执行链路中的 D 拍指令加 d_hat 前向预测 D 拍，
# 使求解器第一拍力矩作用时刻与真实执行时刻一致。现场设备 MCU 回读严格滞后指令 1 拍，脉冲响应起振
# 约 1 至 1.5 拍，取 1；±1 拍失配仍稳定，主要损失响应速度。0 表示关闭。
DELAY_COMPENSATION_STEPS = 1

# pitch 轴独立预览控制器：pitch 力矩由独立控制器输出，yaw 两轴仍由三自由度 MPC 输出；
# pitch 指令不经过三轴全局陷波，yaw 陷波保持不变
PITCH_DEDICATED = True
