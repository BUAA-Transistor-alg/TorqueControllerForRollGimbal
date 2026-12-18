"""实机预览试验的目标轨迹。仅计算目标，角度单位为 rad。"""

import numpy as np


TURN_DURATION = 10.0
TURN_DISTANCE = 4.0 * np.pi
TURN_RAMP = 1.0


def turn_targets(origin, t):
    """大 yaw 正向两圈再反向两圈，两端以半余弦速度启停。返回连续角度。"""
    t = np.asarray(t, dtype=float)
    phase = np.clip(np.minimum(t, 2.0 * TURN_DURATION - t), 0.0, TURN_DURATION)
    speed = TURN_DISTANCE / (TURN_DURATION - TURN_RAMP)
    edge = np.minimum(phase, TURN_DURATION - phase)
    ramp = np.minimum(edge, TURN_RAMP)
    distance = speed * (.5 * (ramp - TURN_RAMP / np.pi * np.sin(np.pi * ramp / TURN_RAMP))
                        + np.maximum(0.0, edge - TURN_RAMP))
    yaw = np.where(phase <= .5 * TURN_DURATION, distance, TURN_DISTANCE - distance)
    # 小 yaw 和 pitch 同时连续换向，起点、方向切换点和终点恢复接管姿态。
    gain = .5 - .5 * np.cos(np.pi * np.minimum(edge / 1.5, 1.0))
    small = gain * .31 * np.sin(2.0 * np.pi * .35 * t)
    pitch = gain * (-.213 - origin[2] + .144 * np.sin(2.0 * np.pi * .67 * t))
    return np.asarray(origin) + np.stack((yaw, small, pitch), axis=-1)


def wrap_targets(points):
    """只在提交前转换大 yaw 坐标，跟踪误差始终使用连续角度。"""
    command = np.array(points, dtype=float, copy=True)
    command[..., 0] = (command[..., 0] + np.pi) % (2.0 * np.pi) - np.pi
    return command


def pitch_poses(origin):
    """两组双 yaw 位姿，分别在较低及较高处施加指向行程内部的脉冲。"""
    for offset, small in ((.78, -.45), (-.78, .45)):
        for pitch, disturbance in ((-.395, 1.10), (-.055, -1.08)):
            yield np.array((origin[0] + offset, small, pitch)), disturbance
