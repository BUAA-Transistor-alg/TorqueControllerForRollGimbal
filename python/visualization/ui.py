"""四自由度串链动力学可视化。

PyBullet 用于显示与键盘交互。仿真默认使用 GimbalEnv，步长 10 ms。
通过 --device --mode mpc 启动实机时，独立 C++ 进程按 5 ms 更新三轴预览控制。
界面负责输入、状态显示与退出。实机 roll 由机械锁固定，始终发送纯力矩零指令。

键盘：
  1 / 2   关节 1  +1 / -1 N·m（力矩模式）或目标位置 +/−（目标位置模式）
  3 / 4   关节 2  同上
  5 / 6   关节 3  同上
  7 / 8   关节 4  同上
  m       切换力矩、PID、策略和 MPC 模式，独立 C++ 控制服务运行时无效
  l       在仿真中锁定或解锁 roll，MPC 模式固定锁定
  r       复位，实机预览以当前姿态重新初始化
  q/ESC   退出，现场控制会请求交还电控内环

锁定 roll 轴后动力学切换到三自由度合并模型，roll 目标固定为锁定角且 roll 按键失效；
解锁后 roll 目标保持锁定角，按键恢复控制。现场设备后端没有这个功能。

PID 模式的目标位置限幅：大 yaw 取 ±π，其余三轴限制在硬限位内侧 0.07 rad；MPC 模式的目标限幅由
mpc/ui_mpc_config.py 的 TARGET_BOUNDS 给出，roll 目标固定为锁定角。

策略模式使用训练好的循环残差 SAC 控制器（默认 data/rl_final.pt）：目标位置与 PID 模式同样由
按键以固定速度移动，策略模式下大 yaw 的目标位置不限幅，其余三轴的目标位置限制在硬限位内侧
0.07 rad（与控制器内部的目标裁剪一致）。控制器每拍把当前目标压入滚动目标序列，序列最旧的元素
作为当前参考目标，其余 20 个元素作为未来 0.2 s 的预瞄目标，已压入的目标点数值不再变化；按训练时
的 142 维观测布局输出归一化动作，再乘以标称电机力矩系数得到力矩。

默认控制模型的 56 个参数来自简化仿真。cad 选项用 CAD 先验替换惯量，identified 保留文件中的惯量。
仿真 MPC 在预测时域内保持当前目标。实机默认由 PreviewServo 读取未来 10 至 200 ms 的 20 个
三轴绝对位置，使用平地标定、逆动力学前馈、位置与速度反馈和有界积分。每次更新均输出 20 个预测点。
工作线程根据标定后的首帧确定等效锁定角，按原始电机反馈检查机械锁和行程。

界面按观测中的坡度、坡向与底盘 yaw 计算底盘姿态 R0 = R_G R_z(ψ)，地面、基座与四个刚体都画在
该姿态下。仿真后端可在启动时设置坡度、坡向、底盘 yaw 与参考点加速度；现场设备后端每个控制拍用头部
IMU 反解的坡度、坡向与 yaw 更新显示，底盘加速度暂未解算，显示留空。现场设备后端的坡面旋转经过
低通滤波，底盘 yaw 角经过 EKF 滤波；观测中的关节角是随滤波结果修正后的值，界面显示与之一致。

用法：
  python ui.py                        # GUI
  python ui.py --mode rl              # 启动即进入策略模式
  python ui.py --mode mpc             # 启动即进入 MPC 模式
  python ui.py --mode mpc --slope-angle 12 --slope-direction -35 --base-yaw 25 --base-acceleration 0.1 -0.05 0.2
  python ui.py --device --mode mpc     # 现场设备后端，坡度、坡向、底盘 yaw 来自 IMU 反解
  python ui.py --device --mode mpc --no-exit-on-limit  # 接管后四轴超速、roll 原始角偏离、行程或俯仰角差超限仅告警
  python ui.py --direct --steps 100 --mode rl --torque 1   # 无界面自检
  python ui.py --direct --steps 100 --mode mpc --torque 1  # MPC 无界面自检

依赖：pybullet、torch（仅策略模式）、本仓库的 python 目录。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 关闭 GLX 垂直同步，避免 pybullet 的 GUI 帧率被限制到屏幕刷新率的一半、主循环按帧推进时
# 仿真变慢。必须在导入 pybullet 之前设置；外部已设置 vblank_mode 时保留外部的值。
os.environ.setdefault("vblank_mode", "0")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import math
import threading
import time

import numpy as np
import pybullet as p

import gimbal_dynamics as gd
import params
from backend import make_simulation_env
from controllers import MpcController, PidController, RlController, TorqueController
from cpp_mpc import (CppMpcController, CppMpcEnvironment, DEVICE_SHM, LIMIT_FLAGS, MpcDeviceError,
                     MpcNotAcquiredError, MpcReleaseError)
from mpc import ui_mpc_config as mpc_config

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "data" / "rl_final.pt"
STEP = 0.01  # 仿真步长（100 Hz），与仿真后端一致
FRAME_DT = STEP

KEY_JOINT = {
    ord("1"): (0, +1.0),
    ord("2"): (0, -1.0),
    ord("3"): (1, +1.0),
    ord("4"): (1, -1.0),
    ord("5"): (2, +1.0),
    ord("6"): (2, -1.0),
    ord("7"): (3, +1.0),
    ord("8"): (3, -1.0),
}


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quaternion_from_matrix(matrix: np.ndarray) -> list[float]:
    trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
    if trace > 0.0:
        scale = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = 2.0 * math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
    return [x, y, z, w]


def terrain_rotation(slope_angle: float, slope_direction: float) -> np.ndarray:
    """地面平面系相对世界系的旋转 R_G = R_z(γ) R_y(λ) R_z(−γ)。"""
    return (rot_z(slope_direction) @ rot_y(slope_angle)
            @ rot_z(-slope_direction))


def base_rotation(slope_angle: float, slope_direction: float,
                  yaw: float) -> np.ndarray:
    """底盘姿态 R_0 = R_G R_z(ψ)，与动力学模型的坐标定义一致。"""
    return terrain_rotation(slope_angle, slope_direction) @ rot_z(yaw)


def link_poses(angle, rotation=None, position=None):
    """由关节角与底盘位姿计算四个刚体在世界系中的位置与姿态。"""
    q1, q2, q3, q4 = angle
    r0 = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    p0 = np.zeros(3) if position is None else np.asarray(position, dtype=float)
    r1 = r0 @ rot_z(q1)
    r2 = r1 @ rot_y(q2)
    r3 = r2 @ rot_z(q3)
    r4 = r3 @ rot_x(q4)
    o1 = np.array(params.JOINT_OFFSETS[0])
    o2 = np.array(params.JOINT_OFFSETS[1])
    o3 = np.array(params.JOINT_OFFSETS[2])
    o4 = np.array(params.JOINT_OFFSETS[3])
    p1 = p0 + r0 @ o1
    p2 = p1 + r1 @ o2
    p3 = p2 + r2 @ o3
    p4 = p3 + r3 @ o4
    return [(p1, r1), (p2, r2), (p3, r3), (p4, r4)]


def create_visual_body(shape_id, position, color, mass: float = 0.0) -> int:
    visual = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=shape_id,
        rgbaColor=color,
    )
    return p.createMultiBody(
        baseMass=mass,
        baseVisualShapeIndex=visual,
        basePosition=position,
        baseOrientation=[0.0, 0.0, 0.0, 1.0],
    )


def load_mpc_model(path: Path, inertia: str | None = None) -> gd.TcrgModel:
    """读取控制器的 56 维参数。默认文件来自简化仿真。

    惯量来源默认取 mpc.ui_mpc_config.INERTIA_SOURCE。cad 使用 CAD 先验替换惯量，
    identified 保留文件中的惯量。质量、质心、安装偏置与阻尼来自模型文件。
    """
    if inertia is None:
        inertia = mpc_config.INERTIA_SOURCE
    if inertia not in ("cad", "identified"):
        raise ValueError(f"未知的 MPC 惯量来源：{inertia}")
    if not path.exists():
        raise FileNotFoundError(f"MPC 模型文件不存在：{path}")
    with np.load(path) as data:
        if "model" not in data.files:
            raise ValueError(f"{path} 缺少 model 字段")
        raw = np.asarray(data["model"], dtype=float)
    if raw.shape != (56,):
        raise ValueError(f"{path} 的 model 形状为 {raw.shape}，需要 (56,)")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{path} 的 model 包含非有限值")
    if inertia == "cad":
        raw = raw.copy()
        raw[16:40] = np.asarray(params.INERTIA, dtype=float).reshape(-1)
    return gd.make_model(raw[0:4], raw[4:16].reshape(4, 3),
                         raw[16:40].reshape(4, 6), raw[40:52].reshape(4, 3),
                         raw[52:56])


class Viewer:
    def __init__(self, direct: bool = False, mode: str = "torque",
                 target_rate: float | None = None,
                 policy_path: str | None = None, environment=None,
                 terrain: dict | None = None, base: dict | None = None,
                 mpc_model_path: str | Path | None = None,
                 mpc_inertia: str | None = None,
                 log_path: str | Path | None = None,
                 no_exit_on_limit: bool = False,
                 initial_device_error: MpcDeviceError | None = None,
                 device_shm: str = DEVICE_SHM):
        if mode not in ("torque", "pid", "rl", "mpc"):
            raise ValueError("未知模式 %s" % mode)
        self.direct = direct
        if direct:
            self.client = p.connect(p.DIRECT)
        else:
            self.client = p.connect(p.GUI)
        if self.client < 0:
            raise SystemExit("无法连接 PyBullet")
        p.setGravity(0.0, 0.0, 0.0)
        p.setTimeStep(FRAME_DT)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        if not direct:
            p.resetDebugVisualizerCamera(1.2, 45.0, -18.0, [0.0, 0.12, 0.28])
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

        # 地面参考
        ground = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[0.8, 0.8, 0.005],
            rgbaColor=[0.55, 0.55, 0.55, 1.0],
        )
        self.ground = p.createMultiBody(0.0, baseVisualShapeIndex=ground,
                                        basePosition=[0.0, 0.0, -0.005])

        self.bodies = [
            create_visual_body([0.08, 0.08, 0.055], [0, 0, 0], [0.20, 0.45, 0.85, 1.0]),
            create_visual_body([0.05, 0.10, 0.04], [0, 0.09, 0.15], [0.20, 0.75, 0.35, 1.0]),
            create_visual_body([0.05, 0.05, 0.07], [0, 0.09, 0.20], [0.90, 0.55, 0.15, 1.0]),
            create_visual_body([0.05, 0.12, 0.04], [0, 0.09, 0.36], [0.85, 0.25, 0.25, 1.0]),
        ]
        self.base_body = create_visual_body([0.10, 0.10, 0.04], [0, 0, 0],
                                            [0.35, 0.35, 0.35, 1.0])
        self.axis_ids = [-1, -1, -1, -1]

        self.env = environment
        if environment is None and initial_device_error is None:
            self.env = make_simulation_env()
        self.cpp_mpc = initial_device_error is not None or getattr(self.env, "mpc_worker", None) is not None
        self.lock_available = bool(getattr(self.env, "supports_roll_lock", False))
        self.base_acceleration_available = bool(
            getattr(self.env, "supports_base_acceleration", self.env is not None))
        self.terrain_config = (dict(terrain) if terrain is not None
                               else {"slope_angle": 0.0, "slope_direction": 0.0})
        self.base_config = (dict(base) if base is not None
                            else {"acceleration": [0.0, 0.0, 0.0], "yaw": 0.0})
        self.roll_locked = False
        self.locked_roll_angle = None
        self.pressed: set[int] = set()
        self.mode = mode
        self.target_rate = params.TARGET_RATE if target_rate is None else target_rate
        self.policy_path = Path(policy_path) if policy_path else DEFAULT_POLICY
        self.mpc_model_path = (Path(mpc_model_path)
                               if mpc_model_path is not None else mpc_config.MODEL_PATH)
        self.mpc_lock_angle = mpc_config.LOCK_ANGLE
        self.mpc_inertia = (mpc_inertia if mpc_inertia is not None
                            else mpc_config.INERTIA_SOURCE)
        self.log_path = Path(log_path) if log_path is not None else None
        self._trace = {key: [] for key in ("time", "frame_dt", "angle", "velocity",
                                           "target", "torque", "disturbance", "mode")}
        self._last_control_time = None
        self._control_lock = threading.RLock()
        self._control_thread = None
        self._control_running = False
        self.controllers = {}
        self.observation = None
        self.mode_text_id = -1
        self.base_text_id = -1
        self.no_exit_on_limit = no_exit_on_limit
        self.reported_limits = 0
        self.device_shm = device_shm
        self.monitor = None
        self.monitor_label = ""
        self.feedback_error = None
        self.exit_code = 0
        self.monitor_roll_warnings: set[str] = set()
        self.peak_head_rate = None
        if initial_device_error is not None:
            self._observe_after_device_error(initial_device_error)
            return
        try:
            self.reset()
        except MpcDeviceError as error:
            self._observe_after_device_error(error)

    def controller(self):
        if self.mode not in self.controllers:
            if self.mode == "torque":
                self.controllers["torque"] = TorqueController()
            elif self.mode == "pid":
                self.controllers["pid"] = PidController(
                    self.target_rate,
                    real=not getattr(self.env, "supports_base_acceleration", True))
            elif self.mode == "rl":
                self.controllers["rl"] = RlController(self.target_rate, self.policy_path)
            elif self.cpp_mpc:
                self.controllers["mpc"] = CppMpcController(self.env.mpc_worker)
            else:
                self.controllers["mpc"] = MpcController(
                    model=load_mpc_model(self.mpc_model_path, self.mpc_inertia),
                    lock_angle=self.mpc_lock_angle)
        return self.controllers[self.mode]

    def reset(self) -> None:
        self.roll_locked = False
        self.locked_roll_angle = None
        self.pressed.clear()
        initial_angle = [0.0] * 4
        if self.mode == "mpc":
            initial_angle[1] = self.mpc_lock_angle
        config = {
            "angle": initial_angle,
            "velocity": [0.0] * 4,
            "terrain": dict(self.terrain_config),
            "base": dict(self.base_config),
        }
        self.observation = self.env.reset(config)
        self.controller()
        self._lock_roll_for_mpc()
        for controller in self.controllers.values():
            controller.reset(self.observation)
        self._enforce_roll_target()
        self.update_visuals()

    def _lock_roll_for_mpc(self) -> None:
        if self.mode != "mpc" or not self.lock_available or self.roll_locked:
            return
        self.env.lock_roll()
        self.roll_locked = True
        self.observation = self.env.observation()
        self.locked_roll_angle = float(self.observation["angle"][1])

    def inputs(self) -> list[tuple[int, float]]:
        pairs = [KEY_JOINT[key] for key in self.pressed]
        if self.roll_locked:
            pairs = [pair for pair in pairs if pair[0] != 1]
        return pairs

    def _enforce_roll_target(self) -> None:
        if self.cpp_mpc:
            return  # 现场目标由控制线程按机械锁定角发布。
        controller = self.controllers.get(self.mode)
        target = getattr(controller, "target", None)
        if target is None:
            return
        if self.mode == "mpc":
            target[1] = float(controller.lock_angle)
        elif self.roll_locked and self.locked_roll_angle is not None:
            target[1] = float(self.locked_roll_angle)

    def toggle_roll_lock(self) -> None:
        if not self.lock_available or self.mode == "mpc":
            return
        if self.roll_locked:
            self.env.unlock_roll()
            self.roll_locked = False
            self.observation = self.env.observation()
            self._enforce_roll_target()
            self.update_visuals()
            return
        self.env.lock_roll()
        self.roll_locked = True
        self.observation = self.env.observation()
        self.locked_roll_angle = float(self.observation["angle"][1])
        self.pressed.discard(ord("3"))
        self.pressed.discard(ord("4"))
        self.controller()
        self._enforce_roll_target()
        self.update_visuals()

    def handle_keyboard(self) -> bool:
        for key, event in p.getKeyboardEvents().items():
            if key in (27, ord("q")):
                return False
            if key == ord("r") and (event & p.KEY_WAS_TRIGGERED):
                with self._control_lock:
                    self.reset()
                continue
            if key == ord("m") and (event & p.KEY_WAS_TRIGGERED) and self.cpp_mpc:
                continue
            if key == ord("m") and (event & p.KEY_WAS_TRIGGERED):
                with self._control_lock:
                    self.pressed.clear()
                    modes = ("torque", "pid", "rl", "mpc")
                    self.mode = modes[(modes.index(self.mode) + 1) % len(modes)]
                    self._lock_roll_for_mpc()
                    self.controller().reset(self.observation)
                    self._enforce_roll_target()
                continue
            if key == ord("l") and (event & p.KEY_WAS_TRIGGERED):
                with self._control_lock:
                    self.toggle_roll_lock()
                continue
            if key in KEY_JOINT:
                if event & p.KEY_WAS_RELEASED:
                    self.pressed.discard(key)
                elif event & (p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED):
                    self.pressed.add(key)
        return True

    def _advance_control(self) -> None:
        controller = self.controller()
        self._enforce_roll_target()
        now = time.perf_counter()
        frame_dt = (STEP if self._last_control_time is None
                    else now - self._last_control_time)
        self._last_control_time = now
        torque = controller.command(self.observation, self.inputs(), STEP)
        observation_before = self.observation
        self.observation = self.env.step({"torque": torque})
        if self.log_path is None:
            return
        self._trace["time"].append(now)
        self._trace["frame_dt"].append(frame_dt)
        self._trace["angle"].append(np.asarray(observation_before["angle"], dtype=float))
        self._trace["velocity"].append(np.asarray(observation_before["velocity"], dtype=float))
        self._trace["target"].append(np.asarray(getattr(controller, "target", [0.0] * 4), dtype=float))
        self._trace["torque"].append(np.asarray(torque, dtype=float))
        self._trace["disturbance"].append(np.asarray(getattr(controller, "disturbance", np.zeros(3)), dtype=float))
        self._trace["mode"].append(self.mode)

    def advance(self) -> None:
        with self._control_lock:
            self._advance_control()
        self.update_visuals()

    def start_control_loop(self) -> None:
        if self._control_thread is not None:
            return
        if hasattr(self.env, "_pace"):
            self.env.dt = float(mpc_config.REAL_PACE_DT)
        self._control_running = True
        self._control_thread = threading.Thread(
            target=self._control_loop, name="gimbal-control", daemon=True)
        self._control_thread.start()

    def _control_loop(self) -> None:
        while self._control_running:
            with self._control_lock:
                if not self._control_running:
                    break
                self._advance_control()
            if not hasattr(self.env, "_pace"):
                time.sleep(FRAME_DT)

    def _report_device_stop(self, error: MpcDeviceError) -> None:
        if not (self.cpp_mpc and self.no_exit_on_limit):
            raise error
        self.exit_code = 7
        if isinstance(error, MpcReleaseError):
            self.exit_code = 9
            state = "HANDOVER UNCONFIRMED"
            note = "交还未确认，设备可能仍在执行上一条指令，请立即核实电控状态"
        elif isinstance(error, MpcNotAcquiredError):
            state = "NOT ACQUIRED"
            note = "本次没有接管云台"
        else:
            state = "HANDOVER CONFIRMED"
            note = "已确认交还电控"
        self.monitor_label = f"MPC STOPPED | {state} | READ ONLY (q/Esc)"
        print(f"{error}。MPC 已停止。{note}。", file=sys.stderr, flush=True)

    def _observe_after_device_error(self, error: MpcDeviceError) -> None:
        if not (self.cpp_mpc and self.no_exit_on_limit):
            raise error
        # 服务在发布停止原因后才等待交还。以最终退出状态判断是否已经交还。
        if self.env is not None:
            try:
                self.env.close()
            except MpcReleaseError as unconfirmed:
                error = unconfirmed
        self._report_device_stop(error)
        self.pressed.clear()
        print("仅继续读取反馈，不会自动接管。按 q 或 Esc 退出。", file=sys.stderr, flush=True)
        from device_ipc import Device
        self.monitor = Device(shm_name=self.device_shm, sample_timeout=0.05)
        self.monitor.set_field_calibration(mpc_config.PREVIEW_CONTROL)
        self._read_monitor()

    def _read_monitor(self) -> None:
        from device_ipc import DeviceFeedbackError
        try:
            frame = self.monitor.update()
        except DeviceFeedbackError as error:
            if self.feedback_error != str(error):
                print(f"只读观测等待有效反馈。{error}", file=sys.stderr, flush=True)
            self.feedback_error = str(error)
            self.observation = None
            self._show_status(self.monitor_label, "NO VALID FEEDBACK | waiting for data")
            return
        self._update_monitor(frame, self.monitor.motor_feedback())
        self.update_visuals()

    def _update_monitor(self, frame, motor) -> None:
        if self.feedback_error is not None:
            print("设备反馈已恢复，继续只读观测。", file=sys.stderr, flush=True)
            self.feedback_error = None
        # 只读观测保留异常帧，每类异常首次出现时输出原始值。
        checks = {
            "纯力矩模式": motor.roll_torque_mode == 1,
            "力矩指令": motor.roll_command == 0.0,
            "力矩回读": frame.torque[1] == 0.0,
            "编码器角度": abs(motor.angle[1] - 0.024) < 0.006,
            "编码器角速度": abs(motor.velocity[1]) <= mpc_config.ANGULAR_VELOCITY_LIMIT,
        }
        issues = [name for name, valid in checks.items() if not valid]
        if not self.monitor_roll_warnings.issuperset(issues):
            self.monitor_roll_warnings.update(issues)
            print(f"只读观测期间 roll 异常（{'、'.join(issues)}），请核查机械锁和电控状态。"
                  f"纯力矩模式={motor.roll_torque_mode}，指令={motor.roll_command:+.6g} N·m，"
                  f"回读={frame.torque[1]:+.6g} N·m，原始角度={motor.angle[1]:+.6f} rad，"
                  f"角速度={motor.velocity[1]:+.6f} rad/s，设备时间={frame.server_time:.6f} s",
                  file=sys.stderr, flush=True)
        self.peak_head_rate = max(self.peak_head_rate or 0., abs(motor.head_pitch_rate))
        self.observation = {
            "angle": [motor.angle[0], frame.angle[1], motor.angle[2], frame.angle[3]],
            "velocity": list(frame.velocity), "slope_angle": frame.slope_angle,
            "slope_direction": frame.slope_direction, "base_yaw": frame.base_yaw,
            "head_pitch_rate": motor.head_pitch_rate, "server_time": frame.server_time,
            "roll_warning": bool(issues),
        }

    def update_visuals(self) -> None:
        angles = [float(value) for value in self.observation["angle"]]
        slope = float(self.observation.get("slope_angle", 0.0))
        direction = float(self.observation.get("slope_direction", 0.0))
        yaw = float(self.observation.get("base_yaw", 0.0))
        ground_rotation = terrain_rotation(slope, direction)
        ground_normal = ground_rotation @ np.array([0.0, 0.0, 1.0])
        p.resetBasePositionAndOrientation(
            self.ground,
            (-0.005 * ground_normal).tolist(),
            quaternion_from_matrix(ground_rotation),
        )
        rotation = base_rotation(slope, direction, yaw)
        p.resetBasePositionAndOrientation(
            self.base_body,
            [0.0, 0.0, 0.0],
            quaternion_from_matrix(rotation),
        )
        poses = link_poses(angles, rotation)
        for body, (position, pose_rotation) in zip(self.bodies, poses):
            p.resetBasePositionAndOrientation(
                body,
                position.tolist(),
                quaternion_from_matrix(pose_rotation),
            )
        parent_rotations = [rotation]
        parent_rotations.append(poses[0][1])
        parent_rotations.append(poses[1][1])
        parent_rotations.append(poses[2][1])
        for joint in range(4):
            origin = poses[joint][0]
            axis = parent_rotations[joint] @ np.array(params.JOINT_AXES[joint])
            end = origin + 0.10 * axis
            self.axis_ids[joint] = p.addUserDebugLine(
                origin.tolist(),
                end.tolist(),
                lineColorRGB=[0.1, 0.9, 0.9],
                lineWidth=2.0,
                replaceItemUniqueId=self.axis_ids[joint],
            )
        controller = self.controllers.get(self.mode)
        label = {"torque": "direct torque", "pid": "PID target", "rl": "RL target",
                 "mpc": "MPC target"}[self.mode]
        if self.cpp_mpc and mpc_config.PREVIEW_CONTROL:
            label = "3-axis preview"
        text = "mode: " + label
        if self.monitor is not None:
            text = self.monitor_label
        elif self.no_exit_on_limit:
            text += " | MPC ACTIVE | motion warnings"
            flags = self.observation["limit_flags"]
            new_flags = flags & ~self.reported_limits
            if new_flags:
                names = ", ".join(name for mask, name in LIMIT_FLAGS.items() if new_flags & mask)
                print(f"MPC 继续闭环，检测到超限 {names}，控制时间 {self.observation['time']:.3f} s",
                      file=sys.stderr, flush=True)
                self.reported_limits |= new_flags
        if self.monitor is not None:
            if self.observation["roll_warning"]:
                text += " | ROLL WARNING"
            elif self.monitor_roll_warnings:
                text += " | roll warning seen"
        elif self.lock_available:
            if self.roll_locked:
                text += f"  roll LOCKED={self.locked_roll_angle:+.2f}"
            else:
                text += "  roll free (l)"
        else:
            text += "  roll torque=0"
        target = self.observation.get("target") if self.cpp_mpc else getattr(controller, "target", None)
        for joint in range(4):
            if target is not None:
                text += f"  T{joint + 1}={target[joint]:+.2f}"
            text += f"  Q{joint + 1}={angles[joint]:+.2f}"
        load = getattr(controller, "load_estimate", None)
        if load is not None:
            text += "  L=" + "/".join(f"{value:+.2f}" for value in load)
        base_text = ("slope=%+.1f deg  dir=%+.1f deg  yaw=%+.1f deg"
                     % (math.degrees(slope), math.degrees(direction),
                        math.degrees(yaw)))
        acceleration = self.observation.get("base_acceleration")
        if self.base_acceleration_available and acceleration is not None:
            base_text += "  acc=(%+.2f, %+.2f, %+.2f) m/s2" % tuple(
                float(value) for value in acceleration)
        else:
            base_text += "  acc=--"
        if self.monitor is not None:
            base_text = (f"Head pitch rate {self.observation['head_pitch_rate']:+.3f} rad/s"
                         f"   Read-only peak {self.peak_head_rate:.3f} rad/s")
        elif self.reported_limits:
            base_text = "Limits seen: " + ", ".join(
                name for mask, name in LIMIT_FLAGS.items() if self.reported_limits & mask)
        self._show_status(text, base_text)

    def _show_status(self, text: str, base_text: str) -> None:
        self.mode_text_id = p.addUserDebugText(
            text,
            [0.0, 0.0, 0.62],
            textColorRGB=[1., 0.3, 0.1] if self.no_exit_on_limit else [0.95, 0.95, 0.95],
            textSize=1.0,
            replaceItemUniqueId=self.mode_text_id,
        )
        self.base_text_id = p.addUserDebugText(
            base_text,
            [0.0, 0.0, 0.555],
            textColorRGB=[0.85, 0.85, 0.85],
            textSize=0.9,
            replaceItemUniqueId=self.base_text_id,
        )

    def step(self) -> None:
        if self.monitor is not None:
            # 只读期间绕过全部控制输入，包括复位、模式切换和已按下的方向键。
            if not self.direct and {27, ord("q")}.intersection(p.getKeyboardEvents()):
                raise KeyboardInterrupt
            self._read_monitor()
        else:
            try:
                if not self.direct and not self.handle_keyboard():
                    raise KeyboardInterrupt
                if self._control_thread is not None:
                    self.update_visuals()
                else:
                    self.advance()
            except MpcDeviceError as error:
                self._observe_after_device_error(error)
        p.stepSimulation()

    def close(self) -> None:
        self._control_running = False
        if self._control_thread is not None:
            self._control_thread.join(timeout=2.0)
            self._control_thread = None
        if self.log_path is not None and self._trace["time"]:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            extra = {}
            mpc_controller = self.controllers.get("mpc")
            if mpc_controller is not None and hasattr(mpc_controller, "mpc"):
                extra["mpc_model_path"] = np.asarray(str(self.mpc_model_path))
                extra["mpc_inertia"] = np.asarray(str(self.mpc_inertia))
                extra["mpc_lock_angle"] = np.asarray(self.mpc_lock_angle)
                extra["disturbance_time_constant"] = np.asarray(
                    mpc_controller.disturbance_time_constant)
                extra["disturbance_limit"] = np.asarray(mpc_controller.disturbance_limit)
                extra["base_motion_time_constant"] = np.asarray(
                    mpc_controller.base_motion_time_constant)
                extra["disturbance_leak_time_constant"] = np.asarray(
                    mpc_controller.disturbance_leak_time_constant)
                for key, value in mpc_controller.mpc.weights.items():
                    extra[f"weights_{key}"] = np.asarray(value)
            np.savez(self.log_path, **{key: np.asarray(value) for key, value in self._trace.items()
                                       if key != "mode"},
                     mode=np.asarray(self._trace["mode"]), **extra)
            print(f"MPC trace saved: {self.log_path}")
        for controller in self.controllers.values():
            controller.close()
        try:
            if self.monitor is None:
                try:
                    self.env.close()
                except MpcDeviceError as error:
                    self._report_device_stop(error)
            else:
                self.monitor.close()
                if self.peak_head_rate is not None:
                    print(f"只读观测期间头部俯仰角速度绝对峰值为 {self.peak_head_rate:.3f} rad/s")
        finally:
            if p.isConnected(self.client):
                p.disconnect(self.client)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="四自由度串链动力学 PyBullet 可视化", allow_abbrev=False)
    parser.add_argument("--direct", action="store_true", help="关闭图形界面，配合 --device 仍会操作实机")
    parser.add_argument("--steps", type=int, default=0, help="无界面模式下推进的帧数")
    parser.add_argument("--torque", type=float, default=0.0,
                        help="无界面模式下按住的方向键（力矩模式给力矩，目标模式移动目标）")
    parser.add_argument("--mode", choices=("torque", "pid", "rl", "mpc"), default="torque",
                        help="初始模式：直接力矩、PID 目标位置、策略网络目标位置或 MPC 目标位置")
    parser.add_argument("--target-rate", type=float, default=None,
                        help="PID 与策略模式下按住按键时目标位置速度，rad/s；"
                             "MPC 的目标速度由 mpc/ui_mpc_config.py 给出")
    parser.add_argument("--policy", default=None,
                        help="策略模式使用的检查点路径，默认 data/rl_final.pt")
    parser.add_argument("--mpc-model", type=Path, default=mpc_config.MODEL_PATH,
                        help="控制器使用的模型 NPZ，包含 56 维 model 字段，"
                             "默认取 mpc/ui_mpc_config.py 的 MODEL_PATH")
    parser.add_argument("--mpc-inertia", choices=("cad", "identified"),
                        default=mpc_config.INERTIA_SOURCE,
                        help="cad 使用 CAD 惯量，identified 保留文件中的惯量，"
                             "默认取 mpc/ui_mpc_config.py 的 INERTIA_SOURCE")
    parser.add_argument("--log", type=Path, default=None,
                        help="实机 --mode mpc 写入 CSV，默认使用带时间戳的文件名。其他模式指定路径后在"
                             "退出时保存 NPZ")
    parser.add_argument("--lock-roll", action="store_true",
                        help="无界面模式下在中途锁定 roll 轴，末尾解锁，用于自检")
    parser.add_argument("--slope-angle", type=float, default=0.0,
                        help="仿真模式下底盘所在坡面的坡度，度")
    parser.add_argument("--slope-direction", type=float, default=0.0,
                        help="仿真模式下坡向，度")
    parser.add_argument("--base-yaw", type=float, default=0.0,
                        help="仿真模式下底盘相对坡面坐标系的 yaw，度")
    parser.add_argument("--base-acceleration", type=float, nargs=3,
                        default=(0.0, 0.0, 0.0), metavar=("AX", "AY", "AZ"),
                        help="仿真模式下底盘参考点线加速度，m/s²")
    parser.add_argument("--device", action="store_true",
                        help="接管实机，默认直接力矩模式。三轴预览需要同时指定 --mode mpc")
    parser.add_argument("--no-exit-on-limit", action="store_true",
                        help="仅限 --device --mode mpc。接管后四轴超速、roll 编码器角度偏离、"
                             "小 yaw 和 pitch 行程、头部俯仰姿态与角差超限仅告警并继续闭环。"
                             "设备故障导致停止控制时保留界面，只读等待反馈。roll 始终零力矩")
    arguments = parser.parse_args(argv)
    if arguments.no_exit_on_limit and not (arguments.device and arguments.mode == "mpc"):
        parser.error("--no-exit-on-limit 仅适用于 --device --mode mpc")
    return arguments


def main() -> int:
    arguments = parse_args()
    if arguments.log is None and arguments.device and arguments.mode == "mpc":
        arguments.log = Path("data") / f"ui_mpc_trace_{time.time_ns()}.csv"

    use_cpp = arguments.device and arguments.mode == "mpc"
    environment = None
    initial_device_error = None
    if use_cpp:
        model = load_mpc_model(arguments.mpc_model, arguments.mpc_inertia)
        if arguments.no_exit_on_limit:
            print("实机扰动测试已启用。接管后四轴超速、roll 编码器角度偏离、小 yaw 或 pitch 原始编码器越界、"
                  "头部俯仰姿态或角差超限时，MPC 仍会主动施加力矩，可能快速回摆。roll 始终零力矩。"
                  "过温、圈数异常、控制权变化或通信故障等会停止控制，界面继续只读观测。"
                  f"控制日志路径为 {arguments.log}", file=sys.stderr, flush=True)
        try:
            environment = CppMpcEnvironment(model, log_path=arguments.log,
                                             no_exit_on_limit=arguments.no_exit_on_limit)
        except MpcDeviceError as error:
            if not arguments.no_exit_on_limit:
                raise
            initial_device_error = error
    elif arguments.device:
        from device_env import FieldGimbalEnv
        environment = FieldGimbalEnv()
    viewer = None
    try:
        viewer = Viewer(direct=arguments.direct, mode=arguments.mode,
                        target_rate=arguments.target_rate, policy_path=arguments.policy,
                        environment=environment, mpc_model_path=arguments.mpc_model,
                        mpc_inertia=arguments.mpc_inertia,
                        log_path=None if use_cpp else arguments.log,
                        no_exit_on_limit=arguments.no_exit_on_limit, initial_device_error=initial_device_error,
                        terrain={"slope_angle": math.radians(arguments.slope_angle),
                                 "slope_direction": math.radians(arguments.slope_direction)},
                        base={"yaw": math.radians(arguments.base_yaw),
                              "acceleration": list(arguments.base_acceleration)})
        _run_viewer(viewer, arguments)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
        elif environment is not None:
            environment.close()
    return viewer.exit_code if viewer is not None else 0


def _run_viewer(viewer: Viewer, arguments: argparse.Namespace) -> None:
    use_cpp = viewer.cpp_mpc
    if not arguments.direct and not use_cpp:
        viewer.start_control_loop()
    if arguments.direct:
        _run_direct(viewer, arguments)
        return
    if viewer.monitor is not None:
        print("当前仅观测电控反馈，按 q 或 Esc 退出。")
    elif use_cpp:
        print("1/2 大 yaw，5/6 小 yaw，7/8 pitch，r 按当前姿态复位。"
              "roll 保持机械锁定。正常退出前回到接管位置附近并等待静止，按 q 或 Esc 交还电控。")
    else:
        print("1/2、3/4、5/6、7/8 控制四个关节，实机 roll 始终零力矩。"
              "m 切换模式，l 在仿真中切换 roll 锁定状态，r 复位，q 或 Esc 退出。")
    next_frame = time.perf_counter()
    render_dt = 0.02 if viewer._control_thread is not None or use_cpp else FRAME_DT
    while p.isConnected(viewer.client):
        viewer.step()
        next_frame += render_dt
        delay = next_frame - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            next_frame = time.perf_counter()


def _run_direct(viewer: Viewer, arguments: argparse.Namespace) -> None:
    steps = arguments.steps if arguments.steps > 0 else 60
    if arguments.torque != 0.0 and viewer.monitor is None:
        viewer.pressed = {ord("1") if arguments.torque > 0 else ord("2")}
    lock_step = min(10, max(1, steps // 2))
    for index in range(steps):
        if arguments.lock_roll and index == lock_step and viewer.monitor is None:
            viewer.toggle_roll_lock()
        viewer.step()
    if arguments.lock_roll and viewer.monitor is None:
        print("roll lock available:", viewer.lock_available)
        if viewer.mode == "mpc":
            print("roll locked by 3DOF MPC:", viewer.roll_locked)
        else:
            print("roll locked after run:", viewer.roll_locked)
            if viewer.roll_locked:
                viewer.toggle_roll_lock()
            print("roll locked after unlock:", viewer.roll_locked)
    print("mode:", viewer.monitor_label if viewer.monitor is not None else viewer.mode)
    if viewer.observation is None:
        print("NO VALID FEEDBACK")
        return
    observation = viewer.observation
    print("angles:", [round(float(value), 6) for value in observation["angle"]])
    print("velocities:", [round(float(value), 6) for value in observation["velocity"]])
    for key in ("slope_angle", "slope_direction", "base_yaw"):
        print(f"{key}:", round(float(observation[key]), 6))
    if viewer.base_acceleration_available:
        print("base_acceleration:", [round(float(value), 6) for value in observation["base_acceleration"]])
    else:
        print("base_acceleration: n/a")
    target = (observation.get("target") if viewer.cpp_mpc
              else getattr(viewer.controllers[viewer.mode], "target", None))
    if target is not None:
        print("target:", [round(float(value), 6) for value in target])


if __name__ == "__main__":
    sys.exit(main())
