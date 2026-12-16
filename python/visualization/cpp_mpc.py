"""现场设备 MPC C++ 工作线程的界面适配层。

控制周期、现场设备读写、目标移动、roll 锁定、常数输入扰动估计、MPC、限幅与轨迹记录都在
C++ 工作线程内完成。这里的 Python 代码只负责加载模型、传递按键方向、读取快照与
把状态转换成界面使用的观测字典。
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from multiprocessing import shared_memory
from pathlib import Path

import gimbal_dynamics as gd
from mpc import ui_mpc_config as mpc_config


def _find_library() -> str:
    environment = os.environ.get("GIMBAL_CONTROL_LIB")
    if environment:
        return environment
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "build" / "libgimbal_control.so",
        root / "build-new" / "libgimbal_control.so",
        root / "build-final" / "libgimbal_control.so",
        root / "build-release" / "libgimbal_control.so",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "未找到 libgimbal_control.so，请先构建 gimbal_control 目标，"
        "或用 GIMBAL_CONTROL_LIB 指定库路径")


class UiMpcConfig(ctypes.Structure):
    _fields_ = [
        ("control_dt", ctypes.c_double),
        ("target_rate", ctypes.c_double),
        ("horizon", ctypes.c_int),
        ("refinement", ctypes.c_int),
        ("max_iter", ctypes.c_int),
        ("tolerance", ctypes.c_double),
        ("lock_angle", ctypes.c_double),
        ("torque_limit", ctypes.c_double * 3),
        ("target_lower", ctypes.c_double * 3),
        ("target_upper", ctypes.c_double * 3),
        ("limit_margin", ctypes.c_double),
        ("limit_weights", ctypes.c_double * 3),
        ("angle_weights", ctypes.c_double * 3),
        ("velocity_weights", ctypes.c_double * 3),
        ("torque_weights", ctypes.c_double * 3),
        ("torque_rate_weights", ctypes.c_double * 3),
        ("disturbance_time_constant", ctypes.c_double),
        ("disturbance_limit", ctypes.c_double * 3),
        ("disturbance_increment_limit", ctypes.c_double * 3),
        ("disturbance_leak_time_constant", ctypes.c_double),
        ("base_motion_time_constant", ctypes.c_double),
        ("angular_velocity_limit", ctypes.c_double),
        ("notch_enable", ctypes.c_int),
        ("notch_on_measurement", ctypes.c_int),
        ("notch_on_torque", ctypes.c_int),
        ("notch_freq_hz", ctypes.c_double * 2),
        ("notch_q", ctypes.c_double),
        ("notch_depth_db", ctypes.c_double),
        ("delay_compensation_steps", ctypes.c_int),
        ("pitch_dedicated", ctypes.c_int),
    ]


class UiMpcSnapshot(ctypes.Structure):
    _fields_ = [
        ("angle", ctypes.c_double * 4),
        ("velocity", ctypes.c_double * 4),
        ("target", ctypes.c_double * 4),
        ("torque", ctypes.c_double * 4),
        ("disturbance", ctypes.c_double * 3),
        ("observer_residual", ctypes.c_double * 3),
        ("slope_angle", ctypes.c_double),
        ("slope_direction", ctypes.c_double),
        ("base_yaw", ctypes.c_double),
        ("base_yaw_rate", ctypes.c_double),
        ("base_yaw_acceleration", ctypes.c_double),
        ("base_acceleration", ctypes.c_double * 3),
        ("server_time", ctypes.c_double),
        ("control_time", ctypes.c_double),
        ("measured_dt", ctypes.c_double),
        ("running", ctypes.c_int),
        ("error", ctypes.c_int),
        ("solver_iterations", ctypes.c_int),
        ("solver_converged", ctypes.c_int),
        ("solver_loss", ctypes.c_double),
        ("message", ctypes.c_char * 256),
    ]


class UiMpcShared(ctypes.Structure):
    _fields_ = [
        ("directions", ctypes.c_int * 3),
        ("reset", ctypes.c_int),
        ("stop", ctypes.c_int),
        ("ready", ctypes.c_int),
        ("snapshot", UiMpcSnapshot),
    ]


_lib = ctypes.CDLL(_find_library())
_lib.tcrg_ui_mpc_worker_create.argtypes = [
    ctypes.POINTER(gd.TcrgModel), ctypes.POINTER(UiMpcConfig),
    ctypes.c_char_p, ctypes.c_double, ctypes.c_char_p,
]
_lib.tcrg_ui_mpc_worker_create.restype = ctypes.c_void_p
_lib.tcrg_ui_mpc_worker_destroy.argtypes = [ctypes.c_void_p]
_lib.tcrg_ui_mpc_worker_reset.argtypes = [ctypes.c_void_p]
_lib.tcrg_ui_mpc_worker_reset.restype = ctypes.c_int
_lib.tcrg_ui_mpc_worker_set_inputs.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
]
_lib.tcrg_ui_mpc_worker_set_inputs.restype = ctypes.c_int
_lib.tcrg_ui_mpc_worker_inject_torque.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
]
_lib.tcrg_ui_mpc_worker_inject_torque.restype = ctypes.c_int
_lib.tcrg_ui_mpc_worker_snapshot.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(UiMpcSnapshot),
]
_lib.tcrg_ui_mpc_worker_snapshot.restype = ctypes.c_int
_lib.tcrg_ui_mpc_worker_last_error.argtypes = [ctypes.c_void_p]
_lib.tcrg_ui_mpc_worker_last_error.restype = ctypes.c_char_p


def _config_struct() -> UiMpcConfig:
    config = UiMpcConfig()
    config.control_dt = float(mpc_config.CONTROL_DT)
    config.target_rate = float(mpc_config.TARGET_RATE)
    config.horizon = int(mpc_config.HORIZON)
    config.refinement = int(mpc_config.REFINEMENT)
    config.max_iter = int(mpc_config.MAX_ITER)
    config.tolerance = float(mpc_config.TOLERANCE)
    config.lock_angle = float(mpc_config.LOCK_ANGLE)
    for index in range(3):
        config.torque_limit[index] = float(mpc_config.TORQUE_LIMIT[index])
        config.target_lower[index] = float(mpc_config.TARGET_BOUNDS[index][0])
        config.target_upper[index] = float(mpc_config.TARGET_BOUNDS[index][1])
    config.limit_margin = float(mpc_config.LIMIT_MARGIN)
    for name, value in (
            ("limit_weights", mpc_config.LIMIT_WEIGHTS),
            ("angle_weights", mpc_config.ANGLE_WEIGHTS),
            ("velocity_weights", mpc_config.VELOCITY_WEIGHTS),
            ("torque_weights", mpc_config.TORQUE_WEIGHTS),
            ("torque_rate_weights", mpc_config.TORQUE_RATE_WEIGHTS),
            ("disturbance_limit", mpc_config.DISTURBANCE_LIMIT),
            ("disturbance_increment_limit", mpc_config.DISTURBANCE_INCREMENT_LIMIT)):
        array = getattr(config, name)
        for index in range(3):
            array[index] = float(value[index])
    config.disturbance_time_constant = float(mpc_config.DISTURBANCE_TIME_CONSTANT)
    config.disturbance_leak_time_constant = float(mpc_config.DISTURBANCE_LEAK_TIME_CONSTANT)
    config.base_motion_time_constant = float(mpc_config.BASE_MOTION_TIME_CONSTANT)
    config.angular_velocity_limit = float(mpc_config.ANGULAR_VELOCITY_LIMIT)
    config.notch_enable = int(bool(mpc_config.NOTCH_ENABLE))
    config.notch_on_measurement = int(bool(mpc_config.NOTCH_ON_MEASUREMENT))
    config.notch_on_torque = int(bool(mpc_config.NOTCH_ON_TORQUE))
    for index, value in enumerate(mpc_config.NOTCH_FREQ_HZ):
        config.notch_freq_hz[index] = float(value)
    config.notch_q = float(mpc_config.NOTCH_Q)
    config.notch_depth_db = float(mpc_config.NOTCH_DEPTH_DB)
    config.delay_compensation_steps = int(mpc_config.DELAY_COMPENSATION_STEPS)
    config.pitch_dedicated = int(bool(mpc_config.PITCH_DEDICATED))
    return config


class CppMpcWorker:
    """C++ 工作线程句柄：输入方向、读取快照、复位与关闭。"""

    def __init__(self, model: gd.TcrgModel, log_path: Path | str | None = None):
        self._config = _config_struct()
        self._worker = _lib.tcrg_ui_mpc_worker_create(
            ctypes.byref(model), ctypes.byref(self._config),
            b"/bcl_serial_comm", ctypes.c_double(0.5),
            None if log_path is None else str(log_path).encode("utf-8"))
        if not self._worker:
            message = _lib.tcrg_ui_mpc_worker_last_error(None)
            raise RuntimeError(message.decode("utf-8") if message else "未知错误")

    def set_inputs(self, inputs) -> None:
        directions = (ctypes.c_int * 3)(0, 0, 0)
        joints = {0: 0, 2: 1, 3: 2}
        for joint, sign in inputs:
            if joint in joints:
                directions[joints[joint]] = 1 if sign > 0 else -1
        if _lib.tcrg_ui_mpc_worker_set_inputs(self._worker, directions) != 0:
            self._raise_error()

    def snapshot(self) -> UiMpcSnapshot:
        snapshot = UiMpcSnapshot()
        if _lib.tcrg_ui_mpc_worker_snapshot(self._worker, ctypes.byref(snapshot)) != 0:
            self._raise_error()
        if snapshot.error and snapshot.message:
            raise RuntimeError(snapshot.message.decode("utf-8", errors="replace"))
        return snapshot

    def inject_torque(self, torque, seconds: float) -> None:
        values = (ctypes.c_double * 3)(*[float(value) for value in torque])
        if _lib.tcrg_ui_mpc_worker_inject_torque(
                self._worker, values, ctypes.c_double(seconds)) != 0:
            self._raise_error()

    def reset(self) -> None:
        if _lib.tcrg_ui_mpc_worker_reset(self._worker) != 0:
            self._raise_error()

    def close(self) -> None:
        worker, self._worker = self._worker, None
        if worker:
            _lib.tcrg_ui_mpc_worker_destroy(worker)

    def _raise_error(self) -> None:
        message = _lib.tcrg_ui_mpc_worker_last_error(self._worker)
        raise RuntimeError(message.decode("utf-8") if message else "未知错误")


def _find_service() -> str:
    environment = os.environ.get("GIMBAL_CONTROL_SERVICE")
    if environment:
        return environment
    root = Path(__file__).resolve().parents[2]
    for directory in ("build", "build-new", "build-final", "build-release"):
        candidate = root / directory / "gimbal_control_service"
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "未找到 gimbal_control_service，请先构建该目标，"
        "或用 GIMBAL_CONTROL_SERVICE 指定可执行文件路径")


class CppMpcService:
    """独立 C++ 控制进程的界面客户端；控制线程不在界面进程内运行。"""

    def __init__(self, model: gd.TcrgModel, log_path: Path | str | None = None):
        self._config = _config_struct()
        self._shm = shared_memory.SharedMemory(create=True, size=ctypes.sizeof(UiMpcShared))
        self._shared = UiMpcShared.from_buffer(self._shm.buf)
        ctypes.memset(ctypes.addressof(self._shared), 0, ctypes.sizeof(UiMpcShared))
        self._boot = Path("data") / f"ui_mpc_boot_{os.getpid()}.bin"
        self._boot.parent.mkdir(parents=True, exist_ok=True)
        self._boot.write_bytes(bytes(model) + bytes(self._config))
        self._process = subprocess.Popen([
            _find_service(), self._shm.name, "/bcl_serial_comm", str(self._boot),
            "" if log_path is None else str(log_path), "0.5"])
        try:
            deadline = time.monotonic() + 10.0
            while not int(self._shared.ready):
                if time.monotonic() > deadline:
                    raise RuntimeError("C++ 控制进程未在 10 s 内就绪")
                if self._process.poll() is not None:
                    raise RuntimeError(f"C++ 控制进程启动失败，退出码 {self._process.returncode}")
                time.sleep(0.005)
            self.snapshot()
        except Exception:
            self.close()
            raise

    def set_inputs(self, inputs) -> None:
        directions = [0, 0, 0]
        joints = {0: 0, 2: 1, 3: 2}
        for joint, sign in inputs:
            if joint in joints:
                directions[joints[joint]] = 1 if sign > 0 else -1
        for index in range(3):
            self._shared.directions[index] = directions[index]

    def snapshot(self) -> UiMpcSnapshot:
        snapshot = UiMpcSnapshot()
        ctypes.memmove(ctypes.byref(snapshot), ctypes.byref(self._shared.snapshot),
                       ctypes.sizeof(UiMpcSnapshot))
        if snapshot.error and snapshot.message:
            raise RuntimeError(snapshot.message.decode("utf-8", errors="replace"))
        return snapshot

    def reset(self) -> None:
        self._shared.reset = 1

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            self._shared.stop = 1
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=2.0)
        self._shared = None
        shm, self._shm = getattr(self, "_shm", None), None
        if shm is not None:
            try:
                shm.close()
            finally:
                shm.unlink()
        boot = getattr(self, "_boot", None)
        if boot is not None and boot.exists():
            boot.unlink()


def observation_from_snapshot(snapshot: UiMpcSnapshot) -> dict:
    """把 C++ 快照转换成界面统一使用的观测字典。"""
    return {
        "angle": [float(value) for value in snapshot.angle],
        "velocity": [float(value) for value in snapshot.velocity],
        "torque": [float(value) for value in snapshot.torque],
        "slope_angle": float(snapshot.slope_angle),
        "slope_direction": float(snapshot.slope_direction),
        "base_yaw": float(snapshot.base_yaw),
        "base_yaw_rate": float(snapshot.base_yaw_rate),
        "base_yaw_acceleration": float(snapshot.base_yaw_acceleration),
        "base_acceleration": [float(value) for value in snapshot.base_acceleration],
        "time": float(snapshot.control_time),
    }


class CppMpcEnvironment:
    """界面使用的现场设备环境：控制由 C++ 工作线程完成，这里只读取快照。"""

    def __init__(self, model: gd.TcrgModel, log_path: Path | str | None = None,
                 service: bool = True):
        self.mpc_worker = (CppMpcService(model, log_path=log_path) if service
                           else CppMpcWorker(model, log_path=log_path))
        self.dt = float(mpc_config.CONTROL_DT)
        self.lock_available = False
        self.supports_base_acceleration = False

    def reset(self, config=None) -> dict:
        self.mpc_worker.reset()
        return self.observation()

    def observation(self) -> dict:
        return observation_from_snapshot(self.mpc_worker.snapshot())

    def step(self, control: dict) -> dict:
        return self.observation()

    def close(self) -> None:
        self.mpc_worker.close()


class CppMpcController:
    """现场设备界面的 MPC 控制器适配层；控制逻辑全部在 C++ 工作线程内。"""

    def __init__(self, worker: CppMpcWorker):
        self.worker = worker
        self.lock_angle = float(mpc_config.LOCK_ANGLE)

    @property
    def target(self) -> list[float]:
        snapshot = self.worker.snapshot()
        return [float(value) for value in snapshot.target]

    def reset(self, observation: dict) -> None:
        self.worker.reset()

    def command(self, observation: dict, inputs: list[tuple[int, float]],
                dt: float) -> list[float]:
        self.worker.set_inputs(inputs)
        return [float(value) for value in self.worker.snapshot().torque]

    def close(self) -> None:
        """工作线程由 CppMpcEnvironment 负责关闭。"""

    @property
    def last_info(self):
        snapshot = self.worker.snapshot()
        return {"iterations": int(snapshot.solver_iterations),
                "converged": bool(snapshot.solver_converged),
                "loss": float(snapshot.solver_loss),
                "sequence_id": 0}
