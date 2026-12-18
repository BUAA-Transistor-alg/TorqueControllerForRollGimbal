"""界面与 C++ MPC 工作线程之间的按键、预览目标和预测快照传输。"""

from __future__ import annotations

import ctypes
import fcntl
import os
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

import gimbal_dynamics as gd
from mpc import ui_mpc_config as mpc_config


PREVIEW_COUNT = 20
DEVICE_SHM = "/bcl_serial_comm"
# 与 TCRG_UI_LIMIT_* 的位定义一致，控制服务按会话累计告警。
LIMIT_FLAGS = {
    1: "MOTOR_SPEED", 2: "HEAD_RATE", 4: "JOINT_SPEED", 8: "HEAD_ANGLE",
    16: "PITCH_OFFSET", 32: "WRITE_SPEED", 64: "PITCH_CONTROLLER",
    128: "SMALL_YAW_ANGLE", 256: "PITCH_ANGLE", 512: "WRITE_SMALL_YAW_ANGLE", 1024: "WRITE_PITCH_ANGLE",
    2048: "ROLL_ANGLE", 4096: "ROLL_SPEED", 8192: "WRITE_ROLL_ANGLE", 16384: "WRITE_ROLL_SPEED",
}
_SERVICE_PROTOCOL = "--ui-mpc-v8"
_SHARED_LOCK_TIMEOUT = 0.15
_PreviewArray = (ctypes.c_double * 3) * PREVIEW_COUNT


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
        ("preview_control", ctypes.c_int),
        ("no_exit_on_limit", ctypes.c_int),
    ]


class UiMpcSnapshot(ctypes.Structure):
    # 序号与原 C 快照一起读取，保持原快照的二进制布局。
    preview_sequence = 0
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
        ("prediction_count", ctypes.c_int),
        ("limit_flags", ctypes.c_uint32),
        ("predicted_angle", _PreviewArray),
    ]


class UiMpcCommand(ctypes.Structure):
    _fields_ = [
        ("sequence", ctypes.c_uint64),
        ("reset_sequence", ctypes.c_uint64),
        ("input_time_ns", ctypes.c_uint64),
        ("directions", ctypes.c_int * 3),
        ("preview_count", ctypes.c_int),
        ("preview", _PreviewArray),
    ]


class UiMpcShared(ctypes.Structure):
    _fields_ = [
        ("command", UiMpcCommand),
        ("stop", ctypes.c_int),
        ("ready", ctypes.c_int),
        ("snapshot", UiMpcSnapshot),
        ("preview_sequence", ctypes.c_uint64),
        ("final_error", ctypes.c_int),
        ("final_message", ctypes.c_char * UiMpcSnapshot.message.size),
    ]


def _worker_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_library())
    lib.tcrg_ui_mpc_worker_create.argtypes = [
        ctypes.POINTER(gd.TcrgModel), ctypes.POINTER(UiMpcConfig),
        ctypes.c_char_p, ctypes.c_double, ctypes.c_char_p,
    ]
    lib.tcrg_ui_mpc_worker_create.restype = ctypes.c_void_p
    lib.tcrg_ui_mpc_worker_stop.argtypes = [ctypes.c_void_p]
    lib.tcrg_ui_mpc_worker_stop.restype = ctypes.c_int
    lib.tcrg_ui_mpc_worker_destroy.argtypes = [ctypes.c_void_p]
    lib.tcrg_ui_mpc_worker_destroy.restype = None
    lib.tcrg_ui_mpc_worker_reset.argtypes = [ctypes.c_void_p]
    lib.tcrg_ui_mpc_worker_reset.restype = ctypes.c_int
    lib.tcrg_ui_mpc_worker_set_inputs_at.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_uint64,
    ]
    lib.tcrg_ui_mpc_worker_set_inputs_at.restype = ctypes.c_int
    lib.tcrg_ui_mpc_worker_set_preview_at.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.tcrg_ui_mpc_worker_set_preview_at.restype = ctypes.c_int
    lib.tcrg_ui_mpc_worker_inject_torque.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ]
    lib.tcrg_ui_mpc_worker_inject_torque.restype = ctypes.c_int
    lib.tcrg_ui_mpc_worker_snapshot_id.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(UiMpcSnapshot), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.tcrg_ui_mpc_worker_snapshot_id.restype = ctypes.c_int
    lib.tcrg_ui_mpc_worker_last_error.argtypes = [ctypes.c_void_p]
    lib.tcrg_ui_mpc_worker_last_error.restype = ctypes.c_char_p
    return lib


def _config_struct(*, no_exit_on_limit: bool = False) -> UiMpcConfig:
    if type(no_exit_on_limit) is not bool:
        raise TypeError("no_exit_on_limit 必须是布尔值")
    config = UiMpcConfig()
    config.no_exit_on_limit = int(no_exit_on_limit)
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
    config.preview_control = int(mpc_config.PREVIEW_CONTROL)
    return config


def _preview_command(points, config: UiMpcConfig) -> UiMpcCommand:
    values = np.asarray(points)
    if values.shape != (PREVIEW_COUNT, 3):
        raise ValueError(f"预览目标形状必须为 ({PREVIEW_COUNT}, 3)，收到 {values.shape}")
    if values.dtype.kind not in "iuf" or np.ma.is_masked(points):
        raise ValueError("预览目标必须为实数")
    command = UiMpcCommand()
    # 在指令自己的连续缓冲区上校验，调用方后续修改原数组不会改变已发布的目标。
    preview = np.ctypeslib.as_array(command.preview)
    preview[:] = values
    if not np.isfinite(preview).all():
        raise ValueError("预览目标包含非有限值")
    if not ((preview >= config.target_lower) & (preview <= config.target_upper)).all():
        raise ValueError("预览目标超出大 yaw、小 yaw 或 pitch 的目标范围（rad）")
    command.preview_count = PREVIEW_COUNT
    return command


class MpcDeviceError(RuntimeError):
    """设备反馈或控制权异常。服务退出前仍需检查交还结果。"""

    code = 3


class MpcLimitError(MpcDeviceError):
    code = 2


class MpcNotAcquiredError(MpcDeviceError):
    code = 4


class MpcReleaseError(MpcDeviceError):
    code = 5


_DEVICE_ERRORS = {kind.code: kind for kind in
                  (MpcLimitError, MpcDeviceError, MpcNotAcquiredError, MpcReleaseError)}


def _check_error(code: int, raw_message: bytes) -> None:
    if code:
        message = raw_message.decode("utf-8", errors="replace") or "MPC 工作线程错误"
        raise _DEVICE_ERRORS.get(code, RuntimeError)(message)


def _checked_snapshot(snapshot: UiMpcSnapshot) -> UiMpcSnapshot:
    _check_error(snapshot.error, snapshot.message)
    count = snapshot.prediction_count
    if not 0 <= count <= PREVIEW_COUNT:
        raise RuntimeError(f"MPC 快照预测点数无效：{count}")
    if count and not np.isfinite(np.ctypeslib.as_array(snapshot.predicted_angle)[:count]).all():
        raise RuntimeError("MPC 快照预测位置包含非有限值")
    return snapshot


class _MpcClient:
    """按提交顺序维护键盘与预览状态，两种传输方式共用同一套切换规则。"""

    def __init__(self, *, no_exit_on_limit: bool = False):
        self._config = _config_struct(no_exit_on_limit=no_exit_on_limit)
        self._lock = threading.RLock()
        self._command = UiMpcCommand()
        self._last_input_ns = 0

    def _publish(self, command: UiMpcCommand, *, reset: bool = False, sampled_ns: int = 0) -> None:
        stamp = sampled_ns or command.input_time_ns or time.monotonic_ns()
        if stamp < self._last_input_ns:
            raise ValueError("输入已被更新的指令覆盖")
        command.sequence = self._command.sequence + 1
        command.reset_sequence = self._command.reset_sequence + int(reset)
        self._send_command(command)
        self._command = command
        self._last_input_ns = stamp

    def set_inputs(self, inputs) -> None:
        """按住按键期间每隔小于 150 ms 续期一次。释放按键时保持当前预览。"""
        input_time_ns = time.monotonic_ns()
        directions = [0, 0, 0]
        joints = {0: 0, 2: 1, 3: 2}
        for joint, sign in inputs:
            if joint in joints:
                directions[joints[joint]] = 1 if sign > 0 else -1 if sign < 0 else 0
        with self._lock:
            if not any(directions) and not any(self._command.directions):
                return
            command = UiMpcCommand()
            command.directions[:] = directions
            if any(directions):
                command.input_time_ns = input_time_ns
            self._publish(command, sampled_ns=input_time_ns)

    def set_preview(self, points) -> int:
        """提交未来 10 至 200 ms 的 20 行目标，返回供快照核对的预览序号。

        三列依次为大 yaw、小 yaw、pitch 的目标位置，单位为 rad。以调用时刻为窗口起点，结束后保持末点。
        """
        stamp = time.monotonic_ns()
        command = _preview_command(points, self._config)
        command.input_time_ns = stamp
        with self._lock:
            self._publish(command)
            return command.sequence

    def clear_preview(self) -> None:
        """清除预览并恢复键盘控制。"""
        with self._lock:
            if self._command.preview_count:
                self._publish(UiMpcCommand())

    def reset(self) -> None:
        with self._lock:
            self._publish(UiMpcCommand(), reset=True)


class CppMpcWorker(_MpcClient):
    """直接调用 C++ 工作线程。"""

    def __init__(self, model: gd.TcrgModel, log_path: Path | str | None = None):
        super().__init__()
        self._lib = _worker_library()
        self._worker = self._lib.tcrg_ui_mpc_worker_create(
            ctypes.byref(model), ctypes.byref(self._config),
            DEVICE_SHM.encode("utf-8"), ctypes.c_double(0.5),
            None if log_path is None else str(log_path).encode("utf-8"))
        if not self._worker:
            self._raise_error()

    def _send_command(self, command: UiMpcCommand) -> None:
        if command.reset_sequence != self._command.reset_sequence:
            result = self._lib.tcrg_ui_mpc_worker_reset(self._worker)
        elif command.preview_count:
            result = self._lib.tcrg_ui_mpc_worker_set_preview_at(
                self._worker, command.preview[0], command.preview_count, command.sequence, command.input_time_ns)
        elif self._command.preview_count and not any(command.directions):
            result = self._lib.tcrg_ui_mpc_worker_set_preview_at(self._worker, None, 0, 0, 0)
        else:
            result = self._lib.tcrg_ui_mpc_worker_set_inputs_at(
                self._worker, command.directions, command.input_time_ns)
        if result != 0:
            self._raise_error()

    def snapshot(self) -> UiMpcSnapshot:
        snapshot = UiMpcSnapshot()
        sequence = ctypes.c_uint64()
        with self._lock:
            if self._lib.tcrg_ui_mpc_worker_snapshot_id(
                    self._worker, ctypes.byref(snapshot), ctypes.byref(sequence)) != 0:
                self._raise_error()
            snapshot.preview_sequence = sequence.value
        return _checked_snapshot(snapshot)

    def inject_torque(self, torque, seconds: float) -> None:
        values = (ctypes.c_double * 3)(*[float(value) for value in torque])
        with self._lock:
            if self._lib.tcrg_ui_mpc_worker_inject_torque(
                    self._worker, values, ctypes.c_double(seconds)) != 0:
                self._raise_error()

    def close(self) -> None:
        with self._lock:
            if not self._worker:
                return
            try:
                if self._lib.tcrg_ui_mpc_worker_stop(self._worker) != 0:
                    self._raise_error()
            finally:
                self._lib.tcrg_ui_mpc_worker_destroy(self._worker)
                self._worker = None

    def _raise_error(self) -> None:
        message = (self._lib.tcrg_ui_mpc_worker_last_error(self._worker)
                   or self._lib.tcrg_ui_mpc_worker_last_error(None))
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


def _shared_view(shm: shared_memory.SharedMemory) -> UiMpcShared:
    expected = ctypes.sizeof(UiMpcShared)
    if shm.size != expected or len(shm.buf) != expected:
        raise ValueError(f"控制共享内存尺寸应为 {expected} 字节，收到 {shm.size} 字节")
    return UiMpcShared.from_buffer(shm.buf)


class _SharedMpcTransport(_MpcClient):
    """只管理界面新建的控制共享内存。"""

    def __init__(self, *, no_exit_on_limit: bool = False):
        super().__init__(no_exit_on_limit=no_exit_on_limit)
        self._shm = shared_memory.SharedMemory(create=True, size=ctypes.sizeof(UiMpcShared))
        try:
            self._shared = _shared_view(self._shm)
        except BaseException:
            self._shm.close()
            self._shm.unlink()
            raise

    @contextmanager
    def _shared_lock(self):
        # flock 保护独立打开的描述符。界面内的多个线程共用一个描述符，还需线程锁。
        with self._lock:
            fd = self._shm._fd
            deadline = time.monotonic() + _SHARED_LOCK_TIMEOUT
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("等待控制共享内存锁超时") from None
                    time.sleep(0.001)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)

    def _send_command(self, command: UiMpcCommand) -> None:
        with self._shared_lock():
            self._shared.command = command

    def _ready(self) -> bool:
        with self._shared_lock():
            return bool(self._shared.ready)

    def snapshot(self) -> UiMpcSnapshot:
        with self._shared_lock():
            if not self._shared.ready:
                raise RuntimeError("C++ 控制进程尚未发布快照")
            snapshot = UiMpcSnapshot.from_buffer_copy(self._shared.snapshot)
            snapshot.preview_sequence = self._shared.preview_sequence
        return _checked_snapshot(snapshot)

    def close(self) -> None:
        with self._lock:
            self._shared = None
            shm, self._shm = self._shm, None
            if shm is not None:
                try:
                    shm.close()
                finally:
                    shm.unlink()


def _check_service_exit(status: int, code: int, message: bytes) -> None:
    # 仅在进程退出后读取。普通快照可能因为界面持锁而停留在上一帧。
    if status in (7, 9):
        if status == 9 and (not code or code in _DEVICE_ERRORS):
            reason = message.decode("utf-8", errors="replace")
            raise MpcReleaseError(reason or "C++ 控制进程未能确认电控接管")
        _check_error(code, message)
    if status == 10:
        raise RuntimeError("C++ 控制进程写入预览轨迹日志失败")
    if status != 0:
        raise RuntimeError(f"C++ 控制进程异常退出，退出码 {status}")


class CppMpcService(_SharedMpcTransport):
    """独立 C++ 控制进程的界面客户端。"""

    def __init__(self, model: gd.TcrgModel, log_path: Path | str | None = None,
                 *, no_exit_on_limit: bool = False, device_shm: str = DEVICE_SHM):
        service = _find_service()
        super().__init__(no_exit_on_limit=no_exit_on_limit)
        self._process = None
        self._reported_error = False
        try:
            Path("data").mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir="data", prefix="ui_mpc_boot_", suffix=".bin") as boot:
                boot.write(bytes(model) + bytes(self._config))
                boot.flush()
                self._process = subprocess.Popen([
                    service, self._shm.name, device_shm, boot.name,
                    "" if log_path is None else str(log_path), "0.5", str(os.getpid()), _SERVICE_PROTOCOL])
                deadline = time.monotonic() + 10.0
                while not self._ready():
                    if time.monotonic() > deadline:
                        raise RuntimeError("C++ 控制进程未在 10 s 内就绪")
                    if self._process.poll() is not None:
                        self.close()
                        raise RuntimeError("C++ 控制进程在就绪前结束")
                    time.sleep(0.005)
                self.snapshot()
        except BaseException:
            self.close()
            raise

    def snapshot(self) -> UiMpcSnapshot:
        with self._lock:
            try:
                snapshot = super().snapshot()
                status = self._process.poll()
                if status is not None:
                    _check_service_exit(status, self._shared.final_error, self._shared.final_message)
                    raise RuntimeError("C++ 控制进程已停止")
                return snapshot
            except RuntimeError:
                self._reported_error = True
                raise

    def close(self) -> None:
        with self._lock:
            process = self._process
            try:
                if process is None:
                    return
                if process.poll() is None:
                    try:
                        with self._shared_lock():
                            self._shared.stop = 1
                    except TimeoutError:
                        process.terminate()
                try:
                    status = process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    status = process.wait(timeout=2.0)
                if status != 7 or not self._reported_error:
                    _check_service_exit(status, self._shared.final_error, self._shared.final_message)
            finally:
                if process is None or process.poll() is not None:
                    self._process = None
                    super().close()


def observation_from_snapshot(snapshot: UiMpcSnapshot) -> dict:
    """把 C++ 快照转换成界面观测，预测位置只包含有效行。"""
    _checked_snapshot(snapshot)
    return {
        "prediction_count": snapshot.prediction_count,
        "limit_flags": snapshot.limit_flags,
        "preview_sequence": snapshot.preview_sequence,
        "target": list(snapshot.target),
        "server_time": float(snapshot.server_time),
        "predicted_angle": [list(row) for row in snapshot.predicted_angle[:snapshot.prediction_count]],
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
                 service: bool = True, *, no_exit_on_limit: bool = False):
        if no_exit_on_limit and not service:
            raise ValueError("超限测试需要独立的实机 MPC 控制服务")
        self.mpc_worker = (CppMpcService(model, log_path=log_path, no_exit_on_limit=no_exit_on_limit)
                           if service else CppMpcWorker(model, log_path=log_path))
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

    def __init__(self, worker: CppMpcWorker | CppMpcService):
        self.worker = worker
        self.lock_angle = float(mpc_config.LOCK_ANGLE)

    def set_preview(self, points) -> int:
        return self.worker.set_preview(points)

    def clear_preview(self) -> None:
        self.worker.clear_preview()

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
                "sequence_id": snapshot.preview_sequence}
