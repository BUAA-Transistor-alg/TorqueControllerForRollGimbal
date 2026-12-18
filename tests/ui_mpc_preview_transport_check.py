"""离线检查预览传输，只使用本测试新建的共享内存和 C++ 动力学模型。"""

import ctypes
import fcntl
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "visualization"))

import cpp_mpc as mpc
import gimbal_dynamics as gd
from device_ipc import TcrgMotorFeedback
from mpc import ui_mpc_config as config


class LayoutCheck(unittest.TestCase):
    def test_c_and_python_layout(self):
        # 编译器仅进行语法检查，直接核对每个字段的大小与偏移，不生成可执行文件。
        checks = [
            '#include "gimbal_control/ui_mpc_shared.h"',
            '#include <cstddef>',
            '#include <type_traits>',
            '#include <string_view>',
            f'static_assert(std::string_view(TCRG_UI_MPC_SERVICE_PROTOCOL) == "{mpc._SERVICE_PROTOCOL}");',
            'static_assert(TCRG_UI_MPC_INPUT_TIMEOUT_MS == 150);',
            f'static_assert(TCRG_UI_MPC_ERROR_LIMIT == {mpc.MpcLimitError.code});',
            f'static_assert(TCRG_UI_MPC_ERROR_DEVICE == {mpc.MpcDeviceError.code});',
            f'static_assert(TCRG_UI_MPC_ERROR_NOT_ACQUIRED == {mpc.MpcNotAcquiredError.code});',
            f'static_assert(TCRG_UI_MPC_ERROR_RELEASE == {mpc.MpcReleaseError.code});',
            'static_assert(std::is_same_v<decltype(&tcrg_ui_mpc_worker_stop), int (*)(TcrgUiMpcWorker*)>);',
            'static_assert(TCRG_UI_MPC_PREVIEW_COUNT == 20);',
            'using Setter = int (*)(TcrgUiMpcWorker*, const double*, int);',
            'static_assert(std::is_same_v<decltype(&tcrg_ui_mpc_worker_set_preview), Setter>);',
            'using TimedInput = int (*)(TcrgUiMpcWorker*, const int*, uint64_t);',
            'using PreviewId = int (*)(TcrgUiMpcWorker*, const double*, int, uint64_t);',
            'using SnapshotId = int (*)(TcrgUiMpcWorker*, TcrgUiMpcSnapshot*, uint64_t*);',
            'static_assert(std::is_same_v<decltype(&tcrg_ui_mpc_worker_set_inputs_at), TimedInput>);',
            'using TimedPreview = int (*)(TcrgUiMpcWorker*, const double*, int, uint64_t, uint64_t);',
            'static_assert(std::is_same_v<decltype(&tcrg_ui_mpc_worker_set_preview_at), TimedPreview>);',
            'static_assert(std::is_same_v<decltype(&tcrg_ui_mpc_worker_set_preview_id), PreviewId>);',
            'static_assert(std::is_same_v<decltype(&tcrg_ui_mpc_worker_snapshot_id), SnapshotId>);',
        ]
        for mask, name in mpc.LIMIT_FLAGS.items():
            checks.append(f'static_assert(TCRG_UI_LIMIT_{name} == {mask});')
        for struct in (gd.TcrgModel, TcrgMotorFeedback, mpc.UiMpcConfig, mpc.UiMpcSnapshot,
                       mpc.UiMpcCommand, mpc.UiMpcShared):
            name = struct.__name__ if struct.__name__.startswith("Tcrg") else "Tcrg" + struct.__name__
            checks.append(f"static_assert(sizeof({name}) == {ctypes.sizeof(struct)});")
            for field, kind in struct._fields_:
                offset = getattr(struct, field).offset
                checks.append(f"static_assert(offsetof({name}, {field}) == {offset});")
                checks.append(f"static_assert(sizeof({name}::{field}) == {ctypes.sizeof(kind)});")
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                        "-I", str(ROOT / "include"), str(ROOT / "src/gimbal_control/ui_mpc_service.cpp"),
                        "-x", "c++", "-"], input="\n".join(checks), text=True, check=True)
        self.assertEqual(mpc.PREVIEW_COUNT, 20)
        self.assertEqual(mpc._config_struct().preview_control, int(config.PREVIEW_CONTROL))

    def test_service_exit_result(self):
        # 使用真实服务和独立的空设备名，进程退出后持有快照锁也能获得最终结果。
        for option, kind, text in ((1, mpc.MpcNotAcquiredError, "IPC 读取失败"),
                                   (2, RuntimeError, "超限选项")):
            client = mpc._SharedMpcTransport(no_exit_on_limit=True)
            self.addCleanup(client.close)
            client._config.no_exit_on_limit = option
            with tempfile.NamedTemporaryFile(dir=ROOT / "build") as boot:
                boot.write(bytes(gd.make_model()) + bytes(client._config))
                boot.flush()
                result = subprocess.run([mpc._find_service(), client._shm.name, "/tcrg_mpc_exit_absent",
                                         boot.name, "", "0.5", str(os.getpid()), mpc._SERVICE_PROTOCOL],
                                        capture_output=True, text=True, timeout=5.)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertIn(text, result.stderr)
            with client._shared_lock(), self.assertRaisesRegex(kind, text) as failure:
                mpc._check_service_exit(result.returncode, client._shared.final_error, client._shared.final_message)
            self.assertIs(type(failure.exception), kind)

    def test_release_and_program_errors(self):
        for status, code, kind in ((7, 2, mpc.MpcLimitError), (7, 3, mpc.MpcDeviceError),
                                   (9, 3, mpc.MpcReleaseError), (9, 5, mpc.MpcReleaseError),
                                   (9, 1, RuntimeError), (10, 3, RuntimeError), (7, 99, RuntimeError)):
            with self.subTest(status=status, code=code), self.assertRaises(kind) as failure:
                mpc._check_service_exit(status, code, b"test")
            self.assertIs(type(failure.exception), kind)

    def test_wrong_size(self):
        for delta in (-1, 1):
            shm = shared_memory.SharedMemory(create=True, size=ctypes.sizeof(mpc.UiMpcShared) + delta)
            try:
                with self.assertRaises(ValueError):
                    mpc._shared_view(shm)
            finally:
                shm.close()
                shm.unlink()


class TransportCheck(unittest.TestCase):
    def setUp(self):
        self.client = mpc._SharedMpcTransport()
        self.addCleanup(self.client.close)
        self.peer = shared_memory.SharedMemory(name=self.client._shm.name)
        self.addCleanup(self.peer.close)
        lower, upper = np.asarray(config.TARGET_BOUNDS).T
        self.points = np.linspace(lower, upper, 20)

    @contextmanager
    def peer_lock(self):
        fcntl.flock(self.peer._fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self.peer._fd, fcntl.LOCK_UN)

    def command(self):
        with self.peer_lock():
            return mpc.UiMpcCommand.from_buffer_copy(self.peer.buf, mpc.UiMpcShared.command.offset)

    def test_preview_and_keyboard(self):
        self.client.set_inputs([(0, -1), (1, 1), (2, 1), (3, -1)])
        self.assertEqual(self.command().directions[:], [-1, 1, -1])
        points = np.asfortranarray(self.points)
        before = time.monotonic_ns()
        sequence = self.client.set_preview(points)
        points[:] = 0.0
        first = self.command()
        self.assertEqual(sequence, first.sequence)
        self.assertGreater(sequence, 0)
        self.assertEqual(first.preview_count, 20)
        self.assertEqual(first.directions[:], [0, 0, 0])
        np.testing.assert_array_equal(first.preview, self.points)
        self.assertLessEqual(before, first.input_time_ns)
        self.assertLessEqual(first.input_time_ns, time.monotonic_ns())
        for _ in range(10):
            self.client.set_inputs([])
            self.client.set_inputs([(0, 0), (1, 1)])
        self.assertEqual(bytes(self.command()), bytes(first))
        self.client.set_preview(self.points.tolist())
        repeated = self.command()
        self.assertEqual(repeated.sequence, first.sequence + 1)
        self.assertEqual(repeated.reset_sequence, first.reset_sequence)
        self.assertEqual(repeated.preview_count, 20)
        np.testing.assert_array_equal(repeated.preview, self.points)
        self.client.set_preview(self.points[::-1])
        self.assertEqual(self.command().sequence, repeated.sequence + 1)
        np.testing.assert_array_equal(self.command().preview, self.points[::-1])
        self.client.set_inputs([(2, -1)])
        self.assertEqual(self.command().preview_count, 0)
        self.assertEqual(self.command().directions[:], [0, -1, 0])
        self.client.set_inputs([])
        self.assertEqual(self.command().directions[:], [0, 0, 0])

    def test_repeated_input_renews_key(self):
        self.client.set_inputs([(0, 1)])
        first = self.command()
        self.assertGreater(first.input_time_ns, 0)
        before = time.monotonic_ns()
        self.client.set_inputs([(0, 1)])
        renewed = self.command()
        self.assertEqual(renewed.sequence, first.sequence + 1)
        self.assertEqual(renewed.reset_sequence, first.reset_sequence)
        self.assertEqual(renewed.directions[:], [1, 0, 0])
        self.assertLessEqual(before, renewed.input_time_ns)
        self.assertLessEqual(renewed.input_time_ns, time.monotonic_ns())
        self.client.set_inputs([])
        released = self.command()
        self.assertEqual(released.sequence, renewed.sequence + 1)
        self.assertEqual(released.directions[:], [0, 0, 0])
        self.assertEqual(released.input_time_ns, 0)
        self.client.set_inputs([])
        self.assertEqual(bytes(self.command()), bytes(released))

    def test_blocked_lock_preserves_command(self):
        self.client.set_preview(self.points)
        before = self.command()
        with ThreadPoolExecutor(1) as executor:
            with self.peer_lock():
                pending = executor.submit(self.client.set_inputs, [(2, -1)])
                with self.assertRaisesRegex(TimeoutError, "共享内存"):
                    pending.result(timeout=2.)
        self.assertEqual(bytes(self.command()), bytes(before))
        self.client.set_inputs([])
        self.assertEqual(bytes(self.command()), bytes(before))
        self.client.set_inputs([(2, -1)])
        self.assertEqual(self.command().sequence, before.sequence + 1)

    def test_clear_and_reset(self):
        self.client.set_preview(self.points)
        self.client.clear_preview()
        self.assertEqual(self.command().preview_count, 0)
        self.client.set_inputs([(3, 1)])
        self.assertEqual(self.command().directions[:], [0, 0, 1])
        self.client.set_preview(self.points)
        before = self.command()
        self.client.reset()
        self.assertEqual(self.command().preview_count, 0)
        self.assertEqual(self.command().directions[:], [0, 0, 0])
        self.client.set_inputs([(0, 1)])
        self.assertEqual(self.command().directions[:], [1, 0, 0])
        self.client.set_preview(self.points)
        after = self.command()
        self.assertEqual(after.reset_sequence, before.reset_sequence + 1)
        self.assertEqual(after.sequence, before.sequence + 3)
        np.testing.assert_array_equal(after.preview, self.points)

    def test_delayed_input_after_reset(self):
        # 输入迭代期间发生复位，较早采样的方向不能在复位后重新生效。
        def delayed_key():
            self.client.reset()
            yield 2, 1

        self.client.set_preview(self.points)
        with self.assertRaisesRegex(ValueError, "更新的指令"):
            self.client.set_inputs(delayed_key())
        command = self.command()
        self.assertEqual(command.reset_sequence, 1)
        self.assertEqual(command.directions[:], [0, 0, 0])
        self.assertEqual(command.preview_count, 0)

    def test_invalid_preview_preserves_command(self):
        self.client.set_preview(self.points)
        before = bytes(self.command())
        invalid = [None, [], [[], [0]], np.zeros(60), np.zeros((19, 3)), np.zeros((21, 3)),
                   np.zeros((20, 4)), np.zeros((20, 3, 1)), self.points.T,
                   self.points.astype(str), self.points.astype(complex), self.points.astype(bool)]
        for axis, (lower, upper) in enumerate(config.TARGET_BOUNDS):
            for value in (np.nan, np.inf, -np.inf, np.nextafter(lower, -np.inf),
                          np.nextafter(upper, np.inf)):
                points = self.points.copy()
                points[-1, axis] = value
                invalid.append(points)
        for case, points in enumerate(invalid):
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.client.set_preview(points)
            self.assertEqual(bytes(self.command()), before)

    def test_snapshot_copy_and_lock(self):
        with self.assertRaises(RuntimeError):
            self.client.snapshot()
        with self.client._shared_lock(), self.assertRaises(BlockingIOError):
            fcntl.flock(self.peer._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        model, terrain, base = gd.make_model(), gd.make_terrain(), gd.make_base()
        state = gd.make_roll_locked_state([0.2, -0.1, 0.04], [0.1, 0.02, -0.03])
        frame = mpc.UiMpcSnapshot()
        frame.target[:] = [.5, .0092934, -.2, -.15]
        frame.limit_flags = sum(mpc.LIMIT_FLAGS)
        frame.server_time = time.monotonic()
        with gd.Context(1) as context:
            for row in frame.predicted_angle:
                state = context.roll_locked_forward_step(
                    model, 0.0, terrain, base, state, [0.0] * 3, 0.01, 1)
                row[:] = state.angle
                frame.prediction_count += 1
        payload = bytes(frame)
        start = mpc.UiMpcShared.snapshot.offset
        split = mpc.UiMpcSnapshot.predicted_angle.offset + ctypes.sizeof(ctypes.c_double) * 30
        with ThreadPoolExecutor(1) as executor:
            with self.peer_lock():
                self.peer.buf[start:start + split] = payload[:split]
                ctypes.c_int.from_buffer(self.peer.buf, mpc.UiMpcShared.ready.offset).value = 1
                pending = executor.submit(self.client.snapshot)
                with self.assertRaises(FutureTimeoutError):
                    pending.result(timeout=0.05)
                self.peer.buf[start + split:start + len(payload)] = payload[split:]
                ctypes.c_uint64.from_buffer(self.peer.buf, mpc.UiMpcShared.preview_sequence.offset).value = 2**58 + 23
            received = pending.result(timeout=2.0)
        with self.peer_lock():
            self.peer.buf[start:start + len(payload)] = bytes(mpc.UiMpcSnapshot())
        self.assertEqual(bytes(received), payload)
        observation = mpc.observation_from_snapshot(received)
        self.assertEqual(observation["prediction_count"], 20)
        self.assertEqual(observation["preview_sequence"], 2**58 + 23)
        self.assertEqual(observation["limit_flags"], sum(mpc.LIMIT_FLAGS))
        self.assertEqual(observation["target"], list(frame.target))
        self.assertEqual(observation["server_time"], frame.server_time)
        self.assertEqual(mpc.CppMpcController(self.client).last_info["sequence_id"], 2**58 + 23)
        np.testing.assert_array_equal(observation["predicted_angle"], frame.predicted_angle)
        self.assertEqual(mpc.observation_from_snapshot(self.client.snapshot())["predicted_angle"], [])

    def test_snapshot_error_preserves_message(self):
        snapshot = mpc.UiMpcSnapshot()
        snapshot.error = 1
        snapshot.message = "编码器角速度保护".encode("utf-8")
        with self.peer_lock():
            start = mpc.UiMpcShared.snapshot.offset
            self.peer.buf[start:start + ctypes.sizeof(snapshot)] = bytes(snapshot)
            ctypes.c_int.from_buffer(self.peer.buf, mpc.UiMpcShared.ready.offset).value = 1
        with self.assertRaisesRegex(RuntimeError, "编码器角速度保护"):
            self.client.snapshot()

    def test_limit_error_is_distinct(self):
        snapshot = mpc.UiMpcSnapshot()
        snapshot.message = "头部陀螺角速度保护".encode("utf-8")
        for code, kind in ((1, RuntimeError), (2, mpc.MpcLimitError), (3, mpc.MpcDeviceError),
                           (4, mpc.MpcNotAcquiredError), (5, mpc.MpcReleaseError), (99, RuntimeError)):
            snapshot.error = code
            with self.assertRaisesRegex(RuntimeError, "头部陀螺角速度保护") as result:
                mpc.observation_from_snapshot(snapshot)
            self.assertIs(type(result.exception), kind)

    def test_invalid_snapshot(self):
        snapshot = mpc.UiMpcSnapshot()
        for count in (-1, 21):
            snapshot.prediction_count = count
            with self.assertRaises(RuntimeError):
                mpc.observation_from_snapshot(snapshot)
        snapshot.prediction_count = 20
        snapshot.predicted_angle[-1][-1] = np.nan
        with self.assertRaises(RuntimeError):
            mpc.observation_from_snapshot(snapshot)


if __name__ == "__main__":
    unittest.main(verbosity=2)
