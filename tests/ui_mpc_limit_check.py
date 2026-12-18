"""离线检查参数、界面和设备缺席时的独立服务，只访问本测试指定的空设备名称。"""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "visualization"))

from ui import Viewer, _run_viewer, parse_args
from cpp_mpc import (CppMpcService, MpcDeviceError, MpcNotAcquiredError, MpcReleaseError,
                     UiMpcConfig, _SharedMpcTransport, _config_struct)
from device_ipc import TcrgDeviceObservation, TcrgMotorFeedback
import gimbal_dynamics as gd

ABSENT_DEVICE = "/tcrg_ui_mpc_limit_check_absent"


class LimitOptionCheck(unittest.TestCase):
    def test_device_mpc_opt_in(self):
        device = ["--device", "--mode", "mpc"]
        self.assertFalse(parse_args(device).no_exit_on_limit)
        self.assertTrue(parse_args(device + ["--no-exit-on-limit"]).no_exit_on_limit)
        direct = parse_args(device + ["--direct", "--steps", "10", "--no-exit-on-limit"])
        self.assertTrue(direct.no_exit_on_limit)
        self.assertEqual(direct.steps, 10)

    def test_session_config(self):
        self.assertEqual(_config_struct().no_exit_on_limit, 0)
        for enabled in (True, False):
            client = _SharedMpcTransport(no_exit_on_limit=enabled)
            self.addCleanup(client.close)
            boot = UiMpcConfig.from_buffer_copy(bytes(client._config))
            self.assertEqual(boot.no_exit_on_limit, int(enabled))
            self.assertEqual(boot.angular_velocity_limit, 8.)
            self.assertEqual(list(boot.torque_limit), [6.561, 2., 3.992])
        with self.assertRaises(TypeError):
            _config_struct(no_exit_on_limit="false")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--device", "--mode", "mpc", "--no-exit"])

    def test_wrong_mode(self):
        for args in ([], ["--mode", "mpc"], ["--device"], ["--device", "--mode", "pid"],
                     ["--device", "--mode", "rl"], ["--device", "--mode", "torque"]):
            error = io.StringIO()
            with self.subTest(args=args), redirect_stderr(error), self.assertRaises(SystemExit) as exc:
                parse_args(args + ["--no-exit-on-limit"])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("仅适用于 --device --mode mpc", error.getvalue())

    def test_unavailable_device_remains_read_only(self):
        with self.assertRaises(MpcNotAcquiredError) as failure:
            CppMpcService(gd.make_model(), no_exit_on_limit=True, device_shm=ABSENT_DEVICE)
        self.assertIn("IPC 读取失败", str(failure.exception))
        output = io.StringIO()
        with redirect_stderr(output):
            viewer = Viewer(direct=True, mode="mpc", no_exit_on_limit=True,
                            initial_device_error=failure.exception, device_shm=ABSENT_DEVICE)
            self.addCleanup(viewer.close)
            self.assertIsNone(viewer.env)
            self.assertEqual(viewer.exit_code, 7)
            self.assertIn("NOT ACQUIRED", viewer.monitor_label)
            arguments = parse_args(["--device", "--mode", "mpc", "--no-exit-on-limit", "--direct",
                                    "--steps", "12", "--torque", "1", "--lock-roll"])
            result = io.StringIO()
            with redirect_stdout(result):
                _run_viewer(viewer, arguments)
            self.assertIn("NO VALID FEEDBACK", result.getvalue())
            self.assertIn("NOT ACQUIRED", result.getvalue())
            self.assertFalse(viewer.pressed)
            self.assertIsNone(viewer.observation)
            self.assertIsNotNone(viewer.feedback_error)
            self.assertFalse(viewer.controllers)
            self.assertEqual(output.getvalue().count("等待有效反馈"), 1)
            self.assertNotIn("已确认交还", output.getvalue())
            frame = TcrgDeviceObservation()
            motor = TcrgMotorFeedback()
            frame.angle[1] = .0092934
            motor.angle[1], motor.roll_torque_mode = .024, 1
            viewer._update_monitor(frame, motor)
            viewer.update_visuals()
            self.assertIsNone(viewer.feedback_error)
            self.assertIn("继续只读观测", output.getvalue())
            self.assertIsNotNone(viewer.monitor)
            viewer.step()
            self.assertIsNone(viewer.observation)
            self.assertEqual(output.getvalue().count("等待有效反馈"), 2)

    def test_unconfirmed_release_stays_visible(self):
        output = io.StringIO()
        with redirect_stderr(output):
            viewer = Viewer(direct=True, mode="mpc", no_exit_on_limit=True,
                            initial_device_error=MpcReleaseError("控制权已切换"), device_shm=ABSENT_DEVICE)
            self.addCleanup(viewer.close)
            viewer.step()
        self.assertEqual(viewer.exit_code, 9)
        self.assertIn("HANDOVER UNCONFIRMED", viewer.monitor_label)
        self.assertIn("交还未确认", output.getvalue())
        self.assertNotIn("已确认交还", output.getvalue())
        viewer.monitor.close()
        with self.assertRaisesRegex(RuntimeError, "Device 已关闭"):
            viewer.step()

    def test_read_only_roll_warnings(self):
        viewer = Viewer(direct=True, mode="mpc")
        self.addCleanup(viewer.close)
        frame = TcrgDeviceObservation()
        motor = TcrgMotorFeedback()
        frame.angle[1] = .0092934
        motor.angle[1] = .024
        motor.roll_torque_mode = 1
        viewer._update_monitor(frame, motor)
        self.assertFalse(viewer.observation["roll_warning"])
        self.assertFalse(viewer.monitor_roll_warnings)
        error = io.StringIO()
        with redirect_stderr(error):
            motor.angle[1] = .031
            motor.head_pitch_rate = -9.875
            viewer._update_monitor(frame, motor)
            self.assertTrue(viewer.observation["roll_warning"])
            self.assertEqual(viewer.monitor_roll_warnings, {"编码器角度"})
            motor.roll_torque_mode = 0
            motor.roll_command, frame.torque[1] = .1, -.2
            motor.velocity[1] = 8.001
            for _ in range(3):
                frame.server_time += .02
                viewer._update_monitor(frame, motor)
        self.assertEqual(error.getvalue().count("只读观测期间 roll 异常"), 2)
        self.assertIn("+0.031000 rad", error.getvalue())
        self.assertIn("回读=-0.2 N·m", error.getvalue())
        self.assertEqual(len(viewer.monitor_roll_warnings), 5)
        self.assertEqual(viewer.observation["server_time"], frame.server_time)
        motor.angle[1], motor.roll_torque_mode = .024, 1
        motor.roll_command = frame.torque[1] = motor.velocity[1] = motor.head_pitch_rate = 0.
        viewer._update_monitor(frame, motor)
        self.assertFalse(viewer.observation["roll_warning"])
        self.assertNotIn("target", viewer.observation)
        self.assertEqual(viewer.peak_head_rate, 9.875)

    def test_simulation_keeps_roll_locked(self):
        viewer = Viewer(direct=True, mode="mpc")
        self.addCleanup(viewer.close)
        viewer.pressed.add(ord("3"))
        viewer.step()
        self.assertIsNone(viewer.monitor)
        with self.assertRaises(MpcDeviceError):
            viewer._observe_after_device_error(MpcDeviceError("反馈过期"))
        self.assertTrue(viewer.roll_locked)
        self.assertEqual(viewer.inputs(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
