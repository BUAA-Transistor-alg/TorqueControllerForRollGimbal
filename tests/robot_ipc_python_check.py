"""实车 IPC 绑定的倾斜与 yaw 滤波配置接口校验。

不需要串口通信服务端：只检查句柄创建、配置接口的参数校验与关闭幂等。

运行：python3 tests/robot_ipc_python_check.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from robot_ipc import Robot


def expect_runtime_error(action, message: str) -> None:
    try:
        action()
    except RuntimeError:
        return
    raise AssertionError(message)


def main() -> None:
    robot = Robot("/tcrg_robot_ipc_python_check", sample_timeout=0.05)
    robot.set_tilt_time_constant(0.4)
    robot.set_yaw_time_constant(0.2)
    robot.set_roll_lock(-0.2)
    robot.clear_roll_lock()
    expect_runtime_error(lambda: robot.set_tilt_time_constant(0.0),
                         "倾斜时间常数 0 没有被拒绝")
    expect_runtime_error(lambda: robot.set_tilt_time_constant(-1.0),
                         "负倾斜时间常数没有被拒绝")
    expect_runtime_error(lambda: robot.set_tilt_time_constant(math.nan),
                         "非有限的倾斜时间常数没有被拒绝")
    expect_runtime_error(lambda: robot.set_yaw_time_constant(0.0),
                         "yaw 时间常数 0 没有被拒绝")
    expect_runtime_error(lambda: robot.set_yaw_time_constant(-1.0),
                         "负 yaw 时间常数没有被拒绝")
    expect_runtime_error(lambda: robot.set_yaw_time_constant(math.nan),
                         "非有限的 yaw 时间常数没有被拒绝")
    expect_runtime_error(lambda: robot.set_roll_lock(math.nan),
                         "非有限的固定 roll 角没有被拒绝")
    robot.close()
    robot.close()
    print("实车 IPC 倾斜与 yaw 滤波配置接口校验通过")


if __name__ == "__main__":
    main()
