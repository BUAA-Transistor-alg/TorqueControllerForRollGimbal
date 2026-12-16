"""现场设备 IPC 只读查看：用 Device 客户端读取各项数据并打印，不写入任何数据。

程序只调用 Device.update() 读取共享内存快照，不写力矩、不调用 reset、不读写文件。
打印四个关节角与角速度、回读力矩、坡度/坡向、底盘 yaw 与角速度/角加速度、
服务端时间与数据年龄，以及底盘线加速度。持续打印到 Ctrl+C 或 --samples 指定的次数，
结束时打印各轴角度、速度和力矩的最小/最大值，便于手动转动 pitch 测定实际范围。

用法：
    python3 python/read_device_state.py
    python3 python/read_device_state.py --period 0.2 --samples 50
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import math
import time

from device_ipc import Device

JOINT_NAMES = ("大 yaw", "roll", "小 yaw", "pitch")


def main() -> int:
    parser = argparse.ArgumentParser(description="现场设备 IPC 只读查看（不写任何数据）")
    parser.add_argument("--shm-name", default="/bcl_serial_comm")
    parser.add_argument("--sample-timeout", type=float, default=0.5)
    parser.add_argument("--period", type=float, default=0.1, help="打印间隔，秒")
    parser.add_argument("--samples", type=int, default=0, help="采样次数，0 表示持续打印")
    arguments = parser.parse_args()
    if arguments.period <= 0.0:
        raise ValueError("period 必须为正")
    if arguments.samples < 0:
        raise ValueError("samples 不能为负")
    if not arguments.sample_timeout > 0.0:
        raise ValueError("sample-timeout 必须为正")

    device = Device(arguments.shm_name, arguments.sample_timeout)
    angle_min = None
    angle_max = None
    velocity_min = None
    velocity_max = None
    torque_min = None
    torque_max = None
    count = 0
    try:
        print("只读查看：不写力矩、不写文件；Ctrl+C 结束并打印范围")
        deadline = time.monotonic()
        while True:
            frame = device.update()
            angle = [float(frame.angle[i]) for i in range(4)]
            velocity = [float(frame.velocity[i]) for i in range(4)]
            torque = [float(frame.torque[i]) for i in range(4)]
            if angle_min is None:
                angle_min = list(angle)
                angle_max = list(angle)
                velocity_min = list(velocity)
                velocity_max = list(velocity)
                torque_min = list(torque)
                torque_max = list(torque)
            else:
                for i in range(4):
                    angle_min[i] = min(angle_min[i], angle[i])
                    angle_max[i] = max(angle_max[i], angle[i])
                    velocity_min[i] = min(velocity_min[i], velocity[i])
                    velocity_max[i] = max(velocity_max[i], velocity[i])
                    torque_min[i] = min(torque_min[i], torque[i])
                    torque_max[i] = max(torque_max[i], torque[i])
            base_acceleration = [float(frame.base_acceleration[i]) for i in range(3)]
            print(f"[{count:5d}] server_time={float(frame.server_time):.6f} "
                  f"mcu_age={float(frame.mcu_age) * 1000:.2f}ms "
                  f"imu_age={float(frame.imu_age) * 1000:.2f}ms")
            print("        angle    " + " ".join(
                f"{JOINT_NAMES[i]}={angle[i]:+.4f}" for i in range(4)))
            print("        velocity " + " ".join(
                f"{JOINT_NAMES[i]}={velocity[i]:+.4f}" for i in range(4)))
            print("        torque   " + " ".join(
                f"{JOINT_NAMES[i]}={torque[i]:+.4f}" for i in range(4)))
            print(f"        slope_angle={float(frame.slope_angle):+.4f} "
                  f"slope_direction={float(frame.slope_direction):+.4f} "
                  f"base_yaw={float(frame.base_yaw):+.4f} "
                  f"base_yaw_rate={float(frame.base_yaw_rate):+.4f} "
                  f"base_yaw_acceleration={float(frame.base_yaw_acceleration):+.4f} "
                  f"base_acceleration=({base_acceleration[0]:+.3f}, "
                  f"{base_acceleration[1]:+.3f}, {base_acceleration[2]:+.3f})")
            count += 1
            if arguments.samples > 0 and count >= arguments.samples:
                break
            deadline += arguments.period
            delay = deadline - time.monotonic()
            if delay > 0.0:
                time.sleep(delay)
            else:
                deadline = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        device.close()

    if count > 0:
        print(f"\n采样 {count} 个，角度范围：")
        for i in range(4):
            print(f"  {JOINT_NAMES[i]}: [{angle_min[i]:+.4f}, {angle_max[i]:+.4f}] rad"
                  f" / [{math.degrees(angle_min[i]):+.2f}, "
                  f"{math.degrees(angle_max[i]):+.2f}] deg")
        print("速度范围：")
        for i in range(4):
            print(f"  {JOINT_NAMES[i]}: [{velocity_min[i]:+.4f}, "
                  f"{velocity_max[i]:+.4f}] rad/s")
        print("回读力矩范围：")
        for i in range(4):
            print(f"  {JOINT_NAMES[i]}: [{torque_min[i]:+.4f}, "
                  f"{torque_max[i]:+.4f}] N·m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
