"""把多批 roll 锁定现场设备采集数据按分段合并成一个数据集。

每批数据由 collect_roll_locked_real.py 生成，分段的字段沿第 0 维拼接；
常数参数与配置字段要求各批一致，只保留一份。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# 每个分段都有条目的字段
SEGMENT_FIELDS = (
    "q", "qdot", "tau", "torque_readback", "server_time", "mcu_age", "imu_age",
    "locked_angle", "terrain", "base_yaw", "initial_angle", "initial_velocity",
)
# 全部批次必须一致的常数和配置字段
GLOBAL_FIELDS = (
    "dt", "points", "gravity", "mass", "com", "inertia", "joint_offsets", "damping",
    "version",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="合并 roll 锁定现场设备采集数据")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs="+")
    arguments = parser.parse_args()
    if not arguments.inputs:
        raise ValueError("至少需要一个输入文件")

    payloads = []
    for path in arguments.inputs:
        with np.load(path, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        for key in SEGMENT_FIELDS + GLOBAL_FIELDS:
            if key not in payload:
                raise ValueError(f"{path} 缺少字段 {key}")
        payloads.append((path, payload))

    first_path, first = payloads[0]
    points = int(first["points"])
    for path, payload in payloads[1:]:
        for key in GLOBAL_FIELDS:
            left = first[key]
            right = payload[key]
            if left.shape != right.shape or not np.array_equal(left, right):
                raise ValueError(f"{path} 的 {key} 与 {first_path} 不一致")
        for key in SEGMENT_FIELDS:
            if key in ("q", "qdot", "tau", "torque_readback"):
                if payload[key].shape[1:] != (points, 3):
                    raise ValueError(f"{path} 的 {key} 分段形状错误：{payload[key].shape}")
            elif key in ("server_time", "mcu_age", "imu_age"):
                if payload[key].shape[1:] != (points,):
                    raise ValueError(f"{path} 的 {key} 分段形状错误：{payload[key].shape}")

    merged = {}
    for key in SEGMENT_FIELDS:
        merged[key] = np.concatenate([payload[key] for _, payload in payloads], axis=0)
    for key in GLOBAL_FIELDS:
        merged[key] = first[key]

    # 输出字段顺序与采集脚本一致
    order = [
        "q", "qdot", "tau", "locked_angle", "terrain", "base_yaw", "initial_angle",
        "initial_velocity", "dt", "points", "gravity", "mass", "com", "inertia",
        "joint_offsets", "damping", "torque_readback", "server_time", "mcu_age",
        "imu_age", "version",
    ]
    ordered = {key: merged[key] for key in order}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arguments.output, **ordered)
    segments = ordered["q"].shape[0]
    print(f"已合并 {len(payloads)} 批数据到 {arguments.output}：{segments} 段 × {points} 点")
    for path, payload in payloads:
        print(f"  {path}: {payload['q'].shape[0]} 段，"
              f"坡度 [{payload['terrain'][:, 0].min():.4f}, {payload['terrain'][:, 0].max():.4f}] rad")
    print(f"总坡度范围 [{ordered['terrain'][:, 0].min():.4f}, "
          f"{ordered['terrain'][:, 0].max():.4f}] rad，"
          f"坡向数量 {len(np.unique(np.round(ordered['terrain'][:, 1], 2)))}")


if __name__ == "__main__":
    sys.exit(main())
