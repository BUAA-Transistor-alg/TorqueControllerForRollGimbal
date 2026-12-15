"""校验三自由度 MPC 的常数输入扰动接口与解序列读取（Python 绑定）。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import gimbal_dynamics as gd


def main() -> None:
    model = gd.make_model()
    weights = {
        "angle_weights": np.array([4.0, 3.0, 10.0]),
        "velocity_weights": np.array([0.08, 0.08, 0.15]),
        "torque_weights": np.array([0.02, 0.02, 0.01]),
        "torque_rate_weights": np.array([1.2, 1.2, 1.5]),
        "limit_weights": np.array([0.0, 200.0, 200.0]),
        "limit_lower": np.array([-np.pi, -1.0522, -0.4956]),
        "limit_upper": np.array([np.pi, 1.0046, 0.2680]),
        "limit_margin": np.full(3, 0.07),
    }
    limit = np.array([6.561, 2.0, 3.992])
    horizon = 6
    solver = gd.RollLockedMpcSolver(model, locked_angle=0.024, horizon=horizon, step=0.01,
                                    refinement=1, torque_limit=limit, max_iter=12,
                                    tolerance=1e-4, weights=weights)
    try:
        initial = gd.make_roll_locked_state([0.10, 0.02, -0.10], [0.0, 0.0, 0.0])
        terrain = gd.make_terrain(0.03, 1.0)
        base = gd.make_base(yaw=0.5)
        targets = np.tile(np.array([0.12, 0.03, -0.05]), (horizon, 1))
        torque0, info0 = solver.solve(initial, terrain, base, targets)
        solution0 = solver.solution()
        if solution0.shape != (horizon, 3) or not np.allclose(solution0[0], torque0,
                                                              atol=1e-12):
            raise RuntimeError("解序列与返回力矩不一致")
        if np.any(np.abs(torque0) > limit + 1e-9):
            raise RuntimeError("无扰动求解越界")

        solver.reset()
        torque_zero, info_zero = solver.solve(initial, terrain, base, targets,
                                              torque_offset=np.zeros(3))
        if not (np.allclose(torque_zero, torque0, atol=1e-12)
                and abs(info_zero["loss"] - info0["loss"]) <= 1e-12):
            raise RuntimeError("零扰动接口与无扰动路径不一致")

        solver.reset()
        offset = np.array([0.20, -0.10, 0.15])
        torque_offset, info_offset = solver.solve(initial, terrain, base, targets,
                                                  torque_offset=offset)
        solution_offset = solver.solution()
        if np.any(np.abs(torque_offset) > limit + 1e-9):
            raise RuntimeError("带扰动求解的施加力矩越界")
        if not (np.allclose(solution_offset[0], torque_offset, atol=1e-12)
                and np.isfinite(info_offset["loss"])):
            raise RuntimeError("带扰动解序列不合理")
        if not np.allclose(solution_offset + offset, solution0, atol=0.2):
            raise RuntimeError("带扰动有效力矩与无扰动解偏差过大")
        print("三自由度 MPC 扰动接口校验通过：零扰动等价、施加力矩限幅、解序列可读")
    finally:
        solver.close()


if __name__ == "__main__":
    main()

