"""roll 轴锁定三自由度模型的线性参数辨识。

方法：锁定 roll 角后，三轴上的力矩与 44 个原始空间惯性基参数严格线性。参数 p 由
4 个刚体各 10 个分量（质量、一阶矩 3 个分量、绕本体系原点的空间惯量 6 个分量，
顺序 xx、yy、zz、xy、xz、yz）与其后 4 个粘性阻尼组成；灵敏度基 Y 由
roll_locked_inertial_basis 在采样状态、锁定角、地形与底盘姿态处求值，满足 τ = Yᵀ p。
对全部采样点堆叠三个关节方程得到 A (3N, 44) 与 b (3N,)，最小二乘求 p；对 A 做 SVD，
取奇异值大于最大奇异值 rank_tolerance 倍的右奇异向量张成可辨识子空间 B，
可辨识坐标 z = Bᵀ p。不可辨识方向用参考模型限定：p_pinned = p_ref + B (z_fit - Bᵀ p_ref)。
由于参考模型的真值参数靠近伪惯量半正定锥边界，严格保持 z_fit 的投影往往不可行，
因此不强制精确保持可辨识坐标，改为把 p_pinned 投影到带正边距的伪惯量锥内，
返回严格物理可行的 56 维原始模型；可辨识坐标相对 z_fit 的偏差作为诊断量报告。

离散一致性：qdd 由 np.gradient(qdot, dt, axis=1) 得到，其中央差分对应相邻两拍力矩
在 [k-1, k+1] 上的平均，因此回归右端 b 取 (τ[k-1] + τ[k]) / 2；k=0 的 np.gradient
使用前向差分，对应 τ[0]；k=P-1 使用后向差分，对应 τ[P-2]。默认 24 段数据上用真值参数
代入回归方程，三种配对的残差 RMS 实测为：相邻平均 4.4e-4 N·m，三点加权
(τ[k-1] + 2τ[k] + τ[k+1]) / 4 为 1.0e-2 N·m，直接取 τ[k] 为 1.3e-2 N·m，因此采用相邻平均。

参数化：56 维原始参数的顺序与 identification/identify_physical.py 的 build_model 一致：
x[0:4] 四个刚体质量，x[4:16] 4×3 质心，x[16:40] 4×6 绕质心惯量（分量顺序
xx、yy、zz、xy、xz、yz），x[40:52] 4×3 关节安装偏置 o1..o4，x[52:56] 四个粘性阻尼；
重力单独取自 params.GRAVITY。

局限：灵敏度基只依赖几何（关节安装偏置）与锁定角，与惯性参数本身无关，因此几何必须
假定已知，默认取 python/params.py 的安装偏置；几何在回归矩阵、最终 raw 的偏移与合并
过程中保持一致。参考模型只限定不可辨识方向，其安装偏置不参与。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import gimbal_dynamics as gd
import identify_physical as ip
import param_basis as pb
import params

PARAMETER_DIM = 56
INERTIAL_DIM = pb.INERTIAL_DIMENSION
JOINT_DIM = 3
JOINT_NAMES = ("大 yaw", "小 yaw", "pitch")
OFFSET_SLICE = slice(40, 52)
REFINEMENT = 2
DEFAULT_RANK_TOLERANCE = 1.0e-8
# 伪惯量最小特征值的修复边距；真值参数的最小特征值只有 3e-5 量级，
# 该边距足以保证合并后的惯量严格正定，同时不显著改变可辨识坐标
PSEUDO_INERTIA_MARGIN = 1.0e-5
HORIZONS = (5, 10, 25, 50, 100)


def default_raw() -> np.ndarray:
    """由 python/params.py 拼成 56 维原始参数，作为默认几何模型与参考模型。"""
    return np.concatenate([
        np.asarray(params.MASSES, dtype=float),
        np.asarray(params.COM, dtype=float).reshape(-1),
        np.asarray(params.INERTIA, dtype=float).reshape(-1),
        np.asarray(params.JOINT_OFFSETS, dtype=float).reshape(-1),
        np.asarray(params.DAMPING, dtype=float),
    ])


def load_raw_model(path: Path) -> np.ndarray:
    """读取 npz（含 key model）或 npy 中的 56 维原始参数。"""
    loaded = np.load(path)
    if isinstance(loaded, np.ndarray):
        raw = np.asarray(loaded, dtype=float)
    else:
        if "model" not in loaded:
            raise ValueError(f"{path} 中缺少 model 字段")
        raw = np.asarray(loaded["model"], dtype=float)
        loaded.close()
    if raw.shape != (PARAMETER_DIM,):
        raise ValueError(f"{path} 的模型参数形状为 {raw.shape}，需要 ({PARAMETER_DIM},)")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{path} 的模型参数包含非有限值")
    return raw


def load_dataset(path: Path) -> dict:
    """读取并校验 roll 锁定数据集，返回状态、力矩、场景、初值与真值模型。"""
    with np.load(path) as data:
        required = ("q", "qdot", "tau", "locked_angle", "terrain", "base_yaw",
                    "initial_angle", "initial_velocity")
        for key in required:
            if key not in data:
                raise ValueError(f"{path} 中缺少字段 {key}")
        q = np.asarray(data["q"], dtype=float)
        qdot = np.asarray(data["qdot"], dtype=float)
        tau = np.asarray(data["tau"], dtype=float)
        if q.ndim != 3 or q.shape[2] != JOINT_DIM:
            raise ValueError(f"q 形状为 {q.shape}，需要 (segments, points, 3)")
        if qdot.shape != q.shape:
            raise ValueError(f"qdot 形状为 {qdot.shape}，与 q 不一致")
        if tau.shape != q.shape:
            raise ValueError(f"tau 形状为 {tau.shape}，与 q 不一致")
        segments, points = q.shape[0], q.shape[1]
        locked_angle = np.asarray(data["locked_angle"], dtype=float)
        if locked_angle.shape != (segments,):
            raise ValueError(f"locked_angle 形状为 {locked_angle.shape}，需要 ({segments},)")
        terrain = np.asarray(data["terrain"], dtype=float)
        if terrain.shape != (segments, 2):
            raise ValueError(f"terrain 形状为 {terrain.shape}，需要 ({segments}, 2)")
        base_yaw = np.asarray(data["base_yaw"], dtype=float)
        if base_yaw.shape != (segments,):
            raise ValueError(f"base_yaw 形状为 {base_yaw.shape}，需要 ({segments},)")
        initial_angle = np.asarray(data["initial_angle"], dtype=float)
        initial_velocity = np.asarray(data["initial_velocity"], dtype=float)
        if initial_angle.shape != (segments, JOINT_DIM):
            raise ValueError(f"initial_angle 形状为 {initial_angle.shape}，需要 "
                             f"({segments}, {JOINT_DIM})")
        if initial_velocity.shape != (segments, JOINT_DIM):
            raise ValueError(f"initial_velocity 形状为 {initial_velocity.shape}，需要 "
                             f"({segments}, {JOINT_DIM})")
        dt = float(data["dt"])
        if dt <= 0.0:
            raise ValueError(f"dt 必须为正，实际为 {dt}")
        if "points" in data and int(data["points"]) != points:
            raise ValueError(f"points 字段为 {int(data['points'])}，与数据点数 {points} 不一致")
        for key in ("mass", "com", "inertia", "joint_offsets", "damping", "gravity"):
            if key not in data:
                raise ValueError(f"{path} 中缺少真值字段 {key}")
        mass = np.asarray(data["mass"], dtype=float)
        com = np.asarray(data["com"], dtype=float)
        inertia = np.asarray(data["inertia"], dtype=float)
        joint_offsets = np.asarray(data["joint_offsets"], dtype=float)
        damping = np.asarray(data["damping"], dtype=float)
        gravity = float(data["gravity"])
    if mass.shape != (4,):
        raise ValueError(f"mass 形状为 {mass.shape}，需要 (4,)")
    if com.shape != (4, 3):
        raise ValueError(f"com 形状为 {com.shape}，需要 (4, 3)")
    if inertia.shape != (4, 6):
        raise ValueError(f"inertia 形状为 {inertia.shape}，需要 (4, 6)")
    if joint_offsets.shape != (4, 3):
        raise ValueError(f"joint_offsets 形状为 {joint_offsets.shape}，需要 (4, 3)")
    if damping.shape != (4,):
        raise ValueError(f"damping 形状为 {damping.shape}，需要 (4,)")
    for array in (q, qdot, tau, locked_angle, terrain, base_yaw, initial_angle,
                  initial_velocity):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{path} 的数据包含非有限值")
    if np.any(mass <= 0.0):
        raise ValueError("真值模型的质量必须为正")
    truth = np.concatenate([mass, com.reshape(-1), inertia.reshape(-1),
                            joint_offsets.reshape(-1), damping])
    return {
        "q": q,
        "qdot": qdot,
        "qdd": np.gradient(qdot, dt, axis=1),
        "tau": tau,
        "locked_angle": locked_angle,
        "terrain": terrain,
        "base_yaw": base_yaw,
        "initial_angle": initial_angle,
        "initial_velocity": initial_velocity,
        "dt": dt,
        "points": points,
        "gravity": gravity,
        "truth": truth,
    }


def consistent_torque(tau: np.ndarray) -> np.ndarray:
    """与 np.gradient 中央差分一致的回归右端力矩。

    内部点取相邻两拍力矩平均 (τ[k-1] + τ[k]) / 2；首点对应前向差分取 τ[0]，
    末点对应后向差分取 τ[P-2]。
    """
    torque = np.asarray(tau, dtype=float)
    result = np.empty_like(torque)
    result[:, 0] = torque[:, 0]
    if torque.shape[1] >= 2:
        result[:, 1:-1] = 0.5 * (torque[:, :-2] + torque[:, 1:-1])
        result[:, -1] = torque[:, -2]
    return result


def _pseudo_inertia(values: np.ndarray, body: int) -> np.ndarray:
    """由 (m, h, I_o) 构造第 body 个刚体的 4×4 伪惯量矩阵。"""
    mass = values[10 * body]
    h = values[10 * body + 1:10 * body + 4]
    spatial = np.array([[values[10 * body + 4], values[10 * body + 7],
                         values[10 * body + 8]],
                        [values[10 * body + 7], values[10 * body + 5],
                         values[10 * body + 9]],
                        [values[10 * body + 8], values[10 * body + 9],
                         values[10 * body + 6]]])
    sigma = 0.5 * np.trace(spatial) * np.eye(3) - spatial
    matrix = np.zeros((4, 4))
    matrix[:3, :3] = sigma
    matrix[:3, 3] = h
    matrix[3, :3] = h
    matrix[3, 3] = mass
    return matrix


def _write_pseudo_inertia(matrix: np.ndarray, body: int, values: np.ndarray) -> None:
    """把 4×4 伪惯量矩阵写回 44 维参数中第 body 个刚体的 10 个分量。"""
    mass = float(matrix[3, 3])
    h = matrix[:3, 3].copy()
    sigma = matrix[:3, :3]
    spatial = np.trace(sigma) * np.eye(3) - sigma
    values[10 * body] = mass
    values[10 * body + 1:10 * body + 4] = h
    values[10 * body + 4:10 * body + 7] = [spatial[0, 0], spatial[1, 1], spatial[2, 2]]
    values[10 * body + 7:10 * body + 10] = [spatial[0, 1], spatial[0, 2], spatial[1, 2]]


def repair_physical(values: np.ndarray, margin: float = PSEUDO_INERTIA_MARGIN) -> np.ndarray:
    """把 44 维参数投影到带正边距的伪惯量半正定锥，返回新的参数向量。"""
    if not margin > 0.0:
        raise ValueError(f"伪惯量边距必须为正，实际为 {margin}")
    result = np.array(values, dtype=float, copy=True)
    for body in range(4):
        matrix = _pseudo_inertia(values, body)
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = np.maximum(eigenvalues, margin)
        projected = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        _write_pseudo_inertia(projected, body, result)
    return result


def build_regressor(dataset: dict, geometry_raw: np.ndarray, context) -> tuple:
    """堆叠全部采样点的三轴回归方程，返回 (A, b, samples)。

    geometry_raw 只用于提供关节安装偏置；锁定角逐段读取数据；b 取与 np.gradient
    中央差分一致的相邻力矩平均。samples 每行是 (段号, 时刻)。
    """
    geometry_model = ip.build_model(np.asarray(geometry_raw, dtype=float))
    q = dataset["q"]
    qdot = dataset["qdot"]
    qdd = dataset["qdd"]
    target = consistent_torque(dataset["tau"])
    locked_angle = dataset["locked_angle"]
    segments, points = q.shape[0], q.shape[1]
    sample_count = segments * points
    matrix = np.empty((JOINT_DIM * sample_count, INERTIAL_DIM))
    values = np.empty(JOINT_DIM * sample_count)
    samples = np.empty((sample_count, 2), dtype=int)
    row = 0
    for segment in range(segments):
        terrain = gd.make_terrain(float(dataset["terrain"][segment, 0]),
                                  float(dataset["terrain"][segment, 1]))
        base = gd.make_base(yaw=float(dataset["base_yaw"][segment]))
        for step in range(points):
            state = gd.make_roll_locked_state(q[segment, step], qdot[segment, step])
            basis = np.asarray(context.roll_locked_inertial_basis(
                geometry_model, float(locked_angle[segment]), terrain, base, state,
                qdd[segment, step]), dtype=float)
            matrix[row:row + JOINT_DIM] = basis.T
            values[row:row + JOINT_DIM] = target[segment, step]
            samples[row // JOINT_DIM] = (segment, step)
            row += JOINT_DIM
    return matrix, values, samples


def identify(dataset: dict, geometry_raw: np.ndarray,
             reference_raw: np.ndarray | None = None,
             rank_tolerance: float = DEFAULT_RANK_TOLERANCE) -> dict:
    """线性最小二乘辨识并做物理修复，返回 56 维模型与诊断量。"""
    reference = default_raw() if reference_raw is None else np.asarray(reference_raw, dtype=float)
    if reference.shape != (PARAMETER_DIM,):
        raise ValueError(f"参考模型形状为 {reference.shape}，需要 ({PARAMETER_DIM},)")
    if not np.all(np.isfinite(reference)):
        raise ValueError("参考模型包含非有限值")
    geometry = np.asarray(geometry_raw, dtype=float)
    if geometry.shape != (PARAMETER_DIM,):
        raise ValueError(f"几何模型形状为 {geometry.shape}，需要 ({PARAMETER_DIM},)")
    with gd.Context(1) as context:
        matrix, values, samples = build_regressor(dataset, geometry, context)
    _, singular, right = np.linalg.svd(matrix, full_matrices=False)
    if not singular[0] > 0.0:
        raise RuntimeError("回归矩阵全零，无法辨识")
    rank = int(np.sum(singular > singular[0] * rank_tolerance))
    basis = right[:rank].T
    phi_fit, _, _, _ = np.linalg.lstsq(matrix, values, rcond=None)
    z_fit = basis.T @ phi_fit
    phi_ref = pb.inertial_from_raw(reference)
    pinned = phi_ref + basis @ (z_fit - basis.T @ phi_ref)
    repaired = repair_physical(pinned)
    raw = pb.raw_from_inertial(repaired, geometry[OFFSET_SLICE])
    identifiable = basis.T @ repaired
    scale = float(np.max(np.abs(z_fit)))
    if scale > 0.0:
        repair_deviation = float(np.max(np.abs(identifiable - z_fit)) / scale)
    else:
        repair_deviation = 0.0
    residual = matrix @ phi_fit - values
    residual_per_joint = np.sqrt(np.mean(residual.reshape(-1, JOINT_DIM) ** 2, axis=0))
    min_eigenvalue = min(float(np.linalg.eigvalsh(_pseudo_inertia(repaired, body))[0])
                         for body in range(4))
    return {
        "A": matrix,
        "b": values,
        "samples": samples,
        "raw": np.asarray(raw, dtype=float),
        "spatial": repaired,
        "pinned": pinned,
        "phi_fit": phi_fit,
        "identifiable": z_fit,
        "identifiable_final": identifiable,
        "basis": basis,
        "rank": rank,
        "singular_values": singular,
        "residual": residual,
        "residual_per_joint": residual_per_joint,
        "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
        "repair_deviation": repair_deviation,
        "min_eigenvalue": min_eigenvalue,
        "reference": reference,
        "geometry": geometry,
    }


def validate_open_loop(dataset: dict, raw: np.ndarray, context,
                       max_segments: int | None = None) -> dict:
    """用记录的力矩与初值逐段开环回放，统计整段误差与分 horizon 误差。

    只使用前 max_segments 段（None 表示全部段）；位置误差按 horizon 截断统计，
    与 eval_openloop.py 的 horizon RMSE 含义一致。
    """
    model = ip.build_model(np.asarray(raw, dtype=float))
    q = dataset["q"]
    qdot = dataset["qdot"]
    tau = dataset["tau"]
    locked_angle = dataset["locked_angle"]
    dt = dataset["dt"]
    segments = q.shape[0] if max_segments is None else min(int(max_segments), q.shape[0])
    if segments <= 0:
        raise ValueError("max_segments 必须为正")
    points = q.shape[1]
    predicted_q = np.zeros((segments, points, JOINT_DIM))
    predicted_v = np.zeros((segments, points, JOINT_DIM))
    for segment in range(segments):
        terrain = gd.make_terrain(float(dataset["terrain"][segment, 0]),
                                  float(dataset["terrain"][segment, 1]))
        base = gd.make_base(yaw=float(dataset["base_yaw"][segment]))
        state = gd.make_roll_locked_state(dataset["initial_angle"][segment],
                                          dataset["initial_velocity"][segment])
        predicted_q[segment, 0] = state.angle
        predicted_v[segment, 0] = state.velocity
        for step in range(points - 1):
            state = context.roll_locked_forward_step(
                model, float(locked_angle[segment]), terrain, base, state,
                tau[segment, step], dt, REFINEMENT)
            predicted_q[segment, step + 1] = state.angle
            predicted_v[segment, step + 1] = state.velocity
    position_error = predicted_q - q[:segments]
    velocity_error = predicted_v - qdot[:segments]
    position_rmse = np.sqrt(np.mean(position_error ** 2, axis=(1, 2)))
    velocity_rmse = np.sqrt(np.mean(velocity_error ** 2, axis=(1, 2)))
    max_position_error = np.max(np.abs(position_error), axis=(1, 2))
    horizon_rmse = {}
    horizon_max = {}
    for horizon in HORIZONS:
        count = min(int(horizon), points)
        horizon_rmse[horizon] = float(np.sqrt(np.mean(position_error[:, :count] ** 2)))
        horizon_max[horizon] = float(np.max(np.abs(position_error[:, :count])))
    return {
        "segments": segments,
        "position_rmse": position_rmse,
        "velocity_rmse": velocity_rmse,
        "max_position_error": max_position_error,
        "position_rmse_mean": float(np.mean(position_rmse)),
        "velocity_rmse_mean": float(np.mean(velocity_rmse)),
        "max_position_error_max": float(np.max(max_position_error)),
        "horizon_rmse": horizon_rmse,
        "horizon_max": horizon_max,
    }


def save_result(path: Path, result: dict, metrics: dict) -> None:
    """保存辨识模型、可辨识子空间、残差、物理修复诊断与开环指标。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        model=result["raw"],
        spatial=result["spatial"],
        pinned=result["pinned"],
        identifiable=result["identifiable"],
        identifiable_final=result["identifiable_final"],
        basis=result["basis"],
        rank=result["rank"],
        singular_values=result["singular_values"],
        residual_per_joint=result["residual_per_joint"],
        residual_rms=result["residual_rms"],
        repair_deviation=result["repair_deviation"],
        min_eigenvalue=result["min_eigenvalue"],
        reference=result["reference"],
        geometry=result["geometry"],
        open_loop_segments=metrics["segments"],
        open_loop_position_rmse=metrics["position_rmse"],
        open_loop_velocity_rmse=metrics["velocity_rmse"],
        open_loop_max_position_error=metrics["max_position_error"],
        open_loop_position_rmse_mean=metrics["position_rmse_mean"],
        open_loop_velocity_rmse_mean=metrics["velocity_rmse_mean"],
        open_loop_max_position_error_max=metrics["max_position_error_max"],
        open_loop_horizons=np.asarray(HORIZONS),
        open_loop_horizon_rmse=np.asarray([metrics["horizon_rmse"][h] for h in HORIZONS]),
        open_loop_horizon_max=np.asarray([metrics["horizon_max"][h] for h in HORIZONS]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="roll 锁定三自由度模型参数辨识")
    parser.add_argument("--data", type=Path, default=Path("data/roll_locked_data.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/roll_locked_model.npz"))
    parser.add_argument("--geometry", type=Path, default=None,
                        help="含 model 字段的 npz 或 npy，提供关节安装偏置")
    parser.add_argument("--reference", type=Path, default=None,
                        help="含 model 字段的 npz 或 npy，用于限定不可辨识方向")
    parser.add_argument("--max-segments", type=int, default=None,
                        help="开环回放使用的段数上限")
    parser.add_argument("--rank-tolerance", type=float, default=DEFAULT_RANK_TOLERANCE)
    arguments = parser.parse_args()

    dataset = load_dataset(arguments.data)
    geometry = default_raw() if arguments.geometry is None else load_raw_model(arguments.geometry)
    reference = (default_raw() if arguments.reference is None
                 else load_raw_model(arguments.reference))
    print(f"数据 {arguments.data}：{dataset['q'].shape[0]} 段 × {dataset['points']} 点")
    result = identify(dataset, geometry, reference, arguments.rank_tolerance)
    with gd.Context(1) as context:
        metrics = validate_open_loop(dataset, result["raw"], context,
                                     arguments.max_segments)

    singular = result["singular_values"]
    print(f"可辨识维数 {result['rank']} / {INERTIAL_DIM}，奇异值相对阈值 "
          f"{arguments.rank_tolerance:.1e}")
    print(f"最大奇异值 {singular[0]:.4e}，第 {result['rank']} 个 "
          f"{singular[result['rank'] - 1]:.4e}，零空间最大 {singular[result['rank']]:.4e}")
    print("奇异值谱前 6 个 " + np.array2string(singular[:6], precision=4))
    print("每关节回归 RMS 残差（N·m）：" + "，".join(
        f"{JOINT_NAMES[joint]} {result['residual_per_joint'][joint]:.4e}"
        for joint in range(JOINT_DIM)))
    print(f"物理修复后的可辨识坐标偏差 {result['repair_deviation']:.4e}，"
          f"最小伪惯量特征值 {result['min_eigenvalue']:.4e}")
    print(f"开环回放使用 {metrics['segments']} 段；分 horizon 位置 RMSE：")
    for horizon in HORIZONS:
        print(f"  {horizon:3d} 步 RMSE {metrics['horizon_rmse'][horizon]:.4e} rad，"
              f"最大误差 {metrics['horizon_max'][horizon]:.4e} rad")
    print(f"整段位置 RMSE 均值 {metrics['position_rmse_mean']:.4e} rad，"
          f"最大位置误差 {metrics['max_position_error_max']:.4e} rad（仅供参照）")
    save_result(arguments.output, result, metrics)
    print(f"已保存辨识结果到 {arguments.output}")


if __name__ == "__main__":
    main()
