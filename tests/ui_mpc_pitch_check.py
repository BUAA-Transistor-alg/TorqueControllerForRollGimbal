"""校验 pitch 独立预览控制器生产移植：
1) Python 镜像参数/矩阵与冻结 cpp_params.json、原型逐项一致；
2) Python 镜像与 pitch-control 原型（冻结版）在外部 target + applied history 闭环、
   以及 future_directions / reference_preview 输入下逐拍一致；
3) 预测轨迹与模型前向一致；
4) protection、rate limit、external target、applied history 与非法参数行为；
5) 通过 build/pitch_controller_check --dump 做 C++ 与 Python 逐拍全字段对照。

运行：python3 tests/ui_mpc_pitch_check.py（需先构建 pitch_controller_check 目标）。
"""
import importlib.util
import json
import math
import subprocess
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "research" / "pitch" / "control"
PARAMS_PATH = CONTROL / "params_real.json"
CPP_PARAMS_PATH = CONTROL / "cpp_params.json"
sys.path.insert(0, str(CONTROL))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prod = load_module("pitch_production_mirror", ROOT / "python" / "visualization" / "pitch_controller.py")
proto_mod = load_module("pitch_prototype_reference", CONTROL / "pitch_controller.py")

DT = 0.01
LOW, HIGH = prod.TARGET_LOWER, prod.TARGET_UPPER


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def require_close(actual, expected, what, tolerance=1e-9):
    if not (abs(actual - expected) <= tolerance):
        raise RuntimeError(f"{what}: 实际={actual!r} 参考={expected!r} 差={abs(actual - expected):.3e}")


def clamp(value, lower, upper):
    return min(max(value, lower), upper)


def gravity_value(q):
    return (prod.GRAVITY_POLY[0] + prod.GRAVITY_POLY[1] * q) + prod.GRAVITY_POLY[2] * (q * q)


def friction_value(v):
    return (prod.FRICTION_COULOMB * math.tanh(v / max(prod.FRICTION_VELOCITY_SCALE, 1e-9))
            + prod.FRICTION_VISCOUS * v)


# ---------------------------------------------------------------- 1. 参数与冻结矩阵
def check_parameters():
    data = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    cpp = json.loads(CPP_PARAMS_PATH.read_text(encoding="utf-8"))
    model = cpp["params"]["model"]
    observer = cpp["params"]["observer"]
    control = cpp["params"]["control"]
    require_close(prod.INERTIA_EFF, data["mapping"]["J_eff"], "J_eff", 1e-15)
    model_pairs = [
        ("MASS_PITCH", "mass_pitch"), ("MODE_COUPLING", "mode_coupling"),
        ("MODE_STIFFNESS", "mode_stiffness"), ("MODE_DAMPING", "mode_damping"),
        ("MODE_FREQUENCY_HZ", "mode_frequency_hz"), ("MODE_DAMPING_RATIO", "mode_damping_ratio"),
        ("GRAVITY_OFFSET", "gravity_offset"), ("GRAVITY_SLOPE", "gravity_slope"),
        ("GRAVITY_REFERENCE", "gravity_reference"), ("GRAVITY_SLOPE_LINEAR", "gravity_slope_linear"),
        ("FRICTION_COULOMB", "friction_coulomb"), ("FRICTION_VISCOUS", "friction_viscous"),
        ("FRICTION_VELOCITY_SCALE", "friction_velocity_scale"),
        ("STATIC_FRICTION_LIMIT", "static_friction_limit"),
    ]
    for constant, key in model_pairs:
        require_close(getattr(prod, constant), model[key], f"model.{key}", 1e-15)
    for index in range(3):
        require_close(prod.GRAVITY_POLY[index], model["gravity_poly"][index],
                      f"gravity_poly[{index}]", 1e-15)
    observer_pairs = [
        ("OBSERVER_DT", "dt"), ("SIGMA_Q", "sigma_q"), ("SIGMA_V", "sigma_v"),
        ("PROCESS_Q", "process_q"), ("PROCESS_V", "process_v"),
        ("PROCESS_DELTA", "process_delta"), ("PROCESS_DELTADOT", "process_deltadot"),
        ("PROCESS_D", "process_d"),
    ]
    for constant, key in observer_pairs:
        require_close(getattr(prod, constant), observer[key], f"observer.{key}", 1e-15)
    require(prod.DELAY_STEPS == observer["delay_steps"], "delay_steps 不一致")
    require(prod.USE_VELOCITY_MEASUREMENT == observer["use_velocity_measurement"],
            "use_velocity_measurement 不一致")
    require(prod.STEADY_STATE_GAIN == observer["steady_state_gain"], "steady_state_gain 不一致")
    control_pairs = [
        ("Q_WEIGHT", "q_weight"), ("V_WEIGHT", "v_weight"), ("DELTA_WEIGHT", "delta_weight"),
        ("DELTADOT_WEIGHT", "deltadot_weight"), ("U_WEIGHT", "u_weight"),
        ("TERMINAL_SCALE", "terminal_scale"), ("TARGET_RATE", "target_rate"),
        ("TARGET_LOWER", "target_bounds"), ("TARGET_UPPER", "target_bounds"),
        ("FRICTION_FEEDFORWARD_GATE", "friction_feedforward_gate"),
        ("FRICTION_FEEDFORWARD_GATE_WIDTH", "friction_feedforward_gate_width"),
        ("INTEGRAL_ENGAGE", "integral_engage"), ("INTEGRAL_RELEASE", "integral_release"),
        ("INTEGRAL_VELOCITY", "integral_velocity"),
        ("INTEGRAL_VELOCITY_RELEASE", "integral_velocity_release"),
        ("INTEGRAL_GAIN", "integral_gain"), ("INTEGRAL_LIMIT", "integral_limit"),
        ("INTEGRAL_DECAY_TIME", "integral_decay_time"),
        ("TORQUE_LIMIT", "torque_limit"), ("TORQUE_RATE_LIMIT", "torque_rate_limit"),
        ("ANGULAR_VELOCITY_LIMIT", "angular_velocity_limit"),
        ("SOFT_VELOCITY_LIMIT", "soft_velocity_limit"),
        ("SOFT_VELOCITY_GAIN", "soft_velocity_gain"), ("LIMIT_MARGIN", "limit_margin"),
        ("LIMIT_GAIN", "limit_gain"), ("NOTCH_Q", "notch_q"), ("NOTCH_DEPTH_DB", "notch_depth_db"),
    ]
    for constant, key in control_pairs:
        expected = control[key]
        if key == "target_bounds":
            expected = expected[0] if constant == "TARGET_LOWER" else expected[1]
        require_close(getattr(prod, constant), expected, f"control.{key}", 1e-15)
    require(prod.HORIZON == control["horizon"], "horizon 不一致")
    require(prod.PREVIEW_HOLD_TICKS == control["preview_hold_ticks"], "preview_hold_ticks 不一致")
    require(prod.PREVIEW_MODE_NONE == (control["preview_mode"] == "none"), "preview_mode 不一致")
    require(prod.FRICTION_FEEDFORWARD == control["friction_feedforward"],
            "friction_feedforward 不一致")
    require(prod.FRICTION_FEEDBACK == control["friction_feedback"], "friction_feedback 不一致")
    require(prod.INTEGRAL_ENABLE == control["integral_enable"], "integral_enable 不一致")
    require(prod.INTEGRAL_TARGET_MOVING_RESET == control["integral_target_moving_reset"],
            "integral_target_moving_reset 不一致")
    require(prod.SOFT_LIMIT_ENABLE == control["soft_limit_enable"], "soft_limit_enable 不一致")
    require(prod.NOTCH_ENABLE == control["notch_enable"], "notch_enable 不一致")
    for index in range(2):
        require_close(prod.NOTCH_FREQUENCIES[index], control["notch_frequencies"][index],
                      f"notch_frequencies[{index}]", 0.0)
    require(prod.INTEGRAL_ENABLE is False, "冻结参数要求 integral_enable=false")
    # 最终现场设备冻结覆盖项（params_real/cpp_params 已同步）：delay=1、process_d=2e-5、rate_limit=8.0、积分/notch 关闭
    require(prod.DELAY_STEPS == 1, "最终冻结 delay_steps=1")
    require_close(prod.PROCESS_D, 2e-05, "最终冻结 process_d=2e-5", 1e-15)
    require_close(prod.TORQUE_RATE_LIMIT, 8.0, "最终冻结 torque_rate_limit=8.0", 1e-15)
    require_close(prod.Q_WEIGHT, 40.0, "最终冻结 q_weight=40", 1e-15)
    require_close(prod.V_WEIGHT, 0.25, "最终冻结 v_weight=0.25", 1e-15)
    require_close(prod.DELTA_WEIGHT, 400.0, "最终冻结 delta_weight=400", 1e-15)
    require_close(prod.DELTADOT_WEIGHT, 4.0, "最终冻结 deltadot_weight=4", 1e-15)
    require_close(prod.U_WEIGHT, 0.01, "最终冻结 u_weight=0.01", 1e-15)
    require(prod.NOTCH_ENABLE is False, "最终冻结 notch_enable=false")
    require(prod.PREVIEW_HOLD_TICKS == 2, "最终冻结 preview_hold_ticks=2")

    # 预计算矩阵：与 cpp_params.json 逐元素一致（KF_L 在 header/镜像中按 12 位有效数字冻结，允许 1e-8 舍入差）
    def compare_matrix(actual_rows, expected_rows, name, tolerance=1e-15):
        require(len(actual_rows) == len(expected_rows), f"{name} 行数不一致")
        for row_index, (actual_row, expected_row) in enumerate(zip(actual_rows, expected_rows)):
            require(len(actual_row) == len(expected_row), f"{name}[{row_index}] 列数不一致")
            for column_index, (actual, expected) in enumerate(zip(actual_row, expected_row)):
                require_close(float(actual), float(expected), f"{name}[{row_index}][{column_index}]",
                              tolerance)

    compare_matrix(prod.A_D4, cpp["matrices"]["A_d4_gp0"], "A_D4")
    compare_matrix([[value] for value in prod.B_D4], cpp["matrices"]["B_d4_gp0"], "B_D4")
    compare_matrix(prod.P_N, cpp["lqr"]["P_N"], "P_N")
    compare_matrix(prod.K_LIST, [entry[0] for entry in cpp["lqr"]["K_list"]], "K_LIST")
    compare_matrix(prod.G_LIST, [entry[0] for entry in cpp["lqr"]["G_list"]], "G_LIST")
    expected_final_kf_l = (
        (0.81160235217, 0.00026686291023),
        (66.715727558, 0.052756997169),
        (0.38382404764, 0.00043150646088),
        (2.8529357561, 0.010589927764),
        (13.684195948, 0.017319826801),
    )
    compare_matrix(prod.KF_L, expected_final_kf_l, "KF_L(header 冻结 12 位)", 0.0)
    compare_matrix(prod.KF_L, cpp["kf"]["L"], "KF_L(cpp_params 全精度)", 1e-8)
    compare_matrix([prod.Q_DIAG], [cpp["lqr"]["Q_diag"]], "Q_DIAG")
    require_close(prod.R_WEIGHT, cpp["lqr"]["R"], "R_WEIGHT", 1e-15)

    # 与原型实例的矩阵逐元素一致
    prototype = proto_mod.PitchPreviewController(params_path=str(PARAMS_PATH))
    require_close(prod.INERTIA_EFF, prototype.model.inertia_eff, "prototype J_eff", 1e-15)
    compare_matrix(prod.A_D4, prototype.A_d4, "A_D4(proto)")
    compare_matrix([[value] for value in prod.B_D4], prototype.B_d4, "B_D4(proto)")
    compare_matrix(prod.P_N, prototype.P_list[prod.HORIZON], "P_N(proto)")
    compare_matrix(prod.K_LIST, [entry[0] for entry in prototype.K_list], "K_LIST(proto)")
    compare_matrix(prod.G_LIST, [entry[0] for entry in prototype.G_list], "G_LIST(proto)")
    compare_matrix(prod.KF_L, prototype.L, "KF_L(proto 全精度)", 1e-8)
    print("1. 参数与预计算矩阵：与冻结 cpp_params.json、原型逐项一致（KF_L 为 header 12 位冻结值，全精度差 <1e-8）")


# ---------------------------------------------------------------- 2. Python 镜像 vs 原型逐拍
def compare_preview(actual, expected, what):
    require(len(actual) == len(expected), f"{what} 长度不一致")
    for index, (a, e) in enumerate(zip(actual, expected)):
        require_close(float(a), float(e), f"{what}[{index}]")


def check_predicted_trajectory(controller, result, history, dt):
    require(result.prediction_length == prod.HORIZON, "预测长度错误")
    require(len(result.predicted_pitch) == prod.HORIZON, "predicted_pitch 长度错误")
    require(len(result.predicted_torque) == prod.HORIZON, "predicted_torque 长度错误")
    expected_step1 = history[-1] if history else 0.0
    require_close(result.predicted_torque[0], expected_step1, "预测步 1 指令应为上拍实际指令")
    require_close(result.predicted_torque[1], result.torque, "预测步 2 指令应为当前输出")
    state = list(controller.x_hat)
    for index in range(prod.HORIZON):
        command = result.predicted_torque[index]
        require(abs(command) <= prod.TORQUE_LIMIT + 1e-9, "预测力矩超过限幅")
        state = controller._predict_mean(state, command, dt)
        require_close(state[0], result.predicted_pitch[index],
                      f"预测轨迹 step {index + 1}", 1e-12)
    for index in range(2, prod.HORIZON):
        require(abs(result.predicted_torque[index] - result.predicted_torque[index - 1])
                <= prod.TORQUE_RATE_LIMIT + 1e-9, "预测规划力矩不满足速率限制")


def check_mirror_vs_prototype_closed_loop():
    directions = ([0.0] * 5 + [1.0] * 18 + [0.0] * 7 + [-1.0] * 20 + [0.0] * 10
                  + [1.0] * 10 + [0.0] * 10)
    dt = DT
    mirror = prod.PitchController()
    prototype = proto_mod.PitchPreviewController(params_path=str(PARAMS_PATH))
    q0 = -0.2
    q_obs0 = q0 + 2e-4 * math.sin(0.0)
    v_obs0 = 0.0 + 0.04 * math.cos(0.0)
    target = clamp(q_obs0, LOW, HIGH)
    mirror.reset(q_obs0, v_obs0)
    prototype.reset([0.0, 0.0, q_obs0], [0.0, 0.0, v_obs0])
    plant = [q0, 0.0, 0.0, 0.0, 0.0]
    pipeline = deque([0.0])
    applied = 0.0
    history = []
    previous_torque = None
    initial_u_prev = gravity_value(q_obs0) + friction_value(v_obs0)
    max_diff = 0.0
    for k, direction in enumerate(directions):
        target = clamp(target + direction * prod.TARGET_RATE * dt, LOW, HIGH)
        if k == 34:
            target = -0.1
        q_obs = plant[0] + 2e-4 * math.sin(0.37 * k)
        v_obs = plant[1] + 0.04 * math.cos(0.53 * k)
        obs = {"obs_q": [0.0, 0.0, q_obs], "obs_v": [0.0, 0.0, v_obs], "target": target,
               "dt": dt, "applied_pitch_history": list(history)}
        pout = prototype.step(obs, [0.0, 0.0, direction])
        result = mirror.step(q_obs, v_obs, target, direction, dt, applied_pitch_history=list(history))
        require(not result.protection and not pout["info"]["protection"], f"步 {k} 触发保护")
        pairs = [
            ("torque", result.torque, pout["pitch_torque"]),
            ("torque/torque2", result.torque, pout["torque"][2]),
            ("torque/u_limited", result.torque, pout["info"]["u_limited"]),
            ("torque_raw", result.torque_raw, pout["info"]["u_raw"]),
            ("target", result.target, pout["info"]["target"]),
            ("target/target2", result.target, pout["target"][2]),
            ("d_hat", result.d_hat, pout["info"]["d_hat"]),
            ("d_hat/disturbance2", result.d_hat, pout["disturbance"][2]),
            ("q_pred", result.q_pred, pout["info"]["q_pred"]),
            ("v_pred", result.v_pred, pout["info"]["v_pred"]),
            ("mode_delta", result.mode_delta, pout["info"]["mode_delta"]),
            ("mode_deltadot", result.mode_deltadot, pout["info"]["mode_deltadot"]),
            ("integral", result.integral, pout["info"]["integral"]),
            ("e_act", result.e_act, pout["info"]["e_act"]),
            ("residual_q", result.observer_residual_q, pout["observer_residual"][2]),
            ("q_hat", result.q_hat, pout["x_hat"][0]),
            ("v_hat", result.v_hat, pout["x_hat"][1]),
        ]
        for name, actual, expected in pairs:
            diff = abs(actual - expected)
            max_diff = max(max_diff, diff)
            require_close(actual, expected, f"步 {k} {name}")
        require(result.target_moving == pout["info"]["target_moving"],
                f"步 {k} target_moving 不一致")
        require(result.external_target == pout["info"]["external_target"],
                f"步 {k} external_target 不一致")
        compare_preview(result.preview, pout["preview_reference"], f"步 {k} preview")
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(result.preview,
                                                               pout["preview_reference"])))
        expected_u_prev = previous_torque if previous_torque is not None else initial_u_prev
        require_close(result.u_prev_used, expected_u_prev, f"步 {k} u_prev_used")
        require(abs(result.torque - result.u_prev_used) <= prod.TORQUE_RATE_LIMIT + 1e-9,
                f"步 {k} 速率限制未生效")
        check_predicted_trajectory(mirror, result, history, dt)
        previous_torque = result.torque
        applied_prev = applied
        applied = 0.8 * applied_prev + 0.2 * result.torque
        history.append(applied)
        command = pipeline.popleft()
        pipeline.append(applied)
        disturbance = 0.06 + 0.02 * math.sin(0.05 * k) if k >= 10 else 0.0
        plant = mirror._predict_mean(plant, command + disturbance, dt)
    print(f"2. Python 镜像 vs 原型（闭环 {len(directions)} 步，含 applied history/外部 target/预测轨迹自洽）：最大差 {max_diff:.3e}")


def check_mirror_vs_prototype_preview_inputs():
    mirror = prod.PitchController()
    prototype = proto_mod.PitchPreviewController(params_path=str(PARAMS_PATH))
    mirror.reset(0.0, 0.0)
    prototype.reset([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    future_basic = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    future_negative = [-1.0, -1.0, -1.0, 0.0]
    reference = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.15, 0.15]
    clip_reference = [0.5, -0.5, 0.1]
    max_diff = 0.0
    for k in range(24):
        q = 0.02 * math.sin(0.21 * k)
        v = 0.05 * math.cos(0.33 * k)
        target = 0.0 if k < 12 else 0.01
        direction = 1.0 if k < 6 else (-1.0 if k < 12 else 0.0)
        obs = {"obs_q": [0.0, 0.0, q], "obs_v": [0.0, 0.0, v], "target": target, "dt": DT}
        future = None
        reference_input = None
        if k < 6:
            future = future_basic
        elif k < 12:
            future = future_negative
            reference_input = reference
        else:
            reference_input = clip_reference
        if future is not None:
            obs["future_directions"] = list(future)
        if reference_input is not None:
            obs["pitch_reference_preview"] = list(reference_input)
        pout = prototype.step(obs, [0.0, 0.0, direction])
        result = mirror.step(q, v, target, direction, DT,
                             future_directions=future,
                             pitch_reference_preview=reference_input)
        require(not result.protection and not pout["info"]["protection"], f"预览用例步 {k} 保护")
        for name, actual, expected in (
            ("torque", result.torque, pout["pitch_torque"]),
            ("torque_raw", result.torque_raw, pout["info"]["u_raw"]),
            ("d_hat", result.d_hat, pout["info"]["d_hat"]),
            ("q_pred", result.q_pred, pout["info"]["q_pred"]),
            ("v_pred", result.v_pred, pout["info"]["v_pred"]),
            ("target", result.target, pout["info"]["target"]),
        ):
            diff = abs(actual - expected)
            max_diff = max(max_diff, diff)
            require_close(actual, expected, f"预览用例步 {k} {name}")
        compare_preview(result.preview, pout["preview_reference"], f"预览用例步 {k} preview")
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(result.preview,
                                                               pout["preview_reference"])))
        require(result.target_moving == pout["info"]["target_moving"],
                f"预览用例步 {k} target_moving")
    print(f"3. Python 镜像 vs 原型（future_directions / reference_preview / 优先级与裁剪）：最大差 {max_diff:.3e}")


# ---------------------------------------------------------------- 4. 行为测试
def expect_value_error(action, what):
    try:
        action()
    except ValueError:
        return
    raise RuntimeError(f"非法参数未抛出 ValueError: {what}")


def check_protection():
    controller = prod.PitchController()
    controller.reset([0.1, -0.2, -0.1], [0.0, 0.0, 0.0], -0.1)
    normal = controller.step([0.1, -0.2, -0.1], [0.0, 0.0, 0.0], -0.1, 0.0, DT)
    require(not normal.protection, "正常速度不应保护")
    require(controller.step_count == 1, "步计数错误")
    saved_preview0 = normal.preview[0]
    saved_target = normal.target
    protected = controller.step([0.1, -0.2, -0.1], [8.5, 0.0, 0.0], -0.1, 0.0, DT)
    require(protected.protection, "非 pitch 轴 8.5 rad/s 应触发保护")
    require(protected.torque == 0.0 and protected.torque_raw == 0.0, "保护力矩应为零")
    require(protected.target == saved_target, "保护时目标应保持")
    require(protected.preview_length == prod.PREVIEW_LENGTH, "保护时应返回上一拍预览")
    require_close(protected.preview[0], saved_preview0, "保护时预览保持")
    require(protected.prediction_length == 0, "保护时预测长度应为零")
    require(len(protected.predicted_pitch) == 0 and len(protected.predicted_torque) == 0,
            "保护时预测应为空")
    require(controller.stopped, "保护应锁存")
    require(controller.step_count == 1, "保护不应推进步计数")
    latched = controller.step([0.1, -0.2, -0.1], [0.0, 0.0, 0.0], -0.3, 1.0, DT)
    require(latched.protection and latched.torque == 0.0, "保护锁存应保持零力矩")
    require(latched.target == saved_target, "锁存保护不应推进目标")
    require(controller.step_count == 1, "锁存保护不应推进步计数")
    controller.reset([0.1, -0.2, -0.1], [0.0, 0.0, 0.0], -0.1)
    require(not controller.stopped and controller.step_count == 0, "reset 应清除锁存与步计数")
    recovered = controller.step([0.1, -0.2, -0.1], [0.0, 0.0, 0.0], -0.1, 0.0, DT)
    require(not recovered.protection and recovered.torque != 0.0, "reset 后应恢复正常控制")

    # 阈值严格大于 8 rad/s，三轴与标量分别检查
    controller = prod.PitchController()
    controller.reset(0.0, 0.0)
    require(not controller.step([0.0, 0.0, 0.0], [8.0, 0.0, 0.0], 0.0, 0.0, DT).protection,
            "等于 8 rad/s 不应触发保护")
    controller.reset(0.0, 0.0)
    require(controller.step([0.0, 0.0, 0.0], [0.0, -8.0000001, 0.0], 0.0, 0.0, DT).protection,
            "小 yaw 轴超过 8 rad/s 应触发保护")
    controller.reset(0.0, 0.0)
    require(controller.step([0.0, 0.0, 0.0], [0.0, 0.0, 8.0000001], 0.0, 0.0, DT).protection,
            "pitch 轴超过 8 rad/s 应触发保护")
    controller.reset(0.0, 0.0)
    require(not controller.step(0.0, 8.0, 0.0, 0.0, DT).protection,
            "标量等于 8 rad/s 不应触发保护")
    controller.reset(0.0, 0.0)
    require(controller.step(0.0, 8.5, 0.0, 0.0, DT).protection, "标量超过 8 rad/s 应触发保护")

    # 首拍即保护：无上一拍预览
    controller = prod.PitchController()
    controller.reset(0.0, 0.0, 0.05)
    first_protection = controller.step(0.0, 9.0, 0.05, 0.0, DT)
    require(first_protection.protection and first_protection.preview_length == 0,
            "首拍超速保护应无历史预览")
    require(first_protection.target == 0.05 and first_protection.prediction_length == 0,
            "首拍保护目标/预测错误")


def check_external_target():
    controller = prod.PitchController()
    controller.reset(0.0, 0.0, 0.05)
    first = controller.step(0.0, 0.0, 0.05, 0.0, DT)
    require_close(first.target, 0.05, "reset target 生效")
    require(not first.target_moving, "首拍 target_moving 应为 False")
    require(all(abs(value - 0.05) <= 1e-12 for value in first.preview), "direction=0 预览应保持目标")
    moved = controller.step(0.0, 0.0, 0.08, 0.0, DT)
    require_close(moved.target, 0.08, "外部 target 采用")
    require(moved.target_moving, "target 变化应置 target_moving")
    held = controller.step(0.0, 0.0, 0.08, 0.0, DT)
    require(not held.target_moving, "target 不变应清 target_moving")
    clipped_upper = controller.step(0.0, 0.0, 1.0, 0.0, DT)
    require_close(clipped_upper.target, HIGH, "target 上界裁剪")
    require(clipped_upper.target_moving, "裁剪后目标变化应置 target_moving")
    clipped_lower = controller.step(0.0, 0.0, -1.0, 0.0, DT)
    require_close(clipped_lower.target, LOW, "target 下界裁剪")

    controller.reset(0.0, 0.0, 0.0)
    up = controller.step(0.0, 0.0, 0.0, 1.0, DT)
    require_close(up.target, 0.0, "direction 不应推进外部 target")
    require_close(up.preview[0], 0.03, "预览第 1 拍")
    require_close(up.preview[1], 0.06, "预览第 2 拍")
    require_close(up.preview[2], 0.06, "预览 hold=2 后方向为 0")
    require_close(up.preview[20], 0.06, "预览末端保持")
    down = controller.step(0.0, 0.0, 0.0, -1.0, DT)
    require_close(down.target, 0.0, "direction 不应推进外部 target")
    require_close(down.preview[0], -0.03, "负方向预览第 1 拍")
    require_close(down.preview[1], -0.06, "负方向预览第 2 拍")
    require_close(down.preview[2], -0.06, "负方向预览 hold 后为 0")
    still = controller.step(0.0, 0.0, 0.0, 0.0, DT)
    require(all(abs(value) <= 1e-12 for value in still.preview), "direction=0 预览恒定")

    controller.reset(0.0, 0.0, 1.0)
    clipped = controller.step(0.0, 0.0, HIGH, 0.0, DT)
    require_close(clipped.target, HIGH, "reset target 上界裁剪")
    require(not clipped.target_moving, "reset target 与首拍一致时 target_moving 为 False")
    controller.reset(0.0, 0.0, -1.0)
    clipped_low = controller.step(0.0, 0.0, LOW, 0.0, DT)
    require_close(clipped_low.target, LOW, "reset target 下界裁剪")
    require(not clipped_low.target_moving, "reset target 下界首拍 target_moving 为 False")
    controller.reset(1.0, 0.0)
    angle_clipped = controller.step(1.0, 0.0, HIGH, 0.0, DT)
    require_close(angle_clipped.target, HIGH, "reset angle 后 target 裁剪")
    require(not angle_clipped.target_moving, "reset 后首拍 target_moving 为 False")


def check_rate_limit_and_history():
    controller = prod.PitchController()
    controller.reset(0.0, 0.0)
    result = controller.step(0.0, 0.0, HIGH, 1.0, DT, applied_pitch_history=[0.0, 2.0])
    require_close(result.u_prev_used, prod.GRAVITY_POLY[0],
                  "第一步速率限制参考应为初始静态力矩")
    require_close(result.torque, result.torque_limited,
                  "rate_limit=8.0 时硬限幅后不应继续被速率限制", 1e-12)
    require(abs(result.torque - result.u_prev_used) > 1.2 + 1e-6,
            "新速率限幅 8.0 应允许超过旧 1.2 的指令变化")
    require(abs(result.torque - result.u_prev_used) <= prod.TORQUE_RATE_LIMIT + 1e-9,
            "applied 末元素不应参与速率限制")
    require_close(result.predicted_torque[0], 2.0, "预测步 1 应使用 applied 末元素")
    require_close(result.predicted_torque[1], result.torque, "预测步 2 应为当前输出")

    with_history = prod.PitchController()
    without_history = prod.PitchController()
    with_history.reset(0.0, 0.0)
    without_history.reset(0.0, 0.0)
    a = with_history.step(0.0, 0.0, 0.0, 0.0, DT, applied_pitch_history=[0.0, 2.0])
    b = without_history.step(0.0, 0.0, 0.0, 0.0, DT, applied_pitch_history=[0.0, 0.0])
    require(abs(a.q_pred - b.q_pred) > 1e-4, "Smith 应使用 applied 末元素预测")
    require(abs(a.torque - b.torque) > 1e-4, "applied 历史应影响输出")
    require_close(a.u_prev_used, b.u_prev_used, "历史不应影响 u_prev_used", 1e-12)
    require_close(a.predicted_torque[0], 2.0, "预测步 1 指令")
    require_close(b.predicted_torque[0], 0.0, "预测步 1 指令")

    controller_a = prod.PitchController()
    controller_b = prod.PitchController()
    controller_a.reset(0.0, 0.0)
    controller_b.reset(0.0, 0.0)
    controller_a.step(0.0, 0.0, 0.0, 0.0, DT, applied_pitch_history=[0.0, 0.0])
    controller_b.step(0.0, 0.0, 0.0, 0.0, DT, applied_pitch_history=[0.0, 0.0])
    a = controller_a.step(0.01, 0.2, 0.0, 0.0, DT, applied_pitch_history=[0.0, 0.5])
    b = controller_b.step(0.01, 0.2, 0.0, 0.0, DT, applied_pitch_history=[1.5, 0.5])
    require(abs(a.q_pred - b.q_pred) > 1e-5, "KF 应使用 history[-1-D]")
    require(abs(a.q_hat - b.q_hat) > 1e-6, "KF 新息应随 history[-2] 变化")
    require_close(a.predicted_torque[0], 0.5, "Smith 末元素一致")
    require_close(b.predicted_torque[0], 0.5, "Smith 末元素一致")
    require_close(a.u_prev_used, b.u_prev_used, "速率限制参考不受历史影响", 1e-12)

    # 内部历史回退：与显式回传全部历史逐拍一致；超过 8 拍只保留最近 8 拍
    internal_controller = prod.PitchController()
    applied_controller = prod.PitchController()
    internal_controller.reset(-0.1, 0.0)
    applied_controller.reset(-0.1, 0.0)
    outputs = []
    target = -0.1
    for k in range(16):
        direction = 1.0 if k < 10 else -1.0
        target = clamp(target + direction * prod.TARGET_RATE * DT, LOW, HIGH)
        q = -0.1 + 0.002 * k
        v = 0.1 * math.sin(0.3 * k)
        internal_result = internal_controller.step(q, v, target, direction, DT)
        applied_result = applied_controller.step(q, v, target, direction, DT,
                                                 applied_pitch_history=list(outputs))
        for name in ("torque", "torque_raw", "d_hat", "q_hat", "q_pred", "v_pred",
                     "u_prev_used", "target", "e_act"):
            require_close(getattr(internal_result, name), getattr(applied_result, name),
                          f"内部历史 step {k} {name}", 1e-12)
        if internal_result.preview != applied_result.preview:
            raise RuntimeError(f"内部历史 step {k} preview 不一致")
        if internal_result.predicted_pitch != applied_result.predicted_pitch:
            raise RuntimeError(f"内部历史 step {k} predicted_pitch 不一致")
        outputs.append(internal_result.torque)


def check_invalid_arguments():
    controller = prod.PitchController()
    controller.reset(0.0, 0.0)
    nan = float("nan")
    inf = float("inf")
    expect_value_error(lambda: controller.step(0.0, 0.0, 0.0, 0.0, 0.0), "dt=0")
    expect_value_error(lambda: controller.step(0.0, 0.0, 0.0, 0.0, -0.01), "dt<0")
    expect_value_error(lambda: controller.step(0.0, 0.0, 0.0, 0.0, nan), "dt=NaN")
    expect_value_error(lambda: controller.step(nan, 0.0, 0.0, 0.0, DT), "angle=NaN")
    expect_value_error(lambda: controller.step(0.0, inf, 0.0, 0.0, DT), "velocity=inf")
    expect_value_error(lambda: controller.step(0.0, 0.0, nan, 0.0, DT), "target=NaN")
    expect_value_error(lambda: controller.step(0.0, 0.0, 0.0, nan, DT), "direction=NaN")
    expect_value_error(
        lambda: controller.step(0.0, 0.0, 0.0, 0.0, DT, applied_pitch_history=[0.0, inf]),
        "history=inf")
    expect_value_error(
        lambda: controller.step(0.0, 0.0, 0.0, 0.0, DT, future_directions=[inf]),
        "future_directions=inf")
    expect_value_error(
        lambda: controller.step(0.0, 0.0, 0.0, 0.0, DT, pitch_reference_preview=[inf]),
        "reference_preview=inf")
    expect_value_error(lambda: controller.reset(nan, 0.0), "reset angle=NaN")
    expect_value_error(lambda: controller.reset(0.0, 0.0, nan), "reset target=NaN")


# ---------------------------------------------------------------- 5. C++/Python 逐拍全字段对照
def find_binary():
    for directory in ("build", "build-check", "build-new", "build-final", "build-release"):
        candidate = ROOT / directory / "pitch_controller_check"
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "未找到 build/pitch_controller_check，请先构建：cmake --build build --target pitch_controller_check -j2")


def check_cpp_python_dump():
    binary = find_binary()
    completed = subprocess.run([str(binary), "--dump"], capture_output=True, text=True, check=True)
    records = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    grouped = {}
    for record in records:
        scenario = record["scenario"]
        bucket = grouped.setdefault(scenario, {"input": [], "output": []})
        bucket[record["kind"]].append(record)
    require(set(grouped) == {"A", "B", "C"}, "dump 场景集合错误")
    max_diff = 0.0
    total_steps = 0
    for scenario in ("A", "B", "C"):
        inputs = grouped[scenario]["input"]
        outputs = grouped[scenario]["output"]
        require(len(inputs) == len(outputs) and len(inputs) > 0, f"场景 {scenario} 行数不匹配")
        controller = prod.PitchController()
        controller.reset(inputs[0]["q"], inputs[0]["v"])
        for index, (entry, expected) in enumerate(zip(inputs, outputs)):
            require(entry["step"] == index and expected["step"] == index,
                    f"场景 {scenario} step 顺序错误")
            result = controller.step(
                entry["q"], entry["v"], entry["target"], entry["direction"], entry["dt"],
                applied_pitch_history=entry["history"],
                future_directions=entry["future"],
                pitch_reference_preview=entry["reference"])
            for key, expected_value in expected.items():
                if key in ("kind", "scenario", "step"):
                    continue
                actual_value = getattr(result, key)
                if isinstance(expected_value, bool):
                    require(actual_value == expected_value,
                            f"场景 {scenario} step {index} {key}: 实际={actual_value!r} 期望={expected_value!r}")
                elif isinstance(expected_value, list):
                    actual_list = list(actual_value)
                    require(len(actual_list) == len(expected_value),
                            f"场景 {scenario} step {index} {key} 长度不一致")
                    for element, (a, e) in enumerate(zip(actual_list, expected_value)):
                        diff = abs(float(a) - float(e))
                        max_diff = max(max_diff, diff)
                        require_close(float(a), float(e),
                                      f"场景 {scenario} step {index} {key}[{element}]")
                else:
                    diff = abs(float(actual_value) - float(expected_value))
                    max_diff = max(max_diff, diff)
                    require_close(float(actual_value), float(expected_value),
                                  f"场景 {scenario} step {index} {key}")
            total_steps += 1
    print(f"5. C++ vs Python 镜像逐拍全字段对照（--dump，{total_steps} 步，场景 A/B/C）：最大差 {max_diff:.3e}")


def check_prediction_consistency_standalone():
    controller = prod.PitchController()
    controller.reset(-0.2, 0.0)
    target = -0.2
    history = []
    for k in range(30):
        direction = 1.0 if 4 <= k < 18 else 0.0
        target = clamp(target + direction * prod.TARGET_RATE * DT, LOW, HIGH)
        q = -0.2 + 0.004 * k
        v = 0.15 * math.sin(0.2 * k)
        result = controller.step(q, v, target, direction, DT, applied_pitch_history=list(history))
        require(not result.protection, f"预测自洽用例步 {k} 保护")
        check_predicted_trajectory(controller, result, history, DT)
        history.append(result.torque - 0.05)


def main():
    check_parameters()
    check_mirror_vs_prototype_closed_loop()
    check_mirror_vs_prototype_preview_inputs()
    check_prediction_consistency_standalone()
    check_protection()
    check_external_target()
    check_rate_limit_and_history()
    check_invalid_arguments()
    print("4. 行为检查：protection / rate limit / external target / applied history / 非法参数通过")
    check_cpp_python_dump()
    print("ui_mpc_pitch_check 全部通过")


if __name__ == "__main__":
    main()
