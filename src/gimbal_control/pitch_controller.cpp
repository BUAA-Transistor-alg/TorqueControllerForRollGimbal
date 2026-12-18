#include "gimbal_control/pitch_controller.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tcrg::pitch {

namespace {

constexpr double kPi = 3.14159265358979323846;

double clamp_value(double value, double lower, double upper) {
    return std::min(std::max(value, lower), upper);
}

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string("PitchController: ") + name + " 必须为有限值");
    }
}

double max_abs3(const double values[3]) {
    return std::max(std::fabs(values[0]), std::max(std::fabs(values[1]), std::fabs(values[2])));
}

}  // namespace

// ---------------------------------------------------------------- 构造与复位

PitchController::PitchController() {
    if (params::kNotchEnable) {
        const double fs = 1.0 / params::kObserverDt;
        for (int index = 0; index < params::kNotchCount; ++index) {
            notches_[index].configure(params::kNotchFrequencies[index], params::kNotchQ, fs,
                                      params::kNotchDepthDb);
        }
    }
    reset_impl(0.0, 0.0, 0.0);
}

void PitchController::reset(const double angle3[3], const double velocity3[3]) {
    require_finite(angle3[2], "angle3[2]");
    require_finite(velocity3[2], "velocity3[2]");
    reset_impl(angle3[2], velocity3[2], angle3[2]);
}

void PitchController::reset(const double angle3[3], const double velocity3[3], double target_pitch) {
    require_finite(angle3[2], "angle3[2]");
    require_finite(velocity3[2], "velocity3[2]");
    require_finite(target_pitch, "target_pitch");
    reset_impl(angle3[2], velocity3[2], target_pitch);
}

void PitchController::reset(const std::array<double, 3>& angle3,
                            const std::array<double, 3>& velocity3) {
    reset(angle3[2], velocity3[2], angle3[2]);
}

void PitchController::reset(const std::array<double, 3>& angle3,
                            const std::array<double, 3>& velocity3, double target_pitch) {
    reset(angle3[2], velocity3[2], target_pitch);
}

void PitchController::reset(double angle_pitch, double velocity_pitch) {
    reset(angle_pitch, velocity_pitch, angle_pitch);
}

void PitchController::reset(double angle_pitch, double velocity_pitch, double target_pitch) {
    require_finite(angle_pitch, "angle_pitch");
    require_finite(velocity_pitch, "velocity_pitch");
    require_finite(target_pitch, "target_pitch");
    reset_impl(angle_pitch, velocity_pitch, target_pitch);
}

void PitchController::reset_impl(double angle_pitch, double velocity_pitch, double target_pitch) {
    const double lower = params::kTargetLower;
    const double upper = params::kTargetUpper;
    const double q0 = clamp_value(angle_pitch, lower, upper);
    target_ = clamp_value(target_pitch, lower, upper);
    previous_target_ = target_;
    have_previous_target_ = false;
    x_hat_[0] = q0;
    x_hat_[1] = velocity_pitch;
    x_hat_[2] = 0.0;
    x_hat_[3] = 0.0;
    x_hat_[4] = 0.0;
    have_previous_ = false;
    integral_ = 0.0;
    u_prev_ = gravity(q0) + friction(velocity_pitch);
    for (int index = 0; index < params::kAppliedHistoryCapacity; ++index) {
        u_history_[index] = 0.0;
    }
    u_history_len_ = 0;
    stopped_ = false;
    step_count_ = 0;
    for (int index = 0; index < params::kPreviewLength; ++index) {
        last_preview_[index] = 0.0;
    }
    last_preview_len_ = 0;
    for (int index = 0; index < params::kNotchCount; ++index) {
        notches_[index].reset();
    }
}

// ---------------------------------------------------------------- 模型辅助

double PitchController::gravity(double q) const {
    return (params::kGravityPoly0 + params::kGravityPoly1 * q) + params::kGravityPoly2 * (q * q);
}

double PitchController::friction(double v) const {
    return params::kFrictionCoulomb * std::tanh(v / std::max(params::kFrictionVelocityScale, 1e-9)) +
           params::kFrictionViscous * v;
}

double PitchController::friction_feedforward(double v) const {
    if (!params::kFrictionFeedforward) {
        return 0.0;
    }
    // 前馈只补偿库仑项（tanh 平滑）；粘性 D*v 保留在 LQR/A 矩阵与 KF 均值预测中
    double value =
        params::kFrictionCoulomb * std::tanh(v / std::max(params::kFrictionVelocityScale, 1e-6));
    if (params::kFrictionFeedforwardGate > 0.0) {
        const double gate =
            0.5 * (1.0 + std::tanh((std::fabs(v) - params::kFrictionFeedforwardGate) /
                                   std::max(params::kFrictionFeedforwardGateWidth, 1e-6)));
        value *= gate;
    }
    return value;
}

void PitchController::mean_derivative(const double x[5], double u, double out[5]) const {
    const double q = x[0];
    const double v = x[1];
    const double delta = x[2];
    const double deltadot = x[3];
    const double d = x[4];
    const double j = params::kInertiaEff;
    const double c = params::kModeCoupling;
    const double g = gravity(q);
    const double ffr = friction(v);
    const double qdd =
        (u + d - g - ffr + c * (params::kModeDamping * deltadot + params::kModeStiffness * delta)) / j;
    const double deltadd =
        -params::kModeDamping * deltadot - params::kModeStiffness * delta - c * qdd;
    out[0] = v;
    out[1] = qdd;
    out[2] = deltadot;
    out[3] = deltadd;
    out[4] = 0.0;
}

void PitchController::predict_mean(const double x[5], double u, double dt, double out[5]) const {
    double k1[5];
    double k2[5];
    double k3[5];
    double k4[5];
    double temp[5];
    mean_derivative(x, u, k1);
    for (int index = 0; index < 5; ++index) {
        temp[index] = x[index] + 0.5 * dt * k1[index];
    }
    mean_derivative(temp, u, k2);
    for (int index = 0; index < 5; ++index) {
        temp[index] = x[index] + 0.5 * dt * k2[index];
    }
    mean_derivative(temp, u, k3);
    for (int index = 0; index < 5; ++index) {
        temp[index] = x[index] + dt * k3[index];
    }
    mean_derivative(temp, u, k4);
    for (int index = 0; index < 5; ++index) {
        out[index] = x[index] + (dt / 6.0) * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]);
    }
}

void PitchController::build_preview_sequence(double target, double direction, double dt,
                                             const PitchPreviewInput* preview, double* seq,
                                             int steps) const {
    const double lower = params::kTargetLower;
    const double upper = params::kTargetUpper;
    seq[0] = target;
    // 1) 外部参考序列（从 t_{k+1} 起），逐拍 clip；不足部分保持
    if (preview != nullptr && preview->reference_preview != nullptr) {
        for (int s = 1; s <= steps; ++s) {
            if (s - 1 < preview->reference_preview_count) {
                seq[s] = clamp_value(preview->reference_preview[s - 1], lower, upper);
            } else {
                seq[s] = seq[s - 1];
            }
        }
        return;
    }
    // 2) 外部方向序列（从 t_{k+1} 起），按 target_rate 积分
    if (preview != nullptr && preview->future_directions != nullptr) {
        for (int s = 1; s <= steps; ++s) {
            double d = 0.0;
            if (s - 1 < preview->future_direction_count) {
                d = preview->future_directions[s - 1];
            }
            d = clamp_value(d, -1.0, 1.0);
            seq[s] = clamp_value(seq[s - 1] + d * params::kTargetRate * dt, lower, upper);
        }
        return;
    }
    // 3) 缺省：当前方向再保持 preview_hold_ticks 拍，其后方向为 0
    const int hold = params::kPreviewModeNone ? 0 : params::kPreviewHoldTicks;
    const double d_hold = clamp_value(direction, -1.0, 1.0);
    for (int s = 1; s <= steps; ++s) {
        const double d = (s <= hold) ? d_hold : 0.0;
        seq[s] = clamp_value(seq[s - 1] + d * params::kTargetRate * dt, lower, upper);
    }
}

// ---------------------------------------------------------------- 单拍

PitchStepResult PitchController::step(const double angle3[3], const double velocity3[3],
                                      double target_pitch, double direction, double dt,
                                      const double* applied_pitch_history,
                                      int applied_pitch_history_len,
                                      const PitchPreviewInput* preview, bool warn_on_overspeed) {
    for (int index = 0; index < 3; ++index) {
        require_finite(angle3[index], "angle3");
        require_finite(velocity3[index], "velocity3");
    }
    return step_impl(angle3[2], velocity3[2], max_abs3(velocity3), target_pitch, direction, dt,
                     applied_pitch_history, applied_pitch_history_len, preview, warn_on_overspeed);
}

PitchStepResult PitchController::step(const std::array<double, 3>& angle3,
                                      const std::array<double, 3>& velocity3, double target_pitch,
                                      double direction, double dt,
                                      const double* applied_pitch_history,
                                      int applied_pitch_history_len,
                                      const PitchPreviewInput* preview) {
    return step(angle3.data(), velocity3.data(), target_pitch, direction, dt, applied_pitch_history,
                applied_pitch_history_len, preview);
}

PitchStepResult PitchController::step(double angle_pitch, double velocity_pitch, double target_pitch,
                                      double direction, double dt,
                                      const double* applied_pitch_history,
                                      int applied_pitch_history_len,
                                      const PitchPreviewInput* preview) {
    require_finite(angle_pitch, "angle_pitch");
    require_finite(velocity_pitch, "velocity_pitch");
    return step_impl(angle_pitch, velocity_pitch, std::fabs(velocity_pitch), target_pitch, direction,
                     dt, applied_pitch_history, applied_pitch_history_len, preview);
}

PitchStepResult PitchController::step_impl(double q_obs, double v_obs, double peak_velocity,
                                           double target_pitch, double direction, double dt,
                                           const double* applied_pitch_history,
                                           int applied_pitch_history_len,
                                           const PitchPreviewInput* preview, bool warn_on_overspeed) {
    // 入参 fail-fast 校验
    require_finite(q_obs, "angle_pitch");
    require_finite(v_obs, "velocity_pitch");
    require_finite(peak_velocity, "velocity");
    require_finite(target_pitch, "target_pitch");
    require_finite(direction, "direction");
    if (!(dt > 0.0) || !std::isfinite(dt)) {
        throw std::invalid_argument("PitchController: dt 必须为正有限值");
    }
    if (applied_pitch_history_len < 0) {
        throw std::invalid_argument("PitchController: applied_pitch_history_len 不能为负");
    }
    if (applied_pitch_history == nullptr && applied_pitch_history_len > 0) {
        throw std::invalid_argument("PitchController: 历史指针为空但长度为正");
    }
    if (applied_pitch_history != nullptr) {
        for (int index = 0; index < applied_pitch_history_len; ++index) {
            if (!std::isfinite(applied_pitch_history[index])) {
                throw std::invalid_argument("PitchController: applied_pitch_history 包含非有限值");
            }
        }
    }
    if (preview != nullptr) {
        if (preview->future_direction_count < 0 || preview->reference_preview_count < 0) {
            throw std::invalid_argument("PitchController: preview 序列长度不能为负");
        }
        if (preview->future_directions == nullptr && preview->future_direction_count > 0) {
            throw std::invalid_argument("PitchController: future_directions 指针为空但长度为正");
        }
        if (preview->reference_preview == nullptr && preview->reference_preview_count > 0) {
            throw std::invalid_argument("PitchController: reference_preview 指针为空但长度为正");
        }
        for (int index = 0; index < preview->future_direction_count; ++index) {
            if (!std::isfinite(preview->future_directions[index])) {
                throw std::invalid_argument("PitchController: future_directions 包含非有限值");
            }
        }
        for (int index = 0; index < preview->reference_preview_count; ++index) {
            if (!std::isfinite(preview->reference_preview[index])) {
                throw std::invalid_argument("PitchController: reference_preview 包含非有限值");
            }
        }
    }

    // 实际指令历史：优先 applied（取最后最多 8 拍），否则内部输出历史；顺序旧到新
    double use_history[params::kAppliedHistoryCapacity] = {};
    int use_len = 0;
    if (applied_pitch_history != nullptr) {
        const int capacity = params::kAppliedHistoryCapacity;
        const int first =
            (applied_pitch_history_len > capacity) ? applied_pitch_history_len - capacity : 0;
        for (int index = first; index < applied_pitch_history_len; ++index) {
            use_history[use_len++] = applied_pitch_history[index];
        }
    } else {
        for (int index = 0; index < u_history_len_; ++index) {
            use_history[use_len++] = u_history_[index];
        }
    }

    const double d_pitch = clamp_value(direction, -1.0, 1.0);

    // 已锁存的保护只能由 reset 解除。测试期间的超速告警继续使用真实速度更新控制器。
    const bool overspeed = peak_velocity > params::kAngularVelocityLimit;
    if (stopped_ || (overspeed && !warn_on_overspeed)) {
        stopped_ = true;
        PitchStepResult result{};
        result.target = target_;
        result.protection = true;
        result.overspeed = overspeed;
        result.external_target = true;
        result.preview_length = last_preview_len_;
        for (int index = 0; index < last_preview_len_; ++index) {
            result.preview[index] = last_preview_[index];
        }
        return result;
    }

    const double lower = params::kTargetLower;
    const double upper = params::kTargetUpper;
    const int delay_steps = params::kDelaySteps;

    // 1) 外部 target：直接采用并 clip；首拍 target_moving 为 false
    const double new_target = clamp_value(target_pitch, lower, upper);
    const bool target_moving =
        have_previous_target_ && std::fabs(new_target - previous_target_) > 1e-9;
    previous_target_ = new_target;
    have_previous_target_ = true;
    target_ = new_target;

    // 2) KF 一步预测（RK4，含重力/摩擦/模态）与测量更新
    double x_pred[5];
    if (have_previous_) {
        // 从 t_{k-1} 到 t_k 作用的指令是 u_{k-1-D}
        const int offset = -1 - delay_steps;
        double u_applied = 0.0;
        if (use_len >= -offset) {
            u_applied = use_history[use_len + offset];
        }
        predict_mean(x_hat_, u_applied, dt, x_pred);
    } else {
        for (int index = 0; index < 5; ++index) {
            x_pred[index] = x_hat_[index];
        }
    }
    const double residual_q = q_obs - x_pred[0];
    const double residual_v = v_obs - x_pred[1];
    for (int index = 0; index < 5; ++index) {
        const double correction =
            params::kKfL[index][0] * residual_q + params::kKfL[index][1] * residual_v;
        x_hat_[index] = x_pred[index] + correction;
    }
    x_hat_[0] = clamp_value(x_hat_[0], lower - 0.3, upper + 0.3);
    have_previous_ = true;

    // 3) Smith 预测：沿链路最近 D 拍已发指令前向，到当前 u 作用时刻
    double x_control[5];
    for (int index = 0; index < 5; ++index) {
        x_control[index] = x_hat_[index];
    }
    for (int step = 0; step < delay_steps; ++step) {
        const int history_index = use_len - delay_steps + step;
        const double u_pipe = (history_index >= 0) ? use_history[history_index] : 0.0;
        double next[5];
        predict_mean(x_control, u_pipe, dt, next);
        for (int index = 0; index < 5; ++index) {
            x_control[index] = next[index];
        }
    }
    const double q_pred = x_control[0];
    const double v_pred = x_control[1];
    const double delta_pred = x_control[2];
    const double deltadot_pred = x_control[3];
    const double d_hat = x_control[4];

    // 4) 参考轨迹预览：t_{k+D} 起 N 步 + 终端 + 差分所需 1 步
    constexpr int horizon = params::kHorizon;
    const int steps = delay_steps + horizon + 1;
    std::array<double, params::kDelaySteps + params::kHorizon + 2> seq{};
    build_preview_sequence(target_, d_pitch, dt, preview, seq.data(), steps);
    double q_ref[horizon + 1];
    double v_ref[horizon + 1];
    for (int index = 0; index <= horizon; ++index) {
        q_ref[index] = seq[delay_steps + index];
    }
    const double max_dt = std::max(dt, 1e-9);
    const double rate_limit = std::fabs(params::kTargetRate);
    for (int index = 0; index <= horizon; ++index) {
        const double difference = seq[delay_steps + 1 + index] - seq[delay_steps + index];
        v_ref[index] = clamp_value(difference / max_dt, -rate_limit, rate_limit);
    }
    last_preview_len_ = horizon + 1;
    for (int index = 0; index <= horizon; ++index) {
        last_preview_[index] = q_ref[index];
    }

    // 5) preview LQR 反向递推：s_N = -P_N r_N；s_k = -Q r_k + (A - B K_k)^T s_{k+1}
    double s_stage[horizon + 1][4];
    for (int row = 0; row < 4; ++row) {
        double sum = 0.0;
        sum += params::kPN[row][0] * q_ref[horizon];
        sum += params::kPN[row][1] * v_ref[horizon];
        s_stage[horizon][row] = -sum;
    }
    for (int stage = horizon - 1; stage >= 1; --stage) {
        const double reference_state[4] = {q_ref[stage], v_ref[stage], 0.0, 0.0};
        const double* gain = params::kKList[stage];
        for (int row = 0; row < 4; ++row) {
            double sum = 0.0;
            for (int column = 0; column < 4; ++column) {
                const double closed_loop =
                    params::kAD4[column][row] - params::kBD4[column] * gain[row];
                sum += closed_loop * s_stage[stage + 1][column];
            }
            s_stage[stage][row] = -params::kQDiag[row] * reference_state[row] + sum;
        }
    }
    const double x0[4] = {q_pred, v_pred, delta_pred, deltadot_pred};
    double k_term = 0.0;
    double g_term = 0.0;
    for (int index = 0; index < 4; ++index) {
        k_term += params::kKList[0][index] * x0[index];
        g_term += params::kGList[0][index] * s_stage[1][index];
    }
    const double w = -k_term - g_term;

    // 6) 非线性前馈（重力 + 库仑摩擦门控）与扰动前馈
    double u_ff = gravity(q_pred);
    if (params::kFrictionFeedforward) {
        u_ff += friction_feedforward(v_pred);
    }
    double u = u_ff + w - d_hat;

    // 7) 条件抗粘滞积分（冻结参数 integral_enable=false，逻辑保留）
    const double e_act = target_ - q_pred;
    double i_state = integral_;
    if (params::kIntegralEnable) {
        if (target_moving && params::kIntegralTargetMovingReset) {
            i_state = 0.0;
        } else if (std::fabs(e_act) > params::kIntegralEngage &&
                   std::fabs(v_pred) < params::kIntegralVelocity) {
            const bool at_limit =
                (u + i_state >= params::kTorqueLimit - 1e-9 && e_act > 0.0) ||
                (u + i_state <= -params::kTorqueLimit + 1e-9 && e_act < 0.0);
            if (!at_limit) {
                i_state += params::kIntegralGain * e_act * dt;
                i_state = clamp_value(i_state, -params::kIntegralLimit, params::kIntegralLimit);
            }
        } else {
            if (std::fabs(e_act) < params::kIntegralRelease ||
                std::fabs(v_pred) > params::kIntegralVelocityRelease || (i_state * e_act < 0.0)) {
                i_state *= std::exp(-dt / std::max(params::kIntegralDecayTime, 1e-6));
                if (std::fabs(i_state) < 1e-7) {
                    i_state = 0.0;
                }
            }
        }
    }
    integral_ = i_state;
    u += i_state;

    // 8) 软速度限制与软限位（保护前）
    if (params::kSoftVelocityLimit > 0.0 && std::fabs(v_pred) > params::kSoftVelocityLimit) {
        const double excess = std::fabs(v_pred) - params::kSoftVelocityLimit;
        u -= params::kSoftVelocityGain * excess * std::copysign(1.0, v_pred);
    }
    if (params::kSoftLimitEnable) {
        const double limit_upper = upper + params::kLimitMargin;
        const double limit_lower = lower - params::kLimitMargin;
        if (q_pred > limit_upper) {
            u -= params::kLimitGain * (q_pred - limit_upper);
        } else if (q_pred < limit_lower) {
            u += params::kLimitGain * (limit_lower - q_pred);
        }
    }
    const double u_raw = u;

    // 9) 可选 pitch 指令陷波（冻结参数 notch_enable=false）
    if (params::kNotchEnable) {
        for (int index = 0; index < params::kNotchCount; ++index) {
            u = notches_[index].step(u);
        }
    }

    // 10) 硬限幅 + 速率限制（参考内部上一拍输出 u_prev_）+ 硬限幅
    const double u_limited = clamp_value(u, -params::kTorqueLimit, params::kTorqueLimit);
    u = u_limited;
    const double u_prev_used = u_prev_;
    if (std::isfinite(params::kTorqueRateLimit) && params::kTorqueRateLimit > 0.0) {
        u = clamp_value(u, u_prev_used - params::kTorqueRateLimit,
                        u_prev_used + params::kTorqueRateLimit);
    }
    u = clamp_value(u, -params::kTorqueLimit, params::kTorqueLimit);
    const double u_final = u;
    u_prev_ = u_final;
    if (u_history_len_ < params::kAppliedHistoryCapacity) {
        u_history_[u_history_len_++] = u_final;
    } else {
        for (int index = 1; index < params::kAppliedHistoryCapacity; ++index) {
            u_history_[index - 1] = u_history_[index];
        }
        u_history_[params::kAppliedHistoryCapacity - 1] = u_final;
    }
    step_count_ += 1;

    // 11) 预测轨迹：KF 后状态 -> pipeline 指令(D 拍) -> 当前 u -> preview LQR 规划指令
    double predicted_pitch[horizon] = {};
    double predicted_torque[horizon] = {};
    int prediction_length = 0;
    double predicted_state[5];
    for (int index = 0; index < 5; ++index) {
        predicted_state[index] = x_hat_[index];
    }
    for (int step = 0; step < delay_steps && prediction_length < horizon; ++step) {
        const int history_index = use_len - delay_steps + step;
        const double command = (history_index >= 0) ? use_history[history_index] : 0.0;
        double next[5];
        predict_mean(predicted_state, command, dt, next);
        for (int index = 0; index < 5; ++index) {
            predicted_state[index] = next[index];
        }
        predicted_torque[prediction_length] = command;
        predicted_pitch[prediction_length] = predicted_state[0];
        ++prediction_length;
    }
    if (prediction_length < horizon) {
        double next[5];
        predict_mean(predicted_state, u_final, dt, next);
        for (int index = 0; index < 5; ++index) {
            predicted_state[index] = next[index];
        }
        predicted_torque[prediction_length] = u_final;
        predicted_pitch[prediction_length] = predicted_state[0];
        ++prediction_length;
    }
    double previous_command = u_final;
    for (int stage = 1; prediction_length < horizon && stage <= horizon - 1; ++stage) {
        const double state[4] = {predicted_state[0], predicted_state[1], predicted_state[2],
                                 predicted_state[3]};
        double stage_k = 0.0;
        double stage_g = 0.0;
        for (int index = 0; index < 4; ++index) {
            stage_k += params::kKList[stage][index] * state[index];
            stage_g += params::kGList[stage][index] * s_stage[stage + 1][index];
        }
        const double w_stage = -stage_k - stage_g;
        double u_ff_stage = gravity(predicted_state[0]);
        if (params::kFrictionFeedforward) {
            u_ff_stage += friction_feedforward(predicted_state[1]);
        }
        double command = u_ff_stage + w_stage - d_hat;
        command = clamp_value(command, -params::kTorqueLimit, params::kTorqueLimit);
        if (std::isfinite(params::kTorqueRateLimit) && params::kTorqueRateLimit > 0.0) {
            command = clamp_value(command, previous_command - params::kTorqueRateLimit,
                                  previous_command + params::kTorqueRateLimit);
        }
        command = clamp_value(command, -params::kTorqueLimit, params::kTorqueLimit);
        previous_command = command;
        double next[5];
        predict_mean(predicted_state, command, dt, next);
        for (int index = 0; index < 5; ++index) {
            predicted_state[index] = next[index];
        }
        predicted_torque[prediction_length] = command;
        predicted_pitch[prediction_length] = predicted_state[0];
        ++prediction_length;
    }

    // 12) 输出
    PitchStepResult result{};
    result.torque = u_final;
    result.torque_raw = u_raw;
    result.torque_limited = u_limited;
    result.target = target_;
    result.protection = false;
    result.overspeed = overspeed;
    result.target_moving = target_moving;
    result.external_target = true;
    result.d_hat = d_hat;
    result.q_hat = x_hat_[0];
    result.v_hat = x_hat_[1];
    result.q_pred = q_pred;
    result.v_pred = v_pred;
    result.mode_delta = delta_pred;
    result.mode_deltadot = deltadot_pred;
    result.integral = i_state;
    result.observer_residual_q = residual_q;
    result.observer_residual_v = residual_v;
    result.u_prev_used = u_prev_used;
    result.e_act = e_act;
    result.preview_length = horizon + 1;
    for (int index = 0; index <= horizon; ++index) {
        result.preview[index] = q_ref[index];
    }
    result.prediction_length = prediction_length;
    for (int index = 0; index < prediction_length; ++index) {
        result.predicted_pitch[index] = predicted_pitch[index];
        result.predicted_torque[index] = predicted_torque[index];
    }
    return result;
}

// ---------------------------------------------------------------- 陷波

void PitchController::Notch::configure(double frequency, double q, double sample_rate,
                                       double depth_db) {
    const double w0 = 2.0 * kPi * frequency / sample_rate;
    const double alpha = std::sin(w0) / (2.0 * q);
    const double a0 = 1.0 + alpha;
    b0 = 1.0 / a0;
    b1 = -2.0 * std::cos(w0) / a0;
    b2 = 1.0 / a0;
    a1 = -2.0 * std::cos(w0) / a0;
    a2 = (1.0 - alpha) / a0;
    g = std::pow(10.0, depth_db / 20.0);
    reset();
}

double PitchController::Notch::step(double value) {
    const double y = b0 * value + z0;
    z0 = b1 * value - a1 * y + z1;
    z1 = b2 * value - a2 * y;
    return y + g * (value - y);
}

void PitchController::Notch::reset() {
    z0 = 0.0;
    z1 = 0.0;
}

}  // namespace tcrg::pitch
