#include "gimbal_control/ui_mpc_worker.h"

#include "gimbal_control/pitch_controller.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_global_error(const std::string& message) { g_last_error = message; }

double clamp_value(double value, double lower, double upper) {
    return std::min(std::max(value, lower), upper);
}

// 大 yaw 为连续旋转关节，编码器角可以超出 ±π；送入模型与目标前归一到 [-π, π)，避免连续旋转后
// 目标初始化被钳位到边界造成大幅转动。yaw 动力学与重力项对 2π 平移不变。
double wrap_big_yaw(double angle) {
    constexpr double pi = 3.14159265358979323846;
    double wrapped = std::fmod(angle + pi, 2.0 * pi);
    if (wrapped <= 0.0) {
        wrapped += 2.0 * pi;
    }
    return wrapped - pi;
}

std::array<double, 3> clamp_target(const std::array<double, 3>& value,
                                   const TcrgUiMpcConfig& config) {
    std::array<double, 3> result{};
    for (int index = 0; index < 3; ++index) {
        result[index] = clamp_value(value[index], config.target_lower[index],
                                    config.target_upper[index]);
    }
    return result;
}

struct NotchFilter {
    double b0 = 1.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double a1 = 0.0;
    double a2 = 0.0;
    double g = 1.0;
    double z1 = 0.0;
    double z2 = 0.0;

    void configure(double frequency, double q, double sample_rate, double depth_db) {
        const double w0 = 2.0 * 3.14159265358979323846 * frequency / sample_rate;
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

    double step(double x) {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y + g * (x - y);
    }

    void reset() {
        z1 = 0.0;
        z2 = 0.0;
    }
};

struct NotchBank {
    bool enabled = false;
    NotchFilter filters[3][2];

    void configure(const TcrgUiMpcConfig& config, double sample_rate) {
        enabled = config.notch_enable != 0;
        for (int axis = 0; axis < 3; ++axis) {
            for (int mode = 0; mode < 2; ++mode) {
                filters[axis][mode].configure(config.notch_freq_hz[mode], config.notch_q,
                                              sample_rate, config.notch_depth_db);
            }
        }
        reset();
    }

    std::array<double, 3> step(const std::array<double, 3>& values) {
        std::array<double, 3> result{};
        if (!enabled) {
            return values;
        }
        for (int axis = 0; axis < 3; ++axis) {
            double value = values[static_cast<std::size_t>(axis)];
            for (int mode = 0; mode < 2; ++mode) {
                value = filters[axis][mode].step(value);
            }
            result[static_cast<std::size_t>(axis)] = value;
        }
        return result;
    }

    void reset() {
        for (int axis = 0; axis < 3; ++axis) {
            for (int mode = 0; mode < 2; ++mode) {
                filters[axis][mode].reset();
            }
        }
    }
};

bool finite_values(const double* values, int count) {
    for (int index = 0; index < count; ++index) {
        if (!std::isfinite(values[index])) {
            return false;
        }
    }
    return true;
}

TcrgRollLockedMpcConfig solver_config(const TcrgUiMpcConfig& config) {
    TcrgRollLockedMpcConfig result{};
    result.horizon = static_cast<std::size_t>(config.horizon);
    result.step = config.control_dt;
    result.refinement = config.refinement;
    result.locked_angle = config.lock_angle;
    result.max_iter = config.max_iter;
    result.tolerance = config.tolerance;
    for (int index = 0; index < 3; ++index) {
        result.torque_limit[index] = config.torque_limit[index];
        result.angle_weights[index] = config.angle_weights[index];
        result.velocity_weights[index] = config.velocity_weights[index];
        result.torque_weights[index] = config.torque_weights[index];
        result.torque_rate_weights[index] = config.torque_rate_weights[index];
        result.limit_weights[index] = config.limit_weights[index];
        result.limit_lower[index] = config.target_lower[index] - config.limit_margin;
        result.limit_upper[index] = config.target_upper[index] + config.limit_margin;
        result.limit_margin[index] = config.limit_margin;
    }
    if (config.pitch_dedicated != 0) {
        // pitch 轴由独立控制器执行，三自由度求解器只优化 yaw 两轴；pitch 作为已知输入
        // 通过 torque_offset 进入预测，避免求解器按自己的 pitch 计划输出 yaw 力矩。
        result.torque_limit[2] = 1.0e-6;
        result.angle_weights[2] = 0.0;
        result.velocity_weights[2] = 0.0;
        result.torque_weights[2] = 0.0;
        result.torque_rate_weights[2] = 0.0;
        result.limit_weights[2] = 0.0;
    }
    return result;
}

bool valid_config(const TcrgUiMpcConfig& config, std::string& message) {
    if (!(config.control_dt > 0.0) || !std::isfinite(config.control_dt)) {
        message = "控制周期必须是大于 0 的有限值";
        return false;
    }
    if (!(config.target_rate >= 0.0) || !std::isfinite(config.target_rate)) {
        message = "目标移动速度必须是非负有限值";
        return false;
    }
    if (config.horizon < 1 || config.refinement < 1 || config.max_iter < 1) {
        message = "预测步数、细化倍数与迭代上限必须为正整数";
        return false;
    }
    if (!(config.tolerance > 0.0) || !std::isfinite(config.tolerance)) {
        message = "求解收敛阈值必须是大于 0 的有限值";
        return false;
    }
    if (!(config.angular_velocity_limit > 0.0) ||
        !std::isfinite(config.angular_velocity_limit)) {
        message = "角速度保护阈值必须是大于 0 的有限值";
        return false;
    }
    if (!(config.disturbance_time_constant > 0.0) ||
        !std::isfinite(config.disturbance_time_constant)) {
        message = "扰动观测器时间常数必须是大于 0 的有限值";
        return false;
    }
    if (!(config.disturbance_leak_time_constant > 0.0) ||
        !std::isfinite(config.disturbance_leak_time_constant)) {
        message = "扰动观测器泄漏时间常数必须是大于 0 的有限值";
        return false;
    }
    if (!(config.base_motion_time_constant > 0.0) ||
        !std::isfinite(config.base_motion_time_constant)) {
        message = "底盘运动输入滤波时间常数必须是大于 0 的有限值";
        return false;
    }
    if (!finite_values(config.disturbance_limit, 3)) {
        message = "扰动限幅必须是有限值";
        return false;
    }
    if (!finite_values(config.disturbance_increment_limit, 3)) {
        message = "扰动估计变化率限幅必须是有限值";
        return false;
    }
    for (int index = 0; index < 3; ++index) {
        if (!(config.disturbance_limit[index] >= 0.0)) {
            message = "扰动限幅不能为负";
            return false;
        }
        if (!(config.disturbance_increment_limit[index] >= 0.0)) {
            message = "扰动估计变化率限幅不能为负";
            return false;
        }
    }
    if (!finite_values(config.torque_limit, 3) || !finite_values(config.target_lower, 3) ||
        !finite_values(config.target_upper, 3)) {
        message = "力矩上限与目标范围必须是有限值";
        return false;
    }
    for (int index = 0; index < 3; ++index) {
        if (!(config.torque_limit[index] > 0.0) ||
            !(config.target_lower[index] < config.target_upper[index])) {
            message = "各轴力矩上限必须为正，目标下限必须低于上限";
            return false;
        }
    }
    if (config.notch_enable != 0) {
        const double nyquist = 0.5 / config.control_dt;
        for (int mode = 0; mode < 2; ++mode) {
            if (!(config.notch_freq_hz[mode] > 0.0) ||
                !(config.notch_freq_hz[mode] < nyquist) ||
                !std::isfinite(config.notch_freq_hz[mode])) {
                message = "结构模态陷波频率必须在 0 与采样奈奎斯特频率之间";
                return false;
            }
        }
        if (!(config.notch_q > 0.0) || !std::isfinite(config.notch_q)) {
            message = "结构模态陷波 Q 值必须是正有限值";
            return false;
        }
        if (!std::isfinite(config.notch_depth_db) || config.notch_depth_db > 0.0 ||
            config.notch_depth_db < -60.0) {
            message = "结构模态陷波深度必须在 [-60, 0] dB 内";
            return false;
        }
    }
    if (config.delay_compensation_steps < 0 || config.delay_compensation_steps > 8) {
        message = "延迟补偿拍数必须在 0 到 8 之间";
        return false;
    }
    return true;
}

void build_prediction_steps(TcrgUiMpcWorker* worker);

}  // namespace

struct TcrgUiMpcWorker {
    TcrgUiMpcConfig config{};
    TcrgModel model{};
    std::array<std::atomic<int>, 3> directions{};
    std::atomic<bool> running{false};
    std::atomic<bool> reset_requested{false};

    TcrgDevice* device = nullptr;
    TcrgRollLockedMpc* solver = nullptr;
    TcrgContext* context = nullptr;
    double locked_angle = 0.0;
    std::thread control;

    std::mutex snapshot_mutex;
    TcrgUiMpcSnapshot snapshot{};
    std::mutex disturbance_mutex;
    std::array<double, 3> disturbance_torque{0.0, 0.0, 0.0};
    std::chrono::steady_clock::time_point disturbance_until{};
    std::string error;
    std::string last_error_text;

    std::ofstream log;
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point last_tick{};

    std::array<double, 3> target{};
    // 预测模型中的常数输入扰动估计与最近一次观测器新息（速度残差）
    std::array<double, 3> disturbance{};
    std::array<double, 3> observer_residual{};
    std::array<double, 3> observer_predicted_velocity{};
    // 上一拍观测状态与场景，用于一步预测的扰动观测器
    std::array<double, 3> previous_angle{};
    std::array<double, 3> previous_velocity{};
    std::array<double, 3> previous_command{};
    TcrgTerrain previous_terrain{};
    TcrgBaseState previous_base{};
    bool have_previous_state = false;
    // 底盘 yaw 角速度与角加速度模型输入的一阶低通滤波状态
    double filtered_base_yaw_rate = 0.0;
    double filtered_base_yaw_acceleration = 0.0;
    bool base_motion_filter_initialized = false;
    // 结构模态陷波：测量端角/速度各一组，力矩指令端一组
    NotchBank measurement_angle_notches;
    NotchBank measurement_velocity_notches;
    NotchBank torque_notches;
    // pitch 轴独立预览控制器；PITCH_DEDICATED 非零时使用
    tcrg::pitch::PitchController pitch_controller;
    // 最近写入的最终指令（含陷波与限幅）；Smith 延迟补偿与预测轨迹同步使用
    std::deque<std::array<double, 3>> command_history;
    // pitch 独立控制器实际施加的最终 pitch 指令历史（含初始静态/回读力矩），供其 KF/Smith 使用
    std::deque<double> pitch_applied_history;
    // pitch 独立控制器的参考目标整形状态：加速度受限，避免目标切换时的阶跃速度激励模态
    double pitch_reference_angle = 0.0;
    double pitch_reference_velocity = 0.0;
    bool pitch_reference_initialized = false;
    std::vector<int> prediction_steps;
};

namespace {

void worker_error(TcrgUiMpcWorker* worker, const std::string& message) {
    std::lock_guard<std::mutex> lock(worker->snapshot_mutex);
    worker->error = message;
    worker->snapshot.error = 1;
    worker->snapshot.running = 0;
    std::snprintf(worker->snapshot.message, sizeof(worker->snapshot.message), "%s",
                  message.c_str());
}

void write_zero_torque(TcrgUiMpcWorker* worker) {
    const double zero[4] = {0.0, 0.0, 0.0, 0.0};
    tcrg_device_ipc_write_torque(worker->device, zero);
}

void write_target_snapshot(TcrgUiMpcWorker* worker, const std::array<double, 3>& target) {
    std::lock_guard<std::mutex> lock(worker->snapshot_mutex);
    worker->snapshot.target[0] = target[0];
    worker->snapshot.target[1] = worker->locked_angle;
    worker->snapshot.target[2] = target[1];
    worker->snapshot.target[3] = target[2];
}

void publish_state(TcrgUiMpcWorker* worker, const TcrgDeviceObservation& observation,
                   const std::array<double, 3>& target, const double torque[4],
                   const std::array<double, 3>& disturbance,
                   const std::array<double, 3>& residual, double control_time,
                   double measured_dt, const TcrgMpcInfo& info,
                   double base_yaw_rate, double base_yaw_acceleration) {
    std::lock_guard<std::mutex> lock(worker->snapshot_mutex);
    for (int joint = 0; joint < 4; ++joint) {
        worker->snapshot.angle[joint] = observation.angle[joint];
        worker->snapshot.velocity[joint] = observation.velocity[joint];
        worker->snapshot.torque[joint] = torque[joint];
    }
    worker->snapshot.target[0] = target[0];
    worker->snapshot.target[1] = worker->locked_angle;
    worker->snapshot.target[2] = target[1];
    worker->snapshot.target[3] = target[2];
    for (int index = 0; index < 3; ++index) {
        worker->snapshot.disturbance[index] = disturbance[index];
        worker->snapshot.observer_residual[index] = residual[index];
    }
    worker->snapshot.slope_angle = observation.slope_angle;
    worker->snapshot.slope_direction = observation.slope_direction;
    worker->snapshot.base_yaw = observation.base_yaw;
    worker->snapshot.base_yaw_rate = base_yaw_rate;
    worker->snapshot.base_yaw_acceleration = base_yaw_acceleration;
    for (int index = 0; index < 3; ++index) {
        worker->snapshot.base_acceleration[index] = observation.base_acceleration[index];
    }
    worker->snapshot.server_time = observation.server_time;
    worker->snapshot.control_time = control_time;
    worker->snapshot.measured_dt = measured_dt;
    worker->snapshot.solver_iterations = info.iterations;
    worker->snapshot.solver_converged = info.converged;
    worker->snapshot.solver_loss = info.loss;
}

// 以当前位形的模型静态重力矩作为 MPC 冷启动的上一拍力矩，避免启动/复位后力矩从零缓慢爬升
bool seed_static_torque(TcrgUiMpcWorker* worker, const TcrgDeviceObservation& observation) {
    const TcrgTerrain terrain{observation.slope_angle, observation.slope_direction};
    const TcrgBaseState base{{0.0, 0.0, 0.0}, observation.base_yaw, 0.0, 0.0};
    const TcrgRollLockedState state{
        {observation.angle[0], observation.angle[2], observation.angle[3]},
        {0.0, 0.0, 0.0}};
    const double zero_acceleration[3] = {0.0, 0.0, 0.0};
    double torque[3] = {0.0, 0.0, 0.0};
    if (tcrg_roll_locked_inverse_dynamics(worker->context, &worker->model,
                                          worker->locked_angle, &terrain, &base, &state,
                                          zero_acceleration, torque) != 0) {
        return false;
    }
    return tcrg_roll_locked_mpc_set_previous_torque(worker->solver, torque) == 0;
}

bool handle_reset(TcrgUiMpcWorker* worker, const TcrgDeviceObservation& observation) {
    std::array<double, 3> current{observation.angle[0], observation.angle[2],
                                  observation.angle[3]};
    current = clamp_target(current, worker->config);
    worker->target = current;
    worker->disturbance = {0.0, 0.0, 0.0};
    worker->observer_residual = {0.0, 0.0, 0.0};
    worker->have_previous_state = false;
    worker->base_motion_filter_initialized = false;
    worker->measurement_angle_notches.reset();
    worker->measurement_velocity_notches.reset();
    worker->torque_notches.reset();
    worker->command_history.clear();
    for (int index = 0; index < 8; ++index) {
        worker->command_history.push_back({0.0, 0.0, 0.0});
    }
    worker->pitch_controller.reset(
        std::array<double, 3>{observation.angle[0], observation.angle[2], observation.angle[3]},
        std::array<double, 3>{observation.velocity[0], observation.velocity[2],
                              observation.velocity[3]},
        current[2]);
    // 启动/复位时把当前实际回读 pitch 力矩作为初始指令历史，避免 Smith 按零力矩预测造成首拍冲击
    worker->pitch_applied_history.clear();
    const double pitch_seed = std::isfinite(observation.torque[3]) ? observation.torque[3] : 0.0;
    for (int index = 0; index < 8; ++index) {
        worker->pitch_applied_history.push_back(pitch_seed);
    }
    worker->pitch_reference_angle = current[2];
    worker->pitch_reference_velocity = 0.0;
    worker->pitch_reference_initialized = true;
    tcrg_roll_locked_mpc_reset(worker->solver);
    if (!seed_static_torque(worker, observation)) {
        return false;
    }
    write_target_snapshot(worker, current);
    return true;
}

void build_prediction_steps(TcrgUiMpcWorker* worker) {
    worker->prediction_steps.clear();
    const int horizon = worker->config.horizon;
    const int candidates[3] = {std::min(5, horizon), std::min(10, horizon), horizon};
    for (int value : candidates) {
        if (value > 0 &&
            (worker->prediction_steps.empty() || worker->prediction_steps.back() != value)) {
            worker->prediction_steps.push_back(value);
        }
    }
}

void write_log_header(TcrgUiMpcWorker* worker) {
    if (!worker->log.is_open()) {
        return;
    }
    worker->log << "time,measured_dt,server_time,angle0,angle1,angle2,angle3,"
                   "velocity0,velocity1,velocity2,velocity3,"
                   "target0,target1,target2,target3,"
                   "torque0,torque1,torque2,torque3,"
                   "readback0,readback1,readback2,readback3,"
                   "disturbance0,disturbance1,disturbance2,"
                   "observer_residual0,observer_residual1,observer_residual2,"
                   "observer_pred0,observer_pred1,observer_pred2,"
                   "slope_angle,slope_direction,base_yaw,"
                   "base_yaw_rate,base_yaw_acceleration,"
                   "solver_iterations,solver_converged,solver_loss";
    for (int step : worker->prediction_steps) {
        // 预测力矩序列在 horizon 步后的姿态预测，列名用原始关节编号 0/2/3
        worker->log << ",pred_angle0_" << step << ",pred_angle2_" << step
                    << ",pred_angle3_" << step;
    }
    worker->log << '\n';
    worker->log.flush();
}

void write_log_row(TcrgUiMpcWorker* worker, double control_time, double measured_dt,
                   const TcrgDeviceObservation& observation,
                   const std::array<double, 3>& target, const double torque[4],
                   const std::array<double, 3>& disturbance,
                   const std::array<double, 3>& residual,
                   const std::array<double, 3>& observer_predicted,
                   const TcrgMpcInfo& info,
                   const std::vector<std::array<double, 3>>& predicted) {
    if (!worker->log.is_open()) {
        return;
    }
    worker->log << control_time << ',' << measured_dt << ',' << observation.server_time;
    for (int joint = 0; joint < 4; ++joint) {
        worker->log << ',' << observation.angle[joint];
    }
    for (int joint = 0; joint < 4; ++joint) {
        worker->log << ',' << observation.velocity[joint];
    }
    worker->log << ',' << target[0] << ',' << worker->locked_angle << ','
                << target[1] << ',' << target[2];
    for (int joint = 0; joint < 4; ++joint) {
        worker->log << ',' << torque[joint];
    }
    for (int joint = 0; joint < 4; ++joint) {
        worker->log << ',' << observation.torque[joint];
    }
    for (int index = 0; index < 3; ++index) {
        worker->log << ',' << disturbance[index];
    }
    for (int index = 0; index < 3; ++index) {
        worker->log << ',' << residual[index];
    }
    for (int index = 0; index < 3; ++index) {
        worker->log << ',' << observer_predicted[index];
    }
    worker->log << ',' << observation.slope_angle << ',' << observation.slope_direction
                << ',' << observation.base_yaw << ',' << observation.base_yaw_rate << ','
                << observation.base_yaw_acceleration;
    worker->log << ',' << info.iterations << ',' << (info.converged ? 1 : 0) << ','
                << info.loss;
    for (const std::array<double, 3>& point : predicted) {
        worker->log << ',' << point[0] << ',' << point[1] << ',' << point[2];
    }
    worker->log << '\n';
    worker->log.flush();
}

void control_loop(TcrgUiMpcWorker* worker) {
    const auto period =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(worker->config.control_dt));
    worker->started_at = std::chrono::steady_clock::now();
    worker->last_tick = worker->started_at;
    auto next_tick = worker->started_at;
    worker->running.store(true);
    const double dt = worker->config.control_dt;

    while (worker->running.load()) {
        next_tick += period;
        const auto tick_start = std::chrono::steady_clock::now();
        const double measured_dt =
            std::chrono::duration<double>(tick_start - worker->last_tick).count();
        worker->last_tick = tick_start;
        const double control_time =
            std::chrono::duration<double>(tick_start - worker->started_at).count();

        TcrgDeviceObservation observation{};
        if (tcrg_device_ipc_update(worker->device, &observation) != 0) {
            worker_error(worker, std::string("现场设备读取失败：") + tcrg_device_ipc_last_error());
            write_zero_torque(worker);
            break;
        }
        observation.angle[0] = wrap_big_yaw(observation.angle[0]);
        double peak_velocity = 0.0;
        for (int joint = 0; joint < 4; ++joint) {
            peak_velocity = std::max(peak_velocity, std::fabs(observation.velocity[joint]));
        }
        if (peak_velocity > worker->config.angular_velocity_limit) {
            worker_error(worker, "角速度超限保护触发");
            write_zero_torque(worker);
            break;
        }
        if (worker->reset_requested.exchange(false)) {
            tcrg_device_ipc_reset(worker->device);
            if (tcrg_device_ipc_update(worker->device, &observation) != 0) {
                worker_error(worker, std::string("复位读取失败：") + tcrg_device_ipc_last_error());
                write_zero_torque(worker);
                break;
            }
            observation.angle[0] = wrap_big_yaw(observation.angle[0]);
            if (!handle_reset(worker, observation)) {
                worker_error(worker, std::string("复位后静态力矩初始化失败：") + tcrg_last_error());
                write_zero_torque(worker);
                break;
            }
        }

        // 目标移动：方向 * TARGET_RATE * CONTROL_DT
        std::array<double, 3> next_target = worker->target;
        for (int index = 0; index < 3; ++index) {
            const int direction = worker->directions[static_cast<std::size_t>(index)].load();
            next_target[static_cast<std::size_t>(index)] =
                clamp_value(next_target[static_cast<std::size_t>(index)] +
                                static_cast<double>(direction) * worker->config.target_rate * dt,
                            worker->config.target_lower[index],
                            worker->config.target_upper[index]);
        }
        worker->target = next_target;
        const std::array<double, 3>& target = worker->target;

        // 底盘 yaw 角速度与角加速度的一阶低通：原始角加速度由差分得到，噪声可达数十 rad/s²，
        // 直接进入模型会放大预测误差并导致求解器不稳定；滤波后作为模型输入
        if (!worker->base_motion_filter_initialized) {
            worker->filtered_base_yaw_rate = observation.base_yaw_rate;
            worker->filtered_base_yaw_acceleration = observation.base_yaw_acceleration;
            worker->base_motion_filter_initialized = true;
        } else {
            const double alpha =
                1.0 - std::exp(-measured_dt / worker->config.base_motion_time_constant);
            worker->filtered_base_yaw_rate +=
                alpha * (observation.base_yaw_rate - worker->filtered_base_yaw_rate);
            worker->filtered_base_yaw_acceleration +=
                alpha * (observation.base_yaw_acceleration -
                         worker->filtered_base_yaw_acceleration);
        }
        const TcrgTerrain terrain{observation.slope_angle, observation.slope_direction};
        const TcrgBaseState base{{0.0, 0.0, 0.0}, observation.base_yaw,
                                 worker->filtered_base_yaw_rate,
                                 worker->filtered_base_yaw_acceleration};
        // 结构模态陷波：测量角与速度先经过陷波，再送入扰动观测器与 MPC；原始值仍用于保护与日志
        const std::array<double, 3> measurement_angle{
            observation.angle[0], observation.angle[2], observation.angle[3]};
        const std::array<double, 3> measurement_velocity{
            observation.velocity[0], observation.velocity[2], observation.velocity[3]};
        const std::array<double, 3> control_angle =
            worker->measurement_angle_notches.step(measurement_angle);
        const std::array<double, 3> control_velocity =
            worker->measurement_velocity_notches.step(measurement_velocity);
        TcrgRollLockedState initial{};
        for (int index = 0; index < 3; ++index) {
            initial.angle[index] = control_angle[static_cast<std::size_t>(index)];
            initial.velocity[index] = control_velocity[static_cast<std::size_t>(index)];
        }

        // 扰动观测器：用上一拍状态、上一拍施加力矩与当前测量速度更新常数输入扰动。
        // 使用 worker 自己写入的上一拍指令：MCU 回读存在额外帧延迟，直接使用回读会把执行延迟
        // 误判为扰动并造成正反馈。
        if (worker->have_previous_state && measured_dt > 1.0e-6) {
            std::array<double, 3> effective{};
            for (int index = 0; index < 3; ++index) {
                effective[index] =
                    worker->previous_command[index] + worker->disturbance[index];
            }
            const TcrgRollLockedState previous_state{
                {worker->previous_angle[0], worker->previous_angle[1],
                 worker->previous_angle[2]},
                {worker->previous_velocity[0], worker->previous_velocity[1],
                 worker->previous_velocity[2]}};
            TcrgRollLockedState predicted{};
            if (tcrg_roll_locked_forward_step(
                    worker->context, &worker->model, worker->locked_angle,
                    &worker->previous_terrain, &worker->previous_base, &previous_state,
                    effective.data(), measured_dt, worker->config.refinement, &predicted) != 0) {
                worker_error(worker, std::string("扰动观测器预测失败：") + tcrg_last_error());
                write_zero_torque(worker);
                break;
            }
            std::array<double, 3> residual{};
            std::array<double, 3> acceleration{};
            const double measured_velocity[3] = {control_velocity[0],
                                                 control_velocity[1],
                                                 control_velocity[2]};
            for (int index = 0; index < 3; ++index) {
                residual[index] = measured_velocity[index] - predicted.velocity[index];
                acceleration[index] = residual[index] / measured_dt;
                worker->observer_predicted_velocity[index] = predicted.velocity[index];
            }
            // M(q) * a_res = inv_dyn(q, v=0, a_res) - inv_dyn(q, v=0, 0)
            TcrgRollLockedState current_static = initial;
            for (int index = 0; index < 3; ++index) {
                current_static.velocity[index] = 0.0;
            }
            const double zero_acceleration[3] = {0.0, 0.0, 0.0};
            double with_acceleration[3] = {0.0, 0.0, 0.0};
            double without_acceleration[3] = {0.0, 0.0, 0.0};
            if (tcrg_roll_locked_inverse_dynamics(
                    worker->context, &worker->model, worker->locked_angle, &terrain, &base,
                    &current_static, acceleration.data(), with_acceleration) != 0 ||
                tcrg_roll_locked_inverse_dynamics(
                    worker->context, &worker->model, worker->locked_angle, &terrain, &base,
                    &current_static, zero_acceleration, without_acceleration) != 0) {
                worker_error(worker,
                             std::string("扰动观测器质量矩阵求值失败：") + tcrg_last_error());
                write_zero_torque(worker);
                break;
            }
            const double gamma =
                1.0 - std::exp(-measured_dt / worker->config.disturbance_time_constant);
            // 泄漏项：静止时静摩擦使常值扰动不可观，泄漏把估计缓慢拉向 0，避免其漂移到
            // 静摩擦边界后形成缓慢的粘滑极限环
            const double leak =
                std::exp(-measured_dt / worker->config.disturbance_leak_time_constant);
            for (int index = 0; index < 3; ++index) {
                // 变化率限幅：手动冲击、静摩擦突破或力矩饱和时，速度残差对应的力矩残差远大于
                // 常值失配，观测器若快速跟随会饱和并参与形成极限环；限制每拍增量后保留小信号带宽
                const double raw_increment =
                    gamma * (with_acceleration[index] - without_acceleration[index]);
                const double increment =
                    clamp_value(raw_increment,
                                -worker->config.disturbance_increment_limit[index],
                                worker->config.disturbance_increment_limit[index]);
                worker->disturbance[index] =
                    clamp_value(leak * worker->disturbance[index] + increment,
                                -worker->config.disturbance_limit[index],
                                worker->config.disturbance_limit[index]);
            }
            worker->observer_residual = residual;
        }

        // Smith 型延迟补偿：用最近写入且仍在执行链路中的 D 拍最终指令与 d_hat 将 MPC 初始状态
        // 前向预测 D 拍，使求解器第一拍力矩的作用时刻与真实执行时刻一致；d_hat 观测器与目标不变
        TcrgRollLockedState mpc_initial = initial;
        {
            const int delay_steps = worker->config.delay_compensation_steps;
            bool smith_failed = false;
            if (delay_steps > 0 && worker->have_previous_state && measured_dt > 1.0e-6 &&
                worker->command_history.size() >= static_cast<std::size_t>(delay_steps)) {
                TcrgRollLockedState predicted = initial;
                const std::size_t first =
                    worker->command_history.size() - static_cast<std::size_t>(delay_steps);
                for (std::size_t index = first; index < worker->command_history.size(); ++index) {
                    double effective[3] = {0.0, 0.0, 0.0};
                    for (int joint = 0; joint < 3; ++joint) {
                        effective[joint] =
                            worker->command_history[index][static_cast<std::size_t>(joint)] +
                            worker->disturbance[joint];
                    }
                    TcrgRollLockedState next_state{};
                    if (tcrg_roll_locked_forward_step(
                            worker->context, &worker->model, worker->locked_angle, &terrain,
                            &base, &predicted, effective, measured_dt,
                            worker->config.refinement, &next_state) != 0) {
                        worker_error(worker,
                                     std::string("延迟补偿预测失败：") + tcrg_last_error());
                        write_zero_torque(worker);
                        smith_failed = true;
                        break;
                    }
                    predicted = next_state;
                }
                if (!smith_failed) {
                    mpc_initial = predicted;
                }
            }
            if (smith_failed) {
                break;
            }
        }

        // 预测目标：当前目标在预测区间内保持常值
        const int horizon = worker->config.horizon;
        std::vector<double> predictions(static_cast<std::size_t>(horizon) * 3, 0.0);
        for (int step = 0; step < horizon; ++step) {
            for (int joint = 0; joint < 3; ++joint) {
                predictions[static_cast<std::size_t>(step * 3 + joint)] =
                    target[static_cast<std::size_t>(joint)];
            }
        }
        const bool pitch_active = worker->config.pitch_dedicated != 0;
        tcrg::pitch::PitchStepResult pitch_step{};
        if (pitch_active) {
            // pitch 目标整形：raw target 仍由界面推进，控制器参考以 a_max/v_max 受限速度逼近 raw target。
            // 参考速度连续，预览方向也取参考速度方向；保持阶段参考与 raw target 重合。
            constexpr double kReferenceAcceleration = 15.0;
            constexpr double kReferenceVelocity = 2.0;
            if (!worker->pitch_reference_initialized) {
                worker->pitch_reference_angle = target[2];
                worker->pitch_reference_velocity = 0.0;
                worker->pitch_reference_initialized = true;
            }
            double reference_angle = worker->pitch_reference_angle;
            double reference_velocity = worker->pitch_reference_velocity;
            const double error = target[2] - reference_angle;
            double desired_velocity = 0.0;
            if (std::fabs(error) > 1.0e-12) {
                const double speed = std::sqrt(std::max(
                    0.0, 2.0 * kReferenceAcceleration * std::fabs(error)));
                desired_velocity = std::copysign(
                    std::min(kReferenceVelocity, speed), error);
            }
            const double acceleration = clamp_value(
                desired_velocity - reference_velocity,
                -kReferenceAcceleration * dt, kReferenceAcceleration * dt);
            reference_velocity = clamp_value(
                reference_velocity + acceleration,
                -kReferenceVelocity, kReferenceVelocity);
            if (std::fabs(reference_velocity * dt) >= std::fabs(error) &&
                error * reference_velocity > 0.0) {
                reference_angle = target[2];
                reference_velocity = 0.0;
            } else {
                reference_angle += reference_velocity * dt;
            }
            reference_angle = clamp_value(reference_angle, worker->config.target_lower[2],
                                          worker->config.target_upper[2]);
            worker->pitch_reference_angle = reference_angle;
            worker->pitch_reference_velocity = reference_velocity;
            std::array<double, 8> applied_pitch_history{};
            const int history_size = static_cast<int>(worker->pitch_applied_history.size());
            for (int index = 0; index < 8; ++index) {
                const int source =
                    history_size >= 8 ? history_size - 8 + index : (history_size > 0 ? 0 : -1);
                applied_pitch_history[static_cast<std::size_t>(index)] =
                    source >= 0 ? worker->pitch_applied_history[static_cast<std::size_t>(source)]
                                : 0.0;
            }
            // 预览方向按整形参考速度给出；直接使用 raw 方向会在用户快速反向切换时
            // 让 LQR 预览目标在 5-8 Hz 反复翻转，激励结构模态与力矩饱和。
            const double reference_direction =
                worker->config.target_rate > 0.0
                    ? clamp_value(reference_velocity / worker->config.target_rate, -1.0, 1.0)
                    : 0.0;
            pitch_step = worker->pitch_controller.step(
                control_angle.data(), control_velocity.data(), reference_angle,
                reference_direction, dt, applied_pitch_history.data(), 8, nullptr);
            if (pitch_step.protection) {
                worker_error(worker, "pitch 控制器角速度保护触发");
                write_zero_torque(worker);
                break;
            }
        }
        // pitch 独立控制时，三自由度求解器只优化 yaw 两轴；pitch 控制器输出与 3D 观测器
        // 扰动估计合并为已知输入 offset。求解器 pitch 权重为 0、力矩上限极小，返回的 pitch
        // 力矩没有意义，由下面覆盖为 pitch 控制器输出。
        const double pitch_offset =
            pitch_active ? pitch_step.torque + worker->disturbance[2] : worker->disturbance[2];
        const double torque_offset[3] = {worker->disturbance[0], worker->disturbance[1],
                                         pitch_offset};
        double torque3[3] = {0.0, 0.0, 0.0};
        TcrgMpcInfo info{};
        if (tcrg_roll_locked_mpc_solve_offset(worker->solver, &terrain, &base, &mpc_initial,
                                              predictions.data(), nullptr, torque_offset,
                                              torque3, &info) != 0) {
            worker_error(worker, std::string("MPC 求解失败：") + tcrg_last_error());
            write_zero_torque(worker);
            break;
        }
        if (pitch_active) {
            torque3[2] = pitch_step.torque;
        }
        for (int index = 0; index < 3; ++index) {
            torque3[index] = clamp_value(torque3[index], -worker->config.torque_limit[index],
                                         worker->config.torque_limit[index]);
        }
        {
            std::array<double, 3> value{torque3[0], torque3[1], torque3[2]};
            value = worker->torque_notches.step(value);
            if (pitch_active) {
                // pitch 独立控制器输出不再经过全局 5.5/10.7 Hz 陷波，仅 yaw 两轴保留陷波
                value[2] = torque3[2];
            }
            for (int index = 0; index < 3; ++index) {
                torque3[index] = clamp_value(value[static_cast<std::size_t>(index)],
                                             -worker->config.torque_limit[index],
                                             worker->config.torque_limit[index]);
            }
        }

        // 记录当前解的预测轨迹：按求解器给出的施加力矩序列（经过相同的力矩陷波与限幅）加扰动做前向仿真
        std::vector<std::array<double, 3>> predicted(worker->prediction_steps.size());
        if (worker->log.is_open()) {
            std::vector<double> commands(static_cast<std::size_t>(horizon) * 3, 0.0);
            if (tcrg_roll_locked_mpc_solution(worker->solver, commands.data()) != 0) {
                worker_error(worker, std::string("读取 MPC 解失败：") + tcrg_last_error());
                write_zero_torque(worker);
                break;
            }
            TcrgRollLockedState predicted_state = initial;
            NotchBank future_torque_notches = worker->torque_notches;
            // 预测区间前 D 步由已写入且仍在链路中的指令驱动，之后才是当前解序列；与真实延迟一致
            const int pipeline_steps = std::min(
                worker->config.delay_compensation_steps,
                static_cast<int>(worker->command_history.size()));
            const std::size_t pipeline_first =
                worker->command_history.size() - static_cast<std::size_t>(pipeline_steps);
            std::size_t next_prediction = 0;
            bool prediction_failed = false;
            for (int step = 1; step <= horizon && next_prediction < predicted.size(); ++step) {
                double effective[3] = {0.0, 0.0, 0.0};
                std::array<double, 3> command{};
                if (step <= pipeline_steps) {
                    command = worker->command_history[pipeline_first +
                                                      static_cast<std::size_t>(step - 1)];
                    for (int joint = 0; joint < 3; ++joint) {
                        effective[joint] =
                            command[static_cast<std::size_t>(joint)] + torque_offset[joint];
                    }
                } else if (step == pipeline_steps + 1) {
                    // 当前解第一拍已在当前周期完成陷波与限幅，直接使用最终指令
                    for (int joint = 0; joint < 3; ++joint) {
                        effective[joint] = torque3[joint] + torque_offset[joint];
                    }
                } else {
                    const int solution_step = step - pipeline_steps - 1;
                    for (int joint = 0; joint < 3; ++joint) {
                        command[static_cast<std::size_t>(joint)] =
                            commands[static_cast<std::size_t>(solution_step * 3 + joint)];
                    }
                    command = future_torque_notches.step(command);
                    for (int joint = 0; joint < 3; ++joint) {
                        const double value = clamp_value(
                            command[static_cast<std::size_t>(joint)],
                            -worker->config.torque_limit[joint],
                            worker->config.torque_limit[joint]);
                        effective[joint] = value + torque_offset[joint];
                    }
                }
                if (pitch_active && step <= pitch_step.prediction_length) {
                    // pitch 轨迹由独立控制器的预览模型给出；这里用其预测指令驱动 yaw 耦合预测
                    effective[2] = pitch_step.predicted_torque[step - 1];
                }
                TcrgRollLockedState next_state{};
                if (tcrg_roll_locked_forward_step(
                        worker->context, &worker->model, worker->locked_angle, &terrain, &base,
                        &predicted_state, effective, dt, worker->config.refinement,
                        &next_state) != 0) {
                    worker_error(worker,
                                 std::string("预测轨迹前向仿真失败：") + tcrg_last_error());
                    write_zero_torque(worker);
                    prediction_failed = true;
                    break;
                }
                predicted_state = next_state;
                while (next_prediction < predicted.size() &&
                       worker->prediction_steps[next_prediction] == step) {
                    predicted[next_prediction] = {predicted_state.angle[0],
                                                  predicted_state.angle[1],
                                                  predicted_state.angle[2]};
                    if (pitch_active && step <= pitch_step.prediction_length) {
                        predicted[next_prediction][2] = pitch_step.predicted_pitch[step - 1];
                    }
                    ++next_prediction;
                }
            }
            if (prediction_failed) {
                break;
            }
        }

        double torque4[4] = {torque3[0], 0.0, torque3[1], torque3[2]};
        {
            std::lock_guard<std::mutex> lock(worker->disturbance_mutex);
            if (std::chrono::steady_clock::now() < worker->disturbance_until) {
                torque4[0] += worker->disturbance_torque[0];
                torque4[2] += worker->disturbance_torque[1];
                torque4[3] += worker->disturbance_torque[2];
            }
        }
        if (tcrg_device_ipc_write_torque(worker->device, torque4) != 0) {
            worker_error(worker, std::string("现场设备力矩写入失败：") + tcrg_device_ipc_last_error());
            break;
        }
        write_log_row(worker, control_time, measured_dt, observation, target, torque4,
                      worker->disturbance, worker->observer_residual,
                      worker->observer_predicted_velocity, info, predicted);
        publish_state(worker, observation, target, torque4, worker->disturbance,
                      worker->observer_residual, control_time, measured_dt, info,
                      worker->filtered_base_yaw_rate,
                      worker->filtered_base_yaw_acceleration);

        // 保存本拍观测与场景，供下一拍扰动观测器使用
        worker->previous_angle = {control_angle[0], control_angle[1], control_angle[2]};
        worker->previous_velocity = {control_velocity[0], control_velocity[1],
                                     control_velocity[2]};
        worker->previous_terrain = terrain;
        worker->previous_base = base;
        worker->previous_command = {torque3[0], torque3[1], torque3[2]};
        worker->have_previous_state = true;
        worker->command_history.push_back({torque3[0], torque3[1], torque3[2]});
        if (worker->command_history.size() > 8) {
            worker->command_history.pop_front();
        }
        worker->pitch_applied_history.push_back(torque3[2]);
        if (worker->pitch_applied_history.size() > 8) {
            worker->pitch_applied_history.pop_front();
        }

        const auto after = std::chrono::steady_clock::now();
        if (next_tick + period < after) {
            next_tick = after;
        }
        // 最后 2 ms 自旋，避免 GUI 渲染存在时 sleep_until 的唤醒延迟把控制周期拉长
        const auto spin_from =
            next_tick - std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::milliseconds(2));
        if (spin_from > after) {
            std::this_thread::sleep_until(spin_from);
        }
        while (std::chrono::steady_clock::now() < next_tick) {
            std::this_thread::yield();
        }
    }
    worker->running.store(false);
    std::lock_guard<std::mutex> lock(worker->snapshot_mutex);
    worker->snapshot.running = 0;
}

}  // namespace

extern "C" {

TcrgUiMpcWorker* tcrg_ui_mpc_worker_create(const TcrgModel* model,
                                           const TcrgUiMpcConfig* config,
                                           const char* shm_name, double sample_timeout,
                                           const char* log_path) {
    if (model == nullptr || config == nullptr || shm_name == nullptr) {
        set_global_error("模型、配置与共享内存名字不能为空");
        return nullptr;
    }
    std::string message;
    if (!valid_config(*config, message)) {
        set_global_error(message);
        return nullptr;
    }
    if (!(sample_timeout > 0.0) || !std::isfinite(sample_timeout)) {
        set_global_error("采样超时阈值必须为正数");
        return nullptr;
    }
    TcrgUiMpcWorker* worker = new TcrgUiMpcWorker();
    worker->config = *config;
    worker->model = *model;
    {
        const double sample_rate = 1.0 / worker->config.control_dt;
        TcrgUiMpcConfig measurement_config = worker->config;
        measurement_config.notch_enable =
            worker->config.notch_enable != 0 && worker->config.notch_on_measurement != 0;
        worker->measurement_angle_notches.configure(measurement_config, sample_rate);
        worker->measurement_velocity_notches.configure(measurement_config, sample_rate);
        TcrgUiMpcConfig torque_config = worker->config;
        torque_config.notch_enable =
            worker->config.notch_enable != 0 && worker->config.notch_on_torque != 0;
        worker->torque_notches.configure(torque_config, sample_rate);
        for (int index = 0; index < 8; ++index) {
            worker->command_history.push_back({0.0, 0.0, 0.0});
        }
    }
    for (int index = 0; index < 3; ++index) {
        worker->directions[static_cast<std::size_t>(index)].store(0);
    }
    worker->snapshot.running = 1;
    try {
        worker->device = tcrg_device_ipc_create(shm_name, sample_timeout);
        if (worker->device == nullptr) {
            throw std::runtime_error(std::string("创建现场设备句柄失败：") +
                                     tcrg_device_ipc_last_error());
        }
        worker->context = tcrg_context_create(1);
        if (worker->context == nullptr) {
            throw std::runtime_error(std::string("创建预测上下文失败：") + tcrg_last_error());
        }
        const double zero[4] = {0.0, 0.0, 0.0, 0.0};
        tcrg_device_ipc_reset(worker->device);
        if (tcrg_device_ipc_write_torque(worker->device, zero) != 0) {
            throw std::runtime_error(std::string("写入初始零力矩失败：") +
                                     tcrg_device_ipc_last_error());
        }
        TcrgDeviceObservation observation{};
        if (tcrg_device_ipc_update(worker->device, &observation) != 0) {
            throw std::runtime_error(std::string("读取初始状态失败：") +
                                     tcrg_device_ipc_last_error());
        }
        // 现场设备 roll 锁定角取 reset 后首帧的滚转角，并开启 IPC roll 固定模式，
        // 使模型锁定角、观测一致性与现场设备机械锁定角一致
        const double locked_angle = observation.angle[1];
        if (!std::isfinite(locked_angle)) {
            throw std::runtime_error("初始 roll 角不是有限值");
        }
        if (tcrg_device_ipc_set_roll_lock(worker->device, locked_angle) != 0) {
            throw std::runtime_error(std::string("开启 roll 固定模式失败：") +
                                     tcrg_device_ipc_last_error());
        }
        if (tcrg_device_ipc_update(worker->device, &observation) != 0) {
            throw std::runtime_error(std::string("roll 固定后读取初始状态失败：") +
                                     tcrg_device_ipc_last_error());
        }
        observation.angle[0] = wrap_big_yaw(observation.angle[0]);
        worker->locked_angle = locked_angle;
        worker->config.lock_angle = locked_angle;
        build_prediction_steps(worker);
        const TcrgRollLockedMpcConfig solver_cfg = solver_config(worker->config);
        worker->solver = tcrg_roll_locked_mpc_create(&worker->model, &solver_cfg);
        if (worker->solver == nullptr) {
            throw std::runtime_error(std::string("创建三自由度 MPC 失败：") + tcrg_last_error());
        }
        for (int joint = 0; joint < 4; ++joint) {
            worker->snapshot.angle[joint] = observation.angle[joint];
            worker->snapshot.velocity[joint] = observation.velocity[joint];
        }
        std::array<double, 3> initial_target{observation.angle[0], observation.angle[2],
                                             observation.angle[3]};
        initial_target = clamp_target(initial_target, worker->config);
        worker->target = initial_target;
        worker->disturbance = {0.0, 0.0, 0.0};
        worker->observer_residual = {0.0, 0.0, 0.0};
        worker->have_previous_state = false;
        worker->base_motion_filter_initialized = false;
        worker->pitch_controller.reset(
            std::array<double, 3>{observation.angle[0], observation.angle[2],
                                  observation.angle[3]},
            std::array<double, 3>{observation.velocity[0], observation.velocity[2],
                                  observation.velocity[3]},
            initial_target[2]);
        worker->pitch_applied_history.clear();
        const double pitch_seed =
            std::isfinite(observation.torque[3]) ? observation.torque[3] : 0.0;
        for (int index = 0; index < 8; ++index) {
            worker->pitch_applied_history.push_back(pitch_seed);
        }
        worker->pitch_reference_angle = initial_target[2];
        worker->pitch_reference_velocity = 0.0;
        worker->pitch_reference_initialized = true;
        if (!seed_static_torque(worker, observation)) {
            throw std::runtime_error(std::string("初始静态力矩初始化失败：") + tcrg_last_error());
        }
        write_target_snapshot(worker, initial_target);
        if (log_path != nullptr && log_path[0] != '\0') {
            worker->log.open(log_path, std::ios::out | std::ios::trunc);
            if (!worker->log.is_open()) {
                throw std::runtime_error(std::string("无法打开轨迹日志：") + log_path);
            }
            worker->log << std::setprecision(10);
            write_log_header(worker);
        }
        worker->control = std::thread(control_loop, worker);
    } catch (const std::exception& error) {
        if (worker->control.joinable()) {
            worker->control.join();
        }
        if (worker->solver != nullptr) {
            tcrg_roll_locked_mpc_destroy(worker->solver);
        }
        if (worker->context != nullptr) {
            tcrg_context_destroy(worker->context);
        }
        if (worker->device != nullptr) {
            tcrg_device_ipc_destroy(worker->device);
        }
        delete worker;
        set_global_error(error.what());
        return nullptr;
    }
    return worker;
}

void tcrg_ui_mpc_worker_destroy(TcrgUiMpcWorker* worker) {
    if (worker == nullptr) {
        return;
    }
    worker->running.store(false);
    if (worker->control.joinable()) {
        worker->control.join();
    }
    if (worker->device != nullptr) {
        write_zero_torque(worker);
    }
    if (worker->solver != nullptr) {
        tcrg_roll_locked_mpc_destroy(worker->solver);
    }
    if (worker->context != nullptr) {
        tcrg_context_destroy(worker->context);
    }
    if (worker->device != nullptr) {
        tcrg_device_ipc_destroy(worker->device);
    }
    delete worker;
}

int tcrg_ui_mpc_worker_reset(TcrgUiMpcWorker* worker) {
    if (worker == nullptr) {
        set_global_error("MPC 工作线程句柄为空");
        return 1;
    }
    worker->reset_requested.store(true);
    return 0;
}

int tcrg_ui_mpc_worker_set_inputs(TcrgUiMpcWorker* worker, const int directions[3]) {
    if (worker == nullptr || directions == nullptr) {
        set_global_error("MPC 工作线程句柄或输入为空");
        return 1;
    }
    for (int index = 0; index < 3; ++index) {
        if (directions[index] < -1 || directions[index] > 1) {
            set_global_error("目标移动方向只能是 -1、0、1");
            return 1;
        }
    }
    for (int index = 0; index < 3; ++index) {
        worker->directions[static_cast<std::size_t>(index)].store(directions[index]);
    }
    return 0;
}

int tcrg_ui_mpc_worker_inject_torque(TcrgUiMpcWorker* worker, const double torque[3],
                                      double seconds) {
    if (worker == nullptr || torque == nullptr) {
        set_global_error("MPC 工作线程句柄或扰动为空");
        return 1;
    }
    if (!(seconds > 0.0) || !std::isfinite(seconds)) {
        set_global_error("扰动持续时间必须是大于 0 的有限值");
        return 1;
    }
    for (int index = 0; index < 3; ++index) {
        if (!std::isfinite(torque[index])) {
            set_global_error("扰动力矩包含非有限值");
            return 1;
        }
    }
    std::lock_guard<std::mutex> lock(worker->disturbance_mutex);
    for (int index = 0; index < 3; ++index) {
        worker->disturbance_torque[static_cast<std::size_t>(index)] = torque[index];
    }
    worker->disturbance_until =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds));
    return 0;
}

int tcrg_ui_mpc_worker_snapshot(TcrgUiMpcWorker* worker, TcrgUiMpcSnapshot* snapshot) {
    if (worker == nullptr || snapshot == nullptr) {
        set_global_error("MPC 工作线程句柄或快照为空");
        return 1;
    }
    std::lock_guard<std::mutex> lock(worker->snapshot_mutex);
    *snapshot = worker->snapshot;
    return 0;
}

const char* tcrg_ui_mpc_worker_last_error(const TcrgUiMpcWorker* worker) {
    if (worker == nullptr) {
        return g_last_error.c_str();
    }
    std::lock_guard<std::mutex> lock(const_cast<TcrgUiMpcWorker*>(worker)->snapshot_mutex);
    const_cast<TcrgUiMpcWorker*>(worker)->last_error_text = worker->error;
    return const_cast<TcrgUiMpcWorker*>(worker)->last_error_text.c_str();
}

}  // extern "C"
