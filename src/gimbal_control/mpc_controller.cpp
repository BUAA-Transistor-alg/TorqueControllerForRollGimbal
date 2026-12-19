#include "mpc_session.hpp"

#include "device_ipc/field_calibration.hpp"
#include "gimbal_control/preview_timing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tcrg::control {
namespace detail {

// 本车辨识模型，惯量采用现场界面的 CAD 先验。直接链接共享库即可使用。
const TcrgModel& field_model() {
    static constexpr TcrgModel model{
        {4.808020281, .2185235740088071, .3013607221001039, .7106974461394953},
        {{.0034384029830154548, -.026588267675926352, .05999999999999995},
         {.061064390393451, .3878627570593241, .01319796941370495},
         {-.026514788734452, -.09575162087251228, .06426542833446093},
         {.0119329543078545, .14935890931109042, -.040021508386079235}},
        {{.020383018, .042323454, .051167076, 0., 0., 0.},
         {.000174341, .000148724, .000129367, 0., 0., -7.53e-7},
         {.00054449, .000669084, .000187878, 1.533e-6, 2.3834e-5, 8.74e-7},
         {.00278314, .000824962, .002335965, 4.82e-7, 6.38e-7, .000367505}},
        {{0., 0., .115}, {0., .09, .039}, {0., 0., .0521}, {0., 0., .1579}},
        {.19790638088833915, .01, .1286043264493933, .2642976844217028}, 9.81};
    return model;
}

namespace {
constexpr double turn = 2.*field_limits.upper[0];

double yaw_shift(double delta) {
    return delta - std::remainder(delta, turn);
}

void validate_initial(const Axes& point) {
    if (!std::isfinite(point[0]))
        throw std::invalid_argument("初始大 yaw 角含有非有限值");
    for (int j = 1; j < 3; ++j) {
        if (!(point[j] >= field_limits.lower[j] && point[j] <= field_limits.upper[j]))
            throw std::invalid_argument("初始小 yaw 或 pitch 角含有非有限值或超出范围");
    }
}

// 大 yaw 目标为世界系方位角，可跨任意圈数；小 yaw 与 pitch 仍为关节角。
void validate_target(const Axes& point) {
    if (!std::isfinite(point[0]))
        throw std::invalid_argument("大 yaw 目标含有非有限值");
    for (int j = 1; j < 3; ++j) {
        if (!(point[j] >= field_limits.lower[j] && point[j] <= field_limits.upper[j]))
            throw std::invalid_argument("小 yaw 或 pitch 目标含有非有限值或超出目标范围");
    }
}
}  // namespace

std::uint64_t TargetSequence::replace(std::vector<Axes> points) {
    if (points.empty()) throw std::invalid_argument("目标序列不能为空");
    // 验证、展开圈数和回收旧序列都在临界区外完成。
    double previous = points.front()[0];
    for (auto& row : points) {
        validate_target(row);
        row[0] += yaw_shift(previous-row[0]);
        previous = row[0];
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!accepting_.load()) return 0;
    points_.swap(points);
    offset_ = 0;
    return ++sequence_;
}

Window TargetSequence::sample(const Axes& held, double current_joint_yaw, double base_yaw,
                              double base_yaw_rate, double base_yaw_acceleration) {
    Window window;
    std::lock_guard<std::mutex> lock(mutex_);
    if (points_.empty()) {
        window.points.fill(held);
        return window;
    }
    // 世界系目标按当前世界系方位角 psi_b 对齐圈数；后续点已在 replace 中按相邻最短角差展开。
    if (!offset_) yaw_shift_ = yaw_shift(current_joint_yaw + base_yaw - points_.front()[0]);
    window.sequence = sequence_;
    window.offset = offset_;
    // 首个 5 ms 半步直接使用第一个目标，之后在相邻 10 ms 点之间插值。
    // 只在后续还有完整目标时使用连续跟踪补偿，序列结尾保持末点。
    const auto end = 2*points_.size();
    if (offset_ + kSteps < end) window.rolling = 0;
    for (std::size_t i = 0; i < window.points.size(); ++i) {
        const auto tick = std::min<std::uint64_t>(offset_ + i + 1, end);
        auto& value = window.points[i];
        value = points_[(tick-1)/2];
        if (tick > 1 && tick % 2) {
            for (int j = 0; j < 3; ++j) value[j] = .5*(points_[tick/2-1][j] + value[j]);
        }
        value[0] += yaw_shift_;
        // 第 i 个目标在 (i+1)*5 ms 后执行；减去该时刻外推的底盘 yaw，得到关节目标。
        const double time = (i + 1) * kTick;
        value[0] -= base_yaw + base_yaw_rate*time + .5*base_yaw_acceleration*time*time;
    }
    if (offset_ + 1 < end) ++offset_;
    return window;
}

void TargetSequence::close() {
    accepting_.store(false);
}

double SolveRate::record(std::uint64_t completed_ns) {
    const auto oldest = stamps_[count_ == stamps_.size() ? next_ : 0];
    const auto intervals = count_;
    stamps_[next_] = completed_ns;
    next_ = (next_ + 1) % stamps_.size();
    count_ = std::min(count_ + 1, stamps_.size());
    return intervals && completed_ns > oldest ? 1.e9*intervals/(completed_ns-oldest) : 0.;
}

MpcFeedback make_feedback(const bcl::serial_comm::AllInfo& info) {
    MpcFeedback result;
    result.all_info = info;
    const auto& server = info.server_info;
    const auto& mcu = info.mcu_data;
    const auto& imu = info.imu_data;
    const auto& axes = info.send_data.axes;
    result.server_time = server.timestamp;
    result.mcu.receive_time = server.last_mcu_receive_time;
    result.mcu.angle = {mcu.yaw_big_position, mcu.roll_position, mcu.yaw_small_position, mcu.pitch_position};
    result.mcu.velocity = {mcu.yaw_big_velocity, mcu.roll_velocity, mcu.yaw_small_velocity, mcu.pitch_velocity};
    result.mcu.torque = {mcu.yaw_big_torque, mcu.roll_torque, mcu.yaw_small_torque, mcu.pitch_torque};
    result.mcu.temperature = {mcu.yaw_big_temperature, mcu.roll_temperature, mcu.yaw_small_temperature, mcu.pitch_temperature};
    result.mcu.roll_torque_mode = axes.roll_mode == bcl::com::mcu::AXIS_MODE_TORQUE_ONLY;
    result.mcu.roll_command = axes.roll_torque;
    result.imu = {server.last_imu_receive_time, imu.euler_yaw, imu.euler_pitch, imu.euler_roll, imu.gx, imu.gy, imu.gz};
    return result;
}

void MpcSession::publish(const Window& window, const TcrgRollLockedState& state, const Axes& torque,
                         const Trajectory& predicted, std::optional<MpcFeedback> feedback, std::uint32_t flags,
                         double base_yaw, double base_yaw_rate, double base_yaw_acceleration,
                         double slope_angle, double slope_direction) {
    MpcSolution result;
    result.frame_id = ++frames_;
    result.sequence_id = window.sequence;
    result.offset_ticks = window.offset;
    result.completed_ns = monotonic_ns(PreviewClock::now());
    result.server_time = feedback ? feedback->server_time : 0.;
    std::copy_n(state.angle, 3, result.angle.begin());
    std::copy_n(state.velocity, 3, result.velocity.begin());
    result.torque = torque;
    result.base_yaw = base_yaw;
    result.base_yaw_rate = base_yaw_rate;
    result.base_yaw_acceleration = base_yaw_acceleration;
    result.slope_angle = slope_angle;
    result.slope_direction = slope_direction;
    result.world_big_yaw = base_yaw + state.angle[0];
    result.world_big_yaw_rate = base_yaw_rate + state.velocity[0];
    result.control_targets = window.points;
    for (std::size_t i = 0; i < predicted.size(); ++i) result.target_window[i] = window.points[2*i+1];
    result.predicted_angle = predicted;
    result.limit_flags = flags;
    const double frequency = rate_.record(result.completed_ns);
    std::lock_guard<std::mutex> lock(output_);
    snapshot_.state = MpcState::Active;
    if (feedback) snapshot_.handover = Handover::InControl;
    snapshot_.feedback = feedback;
    snapshot_.solution = result;
    snapshot_.frequency_hz = frequency;
    snapshot_.limits_seen |= flags;
}

void MpcSession::releasing() {
    // 交还前只设置原子标志，不能等待调用方释放目标或快照互斥量。
    targets.close();
    releasing_.store(true);
}

void MpcSession::finish(MpcState state, Handover handover, const std::string& message) {
    targets.close();
    std::lock_guard<std::mutex> lock(output_);
    releasing_.store(false);
    snapshot_.state = state;
    snapshot_.handover = handover;
    snapshot_.message = message;
    snapshot_.frequency_hz = 0.;
    snapshot_.feedback.reset();
}

void MpcSession::observe(const std::optional<MpcFeedback>& feedback) {
    std::lock_guard<std::mutex> lock(output_);
    snapshot_.feedback = feedback;
}

MpcSnapshot MpcSession::latest() const {
    std::lock_guard<std::mutex> lock(output_);
    auto result = snapshot_;
    if (releasing_.load()) {
        result.state = MpcState::Releasing;
        result.handover = Handover::InControl;
        result.frequency_hz = 0.;
    }
    return result;
}

void MpcSession::start(std::string device, std::optional<Axes> initial) {
    std::lock_guard<std::mutex> lifecycle(lifecycle_);
    std::lock_guard<std::mutex> lock(output_);
    if (snapshot_.state != MpcState::Idle) throw std::logic_error("此控制器已经启动或停止");
    running.store(true);
    thread_ = std::thread([this, device = std::move(device), initial] {
        try {
            if (initial) simulate(*initial);
            else run_device(*this, device);
        } catch (const std::exception& error) {
            const auto handover = latest().handover;
            finish(MpcState::Failed, handover == Handover::InControl ? Handover::Unconfirmed : handover,
                   error.what());
        }
        running.store(false);
    });
    snapshot_.simulated = initial.has_value();
    snapshot_.state = MpcState::Starting;
}

void MpcSession::stop() {
    std::lock_guard<std::mutex> lifecycle(lifecycle_);
    running.store(false);
    targets.close();
    if (thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> lock(output_);
    if (snapshot_.state != MpcState::Failed) snapshot_.state = MpcState::Stopped;
    snapshot_.frequency_hz = 0.;
}

void MpcSession::simulate(const Axes& initial) {
    std::unique_ptr<TcrgContext, decltype(&tcrg_context_destroy)> context(tcrg_context_create(1), tcrg_context_destroy);
    if (!context) throw std::runtime_error(tcrg_last_error());
    const Scene scene{context.get(), &field_model(), device::kCalibratedRoll, {}, {}};
    TcrgRollLockedState state{};
    std::copy(initial.begin(), initial.end(), state.angle);
    Axes applied{}, zero{};
    if (tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain, &scene.base,
                                         &state, zero.data(), applied.data())) throw std::runtime_error(tcrg_last_error());
    PreviewServo servo;
    servo.reset(state, applied, field_limits);
    auto deadline = PreviewClock::now();
    while (running.load()) {
        deadline += std::chrono::milliseconds(1000/kControlHz);
        const auto window = targets.sample(initial, state.angle[0]);
        const auto command = servo.command(scene, state, window.points, {}, window.rolling);
        const auto predicted = servo.predict(scene, state, window.points, window.rolling);
        publish(window, state, command, predicted, std::nullopt, 0);
        // 执行存在一个周期延迟，动力学使用上一次指令。
        TcrgRollLockedState next{};
        if (tcrg_roll_locked_forward_step(scene.context, scene.model, scene.roll, &scene.terrain, &scene.base,
                                          &state, applied.data(), kTick, 1, &next))
            throw std::runtime_error(tcrg_last_error());
        state = next;
        applied = command;
        deadline = std::max(deadline, PreviewClock::now());
        std::this_thread::sleep_until(deadline);
    }
}

}  // namespace detail

MpcController::MpcController() : session_(std::make_unique<detail::MpcSession>()) {}
MpcController::~MpcController() { session_->stop(); }

void MpcController::start(std::string device) {
    if (device.size() < 2 || device.front() != '/' || device.find('/', 1) != std::string::npos ||
        device.find('\0') != std::string::npos) throw std::invalid_argument("设备共享内存名字无效");
    session_->start(std::move(device), std::nullopt);
}

void MpcController::start_simulation(Axes initial) {
    detail::validate_initial(initial);
    session_->start({}, initial);
}

std::uint64_t MpcController::set_targets(std::vector<Axes> points) {
    return session_->targets.replace(std::move(points));
}

std::uint64_t MpcController::set_targets(const std::vector<double>& big_yaw,
                                         const std::vector<double>& small_yaw,
                                         const std::vector<double>& pitch) {
    if (big_yaw.empty() || small_yaw.empty() || pitch.empty())
        throw std::invalid_argument("每个受控轴至少需要一个目标点");
    std::vector<Axes> points(std::max({big_yaw.size(), small_yaw.size(), pitch.size()}));
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i] = {big_yaw[std::min(i, big_yaw.size()-1)], small_yaw[std::min(i, small_yaw.size()-1)],
                     pitch[std::min(i, pitch.size()-1)]};
    }
    return set_targets(std::move(points));
}

void MpcController::set_capture_control(bool shutter_release, bool lens_heater_enable) {
    session_->shutter_release.store(shutter_release, std::memory_order_relaxed);
    session_->lens_heater_enable.store(lens_heater_enable, std::memory_order_relaxed);
}

MpcSnapshot MpcController::latest() const { return session_->latest(); }
MpcSnapshot MpcController::stop() {
    session_->stop();
    return latest();
}

}  // namespace tcrg::control
