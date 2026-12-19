#pragma once

#include "gimbal_control/mpc_controller.hpp"
#include "gimbal_control/preview_servo.hpp"

#include <atomic>
#include <mutex>
#include <thread>

namespace tcrg::control::detail {

const TcrgModel& field_model();
MpcFeedback make_feedback(const bcl::serial_comm::AllInfo& info);
inline constexpr double base_motion_time_constant = .03;
inline constexpr double angular_velocity_limit = 8.;
inline constexpr ServoLimits field_limits{{-3.141592653589793, -.9822, -.4256},
                                          {3.141592653589793, .9346, .1530},
                                          {6.561, 2., 3.992}, .07};

struct Window {
    Samples points{};
    std::uint64_t sequence = 0, offset = 0;
    int rolling = -1;
};

class TargetSequence {
public:
    std::uint64_t replace(std::vector<Axes> points);
    // 大 yaw 目标为世界系方位角 psi_b；current_joint_yaw 为当前大 yaw 关节角。
    // base_yaw 及其导数给出底盘世界系 yaw 的当前值和外推，用于换算关节目标。
    Window sample(const Axes& held, double current_joint_yaw, double base_yaw = 0.,
                  double base_yaw_rate = 0., double base_yaw_acceleration = 0.);
    void close();
private:
    std::mutex mutex_;
    std::vector<Axes> points_;
    std::uint64_t sequence_ = 0, offset_ = 0;
    double yaw_shift_ = 0.;
    std::atomic<bool> accepting_{true};
};

class SolveRate {
public:
    double record(std::uint64_t completed_ns);
private:
    std::array<std::uint64_t, kControlHz> stamps_{};
    std::size_t count_ = 0, next_ = 0;
};

class MpcSession {
public:
    TargetSequence targets;
    std::atomic<bool> running{false};
    bool force_control = false;
    // 拍摄控制期望值；控制线程每拍读取，仅现场设备模式写入。
    std::atomic<bool> shutter_release{false};
    std::atomic<bool> lens_heater_enable{false};
    void start(std::string device, std::optional<Axes> initial);
    void stop();
    MpcSnapshot latest() const;
    void publish(const Window& window, const TcrgRollLockedState& state, const Axes& torque,
                 const Trajectory& predicted, std::optional<MpcFeedback> feedback, std::uint32_t flags,
                 double base_yaw = 0., double base_yaw_rate = 0., double base_yaw_acceleration = 0.,
                 double slope_angle = 0., double slope_direction = 0.,
                 const MpcChassisFilter& chassis = {});
    void releasing();
    void finish(MpcState state, Handover handover, const std::string& message);
    void observe(const std::optional<MpcFeedback>& feedback);
private:
    void simulate(const Axes& initial);
    std::mutex lifecycle_;
    std::thread thread_;
    std::atomic<bool> releasing_{false};
    mutable std::mutex output_;
    MpcSnapshot snapshot_;
    SolveRate rate_;
    std::uint64_t frames_ = 0;
};

void run_device(MpcSession& session, const std::string& name);

}  // namespace tcrg::control::detail
