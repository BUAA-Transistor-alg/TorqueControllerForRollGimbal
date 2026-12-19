#pragma once

#include "gimbal_dynamics/c_api.h"
#include "gimbal_control/trajectory.hpp"
#include <cstdint>

namespace tcrg::control {

// 按键接管时按参考位置和制动距离限制目标超前量，保留已展开的大 yaw 圈数。
Samples manual_targets(Axes current, const Axes& rate, const Axes& reference, const Axes& velocity,
                       const double lower[3], const double upper[3]);

struct ServoLimits {
    Axes lower, upper, torque;
    double margin;
};

struct Scene {
    TcrgContext* context;
    const TcrgModel* model;
    double roll;
    TcrgTerrain terrain;
    TcrgBaseState base;
    // true 表示大 yaw 目标窗口已经按世界系方位角换算为关节目标；
    // false 表示目标窗口本身就是关节目标（界面旧路径）。
    bool world_big_yaw_target = false;
};

// 由连续的底盘角度计算带低通滤波的导数，避免关节测速噪声直接进入前馈。
class BaseYawMotion {
public:
    void update(double angle, double dt, double time_constant);
    double rate() const { return rate_; }
    double acceleration() const;      // 限幅到 ±8 rad/s² 后的模型输入
    double acceleration_raw() const { return acceleration_; }  // 限幅前的滤波器输出
private:
    bool initialized_ = false;
    double last_ = 0., rate_ = 0., acceleration_ = 0.;
};

struct MotorState {
    Axes angle, velocity;
    double calibrated_pitch, calibrated_speed;
};

class PreviewServo {
public:
    void reset(const TcrgRollLockedState& state, const Axes& applied, const ServoLimits& limits);
    Axes command(const Scene& scene, const TcrgRollLockedState& state, const Samples& targets,
                 const Axes& extra = {}, int rolling_cursor = -1, const MotorState* motor = nullptr);
    // command 之后调用。滚动窗口的年龄以 5 ms 为单位，保留小数部分，单次序列使用 -1。
    Trajectory predict(const Scene& scene, const TcrgRollLockedState& state,
                       const Samples& targets, double rolling_cursor = -1.) const;
    const Axes& bias() const { return bias_; }
    const Axes& reference() const { return q_; }
    const Axes& reference_velocity() const { return v_; }
private:
    ServoLimits limits_{};
    bool initializing_ = true;
    double yaw_deflection_ = 0.;
    double yaw_coupling_ = 0.;
    double yaw_activity_ = 0.;
    double last_small_yaw_ = 0.;
    double pitch_anchor_ = 0.;
    double pitch_displacement_ = 0.;
    double pitch_rise_speed_ = 0.;
    // 根据参考速度连续换向的半周期调节俯仰驱动，单次起停不改变增益。
    int pitch_direction_ = 0;
    int pitch_half_ticks_ = 40;
    double pitch_reversal_ = 0., pitch_blend_ = 0.;
    void track_pitch_reversals();
    // 只用连续滚动预览的历史记录校核重复运动，预测不修改控制状态。
    struct PitchSample { double target, angle; };
    std::array<PitchSample, 160> pitch_history_{};
    int pitch_next_ = 0, pitch_count_ = 0;
    void predict_repeated_pitch(const Samples& targets, double age, Trajectory& result) const;
    // 记录真实反馈。预测内部的动力学步进不产生新测量。
    struct HoldSample {
        double small_yaw, motor_pitch, displacement, relative_speed, head_speed;
    };
    std::array<HoldSample, 21> hold_history_{};
    unsigned int hold_next_ = 0;
    int yaw_ticks_ = 0, pitch_ticks_ = 0, slow_ticks_ = 0, motion_age_ = 101;
    Axes hold_target_{};
    double motor_speed_ = 0.;
    const HoldSample& history(int age) const;
    void observe_hold(const TcrgRollLockedState& state, const Samples& targets,
                      const MotorState& motor, bool fixed_pitch);
    double pitch_damping() const;
    double pitch_excursion(double direction) const;
    double damp_return(double error, double speed);
    double stalled_pitch_rate(double direction) const;
    void predict_held_yaw(const TcrgRollLockedState& state, const Samples& targets, Trajectory& result) const;
    void predict_pitch_recovery(const TcrgRollLockedState& state, Trajectory& result) const;
    bool motor_observed_ = false;
    Axes q_{}, v_{}, bias_{}, previous_{}, current_{};
    std::array<Axes, 11> recent_{};
    unsigned int next_sample_ = 0;
    bool resting_ = false;
};

// 将外部的 20 个等间距位置点展开为 40 个半周期目标。序列耗尽后保持终点。
class PreviewBuffer {
public:
    void submit(const Trajectory& positions, std::uint64_t start_ns);
    void clear() { start_ns_ = 0; rolling_ = false; }
    bool active() const { return start_ns_ != 0; }
    std::uint64_t start_ns() const { return start_ns_; }
    Samples sample(const Axes& current, std::uint64_t now_ns, int& rolling_cursor);
private:
    Axes at(std::uint64_t elapsed_ns) const;
    bool rolling_ = false, first_ = true;
    std::uint64_t start_ns_ = 0;
    Axes origin_{};
    Trajectory points_{};
};

}  // namespace tcrg::control
