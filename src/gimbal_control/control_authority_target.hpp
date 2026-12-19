#pragma once

#include "gimbal_control/trajectory.hpp"

#include <algorithm>

namespace tcrg::control::detail {

// 主机控制权与 MPC 目标窗口的衔接。
//
// host_control 为 false 时，大 yaw 每拍保持当前实际对地方位角 base_yaw + 大 yaw 实际关节角，
// 小 yaw、pitch 保持当前实际关节角；目标窗口按底盘 yaw 外推换算回关节目标。
// 从 false 切换为 true 时，以切换时刻的保持值为起点，在 1 s 内按单调时间线性插值到控制值：
// 大 yaw 在对地角上插值，小 yaw、pitch 在关节角上插值。控制值取每个控制拍传入的目标窗口。
class ControlAuthorityTarget {
public:
    // now 为单调时钟秒；base_yaw、base_yaw_rate、base_yaw_acceleration 为当前底盘 yaw 及其外推。
    // targets 为会话目标窗口，会被原地修改。
    // 返回 true 表示本拍目标被保持或处于恢复插值阶段。
    bool apply(bool host_control, const Axes& actual, double base_yaw, double base_yaw_rate,
               double base_yaw_acceleration, double now, Samples& targets) {
        if (!initialized_) {
            initialized_ = true;
            host_control_ = host_control;
        }
        if (!host_control) {
            const double world = base_yaw + actual[0];
            held_world_ = world;
            held_[1] = actual[1];
            held_[2] = actual[2];
            for (std::size_t i = 0; i < targets.size(); ++i) {
                const double time = (i + 1) * kTick;
                const double base = base_yaw + base_yaw_rate*time + .5*base_yaw_acceleration*time*time;
                targets[i][0] = world - base;
                targets[i][1] = actual[1];
                targets[i][2] = actual[2];
            }
            host_control_ = false;
            ramping_ = false;
            return true;
        }
        if (!host_control_) {
            host_control_ = true;
            held_world_ = base_yaw + actual[0];
            held_[1] = actual[1];
            held_[2] = actual[2];
            resume_time_ = now;
            ramping_ = true;
        }
        if (!ramping_) return false;
        const double elapsed = now - resume_time_;
        if (!(elapsed < 1.)) {
            ramping_ = false;
            return false;
        }
        const double weight = std::clamp(elapsed, 0., 1.);
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const double time = (i + 1) * kTick;
            const double base = base_yaw + base_yaw_rate*time + .5*base_yaw_acceleration*time*time;
            const double control_world = targets[i][0] + base;
            targets[i][0] = held_world_ + weight*(control_world - held_world_) - base;
            for (int j = 1; j < 3; ++j)
                targets[i][j] = held_[j] + weight*(targets[i][j] - held_[j]);
        }
        return true;
    }

private:
    bool initialized_ = false;
    bool host_control_ = false;
    bool ramping_ = false;
    double resume_time_ = 0.;
    double held_world_ = 0.;
    Axes held_{};
};

}  // namespace tcrg::control::detail
