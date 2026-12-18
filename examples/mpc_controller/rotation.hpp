#pragma once

#include <gimbal_control/trajectory.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rotation {
using tcrg::control::Axes;
using tcrg::control::kTick;

inline constexpr double turn = 6.2831853071795864769;
inline constexpr double point_dt = 2 * kTick;
inline constexpr double pitch_low = -.4256, pitch_high = .1530;
inline constexpr double pitch_center = (pitch_low + pitch_high) / 2;
inline constexpr int approach_points = 150;

inline double blend(double fraction) {
    return .5 - .5 * std::cos(.5 * turn * fraction);
}

struct Rotation {
    double pitch_hz = .5;
    double pitch_amplitude = .20;

    bool valid() const {
        const double omega = turn * pitch_hz;
        return pitch_hz > 0. && pitch_hz < .5 / point_dt &&
               pitch_amplitude > 0. && pitch_amplitude <= (pitch_high - pitch_low) / 2 &&
               pitch_amplitude * omega <= 1.8 && pitch_amplitude * omega * omega <= 14.;
    }

    Axes target(double initial_yaw, double t) const {
        // x 是大 yaw 的连续目标角。小 yaw 的相位跨过 ±π 时仍按累计角计算。
        const double x = initial_yaw + 1.0 * t;
        const double pitch = pitch_center + pitch_amplitude * std::sin(turn * (pitch_hz * t - .25));
        return {std::remainder(x, turn), std::remainder(-x, 1.2), std::clamp(pitch, pitch_low, pitch_high)};
    }

    // 首段用 1.5 s 过渡到旋转起点。后续序列沿用同一时间轴，每个目标间隔两个控制周期。
    std::vector<Axes> points(const Axes& home, std::uint64_t first_tick, std::size_t count) const {
        std::vector<Axes> result(count);
        const auto start = target(home[0], 0.);
        for (std::size_t i = 0; i < count; ++i) {
            const auto tick = first_tick + 2 * i;
            if (tick < 2 * approach_points) {
                const double weight = blend(double(tick) / (2 * approach_points));
                result[i] = {home[0], home[1] + weight * (start[1] - home[1]),
                             home[2] + weight * (start[2] - home[2])};
            } else {
                result[i] = target(home[0], (tick - 2 * approach_points) * kTick);
            }
        }
        return result;
    }
};

inline std::vector<Axes> return_path(Axes current, const Axes& home) {
    // 从实际位形回程。大 yaw 全程使用连续角计算距离，提交每个点时再转换到允许的角度范围。
    current[1] = std::clamp(current[1], -.9822, .9346);
    current[2] = std::clamp(current[2], pitch_low, pitch_high);
    const double distance = std::abs(home[0] - current[0]);
    const int steps = std::max(approach_points, int(std::ceil(.25 * turn * distance / (1.5 * point_dt))));
    std::vector<Axes> result(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            const int n = axis == 0 ? steps : approach_points;
            result[i][axis] = i >= n ? home[axis] :
                current[axis] + blend(double(i) / n) * (home[axis] - current[axis]);
        }
        result[i][0] = std::remainder(result[i][0], turn);
    }
    return result;
}
}  // namespace rotation
