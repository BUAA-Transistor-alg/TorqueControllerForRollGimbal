#pragma once

#include <array>

namespace tcrg::control {

// 三轴顺序为大 yaw、小 yaw、pitch。外部目标和预测为未来 10 至 200 ms。
using Axes = std::array<double, 3>;
using Trajectory = std::array<Axes, 20>;
inline constexpr int kControlHz = 200;
inline constexpr double kTick = 1. / kControlHz;
inline constexpr int kSteps = 2 * Trajectory{}.size();
using Samples = std::array<Axes, kSteps>;

}  // namespace tcrg::control
