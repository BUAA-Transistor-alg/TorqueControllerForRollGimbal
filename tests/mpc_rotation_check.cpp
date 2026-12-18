#include "rotation.hpp"
#include "mpc_session.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
using namespace tcrg::control;
using rotation::Rotation;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_motion(const Axes& home) {
    // 覆盖正负起始角、跨越 ±π、余数跳变和多圈续传。独立使用 cos 计算正弦的初相位。
    constexpr double pi = 3.141592653589793;
    const Rotation motion{.65, .18};
    const auto path = motion.points(home, 0, 4001);
    check(path.front() == home, "过渡首点偏离接管姿态");
    detail::TargetSequence sequence;
    const auto id = sequence.replace(path);
    double previous = home[0];
    int jumps = 0;
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto window = sequence.sample(home, previous);
        const auto& point = window.points[1];
        check(window.sequence == id && window.offset == 2 * i, "轨迹消费时刻错误");
        check(std::abs(path[i][0]) <= pi && std::abs(point[1]) <= .6 &&
              point[2] >= -.4256 && point[2] <= .1530, "目标超出允许范围");
        if (i < 150) {
            check(point[0] == home[0], "过渡期间大 yaw 提前运动");
        } else {
            const double t = (i - 150) * .01;
            const double x = home[0] + t;
            check(std::abs(point[0] - x) < 1.e-12, "大 yaw 速度或累计角度错误");
            check(std::abs(point[1] - std::remainder(-x, 1.2)) < 1.e-12, "小 yaw 未使用连续大 yaw 目标角");
            check(std::abs(point[2] - (-.1363 - .18 * std::cos(2 * pi * .65 * t))) < 1.e-12,
                  "pitch 频率、振幅或相位错误");
            if (i > 150 && point[1] - path[i-1][1] > 1.) ++jumps;
        }
        previous = point[0];
        sequence.sample(home, previous);
    }
    check(jumps >= 32, "小 yaw 跳变次数不足");
    for (std::size_t offset : {200, 400, 600, 4000, 7400}) {
        const auto chunk = motion.points(home, offset, 201);
        check(std::equal(chunk.begin(), chunk.end(), path.begin() + offset / 2), "续传时重置了轨迹相位");
    }

    const Axes current{home[0] + 11.93, -.57, .135};
    const auto back = rotation::return_path(current, home);
    sequence.replace(back);
    previous = current[0];
    for (std::size_t i = 0; i < back.size(); ++i) {
        const auto window = sequence.sample(current, previous);
        const auto& q = window.points[1];
        check(q[0] <= previous + 1.e-12 && previous - q[0] <= .015 + 1.e-12,
              "回程出现大 yaw 跳变、反向或超速");
        if (i >= 150) check(q[1] == home[1] && q[2] == home[2], "回程未及时恢复小 yaw 和 pitch");
        previous = q[0];
        sequence.sample(current, previous);
    }
    check(std::abs(previous - home[0]) < 1.e-12, "回程丢失大 yaw 圈数");
}
}  // namespace

int main() {
    check(Rotation{}.valid() && Rotation{.5, .2893}.valid(), "拒绝了有效的 pitch 正弦参数");
    check(!Rotation{0., .1}.valid() && !Rotation{.3, .29}.valid() && !Rotation{1.5, .2}.valid() &&
          !Rotation{4., .03}.valid() && !Rotation{50., .0001}.valid() && !Rotation{.5, std::nan("")}.valid(),
          "接收了无效的 pitch 参数或超出参考速度、加速度的正弦");
    const auto limits = Rotation{.5, .2893}.points({}, 300, 101);
    check(std::abs(limits.front()[2] + .4256) < 1.e-12 && std::abs(limits.back()[2] - .153) < 1.e-12,
          "最大振幅未覆盖 pitch 目标范围");
    check_motion({2.95, .002, -.255});
    check_motion({-2.78, -.01, -.231});
}
