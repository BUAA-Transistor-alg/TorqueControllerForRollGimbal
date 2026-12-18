#pragma once

#include "device_ipc/device_ipc.h"

#include <array>
#include <cmath>
#include <string>

namespace tcrg::device {

struct MotorLimit {
    const char* reason = nullptr;
    double measured = 0.;
    const char* unit = "";
    int warnings = 0;

    bool blocks_write(int allowed_warnings, bool warnings_enabled) const {
        return reason && (!warnings_enabled || !warnings || (warnings & ~allowed_warnings));
    }
    explicit operator bool() const { return reason != nullptr; }
    std::string message() const {
        if (!reason) return {};
        if (!std::isfinite(measured)) return reason;
        return std::string(reason) + "，实测 " + std::to_string(measured) + " " + unit;
    }
};

// 控制采样与发送前复核使用相同的行程和速度边界。无效反馈优先于普通超限。
inline MotorLimit motor_limit(double small_yaw, double pitch, const std::array<double, 3>& speed,
                              double speed_limit, int peak_temperature, double roll_angle, double roll_speed) {
    for (double value : {small_yaw, pitch, speed[0], speed[1], speed[2], speed_limit, roll_angle, roll_speed})
        if (!std::isfinite(value)) return {"电机反馈包含非有限值", value};
    if (peak_temperature >= 65) return {"电机温度保护", static_cast<double>(peak_temperature), "°C"};
    // 两个有限行程轴都在零位附近。跨过半圈可能是圈数错误，禁止按行程告警继续控制。
    constexpr double pi = 3.141592653589793;
    if (std::abs(small_yaw) >= pi) return {"小 yaw 编码器圈数异常", small_yaw, "rad"};
    if (std::abs(pitch) >= pi) return {"pitch 编码器圈数异常", pitch, "rad"};
    MotorLimit limit;
    const auto report = [&](int bit, const char* reason, double value, const char* unit) {
        if (!limit) limit = {reason, value, unit};
        limit.warnings |= bit;
    };
    if (std::abs(roll_angle - .024) >= .006)
        report(TCRG_DEVICE_WARN_ROLL_ANGLE, "roll 编码器偏离锁定角", roll_angle, "rad");
    if (std::abs(roll_speed) > speed_limit)
        report(TCRG_DEVICE_WARN_ROLL_SPEED, "roll 编码器角速度超限", roll_speed, "rad/s");
    if (small_yaw < -1.0522 || small_yaw > 1.0046)
        report(TCRG_DEVICE_WARN_SMALL_YAW, "小 yaw 编码器超出允许行程", small_yaw, "rad");
    if (pitch < -.4956 || pitch > .268)
        report(TCRG_DEVICE_WARN_PITCH, "pitch 编码器超出允许行程", pitch, "rad");
    constexpr const char* reasons[]{"大 yaw 编码器角速度保护", "小 yaw 编码器角速度保护", "pitch 编码器角速度保护"};
    for (int j = 0; j < 3; ++j) {
        if (std::abs(speed[j]) > speed_limit) report(TCRG_DEVICE_WARN_SPEED, reasons[j], speed[j], "rad/s");
    }
    return limit;
}

}  // namespace tcrg::device
