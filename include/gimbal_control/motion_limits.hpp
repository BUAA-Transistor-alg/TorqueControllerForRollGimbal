#pragma once

#include "device_ipc/motor_limits.hpp"
#include "gimbal_control/ui_mpc_worker.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tcrg::control {

struct DeviceError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct LimitExceeded : DeviceError {
    using DeviceError::DeviceError;
};

// 每个控制周期独立收集告警。首条力矩成功发送前，所有检查均按默认条件执行。
struct MotionLimits {
    MotionLimits(const TcrgUiMpcConfig& config, bool owns_control)
        : warn(config.no_exit_on_limit == 1 && owns_control), speed_limit(config.angular_velocity_limit) {}

    const bool warn;
    const double speed_limit;
    uint32_t flags = 0;

    void check_motor(const TcrgMotorFeedback& motor) {
        if (!std::isfinite(motor.head_pitch_rate)) throw DeviceError("头部角速度无效");
        const auto limit = device::motor_limit(motor.angle[2], motor.angle[3],
            {motor.velocity[0], motor.velocity[2], motor.velocity[3]}, speed_limit,
            *std::max_element(motor.temperature, motor.temperature + 4), motor.angle[1], motor.velocity[1]);
        if (limit) {
            if (!std::isfinite(limit.measured)) throw DeviceError(limit.message());
            if (limit.blocks_write(TCRG_DEVICE_WARN_MOTION, warn)) throw LimitExceeded(limit.message());
            if (limit.warnings & TCRG_DEVICE_WARN_ROLL_ANGLE) flags |= TCRG_UI_LIMIT_ROLL_ANGLE;
            if (limit.warnings & TCRG_DEVICE_WARN_ROLL_SPEED) flags |= TCRG_UI_LIMIT_ROLL_SPEED;
            if (limit.warnings & TCRG_DEVICE_WARN_SPEED) flags |= TCRG_UI_LIMIT_MOTOR_SPEED;
            if (limit.warnings & TCRG_DEVICE_WARN_SMALL_YAW) flags |= TCRG_UI_LIMIT_SMALL_YAW_ANGLE;
            if (limit.warnings & TCRG_DEVICE_WARN_PITCH) flags |= TCRG_UI_LIMIT_PITCH_ANGLE;
        }
        check_speed(motor.head_pitch_rate, TCRG_UI_LIMIT_HEAD_RATE, "头部陀螺角速度超限");
    }

    void record_write(int warnings) {
        if (warnings & TCRG_DEVICE_WARN_ROLL_ANGLE) flags |= TCRG_UI_LIMIT_WRITE_ROLL_ANGLE;
        if (warnings & TCRG_DEVICE_WARN_ROLL_SPEED) flags |= TCRG_UI_LIMIT_WRITE_ROLL_SPEED;
        if (warnings & TCRG_DEVICE_WARN_SPEED) flags |= TCRG_UI_LIMIT_WRITE_SPEED;
        if (warnings & TCRG_DEVICE_WARN_SMALL_YAW) flags |= TCRG_UI_LIMIT_WRITE_SMALL_YAW_ANGLE;
        if (warnings & TCRG_DEVICE_WARN_PITCH) flags |= TCRG_UI_LIMIT_WRITE_PITCH_ANGLE;
    }

    void check_speed(double speed, uint32_t flag, const char* reason) {
        if (!std::isfinite(speed)) throw DeviceError("角速度无效");
        if (std::abs(speed) > speed_limit) report(flag, {reason, speed, "rad/s"});
    }

    void check_pitch(double head, double calibrated_motor) {
        const double offset = head - calibrated_motor;
        if (!std::isfinite(offset)) throw DeviceError("俯仰姿态或标定电机角无效");
        if (head < -.4956 || head > .268)
            report(TCRG_UI_LIMIT_HEAD_ANGLE, {"俯仰姿态超出行程", head, "rad"});
        if (std::abs(offset) > .075)
            report(TCRG_UI_LIMIT_PITCH_OFFSET, {"俯仰头部与标定电机角偏差超过 0.075 rad", offset, "rad"});
    }

private:
    void report(uint32_t flag, const device::MotorLimit& limit) {
        if (!warn) throw LimitExceeded(limit.message());
        flags |= flag;
    }
};

}  // namespace tcrg::control
