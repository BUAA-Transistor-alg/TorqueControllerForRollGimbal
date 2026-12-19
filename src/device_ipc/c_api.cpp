#include "device_ipc/all_info.hpp"

#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>

#include "device_client.hpp"
#include "device_ipc/roll_torque.hpp"
#include "device_ipc/field_calibration.hpp"

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& message) { g_last_error = message; }

bool is_finite(double value) { return std::isfinite(value) == 1; }

bool all_finite(const double* values, int count) {
    for (int index = 0; index < count; ++index) {
        if (!is_finite(values[index])) {
            return false;
        }
    }
    return true;
}

}  // namespace

struct TcrgDevice {
    TcrgDevice(const std::string& name, double timeout)
        : client(name), sample_timeout(timeout) {}

    tcrg::device::DeviceClient client;
    tcrg::device::PoseTracker tracker;
    double sample_timeout = 0.5;
    bool has_update = false;
    bool field_calibration = false;
    double last_server_time = 0.0;
};

namespace tcrg::device {

const bcl::serial_comm::AllInfo& last_all_info(const TcrgDevice* device) {
    if (!device || !device->has_update) throw std::logic_error("缺少有效的串口通信快照");
    return device->client.feedback();
}

}  // namespace tcrg::device

extern "C" {

TcrgDevice* tcrg_device_ipc_create(const char* shm_name, double sample_timeout) {
    if (shm_name == nullptr) {
        set_error("共享内存名字为空");
        return nullptr;
    }
    if (!(sample_timeout > 0.0)) {
        set_error("数据超时阈值必须为正数");
        return nullptr;
    }
    try {
        return new TcrgDevice(shm_name, sample_timeout);
    } catch (const std::exception& error) {
        set_error(std::string("创建现场设备句柄失败：") + error.what());
        return nullptr;
    }
}

void tcrg_device_ipc_destroy(TcrgDevice* device) { delete device; }

int tcrg_device_ipc_set_force_control(TcrgDevice* device, int enabled) {
    if (device == nullptr) {
        set_error("参数为空");
        return 1;
    }
    device->client.set_force_control(enabled != 0);
    return 0;
}

int tcrg_device_ipc_has_update(const TcrgDevice* device) {
    return device != nullptr && device->has_update ? 1 : 0;
}

void tcrg_device_ipc_reset(TcrgDevice* device) {
    if (device == nullptr) {
        return;
    }
    device->tracker.reset();
    device->has_update = false;
    device->last_server_time = 0.0;
}

int tcrg_device_ipc_update(TcrgDevice* device, TcrgDeviceObservation* observation) {
    if (device == nullptr || observation == nullptr) {
        set_error("参数为空");
        return 1;
    }
    const bool previous_valid = device->has_update;
    device->has_update = false;
    tcrg::device::DeviceSnapshot snapshot;
    if (!device->client.read(snapshot)) {
        set_error("IPC 读取失败：串口通信服务端未运行或尚未发布快照");
        return 2;
    }
    const bool force = device->client.force_control();
    const double now = snapshot.server_time;
    if (!force) {
        if (!(now > 0.0)) {
            set_error("服务端快照时间戳无效");
            return 3;
        }
        // steady_clock 在 Linux 上是全系统一致的 CLOCK_MONOTONIC：快照时间戳落后于当前时刻
        // 说明服务端已经不再发布，避免在冻结的数据上继续控制
        const double current_time =
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        if (now > current_time || (previous_valid && now < device->last_server_time) ||
            current_time - now > device->sample_timeout) {
            set_error("服务端快照超时：串口通信服务端可能已停止发布");
            return 4;
        }
        if (!(snapshot.mcu_receive_time > 0.0) ||
            snapshot.mcu_receive_time > now || current_time - snapshot.mcu_receive_time > device->sample_timeout) {
            set_error("电控数据超时：未收到电控数据或最近一帧超过允许延迟");
            return 5;
        }
        if (!(snapshot.imu_receive_time > 0.0) ||
            snapshot.imu_receive_time > now || current_time - snapshot.imu_receive_time > device->sample_timeout) {
            set_error("IMU 数据超时：未收到 IMU 数据或最近一帧超过允许延迟");
            return 6;
        }
    }
    if (!all_finite(snapshot.joints.angle, 4) ||
        !all_finite(snapshot.joints.velocity, 4) || !all_finite(snapshot.torque, 4)) {
        set_error("电控数据包含非有限值");
        return 7;
    }
    if (!is_finite(snapshot.imu.euler_yaw) || !is_finite(snapshot.imu.euler_pitch) ||
        !is_finite(snapshot.imu.euler_roll) || !is_finite(snapshot.imu.gx) ||
        !is_finite(snapshot.imu.gy) || !is_finite(snapshot.imu.gz)) {
        set_error("IMU 数据包含非有限值");
        return 8;
    }

    if (device->field_calibration)
        tcrg::device::calibrate_measurement(snapshot.imu, snapshot.joints);
    const double elapsed = previous_valid && (!force || now >= device->last_server_time)
        ? now - device->last_server_time : 0.0;
    const tcrg::device::PoseSolution solution =
        device->tracker.update(snapshot.imu, snapshot.joints, elapsed);

    for (int joint = 0; joint < 4; ++joint) {
        observation->angle[joint] = solution.joints.angle[joint];
        observation->velocity[joint] = solution.joints.velocity[joint];
        observation->torque[joint] = snapshot.torque[joint];
    }
    observation->slope_angle = solution.pose.slope_angle;
    observation->slope_direction = solution.pose.slope_direction;
    observation->base_yaw = solution.pose.yaw;
    observation->base_yaw_rate = solution.pose.yaw_rate;
    observation->base_yaw_acceleration = solution.pose.yaw_acceleration;
    observation->base_acceleration[0] = 0.0;
    observation->base_acceleration[1] = 0.0;
    observation->base_acceleration[2] = 0.0;
    observation->server_time = now;
    observation->mcu_age = now - snapshot.mcu_receive_time;
    observation->imu_age = now - snapshot.imu_receive_time;

    device->has_update = true;
    device->last_server_time = now;
    return 0;
}

int tcrg_device_ipc_set_tilt_time_constant(TcrgDevice* device, double seconds) {
    if (device == nullptr) {
        set_error("参数为空");
        return 1;
    }
    try {
        device->tracker.set_tilt_time_constant(seconds);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_device_ipc_set_yaw_time_constant(TcrgDevice* device, double seconds) {
    if (device == nullptr) {
        set_error("参数为空");
        return 1;
    }
    try {
        device->tracker.set_yaw_time_constant(seconds);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_device_ipc_set_roll_lock(TcrgDevice* device, double roll_angle) {
    if (device == nullptr) {
        set_error("参数为空");
        return 1;
    }
    try {
        device->tracker.set_locked_roll(roll_angle);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_device_ipc_clear_roll_lock(TcrgDevice* device) {
    if (device == nullptr) {
        set_error("参数为空");
        return 1;
    }
    device->tracker.clear_locked_roll();
    return 0;
}

int tcrg_device_ipc_set_field_calibration(TcrgDevice* device, int enabled) {
    if (!device || (enabled != 0 && enabled != 1)) {
        set_error("无效的标定选项或设备句柄");
        return 1;
    }
    device->field_calibration = enabled != 0;
    if (enabled) device->tracker.set_locked_roll(tcrg::device::kCalibratedRoll);
    else device->tracker.clear_locked_roll();
    tcrg_device_ipc_reset(device);
    return 0;
}

int tcrg_device_ipc_motor_feedback(TcrgDevice* device, TcrgMotorFeedback* feedback) {
    if (!device || !feedback || !device->has_update) {
        set_error("缺少有效的电机快照");
        return 1;
    }
    const auto& info = device->client.feedback();
    const auto& m = info.mcu_data;
    const auto& axes = info.send_data.axes;
    const auto& capture = info.send_data.capture_control;
    *feedback = {{m.yaw_big_position, m.roll_position, m.yaw_small_position, m.pitch_position},
                 {m.yaw_big_velocity, m.roll_velocity, m.yaw_small_velocity, m.pitch_velocity},
                 info.server_info.last_vision_write_time, axes.roll_torque,
                 {m.yaw_big_temperature, m.roll_temperature, m.yaw_small_temperature, m.pitch_temperature},
                 axes.roll_mode == bcl::com::mcu::AXIS_MODE_TORQUE_ONLY,
                 m.gimbal_controllable == 2, capture.shutter_release || capture.lens_heater_enable,
                 info.imu_data.euler_pitch, info.imu_data.euler_roll,
                 std::cos(info.imu_data.euler_roll)*info.imu_data.gx +
                 std::sin(info.imu_data.euler_roll)*info.imu_data.gz};
    return 0;
}

int tcrg_device_ipc_imu_feedback(const TcrgDevice* device, TcrgImuFeedback* feedback) {
    if (!device || !feedback || !device->has_update) {
        set_error("缺少有效的 IMU 快照");
        return 1;
    }
    const auto& info = device->client.feedback();
    const auto& imu = info.imu_data;
    *feedback = {info.server_info.last_imu_receive_time, imu.euler_yaw, imu.euler_pitch,
                 imu.euler_roll, imu.gx, imu.gy, imu.gz};
    return 0;
}

int tcrg_device_ipc_set_capture_control(TcrgDevice* device, int shutter_release, int lens_heater_enable) {
    if (!device || (shutter_release != 0 && shutter_release != 1) ||
        (lens_heater_enable != 0 && lens_heater_enable != 1)) {
        set_error("无效的拍摄控制参数或设备句柄");
        return 1;
    }
    device->client.set_capture_control(shutter_release != 0, lens_heater_enable != 0);
    return 0;
}

int tcrg_device_ipc_release(TcrgDevice* device) {
    if (!device || !device->client.release()) {
        set_error("交还电控内环未确认或控制权已切换");
        return 1;
    }
    return 0;
}

static int write_torque(TcrgDevice* device, const double torque[4], int allowed_warnings, TcrgDeviceWriteReview* review) {
    if (allowed_warnings && !review) {
        set_error("缺少发送前运动复核结果的输出参数");
        return 1;
    }
    if (review) *review = {};
    const bool force = device != nullptr && device->client.force_control();
    if (!device || !torque || (!force && !device->has_update)) {
        set_error("写入力矩前需要有效的设备快照");
        return 1;
    }
    if (!force && !all_finite(torque, 4)) {
        set_error("力矩包含非有限值");
        return 2;
    }
    double masked[4] = {torque[0], torque[1], torque[2], torque[3]};
    // roll 轴机械锁定，任何模式下指令力矩都保持零。
    tcrg::device::mask_locked_roll_torque(masked);
    tcrg::device::MotorLimit limit;
    if (!device->client.write_torque(masked, allowed_warnings, limit, review)) {
        if (limit) {
            set_error(limit.message());
            return std::isfinite(limit.measured) ? TCRG_DEVICE_WRITE_LIMIT : TCRG_DEVICE_WRITE_REJECTED;
        }
        set_error("设备拒绝写入，请检查控制权、回显、反馈时效和电机限制");
        return TCRG_DEVICE_WRITE_REJECTED;
    }
    return 0;
}

int tcrg_device_ipc_write_torque(TcrgDevice* device, const double torque[4]) {
    return write_torque(device, torque, 0, nullptr);
}

int tcrg_device_ipc_write_torque_warn_overspeed(TcrgDevice* device, const double torque[4], int* overspeed) {
    TcrgDeviceWriteReview review{};
    const int result = write_torque(device, torque, TCRG_DEVICE_WARN_SPEED, overspeed ? &review : nullptr);
    if (overspeed) *overspeed = review.warnings;
    return result;
}

int tcrg_device_ipc_write_torque_warn_motion(TcrgDevice* device, const double torque[4], int* warnings) {
    TcrgDeviceWriteReview review{};
    const int result = tcrg_device_ipc_write_torque_review_motion(device, torque, warnings ? &review : nullptr);
    if (warnings) *warnings = review.warnings;
    return result;
}

int tcrg_device_ipc_write_torque_review_motion(TcrgDevice* device, const double torque[4], TcrgDeviceWriteReview* review) {
    return write_torque(device, torque, TCRG_DEVICE_WARN_MOTION, review);
}

const char* tcrg_device_ipc_last_error(void) { return g_last_error.c_str(); }

}  // extern "C"
