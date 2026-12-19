#include "device_client.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace tcrg {
namespace device {
namespace {
using Clock = std::chrono::steady_clock;
using namespace bcl::com::mcu;

double seconds_now() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

bool neutral_targets(const bcl::serial_comm::AxisControlData& a) {
    return a.yaw_big_target_position == 0. && a.yaw_big_target_velocity == 0. &&
           a.roll_target_position == 0. && a.roll_target_velocity == 0. &&
           a.yaw_small_target_position == 0. && a.yaw_small_target_velocity == 0. &&
           a.pitch_target_position == 0. && a.pitch_target_velocity == 0. &&
           a.yaw_big_mode == AXIS_MODE_TORQUE_ONLY && a.roll_mode == AXIS_MODE_TORQUE_ONLY && a.roll_torque == 0.;
}

bool released(const bcl::serial_comm::AxisControlData& a) {
    return neutral_targets(a) && a.pitch_mode == AXIS_MODE_TORQUE_PLUS_PID &&
           a.yaw_small_mode == AXIS_MODE_TORQUE_PLUS_PID &&
           a.yaw_big_torque == 0. && a.yaw_small_torque == 0. && a.pitch_torque == 0.;
}

bool capture_off(const bcl::serial_comm::CaptureControlData& c) {
    return c.shutter_release == 0 && c.lens_heater_enable == 0;
}

bool same_capture(const bcl::serial_comm::CaptureControlData& a,
                  const bcl::serial_comm::CaptureControlData& b) {
    return a.shutter_release == b.shutter_release && a.lens_heater_enable == b.lens_heater_enable;
}
}  // namespace

DeviceClient::DeviceClient(const std::string& shm_name) : name_(shm_name), client_(shm_name) {}

DeviceClient::~DeviceClient() {
    release();
}

void DeviceClient::relinquish() {
    if (writer_fd_ >= 0) ::close(writer_fd_);
    writer_fd_ = -1;
    sent_ = 0;
    shutter_release_.store(false, std::memory_order_relaxed);
    lens_heater_enable_.store(false, std::memory_order_relaxed);
}

void DeviceClient::set_capture_control(bool shutter_release, bool lens_heater_enable) {
    shutter_release_.store(shutter_release, std::memory_order_relaxed);
    lens_heater_enable_.store(lens_heater_enable, std::memory_order_relaxed);
}

bool DeviceClient::accepts(const bcl::serial_comm::AllInfo& info) const {
    const auto& c = info.send_data.capture_control;
    const auto& a = info.send_data.axes;
    const double last = info.server_info.last_vision_write_time;
    const double age = info.server_info.timestamp - last;
    if (info.mcu_data.gimbal_controllable != 2 ||
        !std::isfinite(age) || age < 0. || !neutral_targets(a)) return false;
    if (!sent_) return released(a) && capture_off(c) && (last == 0. || age >= 1.);
    // 请求异步入队，首条指令在服务端公布前仍会读到空闲快照。
    if (last < acquired_at_) return released(a) && capture_off(c) && info.server_info.timestamp - acquired_at_ < .015;
    if (a.yaw_small_mode != AXIS_MODE_TORQUE_ONLY || a.pitch_mode != AXIS_MODE_TORQUE_ONLY) return false;
    for (unsigned int i = 0; i < std::min<unsigned int>(sent_, history_.size()); ++i) {
        const auto& h = history_[i];
        if (a.yaw_big_torque == h.yaw_big_torque && a.yaw_small_torque == h.yaw_small_torque &&
            a.pitch_torque == h.pitch_torque && same_capture(c, capture_history_[i])) return true;
    }
    return false;
}

bool DeviceClient::read(DeviceSnapshot& snapshot) {
    bcl::serial_comm::AllInfo info{};
    if (!client_.vis_get_all_info(info)) {
        return false;
    }
    last_info_ = info;
    has_info_ = true;

    const bcl::com::mcu::ReceivePacket& mcu = info.mcu_data;
    snapshot.joints.angle[0] = mcu.yaw_big_position;
    snapshot.joints.angle[1] = mcu.roll_position;
    snapshot.joints.angle[2] = mcu.yaw_small_position;
    snapshot.joints.angle[3] = mcu.pitch_position;
    snapshot.joints.velocity[0] = mcu.yaw_big_velocity;
    snapshot.joints.velocity[1] = mcu.roll_velocity;
    snapshot.joints.velocity[2] = mcu.yaw_small_velocity;
    snapshot.joints.velocity[3] = mcu.pitch_velocity;
    snapshot.torque[0] = mcu.yaw_big_torque;
    snapshot.torque[1] = mcu.roll_torque;
    snapshot.torque[2] = mcu.yaw_small_torque;
    snapshot.torque[3] = mcu.pitch_torque;

    const bcl::com::imu::ReceivePacket& imu = info.imu_data;
    snapshot.imu.euler_yaw = imu.euler_yaw;
    snapshot.imu.euler_pitch = imu.euler_pitch;
    snapshot.imu.euler_roll = imu.euler_roll;
    snapshot.imu.gx = imu.gx;
    snapshot.imu.gy = imu.gy;
    snapshot.imu.gz = imu.gz;

    snapshot.server_time = info.server_info.timestamp;
    snapshot.mcu_receive_time = info.server_info.last_mcu_receive_time;
    snapshot.imu_receive_time = info.server_info.last_imu_receive_time;
    return true;
}

bool DeviceClient::write_torque(const double torque[4], int allowed_warnings, MotorLimit& limit,
                                TcrgDeviceWriteReview* review) {
    limit = {};
    if (review) *review = {};
    if (!force_ && !has_info_) return false;
    if (!force_ && writer_fd_ < 0) {
        writer_fd_ = ::shm_open(name_.c_str(), O_RDONLY | O_CLOEXEC, 0);
        if (writer_fd_ < 0 || ::flock(writer_fd_, LOCK_EX | LOCK_NB) != 0) {
            relinquish();
            return false;
        }
        acquired_at_ = seconds_now();
    }
    bcl::serial_comm::AllInfo latest{};
    const bool read_ok = client_.vis_get_all_info(latest);
    if (!read_ok) {
        if (!force_) return false;
        latest = last_info_;
    } else if (force_) {
        last_info_ = latest;
        has_info_ = true;
    }
    if (!force_) {
        if (!accepts(latest)) {
            if (!sent_) relinquish();
            return false;
        }
        const auto& m = latest.mcu_data;
        const auto& t = latest.server_info;
        const double now = seconds_now();
        if (!(now >= t.timestamp && now - t.last_mcu_receive_time <= .015 && now - t.last_imu_receive_time <= .015 &&
              now - last_info_.server_info.last_mcu_receive_time <= .015 && now - last_info_.server_info.last_imu_receive_time <= .015 &&
              t.timestamp >= t.last_mcu_receive_time && t.timestamp >= t.last_imu_receive_time &&
              m.roll_torque == 0. &&
              std::abs(torque[0]) <= 6.561 && torque[1] == 0. && std::abs(torque[2]) <= 2. && std::abs(torque[3]) <= 3.992)) return false;
        limit = motor_limit(m.yaw_small_position, m.pitch_position,
                            {m.yaw_big_velocity, m.yaw_small_velocity, m.pitch_velocity}, 8.,
                            std::max({m.yaw_big_temperature, m.roll_temperature,
                                      m.yaw_small_temperature, m.pitch_temperature}), m.roll_position, m.roll_velocity);
        if (limit.blocks_write(allowed_warnings, sent_ != 0)) return false;
        if (send(torque, false, latest)) {
            if (review) *review = {limit.warnings, m.roll_position, m.roll_velocity};
            return true;
        }
        // 通信故障优先，不能被同一帧的运动告警覆盖。
        limit = {};
        return false;
    }
    return send(torque, false, latest);
}

bool DeviceClient::release() {
    if (!sent_) {
        relinquish();
        return true;
    }
    bcl::serial_comm::AllInfo info{};
    const bool read_ok = client_.vis_get_all_info(info);
    if (force_) {
        if (!read_ok) info = last_info_;
        const double zero[4]{};
        send(zero, true, info);
        relinquish();
        return true;
    }
    bool confirmed = false;
    if (read_ok && accepts(info)) {
        const double zero[4]{};
        const double begin = seconds_now();
        if (send(zero, true, info)) {
            while (seconds_now() - begin < .05) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (client_.vis_get_all_info(info) && info.server_info.last_vision_write_time >= begin &&
                    info.server_info.last_mcu_receive_time > info.server_info.last_vision_write_time &&
                    released(info.send_data.axes) && capture_off(info.send_data.capture_control) &&
                    info.mcu_data.roll_torque == 0.) {
                    confirmed = true;
                    break;
                }
            }
        }
    }
    relinquish();
    return confirmed;
}

bool DeviceClient::send(const double torque[4], bool release, const bcl::serial_comm::AllInfo& latest) {
    bcl::serial_comm::VisWrite write{};
    // 接管后的首条指令保持拍摄通道关闭；之后按控制器期望值发送，交还时关闭。
    bcl::serial_comm::CaptureControlData capture{};
    if (!release && sent_ != 0) {
        capture.shutter_release = shutter_release_.load(std::memory_order_relaxed) ? 1 : 0;
        capture.lens_heater_enable = lens_heater_enable_.load(std::memory_order_relaxed) ? 1 : 0;
    }
    write.serial.capture_control = capture;
    write.vision_to_nav = latest.vis_to_nav;

    bcl::serial_comm::AxisControlData& axes = write.serial.axes;
    axes.yaw_big_mode = bcl::com::mcu::AXIS_MODE_TORQUE_ONLY;
    axes.yaw_big_target_position = 0.0;
    axes.yaw_big_target_velocity = 0.0f;
    axes.yaw_big_torque = static_cast<float>(torque[0]);
    axes.roll_mode = bcl::com::mcu::AXIS_MODE_TORQUE_ONLY;
    axes.roll_target_position = 0.0f;
    axes.roll_target_velocity = 0.0f;
    // roll 轴机械锁定，强制控制模式与正常运行路径都保持零力矩。
    axes.roll_torque = 0.0f;
    axes.yaw_small_mode = bcl::com::mcu::AXIS_MODE_TORQUE_ONLY;
    axes.yaw_small_target_position = 0.0f;
    axes.yaw_small_target_velocity = 0.0f;
    axes.yaw_small_torque = static_cast<float>(torque[2]);
    axes.pitch_mode = bcl::com::mcu::AXIS_MODE_TORQUE_ONLY;
    axes.pitch_target_position = 0.0f;
    axes.pitch_target_velocity = 0.0f;
    axes.pitch_torque = static_cast<float>(torque[3]);
    if (release) {
        axes.yaw_small_mode = bcl::com::mcu::AXIS_MODE_TORQUE_PLUS_PID;
        axes.pitch_mode = bcl::com::mcu::AXIS_MODE_TORQUE_PLUS_PID;
    }
    if (!client_.vis_write(write)) return false;
    if (!release) {
        const auto slot = sent_ % history_.size();
        history_[slot] = axes;
        capture_history_[slot] = capture;
        ++sent_;
    }
    return true;
}

}  // namespace device
}  // namespace tcrg
