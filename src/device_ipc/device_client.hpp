#pragma once

// 现场设备 IPC 客户端：只使用 vendor/BirdCamLink/ipc_client 中的 SerialCommClient，
// 只调用 vis_get_all_info 与 vis_write，不调用跟踪控制部分。
// 本头文件依赖 BirdCamLink 的公开头文件，属于库内部实现。

#include <array>
#include <atomic>
#include <string>

#include "SerialCommClient.hpp"
#include "serial_comm/SerialCommTypes.hpp"

#include "device_ipc/chassis_pose.hpp"
#include "device_ipc/motor_limits.hpp"

namespace tcrg {
namespace device {

// 一次完整快照里环境需要的测量量
struct DeviceSnapshot {
    JointMeasurement joints;
    ImuMeasurement imu;
    double torque[4] = {0.0, 0.0, 0.0, 0.0};
    double server_time = 0.0;
    double mcu_receive_time = 0.0;
    double imu_receive_time = 0.0;
};

class DeviceClient {
public:
    explicit DeviceClient(const std::string& shm_name);

    // 读取一帧快照；服务端未就绪时返回 false
    bool read(DeviceSnapshot& snapshot);

    ~DeviceClient();
    DeviceClient(const DeviceClient&) = delete;
    DeviceClient& operator=(const DeviceClient&) = delete;

    // 只读句柄不会占用写入权。首次发送前取得独占锁，退出时恢复电控内环。
    bool write_torque(const double torque[4], int allowed_warnings, MotorLimit& limit, TcrgDeviceWriteReview* review);
    bool release();
    // 强制控制模式：跳过控制权、数据时效、力矩/温度/行程、回显和独占锁检查，持续尝试写入。
    void set_force_control(bool force) { force_ = force; }
    bool force_control() const { return force_; }
    // 设置拍摄控制期望值。首次成功写入固定发送关闭值，之后从下一次写入开始生效；
    // 交还时发送关闭值并清除期望值。
    void set_capture_control(bool shutter_release, bool lens_heater_enable);
    const bcl::serial_comm::AllInfo& feedback() const { return last_info_; }

private:
    bool send(const double torque[4], bool release, const bcl::serial_comm::AllInfo& latest);
    bool accepts(const bcl::serial_comm::AllInfo& info) const;
    void relinquish();
    const std::string name_;
    int writer_fd_ = -1;
    double acquired_at_ = 0.;
    std::array<bcl::serial_comm::AxisControlData, 4> history_{};
    std::array<bcl::serial_comm::CaptureControlData, 4> capture_history_{};
    unsigned int sent_ = 0;
    std::atomic<bool> shutter_release_{false};
    std::atomic<bool> lens_heater_enable_{false};
    bcl::serial_comm::SerialCommClient client_;
    bcl::serial_comm::AllInfo last_info_{};
    bool has_info_ = false;
    bool force_ = false;
};

}  // namespace device
}  // namespace tcrg
