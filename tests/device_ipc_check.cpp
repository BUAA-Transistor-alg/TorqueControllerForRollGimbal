// 校验：device_ipc.h 在共享内存名字非法与服务端缺席时的失败路径、句柄生命周期，
// 倾斜滤波时间常数与 roll 固定配置接口的参数校验，以及 roll 固定模式下的力矩屏蔽。
//
// 程序不依赖本机是否运行串口通信服务端：用到的共享内存名字永不创建。
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "device_ipc/all_info.hpp"
#include "device_ipc/field_calibration.hpp"
#include "device_ipc/motor_limits.hpp"
#include "device_ipc/roll_torque.hpp"

namespace {

constexpr double kSampleTimeout = 0.05;

bool has_text(const char* text) { return text != nullptr && text[0] != '\0'; }

// 检查 1：不以 / 开头的共享内存名字必须被拒绝，并留下错误说明
bool check_rejected_name(const char* shm_name) {
    bool ok = true;
    TcrgDevice* device = tcrg_device_ipc_create(shm_name, kSampleTimeout);
    if (device != nullptr) {
        printf("[失败] tcrg_device_ipc_create(\"%s\")：期望返回 NULL，实际返回非 NULL\n", shm_name);
        tcrg_device_ipc_destroy(device);
        ok = false;
    }
    const char* error = tcrg_device_ipc_last_error();
    if (!has_text(error)) {
        printf("[失败] 共享内存名字 \"%s\" 被拒绝后 tcrg_device_ipc_last_error：期望非空文本，实际 %s\n",
               shm_name, error == nullptr ? "NULL" : "空字符串");
        ok = false;
    }
    return ok;
}

// 检查 2：服务端缺席时创建仍成功，更新与写入失败，重置不崩溃，销毁一次
bool check_absent_server() {
    bool ok = true;
    const char* shm_name = "/tcrg_device_ipc_check_absent";

    TcrgDevice* device = tcrg_device_ipc_create(shm_name, kSampleTimeout);
    if (device == nullptr) {
        printf("[失败] tcrg_device_ipc_create(\"%s\")：期望返回非 NULL，实际返回 NULL，错误为 %s\n",
               shm_name, tcrg_device_ipc_last_error());
        return false;
    }

    TcrgDeviceObservation observation{};
    if (tcrg_device_ipc_update(device, &observation) == 0) {
        printf("[失败] tcrg_device_ipc_update：服务端缺席时期望返回非 0，实际返回 0\n");
        ok = false;
    }
    const char* update_error = tcrg_device_ipc_last_error();
    if (!has_text(update_error)) {
        printf("[失败] 服务端缺席时 tcrg_device_ipc_update 失败后 tcrg_device_ipc_last_error：期望非空文本，"
               "实际 %s\n",
               update_error == nullptr ? "NULL" : "空字符串");
        ok = false;
    }

    try {
        tcrg::device::last_all_info(device);
        printf("[失败] 更新失败后返回了串口通信快照\n");
        ok = false;
    } catch (const std::logic_error& error) {
        ok = ok && has_text(error.what());
    }
    TcrgImuFeedback imu{};
    if (!tcrg_device_ipc_imu_feedback(device, &imu) || !tcrg_device_ipc_imu_feedback(device, nullptr) ||
        !tcrg_device_ipc_imu_feedback(nullptr, &imu)) {
        printf("[失败] 缺少有效快照时返回了 IMU 数据\n");
        ok = false;
    }
    const double torque[4] = {0.0, 0.0, 0.0, 0.0};
    if (tcrg_device_ipc_write_torque(device, torque) == 0) {
        printf("[失败] tcrg_device_ipc_write_torque：服务端缺席时期望返回非 0，实际返回 0\n");
        ok = false;
    }

    int overspeed = 1;
    if (tcrg_device_ipc_write_torque_warn_overspeed(device, torque, &overspeed) == 0 || overspeed ||
        tcrg_device_ipc_write_torque_warn_overspeed(device, torque, nullptr) == 0) {
        printf("[失败] 允许超速告警时接受了无效设备快照或空输出参数\n");
        ok = false;
    }
    int warnings = -1;
    if (tcrg_device_ipc_write_torque_warn_motion(device, torque, &warnings) == 0 || warnings ||
        tcrg_device_ipc_write_torque_warn_motion(device, torque, nullptr) == 0) {
        printf("[失败] 允许运动告警时接受了无效设备快照或空输出参数\n");
        ok = false;
    }
    TcrgDeviceWriteReview review{1, 1., 1.};
    if (tcrg_device_ipc_write_torque_review_motion(device, torque, &review) == 0 ||
        review.warnings || review.roll_angle || review.roll_speed ||
        tcrg_device_ipc_write_torque_review_motion(device, torque, nullptr) == 0) {
        printf("[失败] 发送失败后残留了复核结果或允许省略结果\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_force_control(device, 1) != 0 ||
        tcrg_device_ipc_set_force_control(device, 0) != 0 ||
        tcrg_device_ipc_set_force_control(nullptr, 1) != 1) {
        printf("[失败] 强制控制开关参数处理错误\n");
        ok = false;
    }
    if (tcrg_device_ipc_has_update(device) != 0) {
        printf("[失败] 无有效快照时报告了有效更新\n");
        ok = false;
    }
    if (tcrg_device_ipc_release(device) != 0 || tcrg_device_ipc_release(device) != 0) {
        printf("[失败] 只读句柄交还操作应无副作用\n");
        ok = false;
    }
    tcrg_device_ipc_reset(device);
    tcrg_device_ipc_destroy(device);
    return ok;
}

// 检查 3：倾斜时间常数、yaw 时间常数与 roll 固定配置接口的参数校验
bool check_solver_configuration() {
    bool ok = true;
    TcrgDevice* device = tcrg_device_ipc_create("/tcrg_device_ipc_check_config", kSampleTimeout);
    if (device == nullptr) {
        printf("[失败] check_solver_configuration：创建现场设备句柄失败，错误为 %s\n",
               tcrg_device_ipc_last_error());
        return false;
    }
    if (tcrg_device_ipc_set_tilt_time_constant(device, 0.2) != 0) {
        printf("[失败] 合法的倾斜时间常数被拒绝：%s\n", tcrg_device_ipc_last_error());
        ok = false;
    }
    if (tcrg_device_ipc_set_tilt_time_constant(device, 0.0) == 0) {
        printf("[失败] 倾斜时间常数 0 被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_tilt_time_constant(device, -1.0) == 0) {
        printf("[失败] 负倾斜时间常数被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_tilt_time_constant(device, std::nan("")) == 0) {
        printf("[失败] 非有限的倾斜时间常数被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_yaw_time_constant(device, 0.2) != 0) {
        printf("[失败] 合法的 yaw 时间常数被拒绝：%s\n", tcrg_device_ipc_last_error());
        ok = false;
    }
    if (tcrg_device_ipc_set_yaw_time_constant(device, 0.0) == 0) {
        printf("[失败] yaw 时间常数 0 被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_yaw_time_constant(device, -1.0) == 0) {
        printf("[失败] 负 yaw 时间常数被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_yaw_time_constant(device, std::nan("")) == 0) {
        printf("[失败] 非有限的 yaw 时间常数被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_roll_lock(device, -0.2) != 0) {
        printf("[失败] 合法的固定 roll 角被拒绝：%s\n", tcrg_device_ipc_last_error());
        ok = false;
    }
    if (tcrg_device_ipc_set_roll_lock(device, std::nan("")) == 0) {
        printf("[失败] 非有限的固定 roll 角被接受\n");
        ok = false;
    }
    if (tcrg_device_ipc_clear_roll_lock(device) != 0) {
        printf("[失败] 关闭 roll 固定模式失败\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_tilt_time_constant(nullptr, 0.2) != 1) {
        printf("[失败] 空句柄的倾斜时间常数接口没有返回参数错误\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_yaw_time_constant(nullptr, 0.2) != 1) {
        printf("[失败] 空句柄的 yaw 时间常数接口没有返回参数错误\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_roll_lock(nullptr, 0.0) != 1) {
        printf("[失败] 空句柄的 roll 固定接口没有返回参数错误\n");
        ok = false;
    }
    if (tcrg_device_ipc_clear_roll_lock(nullptr) != 1) {
        printf("[失败] 空句柄的关闭 roll 固定接口没有返回参数错误\n");
        ok = false;
    }
    if (tcrg_device_ipc_set_capture_control(device, 1, 0) != 0 ||
        tcrg_device_ipc_set_capture_control(device, 0, 1) != 0 ||
        tcrg_device_ipc_set_capture_control(device, 0, 0) != 0) {
        printf("[失败] 合法的拍摄控制输入被拒绝：%s\n", tcrg_device_ipc_last_error());
        ok = false;
    }
    if (tcrg_device_ipc_set_capture_control(device, 2, 0) != 1 ||
        tcrg_device_ipc_set_capture_control(device, 0, -1) != 1 ||
        tcrg_device_ipc_set_capture_control(nullptr, 0, 0) != 1) {
        printf("[失败] 非法拍摄控制输入或空句柄没有被拒绝\n");
        ok = false;
    }
    tcrg_device_ipc_destroy(device);
    return ok;
}

// 检查 4：写入前始终屏蔽 roll，其余分量保持不变。
bool check_roll_torque_mask() {
    bool ok = true;
    double torque[4] = {1.0, 2.0, 3.0, 4.0};
    tcrg::device::mask_locked_roll_torque(torque);
    const double expected[4] = {1.0, 0.0, 3.0, 4.0};
    for (int index = 0; index < 4; ++index) {
        if (torque[index] != expected[index]) {
            printf("[失败] roll 固定后的力矩屏蔽：第 %d 个分量 %.3f，期望 %.3f\n",
                   index, torque[index], expected[index]);
            ok = false;
        }
    }
    double nan_torque[4] = {0.1, std::nan(""), 0.2, 0.3};
    tcrg::device::mask_locked_roll_torque(nan_torque);
    if (nan_torque[1] != 0.0) {
        printf("[失败] roll 固定时非有限 roll 分量未被置零\n");
        ok = false;
    }
    return ok;
}

bool check_motor_limits() {
    using tcrg::device::motor_limit;
    const double invalid = std::nan("");
    if (motor_limit(-1.0522, -.4956, {-8., 8., -8.}, 8., 64, .024, -8.) ||
        motor_limit(1.0046, .268, {8., -8., 8.}, 8., 64, .024, 8.)) return false;
    for (const double yaw : {-1.05221, 1.00461, 5.21247, invalid})
        if (!motor_limit(yaw, 0., {}, 8., 20, .024, 0.)) return false;
    for (const double pitch : {-.49561, .26801, invalid})
        if (!motor_limit(0., pitch, {}, 8., 20, .024, 0.)) return false;
    for (int axis = 0; axis < 3; ++axis) {
        std::array<double, 3> speed{};
        for (const double value : {-8.001, 8.001, invalid}) {
            speed[axis] = value;
            const auto limit = motor_limit(0., 0., speed, 8., 20, .024, 0.);
            if (!limit || !limit.blocks_write(0, true) || !limit.blocks_write(TCRG_DEVICE_WARN_MOTION, false) ||
                limit.blocks_write(TCRG_DEVICE_WARN_SPEED, true) == std::isfinite(value) ||
                limit.blocks_write(TCRG_DEVICE_WARN_MOTION, true) == std::isfinite(value)) return false;
        }
    }
    for (double yaw : {-1.05221, 0., 1.00461}) for (double pitch : {-.49561, 0., .269851}) {
        for (double position : {.017, .024, .031}) for (double speed : {-8.001, 0., 8.001}) {
            const int flags = (yaw ? TCRG_DEVICE_WARN_SMALL_YAW : 0) | (pitch ? TCRG_DEVICE_WARN_PITCH : 0) |
                              (position != .024 ? TCRG_DEVICE_WARN_ROLL_ANGLE : 0) |
                              (speed ? TCRG_DEVICE_WARN_ROLL_SPEED : 0);
            if (!flags) continue;
            for (double rate : {0., -9.}) {
                const auto limit = motor_limit(yaw, pitch, {0., 0., rate}, 8., 64, position, speed);
                if (!limit || limit.warnings != (flags | (rate ? TCRG_DEVICE_WARN_SPEED : 0)) ||
                    !limit.blocks_write(0, true) || !limit.blocks_write(TCRG_DEVICE_WARN_SPEED, true) ||
                    !limit.blocks_write(TCRG_DEVICE_WARN_MOTION, false) || limit.blocks_write(TCRG_DEVICE_WARN_MOTION, true))
                    return false;
            }
        }
    }
    const auto hot = motor_limit(1.01, .269851, {10., 0., 0.}, 8., 65, .031, 8.01);
    for (const auto& fault : {hot, motor_limit(5.21247, .269851, {9., 0., 0.}, 8., 20, .031, -9.),
                              motor_limit(-1.06, -5.2, {}, 8., 20, .031, 0.),
                              motor_limit(invalid, .269851, {}, 8., 20, .024, 0.),
                              motor_limit(1.01, .269851, {invalid, 0., 0.}, 8., 20, .031, 8.5),
                              motor_limit(0., .269851, {}, 8., 20, invalid, 8.5),
                              motor_limit(0., .269851, {}, 8., 20, .031, invalid)})
        if (fault.warnings || !fault.blocks_write(TCRG_DEVICE_WARN_MOTION, true)) return false;
    const auto fast = motor_limit(0., 0., {0., 0., -8.25}, 8., 20, .024, 0.);
    const auto fault = motor_limit(0., invalid, {9., 0., 0.}, 8., 65, .024, 0.);
    return hot && hot.measured == 65 && fast && fast.measured == -8.25 &&
           fast.message().find("-8.250000 rad/s") != std::string::npos &&
           fault && !std::isfinite(fault.measured);
}

bool check_calibration() {
    using namespace tcrg::device;
    constexpr double h = 1.e-6;
    if (std::abs(calibrated_pitch(0., 0., 0., 0.).angle + .0351408) > 1.e-10) return false;
    for (double s : {-1.0522, -.571, -.42, 0., .23, .551, 1.0046}) {
        if (calibrated_pitch(s, .198, 0., 0.).angle < .153 ||
            calibrated_pitch(s, -.4256, 0., 0.).angle > -.4256) return false;
        for (double p : {-.4956, -.388, -.21, 0., .167, .188, .268}) {
            const auto f = calibrated_pitch(s, p, .51, -.73);
            const double before = calibrated_pitch(s-.51*h, p+.73*h, 0., 0.).angle;
            const double after = calibrated_pitch(s+.51*h, p-.73*h, 0., 0.).angle;
            const double gain = calibrated_pitch(s, p, 0., 1.).velocity;
            if (!(std::abs(f.velocity - (after-before)/(2.*h)) < 1.e-7 &&
                  gain > .95 && gain < 1.05 && std::abs(f.angle-p) < .048)) return false;
            JointMeasurement joints{{0., .024, s, p}, {0., .1, .51, -.73}};
            ImuMeasurement imu{};
            imu.euler_pitch = f.angle;
            imu.euler_roll = std::asin(std::sin(f.roll_projection)/std::cos(imu.euler_pitch));
            calibrate_measurement(imu, joints);
            const double projection = std::sin(imu.euler_roll)*std::cos(imu.euler_pitch);
            if (joints.angle[1] != kCalibratedRoll || joints.velocity[1] != 0. ||
                joints.angle[3] != f.angle || joints.velocity[3] != f.velocity ||
                std::abs(projection - std::sin(kCalibratedRoll)*std::cos(s)) > 1.e-12) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    bool ok = check_calibration();
    if (!ok) printf("[失败] 多姿态标定、速度或重力投影错误\n");
    if (!check_rejected_name("")) {
        ok = false;
    }
    if (!check_rejected_name("tcrg_device_ipc_check_relative")) {
        ok = false;
    }
    if (!check_absent_server()) {
        ok = false;
    }
    if (!check_solver_configuration()) {
        ok = false;
    }
    if (!check_motor_limits()) {
        printf("[失败] 电机行程、速度或温度保护边界错误\n");
        ok = false;
    }
    if (!check_roll_torque_mask()) {
        ok = false;
    }
    if (!ok) {
        printf("校验失败\n");
        return 1;
    }
    printf("校验通过\n");
    return 0;
}
