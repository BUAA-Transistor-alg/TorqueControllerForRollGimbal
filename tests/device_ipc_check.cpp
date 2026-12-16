// 校验：device_ipc.h 在共享内存名字非法与服务端缺席时的失败路径、句柄生命周期，
// 倾斜滤波时间常数与 roll 固定配置接口的参数校验，以及 roll 固定模式下的力矩屏蔽。
//
// 程序不依赖本机是否运行串口通信服务端：用到的共享内存名字永不创建。
#include <cmath>
#include <cstdio>

#include "device_ipc/device_ipc.h"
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

    const double torque[4] = {0.0, 0.0, 0.0, 0.0};
    if (tcrg_device_ipc_write_torque(device, torque) == 0) {
        printf("[失败] tcrg_device_ipc_write_torque：服务端缺席时期望返回非 0，实际返回 0\n");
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
    tcrg_device_ipc_destroy(device);
    return ok;
}

// 检查 4：roll 固定模式下的力矩屏蔽，其余分量与关闭模式后的写入保持不变
bool check_roll_torque_mask() {
    bool ok = true;
    double torque[4] = {1.0, 2.0, 3.0, 4.0};
    tcrg::device::mask_locked_roll_torque(torque, false);
    if (torque[1] != 2.0) {
        printf("[失败] roll 未固定时力矩被改动：roll = %.3f，期望 2.000\n", torque[1]);
        ok = false;
    }
    tcrg::device::mask_locked_roll_torque(torque, true);
    const double expected[4] = {1.0, 0.0, 3.0, 4.0};
    for (int index = 0; index < 4; ++index) {
        if (torque[index] != expected[index]) {
            printf("[失败] roll 固定后的力矩屏蔽：第 %d 个分量 %.3f，期望 %.3f\n",
                   index, torque[index], expected[index]);
            ok = false;
        }
    }
    double nan_torque[4] = {0.1, std::nan(""), 0.2, 0.3};
    tcrg::device::mask_locked_roll_torque(nan_torque, true);
    if (nan_torque[1] != 0.0) {
        printf("[失败] roll 固定时非有限 roll 分量未被置零\n");
        ok = false;
    }
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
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
