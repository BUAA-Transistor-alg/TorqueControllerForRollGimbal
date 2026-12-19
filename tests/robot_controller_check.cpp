// 校验：RobotController 对外接口的启动、目标序列、拍摄控制输入、组合 set 与分组状态。
#include "RobotController.h"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

using namespace tcrg::control;
using namespace std::chrono_literals;

namespace {
void check(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}

template<class F>
RobotController::State wait_for(const RobotController& controller, F ready) {
    const auto deadline = std::chrono::steady_clock::now() + 4s;
    do {
        auto state = controller.getState();
        if (state.mpc.state == MpcState::Failed) throw std::runtime_error(state.mpc.message);
        if (ready(state)) return state;
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("未等到预期的异步状态");
}
}  // namespace

int main() {
    RobotController controller;
    auto state = controller.getState();
    check(state.mpc.state == MpcState::Idle && !state.mcu.valid && !state.imu.valid, "初始状态错误");

    controller.set_capture_control(true, false);
    auto capture = controller.capture_control();
    check(capture.shutter_release && !capture.lens_heater_enable, "布尔拍摄控制未记录");
    controller.set_capture_control(CaptureControl{false, true});
    capture = controller.capture_control();
    check(!capture.shutter_release && capture.lens_heater_enable, "结构体拍摄控制未记录");

    controller.start_simulation({0., 0., -.12});
    state = wait_for(controller, [](const auto& s) {
        return s.mpc.state == MpcState::Active && s.mpc.solution;
    });
    check(state.mpc.simulated && !state.mcu.valid && !state.imu.valid, "仿真状态错误");
    check(!state.chassis.valid && state.chassis.yaw_filter_time_constant == .03 &&
          state.chassis.tilt_filter_time_constant == 1. &&
          state.chassis.base_motion_time_constant == .03 &&
          state.chassis.base_yaw == state.mpc.solution->base_yaw &&
          state.chassis.base_yaw_rate == state.mpc.solution->base_yaw_rate &&
          state.chassis.absorbed_angle == std::array<double, 4>{},
          "仿真底盘滤波数据状态错误");

    // 目标范围保护已移除；超出旧范围的目标仍会提交并同时更新拍摄控制。
    controller.set_capture_control(false, false);
    const auto wide = controller.set(Axes{0., 1., -.1}, CaptureControl{true, true});
    check(wide != 0, "超出旧范围的目标被拒绝");
    capture = controller.capture_control();
    check(capture.shutter_release && capture.lens_heater_enable, "目标提交未更新拍摄控制");

    const auto id = controller.set({0.}, {0.}, {-.12}, CaptureControl{true, true});
    check(id != 0, "组合 set 未返回序号");
    state = wait_for(controller, [id](const auto& s) {
        return s.mpc.solution && s.mpc.solution->sequence_id == id;
    });
    capture = controller.capture_control();
    check(capture.shutter_release && capture.lens_heater_enable, "组合 set 未设置拍摄控制");
    check(state.mpc.simulated && state.mpc.frequency_hz >= 0., "解算频率无效");

    const auto stopped = controller.stop();
    check(stopped.state == MpcState::Stopped && stopped.simulated, "仿真相机停止状态错误");
    std::puts("RobotController 对外接口校验通过");
    return 0;
}
