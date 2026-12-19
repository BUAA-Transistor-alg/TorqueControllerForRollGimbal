#include "RobotController.h"

#include <utility>

namespace tcrg::control {

RobotController::RobotController() = default;
RobotController::~RobotController() = default;

void RobotController::start(std::string device) { mpc_.start(std::move(device)); }

void RobotController::start_simulation(Axes initial) { mpc_.start_simulation(initial); }

std::uint64_t RobotController::set_targets(std::vector<Axes> points) {
    return mpc_.set_targets(std::move(points));
}

std::uint64_t RobotController::set_targets(const std::vector<double>& big_yaw,
                                           const std::vector<double>& small_yaw,
                                           const std::vector<double>& pitch) {
    return mpc_.set_targets(big_yaw, small_yaw, pitch);
}

void RobotController::set_capture_control(const CaptureControl& capture) {
    shutter_release_.store(capture.shutter_release, std::memory_order_relaxed);
    lens_heater_enable_.store(capture.lens_heater_enable, std::memory_order_relaxed);
    mpc_.set_capture_control(capture.shutter_release, capture.lens_heater_enable);
}

void RobotController::set_capture_control(bool shutter_release, bool lens_heater_enable) {
    set_capture_control(CaptureControl{shutter_release, lens_heater_enable});
}

CaptureControl RobotController::capture_control() const {
    CaptureControl capture;
    capture.shutter_release = shutter_release_.load(std::memory_order_relaxed);
    capture.lens_heater_enable = lens_heater_enable_.load(std::memory_order_relaxed);
    return capture;
}

std::uint64_t RobotController::set(const Axes& target, const CaptureControl& capture) {
    return set(std::vector<Axes>{target}, capture);
}

std::uint64_t RobotController::set(std::vector<Axes> points, const CaptureControl& capture) {
    const auto id = mpc_.set_targets(std::move(points));
    set_capture_control(capture);
    return id;
}

std::uint64_t RobotController::set(const std::vector<double>& big_yaw,
                                   const std::vector<double>& small_yaw,
                                   const std::vector<double>& pitch,
                                   const CaptureControl& capture) {
    const auto id = mpc_.set_targets(big_yaw, small_yaw, pitch);
    set_capture_control(capture);
    return id;
}

RobotController::State RobotController::getState() const {
    State state;
    state.mpc = mpc_.latest();
    if (state.mpc.solution) state.chassis = state.mpc.solution->chassis;
    if (!state.mpc.feedback) return state;

    const auto& feedback = *state.mpc.feedback;
    const auto& info = feedback.all_info;
    const auto& mcu = info.mcu_data;
    state.mcu.valid = true;
    state.mcu.receive_time = feedback.mcu.receive_time;
    state.mcu.angle = feedback.mcu.angle;
    state.mcu.velocity = feedback.mcu.velocity;
    state.mcu.torque = feedback.mcu.torque;
    state.mcu.temperature = feedback.mcu.temperature;
    state.mcu.focus_distance = mcu.focus_distance;
    state.mcu.chassis_imu_yaw = mcu.chassis_imu_yaw;
    state.mcu.chassis_imu_omega = mcu.chassis_imu_omega;
    state.mcu.mark = mcu.mark;
    state.mcu.color = mcu.color;
    state.mcu.tracking_switch = mcu.tracking_switch;
    state.mcu.gimbal_controllable = mcu.gimbal_controllable;
    state.mcu.roll_torque_mode = feedback.mcu.roll_torque_mode;
    state.mcu.roll_command = feedback.mcu.roll_command;

    const auto& imu = info.imu_data;
    state.imu.valid = true;
    state.imu.receive_time = feedback.imu.receive_time;
    state.imu.euler_yaw = feedback.imu.euler_yaw;
    state.imu.euler_pitch = feedback.imu.euler_pitch;
    state.imu.euler_roll = feedback.imu.euler_roll;
    state.imu.gx = imu.gx;
    state.imu.gy = imu.gy;
    state.imu.gz = imu.gz;
    state.imu.ax = imu.ax;
    state.imu.ay = imu.ay;
    state.imu.az = imu.az;
    state.imu.dt_one_tenth_ms = imu.dt_one_tenth_ms;
    return state;
}

MpcSnapshot RobotController::latest() const { return mpc_.latest(); }

MpcSnapshot RobotController::stop() { return mpc_.stop(); }

}  // namespace tcrg::control
