#include "gimbal_control/mpc_controller.hpp"
#include "device_ipc/field_calibration.hpp"
#include "control_authority_target.hpp"
#include "mpc_session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>

using namespace tcrg::control;
using namespace std::chrono_literals;

namespace {
void check(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}

template<class F>
void invalid(F call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("接收了非法输入");
}

template<class F>
MpcSnapshot wait_for(const MpcController& controller, F ready) {
    const auto deadline = std::chrono::steady_clock::now()+4s;
    do {
        auto snapshot = controller.latest();
        if (snapshot.state == MpcState::Failed) throw std::runtime_error(snapshot.message);
        if (ready(snapshot)) return snapshot;
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("未等到预期的异步状态");
}

void check_targets() {
    detail::TargetSequence sequence;
    const Axes initial{.7, .3, -.1};
    const auto hold = sequence.sample(initial, .7);
    check(!hold.sequence && hold.points.front() == initial && hold.points.back() == initial, "启动保持错误");
    std::uint64_t last_id = 0;
    for (int count : {1, 2, 19, 20, 21, 67, 1201}) {
        std::vector<Axes> input;
        const double turn = 2.*std::acos(-1.);
        for (int i = 0; i < count; ++i) input.push_back({std::remainder(3.13+.014*i, turn), .0001*i, -.0002*i});
        const auto id = sequence.replace(input);
        check(id == ++last_id, "替换未分配新序号");
        for (int offset = 0; offset < 2*count + 12; ++offset) {
            const auto window = sequence.sample(initial, 3.13+.007*offset);
            check(window.sequence == id && window.offset == static_cast<unsigned>(std::min(offset, 2*count-1)),
                  "序列起点或步数错误");
            for (int i = 0; i < kSteps; ++i) {
                const auto t = std::clamp(.5*(offset+i-1), 0., count-1.);
                const auto& q = window.points[i];
                check(std::abs(q[0]-(3.13+.014*t)) < 1.e-10 && std::abs(q[1]-.0001*t) < 1.e-12 &&
                      std::abs(q[2]+.0002*t) < 1.e-12, "半步插值、圈数展开或末点复制错误");
            }
            if (offset+kSteps >= 2*count) check(window.rolling < 0, "终点仍在外推");
        }
    }
    const double yaw = 4.*std::acos(-1.)+.01;
    sequence.replace({{0., 0., 0.}, {.001, .01, -.02}});
    check(std::abs(sequence.sample(initial, yaw).points[0][0] - (yaw-.01)) < 1.e-12, "替换时丢失圈数");
    const auto id = sequence.replace({{.3, .2, -.1}, {.4, .3, -.2}});
    const auto frame = sequence.sample(initial, .3);
    check(frame.sequence == id && !frame.offset && frame.points[0] == Axes{.3, .2, -.1} &&
          frame.points[1] == frame.points[0] && frame.points[3] == Axes{.4, .3, -.2}, "新目标未从第一点开始");
}

void check_world_targets() {
    detail::TargetSequence sequence;
    constexpr double pi = 3.141592653589793;
    const double joint = .2, base = .8, rate = .3, accel = .4;
    const double world = base + joint;
    const auto id = sequence.replace({{world, .1, -.1}, {world + .02, .12, -.12}});
    check(id == 1, "世界系目标替换失败");
    const auto window = sequence.sample({0., 0., 0.}, joint, base, rate, accel);
    for (int i = 0; i < 4; ++i) {
        const double t = (i + 1) * kTick;
        const double target = i < 2 ? world : i == 2 ? world + .01 : world + .02;
        const double expected = target - (base + rate * t + .5 * accel * t * t);
        check(std::abs(window.points[i][0] - expected) < 1.e-12, "世界系大 yaw 目标未按底盘外推换算");
    }
    // 输入可跨任意圈数；首次采样按当前世界系方位角取最近等效角。
    const auto shifted = sequence.replace({{world + 2. * pi, .1, -.1}});
    check(shifted == 2, "任意圈数的世界系目标被拒绝");
    const auto wrap = sequence.sample({0., 0., 0.}, joint, base, 0., 0.);
    check(std::abs(wrap.points[0][0] - joint) < 1.e-12, "世界系目标未对齐到当前圈数");
}

// 底盘以恒定角速度旋转、目标保持同一世界系方位角时，大 yaw 关节应反向补偿；
// 速度阻尼使用世界系角速度，电机限幅仍按关节速度。
void check_world_base_motion() {
    std::unique_ptr<TcrgContext, decltype(&tcrg_context_destroy)> context(tcrg_context_create(1), tcrg_context_destroy);
    check(context != nullptr, "创建旋转底盘测试上下文失败");
    constexpr double base_rate = .5;
    Scene scene{context.get(), &detail::field_model(), tcrg::device::kCalibratedRoll, {},
                {{}, 0., base_rate, 0.}};
    TcrgRollLockedState state{{0., 0., -.12}, {}};
    Axes zero{}, applied{};
    check(tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain,
          &scene.base, &state, zero.data(), applied.data()) == 0, "旋转底盘初始支撑力矩计算失败");
    detail::TargetSequence sequence;
    check(sequence.replace({{0., 0., -.12}}) == 1, "旋转底盘世界系目标提交失败");
    PreviewServo servo;
    servo.reset(state, applied, detail::field_limits);
    double base_yaw = 0.;
    double worst_world = 0., worst_rate = 0.;
    for (int i = 0; i < 800; ++i) {
        const Axes held{state.angle[0], state.angle[1], state.angle[2]};
        const auto window = sequence.sample(held, state.angle[0], base_yaw, base_rate, 0.);
        const Axes command = servo.command(scene, state, window.points);
        TcrgRollLockedState next{};
        check(tcrg_roll_locked_forward_step(scene.context, scene.model, scene.roll, &scene.terrain,
              &scene.base, &state, command.data(), kTick, 1, &next) == 0, "旋转底盘正推失败");
        state = next;
        base_yaw += base_rate * kTick;
        scene.base.yaw = base_yaw;
        if (i >= 500) {
            worst_world = std::max(worst_world, std::abs(base_yaw + state.angle[0]));
            worst_rate = std::max(worst_rate, std::abs(base_rate + state.velocity[0]));
        }
    }
    check(worst_world < .02 && worst_rate < .05, "底盘旋转时大 yaw 未保持世界系方位角");
    // 电机限幅仍检查关节角速度，不把世界系速度当成电机速度。
    check(std::abs(state.velocity[0]) < 2.3 && std::abs(state.velocity[0] + base_rate) < .05,
          "旋转底盘下关节速度或世界系速度异常");
}

void check_joint_reference_speed() {
    std::unique_ptr<TcrgContext, decltype(&tcrg_context_destroy)> context(tcrg_context_create(1), tcrg_context_destroy);
    check(context != nullptr, "创建旋转底盘速度测试上下文失败");
    constexpr double base_rate = 3.;
    Scene scene{context.get(), &detail::field_model(), tcrg::device::kCalibratedRoll, {},
                {{}, 0., base_rate, 0.}};
    TcrgRollLockedState state{};
    Axes zero{}, applied{};
    check(tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain,
          &scene.base, &state, zero.data(), applied.data()) == 0, "旋转底盘速度测试初始力矩失败");
    PreviewServo servo;
    servo.reset(state, applied, detail::field_limits);
    // 目标世界系速度 10 rad/s，关节目标速度 7 rad/s；参考速度按电机/关节速度限制到 2.3 rad/s。
    Samples targets{};
    for (int i = 0; i < kSteps; ++i) targets[i] = {7.*(i+1)*kTick, 0., 0.};
    double max_reference = 0.;
    for (int n = 0; n < 400; ++n) {
        for (int i = 0; i < kSteps; ++i) targets[i][0] += 7.*kTick;
        servo.command(scene, state, targets);
        max_reference = std::max(max_reference, servo.reference_velocity()[0]);
    }
    check(max_reference <= 2.3 + 1.e-9 && max_reference > 2.2, "大 yaw 参考速度未按电机速度限制");
}

void check_authority_target() {
    const double base_yaw = .7, base_rate = .4, base_accel = .2;
    const auto base_future = [&](int i) {
        const double time = (i + 1) * kTick;
        return base_yaw + base_rate*time + .5*base_accel*time*time;
    };
    const auto held_target = [&](const Axes& actual, int i) {
        return Axes{base_yaw + actual[0] - base_future(i), actual[1], actual[2]};
    };
    detail::ControlAuthorityTarget authority;
    Samples control{};
    for (int i = 0; i < kSteps; ++i) control[i] = {.20 + .002*i, -.10 + .001*i, .05 - .0005*i};
    Samples targets = control;
    const Axes actual{.9, .2, -.3};
    // 启动时已有主机控制权：不插值，控制目标保持原值。
    check(!authority.apply(true, actual, base_yaw, base_rate, base_accel, 0., targets),
          "初始控制目标被改写");
    for (int i = 0; i < kSteps; ++i) check(targets[i] == control[i], "初始控制目标被改写");

    // 失去控制权：大 yaw 保持当前对地角，小 yaw、pitch 保持实际关节角。
    const Axes moved{1.1, .25, -.35};
    targets = control;
    check(authority.apply(false, moved, base_yaw, base_rate, base_accel, .5, targets),
          "失去控制权时未进入保持");
    for (int i = 0; i < kSteps; ++i)
        check(targets[i] == held_target(moved, i), "失去控制权时目标未保持当前对地角");
    // 保持期间每拍跟随当前实际角，底盘运动时大 yaw 关节目标反向补偿。
    const Axes held{1.3, .3, -.4};
    targets = control;
    check(authority.apply(false, held, base_yaw, base_rate, base_accel, .6, targets),
          "保持期间未更新实际角");
    for (int i = 0; i < kSteps; ++i) {
        check(targets[i] == held_target(held, i), "保持期间目标未跟随当前对地角");
        check(std::abs(targets[i][0] + base_future(i) - (base_yaw + held[0])) < 1.e-12,
              "保持期间大 yaw 对地角发生变化");
    }

    // false -> true：大 yaw 在对地角上、小 yaw 与 pitch 在关节角上 1 s 内线性插值到控制值。
    targets = control;
    check(authority.apply(true, held, base_yaw, base_rate, base_accel, .7, targets),
          "恢复控制权时未进入插值");
    for (int i = 0; i < kSteps; ++i) check(targets[i] == held_target(held, i), "恢复起点不是保持值");
    const Axes current{1.35, .32, -.42};
    targets = control;
    check(authority.apply(true, current, base_yaw, base_rate, base_accel, 1.2, targets),
          "恢复控制权 0.5 s 时应仍在插值");
    for (int i = 0; i < kSteps; ++i) {
        const double held_world = base_yaw + current[0];
        const double expected_world = held_world +
            .5*((control[i][0] + base_future(i)) - held_world);
        check(std::abs(targets[i][0] - (expected_world - base_future(i))) < 1.e-12,
              "恢复控制权大 yaw 对地角插值错误");
        for (int j = 1; j < 3; ++j)
            check(std::abs(targets[i][j] - (current[j] + .5*(control[i][j]-current[j]))) < 1.e-12,
                  "恢复控制权小 yaw 或 pitch 插值错误");
    }
    targets = control;
    check(!authority.apply(true, current, base_yaw, base_rate, base_accel, 1.7, targets),
          "恢复 1 s 后仍处于插值");
    for (int i = 0; i < kSteps; ++i) check(targets[i] == control[i], "恢复后目标未回到控制值");

    // 再次失去控制权会中止插值并重新保持当前对地角。
    targets = control;
    check(authority.apply(false, current, base_yaw, base_rate, base_accel, 1.8, targets),
          "再次失去控制权时未保持");
    for (int i = 0; i < kSteps; ++i)
        check(targets[i] == held_target(current, i), "再次失去控制权时目标错误");
    targets = control;
    check(authority.apply(true, current, base_yaw, base_rate, base_accel, 1.9, targets),
          "再次恢复时未从当前对地角开始");
    for (int i = 0; i < kSteps; ++i)
        check(targets[i] == held_target(current, i), "再次恢复起点错误");
    const Axes next{1.4, .33, -.43};
    targets = control;
    check(authority.apply(true, next, base_yaw, base_rate, base_accel, 2.4, targets),
          "再次恢复 0.5 s 时应仍在插值");
    for (int i = 0; i < kSteps; ++i) {
        const double held_world = base_yaw + next[0];
        const double expected_world = held_world +
            .5*((control[i][0] + base_future(i)) - held_world);
        check(std::abs(targets[i][0] - (expected_world - base_future(i))) < 1.e-12,
              "再次恢复大 yaw 对地角插值错误");
        for (int j = 1; j < 3; ++j)
            check(std::abs(targets[i][j] - (next[j] + .5*(control[i][j]-next[j]))) < 1.e-12,
                  "再次恢复小 yaw 或 pitch 插值错误");
    }

    // 启动时失去控制权，随后恢复。
    detail::ControlAuthorityTarget fresh;
    targets = control;
    check(fresh.apply(false, actual, base_yaw, base_rate, base_accel, 0., targets),
          "初始失权时未保持");
    for (int i = 0; i < kSteps; ++i) check(targets[i] == held_target(actual, i), "初始失权目标错误");
    targets = control;
    check(fresh.apply(true, actual, base_yaw, base_rate, base_accel, .25, targets),
          "初始失权后恢复未进入插值");
    for (int i = 0; i < kSteps; ++i) check(targets[i] == held_target(actual, i), "初始恢复起点错误");
}

void check_feedback_copy() {
    // 直接对 BirdCamLink 的原生结构验证六组字段的复制和快照的生命周期。
    bcl::serial_comm::AllInfo info{};
    info.send_data.axes.roll_mode = bcl::com::mcu::AXIS_MODE_TORQUE_ONLY;
    info.send_data.platform_drive.displacement_target_velocity_x = .25f;
    info.mcu_data.yaw_big_position = 12.125;
    info.mcu_data.pitch_torque = .75f;
    info.mcu_data.focus_distance = 8.5f;
    info.mcu_data.reserved_telemetry[165] = 0xa5;
    info.imu_data.euler_pitch = -.125;
    info.imu_data.ax = 1.25f;
    info.imu_data.dt_one_tenth_ms = 33;
    info.vis_to_nav.targets[bcl::serial_comm::kTargetCount - 1].bird_z = 3.5f;
    info.nav_to_vision.predicted[bcl::serial_comm::kPredictionPointCount - 1].velocity[2] = -1.5f;
    info.server_info = {10., 299., 9.997, 9.998, 9.996, 9.995};

    MpcChassisFilter chassis{};
    chassis.valid = true;
    chassis.server_time = 10.;
    chassis.mcu_age = .001;
    chassis.imu_age = .002;
    chassis.base_yaw = .5;
    chassis.slope_angle = .3;
    chassis.slope_direction = .4;
    chassis.absorbed_angle = {.11, .22, .33, .44};
    chassis.raw_base_yaw_rate = .7;
    chassis.raw_base_yaw_acceleration = .8;
    chassis.base_acceleration = {.1, .2, .3};
    chassis.base_yaw_rate = .2;
    chassis.base_yaw_acceleration = .1;
    chassis.base_yaw_acceleration_unclamped = .15;
    chassis.yaw_filter_time_constant = .03;
    chassis.tilt_filter_time_constant = 1.;
    chassis.base_motion_time_constant = .03;
    detail::MpcSession session;
    session.publish({}, {}, {}, {}, detail::make_feedback(info), 0, .5, .2, .1, .3, .4, chassis);
    const auto saved = session.latest();
    check(saved.state == MpcState::Active && saved.feedback && saved.solution &&
          saved.solution->server_time == saved.feedback->all_info.server_info.timestamp &&
          saved.solution->base_yaw == .5 && saved.solution->base_yaw_rate == .2 &&
          saved.solution->base_yaw_acceleration == .1 && saved.solution->slope_angle == .3 &&
          saved.solution->slope_direction == .4 && saved.solution->world_big_yaw == .5 &&
          saved.solution->world_big_yaw_rate == .2,
          "控制解算与串口快照或底盘反解量不一致");
    check(saved.solution->chassis.valid && saved.solution->chassis.server_time == 10. &&
          saved.solution->chassis.mcu_age == .001 && saved.solution->chassis.imu_age == .002 &&
          saved.solution->chassis.base_yaw == .5 && saved.solution->chassis.slope_angle == .3 &&
          saved.solution->chassis.slope_direction == .4 &&
          saved.solution->chassis.absorbed_angle == std::array<double, 4>{.11, .22, .33, .44} &&
          saved.solution->chassis.raw_base_yaw_rate == .7 &&
          saved.solution->chassis.raw_base_yaw_acceleration == .8 &&
          saved.solution->chassis.base_acceleration == std::array<double, 3>{.1, .2, .3} &&
          saved.solution->chassis.base_yaw_rate == .2 &&
          saved.solution->chassis.base_yaw_acceleration == .1 &&
          saved.solution->chassis.base_yaw_acceleration_unclamped == .15 &&
          saved.solution->chassis.yaw_filter_time_constant == .03 &&
          saved.solution->chassis.tilt_filter_time_constant == 1. &&
          saved.solution->chassis.base_motion_time_constant == .03,
          "底盘滤波数据未随解算发布");
    session.finish(MpcState::ReadOnly, Handover::Confirmed, {});
    info = {};
    info.server_info.timestamp = 11.;
    session.observe(detail::make_feedback(info));
    const auto updated = session.latest();
    check(updated.state == MpcState::ReadOnly && updated.feedback && updated.solution &&
          updated.feedback->all_info.server_info.timestamp == 11. && updated.solution->server_time == 10.,
          "只读更新没有保留原解算或刷新完整快照");
    const auto& feedback = *saved.feedback;
    const auto& all = feedback.all_info;
    check(all.send_data.platform_drive.displacement_target_velocity_x == .25f && feedback.mcu.roll_torque_mode &&
          all.mcu_data.focus_distance == 8.5f && all.mcu_data.reserved_telemetry[165] == 0xa5 &&
          all.imu_data.ax == 1.25f && all.imu_data.dt_one_tenth_ms == 33 &&
          all.vis_to_nav.targets[bcl::serial_comm::kTargetCount - 1].bird_z == 3.5f &&
          all.nav_to_vision.predicted[bcl::serial_comm::kPredictionPointCount - 1].velocity[2] == -1.5f &&
          all.server_info.send_rate_hz == 299. && all.server_info.last_nav_write_time == 9.995,
          "串口服务快照中的数据缺失或被后续采样覆盖");
    check(feedback.server_time == 10. && feedback.server_time == all.server_info.timestamp &&
          feedback.mcu.receive_time == all.server_info.last_mcu_receive_time &&
          feedback.imu.receive_time == all.server_info.last_imu_receive_time &&
          feedback.mcu.angle[0] == all.mcu_data.yaw_big_position && feedback.mcu.torque[3] == all.mcu_data.pitch_torque &&
          feedback.imu.euler_pitch == all.imu_data.euler_pitch, "原有反馈字段与完整串口快照不一致");
    session.observe(std::nullopt);
    check(!session.latest().feedback, "反馈失效后仍在发布旧串口快照");
}

void check_frequency() {
    detail::SolveRate rate;
    std::uint64_t stamp = 1000000000;
    check(rate.record(stamp) == 0., "首帧报告了频率");
    for (int i = 0; i < 200; ++i) check(rate.record(stamp += 5000000) == 200., "稳定频率计算错误");
    for (int i = 1; i <= 200; ++i) {
        const auto measured = rate.record(stamp += 10000000);
        check(std::abs(measured - 200./(1.+.005*i)) < 1.e-10, "旧时间戳未逐帧移出窗口");
    }
}

void check_thread() {
    MpcController controller;
    check(controller.latest().state == MpcState::Idle && !controller.latest().solution, "初始状态错误");
    invalid([&] { controller.start("relative"); });
    invalid([&] { controller.set_targets({}); });
    invalid([&] { controller.set_targets({}, {0.}, {0.}); });
    check(controller.set_targets({{0., 1., .154}}) != 0, "目标范围保护未移除");
    check(controller.set_targets({{std::nan(""), std::nan(""), std::nan("")}}) != 0,
          "非有限目标被拒绝");
    const Axes initial{-.1, .02, -.12};
    std::vector<Axes> path;
    for (int i = 0; i < 80; ++i) path.push_back({-.1+.002*i, .02-.001*i, -.12+.0008*i});
    const auto id = controller.set_targets(path);
    controller.start_simulation(initial);
    const auto first = wait_for(controller, [](const auto& s) { return s.solution && s.solution->frame_id >= 12; });
    check(first.simulated && !first.feedback && first.state == MpcState::Active && first.solution->sequence_id == id,
          "仿真状态或序列号错误");

    // 从相同初态独立推进动力学，逐点核对异步发布的求解结果及其目标窗口。
    std::unique_ptr<TcrgContext, decltype(&tcrg_context_destroy)> context(tcrg_context_create(1), tcrg_context_destroy);
    check(context != nullptr, "创建动力学上下文失败");
    Scene scene{context.get(), &detail::field_model(), tcrg::device::kCalibratedRoll, {}, {}};
    TcrgRollLockedState x{};
    std::copy(initial.begin(), initial.end(), x.angle);
    Axes zero{}, applied{};
    check(tcrg_roll_locked_inverse_dynamics(context.get(), scene.model, scene.roll, &scene.terrain, &scene.base,
                                           &x, zero.data(), applied.data()) == 0, "静态力矩错误");
    PreviewServo servo;
    servo.reset(x, applied, detail::field_limits);
    const auto& solved = *first.solution;
    for (std::uint64_t n = 0; n < solved.frame_id; ++n) {
        Samples inputs{};
        for (int i = 0; i < kSteps; ++i) {
            const double position = std::clamp(.5*(static_cast<double>(n)+i-1), 0., 79.);
            const int start = static_cast<int>(position), end = static_cast<int>(std::ceil(position));
            for (int j = 0; j < 3; ++j) inputs[i][j] = .5*(path[start][j]+path[end][j]);
        }
        const int cursor = n + kSteps < 160 ? 0 : -1;
        const auto command = servo.command(scene, x, inputs, {}, cursor);
        if (n+1 == solved.frame_id) {
            check(command == solved.torque && solved.control_targets == inputs, "指令与控制窗口不匹配");
            check(servo.predict(scene, x, inputs, cursor) == solved.predicted_angle, "预测轨迹与本帧目标或反馈不匹配");
            for (int i = 0; i < 20; ++i) check(solved.target_window[i] == inputs[2*i+1], "预测时刻目标错误");
        }
        TcrgRollLockedState next{};
        check(tcrg_roll_locked_forward_step(context.get(), scene.model, scene.roll, &scene.terrain, &scene.base,
                                            &x, applied.data(), kTick, 1, &next) == 0, "前向动力学失败");
        x = next;
        applied = command;
    }
    const auto replaced = controller.set_targets({.1}, {-.02, -.03}, {-.13, -.14, -.15});
    const auto held = wait_for(controller, [&](const auto& s) {
        return s.solution && s.solution->sequence_id == replaced && s.solution->offset_ticks == 5;
    });
    for (const auto& q : held.solution->control_targets) check(q == Axes{.1, -.03, -.15}, "各轴末点保持错误");
    check(first.solution->sequence_id == id && replaced > id, "旧快照被修改");
    const auto rate = wait_for(controller, [](const auto& s) { return s.solution && s.solution->frame_id > 210; });
    std::printf("仿真线程完成 %llu 次解算，最近 200 个间隔实测 %.3f Hz\n",
                static_cast<unsigned long long>(rate.solution->frame_id), rate.frequency_hz);
    check(rate.frequency_hz > 0. && rate.frequency_hz < 230. && rate.solution->completed_ns > solved.completed_ns,
          "实测频率或解算时间戳无效");
    const auto stopped = controller.stop();
    check(stopped.state == MpcState::Stopped && !stopped.frequency_hz && !controller.set_targets({initial}),
          "停止后仍接收目标");
    check(controller.stop().solution->frame_id == stopped.solution->frame_id, "重复停止后仍有解算");
}

void check_concurrent() {
    MpcController controller;
    controller.start_simulation();
    const auto first = wait_for(controller, [](const auto& s) { return s.solution.has_value(); });
    check(first.solution->sequence_id == 0 && first.solution->target_window[0] == Axes{}, "无序列时没有保持初始位置");
    auto reader = [&] {
        std::uint64_t frame = 0, sequence = 0;
        do {
            auto s = controller.latest();
            if (s.state != MpcState::Active) break;
            const auto& solution = *s.solution;
            check(solution.frame_id >= frame && solution.sequence_id >= sequence, "并发快照倒退");
            frame = solution.frame_id;
            sequence = solution.sequence_id;
            const double value = .0001*sequence;
            for (const auto& row : solution.target_window) check(row == Axes{value, -value, value}, "读取了混合序列");
            std::this_thread::sleep_for(50us);
        } while (true);
        return sequence;
    };
    auto a = std::async(std::launch::async, reader);
    auto b = std::async(std::launch::async, reader);
    for (int i = 1; i <= 300; ++i) {
        const double value = .0001*i;
        check(controller.set_targets({{value, -value, value}}) == static_cast<unsigned>(i), "序列号不连续");
        std::this_thread::sleep_for(200us);
    }
    wait_for(controller, [](const auto& s) { return s.solution->sequence_id == 300; });
    const auto final = controller.stop();
    check(a.get() > 0 && b.get() > 0 && final.solution->sequence_id == 300, "未发布最后提交的序列");
}

void check_unavailable() {
    MpcController controller;
    controller.start("/tcrg_mpc_controller_check_absent");
    // 强制控制模式下设备缺失仍持续尝试写入，控制线程保持活动。
    const auto state = wait_for(controller, [](const auto& s) {
        return s.state == MpcState::Active && s.solution && s.frequency_hz > 0.;
    });
    check(!state.simulated && !state.feedback && state.solution && state.handover == Handover::InControl &&
          state.message.empty(), "设备缺失时的强制控制状态错误");
    check(controller.set_targets({{.1, .2, -.3}}) != 0, "设备缺失时仍应接收指令");
    // 无反馈时 host_control 为 false，目标窗口应保持当前实际角度（初值为零），不执行外部目标。
    const auto held = wait_for(controller, [](const auto& s) {
        return s.solution && s.solution->offset_ticks >= 1;
    });
    for (const auto& point : held.solution->control_targets) check(point == Axes{}, "失权时控制目标未保持实际角");
    for (const auto& point : held.solution->target_window) check(point == Axes{}, "失权时目标窗口未保持实际角");
    check(!held.solution->chassis.valid && held.solution->chassis.yaw_filter_time_constant == .2 &&
          held.solution->chassis.tilt_filter_time_constant == 1. &&
          held.solution->chassis.base_motion_time_constant == .03 &&
          held.solution->chassis.absorbed_angle == std::array<double, 4>{},
          "设备缺失时的底盘滤波数据错误");
    std::this_thread::sleep_for(25ms);
    check(controller.latest().state == MpcState::Active, "设备缺失导致线程退出");
    const auto final = controller.stop();
    check(final.state == MpcState::Stopped, "强制控制停止状态错误");
    check(final.handover == Handover::Confirmed, "强制控制停止时交还状态错误");
}
// 与现场 Python 参数逐项比对，独立的 C++ 安装包运行时不加载 Python。
void print_field_parameters() {
    const auto& model = detail::field_model();
    const auto print_row = [](const auto& row) {
        for (const auto value : row) std::printf("%.17g\n", value);
    };
    print_row(model.mass);
    for (const auto& row : model.com) print_row(row);
    for (const auto& row : model.inertia) print_row(row);
    for (const auto& row : model.joint_offsets) print_row(row);
    print_row(model.damping);
    std::printf("%.17g\n", model.gravity);
    print_row(detail::field_limits.torque);
    print_row(detail::field_limits.lower);
    print_row(detail::field_limits.upper);
    std::printf("%.17g\n%.17g\n%.17g\n%.17g\n%zu\n", detail::field_limits.margin,
                detail::base_motion_time_constant, detail::angular_velocity_limit, 2*kTick, Trajectory{}.size());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--field-parameters") {
        print_field_parameters();
        return 0;
    }
    check(argc == 1, "无效的测试参数");
    check_targets();
    check_world_targets();
    check_world_base_motion();
    check_joint_reference_speed();
    check_authority_target();
    check_feedback_copy();
    check_frequency();
    check_unavailable();
    check_thread();
    check_concurrent();
}
