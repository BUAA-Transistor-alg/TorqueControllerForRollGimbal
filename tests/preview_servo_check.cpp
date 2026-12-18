#include "gimbal_control/preview_servo.hpp"
#include "gimbal_control/motion_limits.hpp"
#include "gimbal_control/preview_timing.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

using namespace tcrg::control;

namespace {
void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void check_motion_limits() {
    TcrgUiMpcConfig config{};
    config.angular_velocity_limit = 8.;
    TcrgMotorFeedback motor{};
    motor.angle[1] = .024;
    const auto rejected = [](auto check_limit) {
        try {
            check_limit();
        } catch (const LimitExceeded&) {
            return true;
        }
        return false;
    };
    const auto fault = [](auto check_invalid) {
        try {
            check_invalid();
        } catch (const LimitExceeded&) {
            return false;
        } catch (const DeviceError&) {
            return true;
        }
        return false;
    };
    for (int enabled : {0, 1}) for (bool owned : {false, true}) {
        config.no_exit_on_limit = enabled;
        MotionLimits limits(config, owned);
        const bool warn = enabled && owned;
        motor.velocity[3] = 8.;
        motor.head_pitch_rate = -8.;
        limits.check_motor(motor);
        limits.check_pitch(.268, .268);
        limits.check_pitch(-.4956, -.4956);
        limits.check_pitch(0., .075);
        check(!limits.flags, "恰好达到阈值触发告警");
        motor.velocity[3] = -8.1;
        check(rejected([&] { limits.check_motor(motor); }) == !warn, "电机超速处理错误");
        motor.velocity[3] = 0.;
        motor.head_pitch_rate = 8.1;
        check(rejected([&] { limits.check_motor(motor); }) == !warn, "头部超速处理错误");
        check(rejected([&] { limits.check_speed(-9., TCRG_UI_LIMIT_JOINT_SPEED, "关节角速度超限"); }) == !warn,
              "关节超速处理错误");
        check(rejected([&] { limits.check_pitch(.269, .23); }) == !warn, "头部行程处理错误");
        check(rejected([&] { limits.check_pitch(-.2, -.1); }) == !warn, "头部角差处理错误");
        check(limits.flags == (warn ? 31u : 0u), "多个告警未合并");
        motor.head_pitch_rate = 0.;
        motor.angle[3] = .269851;
        MotionLimits pitch(config, owned);
        check(rejected([&] { pitch.check_motor(motor); }) == !warn, "pitch 原始编码器上限处理错误");
        check(pitch.flags == (warn ? TCRG_UI_LIMIT_PITCH_ANGLE : 0), "pitch 原始编码器告警错误");
        motor.angle[2] = -1.053;
        motor.angle[3] = -.496;
        motor.velocity[2] = 8.5;
        MotionLimits both(config, owned);
        check(rejected([&] { both.check_motor(motor); }) == !warn, "多轴同时越界处理错误");
        if (warn) {
            const unsigned sampled = TCRG_UI_LIMIT_SMALL_YAW_ANGLE | TCRG_UI_LIMIT_PITCH_ANGLE | TCRG_UI_LIMIT_MOTOR_SPEED;
            check(both.flags == sampled, "越界和超速告警未合并");
            both.record_write(TCRG_DEVICE_WARN_MOTION);
            check(both.flags == (sampled | TCRG_UI_LIMIT_WRITE_SMALL_YAW_ANGLE | TCRG_UI_LIMIT_WRITE_PITCH_ANGLE |
                                 TCRG_UI_LIMIT_WRITE_ROLL_ANGLE | TCRG_UI_LIMIT_WRITE_ROLL_SPEED |
                                 TCRG_UI_LIMIT_WRITE_SPEED), "发送前告警遗漏或覆盖了采样告警");
            // 现场最后一帧的头部与电机角差已超限，原始 pitch 仍在行程内。
            MotionLimits last(config, owned);
            TcrgMotorFeedback sample{};
            sample.angle[1] = .024;
            sample.angle[2] = -.972544014454;
            sample.angle[3] = .267850697041;
            sample.velocity[3] = 1.01878225803;
            sample.head_pitch_rate = 1.12403739508;
            last.check_motor(sample);
            last.check_pitch(.330958143439, .235857850041);
            const unsigned head = TCRG_UI_LIMIT_HEAD_ANGLE | TCRG_UI_LIMIT_PITCH_OFFSET;
            check(last.flags == head, "头部姿态及角差告警与现场记录不符");
            // 检查首次越界发生在发送前复核的情况。终端报告的原始角度为 0.269851 rad。
            const auto latest = tcrg::device::motor_limit(-.972544014454, .269851, {}, 8., 20, .024, 0.);
            check(!latest.blocks_write(TCRG_DEVICE_WARN_MOTION, owned), "发送前 pitch 越界引发交还");
            last.record_write(latest.warnings);
            check(last.flags == (head | TCRG_UI_LIMIT_WRITE_PITCH_ANGLE), "发送前 pitch 越界覆盖了头部告警");
        }
        motor.velocity[2] = 0.;
        motor.angle[3] = 0.;
        motor.angle[2] = 5.21247;
        check(rejected([&] { limits.check_motor(motor); }), "小 yaw 圈数异常仍允许写入");
        motor.angle[2] = 0.;
        motor.temperature[3] = 65;
        check(rejected([&] { limits.check_motor(motor); }), "过温仍允许写入");
        motor.temperature[3] = 0;
        MotionLimits roll(config, owned);
        motor.angle[1] = .031;
        check(rejected([&] { roll.check_motor(motor); }) == !warn, "roll 角度保护处理错误");
        check(roll.flags == (warn ? TCRG_UI_LIMIT_ROLL_ANGLE : 0), "roll 角度告警错误");
        motor.angle[1] = .024;
        motor.velocity[1] = 8.01;
        check(rejected([&] { roll.check_motor(motor); }) == !warn, "roll 超速处理错误");
        check(roll.flags == (warn ? TCRG_UI_LIMIT_ROLL_ANGLE | TCRG_UI_LIMIT_ROLL_SPEED : 0),
              "roll 角度及超速告警未合并");
        motor.angle[1] = std::nan("");
        check(fault([&] { roll.check_motor(motor); }), "无效 roll 角度被当成超速");
        motor.angle[1] = .024;
        motor.velocity[1] = std::nan("");
        check(fault([&] { roll.check_motor(motor); }), "无效 roll 角速度被当成超速");
        motor.velocity[1] = 0.;
        motor.head_pitch_rate = std::nan("");
        check(fault([&] { limits.check_motor(motor); }) && fault([&] { limits.check_pitch(0., std::nan("")); }),
              "非有限反馈被当成普通超限");
    }
}

void check_input() {
    check_motion_limits();
    using namespace std::chrono_literals;
    const auto start = PreviewClock::now();
    const auto sampled = monotonic_ns(start);
    check(input_deadline(sampled, start+149ms) == start+150ms, "延迟送达的方向获得了新的有效期");
    check(input_deadline(sampled, start+150ms) == PreviewClock::time_point{} &&
          input_deadline(sampled+1, start) == PreviewClock::time_point{} &&
          input_deadline(0, start) == PreviewClock::time_point{}, "过期或无效按键被接受");
    PreviewTiming timing(start);
    timing.sent(start, start+1ms);
    check(!timing.overdue(start+10ms) && !timing.overdue(start+15ms) &&
          timing.overdue(start+18ms) && std::abs(timing.interval(start+18ms)-.018)<1.e-12,
          "重复反馈掩盖了控制更新超时");
    check(!timing.request_overdue(start+16ms) && timing.request_overdue(start+16ms+1ns),
          "发送间隔超时边界错误");
    timing.sent(start+10ms, start+11ms);
    check(!timing.overdue(start+18ms) && !timing.request_overdue(start+18ms), "发送后计时未更新");
    BaseYawMotion base;
    double yaw = 3.1;
    base.update(yaw, 0., .2);
    for (int i = 0; i < 700; ++i) {
        const double h = i%2 ? .0034 : .0068;
        yaw = std::remainder(yaw + 1.2*h, 2.*std::acos(-1.));
        base.update(yaw, h, .2);
        check(std::abs(base.rate())<=1.201 && std::abs(base.acceleration())<3., "底盘角度绕回产生速度突变");
    }
    check(std::abs(base.rate()-1.2)<1.e-6 && std::abs(base.acceleration())<1.e-5,
          "匀速转动的底盘估计未收敛");
    const double previous = base.rate();
    base.update(yaw, 0., .2);
    check(base.rate()==previous, "重复底盘时间戳产生虚假速度");
    for (int i = 0; i < 800; ++i) base.update(yaw, .005, .2);
    check(std::abs(base.rate())<1.e-7 && std::abs(base.acceleration())<1.e-6, "静止后底盘前馈未衰减");
    PreviewBuffer buffer;
    Trajectory input{};
    for (int i = 0; i < 20; ++i) input[i] = {-.01 * i, .02 * i, -.2 + .01 * i};
    Axes current = {0., 0., -.2};
    int cursor = -1;
    buffer.submit(input, sampled);
    for (int i = 0; i < 60; ++i) {
        const auto points = buffer.sample(current, sampled+i*5000000ULL, cursor);
        check(cursor == -1, "单次预览发生了滚动外推");
        current = points[0];
        if (i % 2 == 1) for (int j = 0; j < 3; ++j)
            check(std::abs(current[j] - input[std::min(i/2, 19)][j]) < 1.e-12, "预览点时序错位");
    }
    buffer.clear();
    check(!buffer.active(), "未清除序列");
    input.fill({-3.13, 0., 0.});
    buffer.submit(input, sampled);
    const auto across = buffer.sample({3.13, 0., 0.}, sampled, cursor)[1];
    check(std::abs(across[0]-3.13)<.03, "绕回方向错误");
    const Axes lo{-std::acos(-1.), -.9822, -.4256}, hi{std::acos(-1.), .9346, .153};
    buffer.clear();
    const auto stopped = manual_targets(across, {}, across, {}, lo.data(), hi.data());
    check(across[0] > hi[0] && stopped.front() == across && stopped.back() == across,
          "跨越整圈边界后清除预览改变了目标");
    const Axes edge{across[0], hi[1], lo[2]};
    const auto manual = manual_targets(edge, {1., 3., -3.}, edge, {}, lo.data(), hi.data());
    check(std::abs(manual.back()[0] - across[0] - .02) < 1.e-12 && manual[3] == manual.back() &&
          manual[0][1] == hi[1] && manual[0][2] == lo[2], "键盘目标不连续或超出行程");
    auto curve = [](double t) { return .15*t + .4*t*t; };
    for (int n = 0; n < 2; ++n) {
        for (int i = 0; i < 20; ++i) input[i] = {curve(.01*(i+1+n)), 0., 0.};
        buffer.submit(input, sampled+n*10000000ULL);
        if (n == 0) {
            current = buffer.sample({}, sampled, cursor)[0];
            check(cursor == -1, "首个窗口被误判成滚动");
            current = buffer.sample(current, sampled+5000000, cursor)[0];
        }
    }
    for (int i = 0; i < 8; ++i) {
        const auto points = buffer.sample(current, sampled+10000000+i*5000000ULL, cursor);
        check(cursor == (i <= 5 ? i : -1), "滚动有效期错误");
        current = points[0];
        for (int d : {0,8,16})
            check(std::abs(points[39-i-d][0]-curve(.21-d*kTick)) < 1.e-12, "末点斜率采样错误");
    }
    buffer.clear();
    for (int i = 0; i < 20; ++i) input[i] = {3.13+.01*(i+1), .01*(i+1), -.20};
    for (auto& point : input) point[0] = std::remainder(point[0], 2.*std::acos(-1.));
    buffer.submit(input, sampled);
    for (int delay : {3, 8, 18, 23, 196, 315}) {
        const auto points = buffer.sample({3.13, 0., -.20}, sampled+delay*1000000ULL, cursor);
        for (int i = 0; i < kSteps; ++i) {
            const double phase = std::min(.2, .001*delay+(i+1)*kTick);
            check(std::abs(points[i][1]-phase)<1.e-12 && std::abs(points[i][0]-3.13-phase)<1.e-12,
                  "预览未按提交时间插值或跳过反馈后发生延迟");
        }
    }
    // 窗口起点相差 13 ms，旧窗口最后一次反馈在第 5 ms，目标跨越大 yaw 边界。
    buffer.clear();
    buffer.submit(input, sampled);
    current = buffer.sample({3.13, 0., -.20}, sampled, cursor)[0];
    for (auto& point : input) {
        point[0] = std::remainder(point[0]+.013, 2.*std::acos(-1.));
        point[1] += .013;
    }
    buffer.submit(input, sampled+13000000);
    const auto first = buffer.sample(current, sampled+15200000, cursor)[0];
    check(cursor == 0 && std::abs(first[1]-.0202)<1.e-12 && std::abs(first[0]-3.1502)<1.e-12,
          "滚动预览首点插值偏离提交时刻");
    // 连续跨越正负 π，外部角度始终归一化，内部窗口的每个点保留累计圈数。
    const double turn = 2.*std::acos(-1.);
    for (double direction : {-1., 1.}) {
        buffer.clear();
        current = {};
        for (int n = 0; n < 1500; ++n) {
            const auto stamp = sampled+n*10000000ULL;
            for (int i = 0; i < 20; ++i)
                input[i] = {std::remainder(direction*.014*(n+i+1), turn), 0., 0.};
            buffer.submit(input, stamp);
            for (int tick = 0; tick < 2; ++tick) {
                const auto path = buffer.sample(current, stamp+tick*5000000ULL, cursor);
                current = path.front();
                for (int i = 0; i < kSteps; ++i) {
                    const double expected = direction*(.014*n+.007*std::min(40,i+tick+1));
                    check(std::abs(path[i][0]-expected) < 1.e-10, "多圈滚动目标发生跳转");
                }
            }
        }
        check(direction*current[0] > 3.*turn, "滚动目标未覆盖三圈");
    }
}

// 分轴试验得到的阻力估计叠加到上一拍力矩，保留刚体惯量和三轴耦合。
void advance_with_friction(const Scene& scene, TcrgRollLockedState& point, Axes tau, double impulse = 0.) {
    tau[0] += .065*point.velocity[0] - .18*std::tanh(point.velocity[0]/.08);
    tau[1] -= .65*point.angle[1] + .012*point.velocity[1] + .016*std::tanh(point.velocity[1]/.06);
    tau[2] -= 1.18 + 1.2*point.angle[2] - 1.041*std::cos(point.angle[2]) - .279*std::sin(point.angle[2])
            - .19*point.velocity[2] + .16*std::tanh(point.velocity[2]/.085);
    tau[2] += impulse;
    TcrgRollLockedState next{};
    check(tcrg_roll_locked_forward_step(scene.context, scene.model, scene.roll, &scene.terrain,
          &scene.base, &point, tau.data(), kTick, 1, &next) == 0, "三轴动力学计算失败");
    point = next;
}

void check_overspeed_recovery(const Scene& scene, const ServoLimits& limits) {
    TcrgUiMpcConfig config{};
    config.angular_velocity_limit = 8.;
    config.no_exit_on_limit = 1;
    struct Trial { double speed, pitch; int boundary; };
    constexpr Trial trials[]{{-8.5, .03, 0}, {8.5, -.17, 0}, {8.5, -.30, -1}, {8.5, -.08, 1}};
    for (const auto& [speed, pitch, boundary] : trials) {
        TcrgRollLockedState point{{-1.35, .01, pitch}, {}};
        Axes applied{}, zero{};
        check(tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain,
              &scene.base, &point, zero.data(), applied.data()) == 0, "计算初始支撑力矩失败");
        Samples targets{};
        targets.fill({point.angle[0], point.angle[1], pitch});
        PreviewServo servo;
        servo.reset(point, applied, limits);
        int warnings = 0, below = 0, above = 0;
        double peak = 0.;
        for (int i = 0; i < 460; ++i) {
            // 闭环稳定后施加瞬时角冲量，此后完全由带摩擦的前向动力学更新状态。
            if (i == 60) point.velocity[2] += speed;
            const MotorState motor{{point.angle[0], point.angle[1], point.angle[2]+.035},
                {point.velocity[0], point.velocity[1], point.velocity[2]}, point.angle[2], point.velocity[2]};
            TcrgMotorFeedback feedback{};
            feedback.angle[1] = i == 60 ? .031 : scene.roll;
            feedback.velocity[1] = i == 60 ? -8.5 : 0.;
            feedback.angle[2] = motor.angle[1];
            feedback.angle[3] = motor.angle[2];
            feedback.velocity[0] = motor.velocity[0];
            feedback.velocity[2] = motor.velocity[1];
            feedback.velocity[3] = motor.velocity[2];
            feedback.head_pitch_rate = point.velocity[2];
            MotionLimits motion(config, i > 0);
            motion.check_motor(feedback);
            const bool lower = feedback.angle[3] < -.4956;
            const bool upper = feedback.angle[3] > .268;
            below += lower;
            above += upper;
            motion.check_pitch(point.angle[2], motor.calibrated_pitch);
            for (double value : point.velocity) motion.check_speed(value, TCRG_UI_LIMIT_JOINT_SPEED, "关节超速");
            constexpr unsigned fast = TCRG_UI_LIMIT_MOTOR_SPEED | TCRG_UI_LIMIT_HEAD_RATE | TCRG_UI_LIMIT_JOINT_SPEED;
            constexpr unsigned roll_sample = TCRG_UI_LIMIT_ROLL_ANGLE | TCRG_UI_LIMIT_ROLL_SPEED;
            constexpr unsigned roll_write = TCRG_UI_LIMIT_WRITE_ROLL_ANGLE | TCRG_UI_LIMIT_WRITE_ROLL_SPEED;
            unsigned expected = i == 60 ? roll_sample : 0;
            if (std::abs(point.velocity[2]) > 8.) expected |= TCRG_UI_LIMIT_HEAD_RATE;
            for (double value : point.velocity) if (std::abs(value) > 8.)
                expected |= TCRG_UI_LIMIT_MOTOR_SPEED | TCRG_UI_LIMIT_JOINT_SPEED;
            if (lower || upper) expected |= TCRG_UI_LIMIT_PITCH_ANGLE;
            if (point.angle[2] < -.4956 || point.angle[2] > .268) expected |= TCRG_UI_LIMIT_HEAD_ANGLE;
            check(motion.flags == expected, "超限告警未随当前反馈更新");
            const auto review = tcrg::device::motor_limit(feedback.angle[2], feedback.angle[3], motor.velocity, 8., 20,
                                                          feedback.angle[1], feedback.velocity[1]);
            check(!review.blocks_write(TCRG_DEVICE_WARN_MOTION, i > 0), "发送前复核中断了闭环");
            motion.record_write(review.warnings);
            if (i == 60) expected |= roll_write;
            if (lower || upper) expected |= TCRG_UI_LIMIT_WRITE_PITCH_ANGLE;
            if (expected & TCRG_UI_LIMIT_MOTOR_SPEED) expected |= TCRG_UI_LIMIT_WRITE_SPEED;
            check(motion.flags == expected, "发送前的行程及速度告警错误");
            warnings += motion.flags != 0;
            const auto command = servo.command(scene, point, targets, {}, -1, &motor);
            constexpr Axes slew{.27, .095, .30};
            for (int j = 0; j < 3; ++j)
                check(std::abs(command[j]) <= limits.torque[j] && std::abs(command[j]-applied[j]) <= slew[j]+1.e-12,
                      "超速恢复期间力矩或变化率超限");
            const auto prediction = servo.predict(scene, point, targets);
            for (const auto& row : prediction) for (double q : row) check(std::isfinite(q), "超速恢复期间预测无效");
            if (i == 60) {
                check(motion.flags == (fast | TCRG_UI_LIMIT_WRITE_SPEED | roll_sample | roll_write) &&
                      speed*(command[2]-applied[2]) < 0.,
                      "超速后未立即制动");
                check(speed*(prediction.front()[2]-point.angle[2]) > 0., "预测未反映受扰速度");
            }
            peak = std::max(peak, std::abs(point.angle[2]-pitch));
            if (i >= 420) check(!motion.flags && std::abs(point.angle[2]-pitch) < .006 &&
                                std::abs(point.velocity[2]) < .02, "超速后未恢复目标");
            advance_with_friction(scene, point, applied);
            applied = command;
        }
        check(warnings > 0 && peak > .1, "未覆盖大扰动超速过程");
        check((below > 0) == (boundary < 0) && (above > 0) == (boundary > 0), "未覆盖指定的 pitch 行程边界");
        std::printf("pitch 目标 %+.2f rad，角速度增量 %+.1f rad/s，告警 %d 帧，下限 %d 帧，上限 %d 帧，"
                    "最大偏移 %.5f rad，末帧误差 %.5f rad\n", pitch, speed, warnings, below, above, peak,
                    point.angle[2]-pitch);
    }
}

void check_control(const Scene& scene) {
    const ServoLimits limits{{-3.1416, -.9822, -.4256}, {3.1416, .9346, .153}, {6.561, 2., 3.992}, .07};
    check_overspeed_recovery(scene, limits);
    TcrgRollLockedState x{{-1.35, .01, -.26}, {0., 0., 0.}};
    Axes zero{}, applied{};
    check(tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain,
          &scene.base, &x, zero.data(), applied.data()) == 0, "静止力矩计算失败");
    PreviewServo servo;
    servo.reset(x, applied, limits);
    Samples targets{};
    targets.fill({-1.35, .01, -.26});
    const auto idle = servo.command(scene, x, targets);
    for (int j = 0; j < 3; ++j) check(std::abs(idle[j] - applied[j]) < 1.e-9, "接管出现冲击");
    for (int i = 0; i < 40; ++i) {
        auto ahead = servo;
        auto altered = targets;
        altered[i] = {-1.31, .04, -.23};
        const auto u = ahead.command(scene, x, altered);
        for (int j = 0; j < 3; ++j) check(std::abs(u[j] - idle[j]) > 1.e-10, "未利用未来目标");
    }
    {
        auto steady = servo;
        const MotorState motor{{-1.35, .01, -.228}, {}, x.angle[2], 0.};
        for (int i = 0; i < 12; ++i) steady.command(scene, x, targets, {}, -1, &motor);
        for (const auto& point : steady.predict(scene, x, targets))
            check(point == targets[0], "静止保持时预测产生漂移");
        auto stalled = x;
        stalled.angle[2] -= .0037;
        const MotorState stopped{{-1.35, .01, -.2317}, {}, stalled.angle[2], 0.};
        const double bias = steady.bias()[2];
        for (int k = 0; k < 900; ++k) steady.command(scene, stalled, targets, {}, -1, &stopped);
        check(std::abs(steady.bias()[2]-bias)<1.e-10, "静止微小误差持续累积力矩");
        stalled.angle[2] -= .006;
        auto blocked = steady;
        const MotorState fixed{{-1.35, .01, -.2377}, {}, stalled.angle[2], 0.};
        for (int k = 0; k < 20; ++k) blocked.command(scene, stalled, targets, {}, -1, &fixed);
        check(blocked.bias()[2] > bias+.08, "静止偏差较大时未补偿摩擦");
        for (int k = 0; k < 32; ++k) blocked.command(scene, stalled, targets, {}, -1, &fixed);
        const auto stuck_bias = blocked.bias()[2];
        auto shifted = fixed;
        auto moving = stalled;
        for (int k = 0; k < 6; ++k) {
            shifted.calibrated_pitch += .0009;
            shifted.angle[2] += .0009;
            moving.angle[2] += .0009;
            moving.velocity[2] = shifted.calibrated_speed = .18;
            blocked.command(scene, moving, targets, {}, -1, &shifted);
        }
        check(blocked.bias()[2] < stuck_bias-.03 && blocked.bias()[2]>=.14,
              "电机开始滑动时未平缓减小积分");
        auto stuck = x;
        stuck.angle[2] -= .0061;
        auto quiet = motor;
        quiet.calibrated_pitch = stuck.angle[2];
        quiet.angle[2] -= .0061;
        quiet.calibrated_speed = .0477;
        auto lift = steady, head_only = steady, sliding = steady;
        auto fast = quiet;
        fast.calibrated_speed = .14;
        for (int k = 0; k < 18; ++k) {
            lift.command(scene, stuck, targets, {}, -1, &quiet);
            head_only.command(scene, stuck, targets, {}, -1, &motor);
            sliding.command(scene, stuck, targets, {}, -1, &fast);
        }
        check(lift.bias()[2]-bias > .115 && lift.bias()[2]-bias < .131 &&
              head_only.bias()[2] == sliding.bias()[2] && head_only.bias()[2]-bias < .05,
              "俯仰静摩擦积分没有同时检查两路位置和速度");
        auto motion = targets;
        for (int k = 0; k < 40; ++k) motion[k][0] += .003*std::min(k+1, 35);
        steady.command(scene, x, motion, {}, 5, &motor);
        auto copy = steady;
        const auto rolling = steady.predict(scene, x, motion, 5);
        const auto ending = steady.predict(scene, x, motion, -1);
        check(rolling == steady.predict(scene, x, motion, 5), "预测不可重复");
        check(rolling.back()[0] > ending.back()[0]+.003, "滚动窗口未补充尾段");
        // 匀速轨迹经任意小数步截断后，外推的末段应与完整匀速轨迹重合。
        auto ramp = targets;
        for (int k = 0; k < kSteps; ++k) ramp[k][0] += .003*(k+1);
        auto straight = servo;
        straight.command(scene, x, ramp, {}, 0);
        const auto complete = straight.predict(scene, x, ramp, 0.);
        for (double age : {.1, .49, .51, 1.01, 2.6, 4.85}) {
            auto partial = ramp;
            for (int k = 0; k < kSteps; ++k)
                partial[k][0] = std::min(partial[k][0], targets[0][0]+.003*(kSteps-age));
            const auto extended = straight.predict(scene, x, partial, age);
            for (int k = 0; k < 20; ++k) {
                check(std::abs(extended[k][0]-complete[k][0]) < 1.e-10,
                      "预览终点位于两次采样之间时，匀速外推产生误差");
            }
        }
        // 高频正弦从不同窗口年龄延拓到同一时刻，末端保持点不应改变推断的相位。
        for (double phase : {-.7, .3, 1.8}) {
            const auto wave = [&](double age) {
                auto path = targets;
                for (int k = 0; k < kSteps; ++k) {
                    const double t = kTick*std::min(k+1., kSteps-age);
                    path[k][2] += .018*std::sin(20.*std::acos(-1.)*t+phase);
                }
                return path;
            };
            auto turning = servo;
            turning.command(scene, x, wave(0.), {}, 0, &motor);
            const auto full = turning.predict(scene, x, wave(0.), 0.);
            for (double age : {.35, 1., 2.5, 4., 4.99, 5.}) {
                const auto shortened = turning.predict(scene, x, wave(age), age);
                for (int k = 0; k < 20; ++k)
                    check(std::abs(shortened[k][2]-full[k][2]) < (std::floor(age)==age ? 1.e-10 : .0005),
                          "俯仰连续换向时，窗口年龄改变了预报的相位");
            }
        }
        for (double sign : {-1., 1.}) {
            auto tracking = servo, model = servo;
            auto path = targets;
            auto point = x;
            auto measured = motor;
            for (int n = 0; n < 100; ++n) {
                for (int k = 0; k < kSteps; ++k) path[k][1] = x.angle[1]+sign*.003*(n+k+1);
                measured.angle[1] = point.angle[1] = x.angle[1]+sign*.003*n;
                measured.velocity[1] = point.velocity[1] = sign*.60;
                check(tracking.command(scene, point, path, {}, 0, &measured) == model.command(scene, point, path, {}, 0),
                      "小 yaw 预报改变了跟踪力矩");
            }
            const auto raw = model.predict(scene, point, path, 0.);
            const auto corrected = tracking.predict(scene, point, path, 0.);
            for (int k = 0; k < 20; ++k)
                check(std::abs(corrected[k][1]-raw[k][1]) <= std::min(.0009*(k+1), .007)+1.e-12,
                      "小 yaw 连续运动预报修正超出上限");
            check(sign*(corrected.back()[1]-raw.back()[1]) > .0005, "小 yaw 匀速运动的末点修正方向错误");
        }
        check(copy.command(scene, x, motion, {}, 5, &motor) == steady.command(scene, x, motion, {}, 5, &motor),
              "预测改变了下一次控制指令");
        for (bool turn : {false, true}) {
            auto field = servo, model = servo;
            auto path = targets;
            for (int k = 0; k < kSteps; ++k) {
                const double t = (k+1)*kTick;
                path[k][2] += .58*t - (turn ? 3.3*t*t : 0.);
            }
            check(field.command(scene, x, path, {}, 0, &motor) == model.command(scene, x, path, {}, 0),
                  "换向预测影响控制指令");
            const auto raw = model.predict(scene, x, path, 0);
            const auto adjusted = field.predict(scene, x, path, 0);
            const auto delta = [&](int k) { return adjusted[k-1][2]-raw[k-1][2]; };
            check(std::abs(delta(8)) > 1.e-5 && delta(1) == 0. &&
                  std::abs(delta(2)-.125*delta(8)) < 1.e-12, "短期 pitch 修正时序错误");
            check(std::abs(delta(14)-delta(8)) < 1.e-12 &&
                  std::abs(delta(17)-(turn ? .625 : 1.)*delta(8)) < 1.e-12 &&
                  std::abs(delta(20)-(turn ? .25 : 1.)*delta(8)) < 1.e-12,
                  "pitch 换向预测末段的摩擦修正错误");
        }
        for (int cursor : {-1, 0, 5}) {
            auto field = servo, model = servo;
            const auto uf = field.command(scene, x, motion, {}, cursor, &motor);
            const auto um = model.command(scene, x, motion, {}, cursor);
            check(uf == um, "预测修正影响控制指令");
            const auto corrected = field.predict(scene, x, motion, cursor);
            const auto original = model.predict(scene, x, motion, cursor);
            check(corrected != original, "实测残差未生效");
            for (int i = 0; i < 20; ++i) for (int j = 0; j < 3; ++j)
                check(std::abs(corrected[i][j]-original[i][j]) <= std::min(.0009*(i+1), .007)+1.e-12,
                      "预测修正量过大");
            const Axes pulse{0., 0., .25};
            field.command(scene, x, motion, pulse, cursor, &motor);
            model.command(scene, x, motion, pulse, cursor);
            check(field.predict(scene, x, motion, cursor) == model.predict(scene, x, motion, cursor),
                  "诊断扰动期间应用了平稳运动的残差修正");
        }
    }
    {
        // 双 yaw 目标保持，pitch 连续运动。小 yaw 的短期预测应从实测位置过渡到近期均值。
        auto measured = servo;
        auto point = x;
        auto path = targets;
        MotorState motor{{x.angle[0], x.angle[1], x.angle[2]+.035}, {}, x.angle[2], 0.};
        double mean = 0.;
        for (int i = 0; i < 42; ++i) {
            for (int n = 0; n < kSteps; ++n) path[n][2] = x.angle[2] + .009*std::sin(.15*(i+n+1));
            point.angle[1] = x.angle[1] + .0015*std::cos(.31*i);
            point.velocity[1] = -.093*std::sin(.31*i);
            motor.angle[1] = point.angle[1];
            if (i >= 21) mean += point.angle[1]/21.;
            measured.command(scene, point, path, {}, 0, &motor);
        }
        auto copy = measured;
        const auto prediction = measured.predict(scene, point, path, 0.);
        for (int i = 0; i < 20; ++i) {
            const double expected = point.angle[1]+std::min(1., .25*(i+1))*(mean-point.angle[1]);
            check(std::abs(prediction[i][1]-expected)<1.e-12, "固定双 yaw 预测未使用实测均值");
        }
        auto changed = path;
        changed.back()[0] += .02;
        check(std::abs(measured.predict(scene, point, changed, 0.).back()[1]-mean) > 1.e-6,
              "预览尾部出现偏航运动时仍按静止预测");
        check(copy.command(scene, point, path, {}, 0, &motor) == measured.command(scene, point, path, {}, 0, &motor),
              "历史预测改变了下一次力矩");
        measured.reset(x, applied, limits);
        auto fresh = PreviewServo{};
        fresh.reset(x, applied, limits);
        for (int i = 0; i < 24; ++i) {
            check(measured.command(scene, point, path, {}, 0, &motor) == fresh.command(scene, point, path, {}, 0, &motor),
                  "复位后保留了历史力矩");
            check(measured.predict(scene, point, path, 0.) == fresh.predict(scene, point, path, 0.),
                  "复位后预测仍受上次运动影响");
        }
    }
    {
        // 电机静止，头部绕电机位置衰减振动，检查两种测速零点读数下的附加阻尼。
        const double omega = 2.*std::acos(-1.)*9.1;
        for (double quantized : {-.0477, .0477}) {
            auto held = servo, rolling = servo;
            auto point = x;
            MotorState motor{{x.angle[0], x.angle[1], x.angle[2]+.035}, {}, x.angle[2], quantized};
            double peak = 0.;
            for (int i = 0; i < 62; ++i) {
                const double phase = omega*kTick*(i-61);
                const double amplitude = i < 35 ? 0. : .0032*std::exp(4.*kTick*(61-i));
                point.angle[2] = x.angle[2]+amplitude*std::sin(phase);
                point.velocity[2] = amplitude*(omega*std::cos(phase)-4.*std::sin(phase));
                const auto a = held.command(scene, point, targets, {}, -1, &motor);
                const auto b = rolling.command(scene, point, targets, {}, 0, &motor);
                check(a[0] == b[0] && a[1] == b[1], "俯仰余振补偿改变了偏航力矩");
                if (i < 35) check(a == b, "静止时产生附加阻尼");
                check(std::abs(held.bias()[2]-rolling.bias()[2]) < 1.e-12, "仅头部振动触发了静摩擦补偿");
                check((a[2]-b[2])*point.velocity[2] >= -1.e-12 && std::abs(a[2]-b[2]) <= .045000001,
                      "相对阻尼方向或上限错误");
                peak = std::max(peak, std::abs(a[2]-b[2]));
                if (i == 61) check(std::abs(a[2]-b[2]-.10*point.velocity[2]) < 1.e-10,
                                   "电机测速量化影响了相对阻尼");
            }
            check(peak > .015, "检测到头部余振后没有增加阻尼");
            const auto before = held.predict(scene, point, targets);
            const double future = x.angle[2]+std::exp(-.4)*point.velocity[2]/omega*std::sin(omega*.10);
            check(std::abs(before[9][2]-future) < 1.e-9, "静止电机附近的头部余振预测失准");
            const Axes pulse{0., 0., .15};
            const auto ua = held.command(scene, point, targets, pulse, -1, &motor);
            const auto ub = rolling.command(scene, point, targets, pulse, 0, &motor);
            check(ua == ub, "附加力矩期间仍在增加相对阻尼");
            check(std::abs(held.predict(scene, point, targets)[9][2]-future) > 1.e-5,
                  "附加力矩期间仍按自由余振预测");
            for (int i = 0; i < 31; ++i) {
                point.angle[2] = x.angle[2]+.0032*std::sin(omega*kTick*(i+1));
                point.velocity[2] = .0032*omega*std::cos(omega*kTick*(i+1));
                check(held.command(scene, point, targets, {}, -1, &motor) ==
                      rolling.command(scene, point, targets, {}, 0, &motor), "撤除后相对阻尼过早介入");
            }
        }
    }
    // 头部和电机共同偏离后快速回摆。速度超过积分门限，可以单独检查支撑偏置的恢复。
    for (double sign : {-1., 1.}) {
        PreviewServo held;
        auto support = applied;
        support[2] += .11 + sign*.021 - servo.bias()[2];
        held.reset(x, support, limits);
        auto point = x;
        MotorState motor{{x.angle[0], x.angle[1], x.angle[2]+.035}, {}, x.angle[2], 0.};
        for (int k = 0; k < 23; ++k) held.command(scene, point, targets, {}, -1, &motor);
        auto head_only = held;
        const auto stationary = motor;
        const double before = held.bias()[2];
        for (int k = 0; k < 6; ++k) {
            point.angle[2] -= sign*.003;
            point.velocity[2] = -sign*.60;
            motor.angle[2] = point.angle[2]+.035;
            motor.calibrated_pitch = point.angle[2];
            motor.velocity[2] = motor.calibrated_speed = point.velocity[2];
            held.command(scene, point, targets, {}, -1, &motor);
            head_only.command(scene, point, targets, {}, -1, &stationary);
        }
        check(held.bias()[2] == before, "远离目标时改变了支撑偏置");
        auto rolling = held, injected = held;
        for (int k = 1; k <= 3; ++k) {
            point.angle[2] += sign*.003;
            point.velocity[2] = sign*.60;
            motor.angle[2] = point.angle[2]+.035;
            motor.calibrated_pitch = point.angle[2];
            motor.velocity[2] = motor.calibrated_speed = point.velocity[2];
            held.command(scene, point, targets, {}, -1, &motor);
            rolling.command(scene, point, targets, {}, 0, &motor);
            injected.command(scene, point, targets, {0., 0., .15}, -1, &motor);
            head_only.command(scene, point, targets, {}, -1, &stationary);
            check(std::abs(held.bias()[2]-(before-sign*std::min(.014*k, .021))) < 1.e-10,
                  "回摆时支撑偏置变化过快或越过支撑值");
            check(rolling.bias()[2] == before && injected.bias()[2] == before && head_only.bias()[2] == before,
                  "运动、激励或仅头部振动时改变了支撑偏置");
        }
    }
    // 外力使头部在 100 ms 内上升或下降 60 mrad，电机在头部到达峰值前开始回摆。
    for (double sign : {-1., 1.}) {
        auto held = servo, rolling = servo;
        auto point = x;
        MotorState motor{{x.angle[0], x.angle[1], x.angle[2]+.035}, {}, x.angle[2], 0.};
        for (int k = 0; k < 25; ++k) held.command(scene, point, targets, {}, -1, &motor);
        rolling = held;
        for (int k = 1; k <= 20; ++k) {
            const double t = k*kTick;
            const double omega = std::acos(-1.)/.10;
            const double dt = std::max(0., t-.06);
            point.angle[2] = x.angle[2]+sign*.03*(1.-std::cos(omega*t));
            point.velocity[2] = sign*.03*omega*std::sin(omega*t);
            motor.calibrated_pitch = point.angle[2]-sign*16.*dt*dt;
            motor.angle[2] = motor.calibrated_pitch+.035;
            motor.velocity[2] = motor.calibrated_speed = point.velocity[2]-sign*32.*dt;
            const auto a = held.command(scene, point, targets, {}, -1, &motor);
            const auto b = rolling.command(scene, point, targets, {}, 0, &motor);
            check(a == b, "头部尚未回摆时产生了共同制动");
            if (k == 20) {
                const auto prediction = held.predict(scene, point, targets);
                const double decay = 23.-7.*std::tanh(sign*4.);
                const double expected = x.angle[2]+sign*.06*std::exp(-.10*decay)*
                    (std::cos(3.6)+decay/36.*std::sin(3.6));
                // 当前力矩已经生成，后续 39 个目标相同。首点 yaw 变化只会排除固定姿态预测。
                auto transition = targets;
                transition.front()[0] += .002;
                const double raw = held.predict(scene, point, transition)[9][2];
                const double limited = raw+std::clamp(expected-raw, -.015, .015);
                check(std::abs(prediction[9][2]-limited) < 1.e-9 && std::abs(limited-raw) > .0005,
                      "快速回摆预测的中期相位、方向或修正上限错误");
            }
        }
    }
    // 电机停滞，头部围绕偏离目标的位置振动。速度过零时仍须识别持续偏差。
    for (double sign : {-1., 1.}) {
        auto blocked = servo;
        auto point = x;
        const double center = x.angle[2]-sign*.006;
        const MotorState motor{{x.angle[0], x.angle[1], center+.035}, {}, center, .0477};
        double change = 0.;
        for (int k = 0; k <= 22; ++k) {
            const double omega = 2.*std::acos(-1.)*9.1;
            const double phase = (k-22)*kTick*omega;
            point.angle[2] = center+sign*.0025*std::sin(phase);
            point.velocity[2] = sign*.0025*omega*std::cos(phase);
            const double before = blocked.bias()[2];
            blocked.command(scene, point, targets, {}, -1, &motor);
            change = sign*(blocked.bias()[2]-before);
        }
        check(std::abs(change-1.35*kTick) < 1.e-10, "头部振动掩盖了电机持续停滞");
    }
    // 按 10 ms 间隔连续提交高速匀速段，排除起动过程之后检查制动曲线的相位补偿。
    for (double speed : {-1.7, 1.7}) {
        auto tracking = servo;
        PreviewBuffer buffer;
        auto current = targets[0];
        for (int k = 0; k < 160; ++k) {
            if (k%2 == 0) {
                Trajectory frame{};
                for (int i = 0; i < 20; ++i) {
                    frame[i] = targets[0];
                    frame[i][0] += speed*kTick*(k+2*i+2);
                }
                buffer.submit(frame, (k+1)*5000000ULL);
            }
            int cursor = -1;
            const auto path = buffer.sample(current, (k+1)*5000000ULL, cursor);
            tracking.command(scene, x, path, {}, cursor);
            current = path[0];
            if (k >= 140) check(std::abs(tracking.reference()[0]-current[0])<.004,
                                "高速滚动预览的参考位置滞后过大");
        }
    }
    // 长按跨过整圈，松开时仅保留有限制动距离。反向接管不应等待积存的目标走完。
    for (double sign : {-1., 1.}) {
        auto keys = servo;
        auto current = targets[0];
        for (int k = 0; k < 900; ++k) {
            const auto path = manual_targets(current, {3.*sign, 0., 0.}, keys.reference(), keys.reference_velocity(),
                                             limits.lower.data(), limits.upper.data());
            current = path[0];
            check(std::abs(current[0]-keys.reference()[0])<.320, "持续按键使大 yaw 目标积累");
            keys.command(scene, x, path);
        }
        check(sign*(keys.reference()[0]-x.angle[0])>6.29, "连续旋转被错误限制");
        auto reversed = manual_targets(current, {-3.*sign, 0., 0.}, keys.reference(), keys.reference_velocity(),
                                       limits.lower.data(), limits.upper.data());
        check(sign*(reversed[0][0]-keys.reference()[0])<0., "按键反向后目标仍然超前");
        for (int k = 0; k < 100; ++k) {
            const auto path = manual_targets(current, {}, keys.reference(), keys.reference_velocity(),
                                             limits.lower.data(), limits.upper.data());
            check(path.back()==current, "松开方向键后目标仍在移动");
            keys.command(scene, x, path);
        }
        check(std::abs(current[0]-keys.reference()[0])<.001, "按键停止后参考收敛太慢");
    }
    // 联动阶跃中检查同向加速、提前制动及制动期间的反向积分抑制。
    for (double sign : {-1., 1.}) {
        auto drive = servo;
        auto path = targets;
        path.fill({x.angle[0]+sign*.84, x.angle[1]+sign*.50, x.angle[2]});
        auto state = x;
        double peak = 0., lead = 0.;
        bool inhibited = false;
        for (int k = 0; k < 130; ++k) {
            auto varying = drive;
            auto dynamic = path;
            dynamic.back()[0] += sign*1.e-7;
            const auto before = drive.reference_velocity();
            const auto fixed_u = drive.command(scene, state, path);
            const auto varying_u = varying.command(scene, state, dynamic);
            const auto speed = drive.reference_velocity();
            peak = std::max(peak, sign*speed[1]);
            if (k == 23) {
                check(sign*(speed[0]-before[0]) <= 6.01*kTick && sign*(speed[1]-before[1]) <= 6.51*kTick,
                      "双轴高速起动负载没有减小");
            }
            if (sign*speed[0] > .8 && sign*(path[0][0]-state.angle[0])>0.) {
                lead = std::max(lead, sign*(varying_u[0]-fixed_u[0]));
                if (sign*(drive.bias()[0]-varying.bias()[0]) > .0005) inhibited = true;
            }
            for (int j = 0; j < 3; ++j) {
                state.angle[j] = drive.reference()[j];
                state.velocity[j] = speed[j];
            }
            if (k > 60) state.angle[0] += sign*.017;
        }
        check(peak > 1.45 && peak <= 1.55001, "同向运动小 yaw 限速异常");
        check(lead > .04 && inhibited, "大 yaw 制动前馈或积分抑制未生效");
    }
    // 同向和反向阶跃共用带摩擦的闭环，偏航速度按窗口差分，力矩滞后一拍。
    for (bool large : {false, true}) for (double sign : {-1., 1.}) for (bool together : {false, true}) {
        auto loop = servo;
        auto point = x;
        auto tau = applied;
        std::array<TcrgRollLockedState, 5> past;
        past.fill(x);
        auto path = targets;
        const double big = large ? .68 : .105;
        const double small = large ? .40 : .105;
        path.fill({x.angle[0]+sign*big, x.angle[1]+(together ? sign : -sign)*small,
                   large ? x.angle[2]+.18 : x.angle[2]});
        Axes filtered{};
        for (int i = 0; i < 240; ++i) {
            auto measured = point;
            for (int j : {0,1}) {
                const int n = j == 0 ? 5 : 3;
                const auto& last = past[(i+5-n)%5];
                const double speed = (point.angle[j]-last.angle[j])/(n*kTick);
                filtered[j] += .65*(speed-filtered[j]);
                measured.velocity[j] = filtered[j];
            }
            past[i%5] = point;
            const auto next_u = loop.command(scene, measured, path);
            if (i == 0) {
                const auto& ref = loop.reference();
                const double a0 = 2.*sign*(ref[0]-x.angle[0])/(kTick*kTick);
                const double a1 = 2.*sign*(ref[1]-x.angle[1])/(kTick*kTick);
                if (together) check(std::abs(a0-7.5)<1.e-8 && std::abs(a1-9.)<1.e-8,
                                    "双 yaw 同向起动加速度过大");
                else check(a0>9.9 && a1< -13.9, "反向起动不应减弱参考加速度");
            }
            if (i == 0 && together) {
                check(sign*(next_u[0]-tau[0]) > .269, "同向起动试验未触发大 yaw 变化率限制");
                check(std::abs(next_u[1]-tau[1]-sign*.070)<1.e-9, "同向起动时小 yaw 力矩变化异常");
            }
            constexpr Axes slew{.27, .095, .30};
            for (int j = 0; j < 3; ++j) {
                check(std::abs(next_u[j]-tau[j]) <= slew[j]+1.e-12, "联动控制突破力矩变化率限制");
                check(std::abs(next_u[j])<=limits.torque[j] && std::abs(point.velocity[j])<4., "联动控制超限");
                if (i>=190) check(std::abs(point.angle[j]-path[0][j])<.009, "偏航联动未收敛");
            }
            advance_with_friction(scene, point, tau);
            tau = next_u;
        }
    }
    // 俯仰目标在两端之间直接阶跃，保持一拍执行延迟和带摩擦的三轴动力学。
    // 快速正弦和方波使用同一控制器，检查指令限幅、预测时序以及回到静止后的残差。
    for (int mode : {0, 1, 2}) {
        auto loop = servo;
        auto point = x;
        auto tau = applied;
        auto path = targets;
        double error = 0., hold_error = 0., peak_speed = 0., peak_amplitude = 0.;
        std::array<Trajectory, 40> forecasts{};
        std::array<double, 40> observed{};
        for (int i = 0; i < 1080; ++i) {
            for (int k = 0; k < kSteps; ++k) {
                path[k][2] = x.angle[2];
                if (i < 800) {
                    if (mode == 0) path[k][2] = i<250 || i>=525 ? limits.lower[2] : limits.upper[2];
                    if (mode == 1) path[k][2] += .009*std::sin(2.*std::acos(-1.)*6.5*(i+k+1)*kTick);
                    if (mode == 2) path[k][2] += (i/13)%2 ? -.028 : .028;
                }
            }
            const MotorState motor{{point.angle[0], point.angle[1], point.angle[2]+.035},
                {point.velocity[0], point.velocity[1], point.velocity[2]}, point.angle[2], point.velocity[2]};
            const int cursor = mode == 1 && i<800 ? 0 : -1;
            const auto next_u = loop.command(scene, point, path, {}, cursor, &motor);
            if (i==450 || i==800) {
                auto duplicate = loop;
                const auto future = loop.predict(scene, point, path, cursor);
                for (const auto& row : future) for (double value : row)
                    check(std::isfinite(value), "俯仰运动预测无效");
                check(duplicate.command(scene, point, path, {}, cursor, &motor) ==
                      PreviewServo(loop).command(scene, point, path, {}, cursor, &motor), "预测改变换向状态");
            }
            if (mode == 1 && i>=300 && i<780) {
                if (i>=340) for (int k = 0; k < 20; ++k) {
                    const int start = (i-2*k-2)%40;
                    error += std::pow(forecasts[start][k][2]-point.angle[2],2);
                    hold_error += std::pow(observed[start]-point.angle[2],2);
                }
                forecasts[i%40] = loop.predict(scene, point, path, 0.);
                observed[i%40] = point.angle[2];
            }
            check(std::abs(next_u[2]-tau[2])<=.300000001 && std::abs(next_u[2])<=limits.torque[2],
                  "俯仰阶跃力矩或变化率超限");
            check(point.angle[2]>-.4956 && point.angle[2]<.223 && std::abs(point.velocity[2])<3.,
                  "俯仰阶跃越过制动边界或超速");
            peak_speed = std::max(peak_speed, std::abs(point.velocity[2]));
            if (i>=350 && i<750) peak_amplitude = std::max(peak_amplitude,std::abs(point.angle[2]-x.angle[2]));
            if (mode == 0 && (i == 249 || i == 524 || i == 799))
                check(std::abs(point.angle[2]-path[0][2])<.008, "俯仰全行程阶跃未到位");
            if (i>=1010) check(std::abs(point.angle[2]-x.angle[2])<.006 && std::abs(point.velocity[2])<.02,
                               "连续换向结束后未恢复静止");
            advance_with_friction(scene, point, tau);
            tau = next_u;
        }
        std::printf("俯仰工况 %d，速度峰值 %.4f rad/s，区间中心偏移峰值 %.5f rad\n", mode, peak_speed, peak_amplitude);
        if (mode==1) {
            std::printf("连续换向 20 点预测和保持 RMSE %.3f %.3f mrad\n",
                        1000.*std::sqrt(error/8800.), 1000.*std::sqrt(hold_error/8800.));
            check(error<.25*hold_error, "连续换向预测未能跟随实际闭环运动");
        }
        if (mode==0) check(peak_speed>1.5, "俯仰单次阶跃响应过慢");
        if (mode>0) check(peak_amplitude<.030, "连续换向产生过大偏差");
    }
    targets.fill({-1.22, -.07, -.165});
    Trajectory predicted{};
    double worst = 0., prediction_error = 0., hold_error = 0.;
    const auto initial = x;
    for (int i = 0; i < 600; ++i) {
        const auto u = servo.command(scene, x, targets);
        if (i == 0) predicted = servo.predict(scene, x, targets);
        for (int j = 0; j < 3; ++j) {
            check(std::abs(u[j]) <= limits.torque[j], "力矩越界");
            check(std::abs(u[j] - applied[j]) < .85, "力矩突变");
        }
        advance_with_friction(scene, x, applied, i >= 160 && i < 171 ? .45 : 0.);
        applied = u;
        if (i < 40 && (i % 2)) for (int j = 0; j < 3; ++j) {
            const double err = predicted[i/2][j] - x.angle[j];
            check(std::isfinite(err), "预测位置非有限");
            if (i == 1) check(std::abs(err) < .001, "首个预测点的执行延迟错误");
            worst = std::max(worst, std::abs(err));
            prediction_error += err * err;
            hold_error += std::pow(x.angle[j] - initial.angle[j], 2);
        }
        for (double velocity : x.velocity) check(std::abs(velocity) < 4., "闭环运动超速");
    }
    std::printf("带摩擦仿真 20 点闭环最大位置偏差 %.6g rad\n", worst);
    std::printf("20 点位置 RMSE %.6g rad，保持起点 RMSE %.6g rad\n",
                std::sqrt(prediction_error / 60.), std::sqrt(hold_error / 60.));
    check(std::sqrt(prediction_error / 60.) < .01 && prediction_error < .04 * hold_error,
          "预览位置的整体误差过大");
    for (int j = 0; j < 3; ++j) {
        check(std::abs(x.angle[j] - targets[0][j]) < .004, "扰动后未恢复目标");
        check(std::abs(x.velocity[j]) < .01, "扰动后仍在振荡");
    }
}
}  // namespace

int main() {
    check_input();
    const TcrgModel model{{4.808, .2185, .301, .7107},
        {{.0034, -.0266, .06}, {.061, .388, .0132}, {-.0265, -.0958, .0643}, {.0119, .14936, -.04}},
        {{.02038, .04232, .05117}, {.000174, .000149, .000129}, {.00054, .00067, .000188}, {.00278, .000825, .00234}},
        {{0., 0., .115}, {0., .09, .039}, {0., 0., .0521}, {0., 0., .1579}},
        {.198, .01, .129, .264}, 9.81};
    std::unique_ptr<TcrgContext, decltype(&tcrg_context_destroy)> context(tcrg_context_create(1), tcrg_context_destroy);
    check_control({context.get(), &model, .024, {.04, 1.7}, {{}, 1.1, 0., 0.}});
}
