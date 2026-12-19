#include "gimbal_control/preview_servo.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tcrg::control {
namespace {
constexpr double kTurn = 6.2831853071795864769;
constexpr Axes kp{20., 5., 13.5};
constexpr Axes kd{1.72, .21, .45};
constexpr Axes ki{38., 12., 30.};
constexpr Axes inertia_ratio{.76, .66, .88};
constexpr Axes sliding{.18, .015, .151};
constexpr Axes viscous{.13, .14, .068};
constexpr Axes friction_speed{.105, .075, .095};
constexpr int joint[]{0, 2, 3};
constexpr Axes max_bias{.42, .22, .34};
// 大 yaw 在会话目标路径按对地参考速度限幅；小 yaw、pitch 按关节参考速度。
constexpr Axes max_velocity{6., 2., 1.8};
constexpr Axes max_accel{10., 14., 14.};
constexpr Axes max_slew{54., 19., 60.};  // N·m/s
constexpr Axes bandwidth{30., 33., 36.};

// 临界阻尼二阶滤波器的反向预览。每格权重对 w² t exp(-wt) 积分，尾部保持末值。
const Samples weights = [] {
    Samples result{};
    for (int j = 0; j < 3; ++j) {
        double tail = 1.;
        for (int i = 0; i < kSteps; ++i) {
            const double x = bandwidth[j] * (i + 1.5) * kTick;
            const double following = i + 1 == kSteps ? 0. : (1. + x) * std::exp(-x);
            result[i][j] = tail - following;
            tail = following;
        }
    }
    return result;
}();

inline double bounded(double value, double limit) {
    return std::clamp(value, -limit, limit);
}

double reference_acceleration(int j, double delta, double velocity, double base_rate = 0.) {
    const double w = bandwidth[j], amax = max_accel[j];
    const double desired = .5*w*delta / std::sqrt(1. + .25*w*w*std::abs(delta)/(1.44*amax));
    if (j == 0) {
        // 大 yaw 参考速度上限按对地角速度：base_rate + 关节参考速度。
        const double cruise = bounded(base_rate + desired, max_velocity[0]) - base_rate;
        return amax * std::tanh(2.*w*(cruise - velocity) / amax);
    }
    const double cruise = bounded(desired, max_velocity[j]);
    return amax * std::tanh(2.*w*(cruise - velocity) / amax);
}

// 固定终点的大 yaw 运动中，提前 20 ms 估计制动加速度的变化。
// 只在减速过渡段调整前馈，避免起动时提前加速或在保持时引入速度噪声。
double brake_lead(double distance, double speed, double acceleration, double base_rate = 0.) {
    const double weight = std::clamp((std::abs(speed)-.18)/.62, 0., 1.);
    if (weight == 0. || distance*speed <= 0.) return 0.;
    double v = speed, a = acceleration;
    for (int i = 0; i < 4; ++i) {
        a = reference_acceleration(0, distance, v, base_rate);
        distance -= kTick*(v+.5*kTick*a);
        v += kTick*a;
    }
    if (a*speed > 0. && (a-acceleration)*speed >= 0.) return 0.;
    return weight*bounded(.112*(a-acceleration), .42);
}

double pitch_load(double pitch, double yaw) {
    return 1.162 + 1.09*pitch - .5*pitch*pitch - .075*yaw;
}

// 实测静态负载相对原动力学的差值。俯仰曲线扣除水平底盘的刚体重力项。
Axes load_delta(const TcrgRollLockedState& state, double deflection) {
    const double q = state.angle[2];
    const double yaw = state.angle[1];
    const double pitch = q + .0351408 + .0181859*q + .0233764*q*q
                         + .0105206*std::sin(yaw) + .0073538*(std::cos(yaw)-1.);
    return {0., bounded(.255 * yaw + .38 * deflection, .29),
        pitch_load(pitch, yaw) - 1.041*std::cos(q) - .279*std::sin(q)};
}

double drag(const Scene& scene, int axis, double velocity) {
    return (viscous[axis] - scene.model->damping[joint[axis]]) * velocity +
           sliding[axis] * std::tanh(velocity / friction_speed[axis]);
}

// 简谐运动的二阶差分与相对中心的位移成正比，符号相反。只延拓已知窗口之后的目标。
struct PitchContinuation {
    double weight = 0., frequency = 0., displacement = 0., quadrature = 0.;

    double advance(double t, double fallback) const {
        if (weight == 0.) return fallback;
        const double phase = frequency*t;
        const double delta = displacement*(std::cos(phase)-1.) + quadrature*std::sin(phase);
        return fallback + weight*(bounded(delta, max_velocity[2]*t)-fallback);
    }
};

PitchContinuation pitch_continuation(const Samples& targets, int last, double fraction) {
    // 使用间隔 20 ms 的中心差分，排除预览末端保持的点。
    constexpr int gap = 4;
    double x = 0., z = 0., xx = 0., xz = 0., zz = 0., up = 0., down = 0.;
    const double end = targets.back()[2];
    for (int i = gap; i <= last-gap; ++i) {
        const double a = targets[i][2]-end;
        const double b = .5*(targets[i+gap][2]+targets[i-gap][2])-targets[i][2];
        const double diff = targets[i+gap][2]-targets[i-gap][2];
        up = std::max(up, diff);
        down = std::min(down, diff);
        x += a;
        z += b;
        xx += a*a;
        xz += a*b;
        zz += b*b;
    }
    if (up < .002 || down > -.002) return {};
    const double n = last-2*gap+1;
    xx -= x*x/n;
    xz -= x*z/n;
    zz -= z*z/n;
    if (xx < 1.e-6 || zz < 1.e-10 || xz >= 0.) return {};
    const double gain = -xz/xx;
    const double quality = xz*xz/(xx*zz);
    if (gain <= .08 || gain >= 1.2 || quality < .50) return {};
    const double phase = std::acos(1.-gain);
    const double frequency = phase/(gap*kTick);
    const double displacement = -(x+z/gain)/n;
    const double prior = targets[last-gap][2] + fraction*(targets[last-gap+1][2]-targets[last-gap][2]);
    const double quadrature = (end-prior-gain*displacement)/std::sin(phase);
    // 目标加速度远高于参考限幅时，按末段斜率延长会持续向同一方向加速。
    const double peak = frequency*frequency*std::hypot(displacement, quadrature);
    const double weight = std::clamp((quality-.50)/.35, 0., 1.) *
                          std::clamp(peak/max_accel[2]-1.5, 0., 1.);
    return {weight, frequency, displacement, quadrature};
}

// 在外侧留出制动距离，只对向外运动增加阻尼；回程不会突然释放储能。
double braking(double position, double velocity, double lower, double upper, double margin) {
    const double distance = velocity > 0 ? upper - position : position - lower;
    const double reserve = .021 + .015*std::abs(velocity);
    const double outward = std::max(0., std::abs(velocity) - std::sqrt(38. * std::max(0., distance - reserve)));
    const double blend = std::clamp(1. - (distance-reserve) / (margin + .04), 0., 1.);
    return -std::copysign(.55 * blend * outward, velocity);
}
}  // namespace

void BaseYawMotion::update(double angle, double dt, double time_constant) {
    if (!std::isfinite(angle) || !std::isfinite(dt) || dt < 0. ||
        !(time_constant > 0.) || !std::isfinite(time_constant))
        throw std::invalid_argument("底盘角度或滤波时间无效");
    if (!initialized_) {
        initialized_ = true;
        last_ = angle;
        return;
    }
    if (dt == 0.) return;
    const double alpha = -std::expm1(-dt/time_constant);
    const double before = rate_;
    rate_ += alpha*(std::remainder(angle-last_, kTurn)/dt - rate_);
    acceleration_ += alpha*((rate_-before)/dt - acceleration_);
    last_ = angle;
}

double BaseYawMotion::acceleration() const { return bounded(acceleration_, 8.); }

Samples manual_targets(Axes current, const Axes& rate, const Axes& reference, const Axes& velocity,
                       const double lower[3], const double upper[3]) {
    Samples points{};
    for (int j = 0; j < 3; ++j) {
        const double speed = bounded(rate[j], max_velocity[j]);
        if (speed != 0.) {
            // 限制两侧超前量，避免继承远处的预览终点。反向按键立即从参考附近起算。
            const double v = speed*velocity[j] > 0. ? velocity[j] : 0.;
            const double lead = .055 + v*v/(2.*max_accel[j]);
            const double ahead = std::clamp(std::copysign(1., speed)*(current[j]-reference[j]), 0.,
                                            lead-std::abs(speed)*kTick);
            current[j] = reference[j]+std::copysign(ahead, speed);
        }
        for (int i = 0; i < kSteps; ++i) {
            if (i < 4) current[j] += speed*kTick;
            if (j != 0 || upper[0]-lower[0] < kTurn)
                current[j] = std::clamp(current[j], lower[j], upper[j]);
            points[i][j] = current[j];
        }
    }
    return points;
}

void PreviewBuffer::submit(const Trajectory& positions, std::uint64_t start_ns) {
    if (!start_ns || start_ns < start_ns_) throw std::invalid_argument("预览起始时间无效");
    const bool overlapping = active() && start_ns-start_ns_ <= 25000000;
    // 连续提交时从前一条轨迹在新起点的值插值，不能把上一拍的目标当作当前时刻。
    rolling_ = overlapping && !first_;
    if (rolling_) origin_ = at(start_ns-start_ns_);
    points_ = positions;
    start_ns_ = start_ns;
    first_ = true;
}

Axes PreviewBuffer::at(std::uint64_t elapsed_ns) const {
    const auto k = elapsed_ns/10000000;
    if (k >= points_.size()) return points_.back();
    const double weight = (elapsed_ns%10000000)*1.e-7;
    const auto& previous = k ? points_[k-1] : origin_;
    Axes result{};
    for (int j = 0; j < 3; ++j) result[j] = previous[j] + weight*(points_[k][j]-previous[j]);
    return result;
}

Samples PreviewBuffer::sample(const Axes& current, std::uint64_t now_ns, int& rolling_cursor) {
    if (!active() || now_ns < start_ns_) throw std::logic_error("没有已开始的位置序列");
    if (first_) {
        if (!rolling_) origin_ = current;
        double last = origin_[0];
        for (auto& row : points_) {
            row[0] = last + std::remainder(row[0]-last, kTurn);
            last = row[0];
        }
        first_ = false;
    }
    const auto age = now_ns-start_ns_;
    rolling_cursor = rolling_ && age <= 25000000 ? static_cast<int>((age+2500000)/5000000) : -1;
    Samples result{};
    for (int i = 0; i < kSteps; ++i) {
        const auto t = std::min<std::uint64_t>(age, 200000000) + (i+1)*5000000ULL;
        result[i] = at(t);
    }
    return result;
}

void PreviewServo::reset(const TcrgRollLockedState& state, const Axes& applied, const ServoLimits& limits) {
    limits_ = limits;
    initializing_ = true;
    next_sample_ = 0;
    resting_ = false;
    yaw_coupling_ = 0.;
    yaw_activity_ = 0.;
    pitch_anchor_ = state.angle[2];
    pitch_displacement_ = 0.;
    pitch_rise_speed_ = 0.;
    pitch_direction_ = 0;
    pitch_half_ticks_ = 40;
    pitch_reversal_ = pitch_blend_ = 0.;
    pitch_next_ = pitch_count_ = 0;
    hold_next_ = yaw_ticks_ = pitch_ticks_ = slow_ticks_ = 0;
    motion_age_ = 101;
    motor_speed_ = 0.;
    motor_observed_ = false;
    last_small_yaw_ = state.angle[1];
    yaw_deflection_ = bounded(state.angle[1], .185);
    previous_ = current_ = applied;
    for (int j = 0; j < 3; ++j) {
        q_[j] = state.angle[j];
        v_[j] = 0.;
        bias_[j] = 0.;
    }
}

void PreviewServo::track_pitch_reversals() {
    // 参考速度穿过滞环才计一次换向。静止后的首次运动只确定方向。
    pitch_half_ticks_ = std::min(pitch_half_ticks_+1, 40);
    const int direction = v_[2] > .045 ? 1 : (v_[2] < -.045 ? -1 : 0);
    if (direction && direction != pitch_direction_) {
        // 约 3 Hz 以下保持低频跟随，4 至 6 Hz 逐步降低驱动，继续加快换向时加强阻尼。
        pitch_reversal_ = std::clamp((32.-pitch_half_ticks_)/16., 0., 1.35);
        // 高频下头部与电机的幅度差扩大，适当增加该区间的抑制力度。
        pitch_reversal_ += .15*std::clamp((16.-pitch_half_ticks_)/2.5, 0., 1.);
        pitch_direction_ = direction;
        pitch_half_ticks_ = 0;
    }
    // 实测放大区约为 5 至 9 Hz。离开快速换向时平滑恢复正常控制。
    if (pitch_half_ticks_ >= 31) pitch_reversal_ = 0.;
    pitch_blend_ += .22*(pitch_reversal_-pitch_blend_);
    if (pitch_blend_ < 1.e-6) pitch_blend_ = 0.;
}

const PreviewServo::HoldSample& PreviewServo::history(int age) const {
    return hold_history_[(hold_next_+hold_history_.size()-1-age)%hold_history_.size()];
}

void PreviewServo::observe_hold(const TcrgRollLockedState& state, const Samples& targets,
                                const MotorState& motor, bool fixed_pitch) {
    const auto& target = targets.front();
    const bool yaw_fixed = std::all_of(targets.begin(), targets.end(), [&](const Axes& point) {
        return point[0] == target[0] && point[1] == target[1];
    });
    const auto settled = [&](int j) {
        return std::abs(q_[j]-target[j]) < .0002 && std::abs(v_[j]) < .015;
    };
    const bool same_yaw = hold_target_[0] == target[0] && hold_target_[1] == target[1];
    yaw_ticks_ = yaw_fixed && settled(0) && settled(1) ? std::min(21, same_yaw ? yaw_ticks_+1 : 1) : 0;
    pitch_ticks_ = fixed_pitch && settled(2) ? std::min(21, hold_target_[2] == target[2] ? pitch_ticks_+1 : 1) : 0;
    hold_target_ = target;
    motor_speed_ = motor.calibrated_speed;
    hold_history_[hold_next_] = {state.angle[1], motor.calibrated_pitch, pitch_displacement_,
                                 state.velocity[2]-motor_speed_, state.velocity[2]};
    hold_next_ = (hold_next_+1)%hold_history_.size();
    const bool slow = std::abs(state.velocity[2]) < .60 && std::abs(motor_speed_) < .20 &&
                      std::abs(state.angle[2]-q_[2]) < .016;
    slow_ticks_ = slow && motor_observed_ ? std::min(22, slow_ticks_+1) : 0;
    // 只用固定目标下 40 至 500 ms 前的实测速度识别冲击，避免把正常的阶跃当作扰动。
    if (pitch_ticks_ <= 8 || yaw_ticks_ <= 8) motion_age_ = 101;
    else if (std::abs(history(8).head_speed) > .25) motion_age_ = 8;
    else motion_age_ = std::min(101, motion_age_+1);
}

double PreviewServo::pitch_damping() const {
    if (pitch_ticks_ < 21 || slow_ticks_ < 22 || next_sample_ < 32) return 0.;
    double low = pitch_displacement_, high = low, speed = 0.;
    for (int i = 0; i <= 10; ++i) {
        const auto& sample = history(i);
        low = std::min(low, sample.displacement);
        high = std::max(high, sample.displacement);
        speed = std::max(speed, std::abs(sample.relative_speed));
    }
    // 近半周期内两种测量均显示余振时才增加相对阻尼，电机半个测速刻度以内按零处理。
    const double weight = std::clamp((high-low-.0015)/.0015, 0., 1.) * std::clamp((speed-.10)/.08, 0., 1.);
    const double velocity = motor_speed_-bounded(motor_speed_, .049);
    return weight*bounded(.10*(history(0).head_speed-velocity), .045);
}

// 由两路位移确认已经离开目标，排除单独的头部振动。
double PreviewServo::pitch_excursion(double direction) const {
    double peak = 0.;
    for (const auto& sample : hold_history_) {
        const double distance = direction*(q_[2]-sample.motor_pitch);
        peak = std::max(peak, std::min(distance, distance-direction*sample.displacement));
    }
    return std::clamp((peak-.010)/.006, 0., 1.);
}

double PreviewServo::damp_return(double error, double speed) {
    if (yaw_ticks_ < 21 || pitch_ticks_ < 21 || std::abs(speed) < .25) return 0.;
    const double direction = std::copysign(1., speed);
    const double approach = direction*error;
    const double closing = direction*motor_speed_;
    if (approach < -.006 || approach > .055) return 0.;
    const double level = pitch_excursion(direction);
    // 固定姿态下的实测支撑偏置约 0.11 N·m。只消减推动回摆的部分，避免多次扰动后积分偏向一侧。
    if (approach > 0.) {
        const double excess = std::max(0., direction*(bias_[2]-.11));
        const double returning = std::clamp((std::abs(speed)-.25)/.20, 0., 1.);
        bias_[2] -= direction*std::min(excess, .014*level*returning);
    }
    // 头部和电机共同向目标回摆，进入预计 40 ms 的制动距离后增加阻尼。
    const double near = std::clamp((.040*std::abs(speed)-approach)/.016, 0., 1.);
    const double weight = level*near*std::clamp((approach+.006)/.006, 0., 1.) *
                          std::clamp((closing-.08)/.20, 0., 1.);
    return -direction*weight*std::min(.16, .22*(std::abs(speed)-.25));
}

double PreviewServo::stalled_pitch_rate(double direction) const {
    if (pitch_ticks_ < 21 || next_sample_ < 11 || std::abs(motor_speed_) >= .105) return 0.;
    // 头部波动可能让瞬时误差和速度反复穿越积分阈值。确认电机停滞后检查两路平均误差。
    double low = history(0).motor_pitch, high = low, head = 0., motor = 0.;
    for (int i = 0; i <= 10; ++i) {
        const auto& sample = history(i);
        low = std::min(low, sample.motor_pitch);
        high = std::max(high, sample.motor_pitch);
        motor += sample.motor_pitch;
        head += sample.motor_pitch + sample.displacement;
    }
    const double lag = std::min({direction*(q_[2]-head/11.), direction*(q_[2]-motor/11.),
                                 direction*(q_[2]-history(0).motor_pitch)});
    const double still = std::clamp((.0018-(high-low))/.0008, 0., 1.);
    return 1.35*still*std::clamp((lag-.0042)/.001, 0., 1.);
}

Axes PreviewServo::command(const Scene& scene, const TcrgRollLockedState& state,
                           const Samples& targets, const Axes& extra, int rolling_cursor, const MotorState* motor) {
    if (rolling_cursor < -1 || rolling_cursor > 5) throw std::invalid_argument("滚动预览位置无效");
    motor_observed_ = motor && extra == Axes{};
    if (motor_observed_ && rolling_cursor >= 0) {
        const int size = static_cast<int>(pitch_history_.size());
        pitch_history_[pitch_next_] = {targets[0][2], state.angle[2]};
        pitch_next_ = (pitch_next_+1)%size;
        pitch_count_ = std::min(size, pitch_count_+1);
    } else {
        pitch_count_ = 0;
    }
    pitch_displacement_ = motor ? state.angle[2]-motor->calibrated_pitch : 0.;
    const double pitch_position = motor ? motor->calibrated_pitch : state.angle[2];
    if (motor_observed_) {
        recent_[next_sample_ % recent_.size()] = {state.angle[0], state.angle[1], state.angle[2]};
        ++next_sample_;
    } else {
        next_sample_ = 0;
    }
    resting_ = next_sample_ >= recent_.size();
    constexpr Axes resolution{.0004, .0025, .0007};
    for (int j = 0; resting_ && j < 3; ++j) {
        double low = state.angle[j], high = low;
        for (const auto& row : recent_) {
            low = std::min(low, row[j]);
            high = std::max(high, row[j]);
        }
        resting_ = high-low < resolution[j] && std::abs(q_[j]-state.angle[j]) < .005 &&
                   std::abs(v_[j]) < .015 && std::abs(q_[j]-targets[0][j]) < .0005 &&
                   std::abs(state.velocity[j]) < .07;
    }
    if (resting_) for (const auto& row : targets) if (row != targets[0]) resting_ = false;
    Axes acceleration{};
    TcrgRollLockedState planned = state;
    for (int j = 0; j < 3; ++j) {
        // 直接累加位移，静止时保持精确的零速度，避免浮点误差改变起动方向判断。
        double delta = 0.;
        for (int i = 0; i < kSteps; ++i) delta += weights[i][j] * (targets[i][j] - q_[j]);
        const double w = bandwidth[j];
        const double amax = max_accel[j];
        // 匀速时反解制动曲线，抵消连续跟踪的相位滞后。跳变和孤立序列保留原制动距离。
        if (rolling_cursor >= 0) {
            const double speed = (targets[5][j] - targets[1][j]) / .02;
            const double second = targets[5][j] - 2.*targets[3][j] + targets[1][j];
            const bool world_big_yaw = j == 0 && scene.world_big_yaw_target;
            // 目标点 1、5 在 10 ms、30 ms；大 yaw 对地速度需加回这两点的底盘 yaw 外推差。
            const double base_interval = world_big_yaw
                ? scene.base.yaw_rate + .02*scene.base.yaw_acceleration : 0.;
            const double world_speed = speed + base_interval;
            const double world_second = second +
                (world_big_yaw ? .0001*scene.base.yaw_acceleration : 0.);
            const double limit_speed = world_big_yaw ? world_speed : speed;
            const double limit_second = world_big_yaw ? world_second : second;
            if (std::abs(limit_speed) <= max_velocity[j] && std::abs(limit_second) <= 1.5e-4*amax) {
                // 大 yaw 制动前馈速度截断为 1.75 rad/s 对地速度；换算回关节速度用于制动曲线。
                const double s = world_big_yaw
                    ? bounded(world_speed, 1.75) - base_interval
                    : bounded(speed, j == 0 ? 1.75 : 1.);
                const double z = .25*w*std::abs(s)/(1.44*amax);
                delta += (2.*s/w) * (std::hypot(1., z) + z - 1.);
                // 高速跟随时制动曲线的斜率很小。按逆函数导数修正起步形成的欠程，
                // 只处理沿轨迹方向的滞后，保留换向前和轨迹跳变时的限速、限加速度。
                const double high_speed = world_big_yaw ? world_speed : s;
                if (j == 0 && std::abs(high_speed) > 1.) {
                    const double lag = std::copysign(1., s)*(targets[1][j]-q_[j]-.01*speed);
                    const double gain = (1.+2.*z*z)/std::hypot(1., z) + 2.*z - 1.;
                    const double blend = std::clamp((std::abs(high_speed)-1.)/.35, 0., 1.);
                    delta += std::copysign(blend*gain*std::clamp(lag-.002, 0., .05), s);
                }
                // 平滑目标以 40 ms 间隔估计加速度，消除预览滤波的转向误差。
                const double a = (targets[17][j]-2.*targets[9][j]+targets[1][j])/.0016;
                const double blend = std::clamp(2. - std::abs(a)/(.6*amax), 0., 1.);
                constexpr Axes lead{.00225, .00172, .00155};
                delta -= lead[j]*a*blend;
            }
        }
        acceleration[j] = reference_acceleration(j, delta, v_[j],
                                                  j == 0 && scene.world_big_yaw_target ? scene.base.yaw_rate : 0.);
    }
    // 两根 yaw 同时加速会叠加负载，力矩受变化率限制后两轴实际起动时刻不同。
    // 只在同时快速起动时限制参考加速度，保留减速、换向及平滑跟踪的制动能力。
    const double level = std::clamp((std::abs(acceleration[0])-5.)/3., 0., 1.);
    const auto starting = [&](int j) {
        const double rate = std::copysign(1., acceleration[j])*v_[j];
        return std::clamp(1.+rate/.02, 0., 1.);
    };
    if (acceleration[0]*acceleration[1] > 0.) {
        const double blend = starting(0)*starting(1);
        const double small_level = std::clamp((std::abs(acceleration[1])-6.)/3., 0., 1.);
        acceleration[0] = bounded(acceleration[0], max_accel[0]-2.5*small_level*blend);
        acceleration[1] = bounded(acceleration[1], max_accel[1]-5.*level*blend);
        // 同向加速时两轴负载叠加。起动后逐步收缓加速度，保留制动和连续跟踪能力。
        if (rolling_cursor < 0 && acceleration[0]*v_[0] > 0. && acceleration[1]*v_[1] > 0.) {
            const double speed = std::min(std::abs(v_[0]), std::abs(v_[1]));
            const double effort = std::clamp((speed-.32)/.30, 0., 1.)*level*small_level;
            acceleration[0] = bounded(acceleration[0], max_accel[0]-2.5*small_level-1.5*effort);
            acceleration[1] = bounded(acceleration[1], max_accel[1]-5.*level-2.5*effort);
        }
    }
    if (rolling_cursor < 0 && v_[0]*v_[1] > 0. && acceleration[1]*v_[1] > 0.) {
        const double reserve = std::max(0., 1.55-std::abs(v_[1]));
        const double sharing = std::clamp((std::abs(v_[0])-.45)/.40, 0., 1.);
        acceleration[1] = bounded(acceleration[1], 32.*reserve+max_accel[1]*(1.-sharing));
    }
    for (int j = 0; j < 3; ++j) {
        const double new_v = v_[j] + acceleration[j] * kTick;
        q_[j] += .5 * (v_[j] + new_v) * kTick;
        v_[j] = new_v;
        if (j > 0) {
            q_[j] = std::clamp(q_[j], limits_.lower[j], limits_.upper[j]);
            if ((q_[j] == limits_.lower[j] && v_[j] < 0) || (q_[j] == limits_.upper[j] && v_[j] > 0)) v_[j] = 0.;
        }
        planned.velocity[j] = v_[j];
        acceleration[j] *= inertia_ratio[j];
    }
    track_pitch_reversals();
    // 头部与电机在连续换向时存在明显相位差。只调整俯仰自身的惯量前馈，
    // 并保留逆动力学中用于补偿两根 yaw 轴的耦合力矩。
    const double pitch_inertia = scene.model->inertia[3][0] + scene.model->mass[3]*
        (std::pow(scene.model->com[3][1], 2) + std::pow(scene.model->com[3][2], 2));
    // 头部振动时电机可能仍静止。用真实电机位移识别静摩擦释放，
    // 只卸掉同向积累的多余积分，保留负载支撑与编码器量化余量。
    if (!motor || initializing_ || std::abs(v_[2])>.035 || std::abs(bias_[2])<.14) {
        pitch_anchor_ = pitch_position;
    } else {
        const double direction = std::copysign(1., bias_[2]);
        const double movement = (pitch_position-pitch_anchor_)*direction;
        if (movement < 0.) pitch_anchor_ = pitch_position;
        if (movement > .00065) {
            bias_[2] -= direction*std::min({std::abs(bias_[2])-.14, 18.*(movement-.00065), .022});
            pitch_anchor_ = pitch_position - direction*.00065;
        }
    }
    yaw_deflection_ = bounded(yaw_deflection_ + state.angle[1] - last_small_yaw_, .185);
    last_small_yaw_ = state.angle[1];
    const auto load = load_delta(state, yaw_deflection_);
    Axes feed{};
    if (tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain,
                                          &scene.base, &planned, acceleration.data(), feed.data()))
        throw std::runtime_error(tcrg_last_error());
    previous_ = current_;
    if (initializing_) {
        const Axes zero{};
        Axes gravity{};
        auto rest = state;
        for (double& v : rest.velocity) v = 0.;
        if (tcrg_roll_locked_inverse_dynamics(scene.context, scene.model, scene.roll, &scene.terrain,
                &scene.base, &rest, zero.data(), gravity.data())) throw std::runtime_error(tcrg_last_error());
        for (int j = 0; j < 3; ++j)
            if (std::abs(state.velocity[j]) < .1) bias_[j] = bounded(previous_[j] - gravity[j] - load[j], max_bias[j]);
        initializing_ = false;
    }
    // 两轴同向起动时大 yaw 力矩上升较慢，限制小 yaw 的起动增量，并保留两轴测速延迟补偿。
    const auto fixed = [&](int axis) {
        return rolling_cursor < 0 && std::all_of(targets.begin(), targets.end(),
            [&](const Axes& row) { return row[axis] == targets.back()[axis]; });
    };
    const bool fixed_yaw = fixed(0), fixed_small = fixed(1), fixed_pitch = fixed(2);
    if (motor) observe_hold(state, targets, *motor, fixed_pitch);
    else yaw_ticks_ = pitch_ticks_ = slow_ticks_ = 0;
    pitch_rise_speed_ = fixed_pitch && v_[2] > .015 ? std::max(pitch_rise_speed_, v_[2]) : 0.;
    const double braking_feed = fixed_yaw ? brake_lead(targets.back()[0]-q_[0], v_[0],
                                                       acceleration[0]/inertia_ratio[0],
                                                       scene.world_big_yaw_target ? scene.base.yaw_rate : 0.) : 0.;
    constexpr double yaw_ratio = .18;
    const double same_direction = std::clamp(v_[0]*v_[1]/.025, 0., 1.);
    yaw_activity_ = std::max(level, .96*yaw_activity_);
    // 大 yaw 速度反馈以相对地面的角速度为准。目标序列已将世界系目标减去底盘 yaw 外推，
    // v_[0] 是关节参考速度；加回 base.yaw_rate 得到世界系参考速度，与实际关节速度加
    // base.yaw_rate 后的世界系实际速度相减。速度/加速度限幅、摩擦/惯量前馈、轴间耦合、
    // 速度估计延迟前导和阻尼增益调度仍使用关节量。
    const double big_yaw_world_reference = scene.base.yaw_rate + v_[0];
    const double big_yaw_world_rate = scene.base.yaw_rate + state.velocity[0];
    for (int j = 0; j < 3; ++j) {
        const double e = q_[j] - state.angle[j];
        const double dv = j == 0 ? big_yaw_world_reference - big_yaw_world_rate
                                 : v_[j] - state.velocity[j];
        double brake = j == 0 ? 0. : braking(state.angle[j], state.velocity[j],
            limits_.lower[j] - limits_.margin, limits_.upper[j] + limits_.margin, limits_.margin);
        double relative = 0.;
        if (motor && j > 0) {
            const double encoder_brake = braking(motor->angle[j], motor->velocity[j],
                limits_.lower[j] - limits_.margin, limits_.upper[j] + limits_.margin, limits_.margin);
            if (std::abs(encoder_brake) > std::abs(brake)) brake = encoder_brake;
            if (j == 2) {
                // 电机与头部的相对运动集中在 8 至 9 Hz，分担位置与速度反馈，避免放大头部余振。
                const double residual = brake == 0. ? pitch_damping() : 0.;
                relative = bounded(5.*pitch_displacement_ + .245*(state.velocity[j]-motor->calibrated_speed)
                                   + residual, .32);
                // 高位回程的电机速度反向较晚，增加电机端的制动，限制低速量化噪声。
                const double high = std::clamp((state.angle[j]+.04)/.14, 0., 1.);
                const double slip = v_[j]-motor->calibrated_speed;
                relative += high*bounded(.12*std::copysign(std::max(0., std::abs(slip)-.065), slip), .14);
                // 长行程上行制动时，只有两路反馈都滞后才补偿静摩擦。低速保持前平滑撤除。
                if (pitch_rise_speed_ > 1.15 && acceleration[j] < 0. && brake == 0. && extra == Axes{}) {
                    const double rise = std::clamp((pitch_rise_speed_-1.15)/.30, 0., 1.);
                    const double band = std::clamp(std::min((v_[j]-.015)/.070, (.96-v_[j])/.46), 0., 1.);
                    const double lag = std::min(e, q_[j]-pitch_position);
                    relative += rise*band*std::clamp(8.*(lag-.001), 0., .050);
                }
            }
        }
        // 两轴惯量耦合使小 yaw 跟随大 yaw 的实际加减速。把限幅和反馈造成的
        // 大 yaw 力矩差折算到小 yaw，平滑退出，避免在保持时传递速度噪声。
        double slew = max_slew[j]*kTick;
        if (j == 1) {
            const double residual = current_[0] - feed[0] - load[0] - drag(scene, 0, v_[0]) - bias_[0];
            const double lead = (1.-same_direction)*.005*acceleration[0]/inertia_ratio[0];
            const double coupled = bounded(yaw_ratio*residual + lead, .17)*yaw_activity_;
            yaw_coupling_ += .59*(coupled-yaw_coupling_);
            double share = 1.-same_direction;
            // 大 yaw 已在制动且小 yaw 跑得更快时，提前抵消制动传递给小 yaw 的加速力矩。
            if (current_[0]*v_[1] < 0. && yaw_coupling_*v_[1] < 0.) {
                const double excess = -std::copysign(1., v_[1])*dv;
                share += same_direction*std::clamp((excess-.05)/.22, 0., 1.);
            }
            if (yaw_coupling_*brake >= 0.) feed[1] += share*yaw_coupling_;
            const double big_increment = current_[0]-previous_[0];
            if (brake == 0. && v_[0]*v_[1] > 0. && v_[1]*acceleration[1] > 0. &&
                v_[0]*acceleration[0] > 0. && big_increment*v_[0] > 0. &&
                std::abs(big_increment) >= max_slew[0]*kTick-1.e-9)
                slew = 14.*kTick;
        }
        constexpr Axes preload{.075, .022, .082};
        double correction = preload[j] * std::tanh(e / .013);
        if (j == 2 && pitch_blend_ > 0. && brake == 0.) {
            // 连续换向时降低摩擦预紧和驱动前馈，利用电机侧速度吸收余振。
            // 预测中以刚体速度近似电机速度。静态重力、积分和行程制动独立保留。
            const double motor_speed = motor ? motor->calibrated_speed : state.velocity[j];
            const double drive = .20*pitch_inertia*acceleration[j] + .16*v_[j]
                               + .42*sliding[j]*std::tanh(v_[j]/friction_speed[j]);
            const double intensity = std::min(pitch_blend_, 1.);
            const double damping = bounded(.12*motor_speed + .04*state.velocity[j], .22);
            correction -= pitch_blend_*(drive + damping) + intensity*(.82*correction + 1.5*e);
        }
        // 到位后受到外力时，利用电机侧速度制动。参考静止、目标很近时才介入，
        // 根据两路速度和位置误差平滑撤除，避开编码器量化和静摩擦区。
        if (j == 2 && brake == 0.) {
            const double rest = std::clamp(1.-std::abs(v_[j])/.10, 0., 1.) *
                std::clamp(1.-std::abs(targets[0][j]-q_[j])/.005, 0., 1.);
            const double motor_speed = motor ? motor->calibrated_speed : state.velocity[j];
            const double disturbed = std::clamp(std::max((std::abs(e)-.006)/.012,
                (std::abs(state.velocity[j])-.16)/.32), 0., 1.);
            correction -= rest*disturbed*bounded(.21*motor_speed + .09*state.velocity[j], .29);
            if (motor_observed_) correction += damp_return(e, state.velocity[j]);
        }
        // 偏航制动末段可能被静摩擦卡住。只在接近终点、参考与目标同向牵引时增加预紧力。
        if (j < 2 && (j == 0 ? fixed_yaw : fixed_small) && brake == 0. && extra == Axes{} &&
            e*(targets.back()[j]-state.angle[j]) > 0.) {
            const double slow = std::clamp(1.-std::abs(v_[j])/.24, 0., 1.);
            const double approach = std::copysign(1., e)*state.velocity[j];
            const double weight = std::clamp((.20-approach)/.14, 0., 1.);
            const double lag = std::min(std::abs(e), std::abs(targets.back()[j]-state.angle[j]));
            const double engage = std::clamp((lag-.003)/.008, 0., 1.);
            correction += std::copysign((j == 0 ? .110 : .030)*slow*weight*engage, e);
        }
        // 接近静止时降低偏航微分增益，抑制电机端振动和小 yaw 编码器量化噪声。
        const double motion = std::clamp(std::abs(v_[j])/.32 + std::max(0., std::abs(e)-.006)/.016, 0., 1.);
        constexpr Axes hold_gain{.34, .56, 1.};
        const double damping = kd[j] * (hold_gain[j] + (1.-hold_gain[j])*motion);
        // 快速偏航时，速度估计使用一段时间内的位置差。让速度参考经过相近的延迟，
        // 避免将加速段的相位差当成额外的阻力。
        // 同向起动实测大 yaw 先滞后再超调，减小参考侧延迟使驱动和制动都提前。
        const double yaw_rate_delay = j == 0 ? .011-.009*same_direction : .006;
        const double lead = j < 2 ? yaw_activity_*yaw_rate_delay*acceleration[j]/inertia_ratio[j] : 0.;
        const double u = feed[j] + load[j] + drag(scene, j, v_[j]) + kp[j] * e + damping * (dv-lead)
                         + brake + bias_[j] + correction + relative + (j == 0 ? braking_feed : 0.);
        if (!std::isfinite(u)) throw std::runtime_error("预览控制力矩无效");
        const double moving = std::clamp(std::abs(v_[j]) / .32, 0., 1.);
        bias_[j] *= 1. - kTick * 6. * moving;
        constexpr Axes deadband{.0015, .001, .002};
        const double integral_error = std::copysign(std::max(0., std::abs(e) - deadband[j]), e);
        // 到位后避免静摩擦下的微小残差持续累积，导致数秒后突然滑动。
        const double hold = j == 2 ? std::clamp(1.-std::abs(v_[j])/.035, 0., 1.) : 0.;
        double integrate = 1. - hold*std::clamp((.0058-std::abs(e))/.0013, 0., 1.);
        // 快速制动时只要尚未越过终点，就不把参考超前量积成反向力矩。
        if (j == 0 && fixed_yaw && acceleration[0]*v_[0] < 0. && e*v_[0] < 0. &&
            (targets.back()[0]-state.angle[0])*v_[0] > 0.) integrate *= 1.-moving;
        if (std::abs(dv) < .55 && std::abs(e) < .065 && std::abs(u) < limits_.torque[j]) {
            const double stalled = j == 2 ? std::clamp((std::abs(e)-.0045)/.004, 0., 1.) *
                std::clamp(1.-std::abs(state.velocity[j])/.12, 0., 1.) *
                std::clamp(1.-std::abs(v_[j])/.09, 0., 1.) : 0.;
            double rate = bounded(ki[j] * (1.+6.*stalled)*integral_error*integrate, 1.45);
            // 保持时头部和电机均停在容差外才加快积分。编码器一旦滑动，恢复原速率并按位移卸载。
            if (j == 2 && motor_observed_ && fixed_pitch && brake == 0. && std::abs(v_[j]) < .035) {
                const double direction = std::copysign(1., e);
                const double lag = std::min(std::abs(e), direction*(q_[j]-pitch_position));
                const double engaged = std::clamp((lag-.0045)/.0012, 0., 1.);
                const double slow = std::clamp((.105-std::max(std::abs(state.velocity[j]),
                                               std::abs(motor->calibrated_speed)))/.055, 0., 1.);
                const double reserve = std::clamp((.23-direction*bias_[j])/.05, 0., 1.);
                const double assist = std::max(1.35*engaged*slow, stalled_pitch_rate(direction));
                rate = direction*std::max(std::abs(rate), assist*hold*reserve);
            }
            bias_[j] = bounded(bias_[j] + kTick * rate, max_bias[j]);
        }
        const double excitation = brake*extra[j] < 0. ? 0. : extra[j];
        const double request = u + excitation - previous_[j];
        if (j == 1 && request*v_[1] < 0.) slew = max_slew[j]*kTick;
        double du = bounded(request, slew);
        if (j == 1 && same_direction > 0. && brake == 0. && current_[0]*v_[1] > 0. && extra == Axes{}) {
            // 给速度反馈留出制动余量。位置逐渐超前时平滑撤除补偿，避免回程时继续加速。
            const double deficit = yaw_ratio*current_[0] - (previous_[1]+du);
            const double ahead = -std::copysign(1., v_[1])*e;
            const double weight = std::clamp(1.-std::max(0., ahead-.004)/.021, .45, 1.);
            if (deficit*v_[1] > 0. && yaw_coupling_*deficit > 0.)
                du = bounded(du + weight*same_direction*bounded(yaw_coupling_, std::abs(deficit)), slew);
        }
        current_[j] = bounded(previous_[j] + du, limits_.torque[j]);
    }
    return current_;
}

// 用最近 120 ms 和已经收到的未来目标共同确认周期。匹配只限于实测历史，
// 同时检查头部实测相位，防止扰动、改变幅值或突然停止时重复上一段运动。
void PreviewServo::predict_repeated_pitch(const Samples& targets, double age, Trajectory& result) const {
    constexpr int past = 24;
    if (pitch_count_ < kSteps+past+2 || pitch_blend_ < .05) return;
    const int size = static_cast<int>(pitch_history_.size());
    const auto at = [&](int i) -> const PitchSample& {
        return pitch_history_[(pitch_next_+size-1-i)%size];
    };
    const int last = kSteps-1-static_cast<int>(std::ceil(age));
    double low = targets[0][2], high = low;
    for (int j = 1; j <= last; ++j) {
        low = std::min(low, targets[j][2]);
        high = std::max(high, targets[j][2]);
    }
    if (high-low < .002) return;
    double cost = 1.e10, mix = 0.;
    int lag = 0;
    for (int i = kSteps; i+past+1 < pitch_count_; ++i) {
        // 在两个相邻采样的历史波形之间做最小二乘插值，允许非整数周期。
        double aa = 0., ab = 0., bb = 0.;
        for (int j = -past; j <= last; ++j) {
            const double target = j < 0 ? at(-j).target : targets[j][2];
            const double a = target-at(i-j).target, b = at(i-j+1).target-at(i-j).target;
            aa += a*a;
            ab += a*b;
            bb += b*b;
        }
        const double x = bb > 1.e-15 ? std::clamp(ab/bb, 0., 1.) : 0.;
        const double mse = std::max(0., aa-x*(2.*ab-x*bb))/(past+1+last);
        if (mse < cost) {
            cost = mse;
            mix = x;
            lag = i;
        }
    }
    const auto prior = [&](int step) {
        return (1.-mix)*at(lag-step).angle + mix*at(lag-step+1).angle;
    };
    double error = 0.;
    for (int j = 0; j <= past; ++j) {
        const double delta = prior(-j)-at(j).angle;
        error += delta*delta;
    }
    const double match = std::clamp(1.25-12.*std::sqrt(cost)/(high-low), 0., 1.);
    const double repeat = std::clamp(1.25-std::sqrt(error/(past+1))/.006, 0., 1.);
    for (int i = 0; i < 20; ++i) {
        const double weight = match*repeat*std::min(1., .2*i);
        result[i][2] += weight*bounded(prior(2*i+2)-result[i][2], .035);
    }
}

void PreviewServo::predict_held_yaw(const TcrgRollLockedState& state, const Samples& targets,
                                     Trajectory& result) const {
    if (yaw_ticks_ < 21 || next_sample_ < 21 || std::abs(state.velocity[0]) >= .08 ||
        std::abs(state.velocity[1]) >= .70 || std::abs(state.angle[0]-q_[0]) >= .007 ||
        std::abs(state.angle[1]-q_[1]) >= .014) return;
    for (const auto& row : targets)
        if (row[0] != hold_target_[0] || row[1] != hold_target_[1]) return;
    // 区分围绕固定位置的振动和持续滑动。最近半段与前半段的均值相差过大时保留耦合预测。
    double sum = 0., drift = 0.;
    for (int i = 0; i < 21; ++i) {
        const double angle = history(i).small_yaw;
        sum += angle;
        if (i < 10) drift += angle-history(i+11).small_yaw;
    }
    if (std::abs(drift/10.) > .0045) return;
    const double current = state.angle[1];
    for (int i = 0; i < 20; ++i)
        result[i][1] = current + std::min(1., .25*(i+1))*(sum/21.-current);
}

void PreviewServo::predict_pitch_recovery(const TcrgRollLockedState& state, Trajectory& result) const {
    if (yaw_ticks_ < 21 || pitch_ticks_ < 21 || motion_age_ > 100 ||
        std::abs(state.velocity[0]) >= .08 || std::abs(state.velocity[1]) >= .40) return;
    const double q = state.angle[2], v = state.velocity[2], ref = q_[2], bias = bias_[2];
    const double drive = current_[2] - pitch_load(ref+.035, state.angle[1]) - bias;
    const bool driving = drive*v > .10*std::abs(v) || drive*motor_speed_ > .15*std::abs(motor_speed_);
    const auto unit = [](double x) { return std::clamp(x, 0., 1.); };
    const double excursion = std::max(pitch_excursion(1.), pitch_excursion(-1.));
    const double impact = excursion*unit((std::hypot(q-ref, v/42.)-.004)/.008);
    if (driving && impact == 0.) return;
    double center = 0., low = history(0).motor_pitch, high = low;
    for (int i = 0; i < 6; ++i) {
        const double angle = history(i).motor_pitch;
        center += angle/6.;
        low = std::min(low, angle);
        high = std::max(high, angle);
    }
    constexpr double omega = kTurn*9.1;
    const double amplitude = std::hypot(q-center, v/omega);
    const bool toward = (ref-center)*bias > 0.;
    const double lag = std::abs(ref-center);
    const double unloading = toward ? unit((std::abs(bias)-.05)/.10)*unit((lag-.003)/.002) : 0.;
    const double weight = driving ? 0. : unit((amplitude-.0008)/.0015)*(1.-unloading);
    if (weight == 0. && impact == 0.) return;
    const double quiet = unit((.005-(high-low))/.003)*unit((.45-std::abs(motor_speed_))/.25)*
                         unit((.015-std::abs(history(0).motor_pitch-ref))/.005);
    const bool returning = v*(q-ref) <= 0. || drive*v < 0.;
    // 实测从目标上方回摆的衰减较慢。两路共同大幅偏离时，短期运动受当前位移和速度主导。
    const double base = ref + std::clamp((bias-.12)*.04, -.006, .004);
    const double decay = 23.-7.*std::tanh((q-ref)/.015);
    constexpr double frequency = 36.;
    for (int i = 0; i < 20; ++i) {
        const double t = (i+1)*.01;
        const double blend = impact*unit((t-.02)/.02)*unit((.20-t)/.05);
        const double equilibrium = base + blend*(ref-base);
        const double fast = equilibrium + std::exp(-decay*t)*((q-equilibrium)*std::cos(frequency*t) +
                            (v+decay*(q-equilibrium))/frequency*std::sin(frequency*t));
        const double mix = returning ? .75*unit((t-.04)/.04)*unit((.24-t)/.08) : 0.;
        double& original = result[i][2];
        const double moving = original + mix*(fast-original);
        // 电机停下后，头部仍绕近期电机角振动。积分即将克服静摩擦时允许中心向参考移动。
        const double wave = std::exp(-4.*t)*((q-center)*std::cos(omega*t)+v/omega*std::sin(omega*t));
        const double slip = toward ? unit((std::abs(bias)+.8*t-.18)/.065)*unit((lag-.004)/.0015) : 0.;
        const double rest = center + wave + slip*(ref-center)*unit(t/.06);
        const double recovery = weight*(moving + quiet*(rest-moving)-original);
        original += bounded((1.-blend)*recovery + blend*(fast-original), std::min(.25*t, .015));
    }
}

Trajectory PreviewServo::predict(const Scene& scene, const TcrgRollLockedState& state,
                                 const Samples& targets, double rolling_cursor) const {
    PreviewServo controller = *this;
    TcrgRollLockedState x = state;
    Trajectory result{};
    auto future = targets;
    Axes slope{}, curvature{};
    if (!(rolling_cursor == -1. || (rolling_cursor >= 0. && rolling_cursor <= 5.)))
        throw std::invalid_argument("滚动预览位置无效");
    const bool same_target = std::all_of(targets.begin(), targets.end(), [&](const Axes& row) {
        return row == targets[0];
    });
    if (resting_ && same_target && std::abs(targets[0][0]-q_[0]) < .0005 &&
        std::abs(targets[0][1]-q_[1]) < .0005 && std::abs(targets[0][2]-q_[2]) < .0005) {
        result.fill({x.angle[0], x.angle[1], x.angle[2]});
        return result;
    }
    PitchContinuation pitch{};
    const bool world_big_yaw = scene.world_big_yaw_target;
    const auto base_shift = [&](double t) {
        return scene.base.yaw_rate*t + .5*scene.base.yaw_acceleration*t*t;
    };
    const double target_back_time = kSteps*kTick;
    auto extend = [&](double steps) {
        Axes point = targets.back();
        // 相对于当前预测窗口再延长 130 ms，窗口传输耗时单独补足。
        const double t = std::min(steps, 26.+rolling_cursor)*kTick;
        for (int j = 0; j < 3; ++j) {
            const double delta = t*bounded(slope[j] + (.02 + .5*t)*curvature[j], max_velocity[j]);
            point[j] += j == 2 ? pitch.advance(t, delta) : delta;
            // 大 yaw 目标窗口是世界系目标换算后的关节目标；延拓时把世界系位移换回关节目标。
            if (j == 0 && world_big_yaw)
                point[0] += base_shift(target_back_time) - base_shift(target_back_time + t);
            if (j) point[j] = std::clamp(point[j], limits_.lower[j], limits_.upper[j]);
        }
        return point;
    };
    if (rolling_cursor >= 0) {
        // 终点可能位于两个采样时刻之间。在终点之前 40 和 80 ms 处各取一次插值，
        // 防止末端保持部分参与速度差分，也防止预测跨越半步时跳变。
        const int count = static_cast<int>(std::ceil(rolling_cursor));
        const int last = kSteps-1-count;
        const double fraction = count-rolling_cursor;
        for (int j = 0; j < 3; ++j) {
            const auto past = [&](int k) {
                return targets[k][j] + fraction*(targets[k+1][j]-targets[k][j]);
            };
            const double a = targets.back()[j], b = past(last-8), c = past(last-16);
            double slope_value = (a-b)/.04;
            double curvature_value = (a-2.*b+c)/.0016;
            if (j == 0 && world_big_yaw) {
                // 尾部 40 ms 的世界系目标速度、加速度：关节差分加回底盘 yaw 的贡献。
                slope_value += scene.base.yaw_rate + .18*scene.base.yaw_acceleration;
                curvature_value += scene.base.yaw_acceleration;
            }
            slope[j] = bounded(slope_value, max_velocity[j]);
            curvature[j] = bounded(curvature_value, max_accel[j]);
        }
        pitch = pitch_continuation(targets, last, fraction);
        for (int k = 1; k <= count; ++k) future[last+k] = extend(k-fraction);
    }
    for (int i = 0; i < kSteps; ++i) {
        if (i) {
            std::move(future.begin()+1, future.end(), future.begin());
            future.back() = rolling_cursor < 0 ? targets.back() : extend(i + rolling_cursor);
            controller.command(scene, x, future, {}, rolling_cursor < 0. ? -1 : 0);
        }
        TcrgRollLockedState next{};
        const auto load = load_delta(x, controller.yaw_deflection_);
        auto effective = controller.previous_;
        for (int j = 0; j < 3; ++j)
            effective[j] -= load[j] + drag(scene, j, x.velocity[j]);
        if (tcrg_roll_locked_forward_step(scene.context, scene.model, scene.roll, &scene.terrain,
                &scene.base, &x, effective.data(), kTick, 1, &next))
            throw std::runtime_error(tcrg_last_error());
        for (int j = 0; j < 3; ++j) {
            next.velocity[j] = x.velocity[j] + (next.velocity[j] - x.velocity[j]) / inertia_ratio[j];
            next.angle[j] = x.angle[j] + .5*kTick*(x.velocity[j] + next.velocity[j]);
        }
        x = next;
        if (i % 2 == 1) {
            for (int j = 0; j < 3; ++j) {
                if (!std::isfinite(x.angle[j])) throw std::runtime_error("运动预测无效");
                result[i / 2][j] = x.angle[j];
            }
        }
    }
    if (!motor_observed_) return result;
    // 逐轴处理静摩擦下的保持。任何一轴即将启动或强烈转动时保留耦合预测。
    const bool stationary = same_target && rolling_cursor < 0 && next_sample_ >= recent_.size() &&
        std::all_of(v_.begin(), v_.end(), [](double v) { return std::abs(v)<.12; });
    constexpr Axes still_speed{.08, .08, .12}, span{.00055, .0025, .0015};
    constexpr Axes close{.007, .007, .012}, excursion{.009, .009, .014};
    for (int j = 0; j < 3; ++j) {
        const double q = state.angle[j], v = state.velocity[j];
        if (stationary && std::abs(q_[j]-targets[0][j])<.0005 && std::abs(v_[j])<.015 &&
            std::abs(v)<still_speed[j] && std::abs(q-q_[j])<close[j]) {
            double lo = q, hi = q, offset = 0.;
            for (const auto& row : recent_) {
                lo = std::min(lo, row[j]);
                hi = std::max(hi, row[j]);
            }
            for (const auto& row : result) offset = std::max(offset, std::abs(row[j]-q));
            if (hi-lo < span[j] && offset < excursion[j]) {
                for (auto& row : result) row[j] = q;
                continue;
            }
        }
        // 只在完整的刚体预测上叠加实测残差。两个时间节点的单位均为 mrad。
        const double e = bounded((q-q_[j])/.005, 3.);
        const double d = bounded((v-v_[j])/.1, 3.);
        const double b = bounded(bias_[j]/.06, 3.);
        const double speed = bounded(v/.8, 3.);
        const double direction = std::tanh(v_[j]/.08);
        double early, late;
        if (rolling_cursor >= 0) {
            const double a = bounded((result[19][j]-2.*result[9][j]+q)/.025, 3.);
            if (j == 0) early = late = 1.613*e + 2.485*a;
            else if (j == 1) {
                const auto range = std::minmax_element(targets.begin(), targets.end(),
                    [](const Axes& lhs, const Axes& rhs) { return lhs[1] < rhs[1]; });
                // 小 yaw 连续运动时，摩擦随参考速度换向，积分反映偏航负载。微小预览变化逐步过渡。
                const double movement = std::min(1., ((*range.second)[1]-(*range.first)[1])/.01);
                const double rate = bounded(v_[1]/.8, 3.);
                const double moving_early = 1.765*e - .501*d - 3.806*b + 6.436*rate - 2.556*direction + 1.480*a;
                const double moving_late = 1.435*e + 1.226*d - 3.851*b + 7.518*rate - 3.671*direction + 1.718*a;
                early = (1.-movement)*(.996*e - 1.556*d + .163*a) + movement*moving_early;
                late = (1.-movement)*(1.242*e + .626*d + .073*a) + movement*moving_late;
            } else early = late = 1.397*e - 1.360*direction;
        } else if (j == 0) {
            early = late = -1.508*d + 9.138*speed - 4.238*direction;
        } else if (j == 1) {
            const double f = bounded((result[19][j]-result[9][j])/.08, 3.);
            const double w = bounded((result[4][j]-q)/.04, 3.);
            early = -5.523*b - 8.770*speed + 7.612*f + 15.155*w;
            late = -5.864*b - 4.089*speed + 13.902*f - .686*w;
        } else {
            const double m = bounded(pitch_displacement_/.005, 3.);
            early = .849*e - 1.700*b - 1.602*direction - 4.725*m;
            late = 2.558*e - 2.286*b - 2.232*direction - 1.187*m;
        }
        const bool rolling_pitch = rolling_cursor >= 0 && j == 2;
        bool reversing = false;
        if (rolling_pitch) {
            // 在当前预测内判断是否换向，换向后减弱原方向的摩擦修正。
            double previous = q, low = 0., high = 0.;
            for (const auto& row : result) {
                const double speed = (row[j]-previous)/.01;
                low = std::min(low, speed);
                high = std::max(high, speed);
                previous = row[j];
            }
            reversing = low < -.06 && high > .06;
        }
        for (int i = 0; i < 20; ++i) {
            const double t = (i+1)*.01;
            const double correction = early*std::min(t/.08, 1.) + (late-early)*std::max((t-.08)/.12, 0.);
            double scale = rolling_pitch ? std::min(.5*i, 1.) : 1.;
            if (reversing) scale -= .125*std::max(0, i-13);
            result[i][j] += .001*scale*bounded(correction, std::min(90.*t, 7.));
        }
    }
    predict_held_yaw(state, targets, result);
    if (rolling_cursor >= 0.) predict_repeated_pitch(targets, rolling_cursor, result);
    else if (same_target && targets.front() == hold_target_) predict_pitch_recovery(state, result);
    return result;
}

}  // namespace tcrg::control
