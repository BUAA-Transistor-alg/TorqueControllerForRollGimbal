#pragma once

#include "device_ipc/chassis_pose.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tcrg::device {

// 本车平地多姿态拟合。锁定角是中心姿态的等效运动学参数，机械保护仍读取原编码器。
inline constexpr double kCalibratedRoll = .0092934;

struct PitchProjectionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// 重力方向在头部 y 轴上的投影等于 sin(head_pitch)。对名义转动链求导，
// 从陀螺速率中扣除底盘与两根 yaw 转轴的贡献。轴间安装误差已包含在静态标定中。
inline double joint_pitch_rate(double head_pitch, double head_rate, double slope,
                               double phase, double yaw, double pitch, double big_rate, double small_rate) {
    const double x = -std::sin(slope)*std::cos(phase), y = std::sin(slope)*std::sin(phase);
    const double z = std::cos(slope);
    const double sr = std::sin(kCalibratedRoll), cr = std::cos(kCalibratedRoll);
    const double ss = std::sin(yaw), cs = std::cos(yaw);
    const double sp = std::sin(pitch), cp = std::cos(pitch);
    const double rx = x*cr - z*sr, rz = x*sr + z*cr;
    const double db = (-y*cr*ss - x*cs)*cp + y*sr*sp;
    const double ds = -(rx*cs + y*ss)*cp;
    const double dp = rz*cp - (-rx*ss + y*cs)*sp;
    if (!(dp > .25)) throw PitchProjectionError("头部俯仰速率投影接近奇异位置");
    return (std::cos(head_pitch)*head_rate - db*big_rate - ds*small_rate)/dp;
}

struct CalibratedPitch {
    double angle;
    double velocity;
    double roll_projection;
};

// 采集区间外平滑限制偏置的延伸量，编码器角度本身始终保留单位增益。
struct CalibrationCoordinate {
    double value, derivative;
};

inline CalibrationCoordinate fit_coordinate(double x, double lower, double upper, double width) {
    const double boundary = std::clamp(x, lower, upper);
    const double t = std::tanh((x-boundary)/width);
    return {boundary + width*t, 1.-t*t};
}

inline CalibratedPitch calibrated_pitch(double yaw, double raw, double vs, double vp) {
    const auto s = fit_coordinate(yaw, -.571, .551, .04);
    const auto p = fit_coordinate(raw, -.388, .167, .02);
    const double sn = std::sin(s.value), cs = std::cos(s.value);
    const double k = std::tan(kCalibratedRoll);
    const double projected = raw - .0351408 - .0181859*p.value - .0233764*p.value*p.value
                             - .0012272*sn - .0073538*(cs-1.);
    const double d_pitch = 1. - (.0181859 + 2.*.0233764*p.value)*p.derivative;
    const double d_yaw = (-.0012272*cs + .0073538*sn - k*cs/(1. + k*k*sn*sn))*s.derivative;
    const double roll = kCalibratedRoll - .0043525*p.value - .0045216*p.value*p.value
                        - .0012272*(cs-1.) + .0073538*sn;
    const double projection = std::sin(roll) + std::sin(kCalibratedRoll)*(std::cos(yaw)-cs);
    return {projected - std::atan(k*sn), d_pitch*vp + d_yaw*vs, std::asin(projection)};
}

// 保留底盘真实倾斜和头部瞬态振动。扣除的是随关节位置变化的静态横向投影误差。
inline void calibrate_measurement(ImuMeasurement& imu, JointMeasurement& joints) {
    const double s = joints.angle[2];
    const auto p = calibrated_pitch(s, joints.angle[3], joints.velocity[2], joints.velocity[3]);
    const double c = std::cos(imu.euler_pitch);
    if (std::abs(c) > .25) {
        const double corrected = std::sin(imu.euler_roll) +
            (std::sin(kCalibratedRoll)*std::cos(s) - std::sin(p.roll_projection))/c;
        imu.euler_roll = std::asin(std::clamp(corrected, -1., 1.));
    }
    joints.angle[1] = kCalibratedRoll;
    joints.velocity[1] = 0.;
    joints.angle[3] = p.angle;
    joints.velocity[3] = p.velocity;
}

}  // namespace tcrg::device
