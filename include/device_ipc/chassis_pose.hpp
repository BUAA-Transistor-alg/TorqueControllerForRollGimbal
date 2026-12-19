#pragma once

// 由头部 IMU 与四个关节的测量反解底盘姿态、坡面参数与角速度。
//
// 链条与 DYNAMICS.md 一致：B0 为底盘，B1..B4 依次为大 yaw、roll、小 yaw、pitch 刚体：
//   R_4 = R_0 Rz(q1) Ry(q2) Rz(q3) Rx(q4)
//   R_0 = R_G(λ, γ) Rz(ψ)，R_G(λ, γ) = Rz(γ) Ry(λ) Rz(-γ)，n = R_G e_z
// IMU 固定在 pitch 节点（B4）上，欧拉角为 B4 的世界系姿态，ZXY 约定：
//   R_imu = Rz(yaw) Rx(pitch) Ry(roll)
// 陀螺为 B4 本体系的角速度。IMU 各轴与 B4 本体各轴同向，四个关节的零位与正方向与
// 动力学模型一致。以上坐标定义与本工程的动力学模型一致。
//
// 底盘角速度只有绕地面法向的分量：把 ω_4 减去各关节轴的世界方向乘关节角速度得到 ω_0，
// 再投影到法向得到 ψ̇。底盘参考点的线加速度由跟踪控制数据换算，不在此处处理。
//
// 底盘姿态滤波（PoseTracker）：
//   * 坡面旋转 R_G(λ, γ) 做低通滤波：最小旋转族 {R_G(λ, γ)} 与底盘法向方向一一对应，
//     因此对法向方向做球面测地线插值再重建 R_G，滤波结果仍属于该族；不直接对 λ、γ 数值滤波，
//     γ 的整圈跳变与 λ 的范围都不会造成不连续。该滤波稳定底盘 yaw 旋转轴的朝向（法向 n）。
//   * 底盘绕自身 yaw 轴的转角 ψ 用匀角速度 EKF 滤波：状态为 yaw 角与 yaw 角速度，yaw 角保持
//     连续多圈角度，量测取原始反解的 yaw 角，新息按 ±π 环绕，状态跨过整圈跳变时仍然连续。
//     EKF 的 yaw 时间常数与倾斜时间常数分别设置，yaw 角一侧的滤波弱于倾斜一侧。
//   * 输出的 yaw 角速度与 yaw 角加速度仍由原始 IMU 与关节测量反解，不经过滤波。
//   * 滤波结果不能直接与原始关节角组合出原始 IMU 姿态，因此每帧求解一组修改后的关节角
//     与一个施加在滤波后底盘姿态上的修正旋转，使
//         （滤波后底盘姿态 × 修正旋转）× 修改后的关节链 = 原始 IMU 姿态
//     在浮点精度内严格成立。能被关节角稳定吸收的失配放进关节角，剩余部分以最小旋转施加
//     到滤波后底盘姿态上。
//   * roll 固定模式下由调用方指定固定的 roll 轴角度：该关节角不参与吸收，输出等于指定值，
//     其余关节角与底盘姿态修正承担一致性。该模式下大 yaw 与小 yaw 转轴接近平行，吸收对
//     关节角偏离原始测量的量施加正则化，避免近奇异方向把微小 tilt 失配放大为大幅关节角跳动，
//     无法稳定吸收的失配留给底盘姿态修正。完整四轴模式下四个关节角都参与吸收。
//   * 输出的关节角速度由相邻两帧修改后的关节角按 elapsed 差分得到，与修改后的关节角同口径；
//     yaw 角速度与 yaw 角加速度仍由原始 IMU 与关节测量反解，不经过滤波。

#include "gimbal_dynamics/math_types.hpp"

namespace tcrg {
namespace device {

namespace math = tcrg::gimbal_dynamics::math;

// 倾斜滤波的默认时间常数（秒），默认取 1.0
inline constexpr double kDefaultTiltTimeConstant = 1.0;

// yaw 角 EKF 滤波的默认时间常数（秒），默认取 0.03
inline constexpr double kDefaultYawTimeConstant = 0.03;

// 头部 IMU 的一帧测量
struct ImuMeasurement {
    double euler_yaw = 0.0;
    double euler_pitch = 0.0;
    double euler_roll = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
};

// 四个关节的测量，顺序与链条一致：大 yaw、roll、小 yaw、pitch
struct JointMeasurement {
    double angle[4] = {0.0, 0.0, 0.0, 0.0};
    double velocity[4] = {0.0, 0.0, 0.0, 0.0};
};

// 底盘位姿与坡面参数：R_0 = R_G(λ, γ) Rz(ψ)
struct ChassisPose {
    double slope_angle = 0.0;       // λ，地面法向与世界 z 的夹角，取值 [0, π]
    double slope_direction = 0.0;   // γ，坡向，atan2(n_y, n_x)
    double yaw = 0.0;               // ψ，绕地面法向的方位角
    double yaw_rate = 0.0;          // ψ̇，绕地面法向的角速度
    double yaw_acceleration = 0.0;  // ψ̈，相邻两帧角速度差分得到
};

// 一帧解算结果：滤波并修正后的底盘姿态，以及与之一致的修改后关节角
struct PoseSolution {
    ChassisPose pose;
    JointMeasurement joints;
};

// ZXY 欧拉角与旋转矩阵互转：R = Rz(yaw) Rx(pitch) Ry(roll)
math::Matrix3d euler_zxy_to_rotation(double yaw, double pitch, double roll);
void rotation_to_euler_zxy(const math::Matrix3d& rotation, double& yaw, double& pitch, double& roll);

// 单帧反解：yaw 落在 (-π, π]，yaw_acceleration 置零；不做倾斜滤波
ChassisPose solve_chassis_pose(const ImuMeasurement& imu, const JointMeasurement& joints);

// 连续反解：倾斜旋转低通滤波、yaw 角 EKF 滤波、关节角吸收修正，
// yaw 解卷绕成多圈连续量，yaw_acceleration 由相邻两帧角速度与 elapsed 差分
class PoseTracker {
public:
    // 清除滤波状态与 yaw 连续量状态，保留倾斜时间常数、yaw 时间常数与 roll 固定配置
    void reset();

    // 倾斜滤波时间常数（秒），必须为有限正值，否则抛出 std::invalid_argument
    void set_tilt_time_constant(double seconds);
    double tilt_time_constant() const { return tilt_time_constant_; }

    // yaw 角 EKF 滤波时间常数（秒），必须为有限正值，否则抛出 std::invalid_argument
    void set_yaw_time_constant(double seconds);
    double yaw_time_constant() const { return yaw_time_constant_; }

    // roll 固定模式：指定固定的 roll 轴角度（rad），必须为有限值，否则抛出 std::invalid_argument
    void set_locked_roll(double angle);
    void clear_locked_roll();
    bool roll_locked() const { return roll_locked_; }

    // elapsed 为与上一次 update 的实际间隔（秒），首次调用忽略；返回值中的关节角为修改后值，
    // 关节角速度由相邻两帧修改后关节角按 elapsed 差分，与修改后关节角保持同一口径
    PoseSolution update(const ImuMeasurement& imu, const JointMeasurement& joints, double elapsed);

private:
    double tilt_time_constant_ = kDefaultTiltTimeConstant;
    double yaw_time_constant_ = kDefaultYawTimeConstant;
    bool roll_locked_ = false;
    double locked_roll_ = 0.0;

    bool initialized_ = false;
    bool has_yaw_ = false;
    math::Matrix3d filtered_ground_ = math::Matrix3d::identity();
    double yaw_turn_ = 0.0;       // 累计圈数偏移（2π 的整数倍）
    double last_yaw_ = 0.0;       // 上一帧输出的多圈连续 yaw
    double last_yaw_rate_ = 0.0;  // 上一帧的 yaw 角速度

    // yaw 角 EKF：状态 [yaw_angle_, yaw_rate_]，协方差按 p00, p01, p11 存储
    bool yaw_state_initialized_ = false;
    double yaw_angle_ = 0.0;
    double yaw_rate_ = 0.0;
    double yaw_covariance00_ = 0.0;
    double yaw_covariance01_ = 0.0;
    double yaw_covariance11_ = 0.0;

    // 上一帧修改后的关节角，用于差分得到与修改后关节角一致的角度速度
    bool has_previous_joint_angles_ = false;
    double previous_joint_angles_[4] = {0.0, 0.0, 0.0, 0.0};
};

}  // namespace device
}  // namespace tcrg
