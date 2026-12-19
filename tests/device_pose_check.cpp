// 校验：chassis_pose.hpp 的 ZXY 欧拉角换算、底盘姿态反解、yaw 连续量、yaw 角速度与角加速度，
// 倾斜旋转低通滤波、yaw 角 EKF 滤波、关节角吸收、roll 固定模式下的严格一致性。
//
// IMU 输入全部由本文件手写的旋转矩阵独立构造：R_4 = R_0 Rz(q1) Ry(q2) Rz(q3) Rx(q4)，
// R_0 = Rz(gamma) Ry(lambda) Rz(-gamma) Rz(psi)，与 DYNAMICS.md 第 3、6 节一致。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

#include "device_ipc/chassis_pose.hpp"
#include "device_ipc/field_calibration.hpp"

namespace {

using tcrg::gimbal_dynamics::math::Matrix3d;
using tcrg::gimbal_dynamics::math::Vector3d;
using tcrg::device::ChassisPose;
using tcrg::device::ImuMeasurement;
using tcrg::device::JointMeasurement;
using tcrg::device::PoseSolution;
using tcrg::device::PoseTracker;

constexpr double kPi = 3.14159265358979323846264338327950288;

// 手写的 3×3 旋转矩阵
struct Mat3 {
    double m[3][3];
};

Mat3 multiply(const Mat3& lhs, const Mat3& rhs) {
    Mat3 result{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int k = 0; k < 3; ++k) {
                sum += lhs.m[row][k] * rhs.m[k][column];
            }
            result.m[row][column] = sum;
        }
    }
    return result;
}

Mat3 rotation_x(double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    Mat3 result{};
    result.m[0][0] = 1.0;
    result.m[1][1] = cosine;
    result.m[1][2] = -sine;
    result.m[2][1] = sine;
    result.m[2][2] = cosine;
    return result;
}

Mat3 rotation_y(double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    Mat3 result{};
    result.m[0][0] = cosine;
    result.m[0][2] = sine;
    result.m[1][1] = 1.0;
    result.m[2][0] = -sine;
    result.m[2][2] = cosine;
    return result;
}

Mat3 rotation_z(double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    Mat3 result{};
    result.m[0][0] = cosine;
    result.m[0][1] = -sine;
    result.m[1][0] = sine;
    result.m[1][1] = cosine;
    result.m[2][2] = 1.0;
    return result;
}

// ZXY 欧拉角矩阵 R = Rz(yaw) Rx(pitch) Ry(roll) 的九个元素，按公式硬编码
Mat3 rotation_zxy(double yaw, double pitch, double roll) {
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    const double cr = std::cos(roll);
    const double sr = std::sin(roll);
    Mat3 result{};
    result.m[0][0] = cy * cr - sy * sp * sr;
    result.m[0][1] = -sy * cp;
    result.m[0][2] = cy * sr + sy * sp * cr;
    result.m[1][0] = sy * cr + cy * sp * sr;
    result.m[1][1] = cy * cp;
    result.m[1][2] = sy * sr - cy * sp * cr;
    result.m[2][0] = -cp * sr;
    result.m[2][1] = sp;
    result.m[2][2] = cp * cr;
    return result;
}

Mat3 transpose(const Mat3& value) {
    Mat3 result{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.m[row][column] = value.m[column][row];
        }
    }
    return result;
}

Vector3d apply(const Mat3& rotation, const Vector3d& vector) {
    Vector3d result = Vector3d::zero();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result[row] += rotation.m[row][column] * vector[column];
        }
    }
    return result;
}

Vector3d column(const Mat3& rotation, int index) {
    return Vector3d::from(rotation.m[0][index], rotation.m[1][index], rotation.m[2][index]);
}

Matrix3d to_matrix(const Mat3& value) {
    Matrix3d result = Matrix3d::zero();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result(row, column) = value.m[row][column];
        }
    }
    return result;
}

Mat3 to_mat3(const Matrix3d& value) {
    Mat3 result{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.m[row][column] = value(row, column);
        }
    }
    return result;
}

// 包裹到 (-pi, pi]
double wrap_angle(double angle) {
    angle = std::fmod(angle, 2.0 * kPi);
    if (angle <= -kPi) {
        angle += 2.0 * kPi;
    }
    if (angle > kPi) {
        angle -= 2.0 * kPi;
    }
    return angle;
}

// 单项检查：累计最大偏差，失败时打印该项最差的期望值与实际值
struct Compare {
    const char* name;
    double tolerance;
    bool wrap = false;
    bool failed = false;
    double worst_error = 0.0;
    double expected = 0.0;
    double actual = 0.0;
    int row = -1;
    int column = -1;

    void add(double expected_value, double actual_value, int row_index = -1, int column_index = -1) {
        const double difference = expected_value - actual_value;
        const double error = wrap ? std::fabs(wrap_angle(difference)) : std::fabs(difference);
        if (!std::isfinite(error) || error > tolerance) {
            failed = true;
        }
        if (!(error <= worst_error)) {
            worst_error = error;
            expected = expected_value;
            actual = actual_value;
            row = row_index;
            column = column_index;
        }
    }

    bool report() const {
        if (!failed) {
            return true;
        }
        if (row >= 0) {
            printf("[失败] %s（第 %d 行第 %d 列）：期望 %.17g，实际 %.17g，偏差 %.6e，容差 %.1e\n", name,
                   row, column, expected, actual, worst_error, tolerance);
        } else {
            printf("[失败] %s：期望 %.17g，实际 %.17g，偏差 %.6e，容差 %.1e\n", name, expected, actual,
                   worst_error, tolerance);
        }
        return false;
    }
};

// 按 DYNAMICS.md 第 6 节构造链条
struct Chain {
    Mat3 ground;
    Mat3 chassis;
    Mat3 joint1;
    Mat3 joint2;
    Mat3 joint3;
    Mat3 head;
    Vector3d normal;
};

Chain build_chain(double slope_angle, double slope_direction, double yaw,
                  const double joint_angle[4]) {
    const Mat3 direction = rotation_z(slope_direction);
    Chain chain;
    chain.ground = multiply(multiply(direction, rotation_y(slope_angle)), rotation_z(-slope_direction));
    chain.chassis = multiply(chain.ground, rotation_z(yaw));
    chain.joint1 = multiply(chain.chassis, rotation_z(joint_angle[0]));
    chain.joint2 = multiply(chain.joint1, rotation_y(joint_angle[1]));
    chain.joint3 = multiply(chain.joint2, rotation_z(joint_angle[2]));
    chain.head = multiply(chain.joint3, rotation_x(joint_angle[3]));
    chain.normal = column(chain.ground, 2);
    return chain;
}

// 由 R_4 得到 IMU 的 ZXY 欧拉角；pitch 在 ±pi/2 附近时参数化退化，返回 false 供重抽样
bool fill_imu_angles(const Mat3& head, ImuMeasurement& imu) {
    tcrg::device::rotation_to_euler_zxy(to_matrix(head), imu.euler_yaw, imu.euler_pitch,
                                       imu.euler_roll);
    return std::fabs(std::cos(imu.euler_pitch)) > 1.0e-3;
}

// 检查 1：euler_zxy_to_rotation 的九个元素与手写公式一致，rotation_to_euler_zxy 能转回原角
bool check_euler_conversion() {
    std::mt19937 rng(20261123u);
    std::uniform_real_distribution<double> angle_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> pitch_distribution(-1.2, 1.2);

    Compare matrix{"euler_zxy_to_rotation 的元素", 1.0e-12};
    Compare back_yaw{"rotation_to_euler_zxy 的 yaw", 1.0e-12, true};
    Compare back_pitch{"rotation_to_euler_zxy 的 pitch", 1.0e-12};
    Compare back_roll{"rotation_to_euler_zxy 的 roll", 1.0e-12, true};

    for (int trial = 0; trial < 2000; ++trial) {
        const double yaw = angle_distribution(rng);
        const double pitch = pitch_distribution(rng);
        const double roll = angle_distribution(rng);
        const Mat3 expected = rotation_zxy(yaw, pitch, roll);
        const Matrix3d actual_matrix = tcrg::device::euler_zxy_to_rotation(yaw, pitch, roll);
        const Mat3 actual = to_mat3(actual_matrix);
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                matrix.add(expected.m[row][column], actual.m[row][column], row, column);
            }
        }
        double round_yaw = 0.0;
        double round_pitch = 0.0;
        double round_roll = 0.0;
        tcrg::device::rotation_to_euler_zxy(actual_matrix, round_yaw, round_pitch, round_roll);
        back_yaw.add(yaw, round_yaw);
        back_pitch.add(pitch, round_pitch);
        back_roll.add(roll, round_roll);
    }

    bool ok = matrix.report();
    ok = back_yaw.report() && ok;
    ok = back_pitch.report() && ok;
    ok = back_roll.report() && ok;
    return ok;
}

// 检查 2：由手写旋转构造 R_4 与 IMU 欧拉角，反解 lambda、gamma、psi
bool check_chain_pose() {
    std::mt19937 rng(20261124u);
    std::uniform_real_distribution<double> slope_angle_distribution(0.05, 0.6);
    std::uniform_real_distribution<double> angle_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> joint1_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> joint2_distribution(-0.78, 0.08);
    std::uniform_real_distribution<double> joint3_distribution(-0.87, 0.87);
    std::uniform_real_distribution<double> joint4_distribution(-0.78, 0.78);

    Compare slope_angle{"solve_chassis_pose 的 slope_angle", 1.0e-9};
    Compare slope_direction{"solve_chassis_pose 的 slope_direction", 1.0e-9, true};
    Compare yaw{"solve_chassis_pose 的 yaw", 1.0e-9, true};

    int accepted = 0;
    while (accepted < 300) {
        const double lambda = slope_angle_distribution(rng);
        const double gamma = angle_distribution(rng);
        const double psi = angle_distribution(rng);
        double joint_angle[4];
        joint_angle[0] = joint1_distribution(rng);
        joint_angle[1] = joint2_distribution(rng);
        joint_angle[2] = joint3_distribution(rng);
        joint_angle[3] = joint4_distribution(rng);

        const Chain chain = build_chain(lambda, gamma, psi, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            continue;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }

        const ChassisPose pose = tcrg::device::solve_chassis_pose(imu, joints);
        slope_angle.add(lambda, pose.slope_angle);
        slope_direction.add(gamma, pose.slope_direction);
        yaw.add(psi, pose.yaw);
        ++accepted;
    }

    bool ok = slope_angle.report();
    ok = slope_direction.report() && ok;
    ok = yaw.report() && ok;
    return ok;
}

// 检查 2 的补充：lambda = 0 时 gamma 无定义，只检查 slope_angle 与 yaw
bool check_flat_slope() {
    std::mt19937 rng(20261126u);
    std::uniform_real_distribution<double> angle_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> joint1_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> joint2_distribution(-0.78, 0.08);
    std::uniform_real_distribution<double> joint3_distribution(-0.87, 0.87);
    std::uniform_real_distribution<double> joint4_distribution(-0.78, 0.78);

    Compare slope_angle{"lambda = 0 时 solve_chassis_pose 的 slope_angle", 1.0e-9};
    Compare yaw{"lambda = 0 时 solve_chassis_pose 的 yaw", 1.0e-9, true};

    int accepted = 0;
    while (accepted < 200) {
        const double psi = angle_distribution(rng);
        double joint_angle[4];
        joint_angle[0] = joint1_distribution(rng);
        joint_angle[1] = joint2_distribution(rng);
        joint_angle[2] = joint3_distribution(rng);
        joint_angle[3] = joint4_distribution(rng);

        const Chain chain = build_chain(0.0, 0.0, psi, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            continue;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }

        const ChassisPose pose = tcrg::device::solve_chassis_pose(imu, joints);
        slope_angle.add(0.0, pose.slope_angle);
        yaw.add(psi, pose.yaw);
        ++accepted;
    }

    bool ok = slope_angle.report();
    ok = yaw.report() && ok;
    return ok;
}

// 检查 3：底盘 yaw 单调跨过 ±pi 时 PoseTracker 输出连续多圈量
bool check_yaw_continuity() {
    const double joint_angle[4] = {0.3, 0.2, -0.4, 0.1};
    const double slope_angle = 0.15;
    const double slope_direction = 0.5;
    const double yaw_rate = 2.0;
    const double elapsed = 0.01;
    const double step = yaw_rate * elapsed;

    Compare yaw{"PoseTracker.update 的连续 yaw", 1.0e-9};
    Compare increment{"PoseTracker.update 的相邻帧 yaw 增量", 1.0e-9};
    Compare first_acceleration{"PoseTracker.update 首帧的 yaw_acceleration", 1.0e-15};

    PoseTracker tracker;
    tracker.reset();
    double previous = 0.0;
    bool initialized = false;
    for (int frame = 0; frame <= 325; ++frame) {
        const double true_yaw = -3.0 + step * frame;
        const Chain chain = build_chain(slope_angle, slope_direction, true_yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] PoseTracker.update 的连续 yaw：构造 IMU 欧拉角时 pitch 落在 ±pi/2 附近\n");
            return false;
        }
        const Vector3d omega = chain.normal * yaw_rate;
        const Vector3d gyro = apply(transpose(chain.head), omega);
        imu.gx = gyro[0];
        imu.gy = gyro[1];
        imu.gz = gyro[2];

        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }

        const PoseSolution solution = tracker.update(imu, joints, elapsed);
        const ChassisPose& pose = solution.pose;
        yaw.add(true_yaw, pose.yaw);
        if (!initialized) {
            initialized = true;
            first_acceleration.add(0.0, pose.yaw_acceleration);
        } else {
            increment.add(step, pose.yaw - previous);
        }
        previous = pose.yaw;
    }

    bool ok = yaw.report();
    ok = increment.report() && ok;
    ok = first_acceleration.report() && ok;
    return ok;
}

// 检查 4：按 omega_4 公式构造 B4 本体系陀螺输入，反解出的 yaw_rate 应等于 psi_dot
bool check_pitch_rate() {
    using namespace tcrg::device;
    Compare pitch_rate{"双 yaw 运动时的 pitch 关节速率", 1.e-9};
    for (double slope : {0., .00454, .22}) for (double b : {-7.5, -.85, .4, 3.15})
        for (double s : {-.98, -.42, .0, .55, .93}) for (double p : {-.49, -.12, .25}) {
            const double joint_angle[]{b, kCalibratedRoll, s, p};
            const Chain chain = build_chain(slope, -.87, .57, joint_angle);
            ImuMeasurement imu{};
            if (!fill_imu_angles(chain.head, imu)) return false;
            const Vector3d omega = chain.normal * 1.43 + column(chain.joint2, 2) * (-1.75) +
                                   column(chain.joint3, 0) * .83;
            const Vector3d gyro = apply(transpose(chain.head), omega);
            const double head_rate = gyro[0]*std::cos(imu.euler_roll) + gyro[2]*std::sin(imu.euler_roll);
            pitch_rate.add(.83, joint_pitch_rate(imu.euler_pitch, head_rate, slope, .57 + b + .87,
                                                 s, p, 1.43, -1.75));
        }
    return pitch_rate.report();
}

bool check_yaw_rate() {
    std::mt19937 rng(20261127u);
    std::uniform_real_distribution<double> slope_angle_distribution(0.05, 0.6);
    std::uniform_real_distribution<double> angle_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> joint1_distribution(-kPi, kPi);
    std::uniform_real_distribution<double> joint2_distribution(-0.78, 0.08);
    std::uniform_real_distribution<double> joint3_distribution(-0.87, 0.87);
    std::uniform_real_distribution<double> joint4_distribution(-0.78, 0.78);
    std::uniform_real_distribution<double> rate_distribution(-3.0, 3.0);

    Compare yaw_rate{"solve_chassis_pose 的 yaw_rate", 1.0e-9};

    int accepted = 0;
    while (accepted < 300) {
        const double lambda = slope_angle_distribution(rng);
        const double gamma = angle_distribution(rng);
        const double psi = angle_distribution(rng);
        const double psi_dot = rate_distribution(rng);
        double joint_angle[4];
        double joint_velocity[4];
        joint_angle[0] = joint1_distribution(rng);
        joint_angle[1] = joint2_distribution(rng);
        joint_angle[2] = joint3_distribution(rng);
        joint_angle[3] = joint4_distribution(rng);
        for (int joint = 0; joint < 4; ++joint) {
            joint_velocity[joint] = rate_distribution(rng);
        }

        const Chain chain = build_chain(lambda, gamma, psi, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            continue;
        }

        Vector3d omega = chain.normal * psi_dot;
        omega += chain.normal * joint_velocity[0];
        omega += column(chain.joint1, 1) * joint_velocity[1];
        omega += column(chain.joint2, 2) * joint_velocity[2];
        omega += column(chain.joint3, 0) * joint_velocity[3];
        const Vector3d gyro = apply(transpose(chain.head), omega);
        imu.gx = gyro[0];
        imu.gy = gyro[1];
        imu.gz = gyro[2];

        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
            joints.velocity[joint] = joint_velocity[joint];
        }

        const ChassisPose pose = tcrg::device::solve_chassis_pose(imu, joints);
        yaw_rate.add(psi_dot, pose.yaw_rate);
        ++accepted;
    }

    return yaw_rate.report();
}

// 检查 5：psi_dot 在两次 update 之间线性变化时，yaw_acceleration 应等于 psi_ddot
bool check_yaw_acceleration() {
    const double joint_angle[4] = {0.2, 0.15, -0.3, 0.1};
    const double slope_angle = 0.25;
    const double slope_direction = 0.8;
    const double yaw_acceleration = 2.5;
    const double start_time = 0.4;
    const double elapsed = 0.01;
    const double start_yaw = 0.2;

    auto make_imu = [&](double time, ImuMeasurement& imu) {
        const double yaw = start_yaw + 0.5 * yaw_acceleration * time * time;
        const double yaw_rate = yaw_acceleration * time;
        const Chain chain = build_chain(slope_angle, slope_direction, yaw, joint_angle);
        if (!fill_imu_angles(chain.head, imu)) {
            return false;
        }
        const Vector3d omega = chain.normal * yaw_rate;
        const Vector3d gyro = apply(transpose(chain.head), omega);
        imu.gx = gyro[0];
        imu.gy = gyro[1];
        imu.gz = gyro[2];
        return true;
    };

    ImuMeasurement first_imu;
    ImuMeasurement second_imu;
    if (!make_imu(start_time, first_imu) || !make_imu(start_time + elapsed, second_imu)) {
        printf("[失败] PoseTracker.update 的 yaw_acceleration：构造 IMU 欧拉角时 pitch 落在 ±pi/2 附近\n");
        return false;
    }

    JointMeasurement joints;
    for (int joint = 0; joint < 4; ++joint) {
        joints.angle[joint] = joint_angle[joint];
    }

    PoseTracker tracker;
    tracker.reset();
    tracker.update(first_imu, joints, 0.0);
    const PoseSolution solution = tracker.update(second_imu, joints, elapsed);
    const ChassisPose& pose = solution.pose;

    const double error =
        std::fabs(pose.yaw_acceleration - yaw_acceleration) / std::fabs(yaw_acceleration);
    if (!std::isfinite(error) || error >= 1.0e-6) {
        printf("[失败] PoseTracker.update 的 yaw_acceleration：期望 %.17g，实际 %.17g，相对偏差 %.6e，"
               "容差 1e-06\n",
               yaw_acceleration, pose.yaw_acceleration, error);
        return false;
    }
    return true;
}

// 由底盘姿态与关节链拼接出头部姿态
Mat3 chassis_matrix(double slope_angle, double slope_direction, double yaw) {
    return multiply(multiply(multiply(rotation_z(slope_direction), rotation_y(slope_angle)),
                             rotation_z(-slope_direction)),
                    rotation_z(yaw));
}

Mat3 chain_matrix(const double joint_angle[4]) {
    return multiply(multiply(multiply(rotation_z(joint_angle[0]), rotation_y(joint_angle[1])),
                             rotation_z(joint_angle[2])),
                    rotation_x(joint_angle[3]));
}

double max_difference(const Mat3& lhs, const Mat3& rhs) {
    double worst = 0.0;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            worst = std::max(worst, std::fabs(lhs.m[row][column] - rhs.m[row][column]));
        }
    }
    return worst;
}

// 检查 6：坡度阶跃下倾斜低通滤波的响应，以及滤波后姿态与修改后关节角的正运动学一致性
bool check_tilt_filter_step() {
    const double joint_angle[4] = {0.2, -0.15, 0.05, -0.2};
    const double slope_direction = 0.2;
    const double yaw = 0.4;
    const double slope_after = 0.3;
    const double elapsed = 0.01;
    const double tau = 0.3;
    const double alpha = 1.0 - std::exp(-elapsed / tau);

    PoseTracker tracker;
    tracker.set_tilt_time_constant(tau);
    tracker.reset();

    double previous_expected = 0.0;
    double worst_consistency = 0.0;
    double worst_yaw = 0.0;
    double worst_slope = 0.0;
    double worst_joint = 0.0;
    for (int frame = 0; frame < 120; ++frame) {
        const double slope = frame < 10 ? 0.0 : slope_after;
        const Chain chain = build_chain(slope, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] 倾斜滤波阶跃：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }
        const PoseSolution solution = tracker.update(imu, joints, elapsed);

        if (frame >= 10) {
            previous_expected += alpha * (slope_after - previous_expected);
        }
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_yaw = std::max(worst_yaw, std::fabs(wrap_angle(solution.pose.yaw - yaw)));
        worst_slope = std::max(worst_slope, std::fabs(solution.pose.slope_angle - previous_expected));
        for (int joint = 0; joint < 4; ++joint) {
            worst_joint = std::max(worst_joint,
                                   std::fabs(solution.joints.angle[joint] - joint_angle[joint]));
        }
    }
    if (worst_consistency > 1.0e-12 || worst_yaw > 1.0e-10 || worst_slope > 1.0e-9) {
        printf("[失败] 倾斜滤波阶跃：一致性 %.3e，yaw 偏差 %.3e，坡度偏差 %.3e\n",
               worst_consistency, worst_yaw, worst_slope);
        return false;
    }
    if (!(worst_joint < 0.5)) {
        printf("[失败] 倾斜滤波阶跃：关节角修改过大 %.3e\n", worst_joint);
        return false;
    }

    // 阶跃后保持同一坡度足够长时间，滤波结果应收敛到观测值，关节角回到原始测量值
    double settled_consistency = 0.0;
    double final_slope_error = 0.0;
    double final_joint_error = 0.0;
    for (int frame = 0; frame < 400; ++frame) {
        const Chain chain = build_chain(slope_after, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            return false;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }
        const PoseSolution solution = tracker.update(imu, joints, elapsed);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        settled_consistency = std::max(settled_consistency, max_difference(predicted, chain.head));
        final_slope_error = std::fabs(solution.pose.slope_angle - slope_after);
        final_joint_error = 0.0;
        for (int joint = 0; joint < 4; ++joint) {
            final_joint_error =
                std::max(final_joint_error,
                         std::fabs(solution.joints.angle[joint] - joint_angle[joint]));
        }
    }
    if (settled_consistency > 1.0e-12) {
        printf("[失败] 倾斜滤波收敛后的一致性：%.3e\n", settled_consistency);
        return false;
    }
    if (final_slope_error > 1.0e-5 || final_joint_error > 1.0e-5) {
        printf("[失败] 倾斜滤波收敛：坡度偏差 %.3e，关节角偏差 %.3e\n", final_slope_error,
               final_joint_error);
        return false;
    }
    return true;
}

// 检查 7：匀速 yaw 旋转下 EKF 准确跟踪，坡度不变时关节角也不需要修改
bool check_yaw_constant_rate_tracking() {
    const double joint_angle[4] = {0.3, 0.2, -0.4, 0.1};
    const double slope_angle = 0.15;
    const double slope_direction = 0.5;
    const double yaw_rate = 2.0;
    const double elapsed = 0.01;
    const double step = yaw_rate * elapsed;
    const double start_yaw = -3.0;

    PoseTracker tracker;
    tracker.set_tilt_time_constant(0.3);
    tracker.reset();

    double worst_consistency = 0.0;
    double worst_yaw = 0.0;
    double worst_joint = 0.0;
    double previous = 0.0;
    for (int frame = 0; frame <= 325; ++frame) {
        const double true_yaw = start_yaw + step * frame;
        const Chain chain = build_chain(slope_angle, slope_direction, true_yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] 匀速 yaw 跟踪：IMU 欧拉角构造退化\n");
            return false;
        }
        const Vector3d omega = chain.normal * yaw_rate;
        const Vector3d gyro = apply(transpose(chain.head), omega);
        imu.gx = gyro[0];
        imu.gy = gyro[1];
        imu.gz = gyro[2];
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }
        const PoseSolution solution = tracker.update(imu, joints, elapsed);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_yaw = std::max(worst_yaw, std::fabs(wrap_angle(solution.pose.yaw - true_yaw)));
        for (int joint = 0; joint < 4; ++joint) {
            worst_joint = std::max(worst_joint,
                                   std::fabs(solution.joints.angle[joint] - joint_angle[joint]));
        }
        if (frame > 0) {
            worst_yaw = std::max(worst_yaw, std::fabs(solution.pose.yaw - previous - step));
        }
        previous = solution.pose.yaw;
    }
    if (worst_consistency > 1.0e-12 || worst_yaw > 1.0e-9 || worst_joint > 1.0e-9) {
        printf("[失败] 匀速 yaw 跟踪：一致性 %.3e，yaw 偏差 %.3e，关节改动 %.3e\n",
               worst_consistency, worst_yaw, worst_joint);
        return false;
    }
    return true;
}

// 检查 8：随机姿态序列下，滤波后底盘姿态与修改后关节角正推出的头部姿态始终等于原始 IMU 姿态
bool check_consistency_random() {
    std::mt19937 rng(20261203u);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    double worst_consistency = 0.0;
    for (int trial = 0; trial < 10; ++trial) {
        const double joint_angle[4] = {3.0 * unit(rng), -0.2 + 0.2 * unit(rng),
                                       0.3 * unit(rng), -0.15 + 0.1 * unit(rng)};
        double slope_angle = 0.15 + 0.1 * unit(rng);
        double slope_direction = 3.0 * unit(rng);
        double yaw = 3.0 * unit(rng);
        PoseTracker tracker;
        tracker.set_tilt_time_constant(0.3);
        tracker.reset();
        for (int frame = 0; frame < 200; ++frame) {
            slope_angle += 0.004 * unit(rng);
            slope_direction += 0.01 * unit(rng);
            yaw += 0.02 * unit(rng);
            const Chain chain = build_chain(slope_angle, slope_direction, yaw, joint_angle);
            ImuMeasurement imu;
            if (!fill_imu_angles(chain.head, imu)) {
                break;
            }
            JointMeasurement joints;
            for (int joint = 0; joint < 4; ++joint) {
                joints.angle[joint] = joint_angle[joint];
            }
            const PoseSolution solution = tracker.update(imu, joints, 0.01);
            const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                           solution.pose.slope_direction,
                                                           wrap_angle(solution.pose.yaw)),
                                            chain_matrix(solution.joints.angle));
            worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        }
    }
    if (worst_consistency > 1.0e-12) {
        printf("[失败] 随机姿态一致性：%.3e\n", worst_consistency);
        return false;
    }
    return true;
}

// 检查 9：roll 固定模式，固定关节角不参与吸收，其余关节与底盘姿态保证一致性
bool check_locked_roll() {
    const double locked_roll = -0.2;
    const double joint_angle[4] = {0.4, locked_roll, 0.25, -0.15};
    const double slope_direction = 0.7;
    double slope_angle = 0.2;
    double yaw = 0.5;

    PoseTracker tracker;
    tracker.set_tilt_time_constant(0.3);
    tracker.set_locked_roll(locked_roll);
    tracker.reset();

    double worst_consistency = 0.0;
    double worst_locked = 0.0;
    for (int frame = 0; frame < 200; ++frame) {
        slope_angle += 0.002 * std::sin(0.05 * frame);
        yaw += 0.01;
        const Chain chain = build_chain(slope_angle, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] roll 固定模式：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement measured;
        for (int joint = 0; joint < 4; ++joint) {
            measured.angle[joint] = joint_angle[joint];
        }
        measured.angle[1] = locked_roll + 0.01 * std::sin(0.2 * frame);
        const PoseSolution solution = tracker.update(imu, measured, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_locked = std::max(worst_locked,
                                std::fabs(solution.joints.angle[1] - locked_roll));
    }
    if (worst_consistency > 1.0e-12 || worst_locked > 1.0e-15) {
        printf("[失败] roll 固定模式：一致性 %.3e，固定 roll 角偏差 %.3e\n",
               worst_consistency, worst_locked);
        return false;
    }

    // 近奇异构型：roll 固定为 0、小 yaw 与 pitch 都很小时锁定链的可达方向退化，
    // 关节角无法完全吸收的失配以最小旋转落到底盘姿态上，一致性仍然严格成立
    PoseTracker singular;
    singular.set_locked_roll(0.0);
    singular.reset();
    const double singular_joint[4] = {0.4, 0.0, 0.05, -0.1};
    double singular_consistency = 0.0;
    double singular_locked = 0.0;
    for (int frame = 0; frame < 60; ++frame) {
        const double slope = frame < 5 ? 0.0 : 0.15;
        const Chain chain = build_chain(slope, 0.7, 0.5, singular_joint);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] roll 固定近奇异构型：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement measured;
        for (int joint = 0; joint < 4; ++joint) {
            measured.angle[joint] = singular_joint[joint];
        }
        const PoseSolution solution = singular.update(imu, measured, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        singular_consistency = std::max(singular_consistency, max_difference(predicted, chain.head));
        singular_locked = std::max(singular_locked, std::fabs(solution.joints.angle[1]));
    }
    if (singular_consistency > 1.0e-12 || singular_locked > 1.0e-15) {
        printf("[失败] roll 固定近奇异构型：一致性 %.3e，固定 roll 角偏差 %.3e\n",
               singular_consistency, singular_locked);
        return false;
    }
    return true;
}

// 检查 10：坡度噪声被低通滤波压制，yaw 保持原始测量，姿态一致性保持
bool check_tilt_noise_rejection() {
    const double joint_angle[4] = {0.3, -0.2, 0.1, -0.1};
    const double slope_direction = 0.5;
    const double yaw = 0.3;
    const double noise = 0.02;

    PoseTracker tracker;
    tracker.set_tilt_time_constant(0.3);
    tracker.reset();

    double worst_consistency = 0.0;
    double worst_yaw = 0.0;
    double min_slope = 1.0e9;
    double max_slope = -1.0e9;
    for (int frame = 0; frame < 160; ++frame) {
        const double slope = 0.2 + (frame % 2 == 0 ? noise : -noise);
        const Chain chain = build_chain(slope, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] 坡度噪声抑制：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }
        const PoseSolution solution = tracker.update(imu, joints, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_yaw = std::max(worst_yaw, std::fabs(wrap_angle(solution.pose.yaw - yaw)));
        if (frame >= 100) {
            min_slope = std::min(min_slope, solution.pose.slope_angle);
            max_slope = std::max(max_slope, solution.pose.slope_angle);
        }
    }
    const double output_range = max_slope - min_slope;
    if (worst_consistency > 1.0e-12 || worst_yaw > 1.0e-10) {
        printf("[失败] 坡度噪声抑制：一致性 %.3e，yaw 偏差 %.3e\n", worst_consistency,
               worst_yaw);
        return false;
    }
    if (!(output_range < 0.5 * 2.0 * noise) || !(output_range >= 0.0)) {
        printf("[失败] 坡度噪声抑制：输出坡度范围 %.3e 未明显小于输入范围 %.3e\n",
               output_range, 2.0 * noise);
        return false;
    }
    return true;
}

// 检查 11：倾斜与 yaw 时间常数、roll 固定配置的合法性校验，reset 保留配置
bool check_tracker_configuration() {
    PoseTracker tracker;
    if (tracker.tilt_time_constant() != 1.0) {
        printf("[失败] 倾斜时间常数的默认值不是 1.0 s，实际 %.6f\n",
               tracker.tilt_time_constant());
        return false;
    }
    if (tracker.yaw_time_constant() != 0.03) {
        printf("[失败] yaw 时间常数的默认值不是 0.03 s，实际 %.6f\n",
               tracker.yaw_time_constant());
        return false;
    }
    bool threw = false;
    try {
        tracker.set_tilt_time_constant(0.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        printf("[失败] 倾斜时间常数 0 未被拒绝\n");
        return false;
    }
    threw = false;
    try {
        tracker.set_tilt_time_constant(-1.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        printf("[失败] 负倾斜时间常数未被拒绝\n");
        return false;
    }
    threw = false;
    try {
        tracker.set_locked_roll(std::nan(""));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        printf("[失败] 非有限的固定 roll 角未被拒绝\n");
        return false;
    }
    threw = false;
    try {
        tracker.set_yaw_time_constant(0.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        printf("[失败] yaw 时间常数 0 未被拒绝\n");
        return false;
    }
    threw = false;
    try {
        tracker.set_yaw_time_constant(-1.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        printf("[失败] 负 yaw 时间常数未被拒绝\n");
        return false;
    }
    threw = false;
    try {
        tracker.set_yaw_time_constant(std::nan(""));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        printf("[失败] 非有限的 yaw 时间常数未被拒绝\n");
        return false;
    }
    tracker.set_tilt_time_constant(2.0);
    tracker.set_yaw_time_constant(0.5);
    tracker.set_locked_roll(-0.1);
    tracker.reset();
    if (!tracker.roll_locked() || tracker.tilt_time_constant() != 2.0 ||
        tracker.yaw_time_constant() != 0.5) {
        printf("[失败] reset 没有保留倾斜时间常数、yaw 时间常数或 roll 固定配置\n");
        return false;
    }
    const double joint_angle[4] = {0.1, 0.5, -0.2, 0.1};
    const Chain chain = build_chain(0.1, 0.3, 0.2, joint_angle);
    ImuMeasurement imu;
    if (!fill_imu_angles(chain.head, imu)) {
        return false;
    }
    JointMeasurement joints;
    for (int joint = 0; joint < 4; ++joint) {
        joints.angle[joint] = joint_angle[joint];
    }
    const PoseSolution solution = tracker.update(imu, joints, 0.01);
    if (std::fabs(solution.joints.angle[1] + 0.1) > 1.0e-15) {
        printf("[失败] reset 后的 roll 固定配置没有生效\n");
        return false;
    }
    tracker.clear_locked_roll();
    if (tracker.roll_locked()) {
        printf("[失败] clear_locked_roll 后仍处于固定模式\n");
        return false;
    }
    return true;
}

// 检查 12：坡向连续变化时 yaw 角仍然保持原始测量值（坡面旋转滤波不引入绕法向的附加旋转）
bool check_direction_change_yaw() {
    const double joint_angle[4] = {0.3, -0.2, 0.1, -0.15};
    const double slope_angle = 0.2;
    const double yaw = 0.4;
    double slope_direction = -1.0;

    PoseTracker tracker;
    tracker.set_tilt_time_constant(0.3);
    tracker.reset();

    double worst_consistency = 0.0;
    double worst_yaw = 0.0;
    double last_direction = 0.0;
    double observed_direction = 0.0;
    for (int frame = 0; frame < 600; ++frame) {
        if (frame < 300) {
            slope_direction += 0.005;
        }
        observed_direction = slope_direction;
        const Chain chain = build_chain(slope_angle, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] 坡向变化：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }
        const PoseSolution solution = tracker.update(imu, joints, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_yaw = std::max(worst_yaw, std::fabs(wrap_angle(solution.pose.yaw - yaw)));
        last_direction = solution.pose.slope_direction;
    }
    if (worst_consistency > 1.0e-12 || worst_yaw > 1.0e-12) {
        printf("[失败] 坡向变化：一致性 %.3e，yaw 偏差 %.3e\n", worst_consistency, worst_yaw);
        return false;
    }
    if (std::fabs(wrap_angle(last_direction - observed_direction)) > 1.0e-5) {
        printf("[失败] 坡向变化：滤波结果没有跟随观测，偏差 %.3e\n",
               wrap_angle(last_direction - observed_direction));
        return false;
    }
    return true;
}

// 检查 13：底盘 yaw 角 EKF 抑制关节角量测噪声，且一致性保持
bool check_yaw_filter_smoothing() {
    const double joint_angle[4] = {0.3, -0.2, 0.1, -0.15};
    const double slope_angle = 0.1;
    const double slope_direction = 0.4;
    const double yaw = 0.7;
    const double noise = 0.01;

    PoseTracker tracker;
    tracker.set_yaw_time_constant(0.2);
    tracker.reset();

    double raw_square = 0.0;
    double filtered_square = 0.0;
    int count = 0;
    double worst_consistency = 0.0;
    for (int frame = 0; frame < 800; ++frame) {
        const Chain chain = build_chain(slope_angle, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] yaw 滤波平滑：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement measured;
        for (int joint = 0; joint < 4; ++joint) {
            measured.angle[joint] = joint_angle[joint];
        }
        measured.angle[0] += (frame % 2 == 0) ? noise : -noise;
        const ChassisPose raw_pose = tcrg::device::solve_chassis_pose(imu, measured);
        const PoseSolution solution = tracker.update(imu, measured, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        if (frame >= 100) {
            const double raw_error = wrap_angle(raw_pose.yaw - yaw);
            const double filtered_error = wrap_angle(solution.pose.yaw - yaw);
            raw_square += raw_error * raw_error;
            filtered_square += filtered_error * filtered_error;
            ++count;
        }
    }
    const double raw_rms = std::sqrt(raw_square / count);
    const double filtered_rms = std::sqrt(filtered_square / count);
    if (worst_consistency > 1.0e-12) {
        printf("[失败] yaw 滤波平滑：一致性 %.3e\n", worst_consistency);
        return false;
    }
    if (!(filtered_rms < 0.5 * raw_rms) || !(raw_rms > 0.5 * noise)) {
        printf("[失败] yaw 滤波平滑：原始误差 %.3e，滤波后误差 %.3e\n", raw_rms,
               filtered_rms);
        return false;
    }
    return true;
}

// 检查 14：yaw 角接近 ±π 且量测有噪声时，EKF 的新息环绕与输出连续性
// 检查滤波后关节角速度与相邻两帧滤波后关节角的差分一致
bool check_filtered_joint_velocity() {
    const double elapsed = 0.01;
    PoseTracker tracker;
    tracker.reset();
    double previous[4] = {0.0, 0.0, 0.0, 0.0};
    bool has_previous = false;
    double worst = 0.0;
    for (int frame = 0; frame < 100; ++frame) {
        double joint_angle[4] = {
            0.2 * elapsed * frame,
            0.1,
            -0.3 + 0.4 * elapsed * frame,
            -0.2 + 0.25 * elapsed * frame,
        };
        const Chain chain = build_chain(0.05, 0.3, 0.4, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] 滤波后关节角速度：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement joints;
        for (int joint = 0; joint < 4; ++joint) {
            joints.angle[joint] = joint_angle[joint];
        }
        const PoseSolution solution = tracker.update(imu, joints, elapsed);
        if (has_previous) {
            for (int joint = 0; joint < 4; ++joint) {
                const double expected =
                    (solution.joints.angle[joint] - previous[joint]) / elapsed;
                worst = std::max(worst,
                                 std::fabs(solution.joints.velocity[joint] - expected));
            }
        }
        for (int joint = 0; joint < 4; ++joint) {
            previous[joint] = solution.joints.angle[joint];
        }
        has_previous = true;
    }
    if (!(worst < 1.0e-9)) {
        printf("[失败] 滤波后关节角速度与关节角差分不一致：%.3e\n", worst);
        return false;
    }
    return true;
}

// 检查 15：roll 固定在近零角时，倾斜滤波滞后只进入底盘姿态修正，
// 不沿大 yaw、小 yaw 的近奇异方向产生关节角跳动
bool check_locked_roll_singular_conditioning() {
    const double locked_roll = 0.025;
    const double joint_angle[4] = {0.3, locked_roll, 0.2, -0.1};
    const double slope_direction = 0.1;
    const double base_yaw = 0.5;

    PoseTracker tracker;
    tracker.set_locked_roll(locked_roll);
    tracker.reset();

    double worst_consistency = 0.0;
    double worst_large_yaw = 0.0;
    double worst_small_yaw = 0.0;
    for (int frame = 0; frame < 300; ++frame) {
        const double slope = 0.2 + 0.02 * std::sin(0.25 * frame);
        const Chain chain = build_chain(slope, slope_direction, base_yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] roll 固定近奇异条件：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement measured;
        for (int joint = 0; joint < 4; ++joint) {
            measured.angle[joint] = joint_angle[joint];
        }
        measured.angle[1] = locked_roll + 0.0005 * std::sin(0.3 * frame);
        const PoseSolution solution = tracker.update(imu, measured, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_large_yaw = std::max(worst_large_yaw,
                                   std::fabs(solution.joints.angle[0] - joint_angle[0]));
        worst_small_yaw = std::max(worst_small_yaw,
                                   std::fabs(solution.joints.angle[2] - joint_angle[2]));
    }
    if (worst_consistency > 1.0e-12 || worst_large_yaw > 0.02 || worst_small_yaw > 0.02) {
        printf("[失败] roll 固定近奇异条件：一致性 %.3e，大 yaw 偏差 %.4f，小 yaw 偏差 %.4f\n",
               worst_consistency, worst_large_yaw, worst_small_yaw);
        return false;
    }
    return true;
}

bool check_yaw_filter_wrap_noise() {
    const double joint_angle[4] = {0.3, -0.2, 0.1, -0.15};
    const double slope_angle = 0.1;
    const double slope_direction = 0.4;
    const double yaw = 3.1;
    const double noise = 0.05;

    PoseTracker tracker;
    tracker.set_yaw_time_constant(0.2);
    tracker.reset();

    double worst_consistency = 0.0;
    double worst_error = 0.0;
    double worst_increment = 0.0;
    double previous = 0.0;
    bool saw_wrap = false;
    for (int frame = 0; frame < 500; ++frame) {
        const Chain chain = build_chain(slope_angle, slope_direction, yaw, joint_angle);
        ImuMeasurement imu;
        if (!fill_imu_angles(chain.head, imu)) {
            printf("[失败] yaw 环绕：IMU 欧拉角构造退化\n");
            return false;
        }
        JointMeasurement measured;
        for (int joint = 0; joint < 4; ++joint) {
            measured.angle[joint] = joint_angle[joint];
        }
        measured.angle[0] += (frame % 2 == 0) ? noise : -noise;
        const ChassisPose raw_pose = tcrg::device::solve_chassis_pose(imu, measured);
        if (raw_pose.yaw < 0.0) {
            saw_wrap = true;
        }
        const PoseSolution solution = tracker.update(imu, measured, 0.01);
        const Mat3 predicted = multiply(chassis_matrix(solution.pose.slope_angle,
                                                       solution.pose.slope_direction,
                                                       wrap_angle(solution.pose.yaw)),
                                        chain_matrix(solution.joints.angle));
        worst_consistency = std::max(worst_consistency, max_difference(predicted, chain.head));
        worst_error = std::max(worst_error, std::fabs(wrap_angle(solution.pose.yaw - yaw)));
        if (frame > 0) {
            worst_increment = std::max(worst_increment,
                                       std::fabs(solution.pose.yaw - previous));
        }
        previous = solution.pose.yaw;
    }
    if (!saw_wrap) {
        printf("[失败] yaw 环绕：测试序列没有产生原始 yaw 角的整圈跳变\n");
        return false;
    }
    if (worst_consistency > 1.0e-12 || worst_error > 0.1 || worst_increment > 0.1) {
        printf("[失败] yaw 环绕：一致性 %.3e，yaw 偏差 %.3e，相邻帧增量 %.3e\n",
               worst_consistency, worst_error, worst_increment);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    if (!check_euler_conversion()) {
        ok = false;
    }
    if (!check_chain_pose()) {
        ok = false;
    }
    if (!check_flat_slope()) {
        ok = false;
    }
    if (!check_yaw_continuity()) {
        ok = false;
    }
    if (!check_pitch_rate()) {
        ok = false;
    }
    if (!check_yaw_rate()) {
        ok = false;
    }
    if (!check_yaw_acceleration()) {
        ok = false;
    }
    if (!check_tilt_filter_step()) {
        ok = false;
    }
    if (!check_yaw_constant_rate_tracking()) {
        ok = false;
    }
    if (!check_consistency_random()) {
        ok = false;
    }
    if (!check_locked_roll()) {
        ok = false;
    }
    if (!check_tilt_noise_rejection()) {
        ok = false;
    }
    if (!check_tracker_configuration()) {
        ok = false;
    }
    if (!check_direction_change_yaw()) {
        ok = false;
    }
    if (!check_yaw_filter_smoothing()) {
        ok = false;
    }
    if (!check_yaw_filter_wrap_noise()) {
        ok = false;
    }
    if (!check_filtered_joint_velocity()) {
        ok = false;
    }
    if (!check_locked_roll_singular_conditioning()) {
        ok = false;
    }
    if (!ok) {
        printf("校验失败\n");
        return 1;
    }
    printf("校验通过\n");
    return 0;
}
