#include "device_ipc/chassis_pose.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tcrg {
namespace device {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

// yaw 角 EKF 的量测噪声标准差（rad），只影响协方差尺度；滤波强度由 yaw 时间常数决定
constexpr double kYawMeasurementStdDev = 0.01;
// yaw 角 EKF 初始 yaw 角速度标准差（rad/s）
constexpr double kYawInitialRateStdDev = 0.2;
// roll 固定模式下关节角吸收对偏离原始关节角的惩罚权重。roll 轴固定时大 yaw 与小 yaw
// 的转轴近似平行，存在近奇异方向：极小的 tilt 失配就会沿该方向产生大幅关节角跳动。
// 施加惩罚后，沿近奇异方向的失配留给底盘姿态修正，可稳定吸收的 yaw、pitch 失配仍由关节吸收。
constexpr double kLockedJointRegularization = 1.0e-2;

double wrap_angle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}

math::Matrix3d rotation_x(double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    math::Matrix3d matrix = math::Matrix3d::identity();
    matrix(1, 1) = cosine;
    matrix(1, 2) = -sine;
    matrix(2, 1) = sine;
    matrix(2, 2) = cosine;
    return matrix;
}

math::Matrix3d rotation_y(double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    math::Matrix3d matrix = math::Matrix3d::identity();
    matrix(0, 0) = cosine;
    matrix(0, 2) = sine;
    matrix(2, 0) = -sine;
    matrix(2, 2) = cosine;
    return matrix;
}

math::Matrix3d rotation_z(double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    math::Matrix3d matrix = math::Matrix3d::identity();
    matrix(0, 0) = cosine;
    matrix(0, 1) = -sine;
    matrix(1, 0) = sine;
    matrix(1, 1) = cosine;
    return matrix;
}

math::Vector3d column(const math::Matrix3d& matrix, int index) {
    return math::Vector3d::from(matrix(0, index), matrix(1, index), matrix(2, index));
}

double clamp(double value, double low, double high) {
    return value < low ? low : (value > high ? high : value);
}

// 轴角向量到旋转矩阵（Rodrigues 公式）
math::Matrix3d rotation_exp(const math::Vector3d& vector) {
    const double angle = std::sqrt(math::dot(vector, vector));
    if (angle < 1.0e-15) {
        return math::Matrix3d::identity();
    }
    const math::Vector3d axis = vector * (1.0 / angle);
    math::Matrix3d skew = math::Matrix3d::zero();
    skew(0, 1) = -axis[2];
    skew(0, 2) = axis[1];
    skew(1, 0) = axis[2];
    skew(1, 2) = -axis[0];
    skew(2, 0) = -axis[1];
    skew(2, 1) = axis[0];
    return math::Matrix3d::identity() + skew * std::sin(angle) +
           (skew * skew) * (1.0 - std::cos(angle));
}

// 旋转矩阵到轴角向量；转角接近 π 时用对角元素恢复旋转轴
math::Vector3d rotation_log(const math::Matrix3d& rotation) {
    math::Vector3d vector = math::Vector3d::from(
        0.5 * (rotation(2, 1) - rotation(1, 2)),
        0.5 * (rotation(0, 2) - rotation(2, 0)),
        0.5 * (rotation(1, 0) - rotation(0, 1)));
    const double sine = std::sqrt(math::dot(vector, vector));
    const double cosine = 0.5 * (rotation(0, 0) + rotation(1, 1) + rotation(2, 2) - 1.0);
    const double angle = std::atan2(sine, cosine);
    if (sine < 1.0e-12 && cosine > 0.0) {
        return vector;
    }
    if (angle > kPi - 1.0e-6) {
        // R = 2 a a^T - I：取对角元素最大的分量恢复旋转轴
        int index = 0;
        if (rotation(1, 1) > rotation(index, index)) {
            index = 1;
        }
        if (rotation(2, 2) > rotation(index, index)) {
            index = 2;
        }
        const double value = std::sqrt(std::max(0.0, 0.5 * (rotation(index, index) + 1.0)));
        math::Vector3d axis = math::Vector3d::zero();
        if (value < 1.0e-12) {
            return vector;
        }
        axis[index] = value;
        for (int other = 0; other < 3; ++other) {
            if (other != index) {
                axis[other] = 0.5 * (rotation(index, other) + rotation(other, index)) /
                              (2.0 * value);
            }
        }
        const double norm = std::sqrt(math::dot(axis, axis));
        return axis * (angle / norm);
    }
    return vector * (angle / sine);
}

// 四自由度关节链：Rz(q1) Ry(q2) Rz(q3) Rx(q4)
math::Matrix3d chain_rotation(const double angles[4]) {
    return rotation_z(angles[0]) * rotation_y(angles[1]) * rotation_z(angles[2]) *
           rotation_x(angles[3]);
}

// 坡面旋转 R_G(λ, γ) = Rz(γ) Ry(λ) Rz(-γ)
math::Matrix3d ground_rotation(double slope_angle, double slope_direction) {
    return rotation_z(slope_direction) * rotation_y(slope_angle) *
           rotation_z(-slope_direction);
}

// 由法向方向重建最小旋转 R_G：坡度取法向与 z 轴的夹角，坡向取法向的方位角。
// 最小旋转族 {R_G(λ, γ)} 与球面一一对应，在该族内部做测地线插值等价于对法向做球面插值，
// 这样滤波后的坡面旋转仍属于该族，yaw 角不会因为 SO(3) 测地线插值出现绕法向的附加旋转。
math::Matrix3d ground_from_normal(const math::Vector3d& normal) {
    const double slope_angle =
        std::atan2(std::sqrt(normal[0] * normal[0] + normal[1] * normal[1]), normal[2]);
    const double slope_direction = std::atan2(normal[1], normal[0]);
    return ground_rotation(slope_angle, slope_direction);
}

// 把坡面旋转向观测值推进 alpha：对法向方向做球面线性插值
math::Matrix3d filter_ground(const math::Matrix3d& previous, const math::Matrix3d& observed,
                             double alpha) {
    const math::Vector3d from = column(previous, 2);
    const math::Vector3d to = column(observed, 2);
    const double cosine = clamp(math::dot(from, to), -1.0, 1.0);
    const double angle = std::acos(cosine);
    math::Vector3d interpolated;
    if (angle < 1.0e-12) {
        interpolated = to;
    } else {
        const double sine = std::sin(angle);
        interpolated = from * (std::sin((1.0 - alpha) * angle) / sine) +
                       to * (std::sin(alpha * angle) / sine);
    }
    const double norm = std::sqrt(math::dot(interpolated, interpolated));
    return ground_from_normal(interpolated * (1.0 / norm));
}

// 把底盘旋转分解为 R_G(λ, γ) Rz(ψ)
void decompose_chassis(const math::Matrix3d& rotation, double& slope_angle,
                       double& slope_direction, double& yaw) {
    const math::Vector3d normal = column(rotation, 2);
    slope_angle = std::atan2(std::sqrt(normal[0] * normal[0] + normal[1] * normal[1]), normal[2]);
    slope_direction = std::atan2(normal[1], normal[0]);
    const math::Matrix3d ground = ground_rotation(slope_angle, slope_direction);
    const math::Matrix3d planar = math::transpose(ground) * rotation;
    yaw = std::atan2(planar(1, 0), planar(0, 0));
}

// 3×3 线性方程求解，部分主元高斯消元；矩阵奇异时返回 false
bool solve_linear3(const math::Matrix3d& matrix, const math::Vector3d& rhs,
                   math::Vector3d& solution) {
    double a[3][3];
    double b[3];
    for (int row = 0; row < 3; ++row) {
        b[row] = rhs[row];
        for (int column = 0; column < 3; ++column) {
            a[row][column] = matrix(row, column);
        }
    }
    for (int pivot = 0; pivot < 3; ++pivot) {
        int best = pivot;
        for (int row = pivot + 1; row < 3; ++row) {
            if (std::fabs(a[row][pivot]) > std::fabs(a[best][pivot])) {
                best = row;
            }
        }
        if (std::fabs(a[best][pivot]) < 1.0e-14) {
            return false;
        }
        if (best != pivot) {
            for (int column = 0; column < 3; ++column) {
                std::swap(a[pivot][column], a[best][column]);
            }
            std::swap(b[pivot], b[best]);
        }
        for (int row = pivot + 1; row < 3; ++row) {
            const double factor = a[row][pivot] / a[pivot][pivot];
            for (int column = pivot; column < 3; ++column) {
                a[row][column] -= factor * a[pivot][column];
            }
            b[row] -= factor * b[pivot];
        }
    }
    for (int row = 2; row >= 0; --row) {
        double sum = b[row];
        for (int column = row + 1; column < 3; ++column) {
            sum -= a[row][column] * solution[column];
        }
        solution[row] = sum / a[row][row];
    }
    return true;
}

// 自由关节数最多 4 的正规方程求解，部分主元高斯消元；矩阵奇异时返回 false
bool solve_linear_system(int count, double matrix[4][4], const double rhs[4],
                         double solution[4]) {
    double a[4][4];
    double b[4];
    for (int row = 0; row < count; ++row) {
        b[row] = rhs[row];
        for (int column = 0; column < count; ++column) {
            a[row][column] = matrix[row][column];
        }
    }
    for (int pivot = 0; pivot < count; ++pivot) {
        int best = pivot;
        for (int row = pivot + 1; row < count; ++row) {
            if (std::fabs(a[row][pivot]) > std::fabs(a[best][pivot])) {
                best = row;
            }
        }
        if (std::fabs(a[best][pivot]) < 1.0e-14) {
            return false;
        }
        if (best != pivot) {
            for (int column = 0; column < count; ++column) {
                std::swap(a[pivot][column], a[best][column]);
            }
            std::swap(b[pivot], b[best]);
        }
        for (int row = pivot + 1; row < count; ++row) {
            const double factor = a[row][pivot] / a[pivot][pivot];
            for (int column = pivot; column < count; ++column) {
                a[row][column] -= factor * a[pivot][column];
            }
            b[row] -= factor * b[pivot];
        }
    }
    for (int row = count - 1; row >= 0; --row) {
        double sum = b[row];
        for (int column = row + 1; column < count; ++column) {
            sum -= a[row][column] * solution[column];
        }
        solution[row] = sum / a[row][row];
    }
    return true;
}

double determinant3(const double matrix[3][3]) {
    return matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) -
           matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0]) +
           matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
}

// 吸收求解的结果：修改后的四个关节角与需要右乘到滤波后底盘姿态上的旋转
struct AbsorptionResult {
    double angles[4] = {0.0, 0.0, 0.0, 0.0};
    math::Vector3d residual = math::Vector3d::zero();
};

// 求修改后的关节角与残余旋转：
//   目标矩阵 target = 滤波后底盘姿态^T × IMU 姿态；
//   关节链 B(q) 应尽量接近 target，残余旋转为 target B(q)^T。
// 优先让残余旋转的转角最小（即底盘姿态修改最小），在残余可为零时沿零空间把关节角拉向原始值。
AbsorptionResult absorb_angles(const math::Matrix3d& target, const double raw_angles[4],
                               bool locked, double locked_roll) {
    int free_joints[4] = {0, 0, 0, 0};
    int free_count = 0;
    for (int joint = 0; joint < 4; ++joint) {
        if (locked && joint == 1) {
            continue;
        }
        free_joints[free_count] = joint;
        ++free_count;
    }

    // 吸收的参考角度：roll 固定时固定 roll 分量；关节角由它出发向目标旋转吸收
    double anchor[4] = {raw_angles[0], raw_angles[1], raw_angles[2], raw_angles[3]};
    if (locked) {
        anchor[1] = locked_roll;
    }
    double angles[4] = {anchor[0], anchor[1], anchor[2], anchor[3]};
    // 完整四轴模式可以完全吸收失配，不需要惩罚；roll 固定模式加入偏离原始关节角的惩罚
    const double regularization = locked ? kLockedJointRegularization : 0.0;

    const auto residual_of = [&target](const double values[4]) {
        return rotation_log(target * math::transpose(chain_rotation(values)));
    };
    const auto evaluate = [&residual_of, &anchor, &free_joints, free_count,
                           regularization](const double values[4],
                                             math::Vector3d& residual_value,
                                             double& cost_value) {
        residual_value = residual_of(values);
        cost_value = 0.5 * math::dot(residual_value, residual_value);
        for (int index = 0; index < free_count; ++index) {
            const double deviation =
                values[free_joints[index]] - anchor[free_joints[index]];
            cost_value += 0.5 * regularization * deviation * deviation;
        }
    };

    // 阻尼高斯-牛顿：roll 固定模式同时惩罚关节角偏离原始测量，
    // 未吸收的失配在返回后以残余旋转施加到底盘姿态上
    math::Vector3d residual;
    double value = 0.0;
    evaluate(angles, residual, value);
    double trust = 0.1;
    double damping = 1.0e-3;
    int plateau = 0;
    for (int iteration = 0; iteration < 100; ++iteration) {
        if (regularization == 0.0 && std::sqrt(math::dot(residual, residual)) < 1.0e-13) {
            break;
        }
        // 数值 Jacobian：3×free_count
        double jacobian[3][4] = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                                 {0.0, 0.0, 0.0, 0.0}};
        constexpr double kStep = 1.0e-7;
        for (int index = 0; index < free_count; ++index) {
            double plus[4] = {angles[0], angles[1], angles[2], angles[3]};
            double minus[4] = {angles[0], angles[1], angles[2], angles[3]};
            plus[free_joints[index]] += kStep;
            minus[free_joints[index]] -= kStep;
            const math::Vector3d forward = residual_of(plus);
            const math::Vector3d backward = residual_of(minus);
            for (int row = 0; row < 3; ++row) {
                jacobian[row][index] = (forward[row] - backward[row]) / (2.0 * kStep);
            }
        }
        double normal[4][4] = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                               {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
        double gradient[4] = {0.0, 0.0, 0.0, 0.0};
        double scale = 1.0;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int index = 0; index < free_count; ++index) {
                    sum += jacobian[row][index] * jacobian[column][index];
                }
                scale += sum;
            }
            for (int index = 0; index < free_count; ++index) {
                gradient[index] += jacobian[row][index] * residual[row];
            }
        }
        damping = std::max(damping, 1.0e-6 * scale);
        for (int index = 0; index < free_count; ++index) {
            const int joint = free_joints[index];
            gradient[index] += regularization * (angles[joint] - anchor[joint]);
        }
        for (int row = 0; row < free_count; ++row) {
            for (int column = 0; column < free_count; ++column) {
                double sum = 0.0;
                for (int axis = 0; axis < 3; ++axis) {
                    sum += jacobian[axis][row] * jacobian[axis][column];
                }
                if (row == column) {
                    sum += regularization + damping;
                }
                normal[row][column] = sum;
            }
        }
        double gradient_norm = 0.0;
        for (int index = 0; index < free_count; ++index) {
            gradient_norm += gradient[index] * gradient[index];
        }
        if (std::sqrt(gradient_norm) < 1.0e-14 * scale) {
            break;
        }
        double rhs[4] = {0.0, 0.0, 0.0, 0.0};
        double delta[4] = {0.0, 0.0, 0.0, 0.0};
        for (int index = 0; index < free_count; ++index) {
            rhs[index] = -gradient[index];
        }
        if (!solve_linear_system(free_count, normal, rhs, delta)) {
            break;
        }
        double delta_norm = 0.0;
        for (int index = 0; index < free_count; ++index) {
            delta_norm += delta[index] * delta[index];
        }
        delta_norm = std::sqrt(delta_norm);
        if (delta_norm > trust) {
            const double factor = trust / delta_norm;
            for (int index = 0; index < free_count; ++index) {
                delta[index] *= factor;
            }
            delta_norm = trust;
        }
        double candidate[4] = {angles[0], angles[1], angles[2], angles[3]};
        for (int index = 0; index < free_count; ++index) {
            candidate[free_joints[index]] += delta[index];
        }
        math::Vector3d candidate_residual;
        double candidate_value = 0.0;
        evaluate(candidate, candidate_residual, candidate_value);
        if (candidate_value < value) {
            const double improvement = value - candidate_value;
            for (int joint = 0; joint < 4; ++joint) {
                angles[joint] = candidate[joint];
            }
            value = candidate_value;
            residual = candidate_residual;
            if (improvement < 1.0e-14 * (1.0 + value)) {
                ++plateau;
                if (plateau >= 3) {
                    break;
                }
            } else {
                plateau = 0;
            }
            damping = std::max(damping * 0.3, 1.0e-6 * scale);
            if (delta_norm > 0.9 * trust) {
                trust = std::min(2.0 * trust, 0.3);
            }
        } else {
            damping *= 10.0;
            trust *= 0.5;
            if (trust < 1.0e-8) {
                break;
            }
        }
    }

    // 残余可以为零时，在零空间里把关节角拉向原始测量值（完整四轴模式；锁定模式没有零空间）
    if (!locked) {
        for (int iteration = 0; iteration < 30; ++iteration) {
            residual = residual_of(angles);
            if (std::sqrt(math::dot(residual, residual)) > 1.0e-10) {
                break;
            }
            double jacobian[3][4] = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                                     {0.0, 0.0, 0.0, 0.0}};
            constexpr double kStep = 1.0e-7;
            for (int index = 0; index < 4; ++index) {
                double plus[4] = {angles[0], angles[1], angles[2], angles[3]};
                double minus[4] = {angles[0], angles[1], angles[2], angles[3]};
                plus[index] += kStep;
                minus[index] -= kStep;
                const math::Vector3d forward = residual_of(plus);
                const math::Vector3d backward = residual_of(minus);
                for (int row = 0; row < 3; ++row) {
                    jacobian[row][index] = (forward[row] - backward[row]) / (2.0 * kStep);
                }
            }
            double null_vector[4] = {0.0, 0.0, 0.0, 0.0};
            for (int index = 0; index < 4; ++index) {
                double minor[3][3];
                for (int row = 0; row < 3; ++row) {
                    int target_column = 0;
                    for (int column = 0; column < 4; ++column) {
                        if (column == index) {
                            continue;
                        }
                        minor[row][target_column] = jacobian[row][column];
                        ++target_column;
                    }
                }
                null_vector[index] = (index % 2 == 0 ? 1.0 : -1.0) * determinant3(minor);
            }
            double null_norm = 0.0;
            for (int index = 0; index < 4; ++index) {
                null_norm += null_vector[index] * null_vector[index];
            }
            null_norm = std::sqrt(null_norm);
            if (null_norm < 1.0e-14) {
                break;
            }
            double pull = 0.0;
            for (int index = 0; index < 4; ++index) {
                null_vector[index] /= null_norm;
                pull += null_vector[index] * (raw_angles[index] - angles[index]);
            }
            if (std::fabs(pull) < 1.0e-12) {
                break;
            }
            for (int index = 0; index < 4; ++index) {
                angles[index] += null_vector[index] * pull;
            }
            residual = residual_of(angles);
            const math::Matrix3d identity = math::Matrix3d::identity();
            double jacobian2[3][4] = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                                      {0.0, 0.0, 0.0, 0.0}};
            for (int index = 0; index < 4; ++index) {
                double plus[4] = {angles[0], angles[1], angles[2], angles[3]};
                double minus[4] = {angles[0], angles[1], angles[2], angles[3]};
                plus[index] += kStep;
                minus[index] -= kStep;
                const math::Vector3d forward = residual_of(plus);
                const math::Vector3d backward = residual_of(minus);
                for (int row = 0; row < 3; ++row) {
                    jacobian2[row][index] = (forward[row] - backward[row]) / (2.0 * kStep);
                }
            }
            math::Matrix3d jjt = identity * 1.0e-12;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    double sum = 0.0;
                    for (int index = 0; index < 4; ++index) {
                        sum += jacobian2[row][index] * jacobian2[column][index];
                    }
                    jjt(row, column) += sum;
                }
            }
            math::Vector3d intermediate;
            if (!solve_linear3(jjt, residual * (-1.0), intermediate)) {
                break;
            }
            for (int index = 0; index < 4; ++index) {
                double sum = 0.0;
                for (int row = 0; row < 3; ++row) {
                    sum += jacobian2[row][index] * intermediate[row];
                }
                angles[index] += sum;
            }
        }
    }

    AbsorptionResult result;
    for (int joint = 0; joint < 4; ++joint) {
        result.angles[joint] = angles[joint];
    }
    result.residual = residual_of(angles);
    return result;
}

}  // namespace

math::Matrix3d euler_zxy_to_rotation(double yaw, double pitch, double roll) {
    return rotation_z(yaw) * rotation_x(pitch) * rotation_y(roll);
}

void rotation_to_euler_zxy(const math::Matrix3d& rotation, double& yaw, double& pitch,
                           double& roll) {
    pitch = std::asin(clamp(rotation(2, 1), -1.0, 1.0));
    const double cosine = std::cos(pitch);
    if (std::fabs(cosine) > 1.0e-6) {
        yaw = std::atan2(-rotation(0, 1), rotation(1, 1));
        roll = std::atan2(-rotation(2, 0), rotation(2, 2));
    } else {
        // 万向节锁：pitch = ±π/2 时 yaw 与 roll 只有组合可观测，取 roll = 0
        roll = 0.0;
        yaw = std::atan2(rotation(1, 0), rotation(0, 0));
    }
}

ChassisPose solve_chassis_pose(const ImuMeasurement& imu, const JointMeasurement& joints) {
    const math::Matrix3d rotation_imu =
        euler_zxy_to_rotation(imu.euler_yaw, imu.euler_pitch, imu.euler_roll);
    // R_0 = R_4 Rx(-q4) Rz(-q3) Ry(-q2) Rz(-q1)
    const math::Matrix3d chassis = rotation_imu * rotation_x(-joints.angle[3]) *
                                   rotation_z(-joints.angle[2]) * rotation_y(-joints.angle[1]) *
                                   rotation_z(-joints.angle[0]);

    ChassisPose pose;
    decompose_chassis(chassis, pose.slope_angle, pose.slope_direction, pose.yaw);

    // 头部角速度转到世界系后减去各关节轴的世界方向乘关节角速度
    const math::Vector3d normal = column(chassis, 2);
    const math::Vector3d head_omega =
        rotation_imu * math::Vector3d::from(imu.gx, imu.gy, imu.gz);
    const math::Matrix3d rotation1 = chassis * rotation_z(joints.angle[0]);
    const math::Matrix3d rotation2 = rotation1 * rotation_y(joints.angle[1]);
    const math::Matrix3d rotation3 = rotation2 * rotation_z(joints.angle[2]);
    const math::Vector3d joint_omega =
        normal * joints.velocity[0] + column(rotation1, 1) * joints.velocity[1] +
        column(rotation2, 2) * joints.velocity[2] + column(rotation3, 0) * joints.velocity[3];
    pose.yaw_rate = math::dot(head_omega - joint_omega, normal);
    pose.yaw_acceleration = 0.0;
    return pose;
}

void PoseTracker::reset() {
    initialized_ = false;
    has_yaw_ = false;
    filtered_ground_ = math::Matrix3d::identity();
    yaw_turn_ = 0.0;
    last_yaw_ = 0.0;
    last_yaw_rate_ = 0.0;
    yaw_state_initialized_ = false;
    yaw_angle_ = 0.0;
    yaw_rate_ = 0.0;
    yaw_covariance00_ = 0.0;
    yaw_covariance01_ = 0.0;
    yaw_covariance11_ = 0.0;
    has_previous_joint_angles_ = false;
    for (double& angle : previous_joint_angles_) {
        angle = 0.0;
    }
}

void PoseTracker::set_tilt_time_constant(double seconds) {
    if (!std::isfinite(seconds) || !(seconds > 0.0)) {
        throw std::invalid_argument("倾斜滤波时间常数必须是有限正值");
    }
    tilt_time_constant_ = seconds;
}

void PoseTracker::set_yaw_time_constant(double seconds) {
    if (!std::isfinite(seconds) || !(seconds > 0.0)) {
        throw std::invalid_argument("yaw 滤波时间常数必须是有限正值");
    }
    yaw_time_constant_ = seconds;
}

void PoseTracker::set_locked_roll(double angle) {
    if (!std::isfinite(angle)) {
        throw std::invalid_argument("固定的 roll 轴角度必须是有限值");
    }
    roll_locked_ = true;
    locked_roll_ = angle;
}

void PoseTracker::clear_locked_roll() {
    roll_locked_ = false;
    locked_roll_ = 0.0;
}

PoseSolution PoseTracker::update(const ImuMeasurement& imu, const JointMeasurement& joints,
                                 double elapsed) {
    const math::Matrix3d imu_rotation =
        euler_zxy_to_rotation(imu.euler_yaw, imu.euler_pitch, imu.euler_roll);
    const ChassisPose raw = solve_chassis_pose(imu, joints);
    const math::Matrix3d observed_ground = ground_rotation(raw.slope_angle, raw.slope_direction);

    if (!initialized_) {
        filtered_ground_ = observed_ground;
        initialized_ = true;
    } else if (std::isfinite(elapsed) && elapsed > 0.0) {
        const double alpha = clamp(1.0 - std::exp(-elapsed / tilt_time_constant_), 0.0, 1.0);
        filtered_ground_ = filter_ground(filtered_ground_, observed_ground, alpha);
    }

    // yaw 角 EKF：状态 [yaw_angle_, yaw_rate_]，匀角速度模型，量测取原始反解的 yaw 角
    const double dt = (std::isfinite(elapsed) && elapsed > 0.0) ? elapsed : 0.0;
    if (!yaw_state_initialized_) {
        yaw_state_initialized_ = true;
        yaw_angle_ = raw.yaw;
        yaw_rate_ = raw.yaw_rate;
        yaw_covariance00_ = kYawMeasurementStdDev * kYawMeasurementStdDev;
        yaw_covariance01_ = 0.0;
        yaw_covariance11_ = kYawInitialRateStdDev * kYawInitialRateStdDev;
    } else {
        if (dt > 0.0) {
            yaw_angle_ += yaw_rate_ * dt;
            const double process =
                kYawMeasurementStdDev * kYawMeasurementStdDev * dt /
                std::pow(yaw_time_constant_, 4.0);
            const double process00 = process * dt * dt * dt / 3.0;
            const double process01 = process * dt * dt / 2.0;
            const double process11 = process * dt;
            const double covariance00 =
                yaw_covariance00_ + 2.0 * dt * yaw_covariance01_ +
                dt * dt * yaw_covariance11_ + process00;
            const double covariance01 =
                yaw_covariance01_ + dt * yaw_covariance11_ + process01;
            const double covariance11 = yaw_covariance11_ + process11;
            yaw_covariance00_ = covariance00;
            yaw_covariance01_ = covariance01;
            yaw_covariance11_ = covariance11;
        }
        const double innovation = wrap_angle(raw.yaw - yaw_angle_);
        const double variance = yaw_covariance00_ + kYawMeasurementStdDev * kYawMeasurementStdDev;
        const double gain_angle = yaw_covariance00_ / variance;
        const double gain_rate = yaw_covariance01_ / variance;
        yaw_angle_ += gain_angle * innovation;
        yaw_rate_ += gain_rate * innovation;
        const double covariance00 = (1.0 - gain_angle) * yaw_covariance00_;
        const double covariance01 = (1.0 - gain_angle) * yaw_covariance01_;
        const double covariance11 = yaw_covariance11_ - gain_rate * yaw_covariance01_;
        yaw_covariance00_ = std::max(covariance00, 0.0);
        yaw_covariance01_ = covariance01;
        yaw_covariance11_ = std::max(covariance11, 0.0);
    }

    const math::Matrix3d filtered_chassis = filtered_ground_ * rotation_z(yaw_angle_);
    const math::Matrix3d target = math::transpose(filtered_chassis) * imu_rotation;
    const AbsorptionResult absorption =
        absorb_angles(target, joints.angle, roll_locked_, locked_roll_);
    const math::Matrix3d corrected = filtered_chassis * rotation_exp(absorption.residual);

    ChassisPose pose;
    decompose_chassis(corrected, pose.slope_angle, pose.slope_direction, pose.yaw);
    pose.yaw_rate = raw.yaw_rate;

    if (!has_yaw_) {
        has_yaw_ = true;
        pose.yaw_acceleration = 0.0;
        last_yaw_ = pose.yaw;
    } else {
        double increment = (pose.yaw + yaw_turn_) - last_yaw_;
        while (increment > kPi) {
            yaw_turn_ -= kTwoPi;
            increment -= kTwoPi;
        }
        while (increment < -kPi) {
            yaw_turn_ += kTwoPi;
            increment += kTwoPi;
        }
        pose.yaw += yaw_turn_;
        pose.yaw_acceleration =
            (std::isfinite(elapsed) && elapsed > 0.0) ? (raw.yaw_rate - last_yaw_rate_) / elapsed
                                                      : 0.0;
        last_yaw_ = pose.yaw;
    }
    last_yaw_rate_ = raw.yaw_rate;
    // 下一次滤波以本次修正后的底盘姿态为初始值
    filtered_ground_ = ground_rotation(pose.slope_angle, pose.slope_direction);

    PoseSolution solution;
    solution.pose = pose;
    solution.joints = joints;
    for (int joint = 0; joint < 4; ++joint) {
        solution.joints.angle[joint] = absorption.angles[joint];
        if (has_previous_joint_angles_ && std::isfinite(elapsed) && elapsed > 0.0) {
            solution.joints.velocity[joint] =
                (absorption.angles[joint] - previous_joint_angles_[joint]) / elapsed;
        }
        previous_joint_angles_[joint] = absorption.angles[joint];
    }
    has_previous_joint_angles_ = true;
    return solution;
}

}  // namespace device
}  // namespace tcrg
