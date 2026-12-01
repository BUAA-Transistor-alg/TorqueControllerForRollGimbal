#pragma once

// 内部：把原四自由度模型参数合并成锁定 roll 轴的三自由度模型参数。
//
// 合并公式只使用标量四则运算，同一份实现既用于 double 求值，也用于参数方向
// 微分：以带 56 个偏导分量的标量代入，可直接得到合并参数对 56 个原始参数的
// Jacobian。原始参数布局与原四自由度模型一致：4 个刚体各 10 个（质量、质心 3、
// 惯量 6，顺序 xx、yy、zz、xy、xz、yz），4 个关节安装偏置各 3 个，4 个粘性阻尼。

#include <array>

#include "gimbal_dynamics/math_types.hpp"

namespace tcrg::gimbal_dynamics {
namespace roll_locked {
namespace detail {

// 合并计算专用的三阶向量与三阶矩阵，只包含初等运算
template <typename Scalar>
struct MergeVector3 {
    Scalar data[3];
};

template <typename Scalar>
struct MergeMatrix3 {
    Scalar data[3][3];
};

template <typename Scalar>
MergeVector3<Scalar> merge_zero_vector() {
    MergeVector3<Scalar> result;
    for (int index = 0; index < 3; ++index) {
        result.data[index] = Scalar(0);
    }
    return result;
}

template <typename Scalar>
MergeVector3<Scalar> merge_add(const MergeVector3<Scalar>& lhs,
                               const MergeVector3<Scalar>& rhs) {
    MergeVector3<Scalar> result;
    for (int index = 0; index < 3; ++index) {
        result.data[index] = lhs.data[index] + rhs.data[index];
    }
    return result;
}

template <typename Scalar>
MergeVector3<Scalar> merge_subtract(const MergeVector3<Scalar>& lhs,
                                    const MergeVector3<Scalar>& rhs) {
    MergeVector3<Scalar> result;
    for (int index = 0; index < 3; ++index) {
        result.data[index] = lhs.data[index] - rhs.data[index];
    }
    return result;
}

template <typename Scalar>
MergeVector3<Scalar> merge_scale(const Scalar& factor, const MergeVector3<Scalar>& value) {
    MergeVector3<Scalar> result;
    for (int index = 0; index < 3; ++index) {
        result.data[index] = factor * value.data[index];
    }
    return result;
}

template <typename Scalar>
MergeVector3<Scalar> merge_matvec(const MergeMatrix3<Scalar>& matrix,
                                  const MergeVector3<Scalar>& value) {
    MergeVector3<Scalar> result = merge_zero_vector<Scalar>();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row] = result.data[row] + matrix.data[row][column] * value.data[column];
        }
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_zero_matrix() {
    MergeMatrix3<Scalar> result;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row][column] = Scalar(0);
        }
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_identity_matrix() {
    MergeMatrix3<Scalar> result = merge_zero_matrix<Scalar>();
    for (int index = 0; index < 3; ++index) {
        result.data[index][index] = Scalar(1);
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_add_matrix(const MergeMatrix3<Scalar>& lhs,
                                      const MergeMatrix3<Scalar>& rhs) {
    MergeMatrix3<Scalar> result;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row][column] = lhs.data[row][column] + rhs.data[row][column];
        }
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_scale_matrix(const Scalar& factor,
                                        const MergeMatrix3<Scalar>& value) {
    MergeMatrix3<Scalar> result;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row][column] = factor * value.data[row][column];
        }
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_matmul(const MergeMatrix3<Scalar>& lhs,
                                  const MergeMatrix3<Scalar>& rhs) {
    MergeMatrix3<Scalar> result = merge_zero_matrix<Scalar>();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            for (int inner = 0; inner < 3; ++inner) {
                result.data[row][column] =
                    result.data[row][column] + lhs.data[row][inner] * rhs.data[inner][column];
            }
        }
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_transpose(const MergeMatrix3<Scalar>& value) {
    MergeMatrix3<Scalar> result;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row][column] = value.data[column][row];
        }
    }
    return result;
}

template <typename Scalar>
MergeMatrix3<Scalar> merge_outer(const MergeVector3<Scalar>& lhs,
                                 const MergeVector3<Scalar>& rhs) {
    MergeMatrix3<Scalar> result;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row][column] = lhs.data[row] * rhs.data[column];
        }
    }
    return result;
}

template <typename Scalar>
Scalar merge_dot(const MergeVector3<Scalar>& lhs, const MergeVector3<Scalar>& rhs) {
    Scalar result = Scalar(0);
    for (int index = 0; index < 3; ++index) {
        result = result + lhs.data[index] * rhs.data[index];
    }
    return result;
}

// 平行轴项：m (|d|^2 I - d d^T)
template <typename Scalar>
MergeMatrix3<Scalar> merge_parallel_axis(const Scalar& mass,
                                         const MergeVector3<Scalar>& offset) {
    const Scalar squared = merge_dot(offset, offset);
    MergeMatrix3<Scalar> result = merge_identity_matrix<Scalar>();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.data[row][column] = result.data[row][column] * squared -
                                       offset.data[row] * offset.data[column];
        }
    }
    return merge_scale_matrix(mass, result);
}

// 合并后的三自由度模型参数：body 0 为 B1 + B2，body 1 为 B3，body 2 为 B4。
// joint_offsets 依次为 o1、o3' = o2 + F o3、o4；damping 依次为 d1、d3、d4。
template <typename Scalar>
struct MergedParametersT {
    Scalar mass[3];
    MergeVector3<Scalar> com[3];
    MergeMatrix3<Scalar> inertia[3];
    MergeVector3<Scalar> joint_offsets[3];
    Scalar damping[3];
};

// original 为 56 个原始参数，rotation 为 F = Ry(locked_angle)。
// positive_mass12 由调用方按 m1 + m2 的值是否大于 0 给出：合并质量为 0 时质心取 0，
// 与 merge_model 的行为一致。
template <typename Scalar>
MergedParametersT<Scalar> merge_parameters(const Scalar original[56],
                                           const Scalar rotation[3][3],
                                           bool positive_mass12) {
    const auto read_vector = [](const Scalar* values) {
        MergeVector3<Scalar> result;
        for (int index = 0; index < 3; ++index) {
            result.data[index] = values[index];
        }
        return result;
    };
    const auto read_inertia = [](const Scalar* values) {
        // 分量顺序：xx、yy、zz、xy、xz、yz
        MergeMatrix3<Scalar> result;
        result.data[0][0] = values[0];
        result.data[1][1] = values[1];
        result.data[2][2] = values[2];
        result.data[0][1] = values[3];
        result.data[1][0] = values[3];
        result.data[0][2] = values[4];
        result.data[2][0] = values[4];
        result.data[1][2] = values[5];
        result.data[2][1] = values[5];
        return result;
    };

    const Scalar mass1 = original[0];
    const Scalar mass2 = original[10];
    const MergeVector3<Scalar> com1 = read_vector(original + 1);
    const MergeVector3<Scalar> com2 = read_vector(original + 11);
    const MergeMatrix3<Scalar> inertia1 = read_inertia(original + 4);
    const MergeMatrix3<Scalar> inertia2 = read_inertia(original + 14);

    MergeMatrix3<Scalar> fixed_rotation;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            fixed_rotation.data[row][column] = rotation[row][column];
        }
    }
    const MergeVector3<Scalar> offset2 = read_vector(original + 43);
    const MergeVector3<Scalar> rotated_com2 = merge_matvec(fixed_rotation, com2);

    const Scalar mass12 = mass1 + mass2;
    MergeVector3<Scalar> com12 = merge_zero_vector<Scalar>();
    if (positive_mass12) {
        // c12 = (m1 c1 + m2 (o2 + F c2)) / (m1 + m2)
        MergeVector3<Scalar> numerator = merge_scale(mass1, com1);
        numerator = merge_add(numerator,
                              merge_scale(mass2, merge_add(offset2, rotated_com2)));
        for (int index = 0; index < 3; ++index) {
            com12.data[index] = numerator.data[index] / mass12;
        }
    }
    const MergeVector3<Scalar> arm1 = merge_subtract(com1, com12);
    const MergeVector3<Scalar> arm2 =
        merge_subtract(merge_add(offset2, rotated_com2), com12);
    const MergeMatrix3<Scalar> rotated_inertia2 = merge_matmul(
        merge_matmul(fixed_rotation, inertia2), merge_transpose(fixed_rotation));
    MergeMatrix3<Scalar> inertia12 = merge_add_matrix(inertia1, rotated_inertia2);
    inertia12 = merge_add_matrix(inertia12, merge_parallel_axis(mass1, arm1));
    inertia12 = merge_add_matrix(inertia12, merge_parallel_axis(mass2, arm2));

    MergedParametersT<Scalar> merged;
    merged.mass[0] = mass12;
    merged.com[0] = com12;
    merged.inertia[0] = inertia12;
    merged.mass[1] = original[20];
    merged.com[1] = read_vector(original + 21);
    merged.inertia[1] = read_inertia(original + 24);
    merged.mass[2] = original[30];
    merged.com[2] = read_vector(original + 31);
    merged.inertia[2] = read_inertia(original + 34);

    merged.joint_offsets[0] = read_vector(original + 40);
    merged.joint_offsets[1] = merge_add(
        offset2, merge_matvec(fixed_rotation, read_vector(original + 46)));
    merged.joint_offsets[2] = read_vector(original + 49);

    merged.damping[0] = original[52];
    merged.damping[1] = original[54];
    merged.damping[2] = original[55];
    return merged;
}

}  // namespace detail
}  // namespace roll_locked
}  // namespace tcrg::gimbal_dynamics
