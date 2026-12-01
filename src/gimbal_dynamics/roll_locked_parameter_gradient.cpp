#include "gimbal_dynamics/roll_locked.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "gimbal_dynamics/model_evaluation.hpp"
#include "gimbal_dynamics/parameters.hpp"
#include "gimbal_dynamics/roll_locked_internal.hpp"
#include "gimbal_dynamics/roll_locked_merge.hpp"

namespace tcrg::gimbal_dynamics {
namespace roll_locked {
namespace {

using detail::Matrix3;
using detail::Matrix6;
using detail::ParameterJacobian;
using detail::Vector3;
using OriginalParameterJacobian = math::Matrix<Real, 6, parameters::kParameterCount>;

// 参数方向微分标量：数值加对 56 个原始参数的偏导。
// 合并公式以这个标量求值一次即得到合并参数对全部原始参数的 Jacobian。
struct ParameterScalar {
    Real value = Real(0);
    Real partial[parameters::kParameterCount] = {};

    ParameterScalar() = default;
    ParameterScalar(Real initial) : value(initial) {}
};

ParameterScalar operator+(const ParameterScalar& lhs, const ParameterScalar& rhs) {
    ParameterScalar result;
    result.value = lhs.value + rhs.value;
    for (int index = 0; index < parameters::kParameterCount; ++index) {
        result.partial[index] = lhs.partial[index] + rhs.partial[index];
    }
    return result;
}

ParameterScalar operator-(const ParameterScalar& lhs, const ParameterScalar& rhs) {
    ParameterScalar result;
    result.value = lhs.value - rhs.value;
    for (int index = 0; index < parameters::kParameterCount; ++index) {
        result.partial[index] = lhs.partial[index] - rhs.partial[index];
    }
    return result;
}

ParameterScalar operator*(const ParameterScalar& lhs, const ParameterScalar& rhs) {
    ParameterScalar result;
    result.value = lhs.value * rhs.value;
    for (int index = 0; index < parameters::kParameterCount; ++index) {
        result.partial[index] =
            lhs.value * rhs.partial[index] + rhs.value * lhs.partial[index];
    }
    return result;
}

ParameterScalar operator/(const ParameterScalar& lhs, const ParameterScalar& rhs) {
    ParameterScalar result;
    result.value = lhs.value / rhs.value;
    for (int index = 0; index < parameters::kParameterCount; ++index) {
        result.partial[index] =
            (lhs.partial[index] - result.value * rhs.partial[index]) / rhs.value;
    }
    return result;
}

// 合并参数对 56 个原始参数的 Jacobian（42×56）
math::Matrix<Real, detail::kMergedParameterCount, parameters::kParameterCount>
evaluate_merge_jacobian(const ModelParameters& original, Real locked_angle) {
    const tcrg::gimbal_dynamics::detail::ScalarModelParameters<Real> scalar =
        tcrg::gimbal_dynamics::detail::convert_model<Real>(original);
    ParameterScalar parameters[parameters::kParameterCount];
    for (int index = 0; index < parameters::kParameterCount; ++index) {
        parameters[index].value = parameters::parameter_value(scalar, index);
        parameters[index].partial[index] = Real(1);
    }
    const Matrix3 fixed_rotation =
        tcrg::gimbal_dynamics::detail::rotation_y<Real>(locked_angle);
    ParameterScalar rotation[3][3];
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            rotation[row][column] = ParameterScalar(fixed_rotation(row, column));
        }
    }
    const bool positive_mass12 = (scalar.bodies[0].mass + scalar.bodies[1].mass) > Real(0);
    const detail::MergedParametersT<ParameterScalar> merged =
        detail::merge_parameters<ParameterScalar>(parameters, rotation, positive_mass12);

    math::Matrix<Real, detail::kMergedParameterCount, parameters::kParameterCount> jacobian;
    jacobian.setZero();
    const auto store = [&jacobian](int row, const ParameterScalar& value) {
        for (int column = 0; column < parameters::kParameterCount; ++column) {
            jacobian(row, column) = value.partial[column];
        }
    };
    for (int body = 0; body < 3; ++body) {
        const int base = detail::kMergedBodyParameterCount * body;
        store(base, merged.mass[body]);
        for (int component = 0; component < 3; ++component) {
            store(base + 1 + component, merged.com[body].data[component]);
        }
        const detail::MergeMatrix3<ParameterScalar>& inertia = merged.inertia[body];
        store(base + 4, inertia.data[0][0]);
        store(base + 5, inertia.data[1][1]);
        store(base + 6, inertia.data[2][2]);
        store(base + 7, inertia.data[0][1]);
        store(base + 8, inertia.data[0][2]);
        store(base + 9, inertia.data[1][2]);
    }
    for (int joint = 0; joint < 3; ++joint) {
        for (int component = 0; component < 3; ++component) {
            store(3 * detail::kMergedBodyParameterCount + 3 * joint + component,
                  merged.joint_offsets[joint].data[component]);
        }
    }
    for (int joint = 0; joint < 3; ++joint) {
        store(3 * detail::kMergedBodyParameterCount + detail::kMergedOffsetParameterCount +
                  joint,
              merged.damping[joint]);
    }
    return jacobian;
}

// 整子步参数 Jacobian 与传播子（列数由调用方决定，56 对应原始参数）
template <int Columns>
void assemble_parameter(const detail::StageJacobians stage[4],
                        const math::Matrix<Real, 6, Columns> stage_parameter[4], Real h,
                        Matrix6& propagation,
                        math::Matrix<Real, 6, Columns>& parameter_jacobian) {
    const Matrix6 identity = Matrix6::identity();
    const Matrix6 a2 = identity + stage[0].state * (Real(0.5) * h);
    const Matrix6 a3 = identity + stage[1].state * a2 * (Real(0.5) * h);
    const Matrix6 a4 = identity + stage[2].state * a3 * h;
    propagation = identity + (stage[0].state + stage[1].state * a2 * Real(2) +
                              stage[2].state * a3 * Real(2) + stage[3].state * a4) *
                                 (h / Real(6));
    const math::Matrix<Real, 6, Columns> basis1 = stage_parameter[0];
    const math::Matrix<Real, 6, Columns> basis2 =
        stage_parameter[1] + stage[1].state * basis1 * (Real(0.5) * h);
    const math::Matrix<Real, 6, Columns> basis3 =
        stage_parameter[2] + stage[2].state * basis2 * (Real(0.5) * h);
    const math::Matrix<Real, 6, Columns> basis4 =
        stage_parameter[3] + stage[3].state * basis3 * h;
    parameter_jacobian = (basis1 + basis2 * Real(2) + basis3 * Real(2) + basis4) *
                         (h / Real(6));
}

BaseState advance_base(const BaseState& base, Real time) {
    BaseState result = base;
    result.yaw = base.yaw + base.yaw_rate * time +
                 Real(0.5) * base.yaw_acceleration * time * time;
    result.yaw_rate = base.yaw_rate + base.yaw_acceleration * time;
    return result;
}

Matrix3 outer_product(const Vector3& lhs, const Vector3& rhs) {
    Matrix3 result = Matrix3::zero();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result(row, column) = lhs[row] * rhs[column];
        }
    }
    return result;
}

// 不经过质量矩阵分解的逆动力学求值。惯性基的候选模型可以只有单个方向非零，
// 质量矩阵可能是奇异的，因此这里只做矩阵向量乘法，不做 Cholesky 分解。
Vector3 evaluate_torque(const ModelT& model, const Terrain& terrain, const BaseState& base,
                        const StateT& state, const Vector3& acceleration) {
    const detail::ChainT chain = detail::evaluate_chain(model, terrain, base, state.angle);
    Matrix3 mass;
    detail::evaluate_mass_matrix(model, chain, mass, nullptr, nullptr, nullptr);
    const Vector3 bias = detail::evaluate_bias(model, chain, base, state.velocity, nullptr);
    return bias + mass * acceleration + math::elementwise(model.damping, state.velocity);
}

// 合并模型的空间惯性基：三刚体各 10 个（质量、一阶矩 3、绕本体系原点的空间惯量 6）
// 加三个阻尼，共 33 列。
using MergedBasis = math::Matrix<Real, 33, 3>;

MergedBasis evaluate_merged_inertial_basis_impl(const ModelT& merged, const Terrain& terrain,
                                           const BaseState& base, const StateT& state,
                                           const Vector3& acceleration) {
    MergedBasis basis = MergedBasis::zero();
    const auto blank_model = [&merged]() {
        ModelT candidate = merged;
        // 惯性基的候选模型不带阻尼：阻尼由单独的基列给出，混进惯性列会污染结果
        for (int body = 0; body < 3; ++body) {
            candidate.bodies[body].mass = Real(0);
            candidate.bodies[body].com = Vector3::zero();
            candidate.bodies[body].inertia = Matrix3::zero();
            candidate.damping[body] = Real(0);
        }
        return candidate;
    };
    const auto torque_of = [&](const ModelT& candidate) {
        return evaluate_torque(candidate, terrain, base, state, acceleration);
    };
    for (int body = 0; body < 3; ++body) {
        const int base_index = 10 * body;
        ModelT candidate = blank_model();
        candidate.bodies[body].mass = Real(1);
        const Vector3 mass_torque = torque_of(candidate);
        for (int joint = 0; joint < 3; ++joint) {
            basis(base_index, joint) = mass_torque[joint];
        }
        for (int axis = 0; axis < 3; ++axis) {
            ModelT shifted = blank_model();
            shifted.bodies[body].mass = Real(1);
            shifted.bodies[body].com = Vector3::unit(axis);
            Matrix3 inertia = Matrix3::zero();
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    inertia(row, column) = (row == axis && column == axis ? Real(1) : Real(0)) -
                                           (row == column ? Real(1) : Real(0));
                }
            }
            shifted.bodies[body].inertia = inertia;
            const Vector3 value = torque_of(shifted);
            for (int joint = 0; joint < 3; ++joint) {
                basis(base_index + 1 + axis, joint) = value[joint] - mass_torque[joint];
            }
        }
        static constexpr int kRow[6] = {0, 1, 2, 0, 0, 1};
        static constexpr int kColumn[6] = {0, 1, 2, 1, 2, 2};
        for (int slot = 0; slot < 6; ++slot) {
            ModelT inertia_model = blank_model();
            Matrix3 inertia = Matrix3::zero();
            inertia(kRow[slot], kColumn[slot]) = Real(1);
            if (kRow[slot] != kColumn[slot]) {
                inertia(kColumn[slot], kRow[slot]) = Real(1);
            }
            inertia_model.bodies[body].inertia = inertia;
            const Vector3 value = torque_of(inertia_model);
            for (int joint = 0; joint < 3; ++joint) {
                basis(base_index + 4 + slot, joint) = value[joint];
            }
        }
    }
    for (int joint = 0; joint < 3; ++joint) {
        for (int row = 0; row < 3; ++row) {
            basis(30 + joint, row) = (row == joint) ? state.velocity[joint] : Real(0);
        }
    }
    return basis;
}

}  // namespace

namespace detail {

math::Matrix<Real, kMergedParameterCount, parameters::kParameterCount>
merge_parameter_jacobian(const ModelParameters& original, Real locked_angle) {
    return evaluate_merge_jacobian(original, locked_angle);
}

MergedInertialBasis evaluate_merged_inertial_basis(const ModelT& model, const Terrain& terrain,
                                                   const BaseState& base, const StateT& state,
                                                   const Vector3& acceleration) {
    return evaluate_merged_inertial_basis_impl(model, terrain, base, state, acceleration);
}

}  // namespace detail

Real simulate_and_parameter_gradient(const ForwardInputT& input,
                                     ParameterGradientOutputT& output) {
    if (input.base == nullptr || input.torque == nullptr) {
        throw std::invalid_argument("底盘状态与力矩不能为空");
    }
    tcrg::gimbal_dynamics::simulation::validate(input.spec, input.num_steps);
    const ModelT model = merge_model(input.model, input.locked_angle);
    const auto merge_jacobian = evaluate_merge_jacobian(input.model, input.locked_angle);
    const std::size_t refinement = static_cast<std::size_t>(input.spec.refinement);
    const std::size_t substep_count = input.num_steps * refinement;
    const Real h = input.spec.step / static_cast<Real>(refinement);

    std::vector<detail::StageInput> stage_inputs(substep_count * 4);
    std::vector<StateT> step_end(input.num_steps);
    StateT state = input.initial;
    Real total_loss = Real(0);
    for (std::size_t step = 0; step < input.num_steps; ++step) {
        const Vector3 torque = input.torque[step];
        for (std::size_t substep = 0; substep < refinement; ++substep) {
            const Real substep_time = static_cast<Real>(substep) * h;
            std::array<BaseState, 4> stage_base = {
                advance_base(input.base[step], substep_time),
                advance_base(input.base[step], substep_time + Real(0.5) * h),
                advance_base(input.base[step], substep_time + Real(0.5) * h),
                advance_base(input.base[step], substep_time + h),
            };
            std::array<StateT, 4> stage_state;
            std::array<StateT, 4> derivative;
            stage_state[0] = state;
            for (int stage = 0; stage < 4; ++stage) {
                if (stage > 0) {
                    const Real advance = (stage == 3) ? h : Real(0.5) * h;
                    stage_state[stage].angle =
                        stage_state[0].angle + derivative[stage - 1].angle * advance;
                    stage_state[stage].velocity =
                        stage_state[0].velocity + derivative[stage - 1].velocity * advance;
                }
                const Vector3 acceleration = forward_dynamics(
                    model, input.terrain, stage_base[stage], stage_state[stage].angle,
                    stage_state[stage].velocity, torque);
                derivative[stage].angle = stage_state[stage].velocity;
                derivative[stage].velocity = acceleration;
                const std::size_t index =
                    (step * refinement + substep) * 4 + static_cast<std::size_t>(stage);
                detail::StageInput& recorded = stage_inputs[index];
                recorded.base = stage_base[stage];
                recorded.angle = stage_state[stage].angle;
                recorded.velocity = stage_state[stage].velocity;
                recorded.torque = torque;
            }
            state.angle =
                stage_state[0].angle +
                (derivative[0].angle + derivative[1].angle * Real(2) +
                 derivative[2].angle * Real(2) + derivative[3].angle) *
                    (h / Real(6));
            state.velocity =
                stage_state[0].velocity +
                (derivative[0].velocity + derivative[1].velocity * Real(2) +
                 derivative[2].velocity * Real(2) + derivative[3].velocity) *
                    (h / Real(6));
        }
        step_end[step] = state;
        const Vector3* previous =
            (step == 0) ? input.loss.previous_torque : &input.torque[step - 1];
        total_loss +=
            detail::step_loss(input.loss, input.num_steps, step, state, torque, previous);
    }

    std::vector<Matrix6> propagation(substep_count);
    std::vector<OriginalParameterJacobian> parameter_jacobian(substep_count);
    for (std::size_t substep = 0; substep < substep_count; ++substep) {
        detail::StageJacobians stage_jacobians[4];
        OriginalParameterJacobian stage_parameter[4];
        for (int stage_index = 0; stage_index < 4; ++stage_index) {
            const detail::StageInput& recorded =
                stage_inputs[substep * 4 + static_cast<std::size_t>(stage_index)];
            StateT stage_state;
            stage_state.angle = recorded.angle;
            stage_state.velocity = recorded.velocity;
            detail::StageData data;
            detail::evaluate_stage_data(model, input.terrain, recorded.base, stage_state,
                                        recorded.torque, data);
            stage_jacobians[stage_index] = detail::evaluate_stage_jacobians(data, model);
            const ParameterJacobian merged_parameter =
                detail::evaluate_stage_parameter_jacobian(data, model);
            stage_parameter[stage_index] = merged_parameter * merge_jacobian;
        }
        assemble_parameter<parameters::kParameterCount>(stage_jacobians, stage_parameter, h,
                                                        propagation[substep],
                                                        parameter_jacobian[substep]);
    }

    OriginalParameterJacobian sensitivity = OriginalParameterJacobian::zero();
    output.gradient = math::Vector<Real, parameters::kParameterCount>::zero();
    for (std::size_t step = 0; step < input.num_steps; ++step) {
        for (std::size_t substep = 0; substep < refinement; ++substep) {
            const std::size_t index = step * refinement + substep;
            sensitivity = propagation[index] * sensitivity + parameter_jacobian[index];
        }
        output.gradient += math::transpose(sensitivity) *
                           detail::step_loss_gradient(input.loss, input.num_steps, step,
                                                      step_end[step]);
    }
    output.loss = total_loss;
    output.final_state = step_end.back();
    return total_loss;
}

void inertial_basis(const ModelParameters& model, Real locked_angle, const Terrain& terrain,
                    const BaseState& base, const StateT& state,
                    const Vector3& acceleration, math::Matrix<Real, 44, 3>& basis) {
    const ModelT merged = merge_model(model, locked_angle);
    const MergedBasis merged_basis =
        evaluate_merged_inertial_basis_impl(merged, terrain, base, state, acceleration);
    const Matrix3 fixed_rotation = merged.fixed_rotations[1];
    const Vector3 offset2 = model.joint_offsets[1];
    static constexpr int kRow[6] = {0, 1, 2, 0, 0, 1};
    static constexpr int kColumn[6] = {0, 1, 2, 1, 2, 2};

    // 原始空间惯性基到合并空间惯性基的线性映射（33×44）：
    // 三刚体各 10 个分量按合并关系映射，三个阻尼由原来的阻尼选择。
    math::Matrix<Real, 33, 44> transformation =
        math::Matrix<Real, 33, 44>::zero();
    transformation(0, 0) = Real(1);
    transformation(0, 10) = Real(1);
    for (int axis = 0; axis < 3; ++axis) {
        transformation(1 + axis, 1 + axis) = Real(1);
        transformation(1 + axis, 10) = offset2[axis];
        for (int column = 0; column < 3; ++column) {
            transformation(1 + axis, 11 + column) = fixed_rotation(axis, column);
        }
    }
    Real rotation_map[6][6];
    for (int outer = 0; outer < 6; ++outer) {
        for (int inner = 0; inner < 6; ++inner) {
            Matrix3 basis_matrix = Matrix3::zero();
            basis_matrix(kRow[inner], kColumn[inner]) = Real(1);
            if (kRow[inner] != kColumn[inner]) {
                basis_matrix(kColumn[inner], kRow[inner]) = Real(1);
            }
            const Matrix3 rotated =
                fixed_rotation * basis_matrix * math::transpose(fixed_rotation);
            rotation_map[outer][inner] = rotated(kRow[outer], kColumn[outer]);
        }
    }
    const Real offset_squared = math::dot(offset2, offset2);
    const Matrix3 mass_map = Matrix3::identity() * offset_squared -
                             outer_product(offset2, offset2);
    Real first_moment_map[6][3];
    for (int axis = 0; axis < 3; ++axis) {
        const Vector3 direction = fixed_rotation * Vector3::unit(axis);
        const Real along = math::dot(offset2, direction);
        const Matrix3 map = Matrix3::identity() * (Real(2) * along) -
                            outer_product(offset2, direction) -
                            outer_product(direction, offset2);
        for (int slot = 0; slot < 6; ++slot) {
            first_moment_map[slot][axis] = map(kRow[slot], kColumn[slot]);
        }
    }
    for (int slot = 0; slot < 6; ++slot) {
        transformation(4 + slot, 4 + slot) = Real(1);
        transformation(4 + slot, 10) = mass_map(kRow[slot], kColumn[slot]);
        for (int inner = 0; inner < 6; ++inner) {
            transformation(4 + slot, 14 + inner) = rotation_map[slot][inner];
        }
        for (int axis = 0; axis < 3; ++axis) {
            transformation(4 + slot, 11 + axis) = first_moment_map[slot][axis];
        }
    }
    for (int slot = 0; slot < 10; ++slot) {
        transformation(10 + slot, 20 + slot) = Real(1);
        transformation(20 + slot, 30 + slot) = Real(1);
    }
    transformation(30, 40) = Real(1);
    transformation(31, 42) = Real(1);
    transformation(32, 43) = Real(1);

    basis = math::transpose(transformation) * merged_basis;
}

}  // namespace roll_locked
}  // namespace tcrg::gimbal_dynamics
