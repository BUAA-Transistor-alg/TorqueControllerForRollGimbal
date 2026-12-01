#pragma once

// 锁定 roll 轴（原模型第 2 个关节）的三自由度动力学模型。
//
// 原四刚体串链中，B1 与 B2 在 roll 角固定为 locked_angle 后合并成一个刚体；
// 剩余广义坐标为 (θ1, θ3, θ4)，顺序为大 yaw、小 yaw、pitch。
// 本模块只提供前向仿真与控制量（三个剩余力矩）梯度，不提供参数梯度。

#include <array>
#include <cstddef>
#include <vector>

#include "gimbal_dynamics/dynamics_model.hpp"
#include "gimbal_dynamics/math_types.hpp"
#include "gimbal_dynamics/parameters.hpp"
#include "gimbal_dynamics/simulation.hpp"

namespace tcrg::gimbal_dynamics {
namespace roll_locked {

using Vector3 = math::Vector<Real, 3>;
using Matrix3 = math::Matrix<Real, 3, 3>;

// 合并后的三自由度模型参数。
// bodies[0] 为 B1 与 B2 的合并刚体（坐标系取 B1），bodies[1] 为 B3，bodies[2] 为 B4。
// joint_offsets 依次为 o1（B0 中）、o3' = o2 + F o3（B1 中）、o4（B3 中）。
// fixed_rotations[i] 是第 i 个关节局部旋转之前的固定旋转，依次为 I、F = Ry(locked_angle)、I。
struct ModelT {
    std::array<BodyParameters, 3> bodies{};
    std::array<Vector3, 3> joint_offsets{
        Vector3::zero(), Vector3::zero(), Vector3::zero()};
    Vector3 damping = Vector3::zero();
    Real gravity = Real(9.81);
    std::array<Matrix3, 3> fixed_rotations{
        Matrix3::identity(), Matrix3::identity(), Matrix3::identity()};
    Real locked_angle = Real(0);
};

// 由原四自由度参数与固定 roll 角计算合并后的三自由度参数。
// 原参数不合法、locked_angle 非有限或合并后的惯量不是正定时抛出 std::invalid_argument。
ModelT merge_model(const ModelParameters& original, Real locked_angle);

// 三自由度状态：三个关节角与三个关节角速度。
struct StateT {
    Vector3 angle = Vector3::zero();
    Vector3 velocity = Vector3::zero();
};

// 控制量梯度使用的轨迹损失。权重、限位与目标均为三个剩余关节，
// 指针为空时按零目标和零阻尼力矩处理。
struct LossSpecT {
    Vector3 angle_weights = Vector3::zero();
    Vector3 velocity_weights = Vector3::zero();
    Vector3 torque_weights = Vector3::zero();
    Vector3 torque_rate_weights = Vector3::zero();
    Vector3 limit_weights = Vector3::zero();
    Vector3 limit_lower = Vector3::zero();
    Vector3 limit_upper = Vector3::zero();
    Vector3 limit_margin = Vector3::zero();
    const Vector3* target_angle = nullptr;     // num_steps
    const Vector3* target_velocity = nullptr;  // num_steps
    const Vector3* previous_torque = nullptr;  // 长度为 1；为空时第 0 步跳过变化率项
};

struct ForwardInputT {
    ModelParameters model;
    Real locked_angle = Real(0);
    Terrain terrain;
    StateT initial;
    const BaseState* base = nullptr;          // num_steps
    const Vector3* torque = nullptr;          // num_steps
    std::size_t num_steps = 0;
    simulation::TrajectorySpecT<Real> spec;
    LossSpecT loss;
};

struct ForwardOutputT {
    Real loss = Real(0);
    std::vector<StateT> step_end;              // num_steps
    std::vector<StateT> stage_state;           // num_steps * refinement * 4
    std::vector<BaseState> stage_base;         // num_steps * refinement * 4
};

using GradientInputT = ForwardInputT;

struct GradientOutputT {
    Real loss = Real(0);
    StateT final_state;
    std::vector<Vector3> gradient;             // num_steps
};

// 参数灵敏度输出：损失、末端状态与损失对原四自由度模型 56 个原始参数的梯度。
struct ParameterGradientOutputT {
    Real loss = Real(0);
    StateT final_state;
    math::Vector<Real, parameters::kParameterCount> gradient =
        math::Vector<Real, parameters::kParameterCount>::zero();
};

// 前向仿真并计算损失对 56 个原始参数的解析梯度；梯度经由给定锁定角合并后的
// 三自由度模型传播，损失定义与 simulate 相同。
Real simulate_and_parameter_gradient(const ForwardInputT& input,
                                     ParameterGradientOutputT& output);

// 惯性基维度：40 个空间惯性基参数（4 个刚体各 10 个）加 4 个粘性阻尼。
inline constexpr int kInertialBasisCount = 44;

// 惯性基：给定状态与三个关节的角加速度，返回关节力矩对原四自由度模型 44 个空间
// 惯性基参数（每个刚体的质量、一阶矩 3 个分量、绕本体系原点的空间惯量 6 个分量）
// 与 4 个粘性阻尼的导数，几何参数保持当前值。basis[参数][关节]。
void inertial_basis(const ModelParameters& model, Real locked_angle, const Terrain& terrain,
                    const BaseState& base, const StateT& state,
                    const Vector3& acceleration,
                    math::Matrix<Real, kInertialBasisCount, 3>& basis);

// 单步前向动力学：q̈ = M^{-1}(τ - D q̇ - b)。
Vector3 forward_dynamics(const ModelT& model, const Terrain& terrain, const BaseState& base,
                         const Vector3& angle, const Vector3& velocity, const Vector3& torque);

// 逆动力学：给定三个关节的角加速度，返回三个关节力矩
// τ = M q̈ + D q̇ + b，内部先按锁定角合并模型。
Vector3 inverse_dynamics(const ModelParameters& model, Real locked_angle, const Terrain& terrain,
                         const BaseState& base, const StateT& state,
                         const Vector3& acceleration);

// 仅前向仿真；同时记录每个主步的损失。
Real simulate(const ForwardInputT& input, ForwardOutputT& output);

// 前向仿真并计算损失对 num_steps 个三自由度力矩的解析梯度（反向伴随）。
Real simulate_and_gradient(const GradientInputT& input, GradientOutputT& output);

}  // namespace roll_locked
}  // namespace tcrg::gimbal_dynamics
