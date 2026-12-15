#pragma once

// C++ 端的 roll 锁定三自由度 MPC 求解器。
//
// 与四自由度 mpc::SolverT 使用同一套投影 L-BFGS 优化流程，状态、目标、力矩与代价权重均为
// 三个剩余关节（大 yaw、小 yaw、pitch）。原始四自由度模型在创建求解器时按 locked_angle
// 合并，roll 关节不再参与优化。代价与梯度由 roll_locked::simulate_and_gradient 给出。

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "gimbal_dynamics/mpc_solver.hpp"
#include "gimbal_dynamics/roll_locked.hpp"

namespace tcrg::gimbal_dynamics {
namespace mpc {

struct RollLockedConfig {
    std::size_t horizon = 20;
    Real step = Real(0.01);
    int refinement = 2;
    Real locked_angle = Real(0);
    // 关节顺序：大 yaw、小 yaw、pitch
    math::Vector<Real, 3> torque_limit =
        math::Vector<Real, 3>::from(Real(6.561), Real(2.000), Real(3.992));
    int max_iter = 40;
    Real tolerance = Real(1e-4);
    roll_locked::LossSpecT loss;
};

class RollLockedSolver {
public:
    RollLockedSolver(const ModelParameters& model, const RollLockedConfig& config)
        : model_(model), config_(config) {
        validate_config();
        // 创建时验证原始模型、锁定角与合并后的惯量，参数不合法直接抛出
        roll_locked::merge_model(model_, config_.locked_angle);
        reset();
    }

    void reset() {
        solution_.assign(config_.horizon, roll_locked::Vector3::zero());
        previous_torque_ = roll_locked::Vector3::zero();
        have_solution_ = false;
    }

    const std::vector<roll_locked::Vector3>& solution() const { return solution_; }
    const RollLockedConfig& config() const { return config_; }

    // 设置冷启动的上一拍施加力矩（例如初始位形的模型重力矩），使首拍变化率罚项从该值展开；
    // 同时清空热启动历史，下一次求解从该力矩铺满预测区间开始。
    void set_previous_torque(const roll_locked::Vector3& torque) {
        previous_torque_ = torque;
        have_solution_ = false;
    }

    // 求解本拍；target_angle 与 target_velocity 长度为 horizon，velocity 为空表示目标为零。
    roll_locked::Vector3 solve(const roll_locked::StateT& initial, const Terrain& terrain,
                               const BaseState& base,
                               const roll_locked::Vector3* target_angle,
                               const roll_locked::Vector3* target_velocity,
                               InfoT<Real>* info) {
        return solve(initial, terrain, base, target_angle, target_velocity, nullptr, info);
    }

    // 带常数输入扰动 offset 的求解：决策变量与返回值仍是施加力矩 u（受 ±torque_limit 约束），
    // 预测动力学与代价中的实际力矩使用 u + offset，上一拍力矩按上一拍施加力矩加当前 offset 计算。
    // offset 为空等价于零扰动。
    roll_locked::Vector3 solve(const roll_locked::StateT& initial, const Terrain& terrain,
                               const BaseState& base,
                               const roll_locked::Vector3* target_angle,
                               const roll_locked::Vector3* target_velocity,
                               const roll_locked::Vector3* torque_offset, InfoT<Real>* info);

private:
    void validate_config() const;

    ModelParameters model_;
    RollLockedConfig config_;
    std::vector<roll_locked::Vector3> solution_;
    roll_locked::Vector3 previous_torque_;
    bool have_solution_ = false;
};

inline void RollLockedSolver::validate_config() const {
    if (config_.horizon < 1) {
        throw std::invalid_argument("MPC 预测步数必须大于 0");
    }
    if (!(config_.step > Real(0)) || !std::isfinite(config_.step)) {
        throw std::invalid_argument("MPC 步长必须是大于 0 的有限值");
    }
    if (config_.refinement < 1) {
        throw std::invalid_argument("MPC 细化倍数必须大于等于 1");
    }
    if (!std::isfinite(config_.locked_angle)) {
        throw std::invalid_argument("MPC 锁定角度必须是有限值");
    }
    for (int joint = 0; joint < 3; ++joint) {
        if (!(config_.torque_limit[joint] > Real(0)) ||
            !std::isfinite(config_.torque_limit[joint])) {
            throw std::invalid_argument("MPC 各轴力矩上限必须是大于 0 的有限值");
        }
    }
    if (config_.max_iter < 1) {
        throw std::invalid_argument("MPC 迭代上限必须大于等于 1");
    }
    if (!(config_.tolerance > Real(0))) {
        throw std::invalid_argument("MPC 收敛阈值必须大于 0");
    }
    for (int joint = 0; joint < 3; ++joint) {
        if (config_.loss.limit_weights[joint] != Real(0)) {
            const Real lower = config_.loss.limit_lower[joint];
            const Real upper = config_.loss.limit_upper[joint];
            const Real margin = config_.loss.limit_margin[joint];
            if (!std::isfinite(lower) || !std::isfinite(upper) ||
                !(lower + margin < upper - margin)) {
                throw std::invalid_argument("MPC 限位权重非零时软限位区间必须非空");
            }
        }
    }
}

inline roll_locked::Vector3 RollLockedSolver::solve(
    const roll_locked::StateT& initial, const Terrain& terrain, const BaseState& base,
    const roll_locked::Vector3* target_angle, const roll_locked::Vector3* target_velocity,
    const roll_locked::Vector3* torque_offset, InfoT<Real>* info) {
    if (target_angle == nullptr) {
        throw std::invalid_argument("MPC 目标角度不能为空");
    }
    const roll_locked::Vector3 offset =
        torque_offset == nullptr ? roll_locked::Vector3::zero() : *torque_offset;
    // 上一拍施加力矩加上当前 offset 得到上一拍预测使用的有效力矩
    const roll_locked::Vector3 previous_effective = previous_torque_ + offset;
    const std::size_t count = config_.horizon;
    const std::size_t dimensions = count * 3;
    const roll_locked::Vector3& limit = config_.torque_limit;
    std::vector<BaseState> bases(count, base);
    std::vector<roll_locked::Vector3> torques(count, roll_locked::Vector3::zero());
    std::vector<Real> x(dimensions, Real(0));
    std::vector<Real> gradient(dimensions, Real(0));
    std::vector<Real> trial(dimensions, Real(0));
    std::vector<Real> trial_gradient(dimensions, Real(0));
    std::vector<Real> direction(dimensions, Real(0));
    std::vector<std::vector<Real>> s_history;
    std::vector<std::vector<Real>> y_history;
    std::vector<Real> rho_history;
    const std::size_t memory = 10;
    InfoT<Real> result;
    int evaluations = 0;

    const auto clamp_torque = [&limit](std::size_t index, Real value) {
        const Real axis_limit = limit[static_cast<int>(index % 3)];
        return std::min(std::max(value, -axis_limit), axis_limit);
    };
    const auto evaluate = [&](const std::vector<Real>& values,
                              std::vector<Real>& output_gradient) {
        for (std::size_t step = 0; step < count; ++step) {
            // 预测中的实际力矩 = 施加力矩 + 常数输入扰动
            torques[step] = roll_locked::Vector3::from(
                values[step * 3] + offset[0], values[step * 3 + 1] + offset[1],
                values[step * 3 + 2] + offset[2]);
        }
        roll_locked::LossSpecT loss = config_.loss;
        loss.target_angle = target_angle;
        loss.target_velocity = target_velocity;
        loss.previous_torque = &previous_effective;
        roll_locked::ForwardInputT input;
        input.model = model_;
        input.locked_angle = config_.locked_angle;
        input.terrain = terrain;
        input.initial = initial;
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = count;
        input.spec.step = config_.step;
        input.spec.refinement = config_.refinement;
        input.loss = loss;
        roll_locked::GradientOutputT output;
        roll_locked::simulate_and_gradient(input, output);
        output_gradient.resize(dimensions);
        for (std::size_t step = 0; step < count; ++step) {
            for (int joint = 0; joint < 3; ++joint) {
                output_gradient[step * 3 + static_cast<std::size_t>(joint)] =
                    output.gradient[step][joint];
            }
        }
        ++evaluations;
        return output.loss;
    };

    // 初始解：上一拍解左移一位、末位保持；没有历史时用上一拍力矩铺满预测区间
    if (have_solution_) {
        for (std::size_t step = 0; step + 1 < count; ++step) {
            for (int joint = 0; joint < 3; ++joint) {
                x[step * 3 + static_cast<std::size_t>(joint)] =
                    solution_[step + 1][joint];
            }
        }
        for (int joint = 0; joint < 3; ++joint) {
            x[(count - 1) * 3 + static_cast<std::size_t>(joint)] =
                solution_[count - 1][joint];
        }
    } else {
        for (std::size_t step = 0; step < count; ++step) {
            for (int joint = 0; joint < 3; ++joint) {
                x[step * 3 + static_cast<std::size_t>(joint)] = previous_torque_[joint];
            }
        }
    }
    for (std::size_t index = 0; index < dimensions; ++index) {
        x[index] = clamp_torque(index, x[index]);
    }

    Real loss_value = evaluate(x, gradient);
    Real projected_gradient = Real(0);
    int iteration = 0;
    bool converged = false;
    while (iteration < config_.max_iter) {
        projected_gradient = Real(0);
        for (std::size_t index = 0; index < dimensions; ++index) {
            const Real projected = clamp_torque(index, x[index] - gradient[index]);
            projected_gradient = std::max(projected_gradient, std::fabs(x[index] - projected));
        }
        if (projected_gradient <= config_.tolerance) {
            converged = true;
            break;
        }

        // 两循环递归得到 L-BFGS 方向
        direction = gradient;
        std::vector<Real> alpha(s_history.size(), Real(0));
        for (std::size_t slot = s_history.size(); slot > 0; --slot) {
            const std::size_t index = slot - 1;
            alpha[index] = rho_history[index] * detail::vector_dot(s_history[index], direction);
            for (std::size_t j = 0; j < dimensions; ++j) {
                direction[j] -= alpha[index] * y_history[index][j];
            }
        }
        Real scale = Real(1);
        if (!s_history.empty()) {
            const Real sy = detail::vector_dot(s_history.back(), y_history.back());
            const Real yy = detail::vector_dot(y_history.back(), y_history.back());
            if (yy > Real(0)) {
                scale = std::min(std::max(sy / yy, Real(1e-10)), Real(1e10));
            }
        }
        for (std::size_t j = 0; j < dimensions; ++j) {
            direction[j] *= scale;
        }
        for (std::size_t index = 0; index < s_history.size(); ++index) {
            const Real beta = rho_history[index] * detail::vector_dot(y_history[index], direction);
            for (std::size_t j = 0; j < dimensions; ++j) {
                direction[j] += s_history[index][j] * (alpha[index] - beta);
            }
        }
        for (std::size_t j = 0; j < dimensions; ++j) {
            direction[j] = -direction[j];
        }
        Real slope = detail::vector_dot(gradient, direction);
        if (!(slope < Real(0))) {
            for (std::size_t j = 0; j < dimensions; ++j) {
                direction[j] = -gradient[j];
            }
            slope = -detail::vector_dot(gradient, gradient);
        }

        // 投影 Armijo 线搜索；步长按方向与梯度尺度初始化
        Real step = Real(1);
        if (s_history.empty()) {
            Real largest = Real(0);
            for (std::size_t j = 0; j < dimensions; ++j) {
                largest = std::max(largest, std::fabs(gradient[j]));
            }
            step = Real(1) / std::max(largest, Real(1e-6));
        }
        Real trial_loss = loss_value;
        bool accepted = false;
        for (int backtrack = 0; backtrack < 30; ++backtrack) {
            for (std::size_t j = 0; j < dimensions; ++j) {
                trial[j] = clamp_torque(j, x[j] + step * direction[j]);
            }
            Real move = Real(0);
            for (std::size_t j = 0; j < dimensions; ++j) {
                move += gradient[j] * (trial[j] - x[j]);
            }
            if (!(move < -Real(1e-16))) {
                step *= Real(0.5);
                if (!(step > Real(1e-12))) {
                    break;
                }
                continue;
            }
            trial_loss = evaluate(trial, trial_gradient);
            if (trial_loss <= loss_value + Real(1e-4) * move) {
                accepted = true;
                break;
            }
            step *= Real(0.5);
            if (!(step > Real(1e-12))) {
                break;
            }
        }

        if (!accepted) {
            Real largest = Real(0);
            for (std::size_t j = 0; j < dimensions; ++j) {
                direction[j] = -gradient[j];
                largest = std::max(largest, std::fabs(gradient[j]));
            }
            step = Real(1) / std::max(largest, Real(1e-6));
            for (int backtrack = 0; backtrack < 30; ++backtrack) {
                for (std::size_t j = 0; j < dimensions; ++j) {
                    trial[j] = clamp_torque(j, x[j] + step * direction[j]);
                }
                Real move = Real(0);
                for (std::size_t j = 0; j < dimensions; ++j) {
                    move += gradient[j] * (trial[j] - x[j]);
                }
                if (!(move < -Real(1e-16))) {
                    step *= Real(0.5);
                    if (!(step > Real(1e-12))) {
                        break;
                    }
                    continue;
                }
                trial_loss = evaluate(trial, trial_gradient);
                if (trial_loss <= loss_value + Real(1e-4) * move) {
                    accepted = true;
                    break;
                }
                step *= Real(0.5);
                if (!(step > Real(1e-12))) {
                    break;
                }
            }
        }
        if (!accepted) {
            break;
        }

        std::vector<Real> s(dimensions);
        std::vector<Real> y(dimensions);
        for (std::size_t j = 0; j < dimensions; ++j) {
            s[j] = trial[j] - x[j];
            y[j] = trial_gradient[j] - gradient[j];
        }
        const Real sy = detail::vector_dot(s, y);
        const Real ss = detail::vector_dot(s, s);
        const Real yy = detail::vector_dot(y, y);
        if (sy > Real(1e-12) * std::sqrt(ss * yy) && sy > Real(0)) {
            s_history.push_back(std::move(s));
            y_history.push_back(std::move(y));
            rho_history.push_back(Real(1) / sy);
            if (s_history.size() > memory) {
                s_history.erase(s_history.begin());
                y_history.erase(y_history.begin());
                rho_history.erase(rho_history.begin());
            }
        }
        for (std::size_t j = 0; j < dimensions; ++j) {
            x[j] = trial[j];
            gradient[j] = trial_gradient[j];
        }
        loss_value = trial_loss;
        ++iteration;
    }

    for (std::size_t step = 0; step < count; ++step) {
        solution_[step] = roll_locked::Vector3::from(
            x[step * 3], x[step * 3 + 1], x[step * 3 + 2]);
    }
    previous_torque_ = solution_[0];
    have_solution_ = true;
    if (info != nullptr) {
        info->loss = loss_value;
        info->iterations = iteration;
        info->evaluations = evaluations;
        info->converged = converged;
        info->projected_gradient = projected_gradient;
    }
    return solution_[0];
}

}  // namespace mpc
}  // namespace tcrg::gimbal_dynamics
