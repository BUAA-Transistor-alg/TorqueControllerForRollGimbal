// 校验：roll 锁定三自由度 MPC 求解器的箱约束、损失一致性、热启动与复位行为。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "gimbal_dynamics/roll_locked.hpp"
#include "gimbal_dynamics/roll_locked_mpc_solver.hpp"

using namespace tcrg::gimbal_dynamics;

namespace {

using Vector3 = math::Vector<double, 3>;

bool finite_and_bounded(const Vector3& torque, const Vector3& limit) {
    for (int joint = 0; joint < 3; ++joint) {
        if (!std::isfinite(torque[joint]) ||
            std::fabs(torque[joint]) > limit[joint] + 1e-9) {
            return false;
        }
    }
    return true;
}

double independent_loss(const ModelParameters& model, double locked_angle,
                        const Terrain& terrain, const roll_locked::StateT& initial,
                        const std::vector<BaseState>& bases,
                        const std::vector<roll_locked::Vector3>& torques,
                        const std::vector<roll_locked::Vector3>& targets,
                        const roll_locked::LossSpecT& weights,
                        const roll_locked::Vector3& previous_torque) {
    roll_locked::ForwardInputT input;
    input.model = model;
    input.locked_angle = locked_angle;
    input.terrain = terrain;
    input.initial = initial;
    input.base = bases.data();
    input.torque = torques.data();
    input.num_steps = torques.size();
    input.spec.step = 0.01;
    input.spec.refinement = 2;
    input.loss = weights;
    input.loss.target_angle = targets.data();
    input.loss.target_velocity = nullptr;
    input.loss.previous_torque = &previous_torque;
    roll_locked::ForwardOutputT output;
    return roll_locked::simulate(input, output);
}

bool check_solver() {
    const std::size_t horizon = 10;
    const ModelParameters model = ModelParameters::demo();
    const double locked_angle = 0.0;
    Terrain terrain;
    terrain.slope_angle = 0.05;
    terrain.slope_direction = 0.7;
    roll_locked::StateT initial;
    initial.angle = Vector3::from(0.20, 0.15, 0.05);
    initial.velocity = Vector3::from(0.30, 0.10, -0.05);
    std::vector<BaseState> bases(horizon);
    for (BaseState& base : bases) {
        base.yaw = 0.2;
        base.yaw_rate = 0.4;
        base.yaw_acceleration = 0.3;
    }
    std::vector<roll_locked::Vector3> targets(horizon);
    for (std::size_t k = 0; k < horizon; ++k) {
        targets[k] = Vector3::from(0.10, 0.05 + 0.01 * static_cast<double>(k), -0.02);
    }
    mpc::RollLockedConfig config;
    config.horizon = horizon;
    config.step = 0.01;
    config.refinement = 2;
    config.locked_angle = locked_angle;
    config.max_iter = 40;
    config.tolerance = 1e-4;
    config.loss.angle_weights = Vector3::from(1.0, 1.0, 1.0);
    config.loss.velocity_weights = Vector3::from(0.01, 0.01, 0.01);
    config.loss.torque_weights = Vector3::from(0.02, 0.02, 0.02);
    config.loss.torque_rate_weights = Vector3::from(1.5, 1.5, 1.5);
    config.loss.limit_weights = Vector3::from(0.0, 200.0, 200.0);
    config.loss.limit_lower = Vector3::from(-1e9, -1.0522, -0.4956);
    config.loss.limit_upper = Vector3::from(1e9, 1.0046, 0.2680);
    config.loss.limit_margin = Vector3::from(0.07, 0.07, 0.07);

    mpc::RollLockedSolver solver(model, config);
    mpc::InfoT<double> info;
    const Vector3 command = solver.solve(initial, terrain, bases[0], targets.data(), nullptr,
                                         &info);
    if (!finite_and_bounded(command, config.torque_limit)) {
        printf("三自由度求解结果不是有限值或越界\n");
        return false;
    }
    if (solver.solution().size() != horizon || solver.solution()[0][0] != command[0]) {
        printf("三自由度解序列与返回力矩不一致\n");
        return false;
    }
    if (info.evaluations <= 0 || info.iterations <= 0 || !std::isfinite(info.loss)) {
        printf("三自由度求解信息不合理\n");
        return false;
    }
    for (const Vector3& step : solver.solution()) {
        if (!finite_and_bounded(step, config.torque_limit)) {
            printf("三自由度预测区间力矩越界\n");
            return false;
        }
    }
    const Vector3 zero_previous = Vector3::zero();
    const double checked = independent_loss(model, locked_angle, terrain, initial, bases,
                                            solver.solution(), targets, config.loss,
                                            zero_previous);
    if (std::fabs(checked - info.loss) / std::max(1.0, std::fabs(checked)) >= 1e-12) {
        printf("三自由度求解器损失与独立求值不一致: %.6e vs %.6e\n", checked, info.loss);
        return false;
    }

    // 热启动：同一状态与目标连续求解，结果仍须可行且损失一致
    mpc::InfoT<double> warm_info;
    const Vector3 warm_command = solver.solve(initial, terrain, bases[0], targets.data(),
                                              nullptr, &warm_info);
    if (!finite_and_bounded(warm_command, config.torque_limit) ||
        !std::isfinite(warm_info.loss)) {
        printf("三自由度热启动求解结果不合理\n");
        return false;
    }
    const double warm_checked = independent_loss(model, locked_angle, terrain, initial, bases,
                                                 solver.solution(), targets, config.loss,
                                                 command);
    if (std::fabs(warm_checked - warm_info.loss) /
            std::max(1.0, std::fabs(warm_checked)) >= 1e-12) {
        printf("三自由度热启动损失与独立求值不一致: %.6e vs %.6e\n", warm_checked,
               warm_info.loss);
        return false;
    }

    // 复位后重新冷启动，结果应与第一次一致
    solver.reset();
    mpc::InfoT<double> restarted_info;
    const Vector3 restarted = solver.solve(initial, terrain, bases[0], targets.data(),
                                           nullptr, &restarted_info);
    if (std::fabs(restarted_info.loss - info.loss) >
        1e-9 * std::max(1.0, std::fabs(info.loss))) {
        printf("三自由度复位后的求解结果不一致\n");
        return false;
    }
    if (!finite_and_bounded(restarted, config.torque_limit)) {
        printf("三自由度复位后的力矩不合理\n");
        return false;
    }

    // 常数输入扰动：决策变量仍是施加力矩并受 ±limit 约束，预测使用有效力矩 u + offset，
    // 冷启动时变化率参考为上一拍施加力矩 0 加当前 offset。
    const Vector3 offset = Vector3::from(0.30, -0.20, 0.25);
    solver.reset();
    mpc::InfoT<double> offset_info;
    const Vector3 offset_command = solver.solve(initial, terrain, bases[0], targets.data(),
                                                nullptr, &offset, &offset_info);
    if (!finite_and_bounded(offset_command, config.torque_limit)) {
        printf("带扰动求解的施加力矩不是有限值或越界\n");
        return false;
    }
    if (offset_command[0] != solver.solution()[0][0] ||
        offset_command[1] != solver.solution()[0][1] ||
        offset_command[2] != solver.solution()[0][2]) {
        printf("带扰动求解的返回力矩与解序列不一致\n");
        return false;
    }
    std::vector<roll_locked::Vector3> effective(horizon);
    for (std::size_t k = 0; k < horizon; ++k) {
        effective[k] = solver.solution()[k] + offset;
    }
    const double offset_checked = independent_loss(model, locked_angle, terrain, initial, bases,
                                                   effective, targets, config.loss, offset);
    if (std::fabs(offset_checked - offset_info.loss) /
            std::max(1.0, std::fabs(offset_checked)) >= 1e-12) {
        printf("带扰动求解的损失与独立求值不一致: %.6e vs %.6e\n", offset_checked,
               offset_info.loss);
        return false;
    }
    // 带扰动热启动：上一拍变化率参考为上一拍施加力矩加当前 offset
    mpc::InfoT<double> offset_warm_info;
    const Vector3 offset_warm_command = solver.solve(initial, terrain, bases[0], targets.data(),
                                                     nullptr, &offset, &offset_warm_info);
    if (!finite_and_bounded(offset_warm_command, config.torque_limit)) {
        printf("带扰动热启动的施加力矩不合理\n");
        return false;
    }
    for (std::size_t k = 0; k < horizon; ++k) {
        effective[k] = solver.solution()[k] + offset;
    }
    const Vector3 offset_previous = offset_command + offset;
    const double offset_warm_checked = independent_loss(
        model, locked_angle, terrain, initial, bases, effective, targets, config.loss,
        offset_previous);
    if (std::fabs(offset_warm_checked - offset_warm_info.loss) /
            std::max(1.0, std::fabs(offset_warm_checked)) >= 1e-12) {
        printf("带扰动热启动的损失与独立求值不一致: %.6e vs %.6e\n", offset_warm_checked,
               offset_warm_info.loss);
        return false;
    }

    // 冷启动初始力矩：清空热启动历史，首拍变化率参考为设置的初始力矩
    const Vector3 seed = Vector3::from(0.40, 0.15, 0.35);
    solver.reset();
    solver.set_previous_torque(seed);
    mpc::InfoT<double> seed_info;
    const Vector3 seed_command = solver.solve(initial, terrain, bases[0], targets.data(),
                                              nullptr, nullptr, &seed_info);
    if (!finite_and_bounded(seed_command, config.torque_limit)) {
        printf("设置初始力矩后求解的力矩不是有限值或越界\n");
        return false;
    }
    if (solver.solution().size() != horizon) {
        printf("设置初始力矩后解序列长度不合理\n");
        return false;
    }
    const double seed_checked = independent_loss(model, locked_angle, terrain, initial, bases,
                                                 solver.solution(), targets, config.loss, seed);
    if (std::fabs(seed_checked - seed_info.loss) /
            std::max(1.0, std::fabs(seed_checked)) >= 1e-12) {
        printf("设置初始力矩后的损失与独立求值不一致: %.6e vs %.6e\n", seed_checked,
               seed_info.loss);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_solver()) {
        return 1;
    }
    printf("roll 锁定三自由度 MPC 校验通过\n");
    return 0;
}
