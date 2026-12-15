#include "gimbal_dynamics/c_api.h"

#include <string>
#include <vector>

#include "gimbal_dynamics/handlers.hpp"
#include "gimbal_dynamics/model_evaluation.hpp"
#include "gimbal_dynamics/mpc_solver.hpp"
#include "gimbal_dynamics/roll_locked.hpp"
#include "gimbal_dynamics/roll_locked_mpc_solver.hpp"

namespace {

thread_local std::string g_last_error;

void set_error(const char* message) { g_last_error = message == nullptr ? "" : message; }

tcrg::gimbal_dynamics::ModelParametersT<double> convert_model(const TcrgModel& source) {
    using tcrg::gimbal_dynamics::BodyParametersT;
    tcrg::gimbal_dynamics::ModelParametersT<double> model;
    for (int i = 0; i < 4; ++i) {
        BodyParametersT<double>& body = model.bodies[i];
        body.mass = source.mass[i];
        for (int c = 0; c < 3; ++c) {
            body.com[c] = source.com[i][c];
            model.joint_offsets[i][c] = source.joint_offsets[i][c];
        }
        body.inertia(0, 0) = source.inertia[i][0];
        body.inertia(1, 1) = source.inertia[i][1];
        body.inertia(2, 2) = source.inertia[i][2];
        body.inertia(0, 1) = source.inertia[i][3];
        body.inertia(1, 0) = source.inertia[i][3];
        body.inertia(0, 2) = source.inertia[i][4];
        body.inertia(2, 0) = source.inertia[i][4];
        body.inertia(1, 2) = source.inertia[i][5];
        body.inertia(2, 1) = source.inertia[i][5];
    }
    for (int i = 0; i < 4; ++i) {
        model.damping[i] = source.damping[i];
    }
    model.gravity = source.gravity;
    return model;
}

tcrg::gimbal_dynamics::TerrainT<double> convert_terrain(const TcrgTerrain& source) {
    tcrg::gimbal_dynamics::TerrainT<double> terrain;
    terrain.slope_angle = source.slope_angle;
    terrain.slope_direction = source.slope_direction;
    return terrain;
}

tcrg::gimbal_dynamics::BaseStateT<double> convert_base(const TcrgBaseState& source) {
    tcrg::gimbal_dynamics::BaseStateT<double> base;
    for (int c = 0; c < 3; ++c) {
        base.acceleration[c] = source.acceleration[c];
    }
    base.yaw = source.yaw;
    base.yaw_rate = source.yaw_rate;
    base.yaw_acceleration = source.yaw_acceleration;
    return base;
}

tcrg::gimbal_dynamics::simulation::StateT<double> convert_state(const TcrgState& source) {
    tcrg::gimbal_dynamics::simulation::StateT<double> state;
    for (int i = 0; i < 4; ++i) {
        state.angle[i] = source.angle[i];
        state.velocity[i] = source.velocity[i];
    }
    return state;
}

void store_state(const tcrg::gimbal_dynamics::simulation::StateT<double>& state,
                 TcrgState* target) {
    for (int i = 0; i < 4; ++i) {
        target->angle[i] = state.angle[i];
        target->velocity[i] = state.velocity[i];
    }
}

bool valid(const TcrgModel* model, const TcrgTerrain* terrain, const TcrgBaseState* base,
           const TcrgState* state, const double* torque) {
    return model != nullptr && terrain != nullptr && base != nullptr && state != nullptr &&
           torque != nullptr;
}

tcrg::gimbal_dynamics::roll_locked::StateT convert_roll_locked_state(
    const TcrgRollLockedState& source) {
    tcrg::gimbal_dynamics::roll_locked::StateT state;
    for (int i = 0; i < 3; ++i) {
        state.angle[i] = source.angle[i];
        state.velocity[i] = source.velocity[i];
    }
    return state;
}

void store_roll_locked_state(const tcrg::gimbal_dynamics::roll_locked::StateT& state,
                             TcrgRollLockedState* target) {
    for (int i = 0; i < 3; ++i) {
        target->angle[i] = state.angle[i];
        target->velocity[i] = state.velocity[i];
    }
}

tcrg::gimbal_dynamics::roll_locked::Vector3 convert_roll_locked_vector(const double* values) {
    return tcrg::gimbal_dynamics::roll_locked::Vector3::from(values[0], values[1], values[2]);
}

tcrg::gimbal_dynamics::mpc::ConfigT<double> convert_mpc_config(const TcrgMpcConfig& source) {
    tcrg::gimbal_dynamics::mpc::ConfigT<double> config;
    config.horizon = source.horizon;
    config.step = source.step;
    config.refinement = source.refinement;
    config.max_iter = source.max_iter;
    config.tolerance = source.tolerance;
    for (int joint = 0; joint < 4; ++joint) {
        config.torque_limit[joint] = source.torque_limit[joint];
        config.loss.angle_weights[joint] = source.angle_weights[joint];
        config.loss.velocity_weights[joint] = source.velocity_weights[joint];
        config.loss.torque_weights[joint] = source.torque_weights[joint];
        config.loss.torque_rate_weights[joint] = source.torque_rate_weights[joint];
        config.loss.limit_weights[joint] = source.limit_weights[joint];
        config.loss.limit_lower[joint] = source.limit_lower[joint];
        config.loss.limit_upper[joint] = source.limit_upper[joint];
        config.loss.limit_margin[joint] = source.limit_margin[joint];
    }
    return config;
}

tcrg::gimbal_dynamics::mpc::RollLockedConfig convert_roll_locked_mpc_config(
    const TcrgRollLockedMpcConfig& source) {
    tcrg::gimbal_dynamics::mpc::RollLockedConfig config;
    config.horizon = source.horizon;
    config.step = source.step;
    config.refinement = source.refinement;
    config.locked_angle = source.locked_angle;
    config.max_iter = source.max_iter;
    config.tolerance = source.tolerance;
    for (int joint = 0; joint < 3; ++joint) {
        config.torque_limit[joint] = source.torque_limit[joint];
        config.loss.angle_weights[joint] = source.angle_weights[joint];
        config.loss.velocity_weights[joint] = source.velocity_weights[joint];
        config.loss.torque_weights[joint] = source.torque_weights[joint];
        config.loss.torque_rate_weights[joint] = source.torque_rate_weights[joint];
        config.loss.limit_weights[joint] = source.limit_weights[joint];
        config.loss.limit_lower[joint] = source.limit_lower[joint];
        config.loss.limit_upper[joint] = source.limit_upper[joint];
        config.loss.limit_margin[joint] = source.limit_margin[joint];
    }
    return config;
}

}  // namespace

struct TcrgContext {
    explicit TcrgContext(int threads)
        : handler(threads), parameter_sensitivity(threads), control_gradient(threads) {}
    tcrg::gimbal_dynamics::ForwardSimulation<double> handler;
    tcrg::gimbal_dynamics::ParameterSensitivity<double> parameter_sensitivity;
    tcrg::gimbal_dynamics::ControlGradient<double> control_gradient;
};

struct TcrgMpc {
    TcrgMpc(const TcrgModel& source, const TcrgMpcConfig& config, int threads)
        : solver(threads, convert_model(source), convert_mpc_config(config)) {}
    tcrg::gimbal_dynamics::mpc::SolverT<double> solver;
};

struct TcrgRollLockedMpc {
    TcrgRollLockedMpc(const TcrgModel& source, const TcrgRollLockedMpcConfig& config)
        : solver(convert_model(source), convert_roll_locked_mpc_config(config)) {}
    tcrg::gimbal_dynamics::mpc::RollLockedSolver solver;
};

extern "C" {

TcrgContext* tcrg_context_create(int thread_count) {
    try {
        return new TcrgContext(thread_count < 1 ? 1 : thread_count);
    } catch (const std::exception& error) {
        set_error(error.what());
        return nullptr;
    }
}

void tcrg_context_destroy(TcrgContext* context) {
    delete context;
}

int tcrg_forward_step(const TcrgContext* context, const TcrgModel* model,
                      const TcrgTerrain* terrain, const TcrgBaseState* base,
                      const TcrgState* current, const double torque[4], double step,
                      int refinement, TcrgState* next) {
    if (context == nullptr || !valid(model, terrain, base, current, torque) || next == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        tcrg::gimbal_dynamics::ForwardInputT<double> input;
        input.model = convert_model(*model);
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_state(*current);
        tcrg::gimbal_dynamics::BaseStateT<double> base_state = convert_base(*base);
        tcrg::gimbal_dynamics::math::Vector<double, 4> torque_vector;
        for (int i = 0; i < 4; ++i) {
            torque_vector[i] = torque[i];
        }
        input.base = &base_state;
        input.torque = &torque_vector;
        input.num_steps = 1;
        input.spec.step = step;
        input.spec.refinement = refinement;
        tcrg::gimbal_dynamics::ForwardOutputT<double> output;
        context->handler.run(input, output);
        store_state(output.step_end.back(), next);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_forward_simulate(const TcrgContext* context, const TcrgModel* model,
                          const TcrgTerrain* terrain, const TcrgBaseState* base,
                          const TcrgState* initial, const double* torque, size_t num_steps,
                          double step, int refinement, TcrgState* final_state) {
    if (context == nullptr || !valid(model, terrain, base, initial, torque) ||
        final_state == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    if (num_steps == 0) {
        set_error("num_steps 必须大于 0");
        return 1;
    }
    try {
        tcrg::gimbal_dynamics::ForwardInputT<double> input;
        input.model = convert_model(*model);
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_state(*initial);
        const tcrg::gimbal_dynamics::BaseStateT<double> base_state = convert_base(*base);
        std::vector<tcrg::gimbal_dynamics::BaseStateT<double>> bases(num_steps, base_state);
        std::vector<tcrg::gimbal_dynamics::math::Vector<double, 4>> torques(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            for (int i = 0; i < 4; ++i) {
                torques[k][i] = torque[k * 4 + static_cast<size_t>(i)];
            }
        }
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = num_steps;
        input.spec.step = step;
        input.spec.refinement = refinement;
        tcrg::gimbal_dynamics::ForwardOutputT<double> output;
        context->handler.run(input, output);
        store_state(output.step_end.back(), final_state);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_bias_torque(const TcrgContext* context, const TcrgModel* model,
                     const TcrgTerrain* terrain, const TcrgBaseState* base,
                     const TcrgState* state, double bias[4]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        state == nullptr || bias == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        using namespace tcrg::gimbal_dynamics::detail;
        const ScalarModelParameters<double> scalar_model =
            convert_model<double>(convert_model(*model));
        const ScalarTerrain<double> scalar_terrain =
            convert_terrain<double>(convert_terrain(*terrain));
        const BaseStateT<double> base_state = convert_base(*base);
        const simulation::StateT<double> state_value = convert_state(*state);
        Vector4<double> q;
        for (int i = 0; i < 4; ++i) {
            q[i] = state_value.angle[i];
        }
        const Vector4<double> qdot = Vector4<double>::zero();
        const Chain<double> chain = evaluate_chain(scalar_model, scalar_terrain, base_state, q);
        MassInternals<double> mass_internals;
        evaluate_mass_matrix(scalar_model, chain, &mass_internals);
        const Vector4<double> bias_value =
            evaluate_bias(scalar_model, chain, base_state, qdot,
                          static_cast<BiasInternals<double>*>(nullptr), &mass_internals);
        for (int i = 0; i < 4; ++i) {
            bias[i] = bias_value[i];
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_inverse_dynamics(const TcrgContext* context, const TcrgModel* model,
                          const TcrgTerrain* terrain, const TcrgBaseState* base,
                          const TcrgState* state, const double qdd[4], double torque[4]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        state == nullptr || qdd == nullptr || torque == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        using namespace tcrg::gimbal_dynamics::detail;
        const ScalarModelParameters<double> scalar_model =
            convert_model<double>(convert_model(*model));
        const ScalarTerrain<double> scalar_terrain =
            convert_terrain<double>(convert_terrain(*terrain));
        const BaseStateT<double> base_state = convert_base(*base);
        const simulation::StateT<double> state_value = convert_state(*state);
        Vector4<double> q;
        Vector4<double> qdot;
        Vector4<double> qdd_value;
        for (int i = 0; i < 4; ++i) {
            q[i] = state_value.angle[i];
            qdot[i] = state_value.velocity[i];
            qdd_value[i] = qdd[i];
        }
        const Chain<double> chain = evaluate_chain(scalar_model, scalar_terrain, base_state, q);
        MassInternals<double> mass_internals;
        const Matrix4<double> mass = evaluate_mass_matrix(scalar_model, chain, &mass_internals);
        const Vector4<double> bias_value = evaluate_bias(
            scalar_model, chain, base_state, qdot,
            static_cast<BiasInternals<double>*>(nullptr), &mass_internals);
        Vector4<double> result = bias_value;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                result[r] += mass(r, c) * qdd_value[c];
            }
            result[r] += scalar_model.damping[r] * qdot[r];
        }
        for (int i = 0; i < 4; ++i) {
            torque[i] = result[i];
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_parameter_gradient(const TcrgContext* context, const TcrgModel* model,
                            const TcrgTerrain* terrain, const TcrgBaseState* base,
                            const TcrgState* initial, const double* torque,
                            size_t num_steps, double step, int refinement,
                            const TcrgLossSpec* loss_spec, double* loss,
                            TcrgState* final_state, double gradient[56]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        initial == nullptr || torque == nullptr || loss_spec == nullptr || loss == nullptr ||
        final_state == nullptr || gradient == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    if (num_steps == 0) {
        set_error("num_steps 必须大于 0");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        ParameterSensitivityInputT<double> input;
        input.model = convert_model(*model);
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_state(*initial);
        const BaseStateT<double> base_state = convert_base(*base);
        std::vector<math::Vector<double, 4>> torques(num_steps);
        std::vector<math::Vector<double, 4>> targets_angle(num_steps);
        std::vector<math::Vector<double, 4>> targets_velocity(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            for (int i = 0; i < 4; ++i) {
                torques[k][i] = torque[k * 4 + static_cast<size_t>(i)];
            }
        }
        for (int i = 0; i < 4; ++i) {
            input.loss.angle_weights[i] = loss_spec->angle_weights[i];
            input.loss.velocity_weights[i] = loss_spec->velocity_weights[i];
            input.loss.torque_weights[i] = loss_spec->torque_weights[i];
        }
        if (loss_spec->target_angle != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                for (int i = 0; i < 4; ++i) {
                    targets_angle[k][i] = loss_spec->target_angle[k * 4 + static_cast<size_t>(i)];
                }
            }
            input.loss.target_angle = targets_angle.data();
        }
        if (loss_spec->target_velocity != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                for (int i = 0; i < 4; ++i) {
                    targets_velocity[k][i] =
                        loss_spec->target_velocity[k * 4 + static_cast<size_t>(i)];
                }
            }
            input.loss.target_velocity = targets_velocity.data();
        }
        std::vector<BaseStateT<double>> bases(num_steps, base_state);
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = num_steps;
        input.spec.step = step;
        input.spec.refinement = refinement;
        ParameterSensitivityOutputT<double> output;
        context->parameter_sensitivity.run(input, output);
        *loss = output.loss;
        store_state(output.final_state, final_state);
        for (int i = 0; i < 56; ++i) {
            gradient[i] = output.gradient[i];
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_control_gradient(const TcrgContext* context, const TcrgModel* model,
                          const TcrgTerrain* terrain, const TcrgBaseState* base,
                          const TcrgState* initial, const double* torque,
                          size_t num_steps, double step, int refinement,
                          const TcrgControlLoss* loss_spec, double* loss,
                          TcrgState* final_state, double* gradient) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        initial == nullptr || torque == nullptr || loss_spec == nullptr || loss == nullptr ||
        final_state == nullptr || gradient == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    if (num_steps == 0) {
        set_error("num_steps 必须大于 0");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        ControlGradientInputT<double> input;
        input.model = convert_model(*model);
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_state(*initial);
        std::vector<BaseStateT<double>> bases(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            bases[k] = convert_base(base[k]);
        }
        std::vector<math::Vector<double, 4>> torques(num_steps);
        std::vector<math::Vector<double, 4>> targets_angle(num_steps);
        std::vector<math::Vector<double, 4>> targets_velocity(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            for (int i = 0; i < 4; ++i) {
                torques[k][i] = torque[k * 4 + static_cast<size_t>(i)];
            }
        }
        for (int i = 0; i < 4; ++i) {
            input.loss.angle_weights[i] = loss_spec->angle_weights[i];
            input.loss.velocity_weights[i] = loss_spec->velocity_weights[i];
            input.loss.torque_weights[i] = loss_spec->torque_weights[i];
            input.loss.torque_rate_weights[i] = loss_spec->torque_rate_weights[i];
            input.loss.limit_weights[i] = loss_spec->limit_weights[i];
            input.loss.limit_lower[i] = loss_spec->limit_lower[i];
            input.loss.limit_upper[i] = loss_spec->limit_upper[i];
            input.loss.limit_margin[i] = loss_spec->limit_margin[i];
        }
        if (loss_spec->target_angle != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                for (int i = 0; i < 4; ++i) {
                    targets_angle[k][i] = loss_spec->target_angle[k * 4 + static_cast<size_t>(i)];
                }
            }
            input.loss.target_angle = targets_angle.data();
        }
        if (loss_spec->target_velocity != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                for (int i = 0; i < 4; ++i) {
                    targets_velocity[k][i] =
                        loss_spec->target_velocity[k * 4 + static_cast<size_t>(i)];
                }
            }
            input.loss.target_velocity = targets_velocity.data();
        }
        math::Vector<double, 4> previous_torque = math::Vector<double, 4>::zero();
        if (loss_spec->previous_torque != nullptr) {
            for (int i = 0; i < 4; ++i) {
                previous_torque[i] = loss_spec->previous_torque[i];
            }
            input.loss.previous_torque = &previous_torque;
        }
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = num_steps;
        input.spec.step = step;
        input.spec.refinement = refinement;
        ControlGradientOutputT<double> output;
        context->control_gradient.run(input, output);
        *loss = output.loss;
        store_state(output.final_state, final_state);
        for (size_t k = 0; k < num_steps; ++k) {
            for (int i = 0; i < 4; ++i) {
                gradient[k * 4 + static_cast<size_t>(i)] = output.gradient[k][i];
            }
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_parameters(const TcrgContext* context, const TcrgModel* model,
                                double locked_angle, TcrgRollLockedModel* parameters) {
    if (context == nullptr || model == nullptr || parameters == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        const roll_locked::ModelT merged =
            roll_locked::merge_model(convert_model(*model), locked_angle);
        for (int body = 0; body < 3; ++body) {
            parameters->mass[body] = merged.bodies[body].mass;
            for (int component = 0; component < 3; ++component) {
                parameters->com[body][component] = merged.bodies[body].com[component];
                parameters->joint_offsets[body][component] = merged.joint_offsets[body][component];
            }
            const math::Matrix<double, 3, 3>& inertia = merged.bodies[body].inertia;
            parameters->inertia[body][0] = inertia(0, 0);
            parameters->inertia[body][1] = inertia(1, 1);
            parameters->inertia[body][2] = inertia(2, 2);
            parameters->inertia[body][3] = inertia(0, 1);
            parameters->inertia[body][4] = inertia(0, 2);
            parameters->inertia[body][5] = inertia(1, 2);
            parameters->damping[body] = merged.damping[body];
        }
        parameters->gravity = merged.gravity;
        parameters->locked_angle = merged.locked_angle;
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_forward_step(const TcrgContext* context, const TcrgModel* model,
                                  double locked_angle, const TcrgTerrain* terrain,
                                  const TcrgBaseState* base,
                                  const TcrgRollLockedState* current, const double torque[3],
                                  double step, int refinement, TcrgRollLockedState* next) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        current == nullptr || torque == nullptr || next == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        roll_locked::ForwardInputT input;
        input.model = convert_model(*model);
        input.locked_angle = locked_angle;
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_roll_locked_state(*current);
        const BaseStateT<double> base_state = convert_base(*base);
        const roll_locked::Vector3 torque_vector = convert_roll_locked_vector(torque);
        input.base = &base_state;
        input.torque = &torque_vector;
        input.num_steps = 1;
        input.spec.step = step;
        input.spec.refinement = refinement;
        roll_locked::ForwardOutputT output;
        roll_locked::simulate(input, output);
        store_roll_locked_state(output.step_end.back(), next);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_forward_simulate(const TcrgContext* context, const TcrgModel* model,
                                      double locked_angle, const TcrgTerrain* terrain,
                                      const TcrgBaseState* base,
                                      const TcrgRollLockedState* initial, const double* torque,
                                      size_t num_steps, double step, int refinement,
                                      TcrgRollLockedState* final_state) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        initial == nullptr || torque == nullptr || final_state == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    if (num_steps == 0) {
        set_error("num_steps 必须大于 0");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        roll_locked::ForwardInputT input;
        input.model = convert_model(*model);
        input.locked_angle = locked_angle;
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_roll_locked_state(*initial);
        const BaseStateT<double> base_state = convert_base(*base);
        std::vector<BaseStateT<double>> bases(num_steps, base_state);
        std::vector<roll_locked::Vector3> torques(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            torques[k] = roll_locked::Vector3::from(torque[k * 3], torque[k * 3 + 1],
                                                    torque[k * 3 + 2]);
        }
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = num_steps;
        input.spec.step = step;
        input.spec.refinement = refinement;
        roll_locked::ForwardOutputT output;
        roll_locked::simulate(input, output);
        store_roll_locked_state(output.step_end.back(), final_state);
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_control_gradient(const TcrgContext* context, const TcrgModel* model,
                                      double locked_angle, const TcrgTerrain* terrain,
                                      const TcrgBaseState* base,
                                      const TcrgRollLockedState* initial, const double* torque,
                                      size_t num_steps, double step, int refinement,
                                      const TcrgRollLockedControlLoss* loss_spec, double* loss,
                                      TcrgRollLockedState* final_state, double* gradient) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        initial == nullptr || torque == nullptr || loss_spec == nullptr || loss == nullptr ||
        final_state == nullptr || gradient == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    if (num_steps == 0) {
        set_error("num_steps 必须大于 0");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        roll_locked::ForwardInputT input;
        input.model = convert_model(*model);
        input.locked_angle = locked_angle;
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_roll_locked_state(*initial);
        std::vector<BaseStateT<double>> bases(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            bases[k] = convert_base(base[k]);
        }
        std::vector<roll_locked::Vector3> torques(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            torques[k] = roll_locked::Vector3::from(torque[k * 3], torque[k * 3 + 1],
                                                    torque[k * 3 + 2]);
        }
        for (int joint = 0; joint < 3; ++joint) {
            input.loss.angle_weights[joint] = loss_spec->angle_weights[joint];
            input.loss.velocity_weights[joint] = loss_spec->velocity_weights[joint];
            input.loss.torque_weights[joint] = loss_spec->torque_weights[joint];
            input.loss.torque_rate_weights[joint] = loss_spec->torque_rate_weights[joint];
            input.loss.limit_weights[joint] = loss_spec->limit_weights[joint];
            input.loss.limit_lower[joint] = loss_spec->limit_lower[joint];
            input.loss.limit_upper[joint] = loss_spec->limit_upper[joint];
            input.loss.limit_margin[joint] = loss_spec->limit_margin[joint];
        }
        std::vector<roll_locked::Vector3> targets_angle(num_steps);
        std::vector<roll_locked::Vector3> targets_velocity(num_steps);
        if (loss_spec->target_angle != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                targets_angle[k] = roll_locked::Vector3::from(
                    loss_spec->target_angle[k * 3], loss_spec->target_angle[k * 3 + 1],
                    loss_spec->target_angle[k * 3 + 2]);
            }
            input.loss.target_angle = targets_angle.data();
        }
        if (loss_spec->target_velocity != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                targets_velocity[k] = roll_locked::Vector3::from(
                    loss_spec->target_velocity[k * 3], loss_spec->target_velocity[k * 3 + 1],
                    loss_spec->target_velocity[k * 3 + 2]);
            }
            input.loss.target_velocity = targets_velocity.data();
        }
        roll_locked::Vector3 previous_torque = roll_locked::Vector3::zero();
        if (loss_spec->previous_torque != nullptr) {
            previous_torque = convert_roll_locked_vector(loss_spec->previous_torque);
            input.loss.previous_torque = &previous_torque;
        }
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = num_steps;
        input.spec.step = step;
        input.spec.refinement = refinement;
        roll_locked::GradientOutputT output;
        roll_locked::simulate_and_gradient(input, output);
        *loss = output.loss;
        store_roll_locked_state(output.final_state, final_state);
        for (size_t k = 0; k < num_steps; ++k) {
            for (int joint = 0; joint < 3; ++joint) {
                gradient[k * 3 + static_cast<size_t>(joint)] = output.gradient[k][joint];
            }
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_inverse_dynamics(const TcrgContext* context, const TcrgModel* model,
                                      double locked_angle, const TcrgTerrain* terrain,
                                      const TcrgBaseState* base,
                                      const TcrgRollLockedState* state, const double qdd[3],
                                      double torque[3]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        state == nullptr || qdd == nullptr || torque == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        const roll_locked::Vector3 result = roll_locked::inverse_dynamics(
            convert_model(*model), locked_angle, convert_terrain(*terrain),
            convert_base(*base), convert_roll_locked_state(*state),
            convert_roll_locked_vector(qdd));
        for (int joint = 0; joint < 3; ++joint) {
            torque[joint] = result[joint];
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_parameter_gradient(const TcrgContext* context, const TcrgModel* model,
                                        double locked_angle, const TcrgTerrain* terrain,
                                        const TcrgBaseState* base,
                                        const TcrgRollLockedState* initial,
                                        const double* torque, size_t num_steps, double step,
                                        int refinement, const TcrgLossSpec* loss_spec,
                                        double* loss, TcrgRollLockedState* final_state,
                                        double gradient[56]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        initial == nullptr || torque == nullptr || loss_spec == nullptr || loss == nullptr ||
        final_state == nullptr || gradient == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    if (num_steps == 0) {
        set_error("num_steps 必须大于 0");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        roll_locked::ForwardInputT input;
        input.model = convert_model(*model);
        input.locked_angle = locked_angle;
        input.terrain = convert_terrain(*terrain);
        input.initial = convert_roll_locked_state(*initial);
        const BaseStateT<double> base_state = convert_base(*base);
        std::vector<BaseStateT<double>> bases(num_steps, base_state);
        std::vector<roll_locked::Vector3> torques(num_steps);
        for (size_t k = 0; k < num_steps; ++k) {
            torques[k] = roll_locked::Vector3::from(torque[k * 3], torque[k * 3 + 1],
                                                    torque[k * 3 + 2]);
        }
        for (int joint = 0; joint < 3; ++joint) {
            input.loss.angle_weights[joint] = loss_spec->angle_weights[joint];
            input.loss.velocity_weights[joint] = loss_spec->velocity_weights[joint];
            input.loss.torque_weights[joint] = loss_spec->torque_weights[joint];
        }
        std::vector<roll_locked::Vector3> targets_angle(num_steps);
        std::vector<roll_locked::Vector3> targets_velocity(num_steps);
        if (loss_spec->target_angle != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                targets_angle[k] = roll_locked::Vector3::from(
                    loss_spec->target_angle[k * 3], loss_spec->target_angle[k * 3 + 1],
                    loss_spec->target_angle[k * 3 + 2]);
            }
            input.loss.target_angle = targets_angle.data();
        }
        if (loss_spec->target_velocity != nullptr) {
            for (size_t k = 0; k < num_steps; ++k) {
                targets_velocity[k] = roll_locked::Vector3::from(
                    loss_spec->target_velocity[k * 3], loss_spec->target_velocity[k * 3 + 1],
                    loss_spec->target_velocity[k * 3 + 2]);
            }
            input.loss.target_velocity = targets_velocity.data();
        }
        input.base = bases.data();
        input.torque = torques.data();
        input.num_steps = num_steps;
        input.spec.step = step;
        input.spec.refinement = refinement;
        roll_locked::ParameterGradientOutputT output;
        roll_locked::simulate_and_parameter_gradient(input, output);
        *loss = output.loss;
        store_roll_locked_state(output.final_state, final_state);
        for (int index = 0; index < 56; ++index) {
            gradient[index] = output.gradient[index];
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_inertial_basis(const TcrgContext* context, const TcrgModel* model,
                                    double locked_angle, const TcrgTerrain* terrain,
                                    const TcrgBaseState* base,
                                    const TcrgRollLockedState* state, const double qdd[3],
                                    double basis[44][3]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        state == nullptr || qdd == nullptr || basis == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        const roll_locked::StateT state_value = convert_roll_locked_state(*state);
        const roll_locked::Vector3 acceleration = convert_roll_locked_vector(qdd);
        math::Matrix<double, roll_locked::kInertialBasisCount, 3> values;
        roll_locked::inertial_basis(convert_model(*model), locked_angle,
                                    convert_terrain(*terrain), convert_base(*base),
                                    state_value, acceleration, values);
        for (int parameter = 0; parameter < roll_locked::kInertialBasisCount; ++parameter) {
            for (int joint = 0; joint < 3; ++joint) {
                basis[parameter][joint] = values(parameter, joint);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

TcrgMpc* tcrg_mpc_create(const TcrgModel* model, const TcrgMpcConfig* config,
                         int thread_count) {
    if (model == nullptr || config == nullptr) {
        set_error("参数为空指针");
        return nullptr;
    }
    try {
        return new TcrgMpc(*model, *config, thread_count < 1 ? 1 : thread_count);
    } catch (const std::exception& error) {
        set_error(error.what());
        return nullptr;
    }
}

void tcrg_mpc_destroy(TcrgMpc* solver) { delete solver; }

void tcrg_mpc_reset(TcrgMpc* solver) {
    if (solver != nullptr) {
        solver->solver.reset();
    }
}

int tcrg_mpc_solve(TcrgMpc* solver, const TcrgTerrain* terrain, const TcrgBaseState* base,
                   const TcrgState* initial, const double* target_angle,
                   const double* target_velocity, double torque[4], TcrgMpcInfo* info) {
    if (solver == nullptr || terrain == nullptr || base == nullptr || initial == nullptr ||
        target_angle == nullptr || torque == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        const std::size_t count = solver->solver.config().horizon;
        std::vector<math::Vector<double, 4>> targets(count);
        std::vector<math::Vector<double, 4>> velocities;
        for (std::size_t k = 0; k < count; ++k) {
            for (int i = 0; i < 4; ++i) {
                targets[k][i] = target_angle[k * 4 + static_cast<std::size_t>(i)];
            }
        }
        const math::Vector<double, 4>* velocity_targets = nullptr;
        if (target_velocity != nullptr) {
            velocities.resize(count);
            for (std::size_t k = 0; k < count; ++k) {
                for (int i = 0; i < 4; ++i) {
                    velocities[k][i] = target_velocity[k * 4 + static_cast<std::size_t>(i)];
                }
            }
            velocity_targets = velocities.data();
        }
        mpc::InfoT<double> result;
        const math::Vector<double, 4> command = solver->solver.solve(
            convert_state(*initial), convert_terrain(*terrain), convert_base(*base),
            targets.data(), velocity_targets, &result);
        for (int i = 0; i < 4; ++i) {
            torque[i] = command[i];
        }
        if (info != nullptr) {
            info->loss = result.loss;
            info->iterations = result.iterations;
            info->evaluations = result.evaluations;
            info->converged = result.converged ? 1 : 0;
            info->projected_gradient = result.projected_gradient;
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

TcrgRollLockedMpc* tcrg_roll_locked_mpc_create(const TcrgModel* model,
                                               const TcrgRollLockedMpcConfig* config) {
    if (model == nullptr || config == nullptr) {
        set_error("参数为空指针");
        return nullptr;
    }
    try {
        return new TcrgRollLockedMpc(*model, *config);
    } catch (const std::exception& error) {
        set_error(error.what());
        return nullptr;
    }
}

void tcrg_roll_locked_mpc_destroy(TcrgRollLockedMpc* solver) { delete solver; }

void tcrg_roll_locked_mpc_reset(TcrgRollLockedMpc* solver) {
    if (solver != nullptr) {
        solver->solver.reset();
    }
}

int tcrg_roll_locked_mpc_solve_offset(TcrgRollLockedMpc* solver, const TcrgTerrain* terrain,
                                      const TcrgBaseState* base,
                                      const TcrgRollLockedState* initial,
                                      const double* target_angle,
                                      const double* target_velocity,
                                      const double* torque_offset, double torque[3],
                                      TcrgMpcInfo* info) {
    if (solver == nullptr || terrain == nullptr || base == nullptr || initial == nullptr ||
        target_angle == nullptr || torque == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        const std::size_t count = solver->solver.config().horizon;
        std::vector<roll_locked::Vector3> targets(count);
        std::vector<roll_locked::Vector3> velocities;
        for (std::size_t k = 0; k < count; ++k) {
            for (int i = 0; i < 3; ++i) {
                targets[k][i] = target_angle[k * 3 + static_cast<std::size_t>(i)];
            }
        }
        const roll_locked::Vector3* velocity_targets = nullptr;
        if (target_velocity != nullptr) {
            velocities.resize(count);
            for (std::size_t k = 0; k < count; ++k) {
                for (int i = 0; i < 3; ++i) {
                    velocities[k][i] = target_velocity[k * 3 + static_cast<std::size_t>(i)];
                }
            }
            velocity_targets = velocities.data();
        }
        roll_locked::Vector3 offset = roll_locked::Vector3::zero();
        const roll_locked::Vector3* offset_pointer = nullptr;
        if (torque_offset != nullptr) {
            offset = roll_locked::Vector3::from(torque_offset[0], torque_offset[1],
                                                torque_offset[2]);
            offset_pointer = &offset;
        }
        mpc::InfoT<double> result;
        const roll_locked::Vector3 command = solver->solver.solve(
            convert_roll_locked_state(*initial), convert_terrain(*terrain), convert_base(*base),
            targets.data(), velocity_targets, offset_pointer, &result);
        for (int i = 0; i < 3; ++i) {
            torque[i] = command[i];
        }
        if (info != nullptr) {
            info->loss = result.loss;
            info->iterations = result.iterations;
            info->evaluations = result.evaluations;
            info->converged = result.converged ? 1 : 0;
            info->projected_gradient = result.projected_gradient;
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

int tcrg_roll_locked_mpc_solve(TcrgRollLockedMpc* solver, const TcrgTerrain* terrain,
                               const TcrgBaseState* base,
                               const TcrgRollLockedState* initial,
                               const double* target_angle, const double* target_velocity,
                               double torque[3], TcrgMpcInfo* info) {
    return tcrg_roll_locked_mpc_solve_offset(solver, terrain, base, initial, target_angle,
                                            target_velocity, nullptr, torque, info);
}

int tcrg_roll_locked_mpc_solution(const TcrgRollLockedMpc* solver, double* torque) {
    if (solver == nullptr || torque == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    const std::vector<tcrg::gimbal_dynamics::roll_locked::Vector3>& solution =
        solver->solver.solution();
    for (std::size_t k = 0; k < solution.size(); ++k) {
        for (int i = 0; i < 3; ++i) {
            torque[k * 3 + static_cast<std::size_t>(i)] = solution[k][i];
        }
    }
    return 0;
}

int tcrg_roll_locked_mpc_set_previous_torque(TcrgRollLockedMpc* solver, const double torque[3]) {
    if (solver == nullptr || torque == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(torque[i])) {
            set_error("初始力矩包含非有限值");
            return 1;
        }
    }
    solver->solver.set_previous_torque(
        tcrg::gimbal_dynamics::roll_locked::Vector3::from(torque[0], torque[1], torque[2]));
    return 0;
}

int tcrg_inertial_basis(const TcrgContext* context, const TcrgModel* model,
                        const TcrgTerrain* terrain, const TcrgBaseState* base,
                        const TcrgState* state, const double qdd[4], double basis[44][4]) {
    if (context == nullptr || model == nullptr || terrain == nullptr || base == nullptr ||
        state == nullptr || qdd == nullptr || basis == nullptr) {
        set_error("参数为空指针");
        return 1;
    }
    try {
        using namespace tcrg::gimbal_dynamics;
        using namespace tcrg::gimbal_dynamics::detail;
        const ScalarModelParameters<double> template_model =
            convert_model<double>(convert_model(*model));
        const ScalarTerrain<double> scalar_terrain =
            convert_terrain<double>(convert_terrain(*terrain));
        const BaseStateT<double> base_state = convert_base(*base);
        const simulation::StateT<double> state_value = convert_state(*state);
        Vector4<double> q;
        Vector4<double> qdot;
        Vector4<double> qdd_value;
        for (int i = 0; i < 4; ++i) {
            q[i] = state_value.angle[i];
            qdot[i] = state_value.velocity[i];
            qdd_value[i] = qdd[i];
        }
        const auto torque_of = [&](const ScalarModelParameters<double>& candidate) {
            // 链的质心位置依赖候选模型的质心，每个候选都必须重新求值
            const Chain<double> chain = evaluate_chain(candidate, scalar_terrain, base_state, q);
            MassInternals<double> internals;
            const Matrix4<double> mass = evaluate_mass_matrix(candidate, chain, &internals);
            const Vector4<double> bias = evaluate_bias(
                candidate, chain, base_state, qdot,
                static_cast<BiasInternals<double>*>(nullptr), &internals);
            Vector4<double> result = bias;
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    result[r] += mass(r, c) * qdd_value[c];
                }
                result[r] += candidate.damping[r] * qdot[r];
            }
            return result;
        };
        ScalarModelParameters<double> zero;
        zero.joint_offsets = template_model.joint_offsets;
        zero.gravity = template_model.gravity;
        for (int body = 0; body < 4; ++body) {
            ScalarModelParameters<double> mass_model = zero;
            mass_model.bodies[body].mass = 1.0;
            const Vector4<double> mass_torque = torque_of(mass_model);
            for (int joint = 0; joint < 4; ++joint) {
                basis[body * 10][joint] = mass_torque[joint];
            }
            for (int axis = 0; axis < 3; ++axis) {
                ScalarModelParameters<double> shifted = zero;
                shifted.bodies[body].mass = 1.0;
                shifted.bodies[body].com = Vector3<double>::zero();
                shifted.bodies[body].com[axis] = 1.0;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        shifted.bodies[body].inertia(r, c) =
                            shifted.bodies[body].com[r] * shifted.bodies[body].com[c] -
                            (r == c ? 1.0 : 0.0);
                    }
                }
                const Vector4<double> value = torque_of(shifted);
                for (int joint = 0; joint < 4; ++joint) {
                    basis[body * 10 + 1 + axis][joint] =
                        value[joint] - mass_torque[joint];
                }
            }
            const int positions[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
            for (int slot = 0; slot < 6; ++slot) {
                ScalarModelParameters<double> inertia_model = zero;
                inertia_model.bodies[body].inertia(positions[slot][0], positions[slot][1]) = 1.0;
                inertia_model.bodies[body].inertia(positions[slot][1], positions[slot][0]) = 1.0;
                const Vector4<double> value = torque_of(inertia_model);
                for (int joint = 0; joint < 4; ++joint) {
                    basis[body * 10 + 4 + slot][joint] = value[joint];
                }
            }
        }
        for (int joint = 0; joint < 4; ++joint) {
            for (int row = 0; row < 4; ++row) {
                basis[40 + joint][row] = (row == joint) ? qdot[joint] : 0.0;
            }
        }
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return 2;
    }
}

const char* tcrg_last_error(void) { return g_last_error.c_str(); }

}  // extern "C"
