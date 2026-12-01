// C 接口冒烟校验：锁定 roll 轴三自由度模型的参数、前向仿真、控制量梯度、
// 参数灵敏度、惯性基与错误返回。
#include <math.h>
#include <stdio.h>

#include "gimbal_dynamics/c_api.h"

static int finite_vector(const double* values, int count) {
    for (int i = 0; i < count; ++i) {
        if (!isfinite(values[i])) {
            return 0;
        }
    }
    return 1;
}

static void fill_model(TcrgModel* model) {
    const double masses[4] = {4.808020281, 0.200507029, 0.291080894, 0.700391795};
    const double com[4][3] = {
        {0.0, -0.050450, 0.060000},
        {0.0, -0.016802414, 0.014380483},
        {-0.012253076, -0.000151758, 0.072121603},
        {0.000003764, 0.092850351, -0.007125478},
    };
    const double inertia[4][6] = {
        {0.020383018, 0.042323454, 0.051167076, 0.0, 0.0, 0.0},
        {0.000174341, 0.000148724, 0.000129367, 0.0, 0.0, -0.000000753},
        {0.000544490, 0.000669084, 0.000187878, 0.000001533, 0.000023834, 0.000000874},
        {0.002783140, 0.000824962, 0.002335965, 0.000000482, 0.000000638, 0.000367505},
    };
    const double offsets[4][3] = {
        {0.0, 0.0, 0.1150},
        {0.0, 0.0900, 0.0390},
        {0.0, 0.0, 0.0521},
        {0.0, 0.0, 0.1579},
    };
    for (int body = 0; body < 4; ++body) {
        model->mass[body] = masses[body];
        for (int component = 0; component < 3; ++component) {
            model->com[body][component] = com[body][component];
            model->joint_offsets[body][component] = offsets[body][component];
        }
        for (int component = 0; component < 6; ++component) {
            model->inertia[body][component] = inertia[body][component];
        }
        model->damping[body] = 0.01;
    }
    model->gravity = 9.81;
}

static double model_parameter_value(const TcrgModel* model, int index) {
    if (index < 40) {
        const int body = index / 10;
        const int slot = index % 10;
        if (slot == 0) {
            return model->mass[body];
        }
        if (slot <= 3) {
            return model->com[body][slot - 1];
        }
        return model->inertia[body][slot - 4];
    }
    if (index < 52) {
        const int local = index - 40;
        return model->joint_offsets[local / 3][local % 3];
    }
    return model->damping[index - 52];
}

static void perturb_model(TcrgModel* model, int index, double delta) {
    if (index < 40) {
        const int body = index / 10;
        const int slot = index % 10;
        if (slot == 0) {
            model->mass[body] += delta;
        } else if (slot <= 3) {
            model->com[body][slot - 1] += delta;
        } else {
            model->inertia[body][slot - 4] += delta;
        }
    } else if (index < 52) {
        const int local = index - 40;
        model->joint_offsets[local / 3][local % 3] += delta;
    } else {
        model->damping[index - 52] += delta;
    }
}

static void spatial_parameters(const TcrgModel* model, double values[44]) {
    for (int body = 0; body < 4; ++body) {
        const int base = 10 * body;
        const double mass = model->mass[body];
        const double com[3] = {model->com[body][0], model->com[body][1], model->com[body][2]};
        const double* components = model->inertia[body];
        const double inertia[3][3] = {
            {components[0], components[3], components[4]},
            {components[3], components[1], components[5]},
            {components[4], components[5], components[2]},
        };
        const double squared = com[0] * com[0] + com[1] * com[1] + com[2] * com[2];
        values[base] = mass;
        for (int component = 0; component < 3; ++component) {
            values[base + 1 + component] = mass * com[component];
        }
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                const double value =
                    inertia[row][column] +
                    mass * ((row == column ? squared : 0.0) - com[row] * com[column]);
                if (row == column) {
                    values[base + 4 + row] = value;
                } else if (row < column) {
                    const int slot = row == 0 ? (column == 1 ? 7 : 8) : 9;
                    values[base + slot] = value;
                }
            }
        }
    }
    for (int joint = 0; joint < 4; ++joint) {
        values[40 + joint] = model->damping[joint];
    }
}

static int check_parameter_gradient(TcrgContext* context, const TcrgModel* model,
                                    double locked_angle, const TcrgTerrain* terrain,
                                    const TcrgBaseState* base, const TcrgRollLockedState* initial,
                                    const double* torques, size_t steps,
                                    const double* targets_angle, double gradient[56]) {
    TcrgLossSpec loss_spec;
    for (int joint = 0; joint < 3; ++joint) {
        loss_spec.angle_weights[joint] = 1.0;
        loss_spec.velocity_weights[joint] = 0.1;
        loss_spec.torque_weights[joint] = 0.01;
    }
    loss_spec.target_angle = targets_angle;
    loss_spec.target_velocity = NULL;
    TcrgRollLockedState state;
    double loss_value = 0.0;
    if (tcrg_roll_locked_parameter_gradient(context, model, locked_angle, terrain, base, initial,
                                            torques, steps, 0.01, 2, &loss_spec, &loss_value,
                                            &state, gradient) != 0) {
        printf("参数梯度失败：%s\n", tcrg_last_error());
        return 0;
    }
    if (!isfinite(loss_value) || !finite_vector(gradient, 56)) {
        printf("参数梯度包含非有限值\n");
        return 0;
    }

    double scale = 1.0;
    for (int index = 0; index < 56; ++index) {
        const double magnitude = fabs(gradient[index]);
        if (magnitude > scale) {
            scale = magnitude;
        }
    }
    double max_error = 0.0;
    for (int index = 0; index < 56; ++index) {
        const double epsilon = 1e-6 * (1.0 + fabs(model_parameter_value(model, index)));
        TcrgModel plus = *model;
        TcrgModel minus = *model;
        perturb_model(&plus, index, epsilon);
        perturb_model(&minus, index, -epsilon);
        double plus_loss = 0.0;
        double minus_loss = 0.0;
        double unused[56];
        TcrgRollLockedState unused_state;
        if (tcrg_roll_locked_parameter_gradient(context, &plus, locked_angle, terrain, base,
                                                initial, torques, steps, 0.01, 2, &loss_spec,
                                                &plus_loss, &unused_state, unused) != 0) {
            printf("正扰动参数梯度失败：%s\n", tcrg_last_error());
            return 0;
        }
        if (tcrg_roll_locked_parameter_gradient(context, &minus, locked_angle, terrain, base,
                                                initial, torques, steps, 0.01, 2, &loss_spec,
                                                &minus_loss, &unused_state, unused) != 0) {
            printf("负扰动参数梯度失败：%s\n", tcrg_last_error());
            return 0;
        }
        const double numeric = (plus_loss - minus_loss) / (2.0 * epsilon);
        if (fabs(numeric - gradient[index]) / scale > max_error) {
            max_error = fabs(numeric - gradient[index]) / scale;
        }
    }
    printf("C 接口参数梯度与中心差分最大相对偏差 = %.3e\n", max_error);
    return max_error < 1e-4;
}

static int check_inertial_basis(TcrgContext* context, const TcrgModel* model,
                                double locked_angle, const TcrgTerrain* terrain,
                                const TcrgBaseState* base) {
    TcrgRollLockedState state = {{0.2, -0.1, 0.15}, {0.3, -0.2, 0.1}};
    const double acceleration[3] = {0.5, -0.3, 0.2};
    TcrgModel second = *model;
    for (int body = 0; body < 4; ++body) {
        second.mass[body] *= (body % 2 == 0) ? 1.06 : 0.95;
        for (int component = 0; component < 6; ++component) {
            second.inertia[body][component] *= 1.04;
        }
        for (int component = 0; component < 3; ++component) {
            second.com[body][component] += 0.001 * (double)(component - 1);
        }
    }
    double first_torque[3];
    double second_torque[3];
    double basis[44][3];
    if (tcrg_roll_locked_inverse_dynamics(context, model, locked_angle, terrain, base, &state,
                                          acceleration, first_torque) != 0) {
        printf("逆动力学失败：%s\n", tcrg_last_error());
        return 0;
    }
    if (tcrg_roll_locked_inverse_dynamics(context, &second, locked_angle, terrain, base, &state,
                                          acceleration, second_torque) != 0) {
        printf("扰动模型逆动力学失败：%s\n", tcrg_last_error());
        return 0;
    }
    if (tcrg_roll_locked_inertial_basis(context, model, locked_angle, terrain, base, &state,
                                        acceleration, basis) != 0) {
        printf("惯性基失败：%s\n", tcrg_last_error());
        return 0;
    }
    double first_values[44];
    double second_values[44];
    spatial_parameters(model, first_values);
    spatial_parameters(&second, second_values);
    double max_error = 0.0;
    for (int row = 0; row < 3; ++row) {
        double predicted = 0.0;
        for (int parameter = 0; parameter < 44; ++parameter) {
            predicted += (second_values[parameter] - first_values[parameter]) *
                         basis[parameter][row];
        }
        const double actual = second_torque[row] - first_torque[row];
        const double error = fabs(predicted - actual) / (1.0 + fabs(actual));
        if (error > max_error) {
            max_error = error;
        }
    }
    printf("C 接口惯性基线性一致性最大相对偏差 = %.3e\n", max_error);
    return max_error < 1e-10;
}

int main(void) {
    TcrgContext* context = tcrg_context_create(1);
    if (context == NULL) {
        printf("上下文创建失败：%s\n", tcrg_last_error());
        return 1;
    }
    TcrgModel model;
    fill_model(&model);
    const TcrgTerrain terrain = {0.05, 0.7};
    const TcrgBaseState base = {{0.1, 0.2, 0.0}, 0.3, 0.5, 0.2};
    const TcrgRollLockedState initial = {{0.1, 0.2, 0.3}, {0.0, 0.0, 0.0}};
    const double locked_angle = 0.4;

    TcrgRollLockedModel parameters;
    if (tcrg_roll_locked_parameters(context, &model, locked_angle, &parameters) != 0) {
        printf("合并参数失败：%s\n", tcrg_last_error());
        tcrg_context_destroy(context);
        return 1;
    }
    const double expected_mass = model.mass[0] + model.mass[1];
    if (fabs(parameters.mass[0] - expected_mass) > 1e-12) {
        printf("合并质量不正确\n");
        tcrg_context_destroy(context);
        return 1;
    }

    const double torque[3] = {0.1, 0.2, 0.3};
    TcrgRollLockedState next;
    if (tcrg_roll_locked_forward_step(context, &model, locked_angle, &terrain, &base, &initial,
                                      torque, 0.01, 2, &next) != 0) {
        printf("单步前向失败：%s\n", tcrg_last_error());
        tcrg_context_destroy(context);
        return 1;
    }
    if (!finite_vector(next.angle, 3) || !finite_vector(next.velocity, 3)) {
        printf("单步状态包含非有限值\n");
        tcrg_context_destroy(context);
        return 1;
    }

    const size_t steps = 5;
    double torques[15];
    double targets_angle[15];
    double targets_velocity[15];
    for (size_t k = 0; k < steps; ++k) {
        for (int joint = 0; joint < 3; ++joint) {
            torques[k * 3 + joint] = 0.1 * (double)(joint + 1) - 0.05 * (double)k;
            targets_angle[k * 3 + joint] = 0.01 * (double)(k + joint);
            targets_velocity[k * 3 + joint] = 0.02 * (double)(joint - 1);
        }
    }
    TcrgRollLockedState final_state;
    if (tcrg_roll_locked_forward_simulate(context, &model, locked_angle, &terrain, &base,
                                          &initial, torques, steps, 0.01, 2,
                                          &final_state) != 0) {
        printf("前向仿真失败：%s\n", tcrg_last_error());
        tcrg_context_destroy(context);
        return 1;
    }
    if (!finite_vector(final_state.angle, 3) || !finite_vector(final_state.velocity, 3)) {
        printf("仿真末状态包含非有限值\n");
        tcrg_context_destroy(context);
        return 1;
    }

    TcrgRollLockedControlLoss loss_spec;
    for (int joint = 0; joint < 3; ++joint) {
        loss_spec.angle_weights[joint] = 1.0 + 0.5 * (double)joint;
        loss_spec.velocity_weights[joint] = 0.3 + 0.1 * (double)joint;
        loss_spec.torque_weights[joint] = 0.05;
        loss_spec.torque_rate_weights[joint] = 0.4 + 0.1 * (double)joint;
        loss_spec.limit_weights[joint] = 1.0;
        loss_spec.limit_lower[joint] = -0.2;
        loss_spec.limit_upper[joint] = 0.2;
        loss_spec.limit_margin[joint] = 0.01;
    }
    loss_spec.target_angle = targets_angle;
    loss_spec.target_velocity = targets_velocity;
    loss_spec.previous_torque = NULL;
    double loss = 0.0;
    double gradient[15];
    if (tcrg_roll_locked_control_gradient(context, &model, locked_angle, &terrain, &base,
                                          &initial, torques, steps, 0.01, 2, &loss_spec,
                                          &loss, &final_state, gradient) != 0) {
        printf("控制量梯度失败：%s\n", tcrg_last_error());
        tcrg_context_destroy(context);
        return 1;
    }
    if (!isfinite(loss) || !finite_vector(gradient, 15)) {
        printf("损失或梯度包含非有限值\n");
        tcrg_context_destroy(context);
        return 1;
    }

    double parameter_gradient[56];
    if (!check_parameter_gradient(context, &model, locked_angle, &terrain, &base, &initial,
                                  torques, steps, targets_angle, parameter_gradient)) {
        tcrg_context_destroy(context);
        return 1;
    }
    TcrgLossSpec parameter_spec;
    for (int joint = 0; joint < 3; ++joint) {
        parameter_spec.angle_weights[joint] = 1.0;
        parameter_spec.velocity_weights[joint] = 0.1;
        parameter_spec.torque_weights[joint] = 0.01;
    }
    parameter_spec.target_angle = targets_angle;
    parameter_spec.target_velocity = NULL;
    double parameter_loss = 0.0;
    if (!check_inertial_basis(context, &model, locked_angle, &terrain, &base)) {
        tcrg_context_destroy(context);
        return 1;
    }
    if (tcrg_roll_locked_parameter_gradient(NULL, &model, locked_angle, &terrain, &base,
                                            &initial, torques, steps, 0.01, 2, &parameter_spec,
                                            &parameter_loss, &final_state,
                                            parameter_gradient) != 1) {
        printf("参数梯度空上下文没有返回参数错误\n");
        tcrg_context_destroy(context);
        return 1;
    }
    if (tcrg_roll_locked_parameter_gradient(context, &model, locked_angle, &terrain, &base,
                                            &initial, torques, 0, 0.01, 2, &parameter_spec,
                                            &parameter_loss, &final_state,
                                            parameter_gradient) != 1) {
        printf("参数梯度零步数没有返回参数错误\n");
        tcrg_context_destroy(context);
        return 1;
    }
    {
        double basis[44][3];
        if (tcrg_roll_locked_inertial_basis(NULL, &model, locked_angle, &terrain, &base,
                                            &initial, torque, basis) != 1) {
            printf("惯性基空上下文没有返回参数错误\n");
            tcrg_context_destroy(context);
            return 1;
        }
    }

    if (tcrg_roll_locked_forward_step(NULL, &model, locked_angle, &terrain, &base, &initial,
                                      torque, 0.01, 2, &next) != 1) {
        printf("空上下文没有返回参数错误\n");
        tcrg_context_destroy(context);
        return 1;
    }
    if (tcrg_roll_locked_forward_simulate(context, &model, locked_angle, &terrain, &base,
                                          &initial, torques, 0, 0.01, 2, &final_state) != 1) {
        printf("零步数没有返回参数错误\n");
        tcrg_context_destroy(context);
        return 1;
    }

    tcrg_context_destroy(context);
    printf("C 接口校验通过\n");
    return 0;
}
