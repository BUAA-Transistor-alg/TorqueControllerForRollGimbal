#pragma once

// Pitch 轴独立预览控制器（生产 C++ 实现，Python 镜像见 python/visualization/pitch_controller.py）。
//
// 结构：模态增广模型 + 稳态 KF 扰动观测 + Smith 延迟补偿 + 有限时域 preview LQR +
//       重力/库仑摩擦前馈 + 条件抗粘滞积分（冻结参数默认关闭）+ 力矩/速率限幅 +
//       可选 pitch 指令 notch（冻结参数默认关闭）。
//
// 调用约定：
//   - 外部 target 模式：target_pitch 由 worker 以固定 control_dt 推进后传入，控制器内部不再按 dt 推进目标；
//   - 观测向量顺序 [大 yaw, 小 yaw, pitch]，仅使用 index 2 做控制，三轴速度用于内部 8 rad/s 保护检查；
//   - applied_pitch_history 为最近若干拍“最终实际 pitch 指令”（旧到新，末元素为上一拍值），
//     内部只使用最后 kAppliedHistoryCapacity=8 拍；KF 一步预测用 history[-1-D]，Smith 用最后 D 拍；
//     传 nullptr 时退回控制器内部输出历史（供独立测试）；
//   - 速率限制参考控制器内部上一拍输出 u_prev_（pre-notch）；applied 历史不参与速率限制；
//   - 最终输出 torque 为内部 notch/硬限幅/速率限制后的 pitch 指令；生产 worker 不再对 pitch 施加全局
//     5.5/10.7 Hz notch，只做 torque_limit 限幅并回写 applied_pitch_history；
//   - 单实例单线程使用；每拍只在栈上计算，无堆分配。

#include <array>

#include "gimbal_control/pitch_params.hpp"

namespace tcrg::pitch {

// 可选预览输入（生产默认传 nullptr，预览由 target + direction + hold 外推）。
struct PitchPreviewInput {
    // 从 t_{k+1} 起每拍一个 pitch 方向（-1..1），按 target_rate 逐拍积分到目标序列
    const double* future_directions = nullptr;
    int future_direction_count = 0;
    // 从 t_{k+1} 起的 pitch 目标序列，逐拍 clip 到 target_bounds；提供时优先于 future_directions
    const double* reference_preview = nullptr;
    int reference_preview_count = 0;
};

// 单拍输出与诊断。默认值对应保护触发路径（零力矩、不推进状态）。
struct PitchStepResult {
    // 最终 pitch 指令（内部 notch、硬限幅、速率限制后）；worker 仅做 torque_limit 限幅
    double torque = 0.0;
    // 软限位后、内部 notch/硬限幅/速率限制前的指令（原型 info.u_raw）
    double torque_raw = 0.0;
    // 内部 notch 与硬限幅后、速率限制前的指令
    double torque_limited = 0.0;
    double target = 0.0;
    bool protection = false;
    bool overspeed = false;
    bool target_moving = false;
    bool external_target = true;
    // KF/Smith 扰动估计与模态状态（Smith 后，当前 u 作用时刻）
    double d_hat = 0.0;
    double q_hat = 0.0;
    double v_hat = 0.0;
    double q_pred = 0.0;
    double v_pred = 0.0;
    double mode_delta = 0.0;
    double mode_deltadot = 0.0;
    double integral = 0.0;
    // KF 新息 [q_obs - q_pred_kf, v_obs - v_pred_kf]
    double observer_residual_q = 0.0;
    double observer_residual_v = 0.0;
    // 本拍速率限制实际使用的参考值（控制器内部上一拍输出）
    double u_prev_used = 0.0;
    double e_act = 0.0;
    // 目标预览 q_ref：t_{k+D} .. t_{k+D+N}，长度 kHorizon+1
    double preview[params::kPreviewLength] = {};
    int preview_length = 0;
    // 预测 pitch：predicted_pitch[s-1] = t_k + s*dt 的预测 pitch，s=1..kHorizon
    double predicted_pitch[params::kPredictionLength] = {};
    // 预测每步作用指令：predicted_torque[s-1] 作用于 (t_k+(s-1)dt, t_k+s*dt]
    double predicted_torque[params::kPredictionLength] = {};
    int prediction_length = 0;
};

class PitchController {
public:
    // 构造后状态等价 reset(0, 0, 0)；notch 系数按冻结参数一次配置。
    PitchController();

    // 复位：angle3/velocity3 顺序 [大 yaw, 小 yaw, pitch]；target 缺省为当前 pitch（clip 到 bounds）。
    // 清空 KF/模态状态、Smith 历史、积分、notch、保护锁存；首拍 target_moving 恒为 false。
    void reset(const double angle3[3], const double velocity3[3]);
    void reset(const double angle3[3], const double velocity3[3], double target_pitch);
    void reset(const std::array<double, 3>& angle3, const std::array<double, 3>& velocity3);
    void reset(const std::array<double, 3>& angle3, const std::array<double, 3>& velocity3,
               double target_pitch);
    void reset(double angle_pitch, double velocity_pitch);
    void reset(double angle_pitch, double velocity_pitch, double target_pitch);

    // 单拍外部 target 模式：
    //   angle3/velocity3: 3 维观测，控制使用 index 2，保护检查三轴 |v|；
    //   target_pitch: 当前 pitch 目标（clip 到 target_bounds）；
    //   direction: 当前 pitch 方向（-1..1，内部 clip）；
    //   dt: 控制周期，通常取 control_dt=0.01；
    //   applied_pitch_history/len: 旧到新，末元素为上一拍最终实际 pitch；len 可大于 8，内部取最后 8 拍；
    //   preview: 可选未来方向/目标序列；生产传 nullptr；
    //   参数非法（非有限、dt<=0、历史指针与长度不一致等）抛 std::invalid_argument。
    // 已经接管的 MPC 扰动测试可按单次调用报告超速，保留原始观测和状态更新。
    PitchStepResult step(const double angle3[3], const double velocity3[3], double target_pitch,
                         double direction, double dt,
                         const double* applied_pitch_history = nullptr,
                         int applied_pitch_history_len = 0,
                         const PitchPreviewInput* preview = nullptr,
                         bool warn_on_overspeed = false);
    PitchStepResult step(const std::array<double, 3>& angle3, const std::array<double, 3>& velocity3,
                         double target_pitch, double direction, double dt,
                         const double* applied_pitch_history = nullptr,
                         int applied_pitch_history_len = 0,
                         const PitchPreviewInput* preview = nullptr);
    // 标量观测重载：保护只检查 pitch 速度。
    PitchStepResult step(double angle_pitch, double velocity_pitch, double target_pitch,
                         double direction, double dt,
                         const double* applied_pitch_history = nullptr,
                         int applied_pitch_history_len = 0,
                         const PitchPreviewInput* preview = nullptr);

    // 调试只读状态
    double target() const { return target_; }
    double integral() const { return integral_; }
    double u_prev() const { return u_prev_; }
    bool stopped() const { return stopped_; }
    int step_count() const { return step_count_; }

private:
    struct Notch {
        double b0 = 1.0;
        double b1 = 0.0;
        double b2 = 0.0;
        double a1 = 0.0;
        double a2 = 0.0;
        double g = 1.0;
        double z0 = 0.0;
        double z1 = 0.0;

        void configure(double frequency, double q, double sample_rate, double depth_db);
        double step(double value);
        void reset();
    };

    void reset_impl(double angle_pitch, double velocity_pitch, double target_pitch);
    PitchStepResult step_impl(double q_obs, double v_obs, double peak_velocity, double target_pitch,
                              double direction, double dt, const double* applied_pitch_history,
                              int applied_pitch_history_len, const PitchPreviewInput* preview,
                              bool warn_on_overspeed = false);

    double gravity(double q) const;
    double friction(double v) const;
    double friction_feedforward(double v) const;
    void mean_derivative(const double x[5], double u, double out[5]) const;
    void predict_mean(const double x[5], double u, double dt, double out[5]) const;
    void build_preview_sequence(double target, double direction, double dt,
                                const PitchPreviewInput* preview, double* seq, int steps) const;

    double target_ = 0.0;
    double previous_target_ = 0.0;
    bool have_previous_target_ = false;
    double x_hat_[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    bool have_previous_ = false;
    double integral_ = 0.0;
    double u_prev_ = 0.0;
    double u_history_[params::kAppliedHistoryCapacity] = {};
    int u_history_len_ = 0;
    bool stopped_ = false;
    int step_count_ = 0;
    double last_preview_[params::kPreviewLength] = {};
    int last_preview_len_ = 0;
    Notch notches_[params::kNotchCount];
};

}  // namespace tcrg::pitch
