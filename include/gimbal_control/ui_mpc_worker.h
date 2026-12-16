#pragma once

// 现场设备 MPC 控制工作线程的 C 接口。
// 工作线程在 C++ 内完成 100 Hz 定时、现场设备 IPC 读写、目标移动、roll 锁定一致性、
// 底盘运动输入滤波、常数输入扰动估计、三自由度 MPC、力矩限幅与完整轨迹记录；Python
// 界面只负责绘图、键盘与读取快照。控制器不含积分项与固定力矩偏置：模型失配与摩擦由
// 预测模型中的常数输入扰动状态补偿，扰动由一步预测残差观测并带泄漏项；预测模型使用
// 有效力矩 u+d，输出仍是受 TORQUE_LIMIT 约束的施加力矩 u。

#include "gimbal_dynamics/c_api.h"
#include "device_ipc/device_ipc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TcrgUiMpcWorker TcrgUiMpcWorker;

typedef struct TcrgUiMpcConfig {
    double control_dt;
    double target_rate;
    int horizon;
    int refinement;
    int max_iter;
    double tolerance;
    // 仿真默认锁定角；现场设备 worker 以首帧观测的 roll 角覆盖并开启 IPC roll 固定模式
    double lock_angle;
    double torque_limit[3];
    double target_lower[3];
    double target_upper[3];
    double limit_margin;
    double limit_weights[3];
    // 单一权重组，关节顺序大 yaw、小 yaw、pitch
    double angle_weights[3];
    double velocity_weights[3];
    double torque_weights[3];
    double torque_rate_weights[3];
    // 常数输入扰动观测器：一阶低通时间常数（秒）、各轴扰动限幅（N·m）与防漂移泄漏时间常数（秒）。
    // 静摩擦下常值扰动在静止时不可观，泄漏把扰动估计缓慢拉向 0，避免其持续累积到静摩擦边界后
    // 产生缓慢的粘滑极限环；取很大值近似关闭泄漏。
    double disturbance_time_constant;
    double disturbance_limit[3];
    // 扰动估计每拍最大变化量（N·m/拍）；用于抑制手动冲击或力矩饱和时观测器快速饱和后产生的振荡
    double disturbance_increment_limit[3];
    double disturbance_leak_time_constant;
    // 底盘 yaw 角速度与角加速度模型输入的滤波时间常数（秒）；raw 角加速度噪声可达数十 rad/s²
    double base_motion_time_constant;
    double angular_velocity_limit;
    // 结构模态陷波：现场设备脉冲模态在 pitch 轴约 5.5 Hz、小 yaw/大 yaw 轴约 10.7 Hz 出现轻阻尼振荡；
    // 每轴串联两个二阶陷波，测量端与力矩指令端可分别开关。
    int notch_enable;
    int notch_on_measurement;
    int notch_on_torque;
    double notch_freq_hz[2];
    double notch_q;
    double notch_depth_db;
    // Smith 型力矩延迟补偿：用最近写入且仍在链路中的 D 拍力矩加 d_hat 将 MPC 初始状态前向预测 D 拍
    int delay_compensation_steps;
    // pitch 轴独立预览控制器：非零时 pitch 力矩由独立控制器输出，yaw 两轴仍由三自由度 MPC 输出；
    // pitch 指令不经过三轴全局陷波，yaw 陷波保持不变
    int pitch_dedicated;
} TcrgUiMpcConfig;

typedef struct TcrgUiMpcSnapshot {
    double angle[4];
    double velocity[4];
    double target[4];
    double torque[4];
    // 当前常数输入扰动估计 d_hat 与最近一次一步预测的速度残差（观测器新息）
    double disturbance[3];
    double observer_residual[3];
    double slope_angle;
    double slope_direction;
    double base_yaw;
    double base_yaw_rate;
    double base_yaw_acceleration;
    double base_acceleration[3];
    double server_time;
    double control_time;
    double measured_dt;
    int running;
    int error;
    int solver_iterations;
    int solver_converged;
    double solver_loss;
    char message[256];
} TcrgUiMpcSnapshot;

// 创建并启动工作线程。model 在创建时复制；log_path 为空表示不记录。
TcrgUiMpcWorker* tcrg_ui_mpc_worker_create(const TcrgModel* model,
                                           const TcrgUiMpcConfig* config,
                                           const char* shm_name, double sample_timeout,
                                           const char* log_path);
void tcrg_ui_mpc_worker_destroy(TcrgUiMpcWorker* worker);

// 异步请求一次复位：目标回到当前位形，扰动估计、热启动与观测器历史清零。
int tcrg_ui_mpc_worker_reset(TcrgUiMpcWorker* worker);

// 异步设置三个关节的目标移动方向，顺序为大 yaw、小 yaw、pitch；取值为 -1、0、1。
int tcrg_ui_mpc_worker_set_inputs(TcrgUiMpcWorker* worker, const int directions[3]);

// 诊断接口：在给定秒数内给三个关节叠加外部力矩，用于复现手动扰动。
int tcrg_ui_mpc_worker_inject_torque(TcrgUiMpcWorker* worker, const double torque[3],
                                      double seconds);

// 读取最近一拍快照；不会阻塞控制线程。
int tcrg_ui_mpc_worker_snapshot(TcrgUiMpcWorker* worker, TcrgUiMpcSnapshot* snapshot);

// 工作线程当前错误文本；没有错误时为空字符串。
const char* tcrg_ui_mpc_worker_last_error(const TcrgUiMpcWorker* worker);

#ifdef __cplusplus
}
#endif
