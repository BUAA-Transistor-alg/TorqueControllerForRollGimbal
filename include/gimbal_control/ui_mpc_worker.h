#pragma once

// 现场设备预览控制工作线程。位置序列间隔 10 ms，每 5 ms 读取传感器、
// 计算三轴力矩并预测未来 20 点。roll 始终由机械机构锁定并下发纯力矩零指令。
// preview_control 关闭时使用三自由度 MPC 及其独立的权重、观测器和滤波参数。

#include "gimbal_control/limit_flags.h"
#include "gimbal_dynamics/c_api.h"
#include "device_ipc/device_ipc.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TcrgUiMpcWorker TcrgUiMpcWorker;

enum { TCRG_UI_MPC_PREVIEW_COUNT = 20, TCRG_UI_MPC_INPUT_TIMEOUT_MS = 150, TCRG_UI_MPC_MESSAGE_SIZE = 256 };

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
    // 非零时使用位置预览控制算法。
    int preview_control;
    // 成功接管后，四轴编码器运动超限、俯仰姿态及相对偏差超限仅告警。默认值 0。
    int no_exit_on_limit;
} TcrgUiMpcConfig;

// 设备异常与程序故障分开报告，退出时仍须检查 stop 的交还结果。
enum {
    TCRG_UI_MPC_ERROR_LIMIT = 2,
    TCRG_UI_MPC_ERROR_DEVICE = 3,
    TCRG_UI_MPC_ERROR_NOT_ACQUIRED = 4,
    TCRG_UI_MPC_ERROR_RELEASE = 5
};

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
    char message[TCRG_UI_MPC_MESSAGE_SIZE];
    // 有效预测点数，尚无预测时为 0。行对应未来 10、20、…、200 ms，列为大 yaw、小 yaw、pitch（rad）。
    int prediction_count;
    // 本次会话已发生的告警，位定义见 TCRG_UI_LIMIT_*。
    uint32_t limit_flags;
    double predicted_angle[TCRG_UI_MPC_PREVIEW_COUNT][3];
} TcrgUiMpcSnapshot;

// 创建并启动工作线程。model 在创建时复制；log_path 为空表示不记录。
TcrgUiMpcWorker* tcrg_ui_mpc_worker_create(const TcrgModel* model,
                                           const TcrgUiMpcConfig* config,
                                           const char* shm_name, double sample_timeout,
                                           const char* log_path);
// 等待控制结束、服务器发布交还指令和日志写完。2 表示交还失败，3 表示日志失败，4 表示控制故障。可重复调用。
int tcrg_ui_mpc_worker_stop(TcrgUiMpcWorker* worker);
void tcrg_ui_mpc_worker_destroy(TcrgUiMpcWorker* worker);

// 异步请求一次复位：清除预览，目标回到当前位形，扰动估计、热启动与观测器历史清零。
int tcrg_ui_mpc_worker_reset(TcrgUiMpcWorker* worker);

// 按大 yaw、小 yaw、pitch 设置移动方向（-1、0、1）。任一非零方向接管预览，全零保持预览。
int tcrg_ui_mpc_worker_set_inputs(TcrgUiMpcWorker* worker, const int directions[3]);
// 时间戳是按键采样时的 CLOCK_MONOTONIC 纳秒数。非零按键取消预览，过期时只接管并停止移动目标。
int tcrg_ui_mpc_worker_set_inputs_at(TcrgUiMpcWorker* worker, const int directions[3], uint64_t input_time_ns);

// 按行复制 20×3 个有限且在目标范围内的关节位置（rad），列为大 yaw、小 yaw、pitch。
// 第 1 至 20 行对应未来 10 至 200 ms。count 为 20，传入 NULL 和 0 清除预览并恢复键盘。
int tcrg_ui_mpc_worker_set_preview(TcrgUiMpcWorker* worker, const double* points, int count);
// 非零序号由调用者提供，预测与对应的目标序号在同一把锁下发布。
int tcrg_ui_mpc_worker_set_preview_id(TcrgUiMpcWorker* worker, const double* points, int count, uint64_t sequence);
// 窗口起点使用上位机 CLOCK_MONOTONIC 纳秒数，包含等待传输和等待反馈的时间。
int tcrg_ui_mpc_worker_set_preview_at(TcrgUiMpcWorker* worker, const double* points, int count,
                                      uint64_t sequence, uint64_t input_time_ns);
int tcrg_ui_mpc_worker_snapshot_id(TcrgUiMpcWorker* worker, TcrgUiMpcSnapshot* snapshot, uint64_t* sequence);

// 诊断接口：在给定秒数内给三个关节叠加外部力矩，用于复现手动扰动。
int tcrg_ui_mpc_worker_inject_torque(TcrgUiMpcWorker* worker, const double torque[3],
                                      double seconds);

// 读取最近一拍快照；不会阻塞控制线程。
int tcrg_ui_mpc_worker_snapshot(TcrgUiMpcWorker* worker, TcrgUiMpcSnapshot* snapshot);

// 当前线程最近一次创建失败的分类。1 表示程序或配置错误。
int tcrg_ui_mpc_worker_create_error(void);

// 工作线程当前错误文本；没有错误时为空字符串。
const char* tcrg_ui_mpc_worker_last_error(const TcrgUiMpcWorker* worker);

#ifdef __cplusplus
}
#endif
