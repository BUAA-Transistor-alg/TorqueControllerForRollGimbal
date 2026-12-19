#pragma once

// 现场设备环境的 C 接口：由 vendor/BirdCamLink/ipc_client 读写现场设备控制器，
// 并把头部 IMU 与四个关节的测量反解成底盘位姿、坡面参数与角速度。
// 只使用 ipc_client 的 vis_get_all_info 与 vis_write，不使用跟踪控制部分。
//
// 返回值为 0 表示成功，非 0 表示失败，失败原因用 tcrg_device_ipc_last_error 读取。

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TcrgDevice TcrgDevice;

// 一帧现场设备观测：关节状态、实际控制力矩、底盘位姿与时间戳。
// 底盘姿态经过倾斜旋转低通滤波与 yaw 角 EKF 滤波；angle 是修改后的关节角，与滤波后的
// 底盘姿态正推出的 IMU 姿态和原始 IMU 姿态在浮点精度内一致。
typedef struct TcrgDeviceObservation {
    double angle[4];                // 修改后的大 yaw、roll、小 yaw、pitch，rad
    double velocity[4];             // rad/s
    double torque[4];               // 电控实际使用的控制力矩，N·m
    double slope_angle;             // λ，rad
    double slope_direction;         // γ，rad
    double base_yaw;                // 滤波后的 ψ，多圈连续，rad
    double base_yaw_rate;           // ψ̇，由原始测量反解，rad/s
    double base_yaw_acceleration;   // ψ̈，由原始测量反解，rad/s²，首帧为 0
    double base_acceleration[3];    // 底盘参考点线加速度，暂置为 0
    double server_time;             // 服务端快照时间戳，steady_clock 秒
    double mcu_age;                 // 读取时刻距上一次电控包的时间，s
    double imu_age;                 // 读取时刻距上一次 IMU 包的时间，s
} TcrgDeviceObservation;

// 创建现场设备句柄。shm_name 为共享内存名字（以 / 开头）；server 未启动不影响创建，
// 由 tcrg_device_ipc_update 报告。sample_timeout 为电控与 IMU 数据的最大允许延迟（秒）。
TcrgDevice* tcrg_device_ipc_create(const char* shm_name, double sample_timeout);
void tcrg_device_ipc_destroy(TcrgDevice* device);

// 清除反解的连续量状态，下一次 update 重新开始解卷绕与角加速度差分；
// 保留倾斜滤波时间常数、yaw 滤波时间常数与 roll 固定配置
void tcrg_device_ipc_reset(TcrgDevice* device);

// 设置底盘倾斜旋转低通滤波的时间常数（秒），必须为有限正值；失败返回非 0
int tcrg_device_ipc_set_tilt_time_constant(TcrgDevice* device, double seconds);

// 设置底盘 yaw 角 EKF 滤波的时间常数（秒），必须为有限正值；失败返回非 0
int tcrg_device_ipc_set_yaw_time_constant(TcrgDevice* device, double seconds);

// 开启 roll 固定模式并指定固定角度（rad），仅影响姿态估计。
int tcrg_device_ipc_set_roll_lock(TcrgDevice* device, double roll_angle);

// 关闭姿态估计中的固定角度约束。机械锁定的 roll 仍然只输出零力矩。
int tcrg_device_ipc_clear_roll_lock(TcrgDevice* device);

// 使用这台机械锁定云台的实测标定，清除旧姿态历史。默认关闭，三轴预览启用。
int tcrg_device_ipc_set_field_calibration(TcrgDevice* device, int enabled);

typedef struct TcrgMotorFeedback {
    double angle[4];
    double velocity[4];
    double last_write_time;
    double roll_command;
    int temperature[4];
    int roll_torque_mode;
    int host_control;
    int capture_active;
    double head_pitch;
    double head_roll;
    double head_pitch_rate;
} TcrgMotorFeedback;

// 读取上一次 update 对应的电机原始快照，不重复采样。
int tcrg_device_ipc_motor_feedback(TcrgDevice* device, TcrgMotorFeedback* feedback);

// 标定前的头部 IMU 欧拉角（rad）和本体陀螺角速度（rad/s），来自同一次 update。
typedef struct TcrgImuFeedback {
    double receive_time;  // CLOCK_MONOTONIC 秒
    double euler_yaw, euler_pitch, euler_roll;
    double gx, gy, gz;
} TcrgImuFeedback;
int tcrg_device_ipc_imu_feedback(const TcrgDevice* device, TcrgImuFeedback* feedback);

// 将小 yaw、pitch 交还电控保持，使用与串口服务空闲状态相同的模式。
int tcrg_device_ipc_release(TcrgDevice* device);

// 强制控制模式：跳过控制权、数据时效、roll 回显、力矩/温度/行程和独占锁检查。
// 1 开启，0 关闭。开启后 update、write_torque 仍会尝试访问设备并返回真实通信结果。
int tcrg_device_ipc_set_force_control(TcrgDevice* device, int enabled);

// 最近一次 update 是否取得了有效快照。返回 1 表示有，0 表示没有。
int tcrg_device_ipc_has_update(const TcrgDevice* device);

// 读取一帧观测并反解；服务端未就绪、数据超时或包含非有限值时返回非 0。
// 强制模式下跳过数据超时检查；非有限值仍返回非 0，供控制线程回退到最近有效状态。
int tcrg_device_ipc_update(TcrgDevice* device, TcrgDeviceObservation* observation);

// 设置拍摄控制期望值。首次成功写入前固定发送关闭值，接管后从下一次力矩写入开始生效，
// 交还时恢复关闭。返回 0 表示成功，1 表示参数错误。字段含义见 RobotController.h。
int tcrg_device_ipc_set_capture_control(TcrgDevice* device, int shutter_release, int lens_heater_enable);

// 设备未接受写入或反馈超限。参数错误和无效的计算力矩分别返回 1、2。
enum { TCRG_DEVICE_WRITE_REJECTED = 3, TCRG_DEVICE_WRITE_LIMIT = 4 };

// 写入大 yaw、roll、小 yaw、pitch 四个分量，roll 始终强制为纯力矩零输出。
// 首次写入前应先更新快照。只允许一个写入句柄，读取不受限制。
// 强制模式下跳过快照、有限值、roll 回显、力矩/温度/行程和独占锁检查，仍强制 roll 为零。
int tcrg_device_ipc_write_torque(TcrgDevice* device, const double torque[4]);

// 仅在已经成功发送首条力矩后生效。原有超速接口仍要求原始编码器处于行程内。
int tcrg_device_ipc_write_torque_warn_overspeed(TcrgDevice* device, const double torque[4], int* overspeed);

// 接管后只放宽运动读数。roll 的模式、零指令和力矩回读始终单独检查。
enum {
    TCRG_DEVICE_WARN_SPEED = 1,
    TCRG_DEVICE_WARN_SMALL_YAW = 2,
    TCRG_DEVICE_WARN_PITCH = 4,
    TCRG_DEVICE_WARN_ROLL_ANGLE = 8,
    TCRG_DEVICE_WARN_ROLL_SPEED = 16,
    TCRG_DEVICE_WARN_MOTION = TCRG_DEVICE_WARN_SPEED | TCRG_DEVICE_WARN_SMALL_YAW | TCRG_DEVICE_WARN_PITCH |
                              TCRG_DEVICE_WARN_ROLL_ANGLE | TCRG_DEVICE_WARN_ROLL_SPEED
};
int tcrg_device_ipc_write_torque_warn_motion(TcrgDevice* device, const double torque[4], int* warnings);

// 取发送前同一帧的原始读数，避免短暂的 roll 异常在下次控制采样前消失。
typedef struct TcrgDeviceWriteReview {
    int warnings;
    double roll_angle;
    double roll_speed;
} TcrgDeviceWriteReview;
int tcrg_device_ipc_write_torque_review_motion(TcrgDevice* device, const double torque[4], TcrgDeviceWriteReview* review);

// 最近一次失败的说明
const char* tcrg_device_ipc_last_error(void);

#ifdef __cplusplus
}
#endif
