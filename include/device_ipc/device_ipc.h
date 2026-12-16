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

// 开启 roll 固定模式并指定固定角度（rad）：该关节角不参与一致性吸收，输出等于指定值；
// 之后 tcrg_device_ipc_write_torque 把 roll 力矩分量置零，直到关闭该模式
int tcrg_device_ipc_set_roll_lock(TcrgDevice* device, double roll_angle);

// 关闭 roll 固定模式，恢复 roll 力矩分量写入
int tcrg_device_ipc_clear_roll_lock(TcrgDevice* device);

// 读取一帧观测并反解；服务端未就绪、数据超时或包含非有限值时返回非 0
int tcrg_device_ipc_update(TcrgDevice* device, TcrgDeviceObservation* observation);

// 写入四个轴的纯力矩控制；roll 固定模式下 roll 分量被置零；其余字段回写最近一次读到的快照值
int tcrg_device_ipc_write_torque(TcrgDevice* device, const double torque[4]);

// 最近一次失败的说明
const char* tcrg_device_ipc_last_error(void);

#ifdef __cplusplus
}
#endif
