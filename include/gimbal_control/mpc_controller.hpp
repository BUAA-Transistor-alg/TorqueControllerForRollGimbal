#pragma once

#include "gimbal_control/limit_flags.h"
#include "gimbal_control/trajectory.hpp"
#include "serial_comm/SerialCommTypes.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tcrg::control {

struct MpcFeedback {
    struct Mcu {
        double receive_time{};  // CLOCK_MONOTONIC 秒
        // 原始反馈顺序为大 yaw、roll、小 yaw、pitch，单位依次为 rad、rad/s、N·m、℃。
        std::array<double, 4> angle{}, velocity{}, torque{};
        std::array<int, 4> temperature{};
        bool roll_torque_mode{};
        double roll_command{};
    } mcu;
    struct Imu {
        double receive_time{};  // CLOCK_MONOTONIC 秒
        double euler_yaw{}, euler_pitch{}, euler_roll{};  // ZXY，rad
        double gx{}, gy{}, gz{};  // 头部本体坐标，rad/s
    } imu;
    double server_time{};
    // 本次控制采样或只读更新取得的完整 vis_get_all_info 快照，按值保存。
    bcl::serial_comm::AllInfo all_info{};
};

// 一帧底盘滤波链的完整数据。PoseTracker 输出 yaw EKF 和倾斜滤波结果，
// BaseYawMotion 再对 EKF yaw 求滤波角速度和角加速度；MPC 使用的是 base_yaw、
// base_yaw_rate、base_yaw_acceleration、slope_angle、slope_direction。
struct MpcChassisFilter {
    bool valid{};                    // 本帧使用的设备观测是否有效；仿真为 false
    double server_time{};            // 观测服务端时间戳，CLOCK_MONOTONIC 秒
    double mcu_age{}, imu_age{};     // 观测时刻距电控、IMU 接收时间，秒
    double base_yaw{};               // PoseTracker yaw EKF 输出，MPC 使用的底盘对地 yaw，多圈连续，rad
    double slope_angle{}, slope_direction{};  // PoseTracker 倾斜滤波后的坡角、坡向，rad
    // PoseTracker absorb_angles 解出的四轴吸收关节角，顺序为大 yaw、roll、小 yaw、pitch。
    // 它把滤波后底盘姿态与头部 IMU 之间的残差吸收进关节角；roll 锁定时 roll 保持锁定角。
    // MPC 的大 yaw、小 yaw 状态取原始电机角度，pitch 状态取该吸收角，其余用于姿态反解。
    std::array<double, 4> absorbed_angle{};
    double raw_base_yaw_rate{};      // PoseTracker 原始反解的底盘 yaw 角速度，rad/s，MPC 不使用
    double raw_base_yaw_acceleration{};  // PoseTracker 原始差分 yaw 角加速度，rad/s²，MPC 不使用
    std::array<double, 3> base_acceleration{};  // 底盘参考点线加速度，当前固定为 0，m/s²
    double base_yaw_rate{};          // BaseYawMotion 滤波后的底盘 yaw 角速度，MPC 使用，rad/s
    double base_yaw_acceleration{};  // BaseYawMotion 滤波并限幅后的 yaw 角加速度，MPC 使用，rad/s²
    double base_yaw_acceleration_unclamped{};  // BaseYawMotion 限幅前的 yaw 角加速度，rad/s²
    double yaw_filter_time_constant{.2};     // PoseTracker yaw EKF 时间常数，s
    double tilt_filter_time_constant{1.};    // PoseTracker 倾斜滤波时间常数，s
    double base_motion_time_constant{.03};   // BaseYawMotion 滤波时间常数，s
};

struct MpcSolution {
    std::uint64_t frame_id{};       // 已完成的解算帧，从 1 开始
    std::uint64_t sequence_id{};    // 0 表示保持启动位置
    std::uint64_t offset_ticks{};   // 序列起点到当前帧的 5 ms 步数，末点保持时停止递增
    std::uint64_t completed_ns{};   // CLOCK_MONOTONIC 纳秒
    double server_time{};           // 本次控制使用的反馈时间，仿真为 0
    Axes angle{}, velocity{}, torque{};  // 解算使用的关节状态及本次指令，三轴顺序
    // 底盘反解量：世界系方位角按 psi_b = base_yaw + 大 yaw 关节角定义。
    double base_yaw{};              // ψ，多圈连续，rad
    double base_yaw_rate{};         // 底盘世界系 yaw 角速度，rad/s
    double base_yaw_acceleration{}; // 底盘世界系 yaw 角加速度，rad/s²
    double slope_angle{}, slope_direction{};  // 坡角、坡向，rad
    double world_big_yaw{};         // 当前大 yaw 世界系方位角，rad
    double world_big_yaw_rate{};    // 当前大 yaw 世界系角速度，rad/s
    Samples control_targets{};      // 实际控制输入（关节系），未来 5、10、…、200 ms
    Trajectory target_window{};     // 与预测同一组时刻的关节系目标，未来 10、20、…、200 ms
    Trajectory predicted_angle{};
    std::uint32_t limit_flags{};    // 本帧告警，位定义见 TCRG_UI_LIMIT_*
    MpcChassisFilter chassis{};     // 本帧底盘滤波链的完整数据
};

enum class MpcState { Idle, Starting, Active, Releasing, ReadOnly, Stopped, Failed };
enum class Handover { NotAcquired, InControl, Confirmed, Unconfirmed };

struct MpcSnapshot {
    MpcState state = MpcState::Idle;
    Handover handover = Handover::NotAcquired;
    bool simulated = false;
    double frequency_hz{};  // 最近至多 200 个完整解算间隔，首帧及停止后为 0
    std::uint32_t limits_seen{};  // 本次运行累计的运动告警
    std::optional<MpcFeedback> feedback;  // 只读期间继续刷新，失联或仿真时为空
    std::optional<MpcSolution> solution;  // 最近一次完整解算，首帧之前为空
    std::string message;
};

namespace detail { class MpcSession; }

// 每个对象只启动一次。提交、读取和停止可并发。析构前应结束其他调用方的访问。
class MpcController {
public:
    MpcController();
    ~MpcController();
    MpcController(const MpcController&) = delete;
    MpcController& operator=(const MpcController&) = delete;

    // start 启动强制控制线程。不检查控制权、数据时效、roll 回显、温度、行程和力矩限幅；
    // 设备缺失或反馈异常时保持运行并继续尝试写入，roll 指令力矩始终为零。
    // 控制权不阻止控制：gimbal_controllable != 2 时大 yaw 每拍保持当前实际对地角，
    // 小 yaw、pitch 保持当前实际关节角；切换回 2 后 1 s 内每拍以当前实际保持值为起点，
    // 按单调时间线性插值到控制目标，大 yaw 在对地角上插值，小 yaw、pitch 在关节角上插值。
    void start(std::string device = "/bcl_serial_comm");
    void start_simulation(Axes initial = {});  // 三轴前向动力学，不访问设备；底盘静止，base_yaw 为零

    // 每行一个大 yaw 世界系方位角与本车小 yaw、pitch 关节角（rad），点间隔 10 ms。
    // 大 yaw 目标按 psi_b = base_yaw + 大 yaw 关节角换算为关节目标；三轴均可传任意值。
    // 下次取目标时从首点开始。可在启动前提交。成功返回新序号，停止接收时返回 0，
    // 空序列抛出 invalid_argument。
    std::uint64_t set_targets(std::vector<Axes> points);
    // 每轴至少一个点。较短的轴独立保持末点。
    std::uint64_t set_targets(const std::vector<double>& big_yaw,
                              const std::vector<double>& small_yaw,
                              const std::vector<double>& pitch);

    // 拍摄控制输入：快门释放与镜头加热。字段含义见 RobotController.h。
    // 拍摄通道是否空闲不再阻止接管；接管后从下一次力矩写入开始生效，停止时恢复关闭。
    // 仿真中只保存期望值，不访问设备。
    void set_capture_control(bool shutter_release, bool lens_heater_enable);

    MpcSnapshot latest() const;  // 立即复制最近一次发布的数据
    MpcSnapshot stop();          // 请求交还并等待线程结束，可重复调用

private:
    std::unique_ptr<detail::MpcSession> session_;
};

}  // namespace tcrg::control
