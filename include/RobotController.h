#pragma once

// tcrg::control::RobotController —— 对外的三轴云台控制接口。
//
// 本接口以 MpcController 为控制内核（大 yaw 世界系方位角、小 yaw 与 pitch 关节角序列，
// roll 机械锁定），并按旧工程 /home/huhu233/rm2027/TorqueController 的 tcs::RobotController
// 形式，补充“三轴目标之外的其他控制量”输入与按来源分组的状态读取。
//
// 一、旧 tcs::RobotController 输入在本接口中的对应（原含义）
//   auto_aim_enable（原含义：自瞄总开关，与电控手动开关相与）
//       当前 BirdCamLink 协议没有主机下发位；电控侧开关作为 State::mcu.tracking_switch
//       （原 auto_aim_switch，电控自瞄开关）只读返回。
//   yaw_torque_only_mode（原含义：yaw 轴仅力矩模式，true = 仅力矩，false = 力矩 + 位置/速度内环）
//       当前大 yaw、小 yaw 由本控制器直接输出纯力矩，控制期间恒为仅力矩模式。
//   target_yaw、pitch_target_angle（原含义：yaw、pitch 目标角）
//       大 yaw 目标对应 set_targets() 的世界系方位角 psi_b = base_yaw + 大 yaw 关节角；
//       pitch 目标对应 pitch 关节角序列。本接口同时支持小 yaw 关节目标。
//   fire（原含义：火控/开火）
//       对应 CaptureControl::shutter_release（协议 capture_control.shutter_release，快门释放）。
//   integral_enable（原含义：yaw 力矩积分补偿开关）
//       当前预览控制器的内部积分始终参与控制，没有外部开关。
//   frame_id、plan_id（原含义：原始图像编号、预测计划编号，供控制记录关联）
//       当前目标序列以 MpcSolution::sequence_id 标识，解算帧以 frame_id 标识；协议未携带
//       原始图像编号与计划编号。
//
// 二、当前 BirdCamLink 协议脱敏字段的原含义（状态与输入中使用这些字段）
//   capture_control.shutter_release              原 fire（火控/开火）
//   capture_control.lens_heater_enable           原 friction_wheel_enable（摩擦轮开关）
//   platform_drive.fold_control                  原 deform_control（变形控制：1 倒下 / 2 起立）
//   platform_drive.chassis_controllable          原底盘控制权（1 全部电控 / 2 上位机）
//   platform_drive.displacement_target_velocity_* 原底盘位移目标速度
//   mcu_data.focus_distance                      原 bullet_velocity（弹速）
//   mcu_data.tracking_switch                     原 auto_aim_switch（电控自瞄开关）
//   mcu_data.gimbal_controllable                 原云台控制权（1 全部电控 / 2 上位机）
//   vis_to_nav.tracking_state                    原 auto_aim_state（自瞄当前状态编号）
//   vis_to_nav.target_id                         原瞄准目标编号
//   vis_to_nav.targets[].bird_x/y/z              原 enemy_x/y/z（敌方相对自身坐标）
//   nav_to_vision.tracking_mode                  原 AutoAimMode（kSingleBird 原 kArmor；
//                                                kFlock 原 kEnergyRune）
//   nav_to_vision.suggested_target_id            原建议的优先目标编号
//   nav_to_vision.suggested_big_yaw              原建议的大 yaw 方向
//   nav_to_vision.request_big_yaw_change         原是否强烈要求转换大 yaw 方向
//   mcu_data.reserved_telemetry                  原 referee 裁判系统数据段（本控制器不使用）
//   四轴发送顺序为大 yaw、roll、小 yaw、pitch。
//
// 三、控制边界
//   本接口是相机检测侧写入方，写入 capture_control、四轴力矩和 vis_to_nav；由跟踪控制侧
//   写入的 platform_drive（云台收拢、底盘控制权、底盘位移）不在本接口输入中，只通过
//   State::mpc.feedback->all_info 读取。拍摄通道是否空闲不再阻止接管；控制期间拍摄控制
//   由本接口写入，停止时恢复关闭。
//
// 四、当前目标、速度反馈与强制控制
//   大 yaw 目标为世界系方位角 psi_b = base_yaw + 大 yaw 关节角，控制器按底盘 yaw 及其
//   导数外推换算为关节目标；小 yaw、pitch 目标仍为关节角。大 yaw 速度反馈以相对地面的
//   角速度为基准，摩擦前馈、轴间耦合和阻尼增益调度按关节量。当前底盘反解量见
//   MpcSolution::base_yaw、base_yaw_rate、base_yaw_acceleration、slope_angle、slope_direction、
//   world_big_yaw、world_big_yaw_rate。
//   RobotController 使用强制控制：不检查控制权、数据时效、roll 回显、目标范围、温度、
//   行程和力矩限幅，不申请独占写入锁。设备缺失或反馈异常时使用最近有效状态继续发送；
//   roll 轴指令力矩始终为零。目标范围与非有限值输入检查均已移除。
//   控制权：State::mcu.gimbal_controllable == 2 视为主机可控（true），其他值视为 false。
//   false 时大 yaw 每拍保持当前实际对地角 base_yaw + 大 yaw 实际关节角，小 yaw、pitch
//   保持当前实际关节角；从 false 切换为 true 后 1 s 内，每拍以当前实际保持值为起点，按
//   单调时间线性插值到控制目标，大 yaw 在对地角上插值，小 yaw、pitch 在关节角上插值，
//   目标窗口按底盘 yaw 外推换算为关节目标。插值期间暂停滚动目标标记，结束后恢复正常目标。

#include "gimbal_control/mpc_controller.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace tcrg::control {

// 拍摄控制输入。字段名沿用当前协议，括号中为原协议含义。
struct CaptureControl {
    // 原 fire：火控/开火。true 表示触发快门。
    bool shutter_release = false;
    // 原 friction_wheel_enable：摩擦轮开关。true 表示开启镜头加热器。
    bool lens_heater_enable = false;
};

// 对外的控制接口。每个对象只启动一次；提交、读取和停止可并发，析构前应结束其他调用方的访问。
class RobotController {
public:
    // MCU 原始状态（经 McuDataPreprocessor 处理前、原样反馈的关节量与状态位）。
    struct McuData {
        bool valid = false;
        double receive_time = 0.0;                 // CLOCK_MONOTONIC 秒
        std::array<double, 4> angle{};             // 大 yaw、roll、小 yaw、pitch，rad
        std::array<double, 4> velocity{};          // rad/s
        std::array<double, 4> torque{};            // N·m，电控实际使用的控制力矩
        std::array<int, 4> temperature{};          // ℃
        double focus_distance = 0.0;               // 对焦距离（m）；原 bullet_velocity（弹速）
        double chassis_imu_yaw = 0.0;              // 底盘 IMU yaw（rad）
        double chassis_imu_omega = 0.0;            // 底盘 IMU yaw 角速度（rad/s）
        uint8_t mark = 0;                          // 原协议递增标志位
        uint8_t color = 0;                         // 原协议颜色标记
        uint8_t tracking_switch = 0;               // 原 auto_aim_switch，电控自瞄开关
        uint8_t gimbal_controllable = 0;           // 原云台控制权：1 电控 / 2 上位机
        bool roll_torque_mode = false;             // roll 是否纯力矩模式
        double roll_command = 0.0;                 // roll 指令力矩（N·m）
    };

    // 头部 IMU 原始状态。
    struct ImuData {
        bool valid = false;
        double receive_time = 0.0;                 // CLOCK_MONOTONIC 秒
        double euler_yaw = 0.0;                    // ZXY，rad
        double euler_pitch = 0.0;
        double euler_roll = 0.0;
        double gx = 0.0, gy = 0.0, gz = 0.0;       // rad/s
        double ax = 0.0, ay = 0.0, az = 0.0;       // m/s²
        uint32_t dt_one_tenth_ms = 0;              // 本帧间隔（0.1 ms 单位）
    };

    // MPC 控制状态；字段定义与 MpcSnapshot 一致。
    using MpcData = MpcSnapshot;

    // 按来源分组的统一状态。完整串口快照通过 State::mpc.feedback->all_info 读取。
    struct State {
        McuData mcu;
        ImuData imu;
        MpcData mpc;
    };

    RobotController();
    ~RobotController();
    RobotController(const RobotController&) = delete;
    RobotController& operator=(const RobotController&) = delete;

    // start 会请求现场设备控制权。初始检查和控制均在独立线程内进行。
    void start(std::string device = "/bcl_serial_comm");
    void start_simulation(Axes initial = {});      // 三轴前向动力学，不访问设备；底盘静止

    // 每行一个大 yaw 世界系方位角与本车小 yaw、pitch 关节角（rad），点间隔 10 ms。
    // 大 yaw 目标按 psi_b = base_yaw + 大 yaw 关节角换算；下次取目标时从首点开始。
    // 可在启动前提交。成功返回新序号，停止接收时返回 0，非法参数抛出 invalid_argument。
    std::uint64_t set_targets(std::vector<Axes> points);
    // 每轴至少一个点。较短的轴独立保持末点。
    std::uint64_t set_targets(const std::vector<double>& big_yaw,
                              const std::vector<double>& small_yaw,
                              const std::vector<double>& pitch);

    // 其他控制量：拍摄控制（原 fire 与 friction_wheel_enable）。
    // 首次成功写入前拍摄通道必须空闲；接管后从下一次控制写入开始生效，停止或交还时关闭。
    void set_capture_control(const CaptureControl& capture);
    void set_capture_control(bool shutter_release, bool lens_heater_enable);
    CaptureControl capture_control() const;

    // 仿照旧 set() 的组合入口：同时设置目标序列与拍摄控制，返回目标序列号。
    // 控制量每次调用都会更新；缺省 CaptureControl{} 表示关闭快门与镜头加热。
    std::uint64_t set(const Axes& target, const CaptureControl& capture = {});
    std::uint64_t set(std::vector<Axes> points, const CaptureControl& capture = {});
    std::uint64_t set(const std::vector<double>& big_yaw,
                      const std::vector<double>& small_yaw,
                      const std::vector<double>& pitch,
                      const CaptureControl& capture = {});

    State getState() const;          // 按来源分组复制最近一次发布的数据
    MpcSnapshot latest() const;      // 立即复制最近一次发布的数据
    MpcSnapshot stop();              // 请求交还并等待线程结束，可重复调用

private:
    MpcController mpc_;
    std::atomic<bool> shutter_release_{false};
    std::atomic<bool> lens_heater_enable_{false};
};

}  // namespace tcrg::control
