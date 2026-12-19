# 三轴 MPC 控制器 · C++17

## 运行离线示例

解压后，在包含 `include`、`lib` 和 `example` 的目录执行下列命令。示例使用三轴前向动力学和独立的控制线程，不访问串口服务。它会在运动中途替换目标，打印当前 pitch、未来 200 ms 的目标与预测角，以及实测频率。

```bash
cmake -S example -B example-build -DCMAKE_PREFIX_PATH="$PWD"
cmake --build example-build --parallel 4
./example-build/mpc_example
```

应用程序使用 CMake 3.16 或更高版本。预编译包适用于 Linux x86-64，处理器需支持 AVX2，使用 GCC 11.4 和 libstdc++ 构建。在调用方的构建配置中加入以下内容，将 `my_app` 替换成已有的可执行目标。配置时把 `CMAKE_PREFIX_PATH` 指向解压后的目录。部署时保持三个共享库位于同一目录。控制库内置本车模型和 CAD 惯量，运行时无需 Python。

```cmake
find_package(GimbalControl CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE tcrg::gimbal_control)
```

## 大 yaw 连续旋转与小 yaw、pitch 联动

联动程序通过 `MpcController` 提交大 yaw 世界系方位角与小 yaw、pitch 关节角序列。可直接运行包内的可执行程序，也可以用上面的命令从源码重新构建。必须明确选择 `--simulate` 或 `--device`。下面的仿真从大 yaw 2.95 rad 附近开始，可以观察跨过 π 时三个关节的目标和跟踪情况。

```bash
./bin/mpc_rotation --simulate
```

**以下命令会接管实机。** 先按文末的现场要求确认机械锁、线缆余量、静止底盘、负载、pitch 支撑、全行程净空和急停值守，关闭其他控制程序。默认正向旋转 10 s，约 1.59 圈，然后按累计角反向回到接管姿态。请为起停和跟踪偏差留出余量。`--seconds` 接受 0.01 至 12 s，按 10 ms 取整。

```bash
./bin/mpc_rotation --device --seconds 10 --pitch-hz 0.5 --pitch-amplitude 0.20
```

**只有设备和线缆均允许无限同向旋转时才能使用 `--continuous`。** 此模式持续提交新序列，停止时回到最近的等效朝向，保留已经转过的整圈。已知只能正反各转两圈的设备应使用上面的定时命令。

```bash
./bin/mpc_rotation --device --continuous --pitch-hz 0.5 --pitch-amplitude 0.20
```

程序以接管时保持的大 yaw 世界系方位角为 `x0`，用 1.5 s 将小 yaw 和 pitch 过渡到起点。正向旋转开始时 `t = 0`，每次有效控制更新推进 5 ms。定时模式一次提交整段轨迹，持续模式每段覆盖 2 s，剩余约 1 s 时按 `offset_ticks` 接续。相邻目标点间隔 10 ms，时间单位为秒。

- 大 yaw 世界系方位角为 `x = x0 + 1.0 * t`。示例在生成点时取 `[-π, π]` 内的等效角；接口接受任意有限值。
- 小 yaw 取 `std::remainder(-x, 1.2)`，目标在 `[-0.6, +0.6] rad` 内，每隔约 1.2 s 跳变一次。控制器对相邻点间的 5 ms 半步做线性插值，实际运动受速度和加速度限制，跳变附近存在跟踪滞后。
- pitch 取 `-0.1363 + A * sin(2πft - π/2)`。默认频率 `f = 0.5 Hz`、振幅 `A = 0.20 rad`，目标从 −0.3363 rad 起步，最高 +0.0637 rad。最大振幅 0.2893 rad 可覆盖整个目标范围。启动前检查 `0 < f < 50 Hz`、`2πfA ≤ 1.8 rad/s` 和 `(2πf)²A ≤ 14 rad/s²`。

`Ctrl+C`、`SIGTERM` 或终端断开会请求闭环回程。回程期间不再执行联动公式，小 yaw 和 pitch 用 1.5 s 返回初始目标，大 yaw 的回程目标速度峰值不超过 1.5 rad/s。按大 yaw、小 yaw、pitch 顺序，位置误差需分别小于 0.022、0.024、0.015 rad，速度绝对值需分别小于 0.14、0.25、0.25 rad/s。连续满足 250 ms 后程序才调用 `stop()`。未停稳时继续保持闭环。紧急情况使用现场急停。控制器故障时按接口状态报告交还结果，禁止自动重试。

## 提交目标与读取预测

```cpp
#include <gimbal_control/mpc_controller.hpp>

using namespace tcrg::control;
MpcController mpc;
mpc.start_simulation({0., 0., -.12});
const auto id = mpc.set_targets({0.}, {0., .01}, {-.12, -.11, -.10});

// 以下代码放在调用方已有的数据处理循环内。
const auto data = mpc.latest();
if (data.state == MpcState::Active && data.solution && data.solution->sequence_id == id) {
    const auto& frame = *data.solution;
    const auto& prediction = frame.predicted_angle;
    const auto& target = frame.target_window;
    const double pitch_error_200ms = prediction.back()[2] - target.back()[2];
}
```

`set_targets(big_yaw, small_yaw, pitch)` 接受三个 `std::vector<double>`，每轴至少一个点。也可调用 `set_targets(std::vector<Axes>)`，每行依次为大 yaw 世界系方位角与本车小 yaw、pitch 关节角，单位为 rad。`big_yaw` 的语义为 `psi_b = base_yaw + 大 yaw 关节角`，按底盘 yaw 及其导数外推换算为关节目标。单点保持可写作 `mpc.set_targets({{0., 0., -.12}})`。roll 没有目标入口。

| 轴 | 目标范围 | 角度约定 |
| --- | --- | --- |
| 大 yaw | 任意值 | 世界系方位角 `psi_b = base_yaw + 大 yaw 关节角`；首点按当前世界系方位角 `base_yaw + 大 yaw 关节角` 选择最近等效角，后续点按相邻最短角差展开。控制器按底盘 yaw 外推换算成关节目标；多圈路径应保证相邻转角小于 π |
| 小 yaw | 任意值 | 关节角；不检查范围 |
| pitch | 任意值 | 关节角；不检查范围 |

提交时由调用线程接收整条序列，返回递增的序号。空序列抛出 `std::invalid_argument`，原序列继续执行。停止接收目标后，提交合法序列返回 `0`。可以在启动前提交，未提交时控制器保持初始位形。

- 控制线程按 200 Hz 独立运行。提交与读取无需等待解算完成。每次提交整体替换旧序列，下一次取目标时从首点开始。同一周期内多次提交只使用最后一次。已经取走旧目标的解算仍会以原序号发布。
- 每个目标点间隔 10 ms，整个预测窗口为 200 ms。新序列第一次解算的 5 ms 和 10 ms 目标都是第一个点，其后按 5 ms 线性插值。每次有效控制更新前进半个点，跳过重复反馈时不前进。各轴独立复制最后一个点，保持到下一次提交或停止。大 yaw 每个 5 ms 目标按该时刻外推的 `base_yaw + base_yaw_rate*t + 0.5*base_yaw_acceleration*t²` 从世界系方位角减去，得到关节目标；因此底盘旋转时关节目标自动反向补偿，以保持世界系方位角。
- 大 yaw 的速度反馈使用相对地面的角速度 `base_yaw_rate + 大 yaw 关节角速度`；摩擦前馈、轴间耦合和阻尼增益调度按关节量。`solution->base_yaw`、`base_yaw_rate`、`base_yaw_acceleration`、`slope_angle`、`slope_direction`、`world_big_yaw`、`world_big_yaw_rate` 给出本帧底盘反解量；`solution->angle`、`velocity`、`target_window`、`control_targets` 均为关节系。
- `RobotController::State::chassis` 与 `MpcSolution::chassis` 给出完整底盘滤波链：EKF 后的 `base_yaw`、PoseTracker 的四轴吸收关节角 `absorbed_angle`、倾斜滤波后的坡角/坡向、原始 `raw_base_yaw_rate`/`raw_base_yaw_acceleration`、`BaseYawMotion` 后的 `base_yaw_rate`/`base_yaw_acceleration`（含限幅前值）以及三个滤波时间常数；各字段的 MPC 用途和计算方式写在 [RobotController.h](<include/RobotController.h>) 第五节。
- `RobotController`/`MpcController` 路径不执行控制权、数据时效、roll 回显、目标范围、温度、行程和力矩限幅等异常保护，持续发送解算力矩。目标范围与非有限值检查均已移除；roll 指令力矩始终为零。
- 控制权按 `mcu.gimbal_controllable == 2` 判定为上位机可控（true），其他值为 false。false 时大 yaw 每拍保持当前实际对地角 `base_yaw + 大 yaw 实际关节角`，小 yaw、pitch 保持当前实际关节角，目标窗口按底盘 yaw 外推换算为关节目标。从 false 切换为 true 后，1 s 内按单调时间线性插值到控制目标，每拍以当前实际保持值为插值起点：大 yaw 在对地角上插值，小 yaw、pitch 在关节角上插值；插值期间滚动目标标记暂停，1 s 后恢复。
- 例如 pitch 输入 `[a,b,c]` 时，第一次解算的 `target_window` 为 `[a,b,c,c,…]`，5 ms 后为 `[(a+b)/2,(b+c)/2,c,c,…]`，再过 5 ms 为 `[b,c,c,c,…]`。

`latest()` 返回按值复制的 `MpcSnapshot`。实际状态通过 `state` 判断，首次解算前 `solution` 为空。读取速度与控制频率无关。跨线程共享同一对象时，应在析构前结束调用方对它的访问。

| 字段 | 内容 |
| --- | --- |
| `solution->frame_id`、`sequence_id`、`offset_ticks` | 解算帧号、使用的目标序号、从该序列首帧累计的 5 ms 步数。序号 0 表示启动保持 |
| `solution->angle`、`velocity`、`torque` | 本次解算的三轴关节角、估计角速度和力矩指令，单位为 rad、rad/s、N·m |
| `solution->base_yaw`、`base_yaw_rate`、`base_yaw_acceleration` | 底盘世界系 yaw、角速度和角加速度反解量；`base_yaw` 多圈连续 |
| `solution->slope_angle`、`slope_direction` | 坡角、坡向反解量（rad） |
| `solution->world_big_yaw`、`world_big_yaw_rate` | 当前大 yaw 世界系方位角 `base_yaw + angle[0]` 与角速度 `base_yaw_rate + velocity[0]` |
| `solution->predicted_angle`、`target_window` | 同一帧的预测位置与关节系目标，各 20×3，行对应未来 10、20、…、200 ms。大 yaw 保留累计圈数 |
| `solution->control_targets` | 本帧送入控制器的 40×3 关节系目标，步长 5 ms。第 `2*i+1` 行等于 `target_window[i]`，下标从 0 开始 |
| `frequency_hz` | 控制线程完成的最近至多 200 个解算间隔数除以实际经过秒数。首帧和停止后为 0，重复读取快照不增加计数 |
| `feedback->all_info` | `SerialCommClient::vis_get_all_info()` 返回的完整 `bcl::serial_comm::AllInfo`，按值保存在本次快照中 |
| `feedback->mcu` | 原始角度、角速度、力矩回读和温度，顺序为大 yaw、roll、小 yaw、pitch。`roll_torque_mode` 和 `roll_command` 为模式和指令回显 |
| `feedback->imu` | 标定前的头部欧拉角 `euler_yaw`、`euler_pitch`、`euler_roll` 和陀螺 `gx`、`gy`、`gz`，单位为 rad 和 rad/s |
| `feedback->server_time`、`solution->server_time` | 控制期间两者来自同一帧。`mcu.receive_time`、`imu.receive_time` 和服务端时刻为单调时钟秒，`solution->completed_ns` 为完成解算的单调时钟纳秒 |
| `solution->limit_flags`、`limits_seen` | 本帧与本次运行累计的运动告警，可用 `TCRG_UI_LIMIT_*` 按位检查 |

仿真只提供动力学状态与解算数据，`simulated` 为真，`feedback` 为空。模型未包含现场冲击、机械碰撞和通信延迟变化。实机只读期间传感器继续更新，失联时 `feedback` 为空。最后一次完整预测仍可读取，使用 `state` 和时间戳判断时效。

## 其他控制量与 RobotController 接口

对外统一接口为 `tcrg::control::RobotController`（头文件 `RobotController.h`）。它封装 MpcController，保留相同的启动、目标序列、`latest()` 与 `stop()` 语义，并补充其他控制量输入和按来源分组的 `getState()`。字段含义见 `RobotController.h` 开头。

```cpp
#include <RobotController.h>

using namespace tcrg::control;
RobotController rc;
rc.start_simulation({0., 0., -.12});
rc.set({0., 0., -.12}, CaptureControl{false, false});
auto state = rc.getState();
const auto& mcu = state.mcu;
const auto& imu = state.imu;
const auto& mpc = state.mpc;
```

`set_capture_control()` 只改变拍摄控制，不替换目标序列。首次成功写入前拍摄通道必须空闲；接管后按新的期望值从下一次力矩写入开始生效，停止或交还时恢复关闭。仿真模式只记录期望值。输入与字段说明见 `RobotController.h` 开头。

## 读取完整串口服务快照

`all_info` 直接使用 BirdCamLink 的类型。部署时请一并更新包内头文件和共享库，并重新编译调用程序。以下代码可放在已有的实机读取循环中。

```cpp
const auto data = mpc.latest();
if (data.feedback) {
    const auto& info = data.feedback->all_info;
    const auto& send = info.send_data;         // 四轴、拍摄、底盘和收拢控制
    const auto& mcu = info.mcu_data;           // 含对焦距离、底盘 IMU 和保留遥测
    const auto& imu = info.imu_data;           // 含加速度、角速度、姿态和帧间隔
    const auto& vision = info.vis_to_nav;      // 跟踪状态、目标编号和目标列表
    const auto& nav = info.nav_to_vision;      // 位置、姿态、预测和建议的大 yaw
    const auto& server = info.server_info;     // 服务端频率和各通道时间戳
}
```

`latest()` 直接复制控制线程发布的快照。`all_info`、`mcu`、`imu` 来自同一次采样。控制期间 `all_info.server_info.timestamp` 等于 `solution->server_time`。`send_data` 是服务端在采样时发布的请求值，本帧刚计算的力矩见 `solution->torque`。`server_info.send_rate_hz` 为串口服务发送频率，`data.frequency_hz` 为 MPC 解算频率。只读期间仅更新反馈，之前取得的快照保持原值。

## 现场启动和交还

**调用 `mpc.start()` 会启动强制控制，默认连接 `/bcl_serial_comm`。** 只能在机械锁、负载、运动净空、线缆和现场急停均已核实后使用。控制器跳过控制权、数据时效、roll 回显、目标范围、温度、行程和力矩限幅等检查；电控切到手动控制、拍摄通道被占用、设备缺失或反馈异常时不退出控制循环，仍按最近状态持续尝试写入。强制模式不申请独占写入锁，可能与其他控制程序同时写入。启动后检查 `latest().state`；`Active` 且 `handover == Handover::InControl` 表示控制线程正在运行。拍摄控制可通过 `set_capture_control()` 或 `RobotController::set()` 设置；停止时发送关闭与交还指令。

roll 已机械锁定，位置、速度和力矩指令始终为零，模式为纯力矩。roll 指令在强制控制模式下仍保持零；回读与模式异常不再阻止写入。若怀疑机械锁松动，请立即按现场急停流程处置。

强制控制模式下，通信超时、控制权冲突、过温、编码器圈数异常、roll 模式或回读异常、力矩或温度超限、目标越界均不退出控制。反馈完全缺失时使用最近一次有效状态和最近一次电机反馈继续发送；仍无法取得有效反馈时使用零初值。`ReadOnly` 不再因上述异常进入；正常停止后为 `Stopped`。`Failed` 仅表示程序级故障。

**正常停止前在闭环内回到接管附近并确认静止。** 高位交还可能导致快速回摆。调用 `auto final = mpc.stop()` 等待控制线程结束并检查 `final.handover`。`Confirmed` 表示服务器已发布交还指令并更新 MCU 反馈，仍需确认机械静止。`Unconfirmed` 表示交还未确认，设备可能仍在执行上一条指令，立即核实电控状态，禁止自动重试。析构也会请求停止。调用方需处理自身的正常退出和终止信号，在正常线程上下文调用 `stop()`。禁止用全轴纯力矩归零代替交还，pitch 需要支撑。
