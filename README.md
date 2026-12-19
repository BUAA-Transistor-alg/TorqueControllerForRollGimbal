# 车载鸟类摄影跟踪云台

车载云台的关节顺序为大 yaw、roll、小 yaw、pitch。本车的 **roll 已机械锁定**。现场设备保留四轴观测，只控制大 yaw、小 yaw 和 pitch。IPC 在所有写入路径上都将 roll 设为纯力矩模式，指令恒为 0 N·m。机械锁承受负载，姿态估计设置无法解除这项保护。

## 构建与离线检查

在仓库根目录使用 CMake 3.16 或更高版本、C++17 编译器和 Python 3。Python 绑定需要 NumPy，界面需要 PyBullet，策略模式另外需要 PyTorch 和策略检查点。现场控制服务使用 Linux 共享内存和进程信号。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 tests/ui_mpc_preview_transport_check.py
python3 tests/ui_mpc_limit_check.py
python3 tests/roll_locked_python_check.py
```

[构建配置](<CMakeLists.txt>) 默认启用 `GIMBAL_DYNAMICS_BUILD_DEVICE_IPC` 与 `GIMBAL_DYNAMICS_BUILD_TESTS`。现场入口需要同一版本的 Python 绑定、`gimbal_dynamics_c`、`device_ipc_c`、`gimbal_control` 和 `gimbal_control_service`。构建时使用仓库内的 BirdCamLink `ipc_client`，串口通信服务端单独部署。离线检查无需连接云台。

## C++17 独立控制接口

[接口 `MpcController`](<include/gimbal_control/mpc_controller.hpp>) 直接在调用进程中启动 200 Hz 控制线程。`set_targets()` 接收任意长度的三轴目标序列，新序列在下一次取目标时从首点开始，较短的轴和序列尾部保持末点。大 yaw 目标为世界系方位角 `psi_b = base_yaw + 大 yaw 关节角`，按底盘 yaw 外推换算为关节目标；小 yaw、pitch 为关节角。`latest()` 返回完整的串口服务快照 `feedback->all_info`、原有 MCU 与 IMU 字段、同一帧的关节目标与预测、底盘反解量、实测频率和交还状态。详细时序和异常处理见[接口说明](<examples/mpc_controller/README.md>)。

[对外接口 `RobotController`](<include/RobotController.h>) 在 MpcController 之上补充其他控制量输入与按来源分组的状态读取：`set_capture_control()` 设置拍摄控制，`getState()` 返回 MCU、IMU 与 MPC 状态，`set()` 可同时提交目标序列与拍摄控制。接口输入与字段说明见该头文件开头。

完成上面的构建后，可以安装到独立目录并运行[三轴动力学示例](<examples/mpc_controller/main.cpp>)。以下命令只运行离线仿真。

```bash
cmake --install build --prefix "$PWD/build/gimbal-control"
cmake -S build/gimbal-control/example -B build/mpc-example -DCMAKE_PREFIX_PATH="$PWD/build/gimbal-control"
cmake --build build/mpc-example --parallel 4
build/mpc-example/mpc_example
```

**`start()` 启动强制控制并持续写入实机。** 不执行控制权、数据时效、roll 回显、目标范围、温度、行程和力矩限幅等异常保护，也不申请独占写入锁；设备缺失或反馈异常时保持运行。`mcu_data.gimbal_controllable != 2` 时，大 yaw 每拍保持当前实际对地角，小 yaw、pitch 保持当前实际关节角；切回 2 后 1 s 内每拍以当前实际保持值为起点线性插值到控制目标。`start_simulation()` 仅运行离线仿真。`getState().chassis` 和 `State::mpc.solution` 给出 MPC 使用的关节状态、目标及完整底盘滤波链（EKF、倾斜滤波、BaseYawMotion 的滤波角速度、固定为 0 的角加速度和时间常数）。实机操作前务必阅读[现场部署与保护条件](<ROLL_LOCKED_BRINGUP.md#L44-L70>)。roll 已机械锁定，指令力矩始终为零。

[三轴联动示例](<examples/mpc_controller/rotation.cpp>)通过 `MpcController` 直接控制实机，使用[连续角轨迹](<examples/mpc_controller/rotation.hpp>)计算每个目标点。`build/mpc_rotation --simulate` 可离线验证同一段运动。

**以下命令会接管实机。** 确认机械锁、线缆余量、运动净空和急停值守；强制控制不申请写入锁，务必关闭其他控制程序。大 yaw 世界系方位角以 1 rad/s 持续正转 10 s 后反向回程，小 yaw 目标为 `std::remainder(-x, 1.2)`，`x` 为大 yaw 累计世界系目标角。pitch 以 0.5 Hz 做正弦运动。按 `Ctrl+C` 请求提前回程。

```bash
build/mpc_rotation --device --seconds 10 --pitch-hz 0.5 --pitch-amplitude 0.20
```

仅在线缆允许无限同向旋转时使用 `--continuous`。停稳判据、目标跳变和连续模式的回程方式见[联动示例说明](<examples/mpc_controller/README.md#L20-L46>)。

## 现场设备

先核对[现场部署与保护条件](<ROLL_LOCKED_BRINGUP.md>)。确认机械锁可靠、设备与本车标定匹配、运动范围内无人或障碍物，且 `bcl_serial_comm_server` 正在发布 `/bcl_serial_comm`。读取允许并发；界面控制只允许一个写入方，`RobotController`/`MpcController` 强制控制不申请写入锁，可能与其他写入方同时写入。

### 只读查看

[状态查看程序](<python/read_device_state.py>) 通过 `Device.update()` 读取四轴关节状态、力矩回读、底盘姿态、时间戳和数据年龄。它访问现场设备，但不接管控制权。省略 `--samples` 时持续打印至 `Ctrl+C`。

```bash
python3 python/read_device_state.py --period 0.05 --samples 1
```

### 启动三轴位置预览控制

**下列命令会接管实机。** 确认电控允许上位机控制、小 yaw 和 pitch 处于电控保持模式、拍摄通道空闲，且没有其他控制程序写入。完整保留 `--device --mode mpc` 两个参数，单独指定 `--device` 会进入直接力矩模式。

```bash
python3 python/visualization/ui.py --device --mode mpc
```

[界面](<python/visualization/ui.py>) 自动启动独立的 [C++ 控制服务](<src/gimbal_control/ui_mpc_service.cpp>)。[默认配置](<python/mpc/ui_mpc_config.py>) 为 `PREVIEW_CONTROL=True`，工作线程按 200 Hz（5 ms）更新反馈和力矩。启动时以当前位置为目标，并应用目标限幅。默认启用本车平地标定映射，roll 原始编码器读数约 0.024 rad，模型和控制观测采用等效锁定角 0.0092934 rad。

- `1/2`、`5/6`、`7/8` 分别增减大 yaw、小 yaw、pitch 的目标角。`r` 清除预览并以当前位形重新初始化控制器。
- [位置预览接口](<python/visualization/cpp_mpc.py>) 的 `set_preview(points)` 接受形状为 `(20, 3)` 的关节位置数组，单位为 rad。三列依次对应大 yaw、小 yaw、pitch，行间隔为 10 ms，覆盖提交时刻之后 10 至 200 ms。单次预览结束后保持末点。读取同一次 `snapshot()` 的 `preview_sequence`、`prediction_count` 和 `predicted_angle`，核对序号与提交返回值，确认预测对应的目标窗口。
- [大扰动测试](<ROLL_LOCKED_BRINGUP.md#L44-L54>)可启用 `--no-exit-on-limit`。首条力矩发送成功后，roll 原始角度偏离锁定值、四轴超速、小 yaw 和 pitch 行程越界、头部俯仰姿态及角差超限均只告警，MPC 继续施加受限力矩。roll 始终为纯力矩零指令。过温、圈数异常、通信故障或控制权变化等导致控制停止时，界面标明接管或交还结果，并继续只读观测。反馈恢复后不会自动接管。
- 界面默认按纳秒时间戳生成唯一日志名 `data/ui_mpc_trace_<时间戳>.csv`。指定 `--log` 时请使用已有目录下的新路径，同名文件会被覆盖。
- **正常停止前在闭环内回到接管附近并确认静止，再按 `q` 或 `Esc` 退出。** 小 yaw 和 pitch 交还电控后的目标为零，高位交还后采样到的头部俯仰速率曾达到 9.875 rad/s。大 yaw 和 roll 保持纯力矩零输出。交还未确认时停止操作并核实电控状态。禁止将全轴纯力矩清零当作释放操作，pitch 可能因失去支撑而下坠。

[现场验证记录](<FIELD_VALIDATION.md>)列出标定范围、连续预览和阶跃的实测表现、扰动后的稳定时间、预测误差以及高位交还限制。

## 离线仿真与研究

仿真命令不带 `--device`。相同的 `--mode mpc` 在仿真中使用 Python 三自由度 MPC。`--direct` 只关闭界面，无法隔离实机访问。

```bash
python3 python/visualization/ui.py --mode mpc
```

- [动力学接口](<include/gimbal_dynamics/c_api.h>) 与 [GimbalEnv](<python/gimbal_env.py>) 提供四自由度与 roll 锁定三自由度模型。界面还支持 `torque`、`pid` 和 `rl` 仿真。
- [三轴位置预览](<src/gimbal_control/preview_servo.cpp>)、[三自由度 MPC](<python/mpc/controller.py>) 和 [pitch 独立控制器](<src/gimbal_control/pitch_controller.cpp>) 的参数分别维护。MPC 权重、Smith 延迟补偿和 `PITCH_DEDICATED` 用于相应的 MPC 分支。
- [仿真采集](<python/acquisition/collect_roll_locked.py>) 和 [参数辨识](<python/identification/roll_locked_fit.py>) 可离线生成与验证模型。界面读取的[本车默认参数](<data/roll_locked_model_real.npz>)来自简化仿真模型，惯量取 [CAD 先验](<python/params.py>)。现场位置映射、负载补偿和短时预测修正另用实测数据确定。
