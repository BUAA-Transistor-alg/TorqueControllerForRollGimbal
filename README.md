# 车载鸟类摄影跟踪云台

本项目是车载平台上的鸟类摄影跟踪云台控制工程，用途是在拍摄车运动与路面起伏条件下稳定并跟踪拍摄鸟类。云台为四自由度串联结构，关节顺序为大 yaw、roll、小 yaw、pitch。工程包含四自由度与 roll 锁定三自由度动力学模型、MPC 跟踪控制、pitch 独立预览控制器、仿真环境、现场设备 IPC 接口、相机平台串口通信库，以及数据采集、参数辨识与可视化工具。

## 主要目录

- `include/gimbal_dynamics`、`src/gimbal_dynamics`：四自由度串链动力学、roll 锁定三自由度模型、MPC 求解器、C 接口与 Python 绑定依赖的共享库。
- `include/gimbal_control`、`src/gimbal_control`：界面 MPC worker、pitch 独立预览控制器与 worker 服务进程。
- `include/device_ipc`、`src/device_ipc`：现场设备 IPC 桥接，读取现场设备快照并写入四轴纯力矩，包含底盘姿态滤波与 roll 力矩屏蔽。
- `vendor/BirdCamLink`：相机平台通信库，包含 MCU / IMU 串口协议、共享内存 IPC 服务端与客户端、pitch 标定工具与 `auto_launch` 自启动看门狗。
- `python`：仿真环境 `GimbalEnv`、现场设备环境 `FieldGimbalEnv`、IPC 绑定、MPC 配置与控制器、数据采集、参数辨识、强化学习策略与物理仿真可视化界面。
- `data/roll_locked_model_real.npz`：最后一版三自由度 MPC 使用的 56 维辨识模型参数，包含质量、质心、安装偏置、阻尼与辨识惯量；默认 MPC 惯量取 CAD 先验。
- `tests`：C、C++ 与 Python 校验程序。

## 构建

需要 CMake 3.16 或更高版本、支持 C++17 的编译器与 Python 3。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

构建默认包含 `GIMBAL_DYNAMICS_BUILD_DEVICE_IPC` 与 `GIMBAL_DYNAMICS_BUILD_TESTS`，现场设备目标 `device_ipc_c`、`gimbal_control`、`gimbal_control_service` 与 `vendor/BirdCamLink/ipc_client` 一并生成。Python 脚本直接从 `python` 目录导入，依赖 numpy；可视化界面依赖第三方物理仿真库，策略模式需要 torch。

## 测试

C 与 C++ 校验由 CTest 运行：

```bash
ctest --test-dir build --output-on-failure
```

Python 校验程序位于 `tests` 目录，每个文件可以独立运行。运行前先完成上一节的构建；MPC 模型参数已随仓库提供在 `data/roll_locked_model_real.npz`，其余 `data/` 运行产物不纳入版本库。例如：

```bash
python3 tests/device_ipc_python_check.py
python3 tests/roll_locked_python_check.py
```

## 现场设备运行

现场设备通过 `vendor/BirdCamLink` 的串口通信服务端 `bcl_serial_comm_server` 交换数据，共享内存默认为 `/bcl_serial_comm`；`vendor/BirdCamLink/auto_launch` 提供 `bcl_serial_comm.service` 的安装与看门狗管理。运行下列程序前确认 `bcl_serial_comm_server` 已经启动。

只读查看现场设备状态：

```bash
python3 python/read_device_state.py
```

该程序只读取共享内存快照并打印四轴角度、角速度、回读力矩与底盘姿态数据，不写入力矩。可以加 `--period` 与 `--samples` 控制打印间隔与采样次数，例如：

```bash
python3 python/read_device_state.py --period 0.05 --samples 1
```

连接现场设备运行 MPC 跟踪界面并保存逐拍轨迹：

```bash
python3 python/visualization/ui.py --device --mode mpc --log data/ui_mpc_trace.csv
```

`--device` 连接现场设备，`--mode mpc` 使用 roll 锁定三自由度 MPC 与独立 pitch 预览控制器，`--log` 指定逐拍轨迹的输出路径。仿真运行去掉 `--device` 即可，例如 `python3 python/visualization/ui.py --mode mpc`。
