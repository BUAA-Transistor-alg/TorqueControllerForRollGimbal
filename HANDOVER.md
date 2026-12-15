# 三自由度云台 MPC 交接说明

## 当前状态

- 工作目录：`/home/huhu233/rm2027/TorqueControllerForRollGimbal`，分支 `main`；本地改动与新增文件都没有 commit。
- 实车目录：`/home/rm1/TorqueControllerForRollGimbal`，SSH `rm1@192.168.1.43`，辅助脚本 `research/robot_ssh.py`。车端已经同步并重新构建 `gimbal_dynamics_c`、`gimbal_control`、`gimbal_control_service`。
- 当前车端没有 `ui.py` 与 `gimbal_control_service` 进程。最后只读状态：大 yaw `-2.4978 rad`，roll `+0.0242 rad`，小 yaw `+0.0092 rad`，pitch `-0.2195 rad`；pitch 回读力矩 `+0.8800 N·m`；slope_angle `+0.0398 rad`，slope_direction `+0.8446 rad`，base_yaw `+1.2404 rad`。
- 最终控制器：C++ 工作线程完成 100 Hz 控制，使用单一权重组；没有积分项、固定 pitch 力矩偏置和高低目标权重切换。模型失配与摩擦由 MPC 预测模型中的常数输入扰动状态补偿，扰动观测器使用上一拍写入的施加力矩，并带 `3.0 s` 泄漏时间常数。底盘 yaw 角速度与角加速度先经 `0.2 s` 一阶低通。启动与复位时用当前位形的模型静态重力矩初始化首拍力矩。实车锁定角取首帧实测 roll 角。
- 本地完整 `ctest` 为 12/12 通过；Python 校验脚本 7 个全部通过；生产配置在 bench 的 `calibrated`、`calibrated_delay1`、`noisy` 三套 plant 的全部标准场景稳定。

## 用户要求与实测结果

- pitch 最低目标不持续振荡：`final_ui_pitch_cycle.csv` 在目标 `-0.4256` 保持约 12.6 s，末 1 s 误差为 pitch `-0.9 mrad`、大 yaw `-0.5 mrad`、小 yaw `-0.6 mrad`；最大 pitch 速度 `2.94 rad/s`，最大 pitch 力矩 `1.95 N·m`；没有触发保护，没有持续振荡。
- pitch 手动扰动恢复：`obs_disturbance_leak3.csv` 在 pitch 施加 `2 N·m`、`0.2 s` 脉冲。pitch 最大误差 `0.295 rad`，脉冲结束后 `1.27 s` 回到 `0.01 rad` 以内、`1.30 s` 回到 `0.005 rad` 以内；小 yaw `0.72 s`、大 yaw `0.25 s` 回到 `0.005 rad` 以内。最大速度为大 yaw `0.75`、小 yaw `1.07`、pitch `4.25 rad/s`；最大力矩为 `0.18`、`0.32`、`3.02 N·m`；没有触发保护。
- 大 yaw 与小 yaw 刚度：生产权重下静态刚度约为大 yaw `4.39`、小 yaw `2.10`、pitch `4.06 N·m/rad`。`2 N·m`、`0.2 s` pitch 脉冲测试中大 yaw 最大误差 `0.007 rad`，小 yaw 最大误差 `0.017 rad`，均快速回稳。
- 100 Hz 与界面异步：`final_ui_pitch_cycle.csv` 走 GUI、C++ 服务与共享内存路径，控制周期均值 `10.0 ms`，90% 分位 `10.001 ms`，99% 分位 `10.006 ms`，最大值 `12.593 ms`；无 GUI 的 `final_pitch_cycle.csv` 控制周期均值 `10.0 ms`、最大值 `10.002 ms`。实车单次求解约 `4.6 ms`。
- 预测轨迹贴合真实轨迹：在目标保持区间，20 步预测位置与真实未来位置的 RMSE 分别为：无 GUI pitch 循环 `3.18 / 1.03 / 3.93 mrad`（大 yaw / 小 yaw / pitch）；GUI 服务 pitch 循环 `3.19 / 1.09 / 2.54 mrad`。含外部 `2 N·m` 脉冲的 12 s 测试中，脉冲瞬间误差上升，20 步 RMSE 为 `4.05 / 3.06 / 28.27 mrad`，脉冲结束后回到毫弧度量级。离线对照中，预测模型包含扰动状态相比不包含时，20 步 pitch RMSE 降到约三分之一。

## 控制器设计

- 目标：方向输入按 `direction * TARGET_RATE * CONTROL_DT` 推进当前目标，并限制在 `TARGET_BOUNDS`；预测区间内所有目标点取当前目标常值。目标始终在控制周期内推进，预测目标不再保留历史窗口。
- 状态与限幅：预测状态取 `observation.angle`、`observation.velocity`、地形与底盘 yaw；`base_acceleration` 当前恒为零，不进入模型。力矩上限为 `TORQUE_LIMIT`，软限位为 `TARGET_BOUNDS` 加减 `LIMIT_MARGIN`。
- 常数输入扰动：求解器的决策变量是施加力矩 `u`，预测模型与代价使用有效力矩 `u + d`，`u` 受 `TORQUE_LIMIT` 约束；求解器接口为 `tcrg_roll_locked_mpc_solve_offset`。
- 扰动观测：用上一拍写入的施加力矩加当前扰动估计，从上一拍状态、地形与底盘 yaw 做一步前向，比较当前实测速度得到速度残差 `r_v`；用当前位形的质量矩阵把 `r_v / dt` 映射为力矩残差，按 `1 - exp(-dt / DISTURBANCE_TIME_CONSTANT)` 更新扰动估计并限制在 `DISTURBANCE_LIMIT`。观测器使用上一拍写入指令，避免 MCU 回读的额外帧延迟进入反馈。
- 扰动泄漏：更新时先乘 `exp(-dt / DISTURBANCE_LEAK_TIME_CONSTANT)`，再叠加本拍力矩残差。静摩擦下常值扰动在静止时不可观；泄漏把扰动估计缓慢拉向零，抑制扰动估计累积到静摩擦边界后产生的缓慢粘滑极限环。该机制会保留毫弧度量级的稳态残差，见“已知边界与遗留”。
- 底盘运动输入滤波：`base_yaw_rate` 与 `base_yaw_acceleration` 先按 `BASE_MOTION_TIME_CONSTANT` 做一阶低通，再进入 MPC 预测、观测器一步前向与预测日志。原始角加速度由差分得到，静止时噪声可达数十 rad/s²；滤波后求解器损失峰值和失稳风险显著下降。
- 启动与复位：用当前位形的 `tcrg_roll_locked_inverse_dynamics` 结果（零速度、零加速度）作为初始上一拍力矩，调用 `tcrg_roll_locked_mpc_set_previous_torque` 清空热启动历史并从该力矩铺满预测区间，避免启动时力矩从零缓慢爬升造成姿态跌落。
- roll 锁定：worker 在创建时读取首帧 `observation.angle[1]`，调用 `tcrg_robot_ipc_set_roll_lock` 开启 IPC roll 固定模式，并以该角度作为求解器锁定角；roll 输出力矩恒为零，roll 固定模式下 IPC 在写入前把 roll 分量置零。实测 roll 约 `0.024 rad`。
- 安全保护：任一关节角速度超过 `ANGULAR_VELOCITY_LIMIT=8.0 rad/s` 时，worker 写零力矩并停止控制线程；求解失败、观测失败与配置错误同样写零力矩并退出。
- 权重组：`ANGLE_WEIGHTS=(4,3,10)`、`VELOCITY_WEIGHTS=(0.08,0.08,0.15)`、`TORQUE_WEIGHTS=(0.02,0.02,0.01)`、`TORQUE_RATE_WEIGHTS=(1.2,1.2,1.5)`、`LIMIT_WEIGHTS=(0,200,200)`。目标全区间使用同一组权重。

## 文件结构

- `python/mpc/ui_mpc_config.py`：全部 MPC 参数与配置说明。
- `include/gimbal_control/ui_mpc_worker.h`、`src/gimbal_control/ui_mpc_worker.cpp`：C++ 控制工作线程。完成 100 Hz 定时、robot IPC、目标推进、roll 锁定、底盘运动滤波、扰动观测、MPC 求解、力矩限幅、角速度保护、预测日志与快照发布。
- `include/gimbal_control/ui_mpc_shared.h`、`include/gimbal_control/ui_mpc_service.h`、`src/gimbal_control/ui_mpc_service.cpp`、`src/gimbal_control/ui_mpc_shared.cpp`：独立 C++ 服务进程与共享内存接口。
- `python/visualization/cpp_mpc.py`：Python 适配层，配置结构与 C 结构体一致，支持同进程 `CppMpcWorker` 与独立进程 `CppMpcService`。
- `python/visualization/controllers.py`：Python 仿真控制器 `MpcController`，与生产控制器保持相同的权重组、目标常值预测、扰动观测、泄漏、底盘运动滤波、roll 锁定与首拍重力矩初始化，用于仿真与测试。
- `python/visualization/ui.py`：界面、pybullet 显示、键盘、日志保存与 C++ 服务客户端；实车 `--robot --mode mpc` 不启动 Python 控制线程。
- `include/gimbal_dynamics/roll_locked_mpc_solver.hpp`、`include/gimbal_dynamics/c_api.h`、`src/gimbal_dynamics/c_api.cpp`、`python/gimbal_dynamics.py`、`python/mpc/controller.py`：三自由度 MPC 的扰动接口、解序列读取、冷启动初始力矩接口及其 Python 绑定。
- `tests/roll_locked_mpc_check.cpp`、`tests/ui_mpc_config_check.py`、`tests/ui_mpc_model_check.py`、`tests/rolling_target_check.py`、`tests/ui_mpc_mpc_offset_check.py`、`tests/ui_mpc_observer_check.py`、`tests/roll_locked_python_check.py`：求解器、配置、目标、扰动接口与观测器校验。
- `CMakeLists.txt`：`gimbal_control` 共享库、`gimbal_control_service` 可执行文件与相关测试目标。
- `ROLL_LOCKED_BRINGUP.md`：已更新控制器、roll 锁定、100 Hz 与接口说明。
- `research/model/REPORT.md`、`research/control/REPORT.md`、`research/bench/REPORT.md`：模型辨识、控制设计与 bench 验证报告；数据保存在 `data/analysis/`。
- `research/lead/`：实车测试与离线分析辅助脚本，目录被 gitignore；包含 `real_clean_test.py`、`real_ui_cpp_pitch_cycle.py`、`sim_production_controller.py`、`tune_observer_stiffness.py` 等。

## 配置

`python/mpc/ui_mpc_config.py` 当前值：

- `MODEL_PATH=data/roll_locked_model_real.npz`，`INERTIA_SOURCE="cad"`，`LOCK_ANGLE=0.0`（实车由 worker 用实测 roll 覆盖）。
- `TARGET_RATE=3.0`，`CONTROL_DT=0.01`，`REFINEMENT=1`，`HORIZON=20`，`MAX_ITER=12`，`TOLERANCE=1e-4`。
- `TORQUE_LIMIT=(6.561, 2.000, 3.992)`，`TARGET_BOUNDS=((-pi, pi), (-0.9822, 0.9346), (-0.4256, 0.1980))`，`LIMIT_MARGIN=0.07`。
- `ANGLE_WEIGHTS=(4,3,10)`，`VELOCITY_WEIGHTS=(0.08,0.08,0.15)`，`TORQUE_WEIGHTS=(0.02,0.02,0.01)`，`TORQUE_RATE_WEIGHTS=(1.2,1.2,1.5)`，`LIMIT_WEIGHTS=(0,200,200)`。
- `DISTURBANCE_TIME_CONSTANT=0.12`，`DISTURBANCE_LIMIT=(0.8,0.8,1.2)`，`DISTURBANCE_LEAK_TIME_CONSTANT=3.0`。
- `BASE_MOTION_TIME_CONSTANT=0.2`，`ANGULAR_VELOCITY_LIMIT=8.0`。

## 构建、同步与测试

本地构建：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target gimbal_control gimbal_control_service -j4
```

本地测试：

```bash
ctest --test-dir build --output-on-failure
python3 tests/ui_mpc_config_check.py
python3 tests/roll_locked_mpc_check.py
python3 tests/ui_mpc_model_check.py
python3 tests/rolling_target_check.py
python3 tests/roll_locked_python_check.py
python3 tests/ui_mpc_mpc_offset_check.py
python3 tests/ui_mpc_observer_check.py
```

车端同步与构建：

```bash
python3 research/robot_ssh.py put python/mpc/ui_mpc_config.py /home/rm1/TorqueControllerForRollGimbal/python/mpc/ui_mpc_config.py
python3 research/robot_ssh.py put src/gimbal_control/ui_mpc_worker.cpp /home/rm1/TorqueControllerForRollGimbal/src/gimbal_control/ui_mpc_worker.cpp
python3 research/robot_ssh.py put include/gimbal_control/ui_mpc_worker.h /home/rm1/TorqueControllerForRollGimbal/include/gimbal_control/ui_mpc_worker.h
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && cmake --build build --target gimbal_dynamics_c gimbal_control gimbal_control_service -j4' --timeout 120
```

同步时头文件、`c_api.h`、求解器头文件与对应源文件需要一起上传并重新构建，避免 C 结构体布局不一致。

实车目标循环，无 GUI：

```bash
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && timeout 45 python3 research/lead/real_clean_test.py --mode pitch_cycle --hold-seconds 1.5 --log data/real_tests/final_pitch_cycle.csv --sidecar data/real_tests/final_pitch_cycle_meta.csv' --timeout 55
```

实车目标循环，GUI 与 C++ 服务：

```bash
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && DISPLAY=:0 timeout 40 python3 research/lead/real_ui_cpp_pitch_cycle.py --log data/real_tests/final_ui_pitch_cycle.csv' --timeout 55
```

实车手动扰动，C++ 同进程 worker：

```bash
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && timeout 45 python3 research/lead/real_clean_test.py --mode disturbance --pulse 2.0 --pulse-seconds 0.2 --pulse-hold 12.0 --hold-seconds 1.5 --log data/real_tests/obs_disturbance_leak3.csv --sidecar data/real_tests/obs_disturbance_leak3_meta.csv' --timeout 60
```

bench 回归：

```bash
python3 research/bench/run_bench.py --configs production --plants calibrated calibrated_delay1 noisy --output-dir data/analysis/bench/runs/final_leak3
python3 research/bench/run_bench.py --configs production --plants harsh
```

## 实测记录

- `data/real_tests/final_pitch_cycle.csv`：无 GUI，目标从当前值抬升到 `0.1980`，再压到 `-0.4256`，各保持约 `1.5 s`。控制周期均值 `10.0 ms`、最大值 `10.002 ms`；pitch 最大速度 `2.81 rad/s`、最大力矩 `2.02 N·m`；末 1 s 误差为大 yaw `-0.9 mrad`、小 yaw `-0.5 mrad`、pitch `-0.8 mrad`；求解损失最大 `0.761`，没有触发保护。
- `data/real_tests/final_ui_pitch_cycle.csv`：GUI 与 C++ 服务，目标上限与下限循环。控制周期均值 `10.0 ms`、90% 分位 `10.001 ms`、99% 分位 `10.006 ms`、最大值 `12.593 ms`；pitch 最大速度 `2.94 rad/s`、最大力矩 `1.95 N·m`；末 1 s 误差为大 yaw `-0.5 mrad`、小 yaw `-0.6 mrad`、pitch `-0.9 mrad`；没有触发保护。
- `data/real_tests/obs_disturbance_leak3.csv`：无 GUI，pitch 施加 `2 N·m`、`0.2 s` 脉冲，随后保持约 `12 s`。脉冲结束后 pitch `1.27 s` 回到 `0.01 rad` 以内、`1.30 s` 回到 `0.005 rad` 以内；大 yaw `0.25 s`、小 yaw `0.72 s` 回到 `0.005 rad` 以内。`5.5 s` 到 `13.5 s` 的保持段误差均值为大 yaw `-1.9 mrad`、小 yaw `-0.5 mrad`、pitch `+0.4 mrad`，峰峰值为 `1.7 / 0.7 / 0.7 mrad`；没有持续振荡。
- bench 生产配置回归：`calibrated`、`calibrated_delay1`、`noisy` 三套 plant 的 8 个标准场景全部稳定，没有持续振荡、保护与力矩饱和；`clean_hold` 目标压到底后到达 `-0.422` 至 `-0.424`（目标 `-0.4256`）。`harsh` 预设（2 拍延迟加 20 ms 执行器滞后）出现失稳，说明总延迟预算约 1 拍。
- 离线与控制分析：`research/control/REPORT.md` 记录了失败轨迹的积分配置复算、积分非线性、频谱与能量、求解器与静力矩分析，以及生产配置的离线对比和预测 RMSE；`research/bench/REPORT.md` 记录了 plant 标定、回放、延迟扫描与 100 Hz 计时；`research/model/REPORT.md` 记录了模型辨识与验证。

## 已知边界与遗留

- 稳态误差与泄漏的折中：静摩擦会使常值扰动在静止时不可观测。泄漏时间常数 `3.0 s` 用于抑制长期粘滑极限环，实测稳态误差在 `0.4` 至 `1.9 mrad` 区间，随位形与静摩擦状态变化。仿真中持续 `0.2 N·m` pitch 常值负载下，启用观测器的稳态误差为 `-3.2 mrad`，未启用观测器时为 `-81.7 mrad`。如果完全关闭泄漏，长时间保持时可能重新出现缓慢粘滑极限环；泄漏时间常数增大到 `4 s` 以上会缩小稳态残差，同时降低对慢速静摩擦滑动的抑制裕量。
- 外部冲击期间的预测误差：预测模型没有外部力矩输入，`2 N·m` 脉冲期间 20 步 pitch RMSE 上升到 `28.27 mrad`，脉冲结束后回到毫弧度量级。持续外力不在当前模型内。
- 目标抬升的末端收敛：目标以 `3 rad/s` 移动，约 `0.15 s` 到达上限；无 GUI 测试中保持 `1.5 s` 后 pitch 误差约 `1.3 mrad`，GUI 测试的 `1.0 s` 保持结束时 pitch 误差约 `12 mrad`。末端收敛受静摩擦突破与观测器带宽限制，延长保持时间会继续减小误差。
- 求解器收敛：快速目标移动时 L-BFGS 可能用满 `MAX_ITER=12`，损失峰值约 `0.7`，收敛标记比例约 `0.3`；当前实测没有出现损失失控或保护。预热启动对输入噪声敏感，底盘 yaw 角速度与角加速度的低通不能绕过。
- 延迟预算：实车控制周期已经达到 `10.0 ms`，求解约 `4.6 ms`；bench 中总延迟达到约 2 拍加 20 ms 执行器滞后时生产控制器失稳。保持 `REFINEMENT=1`，避免在控制线程中加入额外同步、日志阻塞或界面调用。
- 状态输入：`base_acceleration` 目前恒为零；底盘线加速度可用后再进入模型。底盘 yaw 角速度与角加速度使用滤波后的值，原始值仅记录在日志中。
- 测试路径：手动脉冲在 C++ 同进程 worker 上自动测试；GUI 服务路径自动测试覆盖目标上下循环，两者共用同一个控制循环与求解器。服务路径上的手动脉冲没有单独的自动脚本。
- 模型：预测模型使用 `data/roll_locked_model_real.npz` 与 `INERTIA_SOURCE="cad"` 的混合模型；没有额外加入 pitch 重力标定或库仑摩擦前馈。静摩擦由扰动状态观测器补偿。
- 未完成清理：`REAL_PACE_DT` 仍供 Python 仿真环境使用，实车 C++ 路径不读取；Python 控制线程仍用于非 MPC 模式与仿真。`research/lead/` 下的辅助脚本不在版本控制内。

## 安全注意

- `ANGULAR_VELOCITY_LIMIT=8.0 rad/s` 触发时 worker 写零力矩并退出控制线程。手动扰动测试保持在 `2 N·m`、`0.2 s` 量级；`3 N·m`、`0.4 s` 会触发保护。
- 每次上车前确认没有残留的 `ui.py` 与 `gimbal_control_service` 进程，并确认零力矩与安全姿态。当前车端状态为安全静止姿态。
- 实车 worker 以首帧实测 roll 角开启 IPC roll 固定；roll 输出力矩为零。
- 不要用 git 回滚代码；本地改动没有 commit。
