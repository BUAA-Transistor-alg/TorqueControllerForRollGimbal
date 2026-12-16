# 三自由度云台 MPC 交接说明

## 当前状态

- 工作目录：`/home/huhu233/rm2027/TorqueControllerForRollGimbal`，分支 `main`；本地改动与新增文件都没有 commit。
- 实车目录：`/home/rm1/TorqueControllerForRollGimbal`，SSH `rm1@192.168.1.43`，辅助脚本 `research/robot_ssh.py`。车端已于 2026-12-16 14:24 上线并同步构建本轮控制器（结构模态陷波、Smith 延迟补偿、大 yaw 角度归一化与双轴实测调参）。
- 当前车端无控制进程。最后一次 2.5 N·m 脉冲触发 8 rad/s 保护并写零力矩后，只读状态为大 yaw `-4.2517 rad`（归一化为 `+2.0313 rad`）、roll `+0.0241 rad`、小 yaw `+0.0107 rad`、pitch `-0.2237 rad`；回读力矩为大 yaw `0`、roll `0`、小 yaw `-0.0215 N·m`、pitch `+0.8969 N·m`；slope_angle `+0.0308 rad`，slope_direction `-2.0043 rad`，base_yaw `+0.0334 rad`。机器人静止，控制线程已退出。
- 最终控制器：C++ 工作线程完成 100 Hz 控制，使用单一权重组；没有积分项、固定 pitch 力矩偏置和高低目标权重切换。模型失配与摩擦由 MPC 预测模型中的常数输入扰动状态补偿，扰动观测器使用上一拍写入的施加力矩，并带 `3.0 s` 泄漏时间常数和 `DISTURBANCE_INCREMENT_LIMIT=(0.05, 0.01, 0.01)` 每拍变化率限幅。底盘 yaw 角速度与角加速度先经 `0.2 s` 一阶低通。MPC 输出经过 `5.5/10.7 Hz`、`Q=8`、`-15 dB` 的仅力矩二阶陷波；MPC 初始状态按最近 `DELAY_COMPENSATION_STEPS=1` 拍已写指令加 `d_hat` 前向预测一拍。启动与复位时用当前位形的模型静态重力矩初始化首拍力矩。实车锁定角取首帧实测 roll 角。
- 最新用户 UI trace 为 `data/ui_mpc_trace.csv`（2026-12-15 22:52，154 s），已经归档到本地 `data/remote/ui_mpc_trace_user2.csv`。该 trace 由加入变化率限幅、结构模态陷波与 Smith 延迟补偿之前的版本采集；其中高位目标手动扰动后出现 5.5 Hz pitch 与 11 Hz 小 yaw 振荡，定位为结构柔性模态，见“结构柔性模态建模与控制”。
- 本地完整 `ctest` 为 12/12 通过；Python 校验脚本 10 个通过（含 `tests/ui_mpc_notch_check.py`、`tests/ui_mpc_delay_check.py`、`tests/ui_mpc_yaw_wrap_check.py`）。
- 实车调试结果（2026-12-16，最终配置）：pitch 目标循环（上下限）进入 ±0.01 rad 用时 0.91 s / 0.83 s，末段误差均小于 1 mrad；高位 2.2 N·m、0.2 s 脉冲后 pitch 在 0.92 s 回到 0.01 rad 以内，最大 pitch 速度 5.49 rad/s，无保护；高位 2.0 N·m 交替三脉冲、1.5 N·m 交替三脉冲与低位 2.0 N·m 脉冲均稳定；高位 2.5 N·m、0.2 s 脉冲会触发 8 rad/s 保护并写零力矩。安全实车测试包络取 `2.2 N·m、0.2 s`。

## 用户要求与实测结果

- 用户最新反馈：移除积分与偏置后“响应太慢”，并且 pitch 受到扰动仍然震荡发散。定位为用户 UI trace 中高位目标手动扰动激发 5.5 Hz pitch 与 11 Hz 小 yaw/大 yaw 结构模态；本轮据此完成模态辨识、陷波、权重调整与 Smith 延迟补偿。
- 实车最终配置调试结果（2026-12-16）：pitch 目标循环上下限进入 ±0.01 rad 用时 0.91 s / 0.83 s（旧配置实车为 1.19 s 量级），末段 pitch 误差约 -0.7 mrad；高位 2.2 N·m、0.2 s 脉冲后 0.92 s 回到 0.01 rad 以内，最大 pitch 速度 5.49 rad/s，无保护；高位 2.0 N·m、1.5 N·m 交替三脉冲与低位 2.0 N·m 脉冲均稳定，5.5 至 6.5 Hz pitch 与 9.5 至 12.5 Hz 小 yaw 带内残差在脉冲后迅速衰减到毫弧度量级。高位 2.5 N·m、0.2 s 脉冲会触发 8 rad/s 保护，未作为安全包络。
- 离线最终配置验证（二维模态 plant 与质量耦合 bench）：一拍延迟密集高位脉冲稳定，高位目标阶跃进入 ±0.01 rad 用时 0.51 至 0.67 s；bench `flex_delay1` 与 `flex_delay2` 在 `DELAY_COMPENSATION_STEPS=1` 下稳定。强耦合、频率偏移与低阻尼变体见 `research/control/FLEX_REPORT.md` 与 `research/bench/FLEX_REPORT.md`；实车调参把 pitch 角度权重从离线冻结的 10.5 提到 22，并保留 Td=0.12、Smith 1 拍与陷波。
- 以下实车记录均在加入结构模态陷波、Smith 延迟补偿与大 yaw 归一化之前采集，用于说明基线控制器与旧问题：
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
- 大 yaw 角度归一化：大 yaw 是连续旋转关节，编码器角可以超出 ±π。worker 与 Python 控制器在每次控制前把大 yaw 观测角归一到 [-π, π)，目标初始化与 MPC 状态使用同一等价角；三自由度逆动力学对 yaw 的 2π 平移不变（已验证最大差约 1e-16）。该处理避免了机器人连续旋转到 ±2π 外后，目标初始化被钳位到 +π 造成启动大幅转动；实车大 yaw `-4.2517 rad` 会被等价为 `+2.0313 rad` 并保持，不再与 +π 目标发生冲突。
- roll 锁定：worker 在创建时读取首帧 `observation.angle[1]`，调用 `tcrg_robot_ipc_set_roll_lock` 开启 IPC roll 固定模式，并以该角度作为求解器锁定角；roll 输出力矩恒为零，roll 固定模式下 IPC 在写入前把 roll 分量置零。实测 roll 约 `0.024 rad`。
- 安全保护：任一关节角速度超过 `ANGULAR_VELOCITY_LIMIT=8.0 rad/s` 时，worker 写零力矩并停止控制线程；求解失败、观测失败与配置错误同样写零力矩并退出。
- 权重组：实车调参后为 `ANGLE_WEIGHTS=(4.5,3.3,22.0)`、`VELOCITY_WEIGHTS=(0.08,0.08,0.17)`、`TORQUE_WEIGHTS=(0.02,0.02,0.01)`、`TORQUE_RATE_WEIGHTS=(1.2,1.1,1.2)`、`LIMIT_WEIGHTS=(0,200,200)`，`DISTURBANCE_TIME_CONSTANT=0.12`。目标全区间使用同一组权重。该组权重与仅力矩陷波、Smith 补偿配合，把实车目标循环收敛压到 0.8 至 0.9 s，同时保留 2.2 N·m 脉冲稳定裕量。
- 结构模态陷波：针对实测 pitch 约 5.5 Hz、小 yaw/大 yaw 约 10.7 Hz 的轻阻尼模态，worker 与 Python 控制器在 MPC 输出后对三轴分别串联两个二阶陷波（中心 5.5 Hz 与 10.7 Hz，`Q=8`，`NOTCH_DEPTH_DB=-15`，混合干信号下限 `g=10^(-15/20)`），随后再次限幅到 `TORQUE_LIMIT`。陷波只作用于力矩指令；测量值保持原始，`NOTCH_ON_MEASUREMENT=False`。求解后的预测轨迹记录也按同一陷波与限幅处理后续解序列。复位清除陷波状态；测量陷波代码保留但未启用，合成刚体测试中测量陷波会引入毫弧度量级极限环。
- Smith 延迟补偿：实车 MCU 回读滞后指令一拍，模态脉冲的角加速度起振约 1 至 1.5 拍；`DELAY_COMPENSATION_STEPS=1`。worker 保存最近 8 拍最终指令（含陷波与限幅），每次扰动观测器更新后，用最近 D 拍指令加 `d_hat` 从当前测量状态逐拍前向预测 D 拍，把预测状态作为 MPC 初始状态；求解器第一拍输出仍作为当前指令。`d_hat` 观测器、目标预测、热启动与权重不改；复位清空指令历史。预测日志在延迟开启时前 D 步使用链路中已排队的指令，之后使用当前解序列，使预测轨迹与真实延迟一致。延迟补偿拍数失配 ±1 拍时仍稳定，主要损失响应速度；两拍延迟时把 `DELAY_COMPENSATION_STEPS` 设为 2 可稳定。
- 结构柔性建模边界：模态状态增广 MPC、模态观测器、弹性状态补偿与主动模态阻尼没有进入生产控制器。离线辨识发现观测角包含 PoseTracker 一致性吸收，两频点复留数接近秩 2，4 状态输出型模型留出残差比约 0.78 至 0.79，依赖相位的主动阻尼无法保证正阻尼；当前采用模型频带驱动的陷波与权重/延迟补偿。详见“结构柔性模态建模与控制”及 `research/flex/REPORT.md`、`research/control/FLEX_REPORT.md`。

## 文件结构

- `python/mpc/ui_mpc_config.py`：全部 MPC 参数与配置说明。
- `include/gimbal_control/ui_mpc_worker.h`、`src/gimbal_control/ui_mpc_worker.cpp`：C++ 控制工作线程。完成 100 Hz 定时、robot IPC、目标推进、roll 锁定、底盘运动滤波、扰动观测、Smith 延迟补偿、MPC 求解、结构模态陷波、力矩限幅、角速度保护、预测日志与快照发布。
- `include/gimbal_control/ui_mpc_shared.h`、`include/gimbal_control/ui_mpc_service.h`、`src/gimbal_control/ui_mpc_service.cpp`、`src/gimbal_control/ui_mpc_shared.cpp`：独立 C++ 服务进程与共享内存接口。
- `python/visualization/cpp_mpc.py`：Python 适配层，配置结构与 C 结构体一致，支持同进程 `CppMpcWorker` 与独立进程 `CppMpcService`。
- `python/visualization/controllers.py`：Python 仿真控制器 `MpcController`，与生产控制器保持相同的权重组、目标常值预测、扰动观测、泄漏、底盘运动滤波、roll 锁定、首拍重力矩初始化、结构模态陷波与 Smith 延迟补偿，用于仿真与测试。
- `python/visualization/ui.py`：界面、pybullet 显示、键盘、日志保存与 C++ 服务客户端；实车 `--robot --mode mpc` 不启动 Python 控制线程。
- `include/gimbal_dynamics/roll_locked_mpc_solver.hpp`、`include/gimbal_dynamics/c_api.h`、`src/gimbal_dynamics/c_api.cpp`、`python/gimbal_dynamics.py`、`python/mpc/controller.py`：三自由度 MPC 的扰动接口、解序列读取、冷启动初始力矩接口及其 Python 绑定。
- `tests/roll_locked_mpc_check.cpp`、`tests/ui_mpc_config_check.py`、`tests/ui_mpc_model_check.py`、`tests/rolling_target_check.py`、`tests/ui_mpc_mpc_offset_check.py`、`tests/ui_mpc_observer_check.py`、`tests/roll_locked_python_check.py`、`tests/ui_mpc_notch_check.py`、`tests/ui_mpc_delay_check.py`、`tests/ui_mpc_yaw_wrap_check.py`：求解器、配置、目标、扰动接口、观测器、结构模态陷波频响、Smith 延迟补偿与大 yaw 归一化校验。
- `CMakeLists.txt`：`gimbal_control` 共享库、`gimbal_control_service` 可执行文件与相关测试目标。
- `ROLL_LOCKED_BRINGUP.md`：已更新控制器、roll 锁定、100 Hz 与接口说明。
- `research/model/REPORT.md`、`research/control/REPORT.md`、`research/bench/REPORT.md`：模型辨识、控制设计与 bench 验证报告；数据保存在 `data/analysis/`。
- `research/flex/REPORT.md`、`research/control/FLEX_REPORT.md`、`research/bench/FLEX_REPORT.md`：结构柔性模态辨识、抗模态激励控制设计（陷波、权重、Smith 延迟补偿）与质量耦合柔性 bench 验证；参数与日志在 `data/analysis/flex/`、`data/analysis/control/`、`data/analysis/bench/`。
- `research/lead/`：实车测试与离线分析辅助脚本，目录被 gitignore；包含 `real_clean_test.py`（支持 `flex_sequence` 高位交替脉冲、权重/陷波/延迟补偿覆盖）、`real_ui_cpp_pitch_cycle.py`、模态采集与模态分析脚本、柔性离线评估脚本等。

## 配置

`python/mpc/ui_mpc_config.py` 当前值：

- `MODEL_PATH=data/roll_locked_model_real.npz`，`INERTIA_SOURCE="cad"`，`LOCK_ANGLE=0.0`（实车由 worker 用实测 roll 覆盖）。
- `TARGET_RATE=3.0`，`CONTROL_DT=0.01`，`REFINEMENT=1`，`HORIZON=20`，`MAX_ITER=12`，`TOLERANCE=1e-4`。
- `TORQUE_LIMIT=(6.561, 2.000, 3.992)`，`TARGET_BOUNDS=((-pi, pi), (-0.9822, 0.9346), (-0.4256, 0.1980))`，`LIMIT_MARGIN=0.07`。
- `ANGLE_WEIGHTS=(4.5,3.3,22.0)`，`VELOCITY_WEIGHTS=(0.08,0.08,0.17)`，`TORQUE_WEIGHTS=(0.02,0.02,0.01)`，`TORQUE_RATE_WEIGHTS=(1.2,1.1,1.2)`，`LIMIT_WEIGHTS=(0,200,200)`。
- `DISTURBANCE_TIME_CONSTANT=0.12`，`DISTURBANCE_LIMIT=(0.8,0.8,1.2)`，`DISTURBANCE_INCREMENT_LIMIT=(0.05,0.01,0.01)`，`DISTURBANCE_LEAK_TIME_CONSTANT=3.0`。
- `BASE_MOTION_TIME_CONSTANT=0.2`，`ANGULAR_VELOCITY_LIMIT=8.0`。
- `NOTCH_ENABLE=True`，`NOTCH_FREQ_HZ=(5.5,10.7)`，`NOTCH_Q=8.0`，`NOTCH_DEPTH_DB=-15.0`，`NOTCH_ON_MEASUREMENT=False`，`NOTCH_ON_TORQUE=True`。
- `DELAY_COMPENSATION_STEPS=1`。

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
python3 tests/ui_mpc_notch_check.py
python3 tests/ui_mpc_delay_check.py
python3 tests/ui_mpc_yaw_wrap_check.py
```

车端同步与构建：

```bash
python3 research/robot_ssh.py put python/mpc/ui_mpc_config.py /home/rm1/TorqueControllerForRollGimbal/python/mpc/ui_mpc_config.py
python3 research/robot_ssh.py put include/gimbal_control/ui_mpc_worker.h /home/rm1/TorqueControllerForRollGimbal/include/gimbal_control/ui_mpc_worker.h
python3 research/robot_ssh.py put src/gimbal_control/ui_mpc_worker.cpp /home/rm1/TorqueControllerForRollGimbal/src/gimbal_control/ui_mpc_worker.cpp
python3 research/robot_ssh.py put python/visualization/cpp_mpc.py /home/rm1/TorqueControllerForRollGimbal/python/visualization/cpp_mpc.py
python3 research/robot_ssh.py put python/visualization/controllers.py /home/rm1/TorqueControllerForRollGimbal/python/visualization/controllers.py
python3 research/robot_ssh.py put research/lead/real_clean_test.py /home/rm1/TorqueControllerForRollGimbal/research/lead/real_clean_test.py
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && cmake --build build --target gimbal_dynamics_c gimbal_control gimbal_control_service -j4' --timeout 120
```

本轮 `ui_mpc_config.py`、`ui_mpc_worker.h`、`cpp_mpc.py` 已一起上传并在车端重新构建；后续改动仍需整组上传。`TcrgUiMpcConfig` 当前大小为 384 字节，`notch_enable` 偏移 328，`notch_freq_hz` 偏移 344，`delay_compensation_steps` 偏移 376；Python `cpp_mpc.UiMpcConfig` 与 `research/lead/check_layout.cpp` 已核对一致。车端当前停机，收到通知后再执行。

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

高位目标交替脉冲（复现用户失败场景，先安全幅值 1.5 N·m）：

```bash
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && timeout 45 python3 research/lead/real_clean_test.py --mode flex_sequence --pre-pitch 0.198 --pre-hold 2.0 --pulse 1.5 --pulse-seconds 0.2 --pulse-gap 1.5 --pulse-count 3 --pulse-hold 3.0 --log data/real_tests/flex_seq_1p5.csv --sidecar data/real_tests/flex_seq_1p5_meta.csv' --timeout 55
```

确认 1.5 N·m 稳定后，再按同一命令把 `--pulse` 改为 `2.0` 并保存为 `flex_seq_2p0.csv`。随后跑目标循环与高位向下脉冲：

```bash
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && timeout 45 python3 research/lead/real_clean_test.py --mode pitch_cycle --hold-seconds 1.5 --log data/real_tests/flex_pitch_cycle.csv --sidecar data/real_tests/flex_pitch_cycle_meta.csv' --timeout 55
python3 research/robot_ssh.py run 'cd /home/rm1/TorqueControllerForRollGimbal && timeout 45 python3 research/lead/real_clean_test.py --mode disturbance --pre-pitch 0.198 --pre-hold 2.0 --pulse -2.0 --pulse-seconds 0.2 --pulse-hold 8.0 --log data/real_tests/flex_upper_pulse.csv --sidecar data/real_tests/flex_upper_pulse_meta.csv' --timeout 55
```

bench 回归：

```bash
python3 research/bench/run_bench.py --configs production --plants calibrated calibrated_delay1 noisy --output-dir data/analysis/bench/runs/final_leak3
python3 research/bench/run_bench.py --configs production --plants flex_delay1 flex_delay2 --scenarios high_pulse high_step
```

## 实测记录

- 2026-12-16 最终配置实车调试（本地对应文件在 `data/real_tests/`）：
  - 首次启动时大 yaw 原始角为 `+5.67 rad`，目标被钳位到 `+π`，MPC 启动后大 yaw 大幅转动并触发角速度保护；随后加入大 yaw 角度归一化，重启后大 yaw `-4.185 rad` 等价为 `+2.10 rad` 并保持，目标循环与所有脉冲测试均不再触发起始转动。
  - `final2_pitch_cycle.csv`：目标上下循环，pitch 进入 ±0.01 rad 用时 0.91 s / 0.83 s，最大 pitch 速度 3.23 rad/s、最大 pitch 力矩 1.85 N·m，末段误差均小于 1 mrad，无保护；控制周期 10.0 ms。
  - `final2_upper_pulse_2p2.csv`：高位 `0.198` 施加 `-2.2 N·m`、`0.2 s` 脉冲，最大 pitch 速度 5.49 rad/s、最大 pitch 误差 0.414 rad，脉冲后 0.92 s 回到 0.01 rad 以内，5.5-6.5 Hz pitch 带内残差远低于旧失败 trace，无保护，末段误差 -1.5 mrad。
  - 高位 2.0 N·m 交替三脉冲 `tune_a22_td12_2p0_seq.csv`、1.5 N·m 三脉冲 `tune_a22_1p5.csv`、低位 2.0 N·m 脉冲 `tune_a22_low_pulse.csv` 均稳定；高位 2.5 N·m、0.2 s 脉冲（`final2_upper_pulse_2p5.csv` 等）触发 8 rad/s 保护，写零力矩后机器人静止。安全实车测试包络为 `2.2 N·m、0.2 s`。
- 以下为加入结构模态陷波、Smith 延迟补偿与大 yaw 归一化之前的旧实车记录：
- `data/real_tests/final_pitch_cycle.csv`：无 GUI，目标从当前值抬升到 `0.1980`，再压到 `-0.4256`，各保持约 `1.5 s`。控制周期均值 `10.0 ms`、最大值 `10.002 ms`；pitch 最大速度 `2.81 rad/s`、最大力矩 `2.02 N·m`；末 1 s 误差为大 yaw `-0.9 mrad`、小 yaw `-0.5 mrad`、pitch `-0.8 mrad`；求解损失最大 `0.761`，没有触发保护。
- `data/real_tests/final_ui_pitch_cycle.csv`：GUI 与 C++ 服务，目标上限与下限循环。控制周期均值 `10.0 ms`、90% 分位 `10.001 ms`、99% 分位 `10.006 ms`、最大值 `12.593 ms`；pitch 最大速度 `2.94 rad/s`、最大力矩 `1.95 N·m`；末 1 s 误差为大 yaw `-0.5 mrad`、小 yaw `-0.6 mrad`、pitch `-0.9 mrad`；没有触发保护。
- `data/real_tests/obs_disturbance_leak3.csv`：无 GUI，目标处于低位 `-0.2197`，pitch 施加 `2 N·m`、`0.2 s` 脉冲，随后保持约 `12 s`。脉冲结束后 pitch `1.27 s` 回到 `0.01 rad` 以内、`1.30 s` 回到 `0.005 rad` 以内；大 yaw `0.25 s`、小 yaw `0.72 s` 回到 `0.005 rad` 以内。`5.5 s` 到 `13.5 s` 的保持段误差均值为大 yaw `-1.9 mrad`、小 yaw `-0.5 mrad`、pitch `+0.4 mrad`，峰峰值为 `1.7 / 0.7 / 0.7 mrad`；该目标下没有持续振荡。
- 加入变化率限幅后的高位目标 `0.198`、向下 `2 N·m`、`0.2 s` 脉冲实车测试：`fix_upper_pulse_W1inc.csv`（Td 0.12、W1）脉冲后 pitch 在 `0.39 s` 回到 `0.01 rad` 以内，最大速度 `5.17 rad/s`，没有触发保护；`fix_upper_pulse_td0.06.csv`（Td 0.06、W1）pitch 在 `0.53 s` 回到 `0.01 rad` 以内，最大速度 `4.72 rad/s`；`fix_upper_pulse_a16_td06.csv`（Td 0.06、pitch 角度权重 16）目标阶跃到 `0.01 rad` 内用时 `0.79 s`，脉冲后 `0.68 s` 回到 `0.01 rad` 以内。上述为旧配置的短时脉冲测试，结构模态状态未进入预测模型；最终配置改用结构模态陷波与 Smith 延迟补偿，见“结构柔性模态建模与控制”。
- bench 生产配置回归（旧版本，无陷波与 Smith）：`calibrated`、`calibrated_delay1`、`noisy` 三套 plant 的 8 个标准场景全部稳定，没有持续振荡、保护与力矩饱和；`clean_hold` 目标压到底后到达 `-0.422` 至 `-0.424`（目标 `-0.4256`）。`harsh` 预设（2 拍延迟加 20 ms 执行器滞后）失稳。最终配置的 bench 柔性结果见“结构柔性模态建模与控制”与 `research/bench/FLEX_REPORT.md`。
- 离线与控制分析：`research/control/REPORT.md` 记录了失败轨迹的积分配置复算、积分非线性、频谱与能量、求解器与静力矩分析，以及生产配置的离线对比和预测 RMSE；`research/bench/REPORT.md` 记录了 plant 标定、回放、延迟扫描与 100 Hz 计时；`research/model/REPORT.md` 记录了模型辨识与验证。

## 结构柔性模态建模与控制

- 用户失败 UI trace `data/remote/ui_mpc_trace_user2.csv`（2026-12-15 22:52，154 s）末段手动扰动后振荡主频：pitch `5.52 Hz`，小 yaw 与大 yaw 速度 `11.01 Hz`；早段手动推扰后 pitch `5.40 Hz`、小 yaw `8.84 Hz`。高位目标段 pitch 5.6 Hz 带内 RMS 明显大于低位段；末段 pitch 幅值约 ±0.2 rad，属于大振幅非线性振荡。目标跟踪段主频约 `1.2 Hz`，与结构模态频段分离。
- 2026-12-15 23:14-23:16 完成五组脉冲模态采集：低位正常控制器、低位软控制器、低位强脉冲、高位正常控制器、高位强脉冲。每组包含 pitch、小 yaw、大 yaw 正负脉冲与 pitch+小 yaw 耦合脉冲，100 Hz 记录。数据在 `data/remote/modal_normal_low.csv`、`modal_soft_low.csv`、`modal_strong_low.csv`、`modal_normal_high.csv`、`modal_strong_high.csv`；完整远程数据归档在 `data/remote/real_logs_archive2.tar.gz`。
- 模态辨识结果：存在两个稳定的结构模态频带。pitch 主导模态约 `5.6-6.1 Hz`（不同姿态与激励下 `5.3-6.6 Hz`），高位目标自由衰减阻尼比约 `0.05-0.13`；小 yaw/大 yaw 主导模态约 `9.9-10.6 Hz`（强脉冲下 `9.6-11.0 Hz`），阻尼比约 `0.00-0.06`、多数 `0.02-0.04`。两个频带都同时出现在 pitch 与小 yaw 观测通道，输入耦合强：pitch 力矩脉冲同时激起 pitch 5.9 Hz 与小 yaw 10.4 Hz 振荡，小 yaw 脉冲主要激起 10.4 Hz 频带并在 pitch 上产生约 9.7 Hz 响应。未发现独立的第三个稳定模态。
- 观测链路结论：控制器使用的关节角与速度是 PoseTracker 一致性修正后的量，头部 IMU 振动会被吸收到大 yaw、小 yaw 与 pitch；大 yaw 的 10-11 Hz 观测分量缺少足够的大 yaw 力矩来源，包含明显观测链吸收成分。两频点复留数矩阵均接近秩 2，4 状态输出型模态模型留出残差比约 `0.78-0.79`，每频点秩二模型在物理阻尼下留出速度残差比仍约 `0.51`；至少需要每频点 4 状态、合计 8 个模态状态，或补充载荷与观测链模型。当前日志没有原始编码器角与原始头部 IMU，真实柔性状态无法唯一分离。
- 建模产物：`research/flex/REPORT.md` 给出模态辨识、复留数秩分析、PoseTracker 吸收映射、4 状态 B_i/C_i 与每频点秩二参数、留出指标和 C++ 方程形式；参数在 `data/analysis/flex/flex_modal_output_2mode.npz`、`flex_modal_residue_2mode.npz`、`validation_metrics.json`。由于拟合质量不足，这些模态状态没有进入三自由度 MPC 预测器，也没有用于状态增广控制。
- 控制方案：当前生产控制器用模型频带驱动的仅力矩二阶陷波（5.5/10.7 Hz、Q=8、-15 dB、全轴）衰减结构模态频段的控制激励，配合实车调参权重（pitch 角度权重 22）与 Smith 延迟补偿（`DELAY_COMPENSATION_STEPS=1`）稳定一拍延迟下的高位目标响应；实车目标循环 0.83 至 0.91 s 收敛，2.2 N·m 脉冲稳定。测量陷波、模态观测器、弹性状态补偿、主动模态阻尼与状态增广 MPC 均未启用。离线对比表明主动阻尼对观测相位与输入输出矩阵敏感，当前观测链路下无法保证正阻尼；详见 `research/control/FLEX_REPORT.md`。
- 质量耦合柔性 bench plant：按模态脉冲拟合出 pitch 模态 5.6 Hz、ζ=0.035、α=0.40、模态形状 (0.05, 0.08, 1.0)，小 yaw 模态 10.8 Hz、ζ=0.025、α=0.35、模态形状 (0.14, 1.0, 0.0)；耦合后特征频率约 5.59 Hz 与 10.91 Hz，与实测频带一致。实车 MCU 回读严格滞后指令一拍，脉冲响应角加速度起振约 1-1.5 拍，bench 标定延迟为 1 拍。`research/bench/FLEX_REPORT.md` 给出 final 配置在 `flex_delay1` 与 `flex_delay2` 上的验证：D=1 时高位密集脉冲与阶跃均稳定，`flex_delay2` 阶跃收敛约 0.69 s；两拍延迟时开启 D=2 也可稳定，D 与实测延迟失配 ±1 拍时主要损失响应速度。
- 剩余边界：高位 2.5 N·m、0.2 s 脉冲实测触发 8 rad/s 保护，安全实车测试包络取 2.2 N·m、0.2 s；更强的推压会激发约 5.0-5.25 Hz 的 pitch 模态（落在当前 5.5 Hz 陷波中心之外），并在部分配置下缓慢增长到保护。6.6 Hz 附近高位模态超出 5.5 Hz 陷波的主要衰减带宽；两拍延迟在输出型柔性 plant 上需要 D=2 才能保持干净收敛，bench 质量耦合 plant 上 D=1 仍稳定但最大速度升至约 6 rad/s。
- 采集与分析脚本：`research/lead/collect_modal.py`、`collect_modal2.py`、`analyze_modal.py`；模型拟合脚本在 `research/flex/`；柔性离线控制与 bench 评估脚本在 `research/control/`、`research/bench/`；实车高位交替脉冲测试入口为 `research/lead/real_clean_test.py --mode flex_sequence`。

## 已知边界与遗留

- 稳态误差与泄漏的折中：静摩擦会使常值扰动在静止时不可观测。泄漏时间常数 `3.0 s` 用于抑制长期粘滑极限环，实测稳态误差在 `0.4` 至 `1.9 mrad` 区间，随位形与静摩擦状态变化。
- 结构模态：当前控制器通过 `5.5/10.7 Hz`、Q=8、-15 dB 仅力矩陷波、实车调参权重（pitch 角度权重 22，Td=0.12）与 Smith 延迟补偿抑制实测 pitch `~5.5-6.6 Hz` 与小 yaw/大 yaw `~9.6-11.0 Hz` 模态；模态状态增广预测与主动阻尼未启用，原因是观测角含 PoseTracker 一致性吸收、4 状态输出型模型留出残差比约 `0.78-0.79`。实车已验证目标循环 0.83 至 0.91 s 收敛、2.2 N·m 脉冲稳定；剩余边界为 2.5 N·m 脉冲触发 8 rad/s 保护、约 5.0-5.25 Hz 强推压模态增长、6.6 Hz 高频模态以及两拍以上延迟。仿真中持续 `0.2 N·m` pitch 常值负载下，启用观测器的稳态误差为 `-3.2 mrad`，未启用观测器时为 `-81.7 mrad`。如果完全关闭泄漏，长时间保持时可能重新出现缓慢粘滑极限环；泄漏时间常数增大到 `4 s` 以上会缩小稳态残差，同时降低对慢速静摩擦滑动的抑制裕量。
- 外部冲击期间的预测误差：预测模型没有外部力矩输入，`2 N·m` 脉冲期间 20 步 pitch RMSE 上升到 `28.27 mrad`，脉冲结束后回到毫弧度量级。持续外力不在当前模型内；Smith 延迟补偿后的预测日志已按链路中排队指令处理前 D 步。
- 目标抬升的末端收敛：旧配置实车目标以 `3 rad/s` 移动，约 `0.15 s` 到达上限；无 GUI 测试中保持 `1.5 s` 后 pitch 误差约 `1.3 mrad`，GUI 测试的 `1.0 s` 保持结束时 pitch 误差约 `12 mrad`。最终配置实车高位目标循环进入 ±0.01 rad 用时 0.91 s / 0.83 s，高位 2.2 N·m 脉冲后 0.92 s 回到 0.01 rad 以内；离线输出型柔性 plant 一拍延迟阶跃为 0.51 s，质量耦合 bench 约 0.63 s。末端收敛受静摩擦突破、观测器带宽、延迟补偿 D 与目标移动末端的静摩擦状态影响。
- 求解器收敛：快速目标移动时 L-BFGS 可能用满 `MAX_ITER=12`，损失峰值约 `0.7`，收敛标记比例约 `0.3`；当前实测没有出现损失失控或保护。预热启动对输入噪声敏感，底盘 yaw 角速度与角加速度的低通不能绕过。
- 延迟预算：实车控制周期已经达到 `10.0 ms`，求解约 `4.6 ms`；MCU 回读严格滞后指令一拍，脉冲角加速度起振约 1-1.5 拍。Smith 延迟补偿取 `DELAY_COMPENSATION_STEPS=1`：质量耦合 bench 上一拍延迟密集脉冲最大速度约 3.6 rad/s、阶跃约 0.63 s，两拍延迟时 D=1 仍稳定、阶跃约 0.69 s；输出型柔性 plant 上两拍延迟需要 D=2 才能保持干净收敛。bench 中额外执行器滞后达到 20 ms 时出现持续振荡，延迟边界约 1.5-2 拍。保持 `REFINEMENT=1`，避免在控制线程中加入额外同步、日志阻塞或界面调用。
- 状态输入：`base_acceleration` 目前恒为零；底盘线加速度可用后再进入模型。底盘 yaw 角速度与角加速度使用滤波后的值，原始值仅记录在日志中。
- 测试路径：手动脉冲在 C++ 同进程 worker 上自动测试；GUI 服务路径自动测试覆盖目标上下循环，两者共用同一个控制循环与求解器。服务路径上的手动脉冲没有单独的自动脚本。
- 模型：预测模型使用 `data/roll_locked_model_real.npz` 与 `INERTIA_SOURCE="cad"` 的混合模型；没有额外加入 pitch 重力标定或库仑摩擦前馈。静摩擦由扰动状态观测器补偿。
- 未完成清理：`REAL_PACE_DT` 仍供 Python 仿真环境使用，实车 C++ 路径不读取；Python 控制线程仍用于非 MPC 模式与仿真。`research/lead/` 下的辅助脚本不在版本控制内。

## 安全注意

- `ANGULAR_VELOCITY_LIMIT=8.0 rad/s` 触发时 worker 写零力矩并退出控制线程。实车安全测试包络为 `2.2 N·m`、`0.2 s`：高位 2.2 N·m 脉冲已两次稳定，高位 2.5 N·m、0.2 s 会触发保护并写零力矩。手动扰动测试保持在包络内，首次复测可按 1.5 → 2.0 → 2.2 N·m 递增；`3 N·m`、`0.4 s` 会触发保护。
- 实车力矩延迟与模态频率可能偏离离线数据；`real_clean_test.py` 支持 `--notch-q`、`--notch-depth`、`--notch-freqs`、`--delay-compensation-steps` 与权重覆盖。若高位扰动或密集脉冲出现持续振荡，先降低脉冲幅值，采用 bench 的保守组合 `--notch-q 6 --notch-depth -20 --notch-freqs 5.5 10.7`，并检查延迟补偿拍数是否与实测延迟一致；不要同时改多个参数。
- 每次上车前确认没有残留的 `ui.py` 与 `gimbal_control_service` 进程，并确认零力矩与安全姿态。车端当前停机，远程可以关闭；收到用户通知后再同步与构建。
- 实车 worker 以首帧实测 roll 角开启 IPC roll 固定；roll 输出力矩为零。
- 不要用 git 回滚代码；本地改动没有 commit。
