# roll 轴锁定现场设备部署流程

## 1 启动前检查

本流程适用于 roll 已机械锁定、使用本车标定参数的云台。上位机控制大 yaw、小 yaw、pitch，关节观测仍按大 yaw、roll、小 yaw、pitch 排列。**roll 的保持依靠机械锁。IPC 始终将 roll 设为 `AXIS_MODE_TORQUE_ONLY`，指令为 0 N·m。** 零力矩指令不表示电机失能。

**本文件的启动检查、控制权、数据时效、温度、行程、roll 回显和力矩限幅等保护适用于界面 `--device --mode mpc` 路径。`RobotController`/`MpcController` 使用强制控制，跳过上述保护并持续尝试写入；roll 指令仍保持 0 N·m。**

- 确认机械锁、负载安装、运动空间和现场急停路径。机械锁松动、原始读数异常或设备与标定不匹配时停止操作。
- 参照[项目构建说明](<README.md>)完成同一版本的 Python 绑定、动态库和 `gimbal_control_service` 的部署。确认 [默认模型](<data/roll_locked_model_real.npz>) 可读、日志目录可写。[界面](<python/visualization/ui.py>)会自动创建控制服务进程。
- 确认 `bcl_serial_comm_server` 正在发布 `/bcl_serial_comm`。电控必须允许上位机控制，快门与镜头加热通道须空闲。开始写入前，小 yaw、pitch 应处于电控内环模式，大 yaw、roll 处于纯力矩零输出模式。
- [IPC 客户端](<src/device_ipc/device_client.cpp>)允许多个读取方。使用本客户端的写入方通过文件锁互斥，其他直接写共享内存的程序可能绕过该锁。接管前还会检查服务端的空闲指令和最近写入时间。有写入记录时，距上次写入至少需要 1 s。发现控制权冲突时停止操作，核实控制来源。

## 2 只读检查与现场入口

### 2.1 只读检查

[状态查看程序](<python/read_device_state.py>)读取实机快照并显示关节角、角速度、回读力矩、底盘姿态、`server_time`、`mcu_age` 和 `imu_age`。以下命令只读取一次，不会接管控制权。

```bash
python3 python/read_device_state.py --samples 1
```

单帧可检查数据是否有限、数据年龄是否正常、roll 回读力矩是否为零。检查时间戳更新情况时需要连续多帧，`--samples` 指定采样次数。普通 `Device` 的姿态观测默认关闭现场标定。机械锁保护使用原始电机反馈，不能根据界面的固定 roll 显示值推断机械锁状态。

### 2.2 启动三轴位置预览

**下列命令会接管实机。** 在仓库根目录执行，完整保留两个参数。单独指定 `--device` 会进入直接力矩模式。`--direct` 仅关闭图形界面，仍可能访问实机。

```bash
python3 python/visualization/ui.py --device --mode mpc
```

[界面配置](<python/mpc/ui_mpc_config.py>)默认启用 `PREVIEW_CONTROL=True`。独立的 [C++ 控制服务](<src/gimbal_control/ui_mpc_service.cpp>)读取本车模型与配置，[工作线程](<src/gimbal_control/ui_mpc_worker.cpp>)启用平地标定映射并检查初始反馈。控制器以当前位形和回读力矩初始化，目标受第 5 节的范围限制。初始状态在目标范围之外时，目标会被限制到最近的边界。

| 按键 | 现场预览模式的操作 |
| --- | --- |
| `1 / 2` | 增加或减小大 yaw 目标角 |
| `5 / 6` | 增加或减小小 yaw 目标角 |
| `7 / 8` | 增加或减小 pitch 目标角 |
| `r` | 清除按键方向和预览序列，按当前位形重新初始化，继续控制 |
| `q` 或 `Esc` | 停止控制并请求交还电控内环 |

按键方向需要持续更新，150 ms 未续期时停止移动键盘目标。松开方向键后保持当前目标。`3 / 4` 无法驱动 roll，`l` 无法改变机械锁，现场预览模式下 `m` 不切换控制器。

### 2.3 大扰动下继续闭环

`--no-exit-on-limit` 仅适用于 `--device --mode mpc`，默认关闭。**下列命令会接管实机。出现运动告警后，MPC 仍会主动施加力矩，可能快速反向回摆。** 确认全行程净空和现场急停可用，身体避开运动范围和夹点。

```bash
python3 python/visualization/ui.py --device --mode mpc --no-exit-on-limit
```

- 首条力矩发送成功后，四轴编码器或估计角速度、头部俯仰速率超过 `8 rad/s`，roll 原始角度与 `0.024 rad` 相差至少 `0.006 rad`，小 yaw 或 pitch 原始编码器超出第 5 节行程时，工作线程和发送前的 IPC 复核均只告警。预览模式下，头部俯仰姿态越过 `[-0.4956, 0.2680] rad`、与标定电机角偏差超过 `0.075 rad` 也只告警。`MPC ACTIVE` 表示继续闭环。`Limits seen` 累计本次会话的告警，终端逐类提示一次。若怀疑机械锁松动，立即按现场急停流程处置。
- 启动检查仍有效。任一电机达到 `65 °C`，小 yaw 或 pitch 原始角度绝对值达到 `π rad`，roll 模式、指令或回读力矩异常，反馈无效、通信或控制超时、控制权冲突或写入被拒绝时，停止控制并按第 3 节处理交还。目标范围、力矩与变化率限制、行程制动保持有效。程序、协议或日志故障仍会报错退出。
- 设备故障后，界面保持 `MPC STOPPED` 和 `READ ONLY`。`NOT ACQUIRED` 表示本次没有接管，`HANDOVER CONFIRMED` 表示已确认交还，**`HANDOVER UNCONFIRMED` 表示交还未确认，设备可能仍在执行上一条力矩指令，请立即核实电控状态**。`NO VALID FEEDBACK` 表示当前无有效读数，模型停留在原处。恢复反馈后只更新显示，不会自动接管。只读期间出现 roll 异常会显示 `ROLL WARNING`，终端分项记录测量值。按 `q` 或 `Esc` 退出，`--direct` 按指定帧数结束。交还未确认返回 `9`，其余设备异常返回 `7`。图形界面约每 20 ms 采样一次，头部俯仰角速度峰值可能低于实际峰值。

## 3 停止与交还控制权

**正常结束前先在闭环内返回接管附近的静止姿态。** 现场曾在原始 pitch 为 `+0.16785 rad` 时触发超时交还，电控自动回程的头部速率达到 `5.32 rad/s`。另一次手动测试在原始 pitch 为 `+0.269851 rad` 时交还，界面只读采样的头部俯仰速率绝对峰值达到 `9.875 rad/s`。保持全行程净空，尤其注意移动部件下方。位置较高或小 yaw 偏转较大时，即使交还前静止也可能发生快速回摆。紧急情况直接按现场急停流程处置。

**禁止通过写入全轴纯力矩零指令停止控制。** 这样会使 pitch 失去电控内环支撑，可能下坠。松开按键、清除预览和界面复位均会继续闭环控制。

1. 正常结束时通过界面退出。控制服务收到停止请求、检测到父进程退出或收到 `SIGINT`、`SIGTERM` 时进入停止流程。工作线程遇到保护错误也会退出控制循环。
2. 工作线程调用 `tcrg_device_ipc_release()`。已写入且仍持有控制权时，客户端将小 yaw、pitch 切换到 `AXIS_MODE_TORQUE_PLUS_PID`，目标位置、目标速度和附加力矩归零。大 yaw 和 roll 保持纯力矩零输出。电控接管后的位置可能发生变化。
3. 客户端等待服务端发布交还指令及更新的 MCU 反馈，并检查 roll 回读力矩。确认窗口为 50 ms。控制权已切换、通信中断或未确认时，界面会报告错误，服务进程可返回退出码 `9`。此时停止操作，按现场安全流程核实电控模式和机械状态，禁止继续发送指令或自动重试。

   确认只覆盖服务端发布与 MCU 数据更新，不能据此认定设备已经停稳。进程突然消失时，串口服务自己的视觉指令超时为 1 s，在此之前可能继续使用先前的力矩。高位全行程失联保护需要电控端独立监测指令时效、维持重力支撑、限制回程速度和力矩变化率，始终保持 roll 零力矩。

[Python 设备接口](<python/device_ipc.py>)的 `Device.release()` 保留读取能力，从未写入和已经交还的句柄不会发送交还指令。`Device.close()` 先请求交还，再销毁句柄。`Device.reset()` 仅复位姿态估计历史。[FieldGimbalEnv.reset()](<python/device_env.py>) 先交还已有控制权，再复位估计并读取实测状态。界面 `r` 使用独立的工作线程复位接口。

控制服务退出码 `7` 表示工作线程报告错误，`9` 表示未能确认交还，`10` 表示日志写入失败。先核实交还和现场机械状态，再查看最后一次快照与终端错误。

## 4 机械锁与标定坐标

| 量 | 本车取值与用途 |
| --- | --- |
| roll 原始编码器角 | 默认模式和首次写入要求与 `0.024 rad` 的绝对偏差小于 `0.006 rad`。大扰动测试成功接管后，控制采样和发送前复核仍检查原始读数，超限只告警。 |
| roll 等效锁定角 | `0.0092934 rad`。现场预览启动时开启[本车平地标定映射](<include/device_ipc/field_calibration.hpp>)，姿态估计和模型使用该值，roll 估计角速度为零。 |
| `LOCK_ANGLE` | 仿真默认值为 `0.0 rad`。现场工作线程从已启用标定的初始观测取得等效锁定角。 |

平地多姿态拟合给出 pitch 位置与速度的映射，并修正随关节位置变化的 IMU 横向投影偏差。两根 yaw 轴的相对倾斜通过关节位置映射补偿，共同倾斜由姿态估计器跟踪。控制状态的大 yaw、小 yaw 来自编码器，pitch 采用标定后的头部姿态。头部陀螺读数扣除底盘与两根 yaw 轴运动对俯仰速率的投影，再与 IMU 姿态差分融合。大 yaw 启动和复位时归一到 `(-π, π]`，随后按相邻帧连续展开。

[设备接口](<include/device_ipc/device_ipc.h>)中的 `set_roll_lock` 与 `clear_roll_lock` 只改变姿态估计约束。写入时，[C 接口](<src/device_ipc/c_api.cpp>)和发包路径始终强制 roll 力矩指令为零。`tcrg_device_ipc_motor_feedback()` 返回最近一次更新对应的原始反馈，供机械保护使用。

[底盘姿态估计](<include/device_ipc/chassis_pose.hpp>)的倾斜低通时间常数默认为 1.0 s，yaw 角 EKF 时间常数默认为 0.2 s。预览控制器根据相邻底盘 yaw 角和实际快照间隔计算角速度与角加速度，两次求导均采用 `BASE_MOTION_TIME_CONSTANT=0.2` 的低通滤波。底盘参考点线加速度当前置零。移动底盘的实机效果尚未验证。

## 5 预览参数与保护

[三轴控制器](<src/gimbal_control/preview_servo.cpp>)按 200 Hz 更新反馈和指令，`kTick=0.005 s`。`CONTROL_DT=0.01 s` 与 `HORIZON=20` 定义外部目标和预测位置的时间间隔与点数。实现将 20 个目标点插值为 40 个 5 ms 步长的目标，结合逆动力学、静态负载与摩擦补偿、位置和速度反馈、有界积分、行程制动及 pitch 电机端相对运动反馈计算力矩。

| 关节 | 允许提交的目标角（rad） | 编码器行程保护（rad） | 力矩绝对值上限（N·m） | 参考速度上限（rad/s） | 参考加速度上限（rad/s²） |
| --- | --- | --- | --- | --- | --- |
| 大 yaw | `[-π, π]` | 连续旋转 | 6.561 | 2.3 | 10 |
| 小 yaw | `[-0.9822, 0.9346]` | `[-1.0522, 1.0046]` | 2.000 | 2.0 | 14 |
| pitch | `[-0.4256, 0.1530]` | `[-0.4956, 0.2680]` | 3.992 | 1.8 | 14 |

[界面配置](<python/mpc/ui_mpc_config.py>)的 `TARGET_RATE=3.0 rad/s` 指键盘请求速率。按键目标受各轴速度与制动距离限制，避免长按后积累过多未完成的行程。控制器按大 yaw、小 yaw、pitch 的顺序限制力矩变化率为 `54、19、60 N·m/s`。小 yaw 和 pitch 的目标按原始编码器边界预留至少 `0.07 rad` 的静态余量。pitch 目标使用标定坐标，向上范围另行收紧。运动中的跟踪偏差和受扰回摆会消耗余量，保护仍独立检查原始编码器和头部姿态。

pitch 参考速度跨过 ±0.045 rad/s 时记录换向。根据间隔平滑调整惯量前馈、摩擦补偿、位置反馈及电机和头部的速度阻尼。单次起动保留正常驱动，连续快速换向时降低激励。保持期间受到扰动时，参考接近静止且接近目标才增加速度阻尼。

- 三轴目标和整形参考稳定至少 21 帧后，使用最近 100 ms 的头部和标定电机位置确认共同偏离。头部回摆接近目标时，按速度消减推动回摆的多余积分。电机也向目标回摆时，额外制动力矩最多 `0.16 N·m`。
- pitch 固定且进入低速区后，相对位移和相对速度均显示余振时，额外相对速度反馈最多 `0.045 N·m`，仍受原有相对反馈限幅约束。两路平均位置都落在容差外且电机持续停滞时允许加快积分，发生滑动后按位移减小过量积分。上述补偿均避开行程制动和诊断力矩注入。

工作线程与 IPC 在运行中检查控制权、拍摄通道、指令回显、反馈时效、行程、温度及角速度。默认情况下任一保护触发即停止控制，按第 3 节处理交还结果。启用 `--no-exit-on-limit` 时，第 2.3 节列出的运动超限在成功接管后改为告警。

- roll 必须处于纯力矩模式，目标位置、目标速度、力矩指令和回读力矩均为零。原始编码器角度按第 4 节检查。
- 四轴电机温度均须低于 65 °C。编码器角速度和受控轴估计角速度的绝对值上限为 8 rad/s。pitch 另检查头部陀螺角速度、姿态行程，以及头部姿态与标定后电机角的偏差，偏差上限为 `0.075 rad`。
- 工作线程要求快照中的 `mcu_age` 和 `imu_age` 均不超过 12 ms，服务端快照距当前时刻不超过 15 ms。控制更新间隔超过 15 ms，或电机、IMU 时间戳倒退或间隔超过 15 ms 时触发保护。IPC 在写入前还会复核原始反馈的时效。

## 6 提交目标与读取预测

[独立 C++17 接口](<include/gimbal_control/mpc_controller.hpp>)在应用进程内运行控制线程。`start()` 会接管设备，始终采用第 2.3 节的运动告警行为。`set_targets()` 接收任意长度的三轴位置序列，每次从首点开始。`latest()` 同时返回原始反馈、解算使用的目标窗口、预测、频率和交还状态。`stop()` 等待交还，结果需按第 3 节核实。具体时序、安装与仿真示例见[使用说明](<examples/mpc_controller/README.md>)。

[Python 传输接口](<python/visualization/cpp_mpc.py>)在已经运行的 `CppMpcService` 或 `CppMpcWorker` 实例上使用。创建这些实例会启动现场控制，禁止为了提交目标再创建第二个控制器。

- `set_preview(points)` 接收形状为 `(20, 3)` 的有限实数数组。每一行是三个关节的绝对目标位置，单位为 rad，列顺序为大 yaw、小 yaw、pitch。第 1 行对应未来 10 ms，第 20 行对应未来 200 ms。输入越界、形状错误或包含非有限值时会拒绝提交。
- `set_preview` 返回提交序号。每次提交替换完整窗口，起点取调用开始时的单调时钟，传输和等待反馈的时间计入窗口年龄。工作线程拒绝无效、超前、倒退或已满 200 ms 的新窗口。单次序列用完后保持末点。大 yaw 按相邻目标的等效角插值。
- 非零方向输入清除预览并从当前整形参考接管，超过 150 ms 的按键不再推进目标。空方向输入保留活动预览。`clear_preview()` 清除预览并保持当前目标，`reset()` 按当前实测位形重新初始化。
- `snapshot()` 的 `prediction_count` 在启动时可以为 0，完整预测为 20 行。`predicted_angle` 相对这次观测给出未来 10 至 200 ms 的角度，三列顺序与输入一致。核对同次快照的 `preview_sequence` 是否等于提交序号。序号为 0 表示未使用带序号的预览。新指令可能覆盖尚未执行的窗口。预测值不能用作传感器反馈。
- 大 yaw 多圈连续旋转时，将每个目标归一到 `[-π, π]`，相邻点之间的转角必须小于 π。控制器按连续角度展开，跟踪误差需保留累计圈数。目标有界不能代替现场线缆、净空和急停检查。
- 连续预览按窗口末端速度和曲率估计后续目标。pitch 快速周期换向且目标加速度明显超过参考上限时，利用已知目标的二阶差分估计周期与相位，只延拓窗口之外的目标。过去 120 ms 与已收到的未来目标存在相似历史片段时，再按头部实测运动的一致程度调整预测。小 yaw 连续运动的修正使用参考速度、偏差和积分，幅值上限为 7 mrad。
- 双 yaw 固定且反馈无明显滑动时，小 yaw 预测在 40 ms 内过渡到最近 21 帧的实测均值。三轴固定、曾经发生较快运动、当前没有注入力矩时，pitch 预测按头部与电机的共同偏离估计快速回摆，电机停稳后估计约 9.1 Hz 的头部余振。这一项修正最多 15 mrad。预测使用当前已知信息，无法预知后续改写目标或突然施加的外力。
- [C 接口](<include/gimbal_control/ui_mpc_worker.h>)的 `tcrg_ui_mpc_worker_set_preview(worker, points, 20)` 使用按行连续排列的 60 个 `double`。传入 `NULL, 0` 清除预览。需要关联序号与时标时使用 `tcrg_ui_mpc_worker_set_preview_at` 与 `tcrg_ui_mpc_worker_snapshot_id`，起始时标为 `CLOCK_MONOTONIC` 纳秒数。独立服务使用 `--ui-mpc-v8` 协议。Python 绑定、控制库和控制服务需要使用同一版本。`tcrg_ui_mpc_worker_stop()` 等待工作线程结束和日志写完，返回值 `2/3/4` 分别表示交还、日志、控制故障，随后调用 `tcrg_ui_mpc_worker_destroy()` 释放资源。

## 7 现场日志与故障定位

通过现场界面启动时，省略 `--log` 会在 `data` 目录生成带唯一纳秒时间戳的 `ui_mpc_trace_<时间戳>.csv`。明确指定路径时，目录必须已经存在，程序会覆盖同名文件。独立调用工作线程接口时，空日志路径会关闭记录。

| CSV 字段 | 含义 |
| --- | --- |
| `time`、`measured_dt`、`server_time` | 经过时间、实际循环间隔与服务端时间戳，单位为秒 |
| `angle*`、`velocity*`、`target*` | 控制状态和当期目标，关节编号 `0/1/2/3` 对应大 yaw、roll、小 yaw、pitch |
| `reference*`、`encoder*`、`encoder_v*` | 三轴整形参考、原始编码器位置和速度，关节编号为 `0/2/3` |
| `calibrated_pitch`、`calibrated_speed` | 按平地映射校正后的电机端 pitch 角度和角速度 |
| `head_pitch`、`head_roll`、`head_pitch_rate` | 头部 IMU 的俯仰角、滚转角与俯仰角速度 |
| `preview_sequence`、`preview_age_ms` | 该帧使用的预览序号和从提交起点起算的年龄。没有预览时分别为 0 与 −1 |
| `rolling_cursor` | 滚动窗口年龄四舍五入到 5 ms 的步数，`-1` 表示未启用滚动外推。插值与预测使用未舍入的实际年龄 |
| `wake_delay_ms` | 控制线程相对预定唤醒时刻的延迟，单位为毫秒 |
| `base_yaw_rate`、`base_yaw_acceleration` | 姿态估计器给出的底盘偏航角速度与角加速度 |
| `filtered_base_yaw_rate`、`filtered_base_yaw_acceleration` | 由连续角度估算、送入控制模型的底盘偏航角速度与角加速度 |
| `torque*`、`readback*` | 本次力矩指令与发送前采样的回读力矩，`torque1` 与 `readback1` 均应为零 |
| `pred_angle0_k`、`pred_angle2_k`、`pred_angle3_k` | 从本行状态预测未来 `10 × k` ms 的三轴位置，`k` 从 1 到 20 |
| `command_ms`、`compute_ms` | 从循环开始到发送指令、到完成预测并准备记录的耗时，单位为毫秒 |
| `mcu_age`、`imu_age` | 电控与 IMU 数据相对快照的年龄，单位为秒 |
| `encoder1`、`encoder_v1` | 仅大扰动测试记录。控制采样时 roll 原始角度（rad）与原始角速度（rad/s） |
| `write_encoder1`、`write_encoder_v1` | 仅大扰动测试记录。发送前复核使用的 roll 原始角度（rad）与原始角速度（rad/s） |
| `limit_flags` | 仅启用 `--no-exit-on-limit` 时增加。记录当前控制帧的告警，`0` 表示本帧没有告警，多项同时发生时按位或合并 |

[告警位定义](<include/gimbal_control/limit_flags.h>)中，`2` 为头部俯仰或投影后的陀螺速率超限，`4` 为关节估计超速，`8` 为头部俯仰姿态超限，`16` 为头部与标定电机角差超限，`64` 为独立 pitch 控制器检测到超速。两次采样的编码器告警分别记录。

| 编码器告警 | 控制采样 | IPC 发送前复核 |
| --- | --- | --- |
| 大 yaw、小 yaw 或 pitch 超速 | `1` | `32` |
| 小 yaw 越界 | `128` | `512` |
| pitch 越界 | `256` | `1024` |
| roll 偏离锁定角 | `2048` | `8192` |
| roll 超速 | `4096` | `16384` |

例如 `1280` 表示两次采样均发现原始 pitch 越界，`10240` 表示两次均发现 roll 原始角度偏离锁定角。快照的 `limit_flags` 按会话累计。计算回稳时间时使用 CSV 的逐帧记录。拒绝写入的控制帧和只读观测不计入控制 CSV。

检查预测误差时，按实际时间戳将各预测点与后续状态匹配。两根 yaw 使用 `server_time - mcu_age`，pitch 使用 `server_time - imu_age`。这些时标对应上位机收到数据的时间。重复时标保留末帧，按时间插值，剔除缺少后续 200 ms 实测数据的窗口。反馈循环每 5 ms 调度一次，预测输出每 10 ms 一个点。`target*` 是预览采样时刻之后 5 ms 的目标，计算同一时刻的跟踪偏差时需要补偿时间差。分析 pitch 偏差时区分 `encoder3`、`calibrated_pitch`、`angle3` 和 `head_pitch`。出现保护错误时保留终端报错、轨迹文件和配置，先核实交还结果，再检查时间间隔、数据年龄、位置、角速度与力矩回读。

## 8 仿真、数据采集与研究入口

### 8.1 离线仿真

不传 `--device` 时，[界面](<python/visualization/ui.py>)使用 [GimbalEnv](<python/gimbal_env.py>)。`--mode mpc` 在此路径使用 [Python 三自由度 MPC](<python/mpc/controller.py>)，按 10 ms 步长推进。`torque`、`pid`、`rl` 可用于仿真研究。以下命令在仓库根目录运行，分别打开仿真界面、生成仿真辨识集和独立验证集。输出文件应与已有记录分开保存。

```bash
python3 python/visualization/ui.py --mode mpc
python3 python/acquisition/collect_roll_locked.py --seed 1 --output data/roll_locked_sim_fit.npz
python3 python/acquisition/collect_roll_locked.py --seed 2 --output data/roll_locked_sim_validation.npz
```

[仿真采集](<python/acquisition/collect_roll_locked.py>)使用静态、阶跃和多正弦参考。四自由度动力学与锁定 roll 的三自由度计算均可通过[动力学 C 接口](<include/gimbal_dynamics/c_api.h>)调用。仿真使用的锁定角、底盘条件和控制周期应随结果归档。

### 8.2 现场采集数据的来源

[三轴 PID 采集](<python/acquisition/collect_roll_locked_real.py>)和 [PID 调参](<python/acquisition/tune_pid_real.py>)都会独立写入实机，不能与现场控制服务并行使用。它们属于专用研究工具，常规启动与验收无需运行。两个脚本从普通 `Device` 的首帧取得 roll 角作为姿态估计约束，未启用预览控制器的平地标定映射。解释历史数据时保留采集当时的锁定角和坐标定义。

- PID 采集默认记录 24 个分段，每段 300 点，周期 10 ms，另有每段 300 点的保持阶段。保持与跟踪阶段检查小 yaw 和 pitch 的行程。实际越界或保持末位置超出目标安全区间时结束整个采集，交还控制权，不会自动重采。完整数据在最后一段结束并交还后保存。
- PID 调参在保持和测试阶段检查限位。越界时交还控制权并中止，保存已采数据与失败阶段。记录了越界状态却未发送力矩的采样点以 `NaN` 标记力矩。
- 两者使用 [现场 PID 参数](<python/params.py>)。普通 `Device` 的四分量指令顺序是大 yaw、roll、小 yaw、pitch，第二分量固定为零。现场预览控制器单独计算三轴力矩。

### 8.3 离线辨识数据格式

[数据读取函数](<python/identification/roll_locked_fit.py>)按每个分段固定底盘姿态回放。辨识数据与独立验证数据应分开保存。核对时间戳、采样间隔、单位、关节顺序、初值、限位和数据是否有限，保持与采集时一致的坐标定义。

| 字段 | 含义 |
| --- | --- |
| `q`、`qdot`、`tau` | 形状均为 `(segments, points, 3)`，三列依次为大 yaw、小 yaw、pitch。`tau[k]` 为从采样点 `k` 到下一采样点的限幅后指令 |
| `locked_angle`、`terrain`、`base_yaw` | 各分段使用的 roll 角、坡度和坡向、底盘 yaw 角 |
| `initial_angle`、`initial_velocity` | 各段首个采样点的三轴位置和速度 |
| `dt`、`points` | 采样间隔和分段点数 |
| `mass`、`com`、`inertia`、`joint_offsets`、`damping`、`gravity` | 采集时使用的模型参数与重力常数 |
| `torque_readback`、`server_time`、`mcu_age`、`imu_age` | 现场分段数据的附加诊断字段，回读力矩与写入指令应按各自时间对应关系分析 |

## 9 离线参数辨识

以下示例只使用第 8.1 节生成的仿真数据，输出路径与现场默认模型分开。

```bash
python3 python/identification/roll_locked_fit.py \
  --data data/roll_locked_sim_fit.npz \
  --output data/roll_locked_sim_model.npz
```

[辨识脚本](<python/identification/roll_locked_fit.py>)默认使用 [CAD 先验](<python/params.py>)。`--geometry` 指定关节安装偏置来源，`--reference` 提供不可辨识方向的参考模型。安装偏置表示平移量，不能用于补偿关节角零位。

脚本从角速度差分求角加速度，内部采样点使用相邻两拍的平均力矩，构造 44 维空间参数回归。奇异值分解确定可辨识子空间，随后对伪惯量进行物理可行性修复。结果保存 56 维 `model`、`spatial`、`basis`、`rank`、`singular_values`、`residual_per_joint`、`residual_rms`、`repair_deviation`、`min_eigenvalue` 和开环回放指标。单一锁定角的数据只能约束相应位形下可辨识的参数组合。

## 10 独立验证集回放

在仓库根目录用第 8.1 节的独立仿真数据回放第 9 节的模型。

```python
import sys
from pathlib import Path

sys.path.insert(0, "python")
sys.path.insert(0, "python/identification")

import gimbal_dynamics as gd
import roll_locked_fit as rlf

raw = rlf.load_raw_model(Path("data/roll_locked_sim_model.npz"))
data = rlf.load_dataset(Path("data/roll_locked_sim_validation.npz"))
with gd.Context(1) as context:
    metrics = rlf.validate_open_loop(data, raw, context)
for horizon in rlf.HORIZONS:
    print(horizon, metrics["horizon_rmse"][horizon], metrics["horizon_max"][horizon])
```

`HORIZONS` 取 5、10、25、50、100。回放程序统计各段从首点开始、截至指定点数的角度 RMSE 与最大误差。对比参考模型、辨识模型与独立验证集时，核对采样间隔、几何参数、锁定角和初始状态。仿真校验只评价对应的模型与数据。

## 11 模型来源与控制器选择

- [模型加载函数](<python/visualization/ui.py>)从[简化仿真模型的近似参数](<data/roll_locked_model_real.npz>)读取长度为 56 的 `model`。其中依次包含 4 个质量、12 个质心分量、24 个惯量分量、12 个安装偏置分量和 4 个阻尼系数。`INERTIA_SOURCE="cad"` 时用 [CAD 参数](<python/params.py>)替换 24 个惯量分量。离线对照可通过 `--mpc-model` 与 `--mpc-inertia` 指定模型和惯量来源。
- [现场预览控制器](<src/gimbal_control/preview_servo.cpp>)使用锁定 roll 的逆动力学计算前馈，使用前向动力学预测三轴位置。速度、加速度、力矩变化率、积分限幅、摩擦和负载参数在该实现中定义。目标范围、力矩上限与预览点数由[界面配置](<python/mpc/ui_mpc_config.py>)传入。
- [三自由度 MPC 求解器](<include/gimbal_dynamics/c_api.h>)与 [pitch 独立控制器](<src/gimbal_control/pitch_controller.cpp>)保留用于研究。C++ 工作线程在 `PREVIEW_CONTROL=False` 时使用 MPC 分支，`PITCH_DEDICATED=True` 时由独立控制器计算 pitch 力矩。MPC 权重、迭代上限、扰动观测器、`NOTCH_*` 和 `DELAY_COMPENSATION_STEPS` 仅在相应的 MPC 实现中生效。默认现场三轴预览直接执行 `PreviewServo`。
- 更换相机、配重、线束、机械锁、编码器、IMU 或驱动器时，重新核实原始反馈范围、几何参数、标定映射和模型适用性。保存对应的模型、参数、验证数据与日志，避免将不同装配或坐标定义的数据混合使用。

## 12 现场部署记录

- [ ] 机械锁与设备标定匹配，现场急停路径可用，运动范围内无人或障碍物。
- [ ] 控制服务、绑定、模型和配置版本一致，确认只存在一个写入方，拍摄通道空闲。
- [ ] 原始 roll 读数符合机械保护范围，标定观测采用等效锁定角，roll 始终为纯力矩模式且指令和回读均为零。
- [ ] 记录实际更新间隔、数据年龄、三轴行程、角速度、指令与回读力矩，以及发生的保护事件。
- [ ] 退出后确认小 yaw、pitch 已交还电控内环，大 yaw 与 roll 为纯力矩零输出。交还结果不明时停止操作并核实设备状态。
- [ ] 保存本次 CSV、控制服务退出状态、标定参数与模型版本。离线仿真结果和现场记录分别归档。
