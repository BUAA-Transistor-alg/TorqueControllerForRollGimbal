# 云台控制交接 · 2026-12-19（上海时间）

## 当前设备和工作目录

**roll 已机械锁定，施加力矩会损坏电机。** 四轴发送顺序为大 yaw、roll、小 yaw、pitch。roll 始终使用 `AXIS_MODE_TORQUE_ONLY`，位置、速度、力矩指令和回读力矩必须为零。原始电机角与 0.024 rad 的绝对差须小于 0.006 rad。启用大扰动测试并成功接管后，超过该范围只告警。标定后的等效角 0.0092934 rad 不能用于判断锁是否松动。**pitch 需要支撑，禁止通过全轴纯力矩归零停止控制。**

v34 现场试验结束后已交还电控。v34 结束时的只读检查为模式 `1 1 2 2`，附加力矩全零，原始 roll 约 +0.0245 rad，小 yaw 约 −0.007 rad，原始 pitch 约 −0.242 rad，pitch 支撑力矩约 +0.971 N·m。串口服务 `bcl_serial_comm.service` 在 `/home/rm1/BirdCamLink` 独立运行，本轮未修改或重启。用户确认此前小 yaw 上电顶限位只出现一次，重启后消失，本轮未复现。原因仍未确认，保留末尾的现场证据。

工作目录为 `/home/rm1/TorqueControllerForRollGimbal`，分支 `master`，本次修改的基准提交 `a0027ce`。**v34** 是下文的现场试验编号。[大扰动测试选项](<ROLL_LOCKED_BRINGUP.md#L44-L54>)使用 `--ui-mpc-v8` 协议。roll 角度和速度告警、设备失联后保持只读界面等改动只经过离线验证。先阅读 [AGENTS.md](<AGENTS.md>) 和[现场部署说明](<ROLL_LOCKED_BRINGUP.md>)。v34 现场确认过净空、急停值守、pitch 支撑、负载和静止底盘保持不变、线缆允许正反各两圈及 pitch 全软件行程。

## C++ 独立控制接口

[接口定义](<include/gimbal_control/mpc_controller.hpp>)、[调用示例](<examples/mpc_controller/main.cpp>)和[安装说明](<README.md#L20-L33>)。在用户进程内，`start()` 启动现场控制线程，沿用界面 `--device --mode mpc --no-exit-on-limit` 的三轴控制与交还逻辑，无需另启界面或控制服务。`start_simulation()` 使用静止底盘（`base_yaw` 为零）和三轴前向动力学，`feedback` 为空。大 yaw 目标为世界系方位角 `psi_b = base_yaw + 大 yaw 关节角`，按底盘 yaw 外推换算为关节目标；大 yaw 速度反馈按相对地面的角速度，电机限幅仍按关节速度。新接口仅经过离线验证，本次没有接管设备。

- [序列与发布](<src/gimbal_control/mpc_controller.cpp>)支持启动前提交，`set_targets()` 整体替换大 yaw 世界系方位角与小 yaw、pitch 关节角序列。每次有效解算前进 5 ms，10 ms 的输入点之间线性插值，首个半步使用首点。各轴独立复制末点。大 yaw 目标按当前底盘 yaw 及其外推换算到关节系；`latest()` 同时提供本帧的原始反馈、底盘反解量、40 个控制目标和 20 组同时刻目标与预测，`frequency_hz` 取最近至多 200 个解算间隔。使用 `sequence_id` 判断是否已执行最新提交。
- [完整反馈](<include/gimbal_control/mpc_controller.hpp#L15-L32>)通过 `feedback->all_info` 按值保存 `vis_get_all_info()` 的六组数据，原有 `mcu`、`imu` 字段来自同一次采样。发送前复核不会覆盖控制采样。升级时应同时更新头文件、共享库并重新编译调用程序。
- [实机入口](<src/gimbal_control/ui_mpc_worker.cpp#L1410-L1453>)使用本车内置模型和 CAD 惯量。[参数校验](<tests/mpc_field_parameters_check.py>)将其与界面配置和模型逐项比较。接管与交还通过 `handover` 区分。`ReadOnly` 保留最后一次解算和原时间戳，仅刷新传感器，禁止自动接管。正常停止前先在闭环内返回接管附近并确认静止，调用 `stop()` 后检查交还结果。
- [对外统一接口](<include/RobotController.h>)为 `RobotController`，在 MpcController 上增加拍摄控制输入（`CaptureControl`）和按 MCU、IMU、MPC 分组的状态读取。拍摄通道是否空闲不再阻止接管；接管后由控制器写入拍摄控制，停止时恢复关闭。RobotController/MpcController 为强制控制：不执行控制权、数据时效、roll 回显、目标范围、温度、行程和力矩限幅等异常保护，不申请独占写入锁；设备缺失或反馈异常时使用最近有效状态继续发送，roll 指令始终为零。`gimbal_controllable != 2` 时大 yaw 每拍保持当前实际对地角，小 yaw、pitch 保持当前实际关节角，切回 2 后 1 s 内每拍以当前实际保持值为起点线性插值到控制目标。接口输入与字段说明写在头文件开头。仅经过离线仿真校验，本次没有接管设备。

[三轴联动示例](<examples/mpc_controller/rotation.cpp>)使用[连续目标角](<examples/mpc_controller/rotation.hpp>)计算小 yaw 的余数和 pitch 正弦。`--simulate` 运行三轴动力学，`--device` 会接管实机。默认 1 rad/s 正向旋转 10 s，保留圈数反向回程。只有确认设备可无限同向旋转时才能使用 `--continuous`，此模式按最近等效朝向回程。定时结束或 `Ctrl+C` 请求回程后检查三轴位置和速度，再调用 `stop()` 核实交还状态。示例仅经过离线验证。

## 控制和预测

- [控制线程](<src/gimbal_control/ui_mpc_worker.cpp#L866-L911>)按 200 Hz 计算大 yaw、小 yaw、pitch 力矩，第二个发送通道恒为零。收到的 `set_preview` 是未来 10 至 200 ms 的 20×3 绝对角，返回序列号。[预测](<src/gimbal_control/preview_servo.cpp#L780-L931>)使用控制器副本，当前帧发送力矩后才计算。
- `--device --mode mpc --no-exit-on-limit` 成功接管后，四轴超速、roll 偏离锁定角、小 yaw 或 pitch 原始编码器越界、头部俯仰姿态或角差超限时，MPC 继续施加受限力矩。默认模式、启动检查及 roll 零力矩约束保持有效。过温、小 yaw 或 pitch 原始角度绝对值达到 π、失联、控制权变化、roll 指令或回读异常等会停止控制。界面区分未接管、已确认交还和交还未确认，继续只读观测，反馈恢复后不会自动接管。[离线仿真](<tests/preview_servo_check.cpp#L264-L347>)中，pitch 从 −0.30 和 −0.08 rad 分别受到 +8.5 rad/s 的瞬时速度增量，同时出现 roll 角度和速度告警。原始 pitch 角越过下限 14 帧、上限 7 帧，均恢复目标。仿真未包含机械碰撞。使用[控制日志](<ROLL_LOCKED_BRINGUP.md#L124-L160>)的 `limit_flags` 定位告警。
- [pitch 抗扰](<src/gimbal_control/preview_servo.cpp#L274-L364>)使用最近 21 帧真实反馈。固定目标下，头部与标定电机共同偏离后，按回程速度消减多余积分。两端同时回摆且接近目标时附加制动不超过 0.16 N·m。低速余振的相对速度补偿最多 0.045 N·m。电机停滞且两路平均误差同向时提高积分速率，仍受原有上限和滑动卸载约束。上述补偿在注入和行程制动时停用。v30、v31、v32 和 v34 使用同一套控制参数。
- [固定目标预测](<src/gimbal_control/preview_servo.cpp#L711-L778>)在低漂移时把小 yaw 平滑过渡到近期均值。pitch 先根据共同偏离量、当前头部位置和速度估计快速回摆，电机停下后再估计约 9.1 Hz 的头部余振。快速回摆主要修正 40 至 150 ms，修正幅度不超过 15 mrad。
- [滚动目标预测](<src/gimbal_control/preview_servo.cpp#L84-L132>)按 pitch 目标的二阶差分识别周期和相位，在加速度明显超过整形上限时延拓已知窗口。小 yaw 的[运动预测](<src/gimbal_control/preview_servo.cpp#L884-L894>)使用参考转速、方向和积分，受原有 7 mrad 上限约束。小 yaw 拟合使用 `wide20`、`traverse20`、`arc23`，多圈数据独立验证。

## 本轮实测

[俯仰响应和分时预测误差图](<artifacts/pitch34.png>)。控制记录保存在 `data/field/`，同名加 `raw_` 前缀的是独立串口快照，原始位置使用电机坐标，pitch 控制误差使用标定头部角减目标角。`baseline28`、`baseimpact28`、`baseposes28`、`baseturns28` 均用本轮改动前的 v27 采集。控制和预测分开评估，起始小 yaw、摩擦及积分偏置在各轮间有差异。

### pitch 抗扰与阶跃

脉冲由软件在控制力矩上叠加，最终输出仍受力矩和变化率上限约束。回稳时间从撤除力矩的第一帧开始计，到此后始终在 ±5 mrad 内并且还剩至少 300 ms 的第一帧。峰值与反向超调均取撤除后相对目标的幅值。所有时间为 ms，误差为 mrad。

| 试验和脉冲 | 回稳时间，基线 → v34 | 扰动方向峰值，基线 → v34 | 反向超调，基线 → v34 |
| --- | ---: | ---: | ---: |
| [低位单次](<data/field/repeat34.csv>) +0.75 N·m，65 ms | 400 → 200 | 36.43 → 36.79 | 16.35 → 9.25 |
| [低位连续七次](<data/field/repeat34.csv>) +0.50 N·m，50 ms，间隔约 150 ms | 470 → 80 | 19.49 → 22.98 | 13.94 → 2.49 |
| [接管附近](<data/field/impact34b.csv>) +1.10 N·m | 205 → 210 | 68.18 → 61.07 | 12.69 → 20.13 |
| 接管附近 −1.08 N·m | 180 → 180 | 46.53 → 46.86 | 6.69 → 3.40 |
| [大 yaw 相对 +0.78，小 yaw −0.45 rad](<data/field/poses34.csv>) +1.10 N·m | 475 → 215 | 60.66 → 64.31 | 21.45 → 16.32 |
| 同位置 −1.08 N·m | 180 → 85 | 45.94 → 46.08 | 8.30 → 4.24 |
| 大 yaw 相对 −0.78，小 yaw +0.45 rad，+1.10 N·m | 225 → 225 | 67.73 → 67.69 | 14.74 → 17.58 |
| 同位置 −1.08 N·m | 240 → 200 | 44.80 → 44.00 | 5.75 → 3.67 |

- 低位连续测试目标 −0.390 rad。[复测一](<data/field/repeat30.csv>)、[复测二](<data/field/repeat30b.csv>)和 v34 在最后一个脉冲之后分别用 170、170、80 ms 回稳。200 至 600 ms 误差均方根分别为 1.509、1.597、1.168，基线为 5.350。正向峰值三次均约 23，高于基线。±10 mrad 回稳时间由 140 降到 65 至 70 ms。
- 强脉冲均为 65 ms，正向在 −0.395 rad，负向在 −0.055 rad。两根 yaw 保持接管角度时，施加正向脉冲的[首次测量](<data/field/impact34.csv>)和[复测](<data/field/impact34b.csv>)分别出现 16.20 和 20.13 mrad 的反向超调。[制动时机对照](<data/field/poses33.csv>)在电机先于头部回摆时提前制动，两个偏航位置的反向超调分别达到 24.82 和 20.76 mrad。v34 采用两端共同回摆的制动条件。
- [完整阶跃](<data/field/endpoints34.csv>)从接管位置到 −0.4256 rad，再到 +0.1530 rad，返回 −0.4256 rad 后回接管姿态，各段停稳。自目标切换开始，±10 / ±5 mrad 分别用 255 / 325、470 / 795、460 / 470、285 / 300 ms。上、下行终点最后 200 ms 均差为 +1.90、−1.34 mrad。头部和电机最高速度 2.153、2.183 rad/s，原始 pitch 范围 [−0.3985, +0.1942] rad，最大指令 1.621 N·m。两次完整行程开始后 550 ms 内的 20 点预测误差分别为 3.130、5.928 mrad。

### 20 点轨迹预测

使用主机接收时间，双 yaw 取 `server_time - mcu_age`，pitch 取 `server_time - imu_age`。相同时标只用末帧，在每个未来时刻插值，要求完整覆盖 200 ms。`target*` 是预览采样之后 5 ms 的目标。这里的预测误差均相对未来实测位置计算。每个窗口给出 20 点，以下 RMSE 和绝对误差第 95 百分位均为 mrad。

| 场景 | 20 点 RMSE | 200 ms RMSE | 评价条件 |
| --- | ---: | ---: | --- |
| 撤除扰动后，v27 → v34 实测 | 7.154 → 4.645 | 5.144 → 3.397 | 326 / 323 个完整窗口，20 点第 95 百分位 15.763 → 9.405 |
| 同一批 v34 反馈，v32 → v34 重放 | 5.707 → 4.645 | 3.404 → 3.397 | 323 个窗口，50 ms 为 7.773 → 6.160，100 ms 为 7.226 → 5.809，20 点第 95 百分位 11.399 → 9.405 |
| [大幅正弦](<data/field/edges34.csv>) pitch，v31 → v34 实测 | 3.815 → 3.147 | 6.457 → 3.428 | 九组 3.5 至 11 Hz，含起停。相同外推的[另一轮实测](<data/field/edges32b.csv>)为 2.991 / 3.167 |
| [大 yaw 多圈联动](<data/field/turns34.csv>)，v34 实测 | 1.984 / 2.523 / 2.849 | 3.068 / 3.055 / 3.248 | 大 yaw、小 yaw、pitch 顺序，分别有 3963 / 3963 / 3962 个完整窗口 |
| [相同多圈目标的基线](<data/field/baseturns28.csv>) | 2.057 / 4.720 / 3.064 | 3.250 / 5.548 / 3.420 | 每轴 3957 个完整窗口 |

- 扰动窗口在撤除后前 200 ms 内开始，排除跨越后续力矩脉冲或任一轴目标变化的窗口。20 点误差按所有有效预测点合并计算，重叠窗口不代表独立试验次数。相同输入重放中，三轴力矩、参考和积分逐帧相同，v34 输出与现场记录相符。v34 从撤除 800 ms 后开始的稳定段 RMSE 为 0.150。注入期间 20 点为 19.410，200 ms 由 8.948 增至 9.694。控制器无法预知外力。
- [多圈目标和双 yaw 姿态](<python/acquisition/preview_trials.py>)。大 yaw 正向两圈再反向两圈，双向各 10 s，同时改变小 yaw 和 pitch。实测跨度 1.99931 圈，最大相邻角差 0.01256 rad，2025 组预览均被使用。小 yaw 正、反向 20 点 RMSE 为 2.411、2.625，合并第 95 百分位由 9.812 降至 5.042，10 ms 由 0.683 增至 0.774。
- [六组正式记录](<research/review34.py>)共 20,097 帧控制、39,637 帧独立遥测。每帧写入和反馈快照均匹配。原始 roll 为 0.022003 至 0.025838 rad，指令和回读力矩全零。最长控制周期 6.134 ms，最大计算耗时 0.512 ms。每次独立记录都覆盖交还后至少一秒。[首次强脉冲](<data/field/impact34.csv>)另有 2411 次写入全部匹配，独立反馈少了 3.650 s 附近一帧，主结果取完整复测 `impact34b`。合并两次强脉冲后 403 个窗口的同输入误差为 5.738 → 4.718。

## 后续调试

1. 重点检查 +1.10 N·m 强脉冲的反向超调和连续正向脉冲的首峰。按起始积分、头部与电机相位差、姿态分组，在相同条件下重复评估。优先看峰值、回稳及 200 至 600 ms 余振，单轮回稳较快不能说明整体改善。软件注入力矩未覆盖真实碰撞，移动底盘也未验证。
2. 完整上行阶跃在接近目标后仍慢于下行，继续检查低速停滞和积分释放。大幅高频时参考加速度受限，v34 对整形参考的偏差为 3.723 mrad，预测精度的提升不等同于跟踪能力提升。固定双 yaw 时大 yaw 的微小漂移仍影响预测。滚动日志仅存首个目标，重建窗口存在误差，滚动预测以直接记录为准。
3. 每次接管前核实净空、线缆、急停、负载及以下只读结果。正常结束必须在闭环内回到接管附近并停稳。用户手动测试的[最后一帧](<data/ui_mpc_trace_1797604604154715083.csv#L4626>)原始 pitch 为 +0.267851 rad，`limit_flags=24`。终端随后记录原始 pitch +0.269851 rad，交还后只读采样的头部俯仰角速度绝对峰值为 9.875 rad/s。交还后还出现过 roll 异常，控制日志没有该阶段的读数，具体原因未确定。另一次[实机记录](<data/ui_mpc_trace_1797605804544638007.csv#L1-L5236>)在 26.17 s 后报告 roll 编码器异常。5235 帧中的 roll 指令和回读力矩均为零。该次只记录了标定后的锁定角和零速度，无法区分原始角度偏离和原始速度超限。后续大扰动测试用 `encoder1`、`encoder_v1` 和 `write_encoder1`、`write_encoder_v1` 分别检查控制采样与发送前反馈。重新接管前核查机械锁和电控状态。详见[交还流程](<ROLL_LOCKED_BRINGUP.md#L56-L70>)。禁止在测试期间重编译、并发启动控制程序或用全轴零力矩替代交还。

### 只读检查

[状态程序](<research/status.cpp>)检查空闲模式、时效与 roll 等，小 yaw 原始角度另由[设备读取程序](<python/read_device_state.py>)检查。串口服务管理进程是看门狗，子进程负责串口通信。

```bash
pwd && date --iso-8601=seconds && uptime -s
systemctl show bcl_serial_comm.service -p MainPID -p ExecStart -p ActiveState -p WorkingDirectory
research/status
OPENBLAS_NUM_THREADS=1 python3 -B python/read_device_state.py --samples 3 --period 0.1
```

### 构建和离线复核

本机 CTest 19 项全部通过，包括[三轴联动轨迹](<tests/mpc_rotation_check.cpp>)、联动示例仿真、[异步控制和窗口重算](<tests/mpc_controller_check.cpp>)、[模型参数核对](<tests/mpc_field_parameters_check.py>)、[控制器回归](<tests/preview_servo_check.cpp>)和[多圈轨迹测试](<tests/preview_trials_check.py>)。本地 `research/`、`artifacts/` 和 `data/field/` 由 Git 忽略。下列复核不接管设备，在仓库根目录使用现有 v34 数据与重放库执行。

```bash
export OPENBLAS_NUM_THREADS=1
cmake --build build --parallel 4 && ctest --test-dir build --output-on-failure
python3 -B research/audit_field.py --completed repeat34 impact34 impact34b poses34 endpoints34 turns34 edges34
python3 -B research/hold_review.py baseline28 repeat30 repeat30b repeat34 baseimpact28 impact34b baseposes28 poses34 endpoints34
python3 -B research/pulses/forecast.py --verify --raw --pooled baseline28 baseimpact28 baseposes28
python3 -B research/pulses/forecast.py --verify --raw --pooled repeat34 impact34b poses34
python3 -B research/trial_review.py baseturns28 turns34 endpoints34 edges31 edges34
python3 -B research/review34.py
python3 -B research/field_figure.py
```

[现场运行脚本](<research/run_field.sh>)和[测试流程](<research/field.py#L57-L213>)会接管实机。此前分别运行 `repeat`、`impact`、`poses`、`endpoints`、`turns`、`edges`，独立采集时长分别为 15、17、28、14、28、33 s。前三项通过直接工作线程注入力矩，后三项使用 `--service`。需要使用新的唯一记录名，逐项核验交还和独立遥测。多圈轨迹提交前仅归一化大 yaw，累计圈数按连续角计算。

## 此前上电小 yaw 顶限位的证据

- 18:46:15 主机启动，18:46:29 `bcl_serial_comm.service` 启动。用户观察到切换上位机控制后小 yaw 被推到一边限位。用户说明电控会将向外力矩逐渐减至零，向内力矩仍可用。
- [重启后采集](<data/field/raw_restart28.csv>) 588 帧、[现场确认停用后采集](<data/field/raw_disabled28.csv>) 294 帧。两次 `last_vision_write_time=0`，`host=2`，模式 `1 1 2 2`，四轴附加力矩指令均为零，roll 回读为零。小 yaw 客户端位置约 +5.21247 rad，力矩回读约 −0.139 N·m。第二次 pitch 约 −0.26023 rad，回读约 +1.044 N·m。回读字段不能证明电机是否实际通电。未记录到最初撞向限位的过程。
- 实际服务在独立目录 `/home/rm1/BirdCamLink`。检查[服务默认指令](</home/rm1/BirdCamLink/src/serial_comm/SerialCommServer.cpp#L21-L45>)、[发送循环](</home/rm1/BirdCamLink/src/serial_comm/SerialCommServer.cpp#L151-L220>)、[收发映射](</home/rm1/BirdCamLink/src/com/McuDataPreprocessor.cpp#L6-L41>)和[偏置](</home/rm1/BirdCamLink/include/com/McuDataPreprocessor.h#L43>)。开机未收到写入或超过 1 s 无写入时，服务给小 yaw 和 pitch 发零位置、零速度、零附加力矩的电控内环指令。没有应用写入力矩，位置内环仍可出力。项目内的 `vendor` 副本没有参与本次服务部署。
- **疑似上电后小 yaw 圈数相差一整圈。** 按部署源码，客户端零目标转换到 MCU 坐标为 −0.546097 rad，客户端反馈 +5.21247 还原到 MCU 坐标约 +4.66637 rad。若直接相减，目标减反馈为 −5.21247 rad。若按相邻一圈计算，误差为 +1.07072 rad，方向相反。客户端反馈减去 2π 后为 −1.07072 rad，仍比下限 −1.0522 低约 18.5 mrad。不能仅通过取余、钳位或放宽保护接管。MCU 如何解释目标及圈数尚未证实。
- [独立串口服务备份](<artifacts/birdcamlink-before-yaw28.tar.gz>)含源码、配置、程序和动态库，SHA256 为 `7746dfd30ce245dd0802f240f4673901ce9ff453d5e4b82bccab334cc2304dd7`。保留[此前归档](<artifacts/field-20261216.tar.gz>)。
- 若再次出现异常，禁止越界接管。保留上电、首次反馈、发往 MCU 的角度、圈数、工作模式及指令时标，核对客户端和电控的角度约定。服务在超时前可能保留上一条指令长达一秒，需核实独立电控的姿态保护和回程限速。

## 历史实测（v27）

| 项目 | 结果及边界 |
| --- | --- |
| [正弦](<data/field/sine27.csv>) 与 [补充频点](<data/field/band27.csv>) | 6.5 Hz 目标基波约 8.88 mrad，pitch 由 v24 的约 27.28 降至 v27 的 8.41 mrad。3.5–8.5 Hz 中等幅度正弦增益 0.841–1.015。8.5 Hz 头部振幅约为电机的 2.8 倍，支持结构柔性参与，尚不能定位具体部件。 |
| [大幅正弦](<data/field/edges27.csv>) 与 [方波](<data/field/square27.csv>) | 大幅高频目标明显受速度和加速度限制。七组方波停止后最多 105 ms 进入并保持 ±5 mrad。11 Hz 小 yaw 被动响应仍约 10.5 mrad。 |
| [阶跃](<data/field/stroke27.csv>)、[换向](<data/field/reverse27.csv>)、[周期往返](<data/field/cycles27.csv>) | 阶跃最大约 0.396 rad，峰值速度约 2.09 rad/s，最慢进入 ±5 mrad 用时 690 ms。从下限 −0.4256 发往上限 +0.153 后约 120/185/225 ms 提前返回，下限回稳最慢 870 ms。实机未在上限停留，实际最高约 −0.028 rad。0.27 rad 周期往返停止后最慢 330 ms 进入 ±5 mrad。 |
| [单次脉冲](<data/field/impact27.csv>) | −0.395 rad 处 +1.10 N·m 与 −0.055 rad 处 −1.08 N·m，各约 65 ms。撤除后进入 ±10/±5 mrad 分别为 145/455 和 80/290 ms。属于软件注入力矩，真实碰撞尚未验证。 |
| [连续脉冲](<data/field/repeat27.csv>) 与 [复测](<data/field/repeat27b.csv>) | −0.39 rad 处七次 +0.50 N·m、每次 50 ms，间隔约 150 ms。最后撤除后头部进入 ±10 mrad 用时 230/225 ms，进入 ±5 mrad 用时 **680/670 ms**。200–400 ms 头部仍有约 9.6/9.4 mrad 峰峰值，电机仅约 1.8 mrad。约 660 ms 又出现一次整体滑动。 |
| 预测 | 含起停的连续窗口中，普通正弦、补充频点、大幅正弦的 pitch 全部 20 点 RMSE 分别为 2.980、2.766、3.655 mrad。对应保持当前位置为 28.380、14.386、18.191 mrad。部分高频弱响应区间保持当前位置更准。此前 [arc23](<data/field/arc23.csv>) 三轴联动全 20 点 RMSE 为 2.595、4.884、2.900 mrad。 |

### 历史分析依据

[相对运动分析](<research/physics_review/relative.py>)利用撤除后 150 至 550 ms 独立遥测拟合头部相对标定电机的位移。负扰动及两次连续脉冲末段约 8.89、9.41、9.44 Hz，衰减时间常数约 378、249、259 ms。[固定 yaw 预测分析](<research/yaw_pred_review/evaluate.py>)在三组历史日志上验证了从当前位置过渡到最近 21 帧均值的方法。
