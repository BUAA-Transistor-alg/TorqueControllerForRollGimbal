# 交接说明（2026-12-16 18:15，8.24 Hz 问题未解决）

## 当前状态

- 工作目录：`/home/huhu233/rm2027/TorqueControllerForRollGimbal`；没有 git 提交。原 `HANDOVER.md` 被删除，本文件是重新写的现场交接。
- 实车 `/home/rm1/TorqueControllerForRollGimbal`：18:12 之后 SSH `192.168.1.43:22` 不可达（可能已关机）。上线后先只读运行 `python3 python/read_robot_state.py --period 0.05 --samples 1`，确认零力矩、无残留控制进程。
- 最后一次可确认的车端构建：yaw-only 三自由度求解器、独立 pitch 控制器、pitch 参考整形 `a_max=15 rad/s²`、`v_max=2.0 rad/s`、preview 方向取参考速度方向、`torque_rate_limit=8.0`、pitch notch 关闭、yaw 权重 `(12,9,22)`/`(0.3,1.0,1.2)`。最后测试后一次 full3DOF 低目标推压保护、一次 dedicated 低目标推压，之后 SSH 失联；最终姿态未再确认。
- 本地源码已恢复到已知可用配置并重建；`ctest` 13/13 通过、Python 校验 11 项通过、pitch C++/Python 对照通过。8.24 Hz notch 实验只改过本地 header，已恢复 `kNotchEnable=false`、`kNotchFrequencies={5.5,10.7}`，未上车。

## 已解决并实测

- **快速切换 pitch 目标**：根因是 worker 把 raw 方向传给 preview hold2；参考整形后 raw 方向仍 5～8 Hz 翻转，LQR 预览目标反复 ±0.06 rad，激励 7～8.5 Hz 振荡和力矩饱和。修复为 preview 方向取整形参考速度方向。trace1745 目标回放逐点：修复前 3～8 Hz 速度 RMS 0.574、maxV 6.76、饱和 23 拍；修复后 0.174、maxV 2.33、饱和 0；5.80～6.20 s q -0.182→-0.412、v -1.61→+0.11、u 0.39～1.09 N·m。
- **yaw 收敛/小 yaw 1 Hz 振荡**：三自由度求解器 yaw-only（pitch 权重/限幅=0，实际 pitch 力矩加 d_hat 作 offset，pitch 先算）；yaw 权重 H。实车目标切换大 yaw 0.45～0.56 s、小 yaw 0.79～0.82 s（旧 1.1～1.4 s / 1.2～1.35 s），小 yaw 保持 1 Hz 振荡消失。
- 高位 2.0 N·m 交替三脉冲、2.2/2.5 N·m 单脉冲、低位 5 Hz 2.5 N·m 推压与 2.5 N·m 单脉冲通过已测工况；target cycle settle 0.53/0.42/0.29 s（±0.01），±0.005 为 0.56/1.10/0.31 s。

## 未解决：低目标/小 yaw 偏置 8.24 Hz 振荡

- `data/real_tests/ui_mpc_trace_1802.csv` 86.4～91.3 s：pitch 目标 -0.4256、small yaw -0.565、big yaw -2.03 均不变，pitch 持续 8.24 Hz 振荡：q -0.584～-0.282、vmax 7.01 rad/s、u 饱和 ±3.99、饱和 19 拍；small yaw 同样 8.24 Hz ±0.02 rad。完整逐点：`data/analysis/pitch/trace_1802_burst_points.txt`。
- 实车复现：低位形（big -2.03、small -0.52～-0.59、pitch -0.4256）5 Hz 2.5 N·m 推压 4 s：`data/real_tests/lowpose_push2p5.csv`，q -0.576～-0.199、vmax 7.45 rad/s，推压期间大幅振荡、结束后约 2 s 衰减；完整逐点 `data/analysis/pitch/lowpose_push2p5_trajectory_100hz.txt`。2.0/2.5 N·m 单脉冲产生长瞬态（`lowpose_pulse2p0b.csv`、`lowpose_pulse2p5.csv`，maxV 5.9/7.0），不自持。
- 对照：同位形 full3DOF 5 Hz 2.5 N·m 推压直接保护（`lowpose_push2p5_f3d.csv`）；旧 yaw 权重同样 8.24 Hz（`lowpose_push2p5_oldyaw.csv`）。独立 pitch 不保护但压不住 8.24 Hz。
- 低目标 plant 线性模态为 pitch 5.82 Hz、small yaw 12.2 Hz，没有 8.24 Hz；8.24 Hz 很可能来自闭环/饱和极限环或未建模执行/结构链。burst 期间 mean(u3*v3)=-4.56（平均耗能但力矩饱和）。已排除 raw preview、a15/v2、rate8、yaw H 作为唯一原因。
- 尚未找到消除该位形 8.24 Hz 的修改。pitch-bench/pitch-control 的 bench 在该低目标 5 Hz 推压下只有 maxV 2.94、无 8.24 Hz，未复现实车；需先对齐低目标 plant/摩擦/饱和/执行链。

## 安全限制

- 低目标 -0.4256 且 small yaw 约 -0.5 时避免强力/持续手动推压（尤其 5 Hz 附近）；当前会 8.24 Hz 大振幅振荡，full3DOF 会保护。
- 重复/交替脉冲只在 small yaw 接近 0 的已测工况验证（≤2.2 N·m、0.2 s）；small yaw 偏离 0 约 0.55 rad 时 2.0 N·m 三脉冲 maxV 7.64 rad/s，建议 ≤1.5 N·m 或先回中。
- 单脉冲 2.5 N·m、低位 5 Hz 2.5 N·m 推压结论不覆盖上述低目标小 yaw 偏置位形。
- 每次上车前确认无残留 `ui.py`、`gimbal_control_service`；不要用 git 回滚代码。

## 下一步

1. 先解决低目标 8.24 Hz：对齐 bench（当前 bench 不复现）；检查闭环 fast mode/饱和/rate/小 yaw 耦合/低目标结构；候选方向：降 LQR 带宽或改模态反馈、第二模态/带通阻尼、8.24 Hz 参考/力矩 notch（需实车逐点验证）、小 yaw 协同阻尼；保持高位 2.0 三脉冲/2.5 单脉冲/5 Hz 推压安全。
2. 每次实车测试必须保存并逐点读完整 100 Hz 轨迹；`research/lead/dump_compact_trajectory.py` 可转紧凑逐点文件；`real_clean_test.py` 支持 `pitch_replay`/`yaw_switch`/`pitch_switch`。
3. 远程恢复后先同步本地源码与 HANDOVER，再只读确认状态、重建；不要先测试。

## 关键文件

- 实现：`src/gimbal_control/ui_mpc_worker.cpp`、`include/gimbal_control/pitch_params.hpp`、`include/gimbal_control/pitch_controller.h`、`src/gimbal_control/pitch_controller.cpp`、`python/visualization/pitch_controller.py`。
- 配置/测试：`python/mpc/ui_mpc_config.py`、`tests/pitch_controller_check.cpp`、`tests/ui_mpc_pitch_check.py`。
- 数据：`data/real_tests/ui_mpc_trace_1745.csv`、`ui_mpc_trace_1802.csv`、`lowpose_push2p5.csv`、`lowpose_pulse2p5.csv`、`lowpose_pulse2p0b.csv`、`replay_refdir_a15v2.csv`、`final_replay_trajectory_100hz.csv`。
- 报告：`research/pitch/rapid/REPORT.md`、`research/pitch/lowpose/pc_lp_analysis.log`、`research/pitch/yaw/REPORT.md`、`research/pitch/switch/REPORT.md`、`ROLL_LOCKED_BRINGUP.md`。
