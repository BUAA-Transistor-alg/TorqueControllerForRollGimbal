# 交接：roll 锁定实车 PID 整定、多姿态采集与参数辨识

## 1 当前状态

- 实车 PID 整定完成：小 yaw 目标平滑后不再出现切换目标时的力矩饱和与冲击；大 yaw 已加硬；pitch 保持原有增益并对目标做了平滑。
- 采集完成：平地 48 段，加四组倾斜各 12 段，共 96 段 × 300 点，合并为 `data/roll_locked_data_real.npz`。
- 辨识完成：最终模型为 `data/roll_locked_model_real.npz`，可辨识维数 18 / 44。
- 开环对照图已生成到 `data/plots/`。
- 本机与车上 `data/` 都已放置最终数据与模型；车上没有采集或整定进程，最后写入零力矩。当前实车姿态：大 yaw +0.7745 rad、roll +0.0251 rad、小 yaw +0.0161 rad、pitch -0.2126 rad；坡度 0.0225 rad；底盘 yaw 0.3654 rad。

## 2 目录、Git 与新增文件

- 本机仓库：/home/huhu233/rm2027/TorqueControllerForRollGimbal，分支 main，HEAD 830007b。
- 车上仓库：/home/rm1/TorqueControllerForRollGimbal，HEAD e1d67d3；车上工作区仍有更早的未提交改动，包括四个采集脚本、gimbal_env.py、rl/tracking_env.py 等。
- 本机未提交改动：`include/robot_ipc/chassis_pose.hpp`、`src/robot_ipc/chassis_pose.cpp`、`tests/robot_pose_check.cpp`、`python/params.py`、`python/acquisition/collect_roll_locked_real.py`、`python/acquisition/tune_pid_real.py`。
- 新增脚本：`python/acquisition/merge_roll_locked_real.py`、`python/identification/plot_real_open_loop.py`。
- 车上 C++ 已按本机源码重新编译，11 个 ctest 全部通过；本机 11 个 ctest、`tests/roll_locked_data_check.py` 与 `tests/roll_locked_identification_check.py` 全部通过。
- 车上 `data/` 中保留了各批原始分段文件 `roll_locked_flat_01.npz`、`roll_locked_flat_02.npz`、`roll_locked_tilt_01.npz` 至 `roll_locked_tilt_04.npz`，最终合并文件与最终模型已同步覆盖到车上。
- 旧数据、旧模型（17:45/17:46）和探测数据仍留在车上，辨识只使用最终合并文件。旧的 pitch 映射、旧限位和原始角速度口径的数据不要继续用于模型。

## 3 实车配置、映射与限位

- 关节顺序：大 yaw、roll、小 yaw、pitch；roll 机械锁定；roll 力矩全程为 0，四轴纯力矩；AXIS_TORQUE_LIMIT = [6.561, 6.640, 2.000, 3.992] N·m。
- 手动端点：pitch -0.5256 到 +0.2980 rad；小 yaw -1.0822 到 +1.0346 rad。硬限位在端点内侧收 0.03 rad：小 yaw -1.0522 到 +1.0046 rad，pitch -0.4956 到 +0.2680 rad；roll 保持 -45° 到 +5°；大 yaw 无位置限位。
- 目标范围在硬限位内侧再收 0.07 rad：小 yaw -0.9822 到 +0.9346 rad，pitch -0.4256 到 +0.1980 rad。
- pitch 接收映射：pitch_position = -0.99331875 * raw_angle - 0.08961275，pitch_velocity 同比例；pitch 力矩方向由 pitch_dircetcion = -1 处理；大 yaw 方向 -1；小 yaw 位置偏置 -0.546097；小 yaw 方向不翻转。服务端协议版本 7。
- 这些映射、协议和限位本轮没有改动。

## 4 姿态滤波与采集脚本改动

- `PoseTracker::update` 的关节角速度由相邻两帧修改后关节角按 elapsed 差分，与滤波后的关节角同口径；yaw 角速度和 yaw 角加速度仍由原始 IMU 与关节测量反解。
- roll 固定模式的关节角吸收增加了偏离原始关节角的正则化：`kLockedJointRegularization = 1.0e-2`。roll 固定在约 0.025 rad 时，大 yaw 与小 yaw 转轴近似平行，原吸收会把很小的 tilt 滤波失配沿近奇异方向放大为反相的大幅关节角跳动；正则化后沿该方向的失配留给底盘姿态修正，可稳定吸收的 yaw、pitch 失配仍由关节吸收。
- 新增测试 `check_locked_roll_singular_conditioning`：关闭正则化时大 yaw、小 yaw 偏差约 1.30 rad；开启后小于 0.02 rad。
- `fit_target` 增加 `TARGET_SCALE_TOLERANCE = 1.0e-9`：static 分段平移后的常量目标与实测首点只差浮点舍入，不再因约 1e-17 的偏差被缩放到目标边界。
- 实车采集脚本的节拍修正为每段第一个采样间隔也等待 DT：`deadline = time.monotonic() + DT`。全部 96 段 server_time 差值均大于零。
- 小 yaw 与 pitch 的目标轨迹加入速度、加速度受限的平滑：`SMALL_YAW_TARGET_MAX_VELOCITY = PITCH_TARGET_MAX_VELOCITY = 2.0 rad/s`，`SMALL_YAW_TARGET_MAX_ACCELERATION = PITCH_TARGET_MAX_ACCELERATION = 30.0 rad/s²`，跟踪增益 12 1/s。保持阶段回到小 yaw 0、pitch -0.1 也沿平滑轨迹走。
- 保持阶段、测试阶段与各分段都沿用原有校验：目标起始点检查、实际小 yaw/pitch 越硬限位丢弃重采、逐轴力矩限幅、积分限幅和结束时零力矩。
- 整定脚本 `tune_pid_real.py` 已支持保持/测试两阶段保存、保持阶段限位中止、大 yaw 无位置限位，并修正同样的首采样节拍问题。

## 5 当前 PID 参数

- 大 yaw：kp 6.0，ki 0.8，kd 1.0。
- 小 yaw：kp 4.0，ki 0.3，kd 0.3。
- pitch：kp 8.0，ki 2.0，kd 0.5。
- roll：保持未知使用的原值 4.0 / 0.4 / 0.4；roll 锁定，不参与控制。
- `REAL_PID_INTEGRAL_LIMIT = 4.0`，写入 `python/params.py` 并同步到车上。实车 PID 无前馈。
- 可视化界面 `python/visualization/ui.py` 的 MPC 模式使用 `data/roll_locked_model_real.npz` 的 56 维辨识参数构造控制器模型（默认路径，可用 `--mpc-model` 覆盖）；仿真被控对象仍使用 `GimbalEnv` 的标称模型。

## 6 最终数据与采集分段

- 合并文件：`data/roll_locked_data_real.npz`，形状为 96 段 × 300 点，字段与采集脚本版本 `collect_roll_locked_real/3` 一致。
- 分段来源与随机种子：
  - `roll_locked_flat_01.npz`：24 段，seed 347，坡度 0.012 到 0.020 rad。
  - `roll_locked_flat_02.npz`：24 段，seed 462，坡度 0.013 到 0.023 rad。
  - `roll_locked_tilt_01.npz`：12 段，seed 1979，坡度 0.307 到 0.321 rad，坡向约 -0.86 到 -0.76 rad。
  - `roll_locked_tilt_02.npz`：12 段，seed 576，坡度 0.315 到 0.334 rad，坡向约 +2.19 到 +2.30 rad。
  - `roll_locked_tilt_03.npz`：12 段，seed 2053，坡度 0.286 到 0.314 rad，坡向约 +0.62 到 +0.66 rad。
  - `roll_locked_tilt_04.npz`：12 段，seed 1796，坡度 0.282 到 0.309 rad，坡向约 -2.59 到 -2.49 rad。
- 实际范围：大 yaw -3.6067 到 +1.5308 rad，小 yaw -0.9463 到 +0.9709 rad，pitch -0.4175 到 +0.2431 rad。
- 硬限位余量：小 yaw 下端 +0.1059 rad、上端 +0.0337 rad；pitch 下端 +0.0781 rad、上端 +0.0249 rad；没有违反硬限位。
- 力矩范围：大 yaw -2.574 到 +2.673 N·m，小 yaw -0.725 到 +0.780 N·m，pitch -0.493 到 +2.929 N·m；没有触发逐轴力矩饱和。
- 时间戳：无重复；dt 中位数 0.0102 s，最小 0.0067 s，最大 0.0138 s；初始角速度最大约 0.103 rad/s。滤波后 qdot 与 dq/dt 相关系数为 1.000000。
- 锁定角范围 0.02469 到 0.02574 rad；底盘 yaw 范围 0.534 到 0.873 rad。

## 7 参数辨识与结果

- 命令：

```bash
python3 python/identification/roll_locked_fit.py \
    --data data/roll_locked_data_real.npz \
    --output data/roll_locked_model_real.npz \
    --rank-tolerance 1e-3
```

- 可辨识维数 18 / 44；奇异值谱在第 18 个（2.480e+01，相对 9.3e-3）与第 19 个（6.776e-01，相对 2.5e-4）之间有明显间隙。相对阈值取 1e-3 以保留强可辨识方向；更低阈值会把弱模态纳入，物理修复后质量与惯量偏离实际量级，开环与力矩误差也变差。
- 识别方法为线性最小二乘 + SVD 截断 + 伪惯量锥投影，没有使用梯度下降，因此没有参数迭代曲线或 loss 曲线。
- 模型质量：4.808 / 0.219 / 0.301 / 0.711 kg；阻尼 0.198 / 0.010 / 0.129 / 0.264 N·m·s/rad。
- 线性回归 RMS 残差：大 yaw 0.3541、小 yaw 0.1381、pitch 0.1923 N·m。
- 物理修复后的可辨识坐标偏差 0.2724，最小伪惯量特征值 1.0e-5。
- 物理修复后模型逆动力学力矩与记录力矩的 RMS 残差约 0.96 / 0.77 / 0.30 N·m。
- 开环位置 RMSE：5 步 2.66e-3，10 步 1.17e-2，25 步 6.93e-2，50 步 1.59e-1，100 步 2.83e-1 rad；整段均值 0.828 rad，最大 6.92 rad。短时域误差可用，长时域会因未建模摩擦、间隙与参数误差漂移。

## 8 图像

- `data/plots/open_loop_angles_1s.png`：六组代表段（每批地形一段）前 1 s 关节角对照，实线为原始记录，虚线为开环回放。
- `data/plots/open_loop_angles_3s.png`：同一批代表段整段 3 s 关节角对照。
- `data/plots/open_loop_detail_segXXX.png`：代表段的角度、角速度、力矩 3×3 详细对照；力矩行为记录力矩与模型逆动力学力矩。
- `data/plots/open_loop_error_horizons.png`：全部 96 段按关节和合计的开环位置 RMSE 随 horizon 变化。
- 代表段由脚本按每批倾斜/平地段中 0.25 s RMSE 取中位数选出，当前为段 10、47、53、67、79、95。

## 9 已知限制与后续建议

- 实车残差仍明显高于仿真量级，残差与速度符号相关，摩擦和传动间隙是主要来源；当前模型只有粘性阻尼，不含库仑摩擦。长时域开环漂移与物理修复偏差较大，后续若要用于控制，应补充摩擦项、检查几何/零位或增加锁定角数据。
- 小 yaw 与 pitch 在个别段的上端余量较小（分别 0.0337 与 0.0249 rad），继续采集时需关注。
- 大 yaw 无位置限位，空闲时在电控视觉超时保底状态下会因小 yaw/pitch 内环反作用力等缓慢转动；采集前需读取大 yaw 并选择目标范围不超出已知安全区间的 seed。
- 本次未建立独立验证集，开环指标均在辨识数据上统计；需要验证集时另采数据并使用 `validate_open_loop`。
- 所有改动尚未提交；本机与车上仓库状态不同，不能直接 git pull 覆盖车上工作区。

## 10 常用命令

```bash
cmake --build build -j$(nproc)
cmake --build research/s2c_build -j$(nproc)
ctest --test-dir build --output-on-failure
python3 tests/robot_ipc_python_check.py
python3 tests/roll_locked_data_check.py
python3 tests/roll_locked_identification_check.py

python3 python/acquisition/merge_roll_locked_real.py \
    --output data/roll_locked_data_real.npz \
    data/robot_snapshot/roll_locked_flat_01.npz \
    data/robot_snapshot/roll_locked_flat_02.npz \
    data/robot_snapshot/roll_locked_tilt_01.npz \
    data/robot_snapshot/roll_locked_tilt_02.npz \
    data/robot_snapshot/roll_locked_tilt_03.npz \
    data/robot_snapshot/roll_locked_tilt_04.npz

python3 python/identification/plot_real_open_loop.py \
    --data data/roll_locked_data_real.npz \
    --model data/roll_locked_model_real.npz \
    --output-dir data/plots
```
