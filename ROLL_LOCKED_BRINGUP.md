# roll 轴锁定现场设备部署流程

## 1 起点与结果

本文件从现场设备交付状态开始：roll 关节已经由机械机构锁定，电控与上位机通信正常，上位机能够接管四个关节的纯力矩控制。机械锁紧机构的检查与装配质量不属于本流程的范围。

部署完成后需要交付：

- 新交付云台的 56 个原始参数模型，物理可行，在验证数据上的分时间步开环误差满足第 10 节门槛；
- 控制器按三自由度模型运行，roll 力矩恒为 0，其余三轴逐轴限幅；
- 采集数据、模型文件、配置与验收记录归档。

## 2 阶段

```mermaid
flowchart TD
    A[接管与通信] --> B[锁定角与坐标状态]
    B --> C[先验参数与离线校验]
    C --> D[静态力矩检查]
    D --> E[底盘姿态滤波整定]
    E --> F[现场设备数据采集]
    F --> G[参数辨识]
    G --> H[模型校验]
    H --> I[控制器接入]
    I --> J[现场设备验收]
```

每个阶段的检查项全部通过后才进入下一阶段。

## 3 接管与通信

### 3.1 接管

- 上位机通过 `write_torque` 接管四个关节的纯力矩控制。每次写包把四个轴（含 roll）的模式设为 `AXIS_MODE_TORQUE_ONLY`，目标位置与目标速度写 0（[device_client.cpp:44](src/device_ipc/device_client.cpp#L44)）。
- 接管之后的所有阶段，roll 力矩都写 0，roll 轴的保持由机械锁承担。0 力矩指令不等于电机失能，roll 电机仍在使能状态下按 0 力矩闭环。
- 接管时先写零力矩；`FieldGimbalEnv.reset()` 会写零力矩并读取一个数据帧。
- 仓库的仿真后端在 roll 锁定时丢弃第 2 个力矩分量（[gimbal_env.py:194](python/gimbal_env.py#L194)），现场设备后端不会丢弃；`set_roll_lock` 之后 IPC 在写入电控之前把 roll 分量置零（[roll_torque.hpp](include/device_ipc/roll_torque.hpp)），控制器与采集程序即使给出非零值也发不出去。控制器与采集程序仍按 0 写，便于状态记录和两个后端保持一致。

### 3.2 通信自检

- 创建 `Device`，连续调用 `update` 1000 次，检查 `angle`、`velocity`、`torque` 全部有限，`server_time` 单调递增，不出现超时错误。
- 记录 60 s 静止数据，统计相邻数据帧的 `server_time` 间隔、`mcu_age` 与 `imu_age` 的分布。采集程序的超时阈值设为自检中正常值上界的 2 倍。
- `write_torque` 写零力矩后，`observation.torque` 各分量应在零附近；逐步施加小力矩，确认回读值与指令一致。
- 在台架上确认急停与失能路径：任意时刻切断后四轴输出零力矩；确认上位机异常退出时电控的行为（零力矩或失能）。

### 3.3 力矩通道

- 采集记录的三轴力矩 `tau` 取每个控制周期写入的限幅后指令，它对应从该采样点到下一个采样点的区间。`observation.torque` 的回读值另存为附加字段，用于检查电控执行、逐轴限幅与通道延迟。
- 回读相对指令存在固定延迟时，按延迟把回读移位后再比较；辨识使用与状态时间对应的写入指令。
- 控制器与采集程序按 [params.py](python/params.py) 的 `AXIS_TORQUE_LIMIT` 逐轴限幅：大 yaw 6.561、roll 6.640、小 yaw 2.000、pitch 3.992 N·m。roll 上限在这里只作为通道约束，实际指令恒为 0。
- `FieldGimbalEnv` 的统一兜底限幅默认 10 N·m，高于四轴上限，不能代替逐轴限幅。
- 首次接管把兜底限幅临时降到 1 N·m 以内，完成第 4 节的状态检查后恢复为默认值 10 N·m。

## 4 锁定角与坐标状态

### 4.1 锁定角

- `reset()` 之后的第一帧姿态滤波尚未生效，`angle` 是原始关节角。在静止状态用 `FieldGimbalEnv.reset()` 返回的 `angle[1]` 作为锁定角 $\theta_r$（直接使用 `Device` 接口时，`reset()` 后第一次 `update` 的结果相同），调用 `device.set_roll_lock(θ_r)`；此后 `angle[1]` 恒等于 $\theta_r$，`velocity[1]` 接近零。
- `set_roll_lock` 同时开启 IPC 的 roll 力矩屏蔽：之后每次 `write_torque` 的 roll 分量在写入电控前被置零，任何调用方都发不出非零 roll 力矩；`clear_roll_lock` 恢复写入。本拍摄车全程锁定，不调用 `clear_roll_lock`。设置之前只写零力矩，屏蔽从设置之后生效。
- 采集与控制使用同一个 $\theta_r$；每段数据的 `locked_angle` 记录这个值。
- 现场设备只有一个锁定角时，全部数据共用这个值；交付状态能更换锁定角时，每个角度都按同样方式读取并记录。
- roll 的零位与方向由交付状态保证，上位机不给 roll 施加测试力矩，只使用读数。模型按 DYNAMICS.md 定义零位：$\theta_2=0$ 时 roll 轴与上一级轴平行同向；采集与控制使用同一零位定义下的 $\theta_r$。

### 4.2 坐标与符号

- 世界系 x 向右、y 向前、z 向上；关节顺序为大 yaw、roll、小 yaw、pitch；关节轴 $a_1=(0,0,1)$、$a_2=(0,1,0)$、$a_3=(0,0,1)$、$a_4=(1,0,0)$；正力矩绕 $+a_j$。
- 三个受控关节的方向：逐个关节施加小幅正力矩，确认角速度与 $+a_j$ 同向。roll 在锁定状态不加力矩，方向由交付状态保证。
- 零位：三个受控关节回到机械零位时编码器读数应为 0（在编码器量化误差内）。存在固定偏置时，在电控或上位机统一修正，采集、姿态滤波与控制使用同一套角度。
- 安装偏置 o1..o4 是相邻轴之间的平移量，不能用于补偿关节角的零位。
- 头部 IMU 的姿态与安装方向在姿态滤波阶段用静止数据检查。

### 4.3 时间

- `server_time` 单调，相邻数据帧间隔在 10 ms 附近；抖动超过自检上界的时段不采集。

## 5 先验参数与离线校验

- 按新交付云台 CAD 质量属性填写 [params.py](python/params.py) 的 `MASSES`、`COM`、`INERTIA`、`JOINT_OFFSETS`、`DAMPING`、`GRAVITY`；按电控更新 `AXIS_TORQUE_LIMIT`；按机械更新 [gimbal_env.py](python/gimbal_env.py) 的 `JOINT_LIMITS` 与 PID 增益初值。
- 检查参数物理可行：质量为正；每个刚体的 3×3 惯量对称正定并满足三角不等式；由 $(m,h,I_o)$ 组装的 4×4 伪惯量矩阵半正定。
- 关节安装偏置 o1..o4 由 CAD 或装配测量给出。辨识过程不更新安装偏置，装配与 CAD 的偏差会直接进入回归矩阵。
- 阻尼初值 0.01 N·m·s/rad 只作为参考模型与物理修复的先验，最终值由辨识给出。
- 运行 `./build_with_params.sh` 构建，再运行 `ctest --test-dir build --output-on-failure`（13 个离线校验）与 `python3 tests/roll_locked_identification_check.py`，确认库与 Python 绑定正常。

## 6 静态力矩检查

### 6.1 零力矩接管

- 用 `FieldGimbalEnv` 写零力矩，roll 保持机械锁定；手动缓慢转动三个受控关节，逐点记录 `angle`、`velocity` 与 `torque`。
- 用同一状态调用 `inverse_dynamics`（加速度为零）得到模型偏置力矩，逐点比较符号与量级。符号相反说明零位或方向错误；某个姿态下偏差明显说明几何或重力项有问题。
- 零力矩下缓慢转动的实测力矩主要来自摩擦与阻尼。实测力矩与模型偏置力矩的差值就是未建模的摩擦量级，作为后续辨识残差的预期。

### 6.2 重力项

- 把拍摄车停在若干不同坡度与坡向的位置（坡道、垫块、转台），roll 锁定，三个关节静止；读取 $\lambda$、$\gamma$、$\psi$ 与实测力矩，与模型在同一状态下的偏置力矩比较。
- 三个以上姿态的符号与量级都一致后，重力项与底盘姿态反解才可用于辨识。

### 6.3 摩擦与传动间隙

- 缓慢正反转动每个受控关节，记录力矩与角速度。库仑摩擦表现为速度换向时的力矩跳变，传动间隙表现为小力矩下角度不跟随。
- 这两项不进入模型，记录其量级。

## 7 底盘姿态滤波整定

- 接口为 `device.set_tilt_time_constant(τ_tilt)` 与 `device.set_yaw_time_constant(τ_yaw)`；[chassis_pose.hpp:43-46](include/device_ipc/chassis_pose.hpp#L43-L46) 的默认值为 1.0 s 与 0.2 s。`reset()` 清除滤波状态，保留两个时间常数与 roll 固定配置。
- 静止 60 s：记录 $\lambda$、$\gamma$、$\psi$ 与 yaw 角速度，检查噪声与缓慢漂移；IMU 安装方向错误时，拍摄车静止而底盘姿态会出现与坡度不符的倾斜。
- 缓慢转动底盘：检查 $\psi$ 的跟随滞后与 yaw 角速度的噪声。时间常数过大时 $\psi$ 滞后明显，过小时 $\psi$ 抖动。
- 采集使用 `observation.angle`（一致性修正后的角度）与 `slope_angle`、`slope_direction`、`base_yaw`；采集与控制使用同一套输出，不混用原始编码器角度。
- roll 固定模式下 roll 关节角不参与一致性修正，其余三个关节与底盘姿态修正承担偏差，roll 输出等于指定值。
- 采集期间底盘静止，滤波延迟不影响动力学输入；控制器运行时滤波延迟进入模型输入，时间常数按控制带宽整定。

## 8 现场设备数据采集

### 8.1 采集条件

- 底盘静止：将拍摄车停稳并支撑，停在坡道、垫块或转台上改变 $\lambda$ 与 $\gamma$；每个分段内 $\lambda$、$\gamma$、$\psi$ 恒定。
- 采集期间 yaw 角速度、yaw 角加速度与底盘线加速度接近零。当前辨识脚本按每个分段的常量底盘姿态构造回归行，不接收逐帧底盘运动；拍摄车行驶中采集需要另外记录这些量并扩展回归行。
- 三轴闭环跟踪参考轨迹，roll 力矩为 0。小 yaw 与 pitch 的硬限位取手动遥控端点（小 yaw -1.0822 到 +1.0346 rad，pitch -0.5256 到 +0.2980 rad）两侧各收 0.03 rad：小 yaw -1.0522 到 +1.0046 rad，pitch -0.4956 到 +0.2680 rad。采集目标序列的范围在硬限位内侧再收 0.07 rad：小 yaw -0.9822 到 +0.9346 rad，pitch -0.4256 到 +0.1980 rad。
- 锁定角按第 4.1 节取得。只有一个锁定角时，全部 24 个分段共用该值；交付状态能更换锁定角时，每个角度都采集，分段数在各角度之间分配。
- 每个分段 300 个采样点、10 ms 周期；分段总数 24 个。

### 8.2 参考轨迹

- 沿用 [collect_roll_locked.py:95](python/acquisition/collect_roll_locked.py#L95) 的三种参考：静态、阶跃与多正弦；大 yaw 用 0.5 到 3 rad/s 的多正弦，频率再高会通过耦合把其余关节推出限位。
- 现场设备不能设置初始位姿。每个分段开始前静止，记录实测三轴角度与零速度，把参考轨迹整体平移到实测首点，避免起始大误差与超调。
- 参考幅值按参考类型缩放到限位内并留余量（多正弦留 10% 到 12%）。目标按实测首点平移后，再以首点为中心缩放并填满小 yaw 与 pitch 的安全区间（硬限位内侧 0.07 rad）；起始点落在安全区间外时丢弃该段重采。
- 跟踪用 PID（不含前馈），增益按第 5 节更新。

### 8.3 采集循环

现场设备采集直接运行 [collect_roll_locked_real.py](python/acquisition/collect_roll_locked_real.py)；它复用 [collect_roll_locked.py](python/acquisition/collect_roll_locked.py) 的参考轨迹函数，PID 形式与仿真采集相同，读写走 `Device` 的 `update` 与 `write_torque`。接管时完成 `reset()` 与 `set_roll_lock(θ_r)`，之后 `θ_r` 不再改变。每个分段开始前大 yaw 保持当前角、小 yaw 到 0、pitch 到 -0.1，用 PID 保持 `hold-points` 个采样点，读取初始状态。实际采样中小 yaw 或 pitch 一旦超出硬限位，立即写零力矩、丢弃该段，并用新参考重采，最多 6 次；连续 6 次失败则报错。每个采样点执行：

1. 调用 `update` 读一个数据帧，得到该时刻的 `angle`、`velocity`、`slope_angle`、`slope_direction`、`base_yaw`、`server_time`（直接使用 `Device` 接口时同时取 `mcu_age` 与 `imu_age`），以及上一周期执行的 `torque` 回读；
2. 用 `angle`、`velocity` 计算 PID，得到从该采样点到下一个采样点的三轴力矩，roll 分量置 0；
3. 逐轴限幅后调用 `write_torque([τ1, 0, τ3, τ4])`；
4. 记录 `q[k]`、`qdot[k]` 为该时刻状态，`tau[k]` 为第 3 步写入的限幅后力矩；`slope_angle`、`slope_direction`、`base_yaw` 每个分段取一次，`initial_angle`、`initial_velocity` 取该分段首点；
5. 记录 `torque` 回读与数据年龄。

```
python3 python/acquisition/collect_roll_locked_real.py \
  --segments 24 --points 300 --output data/roll_locked_data_real.npz
```

### 8.4 保存字段

- `q`、`qdot`：形状 (segments, points, 3)，顺序为大 yaw、小 yaw、pitch；
- `tau`：形状 (segments, points, 3)，`tau[k]` 为从 `q[k]` 到 `q[k+1]` 区间的限幅后力矩指令；
- `locked_angle`：形状 (segments,)；
- `terrain`：形状 (segments, 2)，坡度角与坡向；
- `base_yaw`：形状 (segments,)；
- `initial_angle`、`initial_velocity`：形状 (segments, 3)，取该分段首个采样点的实测值；
- `dt`、`points`、`gravity`；
- `mass`、`com`、`inertia`、`joint_offsets`、`damping`：新交付云台的 CAD 先验，[roll_locked_fit.py:88](python/identification/roll_locked_fit.py#L88) 的 `load_dataset` 要求这些字段；辨识过程不把它们当作真值，参考模型由 `--reference` 指定，这些字段用于数据校验与记录；
- 附加字段：`torque_readback`、`server_time`、`mcu_age`、`imu_age`、版本号，供数据检查使用，辨识脚本不读取。

### 8.5 数据检查

- 形状、有限值与关节限位；小 yaw 或 pitch 实际超出硬限位的分段已在采集时丢弃，不会出现在数据里；
- 锁定角在 roll 限位内；
- `initial_angle` 与 `q[:, 0]` 一致，`initial_velocity` 接近零；
- 回读 `torque` 与写入 `tau` 的时间关系：用阶跃段检查两者的延迟，延迟固定时按延迟把回读移位后再比较；
- 相邻数据帧的 `server_time` 间隔不超过自检上界，超出的分段作废；
- 力矩不超过 `AXIS_TORQUE_LIMIT`；出现饱和时记录，采集脚本只做指令限幅，不因饱和中断；
- `qdd` 由 `qdot` 差分得到，最大绝对值不超过 1000 rad/s²（[roll_locked_data_check.py:25](tests/roll_locked_data_check.py#L25) 的量级上限），超过时检查编码器噪声与时间戳；
- roll 角读数波动接近编码器量化误差。

### 8.6 数据归档

- 辨识集与验证集分开保存。验证集至少 6 个分段，覆盖不同坡度与参考类型，不参与辨识。
- 文件命名为 `data/roll_locked_data_<设备号>.npz` 与 `data/roll_locked_validation_<设备号>.npz`，不覆盖仿真数据。

## 9 参数辨识

- 命令：

```
python3 python/identification/roll_locked_fit.py \
  --data data/roll_locked_data_<设备号>.npz \
  --output data/roll_locked_model_<设备号>.npz
```

- 默认几何与参考模型取 [params.py](python/params.py)；新交付云台参数另存时用 `--geometry` 与 `--reference` 指定（含 `model` 字段的 npz 或 npy）。
- 辨识方程：$\tau=Y^T\varphi$，$\varphi$ 为 44 个空间惯性基参数；对全部采样点堆叠后做最小二乘，再按 SVD 截断得到可辨识子空间，不可辨识方向由参考模型固定，最后投影到伪惯量锥。回归方程右端的力矩按相邻采样点平均，与 `qdot` 的中心差分格式对应。
- 检查项：
  - 可辨识维数：仿真数据上把锁定角固定为单一值后重算回归矩阵，得到 16 到 20（在 44 个空间惯性基参数中）；固定为 3 个不同值时是 24。现场设备的实际维数由 SVD 输出决定。
  - 每关节回归 RMS 残差：仿真数据为大 yaw 7.0e-4、小 yaw 1.9e-4、pitch 1.6e-4 N·m。现场设备残差高于这个量级时，按残差与速度、位置的相关性判断摩擦、几何或零位问题。
  - 物理修复偏差与最小伪惯量特征值：修复偏差小于 2e-2，最小特征值为 1e-5；修复偏差大说明数据与几何不匹配。
  - 分时间步开环位置 RMSE：5 到 25 个时间步用于控制预测，100 个时间步用于观察趋势。
- 限制：
  - 安装偏置不参与辨识，取几何模型；参考模型的安装偏置不影响结果。
  - 单一锁定角得到的模型只在该角度有效，控制器只在该角度运行；现场设备交付状态只有一个锁定角时，这是可辨识性的上限，不需要追求 44 个参数全部可辨识。
- 结果文件包含 `model`（56 个原始参数）、`spatial`（44 个参数）、`basis`、`rank`、`singular_values`、`residual`、物理修复诊断与开环指标。

## 10 模型校验

### 10.1 验证集开环

用辨识模型在验证集上回放（在仓库根目录运行）：

```python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "python")
sys.path.insert(0, "python/identification")

import gimbal_dynamics as gd
import roll_locked_fit as rlf

raw = np.load("data/roll_locked_model_<设备号>.npz")["model"]
data = rlf.load_dataset(Path("data/roll_locked_validation_<设备号>.npz"))
with gd.Context(1) as context:
    metrics = rlf.validate_open_loop(data, raw, context)
for horizon in rlf.HORIZONS:
    print(horizon, metrics["horizon_rmse"][horizon], metrics["horizon_max"][horizon])
```

- 验收门槛沿用 [roll_locked_identification_check.py:45](tests/roll_locked_identification_check.py#L45)：5 个时间步 1e-4 rad、10 个时间步 3e-4、25 个时间步 1e-3、50 个时间步 2e-3、100 个时间步 5e-3。现场设备超过门槛时按第 13 节排查，不通过放宽门槛处理。

### 10.2 参考模型一致性

- 用两个不同的参考模型各辨识一次：一个取 CAD 先验，另一个把质量与惯量缩放 5%（[roll_locked_identification_check.py:130](tests/roll_locked_identification_check.py#L130) 的 `check_reference` 做法）。比较两次结果在验证集上的开环误差；差异明显说明可辨识子空间不足，需要提高激励强度或增加可用的锁定角。

### 10.3 闭环验证

- 用辨识模型做前馈与逆动力学，跟踪幅值不超过限位一半的目标，检查跟踪误差、力矩饱和与振荡。
- 用仿真环境复现同一目标与同一模型，两侧误差应在同一量级。

## 11 控制器接入

- 模型构造：从 `data/roll_locked_model_<设备号>.npz` 的 `model` 字段取 56 个参数（在仓库根目录运行）：

```python
import numpy as np

import gimbal_dynamics as gd
import params

raw = np.load("data/roll_locked_model_<设备号>.npz")["model"]
model = gd.make_model(raw[0:4], raw[4:16].reshape(4, 3), raw[16:40].reshape(4, 6),
                      raw[40:52].reshape(4, 3), raw[52:56], params.GRAVITY)
```

- [params.py](python/params.py) 保留 CAD 先验，作为参考模型与几何来源；辨识模型单独加载。
- 三自由度接口：`roll_locked_forward_step`、`roll_locked_inverse_dynamics`、`roll_locked_control_gradient`；状态与力矩按大 yaw、小 yaw、pitch 排列；锁定角每个控制周期传入 $\theta_r$；roll 力矩恒为 0。大 yaw 为连续旋转关节，worker 与 Python 控制器在送入 MPC 前把大 yaw 角归一到 [-π, π)，目标初始化使用同一等价角，避免编码器转角在 ±2π 外时目标被钳位到 +π 导致启动大幅转动。
- 三自由度 MPC：`tcrg_roll_locked_mpc_create` 按给定锁定角合并原始四自由度模型，支持代价权重、软限位、力矩上限、热启动、复位、常数输入扰动（`tcrg_roll_locked_mpc_solve_offset`，决策变量为施加力矩，预测使用 u+d）与冷启动初始力矩（`tcrg_roll_locked_mpc_set_previous_torque`）；`tcrg_roll_locked_mpc_solution` 读取解序列用于预测记录。界面 `--mode mpc` 的 C++ worker 使用首帧实测 roll 角作为锁定角并开启 IPC roll 固定；`LOCK_ANGLE` 供 Python 仿真控制器使用。`tcrg_mpc_*` 仍按四自由度模型预测，仅用于四自由度控制或对照实验。
- 界面默认 MPC 的全部参数集中在 [python/mpc/ui_mpc_config.py](python/mpc/ui_mpc_config.py)：模型路径、惯量来源、锁定角、目标速度、控制步长、预测步数、迭代上限、收敛阈值、力矩上限、代价权重、目标限幅、软限位边距、扰动观测器（时间常数、泄漏时间常数、各轴限幅与每拍变化率限幅）、底盘 yaw 角速度与角加速度滤波时间常数与角速度保护阈值。控制器、目标生成与模型加载都只从该文件读取这些值。
- 界面 MPC 默认使用辨识的质量、质心、安装偏置与阻尼，惯量取 CAD 先验；现场设备大角度释放试验表明辨识得到的 roll、小 yaw、pitch 惯量远大于 CAD，直接用于闭环预测会使 pitch 进入极限环。`--mpc-inertia identified` 可切回纯辨识惯量用于对照。
- 三自由度 MPC 使用单一权重组：`ANGLE_WEIGHTS=(12.0,9.0,22.0)`、`VELOCITY_WEIGHTS=(0.08,0.08,0.17)`、`TORQUE_WEIGHTS=(0.02,0.02,0.01)`、`TORQUE_RATE_WEIGHTS=(0.3,1.0,1.2)`，`DISTURBANCE_TIME_CONSTANT=0.12`；`PITCH_DEDICATED=True` 时该 3DOF MPC 只优化 yaw 两轴：pitch 权重为 0、pitch 力矩上限 1e-6，pitch 控制器输出加 3D pitch 扰动作为已知 offset，求解器的 pitch 力矩被覆盖；yaw 两轴仍使用该求解器、权重与目标常值预测。`u_mpc_pitch` 的覆盖与总能力见“Pitch 轴独立预览控制器”。
- 结构模态陷波：实测 pitch 约 5.5 Hz、小 yaw/大 yaw 约 10.7 Hz 存在轻阻尼模态。当前生产对 yaw 两轴在 MPC 输出后串联 5.5 Hz 与 10.7 Hz 二阶陷波（Q=8、-15 dB）再限幅；pitch 输出跳过全局陷波，由独立 pitch 控制器的模态状态反馈、重力/库仑前馈、预览 LQR 与自身 KF 抑制，内部 notch 关闭。Pitch 目标参考采用 `a_max=15 rad/s²`、`v_max=2.0 rad/s` 的整形，预览方向跟随整形参考速度；用户快速来回切换的 trace1745 34～46.5 s 回放中 3–8 Hz 速度 RMS 由 0.574 降到 0.174 rad/s、maxV 6.76→2.33 rad/s，逐拍无 7～8 Hz 极限环与力矩饱和。Yaw 目标切换由 yaw-only 求解器避免 pitch 计划耦合。测量值保持原始，测量陷波关闭。pitch 全局陷波在 4.8 Hz 强推压下会失稳，因此不用于 pitch。复现与边界见 `research/pitch/bench/REPORT.md`、`research/pitch/switch/REPORT.md`、`research/pitch/yaw/REPORT.md`。
- Smith 延迟补偿：现场设备 MCU 回读滞后指令一拍；`DELAY_COMPENSATION_STEPS=1` 时，worker 保存最近 8 拍最终指令，用最近 D 拍指令加 `d_hat` 从当前测量状态前向预测 D 拍，作为 MPC 初始状态，再输出求解器第一拍指令。观测器、目标预测、热启动与权重保持不变；复位清空指令队列。两拍延迟时按实测延迟改 D，失配 ±1 拍仍稳定但会损失响应速度。
- 去除固定 pitch 力矩偏置、积分项与高低目标权重切换。稳态误差由模型内的常数输入扰动状态 d 补偿：观测器用上一拍实际写入的施加力矩与上一状态做一步前向，比较当前速度得到残差，经逆动力学映射为力矩残差后按 `DISTURBANCE_TIME_CONSTANT=0.12 s` 一阶滤波并限幅；求解器在预测与代价中使用有效力矩 u+d，输出仍为施加力矩 u 并受 `TORQUE_LIMIT` 限幅。上一拍写入指令避开 MCU 回读的额外帧延迟。
- 观测器带泄漏时间常数 `DISTURBANCE_LEAK_TIME_CONSTANT=3.0 s`：静摩擦下常值扰动在静止时不可观，泄漏把扰动估计缓慢拉向 0，避免其累积到静摩擦边界后产生缓慢粘滑极限环。实测 12 s 保持段 pitch 稳态误差约 0.4 mrad、大 yaw 约 1.9 mrad、小 yaw 约 0.5 mrad。
- 底盘 yaw 角速度与角加速度先经 `BASE_MOTION_TIME_CONSTANT=0.2 s` 一阶低通再进入模型；原始角加速度由差分得到，噪声可达数十 rad/s²，直接进入模型会使 warm-start L-BFGS 落入高 loss 解。预测与观测统一使用滤波后的值。
- 启动与复位后用当前位形的模型静态重力矩调用 `tcrg_roll_locked_mpc_set_previous_torque`，作为首拍力矩变化率参考，避免力矩从零缓慢爬升造成姿态跌落。
- 界面目标限幅为 [ui_mpc_config.py](python/mpc/ui_mpc_config.py) 中的 `TARGET_BOUNDS`，软限位下界取目标下界减 `LIMIT_MARGIN`、上界取目标上界加 `LIMIT_MARGIN`。
- 状态输入取 `observation.angle`、`velocity`、`slope_angle`、`slope_direction`、`base_yaw`、`base_yaw_rate`、`base_yaw_acceleration`；底盘 yaw 角速度与角加速度使用滤波后的值。`base_acceleration` 目前由 [device_ipc.h:27](include/device_ipc/device_ipc.h#L27) 置零，底盘线加速度可用之前不进入模型。
- 控制周期 10 ms，`REFINEMENT=1`，`HORIZON=20`，`MAX_ITER=12`。现场设备 worker 按绝对时刻定时，无 GUI 与 GUI 服务测试的控制周期均值均为 10.0 ms，90% 分位 10.0 ms，求解约 4.6 ms。
- 本拍摄车的 roll 锁定是交付状态，控制器不输出 roll 力矩；worker 在创建时用首帧实测 roll 角调用 `tcrg_device_ipc_set_roll_lock` 开启 IPC roll 固定，`set_roll_lock` 开启的 IPC 屏蔽在写入前把 roll 分量置零。实测 roll 约 0.024 rad。
- 现场设备脉冲模态采集显示小 yaw 约 9.6-11 Hz、pitch 约 5.3-6.6 Hz 的轻阻尼结构模态，pitch 脉冲会激起明显的小 yaw 振荡。两频点复留数接近秩 2，观测角含 PoseTracker 一致性吸收，三自由度预测器没有加入模态状态；最终生产把 pitch 轴拆为独立预览控制器：现场设备辨识 pitch 模型（J=0.01978、f≈5.8 Hz、ζ≈0.035、D=0.14、库仑 0.12、静摩擦 0.20，2 模态辨识保留小 yaw 10.4 Hz），控制器采用单 pitch 模态 KF、preview LQR、重力/库仑前馈、模态反馈与加速度受限目标参考（`PITCH_DEDICATED=True`，参数冻结在 `include/gimbal_control/pitch_params.hpp`），yaw 两轴由 yaw-only 3DOF MPC 控制，Yaw 权重 (12,9,22)/速率权重 (0.3,1.0,1.2)、Smith 延迟补偿；实际 pitch 指令回写 3DOF 观测器/Smith。现场设备目标切换大 yaw 0.45～0.56 s、小 yaw 0.79～0.82 s，小 yaw 保持无 1 Hz 振荡；pitch 快速目标切换回放逐拍平滑，3–8 Hz 速度 RMS 0.574→0.174 rad/s、maxV 6.76→2.33 rad/s。模态建模与现场设备边界见 [HANDOVER.md](HANDOVER.md) 的“Pitch 轴独立预览控制器”一节以及 `research/pitch/model/REPORT.md`、`research/pitch/control/REPORT.md`、`research/pitch/bench/REPORT.md`、`research/pitch/yaw/REPORT.md`、`research/pitch/switch/REPORT.md`。

## 12 现场设备验收

- 静态：roll 锁定后三个关节在若干姿态下保持，位置漂移与力矩在预期范围。
- 跟踪：阶跃与多正弦目标，幅值覆盖常用工作范围，检查超调、稳态误差与力矩饱和。
- 扰动：手动对头部施加小扰动，控制器能够回稳且不进入持续振荡；高位目标下重复推压后检查 pitch 5-6.5 Hz、小 yaw/大 yaw 9.5-12.5 Hz 带内幅值不持续增长，pitch 速度留出保护余量。Pitch 独立控制器现场设备安全包络：小 yaw 接近 0 时重复/交替脉冲 `≤2.2 N·m、0.2 s`，单脉冲 `≤2.5 N·m`，低位 5 Hz 推压 `≤2.5 N·m`；2.5 N·m 交替三脉冲会触发 8 rad/s 保护。小 yaw 偏离 0 约 0.55 rad 时 2.0 N·m 三脉冲最大 pitch 速度 7.64 rad/s，该姿态脉冲建议 ≤1.5 N·m 或先回中；旧 3DOF 同条件触发保护。小 yaw 外部 5 Hz 2.0 N·m 持续推压在 bench 触发保护，建议 ≤1.5 N·m；手动物理推压保持在该范围。**未解决边界（2026-12-16）**：pitch 目标 -0.4256 且 small yaw 约 -0.5 时，强力/持续手动推压或 5 Hz 2.5 N·m 推压会激起 8.24 Hz 大振幅振荡（pitch q ±0.13、v 达 7 rad/s、力矩饱和），full3DOF 同位形推压直接触发保护；该位形避免强力推压。详见 HANDOVER.md。
- 延迟与结构模态：确认现场设备力矩延迟拍数并设置 `DELAY_COMPENSATION_STEPS`；对比 `real_clean_test.py --mode flex_sequence` 的 1.5 N·m 与 2.0 N·m 结果，记录最大速度、末段误差、保护与持续振荡。
- 限位：目标接近软限位时提前减速，不触发机械限位。
- 长时运行：连续运行 10 min，检查温度、通信超时与参数漂移。
- 记录验收数据与模型文件，作为该拍摄车的基线。

## 13 故障排查

- roll 角读数与机械锁定角不符：$\theta_r$ 读取错误（用了滤波后的角度，或没有在 `reset()` 之后读第一帧），或者没有调用 `set_roll_lock`。
- 回归残差大且与速度换向相关：库仑摩擦未建模；与位置相关：重力项、零位或几何；与力矩阶跃相关：力矩通道延迟或时间戳错位。
- 可辨识维数低：锁定角只有单一值；各关节速度与加速度范围不足；数据时间间隔不稳；部分分段超限被截断。
- 开环短时间步误差大：单位、符号、零位错误；`tau` 与状态的时间对应错误；初始状态与数据首点不一致；锁定角或地形填错。
- 物理修复偏差大：安装偏置与装配不符；数据中的地形或底盘 yaw 与状态不自洽。
- 闭环振荡：模型耦合项错误；姿态滤波延迟大；控制周期超时。高位目标扰动后持续振荡且集中在 5.5-6.6 Hz 或 10-11 Hz 时，检查陷波开关/频点/Q/深度、力矩延迟拍数与 Smith 补偿步数、大 yaw 归一化以及当前现场设备权重；不要用提高角度权重处理结构模态。
- 更换参考模型后结果明显变化：可辨识子空间不足，提高激励强度或增加可用的锁定角。

## 14 重新辨识的触发条件

- 机械改动：配重、相机、线束走向、关节安装偏置。
- 电气改动：电机、驱动器、编码器、IMU 更换或安装位置变化。
- 锁定角改变，或控制频率、姿态滤波时间常数改变。
- 验证集开环误差超过第 10 节门槛。

## 15 现场部署检查清单

- [ ] 四轴纯力矩接管，零力矩与力矩回读检查通过，roll 力矩全程写 0
- [ ] 通信自检 1000 个数据帧无超时，急停与失能确认
- [ ] `reset()` 第一帧读取 $\theta_r$，`set_roll_lock(θ_r)` 后 roll 角恒定，roll 力矩写入被屏蔽
- [ ] 三个受控关节的零位、方向与限位检查完成
- [ ] CAD 参数更新，物理可行性检查通过
- [ ] `./build_with_params.sh` 与 12 个离线校验通过
- [ ] 静态力矩检查、重力项检查与摩擦量级记录完成
- [ ] 姿态滤波时间常数整定完成
- [ ] 辨识集 24 个分段、按交付状态的锁定角采集，数据检查通过
- [ ] 验证集至少 6 个分段，分时间步开环门槛通过
- [ ] 参考模型一致性检查通过
- [ ] 控制器加载三自由度模型，逐轴限幅与软限位确认，roll 力矩为 0
- [ ] 结构模态陷波频点/Q/深度与 `DELAY_COMPENSATION_STEPS` 已按现场设备确认，高位目标交替脉冲与目标循环通过
- [ ] 现场设备验收项目全部通过，数据与配置归档
