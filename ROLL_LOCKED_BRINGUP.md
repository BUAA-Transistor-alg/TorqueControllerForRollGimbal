# roll 轴锁定车辆上机流程

## 1 对象与结果

本文件规定新装配的、装有四自由度云台的车辆在 roll 关节机械锁定状态下的上机步骤。四自由度模型见 [DYNAMICS.md](DYNAMICS.md)，锁定后的三自由度模型见 [ROLL_LOCKED.md](ROLL_LOCKED.md)，底盘姿态反解与滤波见 [CHASSIS_POSE_FILTER.md](CHASSIS_POSE_FILTER.md)。记 roll 锁定角为 $\theta_r$，锁定后的广义坐标按大 yaw、小 yaw、pitch 排列。

上机完成后需要交付：

- 新车的 56 个原始参数模型，物理可行，在验证数据上的分时间步开环误差满足第 12 节门槛；
- 控制器按三自由度模型运行，roll 力矩恒为零，其余三轴逐轴限幅；
- 采集数据、模型文件、配置与验收记录归档。

## 2 阶段

```mermaid
flowchart TD
    A[机械与锁定机构] --> B[电气与通信]
    B --> C[坐标、零位与符号]
    C --> D[先验参数与离线校验]
    D --> E[静态力矩检查]
    E --> F[底盘姿态滤波整定]
    F --> G[锁定模式验证]
    G --> H[实车数据采集]
    H --> I[参数辨识]
    I --> J[模型校验]
    J --> K[控制器接入]
    K --> L[实车验收]
```

每个阶段的检查项全部通过后才进入下一阶段。第 3 到第 9 节完成硬件与模型的前置条件，第 10 到第 12 节得到并校验模型，第 13 与第 14 节完成控制器接入与验收。

## 3 机械与锁定机构

### 3.1 锁紧机构

- roll 关节由机械机构锁定，roll 电机不承担保持任务。锁紧后对 roll 轴施加额定的耦合力矩，roll 编码器读数的变化应在编码器量化误差量级。
- 同一锁定位置重复锁紧 3 次，读数一致；更换锁定位置后重新记录读数。
- 锁紧机构至少提供 3 个锁定位置，推荐 5 个，覆盖 roll 限位 [-45°, 5°] 内的可用范围，并包含车辆实际运行使用的角度。合并刚体的质量、质心、惯量与关节偏置由 B1、B2 的参数及 $F=R_y(\theta_r)$ 决定，锁定角不同，原始参数进入回归矩阵的线性组合不同。在 24 个分段的仿真数据上把锁定角固定为单一值后重算回归矩阵，可辨识维数为 16 到 20（在 44 个空间惯性基参数中）；固定为 3 个不同值时是 24。单一锁定角只能得到该角度上有效的三自由度模型。
- 每段数据的 `locked_angle` 取锁定后读到的 roll 编码器角度，不使用机械设计值。

### 3.2 限位与行程

- 按新机械更新 [gimbal_env.py](python/gimbal_env.py) 的 `JOINT_LIMITS`；roll 锁定角在限位两端各留 1° 余量（[collect_roll_locked.py:36](python/acquisition/collect_roll_locked.py#L36) 的 `ROLL_LOCK_MARGIN`）。
- 手动全行程检查线缆、气管与结构干涉；roll 锁定状态下线缆不受力。大 yaw 在模型中没有限位，实车受线缆与结构限制，采集前确定可用行程，参考幅值在可用行程内留余量。

### 3.3 质量属性

- 新增相机、配重、线束后重新从 CAD 导出质量、质心与惯量，更新 [params.py](python/params.py) 的 `MASSES`、`COM`、`INERTIA`。
- 关节安装偏置 o1..o4 由 CAD 或装配测量给出。辨识过程不更新安装偏置，装配与 CAD 的偏差会直接进入回归矩阵。

## 4 电气与通信

### 4.1 链路

- 四个关节电机与驱动器、roll 锁紧机构、固定在 B4 上的头部 IMU。
- 上位机通过共享内存 `/s2c_serial_comm` 与电控通信，库文件为 `build/librobot_ipc.so`，默认采样超时为 0.5 s。
- IMU 欧拉角为 ZXY 约定，三个轴与 B4 本体轴同向；四个关节的零位与正方向与动力学模型一致（[DYNAMICS.md](DYNAMICS.md) 与 [chassis_pose.hpp](include/robot_ipc/chassis_pose.hpp) 的约定）。

### 4.2 通信自检

- 创建 `Robot`，连续调用 `update` 1000 次，检查 `angle`、`velocity`、`torque` 全部有限，`server_time` 单调递增，不出现超时错误。
- 记录 60 s 静止数据，统计相邻数据帧的 `server_time` 间隔、`mcu_age` 与 `imu_age` 的分布。采集程序的超时阈值设为自检中正常值上界的 2 倍。
- `write_torque` 写零力矩后，`observation.torque` 各分量应在零附近；逐步施加小力矩，确认回读值与指令一致。
- 在台架上确认急停与失能路径：任意时刻切断后四轴输出零力矩；确认上位机异常退出时电控的行为（零力矩或失能）。

### 4.3 力矩通道

- 采集记录的三轴力矩 `tau` 取每个控制周期写入的限幅后指令，它对应从该采样点到下一个采样点的区间。`observation.torque` 的回读值另存为附加字段，用于检查电控执行、逐轴限幅与通道延迟。
- 回读相对指令存在固定延迟时，按延迟把回读移位后再比较；辨识使用与状态时间对应的写入指令。
- 控制器与采集程序按 [params.py](python/params.py) 的 `AXIS_TORQUE_LIMIT` 逐轴限幅：大 yaw 6.561、roll 6.640、小 yaw 2.000、pitch 3.992 N·m。
- `RealGimbalEnv` 的统一兜底限幅默认 10 N·m，高于四轴上限，不能代替逐轴限幅。
- 首次上电把兜底限幅临时降到 1 N·m 以内，完成第 5 节的零位、方向与限位检查后恢复为默认值 10 N·m。

## 5 坐标、零位与符号

- 世界系 x 向右、y 向前、z 向上；关节顺序为大 yaw、roll、小 yaw、pitch；关节轴 $a_1=(0,0,1)$、$a_2=(0,1,0)$、$a_3=(0,0,1)$、$a_4=(1,0,0)$；正力矩绕 $+a_j$。
- 零位：四个关节回到机械零位时编码器读数应为 0（在编码器量化误差内）。存在固定偏置时，在电控或上位机统一修正，采集、姿态滤波与控制使用同一套角度。
- 安装偏置 o1..o4 是相邻轴之间的平移量，不能用于补偿关节角的零位。
- 方向：在机械锁定之前逐个关节（含 roll）施加小幅正力矩，确认角速度与 $+a_j$ 同向；roll 锁定后不再施加力矩，只检查读数波动。
- 头部 IMU：把车放在水平面上，四个关节回零，读取 ZXY 欧拉角；yaw 与底盘朝向一致，pitch 与 roll 与水平面一致。绕世界 z 轴转动底盘，yaw 同向变化。IMU 安装方向错误时，车体静止而底盘姿态会出现与坡度不符的倾斜。
- 时间：`server_time` 单调，相邻数据帧间隔在 10 ms 附近；抖动超过自检上界的时段不采集。

## 6 先验参数与离线校验

- 按新车 CAD 质量属性填写 [params.py](python/params.py)；按电控更新 `AXIS_TORQUE_LIMIT`；按机械更新 `JOINT_LIMITS` 与 PID 增益初值。
- 检查参数物理可行：质量为正；每个刚体的 3×3 惯量对称正定并满足三角不等式；由 $(m,h,I_o)$ 组装的 4×4 伪惯量矩阵半正定。
- 阻尼初值 0.01 N·m·s/rad 只作为参考模型与物理修复的先验，最终值由辨识给出。
- 运行 `./build_with_params.sh` 构建，再运行 `ctest --test-dir build --output-on-failure`（11 个离线校验）与 `python3 tests/roll_locked_identification_check.py`，确认库与 Python 绑定正常。

## 7 静态力矩检查

### 7.1 零力矩接管

- 用 `RealGimbalEnv` 写零力矩，roll 保持机械锁定；手动缓慢转动三个关节，逐点记录 `angle`、`velocity` 与 `torque`。
- 用同一状态调用 `inverse_dynamics`（加速度为零）得到模型偏置力矩，逐点比较符号与量级。符号相反说明零位或方向错误；某个姿态下偏差明显说明几何或重力项有问题。
- 零力矩下缓慢转动的实测力矩主要来自摩擦与阻尼。实测力矩与模型偏置力矩的差值就是未建模的摩擦量级，作为后续辨识残差的预期。

### 7.2 重力项

- 把车停在若干不同坡度与坡向的位置（坡道、垫块、转台），roll 锁定，三个关节静止；读取 $\lambda$、$\gamma$、$\psi$ 与实测力矩，与模型在同一状态下的偏置力矩比较。
- 三个以上姿态的符号与量级都一致后，重力项与底盘姿态反解才可用于辨识。

### 7.3 摩擦与传动间隙

- 缓慢正反转动每个关节，记录力矩与角速度。库仑摩擦表现为速度换向时的力矩跳变，传动间隙表现为小力矩下角度不跟随。
- 这两项不进入模型，记录其量级。

### 7.4 roll 锁定检查

- 机械锁定后调用 `robot.set_roll_lock(锁定角)`，`update` 后 `observation.angle[1]` 应等于指定值，`velocity[1]` 接近零。
- 驱动其余三个关节，roll 读数波动应在编码器量化误差量级。波动明显说明锁紧机构存在间隙或弹性，先处理机械。

## 8 底盘姿态滤波整定

- 接口为 `robot.set_tilt_time_constant(τ_tilt)` 与 `robot.set_yaw_time_constant(τ_yaw)`；[chassis_pose.hpp:43](include/robot_ipc/chassis_pose.hpp#L43) 的默认值为 1.0 s 与 0.2 s。`reset()` 清除滤波状态，保留两个时间常数与 roll 固定配置。
- 静止 60 s：记录 $\lambda$、$\gamma$、$\psi$ 与 yaw 角速度，检查噪声与缓慢漂移。
- 缓慢转动底盘：检查 $\psi$ 的跟随滞后与 yaw 角速度的噪声。时间常数过大时 $\psi$ 滞后明显，过小时 $\psi$ 抖动。
- 采集使用 `observation.angle`（一致性修正后的角度）与 `slope_angle`、`slope_direction`、`base_yaw`；采集与控制使用同一套输出，不混用原始编码器角度。
- roll 固定模式下 roll 关节角不参与一致性修正，其余三个关节与底盘姿态修正承担偏差，roll 输出等于指定值。
- 采集期间底盘静止，滤波延迟不影响动力学输入；控制器运行时滤波延迟进入模型输入，时间常数按控制带宽整定。

## 9 锁定模式验证

- 机械锁定 roll 后上电，`reset()`，读取 roll 角，调用 `robot.set_roll_lock(该角)`。
- 检查四轴：`angle[1]` 恒等于锁定角，`velocity[1]` 接近零；其余三轴正常运动。
- 采集与控制时 roll 力矩写 0，三轴力矩顺序为大 yaw、小 yaw、pitch。
- 解锁前调用 `robot.clear_roll_lock()`，再解除机械锁定。
- 仿真环境的 `lock_roll` 与实车无关：`RealGimbalEnv` 的 `supports_roll_lock` 为 False，实车的 roll 锁定由机械机构完成。

## 10 实车数据采集

### 10.1 采集条件

- 底盘静止：驻车并支撑，停在坡道、垫块或转台上改变 $\lambda$ 与 $\gamma$；每个分段内 $\lambda$、$\gamma$、$\psi$ 恒定。
- 采集期间 yaw 角速度、yaw 角加速度与底盘线加速度接近零。当前辨识脚本按每个分段的常量底盘姿态构造回归行，不接收逐帧底盘运动；车辆行驶中采集需要另外记录这些量并扩展回归行。
- 三轴闭环跟踪参考轨迹，roll 力矩为 0。
- 锁定角至少 3 个，推荐 5 个，包含车辆实际运行使用的角度；每个锁定角的分段数尽量均衡。
- 每个分段 300 个采样点、10 ms 周期；分段总数 24 个。

### 10.2 参考轨迹

- 沿用 [collect_roll_locked.py:95](python/acquisition/collect_roll_locked.py#L95) 的三种参考：静态、阶跃与多正弦；大 yaw 用 0.5 到 3 rad/s 的多正弦，频率再高会通过耦合把其余关节推出限位。
- 实车不能设置初始位姿。每个分段开始前静止，记录实测三轴角度与零速度，把参考轨迹整体平移到实测首点，避免起始大误差与超调。
- 参考幅值按参考类型缩放到限位内并留余量（多正弦留 10% 到 12%）；运行中到达限位或出现力矩饱和时终止该分段，降低强度重新采集。
- 跟踪用带前馈的 PID，前馈取先验模型在当前状态的偏置力矩（`RealGimbalEnv.feedforward_torque`）；增益按第 6 节更新。

### 10.3 采集循环

实车采集程序按本节循环实现；参考轨迹、PID 与前馈复用 [collect_roll_locked.py](python/acquisition/collect_roll_locked.py) 的函数，读写接口换成 `Robot` 的 `update` 与 `write_torque`。每个分段开始前调用 `reset()`、`set_roll_lock(锁定角)`，写零力矩，等待静止，读取初始状态。每个采样点执行：

1. 调用 `update` 读一个数据帧，得到该时刻的 `angle`、`velocity`、`slope_angle`、`slope_direction`、`base_yaw`、`server_time`（直接使用 `Robot` 接口时同时取 `mcu_age` 与 `imu_age`），以及上一周期执行的 `torque` 回读；
2. 用 `angle`、`velocity` 计算 PID 与前馈，得到从该采样点到下一个采样点的三轴力矩，roll 分量置 0；
3. 逐轴限幅后调用 `write_torque([τ1, 0, τ3, τ4])`；
4. 记录 `q[k]`、`qdot[k]` 为该时刻状态，`tau[k]` 为第 3 步写入的限幅后力矩；`slope_angle`、`slope_direction`、`base_yaw` 每个分段取一次，`initial_angle`、`initial_velocity` 取该分段首点；
5. 记录 `torque` 回读、饱和标记与数据年龄。

每个采样点检查非有限值、限位、力矩饱和与数据超时。任一条件触发时立即写零力矩、终止该分段并记录原因。

### 10.4 保存字段

- `q`、`qdot`：形状 (segments, points, 3)，顺序为大 yaw、小 yaw、pitch；
- `tau`：形状 (segments, points, 3)，`tau[k]` 为从 `q[k]` 到 `q[k+1]` 区间的限幅后力矩指令；
- `locked_angle`：形状 (segments,)；
- `terrain`：形状 (segments, 2)，坡度角与坡向；
- `base_yaw`：形状 (segments,)；
- `initial_angle`、`initial_velocity`：形状 (segments, 3)，取该分段首个采样点的实测值；
- `dt`、`points`、`gravity`；
- `mass`、`com`、`inertia`、`joint_offsets`、`damping`：新车的 CAD 先验，[roll_locked_fit.py:88](python/identification/roll_locked_fit.py#L88) 的 `load_dataset` 要求这些字段；辨识过程不把它们当作真值，参考模型由 `--reference` 指定，这些字段用于数据校验与记录；
- 附加字段：`server_time`、`mcu_age`、`imu_age`、`saturation`、版本号，供数据检查使用，辨识脚本不读取。

### 10.5 数据检查

- 形状、有限值与关节限位；
- 锁定角在 roll 限位内；
- `initial_angle` 与 `q[:, 0]` 一致，`initial_velocity` 接近零；
- 回读 `torque` 与写入 `tau` 的时间关系：用阶跃段检查两者的延迟，延迟固定时按延迟把回读移位后再比较；
- 相邻数据帧的 `server_time` 间隔不超过自检上界，超出的分段作废；
- 力矩不超过 `AXIS_TORQUE_LIMIT`，出现饱和的分段降低强度重采；
- `qdd` 由 `qdot` 差分得到，最大绝对值不超过 1000 rad/s²（[roll_locked_data_check.py:25](tests/roll_locked_data_check.py#L25) 的量级上限），超过时检查编码器噪声与时间戳；
- roll 角读数波动接近编码器量化误差。

### 10.6 数据归档

- 辨识集与验证集分开保存。验证集至少 6 个分段，覆盖不同锁定角、坡度与参考类型，不参与辨识。
- 文件命名为 `data/roll_locked_data_<车号>.npz` 与 `data/roll_locked_validation_<车号>.npz`，不覆盖仿真数据。

## 11 参数辨识

- 命令：

```
python3 python/identification/roll_locked_fit.py \
  --data data/roll_locked_data_<车号>.npz \
  --output data/roll_locked_model_<车号>.npz
```

- 默认几何与参考模型取 [params.py](python/params.py)；新车参数另存时用 `--geometry` 与 `--reference` 指定（含 `model` 字段的 npz 或 npy）。
- 辨识方程：$\tau=Y^T\varphi$，$\varphi$ 为 44 个空间惯性基参数；对全部采样点堆叠后做最小二乘，再按 SVD 截断得到可辨识子空间，不可辨识方向由参考模型固定，最后投影到伪惯量锥。回归方程右端的力矩按相邻采样点平均，与 `qdot` 的中心差分格式对应。
- 检查项：
  - 可辨识维数：单一锁定角 16 到 20，至少 3 个锁定角时 24；低于预期时检查锁定角分布、各关节速度与加速度范围、时间间隔。
  - 每关节回归 RMS 残差：仿真数据为大 yaw 7.0e-4、小 yaw 1.9e-4、pitch 1.6e-4 N·m。实车残差高于这个量级时，按残差与速度、位置的相关性判断摩擦、几何或零位问题。
  - 物理修复偏差与最小伪惯量特征值：修复偏差小于 2e-2，最小特征值为 1e-5；修复偏差大说明数据与几何不匹配。
  - 分时间步开环位置 RMSE：5 到 25 个时间步用于控制预测，100 个时间步用于观察趋势。
- 限制：
  - 安装偏置不参与辨识，取几何模型；参考模型的安装偏置不影响结果。
  - 单锁定角得到的模型只在该角度有效；需要跨角度使用时，机械必须提供多个锁定位置并重新采集。
- 结果文件包含 `model`（56 个原始参数）、`spatial`（44 个参数）、`basis`、`rank`、`singular_values`、`residual`、物理修复诊断与开环指标。

## 12 模型校验

### 12.1 验证集开环

用辨识模型在验证集上回放（在仓库根目录运行）：

```python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "python")
sys.path.insert(0, "python/identification")

import gimbal_dynamics as gd
import roll_locked_fit as rlf

raw = np.load("data/roll_locked_model_<车号>.npz")["model"]
data = rlf.load_dataset(Path("data/roll_locked_validation_<车号>.npz"))
with gd.Context(1) as context:
    metrics = rlf.validate_open_loop(data, raw, context)
for horizon in rlf.HORIZONS:
    print(horizon, metrics["horizon_rmse"][horizon], metrics["horizon_max"][horizon])
```

- 验收门槛沿用 [roll_locked_identification_check.py:45](tests/roll_locked_identification_check.py#L45)：5 个时间步 1e-4 rad、10 个时间步 3e-4、25 个时间步 1e-3、50 个时间步 2e-3、100 个时间步 5e-3。实车超过门槛时按第 15 节排查，不通过放宽门槛处理。

### 12.2 参考模型一致性

- 用两个不同的参考模型各辨识一次：一个取 CAD 先验，另一个把质量与惯量缩放 5%（[roll_locked_identification_check.py:130](tests/roll_locked_identification_check.py#L130) 的 `check_reference` 做法）。比较两次结果在验证集上的开环误差；差异明显说明可辨识子空间不足，需要增加锁定角或提高激励强度。

### 12.3 闭环验证

- 用辨识模型做前馈与逆动力学，跟踪幅值不超过限位一半的目标，检查跟踪误差、力矩饱和与振荡。
- 用仿真环境复现同一目标与同一模型，两侧误差应在同一量级。

## 13 控制器接入

- 模型构造：从 `data/roll_locked_model_<车号>.npz` 的 `model` 字段取 56 个参数（在仓库根目录运行）：

```python
import numpy as np

import gimbal_dynamics as gd
import params

raw = np.load("data/roll_locked_model_<车号>.npz")["model"]
model = gd.make_model(raw[0:4], raw[4:16].reshape(4, 3), raw[16:40].reshape(4, 6),
                      raw[40:52].reshape(4, 3), raw[52:56], params.GRAVITY)
```

- [params.py](python/params.py) 保留 CAD 先验，作为参考模型与几何来源；辨识模型单独加载。
- 三自由度接口：`roll_locked_forward_step`、`roll_locked_inverse_dynamics`、`roll_locked_control_gradient`；状态与力矩按大 yaw、小 yaw、pitch 排列；锁定角每个控制周期传入实测值；roll 力矩恒为 0。
- 预测模型必须使用三自由度模型。现有 MPC 求解器 `tcrg_mpc_*` 按四自由度模型预测，roll 机械锁定时滚转方向的约束力矩与三轴耦合的预测不一致，不能直接用于 roll 锁定车辆。三自由度接口提供前向、逆动力学与控制量梯度，优化型控制器用它们组装代价与梯度。
- 逐轴限幅取 `AXIS_TORQUE_LIMIT` 下标 0、2、3 的分量；软限位按 `JOINT_LIMITS` 向内收 0.07 rad（与 MPC 的 `LIMIT_MARGIN` 相同）。
- 状态输入取 `observation.angle`、`velocity`、`slope_angle`、`slope_direction`、`base_yaw`、`base_yaw_rate`、`base_yaw_acceleration`。`base_acceleration` 目前由 [robot_ipc.h:27](include/robot_ipc/robot_ipc.h#L27) 置零，底盘线加速度可用之前不进入模型。
- 控制周期 10 ms。实车环境按绝对时刻定时，计算超出一个周期时缩短预测步数或降低迭代次数，保持节拍。
- roll 锁定期间不要让 roll 电机保持角度，每个控制周期写 0；解锁后再恢复四自由度控制。

## 14 实车验收

- 静态：roll 锁定后三个关节在若干姿态下保持，位置漂移与力矩在预期范围。
- 跟踪：阶跃与多正弦目标，幅值覆盖常用工作范围，检查超调、稳态误差与力矩饱和。
- 扰动：手动对头部施加小扰动，控制器能够回稳且不进入持续振荡。
- 限位：目标接近软限位时提前减速，不触发机械限位。
- 长时运行：连续运行 10 min，检查温度、通信超时与参数漂移。
- 记录验收数据与模型文件，作为该车的基线。

## 15 故障排查

- roll 角读数漂移：锁紧机构间隙、编码器零位、`set_roll_lock` 传入了错误角度（应传锁定后实测值）。
- 回归残差大且与速度换向相关：库仑摩擦未建模；与位置相关：重力项、零位或几何；与力矩阶跃相关：力矩通道延迟或时间戳错位。
- 可辨识维数低：锁定角只有单一值；各关节速度与加速度范围不足；数据时间间隔不稳；部分分段超限被截断。
- 开环短时间步误差大：单位、符号、零位错误；`tau` 与状态的时间对应错误；初始状态与数据首点不一致；锁定角或地形填错。
- 物理修复偏差大：安装偏置与装配不符；数据中的地形或底盘 yaw 与状态不自洽。
- 闭环振荡：模型耦合项错误；姿态滤波延迟大；控制周期超时。
- 更换参考模型后结果明显变化：可辨识子空间不足，增加锁定角数量或提高激励强度。

## 16 重新辨识的触发条件

- 机械改动：配重、相机、线束走向、锁定位置、关节安装偏置。
- 电气改动：电机、驱动器、编码器、IMU 更换或安装位置变化。
- 控制频率或姿态滤波时间常数改变，模型输入随之变化。
- 验证集开环误差超过第 12 节门槛。

## 17 上机检查清单

- [ ] 锁紧机构重复性、多锁定位置、限位与线缆检查完成
- [ ] 通信自检 1000 个数据帧无超时，力矩回读与急停确认
- [ ] 零位、方向与 IMU 安装检查完成
- [ ] CAD 参数更新，物理可行性检查通过
- [ ] `./build_with_params.sh` 与 11 个离线校验通过
- [ ] 静态力矩检查、重力项检查与摩擦量级记录完成
- [ ] 姿态滤波时间常数整定完成
- [ ] `set_roll_lock` 后 roll 角恒定，roll 力矩为 0
- [ ] 辨识集 24 个分段、至少 3 个锁定角，数据检查通过
- [ ] 验证集至少 6 个分段，分时间步开环门槛通过
- [ ] 参考模型一致性检查通过
- [ ] 控制器加载三自由度模型，逐轴限幅与软限位确认
- [ ] 实车验收项目全部通过，数据与配置归档
