# 锁定 roll 轴的三自由度模型

本模型由 [DYNAMICS.md](DYNAMICS.md) 的四刚体串链在 roll 关节（原第 2 个关节）固定为给定角度 θr 后得到。原模型参数不变；B1 与 B2 合并成一个刚体，剩余广义坐标为

$$q=(\theta_1,\ \theta_3,\ \theta_4)^T,$$

顺序为大 yaw、小 yaw、pitch。力矩、阻尼、损失权重、目标与限位都按同一顺序取三个分量。

本模型提供前向仿真、逆动力学、控制量梯度、原四自由度模型原始参数的灵敏度与惯性基；参数灵敏度按未降维的 56 个原始参数给出，不提供四自由度模型那样的批量接口。

## 1 合并参数

记 $F=R_y(\theta_r)$。合并刚体的坐标系取 B1 的原坐标系（原点 $p_1$，姿态 $R_1$）。合并质量、质心与绕质心的惯量为

$$m_{12}=m_1+m_2,$$

$$c_{12}=\frac{m_1c_1+m_2\left(o_2+Fc_2\right)}{m_{12}},$$

$$
I_{12}=I_1+FI_2F^T
+m_1\left[(d_1\cdot d_1)I_3-d_1d_1^T\right]
+m_2\left[(d_2\cdot d_2)I_3-d_2d_2^T\right],
$$

其中

$$d_1=c_1-c_{12},\qquad d_2=o_2+Fc_2-c_{12}.$$

当 $m_{12}=0$ 时取 $c_{12}=0$，两个平移项为零。

合并后的关节偏置为

$$o_3'=o_2+Fo_3.$$

固定旋转 $F$ 作用在 joint 3 的局部旋转之前。

## 2 运动学

$$
\begin{aligned}
R_1&=R_0R_z(\theta_1), & R_3&=R_1FR_z(\theta_3), & R_4&=R_3R_x(\theta_4),\\
p_1&=p_0+R_0o_1, & p_3&=p_1+R_1o_3', & p_4&=p_3+R_3o_4,\\
a_1&=R_0e_z, & a_3&=R_1Fe_z, & a_4&=R_3e_x,\\
g_{12}&=p_1+R_1c_{12}, & g_3&=p_3+R_3c_3, & g_4&=p_4+R_4c_4.
\end{aligned}
$$

三个剩余刚体依次为合并刚体、B3、B4；三个剩余关节依次为原 joint 1、joint 3、joint 4。

## 3 动力学

质量矩阵、偏置力与运动方程与 [DYNAMICS.md](DYNAMICS.md) 第 7 节形式相同，只是刚体数和关节数都为三：

$$
M(q)\ddot q+D\dot q+b(q,\dot q)=\tau,\qquad
\ddot q=M^{-1}\left[\tau-D\dot q-b\right],
$$

其中 $D=\mathrm{diag}(d_1,d_3,d_4)$，原 roll 阻尼 $d_2$ 不进入降维后的方程（被约束力矩吸收）。$b$ 按逆动力学递推、令 $\ddot q=0$ 求值；递推中的关节轴为 $a_1,a_3,a_4$，关节原点为 $p_1,p_3,p_4$。

## 4 接口

### C++

`include/gimbal_dynamics/roll_locked.hpp`：

- `merge_model(original, locked_angle)`：由原四自由度参数与锁定角计算合并后的三自由度参数。
- `forward_dynamics(...)`：单步加速度。
- `inverse_dynamics(model, locked_angle, ...)`：逆动力学，返回三个关节力矩。
- `simulate(...)`：仅前向仿真，输出每个主步状态与损失。
- `simulate_and_gradient(...)`：前向仿真并返回损失对三个力矩的解析梯度。
- `simulate_and_parameter_gradient(...)`：前向仿真并返回损失对原四自由度模型 56 个原始参数的解析梯度。
- `inertial_basis(model, locked_angle, ...)`：返回 44 维原始空间惯性基参数对三个关节力矩的导数（44×3）。

### C

`include/gimbal_dynamics/c_api.h`：

- `tcrg_roll_locked_parameters`：输出合并后的质量、质心、惯量、偏置、阻尼与重力。
- `tcrg_roll_locked_forward_step`：单步前向。
- `tcrg_roll_locked_forward_simulate`：多步前向。
- `tcrg_roll_locked_inverse_dynamics`：逆动力学。
- `tcrg_roll_locked_control_gradient`：损失与对三个力矩的梯度。
- `tcrg_roll_locked_parameter_gradient`：损失与对原四自由度模型 56 个原始参数的梯度。
- `tcrg_roll_locked_inertial_basis`：44 维原始空间惯性基参数对三个关节力矩的导数。

状态、力矩与目标都按大 yaw、小 yaw、pitch 排列；固定 roll 角作为独立参数传入。

### Python

`python/gimbal_dynamics.py` 的 `Context`：

- `roll_locked_parameters(model, locked_angle)`
- `roll_locked_forward_step(...)`
- `roll_locked_forward_simulate(...)`
- `roll_locked_inverse_dynamics(...)`
- `roll_locked_control_gradient(...)`
- `roll_locked_parameter_gradient(...)`
- `roll_locked_inertial_basis(...)`

## 5 参数灵敏度与惯性基

### 5.1 损失对原始参数的梯度

参数灵敏度沿用未降维的 56 个原始参数，顺序与 `tcrg_parameter_gradient` 相同：按刚体分块，每个刚体依次为质量、质心 x、y、z、惯量 xx、yy、zz、xy、xz、yz，随后是 o1..o4 各 3 个分量，最后是 d1..d4。计算路径：

1. 合并参数对 56 个原始参数的 Jacobian（42×56）由合并公式的方向微分得到。合并公式在 `include/gimbal_dynamics/roll_locked_merge.hpp` 中只使用标量四则运算，同一份实现既用于 double 求值，也用于带 56 个偏导分量的标量；后者一次求值给出全部偏导。
2. 三自由度模型的阶段参数 Jacobian（6×42）按合并模型的质量、质心、惯量、关节偏置与阻尼方向组合：质量与惯量方向给出扰动力与扰动力偶，质心与偏置方向给出链的方向导数，阻尼方向只改变 D q̇。
3. 阶段参数 Jacobian 与合并链 Jacobian 相乘，得到对 56 个原始参数的阶段 Jacobian（6×56）；按 RK4 子步前向传播灵敏度矩阵，每个主步累加 ∂L/∂p = Sᵀ ∇y L。

损失与 `simulate` 的定义相同；该梯度已用中心差分逐参数校验。

### 5.2 惯性基

`inertial_basis` 返回 τ 对 44 个原始空间惯性基参数的导数，几何（关节安装偏置）与锁定角固定：

- 每个刚体 10 个：质量、一阶矩 h = m c 的 3 个分量、绕本体系原点的空间惯量 I_o = I_c + m[(c·c) I₃ - c cᵀ] 的 6 个分量（xx、yy、zz、xy、xz、yz）；
- 最后 4 个是粘性阻尼。

实现先用零模型候选值求合并模型的空间惯性基（33 列：三个刚体各 10 个加三个阻尼），再按合并关系的线性映射（33×44）组合到原始空间惯性基参数：

h12 = h1 + m2 o2 + F h2，
I_o12 = I_o1 + F I_o2 Fᵀ + m2 [(|o2|²) I₃ - o2 o2ᵀ] + 2 (o2·F h2) I₃ - o2 (F h2)ᵀ - (F h2) o2ᵀ。

τ = M q̈ + D q̇ + b 对这些空间惯性基参数严格线性，因此基列可以用单个方向非零的候选模型求值，τ 的差值与参数差值的关系是精确的。

## 6 数据采集与参数辨识

### 6.1 采集

`python/acquisition/collect_roll_locked.py` 采集与四自由度数据分开的 roll 锁定数据（默认 `data/roll_locked_data.npz`）：

- `q`、`qdot`、`tau` 形状为 (segments, points, 3)，关节顺序大 yaw、小 yaw、pitch；
- `locked_angle` (segments,)：每段的锁定 roll 角；`terrain` (segments, 2)、`base_yaw` (segments,)；
- `initial_angle`、`initial_velocity` (segments, 3)，`dt`、`points` 与真值四自由度参数。

锁定期间 roll 轴不需要激励序列，采集只驱动剩余三个关节；每段使用不同锁定角，让合并关系随角度变化。参考轨迹、PID 闭环（不含前馈）与限位重试策略与 `collect_rich_data.py` 一致。

仿真采集按段随机锁定角；现场设备交付状态只有一个锁定角时全部段共用该值，使用 `python/acquisition/collect_roll_locked_real.py` 采集，字段与上面相同。

```
python3 python/acquisition/collect_roll_locked.py --segments 24 --seed 20261201
```

### 6.2 辨识

`python/identification/roll_locked_fit.py` 用线性回归辨识原四自由度模型的空间惯性基参数，几何（安装偏置）取自先验模型，作为已知量：

1. 由 `qdot` 中心差分得到 `qdd`。中心差分对应相邻两拍力矩的平均，因此回归右端取 `(τ[k-1] + τ[k]) / 2`，首点取 `τ[0]`、末点取 `τ[P-2]`；直接用 `τ[k]` 会在力矩跳变处引入系统误差。
2. 对每个采样点用 `roll_locked_inertial_basis` 与该段的锁定角、地形、底盘 yaw 构造 3×44 回归行，堆叠全部采样点得到 A φ = b，最小二乘求 44 维空间惯性基参数。
3. 对 A 做 SVD，取奇异值大于最大奇异值 1e-8 的方向为可辨识子空间 B；参考模型的不可辨识分量保持不变：φ = φ_ref + B (z - Bᵀ φ_ref)，z = Bᵀ φ。
4. 真值参数靠近伪惯量锥边界，严格保持可辨识坐标的投影不可行；改为对 pinned 参数做带正边距（伪惯量最小特征值 1e-5）的半正定锥修复，返回严格物理可行的 56 维原始参数，并报告可辨识坐标相对 z 的偏差。最终模型的安装偏置取自几何模型。
5. 用记录的力矩与初值逐段开环回放，报告 5、10、25、50、100 步的位置 RMSE 与最大误差（整段结果仅作参照，开环在长时域对参数误差极敏感）；保存模型与指标。

```
python3 python/identification/roll_locked_fit.py --data data/roll_locked_data.npz --output data/roll_locked_model.npz
```

参考模型只用于限定不可辨识方向与提供几何，不参与数据拟合。

## 7 参数转换

`python/roll_locked_convert.py` 在完整四自由度参数与合并参数之间转换。

- 完整模型转合并模型是直接转换：`full_to_roll_locked(raw, locked_angle)` 调用 `roll_locked_parameters`。
- 合并模型转完整模型缺少 14 个自由度：m2、o2、c2、I2 的 6 个对称分量与 d2。此时用一个参考完整模型限定这些自由度：在 merge(p, θr) = merged 的约束下，取到参考参数加权平方距离最小的 p。参考只用于限定自由度，不作为正则项；转换结果再合并回三自由度模型与输入一致。
  实现取自由变量 (s, u, n, I_c2)，m2 = m12 sigmoid(s)、u = o2、n = F c2，d2 取参考值，其余参数由合并关系反解，因此约束恒成立；加权距离的逐分量权重为 1/max(|参考分量|, floor)，floor 按参数类别取质量 0.05 kg、质心与偏置 0.01 m、惯量 1e-4 kg·m²、阻尼 2e-3 N·m·s/rad。结果校验质量为正、惯量正定，否则报错。

```
python3 python/roll_locked_convert.py full-to-roll --model 完整模型.npz --locked-angle 0.4 --save 合并.npz
python3 python/roll_locked_convert.py roll-to-full --merged 合并.npz --reference 参考.npz --save 完整模型.npz
```

## 8 校验

`tests/roll_locked_check.cpp` 校验：

- 合并刚体动能与 B1+B2 动能一致；
- 前向加速度与原四自由度模型在锁定状态下的 3×3 子块解一致；
- 用完整四自由度质量矩阵逐 RK4 阶段计算保持 roll 加速度为零的准确力矩，把该力矩与剩余三个力矩一起送入完整模型，按同一 RK4 轨迹与三自由度模型逐主步对照；
- 控制量梯度与中心差分一致；
- 参数灵敏度与逐参数中心差分一致；
- 惯性基与两个同几何模型之间的逆动力学差值（空间惯性基参数的线性关系）一致；
- 锁定角 0、$\pm\pi/2$、$\pi$ 下模型有效。

`tests/roll_locked_c_api_check.c` 校验 C 接口的参数、前向、逆动力学、控制量梯度、参数灵敏度、惯性基与错误返回；`tests/roll_locked_python_check.py` 校验 Python 绑定、中心差分梯度、参数灵敏度与惯性基。`tests/roll_locked_data_check.py` 校验采集数据的字段、锁定角、限位与逐拍回放一致性；`tests/roll_locked_identification_check.py` 校验辨识的可辨识坐标、再合并一致性与开环回放；`tests/roll_locked_convert_check.py` 校验两种转换的约束一致性、复制类参数与最近性。

## 9 可视化界面

仿真环境 `GimbalEnv` 支持在运行中锁定/解锁 roll 轴（`supports_roll_lock = True`）：

- `lock_roll()`：记录当前 roll 实际角度作为锁定角；如果 roll 有角速度，按完全非弹性碰撞计算碰撞后的四维速度。用当前完整四自由度质量矩阵 $M$ 与 roll 方向 $e_2$ 求解
  $M(\dot q^{+}-\dot q^{-})=e_2\Lambda$，约束 $\dot q^{+}_2=0$，因此 $\dot q^{+}=\dot q^{-}-M^{-1}e_2\,\dot q^{-}_2/(M^{-1})_{22}$。这是带预设底盘时关节约束的广义动量冲量平衡：冲量沿 roll 轴，roll 相对速度归零，其余关节速度按完整质量矩阵耦合重新分配。
- 锁定期间 `step()` 使用本文件的三自由度模型推进，roll 角固定、roll 速度为零；`unlock_roll()` 用当前三自由度状态还原四维状态（roll 角为锁定角、roll 速度为零）。
- 可视化界面按 `l` 锁定/解锁；锁定后 roll 目标固定为锁定角，roll 按键被过滤，模式文字显示锁定状态。现场设备环境 `FieldGimbalEnv` 的 `supports_roll_lock` 为 `False`，界面不提供该功能。
