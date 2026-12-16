#pragma once

// Pitch 轴独立预览控制器生产参数，与 Python 镜像 python/visualization/pitch_controller.py 逐项对应。
//
// 参数来源：research/pitch/control/params_real.json（2026-12-16 17:11 最终现场设备冻结版）：
// 模型、LQR 权重、P_N、K_LIST、G_LIST、Q/R 保持 15:11 高增益冻结值；KF 采用 process_d=2e-5
// （kProcessD=2e-5）对应稳态增益，kKfL 按 12 位有效数字冻结（与 Python 镜像逐位一致；
// cpp_params.json 的 kf.L 与原型计算值为全精度，差 <1e-8）；torque_rate_limit=8.0、delay_steps=1、
// integral_enable=false、notch_enable=false、preview_hold_ticks=2。
// 预计算矩阵由 research/pitch/control/pitch_model.py 的 build_discrete_matrices、design_lqr、
// design_kf 计算，并与 research/pitch/control/cpp_params.json、原型逐项核对。
//
// 重生成方法：
//   1) 修改 research/pitch/control/params_real.json（模型/观测器/控制参数）；
//   2) 运行 python3 research/pitch/control/export_cpp_params.py 生成 cpp_params.json；
//   3) 用 research/pitch/control/pitch_model.py 的 build_discrete_matrices、design_lqr、design_kf
//      （或 cpp_params.json 的 params/matrices/lqr/kf 数值）以双精度完整位数打印常量，
//      人工替换本文件与 Python 镜像中对应常量；
//   4) 更新测试参考值，运行 tests/ui_mpc_pitch_check.py 与 pitch_controller_check 核对数值。
// 参数冻结要点：integral_enable=false（逻辑保留）；摩擦前馈只补偿库仑项并带速度门控；
// 粘性 D=0.14 保留在 A_d4/A_d5 与 KF 均值预测；内部 notch 关闭；pitch 输出不过全局 5.5/10.7 Hz notch。

namespace tcrg::pitch::params {

// ---- 1. 模型参数（PitchModelParams，来源 params_real.json model）----
inline constexpr double kMassPitch = 0.01977577729724822;
inline constexpr double kModeCoupling = 0.08893992870977178;
inline constexpr double kModeStiffness = 796.8323809263503;
inline constexpr double kModeDamping = 1.5305839408289472;
inline constexpr double kModeFrequencyHz = 5.8;
inline constexpr double kModeDampingRatio = 0.035;
// 现场设备辨识时重力前馈以 hybrid_fit 定义；生产运行时用下方固定二次曲线，保留该标志仅作来源记录
inline constexpr bool kGravityModeHybridFit = true;
inline constexpr double kGravityOffset = 0.1;
inline constexpr double kGravitySlope = 0.7;
inline constexpr double kGravityReference = 0.0;
// 固定重力曲线 g(q) = kGravityPoly0 + kGravityPoly1*q + kGravityPoly2*q^2（N·m）
inline constexpr double kGravityPoly0 = 1.1391447524590799;
inline constexpr double kGravityPoly1 = 0.9807542760368761;
inline constexpr double kGravityPoly2 = -0.49557000734381296;
// 仅用于 KF 线性化/预计算，运行时不直接使用
inline constexpr double kGravitySlopeLinear = 1.093546009708328;
inline constexpr double kFrictionCoulomb = 0.12;
inline constexpr double kFrictionViscous = 0.14;
inline constexpr double kFrictionVelocityScale = 0.03;
inline constexpr double kStaticFrictionLimit = 0.2;

// J_eff = mass_pitch - mode_coupling^2 = 0.011865466378348934
inline constexpr double kInertiaEff = kMassPitch - kModeCoupling * kModeCoupling;

// ---- 2. 观测器参数（PitchObserverParams）----
inline constexpr int kDelaySteps = 1;
inline constexpr double kObserverDt = 0.01;
inline constexpr double kSigmaQ = 0.00012;
inline constexpr double kSigmaV = 0.06;
inline constexpr double kProcessQ = 1e-12;
inline constexpr double kProcessV = 2e-06;
inline constexpr double kProcessDelta = 1e-08;
inline constexpr double kProcessDeltadot = 2e-05;
inline constexpr double kProcessD = 2e-05;
inline constexpr bool kUseVelocityMeasurement = true;
inline constexpr bool kSteadyStateGain = true;

// ---- 3. 控制器参数（PitchControlParams）----
inline constexpr int kHorizon = 20;
inline constexpr double kQWeight = 40.0;
inline constexpr double kVWeight = 0.25;
inline constexpr double kDeltaWeight = 400.0;
inline constexpr double kDeltadotWeight = 4.0;
inline constexpr double kUWeight = 0.01;
inline constexpr double kTerminalScale = 1.0;
inline constexpr double kTargetRate = 3.0;
inline constexpr double kTargetLower = -0.4256;
inline constexpr double kTargetUpper = 0.198;
inline constexpr int kPreviewHoldTicks = 2;
inline constexpr bool kPreviewModeNone = false;
inline constexpr bool kFrictionFeedforward = true;
inline constexpr bool kFrictionFeedback = false;
inline constexpr double kFrictionFeedforwardGate = 0.08;
inline constexpr double kFrictionFeedforwardGateWidth = 0.03;
inline constexpr bool kIntegralEnable = false;
inline constexpr double kIntegralEngage = 0.0035;
inline constexpr double kIntegralRelease = 0.0015;
inline constexpr double kIntegralVelocity = 0.03;
inline constexpr double kIntegralVelocityRelease = 0.06;
inline constexpr double kIntegralGain = 60.0;
inline constexpr double kIntegralLimit = 0.12;
inline constexpr double kIntegralDecayTime = 0.03;
inline constexpr bool kIntegralTargetMovingReset = true;
inline constexpr double kTorqueLimit = 3.992;
inline constexpr double kTorqueRateLimit = 8.0;
inline constexpr double kAngularVelocityLimit = 8.0;
inline constexpr double kSoftVelocityLimit = 0.0;
inline constexpr double kSoftVelocityGain = 0.0;
inline constexpr double kLimitMargin = 0.07;
inline constexpr double kLimitGain = 300.0;
inline constexpr bool kSoftLimitEnable = true;
inline constexpr bool kNotchEnable = false;
inline constexpr int kNotchCount = 2;
inline constexpr double kNotchFrequencies[2] = {5.5, 10.7};
inline constexpr double kNotchQ = 8.0;
inline constexpr double kNotchDepthDb = -15.0;

// ---- 4. 预计算矩阵（dt = observer.dt；A_d4 用 gravity_slope=0，含粘性 D）----
inline constexpr double kAD4[4][4] = {
    {1.0, 0.009436922571436827, 0.2816591785807413, 0.0014953350921793735},
    {0.0, 0.8902234586523675, 54.3790907502436, 0.38611246764316937},
    {0.0, 4.948629843011965e-05, 0.9358709496250268, 0.009660836452989466},
    {0.0, 0.00955417084855863, -12.534539767204548, 0.9117941604123924},
};

inline constexpr double kBD4[4] = {0.004021981632594088, 0.784118152483089, -0.00035347356021513815, -0.0682440774897045};

inline constexpr double kQDiag[4] = {40.0, 0.25, 400.0, 4.0};

inline constexpr double kRWeight = 0.01;

// 终端代价 P_N（= P_ss * terminal_scale）
inline constexpr double kPN[4][4] = {
    {398.74188050220056, 5.37087650579282, 158.3178309140886, 39.89517093774268},
    {5.37087650579282, 0.6510847429963811, -25.672751465105016, 3.960312942869045},
    {158.3178309140886, -25.672751465105016, 34179.6300171703, -127.92496291297208},
    {39.89517093774268, 3.960312942869045, -127.92496291297208, 45.894508405158504},
};

// 有限时域 preview LQR 增益，k=0..N-1；终端代价为 P_ss 时各拍接近常数
inline constexpr double kKList[20][4] = {
    {13.172783543300463, 1.173135120376014, -34.857716849740164, 0.22410551418719704},
    {13.172783543300461, 1.1731351203760139, -34.85771684974018, 0.22410551418719726},
    {13.172783543300454, 1.173135120376014, -34.857716849740136, 0.2241055141871976},
    {13.172783543300469, 1.173135120376014, -34.85771684974014, 0.22410551418720026},
    {13.17278354330046, 1.173135120376014, -34.8577168497402, 0.2241055141871997},
    {13.172783543300474, 1.1731351203760143, -34.85771684974011, 0.22410551418720026},
    {13.172783543300461, 1.1731351203760143, -34.857716849740115, 0.22410551418720226},
    {13.172783543300465, 1.1731351203760145, -34.85771684974006, 0.22410551418720193},
    {13.172783543300469, 1.173135120376014, -34.857716849739994, 0.22410551418720026},
    {13.172783543300477, 1.173135120376014, -34.85771684974001, 0.2241055141871955},
    {13.17278354330046, 1.1731351203760139, -34.85771684974002, 0.2241055141871976},
    {13.172783543300465, 1.1731351203760134, -34.857716849740065, 0.22410551418719382},
    {13.172783543300465, 1.1731351203760139, -34.85771684974013, 0.2241055141871945},
    {13.172783543300465, 1.173135120376014, -34.85771684974017, 0.22410551418719793},
    {13.172783543300483, 1.1731351203760145, -34.857716849740214, 0.22410551418720126},
    {13.17278354330048, 1.173135120376015, -34.857716849740115, 0.22410551418720726},
    {13.172783543300488, 1.1731351203760148, -34.85771684973997, 0.22410551418720603},
    {13.172783543300502, 1.1731351203760152, -34.857716849739774, 0.2241055141872107},
    {13.172783543300499, 1.173135120376015, -34.85771684973958, 0.22410551418720837},
    {13.172783543300511, 1.1731351203760143, -34.8577168497398, 0.2241055141872036},
};

inline constexpr double kGList[20][4] = {
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.01744758017348889, 3.401548187109141, -0.0015333879774792588, -0.29604660640865155},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.0174475801734889, 3.401548187109143, -0.0015333879774792598, -0.2960466064086517},
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.017447580173488905, 3.4015481871091438, -0.00153338797747926, -0.29604660640865177},
    {0.017447580173488905, 3.4015481871091438, -0.00153338797747926, -0.29604660640865177},
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488898, 3.4015481871091424, -0.0015333879774792594, -0.29604660640865166},
    {0.017447580173488894, 3.4015481871091415, -0.0015333879774792592, -0.2960466064086516},
    {0.017447580173488936, 3.4015481871091495, -0.0015333879774792627, -0.29604660640865227},
};

// 稳态 KF 增益：x_hat = x_pred + kKfL * (y - [q_pred, v_pred])，y = [q_obs, v_obs]
inline constexpr double kKfL[5][2] = {
    {0.81160235217, 0.00026686291023},
    {66.715727558, 0.052756997169},
    {0.38382404764, 0.00043150646088},
    {2.8529357561, 0.010589927764},
    {13.684195948, 0.017319826801},
};

// ---- 5. 运行期派生常量 ----
inline constexpr int kPreviewLength = kHorizon + 1;
inline constexpr int kPredictionLength = kHorizon;
// applied_pitch_history 由调用方传入，内部只保留最近 kAppliedHistoryCapacity 拍
inline constexpr int kAppliedHistoryCapacity = 8;

static_assert(kHorizon == 20, "kKList/kGList 按 horizon=20 写入");
static_assert(kDelaySteps >= 0 && kDelaySteps < kAppliedHistoryCapacity,
              "delay_steps 必须小于内部历史容量");
static_assert(kNotchCount == 2, "kNotchFrequencies 当前为两个中心频率");

}  // namespace tcrg::pitch::params
