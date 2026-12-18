// 校验 pitch 独立预览控制器（task-8，最终现场设备冻结参数）：
// 1) 固定序列 A/B 对照 Python 生产镜像生成的参考输出；
// 2) 冻结常量守卫、protection、rate limit（8.0 不构成约束）、external target、applied history 与参数校验；
// 3) --dump 输出完整输入/输出 JSON 行，供 tests/ui_mpc_pitch_check.py 做 C++/Python 逐拍全字段对照。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gimbal_control/pitch_controller.h"

namespace {

using tcrg::pitch::PitchController;
using tcrg::pitch::PitchPreviewInput;
using tcrg::pitch::PitchStepResult;
namespace params = tcrg::pitch::params;

// ==== 固定输入序列 A/B 与 Python 生产镜像参考输出（由 python/visualization/pitch_controller.py 生成，人工写入）====
// ==== 固定输入序列 A（24 步：外部 target、direction、applied history）====
const double kSeqAQ[24] = {-0.20000000000000001, -0.17581744973074048, -0.15347931727301434, -0.13453882742098322, -0.12001279190875487, -0.11022107719522956, -0.10473610458346548, -0.10245035549532286, -0.1017512243028274, -0.10077561329884559, -0.097704074859237849, -0.091048062216685474, -0.0798849382650752, -0.064003639671604606, -0.043937999136169623, -0.020882464945967787, 0.0034964761455148091, 0.027323400534158278, 0.048810035915474587, 0.066537590160944599, 0.079680747398701443, 0.088137967242648413, 0.092547515786752854, 0.094186697423007393};
const double kSeqAV[24] = {0.12, 0.15189107102305963, 0.14047344401804837, 0.081077519758698743, -0.0017299650167136998, -0.070266032561193903, -0.099219756929782216, -0.091587055461459371, -0.07338328768778131, -0.071501268474306712, -0.091768878212807728, -0.11400468178526704, -0.10787811006420861, -0.057500325158393983, 0.02406263669176582, 0.10163947859660194, 0.14135079424869382, 0.13323767297663786, 0.096361937046086504, 0.062813686159419277, 0.052918908182612745, 0.060471047389053276, 0.059088550319899097, 0.024685776233366676};
const double kSeqATarget[24] = {-0.20000000000000001, -0.20000000000000001, -0.20000000000000001, -0.17000000000000001, -0.14000000000000001, -0.11000000000000001, -0.080000000000000016, -0.050000000000000017, -0.020000000000000018, 0.0099999999999999811, 0.03999999999999998, 0.069999999999999979, 0.099999999999999978, 0.12999999999999998, 0.15999999999999998, 0.18999999999999997, 0.19800000000000001, -0.10000000000000001, -0.13, -0.16, -0.19, -0.22, -0.25, -0.25};
const double kSeqADirection[24] = {0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, -1, -1, -1, -1, -1, 0};
const double kSeqAHistOlder[24] = {-0.29999999999999999, -0.28660094673768177, -0.24760068447290348, -0.18648299048119935, -0.10870732634300208, -0.021221160500310872, 0.068160628407926069, 0.15145383137995727, 0.22121811466237362, 0.27122164260511827, 0.29699774898013359, 0.29624393097265944, 0.26902752490024417, 0.21777969126004207, 0.14707824640220982, 0.063238739829233906, -0.026249695031833917, -0.11339332281389407, -0.19040786278279018, -0.25041383545174795, -0.28805108599510976, -0.2999575909150245, -0.28506977758755886, -0.24471753003760721};
const double kSeqAHistLast[24] = {0, 0.39177021544168122, 0.5365883939231586, 0.59899799464162173, 0.56371897073027277, 0.43938885764158264, 0.2564480032239469, 0.059686708924152065, -0.10272099812317131, -0.1910120470660388, -0.18356970986525539, -0.08221613022815677, 0.088233800720429661, 0.28604799523512625, 0.46279463948751565, 0.57519999070989558, 0.59574329864935271, 0.51939484504939615, 0.36484739409670264, 0.16993955181527629, -0.017608444355747904, -0.15187830398866803, -0.1999960826202814, -0.15018086987537144};
// 序列 A 参考输出（Python 生产镜像，最终冻结参数：KF process_d=2e-5、rate_limit=8.0、LQR 高增益）
const double kSeqATorque[24] = {1.4765920820510343, -1.0300277950073795, -3.1456801778531513, -2.3404826031882333, -0.9363124067470483, 0.93560160765948086, 2.1038710403249965, 2.9742025649891111, 3.4791398471863322, 3.607178027086138, 3.4128208380044311, 3.34104392980759, 2.6458830494079262, 1.8235185444119644, 0.85690387108186716, 0.10813749051992372, -0.25389224198764859, -3.992, -3.992, -3.992, -3.992, -3.992, -3.992, -3.992};
const double kSeqATorqueRaw[24] = {1.4765920820510343, -1.0300277950073795, -3.1456801778531513, -2.3404826031882333, -0.9363124067470483, 0.93560160765948086, 2.1038710403249965, 2.9742025649891111, 3.4791398471863322, 3.607178027086138, 3.4128208380044311, 3.34104392980759, 2.6458830494079262, 1.8235185444119644, 0.85690387108186716, 0.10813749051992372, -0.25389224198764859, -4.1781253932203235, -5.0758570680566848, -5.0032048111164089, -4.8713175324648557, -4.839810160563621, -5.2237942232594925, -4.4346279700883002};
const double kSeqATorqueLimited[24] = {1.4765920820510343, -1.0300277950073795, -3.1456801778531513, -2.3404826031882333, -0.9363124067470483, 0.93560160765948086, 2.1038710403249965, 2.9742025649891111, 3.4791398471863322, 3.607178027086138, 3.4128208380044311, 3.34104392980759, 2.6458830494079262, 1.8235185444119644, 0.85690387108186716, 0.10813749051992372, -0.25389224198764859, -3.992, -3.992, -3.992, -3.992, -3.992, -3.992, -3.992};
const double kSeqATargetOut[24] = {-0.20000000000000001, -0.20000000000000001, -0.20000000000000001, -0.17000000000000001, -0.14000000000000001, -0.11000000000000001, -0.080000000000000016, -0.050000000000000017, -0.020000000000000018, 0.0099999999999999811, 0.03999999999999998, 0.069999999999999979, 0.099999999999999978, 0.12999999999999998, 0.15999999999999998, 0.18999999999999997, 0.19800000000000001, -0.10000000000000001, -0.13, -0.16, -0.19, -0.22, -0.25, -0.25};
const double kSeqADhat[24] = {0, 0.39568430034738322, 0.61317169622175349, 0.57656051647414275, 0.41739964159427073, 0.28342553965884926, 0.24729597585786822, 0.29331605548964307, 0.37331909290234355, 0.46867227695742836, 0.56798078968925825, 0.6738970556695405, 0.77932400774493349, 0.8722726876397946, 0.93895847061981585, 0.97912480245610323, 1.0021006618124715, 1.0188216688167284, 1.0369538991229716, 1.0599695153757362, 1.088355949432571, 1.1211717303775066, 1.1567456618664864, 1.1868184538016351};
const double kSeqAQpred[24] = {-0.20240766181934727, -0.16784652304774611, -0.13185048370428393, -0.10864604897408869, -0.10011074882627773, -0.10116986181303804, -0.10506220961554114, -0.10752458966188101, -0.10853804255599775, -0.10655704571133613, -0.10038926436632672, -0.089633547790420362, -0.072614634899938801, -0.050177132459480099, -0.02455693965420299, 0.0017452568495715838, 0.02658310121244772, 0.048310683146999156, 0.065805573032420767, 0.078515066039002934, 0.08651862159716979, 0.090546143412616922, 0.092277982549228615, 0.093406008166517049};
const double kSeqAPreview0[24] = {-0.20000000000000001, -0.20000000000000001, -0.20000000000000001, -0.14000000000000001, -0.11000000000000001, -0.080000000000000016, -0.050000000000000017, -0.020000000000000018, 0.0099999999999999811, 0.03999999999999998, 0.069999999999999979, 0.099999999999999978, 0.12999999999999998, 0.15999999999999998, 0.18999999999999997, 0.19800000000000001, 0.19800000000000001, -0.10000000000000001, -0.16, -0.19, -0.22, -0.25, -0.28000000000000003, -0.25};
const double kSeqAPreview20[24] = {-0.20000000000000001, -0.20000000000000001, -0.20000000000000001, -0.11000000000000001, -0.080000000000000016, -0.050000000000000017, -0.020000000000000018, 0.0099999999999999811, 0.03999999999999998, 0.069999999999999979, 0.099999999999999978, 0.12999999999999998, 0.15999999999999998, 0.18999999999999997, 0.19800000000000001, 0.19800000000000001, 0.19800000000000001, -0.10000000000000001, -0.19, -0.22, -0.25, -0.28000000000000003, -0.31000000000000005, -0.25};
const double kSeqAPredPitch4[24] = {-0.20383906220363154, -0.14194621695977927, -0.10010989344593266, -0.068004983585775614, -0.077888849858790563, -0.092098699669714013, -0.099017953784923354, -0.093389409397099415, -0.082173235867094574, -0.06541521939966001, -0.044495346224981372, -0.019074298980338023, 0.0095540402271365489, 0.039608457988566867, 0.061370249680716138, 0.077323782712979308, 0.089709494664552775, 0.01150438950739445, -0.0030606677041690455, -0.0068066660272965915, -0.012448875231739858, -0.018589349058707939, -0.022833738715206036, -0.0054761471604233801};
const double kSeqAPredPitch19[24] = {-0.20341603368854469, -0.21419049368911725, -0.2181780327432957, -0.12776646958726667, -0.088290866933168358, -0.050440615380532447, -0.018607081114772914, 0.0094603955453472083, 0.035250511411819702, 0.060311775686333023, 0.085474191253364126, 0.11105666430098919, 0.13758341874802874, 0.16583825104023475, 0.17572387858660982, 0.17975099097580924, 0.1843771374706841, -0.087601266124675128, -0.16607184237670408, -0.19227372731052367, -0.22013480551588982, -0.24905445537784682, -0.27790663873037091, -0.22495426023836074};
const double kSeqAPredTorque19[24] = {0.9430463596426929, 0.62132022191576641, 0.44746674449403168, 0.51787097669256799, 0.44669356005290645, 0.44999689352915601, 0.46364658259992908, 0.47353926962233855, 0.47107795476579228, 0.45476517914574227, 0.42204210447592805, 0.36778850956137998, 0.29692799704488593, 0.21842208066129043, 0.15792445530004884, 0.11725245490906899, 0.095097632033222856, -0.010149187538061266, 0.03494607197176447, 0.053954265884931463, 0.069259534873578721, 0.077395910988718786, 0.079708270301418249, 0.048096704902810483};
const double kSeqATargetMoving[24] = {0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
// ==== 序列 B 参考输出（preview 输入，q=v=target=direction=0，history=nullptr）====
const double kSeqBTorque[12] = {2.8115328492092879, 0.83457443412611176, 1.4706188080859044, 1.8744437407746144, 3.992, 2.0888716389064377, 3.3481502009618844, 3.8488744013467615, 3.7480520185892585, 3.7326356923936292, 3.992, 3.9814109810972189};
const double kSeqBDhat[12] = {0, 0.072240322479236882, 0.020423651015509109, -0.074786172330396208, -0.092724700414451036, -0.10960906638210423, -0.2826937767513063, -0.44128858942657645, -0.49825162716024818, -0.57074252293255723, -0.66104275157606152, -0.73213699524396381};
const double kSeqBQpred[12] = {-0.0042508995570977462, 0.0024782768394913117, 0.0064122156317317179, 0.0012828503232930467, 0.0010103983123909248, 0.010273714905699446, 0.010649238239724426, 0.0037143879155324706, 0.004448158747162036, 0.0057363108969935512, 0.0045736570883843763, 0.0044431811791711857};
const double kSeqBPreview0[12] = {0.029999999999999999, 0.029999999999999999, 0.029999999999999999, 0.029999999999999999, 0, 0, 0, 0, 0.19800000000000001, 0.19800000000000001, 0.19800000000000001, 0.19800000000000001};
const double kSeqBPreview1[12] = {0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.029999999999999999, 0.029999999999999999, 0.029999999999999999, 0.029999999999999999, -0.42559999999999998, -0.42559999999999998, -0.42559999999999998, -0.42559999999999998};
const double kSeqBPreview2[12] = {0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.10000000000000001, 0.10000000000000001, 0.10000000000000001, 0.10000000000000001};
const double kSeqBPreview20[12] = {0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.059999999999999998, 0.14999999999999999, 0.14999999999999999, 0.14999999999999999, 0.14999999999999999, 0.10000000000000001, 0.10000000000000001, 0.10000000000000001, 0.10000000000000001};
const double kSeqBPredPitch4[12] = {0.012940010928981095, 0.028459678348042968, 0.023833835037328249, 0.010311133334716869, 0.077267390837601202, 0.087332492975150472, 0.070561232707036875, 0.05500366823662857, 0.011547990295271282, 0.013916726671359202, 0.015517134494836106, 0.022447893562778768};
const double kSeqBPredPitch19[12] = {0.053974008248406501, 0.053021278789919725, 0.056280007825046649, 0.060114060888463175, 0.16336433576249929, 0.16820621980395012, 0.17611361668431469, 0.18149511752986, 0.12098677129011939, 0.12073081567025878, 0.11949377044252817, 0.11635610801358828};


constexpr int kSeqLength = 24;
constexpr int kSeqBSteps = 12;
constexpr double kDt = 0.01;
constexpr double kTolerance = 1e-9;
constexpr double kExactTolerance = 1e-12;

// 场景 B 的预览输入序列
const double kFutureB[6] = {1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
const double kFutureBPriority[4] = {-1.0, -1.0, -1.0, 0.0};
const double kReferenceB[8] = {0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.15, 0.15};
const double kClipReferenceB[3] = {0.5, -0.5, 0.1};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_close(double actual, double expected, const std::string& what,
                   double tolerance = kTolerance) {
    if (!(std::fabs(actual - expected) <= tolerance)) {
        char buffer[320];
        std::snprintf(buffer, sizeof(buffer), "%s: 实际=%.17g 参考=%.17g 差=%.3e 容差=%.3e",
                      what.c_str(), actual, expected, std::fabs(actual - expected), tolerance);
        throw std::runtime_error(buffer);
    }
}

void require_results_equal(const PitchStepResult& a, const PitchStepResult& b,
                           const std::string& label, double tolerance) {
    require_close(a.torque, b.torque, label + " torque", tolerance);
    require_close(a.torque_raw, b.torque_raw, label + " torque_raw", tolerance);
    require_close(a.torque_limited, b.torque_limited, label + " torque_limited", tolerance);
    require_close(a.target, b.target, label + " target", tolerance);
    require(a.protection == b.protection, label + " protection 不一致");
    require(a.target_moving == b.target_moving, label + " target_moving 不一致");
    require(a.external_target == b.external_target, label + " external_target 不一致");
    require_close(a.d_hat, b.d_hat, label + " d_hat", tolerance);
    require_close(a.q_hat, b.q_hat, label + " q_hat", tolerance);
    require_close(a.v_hat, b.v_hat, label + " v_hat", tolerance);
    require_close(a.q_pred, b.q_pred, label + " q_pred", tolerance);
    require_close(a.v_pred, b.v_pred, label + " v_pred", tolerance);
    require_close(a.mode_delta, b.mode_delta, label + " mode_delta", tolerance);
    require_close(a.mode_deltadot, b.mode_deltadot, label + " mode_deltadot", tolerance);
    require_close(a.integral, b.integral, label + " integral", tolerance);
    require_close(a.observer_residual_q, b.observer_residual_q, label + " residual_q", tolerance);
    require_close(a.observer_residual_v, b.observer_residual_v, label + " residual_v", tolerance);
    require_close(a.u_prev_used, b.u_prev_used, label + " u_prev_used", tolerance);
    require_close(a.e_act, b.e_act, label + " e_act", tolerance);
    require(a.preview_length == b.preview_length, label + " preview_length 不一致");
    for (int index = 0; index < a.preview_length; ++index) {
        require_close(a.preview[index], b.preview[index], label + " preview", tolerance);
    }
    require(a.prediction_length == b.prediction_length, label + " prediction_length 不一致");
    for (int index = 0; index < a.prediction_length; ++index) {
        require_close(a.predicted_pitch[index], b.predicted_pitch[index], label + " predicted_pitch",
                      tolerance);
        require_close(a.predicted_torque[index], b.predicted_torque[index],
                      label + " predicted_torque", tolerance);
    }
}

double gravity_value(double q) {
    return (params::kGravityPoly0 + params::kGravityPoly1 * q) + params::kGravityPoly2 * (q * q);
}

double friction_value(double v) {
    return params::kFrictionCoulomb * std::tanh(v / std::max(params::kFrictionVelocityScale, 1e-9)) +
           params::kFrictionViscous * v;
}

// 冻结参数守卫：任何数值漂移都在这里直接失败。
void check_frozen_constants() {
    require(params::kDelaySteps == 1, "冻结 delay_steps 应为 1");
    require_close(params::kProcessD, 2e-05, "冻结 process_d=2e-5", 1e-15);
    require_close(params::kTorqueRateLimit, 8.0, "冻结 torque_rate_limit=8.0", 1e-15);
    require_close(params::kTorqueLimit, 3.992, "冻结 torque_limit=3.992", 1e-15);
    require_close(params::kAngularVelocityLimit, 8.0, "冻结保护阈值=8.0", 1e-15);
    require_close(params::kQWeight, 40.0, "冻结 q_weight=40", 1e-15);
    require_close(params::kVWeight, 0.25, "冻结 v_weight=0.25", 1e-15);
    require_close(params::kDeltaWeight, 400.0, "冻结 delta_weight=400", 1e-15);
    require_close(params::kDeltadotWeight, 4.0, "冻结 deltadot_weight=4", 1e-15);
    require_close(params::kUWeight, 0.01, "冻结 u_weight=0.01", 1e-15);
    require(!params::kIntegralEnable, "冻结 integral_enable=false");
    require(!params::kNotchEnable, "冻结 notch_enable=false");
    require(params::kPreviewHoldTicks == 2, "冻结 preview_hold_ticks=2");
    require_close(params::kKfL[0][0], 0.81160235217, "冻结 KF L[0][0]", 1e-12);
    require_close(params::kKfL[4][0], 13.684195948, "冻结 KF L[4][0]", 1e-12);
    require_close(params::kGravityPoly0, 1.1391447524590799, "冻结重力常数项", 1e-15);
}

// 固定输入序列对照 Python 镜像参考输出；同时核对 8 拍零填充历史与超长历史截断的等价性。
void check_reference_sequence_a() {
    PitchController controller;
    PitchController padded_controller;
    PitchController overlong_controller;
    controller.reset(kSeqAQ[0], kSeqAV[0]);
    padded_controller.reset(kSeqAQ[0], kSeqAV[0]);
    overlong_controller.reset(kSeqAQ[0], kSeqAV[0]);
    const double initial_u_prev = gravity_value(kSeqAQ[0]) + friction_value(kSeqAV[0]);
    int changed_over_old_limit = 0;
    for (int k = 0; k < kSeqLength; ++k) {
        const double history[2] = {kSeqAHistOlder[k], kSeqAHistLast[k]};
        const std::array<double, 8> padded = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                              kSeqAHistOlder[k], kSeqAHistLast[k]};
        const std::array<double, 10> overlong = {99.0, -99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                 kSeqAHistOlder[k], kSeqAHistLast[k]};
        const PitchStepResult result = controller.step(
            kSeqAQ[k], kSeqAV[k], kSeqATarget[k], kSeqADirection[k], kDt, history, 2);
        const PitchStepResult padded_result = padded_controller.step(
            kSeqAQ[k], kSeqAV[k], kSeqATarget[k], kSeqADirection[k], kDt, padded.data(), 8);
        const PitchStepResult overlong_result = overlong_controller.step(
            kSeqAQ[k], kSeqAV[k], kSeqATarget[k], kSeqADirection[k], kDt, overlong.data(), 10);
        const std::string label = "序列 A step " + std::to_string(k);
        require(!result.protection, label + " 不应触发保护");
        require(result.preview_length == params::kPreviewLength, label + " preview_length 错误");
        require(result.prediction_length == params::kPredictionLength,
                label + " prediction_length 错误");
        require_close(result.torque, kSeqATorque[k], label + " torque");
        require_close(result.torque_raw, kSeqATorqueRaw[k], label + " torque_raw");
        require_close(result.torque_limited, kSeqATorqueLimited[k], label + " torque_limited");
        require_close(result.target, kSeqATargetOut[k], label + " target");
        require_close(result.d_hat, kSeqADhat[k], label + " d_hat");
        require_close(result.q_pred, kSeqAQpred[k], label + " q_pred");
        require_close(result.preview[0], kSeqAPreview0[k], label + " preview[0]");
        require_close(result.preview[20], kSeqAPreview20[k], label + " preview[20]");
        require_close(result.predicted_pitch[4], kSeqAPredPitch4[k], label + " predicted_pitch[4]");
        require_close(result.predicted_pitch[19], kSeqAPredPitch19[k],
                      label + " predicted_pitch[19]");
        require_close(result.predicted_torque[19], kSeqAPredTorque19[k],
                      label + " predicted_torque[19]");
        require(result.target_moving == (kSeqATargetMoving[k] > 0.5), label + " target_moving");
        const double expected_u_prev = (k >= 1) ? kSeqATorque[k - 1] : initial_u_prev;
        require_close(result.u_prev_used, expected_u_prev, label + " u_prev_used");
        // 最终冻结 rate_limit=8.0，在 torque_limit=3.992 下不构成约束
        require_close(result.torque, result.torque_limited, label + " 速率限制不应生效",
                      kExactTolerance);
        require(std::fabs(result.torque - result.u_prev_used) <= params::kTorqueRateLimit + 1e-9,
                label + " 速率限制未满足");
        require(std::fabs(result.torque) <= params::kTorqueLimit + 1e-9,
                label + " 最终力矩超过上限");
        require(std::fabs(result.torque_limited) <= params::kTorqueLimit + 1e-9,
                label + " 限幅前力矩超过上限");
        if (std::fabs(result.torque - result.u_prev_used) > 1.2 + 1e-6) {
            ++changed_over_old_limit;
        }
        require_results_equal(result, padded_result, label + " 零填充历史", kExactTolerance);
        require_results_equal(result, overlong_result, label + " 超长历史", kExactTolerance);
    }
    require(changed_over_old_limit >= 1, "序列 A 应出现超过旧速率限幅 1.2 的指令变化");
}

// 预览输入序列：future_directions、reference_preview、优先级与边界裁剪。
void check_reference_sequence_b() {
    PitchController controller;
    controller.reset(0.0, 0.0);
    for (int k = 0; k < kSeqBSteps; ++k) {
        PitchPreviewInput preview{};
        if (k < 4) {
            preview.future_directions = kFutureB;
            preview.future_direction_count = 6;
        } else if (k < 8) {
            preview.future_directions = kFutureBPriority;
            preview.future_direction_count = 4;
            preview.reference_preview = kReferenceB;
            preview.reference_preview_count = 8;
        } else {
            preview.reference_preview = kClipReferenceB;
            preview.reference_preview_count = 3;
        }
        const PitchStepResult result = controller.step(0.0, 0.0, 0.0, 0.0, kDt, nullptr, 0, &preview);
        const std::string label = "序列 B step " + std::to_string(k);
        require(!result.protection, label + " 不应触发保护");
        require(result.preview_length == params::kPreviewLength, label + " preview_length 错误");
        require(result.prediction_length == params::kPredictionLength,
                label + " prediction_length 错误");
        require_close(result.torque, kSeqBTorque[k], label + " torque");
        require_close(result.d_hat, kSeqBDhat[k], label + " d_hat");
        require_close(result.q_pred, kSeqBQpred[k], label + " q_pred");
        require_close(result.preview[0], kSeqBPreview0[k], label + " preview[0]");
        require_close(result.preview[1], kSeqBPreview1[k], label + " preview[1]");
        require_close(result.preview[2], kSeqBPreview2[k], label + " preview[2]");
        require_close(result.preview[20], kSeqBPreview20[k], label + " preview[20]");
        require_close(result.predicted_pitch[4], kSeqBPredPitch4[k], label + " predicted_pitch[4]");
        require_close(result.predicted_pitch[19], kSeqBPredPitch19[k],
                      label + " predicted_pitch[19]");
    }
    // reference_preview 优先于 future_directions：k=4 同时提供两者，preview[0] 取参考序列首项 0
    require_close(kSeqBPreview0[4], 0.0, "参考序列优先");
    // 缺省 hold：当前方向保持 preview_hold_ticks 拍
    require_close(kSeqBPreview0[0], 0.03, "hold 预览第 1 拍");
    require_close(kSeqBPreview1[0], 0.06, "hold 预览第 2 拍");
    require_close(kSeqBPreview2[0], 0.06, "hold 预览第 3 拍");
}

// 速率限制参考内部 u_prev（不使用 applied 末元素）；KF 用 history[-2]、Smith 用 history[-1]。
void check_rate_limit_and_history_indices() {
    {
        PitchController controller;
        controller.reset(0.0, 0.0);
        const double history[2] = {0.0, 2.0};
        const PitchStepResult result = controller.step(0.0, 0.0, params::kTargetUpper, 1.0, kDt,
                                                       history, 2);
        require_close(result.u_prev_used, params::kGravityPoly0,
                      "第一步速率限制参考应为初始静态力矩");
        require_close(result.torque, result.torque_limited,
                      "rate_limit=8.0 时硬限幅后不应继续被速率限制", kExactTolerance);
        require(std::fabs(result.torque - result.u_prev_used) > 1.2 + 1e-6,
                "新速率限幅 8.0 应允许超过旧 1.2 的指令变化");
        require(std::fabs(result.torque - result.u_prev_used) <= params::kTorqueRateLimit + 1e-9,
                "applied 末元素不应参与速率限制");
        require_close(result.predicted_torque[0], 2.0, "预测步 1 应使用 applied 末元素");
        require_close(result.predicted_torque[1], result.torque, "预测步 2 应为当前输出");
    }
    {
        PitchController with_history;
        PitchController without_history;
        with_history.reset(0.0, 0.0);
        without_history.reset(0.0, 0.0);
        const double history_nonzero[2] = {0.0, 2.0};
        const double history_zero[2] = {0.0, 0.0};
        const PitchStepResult a = with_history.step(0.0, 0.0, 0.0, 0.0, kDt, history_nonzero, 2);
        const PitchStepResult b = without_history.step(0.0, 0.0, 0.0, 0.0, kDt, history_zero, 2);
        require(std::fabs(a.q_pred - b.q_pred) > 1e-4, "Smith 应使用 applied 末元素预测");
        require(std::fabs(a.torque - b.torque) > 1e-4, "applied 历史应影响输出");
        require_close(a.u_prev_used, b.u_prev_used, "历史不应影响 u_prev_used", kExactTolerance);
        require_close(a.predicted_torque[0], 2.0, "预测步 1 指令");
        require_close(b.predicted_torque[0], 0.0, "预测步 1 指令");
    }
    {
        PitchController controller_a;
        PitchController controller_b;
        controller_a.reset(0.0, 0.0);
        controller_b.reset(0.0, 0.0);
        const double first_history[2] = {0.0, 0.0};
        controller_a.step(0.0, 0.0, 0.0, 0.0, kDt, first_history, 2);
        controller_b.step(0.0, 0.0, 0.0, 0.0, kDt, first_history, 2);
        const double history_a[2] = {0.0, 0.5};
        const double history_b[2] = {1.5, 0.5};
        const PitchStepResult a = controller_a.step(0.01, 0.2, 0.0, 0.0, kDt, history_a, 2);
        const PitchStepResult b = controller_b.step(0.01, 0.2, 0.0, 0.0, kDt, history_b, 2);
        require(std::fabs(a.q_pred - b.q_pred) > 1e-5, "KF 应使用 history[-1-D]");
        require(std::fabs(a.q_hat - b.q_hat) > 1e-6, "KF 新息应随 history[-2] 变化");
        require_close(a.predicted_torque[0], 0.5, "Smith 末元素一致");
        require_close(b.predicted_torque[0], 0.5, "Smith 末元素一致");
        require_close(a.u_prev_used, b.u_prev_used, "速率限制参考不受历史影响", kExactTolerance);
    }
}

// applied history 缺省时退回内部历史；内部历史与显式回传全部历史逐拍一致（且超过 8 拍只保留最近 8 拍）。
void check_internal_history_fallback() {
    PitchController internal_controller;
    PitchController applied_controller;
    internal_controller.reset(-0.1, 0.0);
    applied_controller.reset(-0.1, 0.0);
    std::vector<double> outputs;
    double target = -0.1;
    static const double empty_history[1] = {0.0};
    for (int k = 0; k < 16; ++k) {
        const double direction = (k < 10) ? 1.0 : -1.0;
        target = std::min(std::max(target + direction * params::kTargetRate * kDt,
                                   params::kTargetLower),
                          params::kTargetUpper);
        const double q = -0.1 + 0.002 * k;
        const double v = 0.1 * std::sin(0.3 * k);
        const PitchStepResult internal_result =
            internal_controller.step(q, v, target, direction, kDt, nullptr, 0);
        const PitchStepResult applied_result = applied_controller.step(
            q, v, target, direction, kDt,
            outputs.empty() ? empty_history : outputs.data(), static_cast<int>(outputs.size()));
        require_results_equal(internal_result, applied_result,
                              "内部历史回退 step " + std::to_string(k), kExactTolerance);
        outputs.push_back(internal_result.torque);
    }
}

// 保护：3 维速度任一轴 >8 rad/s 触发；锁存到 reset；等于 8 不触发；保护不推进状态；目标保持。
void check_protection() {
    {
        PitchController controller;
        controller.reset(std::array<double, 3>{0.1, -0.2, -0.1},
                         std::array<double, 3>{0.0, 0.0, 0.0}, -0.1);
        const PitchStepResult normal = controller.step(
            std::array<double, 3>{0.1, -0.2, -0.1}, std::array<double, 3>{0.0, 0.0, 0.0},
            -0.1, 0.0, kDt);
        require(!normal.protection, "正常速度不应保护");
        require(controller.step_count() == 1, "步计数错误");
        const double saved_preview0 = normal.preview[0];
        const double saved_target = normal.target;
        const PitchStepResult protected_result = controller.step(
            std::array<double, 3>{0.1, -0.2, -0.1}, std::array<double, 3>{8.5, 0.0, 0.0},
            -0.1, 0.0, kDt);
        require(protected_result.protection, "非 pitch 轴 8.5 rad/s 应触发保护");
        require(protected_result.torque == 0.0, "保护力矩应为零");
        require(protected_result.torque_raw == 0.0, "保护 raw 力矩应为零");
        require(protected_result.target == saved_target, "保护时目标应保持");
        require(protected_result.preview_length == params::kPreviewLength,
                "保护时应返回上一拍预览");
        require_close(protected_result.preview[0], saved_preview0, "保护时预览保持");
        require(protected_result.prediction_length == 0, "保护时预测长度应为零");
        require(protected_result.predicted_pitch[0] == 0.0, "保护时预测应为零");
        require(controller.stopped(), "保护应锁存");
        require(controller.step_count() == 1, "保护不应推进步计数");
        const PitchStepResult latched = controller.step(
            std::array<double, 3>{0.1, -0.2, -0.1}, std::array<double, 3>{0.0, 0.0, 0.0},
            -0.3, 1.0, kDt);
        require(latched.protection, "保护锁存应保持");
        require(latched.torque == 0.0, "锁存保护力矩应为零");
        require(latched.target == saved_target, "锁存保护不应推进目标");
        require(controller.step_count() == 1, "锁存保护不应推进步计数");
        controller.reset(std::array<double, 3>{0.1, -0.2, -0.1},
                         std::array<double, 3>{0.0, 0.0, 0.0}, -0.1);
        require(!controller.stopped(), "reset 应清除保护锁存");
        require(controller.step_count() == 0, "reset 应清零步计数");
        const PitchStepResult recovered = controller.step(
            std::array<double, 3>{0.1, -0.2, -0.1}, std::array<double, 3>{0.0, 0.0, 0.0},
            -0.1, 0.0, kDt);
        require(!recovered.protection, "reset 后应恢复正常控制");
        require(recovered.torque != 0.0, "reset 后应输出非零力矩");
    }
    {
        PitchController controller;
        controller.reset(0.0, 0.0);
        const PitchStepResult at_limit = controller.step(
            std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{8.0, 0.0, 0.0},
            0.0, 0.0, kDt);
        require(!at_limit.protection, "等于 8 rad/s 不应触发保护");
        controller.reset(0.0, 0.0);
        const PitchStepResult over_limit = controller.step(
            std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{0.0, -8.0000001, 0.0},
            0.0, 0.0, kDt);
        require(over_limit.protection, "小 yaw 轴超过 8 rad/s 应触发保护");
        controller.reset(0.0, 0.0);
        const PitchStepResult pitch_over = controller.step(
            std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{0.0, 0.0, 8.0000001},
            0.0, 0.0, kDt);
        require(pitch_over.protection, "pitch 轴超过 8 rad/s 应触发保护");
        controller.reset(0.0, 0.0);
        const PitchStepResult scalar_at_limit = controller.step(0.0, 8.0, 0.0, 0.0, kDt);
        require(!scalar_at_limit.protection, "标量等于 8 rad/s 不应触发保护");
        controller.reset(0.0, 0.0);
        const PitchStepResult scalar_over = controller.step(0.0, 8.5, 0.0, 0.0, kDt);
        require(scalar_over.protection, "标量超过 8 rad/s 应触发保护");
    }
    {
        PitchController controller;
        controller.reset(0.0, 0.0, 0.05);
        const PitchStepResult first_protection = controller.step(0.0, 9.0, 0.05, 0.0, kDt);
        require(first_protection.protection, "首拍超速应保护");
        require(first_protection.preview_length == 0, "无历史预览长度应为 0");
        require(first_protection.target == 0.05, "保护时目标应保持初始值");
        require(first_protection.prediction_length == 0, "首拍保护预测长度应为 0");
    }
    {
        PitchController controller;
        controller.reset(-.1, 0.);
        const double angle[3]{0., 0., -.1};
        const double rest[3]{};
        controller.step(angle, rest, -.1, 0., kDt);
        for (int axis = 0; axis < 3; ++axis) {
            double fast[3]{};
            fast[axis] = -8.5;
            const auto sample = controller.step(angle, fast, -.1, 0., kDt, nullptr, 0, nullptr, true);
            require(sample.overspeed && !sample.protection && !controller.stopped(), "超速告警中断了控制");
            require(std::isfinite(sample.torque) && sample.prediction_length == params::kPredictionLength &&
                    controller.step_count() == axis + 2, "告警期间没有更新控制和预测");
        }
        const auto recovered = controller.step(angle, rest, -.1, 0., kDt);
        require(!recovered.overspeed && !recovered.protection && controller.step_count() == 5,
                "超速结束后未继续更新");
        const double fast[3]{0., 0., 8.5};
        require(controller.step(angle, fast, -.1, 0., kDt).protection, "告警选项影响后续默认调用");
        require(controller.step(angle, rest, -.1, 0., kDt, nullptr, 0, nullptr, true).protection,
                "告警选项解除了已锁存的保护");
    }
    {
        PitchController vector_controller;
        PitchController scalar_controller;
        vector_controller.reset(std::array<double, 3>{0.3, 0.2, -0.1},
                                std::array<double, 3>{0.1, -0.2, 0.0}, -0.1);
        scalar_controller.reset(-0.1, 0.0, -0.1);
        double target = -0.1;
        for (int k = 0; k < 10; ++k) {
            target = std::min(std::max(target + 0.02, params::kTargetLower), params::kTargetUpper);
            const double q = -0.1 + 0.003 * k;
            const double v = 0.05 * std::cos(0.2 * k);
            const PitchStepResult a = vector_controller.step(
                std::array<double, 3>{0.3, 0.2, q}, std::array<double, 3>{0.1, -0.2, v},
                target, 1.0, kDt);
            const PitchStepResult b = scalar_controller.step(q, v, target, 1.0, kDt);
            require_results_equal(a, b, "3 维/标量重载 step " + std::to_string(k), kExactTolerance);
        }
    }
}

// 外部 target：直接使用、clip、target_moving 首拍 false、不按 direction 内部推进；预览仍按 direction+hold 外推。
void check_external_target() {
    {
        PitchController controller;
        controller.reset(0.0, 0.0, 0.05);
        const PitchStepResult first = controller.step(0.0, 0.0, 0.05, 0.0, kDt);
        require_close(first.target, 0.05, "reset target 生效");
        require(!first.target_moving, "首拍 target_moving 应为 false");
        for (int index = 0; index < first.preview_length; ++index) {
            require_close(first.preview[index], 0.05, "direction=0 时预览应保持目标");
        }
        const PitchStepResult moved = controller.step(0.0, 0.0, 0.08, 0.0, kDt);
        require_close(moved.target, 0.08, "外部 target 采用");
        require(moved.target_moving, "target 变化应置 target_moving");
        const PitchStepResult held = controller.step(0.0, 0.0, 0.08, 0.0, kDt);
        require(!held.target_moving, "target 不变应清 target_moving");
        const PitchStepResult clipped_upper = controller.step(0.0, 0.0, 1.0, 0.0, kDt);
        require_close(clipped_upper.target, params::kTargetUpper, "target 上界裁剪");
        require(clipped_upper.target_moving, "裁剪后目标变化应置 target_moving");
        const PitchStepResult clipped_lower = controller.step(0.0, 0.0, -1.0, 0.0, kDt);
        require_close(clipped_lower.target, params::kTargetLower, "target 下界裁剪");
    }
    {
        PitchController controller;
        controller.reset(0.0, 0.0, 0.0);
        const PitchStepResult up = controller.step(0.0, 0.0, 0.0, 1.0, kDt);
        require_close(up.target, 0.0, "direction 不应推进外部 target");
        require_close(up.preview[0], 0.03, "预览第 1 拍");
        require_close(up.preview[1], 0.06, "预览第 2 拍");
        require_close(up.preview[2], 0.06, "预览 hold=2 后方向为 0");
        require_close(up.preview[20], 0.06, "预览末端保持");
        const PitchStepResult down = controller.step(0.0, 0.0, 0.0, -1.0, kDt);
        require_close(down.target, 0.0, "direction 不应推进外部 target");
        require_close(down.preview[0], -0.03, "负方向预览第 1 拍");
        require_close(down.preview[1], -0.06, "负方向预览第 2 拍");
        require_close(down.preview[2], -0.06, "负方向预览 hold 后为 0");
        const PitchStepResult still = controller.step(0.0, 0.0, 0.0, 0.0, kDt);
        require_close(still.target, 0.0, "外部 target 保持");
        for (int index = 0; index < still.preview_length; ++index) {
            require_close(still.preview[index], 0.0, "direction=0 预览恒定");
        }
    }
    {
        PitchController controller;
        controller.reset(0.0, 0.0, 1.0);
        const PitchStepResult clipped = controller.step(0.0, 0.0, params::kTargetUpper, 0.0, kDt);
        require_close(clipped.target, params::kTargetUpper, "reset target 上界裁剪");
        require(!clipped.target_moving, "reset target 与首拍一致时 target_moving 为 false");
        controller.reset(0.0, 0.0, -1.0);
        const PitchStepResult clipped_low =
            controller.step(0.0, 0.0, params::kTargetLower, 0.0, kDt);
        require_close(clipped_low.target, params::kTargetLower, "reset target 下界裁剪");
        require(!clipped_low.target_moving, "reset target 下界首拍 target_moving 为 false");
        controller.reset(1.0, 0.0);
        const PitchStepResult angle_clipped =
            controller.step(1.0, 0.0, params::kTargetUpper, 0.0, kDt);
        require_close(angle_clipped.target, params::kTargetUpper, "reset angle 后 target 裁剪");
        require(!angle_clipped.target_moving, "reset 后首拍 target_moving 为 false");
    }
}

template <typename Callable>
void expect_invalid(Callable action, const char* what) {
    bool thrown = false;
    try {
        action();
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    require(thrown, std::string("非法参数未抛异常: ") + what);
}

void check_invalid_arguments() {
    PitchController controller;
    controller.reset(0.0, 0.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double good_history[2] = {0.0, 0.0};
    double bad_history[2] = {0.0, inf};
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, 0.0, 0.0); }, "dt=0");
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, 0.0, -0.01); }, "dt<0");
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, 0.0, nan); }, "dt=NaN");
    expect_invalid([&]() { controller.step(nan, 0.0, 0.0, 0.0, kDt); }, "angle=NaN");
    expect_invalid([&]() { controller.step(0.0, inf, 0.0, 0.0, kDt); }, "velocity=inf");
    expect_invalid([&]() { controller.step(0.0, 0.0, nan, 0.0, kDt); }, "target=NaN");
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, nan, kDt); }, "direction=NaN");
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, 0.0, kDt, nullptr, 1); },
                   "历史指针为空且长度为 1");
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, 0.0, kDt, good_history, -1); },
                   "历史长度为负");
    expect_invalid([&]() { controller.step(0.0, 0.0, 0.0, 0.0, kDt, bad_history, 2); },
                   "历史包含 inf");
    expect_invalid(
        [&]() {
            PitchPreviewInput preview{};
            preview.future_direction_count = 1;
            controller.step(0.0, 0.0, 0.0, 0.0, kDt, nullptr, 0, &preview);
        },
        "future_directions 指针为空但长度为正");
    expect_invalid(
        [&]() {
            PitchPreviewInput preview{};
            preview.reference_preview_count = 1;
            controller.step(0.0, 0.0, 0.0, 0.0, kDt, nullptr, 0, &preview);
        },
        "reference_preview 指针为空但长度为正");
    expect_invalid(
        [&]() {
            PitchPreviewInput preview{};
            preview.future_direction_count = -1;
            controller.step(0.0, 0.0, 0.0, 0.0, kDt, nullptr, 0, &preview);
        },
        "future_directions 长度为负");
    expect_invalid([&]() { controller.reset(nan, 0.0); }, "reset angle=NaN");
    expect_invalid([&]() { controller.reset(0.0, 0.0, nan); }, "reset target=NaN");
}

// ---------------------------------------------------------------- --dump JSON 行（供 Python 测试逐拍对照）
void print_json_array(const double* values, int count) {
    std::printf("[");
    for (int index = 0; index < count; ++index) {
        if (index > 0) {
            std::printf(",");
        }
        std::printf("%.17g", values[index]);
    }
    std::printf("]");
}

void print_input_line(const char* scenario, int step, double q, double v, double target,
                      double direction, double dt, const double* history, int history_count,
                      const double* future, int future_count, const double* reference,
                      int reference_count) {
    std::printf("{\"kind\":\"input\",\"scenario\":\"%s\",\"step\":%d,"
                "\"q\":%.17g,\"v\":%.17g,\"target\":%.17g,\"direction\":%.17g,"
                "\"dt\":%.17g,\"history\":",
                scenario, step, q, v, target, direction, dt);
    if (history == nullptr) {
        std::printf("null");
    } else {
        print_json_array(history, history_count);
    }
    std::printf(",\"future\":");
    if (future == nullptr) {
        std::printf("null");
    } else {
        print_json_array(future, future_count);
    }
    std::printf(",\"reference\":");
    if (reference == nullptr) {
        std::printf("null");
    } else {
        print_json_array(reference, reference_count);
    }
    std::printf("}\n");
}

void print_output_line(const char* scenario, int step, const PitchStepResult& result) {
    std::printf("{\"kind\":\"output\",\"scenario\":\"%s\",\"step\":%d,"
                "\"torque\":%.17g,\"torque_raw\":%.17g,\"torque_limited\":%.17g,"
                "\"target\":%.17g,\"protection\":%s,\"target_moving\":%s,"
                "\"external_target\":%s,\"d_hat\":%.17g,\"q_hat\":%.17g,"
                "\"v_hat\":%.17g,\"q_pred\":%.17g,\"v_pred\":%.17g,"
                "\"mode_delta\":%.17g,\"mode_deltadot\":%.17g,\"integral\":%.17g,"
                "\"observer_residual_q\":%.17g,\"observer_residual_v\":%.17g,"
                "\"u_prev_used\":%.17g,\"e_act\":%.17g,\"preview\":",
                scenario, step, result.torque, result.torque_raw, result.torque_limited,
                result.target, result.protection ? "true" : "false",
                result.target_moving ? "true" : "false",
                result.external_target ? "true" : "false", result.d_hat, result.q_hat,
                result.v_hat, result.q_pred, result.v_pred, result.mode_delta,
                result.mode_deltadot, result.integral, result.observer_residual_q,
                result.observer_residual_v, result.u_prev_used, result.e_act);
    print_json_array(result.preview, result.preview_length);
    std::printf(",\"preview_length\":%d,\"predicted_pitch\":", result.preview_length);
    print_json_array(result.predicted_pitch, result.prediction_length);
    std::printf(",\"predicted_torque\":");
    print_json_array(result.predicted_torque, result.prediction_length);
    std::printf(",\"prediction_length\":%d}\n", result.prediction_length);
}

void dump_scenarios() {
    {
        PitchController controller;
        controller.reset(kSeqAQ[0], kSeqAV[0]);
        for (int k = 0; k < kSeqLength; ++k) {
            const double history[2] = {kSeqAHistOlder[k], kSeqAHistLast[k]};
            print_input_line("A", k, kSeqAQ[k], kSeqAV[k], kSeqATarget[k], kSeqADirection[k], kDt,
                             history, 2, nullptr, 0, nullptr, 0);
            const PitchStepResult result = controller.step(
                kSeqAQ[k], kSeqAV[k], kSeqATarget[k], kSeqADirection[k], kDt, history, 2);
            print_output_line("A", k, result);
        }
    }
    {
        PitchController controller;
        controller.reset(0.0, 0.0);
        for (int k = 0; k < kSeqBSteps; ++k) {
            PitchPreviewInput preview{};
            const double* future = nullptr;
            int future_count = 0;
            const double* reference = nullptr;
            int reference_count = 0;
            if (k < 4) {
                future = kFutureB;
                future_count = 6;
            } else if (k < 8) {
                future = kFutureBPriority;
                future_count = 4;
                reference = kReferenceB;
                reference_count = 8;
            } else {
                reference = kClipReferenceB;
                reference_count = 3;
            }
            preview.future_directions = future;
            preview.future_direction_count = future_count;
            preview.reference_preview = reference;
            preview.reference_preview_count = reference_count;
            print_input_line("B", k, 0.0, 0.0, 0.0, 0.0, kDt, nullptr, 0, future, future_count,
                             reference, reference_count);
            const PitchStepResult result = controller.step(0.0, 0.0, 0.0, 0.0, kDt, nullptr, 0,
                                                           &preview);
            print_output_line("B", k, result);
        }
    }
    {
        PitchController controller;
        controller.reset(0.0, 0.0);
        const std::array<double, 3> velocities = {0.0, 8.5, 0.0};
        for (int k = 0; k < 3; ++k) {
            const double v = velocities[static_cast<std::size_t>(k)];
            print_input_line("C", k, 0.0, v, 0.0, 0.0, kDt, nullptr, 0, nullptr, 0, nullptr, 0);
            const PitchStepResult result = controller.step(0.0, v, 0.0, 0.0, kDt);
            print_output_line("C", k, result);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--dump") == 0) {
        dump_scenarios();
        return 0;
    }
    try {
        check_frozen_constants();
        check_reference_sequence_a();
        check_reference_sequence_b();
        check_rate_limit_and_history_indices();
        check_internal_history_fallback();
        check_protection();
        check_external_target();
        check_invalid_arguments();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "pitch_controller_check 失败：%s\n", error.what());
        return 1;
    }
    std::printf("pitch_controller_check 全部通过\n");
    return 0;
}
