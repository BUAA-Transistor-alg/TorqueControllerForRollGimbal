#pragma once

// roll 固定模式下的力矩屏蔽。
//
// roll 关节由机械机构锁定时，roll 电机不承担保持任务；向电控写入非零 roll 力矩
// 只会给锁紧机构加载。因此在写电控之前统一把 roll 分量置零。

namespace tcrg {
namespace device {

// locked 为真时把 torque[1] 置零，其余分量保持不变。
void mask_locked_roll_torque(double torque[4], bool locked);

}  // namespace device
}  // namespace tcrg
