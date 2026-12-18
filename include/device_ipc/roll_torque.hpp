#pragma once

// 此车的 roll 始终由机械机构锁定，力矩屏蔽独立于姿态滤波配置。
namespace tcrg {
namespace device {

void mask_locked_roll_torque(double torque[4]);

}  // namespace device
}  // namespace tcrg
