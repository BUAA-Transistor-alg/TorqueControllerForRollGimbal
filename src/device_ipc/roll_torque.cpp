#include "device_ipc/roll_torque.hpp"

namespace tcrg {
namespace device {

void mask_locked_roll_torque(double torque[4]) {
    torque[1] = 0.0;
}

}  // namespace device
}  // namespace tcrg
