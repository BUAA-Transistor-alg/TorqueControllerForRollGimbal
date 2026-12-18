#pragma once

#include "device_ipc/device_ipc.h"
#include "serial_comm/SerialCommTypes.hpp"

namespace tcrg::device {

// 最近一次成功 update 的完整快照。引用仅在下次 update、reset 或销毁句柄前有效。
const bcl::serial_comm::AllInfo& last_all_info(const TcrgDevice* device);

}  // namespace tcrg::device
