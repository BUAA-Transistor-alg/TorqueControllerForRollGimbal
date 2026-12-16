#pragma once

// 现场设备 MPC 控制进程与界面进程共享的输入/快照布局。
// 界面只写目标方向、复位与停止请求；控制进程写快照。

#include "gimbal_control/ui_mpc_worker.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TcrgUiMpcShared {
    int directions[3];
    int reset;
    int stop;
    int ready;
    TcrgUiMpcSnapshot snapshot;
} TcrgUiMpcShared;

#ifdef __cplusplus
}
#endif
