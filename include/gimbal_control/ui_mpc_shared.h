#pragma once

// 现场设备 MPC 控制进程与界面进程共享的输入/快照布局。
// 界面和独立进程使用 flock 保护指令和运行快照。退出结果由服务单独写入，界面在进程结束后读取。

#include "gimbal_control/ui_mpc_worker.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TCRG_UI_MPC_SERVICE_PROTOCOL "--ui-mpc-v8"

// 复位序号独立保存，避免两次轮询之间的新目标覆盖复位请求。
// 每次非零按键与每次显式提交预览均推进 sequence。只有按键方向需要续期。
typedef struct TcrgUiMpcCommand {
    uint64_t sequence;
    uint64_t reset_sequence;
    uint64_t input_time_ns;  // 按键采样时刻或预览窗口起点，单位为 CLOCK_MONOTONIC 纳秒
    int directions[3];
    int preview_count;
    double preview[TCRG_UI_MPC_PREVIEW_COUNT][3];
} TcrgUiMpcCommand;

typedef struct TcrgUiMpcShared {
    TcrgUiMpcCommand command;
    int stop;
    int ready;
    TcrgUiMpcSnapshot snapshot;
    uint64_t preview_sequence;  // 产生此快照的预览序号，未使用预览时为零
    int final_error;
    char final_message[TCRG_UI_MPC_MESSAGE_SIZE];
} TcrgUiMpcShared;

#ifdef __cplusplus
}
#endif
