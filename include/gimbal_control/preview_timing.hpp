#pragma once

#include "gimbal_control/ui_mpc_worker.h"
#include <chrono>
#include <cstdint>

namespace tcrg::control {

// Linux 上与 Python time.monotonic_ns() 共用 CLOCK_MONOTONIC。
using PreviewClock = std::chrono::steady_clock;

inline std::uint64_t monotonic_ns(PreviewClock::time_point time) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        time.time_since_epoch()).count());
}

inline PreviewClock::time_point input_deadline(std::uint64_t sampled, PreviewClock::time_point now) {
    const auto stamp = monotonic_ns(now);
    constexpr std::uint64_t timeout = TCRG_UI_MPC_INPUT_TIMEOUT_MS * 1000000ULL;
    if (!sampled || sampled > stamp || stamp - sampled >= timeout) return {};
    return now + std::chrono::duration_cast<PreviewClock::duration>(
        std::chrono::nanoseconds(timeout - (stamp - sampled)));
}

// 过滤掉的重复反馈不会刷新控制周期起点。另在写入前复核实际请求的间隔。
class PreviewTiming {
public:
    using Time = PreviewClock::time_point;
    explicit PreviewTiming(Time start) : update_(start), request_(start) {}
    double interval(Time now) const { return std::chrono::duration<double>(now-update_).count(); }
    bool overdue(Time now) const { return now-update_ > std::chrono::milliseconds(15); }
    bool request_overdue(Time now) const { return now-request_ > std::chrono::milliseconds(15); }
    void sent(Time update, Time request) {
        update_ = update;
        request_ = request;
    }
private:
    Time update_, request_;
};

}  // namespace tcrg::control
