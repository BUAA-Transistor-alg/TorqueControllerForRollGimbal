#include "rotation.hpp"

#include <gimbal_control/mpc_controller.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using namespace tcrg::control;
using namespace std::chrono_literals;

struct Options {
    bool device = false;
    bool continuous = false;
    double seconds = 10.;
    rotation::Rotation motion;
};

constexpr auto usage =
    "用法  mpc_rotation (--simulate | --device) [--seconds 秒 | --continuous]\n"
    "                  [--pitch-hz 频率] [--pitch-amplitude 振幅]\n"
    "大 yaw 正向 1 rad/s，小 yaw 取 remainder(-x, 1.2)，pitch 中心 -0.1363 rad。\n"
    "默认旋转 10 s，可设 0.01 至 12 s，pitch 默认 0.5 Hz、0.20 rad。\n"
    "--device 会接管实机。--continuous 仅用于允许无限同向旋转的线缆配置。\n"
    "Ctrl+C 请求闭环回程和交还。紧急情况请使用现场急停。\n";

bool parse_options(int argc, char** argv, Options& opt) {
    if (argc < 2) return false;
    const std::string_view mode = argv[1];
    opt.device = mode == "--device";
    if (!opt.device && mode != "--simulate") return false;
    bool duration_set = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (name == "--continuous") {
            if (duration_set) return false;
            duration_set = opt.continuous = true;
            continue;
        }
        if (++i >= argc) return false;
        const std::string_view text = argv[i];
        double value{};
        const auto parsed = std::from_chars(text.begin(), text.end(), value);
        if (parsed.ec != std::errc{} || parsed.ptr != text.end() || !std::isfinite(value)) return false;
        if (name == "--seconds" && !duration_set) {
            duration_set = true;
            opt.seconds = value;
        } else if (name == "--pitch-hz") opt.motion.pitch_hz = value;
        else if (name == "--pitch-amplitude") opt.motion.pitch_amplitude = value;
        else return false;
    }
    return opt.seconds >= rotation::point_dt && opt.seconds <= 12. && opt.motion.valid();
}

std::atomic<bool> stop_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void request_stop(int) noexcept { stop_requested.store(true, std::memory_order_relaxed); }

bool at_rest(const MpcSolution& frame, const Axes& home, double home_world_yaw) {
    constexpr Axes tolerance{.022, .024, .015}, speed{.14, .25, .25};
    if (!(std::abs(frame.world_big_yaw - home_world_yaw) < tolerance[0] &&
          std::abs(frame.world_big_yaw_rate) < speed[0])) return false;
    for (int i = 1; i < 3; ++i) {
        if (!(std::abs(frame.angle[i] - home[i]) < tolerance[i] && std::abs(frame.velocity[i]) < speed[i]))
            return false;
    }
    return true;
}

void show(const MpcSnapshot& data) {
    const auto& frame = *data.solution;
    const auto& q = frame.angle;
    const auto& target = frame.target_window.front();
    std::printf("MPC %6.2f Hz  10 ms 目标 [%+.4f %+.4f %+.4f]  当前角度 [%+.4f %+.4f %+.4f] rad",
                data.frequency_hz, target[0], target[1], target[2], q[0], q[1], q[2]);
    if (data.feedback) {
        const auto& info = data.feedback->all_info;
        std::printf("  串口 %.1f Hz  roll 指令/回读 %+.3f/%+.3f N·m", info.server_info.send_rate_hz,
                    info.send_data.axes.roll_torque, info.mcu_data.roll_torque);
    }
    std::puts("");
}

bool run(MpcController& mpc, const Options& opt) {
    enum class Phase { Holding, Rotating, Returning } phase = Phase::Holding;
    Axes home{};
    double home_world_yaw = 0.;
    std::uint64_t sequence = 0, last_frame = 0, first_tick = 0, end_tick = 0, still_since = 0;
    std::uint32_t warnings = 0;
    auto display = std::chrono::steady_clock::now();
    while (true) {
        std::this_thread::sleep_for(2ms);
        const auto data = mpc.latest();
        if (data.state == MpcState::Starting) continue;
        if (data.state != MpcState::Active || !data.solution) return false;
        const auto& frame = *data.solution;
        if (frame.sequence_id != sequence || frame.frame_id == last_frame) continue;
        if (!last_frame) {
            home = frame.target_window.front();
            home_world_yaw = frame.base_yaw + home[0];
        }
        if (frame.frame_id > last_frame + 4) still_since = 0;
        last_frame = frame.frame_id;
        if (data.limits_seen != warnings) {
            warnings = data.limits_seen;
            std::fprintf(stderr, "运动告警累计 0x%x，请检查机械锁、行程和速度。\n", warnings);
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= display) {
            show(data);
            display = now + 500ms;
        }
        if (phase == Phase::Rotating) {
            if (stop_requested.load() || (!opt.continuous && frame.offset_ticks >= end_tick)) {
                // 无限旋转配置只返回最近的世界系等效朝向。有限行程保留全部圈数，沿反向退回。
                if (opt.continuous)
                    home_world_yaw += rotation::turn *
                        std::round((frame.world_big_yaw - home_world_yaw) / rotation::turn);
                const Axes current{frame.world_big_yaw, frame.angle[1], frame.angle[2]};
                const Axes world_home{home_world_yaw, home[1], home[2]};
                auto path = rotation::return_path(current, world_home);
                end_tick = 2 * path.size() - 1;
                sequence = mpc.set_targets(std::move(path));
                if (!sequence) return false;
                phase = Phase::Returning;
                std::puts("闭环回程，等待三轴回到接管姿态并停稳。");
            } else if (opt.continuous && frame.offset_ticks >= 199) {
                // 每段覆盖 2 s，提前约 1 s 续传。按已消费的控制周期推进，保留余数与正弦相位。
                first_tick += frame.offset_ticks + 1;
                const Axes world_home{home_world_yaw, home[1], home[2]};
                sequence = mpc.set_targets(opt.motion.points(world_home, first_tick, 201));
                if (!sequence) return false;
            }
            continue;
        }
        if (frame.offset_ticks < end_tick || !at_rest(frame, home, home_world_yaw)) {
            still_since = 0;
            continue;
        }
        if (!still_since) still_since = frame.frame_id;
        if (frame.frame_id - still_since < kControlHz / 4) continue;
        if (phase == Phase::Returning || stop_requested.load()) {
            show(data);
            std::puts("三轴已在接管姿态附近连续停稳 250 ms。");
            return true;
        }
        const auto count = opt.continuous ? 201 : rotation::approach_points + 1 +
                                                   std::llround(opt.seconds / rotation::point_dt);
        end_tick = 2 * count - 1;
        const Axes world_home{home_world_yaw, home[1], home[2]};
        sequence = mpc.set_targets(opt.motion.points(world_home, 0, count));
        if (!sequence) return false;
        still_since = 0;
        phase = Phase::Rotating;
        std::printf("接管姿态 [%+.4f %+.4f %+.4f] rad，过渡 1.5 s 后开始正向旋转。\n",
                    home[0], home[1], home[2]);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::fputs(usage, stdout);
        return 0;
    }
    Options opt;
    if (!parse_options(argc, argv, opt)) {
        std::fputs(usage, stderr);
        std::fputs("请检查参数，pitch 振幅须在 (0, 0.2893] rad，峰值速度和加速度须在 1.8 rad/s、14 rad/s² 以内。\n", stderr);
        return 2;
    }
    struct sigaction action{};
    action.sa_handler = request_stop;
    sigemptyset(&action.sa_mask);
    for (int signal : {SIGINT, SIGTERM, SIGHUP, SIGPIPE}) {
        if (sigaction(signal, &action, nullptr) != 0) {
            std::perror("注册停止信号失败");
            return 1;
        }
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("%s  大 yaw +1 rad/s  pitch %.3f Hz  振幅 %.4f rad  ",
                opt.device ? "实机" : "仿真", opt.motion.pitch_hz, opt.motion.pitch_amplitude);
    if (opt.continuous) std::puts("持续旋转，按 Ctrl+C 请求回程。");
    else std::printf("旋转 %.2f s 后反向回程。\n", std::round(opt.seconds / rotation::point_dt) * rotation::point_dt);
    MpcController mpc;
    if (stop_requested.load()) return 0;
    if (opt.device) mpc.start();
    else mpc.start_simulation({2.95, 0., -.255});
    const bool finished = run(mpc, opt);
    const auto final = mpc.stop();
    if (!final.message.empty()) std::fprintf(stderr, "%s\n", final.message.c_str());
    if (opt.device) {
        if (final.handover == Handover::NotAcquired) {
            std::fputs("未接管设备。\n", stderr);
            return 7;
        }
        if (final.handover != Handover::Confirmed) {
            std::fputs("交还未确认，请立即核实电控状态，禁止自动重试。\n", stderr);
            return 9;
        }
        std::puts("电控交还已确认，请现场核实机械状态。");
    }
    return finished && final.state == MpcState::Stopped ? 0 : 1;
}
