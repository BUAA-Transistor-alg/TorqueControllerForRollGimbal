#include <gimbal_control/mpc_controller.hpp>

#include <chrono>
#include <cstdio>
#include <thread>

int main() {
    using namespace tcrg::control;
    using namespace std::chrono_literals;
    MpcController controller;
    controller.start_simulation({0., 0., -.12});

    // 大 yaw 为世界系方位角，小 yaw 与 pitch 为关节角；每 10 ms 一个目标点。
    std::vector<double> pitch;
    for (int i = 0; i < 100; ++i) pitch.push_back(-.12 + .001*i);
    auto id = controller.set_targets({0.}, {0.}, pitch);
    bool replaced = false;
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(50ms);
        const auto data = controller.latest();
        if (data.state == MpcState::Failed || data.state == MpcState::ReadOnly) {
            std::fprintf(stderr, "%s\n", data.message.c_str());
            break;
        }
        if (data.feedback) {
            const auto& info = data.feedback->all_info;
            std::printf("串口 %.2f Hz  对焦距离 %.3f m  目标编号 %u  建议大 yaw %+.4f rad\n",
                        info.server_info.send_rate_hz, info.mcu_data.focus_distance,
                        static_cast<unsigned>(info.vis_to_nav.target_id), info.nav_to_vision.suggested_big_yaw);
        }
        if (!data.solution || data.solution->sequence_id != id) continue;
        const auto& frame = *data.solution;
        std::printf("%6.2f Hz  帧 %llu  序列 %llu  pitch 仿真角 %+.5f  未来 200 ms 目标 %+.5f  预测 %+.5f rad\n",
                    data.frequency_hz, static_cast<unsigned long long>(frame.frame_id),
                    static_cast<unsigned long long>(id), frame.angle[2],
                    frame.target_window.back()[2], frame.predicted_angle.back()[2]);
        if (!replaced && frame.offset_ticks >= 80) {
            // 尚未执行完的序列立即被替换，单点在整个预测窗口内保持不变。
            id = controller.set_targets({{0., 0., -.12}});
            replaced = true;
        } else if (replaced && frame.frame_id >= 220) {
            const auto stopped = controller.stop();
            return stopped.state == MpcState::Stopped && stopped.simulated ? 0 : 1;
        }
    }
    controller.stop();
    return 1;
}
