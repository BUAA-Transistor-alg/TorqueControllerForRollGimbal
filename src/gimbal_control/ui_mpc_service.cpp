#include "gimbal_control/ui_mpc_shared.h"

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {

std::atomic<bool> stop_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void request_stop(int) noexcept {
    stop_requested.store(true, std::memory_order_relaxed);
}

bool stopping(pid_t parent) {
    return stop_requested.load(std::memory_order_relaxed) || getppid() != parent;
}

bool monitor_parent(pid_t parent) {
    struct sigaction action{};
    action.sa_handler = request_stop;
    sigemptyset(&action.sa_mask);
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    if (sigaction(SIGTERM, &action, nullptr) != 0 || sigaction(SIGINT, &action, nullptr) != 0 ||
        sigprocmask(SIG_UNBLOCK, &signals, nullptr) != 0 || prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) {
        std::perror("无法监控控制进程退出信号");
        return false;
    }
    // Python 在创建子进程之前记录 PID，覆盖从进程创建到注册死亡信号之间的窗口。
    return !stopping(parent);
}

double parse_double(const char* text) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || !std::isfinite(value)) {
        throw std::invalid_argument("数值参数无效");
    }
    return value;
}

std::string shared_name(const char* name) {
    if (name == nullptr || name[0] == '\0') {
        throw std::invalid_argument("共享内存名字为空");
    }
    return name[0] == '/' ? std::string(name) : std::string("/") + name;
}

bool exact_size(int fd, std::size_t expected) {
    struct stat info{};
    return fstat(fd, &info) == 0 && info.st_size == static_cast<off_t>(expected);
}

enum class Access { done, busy, failed };

// 界面暂停时可能一直持锁，服务循环仍须检查退出信号与按键有效期。
template <typename Copy>
Access try_access_shared(int fd, Copy copy) {
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EWOULDBLOCK || errno == EINTR) return Access::busy;
        std::perror("控制共享内存加锁失败");
        return Access::failed;
    }
    copy();
    while (flock(fd, LOCK_UN) != 0) {
        if (errno == EINTR) continue;
        std::perror("控制共享内存解锁失败");
        return Access::failed;
    }
    return Access::done;
}

int apply_command(TcrgUiMpcWorker* worker, TcrgUiMpcCommand& previous,
                  const TcrgUiMpcCommand& command) {
    if (command.sequence == previous.sequence) return 0;
    const bool reset = command.reset_sequence != previous.reset_sequence;
    const bool had_preview = previous.preview_count != 0;
    previous = command;
    if (reset && tcrg_ui_mpc_worker_reset(worker) != 0) return 1;
    if (command.preview_count != 0) {
        return tcrg_ui_mpc_worker_set_preview_at(worker, command.preview[0], command.preview_count,
                                                 command.sequence, command.input_time_ns);
    }
    // 两次轮询间可能已按下又松开按键。清除之前的预览，按键有效期由工作线程统一检查。
    if (!reset && had_preview && !command.directions[0] && !command.directions[1] && !command.directions[2])
        return tcrg_ui_mpc_worker_set_preview(worker, nullptr, 0);
    return tcrg_ui_mpc_worker_set_inputs_at(worker, command.directions, command.input_time_ns);
}

}  // namespace

int main(int argc, char** argv) {
    // 旧版进程也会在解析参数时拒绝新版客户端，防止按旧布局启动工作线程。
    if (argc != 8 || std::strcmp(argv[7], TCRG_UI_MPC_SERVICE_PROTOCOL) != 0) {
        std::fprintf(stderr, "用法: %s <控制共享内存> <现场设备共享内存> <模型配置> <日志> <采样超时> <父进程 PID> %s\n",
                     argv[0], TCRG_UI_MPC_SERVICE_PROTOCOL);
        return 2;
    }
    pid_t parent = 0;
    const auto* end = argv[6] + std::strlen(argv[6]);
    const auto parsed = std::from_chars(argv[6], end, parent);
    if (parsed.ec != std::errc{} || parsed.ptr != end || parent <= 0 || !monitor_parent(parent)) {
        std::fprintf(stderr, "控制进程启动时父进程无效或已退出\n");
        return 2;
    }
    const std::string control_name = shared_name(argv[1]);
    const std::string device_name = argv[2];
    const char* boot_path = argv[3];
    const char* log_path = argv[4];
    const double sample_timeout = parse_double(argv[5]);

    TcrgModel model{};
    TcrgUiMpcConfig config{};
    FILE* boot = std::fopen(boot_path, "rb");
    if (boot == nullptr) {
        std::fprintf(stderr, "无法打开模型配置文件：%s\n", boot_path);
        return 3;
    }
    const bool read_ok =
        exact_size(fileno(boot), sizeof(model) + sizeof(config)) &&
        std::fread(&model, sizeof(model), 1, boot) == 1 &&
        std::fread(&config, sizeof(config), 1, boot) == 1 &&
        std::fgetc(boot) == EOF && !std::ferror(boot);
    std::fclose(boot);
    if (!read_ok) {
        std::fprintf(stderr, "模型配置文件尺寸不符或读取失败：%s\n", boot_path);
        return 4;
    }

    int fd = -1;
    for (int attempt = 0; attempt < 200 && fd < 0; ++attempt) {
        if (stopping(parent)) return 0;
        fd = shm_open(control_name.c_str(), O_RDWR, 0);
        if (fd < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    if (fd < 0) {
        std::fprintf(stderr, "无法打开控制共享内存：%s\n", control_name.c_str());
        return 5;
    }
    if (!exact_size(fd, sizeof(TcrgUiMpcShared))) {
        std::fprintf(stderr, "控制共享内存尺寸不符：%s\n", control_name.c_str());
        close(fd);
        return 6;
    }
    void* mapping = mmap(nullptr, sizeof(TcrgUiMpcShared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        std::fprintf(stderr, "无法映射控制共享内存\n");
        close(fd);
        return 6;
    }
    auto* shared = static_cast<TcrgUiMpcShared*>(mapping);
    TcrgUiMpcWorker* worker = nullptr;
    TcrgUiMpcCommand previous{};
    TcrgUiMpcSnapshot snapshot{};
    uint64_t sequence = 0;
    const auto publish = [&] {
        shared->snapshot = snapshot;
        shared->preview_sequence = sequence;
        shared->ready = 1;
    };
    int status = 0;
    while (!stopping(parent)) {
        TcrgUiMpcCommand command = previous;
        bool stop = false;
        const auto read = try_access_shared(fd, [&] {
            stop = shared->stop != 0;
            command = shared->command;
        });
        if (read == Access::failed) {
            status = 8;
            break;
        }
        if (stop || stopping(parent)) break;
        if (worker == nullptr) {
            if (read == Access::busy) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            worker = tcrg_ui_mpc_worker_create(&model, &config, device_name.c_str(), sample_timeout, log_path);
            if (stopping(parent)) break;
        }
        snapshot = {};
        sequence = 0;
        if (command.preview_count != 0 && command.preview_count != TCRG_UI_MPC_PREVIEW_COUNT) {
            snapshot.error = 1;
            std::snprintf(snapshot.message, sizeof(snapshot.message), "预览点数无效");
        } else if (worker == nullptr || apply_command(worker, previous, command) != 0 ||
                   tcrg_ui_mpc_worker_snapshot_id(worker, &snapshot, &sequence) != 0) {
            snapshot.error = worker ? 1 : tcrg_ui_mpc_worker_create_error();
            snapshot.running = 0;
            const char* error = tcrg_ui_mpc_worker_last_error(worker);
            if (error == nullptr || error[0] == '\0') {
                error = tcrg_ui_mpc_worker_last_error(nullptr);
            }
            std::snprintf(snapshot.message, sizeof(snapshot.message), "%s",
                          error && error[0] ? error : "MPC 工作线程调用失败");
        }
        const auto published = try_access_shared(fd, publish);
        if (published == Access::failed) {
            status = 8;
            break;
        }
        if (snapshot.error) {
            std::fprintf(stderr, "%s\n", snapshot.message);
            status = 7;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    // 先停止控制并处理交还。界面可能暂停并持有锁，退出结果只在服务结束后读取。
    const int stopped = worker ? tcrg_ui_mpc_worker_stop(worker) : 0;
    if (stopped == 4 || stopped == 2) {
        tcrg_ui_mpc_worker_snapshot_id(worker, &snapshot, &sequence);
        if (status != 7 || stopped == 2) std::fprintf(stderr, "%s\n", snapshot.message);
        status = stopped == 2 ? 9 : 7;
        try_access_shared(fd, publish);
    } else if (stopped != 0) {
        const char* error = tcrg_ui_mpc_worker_last_error(worker);
        std::fprintf(stderr, "%s\n", error && error[0] ? error : "控制线程退出失败");
        status = stopped == 3 ? 10 : 9;
    }
    if (status == 7 || status == 9) {
        shared->final_error = snapshot.error;
        std::memcpy(shared->final_message, snapshot.message, sizeof(snapshot.message));
    }
    tcrg_ui_mpc_worker_destroy(worker);
    if (status == 0 && try_access_shared(fd, [&] { shared->ready = 0; }) == Access::failed) {
        status = 8;
    }
    munmap(mapping, sizeof(TcrgUiMpcShared));
    close(fd);
    return status;
}
