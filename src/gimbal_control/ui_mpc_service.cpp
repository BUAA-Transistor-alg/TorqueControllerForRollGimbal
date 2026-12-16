#include "gimbal_control/ui_mpc_shared.h"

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
#include <sys/mman.h>
#include <sys/prctl.h>
#include <thread>
#include <unistd.h>

namespace {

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

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "用法: %s <控制共享内存> <现场设备共享内存> <模型配置> <日志> <采样超时>\n",
                     argv[0]);
        return 2;
    }
    prctl(PR_SET_PDEATHSIG, SIGTERM);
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
        std::fread(&model, sizeof(model), 1, boot) == 1 &&
        std::fread(&config, sizeof(config), 1, boot) == 1;
    std::fclose(boot);
    if (!read_ok) {
        std::fprintf(stderr, "模型配置文件不完整：%s\n", boot_path);
        return 4;
    }

    int fd = -1;
    for (int attempt = 0; attempt < 200 && fd < 0; ++attempt) {
        fd = shm_open(control_name.c_str(), O_RDWR, 0);
        if (fd < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    if (fd < 0) {
        std::fprintf(stderr, "无法打开控制共享内存：%s\n", control_name.c_str());
        return 5;
    }
    void* mapping = mmap(nullptr, sizeof(TcrgUiMpcShared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) {
        std::fprintf(stderr, "无法映射控制共享内存\n");
        return 6;
    }
    TcrgUiMpcShared* shared = static_cast<TcrgUiMpcShared*>(mapping);

    TcrgUiMpcWorker* worker = tcrg_ui_mpc_worker_create(
        &model, &config, device_name.c_str(), sample_timeout, log_path);
    if (worker == nullptr) {
        TcrgUiMpcSnapshot failed{};
        failed.error = 1;
        failed.running = 0;
        std::snprintf(failed.message, sizeof(failed.message), "%s",
                      tcrg_ui_mpc_worker_last_error(nullptr));
        shared->snapshot = failed;
        shared->ready = 1;
        munmap(mapping, sizeof(TcrgUiMpcShared));
        return 7;
    }

    while (shared->stop == 0) {
        if (shared->reset != 0) {
            tcrg_ui_mpc_worker_reset(worker);
            shared->reset = 0;
        }
        int directions[3] = {shared->directions[0], shared->directions[1], shared->directions[2]};
        tcrg_ui_mpc_worker_set_inputs(worker, directions);
        TcrgUiMpcSnapshot snapshot{};
        if (tcrg_ui_mpc_worker_snapshot(worker, &snapshot) != 0) {
            snapshot.error = 1;
            snapshot.running = 0;
            std::snprintf(snapshot.message, sizeof(snapshot.message), "%s",
                          tcrg_ui_mpc_worker_last_error(worker));
        }
        shared->snapshot = snapshot;
        shared->ready = 1;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    tcrg_ui_mpc_worker_destroy(worker);
    shared->ready = 0;
    munmap(mapping, sizeof(TcrgUiMpcShared));
    return 0;
}
