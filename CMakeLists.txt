cmake_minimum_required(VERSION 3.16)

project(RollGimbalDynamics LANGUAGES C CXX)

find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(GIMBAL_BACKEND_SOURCES
    src/gimbal_dynamics/dynamics_model.cpp
    src/gimbal_dynamics/simulation.cpp
    src/gimbal_dynamics/stage_data.cpp
    src/gimbal_dynamics/stage_derivatives.cpp
    src/gimbal_dynamics/stage_jacobians.cpp
    src/gimbal_dynamics/control_gradient.cpp
    src/gimbal_dynamics/parameter_gradient.cpp
    src/gimbal_dynamics/roll_locked_model.cpp
    src/gimbal_dynamics/roll_locked_simulation.cpp
    src/gimbal_dynamics/roll_locked_gradient.cpp
    src/gimbal_dynamics/roll_locked_parameter_gradient.cpp
    src/gimbal_dynamics/thread_pool.cpp
    src/gimbal_dynamics/backend_runner.cpp
)

# 热路径的向量化与展开选项：只影响本库编译单元，不改变公开接口
include(CheckCXXCompilerFlag)
option(GIMBAL_VECTORIZE "为热路径开启 AVX2 向量化与展开选项" ON)
set(GIMBAL_HOT_FLAGS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3;-funroll-loops;-fno-math-errno>")
check_cxx_compiler_flag("-mavx2" GIMBAL_HAS_AVX2)
if(GIMBAL_VECTORIZE AND GIMBAL_HAS_AVX2)
    list(APPEND GIMBAL_HOT_FLAGS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-mavx2;-ffp-contract=off>")
endif()

# 每个精度后端独立编译一份：双精度在 tcrg::gimbal_dynamics，单精度后缀为 tcrg::gimbal_dynamics_f
function(gimbal_add_backend target prefix)
    add_library(${target} STATIC ${GIMBAL_BACKEND_SOURCES})
    target_include_directories(${target} PUBLIC include)
    target_compile_options(${target} PRIVATE -Wall -Wextra ${GIMBAL_HOT_FLAGS})
    target_link_libraries(${target} PUBLIC Threads::Threads)
    target_compile_definitions(${target} PRIVATE GIMBAL_BACKEND_PREFIX=${prefix})
endfunction()

gimbal_add_backend(gimbal_backend_double tcrg_backend_double_)
gimbal_add_backend(gimbal_backend_float tcrg_backend_float_)
target_compile_definitions(gimbal_backend_float PRIVATE gimbal_dynamics=gimbal_dynamics_f GIMBAL_REAL_FLOAT)

add_library(gimbal_dynamics INTERFACE)
target_include_directories(gimbal_dynamics INTERFACE include)
target_link_libraries(gimbal_dynamics INTERFACE gimbal_backend_double gimbal_backend_float)

# C 接口共享库，供 Python ctypes 或其他语言调用；内部使用双精度后端
add_library(gimbal_dynamics_c SHARED src/gimbal_dynamics/c_api.cpp)
target_include_directories(gimbal_dynamics_c PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(gimbal_dynamics_c PRIVATE gimbal_backend_double Threads::Threads)
target_compile_options(gimbal_dynamics_c PRIVATE -Wall -Wextra)
set_target_properties(gimbal_dynamics_c PROPERTIES OUTPUT_NAME gimbal_dynamics)

option(GIMBAL_DYNAMICS_BUILD_BENCHMARKS "构建基准程序" ON)
if(GIMBAL_DYNAMICS_BUILD_BENCHMARKS)
    add_executable(sequential_benchmark benchmarks/sequential_benchmark.cpp)
    target_link_libraries(sequential_benchmark PRIVATE gimbal_dynamics)
    target_include_directories(sequential_benchmark PRIVATE tests)
    target_compile_options(sequential_benchmark PRIVATE -Wall -Wextra)
endif()

option(GIMBAL_DYNAMICS_BUILD_TESTS "构建校验程序" ON)
if(GIMBAL_DYNAMICS_BUILD_TESTS)
    enable_testing()

    add_executable(model_consistency tests/model_consistency.cpp)
    target_link_libraries(model_consistency PRIVATE gimbal_dynamics)
    target_compile_options(model_consistency PRIVATE -Wall -Wextra)
    add_test(NAME model_consistency COMMAND model_consistency)

    add_executable(gradient_check tests/gradient_check.cpp)
    target_link_libraries(gradient_check PRIVATE gimbal_dynamics)
    target_compile_options(gradient_check PRIVATE -Wall -Wextra)
    add_test(NAME gradient_check COMMAND gradient_check)

    add_executable(roll_locked_check tests/roll_locked_check.cpp)
    target_link_libraries(roll_locked_check PRIVATE gimbal_dynamics)
    target_compile_options(roll_locked_check PRIVATE -Wall -Wextra)
    add_test(NAME roll_locked_check COMMAND roll_locked_check)

    add_executable(mpc_check tests/mpc_check.cpp)
    target_link_libraries(mpc_check PRIVATE gimbal_dynamics)
    target_compile_options(mpc_check PRIVATE -Wall -Wextra)
    add_test(NAME mpc_check COMMAND mpc_check)

    add_executable(roll_locked_mpc_check tests/roll_locked_mpc_check.cpp)
    target_link_libraries(roll_locked_mpc_check PRIVATE gimbal_dynamics)
    target_compile_options(roll_locked_mpc_check PRIVATE -Wall -Wextra)
    add_test(NAME roll_locked_mpc_check COMMAND roll_locked_mpc_check)

    # pitch 独立预览控制器：只依赖 gimbal_control 头文件与实现，不依赖设备 IPC
    add_executable(pitch_controller_check
        tests/pitch_controller_check.cpp
        src/gimbal_control/pitch_controller.cpp)
    target_include_directories(pitch_controller_check PRIVATE include)
    target_compile_options(pitch_controller_check PRIVATE -Wall -Wextra)
    add_test(NAME pitch_controller_check COMMAND pitch_controller_check)
    set_tests_properties(pitch_controller_check PROPERTIES TIMEOUT 120)

    add_executable(concurrency_check tests/concurrency_check.cpp)
    target_link_libraries(concurrency_check PRIVATE gimbal_dynamics)
    target_compile_options(concurrency_check PRIVATE -Wall -Wextra)
    add_test(NAME concurrency_check COMMAND concurrency_check)
    set_tests_properties(concurrency_check PROPERTIES TIMEOUT 120)

    add_executable(exception_check tests/exception_check.cpp)
    target_link_libraries(exception_check PRIVATE gimbal_dynamics)
    target_compile_options(exception_check PRIVATE -Wall -Wextra)
    add_test(NAME exception_check COMMAND exception_check)
    set_tests_properties(exception_check PROPERTIES TIMEOUT 120)

    add_executable(thread_config_check tests/thread_config_check.cpp)
    target_link_libraries(thread_config_check PRIVATE gimbal_dynamics)
    target_compile_options(thread_config_check PRIVATE -Wall -Wextra)
    add_test(NAME thread_config_check COMMAND thread_config_check)
    set_tests_properties(thread_config_check PROPERTIES TIMEOUT 120)

    add_executable(c_api_check tests/c_api_check.c)
    target_link_libraries(c_api_check PRIVATE gimbal_dynamics_c)
    target_compile_options(c_api_check PRIVATE -Wall -Wextra)
    add_test(NAME c_api_check COMMAND c_api_check)
    set_tests_properties(c_api_check PROPERTIES TIMEOUT 120)

    add_executable(roll_locked_c_api_check tests/roll_locked_c_api_check.c)
    target_link_libraries(roll_locked_c_api_check PRIVATE gimbal_dynamics_c)
    target_compile_options(roll_locked_c_api_check PRIVATE -Wall -Wextra)
    add_test(NAME roll_locked_c_api_check COMMAND roll_locked_c_api_check)
    set_tests_properties(roll_locked_c_api_check PROPERTIES TIMEOUT 120)
endif()

# 现场设备环境：由 vendor/BirdCamLink 的 ipc_client 读写现场相机云台控制器
option(GIMBAL_DYNAMICS_BUILD_DEVICE_IPC "构建现场设备 IPC 桥接库" ON)
if(GIMBAL_DYNAMICS_BUILD_DEVICE_IPC)
    set(BIRDCAM_LINK_IPC_CLIENT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/BirdCamLink/ipc_client")
    if(NOT EXISTS "${BIRDCAM_LINK_IPC_CLIENT_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "BirdCamLink 通信库缺失，请确认 vendor/BirdCamLink/ipc_client 完整")
    endif()
    add_subdirectory("${BIRDCAM_LINK_IPC_CLIENT_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/birdcamlink_ipc_client" EXCLUDE_FROM_ALL)

    add_library(device_ipc_c SHARED
        src/device_ipc/c_api.cpp
        src/device_ipc/chassis_pose.cpp
        src/device_ipc/device_client.cpp
        src/device_ipc/roll_torque.cpp)
    target_include_directories(device_ipc_c PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${BIRDCAM_LINK_IPC_CLIENT_DIR}/include>")
    target_link_libraries(device_ipc_c PRIVATE ipc_client Threads::Threads)
    target_compile_options(device_ipc_c PRIVATE -Wall -Wextra)
    set_target_properties(device_ipc_c PROPERTIES OUTPUT_NAME device_ipc)

    add_library(gimbal_control SHARED
        src/gimbal_control/mpc_controller.cpp
        src/RobotController.cpp
        src/gimbal_control/ui_mpc_worker.cpp
        src/gimbal_control/preview_servo.cpp
        src/gimbal_control/pitch_controller.cpp)
    target_include_directories(gimbal_control PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${BIRDCAM_LINK_IPC_CLIENT_DIR}/include>"
        "$<INSTALL_INTERFACE:include>")
    target_compile_features(gimbal_control PUBLIC cxx_std_17)
    target_link_libraries(gimbal_control PRIVATE gimbal_dynamics_c device_ipc_c Threads::Threads)
    target_compile_options(gimbal_control PRIVATE -Wall -Wextra)
    set_target_properties(gimbal_control PROPERTIES OUTPUT_NAME gimbal_control INSTALL_RPATH "$ORIGIN")

    # 独立使用时，主程序只链接控制库，随包部署的依赖从控制库所在目录加载。
    install(TARGETS gimbal_control device_ipc_c gimbal_dynamics_c
            EXPORT GimbalControlTargets LIBRARY DESTINATION lib)
    install(FILES include/RobotController.h DESTINATION include)
    install(FILES include/gimbal_control/mpc_controller.hpp
                  include/gimbal_control/trajectory.hpp include/gimbal_control/limit_flags.h
            DESTINATION include/gimbal_control)
    install(FILES "${BIRDCAM_LINK_IPC_CLIENT_DIR}/include/serial_comm/SerialCommTypes.hpp"
                  "${BIRDCAM_LINK_IPC_CLIENT_DIR}/include/serial_comm/SerialCommProtocol.hpp"
            DESTINATION include/serial_comm)
    install(FILES "${BIRDCAM_LINK_IPC_CLIENT_DIR}/include/ipc/IpcLayout.hpp" DESTINATION include/ipc)
    install(EXPORT GimbalControlTargets FILE GimbalControlConfig.cmake
            NAMESPACE tcrg:: DESTINATION lib/cmake/GimbalControl)
    install(FILES examples/mpc_controller/CMakeLists.txt examples/mpc_controller/main.cpp
                  examples/mpc_controller/rotation.cpp examples/mpc_controller/rotation.hpp
            DESTINATION example)
    install(FILES examples/mpc_controller/README.md DESTINATION .)

    add_executable(mpc_rotation examples/mpc_controller/rotation.cpp)
    target_link_libraries(mpc_rotation PRIVATE gimbal_control Threads::Threads)
    target_compile_options(mpc_rotation PRIVATE -Wall -Wextra)
    set_target_properties(mpc_rotation PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
    install(TARGETS mpc_rotation RUNTIME DESTINATION bin)

    add_executable(gimbal_control_service src/gimbal_control/ui_mpc_service.cpp)
    target_include_directories(gimbal_control_service PRIVATE include)
    target_link_libraries(gimbal_control_service PRIVATE gimbal_control Threads::Threads)
    target_compile_options(gimbal_control_service PRIVATE -Wall -Wextra)

    if(GIMBAL_DYNAMICS_BUILD_TESTS)
        add_executable(mpc_rotation_check tests/mpc_rotation_check.cpp)
        target_include_directories(mpc_rotation_check PRIVATE examples/mpc_controller src/gimbal_control)
        target_link_libraries(mpc_rotation_check PRIVATE gimbal_control)
        target_compile_options(mpc_rotation_check PRIVATE -Wall -Wextra)
        add_test(NAME mpc_rotation_check COMMAND mpc_rotation_check)
        add_test(NAME mpc_rotation_simulation COMMAND mpc_rotation --simulate --seconds 1.4)
        set_tests_properties(mpc_rotation_simulation PROPERTIES TIMEOUT 15)

        add_executable(mpc_controller_check tests/mpc_controller_check.cpp)
        target_include_directories(mpc_controller_check PRIVATE src/gimbal_control)
        target_link_libraries(mpc_controller_check PRIVATE gimbal_control gimbal_dynamics_c Threads::Threads)
        target_compile_options(mpc_controller_check PRIVATE -Wall -Wextra)
        add_test(NAME mpc_controller_check COMMAND mpc_controller_check)
        set_tests_properties(mpc_controller_check PROPERTIES TIMEOUT 15)

        add_executable(robot_controller_check tests/robot_controller_check.cpp)
        target_link_libraries(robot_controller_check PRIVATE gimbal_control Threads::Threads)
        target_compile_options(robot_controller_check PRIVATE -Wall -Wextra)
        add_test(NAME robot_controller_check COMMAND robot_controller_check)
        set_tests_properties(robot_controller_check PROPERTIES TIMEOUT 15)

        add_executable(preview_servo_check tests/preview_servo_check.cpp)
        target_link_libraries(preview_servo_check PRIVATE gimbal_control gimbal_dynamics_c)
        target_compile_options(preview_servo_check PRIVATE -Wall -Wextra)
        add_test(NAME preview_servo_check COMMAND preview_servo_check)

        find_package(Python3 QUIET COMPONENTS Interpreter NumPy)
        if(Python3_Interpreter_FOUND AND Python3_NumPy_FOUND)
            add_test(NAME mpc_field_parameters_check COMMAND "${Python3_EXECUTABLE}" -B
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/mpc_field_parameters_check.py"
                     "$<TARGET_FILE:mpc_controller_check>")
            set_tests_properties(mpc_field_parameters_check PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
            add_test(NAME preview_trials_check COMMAND "${Python3_EXECUTABLE}" -B
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/preview_trials_check.py")
            set_tests_properties(preview_trials_check PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
        endif()

        add_executable(device_pose_check tests/device_pose_check.cpp src/device_ipc/chassis_pose.cpp)
        target_include_directories(device_pose_check PRIVATE include)
        target_compile_options(device_pose_check PRIVATE -Wall -Wextra)
        add_test(NAME device_pose_check COMMAND device_pose_check)

        add_executable(device_ipc_check tests/device_ipc_check.cpp)
        target_link_libraries(device_ipc_check PRIVATE device_ipc_c)
        target_compile_options(device_ipc_check PRIVATE -Wall -Wextra)
        add_test(NAME device_ipc_check COMMAND device_ipc_check)
    endif()
endif()
