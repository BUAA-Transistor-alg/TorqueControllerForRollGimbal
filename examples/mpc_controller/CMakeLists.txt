cmake_minimum_required(VERSION 3.16)
project(GimbalControlExample LANGUAGES CXX)

find_package(GimbalControl CONFIG REQUIRED)
find_package(Threads REQUIRED)
add_executable(mpc_example main.cpp)
target_link_libraries(mpc_example PRIVATE tcrg::gimbal_control Threads::Threads)

add_executable(mpc_rotation rotation.cpp)
target_link_libraries(mpc_rotation PRIVATE tcrg::gimbal_control Threads::Threads)
