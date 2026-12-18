cmake_minimum_required(VERSION 3.16)
project(RCCPackageConsumer LANGUAGES CXX)

if(NOT DEFINED REQUESTED_RCC_VERSION OR REQUESTED_RCC_VERSION STREQUAL "")
    set(REQUESTED_RCC_VERSION "0.2.0")
endif()

find_package(rcc_numeric ${REQUESTED_RCC_VERSION} CONFIG REQUIRED)

add_executable(rcc_package_consumer main.cpp)
target_link_libraries(rcc_package_consumer PRIVATE rcc::numeric)
