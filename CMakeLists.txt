cmake_minimum_required(VERSION 3.16)

project(RCCNumeric VERSION 0.2.0 LANGUAGES CXX)

option(RCC_BUILD_TESTS "Build RCC test suites" ON)
option(RCC_BUILD_BENCHMARKS "Build RCC microbenchmarks" OFF)
option(RCC_ENABLE_SANITIZERS "Enable AddressSanitizer and UBSan on tests" OFF)
option(RCC_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(rcc_numeric INTERFACE)
add_library(rcc::numeric ALIAS rcc_numeric)
set_target_properties(rcc_numeric PROPERTIES EXPORT_NAME numeric)

target_include_directories(rcc_numeric
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_features(rcc_numeric INTERFACE cxx_std_17)
target_link_libraries(rcc_numeric INTERFACE ICU::uc ICU::i18n)

if(RCC_BUILD_TESTS)
    enable_testing()

    set(RCC_TEST_SUITES
        tensor
        operations
        uninitialized_output
        sqrt_simd
        integer_overflow
        integer_reductions
        core_boundaries
        dtype_conversion
        dtype_promotion
        scalar_promotion
        shape_manipulation
        axis_manipulation
        linalg
        nn
        autograd
        optim
        losses
        checkpoint
        serialization
        training
        modules
        layers_training
        runtime
        data
        sampling
        tokenizer
        qwen3_safetensors
        qwen3_math_fixtures
        view_properties_generated
    )

    foreach(suite IN LISTS RCC_TEST_SUITES)
        add_executable(test_${suite} tests/test_${suite}.cpp)
        target_link_libraries(test_${suite} PRIVATE rcc::numeric)
        target_compile_options(test_${suite} PRIVATE
            -Wall -Wextra -Wpedantic -UNDEBUG
        )
        if(RCC_WARNINGS_AS_ERRORS)
            target_compile_options(test_${suite} PRIVATE -Werror)
        endif()
        if(RCC_ENABLE_SANITIZERS)
            target_compile_options(test_${suite} PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer -g
            )
            target_link_options(test_${suite} PRIVATE
                -fsanitize=address,undefined
            )
        endif()
        if(suite STREQUAL "qwen3_math_fixtures")
            add_test(NAME ${suite} COMMAND test_${suite}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/qwen3_math_reference.json")
        else()
            add_test(NAME ${suite} COMMAND test_${suite})
        endif()
    endforeach()
endif()

if(RCC_BUILD_BENCHMARKS)
    add_executable(benchmark_matmul benchmarks/benchmark_matmul.cpp)
    target_link_libraries(benchmark_matmul PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul PRIVATE -O3 -Wall -Wextra -Wpedantic)

    add_executable(benchmark_linalg benchmarks/benchmark_linalg.cpp)
    target_link_libraries(benchmark_linalg PRIVATE rcc::numeric)
    target_compile_options(benchmark_linalg PRIVATE -O3 -Wall -Wextra -Wpedantic)

    add_executable(benchmark_matmul_tiling benchmarks/benchmark_matmul_tiling.cpp)
    target_link_libraries(benchmark_matmul_tiling PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_tiling PRIVATE -O3 -Wall -Wextra -Wpedantic)

    add_executable(benchmark_matmul_microkernel benchmarks/benchmark_matmul_microkernel.cpp)
    target_link_libraries(benchmark_matmul_microkernel PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_microkernel PRIVATE -O3 -Wall -Wextra -Wpedantic)

    add_executable(benchmark_matmul_submatrix_decomposition benchmarks/benchmark_matmul_submatrix_decomposition.cpp)
    target_link_libraries(benchmark_matmul_submatrix_decomposition PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_submatrix_decomposition PRIVATE -O3 -Wall -Wextra -Wpedantic)

    add_executable(benchmark_matmul_direct_output_tiling benchmarks/benchmark_matmul_direct_output_tiling.cpp)
    target_link_libraries(benchmark_matmul_direct_output_tiling PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_direct_output_tiling PRIVATE -O3 -Wall -Wextra -Wpedantic)

    add_executable(benchmark_matmul_strategy_selector benchmarks/benchmark_matmul_strategy_selector.cpp)
    target_link_libraries(benchmark_matmul_strategy_selector PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_strategy_selector PRIVATE -O3 -Wall -Wextra -Wpedantic)
    # Architecture-specific experiment only; the portable library target remains unchanged.
    add_executable(benchmark_matmul_haswell benchmarks/benchmark_matmul_strategy_selector.cpp)
    target_link_libraries(benchmark_matmul_haswell PRIVATE rcc::numeric)
    target_compile_definitions(benchmark_matmul_haswell PRIVATE RCC_BENCH_HASWELL=1)
    target_compile_options(benchmark_matmul_haswell PRIVATE -O3 -march=haswell -mavx2 -mfma -Wall -Wextra -Wpedantic)

    # Haswell-only benchmark candidate; does not affect the portable library.
    add_executable(benchmark_matmul_haswell_microkernel
        benchmarks/benchmark_matmul_haswell_microkernel.cpp)
    target_link_libraries(benchmark_matmul_haswell_microkernel PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_haswell_microkernel PRIVATE
        -O3 -march=haswell -mavx2 -mfma -Wall -Wextra -Wpedantic)

    # Haswell-only cache-blocking and register-tile experiment; benchmark-only.
    add_executable(benchmark_matmul_haswell_blocked
        benchmarks/benchmark_matmul_haswell_blocked.cpp)
    target_link_libraries(benchmark_matmul_haswell_blocked PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_haswell_blocked PRIVATE
        -O3 -march=haswell -mavx2 -mfma -Wall -Wextra -Wpedantic)


    # Haswell-only packed-panel matmul experiment; all packing is timed.
    add_executable(benchmark_matmul_haswell_packed
        benchmarks/benchmark_matmul_haswell_packed.cpp)
    target_link_libraries(benchmark_matmul_haswell_packed PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_haswell_packed PRIVATE
        -O3 -march=haswell -mavx2 -mfma -Wall -Wextra -Wpedantic)

    # Haswell BLAS-style packed macro-kernel experiment; benchmark-only.
    add_executable(benchmark_matmul_haswell_blas_style
        benchmarks/benchmark_matmul_haswell_blas_style.cpp)
    target_link_libraries(benchmark_matmul_haswell_blas_style PRIVATE rcc::numeric)
    target_compile_options(benchmark_matmul_haswell_blas_style PRIVATE
        -O3 -march=haswell -mavx2 -mfma -Wall -Wextra -Wpedantic)

    add_executable(benchmark_matmul_haswell_stage_profile
        benchmarks/benchmark_matmul_haswell_blas_style.cpp)
    target_link_libraries(benchmark_matmul_haswell_stage_profile PRIVATE rcc::numeric)
    target_compile_definitions(benchmark_matmul_haswell_stage_profile PRIVATE RCC_ENABLE_STAGE_PROFILE=1)
    target_compile_options(benchmark_matmul_haswell_stage_profile PRIVATE
        -O3 -march=haswell -mavx2 -mfma -Wall -Wextra -Wpedantic)

endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(RCC_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/rcc_numeric")

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/rcc_numericConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/rcc_numericConfig.cmake"
    INSTALL_DESTINATION "${RCC_INSTALL_CMAKEDIR}"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/rcc_numericConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(TARGETS rcc_numeric EXPORT rcc_numericTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT rcc_numericTargets
    FILE rcc_numericTargets.cmake
    NAMESPACE rcc::
    DESTINATION "${RCC_INSTALL_CMAKEDIR}"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/rcc_numericConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/rcc_numericConfigVersion.cmake"
    DESTINATION "${RCC_INSTALL_CMAKEDIR}"
)
