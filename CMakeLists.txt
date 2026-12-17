cmake_minimum_required(VERSION 3.16)

project(rcc_numeric
    VERSION 0.1.0
    DESCRIPTION "Small C++ tensor and numerical operations library"
    LANGUAGES CXX
)

add_library(rcc_numeric INTERFACE)
target_include_directories(rcc_numeric
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(rcc_numeric INTERFACE cxx_std_17)

option(RCC_BUILD_TESTS "Build RCC numeric tests" ON)
option(RCC_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(RCC_ENABLE_SANITIZERS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(rcc_numeric INTERFACE
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        )
        target_link_options(rcc_numeric INTERFACE
            -fsanitize=address,undefined
        )
    else()
        message(FATAL_ERROR
            "RCC_ENABLE_SANITIZERS requiere GCC o Clang"
        )
    endif()
endif()

if(RCC_BUILD_TESTS)
    enable_testing()

    set(RCC_TESTS
        test_tensor
        test_operations
        test_dtype_promotion
        test_scalar_promotion
        test_shape_manipulation
        test_integer_overflow
        test_linalg
        test_nn
        test_autograd
        test_optim
        test_layers_training
        test_serialization
        test_dataset
        test_losses
    )

    foreach(test_name IN LISTS RCC_TESTS)
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE rcc_numeric)

        # Las pruebas usan assert(): mantenerlas activas tambien en Release.
        if(MSVC)
            target_compile_options(${test_name} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${test_name} PRIVATE -UNDEBUG)
        endif()

        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()
