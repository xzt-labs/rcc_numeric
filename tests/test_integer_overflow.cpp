#include "rcc/linalg.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

template<typename Function>
void expect_overflow(Function&& function) {
    bool detected = false;
    try {
        function();
    } catch (const std::overflow_error&) {
        detected = true;
    }
    assert(detected);
}

int main() {
    using namespace rcc;

    static_assert(is_supported_dtype_v<float>);
    static_assert(is_supported_dtype_v<double>);
    static_assert(is_supported_dtype_v<std::int32_t>);
    static_assert(is_supported_dtype_v<std::int64_t>);
    static_assert(!is_supported_dtype_v<bool>);
    static_assert(!is_supported_dtype_v<std::uint32_t>);

    const auto i32max = std::numeric_limits<std::int32_t>::max();
    const auto i32min = std::numeric_limits<std::int32_t>::min();
    const auto i64max = std::numeric_limits<std::int64_t>::max();
    const auto i64min = std::numeric_limits<std::int64_t>::min();

    Tensor<std::int32_t> a({1}, {i32max});
    Tensor<std::int32_t> b({1}, {1});
    expect_overflow([&] { (void)add(a, b); });
    expect_overflow([&] { (void)add(a, std::int32_t{1}); });
    expect_overflow([&] {
        (void)subtract(Tensor<std::int32_t>({1}, {i32min}),
                       std::int32_t{1});
    });
    expect_overflow([&] {
        (void)multiply(a, std::int32_t{2});
    });
    expect_overflow([&] {
        (void)multiply(Tensor<std::int32_t>({1}, {i32min}),
                       std::int32_t{-1});
    });

    Tensor<std::int64_t> c({1}, {i64max});
    expect_overflow([&] {
        (void)add(c, std::int64_t{1});
    });
    expect_overflow([&] {
        (void)subtract(Tensor<std::int64_t>({1}, {i64min}),
                       std::int64_t{1});
    });
    expect_overflow([&] {
        (void)multiply(c, std::int64_t{2});
    });
    expect_overflow([&] {
        (void)multiply(Tensor<std::int64_t>({1}, {i64min}),
                       std::int64_t{-1});
    });

    const auto safe_add = add(
        Tensor<std::int32_t>({2}, {i32max - 1, i32min + 1}),
        Tensor<std::int32_t>({2}, {1, -1})
    );
    assert(safe_add.at({0}) == i32max);
    assert(safe_add.at({1}) == i32min);

    const auto safe_multiply = multiply(
        Tensor<std::int64_t>({3}, {-7, -1, i64min}),
        std::int64_t{1}
    );
    assert(safe_multiply.at({0}) == -7);
    assert(safe_multiply.at({1}) == -1);
    assert(safe_multiply.at({2}) == i64min);

    // Matrix multiplication checks both each product and accumulation.
    expect_overflow([&] {
        const Tensor<std::int32_t> left({1, 1}, {i32max});
        const Tensor<std::int32_t> right({1, 1}, {2});
        (void)matmul(left, right);
    });
    expect_overflow([&] {
        const Tensor<std::int32_t> left({1, 2}, {i32max, 1});
        const Tensor<std::int32_t> right({2, 1}, {1, 1});
        (void)matmul(left, right);
    });

    // Floating-point operations keep IEEE 754 semantics.
    const auto float_result = add(
        Tensor<float>({1}, {std::numeric_limits<float>::max()}),
        std::numeric_limits<float>::max()
    );
    assert(std::isinf(float_result.at({0})));

    std::cout << "INTEGER OVERFLOW DETECTION: OK\n";
    std::cout << "INTEGER BOUNDARIES: OK\n";
    std::cout << "FLOAT IEEE 754 PRESERVED: OK\n";
    std::cout << "SUPPORTED DTYPE CONTRACT: OK\n";
}
