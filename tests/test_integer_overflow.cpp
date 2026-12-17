#include "rcc/operations.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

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

template<typename T>
void test_signed_integer_overflow() {
    using namespace rcc;

    const T max = std::numeric_limits<T>::max();
    const T min = std::numeric_limits<T>::min();

    // Operaciones tensor-tensor: desbordamientos en ambos extremos.
    Tensor<T> max_tensor({1}, {max});
    Tensor<T> min_tensor({1}, {min});
    Tensor<T> one({1}, {1});
    Tensor<T> minus_one({1}, {static_cast<T>(-1)});
    Tensor<T> two({1}, {2});

    expect_overflow([&] { (void)add(max_tensor, one); });
    expect_overflow([&] { (void)subtract(min_tensor, one); });
    expect_overflow([&] { (void)multiply(max_tensor, two); });
    expect_overflow([&] { (void)multiply(min_tensor, minus_one); });

    // Las mismas comprobaciones deben aplicarse a escalares.
    expect_overflow([&] { (void)add(max_tensor, 1); });
    expect_overflow([&] { (void)subtract(min_tensor, 1); });
    expect_overflow([&] { (void)multiply(max_tensor, 2); });
    expect_overflow([&] { (void)multiply(min_tensor, -1); });

    // Casos negativos y positivos que permanecen dentro del rango.
    Tensor<T> positive({1}, {static_cast<T>(10)});
    Tensor<T> negative({1}, {static_cast<T>(-10)});
    Tensor<T> three({1}, {static_cast<T>(3)});

    assert(add(positive, three).at({0}) == 13);
    assert(subtract(negative, three).at({0}) == -13);
    assert(multiply(negative, three).at({0}) == -30);
    assert(add(positive, 3).at({0}) == 13);
    assert(subtract(negative, 3).at({0}) == -13);
    assert(multiply(negative, 3).at({0}) == -30);
}

int main() {
    test_signed_integer_overflow<std::int32_t>();
    test_signed_integer_overflow<std::int64_t>();

    std::cout << "OVERFLOW INT32 TENSOR/TENSOR Y ESCALAR: OK\n";
    std::cout << "OVERFLOW INT64 TENSOR/TENSOR Y ESCALAR: OK\n";
    std::cout << "OPERACIONES DENTRO DE RANGO: OK\n";
    return 0;
}
