#include "rcc/operations.hpp"

#include <cassert>
#include <iostream>
#include <type_traits>

int main() {
    using namespace rcc;

    Tensor<float> f32({2}, {1.0f, 2.0f});

    auto a = add(f32, 2.0);
    auto b = add(f32, 2);

    static_assert(std::is_same_v<decltype(a), Tensor<float>>);
    static_assert(std::is_same_v<decltype(b), Tensor<float>>);

    assert(a.dtype() == "float32");
    assert(b.dtype() == "float32");
    assert(a.at({0}) == 3.0f);
    assert(b.at({1}) == 4.0f);

    Tensor<std::int32_t> i32({2}, {1, 2});

    auto c = add(i32, 2.5);

    static_assert(std::is_same_v<decltype(c), Tensor<double>>);

    assert(c.dtype() == "float64");
    assert(c.at({0}) == 3.5);

    auto d = divide(f32, 2);

    static_assert(std::is_same_v<decltype(d), Tensor<float>>);

    assert(d.dtype() == "float32");
    assert(d.at({1}) == 1.0f);

    auto e = divide(i32, 2);

    static_assert(std::is_same_v<decltype(e), Tensor<double>>);

    assert(e.dtype() == "float64");
    assert(e.at({1}) == 1.0);

    std::cout << "FLOAT32 + PYTHON FLOAT: OK\n";
    std::cout << "FLOAT32 + PYTHON INT: OK\n";
    std::cout << "INT32 + PYTHON FLOAT: OK\n";
    std::cout << "DIVISION FLOAT32 + ESCALAR: OK\n";
    std::cout << "DIVISION INT32 + ESCALAR: OK\n";
    std::cout << "TODAS LAS PRUEBAS SCALAR PROMOTION: OK\n";

    return 0;
}
