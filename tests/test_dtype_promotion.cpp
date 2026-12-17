#include "rcc/operations.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <type_traits>

int main() {
    using namespace rcc;

    // Division de enteros
    Tensor<std::int32_t> a({2}, {5, 7});
    Tensor<std::int32_t> b({2}, {2, 2});

    auto division = divide(a, b);

    static_assert(
        std::is_same_v<decltype(division), Tensor<double>>
    );

    assert(std::abs(division.at({0}) - 2.5) < 1e-12);
    assert(std::abs(division.at({1}) - 3.5) < 1e-12);
    assert(division.dtype() == "float64");

    // Funciones matematicas sobre enteros
    auto raiz = sqrt(Tensor<std::int32_t>({2}, {4, 9}));
    auto exponencial = exp(Tensor<std::int32_t>({1}, {0}));
    auto logaritmo = log(Tensor<std::int32_t>({1}, {1}));

    static_assert(
        std::is_same_v<decltype(raiz), Tensor<double>>
    );

    static_assert(
        std::is_same_v<decltype(exponencial), Tensor<double>>
    );

    static_assert(
        std::is_same_v<decltype(logaritmo), Tensor<double>>
    );

    assert(raiz.dtype() == "float64");
    assert(exponencial.dtype() == "float64");
    assert(logaritmo.dtype() == "float64");

    assert(std::abs(raiz.at({0}) - 2.0) < 1e-12);
    assert(std::abs(raiz.at({1}) - 3.0) < 1e-12);
    assert(std::abs(exponencial.at({0}) - 1.0) < 1e-12);
    assert(std::abs(logaritmo.at({0})) < 1e-12);

    // float32 conserva float32
    Tensor<float> f1({2}, {1.5f, 2.5f});
    Tensor<float> f2({2}, {2.0f, 2.0f});

    auto suma32 = add(f1, f2);
    auto producto32 = multiply(f1, f2);

    static_assert(
        std::is_same_v<decltype(suma32), Tensor<float>>
    );

    static_assert(
        std::is_same_v<decltype(producto32), Tensor<float>>
    );

    assert(suma32.dtype() == "float32");
    assert(producto32.dtype() == "float32");

    // float64 conserva float64
    Tensor<double> d1({1}, {1.25});
    Tensor<double> d2({1}, {2.0});

    auto suma64 = add(d1, d2);

    static_assert(
        std::is_same_v<decltype(suma64), Tensor<double>>
    );

    assert(suma64.dtype() == "float64");

    std::cout << "DIVISION ENTERA -> FLOAT64: OK\n";
    std::cout << "FUNCIONES MATEMATICAS -> FLOAT64: OK\n";
    std::cout << "FLOAT32 CONSERVADO: OK\n";
    std::cout << "FLOAT64 CONSERVADO: OK\n";
    std::cout << "TODAS LAS PRUEBAS DTYPE: OK\n";

    return 0;
}
