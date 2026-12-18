#include "rcc/runtime.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    KVCache<float> cache(1, 2, 4, 2, 1);
    Tensor<float> first_keys(
        {1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}
    );
    Tensor<float> first_values(
        {1, 2, 2, 1}, {10, 11, 12, 13}
    );
    cache.append(first_keys, first_values);
    assert(cache.size() == 2);
    assert(cache.remaining() == 2);
    assert(cache.keys().shape() ==
           std::vector<std::size_t>({1, 2, 2, 2}));
    assert(cache.keys().at({0, 1, 1, 1}) == 8.0f);
    assert(cache.values().at({0, 1, 1, 0}) == 13.0f);

    Tensor<float> next_keys({1, 2, 1, 2}, {9, 10, 11, 12});
    Tensor<float> next_values({1, 2, 1, 1}, {14, 15});
    cache.append(next_keys, next_values);
    assert(cache.size() == 3);
    assert(cache.keys().at({0, 0, 2, 1}) == 10.0f);
    assert(cache.values().at({0, 1, 2, 0}) == 15.0f);

    bool rejected = false;
    try {
        cache.append(
            Tensor<float>({1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}),
            Tensor<float>({1, 2, 2, 1}, {1, 2, 3, 4})
        );
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    assert(rejected);
    assert(cache.size() == 3);

    cache.clear();
    assert(cache.size() == 0);
    assert(cache.remaining() == 4);
    cache.append(next_keys, next_values);
    assert(cache.size() == 1);
    assert(cache.keys().at({0, 0, 0, 0}) == 9.0f);

    rejected = false;
    try {
        cache.append(
            Tensor<float>({1, 1, 1, 2}, {1, 2}),
            Tensor<float>({1, 1, 1, 1}, {3})
        );
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    std::cout << "KV CACHE APPEND Y LECTURA: OK\n";
    std::cout << "CAPACIDAD Y RESET: OK\n";
    std::cout << "VALIDACION DE FORMAS: OK\n";
    std::cout << "TODAS LAS PRUEBAS RUNTIME: OK\n";
}
