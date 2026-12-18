#include "rcc/data.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    TensorDataset<float, std::int64_t> dataset(
        Tensor<float>({5, 2}, {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10
        }),
        Tensor<std::int64_t>({5}, {0, 1, 0, 1, 1})
    );
    assert(dataset.size() == 5);
    assert(dataset.batch_count(2) == 3);
    assert(dataset.batch_count(2, true) == 2);

    auto first = dataset.batch_at(0, 2);
    assert(first.first.shape() == std::vector<std::size_t>({2, 2}));
    assert(first.second.shape() == std::vector<std::size_t>({2}));
    assert(first.first.at({1, 1}) == 4.0f);
    assert(first.second.at({1}) == 1);

    auto last = dataset.batch_at(2, 2);
    assert(last.first.shape() == std::vector<std::size_t>({1, 2}));
    assert(last.first.at({0, 0}) == 9.0f);
    assert(last.second.at({0}) == 1);

    bool rejected = false;
    try { (void)dataset.batch(4, 2); }
    catch (const std::out_of_range&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { (void)dataset.batch_count(0); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        TensorDataset<float, float> invalid(
            Tensor<float>({2, 1}, {1, 2}),
            Tensor<float>({3}, {1, 2, 3})
        );
        (void)invalid;
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    // A fixed seed must reproduce the same permutation. Different seeds are
    // allowed to collide on small datasets, so uniqueness is not a contract.
    const auto order_a = dataset.shuffled_indices(12345);
    const auto order_b = dataset.shuffled_indices(12345);
    assert(order_a == order_b);

    const auto validate_permutation = [&](const std::vector<std::size_t>& order) {
        assert(order.size() == dataset.size());
        std::vector<bool> seen(dataset.size(), false);
        for (const auto index : order) {
            assert(index < dataset.size());
            assert(!seen[index]);
            seen[index] = true;
        }
    };
    validate_permutation(order_a);

    const auto order_c = dataset.shuffled_indices(54321);
    validate_permutation(order_c);

    auto shuffled_first = dataset.shuffled_batch_at(0, 2, order_a);
    assert(shuffled_first.first.shape() == std::vector<std::size_t>({2, 2}));
    for (std::size_t row = 0; row < 2; ++row) {
        const auto original = order_a[row];
        assert(shuffled_first.first.at({row, 0}) ==
               dataset.features().at({original, 0}));
        assert(shuffled_first.second.at({row}) ==
               dataset.targets().at({original}));
    }
    auto shuffled_last = dataset.shuffled_batch_at(2, 2, order_a);
    assert(shuffled_last.first.shape() == std::vector<std::size_t>({1, 2}));

    std::cout << "DATASET Y BATCHES: OK\n";
    std::cout << "ULTIMO BATCH PARCIAL: OK\n";
    std::cout << "VALIDACION DE DIMENSIONES: OK\n";
    std::cout << "PERMUTACIONES Y REPRODUCIBILIDAD: OK\n";
    std::cout << "TODAS LAS PRUEBAS DATA: OK\n";
}
