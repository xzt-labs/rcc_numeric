#include "rcc/linalg.hpp"

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>
#include <utility>

int main() {
    using clock = std::chrono::steady_clock;

    for (const std::size_t dimension : {64u, 128u, 256u, 384u}) {
        std::vector<float> left_values(dimension * dimension);
        std::vector<float> right_values(dimension * dimension);
        for (std::size_t i = 0; i < left_values.size(); ++i) {
            left_values[i] = static_cast<float>(static_cast<int>(i % 97) - 48) / 97.0f;
            right_values[i] = static_cast<float>(static_cast<int>(i % 89) - 44) / 89.0f;
        }

        rcc::Tensor<float> left(
            {dimension, dimension}, std::move(left_values)
        );
        rcc::Tensor<float> right(
            {dimension, dimension}, std::move(right_values)
        );

        (void)rcc::matmul(left, right);
        const auto start = clock::now();
        constexpr int repetitions = 3;
        for (int iteration = 0; iteration < repetitions; ++iteration)
            (void)rcc::matmul(left, right);
        const auto stop = clock::now();

        const double seconds =
            std::chrono::duration<double>(stop - start).count() /
            repetitions;
        const double operations =
            2.0 * static_cast<double>(dimension) *
            static_cast<double>(dimension) *
            static_cast<double>(dimension);
        const double gigaflops = operations / seconds / 1e9;

        std::cout << "n=" << dimension
                  << " average_ms=" << std::fixed << std::setprecision(3)
                  << seconds * 1000.0
                  << " GFLOP/s=" << std::setprecision(3) << gigaflops
                  << '\n';
    }
}
