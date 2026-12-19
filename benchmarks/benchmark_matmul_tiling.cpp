#include "rcc/linalg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

template <typename T>
rcc::Tensor<T> make_input(std::size_t rows, std::size_t cols,
                          std::size_t seed) {
    std::vector<T> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto value = static_cast<int>((i * 37 + seed * 19) % 101) - 50;
        values[i] = static_cast<T>(value) / static_cast<T>(101);
    }
    return rcc::Tensor<T>({rows, cols}, std::move(values));
}

template <typename T>
rcc::Tensor<T> blocked_matmul(const rcc::Tensor<T>& left,
                              const rcc::Tensor<T>& right,
                              std::size_t tile) {
    const std::size_t m = left.shape()[0];
    const std::size_t k = left.shape()[1];
    const std::size_t n = right.shape()[1];
    rcc::Tensor<T> output({m, n});
    const T* lhs = left.data_ptr();
    const T* rhs = right.data_ptr();
    T* dst = output.data_ptr();

    // Tile order is ii, kk, jj. Each output accumulates k in ascending order,
    // matching the current i-p-j production kernel's reduction order.
    for (std::size_t ii = 0; ii < m; ii += tile) {
        const std::size_t i_end = std::min(m, ii + tile);
        for (std::size_t kk = 0; kk < k; kk += tile) {
            const std::size_t k_end = std::min(k, kk + tile);
            for (std::size_t jj = 0; jj < n; jj += tile) {
                const std::size_t j_end = std::min(n, jj + tile);
                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t p = kk; p < k_end; ++p) {
                        const T lhs_value = lhs[i * k + p];
                        for (std::size_t j = jj; j < j_end; ++j) {
                            const T product = rcc::checked_multiply_value(
                                lhs_value, rhs[p * n + j]);
                            dst[i * n + j] = rcc::checked_add_value(
                                dst[i * n + j], product);
                        }
                    }
                }
            }
        }
    }
    return output;
}

template <typename T>
double checksum(const rcc::Tensor<T>& tensor) {
    double value = 0.0;
    const T* data = tensor.data_ptr();
    for (std::size_t i = 0; i < tensor.size(); ++i)
        value += static_cast<double>(data[i]) *
                 (1.0 + static_cast<double>(i % 23) / 23.0);
    return value;
}

template <typename Function>
double time_once(Function&& function, double& observed_checksum) {
    const auto start = Clock::now();
    auto output = function();
    const auto stop = Clock::now();
    observed_checksum = checksum(output);
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    if (values.size() % 2 != 0) return values[middle];
    return (values[middle - 1] + values[middle]) / 2.0;
}

template <typename T>
void run(std::size_t m, std::size_t k, std::size_t n,
         std::size_t tile, int warmups, int rounds, int repetitions) {
    const auto left = make_input<T>(m, k, 1);
    const auto right = make_input<T>(k, n, 2);
    auto production = [&] { return rcc::matmul(left, right); };
    auto tiled = [&] { return blocked_matmul(left, right, tile); };

    for (int i = 0; i < warmups; ++i) {
        (void)production();
        (void)tiled();
    }

    std::vector<double> production_samples;
    std::vector<double> tiled_samples;
    production_samples.reserve(static_cast<std::size_t>(rounds * repetitions));
    tiled_samples.reserve(static_cast<std::size_t>(rounds * repetitions));
    double production_checksum = 0.0;
    double tiled_checksum = 0.0;

    for (int round = 0; round < rounds; ++round) {
        // Alternate which implementation runs first to reduce systematic
        // cache/frequency bias between the two candidates.
        for (int rep = 0; rep < repetitions; ++rep) {
            if ((round + rep) % 2 == 0) {
                production_samples.push_back(
                    time_once(production, production_checksum));
                tiled_samples.push_back(time_once(tiled, tiled_checksum));
            } else {
                tiled_samples.push_back(time_once(tiled, tiled_checksum));
                production_samples.push_back(
                    time_once(production, production_checksum));
            }
        }
    }

    const auto reference = production();
    const auto candidate = tiled();
    double max_abs_error = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        max_abs_error = std::max(
            max_abs_error,
            std::abs(static_cast<double>(reference.data_ptr()[i]) -
                     static_cast<double>(candidate.data_ptr()[i])));
    }

    const double production_median = median(production_samples);
    const double tiled_median = median(tiled_samples);
    std::cout << std::setprecision(10)
              << "{\\"dtype\\":\\"" << (sizeof(T) == 4 ? "float32" : "float64")
              << "\\",\\"m\\":" << m << ",\\"k\\":" << k
              << ",\\"n\\":" << n << ",\\"tile\\":" << tile
              << ",\\"production_median_us\\":" << production_median
              << ",\\"tiled_median_us\\":" << tiled_median
              << ",\\"speedup\\":" << production_median / tiled_median
              << ",\\"production_checksum\\":" << production_checksum
              << ",\\"tiled_checksum\\":" << tiled_checksum
              << ",\\"max_abs_error\\":" << max_abs_error << "}\\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: benchmark_matmul_tiling M K N TILE WARMUPS ROUNDS_REPS\\n";
        return 2;
    }
    try {
        const auto m = static_cast<std::size_t>(std::stoull(argv[1]));
        const auto k = static_cast<std::size_t>(std::stoull(argv[2]));
        const auto n = static_cast<std::size_t>(std::stoull(argv[3]));
        const auto tile = static_cast<std::size_t>(std::stoull(argv[4]));
        const int warmups = std::stoi(argv[5]);
        const int rounds_repetitions = std::stoi(argv[6]);
        if (m == 0 || k == 0 || n == 0 || tile == 0 ||
            warmups < 1 || rounds_repetitions < 3)
            throw std::invalid_argument("all dimensions/tile must be positive; warmups >= 1; rounds/repetitions >= 3");
        run<float>(m, k, n, tile, warmups, rounds_repetitions, 3);
        run<double>(m, k, n, tile, warmups, rounds_repetitions, 3);
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\\n';
        return 1;
    }
    return 0;
}
