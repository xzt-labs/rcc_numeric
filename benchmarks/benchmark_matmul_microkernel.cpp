#include "rcc/linalg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

template <typename T>
rcc::Tensor<T> make_input(std::size_t rows, std::size_t cols, std::size_t seed) {
    std::vector<T> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto value = static_cast<int>((i * 37 + seed * 19) % 101) - 50;
        values[i] = static_cast<T>(value) / static_cast<T>(101);
    }
    return rcc::Tensor<T>({rows, cols}, std::move(values));
}

// Benchmark-only output microkernel. Each lane owns one output column and
// accumulates p in ascending order, exactly as the production i-p-j loop.
// The unrolled width reuses each lhs value across adjacent output columns.
template <typename T, std::size_t Width>
rcc::Tensor<T> microkernel_matmul(const rcc::Tensor<T>& left,
                                  const rcc::Tensor<T>& right) {
    const std::size_t m = left.shape()[0];
    const std::size_t k = left.shape()[1];
    const std::size_t n = right.shape()[1];
    rcc::Tensor<T> output({m, n});
    const T* lhs = left.data_ptr();
    const T* rhs = right.data_ptr();
    T* dst = output.data_ptr();

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j0 = 0; j0 < n; j0 += Width) {
            const std::size_t active = std::min(Width, n - j0);
            std::array<T, Width> accumulators{};
            for (std::size_t p = 0; p < k; ++p) {
                const T lhs_value = lhs[i * k + p];
                const T* rhs_row = rhs + p * n + j0;
                for (std::size_t lane = 0; lane < active; ++lane) {
                    const T product = lhs_value * rhs_row[lane];
                    accumulators[lane] = accumulators[lane] + product;
                }
            }
            for (std::size_t lane = 0; lane < active; ++lane)
                dst[i * n + j0 + lane] = accumulators[lane];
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

template <typename T, std::size_t Width>
void run_width(std::size_t m, std::size_t k, std::size_t n,
               int warmups, int rounds) {
    const auto left = make_input<T>(m, k, 1);
    const auto right = make_input<T>(k, n, 2);
    auto production = [&] { return rcc::matmul(left, right); };
    auto candidate = [&] { return microkernel_matmul<T, Width>(left, right); };

    for (int i = 0; i < warmups; ++i) {
        (void)production();
        (void)candidate();
    }

    std::vector<double> production_samples;
    std::vector<double> candidate_samples;
    production_samples.reserve(static_cast<std::size_t>(rounds * 3));
    candidate_samples.reserve(static_cast<std::size_t>(rounds * 3));
    double production_checksum = 0.0;
    double candidate_checksum = 0.0;

    for (int round = 0; round < rounds; ++round) {
        for (int rep = 0; rep < 3; ++rep) {
            if ((round + rep) % 2 == 0) {
                production_samples.push_back(time_once(production, production_checksum));
                candidate_samples.push_back(time_once(candidate, candidate_checksum));
            } else {
                candidate_samples.push_back(time_once(candidate, candidate_checksum));
                production_samples.push_back(time_once(production, production_checksum));
            }
        }
    }

    const auto reference = production();
    const auto result = candidate();
    double max_abs_error = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i)
        max_abs_error = std::max(
            max_abs_error,
            std::abs(static_cast<double>(reference.data_ptr()[i]) -
                     static_cast<double>(result.data_ptr()[i])));

    const double production_median = median(production_samples);
    const double candidate_median = median(candidate_samples);
    std::cout << std::setprecision(10)
              << "{\"dtype\":\"" << (sizeof(T) == 4 ? "float32" : "float64")
              << "\",\"m\":" << m << ",\"k\":" << k
              << ",\"n\":" << n << ",\"width\":" << Width
              << ",\"production_median_us\":" << production_median
              << ",\"microkernel_median_us\":" << candidate_median
              << ",\"speedup\":" << production_median / candidate_median
              << ",\"production_checksum\":" << production_checksum
              << ",\"microkernel_checksum\":" << candidate_checksum
              << ",\"max_abs_error\":" << max_abs_error << "}\n" << std::flush;
}

template <typename T>
void run(std::size_t m, std::size_t k, std::size_t n, int warmups, int rounds) {
    run_width<T, 1>(m, k, n, warmups, rounds);
    run_width<T, 2>(m, k, n, warmups, rounds);
    run_width<T, 4>(m, k, n, warmups, rounds);
    run_width<T, 8>(m, k, n, warmups, rounds);
    run_width<T, 16>(m, k, n, warmups, rounds);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: benchmark_matmul_microkernel M K N WARMUPS ROUNDS\n";
        return 2;
    }
    try {
        const auto m = static_cast<std::size_t>(std::stoull(argv[1]));
        const auto k = static_cast<std::size_t>(std::stoull(argv[2]));
        const auto n = static_cast<std::size_t>(std::stoull(argv[3]));
        const int warmups = std::stoi(argv[4]);
        const int rounds = std::stoi(argv[5]);
        if (m == 0 || k == 0 || n == 0 || warmups < 1 || rounds < 3)
            throw std::invalid_argument(
                "dimensions must be positive; warmups >= 1; rounds >= 3");
        run<float>(m, k, n, warmups, rounds);
        run<double>(m, k, n, warmups, rounds);
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 1;
    }
}
