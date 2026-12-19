#include "rcc/linalg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
volatile double benchmark_sink = 0.0;

template <typename T>
double checksum(const rcc::Tensor<T>& tensor) {
    if (tensor.size() == 0) return 0.0;
    const T* values = tensor.data_ptr();
    double result = 0.0;
    for (std::size_t i = 0; i < tensor.size(); ++i)
        result += static_cast<double>(values[i]) *
                  (1.0 + static_cast<double>(i % 17) / 17.0);
    return result;
}

template <typename Function>
void measure(const std::string& name, Function&& function) {
    constexpr int warmups = 2;
    constexpr int repetitions = 9;
    constexpr int rounds = 5;
    for (int i = 0; i < warmups; ++i) {
        auto output = function();
        benchmark_sink = benchmark_sink + checksum(output);
    }

    std::vector<double> samples;
    samples.reserve(rounds);
    double observed_checksum = 0.0;
    for (int round = 0; round < rounds; ++round) {
        std::optional<decltype(function())> output;
        const auto start = Clock::now();
        for (int rep = 0; rep < repetitions; ++rep)
            output.emplace(function());
        const auto stop = Clock::now();
        observed_checksum = checksum(*output);
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count() /
            repetitions
        );
        benchmark_sink = benchmark_sink + observed_checksum;
    }

    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double q1 = samples[samples.size() / 4];
    const double q3 = samples[(samples.size() * 3) / 4];
    std::cout << name << " median_us=" << std::fixed << std::setprecision(2)
              << median << " iqr_us=" << (q3 - q1)
              << " checksum=" << std::setprecision(8) << observed_checksum
              << '\n';
}

template <typename T>
rcc::Tensor<T> make_tensor(const std::vector<std::size_t>& shape,
                           std::size_t count, std::size_t modulus,
                           int bias) {
    std::vector<T> values(count);
    for (std::size_t i = 0; i < count; ++i)
        values[i] = static_cast<T>(
            (static_cast<int>(i % modulus) - bias) / (bias + 1.0)
        );
    return rcc::Tensor<T>(shape, std::move(values));
}

template <typename T>
void run_reductions(const std::string& dtype) {
    auto input = make_tensor<T>({64, 128, 64}, 64u * 128u * 64u, 101, 50);
    auto transposed = input.transpose({2, 1, 0});

    measure(dtype + " reduction_sum_all", [&] { return rcc::sum(input); });
    measure(dtype + " reduction_mean_all", [&] { return rcc::mean(input); });
    measure(dtype + " reduction_variance_all",
            [&] { return rcc::variance(input); });
    measure(dtype + " reduction_stddev_all",
            [&] { return rcc::stddev(input); });
    measure(dtype + " reduction_min_all", [&] { return rcc::min(input); });
    measure(dtype + " reduction_max_all", [&] { return rcc::max(input); });

    measure(dtype + " reduction_sum_axis2", [&] {
        return rcc::sum(input, 2);
    });
    measure(dtype + " reduction_mean_axis2", [&] {
        return rcc::mean(input, 2);
    });
    measure(dtype + " reduction_variance_axis1", [&] {
        return rcc::variance(input, 1);
    });
    measure(dtype + " reduction_stddev_axis0", [&] {
        return rcc::stddev(input, 0);
    });
    measure(dtype + " reduction_min_axis1", [&] {
        return rcc::min(input, 1);
    });
    measure(dtype + " reduction_max_axis2", [&] {
        return rcc::max(input, 2);
    });
    measure(dtype + " reduction_sum_transposed_axis1", [&] {
        return rcc::sum(transposed, 1);
    });
    measure(dtype + " reduction_mean_transposed_axis0", [&] {
        return rcc::mean(transposed, 0);
    });
}

template <typename T>
void run_matmul(const std::string& dtype) {
    for (const auto dimensions : {
             std::vector<std::size_t>{96, 128, 80},
             std::vector<std::size_t>{192, 256, 160},
             std::vector<std::size_t>{384, 384, 384}}) {
        const auto m = dimensions[0];
        const auto k = dimensions[1];
        const auto n = dimensions[2];
        auto left = make_tensor<T>({m, k}, m * k, 97, 48);
        auto right = make_tensor<T>({k, n}, k * n, 89, 44);
        auto right_storage = make_tensor<T>({n, k}, n * k, 83, 41);
        auto right_transposed = right_storage.transpose();

        const std::string label = dtype + " matmul_" +
            std::to_string(m) + "x" + std::to_string(k) + "x" +
            std::to_string(n);
        measure(label + "_contiguous", [&] {
            return rcc::matmul(left, right);
        });
        measure(label + "_transposed_rhs", [&] {
            return rcc::matmul(left, right_transposed);
        });
    }
}
} // namespace

int main() {
    std::cout << "RCC linalg baseline; operation plus output allocation timed; "
                 "checksum outside timed interval; median of 5 rounds, "
                 "9 repetitions/round, 2 warmups\n";
    run_reductions<float>("float32");
    run_reductions<double>("float64");
    run_matmul<float>("float32");
    run_matmul<double>("float64");
    std::cout << "sink=" << std::setprecision(12) << benchmark_sink << '\n';
}
