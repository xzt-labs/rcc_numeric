#include "rcc/linalg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
volatile double benchmark_sink = 0.0;

struct Config {
    int warmups = 1;
    int repetitions = 3;
    int rounds = 3;
    bool full = false;
    std::string suite = "all";
};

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
void measure(const std::string& name, const Config& config,
             Function&& function) {
    // Flush the case name before doing any warmup or timed work. This makes
    // progress visible even when stdout is redirected through tee.
    std::cout << "[ RUN      ] " << name << std::endl;

    for (int i = 0; i < config.warmups; ++i) {
        auto output = function();
        benchmark_sink = benchmark_sink + checksum(output);
    }

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(config.rounds));
    double observed_checksum = 0.0;
    for (int round = 0; round < config.rounds; ++round) {
        std::optional<decltype(function())> output;
        const auto start = Clock::now();
        for (int rep = 0; rep < config.repetitions; ++rep)
            output.emplace(function());
        const auto stop = Clock::now();

        observed_checksum = checksum(*output);
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count() /
            config.repetitions
        );
        benchmark_sink = benchmark_sink + observed_checksum;
    }

    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double q1 = samples[(samples.size() - 1) / 4];
    const double q3 = samples[((samples.size() - 1) * 3) / 4];
    std::cout << "[       OK ] " << name
              << " median_us=" << std::fixed << std::setprecision(2) << median
              << " iqr_us=" << (q3 - q1)
              << " checksum=" << std::setprecision(8) << observed_checksum
              << std::endl;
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
void run_reductions(const std::string& dtype, const Config& config) {
    const std::vector<std::size_t> shape =
        config.full ? std::vector<std::size_t>{64, 128, 64}
                    : std::vector<std::size_t>{32, 64, 32};
    const std::size_t count = shape[0] * shape[1] * shape[2];
    auto input = make_tensor<T>(shape, count, 101, 50);
    auto transposed = input.transpose({2, 1, 0});

    measure(dtype + " reduction_sum_all", config,
            [&] { return rcc::sum(input); });
    measure(dtype + " reduction_mean_all", config,
            [&] { return rcc::mean(input); });
    measure(dtype + " reduction_variance_all", config,
            [&] { return rcc::variance(input); });
    measure(dtype + " reduction_stddev_all", config,
            [&] { return rcc::stddev(input); });
    measure(dtype + " reduction_min_all", config,
            [&] { return rcc::min(input); });
    measure(dtype + " reduction_max_all", config,
            [&] { return rcc::max(input); });
    measure(dtype + " reduction_sum_axis2", config,
            [&] { return rcc::sum(input, 2); });
    measure(dtype + " reduction_mean_axis2", config,
            [&] { return rcc::mean(input, 2); });
    measure(dtype + " reduction_variance_axis1", config,
            [&] { return rcc::variance(input, 1); });
    measure(dtype + " reduction_stddev_axis0", config,
            [&] { return rcc::stddev(input, 0); });
    measure(dtype + " reduction_min_axis1", config,
            [&] { return rcc::min(input, 1); });
    measure(dtype + " reduction_max_axis2", config,
            [&] { return rcc::max(input, 2); });
    measure(dtype + " reduction_sum_transposed_axis1", config,
            [&] { return rcc::sum(transposed, 1); });
    measure(dtype + " reduction_mean_transposed_axis0", config,
            [&] { return rcc::mean(transposed, 0); });
}

template <typename T>
void run_matmul(const std::string& dtype, const Config& config) {
    const std::vector<std::vector<std::size_t>> dimensions = config.full
        ? std::vector<std::vector<std::size_t>>{
              {96, 128, 80}, {192, 256, 160}, {384, 384, 384}}
        : std::vector<std::vector<std::size_t>>{
              {48, 64, 40}, {96, 96, 80}, {160, 160, 128}};

    for (const auto& dims : dimensions) {
        const auto m = dims[0];
        const auto k = dims[1];
        const auto n = dims[2];
        auto left = make_tensor<T>({m, k}, m * k, 97, 48);
        auto right = make_tensor<T>({k, n}, k * n, 89, 44);
        auto right_storage = make_tensor<T>({n, k}, n * k, 83, 41);
        auto right_transposed = right_storage.transpose();

        const std::string label = dtype + " matmul_" +
            std::to_string(m) + "x" + std::to_string(k) + "x" +
            std::to_string(n);
        measure(label + "_contiguous", config,
                [&] { return rcc::matmul(left, right); });
        measure(label + "_transposed_rhs", config,
                [&] { return rcc::matmul(left, right_transposed); });
    }
}

void print_usage(const char* executable) {
    std::cout << "Usage: " << executable
              << " [--suite all|reductions|matmul] [--full]\n"
              << "Default: quick profile (1 warmup, 3 rounds, 3 calls/round).\n"
              << "--full: larger tensors/matrices and 2 warmups, 5 rounds, "
                 "9 calls/round.\n";
}

} // namespace

int main(int argc, char** argv) {
    Config config;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--full") {
            config.full = true;
            config.warmups = 2;
            config.repetitions = 9;
            config.rounds = 5;
        } else if (arg == "--suite" && i + 1 < argc) {
            config.suite = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << '\n';
            print_usage(argv[0]);
            return 2;
        }
    }

    if (config.suite != "all" && config.suite != "reductions" &&
        config.suite != "matmul") {
        std::cerr << "Invalid suite: " << config.suite << '\n';
        print_usage(argv[0]);
        return 2;
    }

    std::cout << "RCC linalg benchmark profile="
              << (config.full ? "full" : "quick")
              << " suite=" << config.suite
              << " warmups=" << config.warmups
              << " rounds=" << config.rounds
              << " repetitions=" << config.repetitions
              << "; operation plus output allocation timed; checksum outside "
                 "timed interval"
              << std::endl;

    const auto suite_start = Clock::now();
    if (config.suite == "all" || config.suite == "reductions") {
        std::cout << "=== REDUCTIONS ===" << std::endl;
        run_reductions<float>("float32", config);
        run_reductions<double>("float64", config);
    }
    if (config.suite == "all" || config.suite == "matmul") {
        std::cout << "=== MATMUL ===" << std::endl;
        run_matmul<float>("float32", config);
        run_matmul<double>("float64", config);
    }
    const auto suite_stop = Clock::now();
    std::cout << "sink=" << std::setprecision(12) << benchmark_sink
              << " total_seconds="
              << std::chrono::duration<double>(suite_stop - suite_start).count()
              << std::endl;
}
