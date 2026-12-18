#include "rcc/linalg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<float> read_floats(const std::string& path, std::size_t count) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input: " + path);
    std::vector<float> values(count);
    const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
    input.read(reinterpret_cast<char*>(values.data()), bytes);
    if (!input || input.gcount() != bytes)
        throw std::runtime_error("input file has unexpected size");
    return values;
}

static void write_floats(const std::string& path, const float* values,
                         std::size_t count) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot open output: " + path);
    output.write(reinterpret_cast<const char*>(values),
                 static_cast<std::streamsize>(count * sizeof(float)));
    if (!output) throw std::runtime_error("failed writing output");
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: rcc_matmul_blocked_runner N input.bin output.bin repetitions\n";
        return 2;
    }

    try {
        const auto n = static_cast<std::size_t>(std::stoull(argv[1]));
        const std::string input_path(argv[2]);
        const std::string output_path(argv[3]);
        const int repetitions = std::stoi(argv[4]);
        if (n == 0 || repetitions < 3)
            throw std::invalid_argument("invalid N/repetitions");

        constexpr std::size_t tile = 32;
        const auto count = n * n;
        const auto input_values = read_floats(input_path, count * 2);
        std::vector<float> a(input_values.begin(), input_values.begin() + count);
        std::vector<float> b(input_values.begin() + count, input_values.end());
        rcc::Tensor<float> left({n, n}, std::move(a));
        rcc::Tensor<float> right({n, n}, std::move(b));

        auto multiply_blocked = [&]() {
            rcc::Tensor<float> result({n, n});
            const float* lhs = left.data_ptr();
            const float* rhs = right.data_ptr();
            float* out = result.data_ptr();

            // i-k-j ordering inside cache-sized tiles preserves ascending-k
            // accumulation for every output element while improving B reuse.
            for (std::size_t ii = 0; ii < n; ii += tile) {
                const auto i_end = std::min(n, ii + tile);
                for (std::size_t kk = 0; kk < n; kk += tile) {
                    const auto k_end = std::min(n, kk + tile);
                    for (std::size_t jj = 0; jj < n; jj += tile) {
                        const auto j_end = std::min(n, jj + tile);
                        for (std::size_t i = ii; i < i_end; ++i) {
                            for (std::size_t k = kk; k < k_end; ++k) {
                                const float left_value = lhs[i * n + k];
                                for (std::size_t j = jj; j < j_end; ++j) {
                                    const float product =
                                        rcc::checked_multiply_value(
                                            left_value, rhs[k * n + j]);
                                    out[i * n + j] = rcc::checked_add_value(
                                        out[i * n + j], product);
                                }
                            }
                        }
                    }
                }
            }
            return result;
        };

        (void)multiply_blocked();
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(repetitions));
        rcc::Tensor<float> result({n, n});
        for (int r = 0; r < repetitions; ++r) {
            const auto start = std::chrono::steady_clock::now();
            result = multiply_blocked();
            const auto stop = std::chrono::steady_clock::now();
            samples.push_back(
                std::chrono::duration<double, std::milli>(stop - start).count());
        }

        write_floats(output_path, result.data_ptr(), count);
        double total = 0.0;
        for (double value : samples) total += value;
        const double mean_ms = total / static_cast<double>(samples.size());
        std::sort(samples.begin(), samples.end());
        const double median_ms = samples[samples.size() / 2];
        // Nearest-rank p95: ceil(0.95 * sample_count) - 1.
        const auto p95_index =
            (95 * samples.size() + 99) / 100 - 1;
        const double p95_ms = samples[p95_index];
        const double gflops =
            (2.0 * static_cast<double>(n) * n * n) / (median_ms * 1.0e6);

        std::cout << std::setprecision(12)
                  << "{\"backend\":\"RCC-C++-blocked-tile32\",\"n\":" << n
                  << ",\"tile\":" << tile
                  << ",\"median_ms\":" << median_ms
                  << ",\"mean_ms\":" << mean_ms
                  << ",\"p95_ms\":" << p95_ms
                  << ",\"gflops\":" << gflops << "}\n";
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 1;
    }
}
