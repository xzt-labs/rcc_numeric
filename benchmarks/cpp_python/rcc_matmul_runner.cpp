#include "rcc/linalg.hpp"

#include <algorithm>\n#include <chrono>
#include <cstddef>
#include <cstdint>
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
    input.read(reinterpret_cast<char*>(values.data()),
               static_cast<std::streamsize>(count * sizeof(float)));
    if (!input || input.gcount() != static_cast<std::streamsize>(count * sizeof(float)))
        throw std::runtime_error("input file has unexpected size");
    return values;
}

static void write_floats(const std::string& path, const std::vector<float>& values) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot open output: " + path);
    output.write(reinterpret_cast<const char*>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!output) throw std::runtime_error("failed writing output");
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: rcc_matmul_runner N input.bin output.bin repetitions\n";
        return 2;
    }
    try {
        const auto n = static_cast<std::size_t>(std::stoull(argv[1]));
        const auto input_path = std::string(argv[2]);
        const auto output_path = std::string(argv[3]);
        const auto repetitions = std::stoi(argv[4]);
        if (n == 0 || repetitions < 1) throw std::invalid_argument("invalid N/repetitions");

        const auto count = n * n;
        const auto left_values = read_floats(input_path, count * 2);
        std::vector<float> a(left_values.begin(), left_values.begin() + count);
        std::vector<float> b(left_values.begin() + count, left_values.end());
        rcc::Tensor<float> left({n, n}, std::move(a));
        rcc::Tensor<float> right({n, n}, std::move(b));

        (void)rcc::matmul(left, right); // warmup
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(repetitions));
        rcc::Tensor<float> result({n, n});
        for (int r = 0; r < repetitions; ++r) {
            const auto start = std::chrono::steady_clock::now();
            result = rcc::matmul(left, right);
            const auto stop = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        }
        std::vector<float> output_values(count);\n        std::copy(result.data_ptr(), result.data_ptr() + count, output_values.begin());\n        write_floats(output_path, output_values);

        double total = 0.0;
        for (double value : samples) total += value;
        const double mean_ms = total / samples.size();
        const double gflops = (2.0 * static_cast<double>(n) * n * n) / (mean_ms * 1.0e6);
        std::cout << std::setprecision(12)
                  << "{\"backend\":\"RCC-C++\",\"n\":" << n
                  << ",\"mean_ms\":" << mean_ms
                  << ",\"gflops\":" << gflops << "}\n";
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 1;
    }
}
