#include "rcc/operations.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;

bool selected(const char* dtype, const char* name) {
    const char* dtype_filter = std::getenv("RCC_BENCH_DTYPE");
    const char* case_filter = std::getenv("RCC_BENCH_CASE");
    return (!dtype_filter || std::string(dtype_filter) == dtype) &&
           (!case_filter || std::string(case_filter) == name);
}

template <typename Function>
std::pair<double, long double> measure(Function&& function) {
    for (int i = 0; i < 3; ++i) {
        auto output = function();
        (void)output;
    }

    std::vector<double> samples;
    samples.reserve(9);
    long double checksum = 0.0L;
    for (int i = 0; i < 9; ++i) {
        const auto start = Clock::now();
        auto output = function();
        const auto stop = Clock::now();
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );

        const auto* values = output.data_ptr();
        for (std::size_t j = 0; j < output.size(); ++j)
            checksum += static_cast<long double>(values[j]);
    }
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], checksum / 9.0L};
}

template <typename T, typename Function>
void emit(const char* dtype, const char* name, std::size_t elements,
          Function&& function) {
    if (!selected(dtype, name))
        return;

    const auto result = measure(std::forward<Function>(function));
    std::cout << dtype << ',' << name << ',' << elements << ','
              << std::setprecision(12) << result.first << ','
              << std::setprecision(20) << result.second << '\n';
}

template <typename T>
void run_dtype(const char* dtype) {
    {
        rcc::Tensor<T> left({256, 256});
        rcc::Tensor<T> right({256});
        left.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        emit<T>(dtype, "2d_trailing_vector", 256u * 256u,
                [&] { return rcc::add(left, right); });
    }
    {
        rcc::Tensor<T> left({256, 1});
        rcc::Tensor<T> right({1, 256});
        left.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        emit<T>(dtype, "2d_two_axis", 256u * 256u,
                [&] { return rcc::add(left, right); });
    }
    {
        rcc::Tensor<T> left({16, 32, 64});
        rcc::Tensor<T> right({64});
        left.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        emit<T>(dtype, "3d_trailing_vector", 16u * 32u * 64u,
                [&] { return rcc::add(left, right); });
    }
    {
        rcc::Tensor<T> left({16, 32, 64});
        rcc::Tensor<T> right({16, 1, 1});
        left.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        emit<T>(dtype, "3d_leading_axis", 16u * 32u * 64u,
                [&] { return rcc::add(left, right); });
    }
    {
        rcc::Tensor<T> left({8, 1, 32, 1});
        rcc::Tensor<T> right({1, 16, 1, 16});
        left.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        emit<T>(dtype, "4d_multi_axis", 8u * 16u * 32u * 16u,
                [&] { return rcc::add(left, right); });
    }
    {
        rcc::Tensor<T> left({4, 1, 16, 1, 8});
        rcc::Tensor<T> right({1, 8, 1, 8, 1});
        left.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        emit<T>(dtype, "5d_multi_axis", 4u * 8u * 16u * 8u * 8u,
                [&] { return rcc::add(left, right); });
    }
    {
        rcc::Tensor<T> source({16, 32, 64});
        rcc::Tensor<T> right({64});
        source.fill(static_cast<T>(1.25));
        right.fill(static_cast<T>(2.5));
        const auto permuted = source.permute({1, 0, 2});
        emit<T>(dtype, "3d_permuted_view", 32u * 16u * 64u,
                [&] { return rcc::add(permuted, right); });
    }
}

int main() {
    std::cout << "dtype,case,elements,median_us,checksum\n";
    run_dtype<float>("float32");
    run_dtype<double>("float64");
    return 0;
}
