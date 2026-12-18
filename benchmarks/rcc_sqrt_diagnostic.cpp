#include "rcc/operations.hpp"
#include "rcc/detail/elementwise_kernel.hpp"
#include "rcc/detail/tensor_access.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;

// Prevent dead-store elimination without adding a runtime memory pass.
template<class T>
inline void keep_memory_writes(const T* pointer) {
    asm volatile("" : : "r"(pointer) : "memory");
}

template<class Fn>
double median_us(Fn&& fn) {
    for (int i = 0; i < 3; ++i) {
        volatile auto sink = fn();
        (void)sink;
    }
    std::vector<double> samples;
    samples.reserve(9);
    for (int i = 0; i < 9; ++i) {
        const auto begin = Clock::now();
        const auto value = fn();
        const auto end = Clock::now();
        volatile auto sink = value;
        (void)sink;
        samples.push_back(
            std::chrono::duration<double, std::micro>(end - begin).count()
        );
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template<class T>
void run(std::size_t rows, std::size_t columns) {
    const std::size_t count = rows * columns;
    std::vector<T> input(count);
    std::vector<T> output(count);
    for (std::size_t i = 0; i < count; ++i)
        input[i] = static_cast<T>(0.25 + (i % 1000) * 0.001);

    rcc::Tensor<T> matrix({rows, columns}, input);
    const auto transposed = matrix.transpose();

    const double allocation = median_us([&] {
        auto result = rcc::detail::TensorAccess<T>::make_fortran_contiguous(
            {columns, rows}
        );
        volatile T* data = rcc::detail::TensorAccess<T>::storage_data(result);
        return static_cast<T>(data[0] + data[result.size() - 1]);
    });

    const double direct_loop = median_us([&] {
        for (std::size_t i = 0; i < count; ++i)
            output[i] = std::sqrt(input[i]);
        keep_memory_writes(output.data());
        return output[count / 2];
    });

    const double shared_kernel = median_us([&] {
        rcc::detail::contiguous_unary_kernel<T>(
            count, input.data(), output.data(),
            [](T value) { return std::sqrt(value); }
        );
        keep_memory_writes(output.data());
        return output[count / 2];
    });

    const double simd_kernel = median_us([&] {
        rcc::detail::contiguous_sqrt_kernel<T>(
            count, input.data(), output.data()
        );
        keep_memory_writes(output.data());
        return output[count / 2];
    });

    const double rcc_total = median_us([&] {
        auto result = rcc::sqrt(transposed);
        keep_memory_writes(
            rcc::detail::TensorAccess<T>::storage_data(result)
        );
        return result.at({columns / 2, rows / 2});
    });

    // Validate every element outside the timed region.
    rcc::detail::contiguous_sqrt_kernel<T>(
        count, input.data(), output.data()
    );
    const auto checked = rcc::sqrt(transposed);
    for (std::size_t i = 0; i < count; ++i) {
        const T expected = std::sqrt(input[i]);
        if (output[i] != expected ||
            checked.at({i % columns, i / columns}) != expected) {
            std::cerr << "Mismatch in sqrt diagnostic at element " << i << '\n';
            std::exit(2);
        }
    }

    std::cout << (sizeof(T) == sizeof(float) ? "float32" : "float64")
              << ',' << rows << ',' << columns
              << ',' << std::fixed << std::setprecision(3)
              << allocation << ',' << direct_loop << ','
              << shared_kernel << ',' << simd_kernel << ','
              << rcc_total << '\n';
}

int main() {
    std::cout << "dtype,rows,columns,allocation_us,direct_loop_us,"
                 "shared_kernel_us,simd_kernel_us,rcc_total_us\n";
    for (const auto shape : {
            std::pair<std::size_t, std::size_t>{128, 128},
            {512, 512},
            {1024, 1024}}) {
        run<float>(shape.first, shape.second);
        run<double>(shape.first, shape.second);
    }
}
