#include "rcc/operations.hpp"
#include "rcc/detail/elementwise_kernel.hpp"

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

template<class T>
inline void keep_memory_writes(const T* pointer) {
    asm volatile("" : : "r"(pointer) : "memory");
}

template<class Fn>
double median_us(Fn&& fn) {
    for (int i = 0; i < 5; ++i) {
        volatile auto sink = fn();
        (void)sink;
    }
    std::vector<double> samples;
    samples.reserve(15);
    for (int i = 0; i < 15; ++i) {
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
    const std::vector<std::size_t> shape{rows, columns};
    const std::size_t count = rows * columns;
    std::vector<T> values(count);
    for (std::size_t i = 0; i < count; ++i)
        values[i] = static_cast<T>(0.25 + (i % 1000) * 0.001);

    const rcc::Tensor<T> input(shape, values);

    // Public API: includes result allocation and normal unary dispatch.
    const double api = median_us([&] {
        auto result = rcc::sqrt(input);
        keep_memory_writes(result.data_ptr());
        return result.data_ptr()[count / 2];
    });

    // Matched control: same result allocation, then call the SIMD kernel.
    const double manual_simd = median_us([&] {
        rcc::Tensor<T> result(shape);
        rcc::detail::contiguous_sqrt_kernel<T>(
            count, input.data_ptr(), result.data_ptr()
        );
        keep_memory_writes(result.data_ptr());
        return result.data_ptr()[count / 2];
    });

    // Negative control: same allocation, generic scalar unary kernel.
    const double manual_generic = median_us([&] {
        rcc::Tensor<T> result(shape);
        rcc::detail::contiguous_unary_kernel<T>(
            count, input.data_ptr(), result.data_ptr(),
            [](T value) { return std::sqrt(value); }
        );
        keep_memory_writes(result.data_ptr());
        return result.data_ptr()[count / 2];
    });

    const auto checked = rcc::sqrt(input);
    for (std::size_t i = 0; i < count; ++i) {
        if (checked.data_ptr()[i] != std::sqrt(input.data_ptr()[i])) {
            std::cerr << "sqrt dispatch mismatch at element " << i << '\\n';
            std::exit(2);
        }
    }

    std::cout << (sizeof(T) == sizeof(float) ? "float32" : "float64")
              << ',' << rows << ',' << columns
              << ',' << std::fixed << std::setprecision(3)
              << api << ',' << manual_simd << ',' << manual_generic << '\\n';
}

int main() {
    std::cout << "dtype,rows,columns,api_us,manual_simd_us,manual_generic_us\\n";
    for (const auto shape : {
            std::pair<std::size_t, std::size_t>{128, 128},
            {512, 512},
            {1024, 1024}}) {
        run<float>(shape.first, shape.second);
        run<double>(shape.first, shape.second);
    }
}
