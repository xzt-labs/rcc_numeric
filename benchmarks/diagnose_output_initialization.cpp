#include "rcc/operations.hpp"
#include "rcc/detail/tensor_access.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template <typename Function>
double measure_median_us(Function&& function) {
    constexpr int warmups = 3;
    constexpr int repeats =  9;
    for (int i = 0; i < warmups; ++i) function();

    std::vector<double> samples;
    samples.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        function();
        const auto stop = Clock::now();
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
void run(const char* dtype, std::size_t rows, std::size_t columns) {
    const std::size_t count = rows * columns;
    rcc::Tensor<T> left({rows, columns});
    rcc::Tensor<T> right({columns});
    left.fill(static_cast<T>(1.25));
    right.fill(static_cast<T>(2.5));

    const auto& left_layout = rcc::detail::TensorAccess<T>::layout(left);
    const auto& right_layout = rcc::detail::TensorAccess<T>::layout(right);
    const auto plan = rcc::detail::IterationPlan<2>::make(
        {rows, columns},
        std::array<rcc::detail::IterationOperand, 2>{{
            {&left_layout, sizeof(T),
             rcc::detail::TensorAccess<T>::storage_size(left)},
            {&right_layout, sizeof(T),
             rcc::detail::TensorAccess<T>::storage_size(right)}
        }}
    );

    // Allocate output before timing the kernel-only path.
    std::vector<T> output(count);

    const double tensor_allocation = measure_median_us([&] {
        rcc::Tensor<T> temporary({rows, columns});
        volatile T first = temporary.data_ptr()[0];
        volatile T last = temporary.data_ptr()[count - 1];
        (void)first;
        (void)last;
    });

    const double vector_allocation = measure_median_us([&] {
        std::vector<T> temporary(count);
        volatile T first = temporary[0];
        volatile T last = temporary[count - 1];
        (void)first;
        (void)last;
    });

    const double raw_uninitialized_allocation = measure_median_us([&] {
        std::unique_ptr<T[]> temporary(new T[count]);
        (void)temporary;
    });

    const double kernel_only = measure_median_us([&] {
        rcc::detail::matrix_binary_kernel<T>(
            plan,
            rcc::detail::TensorAccess<T>::storage_data(left),
            rcc::detail::TensorAccess<T>::storage_data(right),
            output.data(),
            false,
            [](T a, T b) { return rcc::checked_add_value(a, b); }
        );
        volatile T first = output[0];
        volatile T last = output[count - 1];
        (void)first;
        (void)last;
    });

    const double full_operation = measure_median_us([&] {
        auto result = rcc::add(left, right);
        volatile T first = result.data_ptr()[0];
        volatile T last = result.data_ptr()[count - 1];
        (void)first;
        (void)last;
    });

    std::cout << dtype << ',' << count << ','
              << std::fixed << std::setprecision(2)
              << tensor_allocation << ','
              << vector_allocation << ','
              << raw_uninitialized_allocation << ','
              << kernel_only << ','
              << full_operation << '\n';
}

} // namespace

int main() {
    constexpr std::size_t rows = 16384;
    constexpr std::size_t columns = 256;
    std::cout << "dtype,elements,tensor_alloc_us,vector_alloc_us,"
                 "raw_uninitialized_alloc_us,preallocated_kernel_us,full_add_us\n";
    run<float>("float32", rows, columns);
    run<double>("float64", rows, columns);
    return 0;
}
