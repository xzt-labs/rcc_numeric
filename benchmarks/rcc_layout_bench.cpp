#include "rcc/operations.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename Fn>
double median_us(Fn&& fn) {
    for (int i = 0; i < 2; ++i) {
        auto out = fn();
        volatile double sink = static_cast<double>(
            out.at({out.shape()[0] / 2, out.shape()[1] / 2})
        );
        (void)sink;
    }

    std::vector<double> samples;
    samples.reserve(7);
    for (int i = 0; i < 7; ++i) {
        const auto start = Clock::now();
        auto out = fn();
        const auto stop = Clock::now();
        volatile double sink = static_cast<double>(
            out.at({out.shape()[0] / 2, out.shape()[1] / 2})
        );
        (void)sink;
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
void run_dtype(const char* dtype, std::size_t m, std::size_t n) {
    rcc::Tensor<T> matrix({m, n});
    rcc::Tensor<T> row({n});
    rcc::Tensor<T> column({m, 1});
    rcc::Tensor<T> row_matrix({1, n});
    matrix.fill(static_cast<T>(1.25));
    row.fill(static_cast<T>(2.5));
    column.fill(static_cast<T>(1.25));
    row_matrix.fill(static_cast<T>(2.5));

    const auto emit = [&](const char* operation, double us) {
        std::cout << dtype << ',' << m << ',' << n << ','
                  << operation << ',' << std::setprecision(12) << us << '\n';
    };

    emit("add_row_broadcast",
         median_us([&] { return rcc::add(matrix, row); }));
    emit("add_outer_broadcast",
         median_us([&] { return rcc::add(column, row_matrix); }));
    emit("sqrt_transpose",
         median_us([&] { return rcc::sqrt(matrix.transpose()); }));
    emit("multiply_scalar",
         median_us([&] { return rcc::multiply(matrix, static_cast<T>(2)); }));
}

int main() {
    std::cout << "dtype,m,n,operation,median_us\n";
    for (const auto shape : {std::pair<std::size_t, std::size_t>{128, 128},
                             {512, 512}}) {
        run_dtype<float>("float32", shape.first, shape.second);
        run_dtype<double>("float64", shape.first, shape.second);
    }
    return 0;
}
