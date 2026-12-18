#include "rcc/operations.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename T, typename Fn>
double median_us(Fn&& fn) {
    for (int i = 0; i < 1; ++i) {
        auto out = fn();
        volatile double sink = static_cast<double>(out.at({out.size() / 2}));
        (void)sink;
    }

    std::vector<double> samples;
    samples.reserve(5);
    for (int i = 0; i < 5; ++i) {
        const auto start = Clock::now();
        auto out = fn();
        volatile double sink = static_cast<double>(out.at({out.size() / 2}));
        (void)sink;
        const auto stop = Clock::now();
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
void run_dtype(const char* dtype, std::size_t n) {
    rcc::Tensor<T> a({n});
    rcc::Tensor<T> b({n});
    a.fill(static_cast<T>(1.25));
    b.fill(static_cast<T>(2.5));

    const auto emit = [&](const char* op, double us) {
        std::cout << dtype << ',' << n << ',' << op << ','
                  << std::setprecision(12) << us << '\n';
    };

    emit("add", median_us<T>([&] { return rcc::add(a, b); }));
    emit("multiply_scalar", median_us<T>([&] { return rcc::multiply(a, static_cast<T>(2)); }));
    emit("sqrt", median_us<T>([&] { return rcc::sqrt(a); }));
}

int main() {
    std::cout << "dtype,n,operation,median_us\n";
    for (const std::size_t n : {std::size_t{1024}, std::size_t{16384},
                                std::size_t{65536}, std::size_t{262144}}) {
        run_dtype<float>("float32", n);
        run_dtype<double>("float64", n);
    }
    return 0;
}
