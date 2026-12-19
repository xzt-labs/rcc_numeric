#include "rcc/linalg.hpp"
#include "matmul_strategy_model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <limits>
#if defined(RCC_BENCH_HASWELL) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
volatile std::uint64_t selector_sink = 0;

template <typename T>
rcc::Tensor<T> make_matrix(std::size_t rows, std::size_t cols,
                           std::size_t seed) {
    std::vector<T> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto value =
            static_cast<int>((i * 37 + seed * 19) % 101) - 50;
        values[i] = static_cast<T>(value) / static_cast<T>(101);
    }
    return rcc::Tensor<T>({rows, cols}, std::move(values));
}

// Direct transposed-RHS reference, using the same output allocation policy
// and ascending-p accumulation order as production.
template <typename T>
rcc::Tensor<T> direct_transposed(
    const rcc::Tensor<T>& left, const rcc::Tensor<T>& right
) {
    const std::size_t m = left.shape()[0];
    const std::size_t k = left.shape()[1];
    const std::size_t n = right.shape()[1];
    auto output = rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m, n});
    const T* a = left.data_ptr();
    const auto& right_layout = rcc::detail::TensorAccess<T>::layout(right);
    const T* b = rcc::detail::TensorAccess<T>::storage_data(right) +
        static_cast<std::size_t>(right_layout.offset());
    T* c = output.data_ptr();
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            T accumulator = T{0};
            for (std::size_t p = 0; p < k; ++p) {
                accumulator = rcc::checked_add_value(
                    accumulator,
                    rcc::checked_multiply_value(a[i * k + p], b[j * k + p])
                );
            }
            c[i * n + j] = accumulator;
        }
    }
    return output;
}

// Row-blocked transposed-RHS candidate. Each RHS value is loaded once and
// reused across Rows output rows. Every output still accumulates p in
// ascending order. Only a fixed-size stack accumulator array is used.
template <typename T, std::size_t Rows>
rcc::Tensor<T> row_blocked_transposed(
    const rcc::Tensor<T>& left, const rcc::Tensor<T>& right
) {
    const std::size_t m = left.shape()[0];
    const std::size_t k = left.shape()[1];
    const std::size_t n = right.shape()[1];
    auto output = rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m, n});
    const T* a = left.data_ptr();
    const auto& right_layout = rcc::detail::TensorAccess<T>::layout(right);
    const T* b = rcc::detail::TensorAccess<T>::storage_data(right) +
        static_cast<std::size_t>(right_layout.offset());
    T* c = output.data_ptr();

    for (std::size_t i0 = 0; i0 < m; i0 += Rows) {
        const std::size_t active = std::min(Rows, m - i0);
        for (std::size_t j = 0; j < n; ++j) {
            std::array<T, Rows> accumulators{};
            for (std::size_t p = 0; p < k; ++p) {
                const T rhs_value = b[j * k + p];
                for (std::size_t r = 0; r < active; ++r) {
                    const T lhs_value = a[(i0 + r) * k + p];
                    accumulators[r] = rcc::checked_add_value(
                        accumulators[r],
                        rcc::checked_multiply_value(lhs_value, rhs_value)
                    );
                }
            }
            for (std::size_t r = 0; r < active; ++r)
                c[(i0 + r) * n + j] = accumulators[r];
        }
    }
    return output;
}


// Unified rows8 candidate: named scalar accumulators in full tiles, with a scalar tail.
template <typename T>
rcc::Tensor<T> row_blocked_register_transposed(
    const rcc::Tensor<T>& left, const rcc::Tensor<T>& right
) {
    const std::size_t m = left.shape()[0];
    const std::size_t k = left.shape()[1];
    const std::size_t n = right.shape()[1];
    auto output =
        rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m, n});
    const T* a = left.data_ptr();
    const auto& layout = rcc::detail::TensorAccess<T>::layout(right);
    const T* b = rcc::detail::TensorAccess<T>::storage_data(right) +
        static_cast<std::size_t>(layout.offset());
    T* c = output.data_ptr();

    std::size_t i0 = 0;
    for (; m - i0 >= 8; i0 += 8) {
        for (std::size_t j = 0; j < n; ++j) {
            T x0{}, x1{}, x2{}, x3{}, x4{}, x5{}, x6{}, x7{};
            const T* a0 = a + (i0 + 0) * k;
            const T* a1 = a + (i0 + 1) * k;
            const T* a2 = a + (i0 + 2) * k;
            const T* a3 = a + (i0 + 3) * k;
            const T* a4 = a + (i0 + 4) * k;
            const T* a5 = a + (i0 + 5) * k;
            const T* a6 = a + (i0 + 6) * k;
            const T* a7 = a + (i0 + 7) * k;
            const T* rhs = b + j * k;

            for (std::size_t p = 0; p < k; ++p) {
                const T value = *rhs;
                x0 = rcc::checked_add_value(
                    x0, rcc::checked_multiply_value(*a0, value));
                x1 = rcc::checked_add_value(
                    x1, rcc::checked_multiply_value(*a1, value));
                x2 = rcc::checked_add_value(
                    x2, rcc::checked_multiply_value(*a2, value));
                x3 = rcc::checked_add_value(
                    x3, rcc::checked_multiply_value(*a3, value));
                x4 = rcc::checked_add_value(
                    x4, rcc::checked_multiply_value(*a4, value));
                x5 = rcc::checked_add_value(
                    x5, rcc::checked_multiply_value(*a5, value));
                x6 = rcc::checked_add_value(
                    x6, rcc::checked_multiply_value(*a6, value));
                x7 = rcc::checked_add_value(
                    x7, rcc::checked_multiply_value(*a7, value));

                ++a0; ++a1; ++a2; ++a3;
                ++a4; ++a5; ++a6; ++a7;
                ++rhs;
            }

            c[(i0 + 0) * n + j] = x0;
            c[(i0 + 1) * n + j] = x1;
            c[(i0 + 2) * n + j] = x2;
            c[(i0 + 3) * n + j] = x3;
            c[(i0 + 4) * n + j] = x4;
            c[(i0 + 5) * n + j] = x5;
            c[(i0 + 6) * n + j] = x6;
            c[(i0 + 7) * n + j] = x7;
        }
    }

    // Keep the full-tile loop branch-free; handle remaining rows in a scalar tail.
    for (std::size_t i = i0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            T accumulator{};
            const T* lhs = a + i * k;
            const T* rhs = b + j * k;
            for (std::size_t p = 0; p < k; ++p) {
                accumulator = rcc::checked_add_value(
                    accumulator,
                    rcc::checked_multiply_value(lhs[p], rhs[p]));
            }
            c[i * n + j] = accumulator;
        }
    }
    return output;
}


#if defined(RCC_BENCH_HASWELL) && defined(__AVX2__) && defined(__FMA__)
template <typename T>
rcc::Tensor<T> haswell_avx2_fma_transposed(
    const rcc::Tensor<T>& left, const rcc::Tensor<T>& right
) {
    const std::size_t m = left.shape()[0], k = left.shape()[1];
    const std::size_t n = right.shape()[1];
    auto output = rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m, n});
    const T* a = left.data_ptr();
    const auto& layout = rcc::detail::TensorAccess<T>::layout(right);
    const T* b = rcc::detail::TensorAccess<T>::storage_data(right) +
        static_cast<std::size_t>(layout.offset());
    T* c = output.data_ptr();
    for (std::size_t i = 0; i < m; ++i) {
        const T* lhs = a + i * k;
        for (std::size_t j = 0; j < n; ++j) {
            const T* rhs = b + j * k;
            T total{};
            std::size_t p = 0;
            if constexpr (std::is_same_v<T, float>) {
                __m256 acc = _mm256_setzero_ps();
                for (; k - p >= 8; p += 8)
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + p),
                                          _mm256_loadu_ps(rhs + p), acc);
                alignas(32) float lanes[8];
                _mm256_store_ps(lanes, acc);
                for (float lane : lanes) total += lane;
            } else {
                __m256d acc = _mm256_setzero_pd();
                for (; k - p >= 4; p += 4)
                    acc = _mm256_fmadd_pd(_mm256_loadu_pd(lhs + p),
                                          _mm256_loadu_pd(rhs + p), acc);
                alignas(32) double lanes[4];
                _mm256_store_pd(lanes, acc);
                for (double lane : lanes) total += lane;
            }
            for (; p < k; ++p) total += lhs[p] * rhs[p];
            c[i * n + j] = total;
        }
    }
    return output;
}
#endif

template <typename T>
bool same_value(T lhs, T rhs) {
    if (std::isnan(lhs) || std::isnan(rhs))
        return std::isnan(lhs) && std::isnan(rhs);
    if (std::isinf(lhs) || std::isinf(rhs))
        return std::isinf(lhs) && std::isinf(rhs) &&
               std::signbit(lhs) == std::signbit(rhs);
    if (lhs != rhs)
        return false;
    // Signed zero is observable under IEEE-754 and must not be hidden.
    return lhs != T{0} || std::signbit(lhs) == std::signbit(rhs);
}

template <typename T>
double max_error(const rcc::Tensor<T>& lhs, const rcc::Tensor<T>& rhs) {
    if (lhs.size() != rhs.size())
        return std::numeric_limits<double>::infinity();
    double result = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const T a = lhs.data_ptr()[i];
        const T b = rhs.data_ptr()[i];
        if (!same_value(a, b))
            return std::numeric_limits<double>::infinity();
        if (std::isfinite(a))
            result = std::max(result, std::abs(
                static_cast<double>(a) - static_cast<double>(b)));
    }
    return result;
}

template <typename T>
T edge_value(std::size_t index, unsigned pattern) {
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T denorm = std::numeric_limits<T>::denorm_min();
    const T maximum = std::numeric_limits<T>::max();
    const T minimum = std::numeric_limits<T>::min();
    const T epsilon = std::numeric_limits<T>::epsilon();
    if (pattern == 0) {
        const T values[] = {
            T{0}, -T{0}, denorm, -denorm, minimum, -minimum,
            epsilon, -epsilon, T{1}, T{-1}, T{0.5}, T{-0.5}
        };
        return values[index % (sizeof(values) / sizeof(values[0]))];
    }
    if (pattern == 1) {
        const T values[] = {
            maximum, -maximum, maximum / T{4}, -maximum / T{4},
            T{2}, T{-2}, T{0.25}, T{-0.25}
        };
        return values[index % (sizeof(values) / sizeof(values[0]))];
    }
    const T values[] = {
        T{0}, -T{0}, inf, -inf, nan, T{1}, T{-1}, denorm, -denorm
    };
    return values[index % (sizeof(values) / sizeof(values[0]))];
}

template <typename T>
void validate_edge_case(std::size_t m, std::size_t k, std::size_t n,
                        unsigned pattern) {
    std::vector<T> left_values(m * k);
    std::vector<T> rhs_values(n * k);
    for (std::size_t i = 0; i < left_values.size(); ++i)
        left_values[i] = edge_value<T>(i + pattern, pattern);
    for (std::size_t i = 0; i < rhs_values.size(); ++i)
        rhs_values[i] = edge_value<T>(i * 3 + 1 + pattern, pattern);
    const rcc::Tensor<T> left({m, k}, std::move(left_values));
    const rcc::Tensor<T> rhs_storage({n, k}, std::move(rhs_values));
    const auto right = rhs_storage.transpose();
    const auto reference = rcc::matmul(left, right);
    const auto check = [&](const char* name, const rcc::Tensor<T>& candidate) {
        if (max_error(reference, candidate) != 0.0)
            throw std::runtime_error(std::string("numerical edge mismatch: ") + name);
    };
    check("direct", direct_transposed(left, right));
    check("rows2", row_blocked_transposed<T, 2>(left, right));
    check("rows4", row_blocked_transposed<T, 4>(left, right));
    check("rows6", row_blocked_transposed<T, 6>(left, right));
    check("rows8_split_tail", row_blocked_transposed<T, 8>(left, right));
    check("rows8_register", row_blocked_register_transposed(left, right));
}

template <typename T>
void validate_numerical_edges() {
    constexpr std::array<std::array<std::size_t, 3>, 6> shapes{{
        {{1, 1, 1}}, {{7, 9, 5}}, {{9, 3, 11}},
        {{15, 17, 7}}, {{17, 33, 9}}, {{33, 5, 17}}
    }};
    for (unsigned pattern = 0; pattern < 3; ++pattern)
        for (const auto& shape : shapes)
            validate_edge_case<T>(shape[0], shape[1], shape[2], pattern);
}

template <typename Function>
double time_once(Function&& function) {
    const auto start = Clock::now();
    auto output = function();
    const auto stop = Clock::now();
    // Consume one value outside the measured interval.
    if (output.size() != 0)
        selector_sink += static_cast<std::uint64_t>(
            std::abs(static_cast<double>(output.data_ptr()[0])) * 1000000.0);
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return values.size() % 2 ? values[middle]
        : (values[middle - 1] + values[middle]) / 2.0;
}

template <typename T>
void run_case(std::size_t m, std::size_t k, std::size_t n) {
    const auto left = make_matrix<T>(m, k, 1);
    const auto rhs_storage = make_matrix<T>(n, k, 2);
    const auto right = rhs_storage.transpose();
    const auto reference = rcc::matmul(left, right);

    const auto reported_selection = rcc_bench::select_transposed_rhs_strategy(
        m, n, k, sizeof(T));
    auto direct = [&] { return direct_transposed(left, right); };
    auto rows2 = [&] { return row_blocked_transposed<T, 2>(left, right); };
    auto rows4 = [&] { return row_blocked_transposed<T, 4>(left, right); };
    auto rows6 = [&] { return row_blocked_transposed<T, 6>(left, right); };
    auto rows8_split_tail = [&] { return row_blocked_transposed<T, 8>(left, right); };
    auto rows8_register = [&] { return row_blocked_register_transposed(left, right); };
    auto selected = [&]() {
        // Recompute exactly once per operation. This puts selector overhead
        // inside the end-to-end measurement but never inside the kernel loops.
        const auto selection = rcc_bench::select_transposed_rhs_strategy(
            m, n, k, sizeof(T));
        switch (selection.strategy) {
        case rcc_bench::TransposedRhsStrategy::rows2: return rows2();
        case rcc_bench::TransposedRhsStrategy::rows4: return rows4();
        case rcc_bench::TransposedRhsStrategy::rows6: return rows6();
        case rcc_bench::TransposedRhsStrategy::rows8: return rows8_split_tail();
        default: return direct();
        }
    };

    constexpr int warmups = 2;
    constexpr int rounds = 9;
    constexpr int repetitions = 7;
    for (int i = 0; i < warmups; ++i) {
        (void)rcc::matmul(left, right);
        (void)direct();
        (void)rows2();
        (void)rows4();
        (void)rows6();
        (void)rows8_split_tail();
        (void)rows8_register();
        (void)selected();
    }

    std::vector<double> production_times, direct_times;
    std::vector<double> r2_times, r4_times, r6_times, split_tail_times, register_times, selected_times;
    std::vector<double> paired_split_tail_times, paired_register_times;
    for (int round = 0; round < rounds; ++round) {
        for (int rep = 0; rep < repetitions; ++rep) {
            switch ((round + rep) % 8) {
            case 0: production_times.push_back(time_once([&] { return rcc::matmul(left, right); })); direct_times.push_back(time_once(direct)); break;
            case 1: direct_times.push_back(time_once(direct)); r2_times.push_back(time_once(rows2)); break;
            case 2: r2_times.push_back(time_once(rows2)); r4_times.push_back(time_once(rows4)); break;
            case 3: r4_times.push_back(time_once(rows4)); r6_times.push_back(time_once(rows6)); break;
            case 4: r6_times.push_back(time_once(rows6)); split_tail_times.push_back(time_once(rows8_split_tail)); break;
            case 5: split_tail_times.push_back(time_once(rows8_split_tail)); register_times.push_back(time_once(rows8_register)); break;
            case 6: register_times.push_back(time_once(rows8_register)); selected_times.push_back(time_once(selected)); break;
            default: selected_times.push_back(time_once(selected)); production_times.push_back(time_once([&] { return rcc::matmul(left, right); })); break;
            }
        }
    }

    const auto result2 = rows2();
    const auto result4 = rows4();
    const auto result6 = rows6();
    // Dedicated paired comparison: same inputs and allocation policy, with order alternated.
    // Keep these samples separate from the broad candidate sweep.
    for (int round = 0; round < 5; ++round) {
        for (int rep = 0; rep < 9; ++rep) {
            if ((round + rep) % 2 == 0) {
                paired_split_tail_times.push_back(time_once(rows8_split_tail));
                paired_register_times.push_back(time_once(rows8_register));
            } else {
                paired_register_times.push_back(time_once(rows8_register));
                paired_split_tail_times.push_back(time_once(rows8_split_tail));
            }
        }
    }

    const auto result8 = rows8_split_tail();
    const auto register_result = rows8_register();
    const auto selected_result = selected();
    const double direct_error = max_error(reference, direct());
    const double error2 = max_error(reference, result2);
    const double error4 = max_error(reference, result4);
    const double error6 = max_error(reference, result6);
    const double error8 = max_error(reference, result8);
    const double register_error = max_error(reference, register_result);
    const double selected_error = max_error(reference, selected_result);
    if (direct_error != 0.0 || error2 != 0.0 || error4 != 0.0 || error6 != 0.0 ||
        error8 != 0.0 || register_error != 0.0 || selected_error != 0.0)
        throw std::runtime_error("strategy candidate changed a matmul result");

    const double production_us = median(production_times);
    const double direct_us = median(direct_times);
    const double r2_us = median(r2_times);
    const double r4_us = median(r4_times);
    const double r6_us = median(r6_times);
    const double split_tail_us = median(split_tail_times);
    const double paired_split_tail_us = median(paired_split_tail_times);
    const double paired_register_us = median(paired_register_times);
    const double register_us = median(register_times);
    const double selected_us = median(selected_times);
    const char* strategy =
        reported_selection.strategy == rcc_bench::TransposedRhsStrategy::rows2 ? "rows2" :
        reported_selection.strategy == rcc_bench::TransposedRhsStrategy::rows4 ? "rows4" :
        reported_selection.strategy == rcc_bench::TransposedRhsStrategy::rows6 ? "rows6" :
        reported_selection.strategy == rcc_bench::TransposedRhsStrategy::rows8 ? "rows8" :
        "direct";

    std::cout << std::setprecision(9)
        << "{\"dtype\":\"" << (sizeof(T) == 4 ? "float32" : "float64")
        << "\",\"m\":" << m << ",\"k\":" << k << ",\"n\":" << n
        << ",\"model_strategy\":\"" << strategy << "\""
        << ",\"production_us\":" << production_us
        << ",\"direct_us\":" << direct_us
        << ",\"rows2_us\":" << r2_us
        << ",\"rows4_us\":" << r4_us
        << ",\"rows6_us\":" << r6_us
        << ",\"rows8_split_tail_us\":" << split_tail_us
        << ",\"paired_rows8_split_tail_us\":" << paired_split_tail_us
        << ",\"paired_rows8_register_us\":" << paired_register_us
        << ",\"paired_register_over_split_tail\":" << paired_register_us / paired_split_tail_us
        << ",\"rows8_register_us\":" << register_us
        << ",\"selected_us\":" << selected_us
        << ",\"selected_over_production\":" << selected_us / production_us
        << ",\"direct_error\":" << direct_error
        << ",\"error_rows2\":" << error2
        << ",\"error_rows4\":" << error4
        << ",\"error_rows6\":" << error6
        << ",\"error_rows8\":" << error8
        << ",\"error_rows8_register\":" << register_error
        << ",\"selected_error\":" << selected_error << "}\n";
}


template <typename T>
void run_large_case(std::size_t m, std::size_t k, std::size_t n) {
    const auto left = make_matrix<T>(m, k, 11);
    const auto rhs_storage = make_matrix<T>(n, k, 17);
    const auto right = rhs_storage.transpose();
    const auto reference = rcc::matmul(left, right);

    auto production = [&] { return rcc::matmul(left, right); };
    auto split_tail = [&] { return row_blocked_transposed<T, 8>(left, right); };
    auto register_blocked = [&] { return row_blocked_register_transposed(left, right); };

    // One warmup per implementation; the three measured rounds rotate order.
    (void)production();
    (void)split_tail();
    (void)register_blocked();

    std::vector<double> production_times, split_times, register_times;
    for (int round = 0; round < 3; ++round) {
        switch (round % 3) {
        case 0:
            production_times.push_back(time_once(production));
            split_times.push_back(time_once(split_tail));
            register_times.push_back(time_once(register_blocked));
            break;
        case 1:
            split_times.push_back(time_once(split_tail));
            register_times.push_back(time_once(register_blocked));
            production_times.push_back(time_once(production));
            break;
        default:
            register_times.push_back(time_once(register_blocked));
            production_times.push_back(time_once(production));
            split_times.push_back(time_once(split_tail));
            break;
        }
    }

    const auto split_result = split_tail();
    const auto register_result = register_blocked();
    const double split_error = max_error(reference, split_result);
    const double register_error = max_error(reference, register_result);
    if (split_error != 0.0 || register_error != 0.0)
        throw std::runtime_error("large-shape candidate changed a matmul result");

    const double production_us = median(production_times);
    const double split_us = median(split_times);
    const double register_us = median(register_times);
    std::cout << std::setprecision(9)
        << "{\"mode\":\"large\",\"dtype\":\""
        << (sizeof(T) == 4 ? "float32" : "float64")
        << "\",\"m\":" << m << ",\"k\":" << k << ",\"n\":" << n
        << ",\"samples_per_strategy\":3"
        << ",\"production_us\":" << production_us
        << ",\"rows8_split_tail_us\":" << split_us
        << ",\"rows8_register_us\":" << register_us
        << ",\"register_over_split_tail\":" << register_us / split_us
        << ",\"register_over_production\":" << register_us / production_us
        << ",\"error_rows8_split_tail\":" << split_error
        << ",\"error_rows8_register\":" << register_error << "}\n";
}

void run_large_suite() {
    std::cout << "Large-shape focused comparison: production vs rows8_split_tail vs "
                 "rows8_register; 3 samples per strategy, rotating order; "
                 "timing includes output allocation.\n";
    constexpr std::array<std::array<std::size_t, 3>, 4> shapes{{
        {{384, 256, 384}},
        {{512, 384, 512}},
        {{768, 512, 768}},
        {{1024, 768, 1024}}
    }};
    for (const auto& shape : shapes) {
        run_large_case<float>(shape[0], shape[1], shape[2]);
        run_large_case<double>(shape[0], shape[1], shape[2]);
    }
}

void measure_selector_cost() {
    constexpr std::size_t iterations = 4000000;
    std::uint64_t local_sink = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        const std::size_t m = 48 + (i & 127);
        const std::size_t n = 40 + (i & 63);
        const std::size_t k = 64 + (i & 31);
        const auto result =
            rcc_bench::select_transposed_rhs_strategy(m, n, k, sizeof(double));
        local_sink += static_cast<std::uint64_t>(result.estimated_cost_units & 1U);
    }
    const auto stop = Clock::now();
    selector_sink = local_sink;
    const double ns_per_call =
        std::chrono::duration<double, std::nano>(stop - start).count() /
        static_cast<double>(iterations);
    std::cout << std::setprecision(6)
              << "{\"selector_iterations\":" << iterations
              << ",\"selector_ns_per_call\":" << ns_per_call
              << ",\"selector_allocations\":0,\"selector_heap_bytes\":0}\n";
}



template <typename T>
int run_numpy_compatible_case(std::size_t m, std::size_t k, std::size_t n,
                              const std::string& output_path, bool avx2) {
    const auto left = make_matrix<T>(m, k, 11);
    const auto rhs_storage = make_matrix<T>(n, k, 17);
    const auto right = rhs_storage.transpose();
    auto scalar_kernel = [&] { return row_blocked_register_transposed(left, right); };
#if defined(RCC_BENCH_HASWELL) && defined(__AVX2__) && defined(__FMA__)
    auto vector_kernel = [&] { return haswell_avx2_fma_transposed(left, right); };
    if (avx2) {
        (void)vector_kernel();
        const double elapsed_us = time_once(vector_kernel);
        auto output = vector_kernel();
        std::ofstream file(output_path, std::ios::binary | std::ios::trunc);
        if (!file) throw std::runtime_error("cannot open RCC output file");
        file.write(reinterpret_cast<const char*>(output.data_ptr()),
                   static_cast<std::streamsize>(output.size() * sizeof(T)));
        if (!file) throw std::runtime_error("cannot write RCC output file");
        std::cout << std::setprecision(12)
                  << "{\"dtype\":\"" << (sizeof(T) == 4 ? "float32" : "float64")
                  << "\",\"m\":" << m << ",\"k\":" << k << ",\"n\":" << n
                  << ",\"kernel\":\"haswell_avx2_fma\",\"elapsed_us\":" << elapsed_us
                  << ",\"output_allocation_timed\":true}\n";
        return 0;
    }
#else
    if (avx2) throw std::runtime_error("AVX2/FMA kernel not compiled into this binary");
#endif
    (void)scalar_kernel();
    const double elapsed_us = time_once(scalar_kernel);
    auto output = scalar_kernel();
    std::ofstream file(output_path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("cannot open RCC output file");
    file.write(reinterpret_cast<const char*>(output.data_ptr()),
               static_cast<std::streamsize>(output.size() * sizeof(T)));
    if (!file) throw std::runtime_error("cannot write RCC output file");
    std::cout << std::setprecision(12)
              << "{\"dtype\":\"" << (sizeof(T) == 4 ? "float32" : "float64")
              << "\",\"m\":" << m << ",\"k\":" << k << ",\"n\":" << n
              << ",\"kernel\":\"rows8_register\",\"elapsed_us\":" << elapsed_us
              << ",\"output_allocation_timed\":true}\n";
    return 0;
}

int run_numpy_compatible(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: benchmark_matmul_strategy_selector "
                     "--numpy-compatible[-avx2] f32|f64 M K N output.bin\n";
        return 2;
    }
    const bool avx2 = std::string(argv[1]) == "--numpy-compatible-avx2";
    const std::string dtype = argv[2];
    const auto m = static_cast<std::size_t>(std::stoull(argv[3]));
    const auto k = static_cast<std::size_t>(std::stoull(argv[4]));
    const auto n = static_cast<std::size_t>(std::stoull(argv[5]));
    if (dtype == "f32")
        return run_numpy_compatible_case<float>(m, k, n, argv[6], avx2);
    if (dtype == "f64")
        return run_numpy_compatible_case<double>(m, k, n, argv[6], avx2);
    std::cerr << "dtype must be f32 or f64\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && (std::string(argv[1]) == "--numpy-compatible" ||
                      std::string(argv[1]) == "--numpy-compatible-avx2"))
        return run_numpy_compatible(argc, argv);
    const bool large_only = argc == 2 && std::string(argv[1]) == "--large-only";
    if (argc > 2 || (argc == 2 && !large_only)) {
        std::cerr << "usage: benchmark_matmul_strategy_selector [--large-only] | --numpy-compatible f32|f64 M K N output.bin\n";
        return 2;
    }
    static_assert(noexcept(rcc_bench::select_transposed_rhs_strategy(
        1, 1, 1, sizeof(float))));
    std::cout << "RCC simulated matmul strategy selector; timing includes output allocation; "
                 "no packing or auxiliary buffers\n";
    measure_selector_cost();
    validate_numerical_edges<float>();
    validate_numerical_edges<double>();
    std::cout << "numerical_edge_cases=18_per_dtype; total=36; comparison=IEEE-aware_exact\\n";
    if (large_only) {
        run_large_suite();
        std::cout << "sink=" << selector_sink << '\n';
        return 0;
    }
    for (const auto& shape : {std::array<std::size_t, 3>{48, 64, 40},
                              std::array<std::size_t, 3>{96, 96, 80},
                              std::array<std::size_t, 3>{160, 160, 128},
                              std::array<std::size_t, 3>{256, 256, 192},
                              std::array<std::size_t, 3>{7, 9, 5},
                              std::array<std::size_t, 3>{13, 17, 11},
                              std::array<std::size_t, 3>{31, 37, 29},
                              std::array<std::size_t, 3>{65, 67, 63},
                              std::array<std::size_t, 3>{128, 96, 80},
                              // Held-out irregular shapes for validation, not model fitting.
                              std::array<std::size_t, 3>{23, 31, 19},
                              std::array<std::size_t, 3>{47, 29, 37},
                              std::array<std::size_t, 3>{73, 41, 53},
                              std::array<std::size_t, 3>{127, 65, 97}}) {
        run_case<float>(shape[0], shape[1], shape[2]);
        run_case<double>(shape[0], shape[1], shape[2]);
    }
    std::cout << "sink=" << selector_sink << '\n';
}
