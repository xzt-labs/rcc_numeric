#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
volatile double sink = 0.0;

template <typename T>
using Kernel = void (*)(const T*, const T*, T*, std::size_t, std::size_t, std::size_t);

template <typename T>
void baseline_ikj(const T* a, const T* b, T* c,
                  std::size_t m, std::size_t k, std::size_t n) {
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t p = 0; p < k; ++p) {
            const T av = a[i * k + p];
            for (std::size_t j = 0; j < n; ++j)
                c[i * n + j] += av * b[p * n + j];
        }
}

// MR is varied to expose the trade-off between B-vector reuse and register pressure.
template <std::size_t MR>
void microkernel_f32(const float* a, const float* b, float* c,
                     std::size_t m, std::size_t k, std::size_t n) {
    constexpr std::size_t NR = 8;
    for (std::size_t i = 0; i + MR <= m; i += MR) {
        for (std::size_t j = 0; j + NR <= n; j += NR) {
            __m256 acc[MR];
            for (auto& value : acc) value = _mm256_setzero_ps();
            for (std::size_t p = 0; p < k; ++p) {
                const __m256 bv = _mm256_loadu_ps(b + p * n + j);
                for (std::size_t r = 0; r < MR; ++r) {
                    const __m256 av = _mm256_set1_ps(a[(i + r) * k + p]);
                    acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
                }
            }
            for (std::size_t r = 0; r < MR; ++r)
                _mm256_storeu_ps(c + (i + r) * n + j, acc[r]);
        }
    }
    const std::size_t covered_m = m - (m % MR);
    const std::size_t covered_n = n - (n % NR);
    // Right-edge columns for rows handled by the SIMD kernel.
    for (std::size_t r = 0; r < covered_m; ++r)
        for (std::size_t col = covered_n; col < n; ++col) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p)
                sum += a[r * k + p] * b[p * n + col];
            c[r * n + col] = sum;
        }
    // Bottom-edge rows, including all columns.
    for (std::size_t r = covered_m; r < m; ++r)
        for (std::size_t col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p)
                sum += a[r * k + p] * b[p * n + col];
            c[r * n + col] = sum;
        }
}

template <std::size_t MR>
void microkernel_f64(const double* a, const double* b, double* c,
                     std::size_t m, std::size_t k, std::size_t n) {
    constexpr std::size_t NR = 4;
    for (std::size_t i = 0; i + MR <= m; i += MR) {
        for (std::size_t j = 0; j + NR <= n; j += NR) {
            __m256d acc[MR];
            for (auto& value : acc) value = _mm256_setzero_pd();
            for (std::size_t p = 0; p < k; ++p) {
                const __m256d bv = _mm256_loadu_pd(b + p * n + j);
                for (std::size_t r = 0; r < MR; ++r) {
                    const __m256d av = _mm256_set1_pd(a[(i + r) * k + p]);
                    acc[r] = _mm256_fmadd_pd(av, bv, acc[r]);
                }
            }
            for (std::size_t r = 0; r < MR; ++r)
                _mm256_storeu_pd(c + (i + r) * n + j, acc[r]);
        }
    }
    const std::size_t covered_m = m - (m % MR);
    const std::size_t covered_n = n - (n % NR);
    // Right-edge columns for rows handled by the SIMD kernel.
    for (std::size_t r = 0; r < covered_m; ++r)
        for (std::size_t col = covered_n; col < n; ++col) {
            double sum = 0.0;
            for (std::size_t p = 0; p < k; ++p)
                sum += a[r * k + p] * b[p * n + col];
            c[r * n + col] = sum;
        }
    // Bottom-edge rows, including all columns.
    for (std::size_t r = covered_m; r < m; ++r)
        for (std::size_t col = 0; col < n; ++col) {
            double sum = 0.0;
            for (std::size_t p = 0; p < k; ++p)
                sum += a[r * k + p] * b[p * n + col];
            c[r * n + col] = sum;
        }
}

template <typename T>
double checksum(const std::vector<T>& values) {
    double result = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i)
        result += static_cast<double>(values[i]) * (1.0 + (i % 17) / 17.0);
    return result;
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
bool run_typed_case(std::size_t m, std::size_t k, std::size_t n, const char* type,
                    const std::vector<T>& a, const std::vector<T>& b,
                    std::array<std::vector<T>, 4>& outputs,
                    const std::array<Kernel<T>, 4>& kernels);

template <typename T>
bool run_case(std::size_t m, std::size_t k, std::size_t n, const char* type) {
    std::vector<T> a(m * k), b(k * n);
    std::array<std::vector<T>, 4> outputs = {
        std::vector<T>(m * n), std::vector<T>(m * n),
        std::vector<T>(m * n), std::vector<T>(m * n)
    };
    for (std::size_t x = 0; x < a.size(); ++x)
        a[x] = static_cast<T>((static_cast<int>(x % 31) - 15) / 16.0);
    for (std::size_t x = 0; x < b.size(); ++x)
        b[x] = static_cast<T>((static_cast<int>(x % 29) - 14) / 15.0);

    // Select only the matching typed kernels; no type-punning calls are executed.
    if constexpr (std::is_same<T, float>::value) {
        const std::array<Kernel<T>, 4> typed = {
            &baseline_ikj<T>, &microkernel_f32<4>, &microkernel_f32<6>, &microkernel_f32<8>
        };
        return run_typed_case(m, k, n, type, a, b, outputs, typed);
    } else {
        const std::array<Kernel<T>, 4> typed = {
            &baseline_ikj<T>, &microkernel_f64<4>, &microkernel_f64<6>, &microkernel_f64<8>
        };
        return run_typed_case(m, k, n, type, a, b, outputs, typed);
    }
}

template <typename T>
void run_typed_case(std::size_t m, std::size_t k, std::size_t n, const char* type,
                    const std::vector<T>& a, const std::vector<T>& b,
                    std::array<std::vector<T>, 4>& outputs,
                    const std::array<Kernel<T>, 4>& kernels) {
    constexpr int rounds = 7;
    std::array<std::vector<double>, 4> samples;
    for (std::size_t variant = 0; variant < kernels.size(); ++variant) {
        std::fill(outputs[variant].begin(), outputs[variant].end(), T{0});
        kernels[variant](a.data(), b.data(), outputs[variant].data(), m, k, n);
    }
    const auto& reference = outputs[0];
    std::array<double, 4> max_abs{}, max_scaled_error{}, checksum_delta{};
    std::array<bool, 4> passed{};
    for (std::size_t variant = 1; variant < kernels.size(); ++variant) {
        for (std::size_t x = 0; x < reference.size(); ++x) {
            const double ref_value = static_cast<double>(reference[x]);
            const double candidate_value = static_cast<double>(outputs[variant][x]);
            if (!std::isfinite(ref_value) || !std::isfinite(candidate_value)) {
                max_abs[variant] = std::numeric_limits<double>::infinity();
                max_scaled_error[variant] = std::numeric_limits<double>::infinity();
                continue;
            }
            const double diff = std::abs(ref_value - candidate_value);
            max_abs[variant] = std::max(max_abs[variant], diff);
            max_scaled_error[variant] = std::max(max_scaled_error[variant],
                diff / std::max(1.0, std::abs(static_cast<double>(reference[x]))));
        }
        checksum_delta[variant] = std::abs(checksum(reference) - checksum(outputs[variant]));
        const double tolerance = std::is_same<T, float>::value ? 1e-5 : 1e-12;
        passed[variant] = max_scaled_error[variant] <= tolerance &&
                          std::isfinite(checksum_delta[variant]);
    }
    // Rotate execution order each round to reduce systematic thermal/order bias.
    for (int round = 0; round < rounds; ++round) {
        for (std::size_t offset = 0; offset < kernels.size(); ++offset) {
            const std::size_t variant = (offset + static_cast<std::size_t>(round)) % kernels.size();
            auto& output = outputs[variant];
            std::fill(output.begin(), output.end(), T{0});
            const auto start = Clock::now();
            kernels[variant](a.data(), b.data(), output.data(), m, k, n);
            const auto stop = Clock::now();
            samples[variant].push_back(
                std::chrono::duration<double, std::micro>(stop - start).count());
            sink += checksum(output);
        }
    }
    const double base_us = median(samples[0]);
    std::cout << type << " " << m << "x" << k << "x" << n
              << " baseline_us=" << std::fixed << std::setprecision(2) << base_us;
    for (std::size_t variant = 1; variant < kernels.size(); ++variant) {
        const double candidate_us = median(samples[variant]);
        std::cout << " mr" << (variant == 1 ? 4 : variant == 2 ? 6 : 8)
                  << "_us=" << candidate_us
                  << " speedup=" << (base_us / candidate_us)
                  << " max_abs=" << std::scientific << max_abs[variant]
                  << " max_scaled_error=" << max_scaled_error[variant]
                  << " checksum_delta=" << checksum_delta[variant]
                  << " validation=" << (passed[variant] ? "PASS" : "FAIL");
    }
    std::cout << std::endl;
    return std::all_of(passed.begin() + 1, passed.end(), [](bool value) { return value; });
}

} // namespace

int main() {
    std::cout << "AVX2/FMA MR sweep (4,6,8); NR=8 f32 / NR=4 f64; "
                 "preallocated outputs; kernel-only timing; 7 interleaved rounds"
              << std::endl;
    const std::size_t shapes[][3] = {
        {48, 64, 40}, {96, 96, 80}, {160, 160, 128},
        {256, 256, 256}, {384, 256, 384}, {512, 512, 512},
        {53, 67, 43}, {17, 19, 13}, {3, 5, 7}
    };
    bool all_passed = true;
    for (const auto& s : shapes) {
        all_passed = run_case<float>(s[0], s[1], s[2], "f32") && all_passed;
        all_passed = run_case<double>(s[0], s[1], s[2], "f64") && all_passed;
    }
    std::cout << "validation=" << (all_passed ? "PASS" : "FAIL")
              << " sink=" << sink << std::endl;
    return all_passed ? 0 : 1;
}
