#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
volatile double sink = 0.0;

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

// Four output rows are accumulated in registers while each B vector is reused.
void microkernel_4x8_f32(const float* a, const float* b, float* c,
                         std::size_t m, std::size_t k, std::size_t n) {
    constexpr std::size_t MR = 4, NR = 8;
    std::size_t i = 0;
    for (; i + MR <= m; i += MR) {
        std::size_t j = 0;
        for (; j + NR <= n; j += NR) {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (std::size_t p = 0; p < k; ++p) {
                const __m256 bv = _mm256_loadu_ps(b + p * n + j);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 0) * k + p]), bv, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 1) * k + p]), bv, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 2) * k + p]), bv, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 3) * k + p]), bv, acc3);
            }
            _mm256_storeu_ps(c + (i + 0) * n + j, acc0);
            _mm256_storeu_ps(c + (i + 1) * n + j, acc1);
            _mm256_storeu_ps(c + (i + 2) * n + j, acc2);
            _mm256_storeu_ps(c + (i + 3) * n + j, acc3);
        }
    }
    // Scalar edge handling outside the aligned full-tile region.
    const std::size_t covered_m = m - (m % MR);
    const std::size_t covered_n = n - (n % NR);
    for (std::size_t r = 0; r < m; ++r)
        for (std::size_t col = 0; col < n; ++col) {
            if (r < covered_m && col < covered_n) continue;
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p)
                sum += a[r * k + p] * b[p * n + col];
            c[r * n + col] = sum;
        }
}

void microkernel_4x4_f64(const double* a, const double* b, double* c,
                         std::size_t m, std::size_t k, std::size_t n) {
    constexpr std::size_t MR = 4, NR = 4;
    std::size_t i = 0;
    for (; i + MR <= m; i += MR) {
        std::size_t j = 0;
        for (; j + NR <= n; j += NR) {
            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            __m256d acc2 = _mm256_setzero_pd();
            __m256d acc3 = _mm256_setzero_pd();
            for (std::size_t p = 0; p < k; ++p) {
                const __m256d bv = _mm256_loadu_pd(b + p * n + j);
                acc0 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 0) * k + p]), bv, acc0);
                acc1 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 1) * k + p]), bv, acc1);
                acc2 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 2) * k + p]), bv, acc2);
                acc3 = _mm256_fmadd_pd(_mm256_set1_pd(a[(i + 3) * k + p]), bv, acc3);
            }
            _mm256_storeu_pd(c + (i + 0) * n + j, acc0);
            _mm256_storeu_pd(c + (i + 1) * n + j, acc1);
            _mm256_storeu_pd(c + (i + 2) * n + j, acc2);
            _mm256_storeu_pd(c + (i + 3) * n + j, acc3);
        }
    }
    const std::size_t covered_m = m - (m % MR);
    const std::size_t covered_n = n - (n % NR);
    for (std::size_t r = 0; r < m; ++r)
        for (std::size_t col = 0; col < n; ++col) {
            if (r < covered_m && col < covered_n) continue;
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

template <typename T, typename Function>
double measure(Function&& fn, std::vector<T>& output, int rounds = 5) {
    std::vector<double> samples;
    std::fill(output.begin(), output.end(), T{0});
    fn(); // warmup outside timed samples
    for (int round = 0; round < rounds; ++round) {
        std::fill(output.begin(), output.end(), T{0});
        const auto start = Clock::now();
        fn();
        const auto stop = Clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
        sink += checksum(output);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
void run_case(std::size_t m, std::size_t k, std::size_t n, const char* type) {
    std::vector<T> a(m * k), b(k * n), ref(m * n), candidate(m * n);
    for (std::size_t x = 0; x < a.size(); ++x)
        a[x] = static_cast<T>((static_cast<int>(x % 31) - 15) / 16.0);
    for (std::size_t x = 0; x < b.size(); ++x)
        b[x] = static_cast<T>((static_cast<int>(x % 29) - 14) / 15.0);

    auto base = [&] { baseline_ikj(a.data(), b.data(), ref.data(), m, k, n); };
    auto simd = [&] {
        if constexpr (std::is_same<T, float>::value)
            microkernel_4x8_f32(a.data(), b.data(), candidate.data(), m, k, n);
        else
            microkernel_4x4_f64(a.data(), b.data(), candidate.data(), m, k, n);
    };

    base();
    simd();
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t x = 0; x < ref.size(); ++x) {
        const double diff = std::abs(static_cast<double>(ref[x]) - candidate[x]);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / std::max(1.0, std::abs(static_cast<double>(ref[x]))));
    }
    const double base_us = measure<T>(base, ref);
    const double simd_us = measure<T>(simd, candidate);
    std::cout << type << " " << m << "x" << k << "x" << n
              << " baseline_us=" << std::fixed << std::setprecision(2) << base_us
              << " avx2_fma_us=" << simd_us
              << " speedup=" << (base_us / simd_us)
              << " max_abs=" << std::scientific << max_abs
              << " max_rel=" << max_rel
              << " checksum_delta=" << std::abs(checksum(ref) - checksum(candidate))
              << std::endl;
}

} // namespace

int main() {
    std::cout << "AVX2/FMA 4-row microkernel; preallocated output; kernel-only timing; "
                 "5 rounds; baseline and candidate compiled with identical flags"
              << std::endl;
    const std::size_t shapes[][3] = {
        {48, 64, 40}, {96, 96, 80}, {160, 160, 128},
        {256, 256, 256}, {384, 256, 384}, {512, 512, 512}
    };
    for (const auto& s : shapes) {
        run_case<float>(s[0], s[1], s[2], "f32");
        run_case<double>(s[0], s[1], s[2], "f64");
    }
    std::cout << "sink=" << sink << std::endl;
}
