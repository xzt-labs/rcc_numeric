#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define RCC_NOINLINE __attribute__((noinline, used))
#else
#define RCC_NOINLINE
#endif

// Isolated copy of the measured MR/NR inner kernel. Scalar edge handling is
// intentionally excluded: this probe targets register allocation in the hot tile.
template <std::size_t MR>
RCC_NOINLINE void probe_f32(const float* a, const float* b, float* c,
                            std::size_t k, std::size_t n) {
    constexpr std::size_t NR = 8;
    __m256 acc[MR];
    for (std::size_t r = 0; r < MR; ++r) acc[r] = _mm256_setzero_ps();
    for (std::size_t p = 0; p < k; ++p) {
        const __m256 bv = _mm256_loadu_ps(b + p * n);
        for (std::size_t r = 0; r < MR; ++r) {
            const __m256 av = _mm256_set1_ps(a[r * k + p]);
            acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
        }
    }
    for (std::size_t r = 0; r < MR; ++r)
        _mm256_storeu_ps(c + r * n, acc[r]);
}

template <std::size_t MR>
RCC_NOINLINE void probe_f64(const double* a, const double* b, double* c,
                            std::size_t k, std::size_t n) {
    constexpr std::size_t NR = 4;
    __m256d acc[MR];
    for (std::size_t r = 0; r < MR; ++r) acc[r] = _mm256_setzero_pd();
    for (std::size_t p = 0; p < k; ++p) {
        const __m256d bv = _mm256_loadu_pd(b + p * n);
        for (std::size_t r = 0; r < MR; ++r) {
            const __m256d av = _mm256_set1_pd(a[r * k + p]);
            acc[r] = _mm256_fmadd_pd(av, bv, acc[r]);
        }
    }
    for (std::size_t r = 0; r < MR; ++r)
        _mm256_storeu_pd(c + r * n, acc[r]);
}

extern "C" {
RCC_NOINLINE void rcc_probe_f32_mr4(const float* a, const float* b, float* c,
                                    std::size_t k, std::size_t n) { probe_f32<4>(a,b,c,k,n); }
RCC_NOINLINE void rcc_probe_f32_mr6(const float* a, const float* b, float* c,
                                    std::size_t k, std::size_t n) { probe_f32<6>(a,b,c,k,n); }
RCC_NOINLINE void rcc_probe_f32_mr8(const float* a, const float* b, float* c,
                                    std::size_t k, std::size_t n) { probe_f32<8>(a,b,c,k,n); }
RCC_NOINLINE void rcc_probe_f64_mr4(const double* a, const double* b, double* c,
                                    std::size_t k, std::size_t n) { probe_f64<4>(a,b,c,k,n); }
RCC_NOINLINE void rcc_probe_f64_mr6(const double* a, const double* b, double* c,
                                    std::size_t k, std::size_t n) { probe_f64<6>(a,b,c,k,n); }
RCC_NOINLINE void rcc_probe_f64_mr8(const double* a, const double* b, double* c,
                                    std::size_t k, std::size_t n) { probe_f64<8>(a,b,c,k,n); }
}
