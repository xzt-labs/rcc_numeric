#include <array>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define RCC_NOINLINE __attribute__((noinline))
#else
#define RCC_NOINLINE
#endif

// Mirrors the loop order of RCC's contiguous floating-point 2D path.
// The caller supplies a zero-initialized output buffer, as production does.
template <typename T>
RCC_NOINLINE void matmul_ikj(const T* a, const T* b, T* c,
                             std::size_t m, std::size_t k, std::size_t n) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
            const T av = a[i * k + p];
            for (std::size_t j = 0; j < n; ++j)
                c[i * n + j] += av * b[p * n + j];
        }
    }
}

// Mirrors the multi-output candidate. The full-width loop has a compile-time
// lane count; the scalar tail keeps the probe correct for arbitrary N.
template <std::size_t Width, typename T>
RCC_NOINLINE void matmul_multi_output(const T* a, const T* b, T* c,
                                      std::size_t m, std::size_t k,
                                      std::size_t n) {
    for (std::size_t i = 0; i < m; ++i) {
        std::size_t j0 = 0;
        for (; j0 + Width <= n; j0 += Width) {
            std::array<T, Width> accumulators{};
            for (std::size_t p = 0; p < k; ++p) {
                const T av = a[i * k + p];
                for (std::size_t lane = 0; lane < Width; ++lane)
                    accumulators[lane] += av * b[p * n + j0 + lane];
            }
            for (std::size_t lane = 0; lane < Width; ++lane)
                c[i * n + j0 + lane] = accumulators[lane];
        }
        for (; j0 < n; ++j0) {
            T accumulator = T{0};
            for (std::size_t p = 0; p < k; ++p)
                accumulator += a[i * k + p] * b[p * n + j0];
            c[i * n + j0] = accumulator;
        }
    }
}

extern "C" {
#define RCC_DEFINE_PROBE(NAME, TYPE, BODY) \
    RCC_NOINLINE void NAME(const TYPE* a, const TYPE* b, TYPE* c, \
                           std::size_t m, std::size_t k, std::size_t n) { \
        BODY; \
    }

RCC_DEFINE_PROBE(rcc_probe_ikj_f32, float, matmul_ikj(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_ikj_f64, double, matmul_ikj(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_width4_f32, float,
                 matmul_multi_output<4>(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_width8_f32, float,
                 matmul_multi_output<8>(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_width16_f32, float,
                 matmul_multi_output<16>(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_width4_f64, double,
                 matmul_multi_output<4>(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_width8_f64, double,
                 matmul_multi_output<8>(a, b, c, m, k, n))
RCC_DEFINE_PROBE(rcc_probe_width16_f64, double,
                 matmul_multi_output<16>(a, b, c, m, k, n))
#undef RCC_DEFINE_PROBE
}
