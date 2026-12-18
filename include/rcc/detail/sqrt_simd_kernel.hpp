#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

#if defined(__AVX__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace rcc {
namespace detail {

struct SqrtOperation {
    template<typename T>
    auto operator()(T value) const -> decltype(std::sqrt(value)) {
        return std::sqrt(value);
    }
};

template<typename Out, typename Input>
void contiguous_sqrt_kernel(std::size_t count, const Input* input, Out* output) {
    std::size_t i = 0;

    if constexpr (std::is_same_v<Out, Input> && std::is_same_v<Out, float>) {
#if defined(__AVX__)
        for (; i + 8 <= count; i += 8) {
            const __m256 values = _mm256_loadu_ps(input + i);
            _mm256_storeu_ps(output + i, _mm256_sqrt_ps(values));
        }
#elif defined(__SSE2__)
        for (; i + 4 <= count; i += 4) {
            const __m128 values = _mm_loadu_ps(input + i);
            _mm_storeu_ps(output + i, _mm_sqrt_ps(values));
        }
#endif
    } else if constexpr (
        std::is_same_v<Out, Input> && std::is_same_v<Out, double>
    ) {
#if defined(__AVX__)
        for (; i + 4 <= count; i += 4) {
            const __m256d values = _mm256_loadu_pd(input + i);
            _mm256_storeu_pd(output + i, _mm256_sqrt_pd(values));
        }
#elif defined(__SSE2__)
        for (; i + 2 <= count; i += 2) {
            const __m128d values = _mm_loadu_pd(input + i);
            _mm_storeu_pd(output + i, _mm_sqrt_pd(values));
        }
#endif
    }

    for (; i < count; ++i)
        output[i] = static_cast<Out>(std::sqrt(input[i]));
}

} // namespace detail
} // namespace rcc
