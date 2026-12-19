#include "rcc/linalg.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {

using clock_type = std::chrono::steady_clock;

#ifdef RCC_ENABLE_STAGE_PROFILE
struct StageProfile { double output_allocation_us=0, scratch_allocation_us=0, pack_a_us=0, pack_b_us=0, microkernel_us=0, fringe_us=0; };
StageProfile g_profile;
template<class D> double elapsed_us(D d) { return std::chrono::duration<double,std::micro>(d).count(); }
#endif

// Experimental row-major output tiles chosen for this RCC kernel:
// SGEMM-like path: 12 output rows x 8 contiguous columns.
// DGEMM-like path: 12 output rows x 4 contiguous columns.
// These are NOT the OpenBLAS Haswell kernel tile dimensions (8x4 SGEMM,
// 4x8 DGEMM); only the broad packed-panel dataflow is being compared.
//
// SIMD lanes represent independent output columns, not reduction positions.
// Each accumulator remains a complete output row segment for the whole K panel.
template<class T>
void microkernel_12x8(
    const T* packed_a, std::size_t a_stride,
    const T* packed_b, std::size_t b_stride,
    T* output, std::size_t output_stride,
    std::size_t k, bool accumulate
) {
    __m256 c0  = accumulate ? _mm256_loadu_ps(output + 0  * output_stride) : _mm256_setzero_ps();
    __m256 c1  = accumulate ? _mm256_loadu_ps(output + 1  * output_stride) : _mm256_setzero_ps();
    __m256 c2  = accumulate ? _mm256_loadu_ps(output + 2  * output_stride) : _mm256_setzero_ps();
    __m256 c3  = accumulate ? _mm256_loadu_ps(output + 3  * output_stride) : _mm256_setzero_ps();
    __m256 c4  = accumulate ? _mm256_loadu_ps(output + 4  * output_stride) : _mm256_setzero_ps();
    __m256 c5  = accumulate ? _mm256_loadu_ps(output + 5  * output_stride) : _mm256_setzero_ps();
    __m256 c6  = accumulate ? _mm256_loadu_ps(output + 6  * output_stride) : _mm256_setzero_ps();
    __m256 c7  = accumulate ? _mm256_loadu_ps(output + 7  * output_stride) : _mm256_setzero_ps();
    __m256 c8  = accumulate ? _mm256_loadu_ps(output + 8  * output_stride) : _mm256_setzero_ps();
    __m256 c9  = accumulate ? _mm256_loadu_ps(output + 9  * output_stride) : _mm256_setzero_ps();
    __m256 c10 = accumulate ? _mm256_loadu_ps(output + 10 * output_stride) : _mm256_setzero_ps();
    __m256 c11 = accumulate ? _mm256_loadu_ps(output + 11 * output_stride) : _mm256_setzero_ps();

    for (std::size_t p = 0; p < k; ++p) {
        const __m256 b = _mm256_loadu_ps(packed_b + p * b_stride);
        c0  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 0]),  b, c0);
        c1  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 1]),  b, c1);
        c2  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 2]),  b, c2);
        c3  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 3]),  b, c3);
        c4  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 4]),  b, c4);
        c5  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 5]),  b, c5);
        c6  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 6]),  b, c6);
        c7  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 7]),  b, c7);
        c8  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 8]),  b, c8);
        c9  = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 9]),  b, c9);
        c10 = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 10]), b, c10);
        c11 = _mm256_fmadd_ps(_mm256_set1_ps(packed_a[p * a_stride + 11]), b, c11);
    }

    _mm256_storeu_ps(output + 0  * output_stride, c0);
    _mm256_storeu_ps(output + 1  * output_stride, c1);
    _mm256_storeu_ps(output + 2  * output_stride, c2);
    _mm256_storeu_ps(output + 3  * output_stride, c3);
    _mm256_storeu_ps(output + 4  * output_stride, c4);
    _mm256_storeu_ps(output + 5  * output_stride, c5);
    _mm256_storeu_ps(output + 6  * output_stride, c6);
    _mm256_storeu_ps(output + 7  * output_stride, c7);
    _mm256_storeu_ps(output + 8  * output_stride, c8);
    _mm256_storeu_ps(output + 9  * output_stride, c9);
    _mm256_storeu_ps(output + 10 * output_stride, c10);
    _mm256_storeu_ps(output + 11 * output_stride, c11);
}

template<class T>
void microkernel_12x4(
    const T* packed_a, std::size_t a_stride,
    const T* packed_b, std::size_t b_stride,
    T* output, std::size_t output_stride,
    std::size_t k, bool accumulate
) {
    __m256d c0  = accumulate ? _mm256_loadu_pd(output + 0  * output_stride) : _mm256_setzero_pd();
    __m256d c1  = accumulate ? _mm256_loadu_pd(output + 1  * output_stride) : _mm256_setzero_pd();
    __m256d c2  = accumulate ? _mm256_loadu_pd(output + 2  * output_stride) : _mm256_setzero_pd();
    __m256d c3  = accumulate ? _mm256_loadu_pd(output + 3  * output_stride) : _mm256_setzero_pd();
    __m256d c4  = accumulate ? _mm256_loadu_pd(output + 4  * output_stride) : _mm256_setzero_pd();
    __m256d c5  = accumulate ? _mm256_loadu_pd(output + 5  * output_stride) : _mm256_setzero_pd();
    __m256d c6  = accumulate ? _mm256_loadu_pd(output + 6  * output_stride) : _mm256_setzero_pd();
    __m256d c7  = accumulate ? _mm256_loadu_pd(output + 7  * output_stride) : _mm256_setzero_pd();
    __m256d c8  = accumulate ? _mm256_loadu_pd(output + 8  * output_stride) : _mm256_setzero_pd();
    __m256d c9  = accumulate ? _mm256_loadu_pd(output + 9  * output_stride) : _mm256_setzero_pd();
    __m256d c10 = accumulate ? _mm256_loadu_pd(output + 10 * output_stride) : _mm256_setzero_pd();
    __m256d c11 = accumulate ? _mm256_loadu_pd(output + 11 * output_stride) : _mm256_setzero_pd();

    for (std::size_t p = 0; p < k; ++p) {
        const __m256d b = _mm256_loadu_pd(packed_b + p * b_stride);
        c0  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 0]),  b, c0);
        c1  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 1]),  b, c1);
        c2  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 2]),  b, c2);
        c3  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 3]),  b, c3);
        c4  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 4]),  b, c4);
        c5  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 5]),  b, c5);
        c6  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 6]),  b, c6);
        c7  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 7]),  b, c7);
        c8  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 8]),  b, c8);
        c9  = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 9]),  b, c9);
        c10 = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 10]), b, c10);
        c11 = _mm256_fmadd_pd(_mm256_set1_pd(packed_a[p * a_stride + 11]), b, c11);
    }

    _mm256_storeu_pd(output + 0  * output_stride, c0);
    _mm256_storeu_pd(output + 1  * output_stride, c1);
    _mm256_storeu_pd(output + 2  * output_stride, c2);
    _mm256_storeu_pd(output + 3  * output_stride, c3);
    _mm256_storeu_pd(output + 4  * output_stride, c4);
    _mm256_storeu_pd(output + 5  * output_stride, c5);
    _mm256_storeu_pd(output + 6  * output_stride, c6);
    _mm256_storeu_pd(output + 7  * output_stride, c7);
    _mm256_storeu_pd(output + 8  * output_stride, c8);
    _mm256_storeu_pd(output + 9  * output_stride, c9);
    _mm256_storeu_pd(output + 10 * output_stride, c10);
    _mm256_storeu_pd(output + 11 * output_stride, c11);
}

template<class T>
rcc::Tensor<T> blas_style_kernel(
    const rcc::Tensor<T>& a,
    const rcc::Tensor<T>& bt
) {
    constexpr std::size_t MR = 12;
    constexpr std::size_t NR = std::is_same_v<T, float> ? 8 : 4;

    // One deliberately fixed blocking configuration for the 256 KiB L2.
    // Packed A + packed B + the active C tile fit comfortably in L2.
    constexpr std::size_t MC = 60;
    constexpr std::size_t NC = 64;
    constexpr std::size_t KC = 128;

    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = bt.shape()[1];

    #ifdef RCC_ENABLE_STAGE_PROFILE
    const auto output_start=clock_type::now();
    #endif
    auto output = rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m, n});
    #ifdef RCC_ENABLE_STAGE_PROFILE
    g_profile.output_allocation_us += elapsed_us(clock_type::now()-output_start);
    #endif
    if (m == 0 || n == 0) return output;
    if (k == 0) {
        std::fill_n(output.data_ptr(), output.size(), T{});
        return output;
    }

    const auto& a_layout = rcc::detail::TensorAccess<T>::layout(a);
    const auto& b_layout = rcc::detail::TensorAccess<T>::layout(bt);
    const T* a_storage = rcc::detail::TensorAccess<T>::storage_data(a)
        + static_cast<std::size_t>(a_layout.offset());
    const T* b_storage = rcc::detail::TensorAccess<T>::storage_data(bt)
        + static_cast<std::size_t>(b_layout.offset());
    T* c = output.data_ptr();

    const std::size_t a_row_stride =
        static_cast<std::size_t>(a_layout.strides()[0] / static_cast<std::ptrdiff_t>(sizeof(T)));
    const std::size_t a_col_stride =
        static_cast<std::size_t>(a_layout.strides()[1] / static_cast<std::ptrdiff_t>(sizeof(T)));
    const std::size_t b_row_stride =
        static_cast<std::size_t>(b_layout.strides()[0] / static_cast<std::ptrdiff_t>(sizeof(T)));
    const std::size_t b_col_stride =
        static_cast<std::size_t>(b_layout.strides()[1] / static_cast<std::ptrdiff_t>(sizeof(T)));

    // Scratch allocation is part of the timed call, just like output allocation.
    #ifdef RCC_ENABLE_STAGE_PROFILE
    const auto scratch_start=clock_type::now();
    #endif
    std::unique_ptr<T[]> packed_a(new T[MC * KC]);
    std::unique_ptr<T[]> packed_b(new T[KC * NC]);
    #ifdef RCC_ENABLE_STAGE_PROFILE
    g_profile.scratch_allocation_us += elapsed_us(clock_type::now()-scratch_start);
    #endif

    // BLAS-like macro-kernel order: N panel, K panel, M panel.
    // The packed B panel is reused across all M panels for this N/K region.
    for (std::size_t j0 = 0; j0 < n; j0 += NC) {
        const std::size_t nc = std::min(NC, n - j0);
        for (std::size_t p0 = 0; p0 < k; p0 += KC) {
            const std::size_t kc = std::min(KC, k - p0);
            #ifdef RCC_ENABLE_STAGE_PROFILE
            const auto pack_b_start=clock_type::now();
            #endif
            for (std::size_t q = 0; q < nc; ++q) {
                const T* source_column = b_storage
                    + (j0 + q) * b_col_stride + p0 * b_row_stride;
                for (std::size_t p = 0; p < kc; ++p) packed_b[p * NC + q] = source_column[p * b_row_stride];
            }
            #ifdef RCC_ENABLE_STAGE_PROFILE
            g_profile.pack_b_us += elapsed_us(clock_type::now()-pack_b_start);
            #endif

            const bool accumulate = p0 != 0;
            for (std::size_t i0 = 0; i0 < m; i0 += MC) {
                const std::size_t mc = std::min(MC, m - i0);

                #ifdef RCC_ENABLE_STAGE_PROFILE
                const auto pack_a_start=clock_type::now();
                #endif
                for (std::size_t r = 0; r < mc; ++r) {
                    const T* source_row = a_storage
                        + (i0 + r) * a_row_stride + p0 * a_col_stride;
                    for (std::size_t p = 0; p < kc; ++p) packed_a[p * mc + r] = source_row[p * a_col_stride];
                }
                #ifdef RCC_ENABLE_STAGE_PROFILE
                g_profile.pack_a_us += elapsed_us(clock_type::now()-pack_a_start);
                #endif

                const std::size_t full_m = mc - (mc % MR);
                const std::size_t full_n = nc - (nc % NR);
                #ifdef RCC_ENABLE_STAGE_PROFILE
                const auto micro_start=clock_type::now();
                #endif
                for (std::size_t i = 0; i < full_m; i += MR) {
                    for (std::size_t j = 0; j < full_n; j += NR) {
                        T* c_tile = c + (i0 + i) * n + j0 + j;
                        const T* a_tile = packed_a.get() + i;
                        const T* b_tile = packed_b.get() + j;
                        if constexpr (std::is_same_v<T, float>) {
                            microkernel_12x8(
                                a_tile, mc, b_tile, NC, c_tile, n, kc, accumulate
                            );
                        } else {
                            microkernel_12x4(
                                a_tile, mc, b_tile, NC, c_tile, n, kc, accumulate
                            );
                        }
                    }
                }

                #ifdef RCC_ENABLE_STAGE_PROFILE
                g_profile.microkernel_us += elapsed_us(clock_type::now()-micro_start);
                #endif
                #ifdef RCC_ENABLE_STAGE_PROFILE
                const auto fringe_start=clock_type::now();
                #endif
                // Scalar fringe only: full tiles stay on the register kernel.
                for (std::size_t r = 0; r < mc; ++r) {
                    for (std::size_t q = 0; q < nc; ++q) {
                        if (r < full_m && q < full_n) continue;
                        T sum = accumulate ? c[(i0 + r) * n + j0 + q] : T{};
                        for (std::size_t p = 0; p < kc; ++p) {
                            sum += packed_a[p * mc + r] * packed_b[p * NC + q];
                        }
                        c[(i0 + r) * n + j0 + q] = sum;
                    }
                }
                #ifdef RCC_ENABLE_STAGE_PROFILE
                g_profile.fringe_us += elapsed_us(clock_type::now()-fringe_start);
                #endif
            }
        }
    }
    return output;
}

template<class T>
rcc::Tensor<T> make_matrix(std::size_t rows, std::size_t cols, std::size_t seed) {
    std::vector<T> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<T>(
            static_cast<int>((i * 37 + seed * 19) % 101) - 50
        ) / T(101);
    }
    return rcc::Tensor<T>({rows, cols}, std::move(values));
}

template<class T>
int run(
    const std::string& mode,
    std::size_t m, std::size_t k, std::size_t n,
    const std::string& output_path
) {
    auto a = make_matrix<T>(m, k, 11);
    auto rhs = make_matrix<T>(n, k, 17);
    auto bt = rhs.transpose();

    auto kernel = [&]() {
        if (mode == "blas_style" || mode == "profile") return blas_style_kernel(a, bt);
        return rcc::matmul(a, bt);
    };

    (void)kernel();
    #ifdef RCC_ENABLE_STAGE_PROFILE
    g_profile = {};
    #endif
    const auto start = clock_type::now();
    auto result = kernel();
    const auto stop = clock_type::now();
    const double elapsed_us =
        std::chrono::duration<double, std::micro>(stop - start).count();
#ifdef RCC_ENABLE_STAGE_PROFILE
    if (mode == "profile") std::cerr << std::setprecision(12)
        << "{\"profile_output_allocation_us\":" << g_profile.output_allocation_us
        << ",\"profile_scratch_allocation_us\":" << g_profile.scratch_allocation_us
        << ",\"profile_pack_a_us\":" << g_profile.pack_a_us
        << ",\"profile_pack_b_us\":" << g_profile.pack_b_us
        << ",\"profile_microkernel_us\":" << g_profile.microkernel_us
        << ",\"profile_fringe_us\":" << g_profile.fringe_us << "}\n";
#endif

    std::ofstream file(output_path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("cannot open output file");
    if (result.size() != 0) {
        file.write(
            reinterpret_cast<const char*>(result.data_ptr()),
            static_cast<std::streamsize>(result.size() * sizeof(T))
        );
    }
    if (!file) throw std::runtime_error("cannot write output file");

    std::cout << std::setprecision(12)
        << "{\"kernel\":\"" << mode
        << "\",\"dtype\":\"" << (std::is_same_v<T, float> ? "f32" : "f64")
        << "\",\"m\":" << m << ",\"k\":" << k << ",\"n\":" << n
        << ",\"elapsed_us\":" << elapsed_us
        << ",\"output_allocation_timed\":true"
        << ",\"panel_packing_and_scratch_allocation_timed\":"
        << ((mode == "blas_style" || mode == "profile") ? "true" : "false")
        << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 7) {
            std::cerr << "usage: benchmark_matmul_haswell_blas_style "
                         "baseline|blas_style|profile f32|f64 M K N output.bin\n";
            return 2;
        }
        const std::string mode = argv[1];
        const std::string dtype = argv[2];
        const auto m = std::stoull(argv[3]);
        const auto k = std::stoull(argv[4]);
        const auto n = std::stoull(argv[5]);
        const std::string output_path = argv[6];

        if (mode != "baseline" && mode != "blas_style" && mode != "profile") {
            throw std::invalid_argument("mode must be baseline, blas_style, or profile");
        }
        if (dtype == "f32") return run<float>(mode, m, k, n, output_path);
        if (dtype == "f64") return run<double>(mode, m, k, n, output_path);
        throw std::invalid_argument("dtype must be f32 or f64");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
