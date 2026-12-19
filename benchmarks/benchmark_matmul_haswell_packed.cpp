#include "rcc/linalg.hpp"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;

template<class T>
rcc::Tensor<T> matrix(std::size_t rows, std::size_t cols, std::size_t seed) {
    std::vector<T> values(rows * cols);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<T>(
            static_cast<int>((i * 37 + seed * 19) % 101) - 50
        ) / T(101);
    return rcc::Tensor<T>({rows, cols}, std::move(values));
}

// Pack one N panel from the transposed RHS view into [K, panel_width].
// The scratch allocation and every copy are deliberately inside the timed
// function. The packed panel is reused for all M rows before moving on.
template<class T>
rcc::Tensor<T> packed_panel_kernel(
    const rcc::Tensor<T>& a,
    const rcc::Tensor<T>& bt,
    std::size_t block_n
) {
    constexpr std::size_t width = std::is_same_v<T, float> ? 8 : 4;
    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = bt.shape()[1];

    auto out = rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m, n});
    if (m == 0 || n == 0) return out;
    if (k == 0) {
        std::fill_n(out.data_ptr(), out.size(), T{});
        return out;
    }
    if (block_n == 0)
        throw std::invalid_argument("block_n must be positive");
    if (block_n > std::numeric_limits<std::size_t>::max() / k)
        throw std::overflow_error("packed panel size overflow");

    const T* ap = a.data_ptr();
    const auto& layout = rcc::detail::TensorAccess<T>::layout(bt);
    const T* bp = rcc::detail::TensorAccess<T>::storage_data(bt)
        + static_cast<std::size_t>(layout.offset());
    T* cp = out.data_ptr();

    // Allocate once per call; allocation is included in the kernel timing.
    std::vector<T> packed(k * block_n);

    for (std::size_t j0 = 0; j0 < n; j0 += block_n) {
        const std::size_t panel_width = std::min(block_n, n - j0);

        // The source is a transposed view backed by [N,K] row-major storage.
        // Pack into [K,block_n], making adjacent output columns contiguous.
        for (std::size_t p = 0; p < k; ++p) {
            T* packed_row = packed.data() + p * block_n;
            for (std::size_t q = 0; q < panel_width; ++q)
                packed_row[q] = bp[(j0 + q) * k + p];
        }

        for (std::size_t i = 0; i < m; ++i) {
            std::size_t q0 = 0;
            for (; q0 + width <= panel_width; q0 += width) {
                __m256 acc32;
                __m256d acc64;
                if constexpr (std::is_same_v<T, float>) {
                    acc32 = _mm256_setzero_ps();
                    for (std::size_t p = 0; p < k; ++p) {
                        const __m256 av = _mm256_set1_ps(ap[i * k + p]);
                        const __m256 bv = _mm256_loadu_ps(
                            packed.data() + p * block_n + q0
                        );
                        acc32 = _mm256_fmadd_ps(av, bv, acc32);
                    }
                    _mm256_storeu_ps(cp + i * n + j0 + q0, acc32);
                } else {
                    acc64 = _mm256_setzero_pd();
                    for (std::size_t p = 0; p < k; ++p) {
                        const __m256d av = _mm256_set1_pd(ap[i * k + p]);
                        const __m256d bv = _mm256_loadu_pd(
                            packed.data() + p * block_n + q0
                        );
                        acc64 = _mm256_fmadd_pd(av, bv, acc64);
                    }
                    _mm256_storeu_pd(cp + i * n + j0 + q0, acc64);
                }
            }

            // Scalar N tail. It is not hidden in a preprocessing stage.
            for (; q0 < panel_width; ++q0) {
                T total{};
                for (std::size_t p = 0; p < k; ++p)
                    total += ap[i * k + p] * packed[p * block_n + q0];
                cp[i * n + j0 + q0] = total;
            }
        }
    }
    return out;
}

template<class T>
int run(
    const std::string& mode,
    std::size_t block_n,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    const std::string& output_path
) {
    auto a = matrix<T>(m, k, 11);
    auto rhs = matrix<T>(n, k, 17);
    auto bt = rhs.transpose();

    auto kernel = [&]() {
        if (mode == "packed")
            return packed_panel_kernel(a, bt, block_n);
        return rcc::matmul(a, bt);
    };

    (void)kernel();
    const auto start = clock_type::now();
    auto out = kernel();
    const auto stop = clock_type::now();
    const double elapsed_us =
        std::chrono::duration<double, std::micro>(stop - start).count();

    std::ofstream file(output_path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("cannot open output file");
    if (out.size() != 0)
        file.write(
            reinterpret_cast<const char*>(out.data_ptr()),
            static_cast<std::streamsize>(out.size() * sizeof(T))
        );
    if (!file) throw std::runtime_error("cannot write output file");

    std::cout << std::setprecision(12)
        << "{\"kernel\":\"" << mode
        << "\",\"dtype\":\"" << (std::is_same_v<T, float> ? "f32" : "f64")
        << "\",\"m\":" << m << ",\"k\":" << k << ",\"n\":" << n
        << ",\"block_n\":" << block_n
        << ",\"elapsed_us\":" << elapsed_us
        << ",\"output_allocation_timed\":true"
        << ",\"packing_timed\":" << (mode == "packed" ? "true" : "false")
        << "}\n";
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 8) {
            std::cerr << "usage: benchmark_matmul_haswell_packed packed|baseline "
                         "f32|f64 BLOCK_N M K N output.bin\n";
            return 2;
        }
        const std::string mode = argv[1];
        const std::string dtype = argv[2];
        const auto block_n = std::stoull(argv[3]);
        const auto m = std::stoull(argv[4]);
        const auto k = std::stoull(argv[5]);
        const auto n = std::stoull(argv[6]);
        const std::string output_path = argv[7];

        if (mode != "packed" && mode != "baseline")
            throw std::invalid_argument("mode must be packed or baseline");
        if (dtype == "f32")
            return run<float>(mode, block_n, m, k, n, output_path);
        if (dtype == "f64")
            return run<double>(mode, block_n, m, k, n, output_path);
        throw std::invalid_argument("dtype must be f32 or f64");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
