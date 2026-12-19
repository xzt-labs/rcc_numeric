#include "rcc/linalg.hpp"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;

template<class T>
rcc::Tensor<T> matrix(std::size_t rows, std::size_t cols, std::size_t seed) {
    std::vector<T> v(rows * cols);
    for (std::size_t i=0;i<v.size();++i)
        v[i]=static_cast<T>(static_cast<int>((i*37+seed*19)%101)-50)/T(101);
    return rcc::Tensor<T>({rows,cols},std::move(v));
}

template<class T>
rcc::Tensor<T> scalar_rows8(const rcc::Tensor<T>& a,const rcc::Tensor<T>& bt) {
    const auto m=a.shape()[0], k=a.shape()[1], n=bt.shape()[1];
    auto out=rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m,n});
    const T* ap=a.data_ptr();
    const auto& l=rcc::detail::TensorAccess<T>::layout(bt);
    const T* bp=rcc::detail::TensorAccess<T>::storage_data(bt)+static_cast<std::size_t>(l.offset());
    T* cp=out.data_ptr();
    for(std::size_t i0=0;i0<m;i0+=8) for(std::size_t j=0;j<n;++j) {
        T x[8]{};
        const auto active=std::min<std::size_t>(8,m-i0);
        for(std::size_t p=0;p<k;++p) {
            const T b=bp[j*k+p];
            for(std::size_t r=0;r<active;++r) x[r]+=ap[(i0+r)*k+p]*b;
        }
        for(std::size_t r=0;r<active;++r) cp[(i0+r)*n+j]=x[r];
    }
    return out;
}

// 2-row x 8-column float / 2-row x 4-column double register microkernel.
// RHS is the row-major backing store of a transposed view: rhs[j*K+p].
// Each K step gathers one scalar from each RHS row into a SIMD vector;
// two A scalars are broadcast and update independent row accumulators.
template<class T>
rcc::Tensor<T> microkernel_2xN(const rcc::Tensor<T>& a,const rcc::Tensor<T>& bt) {
    constexpr std::size_t W=std::is_same_v<T,float>?8:4;
    const auto m=a.shape()[0], k=a.shape()[1], n=bt.shape()[1];
    auto out=rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m,n});
    const T* ap=a.data_ptr();
    const auto& l=rcc::detail::TensorAccess<T>::layout(bt);
    const T* bp=rcc::detail::TensorAccess<T>::storage_data(bt)+static_cast<std::size_t>(l.offset());
    T* cp=out.data_ptr();
    for(std::size_t i=0;i<m;i+=2) {
        const bool two=i+1<m;
        for(std::size_t j=0;j<n;j+=W) {
            const auto active=std::min<std::size_t>(W,n-j);
            __m256 af0{},af1{}; __m256d ad0{},ad1{};
            std::size_t p=0;
            if constexpr(std::is_same_v<T,float>) {
                af0=_mm256_setzero_ps(); af1=_mm256_setzero_ps();
                for(;p<k;++p) {
                    alignas(32) float bv[8]{};
                    for(std::size_t q=0;q<active;++q) bv[q]=bp[(j+q)*k+p];
                    const __m256 b=_mm256_load_ps(bv);
                    af0=_mm256_fmadd_ps(_mm256_set1_ps(ap[i*k+p]),b,af0);
                    if(two) af1=_mm256_fmadd_ps(_mm256_set1_ps(ap[(i+1)*k+p]),b,af1);
                }
                alignas(32) float v0[8],v1[8];
                _mm256_store_ps(v0,af0); _mm256_store_ps(v1,af1);
                for(std::size_t q=0;q<active;++q) { cp[i*n+j+q]=v0[q]; if(two) cp[(i+1)*n+j+q]=v1[q]; }
            } else {
                ad0=_mm256_setzero_pd(); ad1=_mm256_setzero_pd();
                for(;p<k;++p) {
                    alignas(32) double bv[4]{};
                    for(std::size_t q=0;q<active;++q) bv[q]=bp[(j+q)*k+p];
                    const __m256d b=_mm256_load_pd(bv);
                    ad0=_mm256_fmadd_pd(_mm256_set1_pd(ap[i*k+p]),b,ad0);
                    if(two) ad1=_mm256_fmadd_pd(_mm256_set1_pd(ap[(i+1)*k+p]),b,ad1);
                }
                alignas(32) double v0[4],v1[4];
                _mm256_store_pd(v0,ad0); _mm256_store_pd(v1,ad1);
                for(std::size_t q=0;q<active;++q) { cp[i*n+j+q]=v0[q]; if(two) cp[(i+1)*n+j+q]=v1[q]; }
            }
        }
    }
    return out;
}


// 2x2 output tile: vectorize the reduction dimension K, but compute four
// independent dot products together. Each A vector is reused across two
// output columns; each transposed-B vector is reused across two output rows.
// All loads are contiguous. No gather, lane assembly, or temporary arrays.
inline float horizontal_sum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
inline double horizontal_sum(__m256d v) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v),
                           _mm256_extractf128_pd(v, 1));
    s = _mm_hadd_pd(s, s);
    return _mm_cvtsd_f64(s);
}

template<class T>
rcc::Tensor<T> microkernel_2x2_dot(const rcc::Tensor<T>& a,
                                   const rcc::Tensor<T>& bt) {
    constexpr std::size_t W = std::is_same_v<T,float> ? 8 : 4;
    const auto m=a.shape()[0], k=a.shape()[1], n=bt.shape()[1];
    auto out=rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m,n});
    if (m == 0 || n == 0) return out;
    if (k == 0) {
        std::fill_n(out.data_ptr(), out.size(), T{});
        return out;
    }
    const T* ap=a.data_ptr();
    const auto& l=rcc::detail::TensorAccess<T>::layout(bt);
    const T* bp=rcc::detail::TensorAccess<T>::storage_data(bt)
               +static_cast<std::size_t>(l.offset());
    T* cp=out.data_ptr();

    for(std::size_t i=0;i<m;i+=2) {
        const bool two_rows=(i+1)<m;
        for(std::size_t j=0;j<n;j+=2) {
            const bool two_cols=(j+1)<n;
            std::size_t p=0;
            T c00{},c01{},c10{},c11{};
            if constexpr(std::is_same_v<T,float>) {
                __m256 v00=_mm256_setzero_ps(), v01=_mm256_setzero_ps();
                __m256 v10=_mm256_setzero_ps(), v11=_mm256_setzero_ps();
                for(;p+W<=k;p+=W) {
                    const __m256 av0=_mm256_loadu_ps(ap+i*k+p);
                    const __m256 bv0=_mm256_loadu_ps(bp+j*k+p);
                    const __m256 av1=two_rows
                        ? _mm256_loadu_ps(ap+(i+1)*k+p) : _mm256_setzero_ps();
                    const __m256 bv1=two_cols
                        ? _mm256_loadu_ps(bp+(j+1)*k+p) : _mm256_setzero_ps();
                    v00=_mm256_fmadd_ps(av0,bv0,v00);
                    if(two_cols) v01=_mm256_fmadd_ps(av0,bv1,v01);
                    if(two_rows) {
                        v10=_mm256_fmadd_ps(av1,bv0,v10);
                        if(two_cols) v11=_mm256_fmadd_ps(av1,bv1,v11);
                    }
                }
                c00=horizontal_sum(v00);
                if(two_cols) c01=horizontal_sum(v01);
                if(two_rows) {
                    c10=horizontal_sum(v10);
                    if(two_cols) c11=horizontal_sum(v11);
                }
            } else {
                __m256d v00=_mm256_setzero_pd(), v01=_mm256_setzero_pd();
                __m256d v10=_mm256_setzero_pd(), v11=_mm256_setzero_pd();
                for(;p+W<=k;p+=W) {
                    const __m256d av0=_mm256_loadu_pd(ap+i*k+p);
                    const __m256d bv0=_mm256_loadu_pd(bp+j*k+p);
                    const __m256d av1=two_rows
                        ? _mm256_loadu_pd(ap+(i+1)*k+p) : _mm256_setzero_pd();
                    const __m256d bv1=two_cols
                        ? _mm256_loadu_pd(bp+(j+1)*k+p) : _mm256_setzero_pd();
                    v00=_mm256_fmadd_pd(av0,bv0,v00);
                    if(two_cols) v01=_mm256_fmadd_pd(av0,bv1,v01);
                    if(two_rows) {
                        v10=_mm256_fmadd_pd(av1,bv0,v10);
                        if(two_cols) v11=_mm256_fmadd_pd(av1,bv1,v11);
                    }
                }
                c00=horizontal_sum(v00);
                if(two_cols) c01=horizontal_sum(v01);
                if(two_rows) {
                    c10=horizontal_sum(v10);
                    if(two_cols) c11=horizontal_sum(v11);
                }
            }
            // Scalar K tail; preserve the same ascending reduction order.
            for(;p<k;++p) {
                const T a0=ap[i*k+p], b0=bp[j*k+p];
                c00+=a0*b0;
                if(two_cols) c01+=a0*bp[(j+1)*k+p];
                if(two_rows) {
                    const T a1=ap[(i+1)*k+p];
                    c10+=a1*b0;
                    if(two_cols) c11+=a1*bp[(j+1)*k+p];
                }
            }
            cp[i*n+j]=c00;
            if(two_cols) cp[i*n+j+1]=c01;
            if(two_rows) {
                cp[(i+1)*n+j]=c10;
                if(two_cols) cp[(i+1)*n+j+1]=c11;
            }
        }
    }
    return out;
}

// Register-only gather variant: RHS lanes are gathered directly from the
// transposed backing store. Accumulators stay in SIMD registers; no temporary
// lane arrays or stack-based vector assembly are used in the K loop.
template<class T>
rcc::Tensor<T> microkernel_register_gather_2xN(const rcc::Tensor<T>& a,
                                                const rcc::Tensor<T>& bt) {
    constexpr std::size_t W=std::is_same_v<T,float>?8:4;
    const auto m=a.shape()[0], k=a.shape()[1], n=bt.shape()[1];
    auto out=rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m,n});
    const T* ap=a.data_ptr();
    const auto& l=rcc::detail::TensorAccess<T>::layout(bt);
    const T* bp=rcc::detail::TensorAccess<T>::storage_data(bt)+static_cast<std::size_t>(l.offset());
    T* cp=out.data_ptr();
    if (k > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) /
                std::max<std::size_t>(n,1))
        throw std::overflow_error("gather index exceeds int32 range");
    for(std::size_t i=0;i<m;i+=2) {
        const bool two=i+1<m;
        std::size_t j=0;
        for(; n-j>=W; j+=W) {
            if constexpr(std::is_same_v<T,float>) {
                const __m256i index=_mm256_setr_epi32(
                    static_cast<int>(0*k),static_cast<int>(1*k),static_cast<int>(2*k),static_cast<int>(3*k),
                    static_cast<int>(4*k),static_cast<int>(5*k),static_cast<int>(6*k),static_cast<int>(7*k));
                __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
                const T* rhs=bp+j*k;
                for(std::size_t p=0;p<k;++p) {
                    const __m256 b=_mm256_i32gather_ps(rhs+p,index,4);
                    acc0=_mm256_fmadd_ps(_mm256_set1_ps(ap[i*k+p]),b,acc0);
                    if(two) acc1=_mm256_fmadd_ps(_mm256_set1_ps(ap[(i+1)*k+p]),b,acc1);
                }
                _mm256_storeu_ps(cp+i*n+j,acc0);
                if(two) _mm256_storeu_ps(cp+(i+1)*n+j,acc1);
            } else {
                const __m128i index=_mm_setr_epi32(
                    static_cast<int>(0*k),static_cast<int>(1*k),
                    static_cast<int>(2*k),static_cast<int>(3*k));
                __m256d acc0=_mm256_setzero_pd(), acc1=_mm256_setzero_pd();
                const T* rhs=bp+j*k;
                for(std::size_t p=0;p<k;++p) {
                    const __m256d b=_mm256_i32gather_pd(rhs+p,index,8);
                    acc0=_mm256_fmadd_pd(_mm256_set1_pd(ap[i*k+p]),b,acc0);
                    if(two) acc1=_mm256_fmadd_pd(_mm256_set1_pd(ap[(i+1)*k+p]),b,acc1);
                }
                _mm256_storeu_pd(cp+i*n+j,acc0);
                if(two) _mm256_storeu_pd(cp+(i+1)*n+j,acc1);
            }
        }
        // Scalar tail: no temporary arrays; benchmark shapes use full SIMD tiles.
        for(;j<n;++j) {
            T x0{},x1{};
            for(std::size_t p=0;p<k;++p) {
                const T b=bp[j*k+p];
                x0+=ap[i*k+p]*b;
                if(two) x1+=ap[(i+1)*k+p]*b;
            }
            cp[i*n+j]=x0;
            if(two) cp[(i+1)*n+j]=x1;
        }
    }
    return out;
}

template<class T>
int run(std::size_t m,std::size_t k,std::size_t n,const std::string& path,int mode) {
    auto a=matrix<T>(m,k,11); auto rhs=matrix<T>(n,k,17); auto bt=rhs.transpose();
    auto kernel=[&]{if(mode==2) return microkernel_2x2_dot(a,bt); if(mode==1) return microkernel_register_gather_2xN(a,bt); return microkernel_2xN(a,bt);};
    (void)kernel();
    auto t0=clock_type::now(); auto out=kernel(); auto t1=clock_type::now();
    const double us=std::chrono::duration<double,std::micro>(t1-t0).count();
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    if(!f) throw std::runtime_error("cannot open output");
    if (out.size() != 0)
        f.write(reinterpret_cast<const char*>(out.data_ptr()),static_cast<std::streamsize>(out.size()*sizeof(T)));
    if(!f) throw std::runtime_error("cannot write output");
    std::cout<<std::setprecision(12)<<"{\"kernel\":\""
      <<(mode==2 ? "register_dot_2x2" : (mode==1 ? "register_gather_2x" : "microkernel_2x"))
      <<(std::is_same_v<T,float>?8:4)
      <<"\",\"dtype\":\""<<(sizeof(T)==4?"f32":"f64")<<"\",\"m\":"<<m<<",\"k\":"<<k
      <<",\"n\":"<<n<<",\"elapsed_us\":"<<us<<",\"output_allocation_timed\":true}\n";
    return 0;
}
}
int main(int argc,char**argv) {
    try {
        if(argc!=7 || (std::string(argv[1])!="--run" && std::string(argv[1])!="--run-register" && std::string(argv[1])!="--run-tile")) {
            std::cerr<<"usage: benchmark_matmul_haswell_microkernel --run|--run-register|--run-tile f32|f64 M K N output.bin\n"; return 2;
        }
        auto m=std::stoull(argv[3]),k=std::stoull(argv[4]),n=std::stoull(argv[5]);
        if(argv[2]==std::string("f32")) return run<float>(m,k,n,argv[6],std::string(argv[1])=="--run-tile" ? 2 : (std::string(argv[1])=="--run-register" ? 1 : 0));
        if(argv[2]==std::string("f64")) return run<double>(m,k,n,argv[6],std::string(argv[1])=="--run-tile" ? 2 : (std::string(argv[1])=="--run-register" ? 1 : 0));
        throw std::runtime_error("dtype must be f32 or f64");
    } catch(const std::exception&e) { std::cerr<<e.what()<<'\n'; return 1; }
}