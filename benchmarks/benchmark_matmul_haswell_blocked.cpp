#include "rcc/linalg.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;

template<class T>
rcc::Tensor<T> matrix(std::size_t rows, std::size_t cols, std::size_t seed) {
    std::vector<T> values(rows * cols);
    for (std::size_t i=0; i<values.size(); ++i)
        values[i] = static_cast<T>(static_cast<int>((i*37+seed*19)%101)-50) / T(101);
    return rcc::Tensor<T>({rows,cols},std::move(values));
}

inline float horizontal_sum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v,1));
    s = _mm_hadd_ps(s,s);
    s = _mm_hadd_ps(s,s);
    return _mm_cvtss_f32(s);
}
inline double horizontal_sum(__m256d v) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v,1));
    s = _mm_hadd_pd(s,s);
    s = _mm_hadd_pd(s,s);
    return _mm_cvtsd_f64(s);
}

// MR x NR output microtile. K is vectorized; A vectors are reused across
// NR columns and B vectors across MR rows. This is benchmark-only.
template<class T, std::size_t MR, std::size_t NR>
rcc::Tensor<T> blocked_kernel(const rcc::Tensor<T>& a,
                              const rcc::Tensor<T>& bt,
                              std::size_t block_m,
                              std::size_t block_n) {
    constexpr std::size_t W = std::is_same_v<T,float> ? 8 : 4;
    const std::size_t m=a.shape()[0], k=a.shape()[1], n=bt.shape()[1];
    auto out=rcc::detail::TensorAccess<T>::make_uninitialized_contiguous({m,n});
    if (m==0 || n==0) return out;
    if (k==0) {
        std::fill_n(out.data_ptr(),out.size(),T{});
        return out;
    }
    const T* ap=a.data_ptr();
    const auto& layout=rcc::detail::TensorAccess<T>::layout(bt);
    const T* bp=rcc::detail::TensorAccess<T>::storage_data(bt)
               +static_cast<std::size_t>(layout.offset());
    T* cp=out.data_ptr();

    // block_m/block_n=0 selects one whole-matrix block (unblocked baseline).
    const std::size_t bm=block_m ? block_m : std::max<std::size_t>(m,1);
    const std::size_t bn=block_n ? block_n : std::max<std::size_t>(n,1);

    for (std::size_t i0=0; i0<m; i0+=bm) {
        const std::size_t i_end=std::min(m,i0+bm);
        for (std::size_t j0=0; j0<n; j0+=bn) {
            const std::size_t j_end=std::min(n,j0+bn);
            for (std::size_t i=i0; i<i_end; i+=MR) {
                const std::size_t rows=std::min<std::size_t>(MR,i_end-i);
                for (std::size_t j=j0; j<j_end; j+=NR) {
                    const std::size_t cols=std::min<std::size_t>(NR,j_end-j);
                    std::array<T,MR*NR> scalar{};
                    if constexpr (std::is_same_v<T,float>) {
                        std::array<__m256,MR*NR> acc;
                        for (auto& v:acc) v=_mm256_setzero_ps();
                        std::size_t p=0;
                        for (;p+W<=k;p+=W) {
                            std::array<__m256,MR> av;
                            std::array<__m256,NR> bv;
                            for (std::size_t r=0;r<rows;++r)
                                av[r]=_mm256_loadu_ps(ap+(i+r)*k+p);
                            for (std::size_t r=rows;r<MR;++r)
                                av[r]=_mm256_setzero_ps();
                            for (std::size_t c=0;c<cols;++c)
                                bv[c]=_mm256_loadu_ps(bp+(j+c)*k+p);
                            for (std::size_t c=cols;c<NR;++c)
                                bv[c]=_mm256_setzero_ps();
                            for (std::size_t r=0;r<rows;++r)
                                for (std::size_t c=0;c<cols;++c)
                                    acc[r*NR+c]=_mm256_fmadd_ps(av[r],bv[c],acc[r*NR+c]);
                        }
                        for (std::size_t r=0;r<rows;++r)
                            for (std::size_t c=0;c<cols;++c)
                                scalar[r*NR+c]=horizontal_sum(acc[r*NR+c]);
                        for (;p<k;++p)
                            for (std::size_t r=0;r<rows;++r)
                                for (std::size_t c=0;c<cols;++c)
                                    scalar[r*NR+c]+=ap[(i+r)*k+p]*bp[(j+c)*k+p];
                    } else {
                        std::array<__m256d,MR*NR> acc;
                        for (auto& v:acc) v=_mm256_setzero_pd();
                        std::size_t p=0;
                        for (;p+W<=k;p+=W) {
                            std::array<__m256d,MR> av;
                            std::array<__m256d,NR> bv;
                            for (std::size_t r=0;r<rows;++r)
                                av[r]=_mm256_loadu_pd(ap+(i+r)*k+p);
                            for (std::size_t r=rows;r<MR;++r)
                                av[r]=_mm256_setzero_pd();
                            for (std::size_t c=0;c<cols;++c)
                                bv[c]=_mm256_loadu_pd(bp+(j+c)*k+p);
                            for (std::size_t c=cols;c<NR;++c)
                                bv[c]=_mm256_setzero_pd();
                            for (std::size_t r=0;r<rows;++r)
                                for (std::size_t c=0;c<cols;++c)
                                    acc[r*NR+c]=_mm256_fmadd_pd(av[r],bv[c],acc[r*NR+c]);
                        }
                        for (std::size_t r=0;r<rows;++r)
                            for (std::size_t c=0;c<cols;++c)
                                scalar[r*NR+c]=horizontal_sum(acc[r*NR+c]);
                        for (;p<k;++p)
                            for (std::size_t r=0;r<rows;++r)
                                for (std::size_t c=0;c<cols;++c)
                                    scalar[r*NR+c]+=ap[(i+r)*k+p]*bp[(j+c)*k+p];
                    }
                    for (std::size_t r=0;r<rows;++r)
                        for (std::size_t c=0;c<cols;++c)
                            cp[(i+r)*n+j+c]=scalar[r*NR+c];
                }
            }
        }
    }
    return out;
}

template<class T, std::size_t MR, std::size_t NR>
int run(std::size_t m,std::size_t k,std::size_t n,
        std::size_t bm,std::size_t bn,const std::string& path) {
    auto a=matrix<T>(m,k,11);
    auto rhs=matrix<T>(n,k,17);
    auto bt=rhs.transpose();
    auto kernel=[&]{return blocked_kernel<T,MR,NR>(a,bt,bm,bn);};
    (void)kernel();
    const auto t0=clock_type::now();
    auto out=kernel();
    const auto t1=clock_type::now();
    const double us=std::chrono::duration<double,std::micro>(t1-t0).count();
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    if(!f) throw std::runtime_error("cannot open output");
    if(out.size()) f.write(reinterpret_cast<const char*>(out.data_ptr()),
                           static_cast<std::streamsize>(out.size()*sizeof(T)));
    if(!f) throw std::runtime_error("cannot write output");
    std::cout<<std::setprecision(12)
      <<"{\"kernel\":\"tile"<<MR<<"x"<<NR<<"\",\"dtype\":\""
      <<(std::is_same_v<T,float>?"f32":"f64")<<"\",\"m\":"<<m
      <<",\"k\":"<<k<<",\"n\":"<<n<<",\"block_m\":"<<bm
      <<",\"block_n\":"<<bn<<",\"elapsed_us\":"<<us
      <<",\"output_allocation_timed\":true}\n";
    return 0;
}
}

int main(int argc,char**argv) {
    try {
        if(argc!=10) {
            std::cerr<<"usage: benchmark_matmul_haswell_blocked f32|f64 MR NR BM BN M K N output.bin\n";
            return 2;
        }
        const std::string dtype=argv[1];
        const auto mr=std::stoul(argv[2]), nr=std::stoul(argv[3]);
        const auto bm=std::stoull(argv[4]), bn=std::stoull(argv[5]);
        const auto m=std::stoull(argv[6]), k=std::stoull(argv[7]), n=std::stoull(argv[8]);
        const std::string path=argv[9];
        if(dtype=="f32") {
            if(mr==2 && nr==2) return run<float,2,2>(m,k,n,bm,bn,path);
            if(mr==2 && nr==4) return run<float,2,4>(m,k,n,bm,bn,path);
            if(mr==4 && nr==2) return run<float,4,2>(m,k,n,bm,bn,path);
        } else if(dtype=="f64") {
            if(mr==2 && nr==2) return run<double,2,2>(m,k,n,bm,bn,path);
            if(mr==2 && nr==4) return run<double,2,4>(m,k,n,bm,bn,path);
            if(mr==4 && nr==2) return run<double,4,2>(m,k,n,bm,bn,path);
        } else {
            throw std::runtime_error("dtype must be f32 or f64");
        }
        throw std::runtime_error("supported microtiles are 2x2, 2x4, and 4x2");
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
