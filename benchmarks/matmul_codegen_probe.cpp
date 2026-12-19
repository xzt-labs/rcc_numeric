#include <array>
#include <cstddef>
#if defined(__GNUC__) || defined(__clang__)
#define RCC_NOINLINE __attribute__((noinline))
#else
#define RCC_NOINLINE
#endif
template <typename T>
RCC_NOINLINE void matmul_ikj(const T* a,const T* b,T* c,std::size_t m,std::size_t k,std::size_t n) {
 for(std::size_t i=0;i<m;++i) for(std::size_t p=0;p<k;++p) {
  const T av=a[i*k+p];
  for(std::size_t j=0;j<n;++j) c[i*n+j]+=av*b[p*n+j];
 }
}
template <std::size_t W,typename T>
RCC_NOINLINE void matmul_multi_output(const T* a,const T* b,T* c,std::size_t m,std::size_t k,std::size_t n) {
 for(std::size_t i=0;i<m;++i) for(std::size_t j0=0;j0<n;j0+=W) {
  const std::size_t active=(n-j0<W)?n-j0:W;
  std::array<T,W> acc{};
  for(std::size_t p=0;p<k;++p) {
   const T av=a[i*k+p];
   for(std::size_t lane=0;lane<active;++lane) acc[lane]+=av*b[p*n+j0+lane];
  }
  for(std::size_t lane=0;lane<active;++lane) c[i*n+j0+lane]=acc[lane];
 }
}
extern "C" {
#define PROBE(NAME,TYPE,BODY) RCC_NOINLINE void NAME(const TYPE*a,const TYPE*b,TYPE*c,std::size_t m,std::size_t k,std::size_t n){BODY;}
PROBE(rcc_probe_ikj_f32,float,matmul_ikj(a,b,c,m,k,n))
PROBE(rcc_probe_ikj_f64,double,matmul_ikj(a,b,c,m,k,n))
PROBE(rcc_probe_width4_f32,float,matmul_multi_output<4>(a,b,c,m,k,n))
PROBE(rcc_probe_width8_f32,float,matmul_multi_output<8>(a,b,c,m,k,n))
PROBE(rcc_probe_width16_f32,float,matmul_multi_output<16>(a,b,c,m,k,n))
PROBE(rcc_probe_width4_f64,double,matmul_multi_output<4>(a,b,c,m,k,n))
PROBE(rcc_probe_width8_f64,double,matmul_multi_output<8>(a,b,c,m,k,n))
PROBE(rcc_probe_width16_f64,double,matmul_multi_output<16>(a,b,c,m,k,n))
#undef PROBE
}
