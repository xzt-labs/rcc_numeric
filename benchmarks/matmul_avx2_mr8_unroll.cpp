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
using Clock=std::chrono::steady_clock;
volatile double sink=0.0;
template<class T> using Kernel=void(*)(const T*,const T*,T*,std::size_t,std::size_t,std::size_t);
template<class T> void baseline(const T*a,const T*b,T*c,std::size_t m,std::size_t k,std::size_t n){
 for(std::size_t i=0;i<m;++i)for(std::size_t p=0;p<k;++p){T av=a[i*k+p];for(std::size_t j=0;j<n;++j)c[i*n+j]+=av*b[p*n+j];}
}
void edges32(const float*a,const float*b,float*c,std::size_t m,std::size_t k,std::size_t n,std::size_t cm,std::size_t cn){
 for(std::size_t r=0;r<cm;++r)for(std::size_t j=cn;j<n;++j){float s=0;for(std::size_t p=0;p<k;++p)s+=a[r*k+p]*b[p*n+j];c[r*n+j]=s;}
 for(std::size_t r=cm;r<m;++r)for(std::size_t j=0;j<n;++j){float s=0;for(std::size_t p=0;p<k;++p)s+=a[r*k+p]*b[p*n+j];c[r*n+j]=s;}
}
void edges64(const double*a,const double*b,double*c,std::size_t m,std::size_t k,std::size_t n,std::size_t cm,std::size_t cn){
 for(std::size_t r=0;r<cm;++r)for(std::size_t j=cn;j<n;++j){double s=0;for(std::size_t p=0;p<k;++p)s+=a[r*k+p]*b[p*n+j];c[r*n+j]=s;}
 for(std::size_t r=cm;r<m;++r)for(std::size_t j=0;j<n;++j){double s=0;for(std::size_t p=0;p<k;++p)s+=a[r*k+p]*b[p*n+j];c[r*n+j]=s;}
}
void mr8_f32(const float*a,const float*b,float*c,std::size_t m,std::size_t k,std::size_t n){
 constexpr std::size_t MR=8,NR=8;
 for(std::size_t i=0;i+MR<=m;i+=MR)for(std::size_t j=0;j+NR<=n;j+=NR){
  __m256 acc[MR];for(auto&v:acc)v=_mm256_setzero_ps();
  for(std::size_t p=0;p<k;++p){__m256 bv=_mm256_loadu_ps(b+p*n+j);for(std::size_t r=0;r<MR;++r)acc[r]=_mm256_fmadd_ps(_mm256_set1_ps(a[(i+r)*k+p]),bv,acc[r]);}
  for(std::size_t r=0;r<MR;++r)_mm256_storeu_ps(c+(i+r)*n+j,acc[r]);
 } edges32(a,b,c,m,k,n,m-m%MR,n-n%NR);
}
void mr8_f64(const double*a,const double*b,double*c,std::size_t m,std::size_t k,std::size_t n){
 constexpr std::size_t MR=8,NR=4;
 for(std::size_t i=0;i+MR<=m;i+=MR)for(std::size_t j=0;j+NR<=n;j+=NR){
  __m256d acc[MR];for(auto&v:acc)v=_mm256_setzero_pd();
  for(std::size_t p=0;p<k;++p){__m256d bv=_mm256_loadu_pd(b+p*n+j);for(std::size_t r=0;r<MR;++r)acc[r]=_mm256_fmadd_pd(_mm256_set1_pd(a[(i+r)*k+p]),bv,acc[r]);}
  for(std::size_t r=0;r<MR;++r)_mm256_storeu_pd(c+(i+r)*n+j,acc[r]);
 } edges64(a,b,c,m,k,n,m-m%MR,n-n%NR);
}
// Load U consecutive B vectors before consuming them; keep eight output accumulators.
template<std::size_t U> void mr8u_f32(const float*a,const float*b,float*c,std::size_t m,std::size_t k,std::size_t n){
 static_assert(U==2||U==4);constexpr std::size_t MR=8,NR=8;
 for(std::size_t i=0;i+MR<=m;i+=MR)for(std::size_t j=0;j+NR<=n;j+=NR){
  __m256 acc[MR];for(auto&v:acc)v=_mm256_setzero_ps();std::size_t p=0;
  for(;p+U<=k;p+=U){__m256 bv[U];for(std::size_t q=0;q<U;++q)bv[q]=_mm256_loadu_ps(b+(p+q)*n+j);
   for(std::size_t q=0;q<U;++q)for(std::size_t r=0;r<MR;++r)acc[r]=_mm256_fmadd_ps(_mm256_set1_ps(a[(i+r)*k+p+q]),bv[q],acc[r]);}
  for(;p<k;++p){__m256 bv=_mm256_loadu_ps(b+p*n+j);for(std::size_t r=0;r<MR;++r)acc[r]=_mm256_fmadd_ps(_mm256_set1_ps(a[(i+r)*k+p]),bv,acc[r]);}
  for(std::size_t r=0;r<MR;++r)_mm256_storeu_ps(c+(i+r)*n+j,acc[r]);
 }edges32(a,b,c,m,k,n,m-m%MR,n-n%NR);
}
template<std::size_t U> void mr8u_f64(const double*a,const double*b,double*c,std::size_t m,std::size_t k,std::size_t n){
 static_assert(U==2||U==4);constexpr std::size_t MR=8,NR=4;
 for(std::size_t i=0;i+MR<=m;i+=MR)for(std::size_t j=0;j+NR<=n;j+=NR){
  __m256d acc[MR];for(auto&v:acc)v=_mm256_setzero_pd();std::size_t p=0;
  for(;p+U<=k;p+=U){__m256d bv[U];for(std::size_t q=0;q<U;++q)bv[q]=_mm256_loadu_pd(b+(p+q)*n+j);
   for(std::size_t q=0;q<U;++q)for(std::size_t r=0;r<MR;++r)acc[r]=_mm256_fmadd_pd(_mm256_set1_pd(a[(i+r)*k+p+q]),bv[q],acc[r]);}
  for(;p<k;++p){__m256d bv=_mm256_loadu_pd(b+p*n+j);for(std::size_t r=0;r<MR;++r)acc[r]=_mm256_fmadd_pd(_mm256_set1_pd(a[(i+r)*k+p]),bv,acc[r]);}
  for(std::size_t r=0;r<MR;++r)_mm256_storeu_pd(c+(i+r)*n+j,acc[r]);
 }edges64(a,b,c,m,k,n,m-m%MR,n-n%NR);
}
template<class T> double checksum(const std::vector<T>&v){double s=0;for(std::size_t i=0;i<v.size();++i)s+=double(v[i])*(1.0+(i%17)/17.0);return s;}
double median(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class T> bool run(std::size_t m,std::size_t k,std::size_t n,const char*type){
 std::vector<T>a(m*k),b(k*n);std::array<std::vector<T>,4>o={std::vector<T>(m*n),std::vector<T>(m*n),std::vector<T>(m*n),std::vector<T>(m*n)};
 for(std::size_t x=0;x<a.size();++x)a[x]=T((int(x%31)-15)/16.0);for(std::size_t x=0;x<b.size();++x)b[x]=T((int(x%29)-14)/15.0);
 std::array<Kernel<T>,4>fn{};const char*names[]={"baseline","mr8","mr8_u2","mr8_u4"};
 if constexpr(std::is_same<T,float>::value)fn={baseline<T>,mr8_f32,mr8u_f32<2>,mr8u_f32<4>};
 else fn={baseline<T>,mr8_f64,mr8u_f64<2>,mr8u_f64<4>};
 for(std::size_t v=0;v<4;++v){std::fill(o[v].begin(),o[v].end(),T(0));fn[v](a.data(),b.data(),o[v].data(),m,k,n);}
 std::array<double,4>err{},cd{};std::array<bool,4>pass={true,true,true,true};
 for(std::size_t v=1;v<4;++v){for(std::size_t x=0;x<o[0].size();++x){double ref=double(o[0][x]),got=double(o[v][x]);if(!std::isfinite(ref)||!std::isfinite(got)){err[v]=std::numeric_limits<double>::infinity();continue;}err[v]=std::max(err[v],std::abs(ref-got)/std::max(1.0,std::abs(ref)));}cd[v]=std::abs(checksum(o[0])-checksum(o[v]));pass[v]=err[v]<=(std::is_same<T,float>::value?1e-5:1e-12)&&std::isfinite(cd[v]);}
 std::array<std::vector<double>,4>samples;for(int round=0;round<7;++round)for(std::size_t off=0;off<4;++off){std::size_t v=(off+std::size_t(round))%4;std::fill(o[v].begin(),o[v].end(),T(0));auto t0=Clock::now();fn[v](a.data(),b.data(),o[v].data(),m,k,n);auto t1=Clock::now();samples[v].push_back(std::chrono::duration<double,std::micro>(t1-t0).count());sink+=checksum(o[v]);}
 double base=median(samples[0]),ref8=median(samples[1]);std::cout<<type<<" "<<m<<"x"<<k<<"x"<<n<<" baseline_us="<<std::fixed<<std::setprecision(2)<<base<<" mr8_us="<<ref8<<" mr8_speedup="<<base/ref8;
 for(std::size_t v=2;v<4;++v){double us=median(samples[v]);std::cout<<" "<<names[v]<<"_us="<<us<<" speedup_vs_mr8="<<ref8/us<<" speedup_vs_base="<<base/us<<" scaled_error="<<std::scientific<<err[v]<<" checksum_delta="<<cd[v]<<" validation="<<(pass[v]?"PASS":"FAIL");}
 std::cout<<std::endl;return pass[1]&&pass[2]&&pass[3];
}
}
int main(){
 std::cout<<"MR8 K-unroll U=1/2/4; AVX2/FMA; preallocated outputs; kernel-only timing; 7 interleaved rounds"<<std::endl;
 const std::size_t shapes[][3]={{48,64,40},{96,96,80},{160,160,128},{256,256,256},{384,256,384},{512,512,512},{53,67,43},{17,19,13},{3,5,7}};
 bool ok=true;for(const auto&s:shapes){ok=run<float>(s[0],s[1],s[2],"f32")&&ok;ok=run<double>(s[0],s[1],s[2],"f64")&&ok;}
 std::cout<<"validation="<<(ok?"PASS":"FAIL")<<" sink="<<sink<<std::endl;return ok?0:1;
}
