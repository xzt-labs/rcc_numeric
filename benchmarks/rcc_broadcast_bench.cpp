#include "rcc/operations.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
using Clock = std::chrono::steady_clock;
struct BenchConfig { std::size_t r2, r3, r4, r5, rp; int warmups, repeats; };
BenchConfig config() {
    const char* value = std::getenv("RCC_BENCH_SIZE");
    const std::string size = value ? value : "small";
    if (size == "small") return {256, 32, 8, 8, 64, 3, 9};
    if (size == "medium") return {4096, 512, 128, 128, 1024, 2, 5};
    if (size == "large") return {16384, 2048, 512, 512, 4096, 1, 3};
    if (size == "xlarge") return {65536, 8192, 2048, 2048, 16384, 1, 3};
    throw std::runtime_error("RCC_BENCH_SIZE must be small, medium, large or xlarge");
}
bool selected(const char* dtype, const char* name) {
    const char* d = std::getenv("RCC_BENCH_DTYPE");
    const char* c = std::getenv("RCC_BENCH_CASE");
    return (!d || std::string(d) == dtype) && (!c || std::string(c) == name);
}
template<class F> std::pair<double,long double> measure(F&& fn,const BenchConfig& cfg) {
    for(int i=0;i<cfg.warmups;++i){auto out=fn();(void)out;}
    std::vector<double> samples; samples.reserve(static_cast<std::size_t>(cfg.repeats));
    long double checksum=0;
    for(int i=0;i<cfg.repeats;++i){
        auto start=Clock::now(); auto out=fn(); auto stop=Clock::now();
        samples.push_back(std::chrono::duration<double,std::micro>(stop-start).count());
        const auto* p=out.data_ptr();
        for(std::size_t j=0;j<out.size();++j) checksum+=static_cast<long double>(p[j]);
    }
    std::sort(samples.begin(),samples.end());
    return {samples[samples.size()/2],checksum/static_cast<long double>(cfg.repeats)};
}
template<class T,class F> void emit(const char* dtype,const char* name,std::size_t n,const BenchConfig& cfg,F&& fn){
    if(!selected(dtype,name)) return;
    auto result=measure(std::forward<F>(fn),cfg);
    std::cout<<dtype<<','<<name<<','<<n<<','<<std::setprecision(12)<<result.first<<','<<std::setprecision(20)<<result.second<<'\n';
}
template<class T> void run_dtype(const char* dtype,const BenchConfig& c){
    if(selected(dtype,"2d_trailing_vector")) {rcc::Tensor<T> a({c.r2,256}),b({256});a.fill(T(1.25));b.fill(T(2.5));emit<T>(dtype,"2d_trailing_vector",c.r2*256,c,[&]{return rcc::add(a,b);});}
    if(selected(dtype,"2d_two_axis")) {rcc::Tensor<T> a({c.r2,1}),b({1,256});a.fill(T(1.25));b.fill(T(2.5));emit<T>(dtype,"2d_two_axis",c.r2*256,c,[&]{return rcc::add(a,b);});}
    if(selected(dtype,"3d_trailing_vector")) {rcc::Tensor<T> a({c.r3,32,64}),b({64});a.fill(T(1.25));b.fill(T(2.5));emit<T>(dtype,"3d_trailing_vector",c.r3*32*64,c,[&]{return rcc::add(a,b);});}
    if(selected(dtype,"3d_leading_axis")) {rcc::Tensor<T> a({c.r3,32,64}),b({c.r3,1,1});a.fill(T(1.25));b.fill(T(2.5));emit<T>(dtype,"3d_leading_axis",c.r3*32*64,c,[&]{return rcc::add(a,b);});}
    if(selected(dtype,"4d_multi_axis")) {rcc::Tensor<T> a({c.r4,1,32,1}),b({1,16,1,16});a.fill(T(1.25));b.fill(T(2.5));emit<T>(dtype,"4d_multi_axis",c.r4*8192,c,[&]{return rcc::add(a,b);});}
    if(selected(dtype,"5d_multi_axis")) {rcc::Tensor<T> a({c.r5,1,16,1,8}),b({1,8,1,8,1});a.fill(T(1.25));b.fill(T(2.5));emit<T>(dtype,"5d_multi_axis",c.r5*8192,c,[&]{return rcc::add(a,b);});}
    if(selected(dtype,"3d_permuted_view")) {rcc::Tensor<T> a({16,c.rp,64}),b({64});a.fill(T(1.25));b.fill(T(2.5));auto p=a.permute({1,0,2});emit<T>(dtype,"3d_permuted_view",c.rp*1024,c,[&]{return rcc::add(p,b);});}
}
int main(){try{auto c=config();std::cout<<"dtype,case,elements,median_us,checksum\n";run_dtype<float>("float32",c);run_dtype<double>("float64",c);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}return 0;}
