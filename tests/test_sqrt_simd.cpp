#include "rcc/operations.hpp"
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>
template<typename T> void check_sqrt_values() {
 using namespace rcc;
 const T inf=std::numeric_limits<T>::infinity(), nan=std::numeric_limits<T>::quiet_NaN();
 const std::vector<T> values={T(0),T(-0.0),T(.25),T(1),T(2),T(4),T(9),T(16),T(25),T(100),T(.125),inf,-T(1),nan,T(7),T(81),T(121)};
 Tensor<T> input({values.size()},values); const auto output=sqrt(input);
 assert(output.shape()==input.shape() && output.is_contiguous());
 for(std::size_t i=0;i<values.size();++i){const T expected=std::sqrt(values[i]), actual=output.at({i}); if(std::isnan(expected)) assert(std::isnan(actual)); else {assert(actual==expected); if(expected==T(0)) assert(std::signbit(actual)==std::signbit(expected));}}
 for(std::size_t count=0;count<=19;++count){std::vector<T> tail_values(count); for(std::size_t i=0;i<count;++i) tail_values[i]=static_cast<T>(i+1); Tensor<T> tail({count},tail_values); const auto result=sqrt(tail); assert(result.size()==count); for(std::size_t i=0;i<count;++i) assert(result.at({i})==std::sqrt(tail_values[i]));}
}
int main(){
 check_sqrt_values<float>(); check_sqrt_values<double>();
 rcc::Tensor<int> integers({4},{1,4,9,16}); const auto integer_roots=rcc::sqrt(integers);
 static_assert(std::is_same_v<std::decay_t<decltype(integer_roots)>,rcc::Tensor<double>>);
 assert(integer_roots.at({0})==1.0 && integer_roots.at({3})==4.0);
 rcc::Tensor<float> stepped_source({9},{1,4,9,16,25,36,49,64,81});
 const auto stepped_view=stepped_source.slice(0,0,9,2); const auto stepped_result=rcc::sqrt(stepped_view);
 assert(!stepped_view.is_contiguous()); for(std::size_t i=0;i<stepped_view.size();++i) assert(stepped_result.at({i})==std::sqrt(stepped_view.at({i})));
 rcc::Tensor<float> source({5,7},{1,4,9,16,25,36,49,64,81,100,121,144,169,196,225,256,289,324,361,400,441,484,529,576,625,676,729,784,841,900,961,1024,1089,1156,1225});
 const auto view=source.transpose(); const auto result=rcc::sqrt(view); assert(result.is_fortran_contiguous()&&!result.is_contiguous());
 for(std::size_t r=0;r<view.shape()[0];++r) for(std::size_t c=0;c<view.shape()[1];++c) assert(result.at({r,c})==std::sqrt(view.at({r,c})));
 std::cout<<"SQRT SIMD FLOAT32/FLOAT64: OK\nSQRT INTEGER PROMOTION: OK\nSQRT STRIDED FALLBACK: OK\nSQRT TAILS/EDGE CASES: OK\nSQRT FORTRAN LAYOUT: OK\n";
}
