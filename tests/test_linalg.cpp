#include "rcc/linalg.hpp"
#include <cassert>
#include <cmath>
int main(){rcc::Tensor<double>a({2,3},{1,2,3,4,5,6}),b({3,2},{7,8,9,10,11,12});auto c=rcc::matmul(a,b);assert(c.at({0,0})==58&&c.at({1,1})==154);assert(rcc::sum_all(a)==21);assert(rcc::mean_all(a)==3.5);rcc::Tensor<double>x({2},{1,2});assert(rcc::dot(x,x)==5);auto r=rcc::sum_axis(a,0);assert(r.at({2})==9);}
