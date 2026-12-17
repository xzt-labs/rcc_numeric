#include "rcc/serialization.hpp"
#include <cassert>
#include <cstdio>
int main(){const char*path="rcc_tensor_test.bin";rcc::Tensor<double>x({2,2},{1,2,3,4});rcc::io::save_tensor(x,path);auto y=rcc::io::load_tensor<double>(path);assert(y.shape()==x.shape()&&y.at({1,0})==3);std::remove(path);}
