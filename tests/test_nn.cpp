#include "rcc/nn.hpp"
#include <cassert>
#include <cmath>
int main(){rcc::Tensor<double>x({2,2},{-1,0,1,2});auto r=rcc::nn::relu(x);assert(r.at({0,0})==0&&r.at({1,1})==2);auto s=rcc::nn::sigmoid(x);assert(std::abs(s.at({1,1})-0.8807970779)<1e-8);auto p=rcc::nn::softmax(x);assert(std::abs(p.at({0,0})+p.at({0,1})-1)<1e-12);assert(rcc::nn::mse_loss(x,x)==0);}
