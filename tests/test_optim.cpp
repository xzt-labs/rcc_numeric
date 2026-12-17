#include "rcc/optim.hpp"
#include <cassert>
#include <cmath>
int main(){rcc::autodiff::Variable p(rcc::Tensor<double>({2},{1,2}));rcc::autodiff::Variable t(rcc::Tensor<double>({2},{2,4}),false);rcc::autodiff::sum(rcc::autodiff::multiply(p,t)).backward();rcc::optim::SGD s(.1);s.step(p);assert(std::abs(p.data().at({0})-.8)<1e-12);p.zero_grad();rcc::autodiff::sum(p).backward();rcc::optim::Adam a(.01);a.step(p);assert(p.data().at({0})<.8);}
