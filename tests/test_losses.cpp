#include "rcc/losses.hpp"
#include <cassert>
#include <cmath>
int main(){
 rcc::autodiff::Variable logits(rcc::Tensor<double>({2,3},{2,1,0,0,1,2}));
 rcc::autodiff::Variable target(rcc::Tensor<double>({2,3},{1,0,0,0,0,1}),false);
 auto loss=rcc::losses::cross_entropy(logits,target);assert(std::isfinite(loss.data().at({})));loss.backward();
 assert(logits.grad().at({0,0})<0&&logits.grad().at({1,2})<0);
 rcc::autodiff::Variable p(rcc::Tensor<double>({2},{1,3})),y(rcc::Tensor<double>({2},{2,2}),false);
 auto m=rcc::losses::mse(p,y);m.backward();assert(std::abs(p.grad().at({0})+1)<1e-12&&std::abs(p.grad().at({1})-1)<1e-12);
}
