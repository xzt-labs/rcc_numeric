#include "rcc/rcc.hpp"
#include <cassert>
#include <cmath>
int main(){
 rcc::nn::Linear layer(2,1,7);
 rcc::autodiff::Variable x(rcc::Tensor<double>({2,2},{1,2,3,4}),false);
 auto y=layer.forward(x);
 assert(y.shape()==std::vector<std::size_t>({2,1}));
 auto target=rcc::autodiff::Variable(rcc::Tensor<double>({2,1},{1,2}),false);
 auto loss=rcc::autodiff::mean(rcc::autodiff::multiply(rcc::autodiff::subtract(y,target),rcc::autodiff::subtract(y,target)));
 loss.backward();
 assert(layer.weight().grad().shape()==std::vector<std::size_t>({2,1}));
 assert(layer.bias().grad().shape()==std::vector<std::size_t>({1}));
 rcc::optim::SGD opt(.01);
 std::vector<rcc::autodiff::Variable*>params{&layer.weight(),&layer.bias()};
 const double before=loss.data().at({});
 const double step=rcc::training::train_step([&]{
  auto pred=layer.forward(x);
  auto diff=rcc::autodiff::subtract(pred,target);
  return rcc::autodiff::mean(rcc::autodiff::multiply(diff,diff));
 },params,opt);
 assert(std::isfinite(before)&&std::isfinite(step));
}
