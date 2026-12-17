#include "rcc/dataset.hpp"
#include <cassert>
int main(){rcc::Dataset d(rcc::Tensor<double>({5,1},{0,1,2,3,4}),rcc::Tensor<double>({5,1},{0,2,4,6,8}));auto b=d.batches(2);assert(b.size()==3&&b[0].features.shape()[0]==2&&b[2].features.shape()[0]==1);auto s=d.batches(2,true,9,true);assert(s.size()==2&&s[0].targets.shape()[0]==2);}
