#pragma once
#include "autograd.hpp"
namespace rcc { namespace losses {
inline autodiff::Variable mse(const autodiff::Variable&prediction,const autodiff::Variable&target){
 if(prediction.shape()!=target.shape()||prediction.data().size()==0)throw std::invalid_argument("MSE requiere formas iguales y datos");
 auto difference=autodiff::subtract(prediction,target);
 return autodiff::mean(autodiff::multiply(difference,difference));
}
inline autodiff::Variable cross_entropy(const autodiff::Variable&logits,const autodiff::Variable&targets){
 return autodiff::cross_entropy(logits,targets);
}
}}
