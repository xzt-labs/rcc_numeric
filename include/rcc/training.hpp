#pragma once
#include "optim.hpp"
#include <vector>
namespace rcc { namespace training {
template<class Optimizer,class LossFunction>
double train_step(LossFunction&&loss_function,const std::vector<autodiff::Variable*>&parameters,Optimizer&optimizer){
 for(auto*p:parameters){if(!p)throw std::invalid_argument("Parametro nulo en train_step");p->zero_grad();}
 autodiff::Variable loss=loss_function();
 if(loss.data().size()!=1)throw std::invalid_argument("La funcion de perdida debe devolver un escalar");
 const double value=loss.data().at({});
 loss.backward();
 for(auto*p:parameters)optimizer.step(*p);
 return value;
}
}}
