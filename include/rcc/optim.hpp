#pragma once
#include "autograd.hpp"
#include <cmath>
#include <stdexcept>
#include <unordered_map>
namespace rcc { namespace optim {
class SGD {
public:explicit SGD(double lr,double decay=0):lr_(lr),decay_(decay){if(!(lr>0)||decay<0)throw std::invalid_argument("Parametros SGD invalidos");}
 void step(autodiff::Variable&p)const{auto&v=p.mutable_data();const auto&g=p.grad();for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)-=lr_*(g.at(q)+decay_*v.at(q));}}
private:double lr_,decay_;
};
class Adam {
 struct State { Tensor<double> first,second; std::size_t step=0; State():first(std::vector<std::size_t>{}),second(std::vector<std::size_t>{}){} };
public:
 explicit Adam(double lr=.001,double b1=.9,double b2=.999,double eps=1e-8)
 :lr_(lr),b1_(b1),b2_(b2),eps_(eps){
  if(!(lr>0)||b1<0||b1>=1||b2<0||b2>=1||!(eps>0))throw std::invalid_argument("Parametros Adam invalidos");
 }
 void step(autodiff::Variable&p){
  auto&state=states_[&p];
  if(state.first.shape()!=p.shape()||state.second.shape()!=p.shape()){
   state.first=Tensor<double>(p.shape());state.second=Tensor<double>(p.shape());
   state.first.fill(0);state.second.fill(0);state.step=0;
  }
  ++state.step;double c1=1-std::pow(b1_,double(state.step)),c2=1-std::pow(b2_,double(state.step));
  auto&d=p.mutable_data();const auto&g=p.grad();
  for(std::size_t i=0;i<d.size();++i){auto q=unravel_index(i,d.shape());double z=g.at(q);
   state.first.at(q)=b1_*state.first.at(q)+(1-b1_)*z;
   state.second.at(q)=b2_*state.second.at(q)+(1-b2_)*z*z;
   d.at(q)-=lr_*(state.first.at(q)/c1)/(std::sqrt(state.second.at(q)/c2)+eps_);
  }
 }
 void reset(){states_.clear();}
private:
 double lr_,b1_,b2_,eps_;
 std::unordered_map<const autodiff::Variable*,State> states_;
};
}}
