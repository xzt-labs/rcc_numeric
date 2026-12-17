#pragma once
#include "autograd.hpp"
#include <cmath>
#include <stdexcept>
namespace rcc { namespace optim {
class SGD {
public:explicit SGD(double lr,double decay=0):lr_(lr),decay_(decay){if(!(lr>0)||decay<0)throw std::invalid_argument("Parametros SGD invalidos");}
 void step(autodiff::Variable&p)const{auto&v=p.mutable_data();const auto&g=p.grad();for(std::size_t i=0;i<v.size();++i){auto q=unravel_index(i,v.shape());v.at(q)-=lr_*(g.at(q)+decay_*v.at(q));}}
private:double lr_,decay_;
};
class Adam {
public:explicit Adam(double lr=.001,double b1=.9,double b2=.999,double eps=1e-8):lr_(lr),b1_(b1),b2_(b2),eps_(eps){if(!(lr>0)||b1<0||b1>=1||b2<0||b2>=1||!(eps>0))throw std::invalid_argument("Parametros Adam invalidos");}
 void step(autodiff::Variable&p){if(!init_){m_=Tensor<double>(p.shape());v_=Tensor<double>(p.shape());m_.fill(0);v_.fill(0);init_=true;}else if(m_.shape()!=p.shape())throw std::invalid_argument("Adam: forma de parametro cambio");++t_;double c1=1-std::pow(b1_,double(t_)),c2=1-std::pow(b2_,double(t_));auto&d=p.mutable_data();const auto&g=p.grad();for(std::size_t i=0;i<d.size();++i){auto q=unravel_index(i,d.shape());double z=g.at(q);m_.at(q)=b1_*m_.at(q)+(1-b1_)*z;v_.at(q)=b2_*v_.at(q)+(1-b2_)*z*z;d.at(q)-=lr_*(m_.at(q)/c1)/(std::sqrt(v_.at(q)/c2)+eps_);}}
 void reset(){init_=false;t_=0;m_=Tensor<double>(std::vector<std::size_t>{});v_=Tensor<double>(std::vector<std::size_t>{});}
private:double lr_,b1_,b2_,eps_;std::size_t t_=0;bool init_=false;Tensor<double>m_{std::vector<std::size_t>{}},v_{std::vector<std::size_t>{}};
};
}}
