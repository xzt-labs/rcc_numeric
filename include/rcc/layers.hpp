#pragma once
#include "autograd.hpp"
#include <cstddef>
#include <random>
#include <stdexcept>
namespace rcc { namespace nn {
class Linear {
public:
 Linear(std::size_t inputs,std::size_t outputs,std::uint32_t seed=42)
  :weight_(make_weight(inputs,outputs,seed)),bias_(make_bias(outputs)){
  if(!inputs||!outputs)throw std::invalid_argument("Linear requiere dimensiones positivas");
 }
 autodiff::Variable forward(const autodiff::Variable&x)const{return autodiff::linear(x,weight_,bias_);}
 autodiff::Variable& weight(){return weight_;}
 autodiff::Variable& bias(){return bias_;}
 const autodiff::Variable& weight()const{return weight_;}
 const autodiff::Variable& bias()const{return bias_;}
private:
 autodiff::Variable weight_,bias_;
 static autodiff::Variable make_weight(std::size_t in,std::size_t out,std::uint32_t seed){
  if(!in||!out)throw std::invalid_argument("Linear requiere dimensiones positivas");
  Tensor<double>w({in,out});std::mt19937 gen(seed);double scale=std::sqrt(2.0/static_cast<double>(in+out));std::normal_distribution<double>d(0.0,scale);
  for(std::size_t i=0;i<in;++i)for(std::size_t j=0;j<out;++j)w.at({i,j})=d(gen);
  return autodiff::Variable(std::move(w));
 }
 static autodiff::Variable make_bias(std::size_t out){Tensor<double>b({out});b.fill(0.0);return autodiff::Variable(std::move(b));}
};
}}
