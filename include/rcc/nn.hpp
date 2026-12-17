#pragma once
#include "linalg.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace rcc { namespace nn {
template<class T>Tensor<T> relu(const Tensor<T>&x){static_assert(std::is_floating_point_v<T>);Tensor<T>o(x.shape());for(std::size_t i=0;i<x.size();++i){auto q=unravel_index(i,x.shape());o.at(q)=std::max(T{0},x.at(q));}return o;}
template<class T>Tensor<T> sigmoid(const Tensor<T>&x){static_assert(std::is_floating_point_v<T>);Tensor<T>o(x.shape());for(std::size_t i=0;i<x.size();++i){auto q=unravel_index(i,x.shape());T v=x.at(q);o.at(q)=v>=0?T{1}/(T{1}+std::exp(-v)):std::exp(v)/(T{1}+std::exp(v));}return o;}
template<class T>Tensor<T> tanh(const Tensor<T>&x){static_assert(std::is_floating_point_v<T>);Tensor<T>o(x.shape());for(std::size_t i=0;i<x.size();++i){auto q=unravel_index(i,x.shape());o.at(q)=std::tanh(x.at(q));}return o;}
template<class T>Tensor<T> softmax(const Tensor<T>&x){static_assert(std::is_floating_point_v<T>);if(x.dimensions()!=2)throw std::invalid_argument("softmax requiere matriz 2D");Tensor<T>o(x.shape());for(std::size_t r=0;r<x.shape()[0];++r){if(x.shape()[1]==0)continue;T m=x.at({r,0});for(std::size_t c=1;c<x.shape()[1];++c)m=std::max(m,x.at({r,c}));T d=0;for(std::size_t c=0;c<x.shape()[1];++c){T e=std::exp(x.at({r,c})-m);o.at({r,c})=e;d+=e;}for(std::size_t c=0;c<x.shape()[1];++c)o.at({r,c})/=d;}return o;}
template<class T>T mse_loss(const Tensor<T>&p,const Tensor<T>&y){static_assert(std::is_floating_point_v<T>);if(p.shape()!=y.shape()||!p.size())throw std::invalid_argument("MSE requiere formas iguales y datos");T s=0;for(std::size_t i=0;i<p.size();++i){auto q=unravel_index(i,p.shape());T d=p.at(q)-y.at(q);s+=d*d;}return s/static_cast<T>(p.size());}
}}
