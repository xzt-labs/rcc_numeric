#pragma once
#include "operations.hpp"
#include <stdexcept>
#include <type_traits>
namespace rcc {
template<class T> Tensor<T> matmul(const Tensor<T>&a,const Tensor<T>&b){
 static_assert(std::is_floating_point_v<T>,"matmul requiere float o double");
 if(a.dimensions()!=2||b.dimensions()!=2||a.shape()[1]!=b.shape()[0])throw std::invalid_argument("matmul requiere matrices 2D compatibles");
 Tensor<T>o({a.shape()[0],b.shape()[1]});
 for(std::size_t i=0;i<a.shape()[0];++i)for(std::size_t j=0;j<b.shape()[1];++j){T s=0;for(std::size_t k=0;k<a.shape()[1];++k)s+=a.at({i,k})*b.at({k,j});o.at({i,j})=s;}return o;
}
template<class T>T sum_all(const Tensor<T>&x){static_assert(std::is_floating_point_v<T>);T s=0;for(std::size_t i=0;i<x.size();++i)s+=x.at(unravel_index(i,x.shape()));return s;}
template<class T>T mean_all(const Tensor<T>&x){if(!x.size())throw std::invalid_argument("mean de tensor vacio");return sum_all(x)/static_cast<T>(x.size());}
template<class T>T dot(const Tensor<T>&a,const Tensor<T>&b){static_assert(std::is_floating_point_v<T>);if(a.dimensions()!=1||b.dimensions()!=1||a.shape()!=b.shape())throw std::invalid_argument("dot requiere vectores compatibles");T s=0;for(std::size_t i=0;i<a.size();++i)s+=a.at({i})*b.at({i});return s;}
template<class T>Tensor<T> sum_axis(const Tensor<T>&x,std::size_t axis,bool keep=false){static_assert(std::is_floating_point_v<T>);if(axis>=x.dimensions())throw std::out_of_range("Eje fuera de rango");auto sh=x.shape();sh.erase(sh.begin()+static_cast<std::ptrdiff_t>(axis));if(keep)sh.insert(sh.begin()+static_cast<std::ptrdiff_t>(axis),1);Tensor<T>o(sh);o.fill(0);for(std::size_t i=0;i<x.size();++i){auto ix=unravel_index(i,x.shape()),oi=ix;oi.erase(oi.begin()+static_cast<std::ptrdiff_t>(axis));if(keep)oi.insert(oi.begin()+static_cast<std::ptrdiff_t>(axis),0);o.at(oi)+=x.at(ix);}return o;}
}
