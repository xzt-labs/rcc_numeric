#pragma once
#include "tensor.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
namespace rcc {
struct Batch {Tensor<double> features;Tensor<double> targets;};
class Dataset {
public:
 Dataset(Tensor<double> features,Tensor<double> targets):features_(std::move(features)),targets_(std::move(targets)){
  if(features_.dimensions()!=2||targets_.dimensions()!=2||features_.shape()[0]!=targets_.shape()[0])throw std::invalid_argument("Dataset requiere matrices con igual numero de muestras");
 }
 std::size_t size()const{return features_.shape()[0];}
 std::vector<Batch> batches(std::size_t batch_size,bool shuffle=false,std::uint32_t seed=42,bool drop_last=false)const{
  if(!batch_size)throw std::invalid_argument("batch_size debe ser positivo");
  std::vector<std::size_t>order(size());std::iota(order.begin(),order.end(),0);
  if(shuffle){std::mt19937 gen(seed);std::shuffle(order.begin(),order.end(),gen);}
  std::vector<Batch>out;
  for(std::size_t start=0;start<size();start+=batch_size){
   const auto count=std::min(batch_size,size()-start);if(drop_last&&count<batch_size)break;
   Tensor<double>x({count,features_.shape()[1]}),y({count,targets_.shape()[1]});
   for(std::size_t r=0;r<count;++r){const auto src=order[start+r];for(std::size_t c=0;c<x.shape()[1];++c)x.at({r,c})=features_.at({src,c});for(std::size_t c=0;c<y.shape()[1];++c)y.at({r,c})=targets_.at({src,c});}
   out.push_back({std::move(x),std::move(y)});
  }return out;
 }
private:Tensor<double>features_,targets_;
};
}
