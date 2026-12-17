#pragma once
#include "tensor.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
namespace rcc { namespace io {
template<class T>constexpr std::uint8_t dtype_code(){
 if constexpr(std::is_same_v<T,float>)return 1;
 else if constexpr(std::is_same_v<T,double>)return 2;
 else if constexpr(std::is_same_v<T,std::int32_t>)return 3;
 else if constexpr(std::is_same_v<T,std::int64_t>)return 4;
 else return 0;
}
template<class T>void save_tensor(const Tensor<T>&x,const std::string&path){
 static_assert(is_supported_tensor_dtype_v<T>,"Tipo de tensor no serializable");
 std::ofstream f(path,std::ios::binary|std::ios::trunc);if(!f)throw std::runtime_error("No se pudo abrir archivo para escritura");
 const std::array<char,4>magic{{'R','C','C','N'}};const std::uint32_t version=1,rank=static_cast<std::uint32_t>(x.dimensions());const auto code=dtype_code<T>();
 f.write(magic.data(),magic.size());f.write(reinterpret_cast<const char*>(&version),sizeof(version));f.write(reinterpret_cast<const char*>(&code),sizeof(code));f.write(reinterpret_cast<const char*>(&rank),sizeof(rank));
 for(auto d:x.shape()){const std::uint64_t dim=static_cast<std::uint64_t>(d);f.write(reinterpret_cast<const char*>(&dim),sizeof(dim));}
 for(std::size_t i=0;i<x.size();++i){const T v=x.at([&]{std::vector<std::size_t>ix(x.dimensions());std::size_t n=i;for(std::size_t a=x.dimensions();a>0;--a){ix[a-1]=n%x.shape()[a-1];n/=x.shape()[a-1];}return ix;}());f.write(reinterpret_cast<const char*>(&v),sizeof(T));}
 if(!f)throw std::runtime_error("Error al escribir tensor");
}
template<class T>Tensor<T> load_tensor(const std::string&path,std::size_t max_elements=10000000){
 static_assert(is_supported_tensor_dtype_v<T>,"Tipo de tensor no serializable");
 std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("No se pudo abrir archivo para lectura");
 std::array<char,4>magic{};std::uint32_t version=0,rank=0;std::uint8_t code=0;
 f.read(magic.data(),magic.size());f.read(reinterpret_cast<char*>(&version),sizeof(version));f.read(reinterpret_cast<char*>(&code),sizeof(code));f.read(reinterpret_cast<char*>(&rank),sizeof(rank));
 if(magic!=std::array<char,4>{{'R','C','C','N'}}||version!=1||code!=dtype_code<T>()||rank>64)throw std::runtime_error("Cabecera RCCN invalida o incompatible");
 std::vector<std::size_t>shape;shape.reserve(rank);
 for(std::uint32_t i=0;i<rank;++i){std::uint64_t d=0;f.read(reinterpret_cast<char*>(&d),sizeof(d));if(!f||d>std::numeric_limits<std::size_t>::max())throw std::runtime_error("Dimension invalida");shape.push_back(static_cast<std::size_t>(d));}
 const auto count=checked_product(shape);if(count>max_elements)throw std::length_error("Tensor excede max_elements");
 std::vector<T>values(count);for(auto&v:values){f.read(reinterpret_cast<char*>(&v),sizeof(T));if(!f)throw std::runtime_error("Archivo truncado");}
 if(f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Datos sobrantes al final del archivo");
 return Tensor<T>(std::move(shape),std::move(values));
}
}}
