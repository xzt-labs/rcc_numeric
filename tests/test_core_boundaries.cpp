#include "rcc/operations.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
template<typename E,typename F> void expect_exception(F&& f) {
    bool caught=false; try { f(); } catch(const E&) { caught=true; }
    assert(caught);
}
int main() {
    using namespace rcc;
    const auto largest=std::numeric_limits<std::size_t>::max();
    expect_exception<std::overflow_error>([&]{(void)checked_product({largest,2});});
    expect_exception<std::overflow_error>([&]{
        Tensor<double> impossible({largest/sizeof(double)+1}); (void)impossible;
    });
    Tensor<float> empty({largest,0});
    assert(empty.size()==0 && empty.is_contiguous());
    expect_exception<std::out_of_range>([&]{(void)empty.at({0,0});});
    expect_exception<std::out_of_range>([&]{(void)unravel_index(2,{2});});
    expect_exception<std::out_of_range>([&]{(void)unravel_index(0,{0});});
    expect_exception<std::out_of_range>([&]{(void)unravel_index(1,{});});
    expect_exception<std::invalid_argument>([&]{(void)broadcast_index({0},{1,2});});
    expect_exception<std::out_of_range>([&]{(void)broadcast_index({3},{2});});
    Tensor<std::int32_t> base({2,3},{1,2,3,4,5,6});
    auto transposed=base.transpose();
    transposed.at({1,0})=42;
    assert(base.at({0,1})==42);
    expect_exception<std::logic_error>([&]{(void)transposed.data_ptr();});
    auto materialized=transposed.contiguous();
    materialized.at({1,0})=99;
    assert(base.at({0,1})==42);
    expect_exception<std::invalid_argument>([&]{(void)base.at({0});});
    expect_exception<std::out_of_range>([&]{(void)base.at({2,0});});
    std::cout<<"STORAGE SIZE BOUNDARIES: OK\n";
    std::cout<<"INDEX BOUNDARIES: OK\n";
    std::cout<<"BROADCAST INDEX VALIDATION: OK\n";
    std::cout<<"VIEW ALIASING AND MATERIALIZATION: OK\n";
}
