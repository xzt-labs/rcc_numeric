#include "rcc/linalg.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
template<typename F> void expect_overflow(F&& f) {
    bool caught=false; try { f(); } catch(const std::overflow_error&) { caught=true; }
    assert(caught);
}
int main() {
    using namespace rcc;
    const auto hi32=std::numeric_limits<std::int32_t>::max();
    const auto lo32=std::numeric_limits<std::int32_t>::min();
    const auto hi64=std::numeric_limits<std::int64_t>::max();
    const auto lo64=std::numeric_limits<std::int64_t>::min();
    Tensor<std::int32_t> values({2},{hi32,1});
    const auto exact=sum(values);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(exact)>,Tensor<std::int64_t>>);
    assert(exact.at({})==static_cast<std::int64_t>(hi32)+1);
    Tensor<std::int32_t> matrix({2,2},{hi32,1,lo32,-1});
    const auto rows=sum(matrix,1);
    assert(rows.at({0})==static_cast<std::int64_t>(hi32)+1);
    assert(rows.at({1})==static_cast<std::int64_t>(lo32)-1);
    Tensor<std::int64_t> max_pair({2},{hi64,1});
    expect_overflow([&]{(void)sum(max_pair);});
    expect_overflow([&]{(void)sum(max_pair,0);});
    Tensor<std::int64_t> min_pair({2},{lo64,-1});
    expect_overflow([&]{(void)sum(min_pair);});
    Tensor<std::int64_t> safe({3},{hi64,-hi64,lo64});
    assert(sum(safe).at({})==lo64);
    Tensor<std::int32_t> empty({2,0});
    assert(sum(empty).at({})==0);
    const auto empty_rows=sum(empty,1);
    assert(empty_rows.at({0})==0 && empty_rows.at({1})==0);
    std::cout<<"INTEGER REDUCTION PROMOTION: OK\n";
    std::cout<<"INTEGER REDUCTION OVERFLOW: OK\n";
    std::cout<<"EMPTY INTEGER REDUCTIONS: OK\n";
}
