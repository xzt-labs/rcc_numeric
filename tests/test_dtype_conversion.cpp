#include "rcc/tensor.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
template<typename E,typename F> void expect_exception(F&& f) {
    bool caught=false; try { f(); } catch(const E&) { caught=true; }
    assert(caught);
}
int main() {
    using namespace rcc;
    Tensor<std::int32_t> small({3},{-7,0,42});
    const auto widened=small.astype<std::int64_t>();
    assert(widened.at({0})==-7 && widened.at({2})==42);

    Tensor<std::int64_t> too_wide({1},{std::int64_t{1}<<40});
    expect_exception<std::overflow_error>([&]{
        (void)too_wide.astype<std::int32_t>();
    });

    Tensor<double> fractions({3},{-3.9,0.0,7.8});
    const auto truncated=fractions.astype<std::int32_t>();
    assert(truncated.at({0})==-3 && truncated.at({1})==0 &&
           truncated.at({2})==7);

    Tensor<double> nan_value({1},{std::numeric_limits<double>::quiet_NaN()});
    expect_exception<std::domain_error>([&]{
        (void)nan_value.astype<std::int64_t>();
    });
    Tensor<double> infinity({1},{std::numeric_limits<double>::infinity()});
    expect_exception<std::domain_error>([&]{
        (void)infinity.astype<std::int32_t>();
    });
    Tensor<double> beyond_i64({1},{9223372036854775808.0});
    expect_exception<std::overflow_error>([&]{
        (void)beyond_i64.astype<std::int64_t>();
    });

    Tensor<double> beyond_f32({1},{static_cast<double>(
        std::numeric_limits<float>::max())*2.0});
    expect_exception<std::overflow_error>([&]{
        (void)beyond_f32.astype<float>();
    });
    Tensor<double> non_finite({2},{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()
    });
    const auto preserved=non_finite.astype<float>();
    assert(std::isinf(preserved.at({0})) && std::isnan(preserved.at({1})));

    Tensor<double> matrix({2,2},{1.0,2.0,3.0,4.0});
    const auto converted=matrix.transpose().astype<float>();
    assert(converted.shape()==std::vector<std::size_t>({2,2}));
    assert(converted.at({0,1})==3.0f && converted.at({1,0})==2.0f);

    std::cout<<"INTEGER DTYPE CONVERSION: OK\n";
    std::cout<<"FLOAT TO INTEGER RANGE AND TRUNCATION: OK\n";
    std::cout<<"FLOATING NON-FINITE CONVERSION: OK\n";
    std::cout<<"FLOAT NARROWING: OK\n";
    std::cout<<"NONCONTIGUOUS CONVERSION: OK\n";
}
