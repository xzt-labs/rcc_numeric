#include "rcc/operations.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

template<typename A, typename B>
void check_tensor_pair() {
    using namespace rcc;
    using Expected = promote_dtype_t<A, B>;
    using ExpectedDivision = division_dtype_t<A, B>;
    using AddResult = decltype(add(
        std::declval<const Tensor<A>&>(),
        std::declval<const Tensor<B>&>()));
    using DivideResult = decltype(divide(
        std::declval<const Tensor<A>&>(),
        std::declval<const Tensor<B>&>()));

    static_assert(std::is_same_v<AddResult, Tensor<Expected>>);
    static_assert(std::is_same_v<DivideResult, Tensor<ExpectedDivision>>);

    Tensor<A> left({1}, std::vector<A>{static_cast<A>(6)});
    Tensor<B> right({1}, std::vector<B>{static_cast<B>(2)});
    const auto added = add(left, right);
    const auto divided = divide(left, right);
    assert(added.at({0}) == static_cast<Expected>(8));
    assert(divided.at({0}) == static_cast<ExpectedDivision>(3));
    assert(added.dtype() == rcc::dtype_name<Expected>());
    assert(divided.dtype() == rcc::dtype_name<ExpectedDivision>());
}

} // namespace

int main() {
    using namespace rcc;

    static_assert(is_supported_dtype_v<float>);
    static_assert(is_supported_dtype_v<double>);
    static_assert(is_supported_dtype_v<std::int32_t>);
    static_assert(is_supported_dtype_v<std::int64_t>);
    static_assert(!is_supported_dtype_v<bool>);
    static_assert(!is_supported_dtype_v<std::uint32_t>);

    // All 16 ordered tensor-tensor dtype pairs.
    check_tensor_pair<float, float>();
    check_tensor_pair<float, double>();
    check_tensor_pair<float, std::int32_t>();
    check_tensor_pair<float, std::int64_t>();
    check_tensor_pair<double, float>();
    check_tensor_pair<double, double>();
    check_tensor_pair<double, std::int32_t>();
    check_tensor_pair<double, std::int64_t>();
    check_tensor_pair<std::int32_t, float>();
    check_tensor_pair<std::int32_t, double>();
    check_tensor_pair<std::int32_t, std::int32_t>();
    check_tensor_pair<std::int32_t, std::int64_t>();
    check_tensor_pair<std::int64_t, float>();
    check_tensor_pair<std::int64_t, double>();
    check_tensor_pair<std::int64_t, std::int32_t>();
    check_tensor_pair<std::int64_t, std::int64_t>();

    // Integer division always promotes to float64.
    static_assert(std::is_same_v<
        division_dtype_t<std::int32_t, std::int32_t>, double>);
    static_assert(std::is_same_v<
        division_dtype_t<std::int32_t, std::int64_t>, double>);
    static_assert(std::is_same_v<
        division_dtype_t<std::int64_t, std::int64_t>, double>);

    // Integer unary mathematical functions return float64.
    static_assert(std::is_same_v<
        decltype(rcc::sqrt(std::declval<const Tensor<std::int32_t>&>())),
        Tensor<double>>);
    static_assert(std::is_same_v<
        decltype(rcc::exp(std::declval<const Tensor<std::int64_t>&>())),
        Tensor<double>>);
    static_assert(std::is_same_v<
        decltype(rcc::log(std::declval<const Tensor<std::int32_t>&>())),
        Tensor<double>>);

    std::cout << "TENSOR-TENSOR DTYPE MATRIX: 16/16 OK\n";
    std::cout << "DIVISION AND UNARY PROMOTION: OK\n";
    std::cout << "UNSUPPORTED DTYPE REJECTION CONTRACT: OK\n";
}
