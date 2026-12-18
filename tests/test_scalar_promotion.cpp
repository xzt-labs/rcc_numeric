#include "rcc/operations.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

template<typename T, typename S>
void check_scalar_pair() {
    using namespace rcc;
    using Expected = scalar_promote_dtype_t<T, S>;
    using ExpectedDivision = scalar_division_dtype_t<T, S>;
    using AddResult = decltype(add(
        std::declval<const Tensor<T>&>(), std::declval<S>()));
    using DivideResult = decltype(divide(
        std::declval<const Tensor<T>&>(), std::declval<S>()));

    static_assert(std::is_same_v<AddResult, Tensor<Expected>>);
    static_assert(std::is_same_v<DivideResult, Tensor<ExpectedDivision>>);

    Tensor<T> input({1}, std::vector<T>{static_cast<T>(6)});
    const auto added = add(input, static_cast<S>(2));
    const auto divided = divide(input, static_cast<S>(2));
    assert(added.at({0}) == static_cast<Expected>(8));
    assert(divided.at({0}) == static_cast<ExpectedDivision>(3));
    assert(added.dtype() == dtype_name<Expected>());
    assert(divided.dtype() == dtype_name<ExpectedDivision>());
}

} // namespace

int main() {
    using namespace rcc;

    // All 16 ordered tensor-dtype/scalar-dtype combinations.
    check_scalar_pair<float, float>();
    check_scalar_pair<float, double>();
    check_scalar_pair<float, std::int32_t>();
    check_scalar_pair<float, std::int64_t>();
    check_scalar_pair<double, float>();
    check_scalar_pair<double, double>();
    check_scalar_pair<double, std::int32_t>();
    check_scalar_pair<double, std::int64_t>();
    check_scalar_pair<std::int32_t, float>();
    check_scalar_pair<std::int32_t, double>();
    check_scalar_pair<std::int32_t, std::int32_t>();
    check_scalar_pair<std::int32_t, std::int64_t>();
    check_scalar_pair<std::int64_t, float>();
    check_scalar_pair<std::int64_t, double>();
    check_scalar_pair<std::int64_t, std::int32_t>();
    check_scalar_pair<std::int64_t, std::int64_t>();

    // Weak scalar promotion preserves a floating tensor's dtype.
    static_assert(std::is_same_v<
        scalar_promote_dtype_t<float, double>, float>);
    static_assert(std::is_same_v<
        scalar_promote_dtype_t<float, std::int64_t>, float>);
    static_assert(std::is_same_v<
        scalar_promote_dtype_t<double, float>, double>);

    // Integer tensor + floating scalar promotes to float64.
    static_assert(std::is_same_v<
        scalar_promote_dtype_t<std::int32_t, float>, double>);
    static_assert(std::is_same_v<
        scalar_promote_dtype_t<std::int64_t, double>, double>);

    std::cout << "TENSOR-SCALAR DTYPE MATRIX: 16/16 OK\n";
    std::cout << "WEAK FLOATING SCALAR PROMOTION: OK\n";
}
