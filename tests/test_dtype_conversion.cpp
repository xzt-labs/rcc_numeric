#include "rcc/tensor.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

template<typename E, typename F>
void expect_exception(F&& operation) {
    bool caught = false;
    try { operation(); } catch (const E&) { caught = true; }
    assert(caught);
}

int main() {
    using namespace rcc;

    Tensor<std::int32_t> small({3}, {-7, 0, 42});
    const auto widened = small.astype<std::int64_t>();
    assert(widened.at({0}) == -7 && widened.at({2}) == 42);

    Tensor<std::int64_t> too_wide({1}, {std::int64_t{1} << 40});
    expect_exception<std::overflow_error>([&] {
        (void)too_wide.astype<std::int32_t>();
    });
    Tensor<std::int64_t> int64_min({1}, {
        std::numeric_limits<std::int64_t>::min()});
    assert(int64_min.astype<std::int64_t>().at({0}) ==
           std::numeric_limits<std::int64_t>::min());
    expect_exception<std::overflow_error>([&] {
        (void)int64_min.astype<std::int32_t>();
    });

    Tensor<double> fractions({3}, {-3.9, 0.0, 7.8});
    const auto truncated = fractions.astype<std::int32_t>();
    assert(truncated.at({0}) == -3 && truncated.at({1}) == 0 &&
           truncated.at({2}) == 7);

    Tensor<double> nan_value({1}, {
        std::numeric_limits<double>::quiet_NaN()});
    expect_exception<std::domain_error>([&] {
        (void)nan_value.astype<std::int64_t>();
    });
    Tensor<double> positive_infinity({1}, {
        std::numeric_limits<double>::infinity()});
    Tensor<double> negative_infinity({1}, {
        -std::numeric_limits<double>::infinity()});
    expect_exception<std::domain_error>([&] {
        (void)positive_infinity.astype<std::int32_t>();
    });
    expect_exception<std::domain_error>([&] {
        (void)negative_infinity.astype<std::int64_t>();
    });

    // The upper bound is exclusive for floating-to-integer conversion.
    const double int64_upper = std::ldexp(1.0, 63);
    Tensor<double> int64_lower({1}, {-int64_upper});
    assert(int64_lower.astype<std::int64_t>().at({0}) ==
           std::numeric_limits<std::int64_t>::min());
    Tensor<double> beyond_i64({1}, {int64_upper});
    expect_exception<std::overflow_error>([&] {
        (void)beyond_i64.astype<std::int64_t>();
    });
    Tensor<double> largest_representable_below_i64({1}, {
        std::nextafter(int64_upper, 0.0)});
    const auto valid_i64 = largest_representable_below_i64.astype<std::int64_t>();
    assert(valid_i64.at({0}) ==
           static_cast<std::int64_t>(
               std::nextafter(int64_upper, 0.0)));

    const double int32_upper = std::ldexp(1.0, 31);
    Tensor<double> int32_upper_valid({1}, {int32_upper - 1.0});
    assert(int32_upper_valid.astype<std::int32_t>().at({0}) ==
           std::numeric_limits<std::int32_t>::max());
    Tensor<double> int32_upper_invalid({1}, {int32_upper});
    expect_exception<std::overflow_error>([&] {
        (void)int32_upper_invalid.astype<std::int32_t>();
    });
    Tensor<double> int32_lower_valid({1}, {
        static_cast<double>(std::numeric_limits<std::int32_t>::min())});
    assert(int32_lower_valid.astype<std::int32_t>().at({0}) ==
           std::numeric_limits<std::int32_t>::min());

    // Truncation toward zero can bring a fractional value just outside the
    // mathematical integer interval back into the representable range.
    Tensor<double> int32_fractional_below_min({1}, {
        static_cast<double>(std::numeric_limits<std::int32_t>::min()) - 0.9});
    assert(int32_fractional_below_min.astype<std::int32_t>().at({0}) ==
           std::numeric_limits<std::int32_t>::min());
    Tensor<double> int32_fractional_above_max({1}, {
        static_cast<double>(std::numeric_limits<std::int32_t>::max()) + 0.9});
    assert(int32_fractional_above_max.astype<std::int32_t>().at({0}) ==
           std::numeric_limits<std::int32_t>::max());
    Tensor<double> int32_below_truncation_range({1}, {
        static_cast<double>(std::numeric_limits<std::int32_t>::min()) - 1.0});
    expect_exception<std::overflow_error>([&] {
        (void)int32_below_truncation_range.astype<std::int32_t>();
    });

    Tensor<double> beyond_f32({1}, {static_cast<double>(
        std::numeric_limits<float>::max()) * 2.0});
    expect_exception<std::overflow_error>([&] {
        (void)beyond_f32.astype<float>();
    });
    Tensor<double> non_finite({2}, {
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()
    });
    const auto preserved = non_finite.astype<float>();
    assert(std::isinf(preserved.at({0})) && std::isnan(preserved.at({1})));

    // Integer-to-float conversion is allowed to lose precision.
    Tensor<std::int64_t> precision_loss({1}, {
        (std::int64_t{1} << 53) + 1});
    const auto rounded = precision_loss.astype<double>();
    assert(static_cast<std::int64_t>(rounded.at({0})) !=
           ((std::int64_t{1} << 53) + 1));

    // Subnormal narrowing may underflow but must not be misreported as overflow.
    Tensor<double> subnormal({1}, {
        static_cast<double>(std::numeric_limits<float>::denorm_min()) / 2.0});
    const auto narrowed_subnormal = subnormal.astype<float>();
    assert(narrowed_subnormal.at({0}) == 0.0f ||
           narrowed_subnormal.at({0}) ==
               std::numeric_limits<float>::denorm_min());

    Tensor<double> negative_zero({1}, {-0.0});
    const auto preserved_zero = negative_zero.astype<float>();
    assert(preserved_zero.at({0}) == 0.0f);
    assert(std::signbit(preserved_zero.at({0})));

    Tensor<double> matrix({2, 2}, {1.0, 2.0, 3.0, 4.0});
    const auto converted = matrix.transpose().astype<float>();
    assert(converted.shape() == std::vector<std::size_t>({2, 2}));
    assert(converted.at({0, 1}) == 3.0f && converted.at({1, 0}) == 2.0f);

    std::cout << "INTEGER DTYPE CONVERSION: OK\n";
    std::cout << "FLOAT TO INTEGER BOUNDARIES: OK\n";
    std::cout << "FLOATING NON-FINITE CONVERSION: OK\n";
    std::cout << "FLOAT NARROWING AND SUBNORMALS: OK\n";
    std::cout << "INTEGER-TO-FLOAT PRECISION POLICY: OK\n";
    std::cout << "NONCONTIGUOUS CONVERSION: OK\n";
}
