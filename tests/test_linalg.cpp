#include "rcc/linalg.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

int main() {
    using namespace rcc;

    // IterationPlan removes singleton axes and coalesces compatible affine
    // dimensions while preserving every logical operand offset.
    {
        constexpr std::size_t element_size = sizeof(float);
        const detail::TensorLayout contiguous_a(
            {2, 3, 4},
            {12 * static_cast<std::ptrdiff_t>(element_size),
             4 * static_cast<std::ptrdiff_t>(element_size),
             static_cast<std::ptrdiff_t>(element_size)}
        );
        const detail::TensorLayout contiguous_b(
            {2, 3, 4},
            {12 * static_cast<std::ptrdiff_t>(element_size),
             4 * static_cast<std::ptrdiff_t>(element_size),
             static_cast<std::ptrdiff_t>(element_size)}
        );
        const auto contiguous_plan = detail::IterationPlan<2>::make(
            {2, 3, 4},
            std::array<detail::IterationOperand, 2>{{
                {&contiguous_a, element_size, 24},
                {&contiguous_b, element_size, 24}
            }}
        );
        assert(contiguous_plan.dimensions() == 1);
        std::size_t contiguous_visits = 0;
        contiguous_plan.for_each(
            [&](std::size_t linear,
                const detail::IterationPlan<2>::OperandOffsets& offsets) {
                assert(offsets[0] == static_cast<std::ptrdiff_t>(linear));
                assert(offsets[1] == static_cast<std::ptrdiff_t>(linear));
                ++contiguous_visits;
            }
        );
        assert(contiguous_visits == 24);

        const detail::TensorLayout broadcast_b(
            {1, 3, 4},
            {12 * static_cast<std::ptrdiff_t>(element_size),
             4 * static_cast<std::ptrdiff_t>(element_size),
             static_cast<std::ptrdiff_t>(element_size)}
        );
        const auto broadcast_plan = detail::IterationPlan<2>::make(
            {2, 3, 4},
            std::array<detail::IterationOperand, 2>{{
                {&contiguous_a, element_size, 24},
                {&broadcast_b, element_size, 12}
            }}
        );
        assert(broadcast_plan.dimensions() == 2);
        std::size_t broadcast_visits = 0;
        broadcast_plan.for_each(
            [&](std::size_t linear,
                const detail::IterationPlan<2>::OperandOffsets& offsets) {
                assert(offsets[0] == static_cast<std::ptrdiff_t>(linear));
                assert(offsets[1] ==
                    static_cast<std::ptrdiff_t>(linear % 12));
                ++broadcast_visits;
            }
        );
        assert(broadcast_visits == 24);

        const detail::TensorLayout singleton_a(
            {2, 1, 3, 4},
            {12 * static_cast<std::ptrdiff_t>(element_size),
             12 * static_cast<std::ptrdiff_t>(element_size),
             4 * static_cast<std::ptrdiff_t>(element_size),
             static_cast<std::ptrdiff_t>(element_size)}
        );
        const auto singleton_plan = detail::IterationPlan<2>::make(
            {2, 1, 3, 4},
            std::array<detail::IterationOperand, 2>{{
                {&singleton_a, element_size, 24},
                {&singleton_a, element_size, 24}
            }}
        );
        assert(singleton_plan.dimensions() == 1);
    }

    Tensor<float> a({2, 3}, {1, 2, 3, 4, 5, 6});
    auto total = sum(a);
    static_assert(std::is_same_v<decltype(total), Tensor<float>>);
    assert(total.shape().empty());
    assert(total.at({}) == 21.0f);

    auto row_sums = sum(a, 1);
    assert(row_sums.shape() == std::vector<std::size_t>({2}));
    assert(row_sums.at({0}) == 6.0f);
    assert(row_sums.at({1}) == 15.0f);

    auto column_sums = sum(a, -2);
    assert(column_sums.shape() == std::vector<std::size_t>({3}));
    assert(column_sums.at({0}) == 5.0f);
    assert(column_sums.at({1}) == 7.0f);
    assert(column_sums.at({2}) == 9.0f);

    Tensor<int> integers({3}, {1, 2, 3});
    auto integer_sum = sum(integers);
    static_assert(std::is_same_v<decltype(integer_sum), Tensor<std::int64_t>>);
    assert(integer_sum.at({}) == 6);

    auto average = mean(a);
    assert(std::abs(average.at({}) - 3.5f) < 1e-6f);
    auto row_average = mean(a, 1);
    assert(std::abs(row_average.at({0}) - 2.0f) < 1e-6f);
    assert(std::abs(row_average.at({1}) - 5.0f) < 1e-6f);

    auto population_variance = variance(a);
    assert(std::abs(population_variance.at({}) - (35.0f / 12.0f)) < 1e-5f);
    auto row_variance = variance(a, 1);
    assert(std::abs(row_variance.at({0}) - (2.0f / 3.0f)) < 1e-5f);
    assert(std::abs(row_variance.at({1}) - (2.0f / 3.0f)) < 1e-5f);
    auto column_variance = variance(a, 0);
    assert(std::abs(column_variance.at({0}) - 2.25f) < 1e-6f);
    auto row_stddev = stddev(a, 1);
    assert(std::abs(row_stddev.at({0}) - std::sqrt(2.0f / 3.0f)) < 1e-5f);

    assert(min(a).at({}) == 1.0f);
    assert(max(a).at({}) == 6.0f);
    auto row_min = min(a, 1);
    auto row_max = max(a, 1);
    assert(row_min.at({0}) == 1.0f);
    assert(row_min.at({1}) == 4.0f);
    assert(row_max.at({0}) == 3.0f);
    assert(row_max.at({1}) == 6.0f);
    auto column_min = min(a, 0);
    auto column_max = max(a, 0);
    assert(column_min.at({0}) == 1.0f);
    assert(column_min.at({2}) == 3.0f);
    assert(column_max.at({0}) == 4.0f);
    assert(column_max.at({2}) == 6.0f);

    // min/max propagate any NaN in the complete reduction slice.
    const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
    Tensor<double> nan_extremes({2, 2}, {1.0, quiet_nan, -3.0, 4.0});
    assert(std::isnan(min(nan_extremes).at({})));
    assert(std::isnan(max(nan_extremes).at({})));
    const auto nan_row_min = min(nan_extremes, 1);
    const auto nan_row_max = max(nan_extremes, 1);
    assert(std::isnan(nan_row_min.at({0})));
    assert(std::isnan(nan_row_max.at({0})));
    assert(nan_row_min.at({1}) == -3.0);
    assert(nan_row_max.at({1}) == 4.0);

    // Reducciones sobre una vista no contigua.
    auto transposed = a.transpose();
    auto transposed_sums = sum(transposed, 1);
    assert(transposed_sums.shape() == std::vector<std::size_t>({3}));
    assert(transposed_sums.at({0}) == 5.0f);
    assert(transposed_sums.at({2}) == 9.0f);

    // Full reductions over a transposed view must traverse logical values
    // without changing reduction semantics or requiring a contiguous copy.
    assert(sum(transposed).at({}) == 21.0f);
    assert(std::abs(mean(transposed).at({}) - 3.5f) < 1e-6f);
    assert(std::abs(variance(transposed).at({}) - (35.0f / 12.0f)) < 1e-5f);
    assert(std::abs(stddev(transposed).at({}) -
                    std::sqrt(35.0f / 12.0f)) < 1e-5f);
    assert(min(transposed).at({}) == 1.0f);
    assert(max(transposed).at({}) == 6.0f);
    const auto transposed_row_sums = sum(transposed, 1);
    assert(transposed_row_sums.shape() == std::vector<std::size_t>({3}));
    assert(transposed_row_sums.at({0}) == 5.0f);
    assert(transposed_row_sums.at({2}) == 9.0f);
    const auto transposed_column_sums = sum(transposed, 0);
    assert(transposed_column_sums.at({0}) == 6.0f);
    assert(transposed_column_sums.at({1}) == 15.0f);
    const auto transposed_row_means = mean(transposed, 1);
    assert(transposed_row_means.at({0}) == 2.5f);
    assert(transposed_row_means.at({2}) == 4.5f);
    const auto transposed_column_variances = variance(transposed, 0);
    assert(std::abs(transposed_column_variances.at({0}) - 2.0f / 3.0f) < 1e-5f);
    assert(std::abs(transposed_column_variances.at({1}) - 2.0f / 3.0f) < 1e-5f);
    const auto transposed_row_stddevs = stddev(transposed, 1);
    assert(std::abs(transposed_row_stddevs.at({0}) - 1.5f) < 1e-6f);
    const auto transposed_row_min = min(transposed, 1);
    const auto transposed_row_max = max(transposed, 1);
    assert(transposed_row_min.at({0}) == 1.0f);
    assert(transposed_row_max.at({0}) == 4.0f);
    assert(transposed_row_min.at({2}) == 3.0f);
    assert(transposed_row_max.at({2}) == 6.0f);

    // A non-zero storage offset must be preserved by the axis traversal.
    const auto offset_row = a.slice(0, 1, 2);
    assert(sum(offset_row, 1).at({0}) == 15.0f);
    assert(mean(offset_row, 1).at({0}) == 5.0f);
    assert(min(offset_row, 1).at({0}) == 4.0f);
    assert(max(offset_row, 1).at({0}) == 6.0f);

    // Escalares y tensores vacios.
    Tensor<double> scalar({}, {4.5});
    assert(sum(scalar).at({}) == 4.5);
    Tensor<float> empty({2, 0, 3});
    assert(sum(empty).at({}) == 0.0f);
    auto empty_axis_sum = sum(empty, 1);
    assert(empty_axis_sum.shape() == std::vector<std::size_t>({2, 3}));
    for (std::size_t i = 0; i < empty_axis_sum.size(); ++i)
        assert(empty_axis_sum.at(unravel_index(i, empty_axis_sum.shape())) == 0.0f);

    auto expect_domain = [](auto&& fn) {
        bool caught = false;
        try { fn(); } catch (const std::domain_error&) { caught = true; }
        assert(caught);
    };
    auto expect_invalid = [](auto&& fn) {
        bool caught = false;
        try { fn(); } catch (const std::invalid_argument&) { caught = true; }
        assert(caught);
    };
    auto expect_range = [](auto&& fn) {
        bool caught = false;
        try { fn(); } catch (const std::out_of_range&) { caught = true; }
        assert(caught);
    };

    expect_domain([&] { (void)mean(empty); });
    expect_domain([&] { (void)mean(empty, 1); });
    expect_domain([&] { (void)variance(empty); });
    expect_domain([&] { (void)variance(empty, 1); });
    expect_domain([&] { (void)min(empty); });
    expect_domain([&] { (void)max(empty); });
    expect_domain([&] { (void)min(empty, 1); });
    expect_domain([&] { (void)max(empty, 1); });
    expect_invalid([&] { (void)min(scalar, 0); });
    expect_invalid([&] { (void)max(scalar, 0); });
    expect_invalid([&] { (void)sum(scalar, 0); });
    expect_range([&] { (void)sum(a, 2); });
    expect_range([&] {
        (void)sum(a, std::numeric_limits<std::ptrdiff_t>::min());
    });
    expect_range([&] {
        (void)mean(a, std::numeric_limits<std::ptrdiff_t>::min());
    });

    Tensor<float> left({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor<float> right({3, 2}, {7, 8, 9, 10, 11, 12});
    auto product = matmul(left, right);
    assert(product.shape() == std::vector<std::size_t>({2, 2}));
    assert(product.at({0, 0}) == 58.0f);
    assert(product.at({0, 1}) == 64.0f);
    assert(product.at({1, 0}) == 139.0f);
    assert(product.at({1, 1}) == 154.0f);

    Tensor<float> right_base({2, 3}, {7, 8, 9, 10, 11, 12});
    auto product_transposed = matmul(left, right_base.transpose());
    assert(product_transposed.at({0, 0}) == 50.0f);
    assert(product_transposed.at({0, 1}) == 68.0f);
    assert(product_transposed.at({1, 0}) == 122.0f);
    assert(product_transposed.at({1, 1}) == 167.0f);

    Tensor<float> zero_inner_left({2, 0});
    Tensor<float> zero_inner_right({0, 3});
    auto zero_inner = matmul(zero_inner_left, zero_inner_right);
    assert(zero_inner.shape() == std::vector<std::size_t>({2, 3}));
    for (std::size_t i = 0; i < zero_inner.size(); ++i)
        assert(zero_inner.at(unravel_index(i, zero_inner.shape())) == 0.0f);

    // Batched matmul with broadcasting across leading batch dimensions.
    Tensor<float> batched_left(
        {2, 1, 2, 3},
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
    );
    Tensor<float> batched_right(
        {1, 4, 3, 2},
        {
            1, 0, 0, 1, 1, 1,
            1, 0, 0, 1, 1, 1,
            1, 0, 0, 1, 1, 1,
            1, 0, 0, 1, 1, 1
        }
    );
    auto batched_product = matmul(batched_left, batched_right);
    assert(batched_product.shape() ==
           std::vector<std::size_t>({2, 4, 2, 2}));
    for (std::size_t batch = 0; batch < 2; ++batch) {
        for (std::size_t repeated = 0; repeated < 4; ++repeated) {
            assert(batched_product.at({batch, repeated, 0, 0}) ==
                   (batch == 0 ? 4.0f : 16.0f));
            assert(batched_product.at({batch, repeated, 0, 1}) ==
                   (batch == 0 ? 5.0f : 17.0f));
            assert(batched_product.at({batch, repeated, 1, 0}) ==
                   (batch == 0 ? 10.0f : 22.0f));
            assert(batched_product.at({batch, repeated, 1, 1}) ==
                   (batch == 0 ? 11.0f : 23.0f));
        }
    }

    // The stride-aware path must retain checked integer multiply/add.
    const auto int64_max = std::numeric_limits<std::int64_t>::max();
    Tensor<std::int64_t> overflow_left({1, 2}, {int64_max, 1});
    Tensor<std::int64_t> overflow_product_rhs({1, 2}, {2, 0});
    bool multiplication_overflow_caught = false;
    try {
        (void)matmul(overflow_left, overflow_product_rhs.transpose());
    } catch (const std::overflow_error&) {
        multiplication_overflow_caught = true;
    }
    assert(multiplication_overflow_caught);

    Tensor<std::int64_t> overflow_sum_rhs({1, 2}, {1, 1});
    bool accumulation_overflow_caught = false;
    try {
        (void)matmul(overflow_left, overflow_sum_rhs.transpose());
    } catch (const std::overflow_error&) {
        accumulation_overflow_caught = true;
    }
    assert(accumulation_overflow_caught);
    // A zero-length reduction dimension must still produce initialized zeros.
    Tensor<float> empty_inner_left({2, 0});
    Tensor<float> empty_inner_right({0, 3});
    const auto empty_inner_product = matmul(
        empty_inner_left, empty_inner_right
    );
    assert(empty_inner_product.shape() ==
           std::vector<std::size_t>({2, 3}));
    for (std::size_t i = 0; i < empty_inner_product.size(); ++i)
        assert(empty_inner_product.data_ptr()[i] == 0.0f);

    // The first product is combined with +0 exactly as in the previous
    // zero-initialized output path, preserving IEEE signed-zero behavior.
    Tensor<float> negative_zero_left({1, 1}, {-0.0f});
    Tensor<float> positive_one({1, 1}, {1.0f});
    const auto signed_zero_product = matmul(
        negative_zero_left, positive_one
    );
    assert(signed_zero_product.at({0, 0}) == 0.0f);
    assert(!std::signbit(signed_zero_product.at({0, 0})));

    // Vector/vector, vector/matrix and matrix/vector promotion.
    Tensor<float> vector({3}, {1, 2, 3});
    auto dot_product = matmul(vector, vector);
    assert(dot_product.shape().empty());
    assert(dot_product.at({}) == 14.0f);

    auto vector_matrix = matmul(vector, right);
    assert(vector_matrix.shape() == std::vector<std::size_t>({2}));
    assert(vector_matrix.at({0}) == 58.0f);
    assert(vector_matrix.at({1}) == 64.0f);

    auto matrix_vector = matmul(left, vector);
    assert(matrix_vector.shape() == std::vector<std::size_t>({2}));
    assert(matrix_vector.at({0}) == 14.0f);
    assert(matrix_vector.at({1}) == 32.0f);

    auto batched_vector_matrix = matmul(vector, batched_right);
    assert(batched_vector_matrix.shape() ==
           std::vector<std::size_t>({1, 4, 2}));
    for (std::size_t repeated = 0; repeated < 4; ++repeated) {
        assert(batched_vector_matrix.at({0, repeated, 0}) == 4.0f);
        assert(batched_vector_matrix.at({0, repeated, 1}) == 5.0f);
    }

    auto batched_matrix_vector = matmul(batched_left, vector);
    assert(batched_matrix_vector.shape() ==
           std::vector<std::size_t>({2, 1, 2}));
    assert(batched_matrix_vector.at({0, 0, 0}) == 14.0f);
    assert(batched_matrix_vector.at({0, 0, 1}) == 32.0f);
    assert(batched_matrix_vector.at({1, 0, 0}) == 50.0f);
    assert(batched_matrix_vector.at({1, 0, 1}) == 68.0f);

    expect_invalid([&] { (void)matmul(left, left); });
    expect_invalid([&] { (void)matmul(a, Tensor<float>({4})); });
    expect_invalid([&] {
        Tensor<float> scalar_operand({}, {2.0f});
        (void)matmul(scalar_operand, vector);
    });
    expect_invalid([&] {
        (void)matmul(
            Tensor<float>({2, 2, 3}),
            Tensor<float>({4, 3, 2})
        );
    });

    // Extreme finite values must not overflow mean/stddev intermediates.
    const double largest = std::numeric_limits<double>::max();
    Tensor<double> extreme_values({2}, {largest, -largest});
    assert(mean(extreme_values).at({}) == 0.0);
    assert(std::isinf(variance(extreme_values).at({})));
    assert(std::abs(stddev(extreme_values).at({}) / largest - 1.0) < 1e-15);

    Tensor<double> constant_extreme({2}, {largest, largest});
    assert(variance(constant_extreme).at({}) == 0.0);
    assert(stddev(constant_extreme).at({}) == 0.0);

    Tensor<double> non_finite_values(
        {2}, {std::numeric_limits<double>::infinity(), 1.0}
    );
    assert(std::isnan(variance(non_finite_values).at({})));
    assert(std::isinf(mean(non_finite_values).at({})));
    // Streaming mean preserves NaN and mixed-infinity semantics.
    Tensor<double> nan_mean_values(
        {2}, {std::numeric_limits<double>::quiet_NaN(), 1.0}
    );
    assert(std::isnan(mean(nan_mean_values).at({})));
    Tensor<double> mixed_infinities(
        {2}, {std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()}
    );
    assert(std::isnan(mean(mixed_infinities).at({})));
    Tensor<double> axis_non_finite(
        {2, 2}, {std::numeric_limits<double>::infinity(), 1.0,
                 std::numeric_limits<double>::quiet_NaN(), 2.0}
    );
    const auto axis_non_finite_mean = mean(axis_non_finite, 1);
    assert(std::isinf(axis_non_finite_mean.at({0})));
    assert(std::isnan(axis_non_finite_mean.at({1})));


    std::cout << "REDUCCIONES: OK\n";
    std::cout << "MATMUL 2D: OK\n";
    std::cout << "CASOS LIMITE Y VISTAS: OK\n";
    std::cout << "TODAS LAS PRUEBAS LINALG: OK\n";
}
