#include "rcc/detail/iteration_plan.hpp"
#include "rcc/operations.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

int main() {
    using namespace rcc;

    Tensor<float> a({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor<float> b({3}, {10, 20, 30});

    auto c = add(a, b);

    assert(c.shape() == std::vector<std::size_t>({2, 3}));
    assert(c.at({0, 0}) == 11);
    assert(c.at({0, 1}) == 22);
    assert(c.at({0, 2}) == 33);
    assert(c.at({1, 0}) == 14);
    assert(c.at({1, 1}) == 25);
    assert(c.at({1, 2}) == 36);

    // Same-shape contiguous binary fast path.
    auto same_shape = add(a, a);
    assert(same_shape.shape() == a.shape());
    assert(same_shape.at({0, 0}) == 2);
    assert(same_shape.at({1, 2}) == 12);

    // Non-contiguous views must retain the stride-aware fallback.
    auto transposed = a.transpose();
    assert(!transposed.is_contiguous());
    auto transposed_plus_one = add(transposed, 1.0f);
    assert(transposed_plus_one.at({0, 1}) == 5);
    assert(transposed_plus_one.at({2, 1}) == 7);

    // Scalar elementwise operations preserve the physical order of
    // Fortran-contiguous transpose views as well.
    auto transposed_scaled = multiply(transposed, 2.0f);
    assert(transposed_scaled.is_fortran_contiguous());
    assert(!transposed_scaled.is_contiguous());
    assert(transposed_scaled.at({0, 1}) == 8.0f);
    assert(transposed_scaled.at({2, 1}) == 12.0f);

    auto d = multiply(c, 2.0f);
    assert(d.at({0, 0}) == 22);
    assert(d.at({1, 2}) == 72);

    auto e = subtract(c, b);
    assert(e.at({0, 0}) == 1);
    assert(e.at({1, 2}) == 6);

    auto f = divide(d, 2.0f);
    assert(f.at({1, 2}) == 36);

    auto g = sqrt(Tensor<float>({3}, {1, 4, 9}));
    assert(std::abs(g.at({0}) - 1.0f) < 1e-6f);
    assert(std::abs(g.at({1}) - 2.0f) < 1e-6f);
    assert(std::abs(g.at({2}) - 3.0f) < 1e-6f);

    auto h = exp(Tensor<float>({1}, {0}));
    assert(std::abs(h.at({0}) - 1.0f) < 1e-6f);

    auto j = log(Tensor<float>({1}, {1}));
    assert(std::abs(j.at({0})) < 1e-6f);

    // Strided unary kernel: transpose views avoid per-element unravel_index/at.
    auto transposed_sqrt = sqrt(transposed);
    assert(transposed_sqrt.shape() == transposed.shape());
    assert(std::abs(transposed_sqrt.at({0, 1}) - 2.0f) < 1e-6f);
    assert(std::abs(transposed_sqrt.at({2, 1}) - std::sqrt(6.0f)) < 1e-6f);
    assert(transposed_sqrt.is_fortran_contiguous());
    assert(!transposed_sqrt.is_contiguous());

    // Fortran-order unary output: non-square transpose preserves physical
    // traversal order and can be materialized as C-contiguous on demand.
    std::vector<float> fortran_values(37 * 41);
    for (std::size_t i = 0; i < fortran_values.size(); ++i)
        fortran_values[i] = static_cast<float>(i + 1);
    Tensor<float> fortran_source({37, 41}, std::move(fortran_values));
    const auto fortran_view = fortran_source.transpose();
    const auto fortran_result = sqrt(fortran_view);
    assert(fortran_result.shape() == std::vector<std::size_t>({41, 37}));
    assert(fortran_result.is_fortran_contiguous());
    assert(!fortran_result.is_contiguous());
    assert(std::abs(fortran_result.at({0, 0}) - 1.0f) < 1e-6f);
    assert(std::abs(
        fortran_result.at({17, 23}) -
        std::sqrt(fortran_source.at({23, 17}))
    ) < 1e-6f);
    assert(std::abs(
        fortran_result.at({40, 36}) -
        std::sqrt(fortran_source.at({36, 40}))
    ) < 1e-6f);
    auto c_order_result = fortran_result.contiguous();
    assert(c_order_result.is_contiguous());
    assert(c_order_result.at({17, 23}) == fortran_result.at({17, 23}));
    assert(c_order_result.at({40, 36}) == fortran_result.at({40, 36}));
    assert(c_order_result.at({0, 0}) == fortran_result.at({0, 0}));

    // A Fortran-contiguous view with a non-zero storage offset must also
    // materialize correctly without reconstructing an index per element.
    auto fortran_offset_view = fortran_view.slice(1, 1, 36);
    assert(fortran_offset_view.is_fortran_contiguous());
    auto offset_c_result = fortran_offset_view.contiguous();
    assert(offset_c_result.is_contiguous());
    assert(offset_c_result.at({0, 7}) == fortran_offset_view.at({0, 7}));
    assert(offset_c_result.at({40, 34}) == fortran_offset_view.at({40, 34}));

    bool fortran_data_ptr_rejected = false;
    try {
        (void)fortran_result.data_ptr();
    } catch (const std::logic_error&) {
        fortran_data_ptr_rejected = true;
    }
    assert(fortran_data_ptr_rejected);

    // Broadcasting con dos dimensiones
    Tensor<float> x({2, 1}, {10, 20});
    Tensor<float> y({1, 3}, {1, 2, 3});

    auto z = add(x, y);

    assert(z.shape() == std::vector<std::size_t>({2, 3}));
    assert(z.at({0, 2}) == 13);
    assert(z.at({1, 0}) == 21);
    assert(z.at({1, 2}) == 23);

    // Formas incompatibles
    bool rejected = false;

    try {
        Tensor<float> p({2, 3});
        Tensor<float> q({2, 4});
        auto invalid = add(p, q);
        (void)invalid;
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    assert(rejected);

    // Tensor vacío
    Tensor<float> empty({2, 0, 3});
    auto empty_result = add(empty, 1.0f);
    assert(empty_result.size() == 0);
    assert(empty_result.shape() ==
           std::vector<std::size_t>({2, 0, 3}));

    // Floating-point exceptional values follow IEEE 754 semantics.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto zero_division = divide(Tensor<float>({2}, {1.0f, -1.0f}), 0.0f);
    assert(std::isinf(zero_division.at({0})) &&
           zero_division.at({0}) > 0.0f);
    assert(std::isinf(zero_division.at({1})) &&
           zero_division.at({1}) < 0.0f);

    auto invalid_sqrt = sqrt(Tensor<float>({1}, {-1.0f}));
    assert(std::isnan(invalid_sqrt.at({0})));
    auto zero_log = log(Tensor<float>({1}, {0.0f}));
    assert(std::isinf(zero_log.at({0})) && zero_log.at({0}) < 0.0f);
    auto negative_log = log(Tensor<float>({1}, {-1.0f}));
    assert(std::isnan(negative_log.at({0})));

    auto nan_addition = add(Tensor<float>({2}, {nan, 1.0f}), 1.0f);
    assert(std::isnan(nan_addition.at({0})));
    assert(nan_addition.at({1}) == 2.0f);

    // Binary operations over two non-contiguous views must preserve strides.
    auto transposed_sum = add(transposed, transposed);
    assert(transposed_sum.shape() == transposed.shape());
    assert(transposed_sum.is_fortran_contiguous());
    assert(!transposed_sum.is_contiguous());
    assert(transposed_sum.at({0, 1}) == 8);
    assert(transposed_sum.at({2, 1}) == 12);

    // Stepped slices exercise positive non-unit strides on both operands.
    auto stepped_a = a.slice(1, 0, 3, 2);
    auto stepped_b = a.slice(1, 0, 3, 2);
    assert(!stepped_a.is_contiguous());
    auto stepped_sum = add(stepped_a, stepped_b);
    assert(stepped_sum.shape() == std::vector<std::size_t>({2, 2}));
    assert(stepped_sum.at({0, 0}) == 2);
    assert(stepped_sum.at({0, 1}) == 6);
    assert(stepped_sum.at({1, 0}) == 8);
    assert(stepped_sum.at({1, 1}) == 12);

    // A two-dimensional stepped view can collapse to one affine axis.
    // The 2D dispatcher must accept the compacted rank-1 traversal plan.
    Tensor<float> affine_source(
        {2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}
    );
    const auto affine_view = affine_source.slice(1, 0, 4, 2);
    const auto affine_sum = add(affine_view, affine_view);
    assert(affine_sum.shape() == std::vector<std::size_t>({2, 2}));
    assert(affine_sum.at({0, 0}) == 2);
    assert(affine_sum.at({0, 1}) == 6);
    assert(affine_sum.at({1, 0}) == 10);
    assert(affine_sum.at({1, 1}) == 14);

    // A 1x1 matrix plus a scalar compacts to a scalar traversal plan.
    Tensor<float> singleton_matrix({1, 1}, {3.0f});
    Tensor<float> scalar_tensor({}, {4.0f});
    const auto singleton_sum = add(singleton_matrix, scalar_tensor);
    assert(singleton_sum.shape() == std::vector<std::size_t>({1, 1}));
    assert(singleton_sum.at({0, 0}) == 7.0f);

    // Iterator-backed binary path: row broadcasting over a transposed
    // view, mixed dtypes and a non-zero backing-storage offset.
    Tensor<double> mixed_row({2}, {100.0, 200.0});
    auto transposed_broadcast = add(transposed, mixed_row);
    static_assert(std::is_same_v<decltype(transposed_broadcast), Tensor<double>>);
    assert(transposed_broadcast.shape() == std::vector<std::size_t>({3, 2}));
    assert(transposed_broadcast.at({0, 0}) == 101.0);
    assert(transposed_broadcast.at({0, 1}) == 204.0);
    assert(transposed_broadcast.at({2, 0}) == 103.0);
    assert(transposed_broadcast.at({2, 1}) == 206.0);

    // Broadcasting an empty leading dimension performs no reads.
    Tensor<float> empty_rows({0, 1});
    Tensor<float> one_row({1, 3}, {1.0f, 2.0f, 3.0f});
    auto empty_broadcast = add(empty_rows, one_row);
    assert(empty_broadcast.shape() == std::vector<std::size_t>({0, 3}));
    assert(empty_broadcast.size() == 0);

    // A sliced view starts at a non-zero backing-storage offset.
    auto offset_view = a.slice(0, 1, 2);
    auto offset_sum = add(offset_view, b);
    assert(offset_sum.shape() == std::vector<std::size_t>({1, 3}));
    assert(offset_sum.at({0, 0}) == 14);
    assert(offset_sum.at({0, 2}) == 36);

    // NumPy-compatible broadcasting across three dimensions:
    // (2, 3, 4) + (4,) repeats the trailing vector over every outer slice.
    Tensor<float> volume({2, 3, 4}, std::vector<float>{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
    });
    Tensor<float> trailing_row({4}, {100, 200, 300, 400});
    const auto volume_plus_row = add(volume, trailing_row);
    assert(volume_plus_row.shape() ==
           std::vector<std::size_t>({2, 3, 4}));
    assert(volume_plus_row.at({0, 0, 0}) == 101.0f);
    assert(volume_plus_row.at({0, 2, 3}) == 412.0f);
    assert(volume_plus_row.at({1, 1, 2}) == 319.0f);
    assert(volume_plus_row.at({1, 2, 3}) == 424.0f);

    // A (2, 3, 1) operand broadcasts down the final axis of (2, 3, 4).
    Tensor<float> per_row({2, 3, 1}, {10, 20, 30, 40, 50, 60});
    const auto volume_plus_column = add(volume, per_row);
    assert(volume_plus_column.shape() ==
           std::vector<std::size_t>({2, 3, 4}));
    assert(volume_plus_column.at({0, 0, 0}) == 11.0f);
    assert(volume_plus_column.at({0, 0, 3}) == 14.0f);
    assert(volume_plus_column.at({1, 2, 0}) == 81.0f);
    assert(volume_plus_column.at({1, 2, 3}) == 84.0f);

    // Four-dimensional broadcasting with singleton axes on both operands:
    // (2, 1, 3, 1) + (1, 4, 1, 5) -> (2, 4, 3, 5).
    Tensor<float> four_d_left({2, 1, 3, 1}, {1, 2, 3, 4, 5, 6});
    std::vector<float> four_d_right_values(20);
    for (std::size_t i = 0; i < four_d_right_values.size(); ++i)
        four_d_right_values[i] = static_cast<float>(100 + i);
    Tensor<float> four_d_right({1, 4, 1, 5}, four_d_right_values);
    const auto four_d_sum = add(four_d_left, four_d_right);
    assert(four_d_sum.shape() ==
           std::vector<std::size_t>({2, 4, 3, 5}));
    assert(four_d_sum.at({0, 0, 0, 0}) == 101.0f);
    assert(four_d_sum.at({0, 3, 2, 4}) == 122.0f);
    assert(four_d_sum.at({1, 0, 2, 0}) == 106.0f);
    assert(four_d_sum.at({1, 3, 2, 4}) == 125.0f);

    // Rank-1 broadcasting: a singleton vector expands without materializing copies.
    Tensor<float> singleton_vector({1}, {7.0f});
    Tensor<float> ordinary_vector({5}, {1, 2, 3, 4, 5});
    const auto rank_one_sum = add(singleton_vector, ordinary_vector);
    assert(rank_one_sum.shape() == std::vector<std::size_t>({5}));
    assert(rank_one_sum.at({0}) == 8.0f);
    assert(rank_one_sum.at({4}) == 12.0f);

    // Rank-5 broadcasting verifies that traversal is not specialized to 3D/4D:
    // (2, 1, 3, 1, 2) + (1, 4, 1, 5, 1) -> (2, 4, 3, 5, 2).
    Tensor<float> five_d_left({2, 1, 3, 1, 2}, {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
    });
    std::vector<float> five_d_right_values(20);
    for (std::size_t i = 0; i < five_d_right_values.size(); ++i)
        five_d_right_values[i] = static_cast<float>(100 + i);
    Tensor<float> five_d_right({1, 4, 1, 5, 1}, five_d_right_values);
    const auto five_d_sum = add(five_d_left, five_d_right);
    assert(five_d_sum.shape() ==
           std::vector<std::size_t>({2, 4, 3, 5, 2}));
    assert(five_d_sum.at({0, 0, 0, 0, 0}) == 101.0f);
    assert(five_d_sum.at({1, 2, 1, 3, 0}) == 122.0f);
    assert(five_d_sum.at({1, 3, 2, 4, 1}) == 131.0f);

    for (std::size_t i0 = 0; i0 < 2; ++i0) {
        for (std::size_t i1 = 0; i1 < 4; ++i1) {
            for (std::size_t i2 = 0; i2 < 3; ++i2) {
                for (std::size_t i3 = 0; i3 < 5; ++i3) {
                    for (std::size_t i4 = 0; i4 < 2; ++i4) {
                        const float expected =
                            five_d_left.at({i0, 0, i2, 0, i4}) +
                            five_d_right.at({0, i1, 0, i3, 0});
                        assert(five_d_sum.at({i0, i1, i2, i3, i4}) ==
                               expected);
                    }
                }
            }
        }
    }

    // Rank-3 broadcasting also works with a transposed/non-contiguous view.
    Tensor<float> cube_source({2, 3, 4}, std::vector<float>{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
    });
    const auto cube_permuted = cube_source.permute({1, 0, 2});
    Tensor<float> cube_row({4}, {1, 10, 100, 1000});
    const auto permuted_sum = add(cube_permuted, cube_row);
    assert(permuted_sum.shape() ==
           std::vector<std::size_t>({3, 2, 4}));
    assert(permuted_sum.at({0, 0, 0}) == 2.0f);
    assert(permuted_sum.at({2, 1, 3}) == 1024.0f);

    // IterationPlan scalar and rank-1 paths avoid allocating an odometer.
    {
        using namespace rcc::detail;
        TensorLayout scalar_layout({}, sizeof(float));
        const auto scalar_plan = IterationPlan<1>::make(
            {},
            std::array<IterationOperand, 1>{{
                {&scalar_layout, sizeof(float), 1}
            }}
        );
        std::size_t scalar_visits = 0;
        scalar_plan.for_each([&](std::size_t flat, const auto& offsets) {
            assert(flat == 0);
            assert(offsets[0] == 0);
            ++scalar_visits;
        });
        assert(scalar_visits == 1);

        TensorLayout stepped_layout({3}, {2 * static_cast<std::ptrdiff_t>(sizeof(float))}, 1);
        const auto stepped_plan = IterationPlan<1>::make(
            {3},
            std::array<IterationOperand, 1>{{
                {&stepped_layout, sizeof(float), 6}
            }}
        );
        const std::vector<std::ptrdiff_t> expected_offsets{1, 3, 5};
        std::vector<std::ptrdiff_t> actual_offsets;
        stepped_plan.for_each([&](std::size_t, const auto& offsets) {
            actual_offsets.push_back(offsets[0]);
        });
        assert(actual_offsets == expected_offsets);
    }
    std::cout << "BROADCASTING: OK\n";
    std::cout << "OPERACIONES BINARIAS: OK\n";
    std::cout << "OPERACIONES ESCALAR: OK\n";
    std::cout << "OPERACIONES UNARIAS: OK\n";
    std::cout << "FORMAS INCOMPATIBLES: OK\n";
    std::cout << "TENSORES VACIOS: OK\n";
    std::cout << "TODAS LAS PRUEBAS OPERATIONS: OK\n";

    return 0;
}
