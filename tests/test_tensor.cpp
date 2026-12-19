#include "rcc/tensor.hpp"
#include "rcc/detail/tensor_layout.hpp"
#include "rcc/detail/iteration_plan.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

int main() {
    using rcc::Tensor;

    static_assert(std::is_same_v<
        decltype(std::declval<const Tensor<float>&>().at(
            std::declval<const std::vector<std::size_t>&>()
        )),
        const float&
    >);

    // TensorLayout stores logical metadata without owning tensor storage.
    rcc::detail::TensorLayout explicit_layout(
        {2, 3}, {12, 4}, 5
    );
    assert(explicit_layout.shape() == std::vector<std::size_t>({2, 3}));
    assert(explicit_layout.strides() ==
           std::vector<std::ptrdiff_t>({12, 4}));
    assert(explicit_layout.offset() == 5);

    rcc::detail::TensorLayout contiguous_layout({2, 3}, sizeof(float));
    assert(contiguous_layout.shape() == std::vector<std::size_t>({2, 3}));
    assert(contiguous_layout.strides() ==
           std::vector<std::ptrdiff_t>({12, 4}));
    assert(contiguous_layout.offset() == 0);

    // IterationPlan prepares broadcasting strides once and advances offsets
    // incrementally, without creating Tensor views or per-element indices.
    using rcc::detail::IterationOperand;
    using rcc::detail::IterationPlan;

    rcc::detail::TensorLayout plan_matrix({2, 3}, {12, 4}, 0);
    rcc::detail::TensorLayout plan_row({3}, {4}, 1);
    auto row_plan = IterationPlan<2>::make(
        {2, 3},
        std::array<IterationOperand, 2>{{
            {&plan_matrix, sizeof(float), 6},
            {&plan_row, sizeof(float), 4}
        }}
    );
    assert(row_plan.size() == 6);
    assert(row_plan.operands()[1].strides ==
           std::vector<std::ptrdiff_t>({0, 1}));
    std::vector<std::array<std::ptrdiff_t, 2>> row_offsets;
    row_plan.for_each([&](std::size_t, const auto& offsets) {
        row_offsets.push_back(offsets);
    });
    assert(row_offsets.size() == 6);
    assert((row_offsets[0] == std::array<std::ptrdiff_t, 2>{0, 1}));
    assert((row_offsets[1] == std::array<std::ptrdiff_t, 2>{1, 2}));
    assert((row_offsets[2] == std::array<std::ptrdiff_t, 2>{2, 3}));
    assert((row_offsets[3] == std::array<std::ptrdiff_t, 2>{3, 1}));
    assert((row_offsets[5] == std::array<std::ptrdiff_t, 2>{5, 3}));

    rcc::detail::TensorLayout plan_column({2, 1}, {4, 4}, 0);
    rcc::detail::TensorLayout plan_row_outer({1, 3}, {12, 4}, 0);
    auto outer_plan = IterationPlan<2>::make(
        {2, 3},
        std::array<IterationOperand, 2>{{
            {&plan_column, sizeof(float), 2},
            {&plan_row_outer, sizeof(float), 3}
        }}
    );
    assert(outer_plan.operands()[0].strides ==
           std::vector<std::ptrdiff_t>({1, 0}));
    assert(outer_plan.operands()[1].strides ==
           std::vector<std::ptrdiff_t>({0, 1}));

    rcc::detail::TensorLayout plan_transposed({2, 3}, {4, 8}, 2);
    auto transpose_plan = IterationPlan<1>::make(
        {2, 3},
        std::array<IterationOperand, 1>{{
            {&plan_transposed, sizeof(float), 8}
        }}
    );
    std::vector<std::ptrdiff_t> transpose_offsets;
    transpose_plan.for_each([&](std::size_t, const auto& offsets) {
        transpose_offsets.push_back(offsets[0]);
    });
    assert(transpose_offsets ==
           std::vector<std::ptrdiff_t>({2, 4, 6, 3, 5, 7}));

    rcc::detail::TensorLayout plan_scalar({}, {}, 3);
    auto scalar_plan = IterationPlan<1>::make(
        {}, std::array<IterationOperand, 1>{{
            {&plan_scalar, sizeof(double), 4}
        }}
    );
    std::size_t scalar_visits = 0;
    scalar_plan.for_each([&](std::size_t index, const auto& offsets) {
        assert(index == 0);
        assert(offsets[0] == 3);
        ++scalar_visits;
    });
    assert(scalar_visits == 1);

    rcc::detail::TensorLayout plan_empty({2, 0, 3}, {0, 0, 0}, 0);
    auto empty_plan = IterationPlan<1>::make(
        {2, 0, 3}, std::array<IterationOperand, 1>{{
            {&plan_empty, sizeof(float), 0}
        }}
    );
    assert(empty_plan.size() == 0);
    std::size_t empty_visits = 0;
    empty_plan.for_each([&](std::size_t, const auto&) { ++empty_visits; });
    assert(empty_visits == 0);

    rcc::detail::TensorLayout incompatible_plan_layout({4}, {4}, 0);
    bool plan_shape_rejected = false;
    try {
        (void)IterationPlan<1>::make(
            {2, 3}, std::array<IterationOperand, 1>{{
                {&incompatible_plan_layout, sizeof(float), 4}
            }}
        );
    } catch (const std::invalid_argument&) {
        plan_shape_rejected = true;
    }
    assert(plan_shape_rejected);

    // 1. Creacion y dimensiones.
    Tensor<float> a(
        {2, 3},
        std::vector<float>{1, 2, 3, 4, 5, 6}
    );

    assert(a.dimensions() == 2);
    assert(a.size() == 6);
    assert(a.nbytes() == 24);
    assert(a.dtype() == "float32");

    const Tensor<float>& const_a = a;
    const float& const_value = const_a.at({1, 2});
    assert(const_value == 6);

    bool overflow_detected = false;
    try {
        Tensor<float> impossible(
            {std::numeric_limits<std::size_t>::max(), 2}
        );
    } catch (const std::overflow_error&) {
        overflow_detected = true;
    }
    assert(overflow_detected);

    // 2. Strides compatibles con almacenamiento C-contiguous.
    assert(a.strides()[0] == 12);
    assert(a.strides()[1] == 4);
    assert(a.is_contiguous());

    // 3. Acceso multidimensional.
    assert(a.at({0, 0}) == 1);
    assert(a.at({1, 2}) == 6);

    // 4. Vista compartida.
    auto view = a.slice(1, 1, 3);

    assert(view.shape()[0] == 2);
    assert(view.shape()[1] == 2);
    assert(view.at({0, 0}) == 2);
    assert(view.at({1, 1}) == 6);

    // Modificar la vista debe modificar el tensor original.
    view.at({0, 0}) = 99;
    assert(a.at({0, 1}) == 99);

    // 5. Slice con salto.
    auto stepped = a.slice(1, 0, 3, 2);
    assert(stepped.shape()[1] == 2);
    assert(stepped.at({0, 1}) == 3);

    // 6. Tensor escalar.
    Tensor<double> scalar({}, std::vector<double>{3.5});
    assert(scalar.dimensions() == 0);
    assert(scalar.size() == 1);
    assert(scalar.at({}) == 3.5);
    assert(scalar.dtype() == "float64");

    // 7. Tensor vacio.
    Tensor<float> empty({2, 0, 3});
    assert(empty.size() == 0);
    assert(empty.nbytes() == 0);

    // 8. Strides de tensores vacios.
    Tensor<float> empty_2({2, 0, 3});
    assert(empty_2.size() == 0);
    assert(empty_2.strides() == std::vector<std::ptrdiff_t>({0, 0, 0}));

    Tensor<float> empty_3({0, 5});
    assert(empty_3.size() == 0);
    assert(empty_3.strides() == std::vector<std::ptrdiff_t>({0, 0}));

    Tensor<float> huge_empty({
        std::numeric_limits<std::size_t>::max(), 2, 0
    });
    assert(huge_empty.size() == 0);
    assert(huge_empty.strides() ==
           std::vector<std::ptrdiff_t>({0, 0, 0}));

    Tensor<float> normal({2, 3});
    assert(normal.strides() == std::vector<std::ptrdiff_t>({12, 4}));
    for (std::size_t i = 0; i < normal.size(); ++i)
        assert(normal.data_ptr()[i] == 0.0f);

    // 8. fill() sobre una vista vacia al final del almacenamiento.
    Tensor<float> source({3}, std::vector<float>{10, 20, 30});
    auto empty_view = source.slice(0, 3, 3);

    assert(empty_view.size() == 0);
    empty_view.fill(7.0f);

    assert(source.at({0}) == 10);
    assert(source.at({1}) == 20);
    assert(source.at({2}) == 30);

    // fill() must also work on non-contiguous views.
    Tensor<float> fill_source({2, 3}, {1, 2, 3, 4, 5, 6});
    auto fill_view = fill_source.transpose();
    fill_view.fill(8.0f);
    for (std::size_t row = 0; row < 2; ++row)
        for (std::size_t col = 0; col < 3; ++col)
            assert(fill_source.at({row, col}) == 8.0f);

    // Slices anidados: offsets, strides y memoria compartida.
    Tensor<float> nested_source(
        {6}, std::vector<float>{0, 1, 2, 3, 4, 5}
    );

    auto first_view = nested_source.slice(0, 1, 6, 2);
    auto second_view = first_view.slice(0, 1, 2);

    assert(first_view.size() == 3);
    assert(second_view.size() == 1);
    assert(second_view.at({0}) == 3);

    second_view.at({0}) = 99;
    assert(nested_source.at({3}) == 99);

    // 9. Validacion de parametros de slice().
    auto expect_invalid = [](auto&& operation) {
        bool detected = false;
        try {
            operation();
        } catch (const std::invalid_argument&) {
            detected = true;
        }
        assert(detected);
    };

    auto expect_out_of_range = [](auto&& operation) {
        bool detected = false;
        try {
            operation();
        } catch (const std::out_of_range&) {
            detected = true;
        }
        assert(detected);
    };

    expect_invalid([&] { a.slice(0, 0, 2, 0); });
    bool stride_overflow_detected = false;
    try {
        source.slice(0, 0, 1, std::numeric_limits<std::ptrdiff_t>::max());
    } catch (const std::overflow_error&) {
        stride_overflow_detected = true;
    }
    assert(stride_overflow_detected);
    expect_invalid([&] { source.slice(0, 0, 0, -1); });
    expect_invalid([&] { source.slice(0, 1, 2, 0); });
    expect_out_of_range([&] { a.slice(2, 0, 1); });
    expect_out_of_range([&] { a.slice(0, 2, 1); });
    expect_out_of_range([&] { a.slice(0, 0, 3); });

    // 10. Validacion de errores de acceso y construccion.
    bool error_detectado = false;

    try {
        a.at({5, 0});
    } catch (const std::out_of_range&) {
        error_detectado = true;
    }

    assert(error_detectado);

    error_detectado = false;

    try {
        Tensor<float> invalid({2, 3}, std::vector<float>{1, 2});
    } catch (const std::invalid_argument&) {
        error_detectado = true;
    }

    assert(error_detectado);

    // Pruebas de reshape.
    Tensor<float> r({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
    auto r2 = r.reshape({3, 2});
    assert(r2.shape() == std::vector<std::size_t>({3, 2}));
    assert(r2.at({2, 1}) == 6);
    r2.at({0, 0}) = 99;
    assert(r.at({0, 0}) == 99);
    auto ri = r.reshape({-1, 2});
    assert(ri.shape() == std::vector<std::size_t>({3, 2}));
    bool re = false;
    try { r.reshape({4, 2}); } catch (const std::invalid_argument&) { re = true; }
    assert(re);
    re = false;
    try { r.reshape({-1, -1}); } catch (const std::invalid_argument&) { re = true; }
    assert(re);
    re = false;
    try { r.reshape({-2, 3}); } catch (const std::invalid_argument&) { re = true; }
    assert(re);
    re = false;
    try { r.slice(1, 0, 3, 2).reshape({4}); } catch (const std::logic_error&) { re = true; }
    assert(re);
    Tensor<float> er({2, 0, 3});
    auto er2 = er.reshape({0, 6});
    assert(er2.size() == 0);
    assert(er2.shape() == std::vector<std::size_t>({0, 6}));

    // Pruebas de transpose.
    Tensor<float> matrix({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
    auto transposed = matrix.transpose();
    assert(transposed.shape() == std::vector<std::size_t>({3, 2}));
    assert(transposed.strides() == std::vector<std::ptrdiff_t>({4, 12}));
    assert(transposed.at({1, 0}) == 2);
    transposed.at({0, 1}) = 40;
    assert(matrix.at({1, 0}) == 40);

    auto custom = matrix.transpose({1, 0});
    assert(custom.shape() == std::vector<std::size_t>({3, 2}));

    Tensor<float> cube({2, 3, 4});
    assert(cube.transpose().shape() == std::vector<std::size_t>({4, 3, 2}));

    bool transpose_error = false;
    try { matrix.transpose({0, 0}); }
    catch (const std::invalid_argument&) { transpose_error = true; }
    assert(transpose_error);

    transpose_error = false;
    try { matrix.transpose({0, 2}); }
    catch (const std::invalid_argument&) { transpose_error = true; }
    assert(transpose_error);

    // Pruebas de expand_dims y squeeze.
    Tensor<float> base({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
    auto expanded = base.expand_dims(1);
    assert(expanded.shape() == std::vector<std::size_t>({2, 1, 3}));
    assert(expanded.at({1, 0, 2}) == 6);
    expanded.at({0, 0, 0}) = 77;
    assert(base.at({0, 0}) == 77);

    auto expanded_end = base.expand_dims(2);
    assert(expanded_end.shape() == std::vector<std::size_t>({2, 3, 1}));

    auto restored = expanded.squeeze(1);
    assert(restored.shape() == base.shape());
    assert(restored.at({0, 0}) == 77);

    Tensor<float> singleton({1, 2, 1, 3});
    auto squeezed = singleton.squeeze();
    assert(squeezed.shape() == std::vector<std::size_t>({2, 3}));

    Tensor<float> scalar_float(std::vector<std::size_t>{}, std::vector<float>{42});
    auto scalar_expanded = scalar_float.expand_dims(0);
    assert(scalar_expanded.shape() == std::vector<std::size_t>({1}));

    bool dimension_error = false;
    try { base.expand_dims(3); }
    catch (const std::out_of_range&) { dimension_error = true; }
    assert(dimension_error);

    dimension_error = false;
    try { base.squeeze(0); }
    catch (const std::invalid_argument&) { dimension_error = true; }
    assert(dimension_error);

    dimension_error = false;
    try { base.squeeze(2); }
    catch (const std::out_of_range&) { dimension_error = true; }
    assert(dimension_error);

    Tensor<float> empty_dims({2, 0, 1});
    assert(empty_dims.squeeze().shape() == std::vector<std::size_t>({2, 0}));
    assert(empty_dims.expand_dims(1).size() == 0);

    Tensor<float> layout_source(
        {2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}
    );
    assert(layout_source.data_ptr()[0] == 1.0f);
    auto contiguous_row = layout_source.slice(0, 1, 2);
    assert(contiguous_row.data_ptr()[0] == 4.0f);
    auto layout_view = layout_source.transpose();
    assert(!layout_view.is_contiguous());
    bool raw_pointer_rejected = false;
    try { (void)layout_view.data_ptr(); }
    catch (const std::logic_error&) { raw_pointer_rejected = true; }
    assert(raw_pointer_rejected);
    auto cloned_layout = layout_view.clone();
    assert(cloned_layout.is_contiguous());
    assert(cloned_layout.shape() == layout_view.shape());
    assert(cloned_layout.at({0, 1}) == layout_view.at({0, 1}));
    cloned_layout.at({0, 0}) = -99.0f;
    assert(layout_source.at({0, 0}) == 1.0f);

    auto materialized = layout_view.contiguous();
    assert(materialized.is_contiguous());
    assert(materialized.shape() == std::vector<std::size_t>({3, 2}));
    assert(materialized.at({0, 1}) == 4.0f);
    materialized.at({0, 0}) = 99.0f;
    assert(layout_source.at({0, 0}) == 1.0f);

    // A shallow Tensor copy aliases the original storage.
    Tensor<float> alignment_probe({1}, std::vector<float>{1.0f});
    const auto address = reinterpret_cast<std::uintptr_t>(
        alignment_probe.data_ptr()
    );
    assert(address % alignof(float) == 0);

    Tensor<float> shallow_source({3}, std::vector<float>{1, 2, 3});
    auto shallow_copy = shallow_source;
    shallow_copy.at({1}) = 20.0f;
    assert(shallow_source.at({1}) == 20.0f);

    // clone() always owns independent contiguous storage.
    auto deep_copy = shallow_source.clone();
    assert(deep_copy.is_contiguous());
    assert(deep_copy.shape() == shallow_source.shape());
    assert(deep_copy.at({1}) == 20.0f);
    deep_copy.at({1}) = 200.0f;
    assert(shallow_source.at({1}) == 20.0f);

    // Move construction transfers the handle without changing storage ownership.
    Tensor<float> move_source({2}, std::vector<float>{7.0f, 8.0f});
    auto* move_storage_address = move_source.data_ptr();
    Tensor<float> moved_tensor(std::move(move_source));
    assert(moved_tensor.data_ptr() == move_storage_address);
    moved_tensor.at({1}) = 80.0f;
    assert(moved_tensor.at({1}) == 80.0f);

    // contiguous() is shallow for contiguous layouts and deep for non-contiguous ones.
    Tensor<float> contiguous_alias_source({2}, std::vector<float>{3.0f, 4.0f});
    auto contiguous_alias = contiguous_alias_source.contiguous();
    contiguous_alias.at({0}) = 30.0f;
    assert(contiguous_alias_source.at({0}) == 30.0f);

    // data_ptr() for an empty contiguous tensor is explicitly null.
    Tensor<float> empty_pointer_tensor({0, 4});
    assert(empty_pointer_tensor.data_ptr() == nullptr);

    // A non-zero offset contiguous slice exposes the first logical element.
    Tensor<float> offset_pointer_source({4}, std::vector<float>{1, 2, 3, 4});
    auto offset_pointer_view = offset_pointer_source.slice(0, 2, 4);
    assert(offset_pointer_view.data_ptr() == offset_pointer_source.data_ptr() + 2);

    // Compose axis permutation, slicing and materialization while retaining
    // correct physical addressing and shared ownership.
    Tensor<float> composed_source(
        {2, 3, 4},
        std::vector<float>{
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
            12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
        }
    );
    auto composed_view = composed_source.permute({2, 0, 1}).slice(0, 1, 4, 2);
    assert(composed_view.shape() == std::vector<std::size_t>({2, 2, 3}));
    assert(composed_view.at({1, 1, 2}) == composed_source.at({1, 2, 3}));
    composed_view.at({0, 0, 1}) = 101.0f;
    assert(composed_source.at({0, 1, 1}) == 101.0f);
    auto composed_copy = composed_view.contiguous();
    composed_copy.at({0, 0, 1}) = -101.0f;
    assert(composed_source.at({0, 1, 1}) == 101.0f);

    // A view keeps its backing storage alive after its source is destroyed.
    auto surviving_view = [] {
        Tensor<std::int32_t> temporary(
            {4}, std::vector<std::int32_t>{11, 22, 33, 44}
        );
        return temporary.slice(0, 1, 4, 2);
    }();
    assert(surviving_view.shape() == std::vector<std::size_t>({2}));
    assert(surviving_view.at({0}) == 22);
    assert(surviving_view.at({1}) == 44);
    surviving_view.at({0}) = 222;

    // Empty slices at the logical end of a stepped view remain valid even
    // when the arithmetic end offset would lie beyond the backing storage.
    Tensor<float> sparse_source(
        {10}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    );
    auto sparse_view = sparse_source.slice(0, 0, 10, 9);
    auto empty_sparse_end = sparse_view.slice(0, 2, 2);
    assert(sparse_view.shape() == std::vector<std::size_t>({2}));
    assert(empty_sparse_end.size() == 0);
    empty_sparse_end.fill(5.0f);
    assert(sparse_source.at({0}) == 0.0f);
    assert(sparse_source.at({9}) == 9.0f);

    Tensor<float> zero_storage({0, 10});
    auto zero_storage_tail = zero_storage.slice(1, 9, 10);
    assert(zero_storage_tail.size() == 0);
    assert(zero_storage_tail.shape() == std::vector<std::size_t>({0, 1}));

    // A3: flatten/ravel/view/permute contracts.
    Tensor<float> transform_source(
        {2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}
    );
    auto permuted = transform_source.permute({1, 0});
    assert(permuted.shape() == std::vector<std::size_t>({3, 2}));
    assert(permuted.strides() == std::vector<std::ptrdiff_t>({4, 12}));
    assert(permuted.at({2, 1}) == 6);
    permuted.at({1, 0}) = 30;
    assert(transform_source.at({0, 1}) == 30);

    auto reshaped_view = transform_source.view({3, 2});
    assert(reshaped_view.shape() == std::vector<std::size_t>({3, 2}));
    reshaped_view.at({2, 1}) = 60;
    assert(transform_source.at({1, 2}) == 60);

    auto flattened_copy = permuted.flatten();
    assert(flattened_copy.shape() == std::vector<std::size_t>({6}));
    assert(flattened_copy.is_contiguous());
    flattened_copy.at({0}) = -1;
    assert(transform_source.at({0, 0}) == 1);

    auto raveled_copy = permuted.ravel();
    assert(raveled_copy.shape() == std::vector<std::size_t>({6}));
    assert(raveled_copy.at({0}) == transform_source.at({0, 0}));
    raveled_copy.at({0}) = -2;
    assert(transform_source.at({0, 0}) == 1);

    auto contiguous_ravel = transform_source.ravel();
    contiguous_ravel.at({0}) = 11;
    assert(transform_source.at({0, 0}) == 11);

    auto contiguous_flatten = transform_source.flatten();
    contiguous_flatten.at({0}) = -3;
    assert(transform_source.at({0, 0}) == 11);

    bool noncontiguous_view_rejected = false;
    try { (void)permuted.view({6}); }
    catch (const std::logic_error&) { noncontiguous_view_rejected = true; }
    assert(noncontiguous_view_rejected);

    Tensor<float> scalar_transform({}, std::vector<float>{5});
    assert(scalar_transform.flatten().shape() ==
           std::vector<std::size_t>({1}));
    assert(scalar_transform.ravel().at({0}) == 5);

    Tensor<float> empty_transform({2, 0, 3});
    assert(empty_transform.flatten().shape() ==
           std::vector<std::size_t>({0}));
    assert(empty_transform.ravel().shape() ==
           std::vector<std::size_t>({0}));
    assert(empty_transform.permute({2, 0, 1}).size() == 0);

    std::cout << "FLATTEN/RAVEL/VIEW/PERMUTE: OK\n";
    std::cout << "CONTIGUOUS MATERIALIZATION: OK\n";
    std::cout << "TODAS LAS PRUEBAS TENSOR: OK\n";
    std::cout << "Shape: (2, 3)\n";
    std::cout << "Strides: (12, 4) bytes\n";
    std::cout << "Vista compartida: OK\n";
    std::cout << "Tipos: float32 y float64\n";
    std::cout << "Escalares y tensores vacios: OK\n";
}
