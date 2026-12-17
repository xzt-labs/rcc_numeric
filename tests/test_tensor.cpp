#include "rcc/tensor.hpp"

#include <cassert>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using rcc::Tensor;

    // 1. Creacion y dimensiones.
    Tensor<float> a(
        {2, 3},
        std::vector<float>{1, 2, 3, 4, 5, 6}
    );

    assert(a.dimensions() == 2);
    assert(a.size() == 6);
    assert(a.nbytes() == 24);
    assert(a.dtype() == "float32");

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

    // Una dimension cero debe prevalecer aunque otras dimensiones
    // tengan un producto que desbordaria size_t.
    const auto huge = std::numeric_limits<std::size_t>::max();
    Tensor<float> huge_empty({huge, huge, 0});
    assert(huge_empty.size() == 0);
    assert(huge_empty.nbytes() == 0);
\n    Tensor<float> normal({2, 3});
    assert(normal.strides() == std::vector<std::ptrdiff_t>({12, 4}));

    // 8. fill() sobre una vista vacia al final del almacenamiento.
    Tensor<float> source({3}, std::vector<float>{10, 20, 30});
    auto empty_view = source.slice(0, 3, 3);

    assert(empty_view.size() == 0);
    empty_view.fill(7.0f);

    assert(source.at({0}) == 10);
    assert(source.at({1}) == 20);
    assert(source.at({2}) == 30);

    // fill() debe respetar los strides de vistas no contiguas.
    Tensor<float> fill_source(
        {2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}
    );
    auto fill_transposed = fill_source.transpose();
    assert(!fill_transposed.is_contiguous());
    fill_transposed.fill(8.0f);
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            assert(fill_source.at({row, col}) == 8.0f);
        }
    }

    Tensor<float> fill_step_source(
        {6}, std::vector<float>{0, 1, 2, 3, 4, 5}
    );
    auto fill_step = fill_step_source.slice(0, 0, 6, 2);
    fill_step.fill(9.0f);
    assert(fill_step_source.at({0}) == 9.0f);
    assert(fill_step_source.at({1}) == 1.0f);
    assert(fill_step_source.at({2}) == 9.0f);
    assert(fill_step_source.at({3}) == 3.0f);
    assert(fill_step_source.at({4}) == 9.0f);
    assert(fill_step_source.at({5}) == 5.0f);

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

    std::cout << "TODAS LAS PRUEBAS TENSOR: OK\n";
    std::cout << "Shape: (2, 3)\n";
    std::cout << "Strides: (12, 4) bytes\n";
    std::cout << "Vista compartida: OK\n";
    std::cout << "Tipos: float32 y float64\n";
    std::cout << "Escalares y tensores vacios: OK\n";
}
