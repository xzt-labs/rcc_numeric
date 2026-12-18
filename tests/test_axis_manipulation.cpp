#include "rcc/tensor.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using rcc::Tensor;

    Tensor<int> tensor(
        {2, 3, 4},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
         12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
    );

    // swapaxes: forma, strides, correspondencia de índices y vista compartida.
    auto swapped = tensor.swapaxes(0, 2);
    assert((swapped.shape() == std::vector<std::size_t>{4, 3, 2}));
    assert((swapped.strides() == std::vector<std::ptrdiff_t>{4, 16, 48}));
    assert(swapped.at({3, 2, 1}) == 23);
    swapped.at({0, 0, 0}) = 100;
    assert(tensor.at({0, 0, 0}) == 100);

    // Ejes negativos y mismo eje.
    auto negative_swap = tensor.swapaxes(-1, -3);
    assert((negative_swap.shape() == std::vector<std::size_t>{4, 3, 2}));
    auto identity_swap = tensor.swapaxes(1, -2);
    assert((identity_swap.shape() == tensor.shape()));

    // moveaxis de un solo eje.
    auto moved = tensor.moveaxis(0, -1);
    assert((moved.shape() == std::vector<std::size_t>{3, 4, 2}));
    assert(moved.at({2, 3, 1}) == tensor.at({1, 2, 3}));
    moved.at({0, 0, 0}) = 101;
    assert(tensor.at({0, 0, 0}) == 101);

    auto moved_from_end = tensor.moveaxis(-1, 0);
    assert((moved_from_end.shape() == std::vector<std::size_t>{4, 2, 3}));

    // Movimiento simultáneo de varios ejes: orden final [2, 0, 1].
    auto multi = tensor.moveaxis(
        std::vector<std::ptrdiff_t>{0, 2},
        std::vector<std::ptrdiff_t>{1, 0}
    );
    assert((multi.shape() == std::vector<std::size_t>{4, 2, 3}));
    assert(multi.at({3, 1, 2}) == tensor.at({1, 2, 3}));

    // Vistas no contiguas mantienen sus strides y almacenamiento.
    auto sliced = tensor.slice(1, 0, 3, 2);
    auto sliced_moved = sliced.moveaxis(0, 2);
    assert((sliced.shape() == std::vector<std::size_t>{2, 2, 4}));
    assert((sliced_moved.shape() == std::vector<std::size_t>{2, 4, 2}));
    sliced_moved.at({0, 0, 0}) = 102;
    assert(tensor.at({0, 0, 0}) == 102);

    // Tensores vacíos conservan la semántica de forma.
    Tensor<int> empty({2, 0, 3});
    assert((empty.swapaxes(0, 2).shape() ==
            std::vector<std::size_t>{3, 0, 2}));
    assert((empty.moveaxis(1, 0).shape() ==
            std::vector<std::size_t>{0, 2, 3}));

    // Una lista vacía de ejes es una permutación identidad.
    auto unchanged = tensor.moveaxis(
        std::vector<std::ptrdiff_t>{},
        std::vector<std::ptrdiff_t>{}
    );
    assert(unchanged.shape() == tensor.shape());

    auto expect_out_of_range = [](auto&& operation) {
        bool detected = false;
        try {
            operation();
        } catch (const std::out_of_range&) {
            detected = true;
        }
        assert(detected);
    };
    auto expect_invalid = [](auto&& operation) {
        bool detected = false;
        try {
            operation();
        } catch (const std::invalid_argument&) {
            detected = true;
        }
        assert(detected);
    };

    expect_out_of_range([&] { tensor.swapaxes(0, 3); });
    expect_out_of_range([&] { tensor.swapaxes(-4, 0); });
    expect_out_of_range([&] { tensor.moveaxis(0, 3); });
    expect_out_of_range([&] { tensor.moveaxis(-4, 0); });
    expect_invalid([&] {
        tensor.moveaxis(
            std::vector<std::ptrdiff_t>{0, 0},
            std::vector<std::ptrdiff_t>{1, 2}
        );
    });
    expect_invalid([&] {
        tensor.moveaxis(
            std::vector<std::ptrdiff_t>{0, 1},
            std::vector<std::ptrdiff_t>{2, 2}
        );
    });
    expect_invalid([&] {
        tensor.moveaxis(
            std::vector<std::ptrdiff_t>{0},
            std::vector<std::ptrdiff_t>{}
        );
    });

    Tensor<int> scalar({}, {7});
    expect_out_of_range([&] { scalar.swapaxes(0, 0); });
    expect_out_of_range([&] { scalar.moveaxis(0, 0); });

    std::cout << "SWAPAXES: ORDEN, STRIDES Y VISTA COMPARTIDA: OK\n";
    std::cout << "MOVEAXIS: EJE SIMPLE Y MULTIPLES EJES: OK\n";
    std::cout << "EJES NEGATIVOS Y TENSORES NO CONTIGUOS: OK\n";
    std::cout << "TENSORES VACIOS Y CASOS LIMITE: OK\n";
    std::cout << "VALIDACION DE ERRORES: OK\n";
    std::cout << "TODAS LAS PRUEBAS AXIS MANIPULATION: OK\n";
}
