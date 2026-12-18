#include "rcc/tensor.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using rcc::Tensor;

    // EXPAND_DIMS: insercion de ejes
    Tensor<double> matrix({2, 3}, {1, 2, 3, 4, 5, 6});

    auto leading = matrix.expand_dims(0);
    assert((leading.shape() == std::vector<std::size_t>{1, 2, 3}));
    assert(leading.at({0, 1, 2}) == 6);

    auto trailing = matrix.expand_dims(-1);
    assert((trailing.shape() == std::vector<std::size_t>{2, 3, 1}));
    assert(trailing.at({1, 2, 0}) == 6);

    // Las vistas comparten almacenamiento.
    leading.at({0, 0, 0}) = 10;
    assert(matrix.at({0, 0}) == 10);

    std::cout << "EXPAND_DIMS Y VISTAS COMPARTIDAS: OK\n";

    // EXPAND_DIMS sobre un tensor de rango cero.
    Tensor<double> scalar(
        std::vector<std::size_t>{},
        std::vector<double>{3.5}
    );
    auto scalar_expanded = scalar.expand_dims(0);
    assert((scalar_expanded.shape() == std::vector<std::size_t>{1}));
    assert(scalar_expanded.at({0}) == 3.5);

    // SQUEEZE: eliminar todos los ejes unitarios.
    Tensor<double> padded(
        {1, 2, 1, 3, 1},
        {1, 2, 3, 4, 5, 6}
    );

    auto compact = padded.squeeze();
    assert((compact.shape() == std::vector<std::size_t>{2, 3}));
    assert(compact.at({1, 2}) == 6);

    // SQUEEZE: eliminar solamente los ejes solicitados.
    auto selected = padded.squeeze({0, 2, 4});
    assert((selected.shape() == std::vector<std::size_t>{2, 3}));
    assert(selected.at({1, 2}) == 6);

    // Ejes negativos.
    auto negative = padded.squeeze({-1, -3, -5});
    assert((negative.shape() == std::vector<std::size_t>{2, 3}));

    std::cout << "SQUEEZE TOTAL Y SELECTIVO: OK\n";

    // SQUEEZE devuelve una vista compartida.
    compact.at({0, 0}) = 99;
    assert(padded.at({0, 0, 0, 0, 0}) == 99);

    std::cout << "SQUEEZE: MEMORIA COMPARTIDA: OK\n";

    // Volver de un tensor expandido a su forma original.
    auto restored = trailing.squeeze();
    assert((restored.shape() == std::vector<std::size_t>{2, 3}));

    auto scalar_restored = scalar_expanded.squeeze();
    assert(scalar_restored.dimensions() == 0);
    assert(scalar_restored.size() == 1);
    assert(scalar_restored.at({}) == 3.5);

    std::cout << "EXPAND_DIMS + SQUEEZE: OK\n";

    // Validacion de errores.
    bool invalid = false;
    try { matrix.expand_dims(4); }
    catch (const std::out_of_range&) { invalid = true; }
    assert(invalid);

    invalid = false;
    try { matrix.expand_dims(-4); }
    catch (const std::out_of_range&) { invalid = true; }
    assert(invalid);

    invalid = false;
    try { matrix.squeeze(1); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);

    invalid = false;
    try { padded.squeeze({0, 0}); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);

    invalid = false;
    try { padded.squeeze(8); }
    catch (const std::out_of_range&) { invalid = true; }
    assert(invalid);

    invalid = false;
    try { padded.squeeze(std::vector<std::ptrdiff_t>{5}); }
    catch (const std::out_of_range&) { invalid = true; }
    assert(invalid);

    std::cout << "VALIDACION DE EJES Y ERRORES: OK\n";
    std::cout << "TODAS LAS PRUEBAS SHAPE MANIPULATION: OK\n";
}
