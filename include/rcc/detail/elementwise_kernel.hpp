#pragma once

#include "iteration_plan.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace rcc {
namespace detail {

// Strided elementwise kernels. Address validation and broadcasting are
// prepared by IterationPlan; the hot loop only loads, computes and stores.
template<typename Out, typename A, typename B, typename Function>
void strided_binary_kernel(
    const IterationPlan<2>& plan,
    const A* a_storage,
    const B* b_storage,
    Out* output,
    Function&& function
) {
    auto&& fn = function;
    plan.for_each([&](std::size_t linear, const auto& offsets) {
        const auto a = static_cast<Out>(
            a_storage[static_cast<std::size_t>(offsets[0])]
        );
        const auto b = static_cast<Out>(
            b_storage[static_cast<std::size_t>(offsets[1])]
        );
        output[linear] = fn(a, b);
    });
}

template<typename Out, typename Input, typename Function>
void strided_unary_kernel(
    const IterationPlan<1>& plan,
    const Input* input_storage,
    Out* output,
    Function&& function
) {
    auto&& fn = function;
    plan.for_each([&](std::size_t linear, const auto& offsets) {
        const auto value = static_cast<Out>(
            input_storage[static_cast<std::size_t>(offsets[0])]
        );
        output[linear] = fn(value);
    });
}


// Tiled unary kernel for a 2D view whose logical axes are the exact
// transpose of contiguous backing storage. It reads each source tile in
// physical order, transposes through a small stack tile, then writes the
// result in contiguous logical row-major order.
template<std::size_t BlockSize = 32, typename Out, typename Input, typename Function>
void transposed_contiguous_unary_kernel(
    std::size_t rows,
    std::size_t columns,
    std::size_t initial_offset,
    const Input* input_storage,
    Out* output,
    Function&& function
) {
    auto&& fn = function;
    // Keep destination tiles in row-major order. This avoids jumping
    // between distant output rows for each column tile.
    for (std::size_t row_base = 0; row_base < rows;
         row_base += BlockSize) {
        const auto row_end =
            row_base + (rows - row_base < BlockSize
                ? rows - row_base : BlockSize);
        for (std::size_t column_base = 0; column_base < columns;
             column_base += BlockSize) {
            const auto column_end =
                column_base + (columns - column_base < BlockSize
                    ? columns - column_base : BlockSize);
            Out tile[BlockSize * BlockSize];

            // Source reads are contiguous along the physical row dimension.
            for (std::size_t column = column_base;
                 column < column_end; ++column) {
                const auto source_base = initial_offset + column * rows;
                for (std::size_t row = row_base; row < row_end; ++row) {
                    tile[(column - column_base) * BlockSize +
                         (row - row_base)] = fn(static_cast<Out>(
                            input_storage[source_base + row]
                        ));
                }
            }

            // Destination writes are contiguous in logical row-major order.
            for (std::size_t row = row_base; row < row_end; ++row) {
                const auto destination_base = row * columns;
                for (std::size_t column = column_base;
                     column < column_end; ++column) {
                    output[destination_base + column] =
                        tile[(column - column_base) * BlockSize +
                             (row - row_base)];
                }
            }
        }
    }
}

} // namespace detail
} // namespace rcc
