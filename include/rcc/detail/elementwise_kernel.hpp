#pragma once

#include "iteration_plan.hpp"
#include "sqrt_simd_kernel.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {
namespace detail {

// Linear kernel for an already contiguous physical traversal. The caller
// selects C or Fortran order before entering this loop.
template<typename Out, typename Input, typename Function>
void contiguous_unary_kernel(
    std::size_t count,
    const Input* input,
    Out* output,
    Function&& function
) {
    auto&& fn = function;
    for (std::size_t i = 0; i < count; ++i)
        output[i] = fn(static_cast<Out>(input[i]));
}

// Specialized contiguous unary dispatch for square root. Keeping this
// overload beside the generic elementwise kernel lets unary_op use one
// execution entry point while preserving the SIMD implementation.
template<typename Out, typename Input>
void contiguous_unary_kernel(
    std::size_t count,
    const Input* input,
    Out* output,
    SqrtOperation&
) {
    contiguous_sqrt_kernel<Out>(count, input, output);
}

// Rank-2 binary traversal. The inner loop always follows the selected output
// storage order; operand strides (including zero broadcast strides) are
// advanced as pointers, without rebuilding coordinates for every element.
template<typename Out, typename A, typename B, typename Function>
void matrix_binary_kernel(
    const IterationPlan<2>& plan,
    const A* a_storage,
    const B* b_storage,
    Out* output,
    bool fortran_order,
    Function&& function
) {
    if (plan.size() == 0) return;

    const auto& shape = plan.shape();
    const std::size_t rows = shape[0];
    const std::size_t columns = shape[1];
    const auto& operands = plan.operands();

    const A* a_outer = a_storage +
        static_cast<std::size_t>(operands[0].initial_offset);
    const B* b_outer = b_storage +
        static_cast<std::size_t>(operands[1].initial_offset);

    auto&& fn = function;
    if (fortran_order) {
        Out* output_outer = output;
        for (std::size_t column = 0; column < columns; ++column) {
            const A* a_inner = a_outer;
            const B* b_inner = b_outer;
            Out* output_inner = output_outer;
            for (std::size_t row = 0; row < rows; ++row) {
                *output_inner = fn(
                    static_cast<Out>(*a_inner),
                    static_cast<Out>(*b_inner)
                );
                if (row + 1 < rows) {
                    a_inner += operands[0].strides[0];
                    b_inner += operands[1].strides[0];
                }
                ++output_inner;
            }
            if (column + 1 < columns) {
                a_outer += operands[0].strides[1];
                b_outer += operands[1].strides[1];
                output_outer += rows;
            }
        }
        return;
    }

    Out* output_outer = output;
    for (std::size_t row = 0; row < rows; ++row) {
        const A* a_inner = a_outer;
        const B* b_inner = b_outer;
        Out* output_inner = output_outer;
        for (std::size_t column = 0; column < columns; ++column) {
            *output_inner++ = fn(
                static_cast<Out>(*a_inner),
                static_cast<Out>(*b_inner)
            );
            if (column + 1 < columns) {
                a_inner += operands[0].strides[1];
                b_inner += operands[1].strides[1];
            }
        }
        if (row + 1 < rows) {
            a_outer += operands[0].strides[0];
            b_outer += operands[1].strides[0];
            output_outer += columns;
        }
    }
}

// Arbitrary-rank binary traversal. The final axis is handled as a tight
// inner loop; only outer coordinates are advanced between contiguous output
// segments. A zero effective stride naturally repeats broadcast values.
template<typename Out, typename A, typename B, typename Function>
void strided_binary_kernel(
    const IterationPlan<2>& plan,
    const A* a_storage,
    const B* b_storage,
    Out* output,
    Function&& function
) {
    if (plan.size() == 0) return;

    const auto& shape = plan.shape();
    if (shape.empty()) {
        plan.for_each([&](std::size_t linear, const auto& offsets) {
            output[linear] = function(
                static_cast<Out>(a_storage[static_cast<std::size_t>(offsets[0])]),
                static_cast<Out>(b_storage[static_cast<std::size_t>(offsets[1])])
            );
        });
        return;
    }

    const std::size_t rank = shape.size();
    const std::size_t inner_size = shape.back();
    const std::size_t outer_size = plan.size() / inner_size;
    const auto& operands = plan.operands();

    std::vector<std::size_t> coordinates(rank - 1, 0);
    std::ptrdiff_t a_base = operands[0].initial_offset;
    std::ptrdiff_t b_base = operands[1].initial_offset;
    auto&& fn = function;

    for (std::size_t outer = 0; outer < outer_size; ++outer) {
        const A* a_inner = a_storage + a_base;
        const B* b_inner = b_storage + b_base;
        Out* out_inner = output + outer * inner_size;
        const auto a_stride = operands[0].strides.back();
        const auto b_stride = operands[1].strides.back();

        for (std::size_t inner = 0; inner < inner_size; ++inner) {
            *out_inner++ = fn(
                static_cast<Out>(*a_inner),
                static_cast<Out>(*b_inner)
            );
            if (inner + 1 < inner_size) {
                a_inner += a_stride;
                b_inner += b_stride;
            }
        }

        if (outer + 1 == outer_size) break;
        for (std::size_t axis = rank - 1; axis-- > 0;) {
            ++coordinates[axis];
            if (coordinates[axis] < shape[axis]) {
                a_base += operands[0].strides[axis];
                b_base += operands[1].strides[axis];
                break;
            }

            coordinates[axis] = 0;
            if (operands[0].strides[axis] != 0) {
                a_base -= operands[0].strides[axis] *
                    static_cast<std::ptrdiff_t>(shape[axis] - 1);
            }
            if (operands[1].strides[axis] != 0) {
                b_base -= operands[1].strides[axis] *
                    static_cast<std::ptrdiff_t>(shape[axis] - 1);
            }
        }
    }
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

} // namespace detail
} // namespace rcc
