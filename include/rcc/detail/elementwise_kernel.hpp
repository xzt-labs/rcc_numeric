#pragma once

#include "iteration_plan.hpp"
#include "sqrt_simd_kernel.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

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
    const SqrtOperation&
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

// General-rank strided fallbacks. IterationPlan performs validation and
// broadcasting setup once; these remain the fallback for arbitrary views.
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

} // namespace detail
} // namespace rcc
