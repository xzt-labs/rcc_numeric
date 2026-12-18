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
    plan.for_each([&](std::size_t linear, const auto& offsets) {
        const auto a = static_cast<Out>(
            a_storage[static_cast<std::size_t>(offsets[0])]
        );
        const auto b = static_cast<Out>(
            b_storage[static_cast<std::size_t>(offsets[1])]
        );
        output[linear] = std::forward<Function>(function)(a, b);
    });
}

template<typename Out, typename Input, typename Function>
void strided_unary_kernel(
    const IterationPlan<1>& plan,
    const Input* input_storage,
    Out* output,
    Function&& function
) {
    plan.for_each([&](std::size_t linear, const auto& offsets) {
        const auto value = static_cast<Out>(
            input_storage[static_cast<std::size_t>(offsets[0])]
        );
        output[linear] = std::forward<Function>(function)(value);
    });
}

} // namespace detail
} // namespace rcc
