#include "rcc/tensor.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using Shape = std::vector<std::size_t>;
using Values = std::vector<std::int32_t>;

struct Reference {
    Shape shape;
    Values values;
};

std::size_t element_count(const Shape& shape) {
    std::size_t count = 1;
    for (const auto dimension : shape) {
        if (dimension == 0) return 0;
        count *= dimension;
    }
    return count;
}

Shape unravel(std::size_t flat, const Shape& shape) {
    Shape index(shape.size(), 0);
    for (std::size_t axis = shape.size(); axis > 0; --axis) {
        index[axis - 1] = flat % shape[axis - 1];
        flat /= shape[axis - 1];
    }
    return index;
}

std::size_t ravel(const Shape& index, const Shape& shape) {
    std::size_t flat = 0;
    for (std::size_t axis = 0; axis < shape.size(); ++axis)
        flat = flat * shape[axis] + index[axis];
    return flat;
}

Reference permute_reference(const Reference& input,
                            const std::vector<std::size_t>& axes) {
    Reference output;
    for (const auto axis : axes) output.shape.push_back(input.shape[axis]);
    output.values.resize(element_count(output.shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel(flat, output.shape);
        Shape in_index(input.shape.size());
        for (std::size_t axis = 0; axis < axes.size(); ++axis)
            in_index[axes[axis]] = out_index[axis];
        output.values[flat] = input.values[ravel(in_index, input.shape)];
    }
    return output;
}

Reference slice_reference(const Reference& input, std::size_t axis,
                          std::size_t start, std::size_t stop,
                          std::size_t step) {
    Reference output{input.shape, {}};
    const auto distance = stop - start;
    output.shape[axis] =
        distance / step + (distance % step != 0 ? 1 : 0);
    output.values.resize(element_count(output.shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        auto in_index = unravel(flat, output.shape);
        in_index[axis] = start + in_index[axis] * step;
        output.values[flat] = input.values[ravel(in_index, input.shape)];
    }
    return output;
}

Reference expand_reference(const Reference& input, std::size_t axis) {
    Reference output = input;
    output.shape.insert(output.shape.begin() + axis, 1);
    return output;
}

Reference squeeze_reference(const Reference& input, std::size_t axis) {
    Reference output = input;
    output.shape.erase(output.shape.begin() + axis);
    return output;
}

void verify(const rcc::Tensor<std::int32_t>& tensor,
            const Reference& reference,
            std::size_t trial, std::size_t step) {
    assert(tensor.shape() == reference.shape);
    assert(tensor.size() == reference.values.size());
    for (std::size_t flat = 0; flat < reference.values.size(); ++flat) {
        const auto index = unravel(flat, reference.shape);
        if (tensor.at(index) != reference.values[flat]) {
            std::cerr << "Mismatch trial=" << trial << " step=" << step
                      << " flat=" << flat << std::endl;
            std::abort();
        }
    }
}

} // namespace

int main() {
    using Tensor = rcc::Tensor<std::int32_t>;
    std::mt19937 rng(0x5A17C0DEu);
    std::uniform_int_distribution<int> rank_distribution(1, 4);
    std::uniform_int_distribution<int> dimension_distribution(0, 4);
    std::uniform_int_distribution<int> operation_distribution(0, 9);

    constexpr std::size_t trials = 500;
    constexpr std::size_t transformations_per_trial = 40;

    for (std::size_t trial = 0; trial < trials; ++trial) {
        Shape initial_shape(static_cast<std::size_t>(rank_distribution(rng)));
        for (auto& dimension : initial_shape)
            dimension = static_cast<std::size_t>(dimension_distribution(rng));

        Values initial_values(element_count(initial_shape));
        std::iota(initial_values.begin(), initial_values.end(),
                  static_cast<std::int32_t>(trial * 1000));

        Tensor tensor(initial_shape, initial_values);
        Reference reference{initial_shape, initial_values};
        verify(tensor, reference, trial, 0);

        for (std::size_t step = 1;
             step <= transformations_per_trial; ++step) {
            const int operation = operation_distribution(rng);

            if (operation == 0 && reference.shape.size() <= 6) {
                // Permute axes, including identity permutations.
                std::vector<std::size_t> axes(reference.shape.size());
                std::iota(axes.begin(), axes.end(), 0);
                std::shuffle(axes.begin(), axes.end(), rng);
                tensor = tensor.permute(axes);
                reference = permute_reference(reference, axes);
            } else if (operation == 1 && !reference.shape.empty()) {
                // Positive-step slices include full, partial, and empty ranges.
                std::uniform_int_distribution<std::size_t> axis_dist(
                    0, reference.shape.size() - 1);
                const auto axis = axis_dist(rng);
                const auto dimension = reference.shape[axis];
                std::uniform_int_distribution<std::size_t> start_dist(
                    0, dimension);
                const auto start = start_dist(rng);
                std::uniform_int_distribution<std::size_t> stop_dist(
                    start, dimension);
                const auto stop = stop_dist(rng);
                std::uniform_int_distribution<std::size_t> step_dist(1, 4);
                const auto slice_step = step_dist(rng);
                tensor = tensor.slice(axis, start, stop,
                    static_cast<std::ptrdiff_t>(slice_step));
                reference = slice_reference(
                    reference, axis, start, stop, slice_step);
            } else if (operation == 2 && reference.shape.size() < 6) {
                std::uniform_int_distribution<std::size_t> axis_dist(
                    0, reference.shape.size());
                const auto axis = axis_dist(rng);
                tensor = tensor.expand_dims(static_cast<std::ptrdiff_t>(axis));
                reference = expand_reference(reference, axis);
            } else if (operation == 3 && reference.shape.size() >= 2) {
                std::uniform_int_distribution<std::size_t> axis_dist(
                    0, reference.shape.size() - 1);
                const auto first = axis_dist(rng);
                const auto second = axis_dist(rng);
                std::vector<std::size_t> axes(reference.shape.size());
                std::iota(axes.begin(), axes.end(), 0);
                std::swap(axes[first], axes[second]);
                tensor = tensor.swapaxes(
                    static_cast<std::ptrdiff_t>(first),
                    static_cast<std::ptrdiff_t>(second));
                reference = permute_reference(reference, axes);
            } else if (operation == 4 && !reference.shape.empty()) {
                std::uniform_int_distribution<std::size_t> axis_dist(
                    0, reference.shape.size() - 1);
                const auto source = axis_dist(rng);
                const auto destination = axis_dist(rng);
                std::vector<std::size_t> axes(reference.shape.size());
                std::iota(axes.begin(), axes.end(), 0);
                const auto moved_axis = axes[source];
                axes.erase(axes.begin() + source);
                axes.insert(axes.begin() + destination, moved_axis);
                tensor = tensor.moveaxis(
                    static_cast<std::ptrdiff_t>(source),
                    static_cast<std::ptrdiff_t>(destination));
                reference = permute_reference(reference, axes);
            } else if (operation == 5) {
                std::vector<std::size_t> singleton_axes;
                for (std::size_t axis = 0; axis < reference.shape.size(); ++axis)
                    if (reference.shape[axis] == 1)
                        singleton_axes.push_back(axis);

                if (!singleton_axes.empty()) {
                    std::uniform_int_distribution<std::size_t> choice(
                        0, singleton_axes.size() - 1);
                    const auto axis = singleton_axes[choice(rng)];
                    tensor = tensor.squeeze(static_cast<std::ptrdiff_t>(axis));
                    reference = squeeze_reference(reference, axis);
                } else if (reference.shape.size() < 6) {
                    const auto axis = reference.shape.size();
                    tensor = tensor.expand_dims(static_cast<std::ptrdiff_t>(axis));
                    reference = expand_reference(reference, axis);
                }
            } else if ((operation == 6 || operation == 7) &&
                       tensor.is_contiguous()) {
                // Reshape and view preserve row-major logical values.
                const auto count = tensor.size();
                if (count == 0) {
                    const std::vector<std::ptrdiff_t> target{0, 1};
                    tensor = operation == 6 ? tensor.reshape(target)
                                            : tensor.view(target);
                    reference.shape = {0, 1};
                } else {
                    const std::vector<std::ptrdiff_t> target{
                        1, static_cast<std::ptrdiff_t>(count)};
                    tensor = operation == 6 ? tensor.reshape(target)
                                            : tensor.view(target);
                    reference.shape = {1, count};
                }
            } else if (operation == 8) {
                // flatten always materializes independent row-major storage.
                tensor = tensor.flatten();
                reference.shape = {reference.values.size()};
            } else if (operation == 9) {
                // ravel preserves values for contiguous and strided inputs.
                tensor = tensor.ravel();
                reference.shape = {reference.values.size()};
            }

            verify(tensor, reference, trial, step);
        }

        // Materialization must preserve logical row-major values and detach.
        auto materialized = tensor.clone();
        verify(materialized, reference, trial, transformations_per_trial + 1);
        if (materialized.size() != 0) {
            const auto index = unravel(0, reference.shape);
            const auto original = tensor.at(index);
            materialized.at(index) = original + 1;
            assert(tensor.at(index) == original);
        }
    }

    std::cout << "DETERMINISTIC VIEW PROPERTY TESTS: "
              << trials << " trials x " << transformations_per_trial
              << " transformations: OK\n";
    std::cout << "PERMUTE / SLICE / EXPAND_DIMS / SQUEEZE COMPOSITION: OK\n";
    std::cout << "RESHAPE / VIEW / FLATTEN / RAVEL: OK\n";
    std::cout << "ZERO AND SINGLETON DIMENSIONS: OK\n";
    std::cout << "EMPTY VIEWS AND CLONE OWNERSHIP: OK\n";
}
