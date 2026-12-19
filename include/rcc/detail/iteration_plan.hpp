#pragma once

#include "tensor_layout.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rcc {
namespace detail {

// A non-owning description of one operand. Strides use the TensorLayout
// byte convention; element_size converts them to offsets in this operand.
struct IterationOperand {
    const TensorLayout* layout = nullptr;
    std::size_t element_size = 0;
    std::size_t storage_size = 0;
};

struct OperandIteration {
    std::ptrdiff_t initial_offset = 0;
    std::vector<std::ptrdiff_t> strides;
    // Prevalidated rewind distance for carrying this axis to its origin.
    std::vector<std::ptrdiff_t> rewinds;
};

// Prepared, non-owning traversal for a fixed number of operands.
// The plan stores element strides and performs broadcasting without creating
// public zero-stride Tensor views.
template<std::size_t OperandCount>
class IterationPlan {
public:
    using Operands = std::array<IterationOperand, OperandCount>;
    using OperandOffsets = std::array<std::ptrdiff_t, OperandCount>;

    static IterationPlan make(
        std::vector<std::size_t> output_shape,
        const Operands& operands
    ) {
        return IterationPlan(std::move(output_shape), operands);
    }

    const std::vector<std::size_t>& shape() const noexcept {
        return shape_;
    }

    std::size_t size() const noexcept {
        return size_;
    }

    std::size_t dimensions() const noexcept {
        return shape_.size();
    }

    const std::array<OperandIteration, OperandCount>& operands() const noexcept {
        return operands_;
    }

    // Callback receives the row-major logical index and current element
    // offsets for every operand. No allocation or index reconstruction occurs
    // inside the element loop.
    template<typename Function>
    void for_each(Function&& function) const {
        if (size_ == 0) return;

        OperandOffsets offsets{};
        for (std::size_t operand = 0; operand < OperandCount; ++operand)
            offsets[operand] = operands_[operand].initial_offset;

        // Scalars and vectors do not need an odometer or coordinate buffer.
        if (shape_.empty()) {
            function(0, offsets);
            return;
        }
        if (shape_.size() == 1) {
            for (std::size_t linear = 0; linear < size_; ++linear) {
                function(linear, offsets);
                if (linear + 1 < size_) {
                    for (std::size_t operand = 0;
                         operand < OperandCount; ++operand)
                        offsets[operand] += operands_[operand].strides[0];
                }
            }
            return;
        }

        std::vector<std::size_t> coordinates(shape_.size(), 0);
        for (std::size_t linear = 0; linear < size_; ++linear) {
            function(linear, offsets);
            if (linear + 1 == size_) break;

            for (std::size_t axis = shape_.size(); axis-- > 0;) {
                ++coordinates[axis];
                if (coordinates[axis] < shape_[axis]) {
                    for (std::size_t operand = 0;
                         operand < OperandCount; ++operand)
                        offsets[operand] += operands_[operand].strides[axis];
                    break;
                }

                coordinates[axis] = 0;
                for (std::size_t operand = 0;
                     operand < OperandCount; ++operand)
                    offsets[operand] -= operands_[operand].rewinds[axis];
            }
        }
    }

private:
    std::vector<std::size_t> shape_;
    std::size_t size_ = 0;
    std::array<OperandIteration, OperandCount> operands_{};

    static std::ptrdiff_t checked_add(
        std::ptrdiff_t left,
        std::ptrdiff_t right
    ) {
        const auto maximum = std::numeric_limits<std::ptrdiff_t>::max();
        const auto minimum = std::numeric_limits<std::ptrdiff_t>::min();
        if ((right > 0 && left > maximum - right) ||
            (right < 0 && left < minimum - right))
            throw std::overflow_error("IterationPlan offset overflow");
        return left + right;
    }

    static std::ptrdiff_t checked_subtract(
        std::ptrdiff_t left,
        std::ptrdiff_t right
    ) {
        const auto minimum = std::numeric_limits<std::ptrdiff_t>::min();
        const auto maximum = std::numeric_limits<std::ptrdiff_t>::max();
        if ((right > 0 && left < minimum + right) ||
            (right < 0 && left > maximum + right))
            throw std::overflow_error("IterationPlan offset overflow");
        return left - right;
    }

    static std::ptrdiff_t checked_multiply(
        std::ptrdiff_t stride,
        std::size_t count
    ) {
        if (stride < 0)
            throw std::invalid_argument("Negative iteration stride");
        if (stride == 0 || count == 0) return 0;

        const auto maximum =
            static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()
            );
        if (count > maximum / static_cast<std::size_t>(stride))
            throw std::overflow_error("IterationPlan stride overflow");

        return stride * static_cast<std::ptrdiff_t>(count);
    }

    // Collapse singleton dimensions and adjacent axes whose strides
    // describe one affine contiguous run for every operand. This reduces
    // odometer dimensions without changing the logical row-major order.
    void compact_axes() {
        if (size_ == 0) return;

        for (std::size_t axis = shape_.size(); axis-- > 0;) {
            if (shape_[axis] != 1) continue;
            shape_.erase(shape_.begin() + static_cast<std::ptrdiff_t>(axis));
            for (auto& operand : operands_) {
                operand.strides.erase(
                    operand.strides.begin() +
                    static_cast<std::ptrdiff_t>(axis)
                );
                operand.rewinds.erase(
                    operand.rewinds.begin() +
                    static_cast<std::ptrdiff_t>(axis)
                );
            }
        }

        std::size_t remaining = shape_.size();
        while (remaining > 1) {
            const std::size_t inner = remaining - 1;
            const std::size_t outer = inner - 1;
            bool mergeable = true;

            for (const auto& operand : operands_) {
                const auto outer_stride = operand.strides[outer];
                const auto inner_stride = operand.strides[inner];
                if (inner_stride == 0) {
                    if (outer_stride != 0) mergeable = false;
                } else if (outer_stride % inner_stride != 0 ||
                           static_cast<std::size_t>(
                               outer_stride / inner_stride
                           ) != shape_[inner]) {
                    mergeable = false;
                }
                if (!mergeable) break;
            }

            if (!mergeable) {
                --remaining;
                continue;
            }

            // checked_size() proved the complete non-empty shape product
            // fits size_t. The merged product is therefore also representable.
            shape_[outer] *= shape_[inner];
            for (auto& operand : operands_) {
                operand.rewinds[outer] = checked_add(
                    operand.rewinds[outer], operand.rewinds[inner]
                );
                // A flattened coordinate advances at the inner-axis stride.
                operand.strides[outer] = operand.strides[inner];
                operand.strides.erase(
                    operand.strides.begin() +
                    static_cast<std::ptrdiff_t>(inner)
                );
                operand.rewinds.erase(
                    operand.rewinds.begin() +
                    static_cast<std::ptrdiff_t>(inner)
                );
            }
            shape_.erase(
                shape_.begin() + static_cast<std::ptrdiff_t>(inner)
            );
            --remaining;
        }
    }

    static std::size_t checked_size(
        const std::vector<std::size_t>& shape
    ) {
        if (shape.empty()) return 1;
        for (const auto dimension : shape)
            if (dimension == 0) return 0;

        std::size_t result = 1;
        for (const auto dimension : shape) {
            if (result > std::numeric_limits<std::size_t>::max() / dimension)
                throw std::overflow_error("IterationPlan size overflow");
            result *= dimension;
        }
        return result;
    }

    IterationPlan(
        std::vector<std::size_t> output_shape,
        const Operands& operands
    )
        : shape_(std::move(output_shape)),
          size_(checked_size(shape_)) {
        for (std::size_t operand = 0; operand < OperandCount; ++operand) {
            const auto* layout = operands[operand].layout;
            const auto element_size = operands[operand].element_size;
            if (layout == nullptr || element_size == 0 ||
                element_size > static_cast<std::size_t>(
                    std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::invalid_argument("Invalid IterationPlan operand");
            if (layout->shape().size() > shape_.size())
                throw std::invalid_argument(
                    "Operand rank exceeds output rank"
                );
            if (layout->shape().size() != layout->strides().size())
                throw std::invalid_argument("Invalid operand layout");
            if (layout->offset() < 0 ||
                static_cast<std::size_t>(layout->offset()) >
                    operands[operand].storage_size)
                throw std::invalid_argument("Operand offset outside storage");

            auto& prepared = operands_[operand];
            prepared.initial_offset = layout->offset();
            prepared.strides.assign(shape_.size(), 0);
            prepared.rewinds.assign(shape_.size(), 0);

            const auto leading = shape_.size() - layout->shape().size();
            for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
                if (axis < leading) continue;

                const auto input_axis = axis - leading;
                const auto input_dimension = layout->shape()[input_axis];
                const auto output_dimension = shape_[axis];
                const auto byte_stride = layout->strides()[input_axis];

                if (input_dimension != output_dimension &&
                    input_dimension != 1)
                    throw std::invalid_argument(
                        "Operand shape is not broadcast-compatible"
                    );
                if (byte_stride < 0 ||
                    byte_stride % static_cast<std::ptrdiff_t>(element_size) != 0)
                    throw std::invalid_argument("Invalid operand byte stride");

                if (input_dimension == 1 && output_dimension != 1) {
                    prepared.strides[axis] = 0;
                } else {
                    prepared.strides[axis] =
                        byte_stride / static_cast<std::ptrdiff_t>(element_size);
                }
            }

            // Validate the largest reachable offset before traversal.
            // Empty outputs never dereference an operand.
            if (size_ != 0) {
                auto maximum_offset = prepared.initial_offset;
                for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
                    prepared.rewinds[axis] = checked_multiply(
                        prepared.strides[axis], shape_[axis] - 1
                    );
                    maximum_offset = checked_add(
                        maximum_offset, prepared.rewinds[axis]
                    );
                }
                if (static_cast<std::size_t>(maximum_offset) >=
                    operands[operand].storage_size)
                    throw std::out_of_range(
                        "IterationPlan operand exceeds storage bounds"
                    );
            }
        }
        compact_axes();
    }
};

} // namespace detail
} // namespace rcc
