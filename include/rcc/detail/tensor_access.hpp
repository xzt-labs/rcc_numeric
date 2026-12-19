#pragma once

#include "../tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rcc {
namespace detail {

// Narrow internal bridge for kernels that need non-owning access to a
// Tensor's backing storage and layout. No ownership or public API is exposed.
template<typename T>
struct TensorAccess {
    static const TensorLayout& layout(const Tensor<T>& tensor) noexcept {
        return tensor.layout_;
    }

    static const T* storage_data(const Tensor<T>& tensor) noexcept {
        return tensor.storage_->data();
    }

    static T* storage_data(Tensor<T>& tensor) noexcept {
        return tensor.storage_->data();
    }

    static std::size_t storage_size(const Tensor<T>& tensor) noexcept {
        return tensor.storage_->size();
    }

    // Internal C-contiguous output whose elements must all be written
    // before it can escape to public code.
    static Tensor<T> make_uninitialized_contiguous(
        std::vector<std::size_t> shape
    ) {
        return Tensor<T>(
            std::move(shape),
            typename Tensor<T>::UninitializedStorageTag{}
        );
    }

    // Internal factory for independently owned Fortran-contiguous results.
    // The factory stays internal; callers use strides or contiguous() when a
    // C-contiguous buffer is required.
    static Tensor<T> make_fortran_contiguous(
        std::vector<std::size_t> shape
    ) {
        const auto count = Tensor<T>::checked_element_count(shape);
        std::vector<std::ptrdiff_t> strides(shape.size(), 0);

        if (std::find(shape.begin(), shape.end(), 0) == shape.end()) {
            std::size_t stride = sizeof(T);
            for (std::size_t axis = 0; axis < shape.size(); ++axis) {
                if (stride > static_cast<std::size_t>(
                        std::numeric_limits<std::ptrdiff_t>::max()))
                    throw std::overflow_error("Stride demasiado grande");
                strides[axis] = static_cast<std::ptrdiff_t>(stride);
                if (shape[axis] != 0 &&
                    stride > std::numeric_limits<std::size_t>::max() /
                        shape[axis])
                    throw std::overflow_error("Stride demasiado grande");
                stride *= shape[axis];
            }
        }

        return Tensor<T>(
            Storage<T>::allocate(count),
            std::move(shape),
            std::move(strides),
            0,
            typename Tensor<T>::UninitializedStorageTag{}
        );
    }
};

} // namespace detail
} // namespace rcc
