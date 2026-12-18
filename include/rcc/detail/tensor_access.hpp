#pragma once

#include "../tensor.hpp"

#include <cstddef>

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

    static std::size_t storage_size(const Tensor<T>& tensor) noexcept {
        return tensor.storage_->size();
    }
};

} // namespace detail
} // namespace rcc
