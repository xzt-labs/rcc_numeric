#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rcc {
namespace detail {

// Logical tensor metadata, independent of the buffer that owns its elements.
// Strides are measured in bytes; offset is measured in elements.
class TensorLayout {
public:
    TensorLayout(
        std::vector<std::size_t> shape,
        std::vector<std::ptrdiff_t> strides,
        std::ptrdiff_t offset = 0
    )
        : shape_(std::move(shape)),
          strides_(std::move(strides)),
          offset_(offset) {}

    TensorLayout(
        std::vector<std::size_t> shape,
        std::size_t element_size
    )
        : shape_(std::move(shape)),
          strides_(make_contiguous_strides(shape_, element_size)),
          offset_(0) {}

    std::vector<std::size_t>& shape() noexcept { return shape_; }
    const std::vector<std::size_t>& shape() const noexcept { return shape_; }

    std::vector<std::ptrdiff_t>& strides() noexcept { return strides_; }
    const std::vector<std::ptrdiff_t>& strides() const noexcept {
        return strides_;
    }

    std::ptrdiff_t& offset() noexcept { return offset_; }
    const std::ptrdiff_t& offset() const noexcept { return offset_; }

    static std::vector<std::ptrdiff_t> make_contiguous_strides(
        const std::vector<std::size_t>& shape,
        std::size_t element_size
    ) {
        std::vector<std::ptrdiff_t> result(shape.size(), 0);

        if (std::find(shape.begin(), shape.end(), 0) != shape.end())
            return result;

        std::size_t stride = element_size;
        for (std::size_t i = shape.size(); i-- > 0;) {
            if (stride > static_cast<std::size_t>(
                    std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error("Stride demasiado grande");

            result[i] = static_cast<std::ptrdiff_t>(stride);

            if (stride > std::numeric_limits<std::size_t>::max() / shape[i])
                throw std::overflow_error("Stride demasiado grande");

            stride *= shape[i];
        }

        return result;
    }

private:
    std::vector<std::size_t> shape_;
    std::vector<std::ptrdiff_t> strides_;
    std::ptrdiff_t offset_ = 0;
};

} // namespace detail
} // namespace rcc
