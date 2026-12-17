#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace rcc {

// Inference cache for projected keys and values with layout
// (batch, heads, sequence, head_dimension).
template<typename T>
class KVCache {
    Tensor<T> keys_;
    Tensor<T> values_;
    std::size_t used_ = 0;

public:
    KVCache(
        std::size_t batch_size,
        std::size_t head_count,
        std::size_t capacity,
        std::size_t key_dimension,
        std::size_t value_dimension
    )
        : keys_({batch_size, head_count, capacity, key_dimension}),
          values_({batch_size, head_count, capacity, value_dimension}) {
        if (batch_size == 0 || head_count == 0 || capacity == 0 ||
            key_dimension == 0 || value_dimension == 0)
            throw std::invalid_argument("KVCache requiere dimensiones positivas");
    }

    void append(
        const Tensor<T>& keys,
        const Tensor<T>& values
    ) {
        if (keys.dimensions() != 4 || values.dimensions() != 4)
            throw std::invalid_argument("KVCache espera K y V de rank 4");
        if (keys.shape()[0] != keys_.shape()[0] ||
            keys.shape()[1] != keys_.shape()[1] ||
            keys.shape()[3] != keys_.shape()[3] ||
            values.shape()[0] != values_.shape()[0] ||
            values.shape()[1] != values_.shape()[1] ||
            values.shape()[3] != values_.shape()[3] ||
            keys.shape()[2] != values.shape()[2])
            throw std::invalid_argument("Forma K/V incompatible con KVCache");

        const auto appended = keys.shape()[2];
        if (appended > keys_.shape()[2] - used_)
            throw std::out_of_range("KVCache excede su capacidad");

        for (std::size_t b = 0; b < keys.shape()[0]; ++b) {
            for (std::size_t h = 0; h < keys.shape()[1]; ++h) {
                for (std::size_t s = 0; s < appended; ++s) {
                    for (std::size_t d = 0; d < keys.shape()[3]; ++d)
                        keys_.at({b, h, used_ + s, d}) =
                            keys.at({b, h, s, d});
                    for (std::size_t d = 0; d < values.shape()[3]; ++d)
                        values_.at({b, h, used_ + s, d}) =
                            values.at({b, h, s, d});
                }
            }
        }
        used_ += appended;
    }

    Tensor<T> keys() const {
        return keys_.slice(2, 0, static_cast<std::ptrdiff_t>(used_));
    }

    Tensor<T> values() const {
        return values_.slice(2, 0, static_cast<std::ptrdiff_t>(used_));
    }

    void clear() { used_ = 0; }
    std::size_t size() const { return used_; }
    std::size_t capacity() const { return keys_.shape()[2]; }
    std::size_t remaining() const { return capacity() - used_; }
};

} // namespace rcc
