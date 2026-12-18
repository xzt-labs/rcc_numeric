#pragma once

#include <memory>
#include <utility>
#include <vector>

namespace rcc {

// Shared owner for a tensor's contiguous backing buffer.
//
// Copies of Storage share ownership, preserving Tensor's shallow-copy and
// view-lifetime semantics. This wrapper deliberately keeps std::vector as
// the allocation backend; allocator and workspace policies remain separate.
template<typename T>
class Storage {
public:
    explicit Storage(std::shared_ptr<std::vector<T>> values) noexcept
        : values_(std::move(values)) {}

    explicit operator bool() const noexcept {
        return static_cast<bool>(values_);
    }

    std::vector<T>* operator->() noexcept {
        return values_.get();
    }

    const std::vector<T>* operator->() const noexcept {
        return values_.get();
    }

private:
    std::shared_ptr<std::vector<T>> values_;
};

} // namespace rcc
