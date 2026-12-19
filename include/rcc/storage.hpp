#pragma once

#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {

// std::vector normally value-initializes arithmetic elements when sized.
// This allocator default-initializes them instead, allowing internal kernels
// to allocate output buffers that they will completely overwrite.
template<typename T>
class UninitializedAllocator : public std::allocator<T> {
public:
    using value_type = T;
    using is_always_equal = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;

    UninitializedAllocator() noexcept = default;

    template<typename U>
    UninitializedAllocator(const UninitializedAllocator<U>&) noexcept {}

    template<typename U, typename... Args>
    void construct(U* pointer, Args&&... args) {
        if constexpr (sizeof...(Args) == 0) {
            ::new (static_cast<void*>(pointer)) U;
        } else {
            ::new (static_cast<void*>(pointer)) U(
                std::forward<Args>(args)...
            );
        }
    }

    template<typename U>
    struct rebind {
        using other = UninitializedAllocator<U>;
    };
};

template<typename T>
using StorageVector = std::vector<T, UninitializedAllocator<T>>;

// Shared owner for a tensor's contiguous backing buffer. Copies share
// ownership, preserving Tensor shallow-copy and view-lifetime semantics.
template<typename T>
class Storage {
public:
    explicit Storage(std::shared_ptr<StorageVector<T>> values) noexcept
        : values_(std::move(values)) {}

    static Storage allocate(std::size_t count) {
        return Storage(std::make_shared<StorageVector<T>>(count));
    }

    explicit operator bool() const noexcept {
        return static_cast<bool>(values_);
    }

    StorageVector<T>* operator->() noexcept {
        return values_.get();
    }

    const StorageVector<T>* operator->() const noexcept {
        return values_.get();
    }

private:
    std::shared_ptr<StorageVector<T>> values_;
};

} // namespace rcc
