#pragma once

#include "operations.hpp"
#include "detail/iteration_plan.hpp"
#include "detail/tensor_access.hpp"
#include "detail/tensor_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {

template<typename T>
using reduction_dtype_t = std::conditional_t<
    std::is_floating_point_v<T>, T, double
>;

template<typename T>
using sum_dtype_t = std::conditional_t<
    std::is_integral_v<T>, std::int64_t, T
>;

namespace detail {

// Traverse logical tensor order without reconstructing an index vector for
// every element. Contiguous tensors use a direct pointer walk; views use the
// already validated stride iterator.
template<typename T, typename Function>
void for_each_logical_value(const Tensor<T>& input, Function&& function) {
    const std::size_t count = input.size();
    if (count == 0) return;

    auto&& visit = function;
    if (input.is_contiguous()) {
        const T* data = input.data_ptr();
        for (std::size_t i = 0; i < count; ++i)
            visit(data[i]);
        return;
    }

    const auto& layout = TensorAccess<T>::layout(input);
    const auto plan = IterationPlan<1>::make(
        input.shape(),
        std::array<IterationOperand, 1>{{
            {&layout, sizeof(T), TensorAccess<T>::storage_size(input)}
        }}
    );
    const T* storage = TensorAccess<T>::storage_data(input);
    plan.for_each([&](std::size_t, const auto& offsets) {
        visit(storage[static_cast<std::size_t>(offsets[0])]);
    });
}

// Prepare one base storage offset per output slice. The reduction axis
// is removed from a temporary layout, so each slice can walk its reduction
// stride directly without rebuilding input index vectors.
template<typename T, typename Function>
void for_each_reduction_slice(
    const Tensor<T>& input,
    std::size_t axis,
    std::size_t reduction_size,
    Function&& function
) {
    if (reduction_size == 0 || input.size() == 0) return;

    const auto& layout = TensorAccess<T>::layout(input);
    auto output_shape = layout.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(axis)
    );
    auto output_strides = layout.strides();
    output_strides.erase(
        output_strides.begin() + static_cast<std::ptrdiff_t>(axis)
    );

    const TensorLayout reduced_layout(
        output_shape, std::move(output_strides), layout.offset()
    );
    const auto plan = IterationPlan<1>::make(
        output_shape,
        std::array<IterationOperand, 1>{{
            {&reduced_layout, sizeof(T), TensorAccess<T>::storage_size(input)}
        }}
    );
    const auto reduction_stride =
        layout.strides()[axis] / static_cast<std::ptrdiff_t>(sizeof(T));
    const T* storage = TensorAccess<T>::storage_data(input);
    auto&& visit = function;

    plan.for_each([&](std::size_t flat, const auto& offsets) {
        visit(flat, static_cast<std::size_t>(offsets[0]),
              reduction_stride, storage);
    });
}

} // namespace detail

inline std::size_t normalize_reduction_axis(
    std::ptrdiff_t axis,
    std::size_t rank
) {
    if (rank > static_cast<std::size_t>(
            std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::overflow_error("Demasiadas dimensiones");

    const auto signed_rank = static_cast<std::ptrdiff_t>(rank);
    if (axis < 0) {
        if (axis < -signed_rank)
            throw std::out_of_range("Eje de reduccion fuera de rango");
        axis += signed_rank;
    }
    if (axis < 0 || axis >= signed_rank)
        throw std::out_of_range("Eje de reduccion fuera de rango");
    return static_cast<std::size_t>(axis);
}

template<typename T>
Tensor<sum_dtype_t<T>> sum(const Tensor<T>& input) {
    using Out = sum_dtype_t<T>;
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous({});
    Out total = Out{0};
    detail::for_each_logical_value(input, [&](T value) {
        total = checked_add_value(total, static_cast<Out>(value));
    });
    result.at({}) = total;
    return result;
}

template<typename T>
Tensor<sum_dtype_t<T>> sum(
    const Tensor<T>& input,
    std::ptrdiff_t axis
) {
    using Out = sum_dtype_t<T>;
    if (input.dimensions() == 0)
        throw std::invalid_argument("No se puede reducir un escalar por eje");

    const auto selected = normalize_reduction_axis(
        axis, input.dimensions()
    );
    auto output_shape = input.shape();
    const auto reduction_size = output_shape[selected];
    output_shape.erase(output_shape.begin() + static_cast<std::ptrdiff_t>(selected));
    Tensor<Out> result = reduction_size == 0
        ? Tensor<Out>(output_shape)
        : detail::TensorAccess<Out>::make_uninitialized_contiguous(output_shape);

    Out* output_data = result.data_ptr();
    detail::for_each_reduction_slice(
        input, selected, reduction_size,
        [&](std::size_t flat, std::size_t base, std::ptrdiff_t stride,
            const T* storage) {
            Out total = Out{0};
            for (std::size_t k = 0; k < reduction_size; ++k) {
                const auto offset = base +
                    static_cast<std::size_t>(stride) * k;
                total = checked_add_value(
                    total, static_cast<Out>(storage[offset])
                );
            }
            output_data[flat] = total;
        }
    );
    return result;
}

// Visit-based reductions avoid materializing a temporary vector. The
// visitor can traverse contiguous storage or a prepared strided view.
template<typename Out, typename VisitValues>
Out stable_mean_from_visits(std::size_t count, VisitValues&& visit_values) {
    if (count == 0)
        throw std::domain_error("mean de un conjunto vacio no definida");
    bool positive_infinity = false;
    bool negative_infinity = false;
    Out scale = Out{0};
    visit_values([&](Out value) {
        if (std::isnan(value)) {
            scale = std::numeric_limits<Out>::quiet_NaN();
            return;
        }
        if (value == std::numeric_limits<Out>::infinity())
            positive_infinity = true;
        else if (value == -std::numeric_limits<Out>::infinity())
            negative_infinity = true;
        else
            scale = std::max(scale, std::abs(value));
    });
    if (std::isnan(scale))
        return std::numeric_limits<Out>::quiet_NaN();
    if (positive_infinity && negative_infinity)
        return std::numeric_limits<Out>::quiet_NaN();
    if (positive_infinity) return std::numeric_limits<Out>::infinity();
    if (negative_infinity) return -std::numeric_limits<Out>::infinity();
    if (scale == Out{0}) return Out{0};

    Out scaled_sum = Out{0};
    visit_values([&](Out value) { scaled_sum += value / scale; });
    return scale * (scaled_sum / static_cast<Out>(count));
}

template<typename T>
Tensor<reduction_dtype_t<T>> mean(const Tensor<T>& input) {
    using Out = reduction_dtype_t<T>;
    if (input.size() == 0)
        throw std::domain_error("mean de un tensor vacio no definido");
    auto visit_values = [&](auto&& visit) {
        detail::for_each_logical_value(input, [&](T value) {
            visit(static_cast<Out>(value));
        });
    };
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous({});
    result.at({}) = stable_mean_from_visits<Out>(input.size(), visit_values);
    return result;
}

template<typename T>
Tensor<reduction_dtype_t<T>> mean(
    const Tensor<T>& input,
    std::ptrdiff_t axis
) {
    using Out = reduction_dtype_t<T>;
    if (input.dimensions() == 0)
        throw std::invalid_argument("No se puede reducir un escalar por eje");
    const auto selected = normalize_reduction_axis(axis, input.dimensions());
    const auto reduction_size = input.shape()[selected];
    if (reduction_size == 0)
        throw std::domain_error("mean de un eje vacio no definido");

    auto output_shape = input.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous(output_shape);
    Out* output_data = result.data_ptr();
    detail::for_each_reduction_slice(
        input, selected, reduction_size,
        [&](std::size_t flat, std::size_t base, std::ptrdiff_t stride,
            const T* storage) {
            auto visit_values = [&](auto&& visit) {
                for (std::size_t k = 0; k < reduction_size; ++k) {
                    const auto offset = base +
                        static_cast<std::size_t>(stride) * k;
                    visit(static_cast<Out>(storage[offset]));
                }
            };
            output_data[flat] =
                stable_mean_from_visits<Out>(reduction_size, visit_values);
        }
    );
    return result;
}

// Variance and standard deviation are accumulated after scaling each
// reduction slice by its largest absolute finite value. This avoids
// intermediate overflow for large, finite inputs.
template<typename Out, typename VisitValues>
std::pair<Out, Out> stable_variance_stddev_from_visits(
    std::size_t count,
    VisitValues&& visit_values
) {
    if (count == 0)
        throw std::domain_error("Reduccion estadistica de un conjunto vacio");

    Out scale = Out{0};
    bool non_finite = false;
    visit_values([&](Out value) {
        if (!std::isfinite(value)) {
            non_finite = true;
            return;
        }
        scale = std::max(scale, std::abs(value));
    });
    if (non_finite) {
        const Out nan = std::numeric_limits<Out>::quiet_NaN();
        return {nan, nan};
    }
    if (scale == Out{0}) return {Out{0}, Out{0}};

    Out running_mean = Out{0};
    Out sum_squares = Out{0};
    std::size_t index = 0;
    visit_values([&](Out raw_value) {
        const Out value = raw_value / scale;
        const Out sample_count = static_cast<Out>(++index);
        const Out delta = value - running_mean;
        running_mean += delta / sample_count;
        sum_squares += delta * (value - running_mean);
    });

    const Out scaled_variance = sum_squares / static_cast<Out>(count);
    if (scaled_variance == Out{0}) return {Out{0}, Out{0}};
    const Out deviation = scale * std::sqrt(scaled_variance);
    const Out variance_value = scale * (scale * scaled_variance);
    return {variance_value, deviation};
}

template<typename T>
Tensor<reduction_dtype_t<T>> variance(const Tensor<T>& input) {
    using Out = reduction_dtype_t<T>;
    if (input.size() == 0)
        throw std::domain_error("variance de un tensor vacio no definida");
    auto visit_values = [&](auto&& visit) {
        detail::for_each_logical_value(input, [&](T value) {
            visit(static_cast<Out>(value));
        });
    };
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous({});
    result.at({}) =
        stable_variance_stddev_from_visits<Out>(input.size(), visit_values).first;
    return result;
}

template<typename T>
Tensor<reduction_dtype_t<T>> variance(
    const Tensor<T>& input,
    std::ptrdiff_t axis
) {
    using Out = reduction_dtype_t<T>;
    if (input.dimensions() == 0)
        throw std::invalid_argument("No se puede reducir un escalar por eje");
    const auto selected = normalize_reduction_axis(axis, input.dimensions());
    const auto reduction_size = input.shape()[selected];
    if (reduction_size == 0)
        throw std::domain_error("variance de un eje vacio no definida");

    auto output_shape = input.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous(output_shape);
    Out* output_data = result.data_ptr();
    detail::for_each_reduction_slice(
        input, selected, reduction_size,
        [&](std::size_t flat, std::size_t base, std::ptrdiff_t stride,
            const T* storage) {
            auto visit_values = [&](auto&& visit) {
                for (std::size_t k = 0; k < reduction_size; ++k) {
                    const auto offset = base +
                        static_cast<std::size_t>(stride) * k;
                    visit(static_cast<Out>(storage[offset]));
                }
            };
            output_data[flat] =
                stable_variance_stddev_from_visits<Out>(
                    reduction_size, visit_values
                ).first;
        }
    );
    return result;
}

template<typename T>
auto stddev(const Tensor<T>& input) {
    using Out = reduction_dtype_t<T>;
    if (input.size() == 0)
        throw std::domain_error("stddev de un tensor vacio no definida");
    auto visit_values = [&](auto&& visit) {
        detail::for_each_logical_value(input, [&](T value) {
            visit(static_cast<Out>(value));
        });
    };
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous({});
    result.at({}) =
        stable_variance_stddev_from_visits<Out>(input.size(), visit_values).second;
    return result;
}

template<typename T>
auto stddev(const Tensor<T>& input, std::ptrdiff_t axis) {
    using Out = reduction_dtype_t<T>;
    if (input.dimensions() == 0)
        throw std::invalid_argument("No se puede reducir un escalar por eje");
    const auto selected = normalize_reduction_axis(axis, input.dimensions());
    const auto reduction_size = input.shape()[selected];
    if (reduction_size == 0)
        throw std::domain_error("stddev de un eje vacio no definida");

    auto output_shape = input.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );
    Tensor<Out> result = detail::TensorAccess<Out>::make_uninitialized_contiguous(output_shape);
    Out* output_data = result.data_ptr();
    detail::for_each_reduction_slice(
        input, selected, reduction_size,
        [&](std::size_t flat, std::size_t base, std::ptrdiff_t stride,
            const T* storage) {
            auto visit_values = [&](auto&& visit) {
                for (std::size_t k = 0; k < reduction_size; ++k) {
                    const auto offset = base +
                        static_cast<std::size_t>(stride) * k;
                    visit(static_cast<Out>(storage[offset]));
                }
            };
            output_data[flat] =
                stable_variance_stddev_from_visits<Out>(
                    reduction_size, visit_values
                ).second;
        }
    );
    return result;
}

template<typename T>
T reduction_min_value(T left, T right) {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(left) || std::isnan(right))
            return std::numeric_limits<T>::quiet_NaN();
    }
    return std::min(left, right);
}

template<typename T>
T reduction_max_value(T left, T right) {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(left) || std::isnan(right))
            return std::numeric_limits<T>::quiet_NaN();
    }
    return std::max(left, right);
}

template<typename T>
Tensor<T> min(const Tensor<T>& input) {
    if (input.size() == 0)
        throw std::domain_error("min de un tensor vacio no definido");
    Tensor<T> result = detail::TensorAccess<T>::make_uninitialized_contiguous({});
    T value{};
    bool first = true;
    detail::for_each_logical_value(input, [&](T current) {
        if (first) {
            value = current;
            first = false;
        } else {
            value = reduction_min_value(value, current);
        }
    });
    result.at({}) = value;
    return result;
}

template<typename T>
Tensor<T> max(const Tensor<T>& input) {
    if (input.size() == 0)
        throw std::domain_error("max de un tensor vacio no definido");
    Tensor<T> result = detail::TensorAccess<T>::make_uninitialized_contiguous({});
    T value{};
    bool first = true;
    detail::for_each_logical_value(input, [&](T current) {
        if (first) {
            value = current;
            first = false;
        } else {
            value = reduction_max_value(value, current);
        }
    });
    result.at({}) = value;
    return result;
}

template<typename T, typename Compare>
Tensor<T> reduce_extreme(
    const Tensor<T>& input,
    std::ptrdiff_t axis,
    Compare compare,
    const char* empty_message
) {
    if (input.dimensions() == 0)
        throw std::invalid_argument("No se puede reducir un escalar por eje");

    const auto selected = normalize_reduction_axis(axis, input.dimensions());
    const auto reduction_size = input.shape()[selected];
    if (reduction_size == 0)
        throw std::domain_error(empty_message);

    auto output_shape = input.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );
    Tensor<T> result = detail::TensorAccess<T>::make_uninitialized_contiguous(output_shape);

    T* output_data = result.data_ptr();
    detail::for_each_reduction_slice(
        input, selected, reduction_size,
        [&](std::size_t flat, std::size_t base, std::ptrdiff_t stride,
            const T* storage) {
            T value = storage[base];
            for (std::size_t k = 1; k < reduction_size; ++k) {
                const auto offset = base +
                    static_cast<std::size_t>(stride) * k;
                value = compare(value, storage[offset]);
            }
            output_data[flat] = value;
        }
    );
    return result;
}

template<typename T>
Tensor<T> min(const Tensor<T>& input, std::ptrdiff_t axis) {
    return reduce_extreme(
        input, axis,
        [](T a, T b) { return reduction_min_value(a, b); },
        "min de un eje vacio no definido"
    );
}

template<typename T>
Tensor<T> max(const Tensor<T>& input, std::ptrdiff_t axis) {
    return reduce_extreme(
        input, axis,
        [](T a, T b) { return reduction_max_value(a, b); },
        "max de un eje vacio no definido"
    );
}

// Producto matricial portable con promoción vector/matriz y broadcasting
// de las dimensiones de lote. Los operandos pueden tener rank >= 1.
template<typename A, typename B>
auto matmul(const Tensor<A>& left, const Tensor<B>& right)
    -> Tensor<promote_dtype_t<A, B>> {
    using Out = promote_dtype_t<A, B>;
    if (left.dimensions() < 1 || right.dimensions() < 1)
        throw std::invalid_argument("matmul no admite escalares");

    const bool left_vector = left.dimensions() == 1;
    const bool right_vector = right.dimensions() == 1;
    const auto left_rank = left.dimensions();
    const auto right_rank = right.dimensions();

    const auto m = left_vector ? std::size_t{1}
                               : left.shape()[left_rank - 2];
    const auto k = left.shape()[left_rank - 1];
    const auto right_k = right_vector ? right.shape()[0]
                                      : right.shape()[right_rank - 2];
    const auto n = right_vector ? std::size_t{1}
                                : right.shape()[right_rank - 1];
    if (k != right_k)
        throw std::invalid_argument("Dimensiones incompatibles para matmul");

    const std::vector<std::size_t> left_batch_shape(
        left.shape().begin(),
        left_vector ? left.shape().begin() : left.shape().end() - 2
    );
    const std::vector<std::size_t> right_batch_shape(
        right.shape().begin(),
        right_vector ? right.shape().begin() : right.shape().end() - 2
    );
    const auto batch_shape = broadcast_shape(
        left_batch_shape, right_batch_shape
    );

    auto output_shape = batch_shape;
    if (!left_vector) output_shape.push_back(m);
    if (!right_vector) output_shape.push_back(n);

    // Every non-empty output is written by the kernels below when k > 0.
    // Avoid a redundant zero-fill pass; retain zero-initialized storage for
    // the mathematically empty reduction (k == 0).
    Tensor<Out> result = k == 0
        ? Tensor<Out>(output_shape)
        : detail::TensorAccess<Out>::make_uninitialized_contiguous(output_shape);
    if (result.size() == 0 || k == 0) return result;

    // Keep the cache-friendly i-p-j loop for the common contiguous 2D case.
    // A transposed RHS is no longer materialized: it falls through to the
    // stride-aware kernel below.
    if (left_rank == 2 && right_rank == 2 &&
        left.is_contiguous() && right.is_contiguous()) {
        const A* left_data = left.data_ptr();
        const B* right_data = right.data_ptr();
        Out* output_data = result.data_ptr();
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t p = 0; p < k; ++p) {
                const Out left_value =
                    static_cast<Out>(left_data[i * k + p]);
                const B* right_row = right_data + p * n;
                for (std::size_t j = 0; j < n; ++j) {
                    const Out product = checked_multiply_value(
                        left_value, static_cast<Out>(right_row[j])
                    );
                    // Preserve the original +0 accumulator semantics (also
                    // for signed zero) while writing the first term directly.
                    output_data[i * n + j] = p == 0
                        ? checked_add_value(Out{0}, product)
                        : checked_add_value(output_data[i * n + j], product);
                }
            }
        }
        return result;
    }

    // Prepare batch offsets once. Matrix coordinates are then expressed as
    // affine stride arithmetic; no index vectors or checked Tensor::at()
    // calls are constructed inside the multiply-accumulate loop.
    const auto& left_layout = detail::TensorAccess<A>::layout(left);
    const auto& right_layout = detail::TensorAccess<B>::layout(right);
    const auto left_batch_rank = left_batch_shape.size();
    const auto right_batch_rank = right_batch_shape.size();

    std::vector<std::ptrdiff_t> left_batch_strides(
        left_layout.strides().begin(),
        left_layout.strides().begin() +
            static_cast<std::ptrdiff_t>(left_batch_rank)
    );
    std::vector<std::ptrdiff_t> right_batch_strides(
        right_layout.strides().begin(),
        right_layout.strides().begin() +
            static_cast<std::ptrdiff_t>(right_batch_rank)
    );
    const detail::TensorLayout left_batch_layout(
        left_batch_shape, std::move(left_batch_strides), left_layout.offset()
    );
    const detail::TensorLayout right_batch_layout(
        right_batch_shape, std::move(right_batch_strides), right_layout.offset()
    );

    const auto batch_plan = detail::IterationPlan<2>::make(
        batch_shape,
        std::array<detail::IterationOperand, 2>{{
            {&left_batch_layout, sizeof(A),
             detail::TensorAccess<A>::storage_size(left)},
            {&right_batch_layout, sizeof(B),
             detail::TensorAccess<B>::storage_size(right)}
        }}
    );

    const A* left_storage = detail::TensorAccess<A>::storage_data(left);
    const B* right_storage = detail::TensorAccess<B>::storage_data(right);
    Out* output_storage = result.data_ptr();

    const std::size_t left_row_stride = left_vector
        ? 0
        : static_cast<std::size_t>(
            left_layout.strides()[left_rank - 2] /
            static_cast<std::ptrdiff_t>(sizeof(A))
        );
    const std::size_t left_column_stride = static_cast<std::size_t>(
        left_layout.strides()[left_rank - 1] /
        static_cast<std::ptrdiff_t>(sizeof(A))
    );
    const std::size_t right_row_stride = right_vector
        ? static_cast<std::size_t>(
            right_layout.strides()[0] /
            static_cast<std::ptrdiff_t>(sizeof(B))
        )
        : static_cast<std::size_t>(
            right_layout.strides()[right_rank - 2] /
            static_cast<std::ptrdiff_t>(sizeof(B))
        );
    const std::size_t right_column_stride = right_vector
        ? 0
        : static_cast<std::size_t>(
            right_layout.strides()[right_rank - 1] /
            static_cast<std::ptrdiff_t>(sizeof(B))
        );

    batch_plan.for_each([&](std::size_t batch,
                            const detail::IterationPlan<2>::OperandOffsets& offsets) {
        const A* left_batch = left_storage + static_cast<std::size_t>(offsets[0]);
        const B* right_batch = right_storage + static_cast<std::size_t>(offsets[1]);
        Out* output_batch = output_storage + batch * (m * n);

        if (right_column_stride == 1) {
            // Unit-stride RHS columns: reuse each left value across a
            // contiguous output row and let the compiler vectorize j.
            for (std::size_t i = 0; i < m; ++i) {
                const auto left_row_offset = left_vector
                    ? std::size_t{0}
                    : i * left_row_stride;
                Out* output_row = output_batch + i * n;
                for (std::size_t p = 0; p < k; ++p) {
                    const Out left_value = static_cast<Out>(
                        left_batch[left_row_offset + p * left_column_stride]
                    );
                    const B* right_row = right_batch + p * right_row_stride;
                    for (std::size_t j = 0; j < n; ++j) {
                        const Out product = checked_multiply_value(
                            left_value, static_cast<Out>(right_row[j])
                        );
                        output_row[j] = p == 0
                            ? checked_add_value(Out{0}, product)
                            : checked_add_value(output_row[j], product);
                    }
                }
            }
            return;
        }

        // Non-unit RHS columns (including transpose views): keep each output
        // accumulator local and store it once after the ascending-p reduction.
        for (std::size_t i = 0; i < m; ++i) {
            const auto left_row_offset = left_vector
                ? std::size_t{0}
                : i * left_row_stride;
            for (std::size_t j = 0; j < n; ++j) {
                Out accumulator = Out{0};
                const auto right_column_offset =
                    j * right_column_stride;
                for (std::size_t p = 0; p < k; ++p) {
                    const Out left_value = static_cast<Out>(
                        left_batch[left_row_offset + p * left_column_stride]
                    );
                    const Out right_value = static_cast<Out>(
                        right_batch[
                            p * right_row_stride +
                            right_column_offset
                        ]
                    );
                    accumulator = checked_add_value(
                        accumulator,
                        checked_multiply_value(left_value, right_value)
                    );
                }
                output_batch[i * n + j] = accumulator;
            }
        }
    });
    return result;
}

} // namespace rcc
