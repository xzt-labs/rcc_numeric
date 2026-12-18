#pragma once

#include "tensor.hpp"
#include "detail/iteration_plan.hpp"
#include "detail/tensor_access.hpp"
#include "detail/elementwise_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace rcc {

// Promocion numerica para los tipos admitidos.
// Mezclar enteros y flotantes produce float64.
// float32 + float32 conserva float32.
template<typename A, typename B, typename = void>
struct promote_dtype;

template<typename A, typename B>
struct promote_dtype<A, B, std::enable_if_t<
    is_supported_dtype_v<A> && is_supported_dtype_v<B>
>> {
    using type = std::conditional_t<
        std::is_floating_point_v<A> && std::is_floating_point_v<B>,
        std::common_type_t<A, B>,
        std::conditional_t<
            std::is_integral_v<A> && std::is_integral_v<B>,
            std::common_type_t<A, B>,
            double
        >
    >;
};

template<typename A, typename B>
using promote_dtype_t = typename promote_dtype<A, B>::type;

// Promocion debil para escalares aritmeticos de C++.
// Un escalar se convierte al dtype del tensor cuando este
// ya es flotante, siguiendo el comportamiento de escalares
// Python de NumPy 2.x para los casos habituales.
template<typename T, typename S, typename Enable = void>
struct scalar_promote_dtype {};

template<typename T, typename S>
struct scalar_promote_dtype<
    T, S,
    std::enable_if_t<
        is_supported_dtype_v<T> &&
        is_supported_dtype_v<std::remove_cv_t<S>>
    >
> {
    using type = std::conditional_t<
        std::is_floating_point_v<T>,
        T,
        std::conditional_t<
            std::is_floating_point_v<S>,
            double,
            std::common_type_t<T, S>
        >
    >;
};

template<typename T, typename S>
using scalar_promote_dtype_t =
    typename scalar_promote_dtype<T, S>::type;

template<typename A, typename B>
using division_dtype_t = std::conditional_t<
    std::is_integral_v<promote_dtype_t<A, B>>,
    double,
    promote_dtype_t<A, B>
>;

template<typename T, typename S>
using scalar_division_dtype_t = std::conditional_t<
    std::is_integral_v<scalar_promote_dtype_t<T, S>>,
    double,
    scalar_promote_dtype_t<T, S>
>;

template<typename T>
using unary_dtype_t = std::conditional_t<
    std::is_integral_v<T>,
    double,
    T
>;

inline std::vector<std::size_t> broadcast_shape(
    const std::vector<std::size_t>& a,
    const std::vector<std::size_t>& b
) {
    const std::size_t rank = std::max(a.size(), b.size());
    std::vector<std::size_t> result(rank, 1);

    for (std::size_t i = 0; i < rank; ++i) {
        const std::size_t da =
            i < a.size() ? a[a.size() - 1 - i] : 1;

        const std::size_t db =
            i < b.size() ? b[b.size() - 1 - i] : 1;

        if (da == db) {
            result[rank - 1 - i] = da;
        } else if (da == 1) {
            result[rank - 1 - i] = db;
        } else if (db == 1) {
            result[rank - 1 - i] = da;
        } else {
            throw std::invalid_argument(
                "Las formas no son compatibles para broadcasting"
            );
        }
    }

    return result;
}

inline std::vector<std::size_t> unravel_index(
    std::size_t flat,
    const std::vector<std::size_t>& shape
) {
    if (flat >= checked_product(shape))
        throw std::out_of_range("Indice lineal fuera de rango");
    std::vector<std::size_t> indices(shape.size(), 0);

    for (std::size_t i = shape.size(); i > 0; --i) {
        const std::size_t dim = shape[i - 1];

        if (dim == 0)
            throw std::out_of_range("Indice en tensor vacio");

        indices[i - 1] = flat % dim;
        flat /= dim;
    }

    return indices;
}

inline std::vector<std::size_t> broadcast_index(
    const std::vector<std::size_t>& output_index,
    const std::vector<std::size_t>& input_shape
) {
    if (output_index.size() < input_shape.size())
        throw std::invalid_argument(
            "El indice de salida tiene menos dimensiones que la entrada"
        );
    const std::size_t offset =
        output_index.size() - input_shape.size();
    std::vector<std::size_t> result(input_shape.size());
    for (std::size_t i = 0; i < input_shape.size(); ++i) {
        if (input_shape[i] == 1) result[i] = 0;
        else {
            if (output_index[offset + i] >= input_shape[i])
                throw std::out_of_range(
                    "Indice incompatible con la forma de broadcasting"
                );
            result[i] = output_index[offset + i];
        }
    }
    return result;
}

// Integer arithmetic is checked before evaluating the operation.
// Floating-point arithmetic intentionally retains IEEE 754 behavior.
template<typename T>
T checked_add_value(T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        const T maximum = std::numeric_limits<T>::max();
        const T minimum = std::numeric_limits<T>::min();
        if ((b > 0 && a > maximum - b) ||
            (b < 0 && a < minimum - b))
            throw std::overflow_error("Desbordamiento en suma entera");
    }
    return static_cast<T>(a + b);
}

template<typename T>
T checked_subtract_value(T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        const T maximum = std::numeric_limits<T>::max();
        const T minimum = std::numeric_limits<T>::min();
        if ((b < 0 && a > maximum + b) ||
            (b > 0 && a < minimum + b))
            throw std::overflow_error("Desbordamiento en resta entera");
    }
    return static_cast<T>(a - b);
}

template<typename T>
T checked_multiply_value(T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        const T maximum = std::numeric_limits<T>::max();
        const T minimum = std::numeric_limits<T>::min();
        if (a != 0 && b != 0) {
            bool overflow = false;
            if (a > 0) {
                overflow = b > 0 ? a > maximum / b : b < minimum / a;
            } else {
                overflow = b > 0 ? a < minimum / b : a < maximum / b;
            }
            if (overflow)
                throw std::overflow_error("Desbordamiento en multiplicacion entera");
        }
    }
    return static_cast<T>(a * b);
}

template<typename Out, typename A, typename B, typename Op>
Tensor<Out> binary_op_as(
    const Tensor<A>& a,
    const Tensor<B>& b,
    Op operation
) {
    const auto output_shape = broadcast_shape(
        a.shape(), b.shape()
    );

    Tensor<Out> result(output_shape);
    const std::size_t output_size = result.size();

    // Fast path: identical shapes and contiguous storage need no index
    // reconstruction, broadcasting, or per-element bounds checks.
    if (a.shape() == b.shape() &&
        a.is_contiguous() && b.is_contiguous()) {
        const A* a_data = a.data_ptr();
        const B* b_data = b.data_ptr();
        Out* out_data = result.data_ptr();
        for (std::size_t i = 0; i < output_size; ++i) {
            out_data[i] = operation(
                static_cast<Out>(a_data[i]),
                static_cast<Out>(b_data[i])
            );
        }
        return result;
    }

    // General path: prepare stride conversion, broadcasting and bounds once.
    const auto& a_layout = detail::TensorAccess<A>::layout(a);
    const auto& b_layout = detail::TensorAccess<B>::layout(b);
    const auto plan = detail::IterationPlan<2>::make(
        output_shape,
        std::array<detail::IterationOperand, 2>{{
            {&a_layout, sizeof(A), detail::TensorAccess<A>::storage_size(a)},
            {&b_layout, sizeof(B), detail::TensorAccess<B>::storage_size(b)}
        }}
    );

    const A* a_storage = detail::TensorAccess<A>::storage_data(a);
    const B* b_storage = detail::TensorAccess<B>::storage_data(b);
    Out* out_data = result.data_ptr();

    detail::strided_binary_kernel<Out>(
        plan, a_storage, b_storage, out_data, operation
    );

    return result;
}

template<typename A, typename B, typename Op>
auto binary_op(
    const Tensor<A>& a,
    const Tensor<B>& b,
    Op operation
) -> Tensor<promote_dtype_t<A, B>> {
    using Out = promote_dtype_t<A, B>;
    return binary_op_as<Out>(a, b, operation);
}

template<typename A, typename B>
auto add(const Tensor<A>& a, const Tensor<B>& b) {
    return binary_op(a, b, [](auto x, auto y) { return checked_add_value(x, y); });
}

template<typename A, typename B>
auto subtract(const Tensor<A>& a, const Tensor<B>& b) {
    return binary_op(a, b, [](auto x, auto y) { return checked_subtract_value(x, y); });
}

template<typename A, typename B>
auto multiply(const Tensor<A>& a, const Tensor<B>& b) {
    return binary_op(a, b, [](auto x, auto y) { return checked_multiply_value(x, y); });
}

template<typename A, typename B>
auto divide(const Tensor<A>& a, const Tensor<B>& b)
    -> Tensor<division_dtype_t<A, B>> {
    using Out = division_dtype_t<A, B>;
    return binary_op_as<Out>(a, b, std::divides<>{});
}

template<typename Out, typename T, typename Scalar, typename Op>
Tensor<Out> scalar_op_as(
    const Tensor<T>& tensor,
    Scalar scalar,
    Op operation
) {
    Tensor<Out> result(tensor.shape());
    const std::size_t element_count = tensor.size();
    const Out converted_scalar = static_cast<Out>(scalar);

    // Fast path for contiguous tensors. Keep the indexed fallback for views.
    if (tensor.is_contiguous()) {
        const T* input_data = tensor.data_ptr();
        Out* output_data = result.data_ptr();
        for (std::size_t i = 0; i < element_count; ++i) {
            output_data[i] = operation(
                static_cast<Out>(input_data[i]), converted_scalar
            );
        }
        return result;
    }

    const auto& layout = detail::TensorAccess<T>::layout(tensor);
    const auto plan = detail::IterationPlan<1>::make(
        tensor.shape(),
        std::array<detail::IterationOperand, 1>{{
            {&layout, sizeof(T), detail::TensorAccess<T>::storage_size(tensor)}
        }}
    );
    detail::strided_unary_kernel<Out>(
        plan,
        detail::TensorAccess<T>::storage_data(tensor),
        result.data_ptr(),
        [&](Out value) { return operation(value, converted_scalar); }
    );

    return result;
}

template<typename T, typename Scalar, typename Op>
auto scalar_op(
    const Tensor<T>& tensor,
    Scalar scalar,
    Op operation
) -> Tensor<scalar_promote_dtype_t<T, Scalar>> {
    using Out = scalar_promote_dtype_t<T, Scalar>;
    return scalar_op_as<Out>(tensor, scalar, operation);
}

template<typename T, typename S>
auto add(const Tensor<T>& a, S scalar)
    -> std::enable_if_t<is_supported_dtype_v<std::remove_cv_t<S>>,
        Tensor<scalar_promote_dtype_t<T, S>>> {
    return scalar_op(a, scalar, [](auto x, auto y) { return checked_add_value(x, y); });
}

template<typename T, typename S>
auto subtract(const Tensor<T>& a, S scalar)
    -> std::enable_if_t<is_supported_dtype_v<std::remove_cv_t<S>>,
        Tensor<scalar_promote_dtype_t<T, S>>> {
    return scalar_op(a, scalar, [](auto x, auto y) { return checked_subtract_value(x, y); });
}

template<typename T, typename S>
auto multiply(const Tensor<T>& a, S scalar)
    -> std::enable_if_t<is_supported_dtype_v<std::remove_cv_t<S>>,
        Tensor<scalar_promote_dtype_t<T, S>>> {
    return scalar_op(a, scalar, [](auto x, auto y) { return checked_multiply_value(x, y); });
}

template<typename T, typename S>
auto divide(const Tensor<T>& a, S scalar)
    -> std::enable_if_t<is_supported_dtype_v<std::remove_cv_t<S>>,
        Tensor<scalar_division_dtype_t<T, S>>> {
    using Out = scalar_division_dtype_t<T, S>;
    return scalar_op_as<Out>(a, scalar, std::divides<>{});
}

template<typename T, typename Op>
auto unary_op(const Tensor<T>& input, Op operation)
    -> Tensor<unary_dtype_t<T>> {
    using Out = unary_dtype_t<T>;

    Tensor<Out> result(input.shape());
    const std::size_t element_count = input.size();

    // Fast path for contiguous storage. Non-contiguous 2D transposes of
    // contiguous storage use a tiled physical-order kernel; other layouts
    // use the general stride-aware IterationPlan fallback below.
    if (input.is_contiguous()) {
        const T* input_data = input.data_ptr();
        Out* output_data = result.data_ptr();
        for (std::size_t i = 0; i < element_count; ++i) {
            output_data[i] = operation(static_cast<Out>(input_data[i]));
        }
        return result;
    }

    const auto& layout = detail::TensorAccess<T>::layout(input);

    // A 2D transpose of contiguous storage has unit stride on logical axis 0
    // and a row-sized stride on axis 1. Traverse it in physical order using
    // tiles, while keeping the returned tensor contiguous and row-major.
    if (input.shape().size() == 2 &&
        input.shape()[0] > 1 && input.shape()[1] > 1 &&
        layout.strides()[0] == static_cast<std::ptrdiff_t>(sizeof(T)) &&
        input.shape()[0] <= static_cast<std::size_t>(
            std::numeric_limits<std::ptrdiff_t>::max()
        ) / sizeof(T) &&
        layout.strides()[1] == static_cast<std::ptrdiff_t>(
            input.shape()[0] * sizeof(T)
        )) {
        detail::transposed_contiguous_unary_kernel<>(
            input.shape()[0],
            input.shape()[1],
            static_cast<std::size_t>(layout.offset()),
            detail::TensorAccess<T>::storage_data(input),
            result.data_ptr(),
            operation
        );
        return result;
    }

    const auto plan = detail::IterationPlan<1>::make(
        input.shape(),
        std::array<detail::IterationOperand, 1>{{
            {&layout, sizeof(T), detail::TensorAccess<T>::storage_size(input)}
        }}
    );
    detail::strided_unary_kernel<Out>(
        plan,
        detail::TensorAccess<T>::storage_data(input),
        result.data_ptr(),
        operation
    );

    return result;
}

template<typename T>
auto sqrt(const Tensor<T>& a) {
    return unary_op(a, [](auto x) {
        return std::sqrt(x);
    });
}

template<typename T>
auto exp(const Tensor<T>& a) {
    return unary_op(a, [](auto x) {
        return std::exp(x);
    });
}

template<typename T>
auto log(const Tensor<T>& a) {
    return unary_op(a, [](auto x) {
        return std::log(x);
    });
}

} // namespace rcc
