#pragma once

#include "linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace rcc {

template<typename T>
T scaled_normalization_value(
    T centered_scaled,
    T scale,
    T scaled_variance,
    T epsilon
) {
    const T root_epsilon = std::sqrt(epsilon);
    if (scale <= root_epsilon) {
        const T ratio = scale / root_epsilon;
        const T variance_ratio = ratio * std::sqrt(scaled_variance);
        return centered_scaled * ratio /
            std::sqrt(T{1} + variance_ratio * variance_ratio);
    }
    const T epsilon_ratio = root_epsilon / scale;
    return centered_scaled /
        std::sqrt(scaled_variance + epsilon_ratio * epsilon_ratio);
}

template<typename T>
T scaled_inverse_standard_deviation(
    T scale,
    T scaled_variance,
    T epsilon
) {
    const T root_epsilon = std::sqrt(epsilon);
    if (scale <= root_epsilon) {
        const T ratio = scale / root_epsilon;
        const T variance_ratio = ratio * std::sqrt(scaled_variance);
        return (T{1} / root_epsilon) /
            std::sqrt(T{1} + variance_ratio * variance_ratio);
    }
    const T epsilon_ratio = root_epsilon / scale;
    return (T{1} / scale) /
        std::sqrt(scaled_variance + epsilon_ratio * epsilon_ratio);
}

template<typename T>
auto relu(const Tensor<T>& input) {
    return unary_op(input, [](auto value) {
        return value > 0 ? value : decltype(value){0};
    });
}

template<typename T>
auto sigmoid(const Tensor<T>& input) {
    return unary_op(input, [](auto value) {
        using std::exp;
        if (value >= 0)
            return decltype(value){1} / (decltype(value){1} + exp(-value));
        const auto e = exp(value);
        return e / (decltype(value){1} + e);
    });
}

template<typename T>
auto tanh(const Tensor<T>& input) {
    return unary_op(input, [](auto value) {
        using std::tanh;
        return tanh(value);
    });
}

template<typename T>
auto gelu(const Tensor<T>& input) {
    return unary_op(input, [](auto value) {
        using std::erf;
        constexpr double inverse_sqrt_two =
            0.707106781186547524400844362104849039;
        return 0.5 * value * (1.0 + erf(value * inverse_sqrt_two));
    });
}

template<typename T>
auto silu(const Tensor<T>& input) {
    return unary_op(input, [](auto value) {
        using std::exp;
        return value / (1.0 + exp(-value));
    });
}

// Atencion escalada para tensores (..., sequence, features).
// Las dimensiones de lote de Q, K y V se combinan por broadcasting.
template<typename T>
Tensor<T> scaled_dot_product_attention(
    const Tensor<T>& query,
    const Tensor<T>& key,
    const Tensor<T>& value,
    bool causal = false,
    T scale = T{0}
) {
    static_assert(std::is_floating_point_v<T>,
                  "Attention requiere float o double");
    if (query.dimensions() < 2 || key.dimensions() < 2 ||
        value.dimensions() < 2)
        throw std::invalid_argument("Attention requiere rank >= 2");

    const auto query_rank = query.dimensions();
    const auto key_rank = key.dimensions();
    const auto value_rank = value.dimensions();
    const auto query_length = query.shape()[query_rank - 2];
    const auto key_length = key.shape()[key_rank - 2];
    const auto query_depth = query.shape()[query_rank - 1];
    const auto key_depth = key.shape()[key_rank - 1];
    const auto value_length = value.shape()[value_rank - 2];
    const auto value_depth = value.shape()[value_rank - 1];

    if (query_depth != key_depth || key_length != value_length)
        throw std::invalid_argument("Dimensiones Q, K y V incompatibles");
    if (query_depth == 0)
        throw std::domain_error("Attention requiere profundidad positiva");
    if (query_length != 0 && key_length == 0)
        throw std::domain_error("Attention no admite secuencia K vacia");

    if (scale == T{0})
        scale = T{1} / std::sqrt(static_cast<T>(query_depth));
    if (!(scale > T{0}) || !std::isfinite(scale))
        throw std::invalid_argument("Scale de attention debe ser positivo y finito");

    const std::vector<std::size_t> query_batch(
        query.shape().begin(), query.shape().end() - 2
    );
    const std::vector<std::size_t> key_batch(
        key.shape().begin(), key.shape().end() - 2
    );
    const std::vector<std::size_t> value_batch(
        value.shape().begin(), value.shape().end() - 2
    );
    const auto query_key_batch = broadcast_shape(query_batch, key_batch);
    const auto batch_shape = broadcast_shape(query_key_batch, value_batch);

    auto output_shape = batch_shape;
    output_shape.push_back(query_length);
    output_shape.push_back(value_depth);
    Tensor<T> output(output_shape);

    const auto batch_count = checked_product(batch_shape);
    std::vector<T> scores(key_length);
    for (std::size_t batch = 0; batch < batch_count; ++batch) {
        const auto batch_index = unravel_index(batch, batch_shape);
        const auto query_index = broadcast_index(batch_index, query_batch);
        const auto key_index = broadcast_index(batch_index, key_batch);
        const auto value_index = broadcast_index(batch_index, value_batch);

        for (std::size_t qi = 0; qi < query_length; ++qi) {
            T maximum = -std::numeric_limits<T>::infinity();
            for (std::size_t ki = 0; ki < key_length; ++ki) {
                if (causal && ki > qi) {
                    scores[ki] = -std::numeric_limits<T>::infinity();
                    continue;
                }
                T dot = T{0};
                for (std::size_t d = 0; d < query_depth; ++d) {
                    auto q_index = query_index;
                    q_index.push_back(qi);
                    q_index.push_back(d);
                    auto k_index = key_index;
                    k_index.push_back(ki);
                    k_index.push_back(d);
                    dot += query.at(q_index) * key.at(k_index);
                }
                scores[ki] = dot * scale;
                if (std::isnan(scores[ki]))
                    maximum = scores[ki];
                else if (!std::isnan(maximum))
                    maximum = std::max(maximum, scores[ki]);
            }

            std::size_t positive_infinities = 0;
            for (const T score : scores)
                if (score == std::numeric_limits<T>::infinity())
                    ++positive_infinities;

            T denominator = T{0};
            if (std::isnan(maximum) ||
                maximum == -std::numeric_limits<T>::infinity()) {
                std::fill(scores.begin(), scores.end(),
                          std::numeric_limits<T>::quiet_NaN());
            } else if (positive_infinities != 0) {
                for (T& score : scores)
                    score = score == std::numeric_limits<T>::infinity()
                        ? T{1} / static_cast<T>(positive_infinities)
                        : T{0};
            } else {
                for (T& score : scores) {
                    using std::exp;
                    score = exp(score - maximum);
                    denominator += score;
                }
                for (T& score : scores)
                    score /= denominator;
            }

            for (std::size_t d = 0; d < value_depth; ++d) {
                T total = T{0};
                for (std::size_t ki = 0; ki < key_length; ++ki) {
                    auto v_index = value_index;
                    v_index.push_back(ki);
                    v_index.push_back(d);
                    total += scores[ki] * value.at(v_index);
                }
                auto output_index = batch_index;
                output_index.push_back(qi);
                output_index.push_back(d);
                output.at(output_index) = total;
            }
        }
    }
    return output;
}

template<typename T>
Tensor<T> apply_rope(
    const Tensor<T>& input,
    const std::vector<std::size_t>& positions,
    T theta = static_cast<T>(10000)
) {
    static_assert(std::is_floating_point_v<T>,
                  "RoPE requiere float o double");
    if (input.dimensions() < 2)
        throw std::invalid_argument("RoPE requiere rank >= 2");
    if (!(theta > T{1}) || !std::isfinite(theta))
        throw std::invalid_argument("theta debe ser finito y mayor que uno");

    const auto sequence_length = input.shape()[input.dimensions() - 2];
    const auto head_dimension = input.shape().back();
    if (head_dimension == 0 || head_dimension % 2 != 0)
        throw std::invalid_argument("RoPE requiere head dimension par y positiva");
    if (positions.size() != sequence_length)
        throw std::invalid_argument("Cantidad de posiciones RoPE incompatible");

    Tensor<T> output(input.shape());
    std::vector<std::size_t> outer_shape(
        input.shape().begin(), input.shape().end() - 2
    );
    const auto batches = checked_product(outer_shape);
    for (std::size_t batch = 0; batch < batches; ++batch) {
        const auto batch_index = unravel_index(batch, outer_shape);
        for (std::size_t sequence = 0; sequence < sequence_length; ++sequence) {
            for (std::size_t pair = 0; pair < head_dimension / 2; ++pair) {
                const auto first_dimension = pair * 2;
                const auto second_dimension = first_dimension + 1;
                const T exponent = static_cast<T>(first_dimension) /
                    static_cast<T>(head_dimension);
                const T frequency = T{1} /
                    std::pow(theta, exponent);
                const T angle = static_cast<T>(positions[sequence]) * frequency;
                const T cosine = std::cos(angle);
                const T sine = std::sin(angle);

                auto first_index = batch_index;
                first_index.push_back(sequence);
                first_index.push_back(first_dimension);
                auto second_index = batch_index;
                second_index.push_back(sequence);
                second_index.push_back(second_dimension);

                const T first = input.at(first_index);
                const T second = input.at(second_index);
                output.at(first_index) = first * cosine - second * sine;
                output.at(second_index) = first * sine + second * cosine;
            }
        }
    }
    return output;
}


// Qwen3 rotate_half convention: split the feature dimension into two halves.
// This remains separate from apply_rope(), which rotates adjacent pairs.
template<typename T>
Tensor<T> apply_rope_split_half(
    const Tensor<T>& input,
    const std::vector<std::size_t>& positions,
    T theta = static_cast<T>(1000000)
) {
    static_assert(std::is_floating_point_v<T>,
                  "RoPE requiere float o double");
    if (input.dimensions() < 2)
        throw std::invalid_argument("RoPE requiere rank >= 2");
    if (!(theta > T{1}) || !std::isfinite(theta))
        throw std::invalid_argument("theta debe ser finito y mayor que uno");
    const auto sequence_length = input.shape()[input.dimensions() - 2];
    const auto head_dimension = input.shape().back();
    if (head_dimension == 0 || head_dimension % 2 != 0)
        throw std::invalid_argument("RoPE requiere head dimension par y positiva");
    if (positions.size() != sequence_length)
        throw std::invalid_argument("Cantidad de posiciones RoPE incompatible");

    Tensor<T> output(input.shape());
    const auto half = head_dimension / 2;
    const std::vector<std::size_t> outer_shape(
        input.shape().begin(), input.shape().end() - 2
    );
    const auto batches = checked_product(outer_shape);
    for (std::size_t batch = 0; batch < batches; ++batch) {
        const auto batch_index = unravel_index(batch, outer_shape);
        for (std::size_t sequence = 0; sequence < sequence_length; ++sequence) {
            for (std::size_t index = 0; index < half; ++index) {
                const T exponent = static_cast<T>(index) / static_cast<T>(half);
                const T frequency = T{1} / std::pow(theta, exponent);
                const T angle = static_cast<T>(positions[sequence]) * frequency;
                const T cosine = std::cos(angle);
                const T sine = std::sin(angle);
                auto first_index = batch_index;
                first_index.push_back(sequence);
                first_index.push_back(index);
                auto second_index = batch_index;
                second_index.push_back(sequence);
                second_index.push_back(index + half);
                const T first = input.at(first_index);
                const T second = input.at(second_index);
                output.at(first_index) = first * cosine - second * sine;
                output.at(second_index) = second * cosine + first * sine;
            }
        }
    }
    return output;
}

template<typename T>
Tensor<T> layer_norm(
    const Tensor<T>& input,
    const Tensor<T>& gamma,
    const Tensor<T>& beta,
    T epsilon = static_cast<T>(1e-5)
) {
    static_assert(std::is_floating_point_v<T>,
                  "layer_norm requiere float o double");
    if (input.dimensions() == 0)
        throw std::invalid_argument("layer_norm requiere al menos una dimension");
    if (!(epsilon > T{0}) || !std::isfinite(epsilon))
        throw std::invalid_argument("epsilon debe ser positivo y finito");

    const auto features = input.shape().back();
    if (features == 0)
        throw std::domain_error("layer_norm no admite una ultima dimension vacia");
    if (gamma.shape() != std::vector<std::size_t>{features} ||
        beta.shape() != std::vector<std::size_t>{features})
        throw std::invalid_argument("gamma y beta deben tener shape (features,)");

    std::vector<std::size_t> outer_shape(
        input.shape().begin(), input.shape().end() - 1
    );
    const auto outer_count = checked_product(outer_shape);
    Tensor<T> result(input.shape());

    for (std::size_t row = 0; row < outer_count; ++row) {
        const auto outer_index = unravel_index(row, outer_shape);
        std::vector<std::size_t> index = outer_index;
        index.push_back(0);

        // Scale the row before Welford accumulation. This keeps the
        // intermediate values bounded even for finite values near max().
        T row_scale = T{0};
        for (std::size_t col = 0; col < features; ++col) {
            index.back() = col;
            row_scale = std::max(row_scale, std::abs(input.at(index)));
        }

        T running_mean = T{0};
        T sum_squares = T{0};
        if (row_scale != T{0} && std::isfinite(row_scale)) {
            for (std::size_t col = 0; col < features; ++col) {
                index.back() = col;
                const T value = input.at(index) / row_scale;
                const T count = static_cast<T>(col + 1);
                const T delta = value - running_mean;
                running_mean += delta / count;
                sum_squares += delta * (value - running_mean);
            }
        } else if (!std::isfinite(row_scale)) {
            running_mean = std::numeric_limits<T>::quiet_NaN();
        }
        const T scaled_variance =
            sum_squares / static_cast<T>(features);

        for (std::size_t col = 0; col < features; ++col) {
            index.back() = col;
            const T scaled_value = row_scale == T{0}
                ? T{0} : input.at(index) / row_scale;
            const T normalized = scaled_normalization_value(
                scaled_value - running_mean, row_scale,
                scaled_variance, epsilon
            );
            result.at(index) = normalized * gamma.at({col}) + beta.at({col});
        }
    }
    return result;
}

template<typename T>
Tensor<T> rms_norm(
    const Tensor<T>& input,
    const Tensor<T>& gamma,
    T epsilon = static_cast<T>(1e-6)
) {
    static_assert(std::is_floating_point_v<T>,
                  "rms_norm requiere float o double");
    if (input.dimensions() == 0)
        throw std::invalid_argument("rms_norm requiere al menos una dimension");
    if (!(epsilon > T{0}) || !std::isfinite(epsilon))
        throw std::invalid_argument("epsilon debe ser positivo y finito");

    const auto features = input.shape().back();
    if (features == 0)
        throw std::domain_error("rms_norm no admite una ultima dimension vacia");
    if (gamma.shape() != std::vector<std::size_t>{features})
        throw std::invalid_argument("gamma debe tener shape (features,)");

    std::vector<std::size_t> outer_shape(
        input.shape().begin(), input.shape().end() - 1
    );
    const auto outer_count = checked_product(outer_shape);
    Tensor<T> result(input.shape());

    for (std::size_t row = 0; row < outer_count; ++row) {
        const auto outer_index = unravel_index(row, outer_shape);
        std::vector<std::size_t> index = outer_index;
        index.push_back(0);

        T row_scale = T{0};
        for (std::size_t col = 0; col < features; ++col) {
            index.back() = col;
            row_scale = std::max(row_scale, std::abs(input.at(index)));
        }

        T square_sum = T{0};
        if (row_scale != T{0} && std::isfinite(row_scale)) {
            for (std::size_t col = 0; col < features; ++col) {
                index.back() = col;
                const T scaled = input.at(index) / row_scale;
                square_sum += scaled * scaled;
            }
        }
        const T scaled_mean_square =
            square_sum / static_cast<T>(features);

        for (std::size_t col = 0; col < features; ++col) {
            index.back() = col;
            const T scaled_value = row_scale == T{0}
                ? T{0} : input.at(index) / row_scale;
            const T normalized = scaled_normalization_value(
                scaled_value, row_scale, scaled_mean_square, epsilon
            );
            result.at(index) = normalized * gamma.at({col});
        }
    }
    return result;
}

template<typename T>
Tensor<unary_dtype_t<T>> softmax(
    const Tensor<T>& input,
    std::ptrdiff_t axis = -1
) {
    using Out = unary_dtype_t<T>;
    if (input.dimensions() == 0)
        throw std::invalid_argument("softmax requiere al menos una dimension");

    const auto selected = normalize_reduction_axis(axis, input.dimensions());
    const auto reduction_size = input.shape()[selected];
    Tensor<Out> result(input.shape());
    if (reduction_size == 0)
        return result;

    auto output_shape = input.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );

    for (std::size_t i = 0; i < checked_product(output_shape); ++i) {
        const auto output_index = unravel_index(i, output_shape);
        std::vector<std::size_t> input_index;
        input_index.reserve(input.dimensions());
        for (std::size_t d = 0, o = 0; d < input.dimensions(); ++d) {
            if (d == selected) input_index.push_back(0);
            else input_index.push_back(output_index[o++]);
        }

        Out maximum = -std::numeric_limits<Out>::infinity();
        bool has_nan = false;
        std::size_t positive_infinities = 0;
        for (std::size_t k = 0; k < reduction_size; ++k) {
            input_index[selected] = k;
            const Out value = static_cast<Out>(input.at(input_index));
            has_nan = has_nan || std::isnan(value);
            if (value == std::numeric_limits<Out>::infinity())
                ++positive_infinities;
            maximum = std::max(maximum, value);
        }

        if (has_nan || maximum == -std::numeric_limits<Out>::infinity()) {
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                result.at(input_index) = std::numeric_limits<Out>::quiet_NaN();
            }
        } else if (positive_infinities != 0) {
            const Out probability = Out{1} /
                static_cast<Out>(positive_infinities);
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                result.at(input_index) =
                    static_cast<Out>(input.at(input_index)) ==
                        std::numeric_limits<Out>::infinity()
                    ? probability : Out{0};
            }
        } else {
            Out denominator = Out{0};
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                using std::exp;
                denominator += exp(
                    static_cast<Out>(input.at(input_index)) - maximum
                );
            }
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                using std::exp;
                result.at(input_index) = exp(
                    static_cast<Out>(input.at(input_index)) - maximum
                ) / denominator;
            }
        }
    }
    return result;
}

template<typename T>
Tensor<unary_dtype_t<T>> log_softmax(
    const Tensor<T>& input,
    std::ptrdiff_t axis = -1
) {
    using Out = unary_dtype_t<T>;
    if (input.dimensions() == 0)
        throw std::invalid_argument(
            "log_softmax requiere al menos una dimension"
        );

    const auto selected = normalize_reduction_axis(axis, input.dimensions());
    const auto reduction_size = input.shape()[selected];
    Tensor<Out> result(input.shape());
    if (reduction_size == 0)
        return result;

    auto output_shape = input.shape();
    output_shape.erase(
        output_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );

    for (std::size_t i = 0; i < checked_product(output_shape); ++i) {
        const auto output_index = unravel_index(i, output_shape);
        std::vector<std::size_t> input_index;
        input_index.reserve(input.dimensions());
        for (std::size_t d = 0, o = 0; d < input.dimensions(); ++d) {
            if (d == selected) input_index.push_back(0);
            else input_index.push_back(output_index[o++]);
        }

        Out maximum = -std::numeric_limits<Out>::infinity();
        bool has_nan = false;
        std::size_t positive_infinities = 0;
        for (std::size_t k = 0; k < reduction_size; ++k) {
            input_index[selected] = k;
            const Out value = static_cast<Out>(input.at(input_index));
            has_nan = has_nan || std::isnan(value);
            if (value == std::numeric_limits<Out>::infinity())
                ++positive_infinities;
            maximum = std::max(maximum, value);
        }

        if (has_nan || maximum == -std::numeric_limits<Out>::infinity()) {
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                result.at(input_index) = std::numeric_limits<Out>::quiet_NaN();
            }
        } else if (positive_infinities != 0) {
            const Out log_probability =
                -std::log(static_cast<Out>(positive_infinities));
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                result.at(input_index) =
                    static_cast<Out>(input.at(input_index)) ==
                        std::numeric_limits<Out>::infinity()
                    ? log_probability
                    : -std::numeric_limits<Out>::infinity();
            }
        } else {
            Out exponential_sum = Out{0};
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                using std::exp;
                exponential_sum += exp(
                    static_cast<Out>(input.at(input_index)) - maximum
                );
            }

            using std::log;
            const Out log_normalizer = maximum + log(exponential_sum);
            for (std::size_t k = 0; k < reduction_size; ++k) {
                input_index[selected] = k;
                result.at(input_index) =
                    static_cast<Out>(input.at(input_index)) - log_normalizer;
            }
        }
    }
    return result;
}

} // namespace rcc
