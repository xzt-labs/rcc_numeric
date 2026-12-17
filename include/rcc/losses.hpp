#pragma once

#include "autograd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace rcc {

template<typename T>
Variable<T> mse_loss(
    const Variable<T>& prediction,
    const Tensor<T>& target
) {
    if (prediction.data().shape() != target.shape())
        throw std::invalid_argument("MSE requiere formas identicas");
    Variable<T> target_variable(target, false);
    auto difference = subtract(prediction, target_variable);
    return mean(multiply(difference, difference));
}

template<typename T>
Variable<T> binary_cross_entropy_with_logits(
    const Variable<T>& logits,
    const Tensor<T>& targets
) {
    if (logits.data().shape() != targets.shape())
        throw std::invalid_argument("BCE requiere formas identicas");
    if (logits.data().size() == 0)
        throw std::domain_error("BCE de un tensor vacio no definida");

    const auto parent = logits.node_handle();
    T total_loss = T{0};
    for (std::size_t i = 0; i < logits.data().size(); ++i) {
        const auto index = unravel_index(i, logits.data().shape());
        const T x = logits.data().at(index);
        const T y = targets.at(index);
        if (!std::isfinite(x))
            throw std::invalid_argument("BCE requiere logits finitos");
        if (!std::isfinite(y) || y < T{0} || y > T{1})
            throw std::invalid_argument("BCE requiere targets entre 0 y 1");
        total_loss += std::max(x, T{0}) - x * y +
            std::log1p(std::exp(-std::abs(x)));
    }
    total_loss /= static_cast<T>(logits.data().size());

    Tensor<T> output({});
    output.at({}) = total_loss;
    if (!parent->requires_grad) return Variable<T>(output, false);

    const auto count = static_cast<T>(logits.data().size());
    return Variable<T>::from_operation(
        output, {parent},
        [parent, targets, count](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                const T x = parent->data.at(index);
                const T probability = x >= T{0}
                    ? T{1} / (T{1} + std::exp(-x))
                    : std::exp(x) / (T{1} + std::exp(x));
                contribution.at(index) = gradient.at({}) *
                    (probability - targets.at(index)) / count;
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> cross_entropy(
    const Variable<T>& logits,
    const std::vector<std::size_t>& class_indices
) {
    if (logits.data().dimensions() != 2)
        throw std::invalid_argument("cross_entropy requiere logits 2D");
    const auto batch = logits.data().shape()[0];
    const auto classes = logits.data().shape()[1];
    if (batch == 0 || classes == 0)
        throw std::domain_error("cross_entropy requiere un lote y clases no vacios");
    if (class_indices.size() != batch)
        throw std::invalid_argument("Cantidad de etiquetas incompatible");
    for (const auto target : class_indices) {
        if (target >= classes)
            throw std::out_of_range("Etiqueta de clase fuera de rango");
    }

    const auto parent = logits.node_handle();
    T total_loss = T{0};
    std::vector<T> log_normalizers(batch, T{0});
    for (std::size_t row = 0; row < batch; ++row) {
        for (std::size_t col = 0; col < classes; ++col) {
            if (!std::isfinite(logits.data().at({row, col})))
                throw std::invalid_argument("cross_entropy requiere logits finitos");
        }
        T maximum = logits.data().at({row, 0});
        for (std::size_t col = 1; col < classes; ++col)
            maximum = std::max(maximum, logits.data().at({row, col}));

        T exponential_sum = T{0};
        for (std::size_t col = 0; col < classes; ++col)
            exponential_sum += std::exp(
                logits.data().at({row, col}) - maximum
            );
        log_normalizers[row] = maximum + std::log(exponential_sum);
        total_loss += log_normalizers[row] -
            logits.data().at({row, class_indices[row]});
    }
    total_loss /= static_cast<T>(batch);

    Tensor<T> output({});
    output.at({}) = total_loss;
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent, class_indices, log_normalizers, batch, classes](
            const Tensor<T>& gradient
        ) {
            Tensor<T> contribution(parent->data.shape());
            const T scale = gradient.at({}) / static_cast<T>(batch);
            for (std::size_t row = 0; row < batch; ++row) {
                for (std::size_t col = 0; col < classes; ++col) {
                    const T probability = std::exp(
                        parent->data.at({row, col}) - log_normalizers[row]
                    );
                    const T indicator =
                        col == class_indices[row] ? T{1} : T{0};
                    contribution.at({row, col}) =
                        (probability - indicator) * scale;
                }
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

} // namespace rcc
