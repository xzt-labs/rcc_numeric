#pragma once

#include "linalg.hpp"
#include "nn.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rcc {

template<typename T>
struct AutogradNode {
    static_assert(std::is_floating_point_v<T>,
                  "Autograd requiere un tipo flotante");

    Tensor<T> data;
    Tensor<T> grad;
    bool requires_grad;
    std::vector<std::shared_ptr<AutogradNode<T>>> parents;
    std::function<void(const Tensor<T>&)> backward_fn;

    explicit AutogradNode(Tensor<T> value, bool track)
        : data(std::move(value)),
          grad(data.shape()),
          requires_grad(track) {
        grad.fill(T{0});
    }
};

namespace autograd_detail {

template<typename T>
using NodePtr = std::shared_ptr<AutogradNode<T>>;

template<typename T>
void accumulate(Tensor<T>& destination, const Tensor<T>& contribution) {
    if (destination.shape() != contribution.shape())
        throw std::invalid_argument("Forma de gradiente incompatible");

    for (std::size_t i = 0; i < destination.size(); ++i) {
        const auto index = unravel_index(i, destination.shape());
        destination.at(index) += contribution.at(index);
    }
}

template<typename T>
Tensor<T> reduce_to_shape(
    const Tensor<T>& gradient,
    const std::vector<std::size_t>& target_shape
) {
    if (gradient.dimensions() < target_shape.size())
        throw std::invalid_argument("Gradiente no puede reducirse a esa forma");

    Tensor<T> result(target_shape);
    result.fill(T{0});
    const auto offset = gradient.dimensions() - target_shape.size();

    for (std::size_t i = 0; i < gradient.size(); ++i) {
        const auto output_index = unravel_index(i, gradient.shape());
        std::vector<std::size_t> target_index(target_shape.size());
        for (std::size_t d = 0; d < target_shape.size(); ++d) {
            const auto source_index = output_index[offset + d];
            if (target_shape[d] == 1) target_index[d] = 0;
            else if (target_shape[d] == gradient.shape()[offset + d])
                target_index[d] = source_index;
            else
                throw std::invalid_argument("Broadcast incompatible en backward");
        }
        result.at(target_index) += gradient.at(output_index);
    }
    return result;
}

template<typename T>
std::vector<NodePtr<T>> tracked_parents(
    const NodePtr<T>& left,
    const NodePtr<T>& right
) {
    std::vector<NodePtr<T>> parents;
    if (left->requires_grad) parents.push_back(left);
    if (right->requires_grad) parents.push_back(right);
    return parents;
}

} // namespace autograd_detail

template<typename T>
class Variable {
    static_assert(std::is_floating_point_v<T>,
                  "Variable requiere float o double");

public:
    using Node = AutogradNode<T>;
    using NodePtr = std::shared_ptr<Node>;

private:
    NodePtr node_;

    explicit Variable(NodePtr node) : node_(std::move(node)) {}

public:
    explicit Variable(Tensor<T> value, bool requires_grad = false)
        : node_(std::make_shared<Node>(std::move(value), requires_grad)) {}

    const Tensor<T>& data() const { return node_->data; }
    Tensor<T>& mutable_data() { return node_->data; }
    const Tensor<T>& grad() const {
        if (!node_->requires_grad)
            throw std::logic_error("Variable no registra gradientes");
        return node_->grad;
    }
    Tensor<T>& mutable_grad() {
        if (!node_->requires_grad)
            throw std::logic_error("Variable no registra gradientes");
        return node_->grad;
    }
    bool requires_grad() const { return node_->requires_grad; }

    void set_requires_grad(bool enabled) {
        node_->requires_grad = enabled;
        if (enabled) node_->grad.fill(T{0});
    }

    void zero_grad() {
        if (node_->requires_grad)
            node_->grad.fill(T{0});
    }

    NodePtr node_handle() const { return node_; }

    static Variable from_operation(
        Tensor<T> value,
        std::vector<NodePtr> parents,
        std::function<void(const Tensor<T>&)> backward_fn
    ) {
        const bool track = !parents.empty();
        auto node = std::make_shared<Node>(std::move(value), track);
        node->parents = std::move(parents);
        node->backward_fn = std::move(backward_fn);
        return Variable(std::move(node));
    }

    void backward() {
        if (data().size() != 1)
            throw std::invalid_argument(
                "backward() sin semilla requiere una salida escalar"
            );
        Tensor<T> seed(data().shape());
        seed.fill(T{1});
        backward(seed);
    }

    void backward(const Tensor<T>& seed) {
        if (!node_->requires_grad)
            throw std::logic_error("La salida no requiere gradientes");
        if (seed.shape() != data().shape())
            throw std::invalid_argument("La semilla tiene una forma incorrecta");

        std::vector<NodePtr> topological;
        std::unordered_set<Node*> visited;
        std::function<void(const NodePtr&)> visit =
            [&](const NodePtr& current) {
                if (!visited.insert(current.get()).second)
                    return;
                for (const auto& parent : current->parents)
                    visit(parent);
                topological.push_back(current);
            };
        visit(node_);

        // Los gradientes de nodos intermedios son temporales por pasada.
        // Los gradientes de hojas se acumulan hasta zero_grad().
        for (const auto& current : topological) {
            if (!current->parents.empty())
                current->grad.fill(T{0});
        }

        autograd_detail::accumulate(node_->grad, seed);
        for (auto it = topological.rbegin(); it != topological.rend(); ++it) {
            if ((*it)->backward_fn)
                (*it)->backward_fn((*it)->grad);
        }
    }
};

template<typename T>
Variable<T> reshape(
    const Variable<T>& input,
    const std::vector<std::size_t>& requested_shape
) {
    std::vector<std::ptrdiff_t> requested;
    requested.reserve(requested_shape.size());
    for (const auto dimension : requested_shape) {
        if (dimension > static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Dimension reshape demasiado grande");
        requested.push_back(static_cast<std::ptrdiff_t>(dimension));
    }
    const auto output = input.data().reshape(requested);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    std::vector<std::ptrdiff_t> original_shape;
    original_shape.reserve(parent->data.dimensions());
    for (const auto dimension : parent->data.shape())
        original_shape.push_back(static_cast<std::ptrdiff_t>(dimension));

    return Variable<T>::from_operation(
        output, {parent},
        [parent, original_shape](const Tensor<T>& gradient) {
            auto contribution = gradient.reshape(original_shape);
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> transpose(
    const Variable<T>& input,
    const std::vector<std::size_t>& axes
) {
    const auto output = input.data().transpose(axes);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    std::vector<std::size_t> inverse(axes.size());
    for (std::size_t i = 0; i < axes.size(); ++i)
        inverse[axes[i]] = i;

    return Variable<T>::from_operation(
        output, {parent},
        [parent, inverse](const Tensor<T>& gradient) {
            auto contribution = gradient.transpose(inverse);
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> contiguous(const Variable<T>& input) {
    const auto output = input.data().contiguous();
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    return Variable<T>::from_operation(
        output, {parent},
        [parent](const Tensor<T>& gradient) {
            autograd_detail::accumulate(parent->grad, gradient);
        }
    );
}

template<typename T>
Variable<T> add(const Variable<T>& left, const Variable<T>& right) {
    const auto output = rcc::add(left.data(), right.data());
    const auto a = left.node_handle();
    const auto b = right.node_handle();
    auto parents = autograd_detail::tracked_parents(a, b);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [a, b](const Tensor<T>& gradient) {
            if (a->requires_grad)
                autograd_detail::accumulate(
                    a->grad,
                    autograd_detail::reduce_to_shape(gradient, a->data.shape())
                );
            if (b->requires_grad)
                autograd_detail::accumulate(
                    b->grad,
                    autograd_detail::reduce_to_shape(gradient, b->data.shape())
                );
        }
    );
}

template<typename T>
Variable<T> subtract(const Variable<T>& left, const Variable<T>& right) {
    const auto output = rcc::subtract(left.data(), right.data());
    const auto a = left.node_handle();
    const auto b = right.node_handle();
    auto parents = autograd_detail::tracked_parents(a, b);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [a, b](const Tensor<T>& gradient) {
            if (a->requires_grad)
                autograd_detail::accumulate(
                    a->grad,
                    autograd_detail::reduce_to_shape(gradient, a->data.shape())
                );
            if (b->requires_grad) {
                auto negative = rcc::multiply(gradient, T{-1});
                autograd_detail::accumulate(
                    b->grad,
                    autograd_detail::reduce_to_shape(negative, b->data.shape())
                );
            }
        }
    );
}

template<typename T>
Variable<T> multiply(const Variable<T>& left, const Variable<T>& right) {
    const auto output = rcc::multiply(left.data(), right.data());
    const auto a = left.node_handle();
    const auto b = right.node_handle();
    auto parents = autograd_detail::tracked_parents(a, b);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [a, b](const Tensor<T>& gradient) {
            if (a->requires_grad) {
                auto full = rcc::multiply(gradient, b->data);
                autograd_detail::accumulate(
                    a->grad,
                    autograd_detail::reduce_to_shape(full, a->data.shape())
                );
            }
            if (b->requires_grad) {
                auto full = rcc::multiply(gradient, a->data);
                autograd_detail::accumulate(
                    b->grad,
                    autograd_detail::reduce_to_shape(full, b->data.shape())
                );
            }
        }
    );
}

template<typename T>
Variable<T> divide(const Variable<T>& left, const Variable<T>& right) {
    const auto output = rcc::divide(left.data(), right.data());
    const auto a = left.node_handle();
    const auto b = right.node_handle();
    auto parents = autograd_detail::tracked_parents(a, b);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [a, b](const Tensor<T>& gradient) {
            if (a->requires_grad) {
                auto full = rcc::divide(gradient, b->data);
                autograd_detail::accumulate(
                    a->grad,
                    autograd_detail::reduce_to_shape(full, a->data.shape())
                );
            }
            if (b->requires_grad) {
                auto numerator = rcc::multiply(gradient, a->data);
                auto denominator = rcc::multiply(b->data, b->data);
                auto full = rcc::divide(
                    rcc::multiply(numerator, T{-1}), denominator
                );
                autograd_detail::accumulate(
                    b->grad,
                    autograd_detail::reduce_to_shape(full, b->data.shape())
                );
            }
        }
    );
}

template<typename T>
Variable<T> add(const Variable<T>& input, T scalar) {
    return add(
        input,
        Variable<T>(Tensor<T>({}, {scalar}), false)
    );
}

template<typename T>
Variable<T> subtract(const Variable<T>& input, T scalar) {
    return subtract(
        input,
        Variable<T>(Tensor<T>({}, {scalar}), false)
    );
}

template<typename T>
Variable<T> multiply(const Variable<T>& input, T scalar) {
    return multiply(
        input,
        Variable<T>(Tensor<T>({}, {scalar}), false)
    );
}

template<typename T>
Variable<T> divide(const Variable<T>& input, T scalar) {
    return divide(
        input,
        Variable<T>(Tensor<T>({}, {scalar}), false)
    );
}

template<typename T>
Variable<T> sum(const Variable<T>& input) {
    const auto output = rcc::sum(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            contribution.fill(gradient.at({}));
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> mean(const Variable<T>& input) {
    if (input.data().size() == 0)
        throw std::domain_error("mean de variable vacia no definido");
    const auto output = rcc::mean(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    const auto scale = T{1} / static_cast<T>(parent->data.size());
    return Variable<T>::from_operation(
        output, {parent},
        [parent, scale](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            contribution.fill(gradient.at({}) * scale);
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> sum(const Variable<T>& input, std::ptrdiff_t axis) {
    const auto output = rcc::sum(input.data(), axis);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const auto selected = normalize_reduction_axis(
        axis, parent->data.dimensions()
    );

    return Variable<T>::from_operation(
        output, {parent},
        [parent, selected](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto input_index = unravel_index(i, contribution.shape());
                std::vector<std::size_t> output_index;
                output_index.reserve(input_index.size() - 1);
                for (std::size_t d = 0; d < input_index.size(); ++d) {
                    if (d != selected) output_index.push_back(input_index[d]);
                }
                contribution.at(input_index) = gradient.at(output_index);
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> mean(const Variable<T>& input, std::ptrdiff_t axis) {
    const auto output = rcc::mean(input.data(), axis);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const auto selected = normalize_reduction_axis(
        axis, parent->data.dimensions()
    );
    const auto scale = T{1} /
        static_cast<T>(parent->data.shape()[selected]);

    return Variable<T>::from_operation(
        output, {parent},
        [parent, selected, scale](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto input_index = unravel_index(i, contribution.shape());
                std::vector<std::size_t> output_index;
                output_index.reserve(input_index.size() - 1);
                for (std::size_t d = 0; d < input_index.size(); ++d) {
                    if (d != selected) output_index.push_back(input_index[d]);
                }
                contribution.at(input_index) =
                    gradient.at(output_index) * scale;
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> variance(const Variable<T>& input) {
    const auto output = rcc::variance(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const T center = rcc::mean(parent->data).at({});
    const T count = static_cast<T>(parent->data.size());
    return Variable<T>::from_operation(
        output, {parent},
        [parent, center, count](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                contribution.at(index) = gradient.at({}) *
                    ((parent->data.at(index) - center) / count) * T{2};
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> variance(
    const Variable<T>& input,
    std::ptrdiff_t axis
) {
    const auto selected = normalize_reduction_axis(
        axis, input.data().dimensions()
    );
    const auto output = rcc::variance(input.data(), axis);
    const auto centers = rcc::mean(input.data(), axis);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const auto reduction_size = parent->data.shape()[selected];
    return Variable<T>::from_operation(
        output, {parent},
        [parent, centers, selected, reduction_size](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto input_index = unravel_index(i, contribution.shape());
                std::vector<std::size_t> output_index;
                output_index.reserve(input_index.size() - 1);
                for (std::size_t d = 0; d < input_index.size(); ++d)
                    if (d != selected) output_index.push_back(input_index[d]);
                contribution.at(input_index) = gradient.at(output_index) *
                    (((parent->data.at(input_index) -
                       centers.at(output_index)) /
                      static_cast<T>(reduction_size)) * T{2});
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> stddev(const Variable<T>& input) {
    const auto output = rcc::stddev(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const T center = rcc::mean(parent->data).at({});
    const T deviation = output.at({});
    const T count = static_cast<T>(parent->data.size());
    return Variable<T>::from_operation(
        output, {parent},
        [parent, center, deviation, count](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                contribution.at(index) = deviation == T{0} ? T{0} :
                    gradient.at({}) *
                    ((parent->data.at(index) - center) / deviation) / count;
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> stddev(
    const Variable<T>& input,
    std::ptrdiff_t axis
) {
    const auto selected = normalize_reduction_axis(
        axis, input.data().dimensions()
    );
    const auto output = rcc::stddev(input.data(), axis);
    const auto centers = rcc::mean(input.data(), axis);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const auto reduction_size = parent->data.shape()[selected];
    return Variable<T>::from_operation(
        output, {parent},
        [parent, centers, output, selected, reduction_size](
            const Tensor<T>& gradient
        ) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto input_index = unravel_index(i, contribution.shape());
                std::vector<std::size_t> output_index;
                output_index.reserve(input_index.size() - 1);
                for (std::size_t d = 0; d < input_index.size(); ++d)
                    if (d != selected) output_index.push_back(input_index[d]);
                const T deviation = output.at(output_index);
                contribution.at(input_index) = deviation == T{0} ? T{0} :
                    gradient.at(output_index) *
                    ((parent->data.at(input_index) -
                      centers.at(output_index)) / deviation) /
                    static_cast<T>(reduction_size);
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> matmul(const Variable<T>& left, const Variable<T>& right) {
    const auto output = rcc::matmul(left.data(), right.data());
    const auto a = left.node_handle();
    const auto b = right.node_handle();
    auto parents = autograd_detail::tracked_parents(a, b);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [a, b](const Tensor<T>& gradient) {
            const bool left_vector = a->data.dimensions() == 1;
            const bool right_vector = b->data.dimensions() == 1;
            const auto left_rank = a->data.dimensions();
            const auto m = left_vector ? std::size_t{1}
                : a->data.shape()[left_rank - 2];
            const auto k = a->data.shape().back();
            const auto n = right_vector ? std::size_t{1}
                : b->data.shape().back();

            const std::vector<std::size_t> left_batch_shape(
                a->data.shape().begin(),
                left_vector ? a->data.shape().begin()
                            : a->data.shape().end() - 2
            );
            const std::vector<std::size_t> right_batch_shape(
                b->data.shape().begin(),
                right_vector ? b->data.shape().begin()
                             : b->data.shape().end() - 2
            );
            const auto batch_shape = broadcast_shape(
                left_batch_shape, right_batch_shape
            );
            const auto batch_count = checked_product(batch_shape);

            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                const auto batch_index = unravel_index(batch, batch_shape);
                const auto left_batch = broadcast_index(
                    batch_index, left_batch_shape
                );
                const auto right_batch = broadcast_index(
                    batch_index, right_batch_shape
                );

                if (a->requires_grad) {
                    for (std::size_t i = 0; i < m; ++i) {
                        for (std::size_t p = 0; p < k; ++p) {
                            T total = T{0};
                            for (std::size_t j = 0; j < n; ++j) {
                                auto gradient_index = batch_index;
                                if (!left_vector) gradient_index.push_back(i);
                                if (!right_vector) gradient_index.push_back(j);
                                auto right_index = right_batch;
                                right_index.push_back(p);
                                if (!right_vector) right_index.push_back(j);
                                total += gradient.at(gradient_index) *
                                    b->data.at(right_index);
                            }
                            auto destination = left_batch;
                            if (!left_vector) destination.push_back(i);
                            destination.push_back(p);
                            a->grad.at(destination) += total;
                        }
                    }
                }

                if (b->requires_grad) {
                    for (std::size_t p = 0; p < k; ++p) {
                        for (std::size_t j = 0; j < n; ++j) {
                            T total = T{0};
                            for (std::size_t i = 0; i < m; ++i) {
                                auto left_index = left_batch;
                                if (!left_vector) left_index.push_back(i);
                                left_index.push_back(p);
                                auto gradient_index = batch_index;
                                if (!left_vector) gradient_index.push_back(i);
                                if (!right_vector) gradient_index.push_back(j);
                                total += a->data.at(left_index) *
                                    gradient.at(gradient_index);
                            }
                            auto destination = right_batch;
                            destination.push_back(p);
                            if (!right_vector) destination.push_back(j);
                            b->grad.at(destination) += total;
                        }
                    }
                }
            }
        }
    );
}

template<typename T>
Variable<T> relu(const Variable<T>& input) {
    const auto output = rcc::relu(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                contribution.at(index) =
                    parent->data.at(index) > T{0} ? gradient.at(index) : T{0};
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> sigmoid(const Variable<T>& input) {
    const auto output = rcc::sigmoid(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent, output](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                const T value = output.at(index);
                contribution.at(index) =
                    gradient.at(index) * value * (T{1} - value);
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> tanh(const Variable<T>& input) {
    const auto output = rcc::tanh(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent, output](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                const T value = output.at(index);
                contribution.at(index) =
                    gradient.at(index) * (T{1} - value * value);
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}


template<typename T>
Variable<T> scaled_dot_product_attention(
    const Variable<T>& query,
    const Variable<T>& key,
    const Variable<T>& value,
    bool causal = false,
    T scale = T{0}
) {
    const auto output = rcc::scaled_dot_product_attention(
        query.data(), key.data(), value.data(), causal, scale
    );
    const auto q = query.node_handle();
    const auto k = key.node_handle();
    const auto v = value.node_handle();
    std::vector<typename Variable<T>::NodePtr> parents;
    if (q->requires_grad) parents.push_back(q);
    if (k->requires_grad) parents.push_back(k);
    if (v->requires_grad) parents.push_back(v);
    if (parents.empty()) return Variable<T>(output, false);

    const auto query_depth = q->data.shape().back();
    const T actual_scale = scale == T{0}
        ? T{1} / std::sqrt(static_cast<T>(query_depth))
        : scale;

    return Variable<T>::from_operation(
        output, std::move(parents),
        [q, k, v, causal, actual_scale](const Tensor<T>& gradient) {
            const auto query_rank = q->data.dimensions();
            const auto key_rank = k->data.dimensions();
            const auto query_length = q->data.shape()[query_rank - 2];
            const auto key_length = k->data.shape()[key_rank - 2];
            const auto query_depth_local = q->data.shape().back();
            const auto value_depth = v->data.shape().back();

            const std::vector<std::size_t> query_batch(
                q->data.shape().begin(), q->data.shape().end() - 2
            );
            const std::vector<std::size_t> key_batch(
                k->data.shape().begin(), k->data.shape().end() - 2
            );
            const std::vector<std::size_t> value_batch(
                v->data.shape().begin(), v->data.shape().end() - 2
            );
            const auto batch_shape = broadcast_shape(
                broadcast_shape(query_batch, key_batch), value_batch
            );

            Tensor<T> grad_query(q->data.shape());
            Tensor<T> grad_key(k->data.shape());
            Tensor<T> grad_value(v->data.shape());
            grad_query.fill(T{0});
            grad_key.fill(T{0});
            grad_value.fill(T{0});

            std::vector<T> scores(key_length);
            std::vector<T> probabilities(key_length);
            std::vector<T> probability_gradients(key_length);
            const auto batches = checked_product(batch_shape);

            for (std::size_t batch = 0; batch < batches; ++batch) {
                const auto batch_index = unravel_index(batch, batch_shape);
                const auto query_index = broadcast_index(batch_index, query_batch);
                const auto key_index = broadcast_index(batch_index, key_batch);
                const auto value_index = broadcast_index(batch_index, value_batch);

                for (std::size_t qi = 0; qi < query_length; ++qi) {
                    T maximum = -std::numeric_limits<T>::infinity();
                    bool has_nan = false;
                    std::size_t positive_infinities = 0;
                    for (std::size_t ki = 0; ki < key_length; ++ki) {
                        if (causal && ki > qi) {
                            scores[ki] = -std::numeric_limits<T>::infinity();
                            continue;
                        }
                        T dot = T{0};
                        for (std::size_t d = 0; d < query_depth_local; ++d) {
                            auto q_index = query_index;
                            q_index.push_back(qi);
                            q_index.push_back(d);
                            auto k_index = key_index;
                            k_index.push_back(ki);
                            k_index.push_back(d);
                            dot += q->data.at(q_index) * k->data.at(k_index);
                        }
                        scores[ki] = dot * actual_scale;
                        has_nan = has_nan || std::isnan(scores[ki]);
                        if (scores[ki] == std::numeric_limits<T>::infinity())
                            ++positive_infinities;
                        if (!std::isnan(scores[ki]))
                            maximum = std::max(maximum, scores[ki]);
                    }

                    if (has_nan ||
                        maximum == -std::numeric_limits<T>::infinity()) {
                        std::fill(
                            probabilities.begin(), probabilities.end(),
                            std::numeric_limits<T>::quiet_NaN()
                        );
                    } else if (positive_infinities != 0) {
                        const T probability =
                            T{1} / static_cast<T>(positive_infinities);
                        for (std::size_t ki = 0; ki < key_length; ++ki)
                            probabilities[ki] =
                                scores[ki] == std::numeric_limits<T>::infinity()
                                ? probability : T{0};
                    } else {
                        T denominator = T{0};
                        for (std::size_t ki = 0; ki < key_length; ++ki) {
                            using std::exp;
                            probabilities[ki] = exp(scores[ki] - maximum);
                            denominator += probabilities[ki];
                        }
                        for (auto& probability : probabilities)
                            probability /= denominator;
                    }

                    T projection = T{0};
                    for (std::size_t ki = 0; ki < key_length; ++ki) {
                        T probability_gradient = T{0};
                        for (std::size_t d = 0; d < value_depth; ++d) {
                            auto output_index = batch_index;
                            output_index.push_back(qi);
                            output_index.push_back(d);
                            auto v_index = value_index;
                            v_index.push_back(ki);
                            v_index.push_back(d);
                            const T upstream = gradient.at(output_index);
                            probability_gradient += upstream * v->data.at(v_index);
                            if (v->requires_grad)
                                grad_value.at(v_index) +=
                                    probabilities[ki] * upstream;
                        }
                        probability_gradients[ki] = probability_gradient;
                        projection += probabilities[ki] * probability_gradient;
                    }

                    for (std::size_t ki = 0; ki < key_length; ++ki) {
                        const T score_gradient = positive_infinities != 0 && !has_nan
                            ? T{0}
                            : probabilities[ki] *
                              (probability_gradients[ki] - projection);
                        if (score_gradient == T{0}) continue;

                        for (std::size_t d = 0; d < query_depth_local; ++d) {
                            auto q_index = query_index;
                            q_index.push_back(qi);
                            q_index.push_back(d);
                            auto k_index = key_index;
                            k_index.push_back(ki);
                            k_index.push_back(d);
                            if (q->requires_grad)
                                grad_query.at(q_index) +=
                                    score_gradient * k->data.at(k_index) *
                                    actual_scale;
                            if (k->requires_grad)
                                grad_key.at(k_index) +=
                                    score_gradient * q->data.at(q_index) *
                                    actual_scale;
                        }
                    }
                }
            }

            if (q->requires_grad)
                autograd_detail::accumulate(q->grad, grad_query);
            if (k->requires_grad)
                autograd_detail::accumulate(k->grad, grad_key);
            if (v->requires_grad)
                autograd_detail::accumulate(v->grad, grad_value);
        }
    );
}

template<typename T>
Variable<T> apply_rope(
    const Variable<T>& input,
    const std::vector<std::size_t>& positions,
    T theta = static_cast<T>(10000)
) {
    const auto output = rcc::apply_rope(input.data(), positions, theta);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent, positions, theta](const Tensor<T>& gradient) {
            const auto sequence_length =
                parent->data.shape()[parent->data.dimensions() - 2];
            const auto head_dimension = parent->data.shape().back();
            std::vector<std::size_t> outer_shape(
                parent->data.shape().begin(),
                parent->data.shape().end() - 2
            );
            const auto batches = checked_product(outer_shape);
            Tensor<T> contribution(parent->data.shape());

            for (std::size_t batch = 0; batch < batches; ++batch) {
                const auto batch_index = unravel_index(batch, outer_shape);
                for (std::size_t sequence = 0;
                     sequence < sequence_length; ++sequence) {
                    for (std::size_t pair = 0;
                         pair < head_dimension / 2; ++pair) {
                        const auto first_dimension = pair * 2;
                        const auto second_dimension = first_dimension + 1;
                        const T exponent = static_cast<T>(first_dimension) /
                            static_cast<T>(head_dimension);
                        const T frequency = T{1} /
                            std::pow(theta, exponent);
                        const T angle =
                            static_cast<T>(positions[sequence]) * frequency;
                        const T cosine = std::cos(angle);
                        const T sine = std::sin(angle);

                        auto first_index = batch_index;
                        first_index.push_back(sequence);
                        first_index.push_back(first_dimension);
                        auto second_index = batch_index;
                        second_index.push_back(sequence);
                        second_index.push_back(second_dimension);

                        const T first_gradient = gradient.at(first_index);
                        const T second_gradient = gradient.at(second_index);
                        contribution.at(first_index) =
                            first_gradient * cosine + second_gradient * sine;
                        contribution.at(second_index) =
                            -first_gradient * sine + second_gradient * cosine;
                    }
                }
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> layer_norm(
    const Variable<T>& input,
    const Variable<T>& gamma,
    const Variable<T>& beta,
    T epsilon = static_cast<T>(1e-5)
) {
    const auto output = rcc::layer_norm(
        input.data(), gamma.data(), beta.data(), epsilon
    );
    const auto x = input.node_handle();
    const auto g = gamma.node_handle();
    const auto b = beta.node_handle();
    std::vector<typename Variable<T>::NodePtr> parents;
    if (x->requires_grad) parents.push_back(x);
    if (g->requires_grad) parents.push_back(g);
    if (b->requires_grad) parents.push_back(b);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [x, g, b, epsilon](const Tensor<T>& gradient) {
            const auto features = x->data.shape().back();
            std::vector<std::size_t> outer_shape(
                x->data.shape().begin(), x->data.shape().end() - 1
            );
            const auto rows = checked_product(outer_shape);
            Tensor<T> grad_x(x->data.shape());
            Tensor<T> grad_gamma(g->data.shape());
            Tensor<T> grad_beta(b->data.shape());
            grad_x.fill(T{0});
            grad_gamma.fill(T{0});
            grad_beta.fill(T{0});

            std::vector<T> normalized(features);
            std::vector<T> grad_normalized(features);
            for (std::size_t row = 0; row < rows; ++row) {
                const auto outer_index = unravel_index(row, outer_shape);
                std::vector<std::size_t> index = outer_index;
                index.push_back(0);

                T row_scale = T{0};
                for (std::size_t col = 0; col < features; ++col) {
                    index.back() = col;
                    const T value = x->data.at(index);
                    if (!std::isfinite(value)) {
                        row_scale = std::numeric_limits<T>::quiet_NaN();
                        break;
                    }
                    row_scale = std::max(row_scale, std::abs(value));
                }

                T mean_scaled = T{0};
                T sum_squares = T{0};
                if (row_scale != T{0} && std::isfinite(row_scale)) {
                    for (std::size_t col = 0; col < features; ++col) {
                        index.back() = col;
                        const T value = x->data.at(index) / row_scale;
                        const T count = static_cast<T>(col + 1);
                        const T delta = value - mean_scaled;
                        mean_scaled += delta / count;
                        sum_squares += delta * (value - mean_scaled);
                    }
                } else if (!std::isfinite(row_scale)) {
                    mean_scaled = std::numeric_limits<T>::quiet_NaN();
                }
                const T scaled_variance =
                    sum_squares / static_cast<T>(features);
                const T inverse_std = scaled_inverse_standard_deviation(
                    row_scale, scaled_variance, epsilon
                );

                T sum_gradient = T{0};
                T sum_gradient_normalized = T{0};
                for (std::size_t col = 0; col < features; ++col) {
                    index.back() = col;
                    const T scaled_value = row_scale == T{0}
                        ? T{0} : x->data.at(index) / row_scale;
                    normalized[col] = scaled_normalization_value(
                        scaled_value - mean_scaled, row_scale,
                        scaled_variance, epsilon
                    );
                    const T upstream = gradient.at(index);
                    grad_normalized[col] = upstream * g->data.at({col});
                    sum_gradient += grad_normalized[col];
                    sum_gradient_normalized +=
                        grad_normalized[col] * normalized[col];
                    grad_gamma.at({col}) += upstream * normalized[col];
                    grad_beta.at({col}) += upstream;
                }

                for (std::size_t col = 0; col < features; ++col) {
                    index.back() = col;
                    const T count = static_cast<T>(features);
                    grad_x.at(index) = inverse_std / count *
                        (count * grad_normalized[col] - sum_gradient -
                         normalized[col] * sum_gradient_normalized);
                }
            }

            if (x->requires_grad)
                autograd_detail::accumulate(x->grad, grad_x);
            if (g->requires_grad)
                autograd_detail::accumulate(g->grad, grad_gamma);
            if (b->requires_grad)
                autograd_detail::accumulate(b->grad, grad_beta);
        }
    );
}

template<typename T>
Variable<T> rms_norm(
    const Variable<T>& input,
    const Variable<T>& gamma,
    T epsilon = static_cast<T>(1e-6)
) {
    const auto output = rcc::rms_norm(input.data(), gamma.data(), epsilon);
    const auto x = input.node_handle();
    const auto g = gamma.node_handle();
    std::vector<typename Variable<T>::NodePtr> parents;
    if (x->requires_grad) parents.push_back(x);
    if (g->requires_grad) parents.push_back(g);
    if (parents.empty()) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, std::move(parents),
        [x, g, epsilon](const Tensor<T>& gradient) {
            const auto features = x->data.shape().back();
            std::vector<std::size_t> outer_shape(
                x->data.shape().begin(), x->data.shape().end() - 1
            );
            const auto rows = checked_product(outer_shape);
            Tensor<T> grad_x(x->data.shape());
            Tensor<T> grad_gamma(g->data.shape());
            grad_x.fill(T{0});
            grad_gamma.fill(T{0});

            for (std::size_t row = 0; row < rows; ++row) {
                const auto outer_index = unravel_index(row, outer_shape);
                std::vector<std::size_t> index = outer_index;
                index.push_back(0);

                T row_scale = T{0};
                for (std::size_t col = 0; col < features; ++col) {
                    index.back() = col;
                    const T value = x->data.at(index);
                    if (!std::isfinite(value)) {
                        row_scale = std::numeric_limits<T>::quiet_NaN();
                        break;
                    }
                    row_scale = std::max(row_scale, std::abs(value));
                }
                T square_sum = T{0};
                if (row_scale != T{0} && std::isfinite(row_scale)) {
                    for (std::size_t col = 0; col < features; ++col) {
                        index.back() = col;
                        const T scaled = x->data.at(index) / row_scale;
                        square_sum += scaled * scaled;
                    }
                }
                const T scaled_mean_square =
                    square_sum / static_cast<T>(features);
                const T inverse_rms = scaled_inverse_standard_deviation(
                    row_scale, scaled_mean_square, epsilon
                );
                const T inverse_scaled_rms = inverse_rms * row_scale;

                T projection_scaled = T{0};
                for (std::size_t col = 0; col < features; ++col) {
                    index.back() = col;
                    const T scaled = row_scale == T{0}
                        ? T{0} : x->data.at(index) / row_scale;
                    const T upstream = gradient.at(index);
                    projection_scaled +=
                        upstream * g->data.at({col}) * scaled;
                    grad_gamma.at({col}) += upstream *
                        scaled_normalization_value(
                            scaled, row_scale, scaled_mean_square, epsilon
                        );
                }

                const T correction_scaled = projection_scaled *
                    inverse_scaled_rms * inverse_scaled_rms * inverse_rms /
                    static_cast<T>(features);
                for (std::size_t col = 0; col < features; ++col) {
                    index.back() = col;
                    const T scaled = row_scale == T{0}
                        ? T{0} : x->data.at(index) / row_scale;
                    grad_x.at(index) =
                        gradient.at(index) * g->data.at({col}) * inverse_rms -
                        scaled * correction_scaled;
                }
            }

            if (x->requires_grad)
                autograd_detail::accumulate(x->grad, grad_x);
            if (g->requires_grad)
                autograd_detail::accumulate(g->grad, grad_gamma);
        }
    );
}

template<typename T>
Variable<T> gelu(const Variable<T>& input) {
    const auto output = rcc::gelu(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            constexpr double inverse_sqrt_two =
                0.707106781186547524400844362104849039;
            constexpr double inverse_sqrt_two_pi =
                0.398942280401432677939946059934381868;
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                const T x = parent->data.at(index);
                const T cdf = T{0.5} * (
                    T{1} + static_cast<T>(std::erf(
                        static_cast<double>(x) * inverse_sqrt_two
                    ))
                );
                const T density = static_cast<T>(
                    std::exp(-0.5 * static_cast<double>(x) *
                             static_cast<double>(x)) *
                    inverse_sqrt_two_pi
                );
                const T derivative = cdf + x * density;
                contribution.at(index) = gradient.at(index) * derivative;
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> silu(const Variable<T>& input) {
    const auto output = rcc::silu(input.data());
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);

    return Variable<T>::from_operation(
        output, {parent},
        [parent](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t i = 0; i < contribution.size(); ++i) {
                const auto index = unravel_index(i, contribution.shape());
                const T x = parent->data.at(index);
                const T sigmoid_value =
                    T{1} / (T{1} + static_cast<T>(std::exp(-x)));
                const T derivative = sigmoid_value *
                    (T{1} + x * (T{1} - sigmoid_value));
                contribution.at(index) = gradient.at(index) * derivative;
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> softmax(
    const Variable<T>& input,
    std::ptrdiff_t axis = -1
) {
    const auto output = rcc::softmax(input.data(), axis);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const auto selected = normalize_reduction_axis(
        axis, parent->data.dimensions()
    );
    auto slice_shape = parent->data.shape();
    slice_shape.erase(
        slice_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );

    return Variable<T>::from_operation(
        output, {parent},
        [parent, output, selected, slice_shape](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t slice = 0; slice < checked_product(slice_shape); ++slice) {
                const auto slice_index = unravel_index(slice, slice_shape);
                std::vector<std::size_t> index;
                index.reserve(parent->data.dimensions());
                for (std::size_t d = 0, s = 0;
                     d < parent->data.dimensions(); ++d) {
                    if (d == selected) index.push_back(0);
                    else index.push_back(slice_index[s++]);
                }

                bool has_positive_infinity = false;
                bool has_nan = false;
                for (std::size_t k = 0;
                     k < parent->data.shape()[selected]; ++k) {
                    index[selected] = k;
                    const T value = parent->data.at(index);
                    has_positive_infinity = has_positive_infinity ||
                        value == std::numeric_limits<T>::infinity();
                    has_nan = has_nan || std::isnan(value);
                }
                if (has_positive_infinity && !has_nan) {
                    for (std::size_t k = 0;
                         k < parent->data.shape()[selected]; ++k) {
                        index[selected] = k;
                        contribution.at(index) = T{0};
                    }
                    continue;
                }

                T dot = T{0};
                for (std::size_t k = 0; k < parent->data.shape()[selected]; ++k) {
                    index[selected] = k;
                    dot += gradient.at(index) * output.at(index);
                }
                for (std::size_t k = 0; k < parent->data.shape()[selected]; ++k) {
                    index[selected] = k;
                    contribution.at(index) =
                        output.at(index) * (gradient.at(index) - dot);
                }
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

template<typename T>
Variable<T> log_softmax(
    const Variable<T>& input,
    std::ptrdiff_t axis = -1
) {
    const auto output = rcc::log_softmax(input.data(), axis);
    const auto parent = input.node_handle();
    if (!parent->requires_grad) return Variable<T>(output, false);
    const auto selected = normalize_reduction_axis(
        axis, parent->data.dimensions()
    );
    auto slice_shape = parent->data.shape();
    slice_shape.erase(
        slice_shape.begin() + static_cast<std::ptrdiff_t>(selected)
    );

    return Variable<T>::from_operation(
        output, {parent},
        [parent, output, selected, slice_shape](const Tensor<T>& gradient) {
            Tensor<T> contribution(parent->data.shape());
            for (std::size_t slice = 0; slice < checked_product(slice_shape); ++slice) {
                const auto slice_index = unravel_index(slice, slice_shape);
                std::vector<std::size_t> index;
                index.reserve(parent->data.dimensions());
                for (std::size_t d = 0, s = 0;
                     d < parent->data.dimensions(); ++d) {
                    if (d == selected) index.push_back(0);
                    else index.push_back(slice_index[s++]);
                }

                bool has_positive_infinity = false;
                bool has_nan = false;
                for (std::size_t k = 0;
                     k < parent->data.shape()[selected]; ++k) {
                    index[selected] = k;
                    const T value = parent->data.at(index);
                    has_positive_infinity = has_positive_infinity ||
                        value == std::numeric_limits<T>::infinity();
                    has_nan = has_nan || std::isnan(value);
                }
                if (has_positive_infinity && !has_nan) {
                    for (std::size_t k = 0;
                         k < parent->data.shape()[selected]; ++k) {
                        index[selected] = k;
                        contribution.at(index) = T{0};
                    }
                    continue;
                }

                T gradient_sum = T{0};
                for (std::size_t k = 0; k < parent->data.shape()[selected]; ++k) {
                    index[selected] = k;
                    gradient_sum += gradient.at(index);
                }
                for (std::size_t k = 0; k < parent->data.shape()[selected]; ++k) {
                    index[selected] = k;
                    contribution.at(index) =
                        gradient.at(index) -
                        static_cast<T>(std::exp(output.at(index))) * gradient_sum;
                }
            }
            autograd_detail::accumulate(parent->grad, contribution);
        }
    );
}

} // namespace rcc
