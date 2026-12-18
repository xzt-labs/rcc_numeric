#pragma once

#include "optim.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace rcc {
namespace training {

template<typename T, class LossFunction, class Optimizer>
T train_step(
    LossFunction&& loss_function,
    std::vector<Variable<T>>& parameters,
    Optimizer& optimizer
) {
    if (parameters.empty())
        throw std::invalid_argument("train_step requiere parametros");

    for (auto& parameter : parameters)
        parameter.zero_grad();

    auto loss = std::forward<LossFunction>(loss_function)();
    if (loss.data().size() != 1)
        throw std::invalid_argument(
            "La funcion de perdida debe devolver un escalar"
        );

    const T value = loss.data().at({});
    loss.backward();
    optimizer.step();
    return value;
}

} // namespace training
} // namespace rcc
