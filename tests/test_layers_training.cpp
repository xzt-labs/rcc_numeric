#include "rcc/rcc.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    rcc::nn::Linear layer(2, 1, 7);

    rcc::Variable<double> input(
        rcc::Tensor<double>({2, 2}, {1, 2, 3, 4}), false
    );
    rcc::Variable<double> target(
        rcc::Tensor<double>({2, 1}, {1, 2}), false
    );

    const auto prediction = layer.forward(input);
    assert(prediction.data().shape() == std::vector<std::size_t>({2, 1}));

    auto parameters = layer.parameters();
    rcc::SGD<double> optimizer(parameters, 0.01);

    const auto loss_function = [&]() {
        const auto difference = rcc::subtract(layer.forward(input), target);
        return rcc::mean(rcc::multiply(difference, difference));
    };

    const double weight_before = layer.weight().data().at({0, 0});
    const double initial_loss = loss_function().data().at({});
    assert(std::isfinite(initial_loss));

    const double first_step =
        rcc::training::train_step(loss_function, parameters, optimizer);

    assert(std::isfinite(first_step));
    assert(layer.weight().grad().shape() ==
           std::vector<std::size_t>({2, 1}));
    assert(layer.bias().grad().shape() == std::vector<std::size_t>({1}));

    for (int step = 0; step < 19; ++step)
        assert(std::isfinite(
            rcc::training::train_step(loss_function, parameters, optimizer)
        ));

    const double weight_after = layer.weight().data().at({0, 0});
    assert(weight_after != weight_before);
}
