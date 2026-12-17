#include "rcc/losses.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    Variable<float> prediction(
        Tensor<float>({2}, {1.0f, 2.0f}), true
    );
    auto mse = mse_loss(prediction, Tensor<float>({2}, {0.0f, 0.0f}));
    assert(std::abs(mse.data().at({}) - 2.5f) < 1e-6f);
    mse.backward();
    assert(std::abs(prediction.grad().at({0}) - 1.0f) < 1e-6f);
    assert(std::abs(prediction.grad().at({1}) - 2.0f) < 1e-6f);

    const float log_three = std::log(3.0f);
    Variable<float> binary_logits(
        Tensor<float>({2}, {0.0f, log_three}), true
    );
    auto bce = binary_cross_entropy_with_logits(
        binary_logits, Tensor<float>({2}, {0.0f, 1.0f})
    );
    const float expected_bce =
        (std::log(2.0f) + std::log(4.0f / 3.0f)) / 2.0f;
    assert(std::abs(bce.data().at({}) - expected_bce) < 1e-6f);
    bce.backward();
    assert(std::abs(binary_logits.grad().at({0}) - 0.25f) < 1e-6f);
    assert(std::abs(binary_logits.grad().at({1}) + 0.125f) < 1e-6f);

    Variable<float> multiclass_logits(
        Tensor<float>({2, 3}, {2.0f, 0.0f, 1.0f, 0.0f, 2.0f, 1.0f}),
        true
    );
    auto ce = cross_entropy(multiclass_logits, {0, 1});
    assert(ce.data().at({}) > 0.0f);
    ce.backward();
    for (std::size_t row = 0; row < 2; ++row) {
        float row_gradient_sum = 0.0f;
        for (std::size_t col = 0; col < 3; ++col)
            row_gradient_sum += multiclass_logits.grad().at({row, col});
        assert(std::abs(row_gradient_sum) < 1e-6f);
    }
    assert(multiclass_logits.grad().at({0, 0}) < 0.0f);
    assert(multiclass_logits.grad().at({1, 1}) < 0.0f);

    bool rejected = false;
    try {
        (void)binary_cross_entropy_with_logits(
            binary_logits, Tensor<float>({1}, {1.0f})
        );
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        (void)binary_cross_entropy_with_logits(
            binary_logits, Tensor<float>({2}, {-0.1f, 1.0f})
        );
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        (void)cross_entropy(multiclass_logits, {0});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        (void)cross_entropy(multiclass_logits, {0, 3});
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    assert(rejected);


    rejected = false;
    try {
        (void)binary_cross_entropy_with_logits(
            binary_logits,
            Tensor<float>({2}, {0.0f, std::numeric_limits<float>::quiet_NaN()})
        );
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        (void)binary_cross_entropy_with_logits(
            Variable<float>(Tensor<float>({1}, {
                std::numeric_limits<float>::infinity()
            }), true),
            Tensor<float>({1}, {1.0f})
        );
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        (void)cross_entropy(
            Variable<float>(Tensor<float>({1, 2}, {
                0.0f, std::numeric_limits<float>::quiet_NaN()
            }), true),
            {0}
        );
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    std::cout << "MSE Y GRADIENTES: OK\n";
    std::cout << "BCE WITH LOGITS Y GRADIENTES: OK\n";
    std::cout << "CROSS ENTROPY Y GRADIENTES: OK\n";
    std::cout << "VALIDACION DE ENTRADAS: OK\n";
    std::cout << "TODAS LAS PRUEBAS LOSSES: OK\n";
}
