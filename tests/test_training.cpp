#include "rcc/losses.hpp"
#include "rcc/modules.hpp"
#include "rcc/optim.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace rcc;

    // End-to-end training of y = 2x + 1 with a linear layer.
    Variable<float> inputs(
        Tensor<float>({4, 1}, {-1.0f, 0.0f, 1.0f, 2.0f}), false
    );
    Tensor<float> targets({4, 1}, {-1.0f, 1.0f, 3.0f, 5.0f});
    Variable<float> weight(Tensor<float>({1, 1}, {0.0f}), true);
    Variable<float> bias(Tensor<float>({1}, {0.0f}), true);

    Adam<float> optimizer({weight, bias}, 0.05f);
    float initial_loss = 0.0f;
    float final_loss = 0.0f;

    for (int step = 0; step < 250; ++step) {
        auto prediction = add(matmul(inputs, weight), bias);
        auto loss = mse_loss(prediction, targets);
        if (step == 0) initial_loss = loss.data().at({});
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
        if (step == 249) {
            auto final_prediction = add(matmul(inputs, weight), bias);
            final_loss = mse_loss(final_prediction, targets).data().at({});
        }
    }

    assert(final_loss < initial_loss * 1e-3f);
    assert(std::abs(weight.data().at({0, 0}) - 2.0f) < 0.03f);
    assert(std::abs(bias.data().at({0}) - 1.0f) < 0.03f);

    // Train a tiny causal decoder on a fixed next-token batch.
    DecoderModel<float> tiny_decoder(8, 4, 1, 2, 8, 71);
    Tensor<std::int64_t> decoder_tokens({1, 3}, {1, 2, 3});
    const std::vector<std::size_t> decoder_targets{2, 3, 4};
    Adam<float> decoder_optimizer(tiny_decoder.parameters(), 0.01f);

    auto decoder_loss_value = [&]() {
        auto logits = tiny_decoder.forward(decoder_tokens);
        auto flat_logits = reshape(logits, {3, 8});
        return cross_entropy(flat_logits, decoder_targets).data().at({});
    };

    // Fine-tune a frozen Linear base through trainable LoRA adapters.
    LoRALinear<float> lora_layer(2, 1, 2, 2.0f, 81);
    const auto frozen_weights = lora_layer.base_parameters();
    const float frozen_weight_00 = frozen_weights[0].data().at({0, 0});
    const float frozen_weight_10 = frozen_weights[0].data().at({1, 0});
    const float frozen_bias = frozen_weights[1].data().at({0});
    Variable<float> lora_inputs(
        Tensor<float>({4, 2}, {-1, 0, 0, 1, 1, 0, 0, -1}), false
    );
    Tensor<float> lora_targets({4, 1}, {2, -1, 1, -2});
    Adam<float> lora_optimizer(lora_layer.parameters(), 0.03f);
    auto lora_loss_value = [&]() {
        return mse_loss(
            lora_layer.forward(lora_inputs), lora_targets
        ).data().at({});
    };
    const float lora_initial_loss = lora_loss_value();
    for (int step = 0; step < 120; ++step) {
        auto loss = mse_loss(
            lora_layer.forward(lora_inputs), lora_targets
        );
        loss.backward();
        lora_optimizer.step();
        lora_optimizer.zero_grad();
    }
    const float lora_final_loss = lora_loss_value();
    assert(lora_final_loss < lora_initial_loss);
    assert(frozen_weights[0].data().at({0, 0}) == frozen_weight_00);
    assert(frozen_weights[0].data().at({1, 0}) == frozen_weight_10);
    assert(frozen_weights[1].data().at({0}) == frozen_bias);

    const float decoder_initial_loss = decoder_loss_value();
    for (int step = 0; step < 60; ++step) {
        auto logits = tiny_decoder.forward(decoder_tokens);
        auto flat_logits = reshape(logits, {3, 8});
        auto loss = cross_entropy(flat_logits, decoder_targets);
        loss.backward();
        decoder_optimizer.step();
        decoder_optimizer.zero_grad();
    }
    const float decoder_final_loss = decoder_loss_value();
    assert(std::isfinite(decoder_initial_loss));
    assert(std::isfinite(decoder_final_loss));
    assert(decoder_final_loss < decoder_initial_loss);

    std::cout << "ENTRENAMIENTO DECODER: OK\n";
    std::cout << "PERDIDA DECODER INICIAL: " << decoder_initial_loss << "\n";
    std::cout << "PERDIDA DECODER FINAL: " << decoder_final_loss << "\n";

    std::cout << "ENTRENAMIENTO END-TO-END: OK\n";
    std::cout << "PERDIDA INICIAL: " << initial_loss << "\n";
    std::cout << "PERDIDA FINAL: " << final_loss << "\n";
    std::cout << "PESOS APRENDIDOS: OK\n";
    std::cout << "TODAS LAS PRUEBAS TRAINING: OK\n";
}
