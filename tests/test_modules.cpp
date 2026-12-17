#include "rcc/modules.hpp"
#include "rcc/losses.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    Linear<float> linear(2, 1, 7);
    auto linear_parameters = linear.parameters();
    linear_parameters[0].mutable_data().at({0, 0}) = 2.0f;
    linear_parameters[0].mutable_data().at({1, 0}) = 3.0f;
    linear_parameters[1].mutable_data().at({0}) = 1.0f;

    Variable<float> input(
        Tensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}), true
    );
    auto output = linear.forward(input);
    assert(output.data().shape() == std::vector<std::size_t>({2, 1}));
    assert(output.data().at({0, 0}) == 9.0f);
    assert(output.data().at({1, 0}) == 19.0f);
    sum(output).backward();
    assert(input.grad().at({0, 0}) == 2.0f);
    assert(input.grad().at({0, 1}) == 3.0f);
    assert(linear_parameters[0].grad().at({0, 0}) == 4.0f);
    assert(linear_parameters[0].grad().at({1, 0}) == 6.0f);
    assert(linear_parameters[1].grad().at({0}) == 2.0f);

    auto tensor_output = linear.forward(
        Tensor<float>({1, 2}, {2.0f, 2.0f})
    );
    assert(tensor_output.at({0, 0}) == 11.0f);

    // Linear must accept non-contiguous views and preserve input gradients.
    Tensor<float> noncontiguous_source({2, 2}, {1, 2, 3, 4});
    Variable<float> noncontiguous_input(noncontiguous_source.transpose(), true);
    auto noncontiguous_output = linear.forward(noncontiguous_input);
    assert(noncontiguous_output.data().at({0, 0}) == 12.0f);
    assert(noncontiguous_output.data().at({1, 0}) == 17.0f);
    sum(noncontiguous_output).backward();
    assert(noncontiguous_input.grad().at({0, 0}) == 2.0f);
    assert(noncontiguous_input.grad().at({0, 1}) == 3.0f);
    const auto noncontiguous_tensor_output =
        linear.forward(noncontiguous_source.transpose());
    assert(noncontiguous_tensor_output.at({0, 0}) == 12.0f);
    assert(noncontiguous_tensor_output.at({1, 0}) == 17.0f);

    // Linear accepts multiple leading batch dimensions.
    Linear<float> linear_batched(2, 1, 9);
    auto batched_linear_parameters = linear_batched.parameters();
    batched_linear_parameters[0].mutable_data().at({0, 0}) = 2.0f;
    batched_linear_parameters[0].mutable_data().at({1, 0}) = 3.0f;
    batched_linear_parameters[1].mutable_data().at({0}) = 1.0f;
    Variable<float> batched_input(
        Tensor<float>({2, 2, 2}, {
            1, 2, 3, 4,
            5, 6, 7, 8
        }), true
    );
    auto batched_output = linear_batched.forward(batched_input);
    assert(batched_output.data().shape() ==
           std::vector<std::size_t>({2, 2, 1}));
    assert(batched_output.data().at({0, 0, 0}) == 9.0f);
    assert(batched_output.data().at({1, 1, 0}) == 39.0f);
    sum(batched_output).backward();
    assert(batched_linear_parameters[0].grad().at({0, 0}) == 16.0f);
    assert(batched_linear_parameters[0].grad().at({1, 0}) == 20.0f);
    assert(batched_linear_parameters[1].grad().at({0}) == 4.0f);

    Embedding<float> embedding(5, 2, 11);
    auto embedding_parameters = embedding.parameters();
    for (std::size_t token = 0; token < 5; ++token) {
        embedding_parameters[0].mutable_data().at({token, 0}) =
            static_cast<float>(token * 10);
        embedding_parameters[0].mutable_data().at({token, 1}) =
            static_cast<float>(token * 10 + 1);
    }

    Tensor<std::int64_t> token_indices(
        {2, 2}, {1, 1, 2, 3}
    );
    auto embedded = embedding.forward(token_indices);
    assert(embedded.data().shape() ==
           std::vector<std::size_t>({2, 2, 2}));
    assert(embedded.data().at({0, 0, 0}) == 10.0f);
    assert(embedded.data().at({0, 1, 1}) == 11.0f);
    assert(embedded.data().at({1, 0, 0}) == 20.0f);
    assert(embedded.data().at({1, 1, 1}) == 31.0f);

    sum(embedded).backward();
    assert(embedding_parameters[0].grad().at({0, 0}) == 0.0f);
    assert(embedding_parameters[0].grad().at({1, 0}) == 2.0f);
    assert(embedding_parameters[0].grad().at({1, 1}) == 2.0f);
    assert(embedding_parameters[0].grad().at({2, 0}) == 1.0f);
    assert(embedding_parameters[0].grad().at({3, 1}) == 1.0f);

    auto inference_embeddings = embedding.forward_tensor(token_indices);
    assert(inference_embeddings.shape() == embedded.data().shape());

    bool rejected = false;
    try {
        (void)embedding.forward(Tensor<std::int64_t>({2}, {1, 5}));
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    assert(rejected);

    // LoRA starts as a no-op and only adapter parameters train.
    LoRALinear<float> lora(2, 1, 1, 1.0f, 41);
    auto frozen_base = lora.base_parameters();
    frozen_base[0].mutable_data().at({0, 0}) = 2.0f;
    frozen_base[0].mutable_data().at({1, 0}) = 3.0f;
    frozen_base[1].mutable_data().at({0}) = 1.0f;
    auto adapter_parameters = lora.parameters();
    adapter_parameters[0].mutable_data().at({0, 0}) = 1.0f;
    adapter_parameters[0].mutable_data().at({1, 0}) = 1.0f;
    adapter_parameters[1].mutable_data().at({0, 0}) = 0.0f;

    Variable<float> lora_input(
        Tensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}), true
    );
    auto base_only = lora.forward(lora_input);
    assert(base_only.data().at({0, 0}) == 9.0f);
    assert(base_only.data().at({1, 0}) == 19.0f);

    adapter_parameters[1].mutable_data().at({0, 0}) = 0.5f;
    auto adapted_output = lora.forward(lora_input);
    assert(adapted_output.data().at({0, 0}) == 10.5f);
    assert(adapted_output.data().at({1, 0}) == 22.5f);
    const auto noncontiguous_lora_output = lora.forward(noncontiguous_input);
    assert(noncontiguous_lora_output.data().at({0, 0}) == 14.0f);
    assert(noncontiguous_lora_output.data().at({1, 0}) == 20.0f);
    const auto noncontiguous_lora_tensor_output =
        lora.forward_tensor(noncontiguous_source.transpose());
    assert(noncontiguous_lora_tensor_output.at({0, 0}) == 14.0f);
    assert(noncontiguous_lora_tensor_output.at({1, 0}) == 20.0f);
    sum(adapted_output).backward();
    assert(adapter_parameters.size() == 2);
    for (const auto& parameter : adapter_parameters) {
        assert(parameter.requires_grad());
        for (std::size_t i = 0; i < parameter.grad().size(); ++i) {
            const auto index = unravel_index(i, parameter.grad().shape());
            assert(std::isfinite(parameter.grad().at(index)));
        }
    }
    for (const auto& parameter : frozen_base)
        assert(!parameter.requires_grad());

    // Attention rejects head dimensions incompatible with RoPE at construction.
    bool invalid_head_dimension = false;
    try { MultiHeadAttention<float> invalid_attention(6, 2, 19); }
    catch (const std::invalid_argument&) { invalid_head_dimension = true; }
    assert(invalid_head_dimension);

    // Multi-head attention inference and differentiable forward path.
    MultiHeadAttention<float> attention_module(4, 2, 21);
    Tensor<float> transformer_input(
        {1, 2, 4},
        {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f}
    );
    auto attention_tensor_output =
        attention_module.forward_tensor(transformer_input, {0, 1}, true);
    Variable<float> attention_variable_input(transformer_input, true);
    auto attention_variable_output =
        attention_module.forward(attention_variable_input, {0, 1}, true);
    assert(attention_tensor_output.shape() ==
           std::vector<std::size_t>({1, 2, 4}));
    for (std::size_t i = 0; i < attention_tensor_output.size(); ++i) {
        const auto index = unravel_index(i, attention_tensor_output.shape());
        assert(std::abs(
            attention_tensor_output.at(index) -
            attention_variable_output.data().at(index)
        ) < 1e-5f);
    }

    // Integrated Transformer block backward pass.
    TransformerBlock<float> transformer_block(4, 8, 2, 31);
    Variable<float> block_input(transformer_input, true);
    auto block_output = transformer_block.forward(block_input, {0, 1}, true);
    assert(block_output.data().shape() == transformer_input.shape());
    sum(block_output).backward();
    for (std::size_t i = 0; i < block_input.grad().size(); ++i) {
        const auto index = unravel_index(i, block_input.grad().shape());
        assert(std::isfinite(block_input.grad().at(index)));
    }
    auto block_parameters = transformer_block.parameters();
    assert(!block_parameters.empty());
    for (const auto& parameter : block_parameters) {
        assert(parameter.requires_grad());
        for (std::size_t i = 0; i < parameter.grad().size(); ++i) {
            const auto index = unravel_index(i, parameter.grad().shape());
            assert(std::isfinite(parameter.grad().at(index)));
        }
    }

    // Tiny decoder: inference, greedy generation and training graph.
    DecoderModel<float> decoder(12, 4, 1, 2, 8, 51);
    Tensor<std::int64_t> prompt_tokens({1, 2}, {1, 2});
    auto decoder_logits = decoder.forward_tensor(prompt_tokens);
    assert(decoder_logits.shape() ==
           std::vector<std::size_t>({1, 2, 12}));
    for (std::size_t i = 0; i < decoder_logits.size(); ++i) {
        const auto index = unravel_index(i, decoder_logits.shape());
        assert(std::isfinite(decoder_logits.at(index)));
    }

    const auto generated = decoder.generate_greedy({1, 2}, 3);
    assert(generated.size() == 5);
    for (const auto token : generated)
        assert(token >= 0 && token < 12);
    assert(decoder.generate_greedy({1, 2}, 0) ==
           std::vector<std::int64_t>({1, 2}));
    SamplingConfig<float> deterministic_sampling;
    deterministic_sampling.top_k = 1;
    assert(decoder.generate({1, 2}, 3, deterministic_sampling, 77) ==
           generated);

    // Incremental KV-cache decoding must match full-context greedy decoding.
    std::vector<std::int64_t> reference_generated{1, 2};
    for (int step = 0; step < 3; ++step) {
        Tensor<std::int64_t> reference_tokens(
            {1, reference_generated.size()}, reference_generated
        );
        const auto reference_logits = decoder.forward_tensor(reference_tokens);
        const auto sequence = reference_generated.size();
        std::size_t best_token = 0;
        float best_logit = reference_logits.at({0, sequence - 1, 0});
        for (std::size_t token = 1; token < 12; ++token) {
            const float candidate =
                reference_logits.at({0, sequence - 1, token});
            if (candidate > best_logit) {
                best_logit = candidate;
                best_token = token;
            }
        }
        reference_generated.push_back(static_cast<std::int64_t>(best_token));
    }
    assert(generated == reference_generated);

    auto trainable_logits = decoder.forward(prompt_tokens);
    auto flattened_logits = reshape(trainable_logits, {2, 12});
    auto decoder_loss = cross_entropy(flattened_logits, {3, 4});
    decoder_loss.backward();
    auto decoder_parameters = decoder.parameters();
    assert(!decoder_parameters.empty());
    for (const auto& parameter : decoder_parameters) {
        for (std::size_t i = 0; i < parameter.grad().size(); ++i) {
            const auto index = unravel_index(i, parameter.grad().shape());
            assert(std::isfinite(parameter.grad().at(index)));
        }
    }

    std::cout << "LINEAR FORWARD Y BACKWARD: OK\n";
    std::cout << "EMBEDDING Y GRADIENTOS REPETIDOS: OK\n";
    std::cout << "VALIDACION DE INDICES: OK\n";
    std::cout << "TODAS LAS PRUEBAS MODULES: OK\n";
}
