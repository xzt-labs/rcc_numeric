#pragma once

#include "autograd.hpp"
#include "runtime.hpp"
#include "sampling.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rcc {

template<typename T>
class Linear {
    static_assert(std::is_floating_point_v<T>,
                  "Linear requiere float o double");

    std::size_t input_features_;
    std::size_t output_features_;
    Variable<T> weight_;
    Variable<T> bias_;

public:
    Linear(
        std::size_t input_features,
        std::size_t output_features,
        std::uint64_t seed = 0
    )
        : input_features_(input_features),
          output_features_(output_features),
          weight_(
              Tensor<T>({input_features, output_features}), true
          ),
          bias_(Tensor<T>({output_features}), true) {
        if (input_features_ == 0 || output_features_ == 0)
            throw std::invalid_argument("Linear requiere dimensiones positivas");

        const T limit = static_cast<T>(
            std::sqrt(6.0 / static_cast<double>(
                input_features_ + output_features_
            ))
        );
        std::mt19937_64 generator(seed);
        std::uniform_real_distribution<T> distribution(-limit, limit);
        for (std::size_t i = 0; i < weight_.mutable_data().size(); ++i) {
            const auto index = unravel_index(i, weight_.data().shape());
            weight_.mutable_data().at(index) = distribution(generator);
        }
        bias_.mutable_data().fill(T{0});
    }

    Variable<T> forward(const Variable<T>& input) const {
        if (input.data().dimensions() < 2 ||
            input.data().shape().back() != input_features_)
            throw std::invalid_argument(
                "Linear requiere rank >= 2 y la ultima dimension configurada"
            );

        auto contiguous_input = rcc::contiguous(input);
        std::vector<std::size_t> batch_shape(
            contiguous_input.data().shape().begin(),
            contiguous_input.data().shape().end() - 1
        );
        const auto rows = checked_product(batch_shape);
        auto flattened = rcc::reshape(
            contiguous_input, {rows, input_features_}
        );
        auto projected = add(matmul(flattened, weight_), bias_);

        auto output_shape = input.data().shape();
        output_shape.back() = output_features_;
        return rcc::reshape(projected, output_shape);
    }

    Tensor<T> forward(const Tensor<T>& input) const {
        if (input.dimensions() < 2 || input.shape().back() != input_features_)
            throw std::invalid_argument(
                "Linear requiere rank >= 2 y la ultima dimension configurada"
            );

        const auto contiguous_input = input.contiguous();
        std::vector<std::size_t> batch_shape(
            contiguous_input.shape().begin(),
            contiguous_input.shape().end() - 1
        );
        const auto rows = checked_product(batch_shape);
        const auto flat = contiguous_input.reshape({
            static_cast<std::ptrdiff_t>(rows),
            static_cast<std::ptrdiff_t>(input_features_)
        });
        const auto projected =
            rcc::add(rcc::matmul(flat, weight_.data()), bias_.data());

        auto output_shape = input.shape();
        output_shape.back() = output_features_;
        std::vector<std::ptrdiff_t> requested;
        requested.reserve(output_shape.size());
        for (const auto dimension : output_shape)
            requested.push_back(static_cast<std::ptrdiff_t>(dimension));
        return projected.reshape(requested);
    }

    std::vector<Variable<T>> parameters() const {
        return {weight_, bias_};
    }

    const Variable<T>& weight() const { return weight_; }
    const Variable<T>& bias() const { return bias_; }
    void freeze() {
        weight_.set_requires_grad(false);
        bias_.set_requires_grad(false);
    }
    void unfreeze() {
        weight_.set_requires_grad(true);
        bias_.set_requires_grad(true);
    }
    std::size_t input_features() const { return input_features_; }
    std::size_t output_features() const { return output_features_; }
};

template<typename T>
class LoRALinear {
    Linear<T> base_;
    Variable<T> adapter_a_;
    Variable<T> adapter_b_;
    std::size_t input_features_;
    std::size_t output_features_;
    std::size_t rank_;
    T alpha_;

public:
    LoRALinear(
        std::size_t input_features,
        std::size_t output_features,
        std::size_t rank,
        T alpha = static_cast<T>(1),
        std::uint64_t seed = 0
    )
        : base_(input_features, output_features, seed),
          adapter_a_(Tensor<T>({input_features, rank}), true),
          adapter_b_(Tensor<T>({rank, output_features}), true),
          input_features_(input_features),
          output_features_(output_features),
          rank_(rank),
          alpha_(alpha) {
        if (input_features_ == 0 || output_features_ == 0 || rank_ == 0 ||
            !(alpha_ > T{0}) || !std::isfinite(alpha_))
            throw std::invalid_argument("LoRALinear requiere dimensiones y alpha validos");

        base_.freeze();
        const T limit = static_cast<T>(
            1.0 / std::sqrt(static_cast<double>(input_features_))
        );
        std::mt19937_64 generator(seed + 101);
        std::uniform_real_distribution<T> distribution(-limit, limit);
        for (std::size_t i = 0; i < adapter_a_.data().size(); ++i) {
            const auto index = unravel_index(i, adapter_a_.data().shape());
            adapter_a_.mutable_data().at(index) = distribution(generator);
        }
        adapter_b_.mutable_data().fill(T{0});
    }

    Variable<T> forward(const Variable<T>& input) const {
        if (input.data().dimensions() < 2 ||
            input.data().shape().back() != input_features_)
            throw std::invalid_argument("LoRALinear input incompatible");

        auto base_output = base_.forward(input);
        auto contiguous_input = rcc::contiguous(input);
        std::vector<std::size_t> batch_shape(
            contiguous_input.data().shape().begin(),
            contiguous_input.data().shape().end() - 1
        );
        const auto rows = checked_product(batch_shape);
        auto flattened = rcc::reshape(
            contiguous_input, {rows, input_features_}
        );
        auto low_rank = rcc::matmul(
            rcc::matmul(flattened, adapter_a_), adapter_b_
        );
        auto output_shape = input.data().shape();
        output_shape.back() = output_features_;
        auto adapted = rcc::reshape(low_rank, output_shape);
        auto scaled = rcc::multiply(
            adapted, alpha_ / static_cast<T>(rank_)
        );
        return rcc::add(base_output, scaled);
    }

    Tensor<T> forward_tensor(const Tensor<T>& input) const {
        if (input.dimensions() < 2 || input.shape().back() != input_features_)
            throw std::invalid_argument("LoRALinear input incompatible");

        auto base_output = base_.forward(input);
        const auto contiguous_input = input.contiguous();
        std::vector<std::size_t> batch_shape(
            contiguous_input.shape().begin(),
            contiguous_input.shape().end() - 1
        );
        const auto rows = checked_product(batch_shape);
        const auto flattened = contiguous_input.reshape({
            static_cast<std::ptrdiff_t>(rows),
            static_cast<std::ptrdiff_t>(input_features_)
        });
        const auto low_rank = rcc::matmul(
            rcc::matmul(flattened, adapter_a_.data()), adapter_b_.data()
        );
        auto output_shape = input.shape();
        output_shape.back() = output_features_;
        std::vector<std::ptrdiff_t> requested;
        for (const auto dimension : output_shape)
            requested.push_back(static_cast<std::ptrdiff_t>(dimension));
        const auto adapted = low_rank.reshape(requested);
        return rcc::add(
            base_output,
            rcc::multiply(adapted, alpha_ / static_cast<T>(rank_))
        );
    }

    std::vector<Variable<T>> parameters() const {
        return {adapter_a_, adapter_b_};
    }

    std::vector<Variable<T>> base_parameters() const {
        return base_.parameters();
    }

    const Variable<T>& adapter_a() const { return adapter_a_; }
    const Variable<T>& adapter_b() const { return adapter_b_; }
    std::size_t rank() const { return rank_; }
};

template<typename T>
class Embedding {
    static_assert(std::is_floating_point_v<T>,
                  "Embedding requiere float o double");

    std::size_t vocabulary_size_;
    std::size_t embedding_dimension_;
    Variable<T> weight_;

public:
    Embedding(
        std::size_t vocabulary_size,
        std::size_t embedding_dimension,
        std::uint64_t seed = 0
    )
        : vocabulary_size_(vocabulary_size),
          embedding_dimension_(embedding_dimension),
          weight_(
              Tensor<T>({vocabulary_size, embedding_dimension}), true
          ) {
        if (vocabulary_size_ == 0 || embedding_dimension_ == 0)
            throw std::invalid_argument(
                "Embedding requiere dimensiones positivas"
            );

        const T limit = static_cast<T>(
            1.0 / std::sqrt(static_cast<double>(embedding_dimension_))
        );
        std::mt19937_64 generator(seed);
        std::uniform_real_distribution<T> distribution(-limit, limit);
        for (std::size_t i = 0; i < weight_.mutable_data().size(); ++i) {
            const auto index = unravel_index(i, weight_.data().shape());
            weight_.mutable_data().at(index) = distribution(generator);
        }
    }

    Variable<T> forward(const Tensor<std::int64_t>& indices) const {
        std::vector<std::size_t> output_shape = indices.shape();
        output_shape.push_back(embedding_dimension_);

        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto index = unravel_index(i, indices.shape());
            const auto token = indices.at(index);
            if (token < 0 ||
                static_cast<std::uint64_t>(token) >= vocabulary_size_)
                throw std::out_of_range("Indice de embedding fuera del vocabulario");
        }

        Tensor<T> output(output_shape);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto index = unravel_index(i, indices.shape());
            const auto token = static_cast<std::size_t>(indices.at(index));
            for (std::size_t d = 0; d < embedding_dimension_; ++d) {
                auto output_index = index;
                output_index.push_back(d);
                output.at(output_index) = weight_.data().at({token, d});
            }
        }

        const auto parent = weight_.node_handle();
        return Variable<T>::from_operation(
            output, {parent},
            [parent, indices, embedding_dimension =
                 embedding_dimension_](const Tensor<T>& gradient) {
                Tensor<T> contribution(parent->data.shape());
                contribution.fill(T{0});
                for (std::size_t i = 0; i < indices.size(); ++i) {
                    const auto index = unravel_index(i, indices.shape());
                    const auto token =
                        static_cast<std::size_t>(indices.at(index));
                    for (std::size_t d = 0; d < embedding_dimension; ++d) {
                        auto output_index = index;
                        output_index.push_back(d);
                        contribution.at({token, d}) +=
                            gradient.at(output_index);
                    }
                }
                autograd_detail::accumulate(parent->grad, contribution);
            }
        );
    }

    Tensor<T> forward_tensor(const Tensor<std::int64_t>& indices) const {
        std::vector<std::size_t> output_shape = indices.shape();
        output_shape.push_back(embedding_dimension_);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto index = unravel_index(i, indices.shape());
            const auto token = indices.at(index);
            if (token < 0 ||
                static_cast<std::uint64_t>(token) >= vocabulary_size_)
                throw std::out_of_range("Indice de embedding fuera del vocabulario");
        }

        Tensor<T> output(output_shape);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto index = unravel_index(i, indices.shape());
            const auto token = static_cast<std::size_t>(indices.at(index));
            for (std::size_t d = 0; d < embedding_dimension_; ++d) {
                auto output_index = index;
                output_index.push_back(d);
                output.at(output_index) = weight_.data().at({token, d});
            }
        }
        return output;
    }

    std::vector<Variable<T>> parameters() const { return {weight_}; }
    const Variable<T>& weight() const { return weight_; }
    std::size_t vocabulary_size() const { return vocabulary_size_; }
    std::size_t embedding_dimension() const { return embedding_dimension_; }
};


template<typename T>
class LayerNorm {
    Variable<T> gamma_;
    Variable<T> beta_;
    T epsilon_;

public:
    explicit LayerNorm(
        std::size_t features,
        T epsilon = static_cast<T>(1e-5)
    )
        : gamma_(Tensor<T>({features}), true),
          beta_(Tensor<T>({features}), true),
          epsilon_(epsilon) {
        if (features == 0 || !(epsilon_ > T{0}) || !std::isfinite(epsilon_))
            throw std::invalid_argument("LayerNorm requiere features y epsilon validos");
        gamma_.mutable_data().fill(T{1});
        beta_.mutable_data().fill(T{0});
    }

    Variable<T> forward(const Variable<T>& input) const {
        return rcc::layer_norm(input, gamma_, beta_, epsilon_);
    }

    Tensor<T> forward_tensor(const Tensor<T>& input) const {
        return rcc::layer_norm(input, gamma_.data(), beta_.data(), epsilon_);
    }

    std::vector<Variable<T>> parameters() const {
        return {gamma_, beta_};
    }
};

template<typename T>
class MultiHeadAttention {
    std::size_t embedding_dimension_;
    std::size_t head_count_;
    std::size_t head_dimension_;
    Linear<T> query_projection_;
    Linear<T> key_projection_;
    Linear<T> value_projection_;
    Linear<T> output_projection_;

    static std::vector<std::size_t> positions_or_default(
        std::size_t sequence_length,
        std::vector<std::size_t> positions
    ) {
        if (positions.empty() && sequence_length != 0) {
            positions.resize(sequence_length);
            for (std::size_t i = 0; i < sequence_length; ++i)
                positions[i] = i;
        }
        if (positions.size() != sequence_length)
            throw std::invalid_argument("Posiciones incompatibles con la secuencia");
        return positions;
    }

public:
    MultiHeadAttention(
        std::size_t embedding_dimension,
        std::size_t head_count,
        std::uint64_t seed = 0
    )
        : embedding_dimension_(embedding_dimension),
          head_count_(head_count),
          head_dimension_(head_count == 0 ? 0 : embedding_dimension / head_count),
          query_projection_(embedding_dimension, embedding_dimension, seed + 1),
          key_projection_(embedding_dimension, embedding_dimension, seed + 2),
          value_projection_(embedding_dimension, embedding_dimension, seed + 3),
          output_projection_(embedding_dimension, embedding_dimension, seed + 4) {
        if (embedding_dimension_ == 0 || head_count_ == 0 ||
            embedding_dimension_ % head_count_ != 0)
            throw std::invalid_argument(
                "embedding_dimension debe ser divisible por head_count"
            );
        if (head_dimension_ == 0 || head_dimension_ % 2 != 0)
            throw std::invalid_argument(
                "Cada head debe tener una dimension par positiva para RoPE"
            );
    }

    Variable<T> forward(
        const Variable<T>& input,
        std::vector<std::size_t> positions = {},
        bool causal = true
    ) const {
        if (input.data().dimensions() != 3 ||
            input.data().shape()[2] != embedding_dimension_)
            throw std::invalid_argument(
                "MultiHeadAttention espera input (batch, sequence, embedding)"
            );
        const auto batch = input.data().shape()[0];
        const auto sequence = input.data().shape()[1];
        positions = positions_or_default(sequence, std::move(positions));

        const auto projected_query = query_projection_.forward(input);
        const auto projected_key = key_projection_.forward(input);
        const auto projected_value = value_projection_.forward(input);

        const std::vector<std::size_t> head_shape{
            batch, sequence, head_count_, head_dimension_
        };
        auto query = rcc::transpose(
            rcc::reshape(projected_query, head_shape),
            {0, 2, 1, 3}
        );
        auto key = rcc::transpose(
            rcc::reshape(projected_key, head_shape),
            {0, 2, 1, 3}
        );
        auto value = rcc::transpose(
            rcc::reshape(projected_value, head_shape),
            {0, 2, 1, 3}
        );

        query = rcc::apply_rope(query, positions);
        key = rcc::apply_rope(key, positions);
        auto attended = rcc::scaled_dot_product_attention(
            query, key, value, causal
        );
        auto merged = rcc::reshape(
            rcc::contiguous(rcc::transpose(attended, {0, 2, 1, 3})),
            {batch, sequence, embedding_dimension_}
        );
        return output_projection_.forward(merged);
    }

    Tensor<T> forward_tensor(
        const Tensor<T>& input,
        std::vector<std::size_t> positions = {},
        bool causal = true
    ) const {
        if (input.dimensions() != 3 ||
            input.shape()[2] != embedding_dimension_)
            throw std::invalid_argument(
                "MultiHeadAttention espera input (batch, sequence, embedding)"
            );
        const auto batch = input.shape()[0];
        const auto sequence = input.shape()[1];
        positions = positions_or_default(sequence, std::move(positions));

        const std::vector<std::ptrdiff_t> head_shape{
            static_cast<std::ptrdiff_t>(batch),
            static_cast<std::ptrdiff_t>(sequence),
            static_cast<std::ptrdiff_t>(head_count_),
            static_cast<std::ptrdiff_t>(head_dimension_)
        };
        const auto query = query_projection_.forward(input)
            .reshape(head_shape).transpose({0, 2, 1, 3});
        const auto key = key_projection_.forward(input)
            .reshape(head_shape).transpose({0, 2, 1, 3});
        const auto value = value_projection_.forward(input)
            .reshape(head_shape).transpose({0, 2, 1, 3});

        const auto rotated_query = rcc::apply_rope(query, positions);
        const auto rotated_key = rcc::apply_rope(key, positions);
        const auto attended = rcc::scaled_dot_product_attention(
            rotated_query, rotated_key, value, causal
        );
        std::vector<std::ptrdiff_t> output_shape{
            static_cast<std::ptrdiff_t>(batch),
            static_cast<std::ptrdiff_t>(sequence),
            static_cast<std::ptrdiff_t>(embedding_dimension_)
        };
        return output_projection_.forward(
            attended.transpose({0, 2, 1, 3}).contiguous().reshape(output_shape)
        );
    }

    Tensor<T> forward_step(
        const Tensor<T>& input,
        std::size_t position,
        KVCache<T>& cache
    ) const {
        if (input.dimensions() != 3 ||
            input.shape()[1] != 1 ||
            input.shape()[2] != embedding_dimension_)
            throw std::invalid_argument(
                "MultiHeadAttention forward_step espera (batch, 1, embedding)"
            );
        const auto batch = input.shape()[0];
        const std::vector<std::ptrdiff_t> head_shape{
            static_cast<std::ptrdiff_t>(batch),
            1,
            static_cast<std::ptrdiff_t>(head_count_),
            static_cast<std::ptrdiff_t>(head_dimension_)
        };

        const auto query = query_projection_.forward(input)
            .reshape(head_shape).transpose({0, 2, 1, 3});
        const auto key = key_projection_.forward(input)
            .reshape(head_shape).transpose({0, 2, 1, 3});
        const auto value = value_projection_.forward(input)
            .reshape(head_shape).transpose({0, 2, 1, 3});

        const auto rotated_query = rcc::apply_rope(query, {position});
        const auto rotated_key = rcc::apply_rope(key, {position});
        cache.append(rotated_key, value);
        const auto attended = rcc::scaled_dot_product_attention(
            rotated_query, cache.keys(), cache.values(), false
        );

        std::vector<std::ptrdiff_t> output_shape{
            static_cast<std::ptrdiff_t>(batch),
            1,
            static_cast<std::ptrdiff_t>(embedding_dimension_)
        };
        return output_projection_.forward(
            attended.transpose({0, 2, 1, 3}).contiguous().reshape(output_shape)
        );
    }

    std::vector<Variable<T>> parameters() const {
        auto result = query_projection_.parameters();
        const auto append = [&result](const std::vector<Variable<T>>& values) {
            result.insert(result.end(), values.begin(), values.end());
        };
        append(key_projection_.parameters());
        append(value_projection_.parameters());
        append(output_projection_.parameters());
        return result;
    }
};

template<typename T>
class TransformerBlock {
    std::size_t embedding_dimension_;
    LayerNorm<T> attention_norm_;
    MultiHeadAttention<T> attention_;
    LayerNorm<T> feedforward_norm_;
    Linear<T> feedforward_in_;
    Linear<T> feedforward_out_;

public:
    TransformerBlock(
        std::size_t embedding_dimension,
        std::size_t feedforward_dimension,
        std::size_t head_count,
        std::uint64_t seed = 0
    )
        : embedding_dimension_(embedding_dimension),
          attention_norm_(embedding_dimension),
          attention_(embedding_dimension, head_count, seed + 10),
          feedforward_norm_(embedding_dimension),
          feedforward_in_(embedding_dimension, feedforward_dimension, seed + 20),
          feedforward_out_(feedforward_dimension, embedding_dimension, seed + 30) {
        if (embedding_dimension_ == 0 || feedforward_dimension == 0)
            throw std::invalid_argument("TransformerBlock requiere dimensiones positivas");
    }

    Variable<T> forward(
        const Variable<T>& input,
        std::vector<std::size_t> positions = {},
        bool causal = true
    ) const {
        if (input.data().dimensions() != 3 ||
            input.data().shape()[2] != embedding_dimension_)
            throw std::invalid_argument(
                "TransformerBlock espera input (batch, sequence, embedding)"
            );

        auto normalized = attention_norm_.forward(input);
        auto attended = attention_.forward(
            normalized, std::move(positions), causal
        );
        auto residual = add(input, attended);

        auto feedforward_input = feedforward_norm_.forward(residual);
        auto hidden = gelu(feedforward_in_.forward(feedforward_input));
        auto feedforward_output = feedforward_out_.forward(hidden);
        return add(residual, feedforward_output);
    }

    Tensor<T> forward_tensor(
        const Tensor<T>& input,
        std::vector<std::size_t> positions = {},
        bool causal = true
    ) const {
        if (input.dimensions() != 3 ||
            input.shape()[2] != embedding_dimension_)
            throw std::invalid_argument(
                "TransformerBlock espera input (batch, sequence, embedding)"
            );
        auto normalized = attention_norm_.forward_tensor(input);
        auto attended = attention_.forward_tensor(
            normalized, std::move(positions), causal
        );
        auto residual = rcc::add(input, attended);
        auto feedforward_input = feedforward_norm_.forward_tensor(residual);
        auto hidden = rcc::gelu(feedforward_in_.forward(feedforward_input));
        auto feedforward_output = feedforward_out_.forward(hidden);
        return rcc::add(residual, feedforward_output);
    }

    Tensor<T> forward_step(
        const Tensor<T>& input,
        std::size_t position,
        KVCache<T>& cache
    ) const {
        if (input.dimensions() != 3 ||
            input.shape()[1] != 1 ||
            input.shape()[2] != embedding_dimension_)
            throw std::invalid_argument(
                "TransformerBlock forward_step espera (batch, 1, embedding)"
            );
        auto normalized = attention_norm_.forward_tensor(input);
        auto attended = attention_.forward_step(normalized, position, cache);
        auto residual = rcc::add(input, attended);
        auto feedforward_input = feedforward_norm_.forward_tensor(residual);
        auto hidden = rcc::gelu(feedforward_in_.forward(feedforward_input));
        auto feedforward_output = feedforward_out_.forward(hidden);
        return rcc::add(residual, feedforward_output);
    }

    std::vector<Variable<T>> parameters() const {
        auto result = attention_norm_.parameters();
        const auto append = [&result](const std::vector<Variable<T>>& values) {
            result.insert(result.end(), values.begin(), values.end());
        };
        append(attention_.parameters());
        append(feedforward_norm_.parameters());
        append(feedforward_in_.parameters());
        append(feedforward_out_.parameters());
        return result;
    }
};

template<typename T>
class DecoderModel {
    std::size_t vocabulary_size_;
    std::size_t embedding_dimension_;
    std::size_t head_count_;
    Embedding<T> token_embedding_;
    std::vector<TransformerBlock<T>> blocks_;
    Linear<T> language_model_head_;

    static std::vector<std::size_t> make_positions(std::size_t length) {
        std::vector<std::size_t> positions(length);
        for (std::size_t i = 0; i < length; ++i)
            positions[i] = i;
        return positions;
    }

public:
    DecoderModel(
        std::size_t vocabulary_size,
        std::size_t embedding_dimension,
        std::size_t layer_count,
        std::size_t head_count,
        std::size_t feedforward_dimension,
        std::uint64_t seed = 0
    )
        : vocabulary_size_(vocabulary_size),
          embedding_dimension_(embedding_dimension),
          head_count_(head_count),
          token_embedding_(vocabulary_size, embedding_dimension, seed + 1),
          language_model_head_(embedding_dimension, vocabulary_size, seed + 1000) {
        if (vocabulary_size_ == 0 || embedding_dimension_ == 0 ||
            layer_count == 0 || head_count == 0 ||
            feedforward_dimension == 0)
            throw std::invalid_argument("DecoderModel requiere dimensiones positivas");

        blocks_.reserve(layer_count);
        for (std::size_t i = 0; i < layer_count; ++i)
            blocks_.emplace_back(
                embedding_dimension_,
                feedforward_dimension,
                head_count,
                seed + 100 * (i + 1)
            );
    }

    Variable<T> forward(
        const Tensor<std::int64_t>& token_ids,
        bool causal = true
    ) const {
        if (token_ids.dimensions() != 2)
            throw std::invalid_argument("DecoderModel espera tokens 2D");
        const auto positions = make_positions(token_ids.shape()[1]);
        auto hidden = token_embedding_.forward(token_ids);
        for (const auto& block : blocks_)
            hidden = block.forward(hidden, positions, causal);
        return language_model_head_.forward(hidden);
    }

    Tensor<T> forward_tensor(
        const Tensor<std::int64_t>& token_ids,
        bool causal = true
    ) const {
        if (token_ids.dimensions() != 2)
            throw std::invalid_argument("DecoderModel espera tokens 2D");
        const auto positions = make_positions(token_ids.shape()[1]);
        auto hidden = token_embedding_.forward_tensor(token_ids);
        for (const auto& block : blocks_)
            hidden = block.forward_tensor(hidden, positions, causal);
        return language_model_head_.forward(hidden);
    }

    std::vector<std::int64_t> generate(
        const std::vector<std::int64_t>& prompt,
        std::size_t new_tokens,
        const SamplingConfig<T>& sampling = {},
        std::uint64_t seed = 0
    ) const {
        if (prompt.empty())
            throw std::invalid_argument("El prompt no puede estar vacio");
        if (new_tokens == 0) return prompt;
        if (new_tokens > std::numeric_limits<std::size_t>::max() - prompt.size())
            throw std::overflow_error("Longitud de generacion demasiado grande");

        const auto capacity = prompt.size() + new_tokens;
        const auto head_dimension = embedding_dimension_ / head_count_;
        std::vector<KVCache<T>> caches;
        caches.reserve(blocks_.size());
        for (std::size_t i = 0; i < blocks_.size(); ++i)
            caches.emplace_back(
                1, head_count_, capacity, head_dimension, head_dimension
            );

        const auto process_token = [&](std::int64_t token, std::size_t position) {
            Tensor<std::int64_t> token_tensor({1, 1}, {token});
            auto hidden = token_embedding_.forward_tensor(token_tensor);
            for (std::size_t layer = 0; layer < blocks_.size(); ++layer)
                hidden = blocks_[layer].forward_step(
                    hidden, position, caches[layer]
                );
            return language_model_head_.forward(hidden);
        };

        Tensor<T> logits({1, 1, vocabulary_size_});
        for (std::size_t position = 0; position < prompt.size(); ++position)
            logits = process_token(prompt[position], position);

        std::mt19937_64 generator(seed);
        std::vector<std::int64_t> generated = prompt;
        std::vector<T> next_logits(vocabulary_size_);
        for (std::size_t step = 0; step < new_tokens; ++step) {
            for (std::size_t token = 0; token < vocabulary_size_; ++token)
                next_logits[token] = logits.at({0, 0, token});
            const auto next_token = sample_token(
                next_logits, generated, sampling, generator
            );
            generated.push_back(static_cast<std::int64_t>(next_token));
            if (step + 1 < new_tokens)
                logits = process_token(
                    generated.back(), prompt.size() + step
                );
        }
        return generated;
    }

    std::vector<std::int64_t> generate_greedy(
        const std::vector<std::int64_t>& prompt,
        std::size_t new_tokens
    ) const {
        SamplingConfig<T> config;
        config.top_k = 1;
        return generate(prompt, new_tokens, config, 0);
    }

    std::vector<Variable<T>> parameters() const {
        auto result = token_embedding_.parameters();
        for (const auto& block : blocks_) {
            const auto values = block.parameters();
            result.insert(result.end(), values.begin(), values.end());
        }
        const auto head_parameters = language_model_head_.parameters();
        result.insert(
            result.end(), head_parameters.begin(), head_parameters.end()
        );
        return result;
    }

    std::size_t vocabulary_size() const { return vocabulary_size_; }
    std::size_t embedding_dimension() const { return embedding_dimension_; }
};

} // namespace rcc
