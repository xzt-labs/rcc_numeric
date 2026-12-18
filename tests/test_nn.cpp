#include "rcc/nn.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    Tensor<float> values({5}, {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f});
    auto rectified = relu(values);
    assert(rectified.at({0}) == 0.0f);
    assert(rectified.at({1}) == 0.0f);
    assert(rectified.at({2}) == 0.0f);
    assert(rectified.at({3}) == 1.0f);
    assert(rectified.at({4}) == 2.0f);

    auto logistic = sigmoid(Tensor<float>({3}, {-2.0f, 0.0f, 2.0f}));
    assert(std::abs(logistic.at({0}) - 0.1192029f) < 1e-5f);
    assert(std::abs(logistic.at({1}) - 0.5f) < 1e-6f);
    assert(std::abs(logistic.at({2}) - 0.8807971f) < 1e-5f);

    auto hyperbolic = tanh(Tensor<float>({3}, {-1.0f, 0.0f, 1.0f}));
    assert(std::abs(hyperbolic.at({0}) + 0.7615942f) < 1e-5f);
    assert(std::abs(hyperbolic.at({1})) < 1e-6f);
    assert(std::abs(hyperbolic.at({2}) - 0.7615942f) < 1e-5f);

    auto gaussian = gelu(Tensor<float>({3}, {-1.0f, 0.0f, 1.0f}));
    assert(std::abs(gaussian.at({0}) + 0.1586553f) < 1e-5f);
    assert(std::abs(gaussian.at({1})) < 1e-6f);
    assert(std::abs(gaussian.at({2}) - 0.8413447f) < 1e-5f);

    auto swish = silu(Tensor<float>({3}, {-2.0f, 0.0f, 2.0f}));
    assert(std::abs(swish.at({0}) + 0.2384058f) < 1e-5f);
    assert(std::abs(swish.at({1})) < 1e-6f);
    assert(std::abs(swish.at({2}) - 1.7615942f) < 1e-5f);

    Tensor<float> logits({2, 3}, {1, 2, 3, 4, 5, 6});
    auto probabilities = softmax(logits, 1);
    for (std::size_t row = 0; row < 2; ++row) {
        float total = 0.0f;
        for (std::size_t col = 0; col < 3; ++col) {
            const auto value = probabilities.at({row, col});
            assert(value > 0.0f && value < 1.0f);
            total += value;
        }
        assert(std::abs(total - 1.0f) < 1e-6f);
    }

    auto log_probabilities = log_softmax(logits, -1);
    for (std::size_t row = 0; row < 2; ++row) {
        float exponential_total = 0.0f;
        for (std::size_t col = 0; col < 3; ++col)
            exponential_total += std::exp(log_probabilities.at({row, col}));
        assert(std::abs(exponential_total - 1.0f) < 1e-6f);
    }

    // Stability for large positive logits.
    Tensor<float> large_logits({3}, {1000.0f, 1001.0f, 1002.0f});
    auto stable = softmax(large_logits);
    float stable_total = 0.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        assert(std::isfinite(stable.at({i})));
        stable_total += stable.at({i});
    }
    assert(std::abs(stable_total - 1.0f) < 1e-6f);

    // Scaled dot-product attention and causal masking.
    Tensor<float> queries({1, 2, 2}, {0, 0, 0, 0});
    Tensor<float> keys({1, 2, 2}, {1, 0, 0, 1});
    Tensor<float> values_for_attention({1, 2, 1}, {10, 20});
    auto attention = scaled_dot_product_attention(
        queries, keys, values_for_attention
    );
    assert(attention.shape() == std::vector<std::size_t>({1, 2, 1}));
    assert(std::abs(attention.at({0, 0, 0}) - 15.0f) < 1e-6f);
    assert(std::abs(attention.at({0, 1, 0}) - 15.0f) < 1e-6f);

    auto causal_attention = scaled_dot_product_attention(
        queries, keys, values_for_attention, true
    );
    assert(causal_attention.at({0, 0, 0}) == 10.0f);
    assert(std::abs(causal_attention.at({0, 1, 0}) - 15.0f) < 1e-6f);

    Tensor<float> batched_queries({2, 1, 1, 2}, {0, 0, 0, 0});
    Tensor<float> batched_keys({1, 3, 2, 2}, {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    });
    Tensor<float> batched_values({1, 3, 2, 1}, {
        10, 20, 20, 40, 30, 60
    });
    auto batched_attention = scaled_dot_product_attention(
        batched_queries, batched_keys, batched_values
    );
    assert(batched_attention.shape() ==
           std::vector<std::size_t>({2, 3, 1, 1}));
    assert(batched_attention.at({0, 0, 0, 0}) == 15.0f);
    assert(batched_attention.at({1, 2, 0, 0}) == 45.0f);

    // Rotary embeddings preserve pairwise vector norms.
    Tensor<float> rope_input({1, 2, 4}, {
        1, 0, 0, 1,
        1, 1, 2, 0
    });
    auto rope_output = apply_rope(rope_input, {0, 1});
    for (std::size_t d = 0; d < 4; d += 2) {
        const float before = rope_input.at({0, 1, d}) *
            rope_input.at({0, 1, d}) +
            rope_input.at({0, 1, d + 1}) *
            rope_input.at({0, 1, d + 1});
        const float after = rope_output.at({0, 1, d}) *
            rope_output.at({0, 1, d}) +
            rope_output.at({0, 1, d + 1}) *
            rope_output.at({0, 1, d + 1});
        assert(std::abs(before - after) < 1e-5f);
    }
    for (std::size_t d = 0; d < 4; ++d)
        assert(rope_output.at({0, 0, d}) == rope_input.at({0, 0, d}));

    bool attention_rejected = false;
    try {
        (void)scaled_dot_product_attention(
            queries, Tensor<float>({1, 2, 3}), values_for_attention
        );
    } catch (const std::invalid_argument&) {
        attention_rejected = true;
    }
    assert(attention_rejected);

    bool rope_rejected = false;
    try { (void)apply_rope(rope_input, {0}); }
    catch (const std::invalid_argument&) { rope_rejected = true; }
    assert(rope_rejected);

    // LayerNorm and RMSNorm normalize the final feature dimension.
    Tensor<float> norm_input({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor<float> scale({3}, {1, 1, 1});
    Tensor<float> bias({3}, {0, 0, 0});
    auto normalized = layer_norm(norm_input, scale, bias);
    assert(normalized.shape() == norm_input.shape());
    for (std::size_t row = 0; row < 2; ++row) {
        float row_mean = 0.0f;
        float row_variance = 0.0f;
        for (std::size_t col = 0; col < 3; ++col)
            row_mean += normalized.at({row, col}) / 3.0f;
        assert(std::abs(row_mean) < 1e-5f);
        for (std::size_t col = 0; col < 3; ++col) {
            const float value = normalized.at({row, col});
            row_variance += value * value / 3.0f;
        }
        assert(std::abs(row_variance - 1.0f) < 1e-4f);
    }

    auto rms_normalized = rms_norm(norm_input, scale);
    for (std::size_t row = 0; row < 2; ++row) {
        float mean_square = 0.0f;
        for (std::size_t col = 0; col < 3; ++col) {
            const float value = rms_normalized.at({row, col});
            mean_square += value * value / 3.0f;
        }
        assert(std::abs(mean_square - 1.0f) < 1e-5f);
    }

    bool norm_shape_rejected = false;
    try {
        (void)layer_norm(norm_input, Tensor<float>({2}, {1, 1}), bias);
    } catch (const std::invalid_argument&) {
        norm_shape_rejected = true;
    }
    assert(norm_shape_rejected);

    // Softmax over a non-contiguous view.
    auto transposed = logits.transpose();
    auto transposed_probabilities = softmax(transposed, 0);
    for (std::size_t col = 0; col < 2; ++col) {
        float total = 0.0f;
        for (std::size_t row = 0; row < 3; ++row)
            total += transposed_probabilities.at({row, col});
        assert(std::abs(total - 1.0f) < 1e-6f);
    }

    // Empty axes return empty outputs; scalars and invalid axes are rejected.
    Tensor<float> empty({2, 0});
    assert(softmax(empty, 1).size() == 0);
    bool scalar_rejected = false;
    try {
        (void)softmax(Tensor<float>({}, {1.0f}));
    } catch (const std::invalid_argument&) {
        scalar_rejected = true;
    }
    assert(scalar_rejected);

    bool axis_rejected = false;
    try {
        (void)log_softmax(logits, 2);
    } catch (const std::out_of_range&) {
        axis_rejected = true;
    }
    assert(axis_rejected);

    // Exceptional softmax values have explicit, deterministic semantics.
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto infinite_softmax = softmax(
        Tensor<float>({3}, {infinity, 0.0f, infinity})
    );
    assert(infinite_softmax.at({0}) == 0.5f);
    assert(infinite_softmax.at({1}) == 0.0f);
    assert(infinite_softmax.at({2}) == 0.5f);

    auto infinite_log_softmax = log_softmax(
        Tensor<float>({3}, {infinity, 0.0f, infinity})
    );
    assert(std::abs(infinite_log_softmax.at({0}) + std::log(2.0f)) < 1e-6f);
    assert(std::isinf(infinite_log_softmax.at({1})) &&
           infinite_log_softmax.at({1}) < 0.0f);
    assert(std::abs(infinite_log_softmax.at({2}) + std::log(2.0f)) < 1e-6f);

    auto negative_infinity_softmax = softmax(
        Tensor<float>({2}, {-infinity, -infinity})
    );
    assert(std::isnan(negative_infinity_softmax.at({0})));
    assert(std::isnan(negative_infinity_softmax.at({1})));

    auto nan_softmax = softmax(Tensor<float>({2}, {nan, 1.0f}));
    assert(std::isnan(nan_softmax.at({0})));
    assert(std::isnan(nan_softmax.at({1})));

    // Scaled normalization remains finite for large finite inputs.
    const double largest = std::numeric_limits<double>::max();
    Tensor<double> extreme_norm_input({2}, {largest, -largest});
    Tensor<double> unit_scale({2}, {1.0, 1.0});
    Tensor<double> zero_bias({2}, {0.0, 0.0});
    auto extreme_layer_norm = layer_norm(
        extreme_norm_input, unit_scale, zero_bias
    );
    assert(std::isfinite(extreme_layer_norm.at({0})));
    assert(std::isfinite(extreme_layer_norm.at({1})));
    assert(std::abs(extreme_layer_norm.at({0}) - 1.0) < 1e-12);
    assert(std::abs(extreme_layer_norm.at({1}) + 1.0) < 1e-12);

    Tensor<double> extreme_rms_input({2}, {largest, largest});
    auto extreme_rms = rms_norm(extreme_rms_input, unit_scale);
    assert(std::isfinite(extreme_rms.at({0})));
    assert(std::isfinite(extreme_rms.at({1})));
    assert(std::abs(extreme_rms.at({0}) - 1.0) < 1e-12);
    assert(std::abs(extreme_rms.at({1}) - 1.0) < 1e-12);

    // Non-finite values must not be hidden by a zero row scale.
    const double normalization_nan =
        std::numeric_limits<double>::quiet_NaN();
    const double normalization_infinity =
        std::numeric_limits<double>::infinity();
    Tensor<double> nan_first_norm_input({2}, {normalization_nan, 0.0});
    auto nan_first_layer = layer_norm(
        nan_first_norm_input, unit_scale, zero_bias
    );
    auto nan_first_rms = rms_norm(nan_first_norm_input, unit_scale);
    for (std::size_t i = 0; i < 2; ++i) {
        assert(std::isnan(nan_first_layer.at({i})));
        assert(std::isnan(nan_first_rms.at({i})));
    }

    Tensor<double> infinite_norm_input({2}, {normalization_infinity, 0.0});
    auto infinite_layer = layer_norm(
        infinite_norm_input, unit_scale, zero_bias
    );
    auto infinite_rms = rms_norm(infinite_norm_input, unit_scale);
    for (std::size_t i = 0; i < 2; ++i) {
        assert(std::isnan(infinite_layer.at({i})));
        assert(std::isnan(infinite_rms.at({i})));
    }

    // Tiny finite values retain their scale instead of collapsing to zero.
    Tensor<double> tiny_values({2}, {1e-160, -1e-160});
    auto tiny_layer_norm = layer_norm(
        tiny_values, unit_scale, zero_bias, 1e-5
    );
    assert(tiny_layer_norm.at({0}) > 0.0);
    assert(tiny_layer_norm.at({1}) < 0.0);
    assert(std::abs(tiny_layer_norm.at({0}) / 1e-160 -
                    (1.0 / std::sqrt(1e-5))) < 1e-12);
    Tensor<double> tiny_rms_values({2}, {1e-160, 1e-160});
    auto tiny_rms = rms_norm(tiny_rms_values, unit_scale, 1e-6);
    assert(tiny_rms.at({0}) > 0.0);
    assert(std::abs(tiny_rms.at({0}) / 1e-160 -
                    (1.0 / std::sqrt(1e-6))) < 1e-9);

    // Infinite attention logits distribute probability over positive infinities.
    Tensor<double> attention_q({1, 1, 1}, {largest});
    Tensor<double> attention_k({1, 2, 1}, {2.0, 1.0});
    Tensor<double> attention_v({1, 2, 1}, {4.0, 8.0});
    auto extreme_attention = scaled_dot_product_attention(
        attention_q, attention_k, attention_v, false, 1.0
    );
    assert(extreme_attention.at({0, 0, 0}) == 4.0);

    std::cout << "ACTIVACIONES: OK\n";
    std::cout << "SOFTMAX Y LOG_SOFTMAX: OK\n";
    std::cout << "ESTABILIDAD NUMERICA Y VISTAS: OK\n";
    std::cout << "TODAS LAS PRUEBAS NN: OK\n";
}
