#include "rcc/autograd.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    // Chain rule and shared-node accumulation: d(sum(x*x + x))/dx = 2x + 1.
    Variable<float> x(
        Tensor<float>({3}, {1.0f, 2.0f, 3.0f}), true
    );
    auto square = multiply(x, x);
    auto shifted = add(square, x);
    auto loss = sum(shifted);
    loss.backward();
    assert(x.grad().at({0}) == 3.0f);
    assert(x.grad().at({1}) == 5.0f);
    assert(x.grad().at({2}) == 7.0f);

    // Reshape and transpose preserve gradient element ordering.
    Variable<float> layout_input(
        Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6}), true
    );
    sum(reshape(layout_input, {3, 2})).backward();
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            assert(layout_input.grad().at({i, j}) == 1.0f);

    Variable<float> transpose_input(
        Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6}), true
    );
    sum(transpose(transpose_input, {1, 0})).backward();
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            assert(transpose_input.grad().at({i, j}) == 1.0f);

    // Broadcasting backward reduces gradients to each original shape.
    Variable<float> row(Tensor<float>({2, 1}, {10.0f, 20.0f}), true);
    Variable<float> column(Tensor<float>({1, 3}, {1.0f, 2.0f, 3.0f}), true);
    auto broadcast_loss = sum(add(row, column));
    broadcast_loss.backward();
    assert(row.grad().at({0, 0}) == 3.0f);
    assert(row.grad().at({1, 0}) == 3.0f);
    assert(column.grad().at({0, 0}) == 2.0f);
    assert(column.grad().at({0, 1}) == 2.0f);
    assert(column.grad().at({0, 2}) == 2.0f);

    // Mean and ReLU gradients.
    Variable<float> activation_input(
        Tensor<float>({3}, {-1.0f, 0.0f, 2.0f}), true
    );
    auto activation_loss = mean(relu(activation_input));
    activation_loss.backward();
    assert(activation_input.grad().at({0}) == 0.0f);
    assert(activation_input.grad().at({1}) == 0.0f);
    assert(std::abs(activation_input.grad().at({2}) - (1.0f / 3.0f)) < 1e-6f);

    // Sigmoid derivative.
    Variable<float> sigmoid_input(
        Tensor<float>({2}, {0.0f, 1.0f}), true
    );
    auto sigmoid_loss = sum(sigmoid(sigmoid_input));
    sigmoid_loss.backward();
    const float sigmoid_one = 1.0f / (1.0f + std::exp(-1.0f));
    assert(std::abs(sigmoid_input.grad().at({0}) - 0.25f) < 1e-6f);
    assert(std::abs(
        sigmoid_input.grad().at({1}) -
        sigmoid_one * (1.0f - sigmoid_one)
    ) < 1e-6f);

    // Division gradients.
    Variable<float> numerator(
        Tensor<float>({2}, {2.0f, 4.0f}), true
    );
    Variable<float> denominator(
        Tensor<float>({2}, {2.0f, 2.0f}), true
    );
    auto quotient_loss = sum(divide(numerator, denominator));
    quotient_loss.backward();
    assert(std::abs(numerator.grad().at({0}) - 0.5f) < 1e-6f);
    assert(std::abs(numerator.grad().at({1}) - 0.5f) < 1e-6f);
    assert(std::abs(denominator.grad().at({0}) + 0.5f) < 1e-6f);
    assert(std::abs(denominator.grad().at({1}) + 1.0f) < 1e-6f);

    // Gradients accumulate between backward calls until explicitly cleared.
    auto repeat_loss = sum(multiply(x, x));
    repeat_loss.backward();
    const float once = x.grad().at({0});
    repeat_loss.backward();
    assert(x.grad().at({0}) == once + 2.0f);
    x.zero_grad();
    assert(x.grad().at({0}) == 0.0f);
    assert(x.grad().at({1}) == 0.0f);
    assert(x.grad().at({2}) == 0.0f);

    // GELU and SiLU derivative checks.
    Variable<float> gelu_input(Tensor<float>({2}, {-0.5f, 0.75f}), true);
    sum(gelu(gelu_input)).backward();
    for (std::size_t i = 0; i < 2; ++i) {
        const float value = gelu_input.data().at({i});
        const float expected = 0.5f * (
            1.0f + std::erf(value / std::sqrt(2.0f))
        ) + value * std::exp(-0.5f * value * value) /
            std::sqrt(2.0f * 3.14159265358979323846f);
        assert(std::abs(gelu_input.grad().at({i}) - expected) < 1e-5f);
    }

    Variable<float> silu_input(Tensor<float>({2}, {-0.5f, 0.75f}), true);
    sum(silu(silu_input)).backward();
    for (std::size_t i = 0; i < 2; ++i) {
        const float value = silu_input.data().at({i});
        const float probability = 1.0f / (1.0f + std::exp(-value));
        const float expected = probability *
            (1.0f + value * (1.0f - probability));
        assert(std::abs(silu_input.grad().at({i}) - expected) < 1e-5f);
    }

    // Softmax and log-softmax Jacobian-vector products.
    Variable<float> softmax_input(
        Tensor<float>({3}, {0.2f, -0.1f, 0.7f}), true
    );
    auto softmax_output = softmax(softmax_input);
    Tensor<float> upstream({3}, {1.0f, 2.0f, 3.0f});
    softmax_output.backward(upstream);
    float softmax_dot = 0.0f;
    for (std::size_t i = 0; i < 3; ++i)
        softmax_dot += upstream.at({i}) * softmax_output.data().at({i});
    for (std::size_t i = 0; i < 3; ++i) {
        const float expected = softmax_output.data().at({i}) *
            (upstream.at({i}) - softmax_dot);
        assert(std::abs(softmax_input.grad().at({i}) - expected) < 1e-6f);
    }

    Variable<float> log_softmax_input(
        Tensor<float>({3}, {0.2f, -0.1f, 0.7f}), true
    );
    auto log_softmax_output = log_softmax(log_softmax_input);
    log_softmax_output.backward(upstream);
    const float upstream_sum = 6.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        const float probability = std::exp(log_softmax_output.data().at({i}));
        const float expected = upstream.at({i}) - probability * upstream_sum;
        assert(std::abs(log_softmax_input.grad().at({i}) - expected) < 1e-6f);
    }

    const float finite_difference_step = 1e-3f;
    // Attention gradients checked against central finite differences.
    Tensor<float> attention_q_data({1, 1, 2}, {0.2f, 0.5f});
    Tensor<float> attention_k_data({1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor<float> attention_v_data({1, 2, 1}, {1.0f, 3.0f});
    Variable<float> attention_q(attention_q_data, true);
    Variable<float> attention_k(attention_k_data, true);
    Variable<float> attention_v(attention_v_data, true);
    auto attention_output = scaled_dot_product_attention(
        attention_q, attention_k, attention_v
    );
    sum(attention_output).backward();
    auto attention_objective = [&](Tensor<float> q_value,
                                   Tensor<float> k_value,
                                   Tensor<float> v_value) {
        return rcc::scaled_dot_product_attention(
            q_value, k_value, v_value
        ).at({0, 0, 0});
    };
    Tensor<float> q_plus({1, 1, 2}, {0.2f, 0.5f});
    Tensor<float> q_minus({1, 1, 2}, {0.2f, 0.5f});
    q_plus.at({0, 0, 0}) += finite_difference_step;
    q_minus.at({0, 0, 0}) -= finite_difference_step;
    const float numeric_attention_q =
        (attention_objective(q_plus, attention_k_data, attention_v_data) -
         attention_objective(q_minus, attention_k_data, attention_v_data)) /
        (2.0f * finite_difference_step);
    assert(std::abs(
        attention_q.grad().at({0, 0, 0}) - numeric_attention_q
    ) < 2e-3f);

    Tensor<float> k_plus({1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor<float> k_minus({1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    k_plus.at({0, 1, 1}) += finite_difference_step;
    k_minus.at({0, 1, 1}) -= finite_difference_step;
    const float numeric_attention_k =
        (attention_objective(attention_q_data, k_plus, attention_v_data) -
         attention_objective(attention_q_data, k_minus, attention_v_data)) /
        (2.0f * finite_difference_step);
    assert(std::abs(
        attention_k.grad().at({0, 1, 1}) - numeric_attention_k
    ) < 2e-3f);

    Tensor<float> v_plus({1, 2, 1}, {1.0f, 3.0f});
    Tensor<float> v_minus({1, 2, 1}, {1.0f, 3.0f});
    v_plus.at({0, 1, 0}) += finite_difference_step;
    v_minus.at({0, 1, 0}) -= finite_difference_step;
    const float numeric_attention_v =
        (attention_objective(attention_q_data, attention_k_data, v_plus) -
         attention_objective(attention_q_data, attention_k_data, v_minus)) /
        (2.0f * finite_difference_step);
    assert(std::abs(
        attention_v.grad().at({0, 1, 0}) - numeric_attention_v
    ) < 2e-3f);

    // RoPE backward is the transpose of its pairwise rotation.
    Tensor<float> rope_values({1, 1, 4}, {1.0f, 0.5f, -0.2f, 0.8f});
    Tensor<float> rope_seed({1, 1, 4}, {0.4f, -0.3f, 0.7f, 0.2f});
    Variable<float> rope_variable(rope_values, true);
    auto rope_result = apply_rope(rope_variable, {2});
    rope_result.backward(rope_seed);
    auto rope_objective = [&](Tensor<float> value) {
        auto result = rcc::apply_rope(value, {2});
        float objective = 0.0f;
        for (std::size_t d = 0; d < 4; ++d)
            objective += result.at({0, 0, d}) * rope_seed.at({0, 0, d});
        return objective;
    };
    Tensor<float> rope_plus({1, 1, 4}, {1.0f, 0.5f, -0.2f, 0.8f});
    Tensor<float> rope_minus({1, 1, 4}, {1.0f, 0.5f, -0.2f, 0.8f});
    rope_plus.at({0, 0, 1}) += finite_difference_step;
    rope_minus.at({0, 0, 1}) -= finite_difference_step;
    const float numeric_rope =
        (rope_objective(rope_plus) - rope_objective(rope_minus)) /
        (2.0f * finite_difference_step);
    assert(std::abs(
        rope_variable.grad().at({0, 0, 1}) - numeric_rope
    ) < 2e-3f);

    // LayerNorm gradients checked against central finite differences.
    Tensor<float> norm_values({3}, {0.5f, -1.0f, 2.0f});
    Tensor<float> norm_scale({3}, {1.2f, 0.8f, 1.1f});
    Tensor<float> norm_bias({3}, {0.1f, -0.2f, 0.3f});
    Tensor<float> norm_seed({3}, {0.7f, -0.4f, 1.3f});
    Variable<float> norm_x(norm_values, true);
    Variable<float> norm_g(norm_scale, true);
    Variable<float> norm_b(norm_bias, true);
    auto norm_output = layer_norm(norm_x, norm_g, norm_b, 1e-4f);
    norm_output.backward(norm_seed);
    auto layer_norm_objective = [&](Tensor<float> x_value,
                                    Tensor<float> g_value,
                                    Tensor<float> b_value) {
        auto result = rcc::layer_norm(x_value, g_value, b_value, 1e-4f);
        float objective = 0.0f;
        for (std::size_t i = 0; i < 3; ++i)
            objective += result.at({i}) * norm_seed.at({i});
        return objective;
    };
    Tensor<float> plus_x({3}, {0.5f, -1.0f, 2.0f});
    Tensor<float> minus_x({3}, {0.5f, -1.0f, 2.0f});
    plus_x.at({1}) += finite_difference_step;
    minus_x.at({1}) -= finite_difference_step;
    const float numeric_norm_x =
        (layer_norm_objective(plus_x, norm_scale, norm_bias) -
         layer_norm_objective(minus_x, norm_scale, norm_bias)) /
        (2.0f * finite_difference_step);
    assert(std::abs(norm_x.grad().at({1}) - numeric_norm_x) < 2e-3f);

    // RMSNorm input and scale gradients checked against finite differences.
    Variable<float> rms_x(norm_values, true);
    Variable<float> rms_g(norm_scale, true);
    auto rms_output = rms_norm(rms_x, rms_g, 1e-5f);
    rms_output.backward(norm_seed);
    auto rms_objective = [&](Tensor<float> x_value, Tensor<float> g_value) {
        auto result = rcc::rms_norm(x_value, g_value, 1e-5f);
        float objective = 0.0f;
        for (std::size_t i = 0; i < 3; ++i)
            objective += result.at({i}) * norm_seed.at({i});
        return objective;
    };
    plus_x = Tensor<float>({3}, {0.5f, -1.0f, 2.0f});
    minus_x = Tensor<float>({3}, {0.5f, -1.0f, 2.0f});
    plus_x.at({2}) += finite_difference_step;
    minus_x.at({2}) -= finite_difference_step;
    const float numeric_rms_x =
        (rms_objective(plus_x, norm_scale) -
         rms_objective(minus_x, norm_scale)) /
        (2.0f * finite_difference_step);
    assert(std::abs(rms_x.grad().at({2}) - numeric_rms_x) < 2e-3f);

    // A non-scalar output requires an explicit seed of matching shape.
    Variable<float> vector_output(Tensor<float>({2}, {1.0f, 2.0f}), true);
    bool rejected = false;
    try { vector_output.backward(); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { vector_output.backward(Tensor<float>({1}, {1.0f})); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // Axis reductions propagate the upstream gradient over the reduced axis.
    Variable<float> reduction_input(
        Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6}), true
    );
    sum(sum(reduction_input, 1)).backward();
    for (std::size_t row_index = 0; row_index < 2; ++row_index) {
        for (std::size_t col_index = 0; col_index < 3; ++col_index)
            assert(reduction_input.grad().at({row_index, col_index}) == 1.0f);
    }

    Variable<float> mean_input(
        Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6}), true
    );
    sum(mean(mean_input, 1)).backward();
    for (std::size_t row_index = 0; row_index < 2; ++row_index) {
        for (std::size_t col_index = 0; col_index < 3; ++col_index)
            assert(std::abs(
                mean_input.grad().at({row_index, col_index}) - (1.0f / 3.0f)
            ) < 1e-6f);
    }

    // Matrix product gradients: d sum(A*B) / dA and dB.
    Variable<float> matrix_a(
        Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6}), true
    );
    Variable<float> matrix_b(
        Tensor<float>({3, 2}, {7, 8, 9, 10, 11, 12}), true
    );
    sum(matmul(matrix_a, matrix_b)).backward();
    const float expected_a[2][3] = {{15, 19, 23}, {15, 19, 23}};
    const float expected_b[3][2] = {{5, 5}, {7, 7}, {9, 9}};
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            assert(matrix_a.grad().at({i, j}) == expected_a[i][j]);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            assert(matrix_b.grad().at({i, j}) == expected_b[i][j]);

    // Variables without gradient tracking do not accept backward.
    Variable<float> constant(Tensor<float>({1}, {3.0f}), false);
    rejected = false;
    try { constant.backward(); }
    catch (const std::logic_error&) { rejected = true; }
    assert(rejected);

    // Vector-vector and batched/broadcast matmul gradients.
    Variable<float> vector_left(
        Tensor<float>({2}, {2.0f, 3.0f}), true
    );
    Variable<float> vector_right(
        Tensor<float>({2}, {4.0f, 5.0f}), true
    );
    matmul(vector_left, vector_right).backward();
    assert(vector_left.grad().at({0}) == 4.0f);
    assert(vector_left.grad().at({1}) == 5.0f);
    assert(vector_right.grad().at({0}) == 2.0f);
    assert(vector_right.grad().at({1}) == 3.0f);

    Variable<float> batched_left(
        Tensor<float>({2, 1, 2}, {1.0f, 2.0f, 3.0f, 4.0f}), true
    );
    Variable<float> broadcast_right(
        Tensor<float>({1, 2, 1}, {5.0f, 6.0f}), true
    );
    auto batched_objective = sum(matmul(batched_left, broadcast_right));
    assert(batched_objective.data().at({}) == 56.0f);
    batched_objective.backward();
    assert(batched_left.grad().at({0, 0, 0}) == 5.0f);
    assert(batched_left.grad().at({0, 0, 1}) == 6.0f);
    assert(batched_left.grad().at({1, 0, 0}) == 5.0f);
    assert(batched_left.grad().at({1, 0, 1}) == 6.0f);
    assert(broadcast_right.grad().at({0, 0, 0}) == 4.0f);
    assert(broadcast_right.grad().at({0, 1, 0}) == 6.0f);

    // Variance and standard-deviation gradients (global and by axis).
    Variable<double> variance_input(
        Tensor<double>({3}, {1.0, 2.0, 4.0}), true
    );
    variance(variance_input).backward();
    const double variance_expected[] = {
        -8.0 / 9.0, -2.0 / 9.0, 10.0 / 9.0
    };
    for (std::size_t i = 0; i < 3; ++i)
        assert(std::abs(
            variance_input.grad().at({i}) - variance_expected[i]
        ) < 1e-12);

    Variable<double> stddev_input(
        Tensor<double>({3}, {1.0, 2.0, 4.0}), true
    );
    stddev(stddev_input).backward();
    const double deviation = std::sqrt(14.0 / 9.0);
    for (std::size_t i = 0; i < 3; ++i)
        assert(std::abs(
            stddev_input.grad().at({i}) -
            ((static_cast<double>(i == 0 ? 1 : (i == 1 ? 2 : 4)) -
              7.0 / 3.0) / (3.0 * deviation))
        ) < 1e-12);

    Variable<double> axis_variance_input(
        Tensor<double>({2, 3}, {1, 2, 4, 2, 4, 8}), true
    );
    sum(variance(axis_variance_input, 1)).backward();
    const double axis_expected[] = {
        -8.0 / 9.0, -2.0 / 9.0, 10.0 / 9.0,
        -16.0 / 9.0, -4.0 / 9.0, 20.0 / 9.0
    };
    for (std::size_t i = 0; i < 6; ++i) {
        const auto index = unravel_index(i, std::vector<std::size_t>{2, 3});
        assert(std::abs(
            axis_variance_input.grad().at(index) - axis_expected[i]
        ) < 1e-12);
    }

    // Extreme-value statistical gradients avoid avoidable intermediate overflow.
    const double max_double = std::numeric_limits<double>::max();
    Variable<double> extreme_variance_input(
        Tensor<double>({2}, {max_double, -max_double}), true
    );
    variance(extreme_variance_input).backward();
    assert(extreme_variance_input.grad().at({0}) == max_double);
    assert(extreme_variance_input.grad().at({1}) == -max_double);

    Variable<double> extreme_stddev_input(
        Tensor<double>({2}, {max_double, -max_double}), true
    );
    stddev(extreme_stddev_input).backward();
    assert(std::abs(extreme_stddev_input.grad().at({0}) - 0.5) < 1e-12);
    assert(std::abs(extreme_stddev_input.grad().at({1}) + 0.5) < 1e-12);

    // Normalization backward remains finite at extreme magnitudes.
    Variable<double> extreme_norm_x(
        Tensor<double>({2}, {max_double, -max_double}), true
    );
    Variable<double> extreme_norm_gamma(
        Tensor<double>({2}, {1.0, 1.0}), true
    );
    Variable<double> extreme_norm_beta(
        Tensor<double>({2}, {0.0, 0.0}), true
    );
    auto extreme_norm_output = layer_norm(
        extreme_norm_x, extreme_norm_gamma, extreme_norm_beta
    );
    extreme_norm_output.backward(Tensor<double>({2}, {1.0, 0.0}));
    for (std::size_t i = 0; i < 2; ++i)
        assert(std::isfinite(extreme_norm_x.grad().at({i})));

    Variable<double> tiny_norm_x(
        Tensor<double>({2}, {1e-160, -1e-160}), true
    );
    Variable<double> tiny_norm_gamma(
        Tensor<double>({2}, {1.0, 1.0}), true
    );
    Variable<double> tiny_norm_beta(
        Tensor<double>({2}, {0.0, 0.0}), true
    );
    auto tiny_norm_output = layer_norm(
        tiny_norm_x, tiny_norm_gamma, tiny_norm_beta, 1e-5
    );
    tiny_norm_output.backward(Tensor<double>({2}, {1.0, 0.0}));
    for (std::size_t i = 0; i < 2; ++i)
        assert(std::isfinite(tiny_norm_x.grad().at({i})));

    Variable<double> extreme_rms_x(
        Tensor<double>({2}, {max_double, max_double}), true
    );
    Variable<double> extreme_rms_gamma(
        Tensor<double>({2}, {1.0, 1.0}), true
    );
    auto extreme_rms_output = rms_norm(
        extreme_rms_x, extreme_rms_gamma
    );
    extreme_rms_output.backward(Tensor<double>({2}, {1.0, 0.0}));
    for (std::size_t i = 0; i < 2; ++i)
        assert(std::isfinite(extreme_rms_x.grad().at({i})));

    // Non-finite normalization rows propagate through backward as well.
    const double normalization_nan =
        std::numeric_limits<double>::quiet_NaN();
    Variable<double> nan_layer_x(
        Tensor<double>({2}, {normalization_nan, 0.0}), true
    );
    Variable<double> nan_layer_gamma(
        Tensor<double>({2}, {1.0, 1.0}), true
    );
    Variable<double> nan_layer_beta(
        Tensor<double>({2}, {0.0, 0.0}), true
    );
    auto nan_layer_output = layer_norm(
        nan_layer_x, nan_layer_gamma, nan_layer_beta
    );
    nan_layer_output.backward(Tensor<double>({2}, {1.0, 1.0}));
    for (std::size_t i = 0; i < 2; ++i) {
        assert(std::isnan(nan_layer_x.grad().at({i})));
        assert(std::isnan(nan_layer_gamma.grad().at({i})));
    }

    Variable<double> nan_rms_x(
        Tensor<double>({2}, {normalization_nan, 0.0}), true
    );
    Variable<double> nan_rms_gamma(
        Tensor<double>({2}, {1.0, 1.0}), true
    );
    auto nan_rms_output = rms_norm(nan_rms_x, nan_rms_gamma);
    nan_rms_output.backward(Tensor<double>({2}, {1.0, 1.0}));
    for (std::size_t i = 0; i < 2; ++i) {
        assert(std::isnan(nan_rms_x.grad().at({i})));
        assert(std::isnan(nan_rms_gamma.grad().at({i})));
    }

    // Attention backward matches the equal-mass +infinity forward policy.
    Variable<double> infinite_attention_q(
        Tensor<double>({1, 1, 1}, {max_double}), true
    );
    Variable<double> infinite_attention_k(
        Tensor<double>({1, 2, 1}, {2.0, 1.0}), true
    );
    Variable<double> infinite_attention_v(
        Tensor<double>({1, 2, 1}, {4.0, 8.0}), true
    );
    auto infinite_attention_output = scaled_dot_product_attention(
        infinite_attention_q, infinite_attention_k,
        infinite_attention_v, false, 1.0
    );
    assert(infinite_attention_output.data().at({0, 0, 0}) == 4.0);
    infinite_attention_output.backward(
        Tensor<double>({1, 1, 1}, {1.0})
    );
    assert(infinite_attention_v.grad().at({0, 0, 0}) == 1.0);
    assert(infinite_attention_v.grad().at({0, 1, 0}) == 0.0);
    assert(infinite_attention_q.grad().at({0, 0, 0}) == 0.0);
    assert(infinite_attention_k.grad().at({0, 0, 0}) == 0.0);
    assert(infinite_attention_k.grad().at({0, 1, 0}) == 0.0);

    // Infinite softmax logits use the documented zero subgradient.
    const double positive_infinity =
        std::numeric_limits<double>::infinity();
    Variable<double> infinite_softmax_input(
        Tensor<double>({3}, {positive_infinity, 0.0, positive_infinity}), true
    );
    auto infinite_softmax_output = softmax(infinite_softmax_input);
    infinite_softmax_output.backward(Tensor<double>({3}, {1.0, 2.0, 3.0}));
    for (std::size_t i = 0; i < 3; ++i)
        assert(infinite_softmax_input.grad().at({i}) == 0.0);

    Variable<double> infinite_log_softmax_input(
        Tensor<double>({3}, {positive_infinity, 0.0, positive_infinity}), true
    );
    auto infinite_log_softmax_output = log_softmax(infinite_log_softmax_input);
    infinite_log_softmax_output.backward(
        Tensor<double>({3}, {1.0, 2.0, 3.0})
    );
    for (std::size_t i = 0; i < 3; ++i)
        assert(infinite_log_softmax_input.grad().at({i}) == 0.0);

    std::cout << "GRAFO Y REGLA DE LA CADENA: OK\n";
    std::cout << "BROADCASTING EN BACKWARD: OK\n";
    std::cout << "GRADIENTES DE ACTIVACION Y PERDIDA: OK\n";
    std::cout << "ACUMULACION Y VALIDACION: OK\n";
    std::cout << "TODAS LAS PRUEBAS AUTOGRAD: OK\n";
}
