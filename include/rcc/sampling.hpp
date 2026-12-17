#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {

template<typename T>
struct SamplingConfig {
    T temperature = T{1};
    std::size_t top_k = 0;
    T top_p = T{1};
    T repetition_penalty = T{1};
};

template<typename T>
std::size_t sample_token(
    const std::vector<T>& logits,
    const std::vector<std::int64_t>& history,
    const SamplingConfig<T>& config,
    std::mt19937_64& generator
) {
    static_assert(std::is_floating_point_v<T>,
                  "Sampling requiere float o double");
    if (logits.empty())
        throw std::invalid_argument("Sampling requiere logits no vacios");
    if (!(config.temperature > T{0}) ||
        !std::isfinite(config.temperature) ||
        !(config.top_p > T{0}) || config.top_p > T{1} ||
        !std::isfinite(config.top_p) ||
        !(config.repetition_penalty > T{0}) ||
        !std::isfinite(config.repetition_penalty))
        throw std::invalid_argument("Configuracion de sampling invalida");

    std::vector<T> adjusted = logits;
    for (const auto value : adjusted) {
        if (!std::isfinite(value))
            throw std::invalid_argument("Logits deben ser finitos");
    }
    if (config.repetition_penalty != T{1}) {
        std::vector<bool> seen(adjusted.size(), false);
        for (const auto token : history) {
            if (token < 0 ||
                static_cast<std::uint64_t>(token) >= adjusted.size())
                continue;
            const auto index = static_cast<std::size_t>(token);
            if (seen[index]) continue;
            seen[index] = true;
            auto& value = adjusted[index];
            value = value > T{0}
                ? value / config.repetition_penalty
                : value * config.repetition_penalty;
        }
    }

    for (const auto value : adjusted) {
        if (!std::isfinite(value))
            throw std::invalid_argument("Repetition penalty produjo logits no finitos");
    }

    std::vector<std::size_t> order(adjusted.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(),
        [&adjusted](std::size_t left, std::size_t right) {
            if (adjusted[left] == adjusted[right]) return left < right;
            return adjusted[left] > adjusted[right];
        });

    if (config.top_k != 0 && order.size() > config.top_k)
        order.resize(config.top_k);

    std::vector<double> scaled_logits(adjusted.size());
    for (std::size_t i = 0; i < adjusted.size(); ++i) {
        scaled_logits[i] = static_cast<double>(adjusted[i]) /
            static_cast<double>(config.temperature);
        if (!std::isfinite(scaled_logits[i]))
            throw std::invalid_argument("Temperature produjo logits no finitos");
    }

    const double maximum = scaled_logits[order.front()];
    std::vector<double> probabilities(order.size());
    double denominator = 0.0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        probabilities[i] = std::exp(scaled_logits[order[i]] - maximum);
        denominator += probabilities[i];
    }
    for (auto& probability : probabilities)
        probability /= denominator;

    if (config.top_p < T{1}) {
        double cumulative = 0.0;
        std::size_t keep = 0;
        do {
            cumulative += probabilities[keep];
            ++keep;
        } while (keep < probabilities.size() &&
                 cumulative < static_cast<double>(config.top_p));
        order.resize(keep);
        probabilities.resize(keep);
        const double retained_sum = std::accumulate(
            probabilities.begin(), probabilities.end(), 0.0
        );
        for (auto& probability : probabilities)
            probability /= retained_sum;
    }

    if (order.size() == 1) return order.front();
    std::discrete_distribution<std::size_t> distribution(
        probabilities.begin(), probabilities.end()
    );
    return order[distribution(generator)];
}

} // namespace rcc
