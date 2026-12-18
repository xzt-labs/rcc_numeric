#include "rcc/sampling.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    const std::vector<float> logits{1.0f, 2.0f, 3.0f, 4.0f};
    std::mt19937_64 greedy_generator(1);
    SamplingConfig<float> greedy;
    greedy.top_k = 1;
    assert(sample_token(logits, {}, greedy, greedy_generator) == 3);

    SamplingConfig<float> nucleus;
    nucleus.top_p = 0.1f;
    std::mt19937_64 nucleus_generator(2);
    assert(sample_token(logits, {}, nucleus, nucleus_generator) == 3);

    SamplingConfig<float> repeat;
    repeat.top_k = 1;
    repeat.repetition_penalty = 4.0f;
    std::mt19937_64 repeat_generator(3);
    assert(sample_token({2.0f, 1.0f}, {0, 0}, repeat, repeat_generator) == 1);

    SamplingConfig<float> stochastic;
    stochastic.top_k = 2;
    std::mt19937_64 first_generator(99);
    std::mt19937_64 second_generator(99);
    const auto first = sample_token(logits, {}, stochastic, first_generator);
    const auto second = sample_token(logits, {}, stochastic, second_generator);
    assert(first == second);
    assert(first >= 2 && first <= 3);

    bool rejected = false;
    try {
        SamplingConfig<float> invalid;
        invalid.temperature = 0.0f;
        (void)sample_token(logits, {}, invalid, greedy_generator);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        (void)sample_token(
            {1.0f, std::numeric_limits<float>::infinity()},
            {}, greedy, greedy_generator
        );
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    std::cout << "GREEDY TOP-K Y TOP-P: OK\n";
    std::cout << "REPETITION PENALTY: OK\n";
    std::cout << "SAMPLING DETERMINISTA CON SEED: OK\n";
    std::cout << "VALIDACION DE CONFIGURACION: OK\n";
    std::cout << "TODAS LAS PRUEBAS SAMPLING: OK\n";
}
