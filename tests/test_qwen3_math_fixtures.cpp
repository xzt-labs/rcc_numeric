#include "rcc/json.hpp"
#include "rcc/nn.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace rcc;
    assert(argc == 2 && "expected path to qwen3_math_reference.json");
    std::ifstream input(argv[1], std::ios::binary);
    assert(input && "cannot open Qwen3 math fixture");
    const std::string source((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto fixtures = json::Parser(source).parse();
    assert(fixtures.at("schema").as_string() == "rcc-qwen3-math-fixtures-v1");
    const auto& rms_cases = fixtures.at("rms_norm").as_array();
    assert(!rms_cases.empty());
    for (const auto& test : rms_cases) {
        const auto& xs = test.at("input").as_array();
        const auto& ws = test.at("weight").as_array();
        const auto& expected = test.at("expected").as_array();
        assert(xs.size() == ws.size() && xs.size() == expected.size());
        std::vector<float> values, gamma;
        for (std::size_t i = 0; i < xs.size(); ++i) {
            values.push_back(static_cast<float>(xs[i].as_number()));
            gamma.push_back(static_cast<float>(ws[i].as_number()));
        }
        const auto actual = rms_norm(Tensor<float>({1, values.size()}, values),
                                     Tensor<float>({values.size()}, gamma),
                                     static_cast<float>(test.at("epsilon").as_number()));
        const auto atol = fixtures.at("tolerances").at("rms_norm_atol").as_number();
        const auto rtol = fixtures.at("tolerances").at("rms_norm_rtol").as_number();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double want = expected[i].as_number(), got = actual.at({0, i});
            assert(std::abs(got - want) <= atol + rtol * std::abs(want));
        }
        std::cout << "OK RCC RMSNorm fixture: " << test.at("name").as_string() << '\n';
    }
    const auto& rope_cases = fixtures.at("rope_split_half").as_array();
    assert(rope_cases.size() >= 3);
    std::cout << "RoPE split-half fixtures loaded: " << rope_cases.size()
              << " (C++ kernel comparison deferred to A4.4.2)\n";
    std::cout << "QWEN3 MATH FIXTURE TESTS: OK\n";
}
