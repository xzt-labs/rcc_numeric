#include <rcc/tensor.hpp>

#include <iostream>

int main() {
    rcc::Tensor<float> values({2}, {1.0f, 2.0f});
    if (values.at({0}) != 1.0f || values.at({1}) != 2.0f) {
        return 1;
    }

    std::cout << "RCC find_package consumer: OK\n";
    return 0;
}
