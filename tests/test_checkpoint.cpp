#include "rcc/checkpoint.hpp"
#include "rcc/modules.hpp"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    using namespace rcc;

    const std::string path = "/tmp/rcc_numeric_checkpoint_test.bin";
    const std::string truncated_path = path + ".truncated";

    Variable<float> scalar(Tensor<float>({}, {3.5f}), true);
    Variable<float> matrix(
        Tensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}), true
    );
    std::vector<Variable<float>> source{scalar, matrix};
    save_checkpoint(path, source);

    scalar.mutable_data().at({}) = -1.0f;
    matrix.mutable_data().fill(-2.0f);
    load_checkpoint(path, source);
    assert(scalar.data().at({}) == 3.5f);
    assert(matrix.data().at({0, 0}) == 1.0f);
    assert(matrix.data().at({1, 1}) == 4.0f);

    // Shape mismatch is rejected before any parameter is modified.
    Variable<float> first_destination(
        Tensor<float>({}, {99.0f}), true
    );
    Variable<float> wrong_shape(
        Tensor<float>({4}, {0.0f, 0.0f, 0.0f, 0.0f}), true
    );
    std::vector<Variable<float>> mismatched{
        first_destination, wrong_shape
    };
    bool rejected = false;
    try {
        load_checkpoint(path, mismatched);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    assert(first_destination.data().at({}) == 99.0f);

    // dtype mismatch.
    Variable<double> double_parameter(Tensor<double>({}, {0.0}), true);
    std::vector<Variable<double>> wrong_dtype{double_parameter};
    rejected = false;
    try {
        load_checkpoint(path, wrong_dtype);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    // Truncated files are rejected.
    {
        std::ofstream output(truncated_path, std::ios::binary);
        output.write("RCC", 3);
    }
    bool truncated_rejected = false;
    try {
        load_checkpoint(truncated_path, source);
    } catch (const std::runtime_error&) {
        truncated_rejected = true;
    }
    assert(truncated_rejected);

    // Full native DecoderModel parameter round-trip.
    const std::string model_path = path + ".model";
    DecoderModel<float> source_model(10, 4, 1, 2, 8, 101);
    DecoderModel<float> restored_model(10, 4, 1, 2, 8, 202);
    Tensor<std::int64_t> model_tokens({1, 2}, {3, 4});
    const auto source_logits = source_model.forward_tensor(model_tokens);
    save_checkpoint(model_path, source_model.parameters());
    auto restored_parameters = restored_model.parameters();
    load_checkpoint(model_path, restored_parameters);
    const auto restored_logits = restored_model.forward_tensor(model_tokens);
    assert(source_logits.shape() == restored_logits.shape());
    for (std::size_t i = 0; i < source_logits.size(); ++i) {
        const auto index = unravel_index(i, source_logits.shape());
        assert(std::abs(
            source_logits.at(index) - restored_logits.at(index)
        ) < 1e-6f);
    }

    std::remove(path.c_str());
    std::remove(truncated_path.c_str());
    std::remove(model_path.c_str());

    std::cout << "GUARDADO Y CARGA DE PARAMETROS: OK\n";
    std::cout << "VALIDACION TRANSACCIONAL: OK\n";
    std::cout << "ARCHIVOS TRUNCADOS Y DTYPE: OK\n";
    std::cout << "TODAS LAS PRUEBAS CHECKPOINT: OK\n";
}
