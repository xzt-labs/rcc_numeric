#include "rcc/qwen3_config.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

void write_u64(std::ostream& out, std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i)
        out.put(static_cast<char>((value >> (8 * i)) & 0xff));
}

void write_fixture(const std::string& path, const std::string& header,
                   const std::vector<unsigned char>& payload) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out);
    write_u64(out, header.size());
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto byte : payload) out.put(static_cast<char>(byte));
    assert(out);
}

bool rejects(const std::string& path) {
    try {
        (void)rcc::io::SafeTensorFile(path);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    using namespace rcc;
    const std::string valid_path = "/tmp/rcc_safetensors_valid.bin";
    const std::string invalid_path = "/tmp/rcc_safetensors_invalid.bin";

    const std::string valid_header =
        std::string(R"({"__metadata__":{"format":"pt"},"bf":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"scalar":{"dtype":"F32","shape":[],"data_offsets":[4,8]}})") + "    ";
    write_fixture(valid_path, valid_header,
        {0xc0, 0x3f, 0x00, 0xc0, 0x00, 0x00, 0xc0, 0x3f});

    io::SafeTensorFile file(valid_path);
    assert(file.tensors().size() == 2);
    assert(file.metadata().at("format") == "pt");
    assert(file.tensor("bf").shape == std::vector<std::size_t>{2});
    assert(file.tensor("scalar").shape.empty());
    const auto bf = file.read_f32("bf");
    assert(bf.size() == 2 && bf[0] == 1.5f && bf[1] == -2.0f);
    const auto scalar = file.read_f32("scalar");
    assert(scalar.size() == 1 && scalar[0] == 1.5f);
    const auto scalar_slice = file.read_f32_slice("scalar", 0, 1);
    assert(scalar_slice.size() == 1 && scalar_slice[0] == 1.5f);

    const auto bf_slice = file.read_f32_slice("bf", 1, 1);
    assert(bf_slice.size() == 1 && bf_slice[0] == -2.0f);
    assert(file.read_f32_slice("bf", 2, 0).empty());

    rejected = false;
    try { (void)file.read_f32_slice("bf", 2, 1); }
    catch (const std::out_of_range&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { (void)file.read_f32_slice("bf", 0, 2, 1); }
    catch (const std::length_error&) { rejected = true; }
    assert(rejected);

    bool rejected = false;
    try { (void)file.read_f32("bf", 1); }
    catch (const std::length_error&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { (void)io::SafeTensorFile(valid_path, 1); }
    catch (const std::length_error&) { rejected = true; }
    assert(rejected);

    // Zero-sized tensors are valid and consume no payload bytes.
    write_fixture(valid_path,
        R"({"empty":{"dtype":"BF16","shape":[0,3],"data_offsets":[0,0]}})", {});
    io::SafeTensorFile empty_file(valid_path);
    assert(empty_file.tensor("empty").elements() == 0);
    assert(empty_file.read_f32("empty").empty());

    // Header length beyond file boundary.
    {
        std::ofstream out(invalid_path, std::ios::binary | std::ios::trunc);
        write_u64(out, 4096);
        out << "{}";
    }
    assert(rejects(invalid_path));

    // Incorrect shape-to-byte count.
    write_fixture(invalid_path,
        R"({"x":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}})",
        {0, 0, 0, 0});
    assert(rejects(invalid_path));

    // Overlapping ranges.
    write_fixture(invalid_path,
        R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}})",
        {0, 0, 0, 0});
    assert(rejects(invalid_path));

    // Unindexed payload gap.
    write_fixture(invalid_path,
        R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
        {0, 0});
    assert(rejects(invalid_path));

    // Duplicate JSON keys must not be silently overwritten.
    write_fixture(invalid_path,
        R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
        {0});
    assert(rejects(invalid_path));

    // Unsupported dtypes and non-string metadata are rejected.
    write_fixture(invalid_path,
        R"({"x":{"dtype":"F8","shape":[1],"data_offsets":[0,1]}})",
        {0});
    assert(rejects(invalid_path));
    write_fixture(invalid_path, R"({"__metadata__":{"format":1}})", {});
    assert(rejects(invalid_path));

    // The parser rejects trailing garbage and malformed JSON.
    rejected = false;
    try { (void)json::Parser(R"({"ok":true} trailing)").parse(); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // Raw UTF-8 in JSON must be canonical and valid.
    std::string invalid_utf8 = R"({"x":")";
    invalid_utf8.push_back(static_cast<char>(0xc0));
    invalid_utf8.push_back(static_cast<char>(0xaf));
    invalid_utf8 += R"("})";
    rejected = false;
    try { (void)json::Parser(invalid_utf8).parse(); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // Unknown tensor descriptor fields are rejected.
    write_fixture(invalid_path,
        R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":0}})",
        {0});
    assert(rejects(invalid_path));

    // Small synthetic Qwen3 config exercises derived head_dim and GQA mapping.
    const std::string config_json = R"({
      "model_type":"qwen3",
      "architectures":["Qwen3ForCausalLM"],
      "torch_dtype":"bfloat16",
      "hidden_act":"silu",
      "vocab_size":16,
      "hidden_size":8,
      "intermediate_size":12,
      "num_hidden_layers":2,
      "num_attention_heads":4,
      "num_key_value_heads":2,
      "head_dim":4,
      "max_position_embeddings":128,
      "rms_norm_eps":0.000001,
      "rope_theta":1000000,
      "bos_token_id":1,
      "eos_token_id":2,
      "tie_word_embeddings":true,
      "attention_bias":false,
      "use_cache":true
    })";
    const auto config_value = json::Parser(config_json).parse();
    assert(config_value.at("model_type").as_string() == "qwen3");
    const auto& object = config_value.as_object();
    assert(object.size() == 19);

    const std::string config_path = "/tmp/rcc_qwen3_config_test.json";
    {
        std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
        out << config_json;
    }
    const auto config = model::Qwen3Config::from_file(config_path);
    assert(config.head_dim == 4);
    const auto specs = model::qwen3_tensor_specs(config);
    assert(specs.size() == 25);
    bool found_q = false, found_k = false, found_gate = false;
    for (const auto& spec : specs) {
        if (spec.name == "model.layers.0.self_attn.q_proj.weight") {
            found_q = spec.shape == std::vector<std::size_t>({16, 8});
        }
        if (spec.name == "model.layers.0.self_attn.k_proj.weight") {
            found_k = spec.shape == std::vector<std::size_t>({8, 8});
        }
        if (spec.name == "model.layers.1.mlp.gate_proj.weight") {
            found_gate = spec.shape == std::vector<std::size_t>({12, 8});
        }
    }
    assert(found_q && found_k && found_gate);

    // Build a complete synthetic BF16 Safetensors file from the derived map.
    auto make_qwen_header = [&](const std::string& omitted_name) {
        std::ostringstream header;
        header << '{';
        std::uint64_t offset = 0;
        bool first = true;
        for (const auto& spec : specs) {
            if (!spec.required || spec.name == omitted_name) continue;
            std::size_t elements = 1;
            for (const auto dimension : spec.shape) elements *= dimension;
            const auto bytes = static_cast<std::uint64_t>(elements) * 2;
            if (!first) header << ',';
            first = false;
            header << '"' << spec.name << R"(":{"dtype":"BF16","shape":[)";
            for (std::size_t i = 0; i < spec.shape.size(); ++i) {
                if (i) header << ',';
                header << spec.shape[i];
            }
            header << R"(],"data_offsets":[)" << offset << ','
                   << (offset + bytes) << "]}";
            offset += bytes;
        }
        header << '}';
        return std::make_pair(header.str(), offset);
    };
    const auto complete_header = make_qwen_header("");
    write_fixture(valid_path, complete_header.first,
        std::vector<unsigned char>(static_cast<std::size_t>(complete_header.second), 0));
    io::SafeTensorFile mapped_file(valid_path);
    const auto mapped_report = model::validate_qwen3_safetensors(config, mapped_file);
    assert(mapped_report.required_tensors == 24);
    assert(mapped_report.optional_tensors_present == 0);
    assert(mapped_report.total_weight_bytes == complete_header.second);

    // Missing required tensors fail closed.
    const auto incomplete_header = make_qwen_header("model.norm.weight");
    write_fixture(invalid_path, incomplete_header.first,
        std::vector<unsigned char>(static_cast<std::size_t>(incomplete_header.second), 0));
    io::SafeTensorFile incomplete_file(invalid_path);
    rejected = false;
    try { (void)model::validate_qwen3_safetensors(config, incomplete_file); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // Wrong architecture and invalid GQA ratios fail closed.
    rejected = false;
    try {
        auto wrong = config;
        wrong.model_type = "llama";
        wrong.validate();
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        auto invalid_gqa = config;
        invalid_gqa.num_key_value_heads = 3;
        invalid_gqa.validate();
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        auto invalid_activation = config;
        invalid_activation.hidden_act = "gelu";
        invalid_activation.validate();
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        auto oversized = config;
        oversized.num_hidden_layers = 1000000000;
        oversized.validate();
    } catch (const std::length_error&) { rejected = true; }
    assert(rejected);

    std::remove(valid_path.c_str());
    std::remove(invalid_path.c_str());
    std::remove(config_path.c_str());

    if (argc == 2) {
        const auto real_config = model::Qwen3Config::from_file(argv[1]);
        const auto real_specs = model::qwen3_tensor_specs(real_config);
        std::cout << "QWEN3 CONFIG: vocab=" << real_config.vocab_size
                  << " hidden=" << real_config.hidden_size
                  << " layers=" << real_config.num_hidden_layers
                  << " heads=" << real_config.num_attention_heads
                  << " kv_heads=" << real_config.num_key_value_heads
                  << " head_dim=" << real_config.head_dim
                  << " expected_tensors=" << real_specs.size() - 1 << '\n';
    } else if (argc == 3) {
        const auto real_config = model::Qwen3Config::from_file(argv[1]);
        const io::SafeTensorFile real_file(argv[2]);
        const auto report = model::validate_qwen3_safetensors(real_config, real_file);
        std::cout << "QWEN3 REAL CHECKPOINT: tensors="
                  << real_file.tensors().size()
                  << " required=" << report.required_tensors
                  << " optional=" << report.optional_tensors_present
                  << " weight_bytes=" << report.total_weight_bytes << '\n';
    } else if (argc == 4 && std::string(argv[3]) == "--probe") {
        const auto real_config = model::Qwen3Config::from_file(argv[1]);
        const io::SafeTensorFile sample_file(argv[2]);
        const auto report = model::validate_qwen3_safetensors(real_config, sample_file);
        if (report.required_tensors != 310)
            throw std::runtime_error("Unexpected required Qwen3 tensor count in sample file");

        const std::vector<std::string> sample_names = {
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            "model.norm.weight"
        };
        for (const auto& name : sample_names) {
            const auto count = std::min<std::size_t>(16, sample_file.tensor(name).elements());
            const auto values = sample_file.read_f32_slice(name, 0, count);
            std::cout << "QWEN3 SAMPLE " << name << " count=" << count << " f32_bits=";
            for (std::size_t i = 0; i < values.size(); ++i) {
                std::uint32_t bits = 0;
                static_assert(sizeof(bits) == sizeof(values[i]), "float must be 32-bit");
                std::memcpy(&bits, &values[i], sizeof(bits));
                if (i) std::cout << ',';
                std::cout << std::hex << std::setw(8) << std::setfill('0') << bits;
            }
            std::cout << std::dec << '\n';
        }
        std::cout << "QWEN3 SELECTIVE BF16 READ: OK\n";
    } else if (argc != 1) {
        throw std::invalid_argument(
            "usage: test_qwen3_safetensors [config.json [model.safetensors [--probe]]]");
    }

    std::cout << "SAFETENSORS HEADER / OFFSETS / DTYPE: OK\n";
    std::cout << "BF16 AND F32 LITTLE-ENDIAN READ: OK\n";
    std::cout << "TRUNCATION / OVERLAP / GAPS / DUPLICATES: OK\n";
    std::cout << "QWEN3 CONFIG AND GQA WEIGHT MAP: OK\n";
    std::cout << "ALL A4.3 LOADER TESTS: OK\n";
}
