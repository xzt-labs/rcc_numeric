#pragma once

#include "safetensors.hpp"

#include <cstddef>
#include <fstream>
#include <iterator>
#include <limits>
#include <cstdint>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace rcc {
namespace model {

struct Qwen3Config {
    std::string model_type;
    std::string architecture;
    std::string torch_dtype;
    std::string hidden_act;
    std::size_t vocab_size = 0;
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_hidden_layers = 0;
    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t head_dim = 0;
    std::size_t max_position_embeddings = 0;
    double rms_norm_eps = 0.0;
    double rope_theta = 0.0;
    std::int64_t bos_token_id = -1;
    std::int64_t eos_token_id = -1;
    bool tie_word_embeddings = false;
    bool attention_bias = false;
    bool use_cache = false;

    static Qwen3Config from_file(const std::string& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open Qwen3 config: " + path);
        const std::string content((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
        const auto root = json::Parser(content).parse();
        if (!root.is_object()) throw std::invalid_argument("Qwen3 config must be a JSON object");

        Qwen3Config config;
        config.model_type = root.at("model_type").as_string();
        const auto& architectures = root.at("architectures").as_array();
        if (architectures.size() != 1 || !architectures.front().is_string())
            throw std::invalid_argument("Qwen3 architectures must contain one model class");
        config.architecture = architectures.front().as_string();
        config.torch_dtype = root.at("torch_dtype").as_string();
        config.hidden_act = root.at("hidden_act").as_string();
        config.vocab_size = size_field(root, "vocab_size");
        config.hidden_size = size_field(root, "hidden_size");
        config.intermediate_size = size_field(root, "intermediate_size");
        config.num_hidden_layers = size_field(root, "num_hidden_layers");
        config.num_attention_heads = size_field(root, "num_attention_heads");
        config.num_key_value_heads = size_field(root, "num_key_value_heads");
        config.max_position_embeddings = size_field(root, "max_position_embeddings");
        config.rms_norm_eps = root.at("rms_norm_eps").as_number();
        config.rope_theta = root.at("rope_theta").as_number();
        config.bos_token_id = root.at("bos_token_id").as_integer();
        config.eos_token_id = root.at("eos_token_id").as_integer();
        config.tie_word_embeddings = root.at("tie_word_embeddings").as_bool();
        config.attention_bias = root.at("attention_bias").as_bool();
        config.use_cache = root.at("use_cache").as_bool();

        if (const auto* rope_scaling = root.find("rope_scaling")) {
            if (!rope_scaling->is_null())
                throw std::invalid_argument("Qwen3 rope_scaling is not supported by this loader stage");
        }
        if (const auto* sliding = root.find("use_sliding_window")) {
            if (!sliding->is_bool() || sliding->as_bool())
                throw std::invalid_argument("Qwen3 sliding-window attention is not supported");
        }
        if (config.num_attention_heads == 0 ||
            config.hidden_size % config.num_attention_heads != 0)
            throw std::invalid_argument("Qwen3 hidden_size must divide evenly by attention heads");
        // Qwen3 may explicitly use a head dimension that differs from
        // hidden_size / num_attention_heads (e.g. Qwen3-0.6B: 128 vs 64).
        // Derive only when older compatible configs omit the field.
        config.head_dim = config.hidden_size / config.num_attention_heads;
        if (const auto* declared_head_dim = root.find("head_dim")) {
            if (!declared_head_dim->is_integer() || declared_head_dim->as_integer() <= 0)
                throw std::invalid_argument("Qwen3 declared head_dim must be a positive integer");
            config.head_dim = static_cast<std::size_t>(declared_head_dim->as_integer());
        }
        config.validate();
        return config;
    }

    void validate() const {
        if (model_type != "qwen3" || architecture != "Qwen3ForCausalLM")
            throw std::invalid_argument("Unsupported model architecture; expected Qwen3ForCausalLM");
        if (torch_dtype != "bfloat16")
            throw std::invalid_argument("Qwen3 reference checkpoint must declare bfloat16");
        if (hidden_act != "silu")
            throw std::invalid_argument("Qwen3 activation must be SiLU");
        if (vocab_size == 0 || hidden_size == 0 || intermediate_size == 0 ||
            num_hidden_layers == 0 || num_attention_heads == 0 ||
            num_key_value_heads == 0 || max_position_embeddings == 0)
            throw std::invalid_argument("Qwen3 dimensions must be positive");
        if (vocab_size > 1000000 || hidden_size > 65536 ||
            intermediate_size > 262144 || num_hidden_layers > 512 ||
            num_attention_heads > 1024 || max_position_embeddings > 10000000)
            throw std::length_error("Qwen3 config exceeds loader safety limits");
        if (hidden_size % num_attention_heads != 0 || head_dim == 0 ||
            num_attention_heads % num_key_value_heads != 0)
            throw std::invalid_argument("Qwen3 GQA dimensions are incompatible");
        if (bos_token_id < 0 || eos_token_id < 0 ||
            static_cast<std::uint64_t>(bos_token_id) >= vocab_size ||
            static_cast<std::uint64_t>(eos_token_id) >= vocab_size)
            throw std::invalid_argument("Qwen3 BOS/EOS token IDs are outside vocabulary");
        if (!std::isfinite(rms_norm_eps) || !std::isfinite(rope_theta) ||
            !(rms_norm_eps > 0.0) || !(rope_theta > 0.0))
            throw std::invalid_argument("Qwen3 normalization/RoPE parameters must be positive");
        if (!tie_word_embeddings || attention_bias || !use_cache)
            throw std::invalid_argument("Qwen3 config flags differ from the pinned reference contract");
    }

private:
    static std::size_t size_field(const json::Value& root, const std::string& key) {
        const auto value = root.at(key).as_integer();
        if (value <= 0)
            throw std::invalid_argument("Invalid positive Qwen3 dimension: " + key);
        if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
            if (static_cast<std::uint64_t>(value) >
                std::numeric_limits<std::size_t>::max())
                throw std::overflow_error("Qwen3 dimension exceeds size_t: " + key);
        }
        return static_cast<std::size_t>(value);
    }
};

struct TensorSpec {
    std::string name;
    std::vector<std::size_t> shape;
    bool required = true;
};

inline std::vector<TensorSpec> qwen3_tensor_specs(const Qwen3Config& config) {
    config.validate();
    const auto q_width = config.num_attention_heads * config.head_dim;
    const auto kv_width = config.num_key_value_heads * config.head_dim;
    const auto h = config.hidden_size;
    const auto f = config.intermediate_size;
    const auto v = config.vocab_size;

    std::vector<TensorSpec> specs;
    specs.reserve(2 + config.num_hidden_layers * 12);
    specs.push_back({"model.embed_tokens.weight", {v, h}, true});
    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        specs.push_back({prefix + "input_layernorm.weight", {h}, true});
        specs.push_back({prefix + "self_attn.q_proj.weight", {q_width, h}, true});
        specs.push_back({prefix + "self_attn.k_proj.weight", {kv_width, h}, true});
        specs.push_back({prefix + "self_attn.v_proj.weight", {kv_width, h}, true});
        specs.push_back({prefix + "self_attn.o_proj.weight", {h, q_width}, true});
        specs.push_back({prefix + "self_attn.q_norm.weight", {config.head_dim}, true});
        specs.push_back({prefix + "self_attn.k_norm.weight", {config.head_dim}, true});
        specs.push_back({prefix + "post_attention_layernorm.weight", {h}, true});
        specs.push_back({prefix + "mlp.gate_proj.weight", {f, h}, true});
        specs.push_back({prefix + "mlp.up_proj.weight", {f, h}, true});
        specs.push_back({prefix + "mlp.down_proj.weight", {h, f}, true});
    }
    specs.push_back({"model.norm.weight", {h}, true});
    specs.push_back({"lm_head.weight", {v, h}, false});
    return specs;
}

struct Qwen3WeightValidation {
    std::size_t required_tensors = 0;
    std::size_t optional_tensors_present = 0;
    std::uint64_t total_weight_bytes = 0;
};

inline Qwen3WeightValidation validate_qwen3_safetensors(
    const Qwen3Config& config,
    const io::SafeTensorFile& file
) {
    const auto specs = qwen3_tensor_specs(config);
    std::map<std::string, const TensorSpec*> expected;
    for (const auto& spec : specs) expected.emplace(spec.name, &spec);

    Qwen3WeightValidation report;
    for (const auto& spec : specs) {
        const auto found = file.tensors().find(spec.name);
        if (found == file.tensors().end()) {
            if (spec.required)
                throw std::invalid_argument("Required Qwen3 tensor missing: " + spec.name);
            continue;
        }
        const auto& info = found->second;
        if (info.shape != spec.shape)
            throw std::invalid_argument("Qwen3 tensor shape mismatch: " + spec.name);
        if (info.dtype != io::SafeTensorDType::BF16)
            throw std::invalid_argument("Qwen3 reference tensor must be BF16: " + spec.name);
        if (spec.required) ++report.required_tensors;
        else ++report.optional_tensors_present;
        if (report.total_weight_bytes >
            std::numeric_limits<std::uint64_t>::max() - info.nbytes())
            throw std::overflow_error("Qwen3 total weight byte count overflow");
        report.total_weight_bytes += info.nbytes();
    }

    for (const auto& item : file.tensors()) {
        if (expected.find(item.first) == expected.end())
            throw std::invalid_argument("Unexpected tensor in Qwen3 checkpoint: " + item.first);
    }
    return report;
}

} // namespace model
} // namespace rcc
