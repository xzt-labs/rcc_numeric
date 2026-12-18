#include "rcc/tokenizer.hpp"
#include "fixtures/qwen3-0.6b-tokenizer-reference.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using rcc::Qwen3Tokenizer;
    namespace reference = rcc::tokenizer_fixtures;
    if (argc != 2) {
        std::cerr << "Uso: test_qwen3_tokenizer_differential <model-artifacts-dir>\n";
        return 2;
    }
    const std::string model_dir = argv[1];
    try {
        auto tokenizer = Qwen3Tokenizer::from_qwen3_files(
            model_dir + "/vocab.json", model_dir + "/merges.txt");
        int failures = 0;
        const auto report = [&failures](const std::string& label, bool passed) {
            std::cout << (passed ? "PASS " : "FAIL ") << label << '\n';
            if (!passed) ++failures;
        };
        report("base vocabulary size",
               tokenizer.vocab_size() - reference::added_tokens.size() ==
                   reference::expected_base_vocab_size);
        report("total tokenizer size",
               tokenizer.vocab_size() == reference::expected_total_tokenizer_size);
        report("model embedding row contract",
               reference::model_embedding_rows == 151936);

        const auto actual_added = Qwen3Tokenizer::qwen3_default_added_tokens();
        bool added_ok = actual_added.size() == reference::added_tokens.size();
        for (const auto& expected : reference::added_tokens) {
            const auto found = actual_added.find(std::string(expected.content));
            if (found == actual_added.end()) {
                added_ok = false;
                continue;
            }
            const auto& actual = found->second;
            added_ok = added_ok &&
                actual.id == expected.id &&
                actual.special == expected.special &&
                actual.normalized == expected.normalized &&
                actual.lstrip == expected.lstrip &&
                actual.rstrip == expected.rstrip &&
                actual.single_word == expected.single_word;
            const auto ids = tokenizer.encode(std::string(expected.content));
            added_ok = added_ok && ids.size() == 1 && ids.front() == expected.id;
            added_ok = added_ok &&
                tokenizer.decode({expected.id}) == std::string(expected.content);
            const auto skipped = tokenizer.decode({expected.id}, true);
            added_ok = added_ok &&
                skipped == (expected.special ? std::string{} : std::string(expected.content));
        }
        report("all 26 AddedToken IDs, flags, encode/decode and skip behavior", added_ok);

        int case_failures = 0;
        for (const auto& expected : reference::cases) {
            const std::string id(expected.id);
            const auto actual_ids = tokenizer.encode(std::string(expected.input));
            const bool ids_match = actual_ids == expected.input_ids;
            bool decode_matches = false;
            try {
                decode_matches = tokenizer.decode(actual_ids) == std::string(expected.decoded);
            } catch (const std::exception& error) {
                std::cerr << "  decode exception in " << id << ": " << error.what() << '\n';
            }
            const bool passed = ids_match && decode_matches;
            std::cout << (passed ? "PASS " : "FAIL ") << id;
            if (!ids_match) std::cout << " [input_ids mismatch]";
            if (!decode_matches) std::cout << " [decoded text mismatch]";
            std::cout << '\n';
            if (!passed) {
                ++failures;
                ++case_failures;
                if (!ids_match) {
                    std::cerr << "  expected IDs:";
                    for (const auto value : expected.input_ids) std::cerr << ' ' << value;
                    std::cerr << "\n  actual IDs:  ";
                    for (const auto value : actual_ids) std::cerr << ' ' << value;
                    std::cerr << '\n';
                }
            }
        }
        std::cout << "\nCasos diferenciales: "
                  << (reference::cases.size() - static_cast<std::size_t>(case_failures))
                  << '/' << reference::cases.size() << " correctos\n";
        std::cout << "Fallos totales: " << failures << '\n';
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
