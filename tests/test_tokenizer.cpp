#include "rcc/tokenizer.hpp"

#include <cassert>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

int main() {
    using namespace rcc;
    using namespace rcc::tokenizer_detail;

    Qwen3Tokenizer::Vocab vocab;
    const auto bytes = make_byte_encoder();
    for (std::size_t i = 0; i < bytes.size(); ++i)
        vocab.emplace(bytes[i], static_cast<std::int32_t>(i));
    vocab.emplace("hi", 256);
    vocab.emplace("12", 257);

    Qwen3Tokenizer::AddedTokens added{
        {"<|im_end|>", {258, true, false, false, false, false}},
        {"<think>", {259, false, false, false, false, false}},
        {"<tool_call>", {260, false, false, false, false, false}}
    };
    Qwen3Tokenizer tokenizer(
        std::move(vocab), {{"h", "i"}, {"1", "2"}}, std::move(added)
    );

    const auto merged = tokenizer.encode("hi");
    assert(merged.size() == 1 && merged[0] == 256);
    assert(tokenizer.decode(merged) == "hi");

    const std::string spanish = "¿Qué tal? Acción, pingüino y ñandú.";
    const auto digits = tokenizer.encode("12");
    assert(digits.size() == 2);
    assert(tokenizer.decode(digits) == "12");

    const auto spanish_ids = tokenizer.encode(spanish);
    assert(tokenizer.decode(spanish_ids) == spanish);

    const std::string emoji = "Hola 👩‍💻🌍";
    assert(tokenizer.decode(tokenizer.encode(emoji)) == emoji);

    const auto nfc = tokenizer.encode("café");
    const auto nfd = tokenizer.encode("cafe\xCC\x81");
    assert(nfc == nfd);
    assert(tokenizer.decode(nfc) == "café");

    const auto with_special = tokenizer.encode("A<|im_end|>B");
    assert(with_special.size() >= 3);
    assert(with_special[with_special.size() - 2] == 258);
    assert(tokenizer.decode(with_special) == "A<|im_end|>B");
    assert(tokenizer.decode(with_special, true) == "AB");

    const auto added_non_special = tokenizer.encode("x<think>y<tool_call>");
    assert(tokenizer.decode(added_non_special) == "x<think>y<tool_call>");
    assert(tokenizer.decode(added_non_special, true) == "x<think>y<tool_call>");

    const auto defaults = Qwen3Tokenizer::qwen3_default_added_tokens();
    assert(defaults.size() == 26);
    assert(defaults.at("<|im_end|>").special);
    assert(!defaults.at("<think>").special);
    assert(defaults.at("<think>").id == 151667);

    Qwen3Tokenizer::Vocab qwen_vocab;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        qwen_vocab.emplace(bytes[i], static_cast<std::int32_t>(i));
    Qwen3Tokenizer qwen_added_token_check(
        std::move(qwen_vocab), {}, defaults
    );
    for (const auto& item : defaults) {
        const auto encoded = qwen_added_token_check.encode(item.first);
        assert(encoded.size() == 1);
        assert(encoded.front() == item.second.id);
        assert(qwen_added_token_check.decode(encoded) == item.first);
        const auto skipped = qwen_added_token_check.decode(encoded, true);
        assert(skipped == (item.second.special ? "" : item.first));
    }

    const auto lookalike = tokenizer.encode("<|im_end|x>");
    for (const auto id : lookalike) assert(id != 258);

    assert(tokenizer.encode("").empty());
    assert(tokenizer.decode({}).empty());

    bool rejected = false;
    try {
        (void)tokenizer.decode({9999});
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    assert(rejected);

    const auto parsed = VocabJsonParser(
        R"({"ascii":0,"\u00e9":1,"\uD83D\uDE00":2})"
    ).parse();
    assert(parsed.at("ascii") == 0);
    assert(parsed.at("é") == 1);
    assert(parsed.at("😀") == 2);

    std::cout << "BPE MERGE RANK: OK\n";
    std::cout << "BYTELEVEL UTF-8 ROUNDTRIP: OK\n";
    std::cout << "NFC/NFD NORMALIZATION: OK\n";
    std::cout << "ADDED TOKENS AND SPECIAL FLAGS: OK\n";
    std::cout << "VOCABULARY JSON ESCAPES: OK\n";
    std::cout << "SPECIAL TOKENS AND LOOKALIKES: OK\n";
    std::cout << "EMPTY INPUT AND INVALID IDS: OK\n";
    std::cout << "ALL QWEN3 TOKENIZER UNIT TESTS: OK\n";
}
