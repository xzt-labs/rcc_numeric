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

    Qwen3Tokenizer::SpecialTokens specials{{"<|im_end|>", 257}};
    Qwen3Tokenizer tokenizer(
        std::move(vocab), {{"h", "i"}}, std::move(specials)
    );

    const auto merged = tokenizer.encode("hi");
    assert(merged.size() == 1 && merged[0] == 256);
    assert(tokenizer.decode(merged) == "hi");

    const std::string spanish = "¿Qué tal? Acción, pingüino y ñandú.";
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
    assert(with_special[with_special.size() - 2] == 257);
    assert(tokenizer.decode(with_special) == "A<|im_end|>B");
    assert(tokenizer.decode(with_special, true) == "AB");

    const auto lookalike = tokenizer.encode("<|im_end|x>");
    for (const auto id : lookalike) assert(id != 257);

    assert(tokenizer.encode("").empty());
    assert(tokenizer.decode({}).empty());

    bool rejected = false;
    try {
        (void)tokenizer.decode({9999});
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    assert(rejected);

    std::cout << "BPE MERGE RANK: OK\n";
    std::cout << "BYTELEVEL UTF-8 ROUNDTRIP: OK\n";
    std::cout << "NFC/NFD NORMALIZATION: OK\n";
    std::cout << "SPECIAL TOKENS AND LOOKALIKES: OK\n";
    std::cout << "EMPTY INPUT AND INVALID IDS: OK\n";
    std::cout << "ALL QWEN3 TOKENIZER UNIT TESTS: OK\n";
}
