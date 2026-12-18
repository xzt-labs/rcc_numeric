#pragma once

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rcc {
namespace tokenizer_detail {

inline void append_utf8(std::string& out, UChar32 cp) {
    if (cp < 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        throw std::runtime_error("Unicode code point invalido");
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline std::string json_unescape(const std::string& raw) {
    std::string out;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c != '\\') {
            out.push_back(static_cast<char>(c));
            continue;
        }
        if (++i >= raw.size()) throw std::runtime_error("Escape JSON truncado");
        switch (raw[i]) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                auto read_hex = [&raw, &i]() -> std::uint32_t {
                    if (i + 4 >= raw.size())
                        throw std::runtime_error("Escape Unicode JSON truncado");
                    std::uint32_t value = 0;
                    for (int n = 0; n < 4; ++n) {
                        const char h = raw[++i];
                        value <<= 4;
                        if (h >= '0' && h <= '9') value |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') value |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') value |= static_cast<unsigned>(h - 'A' + 10);
                        else throw std::runtime_error("Digito hexadecimal JSON invalido");
                    }
                    return value;
                };
                std::uint32_t cp = read_hex();
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (i + 2 >= raw.size() || raw[i + 1] != '\\' || raw[i + 2] != 'u')
                        throw std::runtime_error("Par sustituto Unicode incompleto");
                    i += 2;
                    const std::uint32_t low = read_hex();
                    if (low < 0xDC00 || low > 0xDFFF)
                        throw std::runtime_error("Par sustituto Unicode invalido");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    throw std::runtime_error("Sustituto Unicode aislado");
                }
                append_utf8(out, static_cast<UChar32>(cp));
                break;
            }
            default: throw std::runtime_error("Escape JSON desconocido");
        }
    }
    return out;
}

class VocabJsonParser {
public:
    explicit VocabJsonParser(const std::string& source) : source_(source) {}

    std::map<std::string, std::int32_t> parse() {
        std::map<std::string, std::int32_t> result;
        whitespace();
        expect('{');
        whitespace();
        if (consume('}')) return result;
        while (true) {
            whitespace();
            const std::string token = string();
            whitespace();
            expect(':');
            whitespace();
            const std::int32_t id = integer();
            if (!result.emplace(token, id).second)
                fail("Token duplicado en vocabulario");
            whitespace();
            if (consume('}')) break;
            expect(',');
        }
        whitespace();
        if (position_ != source_.size()) fail("Datos sobrantes en vocabulario JSON");
        return result;
    }

private:
    const std::string& source_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const char* message) const {
        throw std::runtime_error(std::string(message) + " en byte " +
                                 std::to_string(position_));
    }
    void whitespace() {
        while (position_ < source_.size() &&
               (source_[position_] == ' ' || source_[position_] == '\n' ||
                source_[position_] == '\r' || source_[position_] == '\t'))
            ++position_;
    }
    bool consume(char c) {
        if (position_ < source_.size() && source_[position_] == c) {
            ++position_;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) fail("Sintaxis JSON inesperada");
    }
    std::string string() {
        expect('"');
        std::string raw;
        bool closed = false;
        while (position_ < source_.size()) {
            const char c = source_[position_++];
            if (c == '"') {
                closed = true;
                break;
            }
            if (c == '\\') {
                if (position_ >= source_.size()) fail("Escape JSON truncado");
                raw.push_back('\\');
                raw.push_back(source_[position_++]);
                if (raw.back() == 'u') {
                    for (int n = 0; n < 4; ++n) {
                        if (position_ >= source_.size()) fail("Escape Unicode truncado");
                        raw.push_back(source_[position_++]);
                    }
                }
            } else {
                if (static_cast<unsigned char>(c) < 0x20)
                    fail("Control sin escape en string JSON");
                raw.push_back(c);
            }
        }
        if (!closed) fail("String JSON sin cierre");
        return json_unescape(raw);
    }
    std::int32_t integer() {
        const std::size_t begin = position_;
        while (position_ < source_.size() &&
               source_[position_] >= '0' && source_[position_] <= '9')
            ++position_;
        if (begin == position_) fail("ID de vocabulario no entero");
        std::uint64_t value = 0;
        for (std::size_t i = begin; i < position_; ++i) {
            value = value * 10 + static_cast<unsigned>(source_[i] - '0');
            if (value > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int32_t>::max()))
                fail("ID de vocabulario fuera de rango");
        }
        return static_cast<std::int32_t>(value);
    }
};

inline std::array<std::string, 256> make_byte_encoder() {
    std::array<std::string, 256> result;
    std::vector<int> bytes;
    for (int b = 33; b <= 126; ++b) bytes.push_back(b);
    for (int b = 161; b <= 172; ++b) bytes.push_back(b);
    for (int b = 174; b <= 255; ++b) bytes.push_back(b);
    std::vector<int> codepoints = bytes;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bytes.begin(), bytes.end(), b) == bytes.end()) {
            bytes.push_back(b);
            codepoints.push_back(256 + extra++);
        }
    }
    for (std::size_t i = 0; i < bytes.size(); ++i)
        append_utf8(result[static_cast<std::size_t>(bytes[i])],
                    static_cast<UChar32>(codepoints[i]));
    return result;
}

inline std::vector<std::string> split_utf8_codepoints(const std::string& text) {
    const icu::UnicodeString unicode = icu::UnicodeString::fromUTF8(text);
    std::vector<std::string> pieces;
    for (int32_t i = 0; i < unicode.length();) {
        const UChar32 cp = unicode.char32At(i);
        icu::UnicodeString one;
        one.append(cp);
        std::string utf8;
        one.toUTF8String(utf8);
        pieces.push_back(std::move(utf8));
        i += U16_LENGTH(cp);
    }
    return pieces;
}

} // namespace tokenizer_detail

class Qwen3Tokenizer {
public:
    using Vocab = std::map<std::string, std::int32_t>;
    using SpecialTokens = std::map<std::string, std::int32_t>;

    Qwen3Tokenizer(Vocab vocab,
                   std::vector<std::pair<std::string, std::string>> merges,
                   SpecialTokens special_tokens)
        : vocab_(std::move(vocab)), special_tokens_(std::move(special_tokens)) {
        if (vocab_.empty()) throw std::invalid_argument("Vocabulario vacio");
        std::int32_t max_id = -1;
        for (const auto& item : vocab_) {
            if (item.second < 0) throw std::invalid_argument("ID negativo en vocabulario");
            max_id = std::max(max_id, item.second);
        }
        for (const auto& item : special_tokens_) {
            if (item.first.empty() || item.second < 0)
                throw std::invalid_argument("Token especial invalido");
            const auto found = vocab_.find(item.first);
            if (found != vocab_.end() && found->second != item.second)
                throw std::invalid_argument("Colision entre token normal y especial");
            max_id = std::max(max_id, item.second);
        }
        id_to_token_.resize(static_cast<std::size_t>(max_id) + 1);
        for (const auto& item : vocab_) {
            auto& slot = id_to_token_[static_cast<std::size_t>(item.second)];
            if (!slot.empty() && slot != item.first)
                throw std::invalid_argument("IDs duplicados en vocabulario");
            slot = item.first;
        }
        for (const auto& item : special_tokens_) {
            auto& slot = id_to_token_[static_cast<std::size_t>(item.second)];
            if (!slot.empty() && slot != item.first)
                throw std::invalid_argument("ID especial duplicado");
            slot = item.first;
            special_ids_.insert(item.second);
        }
        for (std::size_t rank = 0; rank < merges.size(); ++rank) {
            const auto& pair = merges[rank];
            if (pair.first.empty() || pair.second.empty())
                throw std::invalid_argument("Merge BPE vacio");
            const auto key = pair_key(pair.first, pair.second);
            if (!merge_ranks_.emplace(key, rank).second)
                throw std::invalid_argument("Merge BPE duplicado");
        }
        byte_encoder_ = tokenizer_detail::make_byte_encoder();
        for (std::size_t byte = 0; byte < byte_encoder_.size(); ++byte) {
            const auto found = vocab_.find(byte_encoder_[byte]);
            if (found == vocab_.end())
                throw std::invalid_argument("Falta byte base en vocabulario BPE");
            byte_decoder_.emplace(byte_encoder_[byte], static_cast<unsigned char>(byte));
        }
        UErrorCode status = U_ZERO_ERROR;
        normalizer_ = icu::Normalizer2::getNFCInstance(status);
        if (U_FAILURE(status) || normalizer_ == nullptr)
            throw std::runtime_error("No se pudo inicializar ICU NFC");
        const std::string pattern =
            R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        status = U_ZERO_ERROR;
        pretokenizer_.reset(icu::RegexPattern::compile(
            icu::UnicodeString::fromUTF8(pattern), 0, status));
        if (U_FAILURE(status) || !pretokenizer_)
            throw std::runtime_error("No se pudo compilar regex Unicode Qwen3");
        std::sort(special_order_.begin(), special_order_.end(),
                  [](const auto& a, const auto& b) {
                      return a.size() > b.size();
                  });
        for (const auto& item : special_tokens_) special_order_.push_back(item.first);
        std::sort(special_order_.begin(), special_order_.end(),
                  [](const auto& a, const auto& b) {
                      return a.size() > b.size();
                  });
    }

    static Qwen3Tokenizer from_files(const std::string& vocab_path,
                                     const std::string& merges_path,
                                     SpecialTokens special_tokens) {
        std::ifstream vocab_file(vocab_path, std::ios::binary);
        if (!vocab_file) throw std::runtime_error("No se pudo abrir vocab.json");
        const std::string vocab_text(
            (std::istreambuf_iterator<char>(vocab_file)),
            std::istreambuf_iterator<char>());
        auto vocab = tokenizer_detail::VocabJsonParser(vocab_text).parse();

        std::ifstream merges_file(merges_path);
        if (!merges_file) throw std::runtime_error("No se pudo abrir merges.txt");
        std::vector<std::pair<std::string, std::string>> merges;
        std::string line;
        while (std::getline(merges_file, line)) {
            if (line.empty() || line[0] == '#') continue;
            const auto separator = line.find(' ');
            if (separator == std::string::npos ||
                line.find(' ', separator + 1) != std::string::npos)
                throw std::runtime_error("Linea merge BPE invalida");
            merges.emplace_back(line.substr(0, separator),
                                line.substr(separator + 1));
        }
        if (!merges_file.eof()) throw std::runtime_error("Error leyendo merges.txt");
        return Qwen3Tokenizer(std::move(vocab), std::move(merges),
                              std::move(special_tokens));
    }

    std::vector<std::int32_t> encode(const std::string& text) const {
        std::vector<std::int32_t> ids;
        std::size_t cursor = 0;
        while (cursor < text.size()) {
            std::size_t next = std::string::npos;
            std::string matched;
            for (const auto& special : special_order_) {
                const auto position = text.find(special, cursor);
                if (position < next ||
                    (position == next && special.size() > matched.size())) {
                    next = position;
                    matched = special;
                }
            }
            if (next == std::string::npos) {
                encode_plain(text.substr(cursor), ids);
                cursor = text.size();
            } else {
                if (next > cursor) encode_plain(text.substr(cursor, next - cursor), ids);
                ids.push_back(special_tokens_.at(matched));
                cursor = next + matched.size();
            }
        }
        return ids;
    }

    std::string decode(const std::vector<std::int32_t>& ids,
                       bool skip_special_tokens = false) const {
        std::string bytes;
        for (const auto id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size() ||
                id_to_token_[static_cast<std::size_t>(id)].empty())
                throw std::out_of_range("ID desconocido al decodificar");
            if (special_ids_.count(id) != 0) {
                if (!skip_special_tokens)
                    bytes += id_to_token_[static_cast<std::size_t>(id)];
                continue;
            }
            const auto points = tokenizer_detail::split_utf8_codepoints(
                id_to_token_[static_cast<std::size_t>(id)]);
            for (const auto& point : points) {
                const auto found = byte_decoder_.find(point);
                if (found == byte_decoder_.end())
                    throw std::runtime_error("Simbolo fuera del alfabeto ByteLevel");
                bytes.push_back(static_cast<char>(found->second));
            }
        }
        return replace_invalid_utf8(bytes);
    }

    std::size_t vocab_size() const noexcept { return vocab_.size() + special_tokens_.size(); }

private:
    Vocab vocab_;
    SpecialTokens special_tokens_;
    std::vector<std::string> id_to_token_;
    std::map<std::string, std::size_t> merge_ranks_;
    std::map<std::string, unsigned char> byte_decoder_;
    std::array<std::string, 256> byte_encoder_;
    std::vector<std::string> special_order_;
    std::map<std::int32_t, bool> special_ids_;
    const icu::Normalizer2* normalizer_ = nullptr;
    std::unique_ptr<icu::RegexPattern> pretokenizer_;

    static std::string pair_key(const std::string& left, const std::string& right) {
        std::string key;
        key.reserve(left.size() + right.size() + 1);
        key += left;
        key.push_back('\0');
        key += right;
        return key;
    }

    static std::string replace_invalid_utf8(const std::string& input) {
        std::string output;
        int32_t i = 0;
        const int32_t length = static_cast<int32_t>(input.size());
        while (i < length) {
            const int32_t begin = i;
            UChar32 cp = 0;
            U8_NEXT(input.data(), i, length, cp);
            if (cp < 0) {
                tokenizer_detail::append_utf8(output, 0xFFFD);
                i = begin + 1;
            } else {
                output.append(input, static_cast<std::size_t>(begin),
                              static_cast<std::size_t>(i - begin));
            }
        }
        return output;
    }

    void encode_plain(const std::string& text, std::vector<std::int32_t>& ids) const {
        if (text.empty()) return;
        UErrorCode status = U_ZERO_ERROR;
        const icu::UnicodeString input = icu::UnicodeString::fromUTF8(text);
        icu::UnicodeString normalized;
        normalizer_->normalize(input, normalized, status);
        if (U_FAILURE(status)) throw std::runtime_error("Error de normalizacion NFC");
        const std::string normalized_utf8 = [&] {
            std::string result;
            normalized.toUTF8String(result);
            return result;
        }();

        status = U_ZERO_ERROR;
        std::unique_ptr<icu::RegexMatcher> matcher(
            pretokenizer_->matcher(normalized, status));
        if (U_FAILURE(status) || !matcher)
            throw std::runtime_error("No se pudo crear matcher Unicode");
        int32_t previous = 0;
        while (matcher->find(status)) {
            const int32_t begin = matcher->start(status);
            const int32_t end = matcher->end(status);
            if (U_FAILURE(status) || begin < previous || end <= begin)
                throw std::runtime_error("Segmento Unicode invalido");
            if (begin > previous) {
                icu::UnicodeString gap = normalized.tempSubStringBetween(previous, begin);
                std::string gap_utf8;
                gap.toUTF8String(gap_utf8);
                encode_pretoken(gap_utf8, ids);
            }
            icu::UnicodeString piece = normalized.tempSubStringBetween(begin, end);
            std::string piece_utf8;
            piece.toUTF8String(piece_utf8);
            encode_pretoken(piece_utf8, ids);
            previous = end;
        }
        if (U_FAILURE(status)) throw std::runtime_error("Error en pretokenizacion Unicode");
        if (previous < normalized.length()) {
            icu::UnicodeString tail = normalized.tempSubString(previous);
            std::string tail_utf8;
            tail.toUTF8String(tail_utf8);
            encode_pretoken(tail_utf8, ids);
        }
        (void)normalized_utf8;
    }

    void encode_pretoken(const std::string& text,
                         std::vector<std::int32_t>& ids) const {
        std::string byte_level;
        for (const unsigned char byte : text)
            byte_level += byte_encoder_[byte];
        auto pieces = tokenizer_detail::split_utf8_codepoints(byte_level);
        while (pieces.size() > 1) {
            std::size_t best_rank = std::numeric_limits<std::size_t>::max();
            for (std::size_t i = 0; i + 1 < pieces.size(); ++i) {
                const auto found = merge_ranks_.find(pair_key(pieces[i], pieces[i + 1]));
                if (found != merge_ranks_.end())
                    best_rank = std::min(best_rank, found->second);
            }
            if (best_rank == std::numeric_limits<std::size_t>::max()) break;
            std::vector<std::string> merged;
            merged.reserve(pieces.size());
            for (std::size_t i = 0; i < pieces.size();) {
                if (i + 1 < pieces.size()) {
                    const auto found = merge_ranks_.find(pair_key(pieces[i], pieces[i + 1]));
                    if (found != merge_ranks_.end() && found->second == best_rank) {
                        merged.push_back(pieces[i] + pieces[i + 1]);
                        i += 2;
                        continue;
                    }
                }
                merged.push_back(std::move(pieces[i]));
                ++i;
            }
            pieces = std::move(merged);
        }
        for (const auto& piece : pieces) {
            const auto found = vocab_.find(piece);
            if (found == vocab_.end())
                throw std::runtime_error("Token BPE ausente del vocabulario");
            ids.push_back(found->second);
        }
    }
};

} // namespace rcc
