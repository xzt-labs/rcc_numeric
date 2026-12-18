#pragma once

#include <cctype>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace rcc {
namespace json {

class Value {
public:
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value>;
    using Storage = std::variant<std::nullptr_t, bool, std::int64_t,
                                 double, std::string, Array, Object>;

    Value() : value_(nullptr) {}
    explicit Value(Storage value) : value_(std::move(value)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
    bool is_bool() const { return std::holds_alternative<bool>(value_); }
    bool is_integer() const { return std::holds_alternative<std::int64_t>(value_); }
    bool is_number() const { return is_integer() || std::holds_alternative<double>(value_); }
    bool is_string() const { return std::holds_alternative<std::string>(value_); }
    bool is_array() const { return std::holds_alternative<Array>(value_); }
    bool is_object() const { return std::holds_alternative<Object>(value_); }

    bool as_bool() const { return get<bool>("boolean"); }
    std::int64_t as_integer() const { return get<std::int64_t>("integer"); }
    double as_number() const {
        if (is_integer()) return static_cast<double>(as_integer());
        return get<double>("number");
    }
    const std::string& as_string() const { return get<std::string>("string"); }
    const Array& as_array() const { return get<Array>("array"); }
    const Object& as_object() const { return get<Object>("object"); }

    const Value& at(const std::string& key) const {
        const auto& object = as_object();
        const auto found = object.find(key);
        if (found == object.end()) throw std::out_of_range("JSON key missing: " + key);
        return found->second;
    }
    const Value* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto found = as_object().find(key);
        return found == as_object().end() ? nullptr : &found->second;
    }

private:
    Storage value_;
    template<class T> const T& get(const char* expected) const {
        const auto* result = std::get_if<T>(&value_);
        if (!result) throw std::invalid_argument(std::string("JSON value is not ") + expected);
        return *result;
    }
};

class Parser {
public:
    explicit Parser(const std::string& input, std::size_t max_depth = 128)
        : input_(input), max_depth_(max_depth) {}

    Value parse() {
        validate_utf8();
        skip_space();
        auto result = parse_value(0);
        skip_space();
        if (position_ != input_.size()) fail("trailing JSON data");
        return result;
    }

private:
    const std::string& input_;
    std::size_t position_ = 0;
    std::size_t max_depth_;

    [[noreturn]] void fail(const char* message) const {
        throw std::invalid_argument(std::string("Invalid JSON at byte ") +
                                    std::to_string(position_) + ": " + message);
    }
    void validate_utf8() {
        std::size_t i = 0;
        while (i < input_.size()) {
            const auto lead = static_cast<unsigned char>(input_[i]);
            if (lead <= 0x7f) { ++i; continue; }
            std::size_t count = 0;
            std::uint32_t codepoint = 0;
            std::uint32_t minimum = 0;
            if (lead >= 0xc2 && lead <= 0xdf) {
                count = 2; codepoint = lead & 0x1f; minimum = 0x80;
            } else if (lead >= 0xe0 && lead <= 0xef) {
                count = 3; codepoint = lead & 0x0f; minimum = 0x800;
            } else if (lead >= 0xf0 && lead <= 0xf4) {
                count = 4; codepoint = lead & 0x07; minimum = 0x10000;
            } else {
                position_ = i; fail("invalid UTF-8 leading byte");
            }
            if (input_.size() - i < count) {
                position_ = i; fail("truncated UTF-8 sequence");
            }
            for (std::size_t j = 1; j < count; ++j) {
                const auto next = static_cast<unsigned char>(input_[i + j]);
                if ((next & 0xc0) != 0x80) {
                    position_ = i + j; fail("invalid UTF-8 continuation byte");
                }
                codepoint = (codepoint << 6) | (next & 0x3f);
            }
            if (codepoint < minimum || codepoint > 0x10ffff ||
                (codepoint >= 0xd800 && codepoint <= 0xdfff)) {
                position_ = i; fail("non-scalar or non-canonical UTF-8 sequence");
            }
            i += count;
        }
    }
    void skip_space() {
        while (position_ < input_.size() &&
               (input_[position_] == ' ' || input_[position_] == '\t' ||
                input_[position_] == '\n' || input_[position_] == '\r'))
            ++position_;
    }
    bool consume(char c) {
        if (position_ < input_.size() && input_[position_] == c) {
            ++position_;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) fail("unexpected character");
    }
    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp <= 0x7f) out.push_back(static_cast<char>(cp));
        else if (cp <= 0x7ff) {
            out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        } else if (cp <= 0xffff) {
            out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        } else {
            out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        }
    }
    std::uint32_t hex4() {
        if (input_.size() - position_ < 4) fail("short unicode escape");
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = input_[position_++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<unsigned>(c - 'A' + 10);
            else fail("invalid unicode escape");
        }
        return value;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (position_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[position_++]);
            if (c == '"') return out;
            if (c < 0x20) fail("unescaped control character");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (position_ == input_.size()) fail("unfinished escape");
            const char escaped = input_[position_++];
            switch (escaped) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        if (input_.size() - position_ < 6 ||
                            input_[position_] != '\\' || input_[position_ + 1] != 'u')
                            fail("unpaired high surrogate");
                        position_ += 2;
                        const auto low = hex4();
                        if (low < 0xdc00 || low > 0xdfff) fail("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        fail("unpaired low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown string escape");
            }
        }
        fail("unterminated string");
    }
    Value parse_number() {
        const std::size_t begin = position_;
        consume('-');
        if (consume('0')) {
            if (position_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[position_])))
                fail("leading zero");
        } else {
            if (position_ == input_.size() || input_[position_] < '1' || input_[position_] > '9')
                fail("invalid number");
            while (position_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[position_]))) ++position_;
        }
        bool floating = false;
        if (consume('.')) {
            floating = true;
            const auto start = position_;
            while (position_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[position_]))) ++position_;
            if (start == position_) fail("invalid fraction");
        }
        if (position_ < input_.size() && (input_[position_] == 'e' || input_[position_] == 'E')) {
            floating = true;
            ++position_;
            if (position_ < input_.size() && (input_[position_] == '+' || input_[position_] == '-')) ++position_;
            const auto start = position_;
            while (position_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[position_]))) ++position_;
            if (start == position_) fail("invalid exponent");
        }
        const auto token = input_.substr(begin, position_ - begin);
        if (!floating) {
            try {
                std::size_t used = 0;
                const auto value = std::stoll(token, &used);
                if (used == token.size()) return Value(Value::Storage(static_cast<std::int64_t>(value)));
            } catch (const std::exception&) {}
        }
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(value)) fail("number out of range");
        return Value(Value::Storage(value));
    }
    Value parse_value(std::size_t depth) {
        if (depth > max_depth_) fail("maximum nesting depth exceeded");
        skip_space();
        if (position_ == input_.size()) fail("unexpected end");
        const char c = input_[position_];
        if (c == '"') return Value(Value::Storage(parse_string()));
        if (c == '{') {
            ++position_;
            Value::Object object;
            skip_space();
            if (consume('}')) return Value(Value::Storage(std::move(object)));
            for (;;) {
                skip_space();
                if (position_ == input_.size() || input_[position_] != '"') fail("object key must be string");
                auto key = parse_string();
                skip_space();
                expect(':');
                auto value = parse_value(depth + 1);
                if (!object.emplace(std::move(key), std::move(value)).second)
                    fail("duplicate object key");
                skip_space();
                if (consume('}')) break;
                expect(',');
            }
            return Value(Value::Storage(std::move(object)));
        }
        if (c == '[') {
            ++position_;
            Value::Array array;
            skip_space();
            if (consume(']')) return Value(Value::Storage(std::move(array)));
            for (;;) {
                array.push_back(parse_value(depth + 1));
                skip_space();
                if (consume(']')) break;
                expect(',');
            }
            return Value(Value::Storage(std::move(array)));
        }
        if (input_.compare(position_, 4, "true") == 0) {
            position_ += 4; return Value(Value::Storage(true));
        }
        if (input_.compare(position_, 5, "false") == 0) {
            position_ += 5; return Value(Value::Storage(false));
        }
        if (input_.compare(position_, 4, "null") == 0) {
            position_ += 4; return Value();
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail("invalid value");
    }
};

} // namespace json
} // namespace rcc
