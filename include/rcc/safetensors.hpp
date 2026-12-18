#pragma once

#include "json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rcc {
namespace io {

enum class SafeTensorDType {
    F64, F32, F16, BF16, I64, I32, I16, I8, U8, BOOL
};

inline SafeTensorDType parse_safetensors_dtype(const std::string& name) {
    if (name == "F64") return SafeTensorDType::F64;
    if (name == "F32") return SafeTensorDType::F32;
    if (name == "F16") return SafeTensorDType::F16;
    if (name == "BF16") return SafeTensorDType::BF16;
    if (name == "I64") return SafeTensorDType::I64;
    if (name == "I32") return SafeTensorDType::I32;
    if (name == "I16") return SafeTensorDType::I16;
    if (name == "I8") return SafeTensorDType::I8;
    if (name == "U8") return SafeTensorDType::U8;
    if (name == "BOOL") return SafeTensorDType::BOOL;
    throw std::invalid_argument("Safetensors dtype not supported: " + name);
}

inline std::size_t safetensors_dtype_size(SafeTensorDType dtype) {
    switch (dtype) {
        case SafeTensorDType::F64:
        case SafeTensorDType::I64: return 8;
        case SafeTensorDType::F32:
        case SafeTensorDType::I32: return 4;
        case SafeTensorDType::F16:
        case SafeTensorDType::BF16:
        case SafeTensorDType::I16: return 2;
        case SafeTensorDType::I8:
        case SafeTensorDType::U8:
        case SafeTensorDType::BOOL: return 1;
    }
    throw std::logic_error("Invalid Safetensors dtype");
}

struct SafeTensorInfo {
    SafeTensorDType dtype;
    std::string dtype_name;
    std::vector<std::size_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;

    std::size_t elements() const { return checked_elements(shape); }
    std::uint64_t nbytes() const { return end - begin; }

private:
    static std::size_t checked_elements(const std::vector<std::size_t>& shape) {
        std::size_t count = 1;
        for (const auto dimension : shape) {
            if (dimension == 0) return 0;
            if (count > std::numeric_limits<std::size_t>::max() / dimension)
                throw std::overflow_error("Safetensors shape product overflow");
            count *= dimension;
        }
        return count;
    }
};

class SafeTensorFile {
public:
    explicit SafeTensorFile(const std::string& path,
                            std::uint64_t max_header_bytes = 100000000)
        : path_(path) {
        std::ifstream input(path_, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open Safetensors file: " + path_);

        input.seekg(0, std::ios::end);
        const auto end_position = input.tellg();
        if (end_position < std::streampos(8))
            throw std::runtime_error("Safetensors file is shorter than 8-byte prefix");
        const auto file_end = static_cast<std::streamoff>(end_position);
        if (file_end < 8)
            throw std::runtime_error("Invalid Safetensors file size");
        file_size_ = static_cast<std::uint64_t>(file_end);
        input.seekg(0, std::ios::beg);

        unsigned char length_bytes[8]{};
        input.read(reinterpret_cast<char*>(length_bytes), sizeof(length_bytes));
        if (!input) throw std::runtime_error("Cannot read Safetensors header length");
        std::uint64_t header_length = 0;
        for (unsigned i = 0; i < 8; ++i)
            header_length |= static_cast<std::uint64_t>(length_bytes[i]) << (8 * i);

        if (header_length == 0 || header_length > max_header_bytes)
            throw std::length_error("Safetensors header length outside configured limit");
        if (header_length > file_size_ - 8)
            throw std::runtime_error("Safetensors header extends beyond end of file");
        if (header_length > static_cast<std::uint64_t>(
                std::numeric_limits<std::streamsize>::max()))
            throw std::length_error("Safetensors header cannot fit streamsize");

        std::string header(static_cast<std::size_t>(header_length), '\0');
        input.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (!input) throw std::runtime_error("Truncated Safetensors JSON header");
        if (header.front() != '{')
            throw std::invalid_argument("Safetensors header must begin with '{'");
        while (!header.empty() && header.back() == ' ') header.pop_back();
        if (header.empty() || header.back() != '}')
            throw std::invalid_argument("Safetensors header padding is invalid");

        const auto root = json::Parser(header).parse();
        if (!root.is_object()) throw std::invalid_argument("Safetensors header must be an object");
        data_start_ = 8 + header_length;
        data_size_ = file_size_ - data_start_;

        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        for (const auto& entry : root.as_object()) {
            if (entry.first == "__metadata__") {
                if (!entry.second.is_object())
                    throw std::invalid_argument("Safetensors __metadata__ must be an object");
                for (const auto& item : entry.second.as_object()) {
                    if (!item.second.is_string())
                        throw std::invalid_argument("Safetensors metadata values must be strings");
                    metadata_.emplace(item.first, item.second.as_string());
                }
                continue;
            }
            const auto& descriptor = entry.second;
            if (!descriptor.is_object())
                throw std::invalid_argument("Safetensors tensor descriptor must be an object");
            for (const auto& field : descriptor.as_object()) {
                if (field.first != "dtype" && field.first != "shape" &&
                    field.first != "data_offsets")
                    throw std::invalid_argument("Unknown Safetensors tensor descriptor field: " + field.first);
            }
            const auto& dtype_value = descriptor.at("dtype");
            const auto& shape_value = descriptor.at("shape");
            const auto& offsets_value = descriptor.at("data_offsets");
            if (!dtype_value.is_string() || !shape_value.is_array() ||
                !offsets_value.is_array() || offsets_value.as_array().size() != 2)
                throw std::invalid_argument("Malformed Safetensors tensor descriptor");

            SafeTensorInfo info;
            info.dtype_name = dtype_value.as_string();
            info.dtype = parse_safetensors_dtype(info.dtype_name);
            for (const auto& dimension : shape_value.as_array()) {
                const auto value = unsigned_integer(dimension, "shape dimension");
                if (value > std::numeric_limits<std::size_t>::max())
                    throw std::overflow_error("Safetensors dimension exceeds size_t");
                info.shape.push_back(static_cast<std::size_t>(value));
            }
            info.begin = unsigned_integer(offsets_value.as_array()[0], "data offset");
            info.end = unsigned_integer(offsets_value.as_array()[1], "data offset");
            if (info.end < info.begin || info.end > data_size_)
                throw std::out_of_range("Safetensors tensor data range outside data section");

            const auto elements = info.elements();
            const auto width = safetensors_dtype_size(info.dtype);
            if (elements > std::numeric_limits<std::uint64_t>::max() / width)
                throw std::overflow_error("Safetensors tensor byte size overflow");
            const auto expected_bytes = static_cast<std::uint64_t>(elements) * width;
            if (info.end - info.begin != expected_bytes)
                throw std::invalid_argument("Safetensors shape/dtype byte count mismatch: " + entry.first);
            if (!tensors_.emplace(entry.first, std::move(info)).second)
                throw std::invalid_argument("Duplicate Safetensors tensor name");
            ranges.emplace_back(tensors_.at(entry.first).begin,
                                tensors_.at(entry.first).end);
        }

        std::sort(ranges.begin(), ranges.end());
        std::uint64_t covered = 0;
        for (const auto& range : ranges) {
            if (range.first != covered)
                throw std::invalid_argument(range.first < covered
                    ? "Overlapping Safetensors tensor ranges"
                    : "Unindexed bytes in Safetensors data section");
            covered = range.second;
        }
        if (covered != data_size_)
            throw std::invalid_argument("Safetensors data section is not fully indexed");
    }

    const std::map<std::string, SafeTensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    const SafeTensorInfo& tensor(const std::string& name) const {
        const auto found = tensors_.find(name);
        if (found == tensors_.end()) throw std::out_of_range("Safetensors tensor missing: " + name);
        return found->second;
    }
    std::uint64_t data_start() const { return data_start_; }
    std::uint64_t data_size() const { return data_size_; }
    std::uint64_t file_size() const { return file_size_; }

    std::vector<float> read_f32(const std::string& name,
                                std::size_t max_elements = 100000000) const {
        const auto count = tensor(name).elements();
        return read_f32_slice(name, 0, count, max_elements);
    }

    // Read a contiguous element range without materializing the full tensor.
    // Sparse sample files may omit unrequested payload ranges.
    std::vector<float> read_f32_slice(
        const std::string& name,
        std::size_t element_offset,
        std::size_t count,
        std::size_t max_elements = 100000000
    ) const {
        const auto& info = tensor(name);
        if (info.dtype != SafeTensorDType::BF16 &&
            info.dtype != SafeTensorDType::F32)
            throw std::invalid_argument("read_f32_slice accepts only BF16 or F32 tensors");
        const auto total_elements = info.elements();
        if (element_offset > total_elements ||
            count > total_elements - element_offset)
            throw std::out_of_range("Safetensors tensor slice is outside element range");
        if (count > max_elements)
            throw std::length_error("Safetensors tensor slice exceeds max_elements");
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
            throw std::overflow_error("Decoded tensor allocation overflow");

        const std::uint64_t element_width =
            static_cast<std::uint64_t>(safetensors_dtype_size(info.dtype));
        if (static_cast<std::uint64_t>(element_offset) >
            std::numeric_limits<std::uint64_t>::max() / element_width)
            throw std::overflow_error("Safetensors slice offset overflow");
        const auto relative_offset =
            static_cast<std::uint64_t>(element_offset) * element_width;
        if (relative_offset > info.nbytes() ||
            static_cast<std::uint64_t>(count) >
                (info.nbytes() - relative_offset) / element_width)
            throw std::out_of_range("Safetensors tensor slice exceeds payload");

        const auto tensor_absolute = data_start_ + info.begin;
        if (relative_offset > std::numeric_limits<std::uint64_t>::max() -
                                  tensor_absolute)
            throw std::overflow_error("Safetensors absolute offset overflow");
        const auto absolute = tensor_absolute + relative_offset;
        if (absolute > static_cast<std::uint64_t>(
                std::numeric_limits<std::streamoff>::max()))
            throw std::overflow_error("Safetensors file offset exceeds streamoff");
        if (count > static_cast<std::size_t>(
                std::numeric_limits<std::streamsize>::max()) / element_width)
            throw std::length_error("Safetensors slice exceeds streamsize");

        std::ifstream input(path_, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot reopen Safetensors file");
        input.seekg(static_cast<std::streamoff>(absolute), std::ios::beg);
        if (!input) throw std::runtime_error("Cannot seek to Safetensors tensor slice");

        std::vector<float> output(count);
        if (info.dtype == SafeTensorDType::F32) {
            for (auto& value : output) {
                unsigned char bytes[4]{};
                input.read(reinterpret_cast<char*>(bytes), 4);
                if (!input) throw std::runtime_error("Truncated F32 tensor slice");
                const std::uint32_t bits =
                    static_cast<std::uint32_t>(bytes[0]) |
                    (static_cast<std::uint32_t>(bytes[1]) << 8) |
                    (static_cast<std::uint32_t>(bytes[2]) << 16) |
                    (static_cast<std::uint32_t>(bytes[3]) << 24);
                std::memcpy(&value, &bits, sizeof(value));
            }
        } else {
            for (auto& value : output) {
                unsigned char bytes[2]{};
                input.read(reinterpret_cast<char*>(bytes), 2);
                if (!input) throw std::runtime_error("Truncated BF16 tensor slice");
                const std::uint32_t bits =
                    (static_cast<std::uint32_t>(bytes[0]) |
                     (static_cast<std::uint32_t>(bytes[1]) << 8)) << 16;
                std::memcpy(&value, &bits, sizeof(value));
            }
        }
        return output;
    }

private:
    std::string path_;
    std::uint64_t file_size_ = 0;
    std::uint64_t data_start_ = 0;
    std::uint64_t data_size_ = 0;
    std::map<std::string, SafeTensorInfo> tensors_;
    std::map<std::string, std::string> metadata_;

    static std::uint64_t unsigned_integer(const json::Value& value,
                                          const char* field) {
        if (!value.is_integer() || value.as_integer() < 0)
            throw std::invalid_argument(std::string("Safetensors ") + field +
                                        " must be a non-negative integer");
        return static_cast<std::uint64_t>(value.as_integer());
    }
};

} // namespace io
} // namespace rcc
