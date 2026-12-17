#pragma once

#include "autograd.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {
namespace checkpoint_detail {

template<typename UInt>
void write_little_endian(std::ostream& output, UInt value) {
    static_assert(std::is_unsigned_v<UInt>);
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        output.put(static_cast<char>(value & static_cast<UInt>(0xff)));
        value >>= 8;
    }
    if (!output)
        throw std::runtime_error("Error escribiendo checkpoint");
}

template<typename UInt>
UInt read_little_endian(std::istream& input) {
    static_assert(std::is_unsigned_v<UInt>);
    UInt value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        const int byte = input.get();
        if (byte == std::char_traits<char>::eof())
            throw std::runtime_error("Checkpoint truncado");
        value |= static_cast<UInt>(
            static_cast<unsigned char>(byte)
        ) << (8 * i);
    }
    return value;
}

template<typename T>
void write_scalar(std::ostream& output, T value) {
    using Bits = std::conditional_t<sizeof(T) == 4,
                                    std::uint32_t, std::uint64_t>;
    Bits bits = 0;
    std::memcpy(&bits, &value, sizeof(T));
    write_little_endian(output, bits);
}

template<typename T>
T read_scalar(std::istream& input) {
    using Bits = std::conditional_t<sizeof(T) == 4,
                                    std::uint32_t, std::uint64_t>;
    const Bits bits = read_little_endian<Bits>(input);
    T value{};
    std::memcpy(&value, &bits, sizeof(T));
    return value;
}

template<typename T>
constexpr std::uint32_t dtype_code() {
    if constexpr (std::is_same_v<T, float>) return 1;
    else if constexpr (std::is_same_v<T, double>) return 2;
    else return 0;
}

} // namespace checkpoint_detail

// Guarda los valores y formas de una colección de parámetros.
// El archivo es versionado y serializa los escalares en little-endian.
template<typename T>
void save_checkpoint(
    const std::string& path,
    const std::vector<Variable<T>>& parameters
) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Checkpoint soporta float32 y float64");
    if (path.empty())
        throw std::invalid_argument("Ruta de checkpoint vacia");
    if (parameters.empty())
        throw std::invalid_argument("No hay parametros para guardar");

    const std::string temporary_path = path + ".tmp";
    {
        std::ofstream output(
            temporary_path, std::ios::binary | std::ios::trunc
        );
        if (!output)
            throw std::runtime_error("No se pudo crear checkpoint temporal");

        const char magic[8] = {'R', 'C', 'C', 'C', 'K', 'P', 'T', '1'};
        output.write(magic, sizeof(magic));
        checkpoint_detail::write_little_endian<std::uint32_t>(output, 1);
        checkpoint_detail::write_little_endian<std::uint32_t>(
            output, checkpoint_detail::dtype_code<T>()
        );
        checkpoint_detail::write_little_endian<std::uint64_t>(
            output, static_cast<std::uint64_t>(parameters.size())
        );

        for (const auto& parameter : parameters) {
            const auto& data = parameter.data();
            checkpoint_detail::write_little_endian<std::uint64_t>(
                output, static_cast<std::uint64_t>(data.dimensions())
            );
            for (const auto dimension : data.shape())
                checkpoint_detail::write_little_endian<std::uint64_t>(
                    output, static_cast<std::uint64_t>(dimension)
                );
            checkpoint_detail::write_little_endian<std::uint64_t>(
                output, static_cast<std::uint64_t>(data.size())
            );
            for (std::size_t i = 0; i < data.size(); ++i) {
                const auto index = unravel_index(i, data.shape());
                checkpoint_detail::write_scalar(output, data.at(index));
            }
        }

        output.flush();
        if (!output)
            throw std::runtime_error("Error finalizando checkpoint");
    }

    if (std::rename(temporary_path.c_str(), path.c_str()) != 0) {
        std::remove(temporary_path.c_str());
        throw std::runtime_error("No se pudo publicar checkpoint");
    }
}

// Carga de forma transaccional: valida el archivo completo antes de mutar
// cualquiera de los parámetros destino.
template<typename T>
void load_checkpoint(
    const std::string& path,
    std::vector<Variable<T>>& parameters
) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Checkpoint soporta float32 y float64");
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("No se pudo abrir checkpoint");

    char magic[8]{};
    input.read(magic, sizeof(magic));
    const char expected_magic[8] = {
        'R', 'C', 'C', 'C', 'K', 'P', 'T', '1'
    };
    if (!input || std::memcmp(magic, expected_magic, sizeof(magic)) != 0)
        throw std::runtime_error("Firma de checkpoint invalida");

    const auto version =
        checkpoint_detail::read_little_endian<std::uint32_t>(input);
    const auto dtype =
        checkpoint_detail::read_little_endian<std::uint32_t>(input);
    const auto count =
        checkpoint_detail::read_little_endian<std::uint64_t>(input);

    if (version != 1)
        throw std::runtime_error("Version de checkpoint no soportada");
    if (dtype != checkpoint_detail::dtype_code<T>())
        throw std::invalid_argument("dtype de checkpoint incompatible");
    if (count != parameters.size())
        throw std::invalid_argument("Cantidad de parametros incompatible");

    std::vector<std::vector<T>> loaded_values;
    loaded_values.reserve(parameters.size());

    for (std::size_t p = 0; p < parameters.size(); ++p) {
        const auto rank =
            checkpoint_detail::read_little_endian<std::uint64_t>(input);
        if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
            if (rank > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max()))
                throw std::overflow_error("Rank de checkpoint demasiado grande");
        }
        if (rank != parameters[p].data().dimensions())
            throw std::invalid_argument("Rank de parametro incompatible");

        std::vector<std::size_t> shape;
        shape.reserve(static_cast<std::size_t>(rank));
        for (std::uint64_t d = 0; d < rank; ++d) {
            const auto dimension =
                checkpoint_detail::read_little_endian<std::uint64_t>(input);
            if (dimension > std::numeric_limits<std::size_t>::max())
                throw std::overflow_error("Dimension de checkpoint demasiado grande");
            shape.push_back(static_cast<std::size_t>(dimension));
        }

        const auto elements =
            checkpoint_detail::read_little_endian<std::uint64_t>(input);
        if (shape != parameters[p].data().shape() ||
            elements != checked_product(shape))
            throw std::invalid_argument("Forma de parametro incompatible");

        std::vector<T> values;
        values.reserve(static_cast<std::size_t>(elements));
        for (std::uint64_t i = 0; i < elements; ++i)
            values.push_back(checkpoint_detail::read_scalar<T>(input));
        loaded_values.push_back(std::move(values));
    }

    if (input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Datos sobrantes en checkpoint");

    for (std::size_t p = 0; p < parameters.size(); ++p) {
        auto& data = parameters[p].mutable_data();
        for (std::size_t i = 0; i < data.size(); ++i) {
            const auto index = unravel_index(i, data.shape());
            data.at(index) = loaded_values[p][i];
        }
    }
}

} // namespace rcc
