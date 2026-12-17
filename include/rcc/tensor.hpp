#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace rcc {

template<typename T>
inline constexpr bool is_supported_tensor_dtype_v =
    std::is_same_v<T, float> ||
    std::is_same_v<T, double> ||
    std::is_same_v<T, std::int32_t> ||
    std::is_same_v<T, std::int64_t>;

template<typename T>
std::string dtype_name() {
    if constexpr (std::is_same_v<T, float>) return "float32";
    if constexpr (std::is_same_v<T, double>) return "float64";
    if constexpr (std::is_same_v<T, std::int32_t>) return "int32";
    if constexpr (std::is_same_v<T, std::int64_t>) return "int64";
    throw std::logic_error("Tipo no soportado");
}

inline std::size_t checked_product(
    const std::vector<std::size_t>& shape
) {
    // Cualquier dimension cero hace que el tensor tenga cero
    // elementos, sin importar el tamaño de las otras dimensiones.
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
        return 0;

    std::size_t result = 1;

    for (const auto dim : shape) {
        if (result > std::numeric_limits<std::size_t>::max() / dim)
            throw std::overflow_error("Dimensiones demasiado grandes");

        result *= dim;
    }

    return result;
}

template<typename T>
class Tensor {
    static_assert(is_supported_tensor_dtype_v<T>,
                  "Tensor solo admite float, double, int32_t e int64_t");

private:
    static std::ptrdiff_t checked_to_ptrdiff(std::size_t value) {
        if (value > static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Indice demasiado grande");

        return static_cast<std::ptrdiff_t>(value);
    }

    static std::ptrdiff_t checked_add(
        std::ptrdiff_t a,
        std::ptrdiff_t b
    ) {
        const auto max = std::numeric_limits<std::ptrdiff_t>::max();
        const auto min = std::numeric_limits<std::ptrdiff_t>::min();

        if ((b > 0 && a > max - b) ||
            (b < 0 && a < min - b))
            throw std::overflow_error("Desbordamiento al sumar offsets");

        return a + b;
    }

    static std::ptrdiff_t checked_mul_nonnegative(
        std::ptrdiff_t a,
        std::size_t b
    ) {
        if (a < 0)
            throw std::logic_error("Stride negativo no soportado");

        if (a == 0 || b == 0)
            return 0;

        const auto max =
            std::numeric_limits<std::ptrdiff_t>::max();

        if (b > static_cast<std::size_t>(max / a))
            throw std::overflow_error(
                "Desbordamiento al multiplicar offsets"
            );

        return a * static_cast<std::ptrdiff_t>(b);
    }

    std::shared_ptr<std::vector<T>> storage_;
    std::vector<std::size_t> shape_;
    std::vector<std::ptrdiff_t> strides_;
    std::ptrdiff_t offset_ = 0;

    Tensor(
        std::shared_ptr<std::vector<T>> storage,
        std::vector<std::size_t> shape,
        std::vector<std::ptrdiff_t> strides,
        std::ptrdiff_t offset
    )
        : storage_(std::move(storage)),
          shape_(std::move(shape)),
          strides_(std::move(strides)),
          offset_(offset) {}

    static std::vector<std::ptrdiff_t> make_strides(
        const std::vector<std::size_t>& shape
    ) {
        std::vector<std::ptrdiff_t> result(shape.size(), 0);

        if (std::find(shape.begin(), shape.end(), 0) != shape.end())
            return result;

        std::size_t stride = sizeof(T);

        for (std::size_t i = shape.size(); i-- > 0;) {
            if (stride > static_cast<std::size_t>(
                    std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error("Stride demasiado grande");

            result[i] = static_cast<std::ptrdiff_t>(stride);

            if (stride > std::numeric_limits<std::size_t>::max() / shape[i])
                throw std::overflow_error("Stride demasiado grande");

            stride *= shape[i];
        }

        return result;
    }

public:
    explicit Tensor(std::vector<std::size_t> shape)
        : storage_(std::make_shared<std::vector<T>>(
              checked_product(shape))),
          shape_(std::move(shape)),
          strides_(make_strides(shape_)) {}

    Tensor(
        std::vector<std::size_t> shape,
        std::vector<T> values
    )
        : storage_(std::make_shared<std::vector<T>>(
              std::move(values))),
          shape_(std::move(shape)),
          strides_(make_strides(shape_)) {

        if (storage_->size() != checked_product(shape_))
            throw std::invalid_argument(
                "La cantidad de datos no coincide con shape"
            );
    }

    std::size_t dimensions() const {
        return shape_.size();
    }

    std::size_t size() const {
        return checked_product(shape_);
    }

    std::size_t nbytes() const {
        const std::size_t elements = size();

        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::overflow_error("Tamaño en bytes demasiado grande");

        return elements * sizeof(T);
    }

    const std::vector<std::size_t>& shape() const {
        return shape_;
    }

    const std::vector<std::ptrdiff_t>& strides() const {
        return strides_;
    }

    std::string dtype() const {
        return dtype_name<T>();
    }

    bool is_contiguous() const {
        if (size() == 0) return true;

        std::size_t expected = sizeof(T);

        for (std::size_t i = shape_.size(); i-- > 0;) {
            if (shape_[i] > 1 &&
                strides_[i] != static_cast<std::ptrdiff_t>(expected))
                return false;

            if (shape_[i] != 0 &&
                expected > std::numeric_limits<std::size_t>::max() / shape_[i])
                throw std::overflow_error("Stride demasiado grande");

            expected *= shape_[i];
        }

        return true;
    }

    T& at(const std::vector<std::size_t>& indices) {
        if (indices.size() != dimensions())
            throw std::invalid_argument("Cantidad de indices incorrecta");

        std::ptrdiff_t position = offset_;

        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= shape_[i])
                throw std::out_of_range("Indice fuera de rango");

            const auto stride_elements =
                strides_[i] / static_cast<std::ptrdiff_t>(sizeof(T));

            const auto displacement =
                checked_mul_nonnegative(stride_elements, indices[i]);

            position = checked_add(position, displacement);
        }

        if (position < 0 ||
            static_cast<std::size_t>(position) >= storage_->size())
            throw std::out_of_range("Direccion fuera del almacenamiento");

        return storage_->at(static_cast<std::size_t>(position));
    }

    const T& at(const std::vector<std::size_t>& indices) const {
        return const_cast<Tensor*>(this)->at(indices);
    }

    void fill(T value) {
        if (size() == 0)
            return;

        if (is_contiguous()) {
            auto first = storage_->begin() + offset_;
            std::fill(first, first + size(), value);
            return;
        }

        // Las vistas transpuestas o con saltos no ocupan un bloque
        // contiguo. Recorrer sus indices logicos evita sobrescribir
        // elementos ajenos a la vista.
        std::vector<std::size_t> indices(dimensions(), 0);

        for (std::size_t flat = 0; flat < size(); ++flat) {
            std::size_t remainder = flat;

            for (std::size_t axis = dimensions(); axis > 0; --axis) {
                const std::size_t dim = shape_[axis - 1];
                indices[axis - 1] = remainder % dim;
                remainder /= dim;
            }

            at(indices) = value;
        }
    }

    Tensor transpose(const std::vector<std::size_t>& axes) const {
        if (axes.size() != dimensions()) throw std::invalid_argument("Cantidad de ejes incorrecta");
        std::vector<bool> used(dimensions(), false);
        std::vector<std::size_t> ns;
        std::vector<std::ptrdiff_t> st;
        for (auto axis : axes) {
            if (axis >= dimensions() || used[axis]) throw std::invalid_argument("Ejes invalidos");
            used[axis] = true;
            ns.push_back(shape_[axis]);
            st.push_back(strides_[axis]);
        }
        return Tensor(storage_, ns, st, offset_);
    }
    Tensor transpose() const {
        std::vector<std::size_t> axes(dimensions());
        for (std::size_t i=0; i<dimensions(); ++i) axes[i]=dimensions()-1-i;
        return transpose(axes);
    }


    Tensor expand_dims(std::ptrdiff_t axis) const {
        const std::size_t rank = dimensions();

        if (rank >= static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Demasiadas dimensiones");

        const auto max_axis = static_cast<std::ptrdiff_t>(rank + 1);

        if (axis < 0)
            axis += max_axis;

        if (axis < 0 || axis >= max_axis)
            throw std::out_of_range("Eje fuera de rango");

        const auto position = static_cast<std::size_t>(axis);
        auto new_shape = shape_;
        auto new_strides = strides_;

        const std::ptrdiff_t new_stride =
            position < rank ? strides_[position]
                            : static_cast<std::ptrdiff_t>(sizeof(T));

        new_shape.insert(new_shape.begin() + position, 1);
        new_strides.insert(new_strides.begin() + position, new_stride);

        return Tensor(storage_, new_shape, new_strides, offset_);
    }

    Tensor squeeze() const {
        std::vector<std::size_t> new_shape;
        std::vector<std::ptrdiff_t> new_strides;

        for (std::size_t i = 0; i < dimensions(); ++i) {
            if (shape_[i] != 1) {
                new_shape.push_back(shape_[i]);
                new_strides.push_back(strides_[i]);
            }
        }

        return Tensor(storage_, new_shape, new_strides, offset_);
    }

    Tensor squeeze(const std::vector<std::ptrdiff_t>& axes) const {
        const std::size_t rank = dimensions();

        if (rank > static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Demasiadas dimensiones");

        std::vector<bool> remove(rank, false);

        for (auto axis : axes) {
            if (axis < 0)
                axis += static_cast<std::ptrdiff_t>(rank);

            if (axis < 0 || axis >= static_cast<std::ptrdiff_t>(rank))
                throw std::invalid_argument("Eje fuera de rango");

            const auto position = static_cast<std::size_t>(axis);

            if (remove[position])
                throw std::invalid_argument("Eje duplicado");

            if (shape_[position] != 1)
                throw std::invalid_argument(
                    "No se puede eliminar un eje cuya dimension no sea 1");

            remove[position] = true;
        }

        std::vector<std::size_t> new_shape;
        std::vector<std::ptrdiff_t> new_strides;

        for (std::size_t i = 0; i < rank; ++i) {
            if (!remove[i]) {
                new_shape.push_back(shape_[i]);
                new_strides.push_back(strides_[i]);
            }
        }

        return Tensor(storage_, new_shape, new_strides, offset_);
    }

    Tensor squeeze(std::ptrdiff_t axis) const {
        if (dimensions() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Demasiadas dimensiones");
        const auto rank = static_cast<std::ptrdiff_t>(dimensions());
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            throw std::out_of_range("Eje fuera de rango");
        return squeeze(std::vector<std::ptrdiff_t>{axis});
    }

    Tensor reshape(const std::vector<std::ptrdiff_t>& requested) const {
        if (!is_contiguous()) throw std::logic_error("reshape requiere contigüidad");
        std::vector<std::size_t> shape;
        shape.reserve(requested.size());
        bool infer = false;
        std::size_t infer_at = 0;
        for (std::size_t i = 0; i < requested.size(); ++i) {
            if (requested[i] == -1) {
                if (infer) throw std::invalid_argument("Dos dimensiones inferidas");
                infer = true;
                infer_at = i;
                shape.push_back(1);
            } else {
                if (requested[i] < 0) throw std::invalid_argument("Dimensión negativa");
                shape.push_back(static_cast<std::size_t>(requested[i]));
            }
        }
        if (infer) {
            const auto known = checked_product(shape);
            if (known == 0 || size() % known != 0)
                throw std::invalid_argument("Dimensión inferida ambigua o incompatible");
            shape[infer_at] = size() / known;
        }
        if (checked_product(shape) != size())
            throw std::invalid_argument("reshape cambia el número de elementos");
        return Tensor(storage_, shape, make_strides(shape), offset_);
    }

    // Vista de un eje. Comparte memoria con el tensor original.
    // Primera version: step positivo.
    Tensor slice(
        std::size_t axis,
        std::size_t start,
        std::size_t stop,
        std::size_t step = 1
    ) const {
        if (axis >= dimensions())
            throw std::out_of_range("Eje fuera de rango");

        if (step == 0)
            throw std::invalid_argument("step no puede ser cero");

        if (start > stop || stop > shape_[axis])
            throw std::out_of_range("Limites de slice invalidos");

        const std::size_t distance = stop - start;
        const std::size_t length =
            distance / step + (distance % step != 0);

        auto new_shape = shape_;
        auto new_strides = strides_;

        new_shape[axis] = length;

        new_strides[axis] =
            checked_mul_nonnegative(strides_[axis], step);

        const auto stride_elements =
            strides_[axis] / static_cast<std::ptrdiff_t>(sizeof(T));

        const auto displacement =
            checked_mul_nonnegative(stride_elements, start);

        const std::ptrdiff_t new_offset =
            checked_add(offset_, displacement);

        return Tensor(
            storage_,
            std::move(new_shape),
            std::move(new_strides),
            new_offset
        );
    }
};

} // namespace rcc
