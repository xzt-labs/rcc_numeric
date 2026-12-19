#pragma once

#include "storage.hpp"
#include "detail/tensor_layout.hpp"
#include "detail/iteration_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {

namespace detail {
template<typename T>
struct TensorAccess;
} // namespace detail

template<typename T>
inline constexpr bool is_supported_dtype_v =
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
    friend struct detail::TensorAccess<T>;

    static_assert(is_supported_dtype_v<T>,
                  "Tensor admite unicamente float32, float64, int32 e int64");

private:
    static std::ptrdiff_t checked_to_ptrdiff(std::size_t value) {
        if (value > static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Indice demasiado grande");

        return static_cast<std::ptrdiff_t>(value);
    }

    static std::size_t checked_element_count(
        const std::vector<std::size_t>& shape
    ) {
        const auto elements = checked_product(shape);
        const auto max_by_offset =
            static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()
            ) / sizeof(T);
        if (elements > max_by_offset ||
            elements > std::vector<T>{}.max_size())
            throw std::overflow_error(
                "El almacenamiento del tensor excede el rango direccionable"
            );
        return elements;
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

    std::ptrdiff_t checked_offset(
        const std::vector<std::size_t>& indices
    ) const {
        if (indices.size() != layout_.shape().size())
            throw std::invalid_argument("Cantidad de indices incorrecta");

        std::ptrdiff_t position = layout_.offset();

        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= layout_.shape()[i])
                throw std::out_of_range("Indice fuera de rango");

            if (layout_.strides()[i] < 0 ||
                layout_.strides()[i] % static_cast<std::ptrdiff_t>(sizeof(T)) != 0)
                throw std::logic_error("Stride invalido");

            const auto stride_elements =
                layout_.strides()[i] / static_cast<std::ptrdiff_t>(sizeof(T));
            const auto displacement =
                checked_mul_nonnegative(stride_elements, indices[i]);
            position = checked_add(position, displacement);
        }

        if (position < 0 ||
            static_cast<std::size_t>(position) >= storage_->size())
            throw std::out_of_range("Direccion fuera del almacenamiento");

        return position;
    }

    Storage<T> storage_;
    detail::TensorLayout layout_;

    struct UninitializedStorageTag {};

    Tensor(
        std::vector<std::size_t> shape,
        UninitializedStorageTag
    )
        : storage_(Storage<T>::allocate(checked_element_count(shape))),
          layout_(std::move(shape), sizeof(T)) {}

    Tensor(
        Storage<T> storage,
        std::vector<std::size_t> shape,
        std::vector<std::ptrdiff_t> strides,
        std::ptrdiff_t offset,
        UninitializedStorageTag
    )
        : storage_(std::move(storage)),
          layout_(std::move(shape), std::move(strides), offset) {
        if (!storage_)
            throw std::invalid_argument("Almacenamiento nulo");
    }

    Tensor(
        Storage<T> storage,
        std::vector<std::size_t> shape,
        std::vector<std::ptrdiff_t> strides,
        std::ptrdiff_t offset
    )
        : storage_(std::move(storage)),
          layout_(std::move(shape), std::move(strides), offset) {
        if (!storage_)
            throw std::invalid_argument("Almacenamiento nulo");

        if (layout_.shape().size() != layout_.strides().size())
            throw std::invalid_argument("Shape y strides incompatibles");

        const auto storage_size = checked_to_ptrdiff(storage_->size());
        if (layout_.offset() < 0 || layout_.offset() > storage_size)
            throw std::out_of_range("Offset fuera del almacenamiento");

        const auto elements = checked_product(layout_.shape());
        std::ptrdiff_t last_position = layout_.offset();
        std::vector<std::pair<std::ptrdiff_t, std::size_t>> active_axes;
        active_axes.reserve(layout_.shape().size());

        for (std::size_t i = 0; i < layout_.shape().size(); ++i) {
            if (layout_.strides()[i] < 0 ||
                layout_.strides()[i] % static_cast<std::ptrdiff_t>(sizeof(T)) != 0)
                throw std::invalid_argument("Stride invalido");

            if (elements > 0 && layout_.shape()[i] > 1) {
                const auto stride_elements =
                    layout_.strides()[i] / static_cast<std::ptrdiff_t>(sizeof(T));
                if (stride_elements == 0)
                    throw std::invalid_argument(
                        "Stride cero solapado no permitido");
                active_axes.emplace_back(stride_elements, layout_.shape()[i]);

                const auto displacement = checked_mul_nonnegative(
                    stride_elements, layout_.shape()[i] - 1
                );
                last_position = checked_add(last_position, displacement);
            }
        }

        // Reject overlapping layouts. Sorting axes by increasing stride lets
        // us verify that each axis starts beyond the span of all faster axes.
        std::sort(active_axes.begin(), active_axes.end(),
                  [](const auto& left, const auto& right) {
                      return left.first < right.first;
                  });
        std::ptrdiff_t covered_span = 1;
        for (const auto& axis : active_axes) {
            if (axis.first < covered_span)
                throw std::invalid_argument(
                    "Strides solapados no permitidos");
            const auto displacement = checked_mul_nonnegative(
                axis.first, axis.second - 1
            );
            covered_span = checked_add(covered_span, displacement);
        }

        if (elements > 0 && last_position >= storage_size)
            throw std::out_of_range("Vista fuera del almacenamiento");
    }


public:
    explicit Tensor(std::vector<std::size_t> shape)
        : storage_(Storage<T>::allocate(checked_element_count(shape))),
          layout_(std::move(shape), sizeof(T)) {
        std::fill_n(storage_->data(), size(), T{});
    }

    Tensor(
        std::vector<std::size_t> shape,
        std::vector<T> values
    )
        : storage_(std::make_shared<StorageVector<T>>(
              values.begin(), values.end())),
          layout_(std::move(shape), sizeof(T)) {

        if (storage_->size() != checked_element_count(layout_.shape()))
            throw std::invalid_argument(
                "La cantidad de datos no coincide con shape"
            );
    }

    std::size_t dimensions() const {
        return layout_.shape().size();
    }

    std::size_t size() const {
        return checked_product(layout_.shape());
    }

    std::size_t nbytes() const {
        const std::size_t elements = size();

        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::overflow_error("Tamaño en bytes demasiado grande");

        return elements * sizeof(T);
    }

    const std::vector<std::size_t>& shape() const {
        return layout_.shape();
    }

    const std::vector<std::ptrdiff_t>& strides() const {
        return layout_.strides();
    }

    std::string dtype() const {
        return dtype_name<T>();
    }

    // Explicit dtype conversion. Floating-to-integer conversion truncates
    // toward zero; non-finite or out-of-range values are rejected.
    // Integer-to-floating conversion is allowed to lose precision.
    template<typename U>
    Tensor<U> astype() const {
        static_assert(is_supported_dtype_v<U>,
                      "astype requiere un dtype RCC soportado");
        Tensor<U> result(layout_.shape());
        const std::size_t count = size();
        if (count == 0) return result;

        const T* source_data = storage_->data();
        U* destination_data = result.data_ptr();
        auto convert_one = [&](std::size_t flat, const T source) {
            if constexpr (std::is_integral_v<U>) {
                if constexpr (std::is_floating_point_v<T>) {
                    if (!std::isfinite(source))
                        throw std::domain_error(
                            "No se puede convertir NaN o infinito a entero"
                        );
                    const long double value =
                        static_cast<long double>(source);
                    const long double lower =
                        static_cast<long double>(
                            std::numeric_limits<U>::lowest()
                        );
                    const long double upper =
                        static_cast<long double>(
                            std::numeric_limits<U>::max()
                        ) + 1.0L;
                    // C++ truncates floating values toward zero before
                    // checking representability. Validate the truncated value,
                    // not the original fraction (e.g. INT_MIN - 0.9 is valid).
                    const long double truncated = std::trunc(value);
                    if (truncated < lower || truncated >= upper)
                        throw std::overflow_error(
                            "Conversion flotante-entero fuera de rango"
                        );
                } else if constexpr (!std::is_same_v<T, U>) {
                    const long double value =
                        static_cast<long double>(source);
                    if (value < static_cast<long double>(
                                    std::numeric_limits<U>::lowest()) ||
                        value > static_cast<long double>(
                                    std::numeric_limits<U>::max()))
                        throw std::overflow_error(
                            "Conversion entera fuera de rango"
                        );
                }
            } else if constexpr (std::is_floating_point_v<T>) {
                if (std::isfinite(source) &&
                    std::abs(static_cast<long double>(source)) >
                        static_cast<long double>(
                            std::numeric_limits<U>::max()
                        ))
                    throw std::overflow_error(
                        "Conversion flotante fuera de rango"
                    );
            }

            destination_data[flat] = static_cast<U>(source);
        };

        if (is_contiguous()) {
            const T* source = source_data + layout_.offset();
            for (std::size_t flat = 0; flat < count; ++flat)
                convert_one(flat, source[flat]);
            return result;
        }

        const auto plan = detail::IterationPlan<1>::make(
            layout_.shape(),
            std::array<detail::IterationOperand, 1>{{
                {&layout_, sizeof(T), storage_->size()}
            }}
        );
        plan.for_each([&](std::size_t flat, const auto& offsets) {
            convert_one(
                flat,
                source_data[static_cast<std::size_t>(offsets[0])]
            );
        });
        return result;
    }

    bool is_contiguous() const {
        if (size() == 0) return true;

        std::size_t expected = sizeof(T);

        for (std::size_t i = layout_.shape().size(); i-- > 0;) {
            if (layout_.shape()[i] > 1 &&
                layout_.strides()[i] != static_cast<std::ptrdiff_t>(expected))
                return false;

            if (layout_.shape()[i] != 0 &&
                expected > std::numeric_limits<std::size_t>::max() / layout_.shape()[i])
                throw std::overflow_error("Stride demasiado grande");

            expected *= layout_.shape()[i];
        }

        return true;
    }

    // True when logical elements occupy one contiguous buffer in
    // column-major (Fortran) order. This is distinct from C-contiguous.
    bool is_fortran_contiguous() const {
        if (size() == 0) return true;

        std::size_t expected = sizeof(T);
        for (std::size_t i = 0; i < layout_.shape().size(); ++i) {
            if (layout_.shape()[i] > 1) {
                if (expected > static_cast<std::size_t>(
                        std::numeric_limits<std::ptrdiff_t>::max()))
                    throw std::overflow_error("Stride demasiado grande");
                if (layout_.strides()[i] !=
                    static_cast<std::ptrdiff_t>(expected))
                    return false;
            }

            if (layout_.shape()[i] != 0 &&
                expected > std::numeric_limits<std::size_t>::max() /
                    layout_.shape()[i])
                throw std::overflow_error("Stride demasiado grande");

            expected *= layout_.shape()[i];
        }
        return true;
    }

    Tensor contiguous() const {
        if (is_contiguous()) return *this;
        Tensor result(layout_.shape());
        if (size() == 0) return result;

        // Materialize a Fortran-contiguous matrix as row-major storage.
        // Coordinates are established once per row; the source pointer then
        // advances by its prepared column stride, avoiding per-element
        // coordinate vectors, division, modulo, and checked at() calls.
        if (layout_.shape().size() == 2 && is_fortran_contiguous()) {
            const std::size_t rows = layout_.shape()[0];
            const std::size_t columns = layout_.shape()[1];
            const T* source_row =
                storage_->data() + static_cast<std::size_t>(layout_.offset());
            T* destination_row = result.data_ptr();

            for (std::size_t row = 0; row < rows; ++row) {
                const T* source_element = source_row;
                for (std::size_t column = 0; column < columns; ++column) {
                    destination_row[column] = *source_element;
                    if (column + 1 < columns)
                        source_element += rows;
                }
                if (row + 1 < rows) {
                    ++source_row;
                    destination_row += columns;
                }
            }
            return result;
        }

        const auto plan = detail::IterationPlan<1>::make(
            layout_.shape(),
            std::array<detail::IterationOperand, 1>{{
                {&layout_, sizeof(T), storage_->size()}
            }}
        );
        const T* source_data = storage_->data();
        T* destination_data = result.data_ptr();
        plan.for_each([&](std::size_t flat, const auto& offsets) {
            destination_data[flat] = source_data[
                static_cast<std::size_t>(offsets[0])
            ];
        });
        return result;
    }

    // Always materializes a logically equivalent tensor with independent,
    // row-major storage, even when the source is already contiguous.
    Tensor clone() const {
        Tensor result(layout_.shape());
        const std::size_t count = size();
        if (count == 0) return result;

        const T* source_data = storage_->data();
        T* destination_data = result.data_ptr();
        if (is_contiguous()) {
            std::copy_n(
                source_data + layout_.offset(), count, destination_data
            );
            return result;
        }

        const auto plan = detail::IterationPlan<1>::make(
            layout_.shape(),
            std::array<detail::IterationOperand, 1>{{
                {&layout_, sizeof(T), storage_->size()}
            }}
        );
        plan.for_each([&](std::size_t flat, const auto& offsets) {
            destination_data[flat] = source_data[
                static_cast<std::size_t>(offsets[0])
            ];
        });
        return result;
    }

    T* data_ptr() {
        if (!is_contiguous())
            throw std::logic_error("data_ptr requiere un tensor contiguo");
        if (size() == 0) return nullptr;
        return storage_->data() + layout_.offset();
    }

    const T* data_ptr() const {
        if (!is_contiguous())
            throw std::logic_error("data_ptr requiere un tensor contiguo");
        if (size() == 0) return nullptr;
        return storage_->data() + layout_.offset();
    }

    T& at(const std::vector<std::size_t>& indices) {
        return storage_->at(
            static_cast<std::size_t>(checked_offset(indices))
        );
    }

    const T& at(const std::vector<std::size_t>& indices) const {
        return storage_->at(
            static_cast<std::size_t>(checked_offset(indices))
        );
    }

    void fill(T value) {
        if (size() == 0)
            return;

        if (is_contiguous()) {
            auto first = storage_->begin() + layout_.offset();
            std::fill(first, first + size(), value);
            return;
        }

        const auto plan = detail::IterationPlan<1>::make(
            layout_.shape(),
            std::array<detail::IterationOperand, 1>{{
                {&layout_, sizeof(T), storage_->size()}
            }}
        );
        T* storage_data = storage_->data();
        plan.for_each([&](std::size_t, const auto& offsets) {
            storage_data[static_cast<std::size_t>(offsets[0])] = value;
        });
    }

    // Intercambia dos ejes y devuelve una vista sin copiar almacenamiento.
    // Los índices negativos se interpretan desde el final, como en NumPy.
    Tensor swapaxes(std::ptrdiff_t axis1, std::ptrdiff_t axis2) const {
        if (dimensions() > static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Demasiadas dimensiones");

        const auto rank = static_cast<std::ptrdiff_t>(dimensions());
        auto normalize_axis = [rank](std::ptrdiff_t axis) {
            if (axis < 0) axis += rank;
            if (axis < 0 || axis >= rank)
                throw std::out_of_range("Eje fuera de rango");
            return static_cast<std::size_t>(axis);
        };

        std::vector<std::size_t> axes(dimensions());
        for (std::size_t i = 0; i < dimensions(); ++i)
            axes[i] = i;

        const auto first = normalize_axis(axis1);
        const auto second = normalize_axis(axis2);
        std::swap(axes[first], axes[second]);
        return transpose(axes);
    }

    // Mueve uno o varios ejes a las posiciones de destino indicadas.
    // Los destinos se aplican simultáneamente y deben ser únicos.
    Tensor moveaxis(
        const std::vector<std::ptrdiff_t>& source,
        const std::vector<std::ptrdiff_t>& destination
    ) const {
        if (source.size() != destination.size())
            throw std::invalid_argument(
                "source y destination deben tener la misma cantidad de ejes");

        if (dimensions() > static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max()))
            throw std::overflow_error("Demasiadas dimensiones");

        const auto rank = static_cast<std::ptrdiff_t>(dimensions());
        std::vector<std::size_t> normalized_source;
        std::vector<std::size_t> normalized_destination;
        normalized_source.reserve(source.size());
        normalized_destination.reserve(destination.size());
        std::vector<bool> source_used(dimensions(), false);
        std::vector<bool> destination_used(dimensions(), false);

        auto normalize_axis = [rank](std::ptrdiff_t axis) {
            if (axis < 0) axis += rank;
            if (axis < 0 || axis >= rank)
                throw std::out_of_range("Eje fuera de rango");
            return static_cast<std::size_t>(axis);
        };

        for (const auto axis : source) {
            const auto normalized = normalize_axis(axis);
            if (source_used[normalized])
                throw std::invalid_argument("Eje source duplicado");
            source_used[normalized] = true;
            normalized_source.push_back(normalized);
        }

        for (const auto axis : destination) {
            const auto normalized = normalize_axis(axis);
            if (destination_used[normalized])
                throw std::invalid_argument("Eje destination duplicado");
            destination_used[normalized] = true;
            normalized_destination.push_back(normalized);
        }

        std::vector<std::size_t> order;
        order.reserve(dimensions());
        for (std::size_t axis = 0; axis < dimensions(); ++axis) {
            if (!source_used[axis])
                order.push_back(axis);
        }

        std::vector<std::pair<std::size_t, std::size_t>> moves;
        moves.reserve(source.size());
        for (std::size_t i = 0; i < source.size(); ++i)
            moves.emplace_back(normalized_destination[i],
                                normalized_source[i]);

        std::sort(moves.begin(), moves.end(),
                  [](const auto& left, const auto& right) {
                      return left.first < right.first;
                  });

        for (const auto& move : moves)
            order.insert(order.begin() + move.first, move.second);

        return transpose(order);
    }

    Tensor moveaxis(
        std::ptrdiff_t source,
        std::ptrdiff_t destination
    ) const {
        return moveaxis(
            std::vector<std::ptrdiff_t>{source},
            std::vector<std::ptrdiff_t>{destination}
        );
    }

    Tensor transpose(const std::vector<std::size_t>& axes) const {
        if (axes.size() != dimensions()) throw std::invalid_argument("Cantidad de ejes incorrecta");
        std::vector<bool> used(dimensions(), false);
        std::vector<std::size_t> ns;
        std::vector<std::ptrdiff_t> st;
        for (auto axis : axes) {
            if (axis >= dimensions() || used[axis]) throw std::invalid_argument("Ejes invalidos");
            used[axis] = true;
            ns.push_back(layout_.shape()[axis]);
            st.push_back(layout_.strides()[axis]);
        }
        return Tensor(storage_, ns, st, layout_.offset());
    }
    Tensor transpose() const {
        std::vector<std::size_t> axes(dimensions());
        for (std::size_t i = 0; i < dimensions(); ++i)
            axes[i] = dimensions() - 1 - i;
        return transpose(axes);
    }

    // Permute axes without copying storage; axes describe output-axis order.
    Tensor permute(const std::vector<std::size_t>& axes) const {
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
        auto new_shape = layout_.shape();
        auto new_strides = layout_.strides();

        const std::ptrdiff_t new_stride =
            position < rank ? layout_.strides()[position]
                            : static_cast<std::ptrdiff_t>(sizeof(T));

        new_shape.insert(new_shape.begin() + position, 1);
        new_strides.insert(new_strides.begin() + position, new_stride);

        return Tensor(storage_, new_shape, new_strides, layout_.offset());
    }

    Tensor squeeze() const {
        std::vector<std::size_t> new_shape;
        std::vector<std::ptrdiff_t> new_strides;

        for (std::size_t i = 0; i < dimensions(); ++i) {
            if (layout_.shape()[i] != 1) {
                new_shape.push_back(layout_.shape()[i]);
                new_strides.push_back(layout_.strides()[i]);
            }
        }

        return Tensor(storage_, new_shape, new_strides, layout_.offset());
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
                throw std::out_of_range("Eje fuera de rango");

            const auto position = static_cast<std::size_t>(axis);

            if (remove[position])
                throw std::invalid_argument("Eje duplicado");

            if (layout_.shape()[position] != 1)
                throw std::invalid_argument(
                    "No se puede eliminar un eje cuya dimension no sea 1");

            remove[position] = true;
        }

        std::vector<std::size_t> new_shape;
        std::vector<std::ptrdiff_t> new_strides;

        for (std::size_t i = 0; i < rank; ++i) {
            if (!remove[i]) {
                new_shape.push_back(layout_.shape()[i]);
                new_strides.push_back(layout_.strides()[i]);
            }
        }

        return Tensor(storage_, new_shape, new_strides, layout_.offset());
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
        return Tensor(storage_, shape, detail::TensorLayout::make_contiguous_strides(shape, sizeof(T)), layout_.offset());
    }

    // Vista de un eje. Comparte memoria con el tensor original.
    // Primera version: step positivo.
    Tensor slice(
        std::size_t axis,
        std::size_t start,
        std::size_t stop,
        std::ptrdiff_t step = 1
    ) const {
        if (axis >= dimensions())
            throw std::out_of_range("Eje fuera de rango");

        if (step <= 0)
            throw std::invalid_argument("step debe ser positivo");
        const auto positive_step = static_cast<std::size_t>(step);

        if (start > stop || stop > layout_.shape()[axis])
            throw std::out_of_range("Limites de slice invalidos");

        const std::size_t distance = stop - start;
        const std::size_t length =
            distance / positive_step + (distance % positive_step != 0);

        auto new_shape = layout_.shape();
        auto new_strides = layout_.strides();

        new_shape[axis] = length;

        // An empty view has no addressable element. Keep its current offset
        // and stride metadata instead of advancing beyond the backing storage
        // when slicing at the logical end of a stepped/non-contiguous view.
        std::ptrdiff_t new_offset = layout_.offset();
        if (checked_product(new_shape) > 0) {
            new_strides[axis] =
                checked_mul_nonnegative(layout_.strides()[axis], positive_step);

            const auto stride_elements =
                layout_.strides()[axis] / static_cast<std::ptrdiff_t>(sizeof(T));

            const auto displacement =
                checked_mul_nonnegative(stride_elements, start);

            new_offset = checked_add(layout_.offset(), displacement);
        }

        return Tensor(
            storage_,
            std::move(new_shape),
            std::move(new_strides),
            new_offset
        );
    }

    // View-only reshape: fails for non-contiguous tensors and always aliases
    // the original storage. Use flatten() when an independent copy is needed.
    Tensor view(const std::vector<std::ptrdiff_t>& requested) const {
        return reshape(requested);
    }

    // Row-major flattening that always returns independent storage.
    Tensor flatten() const {
        const auto count = size();
        auto materialized = clone();
        return materialized.reshape({
            static_cast<std::ptrdiff_t>(count)
        });
    }

    // Return a one-dimensional view when contiguous; otherwise materialize
    // the logical row-major order before reshaping.
    Tensor ravel() const {
        const auto count = size();
        if (is_contiguous())
            return reshape({static_cast<std::ptrdiff_t>(count)});
        auto materialized = contiguous();
        return materialized.reshape({
            static_cast<std::ptrdiff_t>(count)
        });
    }
};

} // namespace rcc