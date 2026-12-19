#include "rcc/operations.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

namespace {

template <typename T>
void check_float_output_paths() {
    using rcc::Tensor;

    // Same-layout contiguous binary output: every element must be written.
    Tensor<T> left({2, 3}, {
        T(1), T(2), T(3), T(4), T(5), T(6)
    });
    Tensor<T> right({2, 3}, {
        T(10), T(20), T(30), T(40), T(50), T(60)
    });
    const auto contiguous = rcc::add(left, right);
    const T contiguous_expected[] = {
        T(11), T(22), T(33), T(44), T(55), T(66)
    };
    assert(contiguous.is_contiguous());
    for (std::size_t i = 0; i < contiguous.size(); ++i)
        assert(contiguous.data_ptr()[i] == contiguous_expected[i]);

    // Broadcast binary output, including repeated values on both operands.
    Tensor<T> column({2, 1}, {T(100), T(200)});
    Tensor<T> row({1, 3}, {T(1), T(2), T(3)});
    const auto broadcast = rcc::add(column, row);
    const T broadcast_expected[] = {
        T(101), T(102), T(103), T(201), T(202), T(203)
    };
    for (std::size_t i = 0; i < broadcast.size(); ++i)
        assert(broadcast.data_ptr()[i] == broadcast_expected[i]);

    // Strided input with a C-contiguous output.
    const auto transposed = left.transpose();
    const auto stepped = left.slice(1, 0, 3, 2);
    const auto strided = rcc::multiply(stepped, T(2));
    assert(strided.shape() == std::vector<std::size_t>({2, 2}));
    assert(strided.is_contiguous());
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            assert(strided.at({i, j}) == left.at({i, j * 2}) * T(2));

    // Strided binary input plus broadcasting uses the general binary kernel.
    Tensor<T> offset_values({2}, {T(10), T(20)});
    const auto strided_broadcast = rcc::add(transposed, offset_values);
    assert(strided_broadcast.is_contiguous());
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            assert(strided_broadcast.at({i, j}) ==
                   left.at({j, i}) + offset_values.at({j}));

    // Fortran-contiguous result path must also initialize every logical item.
    const auto fortran = rcc::add(transposed, transposed);
    assert(fortran.is_fortran_contiguous());
    assert(!fortran.is_contiguous());
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            assert(fortran.at({i, j}) == left.at({j, i}) * T(2));

    // Unary contiguous and strided paths.
    const auto unary = rcc::sqrt(Tensor<T>({4}, {
        T(1), T(4), T(9), T(16)
    }));
    const T unary_expected[] = {T(1), T(2), T(3), T(4)};
    for (std::size_t i = 0; i < unary.size(); ++i)
        assert(unary.data_ptr()[i] == unary_expected[i]);

    const auto strided_unary = rcc::sqrt(transposed);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            assert(std::abs(
                strided_unary.at({i, j}) -
                std::sqrt(left.at({j, i}))
            ) <= std::numeric_limits<T>::epsilon() * T(2));

    // IEEE-754 values must be computed, not inherited from uninitialized data.
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const auto exceptional = rcc::add(
        Tensor<T>({5}, {inf, -inf, nan, T(0), T(-0.0)}),
        Tensor<T>({5}, {T(1), T(1), T(1), inf, T(-0.0)})
    );
    assert(std::isinf(exceptional.at({0})) &&
           exceptional.at({0}) > T(0));
    assert(std::isinf(exceptional.at({1})) &&
           exceptional.at({1}) < T(0));
    assert(std::isnan(exceptional.at({2})));
    assert(std::isinf(exceptional.at({3})) &&
           exceptional.at({3}) > T(0));
    assert(exceptional.at({4}) == T(0));

    // Finite extremes and subnormal-scale values retain the selected dtype.
    const T maximum = std::numeric_limits<T>::max();
    const T lowest = std::numeric_limits<T>::lowest();
    const T tiny = std::numeric_limits<T>::denorm_min();
    const auto extremes = rcc::add(
        Tensor<T>({4}, {maximum, lowest, maximum, tiny}),
        Tensor<T>({4}, {maximum, maximum, -maximum, tiny})
    );
    assert(std::isinf(extremes.at({0})) && extremes.at({0}) > T(0));
    assert(extremes.at({1}) == lowest + maximum);
    assert(extremes.at({2}) == T(0));
    assert(extremes.at({3}) == tiny + tiny);

    // Empty binary, scalar and unary outputs must remain valid and unread.
    Tensor<T> empty({2, 0, 3});
    const auto empty_binary = rcc::add(empty, T(1));
    const auto empty_scalar = rcc::multiply(empty, T(2));
    const auto empty_unary = rcc::sqrt(empty);
    assert(empty_binary.shape() == empty.shape() && empty_binary.size() == 0);
    assert(empty_scalar.shape() == empty.shape() && empty_scalar.size() == 0);
    assert(empty_unary.shape() == empty.shape() && empty_unary.size() == 0);
}

void check_integer_exception_path() {
    using rcc::Tensor;
    const auto maximum = std::numeric_limits<int>::max();
    Tensor<int> left({2}, {1, maximum});
    Tensor<int> right({2}, {2, 1});

    bool overflow_seen = false;
    try {
        (void)rcc::add(left, right);
    } catch (const std::overflow_error&) {
        overflow_seen = true;
    }
    assert(overflow_seen);
}

} // namespace

int main() {
    check_float_output_paths<float>();
    check_float_output_paths<double>();
    check_integer_exception_path();

    std::cout << "UNINITIALIZED OUTPUT CORRECTNESS: OK\\n";
    return 0;
}
