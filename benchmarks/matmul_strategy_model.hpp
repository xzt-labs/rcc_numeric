#pragma once

#include <cstddef>
#include <cstdint>

namespace rcc_bench {

inline constexpr std::uint64_t saturated_add(
    std::uint64_t a, std::uint64_t b
) noexcept {
    const auto maximum = ~std::uint64_t{0};
    return b > maximum - a ? maximum : a + b;
}

inline constexpr std::uint64_t saturated_multiply(
    std::uint64_t a, std::uint64_t b
) noexcept {
    const auto maximum = ~std::uint64_t{0};
    return (a != 0 && b > maximum / a) ? maximum : a * b;
}

// Benchmark-only analytical model. It has no global state, heap use, I/O,
// timers, calibration, or hardware probing. The caller supplies dimensions
// and element size already known by the matmul setup path.
enum class TransposedRhsStrategy : std::uint8_t {
    direct = 0,
    rows2 = 2,
    rows4 = 4,
    rows6 = 6,
    rows8 = 8
};

struct StrategyEstimate {
    TransposedRhsStrategy strategy;
    std::uint64_t estimated_cost_units;
};

// Count source-level scalar loads, not DRAM bytes. The direct kernel reloads
// one RHS value for each output row. A row tile reuses each RHS value across
// up to Rows output rows. A small register-pressure penalty discourages large
// tiles. This is a deliberately simple screening model, not a cycle-accurate
// prediction.
inline constexpr std::uint64_t estimate_transposed_rhs(
    std::size_t m, std::size_t n, std::size_t k,
    std::size_t element_bytes, std::size_t rows
) noexcept {
    if (m == 0 || n == 0 || k == 0 || element_bytes == 0 || rows == 0)
        return 0;

    const std::uint64_t outputs = saturated_multiply(
        static_cast<std::uint64_t>(m), static_cast<std::uint64_t>(n));
    const std::uint64_t products = saturated_multiply(
        outputs, static_cast<std::uint64_t>(k));
    const std::uint64_t row_tiles =
        static_cast<std::uint64_t>(m) / rows +
        (static_cast<std::uint64_t>(m) % rows != 0 ? 1 : 0);

    // A loads and arithmetic are unchanged. RHS scalar loads fall by the
    // row-tile factor. Penalty approximates extra live accumulators/loop work.
    const std::uint64_t a_and_compute = saturated_multiply(products, 2);
    const std::uint64_t rhs_loads = saturated_multiply(
        saturated_multiply(row_tiles, static_cast<std::uint64_t>(n)),
        static_cast<std::uint64_t>(k));
    const std::uint64_t row_tile_setup = saturated_multiply(
        saturated_multiply(row_tiles, static_cast<std::uint64_t>(n)), 3);
    const std::uint64_t row_growth =
        static_cast<std::uint64_t>(rows - 1);
    const std::uint64_t register_pressure = saturated_multiply(
        products, saturated_multiply(row_growth, row_growth)) / 8;
    const std::uint64_t byte_weight =
        static_cast<std::uint64_t>(element_bytes);
    const auto memory_cost = saturated_add(
        saturated_multiply(rhs_loads, byte_weight),
        saturated_multiply(register_pressure, byte_weight));
    return saturated_add(
        saturated_add(a_and_compute, memory_cost), row_tile_setup);
}

inline constexpr StrategyEstimate select_transposed_rhs_strategy(
    std::size_t m, std::size_t n, std::size_t k,
    std::size_t element_bytes
) noexcept {
    const auto direct = estimate_transposed_rhs(m, n, k, element_bytes, 1);
    StrategyEstimate best{TransposedRhsStrategy::direct, direct};

    // Small fixed candidate set; no loops, allocations, or runtime hardware
    // discovery. The conservative direct path wins ties.
    const auto r2 = estimate_transposed_rhs(m, n, k, element_bytes, 2);
    if (r2 < best.estimated_cost_units)
        best = {TransposedRhsStrategy::rows2, r2};

    const auto r4 = estimate_transposed_rhs(m, n, k, element_bytes, 4);
    if (r4 < best.estimated_cost_units)
        best = {TransposedRhsStrategy::rows4, r4};

    const auto r6 = estimate_transposed_rhs(m, n, k, element_bytes, 6);
    if (r6 < best.estimated_cost_units)
        best = {TransposedRhsStrategy::rows6, r6};

    const auto r8 = estimate_transposed_rhs(m, n, k, element_bytes, 8);
    if (r8 < best.estimated_cost_units)
        best = {TransposedRhsStrategy::rows8, r8};

    return best;
}

} // namespace rcc_bench
