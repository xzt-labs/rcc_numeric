#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template <typename Function>
double median_us(Function&& function) {
    constexpr int warmups = 3;
    constexpr int repeats = 9;
    for (int i = 0; i < warmups; ++i) function();

    std::vector<double> samples;
    samples.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        function();
        const auto stop = Clock::now();
        samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
void run(const char* dtype, std::size_t count) {
    constexpr std::size_t repeats = 9;

    // Pages are committed and resident before the reused-buffer timings.
    std::vector<T> resident(count, static_cast<T>(1));
    const double zero_fill_reused = median_us([&] {
        std::fill_n(resident.data(), count, T{});
    });
    const double nonzero_fill_reused = median_us([&] {
        std::fill_n(resident.data(), count, static_cast<T>(3.25));
    });

    // Reserve untouched allocations before timing. Each is first-written once,
    // so this measures page commitment/first-touch plus the stores, not new().
    std::vector<std::unique_ptr<T[]>> untouched;
    untouched.reserve(repeats);
    for (std::size_t i = 0; i < repeats; ++i)
        untouched.emplace_back(new T[count]);

    std::vector<double> first_touch_samples;
    first_touch_samples.reserve(repeats);
    for (auto& buffer : untouched) {
        const auto start = Clock::now();
        std::fill_n(buffer.get(), count, static_cast<T>(1.5));
        const auto stop = Clock::now();
        first_touch_samples.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );
    }
    std::sort(first_touch_samples.begin(), first_touch_samples.end());
    const double first_touch = first_touch_samples[repeats / 2];

    const double raw_allocation = median_us([&] {
        std::unique_ptr<T[]> temporary(new T[count]);
        (void)temporary;
    });

    const double allocation_plus_fill = median_us([&] {
        std::unique_ptr<T[]> temporary(new T[count]);
        std::fill_n(temporary.get(), count, static_cast<T>(1.5));
        volatile T first = temporary[0];
        volatile T last = temporary[count - 1];
        (void)first;
        (void)last;
    });

    // Consume representative values after timing so the buffers remain live.
    volatile T sink = resident[0] + resident[count - 1];
    for (const auto& buffer : untouched)
        sink = sink + buffer[0] + buffer[count - 1];
    (void)sink;

    std::cout << dtype << ',' << count << ','
              << std::fixed << std::setprecision(2)
              << raw_allocation << ','
              << zero_fill_reused << ','
              << nonzero_fill_reused << ','
              << first_touch << ','
              << allocation_plus_fill << '\\n';
}

} // namespace

int main() {
    constexpr std::size_t count = 4u * 1024u * 1024u;
    std::cout << "dtype,elements,raw_alloc_us,zero_fill_reused_us,"
                 "nonzero_fill_reused_us,first_touch_fill_us,"
                 "allocation_plus_fill_us\\n";
    run<float>("float32", count);
    run<double>("float64", count);
    return 0;
}
