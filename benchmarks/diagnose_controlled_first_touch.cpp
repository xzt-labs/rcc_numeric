#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sys/mman.h>
#include <sys/resource.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Sample {
    double microseconds;
    long minor_faults;
};

template <typename Function>
double median_us(Function&& function) {
    constexpr int warmups = 2;
    constexpr int repeats = 9;
    for (int i = 0; i < warmups; ++i) function();
    std::vector<double> values;
    values.reserve(repeats);
    for (int i = 0; i < repeats; ++i) values.push_back(function());
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

long minor_fault_count() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return -1;
    return usage.ru_minflt;
}

template <typename T>
Sample mmap_touch(std::size_t count, T value, bool include_mapping,
                  volatile T& sink) {
    const std::size_t bytes = count * sizeof(T);
    const auto map_start = Clock::now();
    void* region = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        std::cerr << "mmap failed\n";
        std::exit(2);
    }

    T* data = static_cast<T*>(region);
    const long faults_before = minor_fault_count();
    const auto start = include_mapping ? map_start : Clock::now();
    std::fill_n(data, count, value);
    const auto stop = Clock::now();
    const long faults_after = minor_fault_count();

    // Read every element outside the timed region to make all stores observable.
    T checksum{};
    for (std::size_t i = 0; i < count; ++i) checksum += data[i];
    sink = sink + checksum;

    if (munmap(region, bytes) != 0) {
        std::cerr << "munmap failed\n";
        std::exit(2);
    }

    const double elapsed = std::chrono::duration<double, std::micro>(
        stop - start).count();
    return {elapsed, faults_after - faults_before};
}

template <typename T>
void run(const char* dtype, std::size_t count) {
    constexpr int repeats = 9;
    volatile T sink{};

    // Reused resident storage: pages are faulted in before any timed fill.
    std::vector<T> resident(count, static_cast<T>(1));
    const double resident_zero = median_us([&] {
        const auto start = Clock::now();
        std::fill_n(resident.data(), count, T{});
        const auto stop = Clock::now();
        T checksum{};
        for (std::size_t j = 0; j < count; ++j) checksum += resident[j];
        sink = sink + checksum;
        return std::chrono::duration<double, std::micro>(stop - start).count();
    });
    const double resident_nonzero = median_us([&] {
        const auto start = Clock::now();
        std::fill_n(resident.data(), count, static_cast<T>(3.25));
        const auto stop = Clock::now();
        sink = sink + resident[0] + resident[count - 1];
        return std::chrono::duration<double, std::micro>(stop - start).count();
    });

    std::vector<Sample> first_zero, first_nonzero, map_plus_fill;
    first_zero.reserve(repeats);
    first_nonzero.reserve(repeats);
    map_plus_fill.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        first_zero.push_back(mmap_touch<T>(count, T{}, false, sink));
        first_nonzero.push_back(
            mmap_touch<T>(count, static_cast<T>(1.5), false, sink));
        map_plus_fill.push_back(
            mmap_touch<T>(count, static_cast<T>(1.5), true, sink));
    }

    auto median_sample = [](std::vector<Sample> samples) {
        std::sort(samples.begin(), samples.end(),
                  [](const Sample& a, const Sample& b) {
                      return a.microseconds < b.microseconds;
                  });
        return samples[samples.size() / 2];
    };
    const Sample z = median_sample(first_zero);
    const Sample nz = median_sample(first_nonzero);
    const Sample both = median_sample(map_plus_fill);

    std::cout << dtype << ',' << count << ','
              << std::fixed << std::setprecision(2)
              << resident_zero << ',' << resident_nonzero << ','
              << z.microseconds << ',' << z.minor_faults << ','
              << nz.microseconds << ',' << nz.minor_faults << ','
              << both.microseconds << ',' << both.minor_faults << '\n';
    (void)sink;
}

} // namespace

int main() {
    constexpr std::size_t count = 4u * 1024u * 1024u;
    std::cout << "dtype,elements,resident_zero_us,resident_nonzero_us,"
                 "fresh_mmap_zero_fill_us,zero_minor_faults,"
                 "fresh_mmap_nonzero_fill_us,nonzero_minor_faults,"
                 "mmap_plus_nonzero_fill_us,combined_minor_faults\n";
    run<float>("float32", count);
    run<double>("float64", count);
    return 0;
}
