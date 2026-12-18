#pragma once

#include "tensor.hpp"
#include "operations.hpp"

#include <algorithm>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
#include <stdexcept>
#include <utility>

namespace rcc {

template<typename Feature, typename Target>
class TensorDataset {
    Tensor<Feature> features_;
    Tensor<Target> targets_;
    std::size_t sample_count_;

public:
    TensorDataset(
        Tensor<Feature> features,
        Tensor<Target> targets
    )
        : features_(std::move(features)),
          targets_(std::move(targets)),
          sample_count_(features_.dimensions() == 0
              ? 0 : features_.shape()[0]) {
        if (features_.dimensions() == 0 || targets_.dimensions() == 0)
            throw std::invalid_argument(
                "Dataset requiere una dimension de muestras"
            );
        if (features_.shape()[0] != targets_.shape()[0])
            throw std::invalid_argument(
                "Features y targets tienen distinto numero de muestras"
            );
    }

    std::size_t size() const { return sample_count_; }

    std::size_t batch_count(std::size_t batch_size, bool drop_last = false) const {
        if (batch_size == 0)
            throw std::invalid_argument("batch_size debe ser positivo");
        if (drop_last) return sample_count_ / batch_size;
        return sample_count_ / batch_size +
            (sample_count_ % batch_size == 0 ? 0 : 1);
    }

    std::pair<Tensor<Feature>, Tensor<Target>> batch(
        std::size_t start,
        std::size_t count
    ) const {
        if (start > sample_count_ || count > sample_count_ - start)
            throw std::out_of_range("Batch fuera del dataset");
        return {
            features_.slice(0, static_cast<std::ptrdiff_t>(start),
                            static_cast<std::ptrdiff_t>(start + count)),
            targets_.slice(0, static_cast<std::ptrdiff_t>(start),
                           static_cast<std::ptrdiff_t>(start + count))
        };
    }

    std::pair<Tensor<Feature>, Tensor<Target>> batch_at(
        std::size_t batch_index,
        std::size_t batch_size,
        bool drop_last = false
    ) const {
        const auto count = batch_count(batch_size, drop_last);
        if (batch_index >= count)
            throw std::out_of_range("Indice de batch fuera del dataset");
        const auto start = batch_index * batch_size;
        const auto remaining = sample_count_ - start;
        const auto current_count =
            remaining < batch_size ? remaining : batch_size;
        return batch(start, current_count);
    }

    std::vector<std::size_t> shuffled_indices(std::uint64_t seed) const {
        std::vector<std::size_t> indices(sample_count_);
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        std::mt19937_64 generator(seed);
        std::shuffle(indices.begin(), indices.end(), generator);
        return indices;
    }

    std::pair<Tensor<Feature>, Tensor<Target>> batch(
        const std::vector<std::size_t>& order,
        std::size_t start,
        std::size_t count
    ) const {
        if (start > order.size() || count > order.size() - start)
            throw std::out_of_range("Batch indexado fuera del orden de muestras");

        auto feature_shape = features_.shape();
        auto target_shape = targets_.shape();
        feature_shape[0] = count;
        target_shape[0] = count;
        Tensor<Feature> feature_batch(feature_shape);
        Tensor<Target> target_batch(target_shape);

        std::vector<std::size_t> feature_sample_shape(
            features_.shape().begin() + 1, features_.shape().end()
        );
        std::vector<std::size_t> target_sample_shape(
            targets_.shape().begin() + 1, targets_.shape().end()
        );
        const auto feature_sample_size = checked_product(feature_sample_shape);
        const auto target_sample_size = checked_product(target_sample_shape);

        for (std::size_t sample = 0; sample < count; ++sample) {
            const auto source_sample = order[start + sample];
            if (source_sample >= sample_count_)
                throw std::out_of_range("Indice de muestra fuera del dataset");

            for (std::size_t i = 0; i < feature_sample_size; ++i) {
                const auto trailing = unravel_index(i, feature_sample_shape);
                auto source_index = trailing;
                source_index.insert(source_index.begin(), source_sample);
                auto destination_index = trailing;
                destination_index.insert(destination_index.begin(), sample);
                feature_batch.at(destination_index) = features_.at(source_index);
            }
            for (std::size_t i = 0; i < target_sample_size; ++i) {
                const auto trailing = unravel_index(i, target_sample_shape);
                auto source_index = trailing;
                source_index.insert(source_index.begin(), source_sample);
                auto destination_index = trailing;
                destination_index.insert(destination_index.begin(), sample);
                target_batch.at(destination_index) = targets_.at(source_index);
            }
        }
        return {std::move(feature_batch), std::move(target_batch)};
    }

    std::pair<Tensor<Feature>, Tensor<Target>> shuffled_batch_at(
        std::size_t batch_index,
        std::size_t batch_size,
        const std::vector<std::size_t>& order,
        bool drop_last = false
    ) const {
        if (batch_size == 0)
            throw std::invalid_argument("batch_size debe ser positivo");
        const auto count = order.size() / batch_size +
            (!drop_last && order.size() % batch_size != 0 ? 1 : 0);
        if (batch_index >= count)
            throw std::out_of_range("Indice de batch fuera del orden de muestras");
        const auto start = batch_index * batch_size;
        const auto remaining = order.size() - start;
        return batch(order, start, remaining < batch_size ? remaining : batch_size);
    }

    const Tensor<Feature>& features() const { return features_; }
    const Tensor<Target>& targets() const { return targets_; }
};

} // namespace rcc
