#pragma once

#include "autograd.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <unordered_set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace rcc {
namespace optim_detail {

template<typename T>
void validate_parameters(
    const std::vector<Variable<T>>& parameters,
    T learning_rate
) {
    static_assert(std::is_floating_point_v<T>,
                  "Los optimizadores requieren float o double");
    if (!(learning_rate > T{0}) || !std::isfinite(learning_rate))
        throw std::invalid_argument("learning_rate debe ser positivo y finito");
    if (parameters.empty())
        throw std::invalid_argument("El optimizador requiere parametros");
    std::unordered_set<const AutogradNode<T>*> unique_parameters;
    for (const auto& parameter : parameters) {
        if (!unique_parameters.insert(parameter.node_handle().get()).second)
            throw std::invalid_argument("Parametro duplicado en el optimizador");
        if (!parameter.requires_grad())
            throw std::invalid_argument(
                "Todos los parametros deben registrar gradientes"
            );
    }
}

template<typename T>
std::vector<Tensor<T>> make_state(
    const std::vector<Variable<T>>& parameters
) {
    std::vector<Tensor<T>> state;
    state.reserve(parameters.size());
    for (const auto& parameter : parameters) {
        Tensor<T> value(parameter.data().shape());
        value.fill(T{0});
        state.push_back(std::move(value));
    }
    return state;
}

template<typename T>
void validate_gradients(const std::vector<Variable<T>>& parameters) {
    for (const auto& parameter : parameters) {
        const auto& gradient = parameter.grad();
        for (std::size_t i = 0; i < gradient.size(); ++i) {
            const auto index = unravel_index(i, gradient.shape());
            if (!std::isfinite(gradient.at(index)))
                throw std::domain_error(
                    "El optimizador rechazo gradientes no finitos"
                );
        }
    }
}

template<typename T>
void zero_grad(std::vector<Variable<T>>& parameters) {
    for (auto& parameter : parameters)
        parameter.zero_grad();
}

} // namespace optim_detail


template<typename T> struct OptimizerTensorState { std::vector<std::size_t> shape; std::vector<T> values; };
template<typename T> struct SGDState { T learning_rate{}; };
template<typename T> struct MomentumState { T learning_rate{}, momentum{}; std::vector<OptimizerTensorState<T>> velocity; };
template<typename T> struct AdamState { T learning_rate{}, beta1{}, beta2{}, epsilon{}; std::size_t step_count=0; std::vector<OptimizerTensorState<T>> first_moment, second_moment; };
template<typename T> struct AdamWState { T learning_rate{}, beta1{}, beta2{}, epsilon{}, weight_decay{}; std::size_t step_count=0; std::vector<OptimizerTensorState<T>> first_moment, second_moment; };
namespace optim_detail {
template<typename T> OptimizerTensorState<T> capture_tensor(const Tensor<T>& t) {
    OptimizerTensorState<T> r; r.shape=t.shape(); r.values.reserve(t.size());
    for(std::size_t i=0;i<t.size();++i) r.values.push_back(t.at(unravel_index(i,t.shape())));
    return r;
}
template<typename T> std::vector<OptimizerTensorState<T>> capture_tensors(const std::vector<Tensor<T>>& ts) {
    std::vector<OptimizerTensorState<T>> r; r.reserve(ts.size());
    for (const auto& t : ts)
        r.push_back(capture_tensor(t));
    return r;
}
template<typename T> void validate_tensor_states(const std::vector<OptimizerTensorState<T>>& ss,const std::vector<Variable<T>>& ps) {
    if(ss.size()!=ps.size()) throw std::invalid_argument("Cantidad de estados del optimizador incompatible");
    for(std::size_t p=0;p<ss.size();++p) {
        if(ss[p].shape!=ps[p].data().shape() || ss[p].values.size()!=ps[p].data().size())
            throw std::invalid_argument("Forma de estado del optimizador incompatible");
        for(T v:ss[p].values) if(!std::isfinite(v)) throw std::invalid_argument("Estado del optimizador no finito");
    }
}
template<typename T> void restore_tensors(const std::vector<OptimizerTensorState<T>>& ss,std::vector<Tensor<T>>& ts) {
    for(std::size_t p=0;p<ss.size();++p) for(std::size_t i=0;i<ss[p].values.size();++i)
        ts[p].at(unravel_index(i,ts[p].shape()))=ss[p].values[i];
}
} // namespace optim_detail

template<typename T>
T clip_grad_norm(
    std::vector<Variable<T>>& parameters,
    T maximum_norm
) {
    if (!(maximum_norm > T{0}) || !std::isfinite(maximum_norm))
        throw std::invalid_argument("maximum_norm debe ser positivo y finito");

    if (parameters.empty())
        throw std::invalid_argument("Se requiere al menos un parametro para clipping");
    long double squared_norm = 0.0L;
    std::unordered_set<const AutogradNode<T>*> unique_parameters;
    for (const auto& parameter : parameters) {
        if (!unique_parameters.insert(parameter.node_handle().get()).second)
            throw std::invalid_argument("Parametro duplicado en clipping");
        if (!parameter.requires_grad())
            throw std::invalid_argument(
                "Todos los parametros deben registrar gradientes"
            );
        const auto& gradient = parameter.grad();
        for (std::size_t i = 0; i < gradient.size(); ++i) {
            const auto index = unravel_index(i, gradient.shape());
            const long double value =
                static_cast<long double>(gradient.at(index));
            squared_norm += value * value;
        }
    }

    const long double norm = std::sqrt(squared_norm);
    if (!std::isfinite(norm))
        throw std::domain_error("Norma de gradiente no finita");

    if (norm > static_cast<long double>(maximum_norm)) {
        const T scale = static_cast<T>(
            static_cast<long double>(maximum_norm) / norm
        );
        for (auto& parameter : parameters) {
            auto& gradient = parameter.mutable_grad();
            for (std::size_t i = 0; i < gradient.size(); ++i) {
                const auto index = unravel_index(i, gradient.shape());
                gradient.at(index) *= scale;
            }
        }
    }
    return static_cast<T>(norm);
}

template<typename T>
class SGD {
    std::vector<Variable<T>> parameters_;
    T learning_rate_;

public:
    SGD(std::vector<Variable<T>> parameters, T learning_rate)
        : parameters_(std::move(parameters)), learning_rate_(learning_rate) {
        optim_detail::validate_parameters(parameters_, learning_rate_);
    }

    void step() {
        optim_detail::validate_gradients(parameters_);
        for (auto& parameter : parameters_) {
            auto& data = parameter.mutable_data();
            const auto& gradient = parameter.grad();
            for (std::size_t i = 0; i < data.size(); ++i) {
                const auto index = unravel_index(i, data.shape());
                data.at(index) -= learning_rate_ * gradient.at(index);
            }
        }
    }

    SGDState<T> state_dict() const { return {learning_rate_}; }
    void load_state_dict(const SGDState<T>& st) {
        if (!(st.learning_rate > T{0}) || !std::isfinite(st.learning_rate))
            throw std::invalid_argument("Estado SGD invalido");
        learning_rate_ = st.learning_rate;
    }
    T learning_rate() const { return learning_rate_; }
    void set_learning_rate(T value) {
        if (!(value > T{0}) || !std::isfinite(value))
            throw std::invalid_argument("learning_rate debe ser positivo y finito");
        learning_rate_ = value;
    }
    void zero_grad() { optim_detail::zero_grad(parameters_); }
};

template<typename T>
class Momentum {
    std::vector<Variable<T>> parameters_;
    std::vector<Tensor<T>> velocity_;
    T learning_rate_;
    T momentum_;

public:
    Momentum(
        std::vector<Variable<T>> parameters,
        T learning_rate,
        T momentum = static_cast<T>(0.9)
    )
        : parameters_(std::move(parameters)),
          velocity_(optim_detail::make_state(parameters_)),
          learning_rate_(learning_rate),
          momentum_(momentum) {
        optim_detail::validate_parameters(parameters_, learning_rate_);
        if (!std::isfinite(momentum_) || momentum_ < T{0} || momentum_ >= T{1})
            throw std::invalid_argument("momentum debe estar en [0, 1)");
    }

    void step() {
        optim_detail::validate_gradients(parameters_);
        for (std::size_t p = 0; p < parameters_.size(); ++p) {
            auto& data = parameters_[p].mutable_data();
            const auto& gradient = parameters_[p].grad();
            auto& velocity = velocity_[p];
            for (std::size_t i = 0; i < data.size(); ++i) {
                const auto index = unravel_index(i, data.shape());
                velocity.at(index) =
                    momentum_ * velocity.at(index) + gradient.at(index);
                data.at(index) -= learning_rate_ * velocity.at(index);
            }
        }
    }

    MomentumState<T> state_dict() const { return {learning_rate_,momentum_,optim_detail::capture_tensors(velocity_)}; }
    void load_state_dict(const MomentumState<T>& st) {
        if(!(st.learning_rate>T{0})||!std::isfinite(st.learning_rate)||!std::isfinite(st.momentum)||st.momentum<T{0}||st.momentum>=T{1})
            throw std::invalid_argument("Estado Momentum invalido");
        optim_detail::validate_tensor_states(st.velocity,parameters_);
        optim_detail::restore_tensors(st.velocity,velocity_); learning_rate_=st.learning_rate; momentum_=st.momentum;
    }
    T learning_rate() const { return learning_rate_; }
    void set_learning_rate(T value) {
        if (!(value > T{0}) || !std::isfinite(value))
            throw std::invalid_argument("learning_rate debe ser positivo y finito");
        learning_rate_ = value;
    }
    void zero_grad() { optim_detail::zero_grad(parameters_); }
};

template<typename T>
class Adam {
    std::vector<Variable<T>> parameters_;
    std::vector<Tensor<T>> first_moment_;
    std::vector<Tensor<T>> second_moment_;
    T learning_rate_;
    T beta1_;
    T beta2_;
    T epsilon_;
    std::size_t step_count_ = 0;

public:
    Adam(
        std::vector<Variable<T>> parameters,
        T learning_rate = static_cast<T>(0.001),
        T beta1 = static_cast<T>(0.9),
        T beta2 = static_cast<T>(0.999),
        T epsilon = static_cast<T>(1e-8)
    )
        : parameters_(std::move(parameters)),
          first_moment_(optim_detail::make_state(parameters_)),
          second_moment_(optim_detail::make_state(parameters_)),
          learning_rate_(learning_rate),
          beta1_(beta1),
          beta2_(beta2),
          epsilon_(epsilon) {
        optim_detail::validate_parameters(parameters_, learning_rate_);
        if (!std::isfinite(beta1_) || beta1_ < T{0} || beta1_ >= T{1} ||
            !std::isfinite(beta2_) || beta2_ < T{0} || beta2_ >= T{1} ||
            !(epsilon_ > T{0}) || !std::isfinite(epsilon_))
            throw std::invalid_argument("Hiperparametros Adam invalidos");
    }

    void step() {
        optim_detail::validate_gradients(parameters_);
        if (step_count_ == std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("Contador de pasos Adam agotado");
        ++step_count_;
        const T correction1 = T{1} -
            static_cast<T>(std::pow(beta1_, static_cast<T>(step_count_)));
        const T correction2 = T{1} -
            static_cast<T>(std::pow(beta2_, static_cast<T>(step_count_)));

        for (std::size_t p = 0; p < parameters_.size(); ++p) {
            auto& data = parameters_[p].mutable_data();
            const auto& gradient = parameters_[p].grad();
            auto& first = first_moment_[p];
            auto& second = second_moment_[p];

            for (std::size_t i = 0; i < data.size(); ++i) {
                const auto index = unravel_index(i, data.shape());
                const T g = gradient.at(index);
                first.at(index) = beta1_ * first.at(index) +
                    (T{1} - beta1_) * g;
                second.at(index) = beta2_ * second.at(index) +
                    (T{1} - beta2_) * g * g;

                const T first_hat = first.at(index) / correction1;
                const T second_hat = second.at(index) / correction2;
                data.at(index) -= learning_rate_ * first_hat /
                    (static_cast<T>(std::sqrt(second_hat)) + epsilon_);
            }
        }
    }

    AdamState<T> state_dict() const { return {learning_rate_,beta1_,beta2_,epsilon_,step_count_,optim_detail::capture_tensors(first_moment_),optim_detail::capture_tensors(second_moment_)}; }
    void load_state_dict(const AdamState<T>& st) {
        if(!(st.learning_rate>T{0})||!std::isfinite(st.learning_rate)||!std::isfinite(st.beta1)||st.beta1<T{0}||st.beta1>=T{1}||!std::isfinite(st.beta2)||st.beta2<T{0}||st.beta2>=T{1}||!(st.epsilon>T{0})||!std::isfinite(st.epsilon))
            throw std::invalid_argument("Estado Adam invalido");
        optim_detail::validate_tensor_states(st.first_moment,parameters_); optim_detail::validate_tensor_states(st.second_moment,parameters_);
        optim_detail::restore_tensors(st.first_moment,first_moment_); optim_detail::restore_tensors(st.second_moment,second_moment_);
        learning_rate_=st.learning_rate; beta1_=st.beta1; beta2_=st.beta2; epsilon_=st.epsilon; step_count_=st.step_count;
    }
    T learning_rate() const { return learning_rate_; }
    void set_learning_rate(T value) {
        if (!(value > T{0}) || !std::isfinite(value))
            throw std::invalid_argument("learning_rate debe ser positivo y finito");
        learning_rate_ = value;
    }
    void zero_grad() { optim_detail::zero_grad(parameters_); }
};

template<typename T>
class AdamW {
    std::vector<Variable<T>> parameters_;
    std::vector<Tensor<T>> first_moment_;
    std::vector<Tensor<T>> second_moment_;
    T learning_rate_;
    T beta1_;
    T beta2_;
    T epsilon_;
    T weight_decay_;
    std::size_t step_count_ = 0;

public:
    AdamW(
        std::vector<Variable<T>> parameters,
        T learning_rate = static_cast<T>(0.001),
        T beta1 = static_cast<T>(0.9),
        T beta2 = static_cast<T>(0.999),
        T epsilon = static_cast<T>(1e-8),
        T weight_decay = static_cast<T>(0.01)
    )
        : parameters_(std::move(parameters)),
          first_moment_(optim_detail::make_state(parameters_)),
          second_moment_(optim_detail::make_state(parameters_)),
          learning_rate_(learning_rate),
          beta1_(beta1),
          beta2_(beta2),
          epsilon_(epsilon),
          weight_decay_(weight_decay) {
        optim_detail::validate_parameters(parameters_, learning_rate_);
        if (!std::isfinite(beta1_) || beta1_ < T{0} || beta1_ >= T{1} ||
            !std::isfinite(beta2_) || beta2_ < T{0} || beta2_ >= T{1} ||
            !(epsilon_ > T{0}) || !std::isfinite(epsilon_) ||
            weight_decay_ < T{0} || !std::isfinite(weight_decay_))
            throw std::invalid_argument("Hiperparametros AdamW invalidos");
    }

    void step() {
        optim_detail::validate_gradients(parameters_);
        if (step_count_ == std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("Contador de pasos AdamW agotado");
        ++step_count_;
        const T correction1 = T{1} -
            static_cast<T>(std::pow(beta1_, static_cast<T>(step_count_)));
        const T correction2 = T{1} -
            static_cast<T>(std::pow(beta2_, static_cast<T>(step_count_)));

        for (std::size_t p = 0; p < parameters_.size(); ++p) {
            auto& data = parameters_[p].mutable_data();
            const auto& gradient = parameters_[p].grad();
            auto& first = first_moment_[p];
            auto& second = second_moment_[p];

            for (std::size_t i = 0; i < data.size(); ++i) {
                const auto index = unravel_index(i, data.shape());
                const T g = gradient.at(index);
                first.at(index) = beta1_ * first.at(index) +
                    (T{1} - beta1_) * g;
                second.at(index) = beta2_ * second.at(index) +
                    (T{1} - beta2_) * g * g;

                const T first_hat = first.at(index) / correction1;
                const T second_hat = second.at(index) / correction2;
                const T adaptive = first_hat /
                    (static_cast<T>(std::sqrt(second_hat)) + epsilon_);
                data.at(index) -= learning_rate_ *
                    (adaptive + weight_decay_ * data.at(index));
            }
        }
    }

    AdamWState<T> state_dict() const { return {learning_rate_,beta1_,beta2_,epsilon_,weight_decay_,step_count_,optim_detail::capture_tensors(first_moment_),optim_detail::capture_tensors(second_moment_)}; }
    void load_state_dict(const AdamWState<T>& st) {
        if(!(st.learning_rate>T{0})||!std::isfinite(st.learning_rate)||!std::isfinite(st.beta1)||st.beta1<T{0}||st.beta1>=T{1}||!std::isfinite(st.beta2)||st.beta2<T{0}||st.beta2>=T{1}||!(st.epsilon>T{0})||!std::isfinite(st.epsilon)||st.weight_decay<T{0}||!std::isfinite(st.weight_decay))
            throw std::invalid_argument("Estado AdamW invalido");
        optim_detail::validate_tensor_states(st.first_moment,parameters_); optim_detail::validate_tensor_states(st.second_moment,parameters_);
        optim_detail::restore_tensors(st.first_moment,first_moment_); optim_detail::restore_tensors(st.second_moment,second_moment_);
        learning_rate_=st.learning_rate; beta1_=st.beta1; beta2_=st.beta2; epsilon_=st.epsilon; weight_decay_=st.weight_decay; step_count_=st.step_count;
    }
    T learning_rate() const { return learning_rate_; }
    void set_learning_rate(T value) {
        if (!(value > T{0}) || !std::isfinite(value))
            throw std::invalid_argument("learning_rate debe ser positivo y finito");
        learning_rate_ = value;
    }
    void zero_grad() { optim_detail::zero_grad(parameters_); }
};

template<typename OptimizerType, typename T>
class StepLR {
    OptimizerType* optimizer_;
    std::size_t step_size_;
    T gamma_;
    std::size_t epoch_ = 0;

public:
    StepLR(OptimizerType& optimizer, std::size_t step_size, T gamma)
        : optimizer_(&optimizer), step_size_(step_size), gamma_(gamma) {
        if (step_size_ == 0 || !(gamma_ > T{0}) || gamma_ > T{1} ||
            !std::isfinite(gamma_))
            throw std::invalid_argument("Parametros StepLR invalidos");
    }

    void step() {
        if (epoch_ == std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("Contador StepLR agotado");
        const std::size_t next_epoch = epoch_ + 1;
        T next_rate = optimizer_->learning_rate();
        if (next_epoch % step_size_ == 0) {
            next_rate *= gamma_;
            if (!(next_rate > T{0}) || !std::isfinite(next_rate))
                throw std::overflow_error("Learning rate StepLR fuera de rango");
            optimizer_->set_learning_rate(next_rate);
        }
        epoch_ = next_epoch;
    }

    struct State { std::size_t epoch, step_size; T gamma, learning_rate; };
    State state_dict() const { return {epoch_,step_size_,gamma_,optimizer_->learning_rate()}; }
    void load_state_dict(const State& st) {
        if(st.step_size==0 || !(st.gamma>T{0}) || st.gamma>T{1} || !std::isfinite(st.gamma) ||
           !(st.learning_rate>T{0}) || !std::isfinite(st.learning_rate))
            throw std::invalid_argument("Estado StepLR invalido");
        optimizer_->set_learning_rate(st.learning_rate);
        epoch_=st.epoch; step_size_=st.step_size; gamma_=st.gamma;
    }
    std::size_t epoch() const { return epoch_; }
};

} // namespace rcc
