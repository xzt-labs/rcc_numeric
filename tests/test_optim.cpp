#include "rcc/optim.hpp"
#include "rcc/losses.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace rcc;

    Variable<float> weight_sgd(Tensor<float>({}, {0.0f}), true);
    Variable<float> input(Tensor<float>({}, {1.0f}), false);
    Tensor<float> target({}, {3.0f});
    SGD<float> sgd({weight_sgd}, 0.1f);
    for (int step = 0; step < 30; ++step) {
        auto prediction = multiply(weight_sgd, input);
        auto loss = mse_loss(prediction, target);
        loss.backward();
        sgd.step();
        sgd.zero_grad();
    }
    assert(std::abs(weight_sgd.data().at({}) - 3.0f) < 0.01f);

    Variable<float> weight_momentum(Tensor<float>({}, {0.0f}), true);
    Momentum<float> momentum({weight_momentum}, 0.01f, 0.9f);
    for (int step = 0; step < 200; ++step) {
        auto loss = mse_loss(
            multiply(weight_momentum, input), target
        );
        loss.backward();
        momentum.step();
        momentum.zero_grad();
    }
    assert(std::abs(weight_momentum.data().at({}) - 3.0f) < 0.02f);

    Variable<float> weight_adam(Tensor<float>({}, {0.0f}), true);
    Adam<float> adam({weight_adam}, 0.1f);
    for (int step = 0; step < 100; ++step) {
        auto loss = mse_loss(multiply(weight_adam, input), target);
        loss.backward();
        adam.step();
        adam.zero_grad();
    }
    assert(std::abs(weight_adam.data().at({}) - 3.0f) < 0.02f);

    Variable<float> weight_adamw(Tensor<float>({}, {0.0f}), true);
    AdamW<float> adamw({weight_adamw}, 0.05f, 0.9f, 0.999f, 1e-8f, 0.001f);
    for (int step = 0; step < 120; ++step) {
        auto loss = mse_loss(multiply(weight_adamw, input), target);
        loss.backward();
        adamw.step();
        adamw.zero_grad();
    }
    assert(std::abs(weight_adamw.data().at({}) - 3.0f) < 0.05f);

    Variable<float> clipped_parameter(
        Tensor<float>({2}, {1.0f, 1.0f}), true
    );
    Variable<float> clipping_coefficients(
        Tensor<float>({2}, {3.0f, 4.0f}), false
    );
    sum(multiply(clipped_parameter, clipping_coefficients)).backward();
    std::vector<Variable<float>> clipping_parameters{clipped_parameter};
    const float original_norm = clip_grad_norm(clipping_parameters, 1.0f);
    assert(std::abs(original_norm - 5.0f) < 1e-6f);
    assert(std::abs(clipped_parameter.grad().at({0}) - 0.6f) < 1e-6f);
    assert(std::abs(clipped_parameter.grad().at({1}) - 0.8f) < 1e-6f);

    SGD<float> scheduled_optimizer({weight_sgd}, 0.1f);
    StepLR<SGD<float>, float> scheduler(scheduled_optimizer, 2, 0.5f);
    scheduler.step();
    assert(std::abs(scheduled_optimizer.learning_rate() - 0.1f) < 1e-7f);
    scheduler.step();
    assert(std::abs(scheduled_optimizer.learning_rate() - 0.05f) < 1e-7f);
    scheduler.step();
    scheduler.step();
    assert(std::abs(scheduled_optimizer.learning_rate() - 0.025f) < 1e-7f);

    bool rejected = false;
    try {
        (void)clip_grad_norm(clipping_parameters, 0.0f);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        SGD<float> invalid({weight_sgd}, 0.0f);
        (void)invalid;
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        Variable<float> frozen(Tensor<float>({}, {1.0f}), false);
        SGD<float> invalid({frozen}, 0.1f);
        (void)invalid;
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);


    // Reject non-finite constructor hyperparameters.
    rejected = false;
    try { SGD<float> invalid({weight_sgd}, std::numeric_limits<float>::infinity()); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { Momentum<float> invalid({weight_sgd}, 0.1f, std::numeric_limits<float>::quiet_NaN()); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { Adam<float> invalid({weight_sgd}, 0.1f,
        std::numeric_limits<float>::quiet_NaN(), 0.999f, 1e-8f); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { Adam<float> invalid({weight_sgd}, 0.1f, 0.9f, 0.999f,
        std::numeric_limits<float>::infinity()); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { AdamW<float> invalid({weight_sgd}, 0.1f, 0.9f, 0.999f,
        1e-8f, std::numeric_limits<float>::quiet_NaN()); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { SGD<float> invalid({weight_sgd, weight_sgd}, 0.1f); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try {
        std::vector<Variable<float>> duplicate_clipping_parameters{
            clipped_parameter, clipped_parameter
        };
        (void)clip_grad_norm(duplicate_clipping_parameters, 1.0f);
    }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // A non-finite gradient is rejected before parameter mutation.
    Variable<float> guarded_parameter(
        Tensor<float>({2}, {2.0f, 3.0f}), true
    );
    guarded_parameter.mutable_grad().at({0}) = 1.0f;
    guarded_parameter.mutable_grad().at({1}) =
        std::numeric_limits<float>::quiet_NaN();
    const auto guarded_before = guarded_parameter.data();
    SGD<float> guarded_sgd({guarded_parameter}, 0.1f);
    rejected = false;
    try { guarded_sgd.step(); }
    catch (const std::domain_error&) { rejected = true; }
    assert(rejected);
    assert(guarded_parameter.data().at({0}) == guarded_before.at({0}));
    assert(guarded_parameter.data().at({1}) == guarded_before.at({1}));

    AdamW<float> guarded_adamw({guarded_parameter}, 0.1f);
    rejected = false;
    try { guarded_adamw.step(); }
    catch (const std::domain_error&) { rejected = true; }
    assert(rejected);
    assert(guarded_parameter.data().at({0}) == guarded_before.at({0}));
    assert(guarded_parameter.data().at({1}) == guarded_before.at({1}));


    // Optimizer snapshots must be detached and preserve exact continuation.
    Variable<double> adam_source(Tensor<double>({2},{1.0, -2.0}),true);
    Adam<double> adam_source_opt({adam_source},0.03,0.8,0.95,1e-9);
    for(int i=0;i<4;++i) {
        adam_source.mutable_grad().at({0})=0.25+i*0.1;
        adam_source.mutable_grad().at({1})=-0.5+i*0.05;
        adam_source_opt.step();
    }
    auto adam_snapshot=adam_source_opt.state_dict();
    Variable<double> adam_restored(Tensor<double>({2},{
        adam_source.data().at({0}),adam_source.data().at({1})}),true);
    Adam<double> adam_restored_opt({adam_restored},0.01);
    adam_restored_opt.load_state_dict(adam_snapshot);
    // Mutating a snapshot cannot mutate the live optimizer's internal moments.
    adam_snapshot.first_moment[0].values[0]=999.0;
    for(int i=0;i<5;++i) {
        const double g0=0.7-i*0.03, g1=-0.2+i*0.02;
        adam_source.mutable_grad().at({0})=g0; adam_source.mutable_grad().at({1})=g1;
        adam_restored.mutable_grad().at({0})=g0; adam_restored.mutable_grad().at({1})=g1;
        adam_source_opt.step(); adam_restored_opt.step();
    }
    assert(std::abs(adam_source.data().at({0})-adam_restored.data().at({0}))<1e-12);
    assert(std::abs(adam_source.data().at({1})-adam_restored.data().at({1}))<1e-12);

    Variable<double> momentum_source(Tensor<double>({1},{2.0}),true);
    Momentum<double> momentum_source_opt({momentum_source},0.02,0.7);
    momentum_source.mutable_grad().at({0})=0.4; momentum_source_opt.step();
    auto momentum_snapshot=momentum_source_opt.state_dict();
    Variable<double> momentum_restored(Tensor<double>({1},{momentum_source.data().at({0})}),true);
    Momentum<double> momentum_restored_opt({momentum_restored},0.1);
    momentum_restored_opt.load_state_dict(momentum_snapshot);
    for(int i=0;i<3;++i) {
        momentum_source.mutable_grad().at({0})=0.3+i*0.1;
        momentum_restored.mutable_grad().at({0})=0.3+i*0.1;
        momentum_source_opt.step(); momentum_restored_opt.step();
    }
    assert(std::abs(momentum_source.data().at({0})-momentum_restored.data().at({0}))<1e-12);

    Variable<double> adamw_source(Tensor<double>({1},{1.5}),true);
    AdamW<double> adamw_source_opt({adamw_source},0.01,0.85,0.97,1e-9,0.02);
    adamw_source.mutable_grad().at({0})=0.6; adamw_source_opt.step();
    auto adamw_snapshot=adamw_source_opt.state_dict();
    Variable<double> adamw_restored(Tensor<double>({1},{adamw_source.data().at({0})}),true);
    AdamW<double> adamw_restored_opt({adamw_restored});
    adamw_restored_opt.load_state_dict(adamw_snapshot);
    for(int i=0;i<3;++i) {
        adamw_source.mutable_grad().at({0})=0.2+i*0.1;
        adamw_restored.mutable_grad().at({0})=0.2+i*0.1;
        adamw_source_opt.step(); adamw_restored_opt.step();
    }
    assert(std::abs(adamw_source.data().at({0})-adamw_restored.data().at({0}))<1e-12);

    // Invalid state is rejected transactionally.
    auto invalid_snapshot=adam_source_opt.state_dict();
    invalid_snapshot.second_moment[0].shape={99};
    const double before_invalid=adam_restored.data().at({0});
    rejected=false;
    try { adam_restored_opt.load_state_dict(invalid_snapshot); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    assert(adam_restored.data().at({0})==before_invalid);

    SGD<float> scheduler_optimizer({weight_sgd},0.2f);
    StepLR<SGD<float>,float> scheduler_source(scheduler_optimizer,3,0.5f);
    scheduler_source.step(); scheduler_source.step(); scheduler_source.step();
    auto scheduler_state=scheduler_source.state_dict();
    SGD<float> scheduler_restored_optimizer({weight_sgd},0.9f);
    StepLR<SGD<float>,float> scheduler_restored(scheduler_restored_optimizer,3,0.5f);
    scheduler_restored.load_state_dict(scheduler_state);
    assert(scheduler_restored.epoch()==3);
    assert(std::abs(scheduler_restored_optimizer.learning_rate()-0.1f)<1e-7f);

    std::cout << "SGD Y MOMENTUM: OK\n";
    std::cout << "ADAM Y ADAMW: OK\n";
    std::cout << "DESCENSO DE PERDIDA: OK\n";
    std::cout << "VALIDACION DE OPTIMIZADORES: OK\n";
    std::cout << "TODAS LAS PRUEBAS OPTIM: OK\n";
}
