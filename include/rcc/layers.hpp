#pragma once

#include "modules.hpp"

namespace rcc {
namespace nn {

// Backward-compatible non-templated name for the double-precision Linear
// module. The implementation and autograd behavior live in modules.hpp.
using Linear = ::rcc::Linear<double>;

} // namespace nn
} // namespace rcc
