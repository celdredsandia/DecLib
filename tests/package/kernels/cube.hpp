// The code of a point function of an application: x -> a x^3.
#pragma once

#include "declib/kernel/dual.hpp"

namespace consumer_kernels {

struct Cube {
    static constexpr int inputs = 1, outputs = 1;
    declib::Real a;

    template <class S>
    DECLIB_KERNEL_FUNCTION int operator()(const S* in, S* out) const
    {
        out[0] = a * in[0] * in[0] * in[0];
        return 0;
    }
};

} // namespace consumer_kernels
