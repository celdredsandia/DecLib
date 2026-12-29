// Code of a point function for generated kernels (test_stencil_operator.cpp).
#pragma once

#include "declib/kernel/dual.hpp"

namespace test_kernels {

// (x, b) to (r, r b) with r the real root of r^3 + r = x, by Newton's method, error 1 for |x| > limit. The weight of the
// second value is the sum of a table: 1 in the tests.
struct CubicRoot {
    static constexpr int inputs = 2, outputs = 2;
    declib::Real limit;
    const declib::Real* table;
    int entries;

    DECLIB_KERNEL_FUNCTION static declib::Real root(declib::Real x)
    {
        declib::Real r = x / (1 + declib::kernel::abs(x));
        for (int it = 0; it < 200; ++it) {
            const declib::Real d = (r * r * r + r - x) / (3 * r * r + 1);
            r -= d;
            if (declib::kernel::abs(d) <= 1e-16 * (1 + declib::kernel::abs(r))) break;
        }
        return r;
    }

    template <class S>
    DECLIB_KERNEL_FUNCTION int operator()(const S* in, S* out) const
    {
        const declib::Real x = declib::kernel::value(in[0]);
        if (!(declib::kernel::abs(x) <= limit)) return 1;
        const declib::Real r = root(x), r1 = 1 / (3 * r * r + 1);
        out[0] = declib::kernel::compose(in[0], r, r1, -6 * r * r1 * r1 * r1); // the implicit function theorem
        declib::Real weight = 0;
        for (int i = 0; i < entries; ++i) weight += table[i];
        out[1] = weight * out[0] * in[1];
        return 0;
    }
};

// The largest of N values, with no derivatives.
template <int N>
struct Largest {
    static constexpr int inputs = N, outputs = 1;
    DECLIB_KERNEL_FUNCTION int operator()(const declib::Real* in, declib::Real* out) const
    {
        out[0] = in[0];
        for (int i = 1; i < N; ++i) out[0] = declib::kernel::max(out[0], in[i]);
        return 0;
    }
};

} // namespace test_kernels
