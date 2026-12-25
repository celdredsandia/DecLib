// Internal: the one-dimensional Jiang-Shu WENO face reconstruction of the
// TRiSK edge values (potential vorticity in Q, depth in MassFluxRatio).
#pragma once

#include <array>

#include "declib/core/types.hpp"

namespace declib::detail::trisk {

// Jiang-Shu WENO reconstruction at the face between positions 2 and 3 of a
// line of six values, biased to the left (upwind side 2), for any number
// type with + - * / (the stencil representation's expressions): the order-5
// (positions 0 to 4) or order-3 (1 to 3) formula, assuming its positions are
// present, of the values p with the weights that the values q give (p = q:
// the reconstruction; other p: its linearization with the weights frozen
// at q).
template <class Num>
Num weno_value(int order, const std::array<Num, 6>& q, const std::array<Num, 6>& p, Real eps)
{
    if (order == 5) {
        const Num &a = q[0], &b = q[1], &c = q[2], &d = q[3], &e = q[4];
        const Num t0 = a - 2 * b + c, u0 = a - 4 * b + 3 * c;
        const Num t1 = b - 2 * c + d, u1 = b - d;
        const Num t2 = c - 2 * d + e, u2 = 3 * c - 4 * d + e;
        const Num b0 = Real(13.0 / 12) * t0 * t0 + Real(0.25) * u0 * u0;
        const Num b1 = Real(13.0 / 12) * t1 * t1 + Real(0.25) * u1 * u1;
        const Num b2 = Real(13.0 / 12) * t2 * t2 + Real(0.25) * u2 * u2;
        const Num e0 = eps + b0, e1 = eps + b1, e2 = eps + b2;
        const Num a0 = Real(0.1) / (e0 * e0), a1 = Real(0.6) / (e1 * e1), a2 = Real(0.3) / (e2 * e2);
        const Num p0 = (2 * p[0] - 7 * p[1] + 11 * p[2]) / Real(6);
        const Num p1 = (-1 * p[1] + 5 * p[2] + 2 * p[3]) / Real(6);
        const Num p2 = (2 * p[2] + 5 * p[3] - p[4]) / Real(6);
        return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2);
    }
    const Num d0 = q[2] - q[1], d1 = q[3] - q[2];
    const Num e0 = eps + d0 * d0, e1 = eps + d1 * d1;
    const Num a0 = Real(1.0 / 3) / (e0 * e0), a1 = Real(2.0 / 3) / (e1 * e1);
    const Num p0 = Real(-0.5) * p[1] + Real(1.5) * p[2], p1 = Real(0.5) * p[2] + Real(0.5) * p[3];
    return (a0 * p0 + a1 * p1) / (a0 + a1);
}

template <class Num>
Num weno_value(int order, const std::array<Num, 6>& q, Real eps)
{
    return weno_value(order, q, q, eps);
}

} // namespace declib::detail::trisk
