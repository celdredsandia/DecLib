// Internal: the one-dimensional Jiang-Shu WENO face reconstruction of the
// TRiSK edge values (potential vorticity in Q, depth in MassFluxRatio).
#pragma once

#include <array>

#include "declib/core/types.hpp"

namespace declib::detail::trisk {

// Jiang-Shu WENO reconstruction at the face between positions 2 and 3 of a
// line of six values, biased to the left (upwind side 2), as weights over
// the six positions. False if a needed position is missing.
inline bool weno_left(int order, const std::array<Real, 6>& q, const std::array<bool, 6>& ok, Real eps,
               std::array<Real, 6>& lam)
{
    lam.fill(0);
    if (order == 5) {
        for (int m = 0; m < 5; ++m)
            if (!ok[m]) return false;
        const Real a = q[0], b = q[1], c = q[2], d = q[3], e = q[4];
        const Real beta[3] = {13.0 / 12 * (a - 2 * b + c) * (a - 2 * b + c) + 0.25 * (a - 4 * b + 3 * c) * (a - 4 * b + 3 * c),
                              13.0 / 12 * (b - 2 * c + d) * (b - 2 * c + d) + 0.25 * (b - d) * (b - d),
                              13.0 / 12 * (c - 2 * d + e) * (c - 2 * d + e) + 0.25 * (3 * c - 4 * d + e) * (3 * c - 4 * d + e)};
        const Real dw[3] = {0.1, 0.6, 0.3};
        Real alpha[3], sum = 0;
        for (int r = 0; r < 3; ++r) {
            alpha[r] = dw[r] / ((eps + beta[r]) * (eps + beta[r]));
            sum += alpha[r];
        }
        const Real w0 = alpha[0] / sum, w1 = alpha[1] / sum, w2 = alpha[2] / sum;
        lam[0] += w0 * 2.0 / 6;
        lam[1] += w0 * -7.0 / 6 + w1 * -1.0 / 6;
        lam[2] += w0 * 11.0 / 6 + w1 * 5.0 / 6 + w2 * 2.0 / 6;
        lam[3] += w1 * 2.0 / 6 + w2 * 5.0 / 6;
        lam[4] += w2 * -1.0 / 6;
        return true;
    }
    for (int m = 1; m < 4; ++m)
        if (!ok[m]) return false;
    const Real b0 = (q[2] - q[1]) * (q[2] - q[1]), b1 = (q[3] - q[2]) * (q[3] - q[2]);
    const Real a0 = (1.0 / 3) / ((eps + b0) * (eps + b0)), a1 = (2.0 / 3) / ((eps + b1) * (eps + b1));
    const Real w0 = a0 / (a0 + a1), w1 = a1 / (a0 + a1);
    lam[1] += w0 * -0.5;
    lam[2] += w0 * 1.5 + w1 * 0.5;
    lam[3] += w1 * 0.5;
    return true;
}

// The same reconstruction as a value, for any number type with + - * /
// (Real, the forward-mode WenoDual below, the stencil representation's
// expressions): the order-5 (positions 0 to 4) or order-3 (1 to 3) formula,
// assuming its positions are present.
template <class Num>
Num weno_value(int order, const std::array<Num, 6>& q, Real eps)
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
        const Num p0 = (2 * a - 7 * b + 11 * c) / Real(6);
        const Num p1 = (-1 * b + 5 * c + 2 * d) / Real(6);
        const Num p2 = (2 * c + 5 * d - e) / Real(6);
        return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2);
    }
    const Num &b = q[1], &c = q[2], &d = q[3];
    const Num d0 = c - b, d1 = d - c;
    const Num e0 = eps + d0 * d0, e1 = eps + d1 * d1;
    const Num a0 = Real(1.0 / 3) / (e0 * e0), a1 = Real(2.0 / 3) / (e1 * e1);
    const Num p0 = Real(-0.5) * b + Real(1.5) * c, p1 = Real(0.5) * c + Real(0.5) * d;
    return (a0 * p0 + a1 * p1) / (a0 + a1);
}

// A value with its derivatives in the six positions of a WENO line.
struct WenoDual {
    Real v = 0;
    std::array<Real, 6> d{};
    WenoDual() = default;
    WenoDual(Real x) : v(x) {} // NOLINT: implicit, so that constants mix in
    friend WenoDual operator+(WenoDual a, const WenoDual& b)
    {
        a.v += b.v;
        for (int k = 0; k < 6; ++k) a.d[k] += b.d[k];
        return a;
    }
    friend WenoDual operator-(WenoDual a, const WenoDual& b)
    {
        a.v -= b.v;
        for (int k = 0; k < 6; ++k) a.d[k] -= b.d[k];
        return a;
    }
    friend WenoDual operator*(WenoDual a, const WenoDual& b)
    {
        for (int k = 0; k < 6; ++k) a.d[k] = a.d[k] * b.v + a.v * b.d[k];
        a.v *= b.v;
        return a;
    }
    friend WenoDual operator/(WenoDual a, const WenoDual& b)
    {
        const Real q = a.v / b.v;
        for (int k = 0; k < 6; ++k) a.d[k] = (a.d[k] - q * b.d[k]) / b.v;
        a.v = q;
        return a;
    }
};

// The derivatives of the WENO value in the six positions (the exact
// Jacobian row of the reconstruction; the weights' derivatives included).
inline std::array<Real, 6> weno_gradient(int order, const std::array<Real, 6>& q, Real eps)
{
    std::array<WenoDual, 6> x;
    for (int m = 0; m < 6; ++m) {
        x[m].v = q[m];
        x[m].d[m] = 1;
    }
    return weno_value(order, x, eps).d;
}

} // namespace declib::detail::trisk
