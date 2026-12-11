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

} // namespace declib::detail::trisk
