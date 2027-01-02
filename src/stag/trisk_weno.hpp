// Internal: the one-dimensional WENO face reconstruction of the TRiSK edge
// values (potential vorticity in Q, depth in MassFluxRatio) and of FaceValue,
// on cells of any width.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

#include "declib/core/error.hpp"
#include "declib/core/types.hpp"
#include "declib/operators/interior_product.hpp"

namespace declib::detail::trisk {

// The width of a cell of a line relative to that of another one, exactly 1
// where they are equal up to round-off (so that uniform grids have constant
// weights).
inline Real relative_width(Real w, Real reference)
{
    const Real r = w / reference;
    return std::abs(r - 1) < 1e-11 ? 1 : r;
}

// The weights of JiangShu and Z are the ones that weno_value() has.
inline void require_weno_weights(WenoWeights w, const std::string& who)
{
    if (w != WenoWeights::JiangShu && w != WenoWeights::Z)
        throw TypeError(who + ": the WENO weights must be those of Jiang and Shu or the Z weights");
}

// The weights alpha_k from the linear weights g, eps + the indicators e, and
// the square of the difference tau of the first and the last indicator.
template <class Num, class Weight>
Num weno_alpha(const Weight& g, const Num& e, const Num& tau2, WenoWeights weights)
{
    return weights == WenoWeights::Z ? g * (Real(1) + tau2 / (e * e)) : g / (e * e);
}

// The weights of the candidates from their linear weights g and the smoothness indicators b of the cells: alpha, whose
// sum the result is divided by.
struct WenoRule {
    Real eps;
    WenoWeights weights;
    template <class Num, class Weight, std::size_t K>
    std::array<Num, K> operator()(const std::array<Weight, K>& g, const std::array<Num, K>& b) const
    {
        const Num tau2 = weights == WenoWeights::Z ? (b[0] - b[K - 1]) * (b[0] - b[K - 1]) : b[0];
        std::array<Num, K> a;
        for (std::size_t k = 0; k < K; ++k) a[k] = weno_alpha(g[k], Num(eps + b[k]), tau2, weights);
        return a;
    }
};

// As the next function, on cells of one width.
template <class Num, class Rule>
Num face_of_candidates(int order, const std::array<Num, 6>& q, const std::array<Num, 6>& p, const Rule& rule)
{
    if (order == 5) {
        const Num &a = q[0], &b = q[1], &c = q[2], &d = q[3], &e = q[4];
        const Num t0 = a - 2 * b + c, u0 = a - 4 * b + 3 * c;
        const Num t1 = b - 2 * c + d, u1 = b - d;
        const Num t2 = c - 2 * d + e, u2 = 3 * c - 4 * d + e;
        const Num b0 = Real(13.0 / 12) * t0 * t0 + Real(0.25) * u0 * u0;
        const Num b1 = Real(13.0 / 12) * t1 * t1 + Real(0.25) * u1 * u1;
        const Num b2 = Real(13.0 / 12) * t2 * t2 + Real(0.25) * u2 * u2;
        const auto [a0, a1, a2] = rule(std::array<Real, 3>{0.1, 0.6, 0.3}, std::array<Num, 3>{b0, b1, b2});
        const Num p0 = (2 * p[0] - 7 * p[1] + 11 * p[2]) / Real(6);
        const Num p1 = (-1 * p[1] + 5 * p[2] + 2 * p[3]) / Real(6);
        const Num p2 = (2 * p[2] + 5 * p[3] - p[4]) / Real(6);
        return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2);
    }
    const Num d0 = q[2] - q[1], d1 = q[3] - q[2];
    const Num b0 = d0 * d0, b1 = d1 * d1;
    const auto [a0, a1] = rule(std::array<Real, 2>{1.0 / 3, 2.0 / 3}, std::array<Num, 2>{b0, b1});
    const Num p0 = Real(-0.5) * p[1] + Real(1.5) * p[2], p1 = Real(0.5) * p[2] + Real(0.5) * p[3];
    return (a0 * p0 + a1 * p1) / (a0 + a1);
}

// Reconstruction from candidates, as WENO, at the face between positions 2 and 3 of a line of six
// cells, biased to the left (upwind side 2), for any number type with
// + - * / (the stencil representation's expressions): the order-5 (positions
// 0 to 4) or order-3 (1 to 3) formula, assuming its positions are present, of
// the means p of the cells of widths w (only their ratios matter), with the
// weights that the rule makes of the means q (p = q: the reconstruction; other p: its
// linearization with the weights frozen at q). A first or last cell of width
// 0 is a point value there.
//
// Each candidate is the polynomial with the means of its cells. With the
// divided differences
//   d_ab = (q_b - q_a) / (w_a + w_b),  s_abc = (d_bc - d_ab) / (w_a + w_b + w_c)
// it has at the face the value q_2 + w_2 (d_12 + s_012 (w_1 + w_2)) on cells
// 0 to 2 and q_2 + w_2 (d_23 - s w_3) on 1 to 3 (s_123) and 2 to 4 (s_234).
// The linear weights give the polynomial on the whole stencil; the
// smoothness indicators are those of Jiang and Shu, integrals over cell 2 of
// the squared derivatives.
template <class Num, class Rule>
Num face_of_candidates(int order, const std::array<Num, 6>& q, const std::array<Num, 6>& p, const std::array<Num, 6>& w,
                       const Rule& rule)
{
    const Num w12 = w[1] + w[2], w23 = w[2] + w[3], w123 = w12 + w[3];
    const Num i12 = Real(1) / w12, i23 = Real(1) / w23;
    // d_12, d_23 of the values f.
    const auto d12 = [&](const std::array<Num, 6>& f) { return (f[2] - f[1]) * i12; };
    const auto d23 = [&](const std::array<Num, 6>& f) { return (f[3] - f[2]) * i23; };
    if (order == 5) {
        const Num w01 = w[0] + w[1], w34 = w[3] + w[4], w012 = w01 + w[2], w234 = w23 + w[4];
        const Num i01 = Real(1) / w01, i34 = Real(1) / w34, i012 = Real(1) / w012, i123 = Real(1) / w123, i234 = Real(1) / w234;
        const auto s012 = [&](const std::array<Num, 6>& f) { return (d12(f) - (f[1] - f[0]) * i01) * i012; };
        const auto s123 = [&](const std::array<Num, 6>& f) { return (d23(f) - d12(f)) * i123; };
        const auto s234 = [&](const std::array<Num, 6>& f) { return ((f[4] - f[3]) * i34 - d23(f)) * i234; };
        // The derivatives of the candidates at the centre of cell 2 times w_2, and their second derivatives times w_2^2.
        const Num half = Real(0.5) * w[2], ww = w[2] * w[2];
        const Num s0 = s012(q), s1 = s123(q), s2 = s234(q);
        const Num u0 = 2 * w[2] * (d12(q) + s0 * (w[1] + half));
        const Num u1 = 2 * w[2] * (d12(q) + s1 * (w[1] + half));
        const Num u2 = 2 * w[2] * (d23(q) - s2 * (w[3] + half));
        const Num t0 = 6 * ww * s0, t1 = 6 * ww * s1, t2 = 6 * ww * s2;
        const Num b0 = Real(13.0 / 12) * t0 * t0 + u0 * u0;
        const Num b1 = Real(13.0 / 12) * t1 * t1 + u1 * u1;
        const Num b2 = Real(13.0 / 12) * t2 * t2 + u2 * u2;
        const Num all = w012 + w34;
        const Num g0 = w[3] * w34 / ((w012 + w[3]) * all), g2 = w12 * w012 / ((w12 + w34) * all), g1 = Real(1) - g0 - g2;
        const auto [a0, a1, a2] = rule(std::array<Num, 3>{g0, g1, g2}, std::array<Num, 3>{b0, b1, b2});
        const Num p0 = d12(p) + s012(p) * w12, p1 = d23(p) - s123(p) * w[3], p2 = d23(p) - s234(p) * w[3];
        return p[2] + w[2] * (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2);
    }
    const Num t0 = 2 * w[2] * d12(q), t1 = 2 * w[2] * d23(q);
    const Num b0 = t0 * t0, b1 = t1 * t1;
    const Num g0 = w[3] / w123, g1 = w12 / w123;
    const auto [a0, a1] = rule(std::array<Num, 2>{g0, g1}, std::array<Num, 2>{b0, b1});
    return p[2] + w[2] * (a0 * d12(p) + a1 * d23(p)) / (a0 + a1);
}

// The two with the weights of WENO.
template <class Num>
Num weno_value(int order, const std::array<Num, 6>& q, const std::array<Num, 6>& p, Real eps, WenoWeights weights)
{
    return face_of_candidates(order, q, p, WenoRule{eps, weights});
}

template <class Num>
Num weno_value(int order, const std::array<Num, 6>& q, const std::array<Num, 6>& p, const std::array<Num, 6>& w, Real eps,
               WenoWeights weights)
{
    return face_of_candidates(order, q, p, w, WenoRule{eps, weights});
}

// The weights of the means of 2 K cells of widths w in the value at the face
// in their middle of the polynomial that has these means.
template <std::size_t K>
std::array<Real, 2 * K> centered_weights(const std::array<Real, 2 * K>& w)
{
    constexpr std::size_t n = 2 * K;
    std::array<Real, n> out{};
    bool uniform = true;
    for (Real x : w) uniform = uniform && x == w[0];
    if (uniform && (K == 2 || K == 3)) {
        constexpr Real w4[2] = {Real(7) / 12, Real(-1) / 12}, w6[3] = {Real(37) / 60, Real(-8) / 60, Real(1) / 60};
        for (std::size_t k = 0; k < K; ++k) out[K + k] = out[K - 1 - k] = K == 2 ? w4[k] : w6[k];
        return out;
    }
    // The derivative at face K of the interpolant of the primitive, whose value at face j is the sum of w_i q_i, i < j.
    std::array<Real, n + 1> x{}, slope{};
    for (std::size_t i = 0; i < n; ++i) x[i + 1] = x[i] + w[i];
    for (std::size_t j = 0; j <= n; ++j) {
        if (j == K) {
            for (std::size_t m = 0; m <= n; ++m)
                if (m != K) slope[K] += 1 / (x[K] - x[m]);
            continue;
        }
        slope[j] = 1 / (x[j] - x[K]);
        for (std::size_t m = 0; m <= n; ++m)
            if (m != j && m != K) slope[j] *= (x[K] - x[m]) / (x[j] - x[m]);
    }
    Real sum = 0;
    for (std::size_t i = n; i-- > 0;) {
        sum += slope[i + 1];
        out[i] = w[i] * sum;
    }
    return out;
}

} // namespace declib::detail::trisk
