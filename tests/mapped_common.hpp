// Shared helpers for the tests on mapped (curvilinear) geometries.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <memory>
#include <span>

#include "common.hpp"

namespace declib::test::mapped {

/// Default reference cells of the mapped-geometry tests.
inline const std::array<PetscInt, 3> cells{6, 5, 4};

// A batched map that applies f point by point.
inline MapFunction per_point(int n, std::function<void(const Real*, Real*)> f, int out_per_point)
{
    return [=](std::span<const Real> in, std::span<Real> out) {
        const std::size_t P = in.size() / static_cast<std::size_t>(n);
        for (std::size_t p = 0; p < P; ++p) f(in.data() + p * n, out.data() + p * out_per_point);
    };
}

// x = xi + eps * prod_b sin(2 pi xi_b / L_b) * (1, ..., 1): a smooth, non-orthogonal
// perturbation of the identity, periodic with shift L_a along every axis.
struct Perturbed {
    int n;
    Real eps = 0.04;
    std::array<Real, 3> L{1, 1, 1};

    Real s(const Real* xi) const
    {
        Real v = 1;
        for (int b = 0; b < n; ++b) v *= std::sin(2 * test::pi * xi[b] / L[b]);
        return v;
    }
    MapFunction map() const
    {
        const Perturbed self = *this;
        return per_point(n, [self](const Real* xi, Real* x) {
            const Real v = self.s(xi);
            for (int a = 0; a < self.n; ++a) x[a] = xi[a] + self.eps * v;
        }, n);
    }
    MapFunction jacobian() const
    {
        const Perturbed self = *this;
        const int nn = n;
        return per_point(n, [self, nn](const Real* xi, Real* J) {
            for (int b = 0; b < nn; ++b) {
                Real ds = 2 * test::pi / self.L[b];
                for (int c = 0; c < nn; ++c) {
                    const Real t = 2 * test::pi * xi[c] / self.L[c];
                    ds *= c == b ? std::cos(t) : std::sin(t);
                }
                for (int a = 0; a < nn; ++a) J[a * nn + b] = (a == b ? 1 : 0) + self.eps * ds;
            }
        }, n * n);
    }
};

// Identity map: an AnalyticGeometry that must reproduce RectilinearGeometry.
inline MapFunction identity(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) { std::copy(xi, xi + n, x); }, n);
}

// Polar (2D) and cylindrical (3D) coordinates: xi = (r, theta[, z]) on
// [1, 2] x [0, pi/2] [x [0, 1]]. Orthogonal, det J = r.
inline MapFunction polar(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        x[0] = xi[0] * std::cos(xi[1]);
        x[1] = xi[0] * std::sin(xi[1]);
        if (n == 3) x[2] = xi[2];
    }, n);
}

template <int Dim>
inline std::shared_ptr<const stag::Topology<Dim>> topology(std::array<bool, 3> per, std::array<PetscInt, 3> N = cells,
                                                         int stencil_width = 1)
{
    typename stag::Topology<Dim>::Options o;
    o.stencil_width = stencil_width;
    for (int a = 0; a < Dim; ++a) {
        o.cells[a] = N[a];
        o.boundary[a] = per[a] ? stag::Boundary::Periodic : stag::Boundary::Ghosted;
    }
    return stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
}

// A manifold of dimension n with an AnalyticGeometry built by `make`.
template <class Make>
std::shared_ptr<const DiscreteManifold> analytic_manifold(int n, std::array<bool, 3> per, Make&& make,
                                                          std::array<PetscInt, 3> N = cells,
                                                          const GridMapping& mapping = GridMapping::straight_on_primal(),
                                                          int stencil_width = 1)
{
    auto build = [&]<int Dim>() -> std::shared_ptr<const DiscreteManifold> {
        auto topo = topology<Dim>(per, N, stencil_width);
        typename stag::AnalyticGeometry<Dim>::Options o;
        make(o);
        return DiscreteManifold::create(topo, stag::AnalyticGeometry<Dim>::create(topo, o),
                                        mapping);
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// A manifold of dimension n with a PolynomialGeometry interpolating `map`.
template <class Make>
std::shared_ptr<const DiscreteManifold> polynomial_manifold(int n, std::array<bool, 3> per, const MapFunction& map,
                                                            Make&& make, std::array<PetscInt, 3> N = cells,
                                                            const GridMapping& mapping = GridMapping::straight_on_primal(),
                                                            int stencil_width = 1)
{
    auto build = [&]<int Dim>() -> std::shared_ptr<const DiscreteManifold> {
        auto topo = topology<Dim>(per, N, stencil_width);
        typename stag::PolynomialGeometry<Dim>::Options o;
        make(o);
        return DiscreteManifold::create(topo, stag::PolynomialGeometry<Dim>::interpolate(topo, map, o),
                                        mapping);
    };
    switch (n) {
    case 1: return build.template operator()<1>();
    case 2: return build.template operator()<2>();
    default: return build.template operator()<3>();
    }
}

// x = (r cos theta, r sin theta[, z]) on [1, 2] x [0, pi/2] [x [0, 1]].
inline void annulus(int n, auto& o)
{
    o.lengths[0] = 1;
    o.origin[0] = 1;
    o.lengths[1] = test::pi / 2;
    if (n == 3) o.lengths[2] = 1;
}

// The options with every pair's sparse direction reversed.
inline HodgeOptions flipped(HodgeOptions o, int n)
{
    for (int ks = 0; ks <= n; ++ks) o.sparse_from[static_cast<std::size_t>(ks)] = opposite(o.sparse_source(ks, n));
    return o;
}

// The continuum star of the dx-coefficients of a k-form in n dimensions:
// star dx^I = sign(I, I^c) dx^{I^c}.
inline FormFunction star_of(const FormFunction& f, int n, int k)
{
    return [f, n, k](std::span<const Real> x, std::span<Scalar> out) {
        const auto src = test::basis(n, k);
        const auto dst = test::basis(n, n - k);
        std::vector<Scalar> in(src.size());
        f(x, in);
        for (std::size_t I = 0; I < src.size(); ++I) {
            const unsigned c = stag::complement(src[I], n);
            const int sign = stag::complement_sign(src[I], n);
            for (std::size_t J = 0; J < dst.size(); ++J)
                if (dst[J] == c) out[J] = sign * in[I];
        }
    };
}

// A smooth k-form on the physical domains of the convergence tests.
inline FormFunction smooth_form(int n, int k)
{
    return [n, k](std::span<const Real> x, std::span<Scalar> out) {
        for (int I = 0; I < test::binomial(n, k); ++I) {
            Real v = 1;
            for (int a = 0; a < n; ++a) v *= std::cos(1.3 * x[a] + 0.4 * I + 0.2 * a);
            out[I] = v;
        }
    };
}

// Its exterior derivative: d(f_I dx^I) = sum_a d_a f_I dx^a ^ dx^I.
inline FormFunction smooth_form_derivative(int n, int k)
{
    return [n, k](std::span<const Real> x, std::span<Scalar> out) {
        const auto src = test::basis(n, k);
        const auto dst = test::basis(n, k + 1);
        for (std::size_t J = 0; J < dst.size(); ++J) out[J] = 0;
        for (std::size_t I = 0; I < src.size(); ++I)
            for (int a = 0; a < n; ++a) {
                if ((src[I] >> a) & 1u) continue;
                Real v = 1;
                for (int b = 0; b < n; ++b) {
                    const Real t = 1.3 * x[b] + 0.4 * static_cast<Real>(I) + 0.2 * b;
                    v *= b == a ? -1.3 * std::sin(t) : std::cos(t);
                }
                // dx^a ^ dx^I = (-1)^{#{i in I : i < a}} dx^{I + a}
                const int sign = (std::popcount(src[I] & ((1u << a) - 1u)) % 2) ? -1 : 1;
                for (std::size_t J = 0; J < dst.size(); ++J)
                    if (dst[J] == (src[I] | (1u << a))) out[J] += sign * v;
            }
    };
}

// A terrain-following map of the box [0, L_0] x ... x [0, H] (the last axis
// vertical, periodic along the others): x_a = xi_a horizontally and
// z = eta + b(x) (1 - eta / H) with the smooth periodic mountain
// b = h0 exp(-(sin(pi (x_0 - c) / L_0) / w)^2) (and the same factor along x_1
// in 3D). Coordinate lines follow the ground at eta = 0 and flatten to the lid
// at eta = H (Gal-Chen and Somerville).
struct Terrain {
    int n;
    Real h0 = 0.25;
    Real w = 0.15;
    std::array<Real, 3> L{1, 1, 1}; // L[n - 1] = H

    Real height() const { return L[n - 1]; }
    // b and its derivatives along the horizontal axes.
    void bottom(const Real* xi, Real& b, Real* db) const
    {
        b = h0;
        Real f[2] = {1, 1}, df[2] = {0, 0};
        for (int a = 0; a + 1 < n; ++a) {
            const Real s = std::sin(test::pi * (xi[a] - Real(0.5) * L[a]) / L[a]);
            const Real c = std::cos(test::pi * (xi[a] - Real(0.5) * L[a]) / L[a]);
            f[a] = std::exp(-(s / w) * (s / w));
            df[a] = f[a] * (-2 * s / (w * w)) * c * test::pi / L[a];
        }
        for (int a = 0; a + 1 < n; ++a) b *= f[a];
        for (int a = 0; a + 1 < n; ++a) db[a] = h0 * df[a] * (n == 3 ? f[1 - a] : Real(1));
    }
    MapFunction map() const
    {
        const Terrain self = *this;
        return per_point(n, [self](const Real* xi, Real* x) {
            Real b, db[2];
            self.bottom(xi, b, db);
            for (int a = 0; a + 1 < self.n; ++a) x[a] = xi[a];
            const Real eta = xi[self.n - 1];
            x[self.n - 1] = eta + b * (1 - eta / self.height());
        }, n);
    }
    MapFunction jacobian() const
    {
        const Terrain self = *this;
        const int nn = n;
        return per_point(n, [self, nn](const Real* xi, Real* J) {
            Real b, db[2];
            self.bottom(xi, b, db);
            for (int i = 0; i < nn * nn; ++i) J[i] = 0;
            for (int a = 0; a + 1 < nn; ++a) J[a * nn + a] = 1;
            const Real eta = xi[nn - 1], f = 1 - eta / self.height();
            for (int a = 0; a + 1 < nn; ++a) J[(nn - 1) * nn + a] = db[a] * f;
            J[(nn - 1) * nn + nn - 1] = 1 - b / self.height();
        }, n * n);
    }
};

} // namespace declib::test::mapped
