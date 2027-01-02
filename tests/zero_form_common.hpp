#pragma once
// Grids, flows and 0-forms for the tests of their local bounds (test_zero_form_bounds.cpp, test_rate_limiter.cpp).
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "common.hpp"

namespace declib::test::zero_forms {

inline std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, FaceBound bound, ExtrusionStencil st = ExtrusionStencil::Pencil,
                                                     int velocity_order = 4)
{
    ExtrusionOptions o;
    o.reconstruction = r;
    o.stencil = st;
    o.velocity_order = velocity_order;
    o.bound = bound;
    return ExtrusionScheme::create(o);
}

struct Grid {
    std::string name;
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr X, V; // the fluxes and the 0-forms
    bool walls = false;
};

// Straight 0-forms, on the vertices (straight_on_primal) or on the dual vertices.
inline Grid grid(std::string name, std::shared_ptr<const DiscreteManifold> M, bool walls)
{
    const auto X = M->space(M->dimension() - 1, Orientation::Twisted), V = M->space(0, Orientation::Straight);
    return {std::move(name), M, X, V, walls};
}

inline Grid box(int n, PetscInt N, bool periodic, bool dual, int width = 4)
{
    const auto map = dual ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
    return grid(std::to_string(n) + "D " + (periodic ? "periodic " : "walls ") + (dual ? "dual" : "primal"),
                test::make_manifold(n, N, periodic, map, 1, PETSC_COMM_WORLD, width), !periodic);
}

inline FormFunction constant(Real c)
{
    return [c](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = c;
    };
}

// Fluxes of both signs, compressive and expansive, whose normal velocity keeps its sign between a wall and the
// first vertex inside. (ZeroFormBounds.VelocityThatTurnsNextToAnOutflowWall has the others.)
inline Form rough_flux(const Grid& g)
{
    const int n = g.M->dimension();
    Form X = test::from_components(g.X, test::flux_of([n](std::span<const Real> x, Real* v) {
                                       for (int a = 0; a < n; ++a)
                                           v[a] = 0.6 + std::sin(2 * test::pi * x[a]) *
                                                            (a == 0 ? Real(1) : std::cos(2 * test::pi * x[a - 1]));
                                   }, n), {2});
    Form noise = test::random_form(g.X);
    VecPointwiseMult(noise.global_vec(), noise.global_vec(), X.global_vec());
    X.axpy(0.2, noise);
    return X;
}

// The smallest and largest value of f over every vertex and its neighbours along the axes, with the value
// `beyond` outside the grid (NaN for none). With `widening` = r > 0 widened by the largest amount over the axes that
// FaceBound::SmoothExtrema states. With `block` the neighbours across the edges and corners count too, where the grid has them.
inline void neighbour_range(const Grid& g, const Form& f, Real beyond, Form& lo, Form& hi, Real widening, bool block = false)
{
    const int n = g.M->dimension();
    const DM dm = g.V->dm();
    Vec loc;
    DMGetLocalVector(dm, &loc);
    DMGlobalToLocal(dm, f.global_vec(), INSERT_VALUES, loc);
    PetscInt gx[3] = {0, 0, 0}, gm[3] = {1, 1, 1}, x[3] = {0, 0, 0}, m[3] = {1, 1, 1}, N[3] = {1, 1, 1},
             ex[3] = {0, 0, 0}, r0, r1, epe;
    DMStagGetGhostCorners(dm, &gx[0], &gx[1], &gx[2], &gm[0], &gm[1], &gm[2]);
    DMStagGetCorners(dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], &ex[0], &ex[1], &ex[2]);
    DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]);
    DMStagGetEntriesPerElement(dm, &epe);
    ASSERT_EQ(epe, 1) << "one value per element";
    const bool vertices = g.V->cells().complex == Complex::Primal;
    for (int a = n; a < 3; ++a) gx[a] = x[a] = ex[a] = 0, gm[a] = m[a] = N[a] = 1;
    for (int a = 0; a < n; ++a) {
        if (!vertices || !g.walls) ex[a] = 0; // cells, or as many vertices as cells
        m[a] += ex[a];
        if (vertices && g.walls) ++N[a];
    }
    const PetscScalar* p;
    PetscScalar *l, *h;
    VecGetOwnershipRange(f.global_vec(), &r0, &r1);
    ASSERT_EQ(r1 - r0, m[0] * m[1] * m[2]);
    VecGetArrayRead(loc, &p);
    VecGetArray(lo.global_vec(), &l);
    VecGetArray(hi.global_vec(), &h);
    const auto value = [&](const PetscInt* c) {
        for (int a = 0; a < n; ++a)
            if (g.walls && (c[a] < 0 || c[a] >= N[a])) return beyond;
        return PetscRealPart(p[((c[2] - gx[2]) * gm[1] + c[1] - gx[1]) * gm[0] + c[0] - gx[0]]);
    };
    PetscInt at = 0;
    for (PetscInt k = x[2]; k < x[2] + m[2]; ++k)
        for (PetscInt j = x[1]; j < x[1] + m[1]; ++j)
            for (PetscInt i = x[0]; i < x[0] + m[0]; ++i, ++at) {
                const PetscInt at0[3] = {i, j, k};
                Real mn = value(at0), mx = mn, wide = 0;
                for (int a = 0; a < n; ++a) {
                    Real v[5];
                    for (int e = 0; e < 5; ++e) {
                        PetscInt c[3] = {i, j, k};
                        c[a] += e - 2;
                        v[e] = value(c);
                    }
                    for (int e : {1, 3}) {
                        if (std::isnan(v[e])) continue;
                        mn = std::min(mn, v[e]);
                        mx = std::max(mx, v[e]);
                    }
                    if (std::isnan(v[0] + v[1] + v[3] + v[4])) continue; // no widening next to a wall without values beyond
                    Real rise = 0, fall = 0;
                    for (int e = 1; e < 5; ++e) {
                        rise = std::max(rise, v[e] - v[e - 1]);
                        fall = std::max(fall, v[e - 1] - v[e]);
                    }
                    const Real d[3] = {v[0] - 2 * v[1] + v[2], v[1] - 2 * v[2] + v[3], v[2] - 2 * v[3] + v[4]};
                    const Real dl = std::min({d[0], d[1], d[2]}), dh = std::max({d[0], d[1], d[2]});
                    wide = std::max(wide, widening * std::min(std::max(2 * dl - dh, dl - 2 * dh), std::min(rise, fall)));
                }
                for (int q = 0; block && q < 27; ++q) {
                    const PetscInt c[3] = {i + q % 3 - 1, j + (q / 3) % 3 - 1, k + q / 9 - 1};
                    bool inside = (n > 1 || c[1] == j) && (n > 2 || c[2] == k);
                    for (int a = 0; a < n; ++a) inside = inside && (!g.walls || (c[a] >= 0 && c[a] < N[a]));
                    if (!inside) continue;
                    mn = std::min(mn, value(c));
                    mx = std::max(mx, value(c));
                }
                l[at] = mn - wide;
                h[at] = mx + wide;
            }
    VecRestoreArray(hi.global_vec(), &h);
    VecRestoreArray(lo.global_vec(), &l);
    VecRestoreArrayRead(loc, &p);
    DMRestoreLocalVector(dm, &loc);
}

// The largest dt with dt sum_b |u^b| / h_b <= 1 at every vertex: from the diagonal of the upwind scheme, with
// data beyond walls (the edges cut there are shorter).
inline Real courant_step(const Grid& g, const Form& X, int velocity_order)
{
    Form f = g.V->zeros();
    if (g.walls) f.set_exterior_values(constant(0), FieldKind::Components);
    Mat A = LieDerivative::create(X, g.V, scheme(Reconstruction::Upwind, FaceBound::None, ExtrusionStencil::Pencil, velocity_order))
                ->jacobian(f)
                ->assemble(MATAIJ);
    Vec d;
    MatCreateVecs(A, nullptr, &d);
    MatGetDiagonal(A, d);
    Real m;
    VecMax(d, nullptr, &m);
    VecDestroy(&d);
    MatDestroy(&A);
    return 1 / m;
}

// A 0-form of size `amp` around `mean` without smoothness; with `wave` a wave that the grid resolves.
inline Form rough(const Grid& g, Real mean, Real amp, Real wave = 0)
{
    Form f = test::from_components(g.V, [&](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = mean;
        for (std::size_t a = 0; a < x.size(); ++a) v[0] += wave * std::sin(2 * test::pi * (x[a] + 0.03 * Real(a + 1)));
    });
    f.axpy(amp, test::random_form(g.V));
    return f;
}

} // namespace declib::test::zero_forms
