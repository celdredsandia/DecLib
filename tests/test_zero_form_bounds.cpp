// Local bounds of 0-forms in L_X f = i_X df (FaceBound::Monotone and
// FaceBound::SmoothExtrema): every forward Euler stage of a run keeps the
// value at a vertex in the range of itself and its neighbours at the stated
// time step, on both complexes, with walls and inflow data, on pencil and
// block stencils and on mapped grids, where the unlimited schemes leave it;
// SmoothExtrema widens that range at resolved extrema only, which it does not
// clip. On densities Monotone is Positive for either sign.
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;

namespace {

namespace mp = test::mapped;
using St = ExtrusionStencil;
using test::AxisLayout;

std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, FaceBound bound, St st = St::Pencil,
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
Grid grid(std::string name, std::shared_ptr<const DiscreteManifold> M, bool walls)
{
    const auto X = M->space(M->dimension() - 1, Orientation::Twisted), V = M->space(0, Orientation::Straight);
    return {std::move(name), M, X, V, walls};
}

Grid box(int n, PetscInt N, bool periodic, bool dual, int width = 4)
{
    const auto map = dual ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
    return grid(std::to_string(n) + "D " + (periodic ? "periodic " : "walls ") + (dual ? "dual" : "primal"),
                test::make_manifold(n, N, periodic, map, 1, PETSC_COMM_WORLD, width), !periodic);
}

FormFunction constant(Real c)
{
    return [c](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = c;
    };
}

// Fluxes of both signs, compressive and expansive, whose normal velocity keeps its sign between a wall and the
// first vertex inside. (VelocityThatTurnsNextToAnOutflowWall has the others.)
Form rough_flux(const Grid& g)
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
// `beyond` outside the grid. With `widening` = r > 0 widened by the largest amount over the axes that
// FaceBound::SmoothExtrema states.
void neighbour_range(const Grid& g, const Form& f, Real beyond, Form& lo, Form& hi, Real widening)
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
                    mn = std::min({mn, v[1], v[3]});
                    mx = std::max({mx, v[1], v[3]});
                    Real rise = 0, fall = 0;
                    for (int e = 1; e < 5; ++e) {
                        rise = std::max(rise, v[e] - v[e - 1]);
                        fall = std::max(fall, v[e - 1] - v[e]);
                    }
                    const Real d[3] = {v[0] - 2 * v[1] + v[2], v[1] - 2 * v[2] + v[3], v[2] - 2 * v[3] + v[4]};
                    const Real dl = std::min({d[0], d[1], d[2]}), dh = std::max({d[0], d[1], d[2]});
                    wide = std::max(wide, widening * std::min(std::max(2 * dl - dh, dl - 2 * dh), std::min(rise, fall)));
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
Real courant_step(const Grid& g, const Form& X, int velocity_order)
{
    Form f = g.V->zeros();
    if (g.walls) f.set_exterior_values(constant(0), FieldKind::Components);
    Mat A = LieDerivative::create(X, g.V, scheme(Reconstruction::Upwind, FaceBound::None, St::Pencil, velocity_order))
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

// The largest distance from the neighbours' range over the forward Euler stages of `steps` SSPRK3 steps of
// d_t f + L_X f = 0 at `courant` times the largest time step of the bound. With walls the data beyond them are
// `inflow`.
Real violation(const Grid& g, const std::shared_ptr<const ExtrusionScheme>& s, const Form& X, Form f, int steps,
               Real courant, Real inflow = 0, bool strict = false)
{
    const auto& o = s->options();
    const auto L = LieDerivative::create(X, g.V, s);
    const Real dt = courant * courant_step(g, X, o.velocity_order) / o.bound_kappa;
    const Real widening = o.bound == FaceBound::SmoothExtrema && !strict ? o.ratio_relaxation : 0;
    if (g.walls) f.set_exterior_values(constant(inflow), FieldKind::Components);
    Form lo = g.V->zeros(), hi = g.V->zeros(), c = f.copy();
    Real worst = 0;
    auto stage = [&] {
        neighbour_range(g, c, inflow, lo, hi, widening);
        c.axpy(-dt, (*L)(c));
        Real m;
        Form d = c.copy();
        d.axpy(-1, hi);
        VecMax(d.global_vec(), nullptr, &m);
        worst = std::max(worst, m);
        lo.axpy(-1, c);
        VecMax(lo.global_vec(), nullptr, &m);
        worst = std::max(worst, m);
    };
    for (int q = 0; q < steps; ++q) {
        stage();
        stage();
        c.scale(0.25).axpy(0.75, f);
        stage();
        c.scale(Real(2) / 3).axpy(Real(1) / 3, f);
        VecCopy(c.global_vec(), f.global_vec());
    }
    return worst;
}

// A 0-form of size `amp` around `mean` without smoothness; with `wave` a wave that the grid resolves.
Form rough(const Grid& g, Real mean, Real amp, Real wave = 0)
{
    Form f = test::from_components(g.V, [&](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = mean;
        for (std::size_t a = 0; a < x.size(); ++a) v[0] += wave * std::sin(2 * test::pi * (x[a] + 0.03 * Real(a + 1)));
    });
    f.axpy(amp, test::random_form(g.V));
    return f;
}

} // namespace

TEST(ZeroFormBounds, NamesAndOptions)
{
    EXPECT_EQ(scheme(Reconstruction::WENO5, FaceBound::Monotone, St::Pencil, 2)->name(), "extrusion-weno5-monotone");
    EXPECT_EQ(scheme(Reconstruction::WENO5, FaceBound::SmoothExtrema, St::Block, 2)->name(),
              "extrusion-weno5-monotone-smooth-block");
    EXPECT_EQ(scheme(Reconstruction::WENO3, FaceBound::Monotone, St::Pencil, 2)->stencil_width(), 2);
    EXPECT_EQ(scheme(Reconstruction::Upwind, FaceBound::SmoothExtrema, St::Pencil, 2)->stencil_width(), 2);
    EXPECT_THROW(scheme(Reconstruction::Centered, FaceBound::Monotone), TypeError);
    const Grid g = box(2, 8, true, true);
    const auto T = g.M->space(2, Orientation::Twisted), E = g.M->space(1, Orientation::Straight);
    const auto smooth = scheme(Reconstruction::WENO5, FaceBound::SmoothExtrema),
               mono = scheme(Reconstruction::WENO5, FaceBound::Monotone);
    const Form X = rough_flux(g), ref = test::random_form(T);
    // The widened bound is that of a 0-form: 1-forms in the interior product, no densities.
    EXPECT_NO_THROW(InteriorProduct::create(g.X, E, smooth));
    EXPECT_NO_THROW(LieDerivative::create(X, g.V, smooth));
    EXPECT_THROW(InteriorProduct::create(g.X, T, smooth), TypeError);
    EXPECT_THROW(LieDerivative::create(X, T, smooth), TypeError);
    EXPECT_NO_THROW(LieDerivative::create(X, T, mono));
    EXPECT_THROW(InteriorProduct::create(g.X, T, mono, ReferenceState{&ref}), TypeError);
}

TEST(ZeroFormBounds, EulerStagesKeepTheRangeOfTheNeighbours)
{
    struct Case {
        Reconstruction r;
        St st;
        int nmax;
    };
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (bool dual : {true, false}) {
                const PetscInt N = n == 1 ? 40 : n == 2 ? 16 : 10;
                const Grid g = box(n, N, periodic, dual);
                const Form X = rough_flux(g), f = rough(g, 0.2, 1.5);
                for (const Case& c : {Case{Reconstruction::WENO5, St::Pencil, 3}, Case{Reconstruction::PPM, St::Pencil, 2},
                                      Case{Reconstruction::WENO3, St::Block, 3}, Case{Reconstruction::WENO5, St::Block, 2},
                                      Case{Reconstruction::WENO3, St::Directional, 2}}) {
                    if (n > c.nmax || (n == 1 && c.st != St::Pencil)) continue;
                    if (dual && !periodic && c.st != St::Pencil) continue; // blocks: no cut cells
                    for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                        const auto s = scheme(c.r, b, c.st);
                        EXPECT_LT(violation(g, s, X, f.copy(), n == 3 ? 1 : 3, 0.99, 0.2), 1e-13) << g.name << " " << s->name();
                    }
                    const auto plain = scheme(c.r, FaceBound::None, c.st);
                    EXPECT_GT(violation(g, plain, X, f.copy(), 1, 0.99, 0.2), 1e-3) << g.name << " " << plain->name();
                }
            }
}

TEST(ZeroFormBounds, VelocityThatTurnsNextToAnOutflowWall)
{
    // The velocity leaves through both walls of an axis and comes from a point between each wall and the first vertex
    // inside: the edge that an outflow wall cuts is upwind there.
    for (int n = 1; n <= 3; ++n)
        for (AxisLayout layout : {AxisLayout::UniformPrimal, AxisLayout::UniformDual}) {
            const PetscInt N = n == 1 ? 40 : n == 2 ? 16 : 10;
            const Grid g = grid(std::to_string(n) + "D layout " + std::to_string(static_cast<int>(layout)),
                                test::make_manifold(n, N, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4, layout), true);
            const Real at = 0.3 / Real(N);
            const auto velocity = [n, at](std::span<const Real> x, Real* v) {
                for (int a = 0; a < n; ++a) v[a] = std::sin(2 * test::pi * (x[a] - at) / (1 - 2 * at)) * (a == 0 ? 1 : 0.8);
            };
            const Form X = test::from_components(g.X, test::flux_of(velocity, n), {2}), f = rough(g, 0.2, 1.5);
            const Form U = g.M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)})
                               ->from_function([velocity](std::span<const Real> x, std::span<Scalar> v) { velocity(x, v.data()); });
            EXPECT_LT(violation(g, scheme(Reconstruction::WENO3, FaceBound::Monotone), U, f.copy(), 1, 0.9, 0.2), 1e-13)
                << g.name << " vector field";
            for (Reconstruction r : {Reconstruction::WENO5, Reconstruction::Upwind})
                for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                    const auto s = scheme(r, b, St::Pencil, r == Reconstruction::Upwind ? 2 : 4);
                    EXPECT_LT(violation(g, s, X, f.copy(), 1, 0.9, 0.2), 1e-13) << g.name << " " << s->name();
                }
            EXPECT_GT(violation(g, scheme(Reconstruction::Upwind, FaceBound::None, St::Pencil, 2), X, f.copy(), 1, 0.9, 0.2), 1e-3)
                << g.name;
        }
}

TEST(ZeroFormBounds, VelocityThatTurnsNextToAnOutflowWallOfAMappedGrid)
{
    // The same on the images of the unit box under a stretching and a perturbed map: the fluxes through the faces are
    // those of the box, whose velocity in the coordinates of the reference grid turns next to the walls.
    for (int n = 1; n <= 3; ++n)
        for (AxisLayout layout : {AxisLayout::UniformPrimal, AxisLayout::UniformDual})
            for (bool wavy : {false, true}) {
                if (n == 3 && (!wavy || layout == AxisLayout::UniformDual)) continue;
                const PetscInt N = n == 1 ? 40 : n == 2 ? 16 : 10;
                const auto flat = test::make_manifold(n, N, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4, layout);
                const auto wave = mp::Perturbed{n, wavy ? Real(0.03) : Real(0)}.map();
                const Grid g = grid(std::to_string(n) + "D layout " + std::to_string(static_cast<int>(layout)) + (wavy ? " wavy" : " stretched"),
                                    mp::analytic_manifold(n, {false, false, false}, [&]<class O>(O& o) {
                                        o.map = [wave](std::span<const Real> in, std::span<Real> out) {
                                            wave(in, out);
                                            for (Real& x : out) x *= 1.8;
                                        };
                                        for (int a = 0; a < n; ++a) o.layout[static_cast<std::size_t>(a)] = layout;
                                    }, {N, N, N}, GridMapping::twisted_on_primal(), 4), true);
                const Real at = 0.3 / Real(N);
                const auto velocity = [n, at](std::span<const Real> x, Real* v) {
                    for (int a = 0; a < n; ++a) v[a] = std::sin(2 * test::pi * (x[a] - at) / (1 - 2 * at)) * (a == 0 ? 1 : 0.8);
                };
                const Form there = test::from_components(flat->space(n - 1, Orientation::Twisted), test::flux_of(velocity, n), {2});
                Form X = g.X->zeros();
                VecCopy(there.global_vec(), X.global_vec());
                const Form f = rough(g, 0.2, 1.5);
                if (!wavy) {
                    const Form U = g.M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)})
                                       ->from_function([velocity, n](std::span<const Real> x, std::span<Scalar> v) {
                                           Real xi[3] = {0, 0, 0};
                                           for (int a = 0; a < n; ++a) xi[a] = x[static_cast<std::size_t>(a)] / 1.8;
                                           velocity(std::span<const Real>(xi, static_cast<std::size_t>(n)), v.data());
                                       });
                    EXPECT_LT(violation(g, scheme(Reconstruction::WENO3, FaceBound::Monotone), U, f.copy(), 1, 0.9, 0.2), 1e-13)
                        << g.name << " vector field";
                }
                for (Reconstruction r : {Reconstruction::WENO5, Reconstruction::Upwind})
                    for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                        const auto s = scheme(r, b, St::Pencil, r == Reconstruction::Upwind ? 2 : 4);
                        EXPECT_LT(violation(g, s, X, f.copy(), 1, 0.9, 0.2), 1e-13) << g.name << " " << s->name();
                    }
                if (n > 1) // in 1D two vertices alone, whose random values may lie well
                    EXPECT_GT(violation(g, scheme(Reconstruction::Upwind, FaceBound::None, St::Pencil, 2), X, f.copy(), 1, 0.9, 0.2), 1e-3)
                        << g.name;
                // Where nothing turns the bound does not act on the first-order scheme.
                const Form Y = test::from_components(flat->space(n - 1, Orientation::Twisted), test::flux_of([n](std::span<const Real>, Real* v) {
                    for (int a = 0; a < n; ++a) v[a] = a == 0 ? 1 : -0.7;
                }, n), {2});
                VecCopy(Y.global_vec(), X.global_vec());
                Form c = f.copy();
                c.set_exterior_values(constant(0.2), FieldKind::Components);
                const Form plain = (*LieDerivative::create(X, g.V, scheme(Reconstruction::Upwind, FaceBound::None)))(c);
                Form y = (*LieDerivative::create(X, g.V, scheme(Reconstruction::Upwind, FaceBound::Monotone)))(c);
                y.axpy(-1, plain);
                EXPECT_LT(y.norm_max(), 1e-12 * plain.norm_max()) << g.name;
            }
}

TEST(ZeroFormBounds, InflowValuesEnterCutCellsUnchanged)
{
    // A front of the data enters through inflow walls: the bound does not act on the first-order scheme, and the first
    // vertex stays between its value and the data.
    for (int n = 1; n <= 3; ++n)
        for (AxisLayout layout : {AxisLayout::UniformPrimal, AxisLayout::UniformDual})
            for (Real u : {1.0, -1.0}) {
                const PetscInt N = n == 1 ? 20 : n == 2 ? 10 : 8;
                const Grid g = grid(std::to_string(n) + "D layout " + std::to_string(static_cast<int>(layout)),
                                    test::make_manifold(n, N, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4, layout), true);
                const Form X = test::from_components(g.X, test::flux_of([u, n](std::span<const Real>, Real* v) {
                                                         for (int a = 0; a < n; ++a) v[a] = u * (a == 0 ? 1 : 0.7);
                                                     }, n), {2});
                for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                    SCOPED_TRACE(g.name + (u > 0 ? " low" : " high") + " walls, bound " + std::to_string(static_cast<int>(b)));
                    Form f = g.V->zeros();
                    f.set_exterior_values(constant(1), FieldKind::Components);
                    const Form plain = (*LieDerivative::create(X, g.V, scheme(Reconstruction::Upwind, FaceBound::None)))(f);
                    Form y = (*LieDerivative::create(X, g.V, scheme(Reconstruction::Upwind, b)))(f);
                    EXPECT_GT(plain.norm_max(), 1);
                    y.axpy(-1, plain);
                    EXPECT_LT(y.norm_max(), 1e-12 * plain.norm_max());
                    if (n < 3) {
                        EXPECT_LT(violation(g, scheme(Reconstruction::WENO5, b), X, g.V->zeros(), 3, 0.99, 1), 1e-13);
                    }
                }
            }
}

TEST(ZeroFormBounds, MappedGridsKeepTheRange)
{
    // The bound is that of the values of f: the map changes only the velocity's components.
    const int n = 2;
    const mp::Perturbed P{n, Real(0.1)};
    for (bool dual : {true, false}) {
        const auto map = dual ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
        const Grid g = grid(dual ? "dual" : "primal", mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {16, 16, 16}, map, 4), false);
        const Form X = rough_flux(g), f = rough(g, 0.2, 1.5);
        for (St st : {St::Pencil, St::Block})
            for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
                const auto s = scheme(Reconstruction::WENO5, b, st);
                EXPECT_LT(violation(g, s, X, f.copy(), 3, 0.99), 1e-13) << g.name << " " << s->name();
            }
    }
}

TEST(ZeroFormBounds, SmoothExtremaWidenTheRangeAtResolvedExtremaOnly)
{
    // A resolved wave with little noise: the strict range is left, the widened one kept.
    for (int n = 1; n <= 2; ++n) {
        const Grid g = box(n, n == 1 ? 40 : 20, true, true);
        const Form X = rough_flux(g), f = rough(g, 0.5, 1e-3, 0.5);
        const auto s = scheme(Reconstruction::WENO5, FaceBound::SmoothExtrema);
        EXPECT_LT(violation(g, s, X, f.copy(), 3, 0.99), 1e-13) << g.name;
        EXPECT_GT(violation(g, s, X, f.copy(), 3, 0.99, 0, true), 1e-5) << g.name;
        // Without an extremum along the edges that the bound reads the two bounds agree: smooth fronts between
        // plateaus of more than four edges.
        const Form front = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) {
            const Real t = std::clamp<Real>(5 * (std::abs(x[0] - Real(0.5)) - Real(0.15)), 0, 1);
            v[0] = t * t * (3 - 2 * t);
        });
        const auto strict = scheme(Reconstruction::WENO5, FaceBound::Monotone);
        const Form a = (*LieDerivative::create(X, g.V, s))(front), b = (*LieDerivative::create(X, g.V, strict))(front);
        EXPECT_LT(test::diff_max(a, b), 1e-12 * b.norm_max()) << g.name;
    }
}

TEST(ZeroFormBounds, SmoothExtremaAreNotClippedWhereTheGridResolvesThem)
{
    // The unlimited reconstruction of a wave from 20 cells on, for each sign of the velocity and either complex;
    // the strict bound clips it, by a first-order part of its derivative.
    for (int n = 1; n <= 2; ++n)
        for (bool dual : {true, false})
            for (St st : {St::Pencil, St::Block}) {
                if (n == 1 && st != St::Pencil) continue;
                const Grid g = box(n, 20, true, dual);
                const Form X = rough_flux(g), f = rough(g, 0.5, 0, 0.5);
                const auto rate = [&](FaceBound b) {
                    return (*LieDerivative::create(X, g.V, scheme(Reconstruction::WENO5, b, st)))(f);
                };
                const Form plain = rate(FaceBound::None);
                EXPECT_LT(test::diff_max(rate(FaceBound::SmoothExtrema), plain), 1e-12 * plain.norm_max()) << g.name;
                EXPECT_GT(test::diff_max(rate(FaceBound::Monotone), plain), 1e-2 * plain.norm_max()) << g.name;
            }
}

TEST(ZeroFormBounds, CommutesWithScalingShiftsAndD)
{
    // L_X (c f + s) = c L_X f for either sign of c, and d L_X f = L_X df.
    for (int n = 1; n <= 3; ++n)
        for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
            const Grid g = box(n, n == 3 ? 8 : 16, true, true);
            const auto s = scheme(Reconstruction::WENO5, b);
            const Form X = rough_flux(g);
            const auto L = LieDerivative::create(X, g.V, s);
            const Form f = rough(g, 0, 0.3, 0.5);
            Form h = f.copy();
            h.scale(-2.5);
            VecShift(h.global_vec(), 0.7);
            const Form want = (*L)(f);
            Form got = (*L)(h);
            got.scale(-1 / 2.5);
            EXPECT_LT(test::diff_max(got, want), 1e-11 * want.norm_max()) << g.name << " " << s->name();
        }
    const Grid g = box(1, 24, true, true);
    const Form X = rough_flux(g), f = rough(g, 0, 0.3, 0.5);
    for (FaceBound b : {FaceBound::Monotone, FaceBound::SmoothExtrema}) {
        const auto s = scheme(Reconstruction::WENO5, b);
        const auto d = ExteriorDerivative::create(g.V);
        const Form lhs = (*d)((*LieDerivative::create(X, g.V, s))(f));
        const Form rhs = (*LieDerivative::create(X, g.M->space(1, Orientation::Straight), s))((*d)(f));
        EXPECT_LT(test::diff_max(lhs, rhs), 1e-12 * rhs.norm_max()) << s->name();
    }
}

TEST(ZeroFormBounds, MonotoneIsPositiveForEitherSign)
{
    // On nonnegative densities FaceBound::Monotone is FaceBound::Positive, the clip of the product correction
    // included, and L_X (-a) = -L_X a.
    for (int n = 1; n <= 3; ++n)
        for (St st : {St::Pencil, St::Block}) {
            if (n == 1 && st != St::Pencil) continue;
            const Grid g = box(n, n == 3 ? 8 : 16, true, true);
            const auto T = g.M->space(n, Orientation::Twisted);
            const Form X = rough_flux(g);
            Form a = test::random_form(T);
            for (int q = 0; q < 2; ++q) VecPointwiseMult(a.global_vec(), a.global_vec(), a.global_vec()); // near zero
            const auto r = n == 3 ? Reconstruction::WENO3 : Reconstruction::WENO5;
            const auto P = LieDerivative::create(X, T, scheme(r, FaceBound::Positive, st)),
                       Q = LieDerivative::create(X, T, scheme(r, FaceBound::Monotone, st)),
                       U = LieDerivative::create(X, T, scheme(r, FaceBound::None, st));
            const Form want = (*P)(a);
            EXPECT_LT(test::diff_max((*Q)(a), want), 1e-12 * want.norm_max()) << g.name;
            EXPECT_GT(test::diff_max((*U)(a), want), 1e-2 * want.norm_max()) << g.name << ": the bound does not act";
            Form b = a.copy();
            b.scale(-1);
            Form got = (*Q)(b);
            got.scale(-1);
            EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << g.name;
        }
}
