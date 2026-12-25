// FluxLimiter::limit(), which counts sources in the cells with the fluxes through their faces, and DonorCellFlux, the
// low-order flux of a step of several substeps: the bounds a step keeps for sources and Courant numbers of any
// size, in 1D to 3D, on both grid mappings, periodic and with walls, with empty cells; the shares written out for one
// cell; conservation; derivatives in every input, the time step included, of first and second order, and their size in
// cells that are all but empty; and refusals.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "operator_contract.hpp"

#include "declib/operators/checks.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pointwise.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

// Runs f(density space) on every dimension, boundary and mapping.
template <class F>
void on_grids(F&& f, int width = 1)
{
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false})
            for (const GridMapping& m : mappings) {
                SCOPED_TRACE(std::to_string(n) + "D " + (periodic ? "periodic " : "walls ") + test::mapping_name(m));
                const auto M = test::make_manifold(n, n == 1 ? 24 : n == 2 ? 12 : 8, periodic, m, 1, PETSC_COMM_WORLD, width);
                f(M->space(n, Orientation::Twisted));
            }
}

// x with each owned entry replaced by f of it.
template <class F>
Form map(const Form& x, F&& f)
{
    Form y = x.space().zeros();
    PetscInt n = 0;
    const PetscScalar* a = nullptr;
    PetscScalar* b = nullptr;
    VecGetLocalSize(x.global_vec(), &n);
    VecGetArrayRead(x.global_vec(), &a);
    VecGetArray(y.global_vec(), &b);
    for (PetscInt i = 0; i < n; ++i) b[i] = f(a[i]);
    VecRestoreArray(y.global_vec(), &b);
    VecRestoreArrayRead(x.global_vec(), &a);
    return y;
}

Real minimum(const Form& f)
{
    PetscReal v = 0;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

Real maximum(const Form& f)
{
    PetscReal v = 0;
    VecMax(f.global_vec(), nullptr, &v);
    return v;
}

Real total(const Form& f)
{
    PetscScalar v = 0;
    VecSum(f.global_vec(), &v);
    return PetscRealPart(v);
}

Form minus(const Form& a, const Form& b)
{
    Form c = a.copy();
    c.axpy(-1, b);
    return c;
}

// Random numbers between 0 and 1, 0 in about half of the entries.
Form patchy(const SpacePtr& V)
{
    return map(test::random_form(V), [](Real v) { return std::max(v, 0.0); });
}

// The graph of a step a - dt d(A) - dt L + dt G between two bounds, with everything it is made of.
struct Graph {
    std::shared_ptr<const FluxLimiter> lim;
    std::shared_ptr<const GlobalSpace> steps;
    ComposedPtr step, parts; // (a, l, u, A, L, G, dt) -> the state after the step; and (flux, losses, gains, theta, R^-, R^+)

    explicit Graph(const SpacePtr& V, Evaluation e = Evaluation::PerNode)
        : lim(FluxLimiter::create(V)), steps(GlobalSpace::create(V->manifold_ptr(), 1))
    {
        const Expr a = Expr::argument(V, "a"), l = Expr::argument(V, "l"), u = Expr::argument(V, "u"),
                   A = Expr::argument(lim->fluxes(), "A"), L = Expr::argument(V, "L"), G = Expr::argument(V, "G"),
                   t = Expr::argument(steps, "dt");
        const ScalarExpr dt = component(t, 0);
        const LimitedExchange r = lim->limit(a, l, u, dt * A, {dt * L, dt * G});
        const auto d = ExteriorDerivative::create(lim->fluxes());
        const std::vector<Expr> in{a, l, u, A, L, G, t};
        step = ComposedOperator::create(a - (*d)(r.flux) - r.losses + r.gains, in, "bounded step", {e});
        parts = ComposedOperator::create(std::vector<Expr>{r.flux, r.losses, r.gains, r.theta, r.loss_factors, r.gain_factors}, in,
                                         "limited exchange", {e});
    }
    [[nodiscard]] MultiForm arguments(const SpacePtr& V, Real dt, bool empty) const
    {
        MultiForm x(step->domains());
        x[0] = map(test::random_form(V), [&](Real v) { return empty ? std::max(v, 0.0) : 1.05 + 0.9 * v; });
        x[2].fill(2.2);
        x[3] = test::random_form(lim->fluxes());
        x[4] = empty ? patchy(V) : map(test::random_form(V), [](Real v) { return 1.1 + v; });
        x[5] = empty ? patchy(V) : map(test::random_form(V), [](Real v) { return 1.1 + v; });
        x[6] = steps->form(std::vector<Scalar>{dt});
        return x;
    }
};

// |G(x + h v) - G(x) - h DG(x) v| for h = h0 2^-i.
std::vector<Real> taylor(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, Real h0)
{
    MultiForm g0(G.ranges()), dv(G.ranges());
    G.apply(x, g0);
    G.jacobian(x, Linearization::Piecewise)->apply(v, dv);
    std::vector<Real> r;
    for (int i = 0; i < 6; ++i) {
        const Real h = h0 * std::ldexp(1.0, -i);
        MultiForm p = x.copy(), g(G.ranges());
        p.axpy(h, v);
        G.apply(p, g);
        g.axpy(-1, g0);
        g.axpy(-h, dv);
        r.push_back(g.norm_max());
    }
    return r;
}

MultiForm random_direction(const MultiForm& x)
{
    MultiForm v(x.space_ptr());
    for (std::size_t i = 0; i < x.size(); ++i) {
        v[i] = test::random_form(x[i].space_ptr());
        v[i].scale(x[i].norm_max());
    }
    return v;
}

// Taylor, dot-product and second-derivative tests of the active branch.
void expect_derivatives(const ComposedOperator& G, const MultiForm& x, Real h)
{
    EXPECT_EQ(G.derivative_quality(), DerivativeQuality::Piecewise);
    const MultiForm v = random_direction(x), u = random_direction(x);
    MultiForm w(G.ranges());
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = test::random_form(G.range(i));
    test::detail::expect_quadratic(taylor(G, x, v, h), 1e-12, "Taylor");
    EXPECT_LT(check_adjoint(G, x, v, w, Linearization::Piecewise), 1e-12);
    const auto second = check_second_derivative(G, x, v, u, w, h, 6, Linearization::Piecewise);
    test::detail::expect_quadratic(second.remainders, 1e-9, "second derivative");
    EXPECT_LT(second.symmetry, 1e-11);
}

Form volumes(const SpacePtr& V)
{
    return V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
}

// A carrier with ratios of a density to it, and a random flux G for which the step dt gives away at most `courant`
// times what a cell holds, before or after the step.
struct Moved {
    Form mu, sigma, alpha, G;
    Real dt = 1;
    bool closed = false; // a line between closed walls: no flux but one that compresses
};

Moved make_moved(const SpacePtr& V, Real courant)
{
    const auto lim = FluxLimiter::create(V);
    const auto d = ExteriorDerivative::create(lim->fluxes());
    const Form volume = volumes(V);
    Form mu = valuewise::multiply(map(test::random_form(V), [](Real v) { return 1 + 0.4 * v; }), volume);
    Form sigma = patchy(V);
    // Mostly a flux without divergence, so that long steps do not empty a cell.
    const int n = V->manifold().dimension();
    Form G = lim->fluxes()->zeros();
    if (n == 1) {
        G.fill(1);
        if ((*d)(G).norm_max() > 0) G.fill(0); // the exterior derivative closes the walls of dual cells
    } else {
        const auto P = V->manifold().space(n - 2, Orientation::Twisted);
        G = (*ExteriorDerivative::create(P))(test::random_form(P));
    }
    const bool closed = G.norm_max() == 0;
    Form out = V->zeros();
    lim->outflow(G, out);
    const Real most = maximum(valuewise::divide(out, mu));
    if (most > 0) G.scale(courant / most);
    Form wiggle = test::random_form(lim->fluxes()), change = V->zeros();
    d->apply(wiggle, change);
    G.axpy(0.3 / maximum(valuewise::divide(map(change, [](Real v) { return std::abs(v); }), mu)), wiggle);
    Form alpha = valuewise::multiply(sigma, mu);
    return {std::move(mu), std::move(sigma), std::move(alpha), std::move(G), 1, closed};
}

} // namespace

TEST(SharedBudget, StepsKeepTheirBoundsForSourcesOfAnySize)
{
    on_grids([](const SpacePtr& V) {
        const Graph g(V);
        for (const Real dt : {0.01, 0.7, 1e6}) {
            SCOPED_TRACE(dt);
            const MultiForm x = g.arguments(V, dt, true);
            MultiForm y(g.step->ranges()), p(g.parts->ranges());
            g.step->apply(x, y);
            g.parts->apply(x, p);
            // The sums have terms of the size of the bounds.
            EXPECT_GE(minimum(y[0]), -1e-14);
            EXPECT_LE(maximum(y[0]), 2.2 + 1e-14);
            for (std::size_t k : {3, 4, 5}) {
                EXPECT_GE(minimum(p[k]), 0.0);
                EXPECT_LE(maximum(p[k]), 1.0);
                EXPECT_GT(maximum(p[k]), dt < 1 ? 0.9 : 1e-8);
            }
            // The parts are the inputs times their factors, and the unlimited step leaves the bounds.
            Form L = x[4].copy();
            L.scale(dt);
            EXPECT_LT(test::diff_max(p[1], valuewise::multiply(p[4], L)), 1e-14 * std::max(1.0, dt));
            if (dt > 0.1) {
                EXPECT_LT(minimum(p[4]), 0.9);
                if (dt > 1) { EXPECT_LT(minimum(p[5]), 0.1); }
            }
        }
    });
}

TEST(SharedBudget, ALossAndTheFluxesOutOfACellTakeTheSameShare)
{
    // One cell of a line holds 1, its faces ask for 2 and 1 and its source for 5: each gets an eighth. The next cell
    // is full up to 0.1 and gets 0.3 from a source that offers 2 besides: the smaller of the two factors counts.
    for (const GridMapping& m : mappings) {
        const auto M = test::make_manifold(1, 12, true, m);
        const auto V = M->space(1, Orientation::Twisted);
        const Graph g(V);
        const auto d = ExteriorDerivative::create(g.lim->fluxes());
        // Everything is uniform: each cell passes the flux on and loses 1 of it, so only the source drains it.
        MultiForm x(g.step->domains()), p(g.parts->ranges()), y(g.step->ranges());
        x[0].fill(1);
        x[2].fill(1.5);
        x[3].fill(3);
        x[4].fill(5);
        x[6] = g.steps->form(std::vector<Scalar>{1});
        g.parts->apply(x, p);
        EXPECT_NEAR(minimum(p[4]), 1.0 / 8, 1e-15); // 1 / (3 + 5)
        EXPECT_NEAR(maximum(p[4]), 1.0 / 8, 1e-15);
        EXPECT_NEAR(maximum(p[5]), 0.5 / 3, 1e-15); // 0.5 / 3
        EXPECT_NEAR(maximum(p[3]), 1.0 / 8, 1e-15);
        g.step->apply(x, y);
        EXPECT_NEAR(minimum(y[0]), 1 - 5.0 / 8, 1e-15);
        // With a gain of 7 the room above is the smaller share: 0.5 / 10.
        x[5].fill(7);
        g.parts->apply(x, p);
        EXPECT_NEAR(maximum(p[3]), 0.05, 1e-15);
        EXPECT_NEAR(maximum(p[2]), 0.35, 1e-15);
        EXPECT_NEAR(maximum(p[1]), 5.0 / 8, 1e-15);
    }
}

TEST(SharedBudget, WithoutSourcesTheFactorsAreThoseOfTheLimiter)
{
    on_grids([](const SpacePtr& V) {
        const auto lim = FluxLimiter::create(V);
        const Expr a = Expr::argument(V, "a"), u = Expr::argument(V, "u"), A = Expr::argument(lim->fluxes(), "A"),
                   most = Expr::argument(lim->fluxes(), "most"), L = Expr::argument(V, "L");
        const Form state = patchy(V), flux = test::random_form(lim->fluxes()), loss = patchy(V);
        Form upper = V->zeros(), zero = V->zeros(), cap = lim->fluxes()->zeros();
        upper.fill(1.1);
        cap.fill(0.6);
        const Expr none = Expr::parameter(std::make_shared<Form>(zero.copy()), "0");
        const auto alone = lim->limit(a, none, u, A, {}, most);
        EXPECT_FALSE(alone.losses);
        EXPECT_FALSE(alone.gains);
        const auto op = ComposedOperator::create(alone.theta, {a, u, A, most}, "theta", {Evaluation::PerNode});
        Form theta = lim->fluxes()->zeros(), expected = cap.copy();
        op->apply({&state, &upper, &flux, &cap}, theta);
        lim->factors(state, &zero, &upper, flux, expected);
        EXPECT_LT(test::diff_max(theta, expected), 1e-15);
        // A source of nothing changes nothing, and without a lower bound nothing limits a loss.
        const auto free = lim->limit(a, {}, u, A, {L, L}, most);
        const auto both = ComposedOperator::create(std::vector<Expr>{free.losses, free.theta}, {a, u, A, most, L}, "free", {Evaluation::PerNode});
        MultiForm x(both->domains()), y(both->ranges());
        x[0] = state.copy();
        x[1] = upper.copy();
        x[2] = flux.copy();
        x[3] = cap.copy();
        x[4] = loss.copy();
        both->apply(x, y);
        EXPECT_EQ(test::diff_max(y[0], loss), 0);
        x[4].fill(0);
        both->apply(x, y);
        cap.fill(0.6);
        lim->factors(state, nullptr, &upper, flux, cap);
        EXPECT_LT(test::diff_max(y[1], cap), 1e-15);
    });
}

TEST(SharedBudget, WhatOneDensityLosesTheOtherGains)
{
    // Cloud that moves, spreads and evaporates much faster than the step: the vapour gets the limited loss, the water
    // stays, and the cloud is not negative.
    on_grids([](const SpacePtr& V) {
        const auto lim = FluxLimiter::create(V);
        const auto d = ExteriorDerivative::create(lim->fluxes());
        const Expr c = Expr::argument(V, "c"), v = Expr::argument(V, "v"), A = Expr::argument(lim->fluxes(), "A"),
                   E = Expr::argument(V, "E");
        const Expr zero = Expr::parameter(std::make_shared<Form>(V->zeros()), "0");
        const auto r = lim->limit(c, zero, {}, A, {E, {}});
        const auto op = ComposedOperator::create(std::vector<Expr>{c - (*d)(r.flux) - r.losses, v + r.losses}, {c, v, A, E}, "evaporation",
                                                 {Evaluation::PerNode});
        MultiForm x(op->domains()), y(op->ranges());
        x[0] = patchy(V);
        x[1] = patchy(V);
        x[2] = test::random_form(lim->fluxes());
        x[3] = patchy(V);
        x[3].scale(100);
        op->apply(x, y);
        EXPECT_GE(minimum(y[0]), -1e-15);
        EXPECT_GE(minimum(minus(y[1], x[1])), 0.0);
        const Real water = total(x[0]) + total(x[1]);
        Form outward = V->zeros();
        const auto fluxes = ComposedOperator::create((*d)(r.flux), {c, A, E}, "divergence", {Evaluation::PerNode});
        fluxes->apply({&x[0], &x[2], &x[3]}, outward);
        EXPECT_NEAR(total(y[0]) + total(y[1]), water - total(outward), 1e-12 * water);
    });
}

TEST(SharedBudget, DerivativesInEveryInput)
{
    on_grids([](const SpacePtr& V) {
        const Graph g(V);
        const MultiForm x = g.arguments(V, 0.4, false);
        for (const ComposedPtr& G : {g.step, g.parts}) {
            SCOPED_TRACE(G->name());
            expect_derivatives(*G, x, 1e-6);
        }
        // Each input alone moves the step.
        const MultiForm v = random_direction(x);
        for (std::size_t i = 0; i < x.size(); ++i) {
            MultiForm e(x.space_ptr()), y(g.step->ranges());
            e[i] = i == 1 ? test::random_form(V) : v[i].copy();
            g.step->jacobian(x, Linearization::Piecewise)->apply(e, y);
            EXPECT_GT(y.norm_max(), 1e-3) << "input " << i;
        }
        // With the factors held the step is linear in the flux and the sources.
        MultiForm e(x.space_ptr()), y(g.step->ranges()), p(g.parts->ranges());
        e[0] = test::random_form(V);
        e[4] = test::random_form(V);
        g.step->jacobian(x, Linearization::Approximate)->apply(e, y);
        g.parts->apply(x, p);
        Form expected = e[0].copy();
        expected.axpy(-0.4, valuewise::multiply(p[4], e[4]));
        EXPECT_LT(test::diff_max(y[0], expected), 1e-14);
    });
}

TEST(SharedBudget, DerivativesStaySmallInCellsThatAreAllButEmpty)
{
    // The derivatives of a / P are 1 / P; those of the limited amounts are not. Contents, fluxes and sources down to 1e-60,
    // and to nothing at all.
    on_grids([](const SpacePtr& V) {
        const Graph g(V);
        for (const Real least : {1e-8, 1e-30, 1e-60, 0.0}) {
            SCOPED_TRACE(least);
            const auto sparse = [&](Form f) { return map(f, [&](Real v) { return std::abs(v) < 0.4 ? v * least : v; }); };
            MultiForm x = g.arguments(V, 0.7, true);
            for (std::size_t i : {0, 3, 4, 5}) x[i] = sparse(x[i].copy());
            const auto J = g.step->jacobian(x, Linearization::Piecewise);
            const MultiForm v = [&] {
                MultiForm r(x.space_ptr());
                for (std::size_t i = 0; i < r.size(); ++i) r[i] = test::random_form(x[i].space_ptr());
                return r;
            }();
            MultiForm y(g.step->ranges()), w(g.step->ranges()), z(x.space_ptr());
            J->apply(v, y);
            const int faces = 2 * V->manifold().dimension();
            EXPECT_LT(y.norm_max(), 4.0 * (faces + 3)); // finite, and of the number of terms
            w[0] = test::random_form(V);
            J->apply_transpose(w, z);
            for (std::size_t i = 0; i + 1 < z.size(); ++i) EXPECT_LT(z[i].norm_max(), 4.0 * (faces + 3)) << "input " << i;
            const Real left = test::dot(y[0], w[0]);
            Real right = 0;
            for (std::size_t i = 0; i + 1 < z.size(); ++i) right += test::dot(v[i], z[i]);
            PetscScalar dt = 0, slope = 0;
            VecSum(v[6].global_vec(), &dt);
            VecSum(z[6].global_vec(), &slope);
            EXPECT_NEAR(left, right + PetscRealPart(dt * slope), 1e-11 * (1 + std::abs(left)));
        }
    });
}

TEST(DonorCellFlux, SubstepsAreThoseWrittenOut)
{
    on_grids([](const SpacePtr& V) {
        const Moved s = make_moved(V, 2.5);
        const auto d = ExteriorDerivative::create(s.G.space_ptr());
        const auto up = FaceValue::create(V);
        for (const bool volume : {false, true}) {
            const Form mu0 = volume ? volumes(V) : s.mu.copy();
            for (const int m : {1, 2, 5}) {
                const auto F = DonorCellFlux::create(V, m);
                const auto steps = GlobalSpace::create(V->manifold_ptr(), 1);
                const Expr a = Expr::argument(V, "a"), mu = Expr::argument(V, "mu"), G = Expr::argument(s.G.space_ptr(), "G"),
                           t = Expr::argument(steps, "dt");
                const auto op = ComposedOperator::create((*F)(a, component(t, 0), {G, volume ? Expr() : mu}), {a, mu, G, t}, "donor",
                                                         {Evaluation::PerNode});
                const Form dt = steps->form(std::vector<Scalar>{0.8});
                Form flux = s.G.space().zeros(), alpha = s.alpha.copy(), h = mu0.copy(), face = flux.copy(), sum = flux.copy();
                op->apply({&s.alpha, &s.mu, &s.G, &dt}, flux);
                const Form dG = (*d)(s.G);
                for (int k = 0; k < m; ++k) {
                    up->apply({&(const Form&)valuewise::divide(alpha, h), &s.G}, face);
                    const Form part = valuewise::multiply(face, s.G);
                    sum.axpy(1.0 / m, part);
                    alpha.axpy(-0.8 / m, (*d)(part));
                    h.axpy(-0.8 / m, dG);
                }
                EXPECT_LT(test::diff_max(flux, sum), 1e-12 * (1 + sum.norm_max())) << m;
            }
        }
    });
}

TEST(DonorCellFlux, EnoughSubstepsKeepTheRangeOfTheRatios)
{
    on_grids([](const SpacePtr& V) {
        for (const Real courant : {0.5, 3.4}) {
            const Moved s = make_moved(V, courant);
                const auto d = ExteriorDerivative::create(s.G.space_ptr());
            const int m = DonorCellFlux::create(V)->substeps_needed(s.G, s.dt, &s.mu);
            if (!s.closed) { EXPECT_GE(m, static_cast<int>(courant)); }
            EXPECT_LE(m, 12);
            const Form after = minus(s.mu, (*d)(s.G));
            const auto ratio_after = [&](int substeps, const Form& c) {
                const auto F = DonorCellFlux::create(V, substeps);
                const Expr a = Expr::argument(V, "a"), mu = Expr::argument(V, "mu"), G = Expr::argument(s.G.space_ptr(), "G");
                const auto op = ComposedOperator::create((*F)(a, ScalarExpr(1.0), {G, mu}), {a, mu, G}, "donor", {Evaluation::PerNode});
                Form flux = s.G.space().zeros();
                const Form alpha = valuewise::multiply(c, s.mu);
                op->apply({&alpha, &s.mu, &s.G}, flux);
                return valuewise::divide(minus(alpha, (*d)(flux)), after);
            };
            const Form c = ratio_after(m, s.sigma);
            EXPECT_GE(minimum(c), -1e-13);
            EXPECT_LE(maximum(c), maximum(s.sigma) + 1e-13);
            Form one = V->zeros();
            one.fill(1);
            EXPECT_LT(test::diff_max(ratio_after(m, one), one), 1e-12);
            if (courant > 3 && V->manifold().dimension() > 1) {
                const Form wild = ratio_after(1, s.sigma);
                EXPECT_LT(minimum(wild), -1e-3); // one substep does not
            }
        }
    });
}

TEST(DonorCellFlux, DerivativesInEveryInput)
{
    on_grids([](const SpacePtr& V) {
        const Moved s = make_moved(V, 1.6);
        const auto steps = GlobalSpace::create(V->manifold_ptr(), 1);
        const Expr a = Expr::argument(V, "a"), mu = Expr::argument(V, "mu"), G = Expr::argument(s.G.space_ptr(), "G"),
                   t = Expr::argument(steps, "dt");
        for (const int m : {1, 3}) {
            const auto op = ComposedOperator::create((*DonorCellFlux::create(V, m))(a, component(t, 0), {G, mu}), {a, mu, G, t}, "donor",
                                                     {Evaluation::PerNode});
            MultiForm x(op->domains());
            x[0] = s.alpha.copy();
            x[1] = s.mu.copy();
            // Off the kinks where a face changes its donor.
            x[2] = map(s.G, [&](Real v) { return v + (v >= 0 ? 0.05 : -0.05) * s.G.norm_max(); });
            x[3] = steps->form(std::vector<Scalar>{0.5});
            expect_derivatives(*op, x, 1e-4);
        }
    });
}

TEST(SharedBudget, ALongStepOfTransportAndSourcesInOneGraph)
{
    // Donor-cell substeps, a wild high-order flux and an evaporation far beyond what is there, in one graph with a step
    // of three times the Courant number: the tracer stays between 0 and its largest ratio.
    on_grids([](const SpacePtr& V) {
        const Moved s = make_moved(V, 3);
        const auto lim = FluxLimiter::create(V);
        const auto d = ExteriorDerivative::create(lim->fluxes());
        const int m = DonorCellFlux::create(V)->substeps_needed(s.G, s.dt, &s.mu);
        const auto donor = DonorCellFlux::create(V, m);
        const Expr a = Expr::argument(V, "a"), mu = Expr::argument(V, "mu"), G = Expr::argument(s.G.space_ptr(), "G"),
                   H = Expr::argument(s.G.space_ptr(), "H"), E = Expr::argument(V, "E");
        const Expr low = (*donor)(a, ScalarExpr(1.0), {G, mu}), state = a - (*d)(low), after = mu - (*d)(G);
        const Expr zero = Expr::parameter(std::make_shared<Form>(V->zeros()), "0");
        const auto r = lim->limit(state, zero, 1.0 * after, H - low, {E, {}});
        const auto op = ComposedOperator::create(std::vector<Expr>{state - (*d)(r.flux) - r.losses, after, r.losses}, {a, mu, G, H, E}, "long step",
                                                 {Evaluation::PerNode});
        MultiForm x(op->domains()), y(op->ranges());
        x[0] = s.alpha.copy();
        x[1] = s.mu.copy();
        x[2] = s.G.copy();
        x[3] = test::random_form(s.G.space_ptr());
        x[3].scale(s.G.norm_max());
        x[4] = patchy(V);
        op->apply(x, y);
        const Form c = valuewise::divide(y[0], y[1]);
        EXPECT_GE(minimum(c), -1e-12);
        EXPECT_LE(maximum(c), 1 + 1e-12);
        EXPECT_GT(maximum(y[2]), 0.0);
    });
}

TEST(SharedBudget, Refusals)
{
    const auto M = test::make_manifold(2, 12, true);
    const auto V = M->space(2, Orientation::Twisted), W = M->space(1, Orientation::Twisted);
    const auto lim = FluxLimiter::create(V);
    const Expr a = Expr::argument(V, "a"), A = Expr::argument(W, "A");
    EXPECT_THROW((void)lim->limit(A, {}, {}, A, {}), TypeError);
    EXPECT_THROW((void)lim->limit(a, A, {}, A, {}), TypeError);
    EXPECT_THROW((void)lim->limit(a, {}, A, A, {}), TypeError);
    EXPECT_THROW((void)lim->limit(a, {}, {}, a, {}), TypeError);
    EXPECT_THROW((void)lim->limit(a, {}, {}, A, {A, {}}), TypeError);
    EXPECT_THROW((void)lim->limit(a, {}, {}, A, {{}, A}), TypeError);
    EXPECT_THROW((void)lim->limit(a, {}, {}, A, {}, a), TypeError);
    EXPECT_THROW(DonorCellFlux::create(W), TypeError);
    EXPECT_THROW(DonorCellFlux::create(V, 0), TypeError);
    const auto donor = DonorCellFlux::create(V, 2);
    EXPECT_EQ(donor->substeps(), 2);
    EXPECT_THROW((void)(*donor)(a, ScalarExpr(1.0), {}), TypeError);
    EXPECT_THROW((void)(*donor)(A, ScalarExpr(1.0), {A, {}}), TypeError);
    EXPECT_THROW((void)(*donor)(a, ScalarExpr(1.0), {a, {}}), TypeError);
    EXPECT_THROW((void)(*donor)(a, ScalarExpr(1.0), {A, A}), TypeError);
    EXPECT_THROW((void)donor->substeps_needed(V->zeros(), 1), TypeError);
    // A step that empties a cell has no number of substeps.
    Form F = test::random_form(W), h = V->zeros();
    h.fill(1e-3);
    EXPECT_THROW((void)donor->substeps_needed(F, 1, &h), Error);
    EXPECT_EQ(donor->substeps_needed(W->zeros(), 1, &h), 1);
}
