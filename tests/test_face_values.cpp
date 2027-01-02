// The face values of FaceValue next to walls and by the schemes that bound them: orders on the cells that walls cut, TENO
// and limited slopes, and what flows in through walls from exterior values, for FaceValue, NeighbourExtremum and
// DonorCellFlux, with their derivatives.
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const Real k0 = 2 * test::pi;

// The cells' means of f, a function of x[0].
Form means(const SpacePtr& V, const std::function<Real(Real)>& f)
{
    Form c = V->from_function([&](auto x, auto v) { v[0] = f(x[0]); }, Quadrature{12});
    const Form volume = V->from_function([](auto, auto v) { v[0] = 1; }, Quadrature{12});
    VecPointwiseDivide(c.global_vec(), c.global_vec(), volume.global_vec());
    return c;
}

// The owned values of f along a line, on every rank in the order of the axis.
std::vector<Real> line(const Form& f)
{
    Vec all = nullptr;
    VecScatter scatter = nullptr;
    VecScatterCreateToAll(f.global_vec(), &scatter, &all);
    VecScatterBegin(scatter, f.global_vec(), all, INSERT_VALUES, SCATTER_FORWARD);
    VecScatterEnd(scatter, f.global_vec(), all, INSERT_VALUES, SCATTER_FORWARD);
    PetscInt n = 0;
    const PetscScalar* a = nullptr;
    VecGetSize(all, &n);
    VecGetArrayRead(all, &a);
    std::vector<Real> out(a, a + n);
    VecRestoreArrayRead(all, &a);
    VecScatterDestroy(&scatter);
    VecDestroy(&all);
    return out;
}

struct Scheme {
    std::string name;
    FaceValueOptions o;
    Real order; // on smooth data with its whole stencil
};

std::vector<Scheme> schemes()
{
    std::vector<Scheme> out;
    for (int order : {3, 5}) {
        FaceValueOptions o;
        o.reconstruction = FaceReconstruction::Weno;
        o.weno_order = order;
        o.weno_epsilon = 1e6; // the linear weights, for the order of a smooth function
        out.push_back({"WENO" + std::to_string(order), o, Real(order)});
    }
    for (TenoCutoff cutoff : {TenoCutoff::Sharp, TenoCutoff::Smooth}) {
        FaceValueOptions o;
        o.reconstruction = FaceReconstruction::Teno;
        o.teno_cutoff_kind = cutoff;
        o.weno_epsilon = 1e6;
        out.push_back({cutoff == TenoCutoff::Sharp ? "TENO5" : "TENO5 smooth", o, 5});
    }
    for (SlopeLimiter l : {SlopeLimiter::MonotonizedCentral, SlopeLimiter::Koren, SlopeLimiter::Superbee}) {
        FaceValueOptions o;
        o.reconstruction = FaceReconstruction::Limited;
        o.slope_limiter = l;
        // (Superbee steepens smooth data: first order.)
        out.push_back({l == SlopeLimiter::Koren ? "Koren" : l == SlopeLimiter::Superbee ? "Superbee" : "MC", o,
                       l == SlopeLimiter::Koren ? Real(3) : l == SlopeLimiter::Superbee ? Real(1) : Real(2)});
    }
    return out;
}

// The errors at the faces of a line with walls, from the side the flux comes from: by the number of cells upwind (1, 2, 3
// or more; the last entry where the stencil of five cells is complete).
std::array<Real, 3> errors_at_walls(const GridMapping& m, int N, const FaceValueOptions& o, Real direction, bool mapped)
{
    std::shared_ptr<const DiscreteManifold> M;
    if (mapped)
        M = test::mapped::analytic_manifold(1, {false, true, true}, [](auto& a) {
            a.map = test::mapped::per_point(1, [](const Real* xi, Real* x) { x[0] = xi[0] + 0.06 * std::sin(k0 * xi[0]); }, 1);
        }, {N, 1, 1}, m, 3);
    else
        M = test::make_manifold(1, N, false, m, 1, PETSC_COMM_WORLD, 3);
    const auto V = M->space(1, Orientation::Twisted);
    // Monotone on [0, 1], so that the limited slopes keep their order.
    const auto f = [](Real x) { return std::exp(2 * x); };
    const auto op = FaceValue::create(V, o);
    const Form c = means(V, f);
    Form F = op->range()->zeros();
    F.fill(direction);
    Form y = op->range()->zeros();
    op->apply({&c, &F}, y);
    const auto got = line(y), want = line(op->range()->from_function([&](auto x, auto v) { v[0] = f(x[0]); }));
    const int cells = static_cast<int>(line(c).size());
    const bool primal = V->cells().complex == Complex::Primal;
    std::array<Real, 3> error{0, 0, 0};
    for (int i = 0; i < static_cast<int>(got.size()); ++i) {
        const int low = primal ? i : i + 1, high = cells - low, up = direction > 0 ? low : high, down = direction > 0 ? high : low;
        if (up < 1 || down < 1) continue;
        const int where = up >= 3 && down >= 2 ? 2 : up >= 2 ? 1 : 0;
        Real& e = error[static_cast<std::size_t>(where)];
        e = std::max(e, std::abs(got[static_cast<std::size_t>(i)] - want[static_cast<std::size_t>(i)]));
    }
    return error;
}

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

Form minus(const Form& a, const Form& b)
{
    Form c = a.space().zeros();
    VecWAXPY(c.global_vec(), -1, b.global_vec(), a.global_vec());
    return c;
}

// A grid with walls whose cells they bound, a carrier and a density with exterior values of the ratio `outside`, and a flux.
struct Open {
    SpacePtr V, W;
    Form mu, alpha, G;
    Real outside;
};

Open open_grid(int n, Real outside)
{
    const auto M = test::make_manifold(n, n == 1 ? 24 : n == 2 ? 14 : 12, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
    const auto density = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = 1 + 0.2 * std::cos(3 * x[0]); };
    Form mu = V->from_function(density, FieldKind::Components);
    mu.set_exterior_values(density, FieldKind::Components);
    Form alpha = valuewise::multiply(map(test::random_form(V), [](Real v) { return 0.5 + 0.5 * v; }), mu);
    alpha.set_exterior_values([&](std::span<const Real> x, std::span<Scalar> v) {
        density(x, v);
        v[0] *= outside;
    }, FieldKind::Components);
    Form G = test::random_form(W);
    return {V, W, std::move(mu), std::move(alpha), std::move(G), outside};
}

} // namespace

TEST(FaceValues, OrdersNextToWalls)
{
    // Cell means of a smooth function on a line with walls, on whole cells and on cells that the walls cut: every face with
    // the cells of the stencil beside it has the order of the scheme.
    for (const GridMapping& m : mappings)
        for (const Scheme& s : schemes())
            for (bool mapped : {false, true})
                for (Real direction : {1.0, -1.0}) {
                    if (mapped && s.name == "TENO5 smooth") continue;
                    const int N = mapped ? 64 : 32;
                    const auto a = errors_at_walls(m, N, s.o, direction, mapped), b = errors_at_walls(m, 2 * N, s.o, direction, mapped);
                    const std::string what = s.name + " " + test::mapping_name(m) + (mapped ? " mapped " : " ") + std::to_string(direction);
                    EXPECT_GT(std::log2(a[2] / b[2]), s.order - (mapped ? 0.5 : 0.3)) << what;
                    EXPECT_GT(std::log2(a[1] / b[1]), std::min<Real>(s.order, 3) - 0.4) << what; // two cells upwind
                    EXPECT_GT(std::log2(a[0] / b[0]), 0.8) << what;                             // one
                }
}

TEST(FaceValues, TenoTakesTheWholeStencilOrLeavesOutTheJump)
{
    for (const GridMapping& m : mappings) {
        const auto M = test::make_manifold(1, 32, true, m, 1, PETSC_COMM_WORLD, 3);
        const auto V = M->space(1, Orientation::Twisted);
        FaceValueOptions teno, linear;
        teno.reconstruction = FaceReconstruction::Teno;
        linear.reconstruction = FaceReconstruction::Weno;
        linear.weno_epsilon = 1e12;
        const auto T = FaceValue::create(V, teno), L = FaceValue::create(V, linear);
        Form F = T->range()->zeros();
        F.fill(1);
        Form a = F.copy(), b = F.copy();
        const Form smooth = means(V, [](Real x) { return std::sin(k0 * x); });
        T->apply({&smooth, &F}, a);
        L->apply({&smooth, &F}, b);
        EXPECT_LT(test::diff_max(a, b), 1e-10); // the linear scheme of order 5
        const Form jump = means(V, [](Real x) { return x < 0.5 ? 1 : 0; });
        T->apply({&jump, &F}, a);
        L->apply({&jump, &F}, b);
        EXPECT_GT(minimum(a), -1e-12);
        EXPECT_LT(maximum(a), 1 + 1e-12);
        EXPECT_GT(maximum(b), 1.05);
    }
}

TEST(FaceValues, LimitedSlopesStayBetweenTheCellsBesideTheFace)
{
    for (int n : {1, 2, 3})
        for (const GridMapping& m : mappings)
            for (bool periodic : {true, false})
                for (const Scheme& s : schemes()) {
                    if (s.o.reconstruction != FaceReconstruction::Limited) continue;
                    const auto M = test::make_manifold(n, n == 1 ? 24 : n == 2 ? 14 : 12, periodic, m, 1, PETSC_COMM_WORLD, 2);
                    const auto V = M->space(n, Orientation::Twisted);
                    const auto op = FaceValue::create(V, s.o), up = FaceValue::create(V);
                    const Form c = test::random_form(V), F = test::random_form(op->range()), back = map(F, [](Real v) { return -v; });
                    Form y = F.copy(), a = F.copy(), b = F.copy();
                    op->apply({&c, &F}, y);
                    up->apply({&c, &F}, a);
                    up->apply({&c, &back}, b);
                    // (y - a)(b - y) >= 0: between the upwind and the downwind cell.
                    EXPECT_GT(minimum(valuewise::multiply(minus(y, a), minus(b, y))), -1e-14) << s.name << " " << n << "D";
                    EXPECT_GT(test::diff_max(y, a), 0.05);
                }
}

TEST(FaceValues, WhatFlowsInThroughWalls)
{
    for (int n : {1, 2, 3})
        for (FaceReconstruction r : {FaceReconstruction::Upwind, FaceReconstruction::Weno, FaceReconstruction::Limited}) {
            const Open g = open_grid(n, 7);
            const Form c = valuewise::divide(g.alpha, g.mu);
            FaceValueOptions o;
            o.reconstruction = r;
            const auto closed = FaceValue::create(g.V, o);
            o.inflow = true;
            const auto op = FaceValue::create(g.V, o);
            Form y = g.W->zeros(), inside = y.copy(), leaves = y.copy();
            op->apply({&c, &g.G, &g.alpha, &g.mu}, y);
            closed->apply({&c, &g.G}, inside);
            // 7 on the faces in walls where the flux enters, the value without data elsewhere. Which faces those are: the
            // upwind cell of a field of ones is outside, where it reads the exterior ratio of an empty density.
            Form ones = g.V->zeros(), nothing = g.V->zeros();
            ones.fill(1);
            nothing.set_exterior_values([](auto, auto v) { v[0] = 0; }, FieldKind::Components);
            op->apply({&ones, &g.G, &nothing, &g.mu}, leaves);
            const Form enters = map(leaves, [](Real v) { return v == 0 ? 7 : 0; });
            EXPECT_LT(test::diff_max(y, [&] {
                Form want = valuewise::multiply(inside, leaves);
                want.axpy(1, enters);
                return want;
            }()), 1e-13);
            // Half of the faces in walls, by chance; 2 n N^(n-1) of them.
            PetscScalar count = 0;
            VecSum(enters.global_vec(), &count);
            EXPECT_GE(PetscRealPart(count) / 7, n == 1 ? 0 : 1);
            EXPECT_LE(PetscRealPart(count) / 7, n == 1 ? 2 : n == 2 ? 56 : 864);
            // Without exterior values the cells' own.
            Form bare = g.alpha.copy();
            bare.clear_exterior_values();
            op->apply({&c, &g.G, &bare, &g.mu}, y);
            EXPECT_LT(test::diff_max(y, inside), 1e-15);
        }
}

TEST(FaceValues, NeighbourExtremaCountWhatEnters)
{
    for (int n : {1, 2, 3})
        for (Real outside : {7.0, -3.0}) {
            const Open g = open_grid(n, outside);
            const Form c = valuewise::divide(g.alpha, g.mu);
            const Extremum which = outside > 0 ? Extremum::Maximum : Extremum::Minimum;
            const auto op = NeighbourExtremum::create(g.V, which, true), closed = NeighbourExtremum::create(g.V, which);
            Form y = g.V->zeros(), inside = y.copy();
            closed->apply({&c}, inside);
            // A flux that enters through one wall of axis 0 and leaves through the other.
            const int b = 0;
            Form G = g.W->from_function([b](auto, auto v) {
                std::fill(v.begin(), v.end(), Scalar(0));
                v[b] = 1;
            }, FieldKind::NMinusOneForm);
            op->apply({&c, &G, &g.alpha, &g.mu}, y);
            const Form changed = map(minus(y, inside), [](Real v) { return std::abs(v) > 1e-12 ? 1 : 0; });
            PetscScalar count = 0;
            VecSum(changed.global_vec(), &count);
            EXPECT_EQ(PetscRealPart(count), n == 1 ? 1 : n == 2 ? 14 : 144);
            EXPECT_NEAR(outside > 0 ? maximum(y) : minimum(y), outside, 1e-13);
        }
}

TEST(FaceValues, DonorCellsTakeWhatEnters)
{
    // A ratio of 1 inside and outside stays 1, and another one stays in the range with the one that enters, in any number
    // of substeps.
    for (int n : {1, 2, 3}) {
        Open g = open_grid(n, 3);
        const auto d = ExteriorDerivative::create(g.W);
        const auto limiter = FluxLimiter::create(g.V);
        Form out = g.V->zeros();
        limiter->outflow(g.G, out);
        g.G.scale(0.45 * minimum(g.mu) / out.norm_max());
        for (int m : {1, 3}) {
            const Expr a = Expr::argument(g.V, "a"), mu = Expr::argument(g.V, "mu"), G = Expr::argument(g.W, "G");
            const auto op = ComposedOperator::create(std::vector<Expr>{a - (*d)((*DonorCellFlux::create(g.V, m))(a, ScalarExpr(1.0), {G, mu})),
                                                                       mu - (*d)(G)}, {a, mu, G}, "step", {Evaluation::PerNode});
            MultiForm x(op->domains()), y(op->ranges());
            x[0] = g.mu.copy();
            x[1] = g.mu.copy();
            x[2] = g.G.copy();
            op->apply(x, y);
            EXPECT_LT(test::diff_max(y[0], y[1]), 1e-13);
            x[0] = g.alpha.copy();
            op->apply(x, y);
            const Form c = valuewise::divide(y[0], y[1]);
            EXPECT_GT(minimum(c), -1e-13);
            EXPECT_LT(maximum(c), 3 + 1e-13);
            // Without the exterior values the same step takes the ratio of the cell inside, which is at most 1.
            const Form with = y[0].copy();
            x[0].clear_exterior_values();
            op->apply(x, y);
            if (n > 1) { EXPECT_GT(maximum(minus(with, y[0])), 0.01 * minimum(g.mu)); }
            EXPECT_GE(minimum(minus(with, y[0])), -1e-14);
        }
    }
}

TEST(FaceValues, Derivatives)
{
    // In the values, and in the density, the carrier and their exterior values, against central differences.
    for (int n : {1, 2})
        for (const Scheme& s : schemes()) {
            const Open g = open_grid(n, 2);
            FaceValueOptions o = s.o;
            o.inflow = true;
            o.weno_epsilon = 1e-2;
            if (o.teno_cutoff_kind == TenoCutoff::Smooth) o.teno_epsilon = 1e-4;
            const auto op = FaceValue::create(g.V, o);
            const Form c = valuewise::divide(g.alpha, g.mu);
            for (int input : {0, 2, 3}) {
                std::vector<Form> x;
                for (const Form* f : {&c, &g.G, &g.alpha, &g.mu}) x.push_back(f->copy());
                const auto at = [&] { return std::vector<const Form*>{&x[0], &x[1], &x[2], &x[3]}; };
                const auto J = op->derivative(input, at());
                if (input == 0) test::check_linear_contract(J, s.name);
                Form v = test::random_form(g.V);
                if (input > 0) v.set_exterior_values([](auto p, auto w) { w[0] = std::cos(5 * p[0]); }, FieldKind::Components);
                Form dy = g.W->zeros(), high = dy.copy(), low = dy.copy();
                J->apply(v, dy);
                const Real h = 1e-6;
                const Form x0 = x[static_cast<std::size_t>(input)].copy();
                const auto moved = [&](Real t, Form& y) {
                    Form& z = x[static_cast<std::size_t>(input)];
                    z = x0.copy();
                    z.axpy(t, v);
                    if (input > 0) {
                        z.clear_data();
                        z.add_data(1, x0);
                        z.add_data(t, v);
                    }
                    op->apply(at(), y);
                };
                moved(h, high);
                moved(-h, low);
                high.axpy(-1, low);
                high.scale(0.5 / h);
                EXPECT_LT(test::diff_max(high, dy), 1e-5 * (1 + dy.norm_max())) << s.name << " input " << input << " " << n << "D";
                if (input == 0) { EXPECT_GT(dy.norm_max(), 0.1); }
            }
        }
}

TEST(FaceValues, CompiledAsOneKernel)
{
    // The generated kernels give what the statements say.
    for (int n : {1, 2, 3})
        for (const GridMapping& m : mappings)
            for (const Scheme& s : schemes()) {
                if (n == 3 && s.name != "TENO5" && s.name != "MC") continue;
                const auto M = test::make_manifold(n, n == 1 ? 24 : 12, false, m, 1, PETSC_COMM_WORLD, 3);
                const auto V = M->space(n, Orientation::Twisted);
                const auto op = FaceValue::create(V, s.o);
                const Form F = test::random_form(op->range()), a = test::random_form(V);
                const Expr c = Expr::argument(V, "c");
                Form y = F.copy(), z = F.copy();
                op->apply({&a, &F}, y);
                ComposedOperator::create((*op)({c, Expr::parameter(F, "F")}), {c}, "face", {Evaluation::Compiled})->apply(a, z);
                EXPECT_LT(test::diff_max(y, z), 1e-12) << s.name << " " << n << "D";
            }
}

TEST(FaceValues, Refusals)
{
    const auto V = test::make_manifold(2, 12, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 2)->space(2, Orientation::Twisted);
    FaceValueOptions o;
    o.reconstruction = FaceReconstruction::Teno;
    EXPECT_THROW((void)FaceValue::create(V, o), TypeError); // stencil width 2
    o.reconstruction = FaceReconstruction::Limited;
    EXPECT_NO_THROW((void)FaceValue::create(V, o));
    const auto W = test::make_manifold(2, 12, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3)->space(2, Orientation::Twisted);
    o.reconstruction = FaceReconstruction::Teno;
    EXPECT_NO_THROW((void)FaceValue::create(W, o));
    for (const auto& wrong : std::vector<std::function<void(FaceValueOptions&)>>{[](auto& x) { x.teno_epsilon = 0; }, [](auto& x) { x.teno_cutoff = 0; },
                                                                                [](auto& x) { x.teno_cutoff = 1; }, [](auto& x) { x.teno_steepness = 0; }}) {
        FaceValueOptions bad = o;
        wrong(bad);
        EXPECT_THROW((void)FaceValue::create(W, bad), TypeError);
    }
}
