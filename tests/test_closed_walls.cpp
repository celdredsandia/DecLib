// Walls that nothing passes (ClosedWalls): forms continued beyond them, and the Lie derivatives that take them.
#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

#include "cut_cells_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/closed_walls.hpp"

using namespace declib;
using namespace test::cut_cells;
using test::AxisLayout;

namespace {

FieldKind kind_of(int n, int k) { return k == 1 && n > 1 ? FieldKind::OneForm : k == n - 1 && n == 3 ? FieldKind::NMinusOneForm : FieldKind::Components; }

// Components that are parabolas along every axis, or constant along all but the first.
FormFunction parabolas(bool first_alone = false)
{
    return [first_alone](std::span<const Real> x, std::span<Scalar> v) {
        for (std::size_t c = 0; c < v.size(); ++c) {
            v[c] = 1;
            for (std::size_t a = 0; a < (first_alone ? 1 : x.size()); ++a)
                v[c] *= 1 + (0.3 + 0.2 * Real(c)) * x[a] - (0.7 - 0.1 * Real(a + c)) * x[a] * x[a];
        }
    };
}

// The difference of the data of two forms of a space and the size of the second's, in the 2-norm.
std::pair<Real, Real> exterior_difference(const Form& a, const Form& b)
{
    const auto norm = [](const Form& f) { return std::sqrt(std::max<Real>(0, PetscRealPart(f.data_dot(f)))); };
    Form d = a.copy();
    d.add_data(-1, b);
    return {norm(d), norm(b)};
}

void check_contract(const ComposedPtr& A, const std::string& what)
{
    const Form zero = A->domain()->zeros();
    test::check_linear_contract(A->jacobian(zero), what);
}

Form lie(const Form& X, const Form& alpha, std::shared_ptr<const InteriorScheme> s, const LieOptions& o)
{
    return (*LieDerivative::create(X, alpha.space_ptr(), std::move(s), o))(alpha);
}

} // namespace

TEST(ClosedWalls, ContinuesParabolasExactly)
{
    for (const Grid& g : grids())
        for (const GridMapping& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            const auto M = manifold(g, 3, m);
            const auto walls = ClosedWalls::create(M);
            for (int k = 0; k <= g.n; ++k) {
                SCOPED_TRACE(describe(g) + " k " + std::to_string(k));
                const auto V = M->space(k, Orientation::Twisted);
                Form alpha = V->from_function(parabolas(g.channel), kind_of(g.n, k), Quadrature{4}), want = alpha.copy();
                want.set_exterior_values(parabolas(g.channel), kind_of(g.n, k), Quadrature{4});
                const Form y = (*walls->continuation(V))(alpha);
                const auto [off, size] = exterior_difference(y, want);
                EXPECT_LT(off, 1e-11 * size);
                EXPECT_EQ(minus(y, alpha).norm_max(), 0);
            }
        }
}

TEST(ClosedWalls, KeepTheDataOfOpenWalls)
{
    for (const Grid& g : grids()) {
        const auto M = manifold(g);
        for (int k = 0; k <= g.n; ++k) {
            SCOPED_TRACE(describe(g) + " k " + std::to_string(k));
            const auto V = M->space(k, Orientation::Twisted);
            Form alpha = test::random_form(V);
            alpha.set_exterior_values(parabolas(), kind_of(g.n, k), Quadrature{2});
            const auto none = ClosedWalls::create(M, [](int, int, std::span<const Real>) { return false; });
            const auto [kept, size] = exterior_difference((*none->continuation(V))(alpha), alpha);
            EXPECT_EQ(kept, 0);
            // One wall alone closed: the values beyond the others stay, so the two halves make up the whole.
            const auto side = [&](int s) { return ClosedWalls::create(M, [s](int a, int b, std::span<const Real>) { return a == 0 && b == s; }); };
            const auto axis = ClosedWalls::create(M, [](int a, int, std::span<const Real>) { return a == 0; });
            Form twice = (*side(0)->continuation(V))((*side(1)->continuation(V))(alpha));
            const auto [off, ignored] = exterior_difference(twice, (*axis->continuation(V))(alpha));
            EXPECT_LT(off, 1e-12 * size);
            EXPECT_GT(exterior_difference(twice, alpha).first, 1e-3 * size);
        }
    }
}

TEST(ClosedWalls, ContinuationKeepsTheContract)
{
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformDual, false}, Grid{2, AxisLayout::UniformPrimal, true}})
        for (const GridMapping& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            const auto M = manifold(g, 3, m);
            const auto walls = ClosedWalls::create(M, [](int a, int s, std::span<const Real> x) { return a == 0 || s == 1 || x[0] < 0.5; });
            for (int k = 0; k <= g.n; ++k)
                check_contract(walls->continuation(M->space(k, Orientation::Twisted)), describe(g) + " k " + std::to_string(k));
        }
    const auto M = manifold(mapped_grids()[2]);
    check_contract(ClosedWalls::create(M)->continuation(M->space(2, Orientation::Twisted), true), "volumes");
}

// Whatever the velocity at the wall and the data beyond it, no density passes.
TEST(ClosedWalls, NoDensityPassesThem)
{
    std::vector<Grid> gs = grids();
    for (const Grid& g : mapped_grids()) gs.push_back(g);
    for (const Grid& g : gs)
        for (int limit : {0, 1, 2, 3}) {
            // (The layouts of the vertices change the tables of the kernels only.)
            if (g.n == 3 ? g.channel || g.layout != AxisLayout::UniformPrimal : g.layout == AxisLayout::ShiftedDual) continue;
            SCOPED_TRACE(describe(g) + " limit " + std::to_string(limit));
            const Problem p = setup(g, true);
            ExtrusionOptions e;
            e.reconstruction = Reconstruction::WENO;
            e.geometric_carrier = g.mapped;
            if (limit == 1) e.bound = FaceBound::Positive;
            LieOptions o;
            if (limit == 2) o.mixing_ratio.carrier = &p.rho;
            Form dt = p.V->zeros();
            if (limit == 3) {
                o.flux_limiter = LimitedFlux::create(p.V);
                dt = o.flux_limiter->steps()->zeros();
                dt.fill(1e-2);
                o.time_step = &dt;
            }
            const auto s = ExtrusionScheme::create(e);
            const Form open = lie(p.X, p.alpha, s, o);
            o.closed_walls = ClosedWalls::create(p.V->manifold_ptr());
            const Form closed = lie(p.X, p.alpha, s, o);
            const Real size = closed.norm_max();
            const auto total = [](const Form& f) {
                PetscScalar v = 0;
                VecSum(f.global_vec(), &v);
                return std::abs(v);
            };
            EXPECT_LT(total(closed), 1e-11 * size);
            EXPECT_GT(total(open), 1e-4 * size);
            // The data beyond do not count, nor whether there are any.
            Form bare = p.alpha.copy();
            bare.clear_exterior_values();
            EXPECT_LT(minus(lie(p.X, bare, s, o), closed).norm_max(), 1e-12 * size);
        }
}

// The flux of a stream function that vanishes at the walls moves a uniform density nowhere, on mapped grids too.
TEST(ClosedWalls, UniformDensityStaysUniform)
{
    for (const Grid& g : {Grid{2, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformDual, false, true}, Grid{2, AxisLayout::UniformPrimal, true, true}}) {
        SCOPED_TRACE(describe(g));
        const auto M = manifold(g);
        const auto V = M->space(2, Orientation::Twisted), U = M->space(0, Orientation::Twisted);
        const Form X = (*ExteriorDerivative::create(U))(test::random_form(U));
        const Form volume = V->from_function(wave(1, 0), FieldKind::Components);
        LieOptions o;
        o.closed_walls = ClosedWalls::create(M);
        const auto s = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, true);
        EXPECT_LT(lie(X, volume, s, o).norm_max(), (g.mapped ? 1e-9 : 1e-12) * X.norm_max());
    }
}

// L_X of smooth forms along slip walls: second order on the cells they cut. With zeros beyond, it does not converge at all.
TEST(ClosedWalls, LieDerivativeConvergesOnCutCells)
{
    const auto u = [](Real y) { return 1 + y * y / 2; };
    const FormFunction flow = [u](std::span<const Real> x, std::span<Scalar> v) { v[0] = u(x[1]), v[1] = 0; };
    const Real w = 2 * std::numbers::pi_v<Real>;
    ExtrusionOptions e;
    e.reconstruction = Reconstruction::WENO5;
    e.velocity_order = 4;
    const auto smooth = ExtrusionScheme::create(e);
    for (int k : {0, 1, 2}) {
        const FieldKind kind = k == 1 ? FieldKind::OneForm : FieldKind::Components;
        // f and f dx + h dy, which u d/dx moves.
        const FormFunction form = [w, k](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 2 + std::sin(w * x[0] + 1) * std::cos(2 * x[1] + 0.3);
            if (k == 1) v[1] = std::cos(w * x[0]) * std::exp(x[1]);
        };
        const FormFunction moved = [w, k, u](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = u(x[1]) * w * std::cos(w * x[0] + 1) * std::cos(2 * x[1] + 0.3);
            if (k == 1)
                v[1] = -u(x[1]) * w * std::sin(w * x[0]) * std::exp(x[1]) +
                       x[1] * (2 + std::sin(w * x[0] + 1) * std::cos(2 * x[1] + 0.3));
        };
        Real last = 0, open = 0;
        for (PetscInt N : {16, 32}) {
            const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, false, false}, twisted_dual(), 4);
            const auto V = M->space(k, Orientation::Twisted), W = M->space(1, Orientation::Twisted);
            Form X = W->from_function(flow, FieldKind::NMinusOneForm, Quadrature{6});
            X.set_exterior_values(flow, FieldKind::NMinusOneForm, Quadrature{6});
            Form alpha = V->from_function(form, kind, Quadrature{6});
            const Form want = V->from_function(moved, kind, Quadrature{6});
            // Errors of components, up to the factor 2 of the cells cut in half.
            const auto error = [&](const LieOptions& o) {
                return minus(lie(X, alpha, smooth, o), want).norm_max() * std::pow(Real(N), k);
            };
            LieOptions o;
            o.closed_walls = ClosedWalls::create(M);
            const Real now = error(o);
            if (N > 16) EXPECT_GT(std::log2(last / now), 1.9) << "k " << k << ": " << last << ", " << now;
            last = now;
            alpha.set_exterior_values([](std::span<const Real>, std::span<Scalar> v) { std::ranges::fill(v, 0); }, kind);
            open = error({});
        }
        if (k == 1) EXPECT_GT(open, 30 * last);
    }
}

namespace {

void check_lie_contract(const Grid& g, Reconstruction r)
{
    const auto M = manifold(g, 4);
    for (int k = 0; k <= g.n; ++k) {
        const auto V = M->space(k, Orientation::Twisted);
        Form alpha = shifted(test::random_form(V), 1, 0.3);
        alpha.set_exterior_values(parabolas(), kind_of(g.n, k));
        const Form X = test::random_form(M->space(g.n - 1, Orientation::Twisted));
        LieOptions o;
        o.closed_walls = ClosedWalls::create(M, [](int a, int s, std::span<const Real>) { return a == 0 || s == 0; });
        const auto L = LieDerivative::create(X, V, scheme(r), o);
        const std::string what = describe(g) + " k " + std::to_string(k);
        if (r == Reconstruction::Centered) {
            test::check_linear_contract(L->jacobian(alpha), what);
            test::check_linear_contract(L->approximate_jacobian(alpha), what + " approximate");
        } else {
            test::ContractOptions c;
            c.taylor_step = 1e-4; // the weights have kinks, which the random data are close to
            test::check_nonlinear_contract(*L, alpha, what, c);
        }
    }
}

} // namespace

TEST(ClosedWalls, LieDerivativesKeepTheContract)
{
    check_lie_contract({1, AxisLayout::UniformPrimal, false}, Reconstruction::WENO);
    check_lie_contract({2, AxisLayout::UniformDual, false}, Reconstruction::WENO);
}

TEST(ClosedWalls, MappedLieDerivativesKeepTheContract)
{
    check_lie_contract({2, AxisLayout::UniformPrimal, false, true}, Reconstruction::WENO);
}

TEST(ClosedWalls, CenteredLieDerivativesKeepTheContract)
{
    check_lie_contract({2, AxisLayout::UniformDual, false}, Reconstruction::Centered);
}

// Also in the vector field, of degree 1 in it while no wind turns.
TEST(ClosedWalls, LimitedLieDerivativesKeepTheContract)
{
    for (bool step : {false, true}) {
        const Problem p = setup({2, AxisLayout::UniformPrimal, false, true}, true);
        LieOptions o;
        o.closed_walls = ClosedWalls::create(p.V->manifold_ptr());
        Form dt = p.V->zeros();
        if (step) {
            o.flux_limiter = LimitedFlux::create(p.V);
            dt = o.flux_limiter->steps()->zeros();
            dt.fill(1e-2);
            o.time_step = &dt;
        } else {
            o.mixing_ratio.carrier = &p.rho;
        }
        const auto L = LieDerivative::create(p.X, p.V, scheme(Reconstruction::WENO), o);
        test::check_nonlinear_contract(*L, p.alpha, step ? "limited in the step" : "mixing ratio");
        const auto J = L->vector_field_jacobian(p.alpha);
        test::check_linear_contract(J, "vector field Jacobian");
        if (!step) EXPECT_LT(minus((*J)(p.X), (*L)(p.alpha)).norm_max(), 1e-10 * (*L)(p.alpha).norm_max());
    }
}

TEST(ClosedWalls, Errors)
{
    const auto torus = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, twisted_dual(), 3);
    EXPECT_THROW((void)ClosedWalls::create(torus), TypeError);
    EXPECT_THROW((void)ClosedWalls::create(nullptr), TypeError);
    const Grid g{2, AxisLayout::UniformPrimal, true};
    const auto M = manifold(g), other = manifold(g);
    const auto walls = ClosedWalls::create(M);
    const auto V = M->space(2, Orientation::Twisted);
    EXPECT_EQ(walls->axes(), std::vector<int>{0});
    EXPECT_THROW((void)walls->continuation(other->space(2, Orientation::Twisted)), TypeError);
    EXPECT_THROW((void)walls->marks(V, 1), TypeError);
    const Form X = test::random_form(M->space(1, Orientation::Twisted)), ref = test::random_form(V);
    LieOptions o;
    o.closed_walls = walls;
    o.reference.form = &ref;
    EXPECT_THROW((void)LieDerivative::create(X, V, scheme(Reconstruction::WENO), o), TypeError);
    o.reference = {};
    const auto thin = manifold(g, 1);
    o.closed_walls = ClosedWalls::create(thin);
    const Form Y = test::random_form(thin->space(1, Orientation::Twisted));
    EXPECT_THROW((void)LieDerivative::create(Y, thin->space(2, Orientation::Twisted), scheme(Reconstruction::Upwind), o), TypeError);
}
