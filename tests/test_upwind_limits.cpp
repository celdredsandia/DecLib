// The limits of the upwind reconstruction above velocity order 2. Its face
// values lie in the bounds of a FaceBound or a MixingRatio by themselves; the
// fourth-order product correction that is added to them does not, and is
// clipped. Where no correction exists the scheme stays linear in the form.
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/derived.hpp"
#include "declib/operators/pairing.hpp"

using namespace declib;

namespace {

using St = ExtrusionStencil;

std::shared_ptr<const ExtrusionScheme> upwind(FaceBound bound, int velocity_order = 4, St st = St::Pencil,
                                              UpwindSwitch sw = UpwindSwitch::Sign)
{
    ExtrusionOptions o;
    o.reconstruction = Reconstruction::Upwind;
    o.bound = bound;
    o.velocity_order = velocity_order;
    o.stencil = st;
    o.upwind_switch = sw;
    o.switch_width = 0.3;
    return ExtrusionScheme::create(o);
}

struct Grid {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr XS, V;
    Grid(int n, PetscInt N, bool periodic, GridMapping m = GridMapping::twisted_on_primal(), int width = 4)
        : M(test::make_manifold(n, N, periodic, m, 1, PETSC_COMM_WORLD, width)), XS(M->space(n - 1, Orientation::Twisted)),
          V(M->space(n, Orientation::Twisted))
    {
    }
    // Fluxes of both signs without smoothness; densities in [lo, hi], without exterior values (nothing flows in).
    Form flux() const { return test::random_form(XS); }
    // Cells at lo or at hi, at random: next to an empty cell the correction has nothing to take from.
    Form patches(Real lo, Real hi) const
    {
        Form a = test::random_form(V);
        PetscInt size;
        PetscScalar* v;
        VecGetLocalSize(a.global_vec(), &size);
        VecGetArray(a.global_vec(), &v);
        for (PetscInt i = 0; i < size; ++i) v[i] = PetscRealPart(v[i]) > 0 ? hi : lo;
        VecRestoreArray(a.global_vec(), &v);
        VecPointwiseMult(a.global_vec(), a.global_vec(), pointwise::cell_measures(V).global_vec());
        return a;
    }
    Form density(Real lo, Real hi) const
    {
        Form a = test::random_form(V);
        a.scale((hi - lo) / 2);
        VecShift(a.global_vec(), (hi + lo) / 2);
        VecPointwiseMult(a.global_vec(), a.global_vec(), pointwise::cell_measures(V).global_vec());
        return a;
    }
};

Real smallest(const Form& a)
{
    PetscReal m;
    VecMin(a.global_vec(), nullptr, &m);
    return m;
}

// The largest dt with dt sum_{f out} |X_f| <= |c| in every cell.
Real courant_step(const Form& X, const Form& measures)
{
    const Form div = [&] {
        Form out = measures.copy();
        Mat D = ExteriorDerivative::create(X.space_ptr())->assemble(MATAIJ);
        MatDiagonalScale(D, nullptr, X.global_vec());
        PetscInt r0, r1;
        MatGetOwnershipRange(D, &r0, &r1);
        PetscScalar* v;
        VecGetArray(out.global_vec(), &v);
        for (PetscInt r = r0; r < r1; ++r) {
            PetscInt nc;
            const PetscScalar* a;
            MatGetRow(D, r, &nc, nullptr, &a);
            Real sum = 0;
            for (PetscInt c = 0; c < nc; ++c) sum += std::max<Real>(0, PetscRealPart(a[c]));
            v[r - r0] = sum / PetscRealPart(v[r - r0]);
            MatRestoreRow(D, r, &nc, nullptr, &a);
        }
        VecRestoreArray(out.global_vec(), &v);
        MatDestroy(&D);
        return out;
    }();
    return 1 / div.norm_max();
}

// |D - (F(z + h v) - F(z - h v)) / 2h| for the derivative D along v.
Real difference_error(const ComposedOperator& F, const Form& z, const Form& v, const Form& D, Real h = 1e-7)
{
    Form hi = z.copy(), lo = z.copy();
    hi.axpy(h, v);
    lo.axpy(-h, v);
    Form d = F(hi);
    d.axpy(-1, F(lo));
    d.scale(1 / (2 * h));
    return test::diff_max(d, D);
}

} // namespace

TEST(UpwindLimits, PositiveDensitiesStayPositive)
{
    // One forward Euler step at kappa C = 1 from densities down to zero, with pencils and blocks, walls, cells cut by
    // walls and both complexes. Without the bound the correction makes some negative.
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (const auto& m : {GridMapping::twisted_on_primal(), GridMapping::straight_on_primal()})
                for (St st : {St::Pencil, St::Block})
                    for (int vo : {4, 6}) {
                        const Grid g(n, n == 2 ? 16 : 8, periodic, m);
                        const bool cut = !periodic && g.V->cells().complex == Complex::Dual;
                        if (st == St::Block && (cut || n == 3)) continue; // (blocks need cells that no wall cuts)
                        const Form X = g.flux(), a = g.patches(0, 2);
                        const Real dt = 0.5 * courant_step(X, pointwise::cell_measures(g.V));
                        const auto step = [&](FaceBound b) {
                            Form y = (*LieDerivative::create(X, g.V, upwind(b, vo, st)))(a);
                            y.scale(-dt).axpy(1, a);
                            return smallest(y);
                        };
                        const std::string what = std::to_string(n) + "D " + test::mapping_name(m) + (periodic ? " periodic " : " walls ") +
                                                 upwind(FaceBound::Positive, vo, st)->name();
                        const Real scale = a.norm_max();
                        EXPECT_GE(step(FaceBound::Positive), -1e-14 * scale) << what;
                        EXPECT_GE(step(FaceBound::Monotone), -1e-14 * scale) << what;
                        EXPECT_LT(step(FaceBound::None), -1e-4 * scale) << what;
                    }
}

TEST(UpwindLimits, ResolvedDensitiesAreNotClipped)
{
    // The bound leaves the correction alone where it is small against the density, and there is none to clip at velocity
    // order 2, in 1D and for 1-forms: the scheme is then linear in the form, as without a bound.
    const Grid g(2, 24, true);
    const Form X = test::from_components(g.XS, test::flux_of(test::smooth_velocity(), 2), {4});
    const Form a = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 2 + std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]);
    }, {4});
    for (int vo : {4, 6}) {
        const auto free = InteriorProduct::create(g.XS, g.V, upwind(FaceBound::None, 4));
        const auto bounded = InteriorProduct::create(g.XS, g.V, upwind(FaceBound::Positive, vo));
        EXPECT_TRUE(free->is_linear_in_right());
        EXPECT_FALSE(bounded->is_linear_in_right());
        EXPECT_FALSE(bounded->has_exact_jacobian_right());
        EXPECT_TRUE(bounded->has_piecewise_jacobian_right());
        EXPECT_THROW((void)bounded->fix_left(X), TypeError);
        if (vo == 4) EXPECT_LT(test::diff_max((*free)(X, a), (*bounded)(X, a)), 1e-14 * a.norm_max());
        const auto ratio = InteriorProduct::create(g.XS, g.V, upwind(FaceBound::None, vo), MixingRatio::volume());
        EXPECT_FALSE(ratio->is_linear_in_right());
    }
    EXPECT_FALSE(upwind(FaceBound::Positive)->is_linear_in_form());
    EXPECT_TRUE(upwind(FaceBound::None)->is_linear_in_form());
    EXPECT_TRUE(upwind(FaceBound::Positive, 2)->is_linear_in_form());
    EXPECT_THROW((void)lie_derivative(X, g.V, upwind(FaceBound::Positive)), TypeError);
    EXPECT_TRUE(InteriorProduct::create(g.XS, g.V, upwind(FaceBound::Positive, 2))->is_linear_in_right());
    EXPECT_TRUE(InteriorProduct::create(g.XS, g.V, upwind(FaceBound::None, 2), MixingRatio::volume())->is_linear_in_right());
    EXPECT_TRUE(InteriorProduct::create(g.XS, g.M->space(1, Orientation::Twisted), upwind(FaceBound::Positive))->is_linear_in_right());
    const Grid line(1, 16, true);
    const auto one = InteriorProduct::create(line.XS, line.V, upwind(FaceBound::Positive));
    EXPECT_TRUE(one->is_linear_in_right());
    EXPECT_TRUE(one->has_exact_jacobian_right());
}

namespace {

// The operator contract of Lie derivatives with every limit, in n dimensions.
void check_lie_derivatives(int n)
{
    for (bool periodic : {true, false}) {
        const Grid g(n, n == 3 ? 6 : n == 2 ? 10 : 16, periodic, GridMapping::twisted_on_primal(), 3);
        const Form X = g.flux(), a = g.density(0.05, 2), rho = g.density(0.3, 2);
        for (St st : {St::Pencil, St::Block}) {
            if (st == St::Block && (n != 2 || !periodic)) continue;
            const std::string what = std::to_string(n) + (periodic ? "D periodic " : "D walls ");
            for (FaceBound b : {FaceBound::Positive, FaceBound::Monotone}) {
                const auto L = LieDerivative::create(X, g.V, upwind(b, 4, st));
                EXPECT_TRUE(L->has_piecewise_jacobian()) << what;
                EXPECT_EQ(L->has_exact_jacobian(), n == 1) << what;
                test::check_nonlinear_contract(*L, a, what + L->name());
            }
            for (bool stored : {false, true}) {
                LieOptions lo;
                lo.mixing_ratio = stored ? MixingRatio{&rho} : MixingRatio::volume();
                const auto L = LieDerivative::create(X, g.V, upwind(stored ? FaceBound::Positive : FaceBound::None, 4, st), lo);
                EXPECT_TRUE(L->has_piecewise_jacobian()) << what;
                test::check_nonlinear_contract(*L, a, what + L->name());
            }
        }
    }
}

} // namespace

TEST(UpwindLimits, LieDerivativesKeepTheContract1D) { check_lie_derivatives(1); }
TEST(UpwindLimits, LieDerivativesKeepTheContract2D) { check_lie_derivatives(2); }
TEST(UpwindLimits, LieDerivativesKeepTheContract3D) { check_lie_derivatives(3); }

TEST(UpwindLimits, DerivativesAreThoseOfTheActiveBranch)
{
    // Against central differences at rough data, where the limits act: in the vector field, the form and a stored
    // carrier, and the transposes against them.
    for (bool periodic : {true, false}) {
        const Grid g(2, 10, periodic);
        const Form X = g.flux(), a = g.density(0.05, 2), rho = g.density(0.3, 2);
        const Form dX = test::random_form(g.XS), da = test::random_form(g.V), dr = test::random_form(g.V);
        struct Case {
            std::shared_ptr<const ExtrusionScheme> s;
            int carrier; // 0 none, 1 the volume, 2 rho
        };
        std::vector<Case> cases = {{upwind(FaceBound::Positive), 0},
                                   {upwind(FaceBound::Monotone, 6), 0},
                                   {upwind(FaceBound::Positive, 4, St::Pencil, UpwindSwitch::Tanh), 0},
                                   {upwind(FaceBound::None), 1},
                                   {upwind(FaceBound::Positive), 2}};
        if (periodic) {
            cases.push_back({upwind(FaceBound::Positive, 4, St::Block), 0});
            cases.push_back({upwind(FaceBound::None, 4, St::Block), 1});
        }
        for (const Case& c : cases) {
            const auto ik = InteriorProduct::create(g.XS, g.V, c.s, c.carrier == 2 ? MixingRatio{&rho} : c.carrier ? MixingRatio::volume() : MixingRatio{});
            const std::string what = (periodic ? "periodic " : "walls ") + ik->name();
            const auto free = InteriorProduct::create(g.XS, g.V, upwind(FaceBound::None, 4, c.s->options().stencil, c.s->options().upwind_switch));
            EXPECT_GT(test::diff_max((*ik)(X, a), (*free)(X, a)), 1e-3 * (*free)(X, a).norm_max()) << what << ": nothing clipped";
            const Expr x = Expr::argument(g.XS, "X"), e = Expr::argument(g.V, "a");
            const auto check = [&](const Expr& value, const Expr& of, const Form& z, const Form& v, const char* in) {
                const auto F = ComposedOperator::create(value, {of});
                const OpPtr J = F->jacobian(z, Linearization::Piecewise);
                const Form D = (*J)(v), w = test::random_form(ik->range());
                EXPECT_LT(difference_error(*F, z, v, D), 2e-6 * D.norm_max()) << what << " in " << in;
                Form t = z.space_ptr()->zeros();
                J->apply_transpose(w, t);
                const Real left = PetscRealPart(test::dot(w, D)), right = PetscRealPart(test::dot(t, v));
                EXPECT_NEAR(left, right, 1e-11 * (std::abs(left) + w.norm2() * D.norm2())) << what << " in " << in;
            };
            check((*ik)(x, Expr::parameter(a, "a")), x, X, dX, "the vector field");
            check((*ik)(Expr::parameter(X, "X"), e), e, a, da, "the form");
            if (c.carrier == 2) {
                const Expr r = Expr::argument(g.V, "rho");
                check(ik->with_carrier(Expr::parameter(X, "X"), Expr::parameter(a, "a"), r), r, rho, dr, "the carrier");
            }
        }
    }
}

TEST(UpwindLimits, TheAdjointFiberDoesNoWork)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = test::make_manifold(n, n == 2 ? 10 : 6, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto V = M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
        const Form u = test::random_form(V->dual_space()), m = test::random_form(V);
        LieOptions o;
        o.fiber = LieFiber::Adjoint;
        const auto L = LieDerivative::create(u, V, upwind(FaceBound::Monotone), o);
        const Form Lm = (*L)(m);
        EXPECT_LT(std::abs((*TopologicalPairing::create(V))(Lm, u)), 1e-12 * Lm.norm2() * u.norm2()) << n << "D";
        test::check_nonlinear_contract(*L, m, std::to_string(n) + "D adjoint fiber");
    }
}
