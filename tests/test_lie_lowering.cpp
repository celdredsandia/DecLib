// frozen_apply() of LieDerivative::vector_field_jacobian() and of composites of frozen interior products (d P K,
// sums, scalings, transposes and pairing adjoints): the lowered graphs compute the operator's values and are
// differentiable in the held form and vector field (Taylor, adjoint and second-derivative checks), with the
// velocity-gradient fiber term as a bilinear contraction node. Operators that cannot be lowered stay frozen.
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

using Q = DerivativeQuality;
using Coefficients = std::vector<std::pair<Form*, Expr>>;

std::shared_ptr<const ExtrusionScheme> scheme(const std::string& spec)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    return ExtrusionScheme::create(o);
}

bool sharp(const std::string& spec) { return spec.rfind("teno", 0) == 0; }

// Velocities away from zero: the upwind side does not change under small steps.
Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.25);
    VecShift(x.global_vec(), 1);
    return x;
}

// Smooth values plus small noise: the active branches of the piecewise-smooth rules do not change under small
// steps.
Form smooth_form(const SpacePtr& V)
{
    Form a = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 1;
        for (std::size_t q = 0; q < x.size(); ++q)
            s += 0.6 * std::sin(2 * test::pi * (x[q] + 0.13 * q)) + 0.3 * std::cos(6 * test::pi * x[q]);
        for (auto& c : v) c = s;
    });
    Form r = test::random_form(V);
    a.axpy(0.05, r);
    return a;
}

Real rel(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1e-300, b.norm_max()); }

// Taylor remainders |G(x + h v) - G(x) - h DG(x) v| for h = h0 2^-i.
std::vector<Real> taylor(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, Real h0, Linearization kind)
{
    MultiForm g0(G.ranges()), dv(G.ranges());
    G.apply(x, g0);
    G.apply_jacobian(x, v, dv, kind);
    std::vector<Real> r;
    for (int i = 0; i < 6; ++i) {
        const Real h = h0 * std::ldexp(1.0, -i);
        MultiForm p = x.copy();
        p.axpy(h, v);
        MultiForm g(G.ranges());
        G.apply(p, g);
        g.axpy(-1, g0);
        g.axpy(-h, dv);
        r.push_back(g.norm_max());
    }
    return r;
}

// Covector-valued n-forms (momentum densities).
SpacePtr momentum_space(const std::shared_ptr<const DiscreteManifold>& M)
{
    const int n = M->dimension();
    return M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
}

// A form space with the space of its vector field and the options of its Lie derivative.
struct Case {
    std::string what;
    SpacePtr space, XS;
    LieOptions options;
};

std::vector<Case> cases(const std::shared_ptr<const DiscreteManifold>& M)
{
    const int n = M->dimension();
    const auto V = momentum_space(M);
    const auto U = V->dual_space();
    const auto F = M->space(n - 1, Orientation::Twisted);
    LieOptions adjoint;
    adjoint.fiber = LieFiber::Adjoint;
    std::vector<Case> c;
    c.push_back({"density, velocity", M->space(n, Orientation::Twisted), U, {}});
    c.push_back({"density, flux", M->space(n, Orientation::Twisted), F, {}});
    c.push_back({"0-form, velocity", M->space(0, Orientation::Straight), U, {}});
    if (n >= 2) c.push_back({"1-form, velocity", M->space(1, Orientation::Straight), U, {}});
    c.push_back({"momentum, gradient fiber", V, U, {}});
    c.push_back({"momentum, adjoint fiber", V, U, adjoint});
    c.push_back({"vector 0-form, gradient fiber", M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)}),
                 U, {}});
    return c;
}

// Periodic grids with both mappings, bounded grids with the twisted one (forms on the primal complex: no cut
// cells for the densities); forms on cut cells are skipped (vector_field_jacobian() refuses them).
struct Grid {
    std::shared_ptr<const DiscreteManifold> M;
    std::string where;
    bool periodic;
};

std::vector<Grid> grids(int nmax, int width)
{
    std::vector<Grid> out;
    for (int n = 1; n <= nmax; ++n)
        for (bool periodic : {true, false})
            for (const auto& [mapping, name] : {std::pair{GridMapping::straight_on_primal(), "straight_on_primal"},
                                                std::pair{GridMapping::twisted_on_primal(), "twisted_on_primal"}}) {
                if (!periodic && name == std::string("straight_on_primal")) continue;
                out.push_back({test::make_manifold(n, n == 1 ? 16 : (n == 2 ? 8 : 6), periodic, mapping, 1,
                                                   PETSC_COMM_WORLD, width),
                               std::to_string(n) + "D " + (periodic ? "periodic " : "bounded ") + name, periodic});
            }
    return out;
}

bool cut_cells(const FormSpace& V) { return V.cells().complex == Complex::Dual; }

// The lowered graph of frozen_apply() of T (held at (Xc, ac)), of its transpose and of its pairing adjoint, in
// the arguments (X, alpha, w, y, z), and the checks: values against T at the point, derivative quality, Taylor,
// adjoint and (unless `sharp_switch`) second derivatives with the derivative of the active branch.
void check_lowered(const OpPtr& T, Form& Xc, Form& ac, const Coefficients& extra, std::pair<Form, Form> at, bool sharp_switch,
                   Q quality, const std::string& what)
{
    SCOPED_TRACE(what);
    const Expr X = Expr::argument(Xc.space_ptr(), "X"), a = Expr::argument(ac.space_ptr(), "alpha");
    const Expr w = Expr::argument(T->domain(), "w"), y = Expr::argument(T->range(), "y");
    const OpPtr Td = T->pairing_adjoint();
    const Expr z = Expr::argument(Td->domain(), "z");
    Coefficients coef = {{&Xc, X}, {&ac, a}};
    for (const auto& e : extra) coef.push_back(e);
    const Expr eT = frozen_apply(T, coef, w), eTt = frozen_apply(transpose(T), coef, y),
               eTd = frozen_apply(Td, coef, z);
    const auto G = ComposedOperator::create({eT, eTt, eTd}, {X, a, w, y, z}, "lowered");
    EXPECT_EQ(G->derivative_quality(1), quality) << to_string(G->derivative_quality(1));
    // The values: the operator at the point.
    MultiForm x(G->domains());
    x[0] = std::move(at.first);
    x[1] = std::move(at.second);
    x[2] = test::random_form(T->domain());
    x[3] = test::random_form(T->range());
    x[4] = test::random_form(Td->domain());
    MultiForm out(G->ranges());
    G->apply(x, out);
    VecCopy(x[0].global_vec(), Xc.global_vec());
    VecCopy(x[1].global_vec(), ac.global_vec());
    Form ty = T->domain()->zeros();
    T->apply_transpose(x[3], ty);
    EXPECT_LT(rel(out[0], (*T)(x[2])), 1e-12) << "value";
    EXPECT_LT(rel(out[1], ty), 1e-12) << "transpose";
    EXPECT_LT(rel(out[2], (*Td)(x[4])), 1e-12) << "pairing adjoint";
    // Derivatives in every argument.
    MultiForm v(G->domains()), u(G->domains()), wt(G->ranges());
    for (int j = 0; j < 5; ++j) {
        v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
        u[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
    }
    for (int j = 0; j < 3; ++j) wt[static_cast<std::size_t>(j)] = test::random_form(G->range(j));
    const Linearization kind = quality == Q::Exact ? Linearization::Exact : Linearization::Piecewise;
    const Real h0 = sharp_switch ? 1e-7 : 1e-4;
    test::detail::expect_quadratic(taylor(*G, x, v, h0, kind), 1e-11 * std::max<Real>(1, x.norm_max()), "Taylor");
    EXPECT_LT(check_adjoint(*G, x, v, wt, kind), 1e-12) << "adjoint";
    if (sharp_switch) return;
    const auto c = check_second_derivative(*G, x, v, u, wt, 1e-4, 6, kind);
    test::detail::expect_quadratic(c.remainders, 1e-10, "second derivative");
    EXPECT_LT(c.symmetry, 1e-11) << "second-derivative symmetry";
}

std::pair<Form, Form> point(const SpacePtr& XS, const SpacePtr& V) { return {positive_form(XS), smooth_form(V)}; }

} // namespace

TEST(LieLowering, VectorFieldJacobianLowersInEveryCase)
{
    // Every form space and fiber, on periodic and bounded grids in 1D and 2D: the sign switch gives piecewise
    // derivatives (upwind side frozen, weights differentiated), the centered reconstruction exact ones.
    for (const char* spec : {"centered", "upwind", "weno:5:jiang_shu:eps=1e-2", "teno:5:eps=1e-6"})
        for (const auto& g : grids(2, 4))
            for (const auto& c : cases(g.M)) {
                if (!g.periodic && cut_cells(*c.space)) continue;
                Form Xc = c.XS->zeros(), ac = c.space->zeros();
                const auto L = LieDerivative::create(Xc, c.space, scheme(spec), c.options);
                const OpPtr T = L->vector_field_jacobian(ac);
                const Q want = std::string(spec) == "centered" ? Q::Exact : Q::Piecewise;
                check_lowered(T, Xc, ac, {}, point(c.XS, c.space), sharp(spec), want,
                              g.where + " " + c.what + " " + spec);
            }
}

TEST(LieLowering, VectorFieldJacobianIn3D)
{
    for (const auto& g : grids(3, 3)) {
        if (g.M->dimension() != 3) continue;
        for (const auto& c : cases(g.M)) {
            if (!g.periodic && cut_cells(*c.space)) continue;
            Form Xc = c.XS->zeros(), ac = c.space->zeros();
            const auto L = LieDerivative::create(Xc, c.space, scheme("upwind"), c.options);
            check_lowered(L->vector_field_jacobian(ac), Xc, ac, {}, point(c.XS, c.space), false, Q::Piecewise,
                          g.where + " " + c.what);
        }
    }
}

TEST(LieLowering, ClosedTransportAndItsSums)
{
    // The composites a Lie-Poisson bracket builds on a bounded grid: d P K with the boundary projection P onto
    // the inside faces, the fiber terms A - d K + d P K, and the skew Kc - Kc^dagger.
    for (const auto& g : grids(2, 4)) {
        if (g.periodic) continue;
        const auto V = momentum_space(g.M);
        const auto U = V->dual_space();
        for (const char* spec : {"upwind", "weno:5:jiang_shu:eps=1e-2"}) {
            Form Xc = U->zeros(), ac = V->zeros();
            const auto ik = InteriorProduct::create(U, V, scheme(spec));
            const OpPtr K = ik->approximate_jacobian_left(Xc, ac);
            const OpPtr P = boundary_projection(ik->range(), {BoundaryRegion::all()});
            const OpPtr d = CovariantExteriorDerivative::create(ik->range());
            const OpPtr Kc = d * P * K;
            check_lowered(Kc, Xc, ac, {}, point(U, V), false, Q::Piecewise, g.where + " d P K " + spec);
            check_lowered(Kc - Kc->pairing_adjoint(), Xc, ac, {}, point(U, V), false, Q::Piecewise,
                          g.where + " skew " + spec);
            const auto L = LieDerivative::create(Xc, V, scheme(spec));
            const OpPtr A = L->vector_field_jacobian(ac) - d * K + Kc;
            check_lowered(A, Xc, ac, {}, point(U, V), false, Q::Piecewise, g.where + " gradient fiber " + spec);
            check_lowered(0.5 * (A - A->pairing_adjoint()), Xc, ac, {}, point(U, V), false, Q::Piecewise,
                          g.where + " skew part " + spec);
        }
    }
}

TEST(LieLowering, MixingRatioCarrierIsAnInput)
{
    // A tracer density with a mixing ratio: the carrier is a coefficient of its own.
    for (const auto& g : grids(2, 4)) {
        const int n = g.M->dimension();
        const auto R = g.M->space(n, Orientation::Twisted);
        if (!g.periodic && cut_cells(*R)) continue;
        const auto U = momentum_space(g.M)->dual_space();
        Form Xc = U->zeros(), ac = R->zeros(), rc = R->zeros();
        LieOptions o;
        o.mixing_ratio = MixingRatio{&rc};
        const auto L = LieDerivative::create(Xc, R, scheme("weno:5:jiang_shu:eps=1e-2"), o);
        const OpPtr T = L->vector_field_jacobian(ac);
        const Expr r = Expr::argument(R, "rho");
        // The carrier comes last: point() fills (X, alpha); rho is set here.
        const Expr X = Expr::argument(U, "X"), a = Expr::argument(R, "alpha"), w = Expr::argument(U, "w");
        const Coefficients coef = {{&Xc, X}, {&ac, a}, {&rc, r}};
        const auto G = ComposedOperator::create({frozen_apply(T, coef, w)}, {X, a, r, w}, "tracer");
        EXPECT_EQ(G->derivative_quality(1), Q::Piecewise) << g.where;
        MultiForm x(G->domains());
        x[0] = positive_form(U);
        x[2] = positive_form(R);
        x[1] = smooth_form(R);
        VecPointwiseMult(x[1].global_vec(), x[1].global_vec(), x[2].global_vec());
        x[3] = test::random_form(U);
        MultiForm out(G->ranges());
        G->apply(x, out);
        VecCopy(x[0].global_vec(), Xc.global_vec());
        VecCopy(x[1].global_vec(), ac.global_vec());
        VecCopy(x[2].global_vec(), rc.global_vec());
        EXPECT_LT(rel(out[0], (*T)(x[3])), 1e-12) << g.where;
        MultiForm v(G->domains()), wt(G->ranges());
        for (int j = 0; j < 4; ++j) v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
        wt[0] = test::random_form(G->range(0));
        test::detail::expect_quadratic(taylor(*G, x, v, 1e-5, Linearization::Piecewise),
                                       1e-11 * std::max<Real>(1, x.norm_max()), "Taylor");
        EXPECT_LT(check_adjoint(*G, x, v, wt, Linearization::Piecewise), 1e-12) << g.where;
    }
}

TEST(LieLowering, OperatorsThatCannotBeLoweredStayFrozen)
{
    // Without the form's expression the operator is a frozen node: the same values, approximate derivatives
    // (Picard in the coefficients).
    const auto g = grids(2, 4).front();
    const auto V = momentum_space(g.M);
    const auto U = V->dual_space();
    Form Xc = positive_form(U), ac = smooth_form(V);
    const OpPtr T = LieDerivative::create(Xc, V, scheme("upwind"))->vector_field_jacobian(ac);
    const Expr X = Expr::argument(U, "X"), w = Expr::argument(U, "w");
    const auto G = ComposedOperator::create({frozen_apply(T, {{&Xc, X}}, w)}, {X, w}, "frozen");
    EXPECT_EQ(G->derivative_quality(1), Q::Approximate);
    MultiForm x(G->domains());
    x[0] = Xc.copy();
    x[1] = test::random_form(U);
    MultiForm out(G->ranges());
    G->apply(x, out);
    EXPECT_LT(rel(out[0], (*T)(x[1])), 1e-12);
}
