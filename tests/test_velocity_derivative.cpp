// The complete derivative of the interior product in the vector field under a smooth upwind switch
// (InteriorProduct::exact_jacobian_left(): the derivative of the switch at every target of the product
// correction, matrix-free with its transpose), the derivative of the frozen extrusion node in the upwind side,
// and the TriskQ and MassFluxRatio graph nodes.
#include <cmath>
#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

using Q = DerivativeQuality;

std::shared_ptr<const ExtrusionScheme> scheme(const std::string& spec, UpwindSwitch sw, int velocity_order,
                                              ExtrusionStencil stencil = ExtrusionStencil::Pencil)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.upwind_switch = sw;
    o.switch_width = sw == UpwindSwitch::Sign ? 0 : 0.3;
    o.velocity_order = velocity_order;
    o.stencil = stencil;
    return ExtrusionScheme::create(o);
}

// A velocity that changes sign across the grid: the switch is between its two sides on many faces.
test::VectorField crossing_velocity()
{
    return [](std::span<const Real> x, Real* v) {
        for (std::size_t a = 0; a < x.size(); ++a)
            v[a] = 0.1 + 0.4 * std::sin(2 * test::pi * x[(a + 1) % x.size()] + 0.3 * a) * std::cos(2 * test::pi * x[a]);
    };
}

// Smooth data plus small noise.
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

// The Taylor remainders r_i = |f(h_i) - f(0) - h_i d| for h_i = 1e-3 4^-i fall by 16 per step where f is
// smooth along the line: the last three steps must be quadratic or at round-off.
void expect_taylor(const std::function<Form(Real)>& f, const Form& d, const std::string& what)
{
    const Form f0 = f(0);
    const Real floor = 1e-11 * std::max<Real>({1, f0.norm_max(), 1e-3 * d.norm_max()});
    std::vector<Real> r;
    for (int i = 0; i < 8; ++i) {
        const Real h = 1e-3 * std::ldexp(1.0, -2 * i);
        Form e = f(h);
        e.axpy(-1, f0);
        e.axpy(-h, d);
        r.push_back(e.norm_max());
    }
    int good = 0;
    for (std::size_t i = r.size() - 3; i < r.size(); ++i)
        if (r[i] < floor || r[i - 1] / r[i] > 12) ++good;
    std::string line;
    for (Real x : r) line += " " + std::to_string(x);
    EXPECT_EQ(good, 3) << what << ": remainders" << line;
}

struct Setup {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr XS, V;
    bool periodic;
    std::string where;
};

std::vector<Setup> setups(int nmin = 1, int nmax = 3)
{
    std::vector<Setup> out;
    for (int n = nmin; n <= nmax; ++n)
        for (bool periodic : {true, false})
            for (const auto& mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                Setup s;
                s.M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, mapping, 1, PETSC_COMM_WORLD, 4);
                s.XS = s.M->space(n - 1, Orientation::Twisted);
                s.V = s.M->space(n, Orientation::Twisted);
                s.periodic = periodic;
                s.where = std::to_string(n) + "D " + (periodic ? "periodic " : "bounded ") + test::mapping_name(mapping);
                out.push_back(std::move(s));
            }
    return out;
}

Form velocity(const Setup& S, bool exterior)
{
    const int n = S.M->dimension();
    Form X = S.XS->from_vector_field(test::vector_of(crossing_velocity(), n), FieldKind::NMinusOneForm, {6});
    Form r = test::random_form(S.XS);
    X.axpy(0.05, r);
    if (exterior) X.set_exterior_values(test::vector_of(crossing_velocity(), n), FieldKind::NMinusOneForm, {6});
    return X;
}

} // namespace

TEST(VelocityDerivative, ExactUnderSmoothSwitches)
{
    // i_X alpha is differentiable in X under a smooth switch: exact_jacobian_left() (the frozen derivative plus
    // the derivative of the switch at every target of the product correction) against Taylor remainders, its
    // transpose against its action and its assembled matrix against its action, at velocity orders 2, 4 and 6,
    // with and without exterior values of X.
    for (const auto& S : setups())
        for (UpwindSwitch sw : {UpwindSwitch::Tanh, UpwindSwitch::Algebraic})
            for (int vo : {2, 4, 6})
                for (const std::string spec : {"upwind", "weno:5:z:eps=0.01", "limited:mc"})
                    for (bool exterior : {false, true}) {
                        if (exterior && S.periodic) continue;
                        const std::string what = S.where + " " + spec + " switch " + (sw == UpwindSwitch::Tanh ? "tanh" : "algebraic") + " velocity order " +
                                                 std::to_string(vo) + (exterior ? " with exterior values" : "");
                        SCOPED_TRACE(what);
                        auto ip = InteriorProduct::create(S.XS, S.V, scheme(spec, sw, vo));
                        ASSERT_TRUE(ip->has_exact_jacobian_left());
                        EXPECT_EQ(ip->differentiability(0), Q::Exact);
                        const Form X = velocity(S, exterior), a = smooth_form(S.V);
                        const Form v = test::random_form(S.XS), w = test::random_form(ip->range());
                        const OpPtr J = ip->exact_jacobian_left(X, a);
                        const Form jv = (*J)(v);
                        expect_taylor(
                            [&](Real h) {
                                Form p = X.copy();
                                p.axpy(h, v);
                                Form y = ip->range()->zeros();
                                ip->apply(p, a, y);
                                return y;
                            },
                            jv, "derivative");
                        Form jt = S.XS->zeros();
                        J->apply_transpose(w, jt);
                        EXPECT_NEAR(test::dot(jv, w), test::dot(jt, v),
                                    1e-11 * std::max<Real>(1, jv.norm2() * w.norm2()))
                            << "transpose";
                        Mat A = J->assemble(MATAIJ);
                        Form am = ip->range()->zeros();
                        MatMult(A, v.global_vec(), am.global_vec());
                        MatDestroy(&A);
                        EXPECT_LT(test::diff_max(am, jv), 1e-11 * std::max<Real>(1, jv.norm_max())) << "assembly";
                    }
}

namespace {

// The first derivative of node N in input k at x: Taylor remainders, and its transpose against its action.
void check_node_input(const NaryOperator& N, const std::vector<const Form*>& x, int k, const OpPtr& J,
                      const std::string& what)
{
    SCOPED_TRACE(what + ", input " + std::to_string(k));
    const Form v = test::random_form(N.input(k)), w = test::random_form(N.range());
    const Form jv = (*J)(v);
    expect_taylor(
        [&](Real h) {
            Form p = x[static_cast<std::size_t>(k)]->copy();
            p.axpy(h, v);
            std::vector<const Form*> xs = x;
            xs[static_cast<std::size_t>(k)] = &p;
            Form y = N.range()->zeros();
            N.apply(xs, y);
            return y;
        },
        jv, "derivative");
    Form jt = N.input(k)->zeros();
    J->apply_transpose(w, jt);
    EXPECT_NEAR(test::dot(jv, w), test::dot(jt, v), 1e-11 * std::max<Real>(1, jv.norm2() * w.norm2())) << "transpose";
}

// The second derivative of N in inputs (k, t) against the first derivative in t along k, and its transpose.
void check_node_second(const NaryOperator& N, const std::vector<const Form*>& x, int k, int t, const std::string& what)
{
    SCOPED_TRACE(what + ", inputs " + std::to_string(k) + ", " + std::to_string(t));
    ASSERT_TRUE(N.has_second_derivative(k, t));
    const Form v = test::random_form(N.input(k)), u = test::random_form(N.input(t)), w = test::random_form(N.range());
    Form y = N.range()->zeros();
    N.apply_second_derivative(k, t, x, v, u, y);
    expect_taylor(
        [&](Real h) {
            Form p = x[static_cast<std::size_t>(k)]->copy();
            p.axpy(h, v);
            std::vector<const Form*> xs = x;
            xs[static_cast<std::size_t>(k)] = &p;
            return (*N.piecewise_derivative(t, xs))(u);
        },
        y, "second derivative");
    Form z = N.input(t)->zeros();
    N.apply_second_derivative_transpose(k, t, x, v, w, z);
    EXPECT_NEAR(test::dot(y, w), test::dot(z, u), 1e-11 * std::max<Real>(1, y.norm2() * w.norm2() + z.norm2()))
        << "second-order adjoint";
}

const char* edge_name(QEdgeReconstruction e)
{
    return e == QEdgeReconstruction::Centered ? "centered" : e == QEdgeReconstruction::Apvm ? "apvm" : "weno";
}

} // namespace

TEST(TriskNodes, QWithTheVelocityAsAnInput)
{
    // TriskQ::node(): the value of TriskQ with that velocity; the qualities of its derivatives; the derivatives
    // in q (Centered, Apvm, Weno with its weights differentiated), F and u (Apvm and Weno with the smooth upwinding:
    // velocity_derivative(); Weno by the sign: zero) against Taylor remainders and their transposes; the bilinear (q, F) second derivative; and the node in a composed operator.
    for (const auto& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(2, 12, periodic, m, 1, PETSC_COMM_WORLD, 3);
            const auto T1 = M->space(1, Orientation::Twisted), T0 = M->space(0, Orientation::Twisted),
                       S1 = M->space(1, Orientation::Straight);
            const Form q = test::random_form(T0), F = test::random_form(T1), u = test::random_form(S1);
            for (const auto& [e, upwind] :
                 {std::pair{QEdgeReconstruction::Centered, QWenoUpwind::Sign}, {QEdgeReconstruction::Apvm, QWenoUpwind::Sign},
                  {QEdgeReconstruction::Weno, QWenoUpwind::Sign}, {QEdgeReconstruction::Weno, QWenoUpwind::Smooth}}) {
                const std::string what = std::string(test::mapping_name(m)) + (periodic ? " periodic " : " bounded ") +
                                         edge_name(e) + (upwind == QWenoUpwind::Smooth ? " smooth" : "");
                SCOPED_TRACE(what);
                TriskQOptions o;
                o.edge = e;
                o.weno_upwind = upwind;
                const auto N = TriskQ::node(T1, o);
                o.velocity = &u;
                const auto Qop = TriskQ::create(T1, o);
                const std::vector<const Form*> x = {&q, &F, &u};
                Form y = N->range()->zeros(), want = Qop->range()->zeros();
                N->apply(x, y);
                Qop->apply(q, F, want);
                EXPECT_LT(test::diff_max(y, want), 1e-13 * std::max<Real>(1, want.norm_max())) << "value";
                EXPECT_EQ(N->differentiability(0), Q::Exact);
                EXPECT_EQ(N->differentiability(1), Q::Exact);
                EXPECT_EQ(N->differentiability(2), e == QEdgeReconstruction::Centered ? Q::Exact : Q::Piecewise);
                for (int k = 0; k < 3; ++k) {
                    if (k == 0 && e == QEdgeReconstruction::Weno) {
                        // The frozen weights: linearization() at the node's velocity.
                        const Form v = test::random_form(T0);
                        const Form a = (*N->approximate_derivative(0, x))(v), b = (*Qop->linearization(q, F))(v);
                        EXPECT_LT(test::diff_max(a, b), 1e-13 * std::max<Real>(1, b.norm_max())) << "linearization";
                        // The exact derivative (the weights differentiated): exact_jacobian_left().
                        const Form c = (*N->derivative(0, x))(v), d = (*Qop->exact_jacobian_left(q, F))(v);
                        EXPECT_LT(test::diff_max(c, d), 1e-13 * std::max<Real>(1, d.norm_max())) << "exact";
                    }
                    check_node_input(*N, x, k, N->piecewise_derivative(k, x), what);
                }
                if (e != QEdgeReconstruction::Weno) {
                    check_node_second(*N, x, 0, 1, what);
                    check_node_second(*N, x, 1, 0, what);
                }
                // In a graph: the Taylor test of the derivative of the active branch, and the adjoint.
                const Expr eq = Expr::argument(T0, "q"), eF = Expr::argument(T1, "F"), eu = Expr::argument(S1, "u");
                const auto G = ComposedOperator::create({(*N)({eq, eF, eu})}, {eq, eF, eu}, "Q");
                MultiForm X(G->domains()), V(G->domains()), W(G->ranges());
                X[0] = q.copy();
                X[1] = F.copy();
                X[2] = u.copy();
                for (int j = 0; j < 3; ++j) V[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
                W[0] = test::random_form(G->range(0));
                EXPECT_LT(check_adjoint(*G, X, V, W, Linearization::Piecewise), 1e-12);
                if (e == QEdgeReconstruction::Weno)
                    EXPECT_LT(check_adjoint(*G, X, V, W, Linearization::Approximate), 1e-12);
            }
        }
}

TEST(TriskNodes, MassFluxRatioWithTheMassAndFluxAsInputs)
{
    // MassFluxRatio::node(), both parts: the value of the ratio at (h, F); the derivatives in h (exact, Weno
    // with its weights differentiated; the frozen weights as the approximation), F (zero) and G against Taylor
    // remainders and their transposes; the (h, G) second
    // derivative for Upwind; mass_derivative() with a straight G against the gradient factor.
    for (const auto& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(2, 12, periodic, m, 1, PETSC_COMM_WORLD, 3);
            const auto T1 = M->space(1, Orientation::Twisted), T2 = M->space(2, Orientation::Twisted),
                       S1 = M->space(1, Orientation::Straight);
            Form h = trisk_cell_measures(T2);
            {
                Form noise = test::random_form(T2);
                VecPointwiseMult(noise.global_vec(), noise.global_vec(), h.global_vec());
                h.axpy(0.2, noise);
            }
            const Form F = test::random_form(T1), Gt = test::random_form(T1), Gs = test::random_form(S1);
            for (DepthReconstruction rec :
                 {DepthReconstruction::Centered, DepthReconstruction::Upwind, DepthReconstruction::Weno})
                for (MassFluxRatioPart part : {MassFluxRatioPart::Flux, MassFluxRatioPart::Gradient}) {
                    const bool flux = part == MassFluxRatioPart::Flux;
                    const std::string what =
                        std::string(test::mapping_name(m)) + (periodic ? " periodic " : " bounded ") +
                        (rec == DepthReconstruction::Centered ? "centered"
                         : rec == DepthReconstruction::Upwind ? "upwind"
                                                              : "weno") +
                        (flux ? " flux" : " gradient");
                    SCOPED_TRACE(what);
                    MassFluxRatioOptions o;
                    o.reconstruction = rec;
                    const auto N = MassFluxRatio::node(T1, o, part);
                    const auto R = MassFluxRatio::create(h, F, o);
                    const Form& G = flux ? Gt : Gs;
                    const std::vector<const Form*> x = {&h, &F, &G};
                    Form y = N->range()->zeros();
                    N->apply(x, y);
                    const Form want = flux ? (*R)(G) : (*R->pairing_adjoint())(G);
                    EXPECT_LT(test::diff_max(y, want), 1e-13 * std::max<Real>(1, want.norm_max())) << "value";
                    const bool centered = rec == DepthReconstruction::Centered;
                    EXPECT_EQ(N->differentiability(0), Q::Exact);
                    EXPECT_EQ(N->differentiability(1), centered ? Q::Exact : Q::Piecewise);
                    EXPECT_EQ(N->differentiability(2), Q::Exact);
                    for (int k = 0; k < 3; ++k) {
                        if (k == 0 && rec == DepthReconstruction::Weno) {
                            const Form v = test::random_form(T2);
                            const Form a = (*N->approximate_derivative(0, x))(v), b = (*R->mass_derivative(G))(v);
                            EXPECT_LT(test::diff_max(a, b), 1e-13 * std::max<Real>(1, b.norm_max())) << "frozen";
                            const Form c = (*N->derivative(0, x))(v), d = (*R->exact_mass_derivative(G))(v);
                            EXPECT_LT(test::diff_max(c, d), 1e-13 * std::max<Real>(1, d.norm_max())) << "exact";
                        }
                        check_node_input(*N, x, k, N->piecewise_derivative(k, x), what);
                    }
                    if (rec == DepthReconstruction::Upwind) {
                        check_node_second(*N, x, 0, 2, what);
                        check_node_second(*N, x, 2, 0, what);
                        EXPECT_FALSE(N->has_second_derivative(0, 0));
                    }
                    check_node_second(*N, x, 1, 2, what);
                }
        }
}
