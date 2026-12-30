// The adjoint fiber term of a Lie derivative with a reference state: the
// reconstruction whose transpose it is contains the face values of the
// reference, so the discrete L_u m does no work on u, whatever the reference,
// its face values and the limiter are.
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/derived.hpp"
#include "declib/operators/pairing.hpp"

using namespace declib;

namespace {

std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, FaceBound bound = FaceBound::None,
                                              ExtrusionStencil st = ExtrusionStencil::Pencil, int velocity_order = 2,
                                              UpwindSwitch sw = UpwindSwitch::Sign)
{
    ExtrusionOptions o;
    o.reconstruction = r;
    o.bound = bound;
    o.stencil = st;
    o.velocity_order = velocity_order;
    o.upwind_switch = sw;
    o.switch_width = 0.3;
    return ExtrusionScheme::create(o);
}

// A momentum density, its velocity, and a reference with given face values.
struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V;
    Form u, m, ref, faces;
    int n;

    Problem(int n_, PetscInt N, bool periodic, int width = 4)
        : M(test::make_manifold(n_, N, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, width)),
          V(M->space(FormType{n_, Orientation::Twisted, Bundle::cotangent(n_, Orientation::Straight)})),
          u(V->dual_space()->from_function(test::vector_of(test::smooth_velocity(), n_), FieldKind::Components)),
          m(test::random_form(V)), ref(test::random_form(V)),
          faces(test::random_form(M->space(FormType{n_ - 1, V->type().orientation, V->type().bundle}))), n(n_)
    {
        ref.scale(3);
    }
    LieOptions options(bool supplied = false, int face_order = 2) const
    {
        LieOptions o;
        o.fiber = LieFiber::Adjoint;
        o.reference.form = &ref;
        o.reference.face_order = face_order;
        if (supplied) {
            o.reference.face = ReferenceFace::Supplied;
            o.reference.face_values = &faces;
        }
        return o;
    }
};

struct Case {
    std::string name;
    std::shared_ptr<const ExtrusionScheme> s;
    bool supplied = false;
    int face_order = 2;
};

std::vector<Case> cases(int n, bool open)
{
    std::vector<Case> c = {
        {"centered", scheme(Reconstruction::Centered)},
        {"upwind", scheme(Reconstruction::Upwind)},
        {"weno5, faces of order 4", scheme(Reconstruction::WENO5), false, 4},
        {"weno3, smooth switch", scheme(Reconstruction::WENO3, FaceBound::None, ExtrusionStencil::Pencil, 2, UpwindSwitch::Tanh)},
        {"weno3, supplied faces", scheme(Reconstruction::WENO3), true},
        {"weno3, monotone", scheme(Reconstruction::WENO3, FaceBound::Monotone)},
        {"upwind, positive", scheme(Reconstruction::Upwind, FaceBound::Positive)},
        {"weno3, monotone, supplied faces", scheme(Reconstruction::WENO3, FaceBound::Monotone), true},
    };
    if (!open) {
        c.push_back({"weno5, velocity order 4", scheme(Reconstruction::WENO5, FaceBound::None, ExtrusionStencil::Pencil, 4)});
        c.push_back({"weno3, monotone, velocity order 4", scheme(Reconstruction::WENO3, FaceBound::Monotone, ExtrusionStencil::Pencil, 4)});
    }
    if (n == 2 && !open) {
        c.push_back({"block weno3", scheme(Reconstruction::WENO3, FaceBound::None, ExtrusionStencil::Block)});
        c.push_back({"block weno3, monotone", scheme(Reconstruction::WENO3, FaceBound::Monotone, ExtrusionStencil::Block)});
    }
    if (n == 2 && open) c.push_back({"block weno3", scheme(Reconstruction::WENO3, FaceBound::None, ExtrusionStencil::Block)});
    return c;
}

// The frozen reconstruction depends on the velocity beyond the upwind side.
bool moves_with_velocity(const Case& c)
{
    const ExtrusionOptions& o = c.s->options();
    return o.upwind_switch != UpwindSwitch::Sign || (o.bound != FaceBound::None && o.velocity_order > 2);
}

PetscInt cells(int n) { return n == 1 ? 16 : n == 2 ? 8 : 6; }

FormFunction data(Real shift)
{
    return [shift](std::span<const Real> x, std::span<Scalar> v) {
        for (std::size_t c = 0; c < v.size(); ++c) v[c] = shift + 0.3 * std::cos(2 * x[0] + Real(c));
    };
}

} // namespace

TEST(AdjointFiberReference, DoesNoWorkOnTheVelocity)
{
    // <L_u m, u> = 0, on open grids without data too (the data add boundary terms).
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const Problem p(n, cells(n), periodic, n == 3 ? 3 : 4);
            const auto P = TopologicalPairing::create(p.V);
            for (const Case& c : cases(n, !periodic)) {
                if (n == 3 && !c.supplied && c.s->options().bound == FaceBound::None) continue;
                const auto L = LieDerivative::create(p.u, p.V, c.s, p.options(c.supplied, c.face_order));
                const Form Lm = (*L)(p.m);
                const Real scale = Lm.norm_max() * p.u.norm_max() * std::pow(Real(cells(n)), n);
                const std::string what = std::to_string(n) + (periodic ? "D periodic " : "D open ") + c.name;
                EXPECT_LT(std::abs((*P)(Lm, p.u)), 1e-13 * scale) << what;
                // The velocity-gradient term does work on u, and the reference changes the transport.
                LieOptions gradient = p.options(c.supplied, c.face_order), none;
                gradient.fiber = LieFiber::Gradient;
                none.fiber = LieFiber::Adjoint;
                EXPECT_GT(std::abs((*P)((*LieDerivative::create(p.u, p.V, c.s, gradient))(p.m), p.u)), 1e-7 * scale) << what;
                if (c.s->options().reconstruction != Reconstruction::Centered || c.supplied) {
                    EXPECT_GT(test::diff_max((*LieDerivative::create(p.u, p.V, c.s, none))(p.m), Lm), 1e-3 * Lm.norm_max()) << what;
                }
            }
        }
}

TEST(AdjointFiberReference, IsTheSkewPartOfTheTransport)
{
    // L_u m = K u - K^dagger u, with K w = d i_w m of the frozen reconstruction from the vector field's Jacobian. That
    // one also has the derivatives of a smooth switch and of the clips of the product correction in the velocity.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const Problem p(n, cells(n), periodic);
            for (const Case& c : cases(n, !periodic)) {
                const auto L = LieDerivative::create(p.u, p.V, c.s, p.options(c.supplied, c.face_order));
                if (moves_with_velocity(c)) continue;
                const Form want = (*L)(p.m), got = (*L->vector_field_jacobian(p.m))(p.u);
                EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max())
                    << n << (periodic ? "D periodic " : "D open ") << c.name;
            }
        }
}

TEST(AdjointFiberReference, AtTheReferenceTheFaceValuesAreItsOwn)
{
    // m = m_ref has the centered face values of the reference under every scheme without a limiter, and a zero reference
    // is none.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            Problem p(n, cells(n), periodic);
            LieOptions plain;
            plain.fiber = LieFiber::Adjoint;
            if (!periodic) {
                p.u.set_exterior_values(test::vector_of(test::smooth_velocity(), n), FieldKind::Components);
                p.m.set_exterior_values(data(0.2), FieldKind::Components);
                p.ref.set_exterior_values(data(1.2), FieldKind::Components);
            }
            const Form at_rest = (*LieDerivative::create(p.u, p.V, scheme(Reconstruction::Centered), plain))(p.ref);
            for (Reconstruction r : {Reconstruction::Upwind, Reconstruction::WENO5}) {
                const Form got = (*LieDerivative::create(p.u, p.V, scheme(r), p.options()))(p.ref);
                EXPECT_LT(test::diff_max(got, at_rest), 1e-12 * at_rest.norm_max()) << n << periodic;
            }
            for (FaceBound b : {FaceBound::None, FaceBound::Monotone}) {
                const auto s = scheme(Reconstruction::WENO3, b);
                const Form want = (*LieDerivative::create(p.u, p.V, s, plain))(p.m);
                Form saved = p.ref.copy();
                p.ref.scale(0);
                if (!periodic) p.ref.set_exterior_values([](std::span<const Real>, std::span<Scalar> v) { for (auto& x : v) x = 0; }, FieldKind::Components);
                const Form got = (*LieDerivative::create(p.u, p.V, s, p.options()))(p.m);
                EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << n << periodic << s->name();
                VecCopy(saved.global_vec(), p.ref.global_vec());
                if (!periodic) p.ref.set_exterior_values(data(1.2), FieldKind::Components);
            }
        }
}

TEST(AdjointFiberReference, ConvergesToTheLieDerivative)
{
    // On smooth data the fiber term with a reference and the velocity-gradient one approach each other at second order.
    const auto distance = [](PetscInt N) {
        Problem p(2, N, true);
        const auto field = [](Real a) {
            return FormFunction([a](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 1 + std::sin(2 * test::pi * (x[0] + a)) * std::cos(2 * test::pi * x[1]);
                v[1] = std::cos(2 * test::pi * (x[1] - a));
            });
        };
        const Form m = p.V->from_function(field(0.1), FieldKind::Components);
        p.ref = p.V->from_function(field(0.3), FieldKind::Components);
        LieOptions gradient;
        const auto s = scheme(Reconstruction::WENO5);
        Form d = (*LieDerivative::create(p.u, p.V, s, p.options()))(m);
        d.axpy(-1, (*LieDerivative::create(p.u, p.V, s, gradient))(m));
        return d.norm_max() * Real(N * N); // densities
    };
    const Real rate = std::log2(distance(16) / distance(32));
    EXPECT_GT(rate, 1.8);
}

TEST(AdjointFiberReference, KeepsTheNonlinearContract)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            Problem p(n, n == 1 ? 16 : 8, periodic);
            if (!periodic) {
                p.u.set_exterior_values(test::vector_of(test::smooth_velocity(), n), FieldKind::Components);
                p.m.set_exterior_values(data(0.2), FieldKind::Components);
                p.ref.set_exterior_values(data(1.2), FieldKind::Components);
            }
            for (const Case& c : cases(n, !periodic)) {
                const auto L = LieDerivative::create(p.u, p.V, c.s, p.options(c.supplied, c.face_order));
                const std::string what = std::to_string(n) + (periodic ? "D periodic " : "D open ") + c.name;
                const bool bounded = c.s->options().bound != FaceBound::None;
                test::check_nonlinear_contract(*L, p.m, what);
                if (!periodic && c.s->options().stencil == ExtrusionStencil::Block) { // (no derivatives of the weights there)
                    EXPECT_FALSE(L->has_exact_jacobian() || L->has_piecewise_jacobian()) << what;
                    continue;
                }
                EXPECT_EQ(L->has_exact_jacobian(), !bounded) << what;
                ASSERT_TRUE(L->has_piecewise_jacobian()) << what;
                // The derivative of the active branch, at a step that keeps the branch.
                const Form v = test::random_form(p.V);
                Form a = p.m.copy(), b = p.m.copy();
                a.axpy(1e-7, v);
                b.axpy(-1e-7, v);
                Form d = (*L)(a);
                d.axpy(-1, (*L)(b));
                d.scale(0.5e7);
                const Form want = (*L->piecewise_jacobian(p.m))(v);
                EXPECT_LT(test::diff_max(d, want), 1e-6 * want.norm_max()) << what;
            }
        }
}

TEST(AdjointFiberReference, TheTransposeHasDerivativesInEveryInput)
{
    // A^T c, with A: w -> i_w m of the frozen reconstruction, as a node of (u, m, c).
    for (bool periodic : {true, false}) {
        Problem p(2, 8, periodic);
        p.u = test::random_form(p.u.space_ptr()); // (differences of a smooth velocity vanish where a clip branches)
        for (const Case& c : cases(2, !periodic)) {
            const LieOptions o = p.options(c.supplied, c.face_order);
            const auto ik = InteriorProduct::create(p.u.space_ptr(), p.V, c.s, o.reference);
            const Form y = test::random_form(ik->range());
            const Expr x = Expr::argument(p.u.space_ptr(), "u"), m = Expr::argument(p.V, "m"), e = Expr::argument(ik->range(), "c");
            const std::string what = std::string(periodic ? "periodic " : "open ") + c.name;
            // Against <c, i_w m> with the frozen reconstruction, w = u or any.
            const Form w = test::random_form(p.u.space_ptr());
            const Form t = (*ComposedOperator::create(ik->transpose_in_velocity(x, Expr::parameter(p.m, "m"), Expr::parameter(y, "c"), false), {x}))(p.u);
            const auto same = [&](const Form& at, const Form& iw) {
                PetscScalar a, b;
                VecDot(t.global_vec(), at.global_vec(), &a);
                VecDot(iw.global_vec(), y.global_vec(), &b);
                EXPECT_NEAR(PetscRealPart(a), PetscRealPart(b), 1e-12 * t.norm_max() * at.norm_max() * 64) << what;
            };
            same(p.u, (*ik)(p.u, p.m));
            if (!moves_with_velocity(c)) same(w, (*ik->approximate_jacobian_left(p.u, p.m))(w));
            if (!periodic && c.s->options().stencil == ExtrusionStencil::Block) continue; // (no derivatives there)
            // Taylor remainders at small steps, in the side's velocity, the form and the covector.
            const auto check = [&](const Expr& of, const Expr& ex, const Expr& em, const Expr& ec, const Form& z, const char* input) {
                const auto F = ComposedOperator::create(ik->transpose_in_velocity(ex, em, ec, false), {of});
                const Form v = test::random_form(z.space_ptr());
                Form lo = z.copy(), hi = z.copy();
                hi.axpy(1e-7, v);
                lo.axpy(-1e-7, v);
                Form d = (*F)(hi);
                d.axpy(-1, (*F)(lo));
                d.scale(0.5e7);
                const Form want = (*F->jacobian(z, Linearization::Piecewise))(v);
                EXPECT_LT(test::diff_max(d, want), 1e-6 * std::max(want.norm_max(), t.norm_max())) << what << " in " << input;
            };
            check(x, x, Expr::parameter(p.m, "m"), Expr::parameter(y, "c"), p.u, "u");
            check(m, Expr::parameter(p.u, "u"), m, Expr::parameter(y, "c"), p.m, "m");
            check(e, Expr::parameter(p.u, "u"), Expr::parameter(p.m, "m"), e, y, "c");
        }
    }
}
