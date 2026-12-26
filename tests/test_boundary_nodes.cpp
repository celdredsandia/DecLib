// Boundary data as expression nodes (with_exterior_values, with_boundary_values,
// with_natural_values, with_essential_values, impose_inflow) and the boundary
// pairings as scalar nodes.
#include <cmath>
#include <utility>

#include "operator_contract.hpp"

using namespace declib;

namespace {

std::shared_ptr<const DiscreteManifold> box(int n, GridMapping m = GridMapping::straight_on_primal())
{
    return test::make_manifold(n, n == 1 ? 16 : 8, false, m, 1, PETSC_COMM_WORLD, 3);
}

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

Real smooth(std::span<const Real> x)
{
    Real r = 0.3;
    for (std::size_t a = 0; a < x.size(); ++a) r += std::sin(1.3 * x[a] + 0.2 * static_cast<Real>(a + 1));
    return r;
}

const FormFunction smooth_f = [](std::span<const Real> x, std::span<Scalar> out) { out[0] = smooth(x); };

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

void set(Form& dst, const Form& src) { VecCopy(src.global_vec(), dst.global_vec()); }

// A space of k-forms hosted on the complex `primal`, with either orientation.
SpacePtr hosted(const std::shared_ptr<const DiscreteManifold>& M, int k, bool primal)
{
    for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
        const auto V = M->space(k, o);
        if ((V->cells().complex == Complex::Primal) == primal) return V;
    }
    return nullptr;
}

void expect_second_order(const std::vector<Real>& r, const std::string& what)
{
    ASSERT_GE(r.size(), 4u);
    EXPECT_GT(r[1] / r[2], 3.5) << what << ": " << r[1] << " " << r[2];
    EXPECT_GT(r[2] / r[3], 3.5) << what << ": " << r[2] << " " << r[3];
}

// The flux of a constant velocity, with exterior values.
Form constant_flux(const std::shared_ptr<const DiscreteManifold>& M)
{
    const int n = M->dimension();
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const auto U = [](std::span<const Real> x, Real* v) {
        const Real c[3] = {0.7, -0.45, 0.35};
        for (std::size_t a = 0; a < x.size(); ++a) v[a] = c[a];
    };
    Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
    return X;
}

} // namespace

TEST(BoundaryNodes, ExteriorValuesFeedTheLieDerivative)
{
    // L_X(with_exterior_values(a, data)) is L_X of a carrying the data's
    // exterior values: inflow data that a parameter carries.
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE("n = " + std::to_string(n));
        const auto M = box(n);
        const Form X = constant_flux(M);
        const auto V = M->space(0, Orientation::Straight);
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::upwind());
        Form data = V->zeros();
        data.set_exterior_values(smooth_f, {6});
        const Expr a = Expr::argument(V, "a");
        const Expr d = Expr::parameter(data, "data");
        const auto G = ComposedOperator::create((*L)(with_exterior_values(a, d)), {a}, "inflow");
        Form x = test::random_form(V);
        x.axpy(2, test::from_components(V, smooth_f, {6}));
        Form want = V->zeros(), got = V->zeros();
        Form xd = x.copy();
        xd.set_exterior_values(smooth_f, {6});
        L->apply(xd, want);
        G->apply(x, got);
        EXPECT_LT(rel_diff(got, want), 1e-13);
        EXPECT_GT(want.norm_max(), 0);
        // The data change the result: they are read.
        Form plain = V->zeros();
        L->apply(x, plain);
        EXPECT_GT(test::diff_max(plain, want), 1e-6);
        // The Jacobian is the operator's (the linear part).
        Form v = test::random_form(V), jw = V->zeros(), jg = V->zeros();
        L->jacobian(xd)->apply(v, jw);
        G->apply_jacobian(x, v, jg);
        EXPECT_LT(rel_diff(jg, jw), 1e-12);
        test::check_nonlinear_contract(*G->as_nonlinear(), x, "L_X(with_exterior_values) " + std::to_string(n) + "D");
        // Data that depend on an argument: the derivative carries them (L_X is linear in the inflow data with
        // the upwind reconstruction).
        const Expr b = Expr::argument(V, "b");
        const auto H = ComposedOperator::create((*L)(with_exterior_values(a, b)), {a, b}, "data from b");
        MultiForm xb(H->domains()), x2(H->domains()), vb(H->domains()), hb(H->ranges()), h1(H->ranges()),
            h2(H->ranges());
        set(xb[0], x);
        xb[1] = data.copy();
        set(x2[0], x);
        Form data2 = data.copy();
        data2.scale_data(2);
        x2[1] = std::move(data2);
        vb[1] = data.copy();
        H->jacobian(xb, Linearization::Exact)->apply(vb, hb);
        H->apply(xb, h1);
        H->apply(x2, h2);
        Form dh = h2[0].copy();
        dh.axpy(-1, h1[0]);
        EXPECT_LT(test::diff_max(dh, hb[0]), 1e-11 * std::max<Real>(1, hb[0].norm_max()));
        EXPECT_GT(hb[0].norm_max(), 1e-6);
        // The upwind reconstruction is linear: the Picard Jacobian is the same, data included.
        MultiForm ha(H->ranges());
        H->jacobian(xb, Linearization::Approximate)->apply(vb, ha);
        EXPECT_LT(test::diff_max(ha[0], hb[0]), 1e-12 * std::max<Real>(1, hb[0].norm_max()));
    }
}

TEST(BoundaryNodes, NaturalValuesFeedTheExteriorDerivative)
{
    // d(with_boundary_values(x, g)) reads the data g on the boundary dual
    // cells; with_natural_values(x) the data that the space declares.
    for (const GridMapping& m : mappings)
        for (int n = 1; n <= 3; ++n)
            for (int k = 0; k < n; ++k) {
                const auto M = box(n, m);
                const auto V = hosted(M, k, false);
                const std::string what = to_string(V->type()) + " " + std::to_string(n) + "D";
                SCOPED_TRACE(what);
                const auto d = ExteriorDerivative::create(V);
                const Form gb = test::random_form(V->boundary_space());
                const Expr x = Expr::argument(V, "x");
                const Expr g = Expr::parameter(gb, "g");
                const auto G = ComposedOperator::create((*d)(with_boundary_values(x, g)), {x}, "d with data");
                const Form xv = test::random_form(V);
                Form xd = xv.copy();
                xd.set_boundary_values(gb);
                Form want = d->range()->zeros(), got = d->range()->zeros();
                d->apply(xd, want);
                G->apply(xv, got);
                EXPECT_LT(rel_diff(got, want), 1e-13);
                EXPECT_GT(test::diff_max(got, (*d)(xv)), 1e-6);
                EXPECT_EQ(G->structure(), Structure::Affine); // the data are the constant part
                test::check_nonlinear_contract(*G->as_nonlinear(), xv, "d(with_boundary_values) " + what);
                // Declared data: a natural condition with a value (0-forms here).
                if (k != 0) continue;
                const auto Vn = V->with_natural({NaturalCondition{.region = BoundaryRegion::all(), .value = smooth_f}});
                const Expr xn = Expr::argument(Vn, "x");
                const auto dn = ExteriorDerivative::create(Vn);
                const Expr out = (*dn)(with_natural_values(xn));
                const auto Gn = ComposedOperator::create(out, {xn}, "d with natural");
                Form xs = Vn->zeros();
                set(xs, xv);
                Form xw = xs.copy();
                set_natural_values(*Vn, xw);
                Form wn = dn->range()->zeros(), gn = dn->range()->zeros();
                dn->apply(xw, wn);
                Gn->apply(xs, gn);
                EXPECT_LT(rel_diff(gn, wn), 1e-13);
                EXPECT_GT(test::diff_max(gn, (*dn)(xs)), 1e-6);
                EXPECT_EQ(Gn->structure(), Structure::Affine);
                // Linear in its input: the tangent of the tangent is zero.
                const Expr dx = Expr::argument(Vn, "dx");
                const Expr t = tangent(out, {{xn, dx}});
                const auto TT = ComposedOperator::create(tangent(t, {{xn, Expr::argument(Vn, "ddx")}}), {xn},
                                                         "second derivative");
                EXPECT_EQ((*TT)(xs).norm_max(), 0);
            }
    // Primal-hosted forms take essential values; boundary data must be in the boundary space.
    const auto M = box(2);
    const auto P = hosted(M, 0, true);
    const auto D = hosted(M, 0, false);
    EXPECT_THROW((void)with_boundary_values(Expr::argument(P, "x"), Expr::argument(P->boundary_space(), "g")),
                 TypeError);
    EXPECT_THROW((void)with_boundary_values(Expr::argument(D, "x"), Expr::argument(D, "g")), TypeError);
    EXPECT_THROW((void)with_exterior_values(Expr::argument(D, "x"), Expr::argument(P, "g")), TypeError);
    EXPECT_THROW((void)with_natural_values(Expr::argument(D, "x")), TypeError); // nothing declared
}

TEST(BoundaryNodes, EssentialValuesAreAProjection)
{
    // with_essential_values(x, g) = P x + (I - P) g: x off the regions, g on
    // them; with_essential_values(x) uses the conditions of the space.
    for (const GridMapping& m : mappings)
        for (int n = 1; n <= 3; ++n)
            for (int k = 0; k < n; ++k) {
                const auto M = box(n, m);
                const auto V0 = hosted(M, k, true);
                const std::string what = to_string(V0->type()) + " " + std::to_string(n) + "D";
                SCOPED_TRACE(what);
                EssentialCondition c{.region = BoundaryRegion::face(0, Side::Low)};
                if (k == 0) c.value = smooth_f;
                const auto V = V0->with_essential({c});
                const Expr x = Expr::argument(V, "x");
                const Expr g = Expr::argument(V, "g");
                const auto G = ComposedOperator::create(with_essential_values(x, g), {x, g}, "essential");
                EXPECT_EQ(G->structure(), Structure::Linear);
                MultiForm xg(G->domains());
                set(xg[0], test::random_form(V));
                set(xg[1], test::random_form(V));
                MultiForm y(G->ranges());
                G->apply(xg, y);
                const OpPtr Pj = boundary_projection(V, {c.region});
                Form want = (*Pj)(xg[0]);
                Form gq = xg[1].copy();
                gq.axpy(-1, (*Pj)(xg[1]));
                want.axpy(1, gq);
                EXPECT_LT(rel_diff(y[0], want), 1e-14);
                test::check_multi_contract(G->jacobian(xg), "essential Jacobian " + what);
                // The conditions of the space.
                const auto H = ComposedOperator::create(with_essential_values(x), {x}, "essential (space)");
                const Form xv = test::random_form(V);
                Form wv = xv.copy();
                set_essential_values(*V, wv);
                Form hv = V->zeros();
                H->apply(xv, hv);
                EXPECT_LT(rel_diff(hv, wv), 1e-14);
                EXPECT_GT(test::diff_max(hv, xv), 1e-3);
                test::check_nonlinear_contract(*H->as_nonlinear(), xv, "essential (space) " + what);
            }
    const auto M = box(2);
    EXPECT_THROW((void)with_essential_values(Expr::argument(hosted(M, 0, true), "x")), TypeError); // no conditions
    const auto D = hosted(M, 0, false);
    EXPECT_THROW((void)with_essential_values(Expr::argument(D, "x"), Expr::argument(D, "g"), {BoundaryRegion::all()}),
                 TypeError); // hosted on the dual complex
}

TEST(BoundaryNodes, StrongInflowAsANode)
{
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE("n = " + std::to_string(n));
        const auto M = box(n);
        const Form X = constant_flux(M);
        const auto V = M->space(0, Orientation::Straight);
        const auto L = SkewLieDerivative::create(X, V, ExtrusionScheme::centered(), SkewInflow::Strong);
        Form data = V->zeros();
        data.set_exterior_values(smooth_f, {6});
        const Expr a = Expr::argument(V, "a");
        const Expr imposed = impose_inflow(L, with_exterior_values(a, Expr::parameter(data, "data")));
        const auto G = ComposedOperator::create(imposed, {a}, "imposed");
        const auto T = ComposedOperator::create(-(*L)(imposed), {a}, "tendency");
        const Form x = test::random_form(V);
        Form want = x.copy();
        want.set_exterior_values(smooth_f, {6});
        L->impose_inflow(want);
        Form got = V->zeros();
        G->apply(x, got);
        EXPECT_LT(rel_diff(got, want), 1e-14);
        EXPECT_GT(test::diff_max(got, x), 1e-3);
        // Its nodes write data for each other: a graph as one node of another has no statements for that.
        test::check_nonlinear_contract(*G->as_nonlinear(), x, "impose_inflow " + std::to_string(n) + "D",
                                       {.kernels = false});
        test::check_nonlinear_contract(*T->as_nonlinear(), x, "-L(impose_inflow) " + std::to_string(n) + "D");
        // The derivative is diag(1 - m).
        const Form v = test::random_form(V);
        Form jv = V->zeros();
        G->apply_jacobian(x, v, jv);
        Form keep = v.copy();
        Form vm = v.copy();
        VecPointwiseMult(vm.global_vec(), vm.global_vec(), L->inflow_cells().global_vec());
        keep.axpy(-1, vm);
        EXPECT_LT(rel_diff(jv, keep), 1e-14);
    }
}

TEST(BoundaryNodes, BoundaryPairingsAsScalars)
{
    // boundary_pair and boundary_inner agree with BoundaryTopologicalPairing
    // and BoundaryInnerProduct, through the trace of primal-hosted forms or
    // on forms of the boundary space, with exact gradients.
    for (const GridMapping& m : mappings)
        for (int n = 2; n <= 3; ++n)
            for (int k = 0; k < n; ++k) {
                const auto M = box(n, m);
                const auto V = hosted(M, k, true);
                const std::string what = to_string(V->type()) + " " + std::to_string(n) + "D";
                SCOPED_TRACE(what);
                const SpacePtr B = V->boundary_space();
                const SpacePtr Bd = B->dual_space();
                const Expr a = Expr::argument(V, "a");
                const Expr b = Expr::argument(Bd, "b");
                const Expr c = Expr::argument(V, "c");
                const auto F = ComposedFunctional::create(boundary_pair(a, b), {a, b}, "boundary pair");
                const auto H = ComposedFunctional::create(boundary_inner(a, c), {a, c}, "boundary inner");
                MultiForm x(F->domains()), v(F->domains());
                for (int j = 0; j < 2; ++j) {
                    set(x[j], test::random_form(x[j].space_ptr()));
                    set(v[j], test::random_form(x[j].space_ptr()));
                }
                const Real want = PetscRealPart((*BoundaryTopologicalPairing::create(V))(x[0], x[1]));
                EXPECT_NEAR(PetscRealPart(F->value(x)), want, 1e-12 * std::max<Real>(1, std::abs(want)));
                expect_second_order(F->check_gradient(x, v), "boundary pair " + what);
                MultiForm y(H->domains()), w(H->domains());
                for (int j = 0; j < 2; ++j) {
                    set(y[j], test::random_form(V));
                    set(w[j], test::random_form(V));
                }
                const Real wi = PetscRealPart((*BoundaryInnerProduct::create(V))(y[0], y[1]));
                EXPECT_NEAR(PetscRealPart(H->value(y)), wi, 1e-12 * std::max<Real>(1, std::abs(wi)));
                expect_second_order(H->check_gradient(y, w), "boundary inner " + what);
                // Forms of the boundary space directly.
                const Expr p = Expr::argument(B, "p");
                const auto Fb = ComposedFunctional::create(boundary_pair(p, b), {p, b}, "on the boundary");
                MultiForm xb(Fb->domains());
                set(xb[0], x[0].boundary_values());
                set(xb[1], x[1]);
                EXPECT_NEAR(PetscRealPart(Fb->value(xb)), want, 1e-12 * std::max<Real>(1, std::abs(want)));
            }
    const auto M = box(2);
    const auto D = hosted(M, 0, false);
    EXPECT_THROW((void)boundary_pair(Expr::argument(D, "a"), Expr::argument(D->boundary_space()->dual_space(), "b")),
                 TypeError); // natural data are not values of the graph
}

namespace {

// x + 2 y, linear in both inputs together.
class Sum2 final : public NaryOperator {
public:
    explicit Sum2(SpacePtr V) : V_(std::move(V)) {}
    int num_inputs() const noexcept override { return 2; }
    const SpacePtr& input(int) const override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        VecWAXPY(y.global_vec(), 2, x[1]->global_vec(), x[0]->global_vec());
    }
    bool is_linear() const noexcept override { return true; }
    bool is_linear_in(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>&) const override
    {
        return s == 0 ? identity(V_) : 2.0 * identity(V_);
    }

private:
    SpacePtr V_;
};

} // namespace

TEST(BoundaryNodes, NodesLinearInAllInputs)
{
    // A NaryOperator linear in its inputs together joins the structure as a
    // sum, and its derivative graphs can be differentiated again.
    const auto M = test::make_manifold(2, 8, true);
    const auto V = M->space(0, Orientation::Straight);
    const auto S = std::make_shared<const Sum2>(V);
    const Expr x = Expr::argument(V, "x"), y = Expr::argument(V, "y");
    const Expr s = (*S)({x, y});
    EXPECT_EQ(ComposedOperator::create(s, {x, y}, "sum")->structure(), Structure::Linear);
    // Second derivative of (x + 2y)^2 in x along (u, u): 2 u^2.
    const Expr u = Expr::argument(V, "u");
    const Expr t = tangent(s * s, {{x, u}});
    const Expr tt = tangent(t, {{x, u}});
    const auto T = ComposedOperator::create(tt, {x, y, u}, "second");
    const Form xv = test::random_form(V), yv = test::random_form(V), uv = test::random_form(V);
    Form out = V->zeros();
    T->apply(std::vector<const Form*>{&xv, &yv, &uv}, std::vector<Form*>{&out});
    Form want = uv.copy();
    VecPointwiseMult(want.global_vec(), uv.global_vec(), uv.global_vec());
    want.scale(2);
    EXPECT_LT(rel_diff(out, want), 1e-13);
}
