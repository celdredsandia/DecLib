// Exterior values (inflow data) on non-periodic grids, read by the interior
// product and the Lie derivative.
#include "common.hpp"

#include "declib/stag/detail/layout.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

using Rep = VectorRepresentation;

// The layouts of the bounded axes.
const auto& layouts = test::bounded_layouts;

std::string layout_name(test::AxisLayout l) { return test::layout_label(l) + " "; }
const Rep reps[] = {Rep::Flux, Rep::Vector};

SpacePtr vector_space(const std::shared_ptr<const DiscreteManifold>& M, Rep r)
{
    const int n = M->dimension();
    return r == Rep::Flux ? M->space(n - 1, Orientation::Twisted)
                          : M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)});
}

FieldKind velocity_kind(Rep r) { return r == Rep::Flux ? FieldKind::NMinusOneForm : FieldKind::Components; }

Form velocity(const SpacePtr& XS, const test::VectorField& U, Rep r, bool exterior)
{
    const int n = XS->manifold().dimension();
    Form X = XS->from_vector_field(test::vector_of(U, n), velocity_kind(r), {6});
    if (exterior) X.set_exterior_values(test::vector_of(U, n), velocity_kind(r), {6});
    return X;
}

// The mapping that hosts forms of orientation o on the primal complex.
GridMapping primal_for(Orientation o)
{
    return o == Orientation::Straight ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal();
}

// The mapping that hosts forms of orientation o on the dual complex.
GridMapping dual_for(Orientation o)
{
    return o == Orientation::Straight ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
}

std::vector<std::shared_ptr<const ExtrusionScheme>> all_schemes()
{
    return {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(3), ExtrusionScheme::weno(5)};
}

// Value of the exterior vector of f at element index (i, j, k), stratum `axes`, component c.
Real exterior_at(const Form& f, unsigned axes, int i, int j, int k, int c = 0)
{
    const int n = f.space().manifold().dimension();
    DM dm = f.space().dm();
    const auto l = stag::detail::local_layout(dm);
    const auto s = stag::detail::slots_of(dm, n);
    const PetscScalar* a;
    VecGetArrayRead(f.exterior_vec(), &a);
    const Real v = a[l.index(i, j, k, s.s[stag::detail::stratum_index(axes, n)][c])];
    VecRestoreArrayRead(f.exterior_vec(), &a);
    return v;
}

Form lie_apply(const LieDerivative& L, const Form& a)
{
    Form y = L.range()->zeros();
    L.apply(a, y);
    return y;
}

// Constant velocity: L_X w has components X^b d_b w_I.
struct Constant {
    Real c[3] = {0.7, -0.45, 0.35};
    test::VectorField field() const
    {
        return [*this](std::span<const Real> x, Real* v) {
            for (std::size_t a = 0; a < x.size(); ++a) v[a] = c[a];
        };
    }
    FormFunction lie(const test::TrigForm& w) const
    {
        return [*this, w](std::span<const Real> x, std::span<Scalar> out) {
            for (int I = 0; I < test::binomial(w.n, w.k); ++I) {
                out[I] = 0;
                for (int b = 0; b < w.n; ++b) out[I] += c[b] * w.df(I, b, x);
            }
        };
    }
};

// Relative max-norm error of L_X alpha, with or without inflow data, on an
// open box of N cells per axis.
Real lie_error(int n, int k, PetscInt N, Orientation o, Rep rep, const std::shared_ptr<const ExtrusionScheme>& s,
               bool exterior, bool dual = false, test::AxisLayout layout = test::AxisLayout::UniformPrimal)
{
    const auto M = test::make_manifold(n, N, false, dual ? dual_for(o) : primal_for(o), 1, PETSC_COMM_WORLD,
                                       std::max(s->stencil_width() + 1, dual ? 3 : 0), layout);
    const Constant U;
    const test::TrigForm w{n, k};
    const auto XS = vector_space(M, rep);
    const Form X = velocity(XS, U.field(), rep, exterior);
    const auto V = M->space(k, o);
    EXPECT_EQ(V->cells().complex, dual ? Complex::Dual : Complex::Primal);
    Form a = test::from_components(V, w.value(), {6});
    if (exterior) a.set_exterior_values(w.value(), test::components_kind(*V), {6});
    const auto L = LieDerivative::create(X, V, s);
    Form got = V->zeros();
    L->apply(a, got);
    const Form want = test::from_components(V, U.lie(w), {6});
    return test::diff_max(got, want) / want.norm_max();
}

} // namespace

TEST(Inflow, ExteriorValuesAreTheDeRhamMapOutsideTheDomain)
{
    // 1D, N cells on [0, 1], omega = 1 + x^2 (0-forms) or (1 + x^2) dx (1-forms).
    const PetscInt N = 8;
    const Real h = 1.0 / N;
    const FormFunction omega = [](std::span<const Real> x, std::span<Scalar> out) { out[0] = 1 + x[0] * x[0]; };
    auto F = [](Real x) { return x + x * x * x / 3; }; // antiderivative
    for (const auto& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
        const auto M = test::make_manifold(1, N, false, m, 1, PETSC_COMM_SELF, 2);
        // Primal 0-form: point values outside and on the boundary points.
        const auto P0 = M->space(0, m == GridMapping::straight_on_primal() ? Orientation::Straight : Orientation::Twisted);
        Form p = P0->zeros();
        EXPECT_FALSE(p.has_exterior_values());
        p.set_exterior_values(omega, {6});
        ASSERT_TRUE(p.has_exterior_values());
        for (int i : {-2, -1, 0, static_cast<int>(N), static_cast<int>(N) + 1})
            EXPECT_NEAR(exterior_at(p, 0u, i, 0, 0), 1 + (i * h) * (i * h), 1e-12) << i;
        // Primal 1-form: integrals over the cells beyond the boundary.
        Form q = M->space(1, P0->type().orientation)->zeros();
        q.set_exterior_values(omega, {6});
        for (int i : {-2, -1, static_cast<int>(N), static_cast<int>(N) + 1})
            EXPECT_NEAR(exterior_at(q, 1u, i, 0, 0), F((i + 1) * h) - F(i * h), 1e-12) << i;
        // Dual 1-form: the outer half of the cut cells, whole cells beyond.
        const Orientation dual_o =
            P0->type().orientation == Orientation::Straight ? Orientation::Twisted : Orientation::Straight;
        const auto D1 = M->space(1, dual_o);
        ASSERT_EQ(D1->cells().complex, Complex::Dual);
        Form d = D1->zeros();
        d.set_exterior_values(omega, {6});
        const Real sgn = (exterior_at(d, 0u, -1, 0, 0) > 0) ? 1 : -1; // outer orientation may flip the sign
        EXPECT_NEAR(sgn * exterior_at(d, 0u, 0, 0, 0), F(0) - F(-0.5 * h), 1e-12);
        EXPECT_NEAR(sgn * exterior_at(d, 0u, -1, 0, 0), F(-0.5 * h) - F(-1.5 * h), 1e-12);
        EXPECT_NEAR(sgn * exterior_at(d, 0u, N, 0, 0), F(1 + 0.5 * h) - F(1.0), 1e-12);
        // Copies keep them, clearing drops them and changes the state.
        const Form c = d.copy();
        EXPECT_TRUE(c.has_exterior_values());
        EXPECT_NEAR(exterior_at(c, 0u, -1, 0, 0), exterior_at(d, 0u, -1, 0, 0), 0);
        const auto before = d.state();
        d.clear_exterior_values();
        EXPECT_FALSE(d.has_exterior_values());
        EXPECT_NE(d.state(), before);
    }
    // A periodic grid has no exterior.
    const auto Mp = test::make_manifold(1, N, true);
    Form f = Mp->space(0, Orientation::Straight)->zeros();
    EXPECT_THROW(f.set_exterior_values(omega), TypeError);
}

TEST(Inflow, ExteriorDensitiesStayInTheRangeOfFormsThatJump)
{
    // A density of 0 and 1 that jumps between the wall and the nearest vertices, integrated with few points: the parts of
    // the cut cells outside the domain hold values between 0 and their volumes.
    for (int n = 1; n <= 3; ++n)
        for (const auto& layout : layouts) {
            const PetscInt N = 8;
            const auto M = test::make_manifold(n, N, false, dual_for(Orientation::Twisted), 1, PETSC_COMM_WORLD, 2, layout);
            const auto V = M->space(n, Orientation::Twisted);
            Form volume = V->zeros(), f = V->zeros();
            volume.set_exterior_values([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; });
            for (int order : {1, 2, 4})
                for (Real at : {-0.4, -0.1, 0.05, 0.2, 0.4}) {
                    f.set_exterior_values([at, N](std::span<const Real> x, std::span<Scalar> v) {
                        v[0] = 1;
                        for (Real t : x) v[0] *= t * Real(N) < at || t * Real(N) > Real(N) + at ? 0 : 1;
                    }, Quadrature{order});
                    Form above = volume.copy();
                    above.add_data(-1, f);
                    for (const Form* e : {&f, &above}) {
                        PetscReal least = 0;
                        VecMin(e->exterior_vec(), nullptr, &least);
                        EXPECT_GE(least, -1e-14 * std::pow(Real(N), -n)) << n << "D " << layout_name(layout) << order << " " << at;
                    }
                }
        }
}

TEST(Inflow, InteriorProductReadsExteriorValues)
{
    // i_X alpha on an open box against the de Rham map of the exact interior
    // product, every target included: with exterior values of X and alpha
    // the schemes converge as on periodic grids (second order with the
    // second-order velocity interpolation, first for upwind), with uniform
    // primal or uniform dual cells (WENO3 reaches second order from below
    // next to the 3h/2 boundary cells of the latter).
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.8},
                          {ExtrusionScheme::upwind(), 0.9},
                          {ExtrusionScheme::weno(3), 1.6},
                          {ExtrusionScheme::weno(5), 1.8}};
    const auto U = test::smooth_velocity();
    for (test::AxisLayout layout : layouts)
        for (int n = 1; n <= 2; ++n)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (Rep rep : reps)
                    for (int k = 1; k <= n; ++k)
                        for (const auto& c : cases) {
                            Real e[2];
                            for (int l = 0; l < 2; ++l) {
                                const PetscInt N = 64 << l; // 32 cells are pre-asymptotic for WENO5 at the boundary
                                const auto M = test::make_manifold(n, N, false, primal_for(o), 1, PETSC_COMM_WORLD,
                                                                   c.s->stencil_width(), layout);
                                const test::TrigForm w{n, k};
                                const auto XS = vector_space(M, rep);
                                const Form X = velocity(XS, U, rep, true);
                                const auto V = M->space(k, o);
                                Form a = test::from_components(V, w.value(), {6});
                                a.set_exterior_values(w.value(), test::components_kind(*V), {6});
                                const auto ip = InteriorProduct::create(XS, V, c.s);
                                const Form got = (*ip)(X, a);
                                const Form want =
                                    test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
                                e[l] = test::diff_max(got, want) / want.norm_max();
                            }
                            EXPECT_GT(std::log2(e[0] / e[1]), c.min_rate)
                                << layout_name(layout) << n << "D k=" << k
                                << (o == Orientation::Straight ? " straight " : " twisted ")
                                << (rep == Rep::Flux ? "flux " : "vector ") << c.s->name() << " errors " << e[0] << " "
                                << e[1];
                        }
}

TEST(Inflow, LieDerivativeReadsInflowData)
{
    // L_X alpha for a constant X entering the box on some faces and leaving
    // it on others. With inflow data every scheme is consistent up to the
    // boundary: inflow faces read the data, outflow faces reconstruct from
    // inside: the first WENO5 substencil is third order there, one-sided
    // WENO3 second, which is first order relative to the values of
    // k-forms, k >= 1 (they scale with h^k); both reach those rates from
    // below. Without the data the inflow faces read zero: no convergence.
    // With uniform dual cells the primal boundary cells are 3h/2 wide: the
    // reconstructions there are built from the cells' extents and keep their
    // order, except upwind, whose piecewise constant density is read at a
    // face h/4 off the centre of its cell: for k >= 1 the error is bounded
    // but does not converge next to the boundary (as on the half cells of
    // dual-hosted forms, LieDerivativeOfDualHostedForms; first order once
    // integrated in time). The same holds on the shifted-both layout, whose
    // primal cells next to the walls are 0.86h and 1.14h wide; the
    // shifted-dual layout keeps uniform primal cells.
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;      // uniform primal cells (and shifted dual)
        Real min_rate_dual; // uniform dual cells and shifted both, k >= 1
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.8, 1.8},
                          {ExtrusionScheme::upwind(), 0.9, -0.1},
                          {ExtrusionScheme::weno(3), 0.8, 0.7},
                          {ExtrusionScheme::weno(5), 1.8, 1.8}};
    for (test::AxisLayout layout : layouts)
        for (int n = 1; n <= 2; ++n)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (Rep rep : reps)
                    for (int k = 0; k <= n; ++k)
                        for (const auto& c : cases) {
                            const std::string what = layout_name(layout) + std::to_string(n) + "D k=" +
                                                     std::to_string(k) +
                                                     (o == Orientation::Straight ? " straight " : " twisted ") +
                                                     (rep == Rep::Flux ? "flux " : "vector ") + c.s->name();
                            const Real e1 = lie_error(n, k, 64, o, rep, c.s, true, false, layout);
                            const Real e2 = lie_error(n, k, 128, o, rep, c.s, true, false, layout);
                            const bool irregular_primal =
                                layout == test::AxisLayout::UniformDual || layout == test::AxisLayout::ShiftedBoth;
                            const Real min_rate = irregular_primal && k > 0 ? c.min_rate_dual : c.min_rate;
                            EXPECT_GT(std::log2(e1 / e2), min_rate) << what << " errors " << e1 << " " << e2;
                            if (c.s->name() == "extrusion-upwind") {
                                EXPECT_LT(e2, 0.3) << what;
                                const Real z = lie_error(n, k, 64, o, rep, c.s, false, false, layout);
                                EXPECT_GT(z, 0.1) << what << " without inflow data";
                            }
                        }
}

TEST(Inflow, LieDerivativeIsAffineInTheForm)
{
    // With inflow data L_X(alpha + beta) - L_X(alpha) is the Lie derivative
    // of beta with inflow data zero, and the Jacobian. For n-forms that is the
    // linear operator, too; for k < n the linear operator, which knows no
    // data, leaves out the jump between beta's cells in the boundary and
    // the data.
    const auto M = test::make_manifold(2, 12, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = vector_space(M, Rep::Vector);
    const Form X = velocity(XS, Constant{}.field(), Rep::Vector, true);
    for (int k = 0; k <= 2; ++k)
        for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind()}) {
            const auto V = M->space(k, Orientation::Straight);
            const test::TrigForm w{2, k};
            Form a = test::from_components(V, w.value(), {6});
            a.set_exterior_values(w.value(), test::components_kind(*V), {6});
            const Form b = test::random_form(V);
            Form ab = a.copy();
            ab.axpy(1, b);
            const auto L = LieDerivative::create(X, V, s);
            const Form La = lie_apply(*L, a);
            Form diff = lie_apply(*L, ab);
            diff.axpy(-1, La);
            Form b0 = b.copy();
            b0.set_exterior_values([](std::span<const Real>, std::span<Scalar> o) { for (auto& v : o) v = 0; },
                                   test::components_kind(*V));
            const Form lin = k == 2 ? (*lie_derivative(X, V, s))(b) : lie_apply(*L, b0);
            EXPECT_LT(test::diff_max(diff, lin), 1e-10) << "k=" << k << " " << s->name();
            const Form jac = (*L->jacobian(a))(b);
            EXPECT_LT(test::diff_max(diff, jac), 1e-10) << "k=" << k << " " << s->name();
        }
}

TEST(Inflow, RejectsWhatItCannotDo)
{
    const auto U = Constant{}.field();
    // A stencil width too narrow for the exterior values of d alpha.
    {
        const auto M = test::make_manifold(2, 8, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto XS = vector_space(M, Rep::Vector);
        const Form X = velocity(XS, U, Rep::Vector, true);
        const auto V = M->space(0, Orientation::Straight);
        Form a = V->zeros();
        a.set_exterior_values(test::TrigForm{2, 0}.value(), {6});
        EXPECT_NO_THROW((void)lie_apply(*LieDerivative::create(X, V, ExtrusionScheme::weno(3)), a));
        EXPECT_THROW((void)lie_apply(*LieDerivative::create(X, V, ExtrusionScheme::weno(5)), a), TypeError);
    }
    // Dual-hosted forms extrapolate from three cells beyond the boundary.
    {
        const auto M = test::make_manifold(2, 8, false, dual_for(Orientation::Straight), 1, PETSC_COMM_WORLD, 2);
        const auto XS = vector_space(M, Rep::Vector);
        const Form X = velocity(XS, U, Rep::Vector, true);
        const auto V = M->space(2, Orientation::Straight);
        ASSERT_EQ(V->cells().complex, Complex::Dual);
        Form a = V->zeros();
        a.set_exterior_values(test::TrigForm{2, 2}.value(), {6});
        EXPECT_THROW((void)lie_apply(*LieDerivative::create(X, V, ExtrusionScheme::upwind()), a), TypeError);
    }
}

TEST(Inflow, LieDerivativeOfDualHostedForms)
{
    // A dual-hosted form's boundary cells are cut by the boundary, and their
    // faces in the boundary carry the flux i_X alpha there: from the inflow
    // data on inflow faces, extrapolated from inside on outflow faces
    // (quadratic, linear for upwind). On a cut cell the flux through the
    // inner face keeps the scheme's own error, which no longer cancels
    // against the boundary face, so relative to the values of k-forms,
    // k >= 1, the error there is first order (zeroth for upwind, which reads
    // the cut cell's average off the inner face's position: bounded, and
    // first order once integrated in time). 0-forms have no cut cells: d
    // alpha reads the trace from the inflow data, and the rates are those
    // of the outflow closure (second order; WENO5 third, from below, with
    // uniform primal cells; with uniform dual cells the trace splits the
    // cut cells of d alpha into their inner and outer parts, and its
    // extrapolation error keeps WENO5 at second order). With uniform dual
    // cells the WENO5 substencils switch between 64 and 128 cells next to
    // the corners, so there the rate is measured from 32 to 128 cells. On
    // the shifted layouts WENO3 approaches first order from below for
    // k >= 1 (0.67, 0.86, 0.93 from 64 to 512 cells in 1D).
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate0; // 0-forms
        Real min_rate;  // k-forms, k >= 1
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.8, 0.9},
                          {ExtrusionScheme::upwind(), 0.9, -0.1},
                          {ExtrusionScheme::weno(3), 1.8, 0.9},
                          {ExtrusionScheme::weno(5), 2.0, 0.9}};
    for (test::AxisLayout layout : layouts)
        for (int n = 1; n <= 2; ++n)
            for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                for (Rep rep : reps)
                    for (int k = 0; k <= n; ++k)
                        for (const auto& c : cases) {
                            const std::string what = layout_name(layout) + std::to_string(n) + "D k=" +
                                                     std::to_string(k) +
                                                     (o == Orientation::Straight ? " straight " : " twisted ") +
                                                     (rep == Rep::Flux ? "flux " : "vector ") + c.s->name();
                            const bool dual = layout == test::AxisLayout::UniformDual;
                            const PetscInt N1 = dual ? 32 : 64, N2 = 128;
                            const Real e1 = lie_error(n, k, N1, o, rep, c.s, true, true, layout);
                            const Real e2 = lie_error(n, k, N2, o, rep, c.s, true, true, layout);
                            const Real rate = std::log2(e1 / e2) / std::log2(Real(N2) / Real(N1));
                            Real min_rate = k == 0 ? c.min_rate0 : c.min_rate;
                            if (dual && k == 0 && c.s->name() == "extrusion-weno5") min_rate = 1.8;
                            if (dual && k > 0 && c.s->name() != "extrusion-upwind") min_rate = 0.8;
                            if (test::is_shifted(layout) && k > 0 && c.s->name() == "extrusion-weno3") min_rate = 0.6;
                            EXPECT_GT(rate, min_rate) << what << " errors " << e1 << " " << e2;
                        }
}

TEST(Inflow, DualHostedOperatorsFollowTheDataOfTheForm)
{
    // The terms of cut cells are only there for forms with exterior values: without them composed() gives the same
    // values, and a Jacobian that was made without them has them once the form does.
    for (int n = 1; n <= 2; ++n)
        for (int k = 0; k <= n; ++k)
            for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(3)}) {
                const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " " + s->name();
                const auto M = test::make_manifold(n, 12, false, dual_for(Orientation::Straight), 1, PETSC_COMM_WORLD, 3);
                const auto V = M->space(k, Orientation::Straight);
                const auto XS = vector_space(M, Rep::Flux);
                Form X = velocity(XS, Constant{}.field(), Rep::Flux, true);
                const auto L = LieDerivative::create(X, V, s);
                Form a = test::random_form(V);
                Form y = V->zeros();
                L->composed().apply(a, y);
                EXPECT_LT(test::diff_max(y, lie_apply(*L, a)), 1e-12 * (1 + y.norm_max())) << what;
                const Form v = test::random_form(V), w = test::random_form(V);
                const OpPtr J = L->jacobian(a);
                const Form closed = (*J)(v);
                a.set_exterior_values(test::TrigForm{n, k}.value(), test::components_kind(*V), {6});
                const OpPtr K = L->jacobian(a);
                const Form open = (*K)(v);
                EXPECT_LT(test::diff_max((*J)(v), open), 1e-12 * (1 + open.norm_max())) << what;
                EXPECT_GT(test::diff_max(closed, open), 1e-3 * open.norm_max()) << what;
                Form p = V->zeros(), q = V->zeros();
                J->apply_transpose(w, p);
                K->apply_transpose(w, q);
                EXPECT_LT(test::diff_max(p, q), 1e-12 * (1 + q.norm_max())) << what;
                // The velocities at the walls follow the field.
                X.scale(-1);
                Form z = lie_apply(*L, a);
                const auto fresh = LieDerivative::create(X, V, s);
                EXPECT_LT(test::diff_max(z, lie_apply(*fresh, a)), 1e-12 * (1 + z.norm_max())) << what;
            }
}

TEST(Inflow, DualHostedJacobianIsTheLinearPart)
{
    // With inflow data L_X(alpha + beta) - L_X(alpha) is linear in beta, and
    // the Jacobian holds it: the outflow boundary fluxes are linear in alpha,
    // the inflow ones depend on the data only.
    for (int n = 1; n <= 2; ++n)
        for (Orientation o : {Orientation::Straight, Orientation::Twisted}) {
            const auto M = test::make_manifold(n, 12, false, dual_for(o), 1, PETSC_COMM_WORLD, 3);
            const auto XS = vector_space(M, Rep::Vector);
            const Form X = velocity(XS, Constant{}.field(), Rep::Vector, true);
            for (int k = 1; k <= n; ++k)
                for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind()}) {
                    const auto V = M->space(k, o);
                    ASSERT_EQ(V->cells().complex, Complex::Dual);
                    const test::TrigForm w{n, k};
                    Form a = test::from_components(V, w.value(), {6});
                    a.set_exterior_values(w.value(), test::components_kind(*V), {6});
                    const Form b = test::random_form(V);
                    Form ab = a.copy();
                    ab.axpy(1, b);
                    const auto L = LieDerivative::create(X, V, s);
                    const Form La = lie_apply(*L, a);
                    Form diff = lie_apply(*L, ab);
                    diff.axpy(-1, La);
                    const OpPtr J = L->jacobian(a);
                    const Form jac = (*J)(b);
                    const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " " + s->name();
                    EXPECT_LT(test::diff_max(diff, jac), 1e-10 * (1 + diff.norm_max())) << what;
                    // Its matrix too.
                    Mat A = J->assemble();
                    Form y = V->zeros();
                    MatMult(A, b.global_vec(), y.global_vec());
                    EXPECT_LT(test::diff_max(y, jac), 1e-10 * (1 + jac.norm_max())) << what;
                    MatDestroy(&A);
                }
        }
}

TEST(Inflow, DualHostedDensitiesBalanceTheBoundaryFlux)
{
    // For an n-form hosted on the dual complex, L_X alpha = d i_X alpha
    // summed over all cells telescopes to the fluxes through the boundary
    // faces: with zero inflow data and X leaving through every face, mass
    // can only leave.
    const auto M = test::make_manifold(2, 16, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = vector_space(M, Rep::Vector);
    // Outward: X = x - 1/2 (a uniform expansion).
    const test::VectorField U = [](std::span<const Real> x, Real* v) {
        for (std::size_t a = 0; a < x.size(); ++a) v[a] = x[a] - 0.5;
    };
    const Form X = velocity(XS, U, Rep::Vector, true);
    const auto V = M->space(2, Orientation::Twisted);
    ASSERT_EQ(V->cells().complex, Complex::Dual);
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> out) { out[0] = 1; };
    Form a = V->from_function(one);
    a.set_exterior_values([](std::span<const Real>, std::span<Scalar> out) { out[0] = 0; });
    // Upwind: the centered reconstruction would read the zero data on the
    // outflow faces too.
    const Form La = lie_apply(*LieDerivative::create(X, V, ExtrusionScheme::upwind()), a);
    // d/dt mass = -sum L_X alpha = -(outflow through the boundary) = -div X |box| = -2.
    PetscScalar total;
    VecSum(La.global_vec(), &total);
    EXPECT_NEAR(total, 2, 1e-10);
}

namespace {

// The axes of the components of a k-form in n dimensions, as bit masks in the order of the components.
std::vector<unsigned> component_axes(int n, int k)
{
    if (k == 0) return {0u};
    if (k == 1) return n == 1 ? std::vector<unsigned>{1u} : n == 2 ? std::vector<unsigned>{1u, 2u}
                                                                   : std::vector<unsigned>{1u, 2u, 4u};
    return n == 2 ? std::vector<unsigned>{3u} : std::vector<unsigned>{3u, 5u, 6u};
}

FormFunction constant_form(int components, Scalar value)
{
    return [=](std::span<const Real>, std::span<Scalar> o) {
        for (int c = 0; c < components; ++c) o[c] = value;
    };
}

std::shared_ptr<const ExtrusionScheme> scheme_of(const std::string& spec, ExtrusionStencil st = ExtrusionStencil::Pencil)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.stencil = st;
    return ExtrusionScheme::create(o);
}

// J b by the assembled matrix of J.
Form apply_matrix(const OpPtr& J, const Form& b)
{
    Mat A = J->assemble();
    Form y = J->range()->zeros();
    MatMult(A, b.global_vec(), y.global_vec());
    MatDestroy(&A);
    return y;
}

} // namespace

TEST(Inflow, WallCellsReadTheirOwnValues)
{
    // A constant k-form with inflow data zero: the flow replaces it. With the
    // upwind reconstruction and a constant velocity
    // L_X alpha is u_a / h on the cells of an inflow wall normal to axis a
    // and zero away from the walls.
    for (int n = 1; n <= 3; ++n)
        for (Orientation o : {Orientation::Straight, Orientation::Twisted})
            for (Rep rep : reps)
                for (int k = 0; k < n; ++k) {
                    const PetscInt N = 12;
                    const auto M = test::make_manifold(n, N, false, primal_for(o), 1, PETSC_COMM_WORLD, 3);
                    const Constant U;
                    const Form X = velocity(vector_space(M, rep), U.field(), rep, true);
                    const auto V = M->space(k, o);
                    ASSERT_EQ(V->cells().complex, Complex::Primal);
                    const FormFunction one = constant_form(test::binomial(n, k), 1);
                    const FormFunction zero = constant_form(test::binomial(n, k), 0);
                    const FormFunction want = [&](std::span<const Real> x, std::span<Scalar> out) {
                        // The first cells inside an inflow boundary: half a cell for the axes a form's cells
                        // extend along, the wall itself for the others.
                        const auto axes = component_axes(n, k);
                        for (std::size_t c = 0; c < axes.size(); ++c) {
                            out[c] = 0;
                            for (int a = 0; a < n; ++a) {
                                const bool along = (axes[c] >> a) & 1u;
                                const Real d = U.c[a] > 0 ? x[a] : 1 - x[a];
                                if (d < (along ? 1.0 : 0.5) / N) out[c] += std::abs(U.c[a]) * N;
                            }
                        }
                    };
                    Form a = test::from_components(V, one, {1});
                    a.set_exterior_values(zero, test::components_kind(*V), {1});
                    const Form got = lie_apply(*LieDerivative::create(X, V, ExtrusionScheme::upwind()), a);
                    EXPECT_LT(test::diff_max(got, test::from_components(V, want, {1})), 1e-12 * N)
                        << n << "D k=" << k << (rep == Rep::Flux ? " flux" : " vector")
                        << (o == Orientation::Straight ? " straight" : " twisted");
                }
}

TEST(Inflow, DataReplaceTheInitialState)
{
    // The constant leaves through the open boundary, and at the end the form
    // is what enters: SSPRK3 with the Courant number 0.8 up to t = 3 L / u.
    for (int n = 1; n <= 2; ++n)
        for (int k = 0; k < n; ++k)
            for (const auto& s : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                const PetscInt N = 16;
                const auto M = test::make_manifold(n, N, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                                   s->stencil_width() + 1);
                Constant U;
                U.c[0] = 1;
                U.c[1] = -1;
                const Form X = velocity(vector_space(M, Rep::Flux), U.field(), Rep::Flux, true);
                const auto V = M->space(k, Orientation::Straight);
                const int nc = test::binomial(n, k);
                const Form want = test::from_components(V, constant_form(nc, 2), {1});
                Form a = test::from_components(V, constant_form(nc, 1), {1});
                a.set_exterior_values(constant_form(nc, 2), test::components_kind(*V), {1});
                const auto L = LieDerivative::create(X, V, s);
                const Real dt = 0.8 / (n * N);
                const Form a0 = a.copy();
                for (int step = 0; step * dt < 3; ++step) {
                    const Form old = a.copy();
                    a.axpy(-dt, lie_apply(*L, old));
                    a.set_exterior_values(a0);
                    Form b = a.copy();
                    b.axpy(-dt, lie_apply(*L, a));
                    a = old.copy();
                    a.scale(0.75);
                    a.axpy(0.25, b);
                    a.set_exterior_values(a0);
                    b = a.copy();
                    b.axpy(-dt, lie_apply(*L, a));
                    a = old.copy();
                    a.scale(Real(1) / 3);
                    a.axpy(Real(2) / 3, b);
                    a.set_exterior_values(a0);
                }
                EXPECT_LT(test::diff_max(a, want) / want.norm_max(), 1e-4) << n << "D k=" << k << " " << s->name();
            }
}

TEST(Inflow, PrimalHostedJacobiansHoldTheWallCells)
{
    // Pencils and blocks: the Jacobian against central
    // differences (with directions that move the cells in the boundary), its
    // matrix and its transpose; then the second derivative and its adjoint.
    struct Case {
        const char* spec;
        ExtrusionStencil st;
    };
    const Case cases[] = {{"centered", ExtrusionStencil::Pencil},
                          {"upwind", ExtrusionStencil::Pencil},
                          {"weno:5:jiang_shu:eps=1", ExtrusionStencil::Pencil},
                          {"weno:3:jiang_shu:eps=1", ExtrusionStencil::Block},
                          {"weno:5:jiang_shu:eps=1", ExtrusionStencil::Block}};
    for (int n = 1; n <= 3; ++n)
        for (const Case& c : cases) {
            if (n == 3 && std::string(c.spec) != "weno:3:jiang_shu:eps=1") continue;
            const auto s = scheme_of(c.spec, c.st);
            const PetscInt N = n == 1 ? 16 : n == 2 ? 10 : 6;
            const auto M = test::make_manifold(n, N, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                               s->stencil_width() + 1);
            const Form X = velocity(vector_space(M, Rep::Flux), Constant{}.field(), Rep::Flux, true);
            for (int k = 0; k < n; ++k) {
                const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " " + s->name() +
                                         (c.st == ExtrusionStencil::Block ? " block" : "");
                const auto V = M->space(k, Orientation::Straight);
                const test::TrigForm w{n, k};
                // Cochains of the size of the densities times the cells.
                const Real h = std::pow(Real(1) / N, k);
                Form a = test::from_components(V, w.value(), {6});
                a.axpy(0.3, test::from_components(V, test::TrigForm{n, k, {2, 1, 1}}.value(), {6})); // not the data
                a.set_exterior_values(w.value(), test::components_kind(*V), {6});
                Form v = test::random_form(V), u = test::random_form(V);
                v.scale(h);
                u.scale(h);
                const Form y = test::random_form(V);
                const auto L = LieDerivative::create(X, V, s);
                auto along = [&](const Form& at, const Form& dir, Real t) {
                    Form p = at.copy();
                    p.axpy(t, dir);
                    return lie_apply(*L, p);
                };
                // f'(0) by central differences with one Richardson extrapolation.
                auto central = [](const std::function<Form(Real)>& f) {
                    auto diff = [&](Real t) {
                        Form d = f(t);
                        d.axpy(-1, f(-t));
                        d.scale(1 / (2 * t));
                        return d;
                    };
                    Form d = diff(5e-5);
                    d.scale(Real(4) / 3);
                    d.axpy(Real(-1) / 3, diff(1e-4));
                    return d;
                };
                const OpPtr J = L->jacobian(a);
                const Form Jv = (*J)(v);
                if (L->has_exact_jacobian()) {
                    const Form fd = central([&](Real t) { return along(a, v, t); });
                    EXPECT_LT(test::diff_max(fd, Jv), 1e-4 * Jv.norm_max()) << what;
                }
                else ADD_FAILURE() << what << ": no exact Jacobian";
                for (const OpPtr& op : {J, L->approximate_jacobian(a)}) {
                    const Form opv = (*op)(v);
                    EXPECT_LT(test::diff_max(apply_matrix(op, v), opv), 1e-11 * opv.norm_max()) << what;
                    Form z = V->zeros();
                    op->apply_transpose(y, z);
                    const Real l = PetscRealPart(test::dot(opv, y)), r = PetscRealPart(test::dot(v, z));
                    EXPECT_NEAR(l, r, 1e-10 * (std::abs(l) + opv.norm_max() * y.norm_max())) << what;
                }
                Form sweep = V->zeros();
                L->apply_jacobian(a, v, sweep);
                EXPECT_LT(test::diff_max(sweep, Jv), 1e-11 * Jv.norm_max()) << what;
                Form zs = V->zeros(), zj = V->zeros();
                L->apply_jacobian_transpose(a, y, zs);
                J->apply_transpose(y, zj);
                EXPECT_LT(test::diff_max(zs, zj), 1e-11 * zj.norm_max()) << what;
                if (!L->has_second_derivative() || s->is_linear_in_form()) continue;
                Form H = V->zeros(), S = V->zeros();
                L->apply_second_derivative(a, v, u, H);
                const Form fd = central([&](Real t) {
                    Form p = a.copy();
                    p.axpy(t, v);
                    return (*L->jacobian(p))(u);
                });
                // In 3D the block weights have kinks, which random forms sit on.
                if (n < 3) EXPECT_LT(test::diff_max(fd, H), 1e-6 * H.norm_max()) << what << " second derivative";
                L->apply_second_derivative_transpose(a, v, y, S);
                const Real l = PetscRealPart(test::dot(H, y)), r = PetscRealPart(test::dot(u, S));
                EXPECT_NEAR(l, r, 1e-10 * (std::abs(l) + H.norm_max() * y.norm_max())) << what << " adjoint";
            }
        }
}

TEST(Inflow, WallCellsInTheReferenceAndTheVectorFieldJacobian)
{
    // Wall values that differ from the data, as d alpha reads them beside the walls, in the two operators that hold a
    // d alpha of their own: the reference state's (with the linear centered face values it changes nothing), and the
    // derivative in the vector field, along owned values.
    for (int n = 1; n <= 2; ++n)
        for (int k = 0; k < n; ++k) {
            const auto M = test::make_manifold(n, 12, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
            const auto V = M->space(k, Orientation::Straight);
            const auto XS = vector_space(M, Rep::Flux);
            Form X = velocity(XS, Constant{}.field(), Rep::Flux, true);
            const auto with_data = [&](const test::TrigForm& own, const test::TrigForm& data) {
                Form f = test::from_components(V, own.value(), {6});
                f.set_exterior_values(data.value(), test::components_kind(*V), {6});
                return f;
            };
            const test::TrigForm w{n, k}, z{n, k, {2, 1, 1}};
            const Form a = with_data(w, z), ref = with_data(z, w);
            const std::string what = std::to_string(n) + "D k=" + std::to_string(k);

            const auto centered = ExtrusionScheme::centered();
            LieOptions o;
            o.reference.form = &ref;
            const Form plain = lie_apply(*LieDerivative::create(X, V, centered), a);
            EXPECT_LT(test::diff_max(lie_apply(*LieDerivative::create(X, V, centered, o), a), plain), 1e-11 * plain.norm_max())
                << what;

            const auto L = LieDerivative::create(X, V, ExtrusionScheme::upwind());
            Form dX = test::random_form(XS);
            dX.scale(1e-3 * X.norm_max());
            const Form before = lie_apply(*L, a), J = (*L->vector_field_jacobian(a))(dX);
            X.axpy(1, dX); // no sample of the constant velocity changes its sign
            Form change = lie_apply(*L, a);
            change.axpy(-1, before);
            EXPECT_LT(test::diff_max(change, J), 1e-10 * before.norm_max()) << what;
        }
}
