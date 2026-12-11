// Reference states of the extrusion reconstructions (ReferenceState): the
// rule reads the deviation from a stored state and the reference adds its
// centered face values. The three properties of the well-balanced
// reconstruction (exact on the offset family, single valued at the
// reference with O(delta) response, design order of a smooth deviation over
// a rough reference), the structure of the Lie derivative with a reference,
// linearizations and their lifts, the operator contract and validation.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::string label(int n, const GridMapping& m, bool periodic, stag::AxisLayout layout, const std::string& what)
{
    return std::to_string(n) + "D " + test::mapping_name(m) + ", " + test::grid_label(periodic, layout) + ", " + what;
}

std::shared_ptr<const ExtrusionScheme> with(Reconstruction r, int order = 0,
                                            ExtrusionStencil stencil = ExtrusionStencil::Pencil, int velocity_order = 2)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    if (order) o.recon.order = order;
    if (r == Reconstruction::WENO && order == 5) o.recon.weights = WenoWeights::Z;
    o.stencil = stencil;
    o.velocity_order = velocity_order;
    return ExtrusionScheme::create(o);
}

// The rules the tests run: upwind, the WENO presets, the WENO family, TENO, and a block stencil.
std::vector<std::shared_ptr<const ExtrusionScheme>> schemes(int n)
{
    std::vector<std::shared_ptr<const ExtrusionScheme>> s = {
        ExtrusionScheme::upwind(),        ExtrusionScheme::weno(3),     ExtrusionScheme::weno(5),
        with(Reconstruction::WENO, 5),    with(Reconstruction::TENO, 6)};
    if (n >= 2) s.push_back(with(Reconstruction::WENO5, 0, ExtrusionStencil::Block));
    return s;
}

// A form whose density is the same constant c_I along every axis for each component I (the unit density mu of
// the offset family, scaled per component).
Form constant_density(const SpacePtr& V)
{
    return test::from_components(V, [](std::span<const Real>, std::span<Scalar> v) {
        for (std::size_t I = 0; I < v.size(); ++I) v[I] = 1.0 - 0.3 * Real(I);
    });
}

// Smooth exterior values (inflow data) of the reference, plus c times the unit densities of constant_density().
FormFunction inflow(Real c)
{
    return [c](std::span<const Real> x, std::span<Scalar> v) {
        for (std::size_t I = 0; I < v.size(); ++I) {
            Real s = 0.2 + 0.1 * Real(I);
            for (std::size_t a = 0; a < x.size(); ++a) s += std::sin(4.0 * x[a] + 0.7 * Real(a + I));
            v[I] = s + c * (1.0 - 0.3 * Real(I));
        }
    };
}

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

// True for forms whose dual cells are cut by a non-periodic boundary.
bool cut_cells(const FormSpace& V, bool periodic) { return !periodic && V.cells().complex == Complex::Dual; }

} // namespace

TEST(WellBalanced, NoReferenceIsUnchanged)
{
    // A null reference gives the operator without one, bit for bit.
    const auto M = test::make_manifold(2, 8, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Straight);
    const Form X = test::random_form(XS), a = test::random_form(V);
    const auto plain = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5));
    const auto none = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5), ReferenceState{});
    EXPECT_EQ(test::diff_max((*plain)(X, a), (*none)(X, a)), 0);
    EXPECT_EQ(none->reference().form, nullptr);
    EXPECT_TRUE(InteriorProduct::create(XS, V, ExtrusionScheme::upwind(), ReferenceState{})->is_linear_in_right());
}

TEST(WellBalanced, OffsetFamilyIsExact)
{
    // Property 1: at alpha = alpha_ref + c mu, mu of constant density, every
    // rule gives the centered face values of alpha, from either upwind side
    // (the random flux takes both signs), so i_X alpha is the centered
    // interior product of alpha. c = 0 is property 2 at the reference. Every
    // degree, both mappings and orientations, every grid kind, pencils and
    // blocks. On bounded grids the inflow data are of the same family.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                if (n == 3 && layout != stag::AxisLayout::UniformPrimal) continue;
                const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD,
                                                   4, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 1; k <= n; ++k)
                    for (Orientation O : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->space(k, O);
                        Form ref = test::random_form(V);
                        if (!periodic) ref.set_exterior_values(inflow(0), test::components_kind(*V));
                        const Form mu = constant_density(V);
                        const auto centered = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
                        for (const auto& s : schemes(n)) {
                            if (!s->supports(VectorRepresentation::Flux, V->type(), M->mapping())) continue;
                            SCOPED_TRACE(label(n, m, periodic, layout, "k=" + std::to_string(k) + " " + std::string(O == Orientation::Straight ? "straight" : "twisted") +
                                                                          " " + s->name()));
                            std::shared_ptr<const InteriorProduct> ip;
                            try {
                                ip = InteriorProduct::create(XS, V, s, ReferenceState{&ref});
                            } catch (const TypeError&) {
                                continue; // the stencil does not support this grid
                            }
                            for (Real c : {0.0, 0.7, -2.5}) {
                                Form a = ref.copy();
                                a.axpy(c, mu);
                                // Inflow data of the same family: those of the reference plus c mu.
                                if (!periodic) a.set_exterior_values(inflow(c), test::components_kind(*V));
                                EXPECT_LT(rel_diff((*ip)(X, a), (*centered)(X, a)), 1e-12) << "c = " << c;
                            }
                        }
                    }
            }
}

TEST(WellBalanced, ResponseIsLinearInThePerturbation)
{
    // Property 2: at alpha_ref + delta p the face values move from those of
    // the reference by exactly delta times those at alpha_ref + p (the
    // weights see the deviation and are scale invariant), so the residual of
    // a perturbed rest state is O(delta) for every rule.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, GridMapping::twisted_on_primal(), 1,
                                               PETSC_COMM_WORLD, 4, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS), ref = test::random_form(V), p = test::random_form(V);
            for (const auto& s : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(3), ExtrusionScheme::weno(5)}) {
                SCOPED_TRACE(label(n, GridMapping::twisted_on_primal(), periodic, layout, s->name()));
                const auto ip = InteriorProduct::create(XS, V, s, ReferenceState{&ref});
                const Form t0 = (*ip)(X, ref);
                Form a1 = ref.copy();
                a1.axpy(1, p);
                Form d1 = (*ip)(X, a1);
                d1.axpy(-1, t0);
                for (Real delta : {1e-3, 1e-6}) {
                    Form a = ref.copy();
                    a.axpy(delta, p);
                    Form d = (*ip)(X, a);
                    d.axpy(-1, t0);
                    d.scale(1 / delta);
                    EXPECT_LT(test::diff_max(d, d1), 1e-7 * std::max<Real>(1, d1.norm_max())) << "delta = " << delta;
                }
            }
        }
}

TEST(WellBalanced, SmoothDeviationOverRoughReferenceKeepsTheOrder)
{
    // Property 3: a smooth deviation over a random (rough) reference is
    // reconstructed at the design order of the rule, because the weights
    // see the deviation only. Without the reference the error does not
    // converge. 1D periodic, constant velocity, so the face value of the
    // deviation is its point value.
    const test::VectorField u = [](std::span<const Real>, Real* v) { v[0] = 1; };
    const FormFunction w = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = std::sin(2 * test::pi * x[0]) + 0.5 * std::cos(6 * test::pi * x[0]); };
    for (int order : {3, 5}) {
        std::vector<Real> err, err_plain;
        for (PetscInt N : {32, 64, 128}) {
            const auto M = test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
            const auto XS = M->space(0, Orientation::Twisted);
            const auto V = M->space(1, Orientation::Straight);
            const Form X = XS->from_vector_field(test::vector_of(u, 1), FieldKind::NMinusOneForm);
            const Form ref = test::random_form(V);
            Form a = test::from_components(V, w, {6});
            a.axpy(1, ref);
            // The target: the centered face values of the reference plus the exact ones of the deviation.
            Form target = (*InteriorProduct::create(XS, V, ExtrusionScheme::centered()))(X, ref);
            target.axpy(1, M->space(0, Orientation::Straight)->from_function(test::interior_of(u, w, 1, 1)));
            const auto s = ExtrusionScheme::weno(order);
            err.push_back(test::diff_max((*InteriorProduct::create(XS, V, s, ReferenceState{&ref}))(X, a), target));
            err_plain.push_back(test::diff_max((*InteriorProduct::create(XS, V, s))(X, a), target));
        }
        for (std::size_t i = 1; i < err.size(); ++i) {
            const Real rate = std::log2(err[i - 1] / err[i]);
            EXPECT_GT(rate, order - 0.6) << "WENO" << order << " with reference: " << err[i - 1] << " -> " << err[i];
        }
        EXPECT_GT(err_plain.back(), 1e-2) << "WENO" << order << " without reference";
    }
}

TEST(WellBalanced, LinearizationAndLift)
{
    // The map is affine with a reference: linearization(X, alpha) applied to
    // alpha plus linearization_lift() is apply(); for the centered and upwind
    // rules the linearization is the plain operator's fix_left(X). The
    // derivative in X (approximate_jacobian_left) applied to X gives apply()
    // (sign switch). Contract of both linear maps.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            if (n == 3 && layout != stag::AxisLayout::UniformPrimal) continue;
            const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, 3, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = test::random_form(XS);
            for (int k = 1; k <= n; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                const Form ref = test::random_form(V), a = test::random_form(V);
                for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                    const std::string what = label(n, GridMapping::straight_on_primal(), periodic, layout,
                                                   "k=" + std::to_string(k) + " " + s->name());
                    SCOPED_TRACE(what);
                    const auto ip = InteriorProduct::create(XS, V, s, ReferenceState{&ref});
                    EXPECT_FALSE(ip->is_linear_in_right());
                    EXPECT_THROW((void)ip->fix_left(X), TypeError);
                    const Form t = (*ip)(X, a);
                    Form r = ip->linearization_lift(X, a);
                    r.axpy(1, (*ip->linearization(X, a))(a));
                    EXPECT_LT(rel_diff(r, t), 1e-12) << "linearization + lift";
                    if (s->is_linear_in_form())
                        EXPECT_LT(rel_diff((*ip->linearization(X, a))(ref),
                                           (*InteriorProduct::create(XS, V, s)->fix_left(X))(ref)),
                                  1e-12)
                            << "linear part";
                    const OpPtr J = ip->approximate_jacobian_left(X, a);
                    EXPECT_LT(rel_diff((*J)(X), t), 1e-12) << "derivative in X applied to X";
                    test::check_linear_contract(ip->linearization(X, a), what + " linearization");
                    test::check_linear_contract(J, what + " derivative in X");
                }
            }
        }
}

TEST(WellBalanced, LieDerivativeStructure)
{
    // With a reference: L_X alpha_ref is the centered Lie derivative of the
    // reference for every rule; d L_X = L_X d (the form's reference and d of
    // it); L_X f = i_X df for 0-forms; n-forms are conserved on periodic
    // grids. Forms without cut cells.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                if (n == 3 && layout != stag::AxisLayout::UniformPrimal) continue;
                const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD, 4, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 0; k <= n; ++k)
                    for (Orientation O : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->space(k, O);
                        if (cut_cells(*V, periodic)) continue;
                        const Form ref = test::random_form(V), a = test::random_form(V);
                        const auto Lc = LieDerivative::create(X, V, ExtrusionScheme::centered());
                        for (const auto& s : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                            SCOPED_TRACE(label(n, m, periodic, layout, "k=" + std::to_string(k) + " " + std::string(O == Orientation::Straight ? "straight" : "twisted") +
                                                                          " " + s->name()));
                            LieOptions lo;
                            lo.reference.form = &ref;
                            const auto L = LieDerivative::create(X, V, s, lo);
                            EXPECT_LT(rel_diff((*L)(ref), (*Lc)(ref)), 1e-12) << "at the reference";
                            if (k < n) {
                                const auto d = ExteriorDerivative::create(V);
                                const Form dref = (*d)(ref);
                                LieOptions lo1;
                                lo1.reference.form = &dref;
                                const auto L1 = LieDerivative::create(X, d->range(), s, lo1);
                                EXPECT_LT(rel_diff((*d)((*L)(a)), (*L1)((*d)(a))), 1e-11) << "d L = L d";
                                if (k == 0) {
                                    const auto ik = InteriorProduct::create(XS, d->range(), s, ReferenceState{&dref});
                                    EXPECT_LT(rel_diff((*L)(a), (*ik)(X, (*d)(a))), 1e-12) << "L f = i df";
                                }
                            }
                            if (k == n && periodic) {
                                Form one = V->zeros();
                                VecSet(one.global_vec(), 1);
                                PetscScalar sum;
                                VecDot((*L)(a).global_vec(), one.global_vec(), &sum);
                                EXPECT_LT(std::abs(sum), 1e-13 * Real(V->global_size()) * std::max<Real>(1, (*L)(a).norm_max()))
                                    << "conservation";
                            }
                        }
                    }
            }
}

TEST(WellBalanced, LieDerivativeJacobians)
{
    // The Jacobian is the linear part: applied to alpha plus the lift it
    // gives apply() (no inflow data); for the centered and upwind rules it is
    // the Jacobian of the operator without a reference, so has_exact_jacobian()
    // does not change. The reference is followed when it changes. Contract.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, 4, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = test::random_form(XS);
            for (int k = 0; k <= n; ++k) {
                const auto V = M->space(k, Orientation::Straight);
                Form ref = test::random_form(V);
                const Form a = test::random_form(V), v = test::random_form(V);
                for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                    const std::string what = label(n, GridMapping::straight_on_primal(), periodic, layout,
                                                   "Lie k=" + std::to_string(k) + " " + s->name());
                    SCOPED_TRACE(what);
                    LieOptions lo;
                    lo.reference.form = &ref;
                    const auto L = LieDerivative::create(X, V, s, lo);
                    const auto Lp = LieDerivative::create(X, V, s);
                    EXPECT_EQ(L->has_exact_jacobian(), s->is_linear_in_form());
                    test::check_nonlinear_contract(*L, a, what);
                    if (s->is_linear_in_form())
                        EXPECT_LT(rel_diff((*L->jacobian(a))(v), (*Lp->jacobian(a))(v)), 1e-12) << "linear part";
                    // Picard: L(alpha) = J(alpha) alpha + L(alpha) - J(alpha) alpha with the lift from the
                    // interior products; checked through the affine identity L(a) - L(ref) = J (a - ref) for the
                    // linear rules.
                    if (s->is_linear_in_form()) {
                        Form dl = (*L)(a);
                        dl.axpy(-1, (*L)(ref));
                        Form da = a.copy();
                        da.axpy(-1, ref);
                        EXPECT_LT(rel_diff(dl, (*L->jacobian(a))(da)), 1e-12) << "affine";
                    }
                    // A change of the reference is seen (d alpha_ref is refreshed).
                    const Form before = (*L)(a);
                    Form ref2 = test::random_form(V);
                    VecCopy(ref2.global_vec(), ref.global_vec());
                    const auto Lfresh = LieDerivative::create(X, V, s, lo);
                    EXPECT_LT(rel_diff((*L)(a), (*Lfresh)(a)), 1e-14) << "reference followed";
                    if (!s->is_bilinear()) EXPECT_GT(test::diff_max((*L)(a), before), 1e-6);
                }
            }
        }
}

TEST(WellBalanced, Validation)
{
    const auto M = test::make_manifold(2, 6, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Straight);
    const auto W = M->space(1, Orientation::Straight);
    const Form X = test::random_form(XS);
    const Form ref = test::random_form(V), wrong = test::random_form(W);
    ExtrusionScheme::Options bounded;
    bounded.reconstruction = Reconstruction::WENO5;
    bounded.bound = FaceBound::Positive;
    EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::weno(5), ReferenceState{&wrong}), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded), ReferenceState{&ref}),
                 TypeError);
    // Natural boundary data (on the extended dual cells of a dual-hosted form).
    const auto TD = M->space(2, Orientation::Twisted);
    Form with_data = test::random_form(TD);
    with_data.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1; }, test::components_kind(*TD));
    EXPECT_THROW((void)InteriorProduct::create(XS, TD, ExtrusionScheme::weno(5), ReferenceState{&with_data}), TypeError);

    LieOptions lo;
    lo.reference.form = &wrong;
    EXPECT_THROW((void)LieDerivative::create(X, V, ExtrusionScheme::weno(5), lo), TypeError);
    lo.reference.form = &ref;
    EXPECT_THROW((void)LieDerivative::create(X, V, ExtrusionScheme::create(bounded), lo), TypeError);
    Form rho = test::random_form(V);
    LieOptions mr = lo;
    mr.mixing_ratio = MixingRatio{&rho};
    EXPECT_THROW((void)LieDerivative::create(X, V, ExtrusionScheme::weno(5), mr), TypeError);
    // Twisted n-forms are dual hosted under straight_on_primal: cut cells on a bounded grid.
    const auto T = M->space(2, Orientation::Twisted);
    const Form tref = test::random_form(T);
    LieOptions cut;
    cut.reference.form = &tref;
    EXPECT_THROW((void)LieDerivative::create(X, T, ExtrusionScheme::weno(5), cut), TypeError);
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::weno(5), ReferenceState{&ref});
    EXPECT_NE(ip->name().find("reference"), std::string::npos);
}
