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

// A positive form (values in [1, 3]).
Form positive_form(const SpacePtr& V)
{
    Form f = test::random_form(V);
    VecShift(f.global_vec(), 2);
    return f;
}

// The centered face densities of beta, scaled by one number per face (the same for every beta): the centered
// interior product along the unit flux (value 1 on every face).
Form centered_faces(const SpacePtr& XS, const Form& beta)
{
    Form one = XS->zeros();
    one.fill(1);
    return (*InteriorProduct::create(XS, beta.space_ptr(), ExtrusionScheme::centered()))(one, beta);
}

// The face-by-face quotient a / b.
Form quotient(const Form& a, const Form& b)
{
    Form q = a.copy();
    VecPointwiseDivide(q.global_vec(), a.global_vec(), b.global_vec());
    return q;
}

// The face-by-face product f a.
Form scaled(const Form& f, const Form& a)
{
    Form q = a.copy();
    VecPointwiseMult(q.global_vec(), f.global_vec(), a.global_vec());
    return q;
}

// (alpha_ref / rho_ref + c) rho, cell by cell, with exterior values of the same family where the three have them.
Form ratio_family(const Form& ref, const Form& ref_carrier, const Form& rho, Real c)
{
    Form a = ref.copy();
    VecPointwiseDivide(a.global_vec(), ref.global_vec(), ref_carrier.global_vec());
    VecShift(a.global_vec(), c);
    VecPointwiseMult(a.global_vec(), a.global_vec(), rho.global_vec());
    if (ref.has_exterior_values() && ref_carrier.has_exterior_values() && rho.has_exterior_values()) {
        Vec e = a.exterior_vec_mut();
        PetscInt m = 0;
        VecGetLocalSize(e, &m);
        const PetscScalar *r, *rc, *p;
        PetscScalar* out;
        VecGetArrayRead(ref.exterior_vec(), &r);
        VecGetArrayRead(ref_carrier.exterior_vec(), &rc);
        VecGetArrayRead(rho.exterior_vec(), &p);
        VecGetArray(e, &out);
        for (PetscInt i = 0; i < m; ++i) out[i] = rc[i] != 0 ? (r[i] / rc[i] + c) * p[i] : 0;
        VecRestoreArray(e, &out);
        VecRestoreArrayRead(rho.exterior_vec(), &p);
        VecRestoreArrayRead(ref_carrier.exterior_vec(), &rc);
        VecRestoreArrayRead(ref.exterior_vec(), &r);
    }
    return a;
}

// Positive smooth exterior values (inflow data) with a phase.
FormFunction positive_inflow(Real phase)
{
    return [phase](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(3.0 * x[a] + phase + 0.4 * Real(a));
        v[0] = s;
    };
}

// The twisted scalar n-forms of a mapping and grid, primal hosted (no cut cells) unless periodic.
bool ratio_grid(const GridMapping& m, bool periodic)
{
    return periodic || m == GridMapping::twisted_on_primal();
}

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
                    EXPECT_TRUE(L->has_exact_jacobian());
                    EXPECT_TRUE(Lp->has_exact_jacobian());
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
    // A FaceBound with a reference: n-forms only (see test_reference_limiters.cpp).
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded), ReferenceState{&ref}));
    EXPECT_THROW((void)InteriorProduct::create(XS, W, ExtrusionScheme::create(bounded), ReferenceState{&wrong}),
                 TypeError);
    // Natural boundary data (on the extended dual cells of a dual-hosted form).
    const auto TD = M->space(2, Orientation::Twisted);
    Form with_data = test::random_form(TD);
    with_data.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1; }, test::components_kind(*TD));
    EXPECT_THROW((void)InteriorProduct::create(XS, TD, ExtrusionScheme::weno(5), ReferenceState{&with_data}), TypeError);

    LieOptions lo;
    lo.reference.form = &wrong;
    EXPECT_THROW((void)LieDerivative::create(X, V, ExtrusionScheme::weno(5), lo), TypeError);
    LieOptions lw;
    lw.reference.form = &wrong;
    EXPECT_THROW((void)LieDerivative::create(X, W, ExtrusionScheme::create(bounded), lw), TypeError);
    lo.reference.form = &ref;
    EXPECT_NO_THROW((void)LieDerivative::create(X, V, ExtrusionScheme::create(bounded), lo));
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

TEST(WellBalanced, RatioFamilyIsExact)
{
    // Property 1 of a ratio reference: at alpha = (alpha_ref / rho_ref + c) rho, for any positive carrier rho,
    // i_X alpha is (sigma_f + c) times the scheme's transport of rho, sigma_f the centered face ratio of the
    // reference. c = 0 is the reference ratio itself. Both mappings, every grid kind (no cut cells), pencils
    // and blocks, without and with inflow data of the same family.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                if (n == 3 && layout != stag::AxisLayout::UniformPrimal) continue;
                if (!ratio_grid(m, periodic)) continue;
                const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD, 4, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const auto V = M->space(n, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (bool data : {false, true}) {
                    if (data && periodic) continue;
                    Form ref = test::random_form(V), ref_rho = positive_form(V), rho = positive_form(V);
                    if (data) {
                        ref.set_exterior_values(inflow(0), test::components_kind(*V));
                        ref_rho.set_exterior_values(positive_inflow(0.3), test::components_kind(*V));
                        rho.set_exterior_values(positive_inflow(1.1), test::components_kind(*V));
                    }
                    const Form sigma_f = quotient(centered_faces(XS, ref), centered_faces(XS, ref_rho));
                    std::vector<std::shared_ptr<const ExtrusionScheme>> rules = schemes(n);
                    rules.push_back(ExtrusionScheme::centered());
                    for (const auto& s : rules) {
                        SCOPED_TRACE(label(n, m, periodic, layout, s->name() + (data ? " with inflow data" : "")));
                        std::shared_ptr<const InteriorProduct> ip;
                        try {
                            ip = InteriorProduct::create(XS, V, s, MixingRatio{&rho},
                                                         ReferenceState{&ref, ReferenceFace::Centered, &ref_rho});
                        } catch (const TypeError&) {
                            continue; // the stencil does not support this grid
                        }
                        const Form t_rho = (*InteriorProduct::create(XS, V, s))(X, rho);
                        // The multi-resolution weights of the blocks are not scale invariant (tau / (beta + eps)
                        // has degree 2), so on blocks the family is exact at c = 0 only.
                        const bool invariant = s->options().stencil == ExtrusionStencil::Pencil;
                        for (Real c : {0.0, 0.7, -2.5}) {
                            if (c != 0 && !invariant) continue;
                            const Form a = ratio_family(ref, ref_rho, rho, c);
                            Form f = sigma_f.copy();
                            VecShift(f.global_vec(), c);
                            EXPECT_LT(rel_diff((*ip)(X, a), scaled(f, t_rho)), 1e-12) << "c = " << c;
                        }
                    }
                }
            }
}

TEST(WellBalanced, SuppliedFaces)
{
    // Supplied face values equal to the centered ones give the operator with ReferenceFace::Centered (offset
    // and ratio references, n-forms of both orientations); at the reference the supplied offset is the face
    // value times the centered transport of the unit density, and the supplied ratio the face ratio times the
    // scheme's transport of the carrier, whatever the face values.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : mappings)
            for (const auto& [periodic, layout] : test::grid_kinds) {
                if (n == 3 && layout != stag::AxisLayout::UniformPrimal) continue;
                const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD, 4, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (Orientation O : {Orientation::Straight, Orientation::Twisted}) {
                    const auto V = M->space(n, O);
                    if (cut_cells(*V, periodic)) continue;
                    const Form arbitrary = test::random_form(M->space(n - 1, O));
                    Form ref = test::random_form(V);
                    if (!periodic) ref.set_exterior_values(inflow(0), test::components_kind(*V));
                    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; };
                    Form mu = test::from_components(V, one);
                    if (!periodic) mu.set_exterior_values(one, test::components_kind(*V));
                    const Form r_f = quotient(centered_faces(XS, ref), centered_faces(XS, mu));
                    const Form a = test::random_form(V);
                    for (const auto& s : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                        SCOPED_TRACE(label(n, m, periodic, layout,
                                           std::string(O == Orientation::Straight ? "straight " : "twisted ") +
                                               s->name()));
                        const auto centered = InteriorProduct::create(XS, V, s, ReferenceState{&ref});
                        const auto supplied = InteriorProduct::create(
                            XS, V, s, ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &r_f});
                        EXPECT_LT(rel_diff((*supplied)(X, a), (*centered)(X, a)), 1e-12) << "offset";
                        const auto other = InteriorProduct::create(
                            XS, V, s, ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &arbitrary});
                        const Form tmu = (*InteriorProduct::create(XS, V, ExtrusionScheme::centered()))(X, mu);
                        EXPECT_LT(rel_diff((*other)(X, ref), scaled(arbitrary, tmu)), 1e-12) << "offset at the reference";
                        const Form J = (*other->approximate_jacobian_left(X, a))(X);
                        EXPECT_LT(rel_diff(J, (*other)(X, a)), 1e-12) << "offset: derivative in X applied to X";
                        if (O != Orientation::Twisted || !ratio_grid(m, periodic)) continue;
                        const Form rho = positive_form(V);
                        const Form ref_rho = positive_form(V);
                        const Form sigma_f = quotient(centered_faces(XS, ref), centered_faces(XS, ref_rho));
                        Form ref_free = ref.copy();
                        ref_free.clear_exterior_values();
                        const auto rc = InteriorProduct::create(
                            XS, V, s, MixingRatio{&rho}, ReferenceState{&ref_free, ReferenceFace::Centered, &ref_rho});
                        const Form sigma_free = quotient(centered_faces(XS, ref_free), centered_faces(XS, ref_rho));
                        const auto rs = InteriorProduct::create(
                            XS, V, s, MixingRatio{&rho},
                            ReferenceState{&ref_free, ReferenceFace::Supplied, &ref_rho, &sigma_free});
                        EXPECT_LT(rel_diff((*rs)(X, a), (*rc)(X, a)), 1e-12) << "ratio";
                        const auto ro = InteriorProduct::create(
                            XS, V, s, MixingRatio{&rho},
                            ReferenceState{&ref_free, ReferenceFace::Supplied, &ref_rho, &arbitrary});
                        const Form t_rho = (*InteriorProduct::create(XS, V, s))(X, rho);
                        EXPECT_LT(rel_diff((*ro)(X, ratio_family(ref_free, ref_rho, rho, 0)), scaled(arbitrary, t_rho)),
                                  1e-12)
                            << "ratio at the reference";
                        (void)sigma_f;
                    }
                }
            }
}

TEST(WellBalanced, RatioLinearizationAndLift)
{
    // A ratio reference: linearization plus lift is apply(), the linear part of the upwind rule is the plain
    // operator's fix_left(X) (the carrier fixed), the derivative in X applied to X is apply(), the reference
    // and the carrier are followed when they change, and the contracts of both linear maps and of the Lie
    // derivative hold.
    for (int n = 1; n <= 2; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto m = GridMapping::twisted_on_primal();
            const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD, 4, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS);
            Form ref = test::random_form(V), ref_rho = positive_form(V), rho = positive_form(V);
            const Form a = test::random_form(V), v = test::random_form(V);
            for (const auto& s : {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(5)}) {
                const std::string what = label(n, m, periodic, layout, "ratio " + s->name());
                SCOPED_TRACE(what);
                const ReferenceState rs{&ref, ReferenceFace::Centered, &ref_rho};
                const auto ip = InteriorProduct::create(XS, V, s, MixingRatio{&rho}, rs);
                EXPECT_FALSE(ip->is_linear_in_right());
                EXPECT_NE(ip->name().find("ratio reference"), std::string::npos);
                const Form t = (*ip)(X, a);
                Form r = ip->linearization_lift(X, a);
                r.axpy(1, (*ip->linearization(X, a))(a));
                EXPECT_LT(rel_diff(r, t), 1e-12) << "linearization + lift";
                if (s->is_linear_in_form())
                    EXPECT_LT(rel_diff((*ip->linearization(X, a))(v), (*InteriorProduct::create(XS, V, s)->fix_left(X))(v)),
                              1e-12)
                        << "linear part";
                const OpPtr J = ip->approximate_jacobian_left(X, a);
                EXPECT_LT(rel_diff((*J)(X), t), 1e-12) << "derivative in X applied to X";
                test::check_linear_contract(ip->linearization(X, a), what + " linearization");
                test::check_linear_contract(J, what + " derivative in X");
                LieOptions lo;
                lo.mixing_ratio = MixingRatio{&rho};
                lo.reference = rs;
                const auto L = LieDerivative::create(X, V, s, lo);
                EXPECT_LT(rel_diff((*L)(a), (*ExteriorDerivative::create(XS))(t)), 1e-12) << "L = d i_X";
                test::check_nonlinear_contract(*L, a, what + " Lie");
                if (periodic) {
                    Form one = V->zeros();
                    VecSet(one.global_vec(), 1);
                    PetscScalar sum;
                    const Form La = (*L)(a);
                    VecDot(La.global_vec(), one.global_vec(), &sum);
                    EXPECT_LT(std::abs(sum), 1e-13 * Real(V->global_size()) * std::max<Real>(1, La.norm_max()))
                        << "conservation";
                }
                // Changes of the reference and of the carrier are seen.
                const Form before = (*ip)(X, a);
                Form ref2 = test::random_form(V), rho2 = positive_form(V);
                VecCopy(ref2.global_vec(), ref.global_vec());
                VecCopy(rho2.global_vec(), rho.global_vec());
                const auto fresh = InteriorProduct::create(XS, V, s, MixingRatio{&rho}, rs);
                EXPECT_LT(rel_diff((*ip)(X, a), (*fresh)(X, a)), 1e-14) << "reference and carrier followed";
                EXPECT_LT(rel_diff((*J)(X), (*fresh->approximate_jacobian_left(X, a))(X)), 1e-12)
                    << "Jacobian follows";
                EXPECT_GT(test::diff_max((*ip)(X, a), before), 1e-6);
            }
        }
}

TEST(WellBalanced, RatioValidation)
{
    const auto M = test::make_manifold(2, 6, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const auto W = M->space(1, Orientation::Straight);
    const Form X = test::random_form(XS);
    const Form ref = test::random_form(V), rho = positive_form(V), ref_rho = positive_form(V);
    const Form wrong = test::random_form(W), faces = test::random_form(XS);
    const auto weno = ExtrusionScheme::weno(5);
    const ReferenceState ratio{&ref, ReferenceFace::Centered, &ref_rho};
    // A ratio reference needs a mixing ratio, and a mixing ratio a ratio reference.
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, ratio), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, MixingRatio{}, ratio), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, MixingRatio{&rho}, ReferenceState{&ref}), TypeError);
    // Bounds: with an upwind-biased scheme on pencils (see test_reference_limiters.cpp); a FaceBound needs them.
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, weno, MixingRatio{&rho, 0.0, 1.0}, ratio));
    EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::centered(), MixingRatio{&rho, 0.0, 1.0}, ratio),
                 TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, MixingRatio{&rho, 1.0, 0.0}, ratio), Error);
    {
        ExtrusionScheme::Options bounded;
        bounded.reconstruction = Reconstruction::WENO5;
        bounded.bound = FaceBound::Positive;
        EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded), MixingRatio{&rho}, ratio),
                     TypeError);
        EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded),
                                                      MixingRatio{&rho, 0.0}, ratio));
    }
    // A carrier in the wrong space, degrees other than n.
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, MixingRatio{&rho},
                                               ReferenceState{&ref, ReferenceFace::Centered, &wrong}),
                 TypeError);
    const Form wref = test::random_form(W), wrho = positive_form(W);
    EXPECT_THROW((void)InteriorProduct::create(XS, W, weno, MixingRatio{&wrho},
                                               ReferenceState{&wref, ReferenceFace::Centered, &wrho}),
                 TypeError);
    // Supplied faces: missing, in the wrong space, on degrees other than n, or given with centered faces.
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, ReferenceState{&ref, ReferenceFace::Supplied}), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, ReferenceState{&ref, ReferenceFace::Supplied, nullptr, &ref}),
                 TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, W, weno, ReferenceState{&wref, ReferenceFace::Supplied, nullptr,
                                                                           &faces}),
                 TypeError);
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, ReferenceState{&ref, ReferenceFace::Centered, nullptr, &faces}),
                 TypeError);
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, weno, ReferenceState{&ref, ReferenceFace::Supplied, nullptr,
                                                                              &faces}));
    // Inflow data of some of the four forms only.
    Form a = test::random_form(V);
    a.set_exterior_values(positive_inflow(0), test::components_kind(*V));
    const auto ip = InteriorProduct::create(XS, V, weno, MixingRatio{&rho}, ratio);
    EXPECT_THROW((void)(*ip)(X, a), Error);
    // The Lie derivative.
    LieOptions lo;
    lo.reference = ratio;
    EXPECT_THROW((void)LieDerivative::create(X, V, weno, lo), TypeError);
    lo.mixing_ratio = MixingRatio{&rho};
    EXPECT_NO_THROW((void)LieDerivative::create(X, V, weno, lo));
    LieOptions lw;
    lw.reference = ReferenceState{&wref, ReferenceFace::Supplied, nullptr, &faces};
    EXPECT_THROW((void)LieDerivative::create(X, W, weno, lw), TypeError);
}

TEST(WellBalanced, ReferenceFaceOrder)
{
    // A smooth perturbation moving over a smooth reference: the reference is carried with its centered face
    // values, so their order (ReferenceState::face_order) caps the error, here with a WENO5 deviation: 2, 4
    // and 6 give about 2, 4 and 5. 1D periodic, unit velocity, against the exact interior product. The same for a
    // ratio reference with centered face ratios.
    const test::VectorField u = [](std::span<const Real>, Real* v) { v[0] = 1; };
    const FormFunction rf = [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 2 + std::sin(2 * test::pi * x[0]) + 0.3 * std::cos(4 * test::pi * x[0]);
    };
    const FormFunction pf = [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 0.1 * std::sin(6 * test::pi * x[0] + 0.4);
    };
    const FormFunction af = [&](std::span<const Real> x, std::span<Scalar> v) {
        Scalar r[1], p[1];
        rf(x, r);
        pf(x, p);
        v[0] = r[0] + p[0];
    };
    const FormFunction cf = [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 1.5 + 0.5 * std::cos(2 * test::pi * x[0] + 1.0);
    };
    for (bool ratio : {false, true})
        for (int order : {2, 4, 6}) {
            std::vector<Real> err;
            for (PetscInt N : {32, 64, 128}) {
                const auto M =
                    test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
                const auto XS = M->space(0, Orientation::Twisted);
                const auto V = M->space(1, ratio ? Orientation::Twisted : Orientation::Straight);
                const Form X = XS->from_vector_field(test::vector_of(u, 1), FieldKind::NMinusOneForm);
                const Form ref = test::from_components(V, rf, {6}), a = test::from_components(V, af, {6});
                const Form rho = test::from_components(V, cf, {6});
                ReferenceState rs{&ref};
                rs.face_order = order;
                if (ratio) rs.carrier = &rho;
                const auto ip = ratio ? InteriorProduct::create(XS, V, ExtrusionScheme::weno(5), MixingRatio{&rho}, rs)
                                      : InteriorProduct::create(XS, V, ExtrusionScheme::weno(5), rs);
                const Form want = test::from_components(ip->range(), test::interior_of(u, af, 1, 1), {6});
                err.push_back(test::diff_max((*ip)(X, a), want) / want.norm_max());
            }
            const Real rate = std::log2(err[1] / err[2]);
            PetscPrintf(PETSC_COMM_WORLD, "%s reference faces of order %d: %.3e %.3e %.3e rate %.2f\n",
                        ratio ? "ratio" : "offset", order, double(err[0]), double(err[1]), double(err[2]),
                        double(rate));
            EXPECT_GT(rate, std::min(order, 5) - 0.5) << (ratio ? "ratio" : "offset") << " order " << order;
        }
}

TEST(WellBalanced, ReferenceFaceOrderValidation)
{
    const auto M = test::make_manifold(1, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    const auto XS = M->space(0, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const Form ref = test::random_form(V), faces = test::random_form(XS);
    const auto weno = ExtrusionScheme::weno(3);
    ReferenceState rs{&ref};
    rs.face_order = 3;
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, rs), TypeError);
    rs.face_order = 4;
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, weno, rs));
    EXPECT_NE(InteriorProduct::create(XS, V, weno, rs)->name().find("order 4"), std::string::npos);
    // The halo must hold the stencil.
    rs.face_order = 6;
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, rs), TypeError);
    // Supplied faces have no order.
    ReferenceState sup{&ref, ReferenceFace::Supplied, nullptr, &faces};
    sup.face_order = 4;
    EXPECT_THROW((void)InteriorProduct::create(XS, V, weno, sup), TypeError);
    // The Lie derivative passes it on.
    const Form X = test::random_form(XS);
    LieOptions lo;
    lo.reference = rs;
    EXPECT_THROW((void)LieDerivative::create(X, V, weno, lo), TypeError);
    lo.reference.face_order = 4;
    EXPECT_NO_THROW((void)LieDerivative::create(X, V, weno, lo));
}

namespace {

// GEMINA-DEC's thermal shallow water lakes at rest in the collocated Lie-Poisson form,
//   T_D w = d (K_D w),  K_D = approximate_jacobian_left of i_w D at (u = 0, D),  D in {h, S},
//   R = T_h^dagger B_h + T_S^dagger B_S,  B_h = star S / 2,  B_S = star h / 2 + b,
// with cells set from centre values through the inverse star (a discrete equilibrium wherever the
// face values meet the balance condition h_f dB_h + S_f dB_S = 0). Returns |R| / |T_S^dagger B_S|.
// variant: 'a' uniform buoyancy over a mountain, 'b' flat bottom with h^2 s constant, 'c' uniform depth with
// the buoyancy following the mountain. ref: 0 none, 1 centered ratio reference, 2 supplied secant face ratios.
Real thermal_lake_residual(char variant, const std::shared_ptr<const ExtrusionScheme>& scheme, int ref)
{
    const Real h0 = 0.75, s0 = 9.8, amp = 0.15, width = 0.2;
    const auto bfun = [=](std::span<const Real> x) {
        const Real dx = x[0] - 0.5, dy = x[1] - 0.45;
        return amp * std::exp(-(dx * dx + dy * dy) / (width * width));
    };
    const auto topo = [&](std::span<const Real> x) { return variant == 'b' ? 0.0 : bfun(x); };
    const auto depth = [&](std::span<const Real> x) {
        if (variant == 'a') return h0 - bfun(x);
        if (variant == 'b') return h0 * (1 + 0.1 * std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]));
        return h0;
    };
    const auto buoy = [&](std::span<const Real> x) {
        if (variant == 'a') return s0;
        if (variant == 'b') {
            const Real d = depth(x) / h0;
            return s0 / (d * d);
        }
        return s0 * std::exp(-2 * bfun(x) / h0);
    };
    const auto M = test::make_manifold(2, 16, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto H = M->space(2, Orientation::Twisted);
    const auto C = H->dual_space();
    const auto U = M->space(FormType{2, Orientation::Twisted, Bundle::cotangent(2, Orientation::Straight)})->dual_space();
    const OpPtr star_H = HodgeStar::create(H), star_C = HodgeStar::create(C);
    const Form b = C->from_function([&](auto x, auto v) { v[0] = topo(x); });
    Form h = (*star_C)(C->from_function([&](auto x, auto v) { v[0] = depth(x); }));
    Form S = (*star_C)(C->from_function([&](auto x, auto v) { v[0] = depth(x) * buoy(x); }));
    Form Bh = (*star_H)(S), BS = (*star_H)(h);
    Bh.scale(0.5);
    BS.scale(0.5);
    BS.axpy(1, b);
    const auto ih = InteriorProduct::create(U, H, scheme);
    const OpPtr d = ExteriorDerivative::create(ih->range());
    // The secant face ratio -dB_h / dB_S (the centered ratio where dB_S vanishes, so does dB_h).
    const OpPtr dC = ExteriorDerivative::create(C);
    const Form dBh = (*dC)(Bh), dBS = (*dC)(BS);
    Form secant = ih->range()->zeros();
    {
        Form one = ih->range()->zeros();
        one.fill(1);
        const auto ic = InteriorProduct::create(ih->range(), H, ExtrusionScheme::centered());
        const Form centered = quotient((*ic)(one, S), (*ic)(one, h));
        const Real scale = dBS.norm_max();
        PetscInt m = 0;
        VecGetLocalSize(secant.global_vec(), &m);
        const PetscScalar *p, *q, *c;
        PetscScalar* o;
        VecGetArrayRead(dBh.global_vec(), &p);
        VecGetArrayRead(dBS.global_vec(), &q);
        VecGetArrayRead(centered.global_vec(), &c);
        VecGetArray(secant.global_vec(), &o);
        for (PetscInt i = 0; i < m; ++i) o[i] = std::abs(q[i]) > 1e-12 * scale ? -p[i] / q[i] : c[i];
        VecRestoreArray(secant.global_vec(), &o);
        VecRestoreArrayRead(centered.global_vec(), &c);
        VecRestoreArrayRead(dBS.global_vec(), &q);
        VecRestoreArrayRead(dBh.global_vec(), &p);
    }
    std::shared_ptr<const InteriorProduct> iS;
    if (ref == 0) iS = ih;
    if (ref == 1)
        iS = InteriorProduct::create(U, H, scheme, MixingRatio{&h}, ReferenceState{&S, ReferenceFace::Centered, &h});
    if (ref == 2)
        iS = InteriorProduct::create(U, H, scheme, MixingRatio{&h},
                                     ReferenceState{&S, ReferenceFace::Supplied, &h, &secant});
    const Form u0 = U->zeros();
    const OpPtr Th = d * ih->approximate_jacobian_left(u0, h), TS = d * iS->approximate_jacobian_left(u0, S);
    Form RS = (*TS->pairing_adjoint())(BS);
    Form R = (*Th->pairing_adjoint())(Bh);
    R.axpy(1, RS);
    return R.norm_max() / RS.norm_max();
}

} // namespace

TEST(WellBalanced, ThermalLakesAtRest)
{
    // Model-level balance of GEMINA-DEC's three thermal lakes at rest (cells from centre values): the
    // pairing-adjoint terms of the two densities sum to zero where the face ratio S_f / h_f is the secant
    // -dB_h / dB_S. Lake (a) has a uniform ratio: every rule, no reference. Lake (b) (h^2 s constant): the
    // centered rule, or any rule with a centered ratio reference (whose face ratio is the secant there). Lake
    // (c): any rule with supplied secant face ratios. Without them WENO loses (b) and every rule loses (c).
    const auto weno = ExtrusionScheme::weno(5), weno3 = ExtrusionScheme::weno(3);
    const auto centered = ExtrusionScheme::centered();
    for (const auto& s : {weno, weno3, ExtrusionScheme::upwind(), centered})
        EXPECT_LT(thermal_lake_residual('a', s, 0), 1e-12) << "lake a " << s->name();
    EXPECT_LT(thermal_lake_residual('b', centered, 0), 1e-12);
    EXPECT_GT(thermal_lake_residual('b', weno, 0), 1e-6);
    for (const auto& s : {weno, weno3, centered}) {
        EXPECT_LT(thermal_lake_residual('b', s, 1), 1e-12) << "lake b " << s->name();
        EXPECT_LT(thermal_lake_residual('c', s, 2), 1e-12) << "lake c " << s->name();
        EXPECT_LT(thermal_lake_residual('a', s, 2), 1e-12) << "lake a supplied " << s->name();
    }
    EXPECT_GT(thermal_lake_residual('c', centered, 0), 1e-6);
    EXPECT_GT(thermal_lake_residual('c', weno, 1), 1e-6);
}
