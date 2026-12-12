// Adaptive-order and multi-resolution reconstructions on pencils
// (Reconstruction::AdaptiveOrder: WENO-AO(5,3), CWENO-Z, WENO-ZQ, 1D
// multi-resolution WENO) and the order-7 members of the WENO family (all
// weight rules) and of TENO: polynomial reproduction (uniform and irregular
// cells, with the fallback near walls), scale invariance, orders on smooth
// periodic data, the operator contract, and validation.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

PetscInt cells(int n) { return n == 1 ? 20 : (n == 2 ? 12 : 10); }

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

// The schemes under test, with the degree of the polynomials every candidate
// reproduces and whether the rule is scale invariant.
struct Variant {
    Reconstruction r;
    int order;
    AdaptiveOrderScheme ao = AdaptiveOrderScheme::WenoAO;
    WenoWeights weights = WenoWeights::JiangShu;
    int degree = 2;
    bool scale_invariant = true;
};

const Variant variants[] = {
    {Reconstruction::AdaptiveOrder, 5, AdaptiveOrderScheme::WenoAO},
    {Reconstruction::AdaptiveOrder, 5, AdaptiveOrderScheme::CentralWenoZ},
    {Reconstruction::AdaptiveOrder, 5, AdaptiveOrderScheme::WenoZQ, WenoWeights::JiangShu, 1, false},
    {Reconstruction::AdaptiveOrder, 5, AdaptiveOrderScheme::MultiResolution, WenoWeights::JiangShu, 0, false},
    {Reconstruction::WENO, 7, AdaptiveOrderScheme::WenoAO, WenoWeights::JiangShu, 3},
    {Reconstruction::WENO, 7, AdaptiveOrderScheme::WenoAO, WenoWeights::Mapped, 3},
    {Reconstruction::WENO, 7, AdaptiveOrderScheme::WenoAO, WenoWeights::Z, 3},
    {Reconstruction::WENO, 7, AdaptiveOrderScheme::WenoAO, WenoWeights::ZPlus, 3},
    {Reconstruction::TENO, 7, AdaptiveOrderScheme::WenoAO, WenoWeights::JiangShu, 3},
};

ExtrusionScheme::Options options_of(const Variant& v, bool fixed = false, int velocity_order = 2)
{
    ExtrusionScheme::Options o;
    o.reconstruction = v.r;
    o.recon.order = v.order;
    o.recon.weights = v.weights;
    if (v.r == Reconstruction::AdaptiveOrder) o.recon.adaptive = v.ao;
    if (fixed) o.recon.epsilon_scale = EpsilonScale::Fixed;
    o.velocity_order = velocity_order;
    return o;
}

std::shared_ptr<const ExtrusionScheme> scheme_of(const Variant& v, bool fixed = false, int velocity_order = 2)
{
    return ExtrusionScheme::create(options_of(v, fixed, velocity_order));
}

// A polynomial k-form of the given degree (0 to 3; components differ).
FormFunction polynomial(int ncomp, int degree)
{
    return [ncomp, degree](std::span<const Real> x, std::span<Scalar> v) {
        for (int c = 0; c < ncomp; ++c) {
            Real s = 0.4 + 0.2 * c;
            for (std::size_t a = 0; a < x.size(); ++a) {
                const Real xb = x[(a + 1) % x.size()];
                if (degree >= 1) s += (0.7 - 0.3 * c + 0.2 * a) * x[a];
                if (degree >= 2) s += (0.5 + 0.1 * c - 0.3 * a) * x[a] * xb;
                if (degree >= 3) s += (0.3 - 0.1 * c + 0.1 * a) * x[a] * x[a] * xb;
            }
            v[c] = s;
        }
    };
}

// i_X alpha of smooth periodic data on N cells per axis, relative max error.
Real periodic_error(int n, int k, PetscInt N, const ExtrusionScheme::Options& o)
{
    const auto M = test::make_manifold(n, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const test::VectorField U = test::smooth_velocity();
    const Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {8});
    const auto V = M->space(k, Orientation::Straight);
    const test::TrigForm w{n, k};
    const Form a = test::from_components(V, w.value(), {8});
    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
    const Form got = (*ip)(X, a);
    const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {8});
    return test::diff_max(got, want) / want.norm_max();
}

} // namespace

TEST(AdaptiveOrder, ReproducesPolynomials)
{
    // Every candidate reproduces polynomials of the variant's degree (the
    // parabolas of WENO-AO and CWENO-Z: quadratics; the lines of WENO-ZQ:
    // linears; the first level of the multi-resolution hierarchy: constants;
    // the order-7 candidates: cubics), the weights are nonnegative and sum to
    // one, and the fallback near walls is the WENO family of order 5 (7), so
    // with a constant velocity and inflow data from the same polynomial,
    // i_X alpha of a primal-hosted form is exact on every bounded layout
    // (irregular cells included).
    const test::VectorField U = [](std::span<const Real> x, Real* v) {
        for (std::size_t a = 0; a < x.size(); ++a) v[a] = 0.6 - 0.25 * Real(a);
    };
    for (int n = 1; n <= 3; ++n)
        for (test::AxisLayout layout : test::bounded_layouts)
            for (Orientation O : {Orientation::Straight, Orientation::Twisted}) {
                const GridMapping mapping =
                    O == Orientation::Straight ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal();
                const auto M = test::make_manifold(n, cells(n), false, mapping, 1, PETSC_COMM_WORLD, 4, layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
                X.set_exterior_values(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
                for (int k = 1; k <= n; ++k) {
                    const auto V = M->space(k, O);
                    for (const Variant& v : variants) {
                        const FormFunction w = polynomial(test::binomial(n, k), v.degree);
                        Form a = test::from_components(V, w, {6});
                        a.set_exterior_values(w, test::components_kind(*V), {6});
                        for (bool fixed : {false, true}) {
                            if (n == 3 && fixed) continue;
                            const auto ip = InteriorProduct::create(XS, V, scheme_of(v, fixed));
                            const Form got = (*ip)(X, a);
                            const Form want = test::from_components(ip->range(), test::interior_of(U, w, n, k), {6});
                            EXPECT_LT(rel_diff(got, want), 1e-10)
                                << n << "D " << test::layout_label(layout) << ", degree " << k
                                << (O == Orientation::Straight ? " straight, " : " twisted, ") << ip->scheme().name();
                        }
                    }
                }
            }
}

TEST(AdaptiveOrder, ScaleInvariant)
{
    // With EpsilonScale::DomainMean the indicators, tau and epsilon scale
    // with the square of the form, so i_X (c alpha) = c i_X alpha for
    // WENO-AO, CWENO-Z and the order-7 schemes (WENO-ZQ and the
    // multi-resolution WENO compare tau with beta at a different power, as
    // published, and are not scale invariant).
    for (int n = 1; n <= 2; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            const auto M = test::make_manifold(n, cells(n), periodic, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, 4, layout);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const Form X = test::random_form(XS);
            const auto V = M->space(n, Orientation::Twisted);
            const Form a = test::random_form(V);
            Form ca = a.copy();
            ca.scale(1e-7);
            for (const Variant& v : variants) {
                if (!v.scale_invariant) continue;
                const auto ip = InteriorProduct::create(XS, V, scheme_of(v));
                Form y = ip->range()->zeros(), cy = ip->range()->zeros();
                ip->apply(X, a, y);
                ip->apply(X, ca, cy);
                cy.scale(1e7);
                EXPECT_LT(rel_diff(cy, y), 1e-9) << n << "D " << test::grid_label(periodic, layout) << ", "
                                                 << ip->scheme().name();
            }
        }
}

TEST(AdaptiveOrder, Converge)
{
    // Orders on smooth periodic data (velocity order 6, 32 and 64 cells per
    // axis): the adaptive-order schemes recover the order 5 of their big
    // stencil, and the order-7 schemes reach at least 6 (the velocity
    // interpolation caps them at 6), for k-forms of every degree in 1D and
    // 2D. WENO-ZQ compares tau with beta at different powers, so with a fixed
    // tiny epsilon it drops towards order 4 at the critical points of the data
    // (3.6-4.0 measured); the domain-mean epsilon keeps its order 5.
    for (int n = 1; n <= 2; ++n)
        for (int k = 1; k <= n; ++k)
            for (const Variant& v : variants)
                for (bool fixed : {false, true}) {
                    const ExtrusionScheme::Options o = options_of(v, fixed, 6);
                    const Real e0 = periodic_error(n, k, 32, o), e1 = periodic_error(n, k, 64, o);
                    const Real rate = std::log2(e0 / e1);
                    const bool zq_fixed = fixed && v.r == Reconstruction::AdaptiveOrder &&
                                          v.ao == AdaptiveOrderScheme::WenoZQ;
                    const Real want = zq_fixed ? 3.4 : v.order == 5 ? (n == 1 ? 4.6 : 4.4) : 5.5;
                    EXPECT_GT(rate, want) << n << "D k=" << k << " " << ExtrusionScheme::create(o)->name()
                                          << " errors " << e0 << " " << e1;
                }
}

TEST(AdaptiveOrder, SeventhOrderWithConstantVelocity)
{
    // With a constant velocity the velocity interpolation is exact and the
    // order-7 schemes converge at order 7 in 1D (above 6.5 from 32 to 64
    // cells, the data have critical points). With a fixed tiny epsilon the
    // Jiang-Shu and Z+ weights drop to order 6 at critical points (6.0-6.2
    // measured), mapped, Z and TENO weights keep 7.
    const auto error = [](PetscInt N, const ExtrusionScheme::Options& o) {
        const auto M = test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto XS = M->space(0, Orientation::Twisted);
        const test::VectorField U = [](std::span<const Real>, Real* v) { v[0] = 0.7; };
        const Form X = XS->from_vector_field(test::vector_of(U, 1), FieldKind::NMinusOneForm, {8});
        const auto V = M->space(1, Orientation::Straight);
        const test::TrigForm w{1, 1};
        const Form a = test::from_components(V, w.value(), {8});
        const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
        const Form got = (*ip)(X, a);
        const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), 1, 1), {8});
        return test::diff_max(got, want) / want.norm_max();
    };
    for (const Variant& v : variants) {
        if (v.order != 7) continue;
        for (bool fixed : {false, true}) {
            const ExtrusionScheme::Options o = options_of(v, fixed);
            const Real e0 = error(32, o), e1 = error(64, o);
            const bool drops = fixed && (v.weights == WenoWeights::JiangShu || v.weights == WenoWeights::ZPlus) &&
                               v.r == Reconstruction::WENO;
            EXPECT_GT(std::log2(e0 / e1), drops ? 5.8 : 6.5)
                << ExtrusionScheme::create(o)->name() << " errors " << e0 << " " << e1;
        }
    }
}

TEST(AdaptiveOrder, MultiResolutionIndicators)
{
    // The multi-resolution WENO measures the polynomials q_2 and q_3 of its
    // stencils: with the indicators of the hierarchical p_2 and p_3 (which
    // differ from beta_1 by O(h^2) relative) the weights leave the linear
    // ones at O(h^2), and the 1D 0-form Lie derivative i_X d f of smooth
    // periodic data fell to order 3.7 from 64 to 128 cells, on pencils and
    // blocks alike. Now both keep order 5 (4.97 measured).
    const auto error = [](PetscInt N, ExtrusionStencil stencil) {
        const auto M = test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto XS = M->space(0, Orientation::Twisted);
        const test::VectorField U = test::smooth_velocity();
        const Form X = XS->from_vector_field(test::vector_of(U, 1), FieldKind::NMinusOneForm, {8});
        const auto V = M->space(0, Orientation::Straight);
        const test::TrigForm w{1, 0};
        const Form f = test::from_components(V, w.value(), {8});
        const OpPtr d = ExteriorDerivative::create(V);
        ExtrusionScheme::Options o;
        if (stencil == ExtrusionStencil::Pencil) {
            o.reconstruction = Reconstruction::AdaptiveOrder;
            o.recon.adaptive = AdaptiveOrderScheme::MultiResolution;
        } else {
            o.reconstruction = Reconstruction::WENO5;
            o.stencil = stencil;
        }
        o.velocity_order = 6;
        const auto ip = InteriorProduct::create(XS, d->range(), ExtrusionScheme::create(o));
        const Form got = (*ip)(X, (*d)(f));
        const Form want = test::from_components(V, test::interior_of(U, w.derivative(), 1, 1), {8});
        return test::diff_max(got, want) / want.norm_max();
    };
    for (ExtrusionStencil stencil : {ExtrusionStencil::Pencil, ExtrusionStencil::Block}) {
        const Real e0 = error(64, stencil), e1 = error(128, stencil);
        EXPECT_GT(std::log2(e0 / e1), 4.6) << (stencil == ExtrusionStencil::Pencil ? "pencil" : "block")
                                           << " errors " << e0 << " " << e1;
    }
}

TEST(AdaptiveOrder, Contract)
{
    // Frozen linearizations and the Jacobians of the Lie derivative (Picard,
    // exact for the order-7 rules with their fixed epsilon) keep the
    // linear-operator contract (adjoint, assembly, transposes) on every grid
    // kind.
    for (const auto& [periodic, layout] : test::grid_kinds) {
        const auto M = test::make_manifold(2, cells(2), periodic, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 4, layout);
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Twisted);
            const Form a = test::random_form(V);
            const std::string what = test::grid_label(periodic, layout) + ", degree " + std::to_string(k);
            for (const Variant& v : variants) {
                test::check_linear_contract(InteriorProduct::create(XS, V, scheme_of(v, false, 6))->linearization(X, a),
                                            what + " linearization " + scheme_of(v)->name());
                // The order-7 rules have a fixed epsilon, so their Jacobians are exact; the tau
                // of Z and Z+ has kinks that steps of 1e-2 on random data straddle.
                test::ContractOptions o;
                if (v.order == 7 && (v.weights == WenoWeights::Z || v.weights == WenoWeights::ZPlus))
                    o.taylor_step = 1e-4;
                test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme_of(v, v.order == 7)), a,
                                               what + " Lie derivative " + scheme_of(v)->name(), o);
            }
        }
    }
}

TEST(AdaptiveOrder, Validation)
{
    EXPECT_EQ(ExtrusionScheme::adaptive_order()->name(), "extrusion-weno-ao5");
    EXPECT_EQ(ExtrusionScheme::adaptive_order(AdaptiveOrderScheme::CentralWenoZ)->name(), "extrusion-cweno-z5");
    EXPECT_EQ(ExtrusionScheme::adaptive_order(AdaptiveOrderScheme::WenoZQ)->name(), "extrusion-weno-zq5");
    EXPECT_EQ(ExtrusionScheme::adaptive_order(AdaptiveOrderScheme::MultiResolution)->name(), "extrusion-mr-weno5");
    EXPECT_EQ(ExtrusionScheme::adaptive_order()->stencil_width(), 3);
    EXPECT_FALSE(ExtrusionScheme::adaptive_order()->is_linear_in_form());
    EXPECT_EQ(ExtrusionScheme::weno(7, WenoWeights::JiangShu)->name(), "extrusion-weno7-jiang-shu");
    EXPECT_EQ(ExtrusionScheme::weno(7, WenoWeights::Z)->name(), "extrusion-weno7-z");
    EXPECT_EQ(ExtrusionScheme::weno(7, WenoWeights::JiangShu)->stencil_width(), 4);
    EXPECT_EQ(ExtrusionScheme::teno(7)->name(), "extrusion-teno7");
    EXPECT_EQ(ExtrusionScheme::teno(7)->stencil_width(), 4);
    EXPECT_THROW(ExtrusionScheme::weno(9, WenoWeights::JiangShu), Error);
    EXPECT_THROW(ExtrusionScheme::teno(9), Error);

    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::AdaptiveOrder;
    o.recon.adaptive = AdaptiveOrderScheme::WenoAO;
    o.recon.linear_weight_high = 0.9;
    o.recon.linear_weight_low = 0.8;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno-ao5-hi0.9-lo0.8");
    o.recon.linear_weight_high = 1; // must stay below one
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.linear_weight_high = 0;
    o.recon.linear_weight_low = -0.1;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.linear_weight_low = 0;
    o.recon.adaptive = AdaptiveOrderScheme::CentralWenoZ;
    o.recon.z_power = 1;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-cweno-z5-p1");
    o.recon.adaptive = AdaptiveOrderScheme::WenoAO; // z_power for CWENO-Z only
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.z_power = 2;
    o.recon.adaptive = AdaptiveOrderScheme::WenoZQ;
    o.recon.linear_weight_low = 0.5; // ZQ has one free linear weight
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.linear_weight_low = 0;
    o.recon.linear_weight_high = 0.95;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno-zq5-hi0.95");
    o.recon.adaptive = AdaptiveOrderScheme::MultiResolution; // fixed linear weights
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.linear_weight_high = 0;
    o.recon.order = 7; // order 5 only
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.order = 5;
    o.recon.weights = WenoWeights::Z; // own weights
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.weights = WenoWeights::JiangShu;
    o.recon.gamma_constant = 2; // TENO and WENO-CU6 only
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.gamma_constant = 0;
    o.recon.adaptive_cutoff = true; // TENO only
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.adaptive_cutoff = false;
    o.stencil = ExtrusionStencil::Block;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    // The adaptive-order options do not apply to the other families.
    ExtrusionScheme::Options w;
    w.reconstruction = Reconstruction::WENO;
    w.recon.adaptive = AdaptiveOrderScheme::WenoZQ;
    EXPECT_THROW(ExtrusionScheme::create(w), Error);
    w.recon.adaptive = AdaptiveOrderScheme::WenoAO;
    w.recon.linear_weight_high = 0.9;
    EXPECT_THROW(ExtrusionScheme::create(w), Error);
    // The order-7 schemes need a halo of 4.
    const auto M = test::make_manifold(1, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    EXPECT_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                         ExtrusionScheme::weno(7, WenoWeights::JiangShu)),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                            ExtrusionScheme::adaptive_order()));
}
