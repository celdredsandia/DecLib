// Targeted ENO (Reconstruction::TENO) and WENO-CU6 (WenoWeights::
// CentralUpwind) on pencils, and the sixth-order product correction of
// velocity order 6: polynomial reproduction (uniform and irregular cells,
// with the fallback near walls), scale invariance, orders on smooth periodic
// data, the operator contract, and validation.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

PetscInt cells(int n) { return n == 1 ? 20 : (n == 2 ? 12 : 10); }

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

// The candidate-set schemes under test.
struct Variant {
    Reconstruction r;
    int order;
    TenoCutoff cutoff = TenoCutoff::Sharp;
    bool adaptive = false;
};

const Variant variants[] = {{Reconstruction::TENO, 5},
                            {Reconstruction::TENO, 5, TenoCutoff::Smooth},
                            {Reconstruction::TENO, 5, TenoCutoff::Sharp, true},
                            {Reconstruction::TENO, 6},
                            {Reconstruction::TENO, 6, TenoCutoff::Smooth, true},
                            {Reconstruction::TENO, 8},
                            {Reconstruction::WENO, 6}};

ExtrusionScheme::Options options_of(const Variant& v, bool fixed = false, int velocity_order = 2)
{
    ExtrusionScheme::Options o;
    o.reconstruction = v.r;
    o.recon.order = v.order;
    if (v.r == Reconstruction::WENO) o.recon.weights = WenoWeights::CentralUpwind;
    o.recon.teno_cutoff_kind = v.cutoff;
    o.recon.adaptive_cutoff = v.adaptive;
    // Explicit scales: the tests compare the two epsilons of every rule.
    o.recon.epsilon_scale = fixed ? EpsilonScale::Fixed : EpsilonScale::DomainMean;
    o.velocity_order = velocity_order;
    return o;
}

std::shared_ptr<const ExtrusionScheme> scheme_of(const Variant& v, bool fixed = false, int velocity_order = 2)
{
    return ExtrusionScheme::create(options_of(v, fixed, velocity_order));
}

// A quadratic k-form (components differ).
FormFunction quadratic(int ncomp)
{
    return [ncomp](std::span<const Real> x, std::span<Scalar> v) {
        for (int c = 0; c < ncomp; ++c) {
            Real s = 0.4 + 0.2 * c;
            for (std::size_t a = 0; a < x.size(); ++a)
                s += (0.7 - 0.3 * c + 0.2 * a) * x[a] + (0.5 + 0.1 * c - 0.3 * a) * x[a] * x[(a + 1) % x.size()];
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

TEST(Teno, ReproducesQuadratics)
{
    // Every candidate reproduces quadratics, the weights are nonnegative and
    // sum to one, and the fallback near walls is the WENO family of order 5
    // (or 7), so with a constant velocity and inflow data from the same
    // quadratic, i_X alpha of a primal-hosted form is exact on every bounded
    // layout (irregular cells included).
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
                    const FormFunction w = quadratic(test::binomial(n, k));
                    Form a = test::from_components(V, w, {6});
                    a.set_exterior_values(w, test::components_kind(*V), {6});
                    for (const Variant& v : variants)
                        for (bool fixed : {false, true}) {
                            if (n == 3 && (fixed || v.cutoff == TenoCutoff::Smooth)) continue;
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

TEST(Teno, ScaleInvariant)
{
    // With EpsilonScale::DomainMean the indicators, tau, epsilon and the
    // adaptive sensor's epsilon scale with the square of the form, and chi
    // is a ratio: i_X (c alpha) = c i_X alpha for every variant.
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

TEST(Teno, NearlyConstantData)
{
    // Where the densities are nearly constant their indicators are round-off of either sign. A negative one made the
    // WENO-CU6 weights as large as they like, and four of them at once left TENO6 nothing to divide by (the six values
    // are from a run that broke down). The interior product must stay as close to the constant as the data.
    const Real c = 0.6381256406;
    const Real run[] = {0.63812564134065275, 0.63812564127913096, 0.6381256406553405,
                        0.63812564099398039, 0.63812564415575668, 0.63812564630277813};
    const PetscInt N = 4096;
    const auto M = test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(0, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const auto cell = [&](std::span<const Real> x) { return static_cast<int>(std::floor(x[0] * N)); };
    const FormFunction noise = [&](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = c * (1 + 5e-9 * std::sin(12.9898 * cell(x) * cell(x)));
    };
    const FormFunction forward = [&](std::span<const Real> x, std::span<Scalar> v) { v[0] = run[cell(x) % 6]; };
    const FormFunction backward = [&](std::span<const Real> x, std::span<Scalar> v) { v[0] = run[5 - cell(x) % 6]; };
    for (const Real u : {1.0, -1.0}) {
        const Form X = XS->from_vector_field([u](std::span<const Real>, std::span<Scalar> v) { v[0] = u; }, FieldKind::NMinusOneForm, {1});
        for (const FormFunction& f : {noise, forward, backward}) {
            const Form a = test::from_components(V, f, {1});
            for (const Variant& v : variants)
                for (bool fixed : {false, true}) {
                    const auto ip = InteriorProduct::create(XS, V, scheme_of(v, fixed));
                    const Form got = (*ip)(X, a);
                    const auto y = got.local_values();
                    Real worst = 0;
                    for (std::size_t q = 0; q < y.extent(0); ++q) {
                        const Real e = std::abs(PetscRealPart(y(q)) - u * c);
                        worst = std::isfinite(e) ? std::max(worst, e) : std::numeric_limits<Real>::infinity();
                    }
                    EXPECT_LT(worst, 2e-8) << ip->scheme().name() << (fixed ? ", fixed epsilon" : ", scaled epsilon") << ", u = " << u;
                }
        }
    }
}

TEST(Teno, Converge)
{
    // Orders on smooth periodic data (velocity order 6, 32 and 64 cells per
    // axis): the linear schemes of the big stencils in smooth regions, so
    // order 5 for TENO5 and at least 6 for TENO6, TENO8 and WENO-CU6 (the
    // velocity interpolation caps them at 6), for k-forms of every degree in
    // 1D and 2D; with the sixth-order product correction the edge targets of
    // 2-forms keep the order too.
    for (int n = 1; n <= 2; ++n)
        for (int k = 1; k <= n; ++k)
            for (const Variant& v : variants)
                for (bool fixed : {false, true}) {
                    if (fixed && v.adaptive) continue;
                    const ExtrusionScheme::Options o = options_of(v, fixed, 6);
                    const Real e0 = periodic_error(n, k, 32, o), e1 = periodic_error(n, k, 64, o);
                    const Real rate = std::log2(e0 / e1);
                    const Real want = v.order == 5 ? (n == 1 ? 4.6 : 4.4) : 5.5;
                    EXPECT_GT(rate, want) << n << "D k=" << k << " " << ExtrusionScheme::create(o)->name()
                                          << " errors " << e0 << " " << e1;
                }
}

TEST(Teno, SixthOrderProductCorrection)
{
    // The sixth-order product correction: with WENO-CU6 and velocity order 6
    // the face targets of 3-forms in 3D (two product axes and the mixed
    // term) converge at order 6 (5.8 from 12 to 24 cells), where the
    // fourth-order correction of velocity order 4 tends to order 4 (5.4,
    // then 4.2 from 24 to 48 cells: still pre-asymptotic here).
    const Variant cu6{Reconstruction::WENO, 6};
    const Real e6[2] = {periodic_error(3, 3, 12, options_of(cu6, false, 6)),
                        periodic_error(3, 3, 24, options_of(cu6, false, 6))};
    const Real e4[2] = {periodic_error(3, 3, 12, options_of(cu6, false, 4)),
                        periodic_error(3, 3, 24, options_of(cu6, false, 4))};
    EXPECT_GT(std::log2(e6[0] / e6[1]), 5.3) << e6[0] << " " << e6[1];
    EXPECT_LT(e6[1], e4[1]);
}

TEST(Teno, Contract)
{
    // Frozen linearizations and Picard Jacobians of the Lie derivative keep
    // the linear-operator contract (adjoint, assembly, transposes) on every
    // grid kind; the sixth-order product correction keeps it for the
    // centered reconstruction in both arguments too.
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
                // With the domain-mean epsilon the Jacobian on n-forms is exact (its chain rule), and random
                // data reach the quadratic remainders below steps of about 1e-3.
                test::ContractOptions o;
                if (scheme_of(v)->name().find("-dm") != std::string::npos) o.taylor_step = 1e-3;
                test::check_nonlinear_contract(*LieDerivative::create(X, V, scheme_of(v, v.order == 8)), a,
                                               what + " Lie derivative " + scheme_of(v)->name(), o);
            }
            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::centered(6));
            test::check_linear_contract(ip->fix_left(X), what + " centered u6 in form");
            test::check_linear_contract(ip->fix_right(a), what + " centered u6 in vector");
        }
    }
}

TEST(Teno, Validation)
{
    EXPECT_EQ(ExtrusionScheme::teno()->name(), "extrusion-teno5");
    EXPECT_EQ(ExtrusionScheme::teno(5)->stencil_width(), 3);
    EXPECT_EQ(ExtrusionScheme::teno(6)->stencil_width(), 3);
    EXPECT_EQ(ExtrusionScheme::teno(8)->stencil_width(), 4);
    EXPECT_EQ(ExtrusionScheme::teno(6, TenoCutoff::Smooth)->name(), "extrusion-teno6-smooth");
    EXPECT_EQ(ExtrusionScheme::weno(6, WenoWeights::CentralUpwind)->name(), "extrusion-weno6-central-upwind");
    EXPECT_EQ(ExtrusionScheme::weno(6, WenoWeights::CentralUpwind)->stencil_width(), 3);
    EXPECT_FALSE(ExtrusionScheme::teno()->is_linear_in_form());
    EXPECT_THROW(ExtrusionScheme::teno(9), Error);
    EXPECT_THROW(ExtrusionScheme::teno(3), Error);
    EXPECT_THROW(ExtrusionScheme::weno(6, WenoWeights::Z), Error);
    EXPECT_THROW(ExtrusionScheme::weno(5, WenoWeights::CentralUpwind), Error);
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::TENO;
    o.recon.order = 8;
    o.recon.teno_cutoff_kind = TenoCutoff::Smooth;
    o.recon.teno_steepness = 2;
    o.recon.gamma_constant = 2;
    o.recon.gamma_power = 4;
    o.recon.epsilon_scale = EpsilonScale::Fixed; // the automatic choice of TENO: not in the name
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno8-smooth-s2-c2-q4");
    o.recon.epsilon_scale = EpsilonScale::DomainMean;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno8-smooth-s2-c2-q4-dm");
    o.recon.epsilon_scale = EpsilonScale::Fixed;
    o.recon.teno_cutoff = 1e-6;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno8-smooth-s2-ct1e-06-c2-q4");
    o.recon.adaptive_cutoff = true; // excludes a set cutoff
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.teno_cutoff = 0;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno8-smooth-s2-adaptive-c2-q4");
    o.recon.teno_cutoff_kind = TenoCutoff::Sharp; // steepness for the smooth cutoff only
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.teno_steepness = 4;
    o.recon.teno_cutoff = 1.5;
    o.recon.adaptive_cutoff = false;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.teno_cutoff = 0;
    o.recon.gamma_power = -1;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.gamma_power = 0;
    o.recon.weights = WenoWeights::ZPlus; // TENO has its own weights: only the default (or Jiang-Shu)
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.weights = WenoWeights::JiangShu;
    o.stencil = ExtrusionStencil::Block;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    // TENO options do not apply to the WENO family, nor gamma to its other rules.
    ExtrusionScheme::Options w;
    w.reconstruction = Reconstruction::WENO;
    w.recon.teno_cutoff_kind = TenoCutoff::Smooth;
    EXPECT_THROW(ExtrusionScheme::create(w), Error);
    w.recon.teno_cutoff_kind = TenoCutoff::Sharp;
    w.recon.gamma_constant = 3;
    EXPECT_THROW(ExtrusionScheme::create(w), Error);
    w.recon.order = 6;
    w.recon.weights = WenoWeights::CentralUpwind;
    EXPECT_EQ(ExtrusionScheme::create(w)->name(), "extrusion-weno6-central-upwind-c3");
    // TENO8 needs a halo of 4.
    const auto M = test::make_manifold(1, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    EXPECT_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                         ExtrusionScheme::teno(8)),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                            ExtrusionScheme::teno(6)));
}
