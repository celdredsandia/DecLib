// The reconstruction framework of the extrusion interior product
// (ReconstructionOptions): the WENO family with Jiang-Shu weights against
// the WENO3 and WENO5 presets on every grid kind, the weight rules
// (mapped, Z, Z+, fixed epsilon): polynomial reproduction, scale
// invariance and order, the operator contract, and validation.
#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

// Smooth exterior data with a jump, so that inflow faces see both.
FormFunction wiggle(int ncomp)
{
    return [ncomp](std::span<const Real> x, std::span<Scalar> v) {
        for (int c = 0; c < ncomp; ++c) {
            Real s = 0.3 + 0.1 * c;
            for (std::size_t a = 0; a < x.size(); ++a) s += std::sin(5.0 * x[a] + 1.3 * a + c) + (x[a] > 0.55 ? 0.8 : 0.0);
            v[c] = s;
        }
    };
}

std::shared_ptr<const ExtrusionScheme> family(int order, ExtrusionScheme::Options o)
{
    o.reconstruction = Reconstruction::WENO;
    o.recon.order = order;
    o.recon.weights = WenoWeights::JiangShu;
    return ExtrusionScheme::create(o);
}

std::shared_ptr<const ExtrusionScheme> preset(int order, ExtrusionScheme::Options o)
{
    o.reconstruction = order == 3 ? Reconstruction::WENO3 : Reconstruction::WENO5;
    return ExtrusionScheme::create(o);
}

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

PetscInt cells(int n) { return n == 1 ? 16 : (n == 2 ? 12 : 8); }

} // namespace

TEST(Reconstructions, WenoFamilyMatchesThePresets)
{
    // The generic engine (candidates of any order from tables, Jiang-Shu
    // weights) gives the presets' weights to round-off on uniform cells and
    // on the irregular cells of every layout, with walls and inflow data,
    // smooth switches, face bounds and higher velocity orders (1D and 2D);
    // for apply, the frozen linearization and its transpose, and the Lie
    // derivative.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds)
            for (int m = 0; m < 2; ++m)
                for (Orientation O : {Orientation::Straight, Orientation::Twisted}) {
                    const GridMapping mapping = m == 0 ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal();
                    const auto M = test::make_manifold(n, cells(n), periodic, mapping, 1, PETSC_COMM_WORLD, 4, layout);
                    const auto XS = M->space(n - 1, Orientation::Twisted);
                    const Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k) {
                        const auto V = M->space(k, O);
                        const auto T = M->space(k - 1, O);
                        Form a = test::random_form(V);
                        if (!periodic) a.set_exterior_values(wiggle(test::binomial(n, k)), test::components_kind(*V));
                        const Form b = test::random_form(V);
                        const Form c = test::random_form(T);
                        for (int order : {3, 5})
                            for (int variant = 0; variant < (n == 3 ? 1 : 3); ++variant) {
                                ExtrusionScheme::Options o;
                                if (variant == 1) {
                                    o.upwind_switch = UpwindSwitch::Tanh;
                                    o.switch_width = 0.3;
                                    o.velocity_order = 4;
                                }
                                if (variant == 2) o.bound = FaceBound::Positive;
                                const auto sf = family(order, o), sp = preset(order, o);
                                if (!sp->supports(VectorRepresentation::Flux, V->type(), M->mapping())) continue;
                                SCOPED_TRACE(std::to_string(n) + "D " + test::grid_label(periodic, layout) +
                                             (m == 0 ? ", straight on primal, " : ", twisted on primal, ") +
                                             sf->name() + ", degree " + std::to_string(k) +
                                             (O == Orientation::Straight ? " straight" : " twisted"));
                                const auto F = InteriorProduct::create(XS, V, sf);
                                const auto P = InteriorProduct::create(XS, V, sp);
                                Form yf = T->zeros(), yp = T->zeros();
                                F->apply(X, a, yf);
                                P->apply(X, a, yp);
                                EXPECT_LT(rel_diff(yf, yp), 1e-12) << "apply";
                                const auto Lf = F->linearization(X, a), Lp = P->linearization(X, a);
                                Lf->apply(b, yf);
                                Lp->apply(b, yp);
                                EXPECT_LT(rel_diff(yf, yp), 1e-12) << "linearization";
                                Form wf = V->zeros(), wp = V->zeros();
                                Lf->apply_transpose(c, wf);
                                Lp->apply_transpose(c, wp);
                                EXPECT_LT(rel_diff(wf, wp), 1e-12) << "linearization transpose";
                                LieDerivative::create(X, V, sf)->apply(a, wf);
                                LieDerivative::create(X, V, sp)->apply(a, wp);
                                EXPECT_LT(rel_diff(wf, wp), 1e-12) << "Lie derivative";
                            }
                    }
                    // Mixing ratios on twisted n-forms (dual-hosted ones on periodic grids only).
                    if (O == Orientation::Twisted && (periodic || m == 1)) {
                        const auto V = M->space(n, O);
                        Form rho = test::random_form(V);
                        VecShift(rho.global_vec(), 2);
                        const Form a = test::random_form(V);
                        for (int order : {3, 5}) {
                            ExtrusionScheme::Options o;
                            o.bound = FaceBound::Positive;
                            const MixingRatio mr{&rho, -0.5, 0.5};
                            Form yf = M->space(n - 1, O)->zeros(), yp = M->space(n - 1, O)->zeros();
                            InteriorProduct::create(XS, V, family(order, o), mr)->apply(X, a, yf);
                            InteriorProduct::create(XS, V, preset(order, o), mr)->apply(X, a, yp);
                            EXPECT_LT(rel_diff(yf, yp), 1e-12)
                                << n << "D " << test::grid_label(periodic, layout) << ", mapping " << m
                                << ", mixing ratio, order " << order;
                        }
                    }
                }
}

namespace {

const WenoWeights all_rules[] = {WenoWeights::JiangShu, WenoWeights::Mapped, WenoWeights::Z, WenoWeights::ZPlus};

std::shared_ptr<const ExtrusionScheme> rule_scheme(int order, WenoWeights w, bool fixed = false)
{
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO;
    o.recon.order = order;
    o.recon.weights = w;
    if (fixed) o.recon.epsilon_scale = EpsilonScale::Fixed;
    return ExtrusionScheme::create(o);
}

// A polynomial k-form of total degree `deg` (components differ).
FormFunction poly_form(int ncomp, int deg)
{
    return [ncomp, deg](std::span<const Real> x, std::span<Scalar> v) {
        for (int c = 0; c < ncomp; ++c) {
            Real s = 0.4 + 0.2 * c;
            for (std::size_t a = 0; a < x.size(); ++a) {
                s += (0.7 - 0.3 * c + 0.2 * a) * x[a];
                if (deg >= 2) s += (0.5 + 0.1 * c - 0.3 * a) * x[a] * x[(a + 1) % x.size()];
            }
            v[c] = s;
        }
    };
}

} // namespace

TEST(Reconstructions, WeightRulesReproducePolynomials)
{
    // Every candidate of order 2r - 1 reproduces polynomials of degree r - 1
    // on its cells (uniform or irregular), and every weight rule gives
    // nonnegative weights summing to one, so with a constant velocity and
    // inflow data from the same polynomial i_X alpha of a primal-hosted form
    // is exact: quadratics for order 5, linear forms for order 3, on every
    // bounded layout.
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
                    for (int order : {3, 5}) {
                        const FormFunction w = poly_form(test::binomial(n, k), order == 5 ? 2 : 1);
                        Form a = test::from_components(V, w, {6});
                        a.set_exterior_values(w, test::components_kind(*V), {6});
                        for (WenoWeights rule : all_rules)
                            for (bool fixed : {false, true}) {
                                const auto ip = InteriorProduct::create(XS, V, rule_scheme(order, rule, fixed));
                                const Form got = (*ip)(X, a);
                                const Form want = test::from_components(ip->range(), test::interior_of(U, w, n, k), {6});
                                EXPECT_LT(rel_diff(got, want), 1e-11)
                                    << n << "D " << test::layout_label(layout) << ", degree " << k
                                    << (O == Orientation::Straight ? " straight, " : " twisted, ") << ip->scheme().name();
                            }
                    }
                }
            }
}

TEST(Reconstructions, WeightRulesAreScaleInvariant)
{
    // With EpsilonScale::DomainMean the indicators, tau and epsilon all
    // scale with the square of the form, so every rule gives
    // i_X (c alpha) = c i_X alpha.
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
            for (int order : {3, 5})
                for (WenoWeights rule : all_rules) {
                    const auto ip = InteriorProduct::create(XS, V, rule_scheme(order, rule));
                    Form y = ip->range()->zeros(), cy = ip->range()->zeros();
                    ip->apply(X, a, y);
                    ip->apply(X, ca, cy);
                    cy.scale(1e7);
                    EXPECT_LT(rel_diff(cy, y), 1e-10) << n << "D " << test::grid_label(periodic, layout) << ", "
                                                      << ip->scheme().name();
                }
        }
}

TEST(Reconstructions, WeightRulesConverge)
{
    // Order on smooth periodic data (1D and 2D, 32 and 64 cells per axis):
    // i_X alpha of a k-form, k >= 1.
    for (int n = 1; n <= 2; ++n)
        for (int k = 1; k <= n; ++k)
            for (int order : {3, 5})
                for (WenoWeights rule : all_rules)
                    for (bool fixed : {false, true}) {
                        // The Z weights of order 3 lose their order at critical points with a fixed epsilon
                        // (Don and Borges); the sine data have them.
                        if (fixed && order == 3) continue;
                        const auto s = rule_scheme(order, rule, fixed);
                        Real e[2];
                        for (int g = 0; g < 2; ++g) {
                            const PetscInt N = 32 << g;
                            const auto M = test::make_manifold(n, N, true, GridMapping::straight_on_primal(), 1,
                                                               PETSC_COMM_WORLD, 4);
                            const auto XS = M->space(n - 1, Orientation::Twisted);
                            const test::VectorField U = test::smooth_velocity();
                            const Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {6});
                            const auto V = M->space(k, Orientation::Straight);
                            const test::TrigForm w{n, k};
                            const Form a = test::from_components(V, w.value(), {6});
                            ExtrusionScheme::Options o = s->options();
                            o.velocity_order = 6;
                            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
                            const Form got = (*ip)(X, a);
                            const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), n, k), {6});
                            e[g] = test::diff_max(got, want) / want.norm_max();
                        }
                        const Real rate = std::log2(e[0] / e[1]);
                        EXPECT_GT(rate, order == 5 ? (n == 1 ? 4.5 : 3.7) : 2.5)
                            << n << "D k=" << k << " " << s->name() << " errors " << e[0] << " " << e[1];
                    }
}

TEST(Reconstructions, WenoFamilyContract)
{
    // Frozen linearization and Picard Jacobian of the Lie derivative: the
    // linear-operator contract (adjoint, assembly, transposes) holds.
    for (const auto& [periodic, layout] : test::grid_kinds) {
        const auto M = test::make_manifold(2, cells(2), periodic, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3, layout);
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Twisted);
            const Form a = test::random_form(V);
            const std::string what = test::grid_label(periodic, layout) + ", degree " + std::to_string(k);
            for (WenoWeights rule : all_rules) {
                test::check_linear_contract(InteriorProduct::create(XS, V, rule_scheme(5, rule))->linearization(X, a),
                                            what + " linearization");
                test::check_nonlinear_contract(*LieDerivative::create(X, V, rule_scheme(3, rule, rule == WenoWeights::Z)),
                                               a, what + " Lie derivative");
            }
        }
    }
}

TEST(Reconstructions, Validation)
{
    const auto s = ExtrusionScheme::weno(3, WenoWeights::JiangShu);
    EXPECT_EQ(s->name(), "extrusion-weno3-jiang-shu");
    EXPECT_EQ(s->stencil_width(), 2);
    EXPECT_EQ(ExtrusionScheme::weno(5, WenoWeights::JiangShu)->stencil_width(), 3);
    EXPECT_FALSE(s->is_linear_in_form());
    EXPECT_THROW(ExtrusionScheme::weno(4, WenoWeights::JiangShu), Error);
    EXPECT_THROW(ExtrusionScheme::weno(9, WenoWeights::JiangShu), Error);
    EXPECT_EQ(ExtrusionScheme::weno(5, WenoWeights::Mapped)->name(), "extrusion-weno5-mapped");
    EXPECT_EQ(ExtrusionScheme::weno(3, WenoWeights::Z)->name(), "extrusion-weno3-z");
    EXPECT_EQ(ExtrusionScheme::weno(5, WenoWeights::ZPlus)->name(), "extrusion-weno5-z-plus");
    {
        ExtrusionScheme::Options z;
        z.reconstruction = Reconstruction::WENO;
        z.recon.weights = WenoWeights::Z;
        z.recon.z_power = 1.5;
        z.recon.epsilon_scale = EpsilonScale::Fixed;
        z.recon.fixed_epsilon = 1e-6;
        EXPECT_EQ(ExtrusionScheme::create(z)->name(), "extrusion-weno5-z-p1.5-eps1e-06");
        z.recon.z_power = 0;
        EXPECT_THROW(ExtrusionScheme::create(z), Error);
        z.recon.z_power = 2;
        z.recon.fixed_epsilon = 0;
        EXPECT_THROW(ExtrusionScheme::create(z), Error);
        z.recon.fixed_epsilon = 1e-40;
        z.recon.zplus_lambda = 0.1; // not for Z
        EXPECT_THROW(ExtrusionScheme::create(z), Error);
        z.recon.weights = WenoWeights::ZPlus;
        EXPECT_EQ(ExtrusionScheme::create(z)->name(), "extrusion-weno5-z-plus-lambda0.1-eps1e-40");
        z.recon.zplus_lambda = -1;
        EXPECT_THROW(ExtrusionScheme::create(z), Error);
        z.recon.zplus_lambda = 0;
        z.recon.z_power = 3; // not for Z+
        EXPECT_THROW(ExtrusionScheme::create(z), Error);
    }
    // On blocks the family has the Jiang-Shu and Z rules of orders 3 and 5 (test_block_weights.cpp).
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO;
    o.stencil = ExtrusionStencil::Block;
    EXPECT_NO_THROW(ExtrusionScheme::create(o));
    o.recon.weights = WenoWeights::Mapped;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    // The topology must hold the halo the order needs.
    const auto M = test::make_manifold(2, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    EXPECT_THROW(InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                         ExtrusionScheme::weno(5, WenoWeights::JiangShu)),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                            ExtrusionScheme::weno(3, WenoWeights::JiangShu)));
}
