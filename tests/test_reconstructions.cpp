// The reconstruction framework of the extrusion interior product
// (ReconstructionOptions): the WENO family with Jiang-Shu weights against
// the WENO3 and WENO5 presets on every grid kind, the weight rules
// (Z, Z+, fixed epsilon): polynomial reproduction, scale invariance and
// order, the operator contract, validation, and the defaults (Z weights,
// the epsilon chosen per rule by EpsilonScale::Auto).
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

const WenoWeights all_rules[] = {WenoWeights::JiangShu, WenoWeights::Z, WenoWeights::ZPlus};

std::shared_ptr<const ExtrusionScheme> rule_scheme(int order, WenoWeights w, bool fixed = false)
{
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO;
    o.recon.order = order;
    o.recon.weights = w;
    o.recon.epsilon_scale = fixed ? EpsilonScale::Fixed : EpsilonScale::DomainMean;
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

TEST(Reconstructions, WideWenoNextToASideWithoutExteriorValues)
{
    // Faces with fewer than three cells upwind of them inside the domain take the candidates of order 5. Those of order 7
    // that avoid the zeros outside are centred and downwind ones, with which the flow that enters amplifies round-off.
    for (WenoWeights rule : {WenoWeights::JiangShu, WenoWeights::Z}) {
        ExtrusionScheme::Options o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.weights = rule;
        o.recon.epsilon_scale = EpsilonScale::DomainMean;
        const auto scheme = [&o](int order) {
            o.recon.order = order;
            return ExtrusionScheme::create(o);
        };
        const auto M = test::make_manifold(1, 32, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_SELF, 4);
        const auto XS = M->space(0, Orientation::Twisted), V = M->space(1, Orientation::Twisted);
        const Form a = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) { v[0] = 1.0 + 0.2 * std::sin(6 * x[0]); });
        const Form X = test::from_components(XS, [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1.0; });
        std::array<std::vector<Scalar>, 2> flux;
        for (int i = 0; i < 2; ++i) {
            Form f = XS->zeros();
            InteriorProduct::create(XS, V, scheme(5 + 2 * i))->apply(X, a, f);
            const Scalar* v = nullptr;
            PetscCallAbort(PETSC_COMM_SELF, VecGetArrayRead(f.global_vec(), &v));
            flux[static_cast<std::size_t>(i)].assign(v, v + 33);
            PetscCallAbort(PETSC_COMM_SELF, VecRestoreArrayRead(f.global_vec(), &v));
        }
        const auto& [v5, v7] = flux;
        for (std::size_t i = 0; i < 3; ++i) EXPECT_EQ(v7[i], v5[i]) << "face " << i;
        EXPECT_NE(v7[6], v5[6]);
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
                // The fixed (tiny) epsilon of Z: exact first and second derivatives, whose Taylor remainders
                // are quadratic below steps of 1e-3 on random data.
                test::ContractOptions o;
                if (rule == WenoWeights::Z) o.taylor_step = 1e-4;
                test::check_nonlinear_contract(*LieDerivative::create(X, V, rule_scheme(3, rule, rule == WenoWeights::Z)),
                                               a, what + " Lie derivative", o);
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
    o.recon.weights = WenoWeights::ZPlus;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    // The topology must hold the halo the order needs.
    const auto M = test::make_manifold(2, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    EXPECT_THROW(InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                         ExtrusionScheme::weno(5, WenoWeights::JiangShu)),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                            ExtrusionScheme::weno(3, WenoWeights::JiangShu)));
}

TEST(Reconstructions, AutomaticEpsilon)
{
    // EpsilonScale::Auto (the default) takes the fixed epsilon where the
    // rule keeps its order with it (Z of order 5 and 7, WENO-CU6, TENO, the
    // adaptive-order family; also on directional and sector candidates) and
    // the domain mean elsewhere (Jiang-Shu, Z+, order 3, multi-resolution
    // blocks, the presets); a set scale stands.
    const auto resolved = [](Reconstruction k, int order, WenoWeights w,
                             ExtrusionStencil st = ExtrusionStencil::Pencil) {
        ReconstructionOptions r;
        r.order = order;
        r.weights = w;
        return resolved_epsilon_scale(k, r, st);
    };
    const auto F = EpsilonScale::Fixed, D = EpsilonScale::DomainMean;
    EXPECT_EQ(ReconstructionOptions{}.weights, WenoWeights::Z);
    EXPECT_EQ(ReconstructionOptions{}.epsilon_scale, EpsilonScale::Auto);
    EXPECT_EQ(resolved(Reconstruction::WENO, 5, WenoWeights::Z), F);
    EXPECT_EQ(resolved(Reconstruction::WENO, 7, WenoWeights::Z), F);
    EXPECT_EQ(resolved(Reconstruction::WENO, 6, WenoWeights::CentralUpwind), F);
    EXPECT_EQ(resolved(Reconstruction::WENO, 5, WenoWeights::JiangShu), D);
    EXPECT_EQ(resolved(Reconstruction::WENO, 7, WenoWeights::JiangShu), D);
    EXPECT_EQ(resolved(Reconstruction::WENO, 5, WenoWeights::ZPlus), D);
    EXPECT_EQ(resolved(Reconstruction::WENO, 3, WenoWeights::Z), D);
    EXPECT_EQ(resolved(Reconstruction::TENO, 5, WenoWeights::Z), F);
    EXPECT_EQ(resolved(Reconstruction::TENO, 8, WenoWeights::Z), F);
    EXPECT_EQ(resolved(Reconstruction::AdaptiveOrder, 5, WenoWeights::Z), F);
    EXPECT_EQ(resolved(Reconstruction::WENO, 5, WenoWeights::Z, ExtrusionStencil::Block), D);
    EXPECT_EQ(resolved(Reconstruction::TENO, 5, WenoWeights::Z, ExtrusionStencil::Block), D);
    EXPECT_EQ(resolved(Reconstruction::WENO, 5, WenoWeights::Z, ExtrusionStencil::Directional), F);
    EXPECT_EQ(resolved(Reconstruction::TENO, 5, WenoWeights::Z, ExtrusionStencil::Sector), F);
    EXPECT_EQ(resolved(Reconstruction::WENO5, 5, WenoWeights::Z), D);
    EXPECT_EQ(resolved(Reconstruction::MP5, 5, WenoWeights::Z), D);
    EXPECT_EQ(resolved(Reconstruction::Limited, 5, WenoWeights::Z), D);
    ReconstructionOptions set;
    set.epsilon_scale = EpsilonScale::DomainMean;
    EXPECT_EQ(resolved_epsilon_scale(Reconstruction::TENO, set), D);
    set.epsilon_scale = EpsilonScale::Fixed;
    set.weights = WenoWeights::JiangShu;
    EXPECT_EQ(resolved_epsilon_scale(Reconstruction::WENO, set), F);

    // Names show the epsilon where it differs from the automatic one.
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z");
    EXPECT_TRUE(ExtrusionScheme::create(o)->is_differentiable_in_form()); // the fixed epsilon
    o.recon.epsilon_scale = EpsilonScale::DomainMean;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-dm");
    EXPECT_FALSE(ExtrusionScheme::create(o)->is_differentiable_in_form());
    o.recon.epsilon_scale = EpsilonScale::Fixed;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z");
    o.recon.fixed_epsilon = 1e-30;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-eps1e-30");
    o.recon.fixed_epsilon = 1e-40;
    o.recon.weights = WenoWeights::JiangShu;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-jiang-shu-eps1e-40");
    o.recon.epsilon_scale = EpsilonScale::Auto;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-jiang-shu");
    o.reconstruction = Reconstruction::TENO;
    o.recon.weights = WenoWeights::Z;
    o.recon.order = 6;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno6");
    o.recon.weights = WenoWeights::JiangShu; // TENO ignores the weights; Jiang-Shu stays accepted
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno6");

    // The automatic scale gives the results of the scale it stands for,
    // and the presets keep Jiang and Shu's weights whatever the weights
    // option says.
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::random_form(XS);
    const Form a = test::random_form(V);
    struct Case {
        Reconstruction k;
        int order;
        WenoWeights w;
        ExtrusionStencil st;
    };
    const Case cases[] = {{Reconstruction::WENO, 5, WenoWeights::Z, ExtrusionStencil::Pencil},
                          {Reconstruction::WENO, 5, WenoWeights::JiangShu, ExtrusionStencil::Pencil},
                          {Reconstruction::WENO, 3, WenoWeights::Z, ExtrusionStencil::Pencil},
                          {Reconstruction::TENO, 5, WenoWeights::Z, ExtrusionStencil::Pencil},
                          {Reconstruction::AdaptiveOrder, 5, WenoWeights::Z, ExtrusionStencil::Pencil},
                          {Reconstruction::WENO, 5, WenoWeights::Z, ExtrusionStencil::Block},
                          {Reconstruction::WENO, 5, WenoWeights::Z, ExtrusionStencil::Directional}};
    for (const Case& c : cases) {
        ExtrusionScheme::Options automatic;
        automatic.reconstruction = c.k;
        automatic.recon.order = c.order;
        automatic.recon.weights = c.w;
        automatic.stencil = c.st;
        ExtrusionScheme::Options set = automatic;
        set.recon.epsilon_scale = resolved_epsilon_scale(c.k, automatic.recon, c.st);
        const auto sa = ExtrusionScheme::create(automatic), ss = ExtrusionScheme::create(set);
        EXPECT_EQ(sa->name(), ss->name());
        const Form ya = (*InteriorProduct::create(XS, V, sa))(X, a);
        const Form ys = (*InteriorProduct::create(XS, V, ss))(X, a);
        EXPECT_EQ(test::diff_max(ya, ys), 0) << sa->name();
    }
    ExtrusionScheme::Options p;
    p.reconstruction = Reconstruction::WENO5;
    ASSERT_EQ(p.recon.weights, WenoWeights::Z);
    ExtrusionScheme::Options js;
    js.reconstruction = Reconstruction::WENO;
    js.recon.weights = WenoWeights::JiangShu;
    const Form yp = (*InteriorProduct::create(XS, V, ExtrusionScheme::create(p)))(X, a);
    const Form yj = (*InteriorProduct::create(XS, V, ExtrusionScheme::create(js)))(X, a);
    EXPECT_LT(rel_diff(yp, yj), 1e-13);
}

TEST(Reconstructions, BvdNeedsTheFixedEpsilonAtOrderFive)
{
    // THINC-BVD after a rule of order 5 or 6 on the domain-mean epsilon
    // amplifies its oscillations next to discontinuities (FINDINGS.md
    // section 6): Error, unless the MP clip runs first. Order 3 takes the
    // domain mean and stays bounded with BVD.
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO;
    o.recon.bvd = true;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-bvd");
    o.recon.epsilon_scale = EpsilonScale::DomainMean;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.monotonicity_preserving = true;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-mp-bvd-dm");
    o.recon.monotonicity_preserving = false;
    o.recon.epsilon_scale = EpsilonScale::Auto;
    o.recon.weights = WenoWeights::JiangShu;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.order = 3;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno3-jiang-shu-bvd");
    o.reconstruction = Reconstruction::TENO;
    o.recon.weights = WenoWeights::Z;
    o.recon.order = 6;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-teno6-bvd");
    o.recon.epsilon_scale = EpsilonScale::DomainMean;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.reconstruction = Reconstruction::WENO;
    o.recon.weights = WenoWeights::CentralUpwind;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
}
