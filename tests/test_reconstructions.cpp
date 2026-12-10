// The reconstruction framework of the extrusion interior product
// (ReconstructionOptions): the WENO family with Jiang-Shu weights against
// the WENO3 and WENO5 presets on every grid kind, its operator contract,
// and its validation.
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
            const auto s = ExtrusionScheme::weno(5, WenoWeights::JiangShu);
            test::check_linear_contract(InteriorProduct::create(XS, V, s)->linearization(X, a),
                                        what + " linearization");
            test::check_nonlinear_contract(*LieDerivative::create(X, V, ExtrusionScheme::weno(3, WenoWeights::JiangShu)),
                                           a, what + " Lie derivative");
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
    EXPECT_THROW(ExtrusionScheme::weno(7, WenoWeights::JiangShu), Error);
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO;
    o.stencil = ExtrusionStencil::Block;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    // The topology must hold the halo the order needs.
    const auto M = test::make_manifold(2, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    EXPECT_THROW(InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                         ExtrusionScheme::weno(5, WenoWeights::JiangShu)),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                            ExtrusionScheme::weno(3, WenoWeights::JiangShu)));
}
