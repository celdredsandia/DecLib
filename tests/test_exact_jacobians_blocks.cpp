// Exact Jacobians of the extrusion reconstructions on block stencils
// (ExtrusionStencil::Block, Directional, Sector; InteriorProduct::
// derivative_in_form()): which block schemes are differentiable, the
// derivative against central differences (multi-resolution, directional and
// sector weights with every block rule, 1D to 3D, periodic and bounded,
// velocity orders 2 and 4, smooth upwind switches, physical indicators on a
// mapped grid), Euler's identity J(a) a = i_X a for the scale-invariant
// rules (also the sharp TENO cutoff and the block limiters, whose
// derivative is that of the active branch), the composed Lie derivative
// (Taylor tests through the contracts) and the transposes.
#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;
namespace mp = test::mapped;

namespace {

std::shared_ptr<const ExtrusionScheme> block_scheme(const std::string& spec, ExtrusionStencil st,
                                                    int velocity_order = 2, UpwindSwitch sw = UpwindSwitch::Sign)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.stencil = st;
    o.velocity_order = velocity_order;
    o.upwind_switch = sw;
    if (sw != UpwindSwitch::Sign) o.switch_width = 0.5;
    return ExtrusionScheme::create(o);
}

constexpr ExtrusionStencil block_stencils[] = {ExtrusionStencil::Block, ExtrusionStencil::Directional,
                                               ExtrusionStencil::Sector};

std::string stencil_label(ExtrusionStencil st)
{
    return st == ExtrusionStencil::Block ? "block" : st == ExtrusionStencil::Directional ? "directional" : "sector";
}

// The differentiable block rules (fixed epsilon).
const char* const smooth_specs[] = {"weno:3:jiang_shu:eps=1e-6", "weno:5:jiang_shu:eps=1e-6", "weno:3:z:eps=1e-6",
                                    "weno:5:z:eps=1e-6", "teno:5:smooth:eps=1e-6"};

// max |D v - R| relative to max |D v|, R the Richardson extrapolation of the
// central differences of i_X (as in test_exact_jacobians.cpp).
Real fd_error(const InteriorProduct& ip, const Form& X, const Form& a, const OpPtr& D, const Form& v, Real h)
{
    Form dv = D->range()->zeros();
    D->apply(v, dv);
    auto central = [&](Real s) {
        Form ap = a.copy(), am = a.copy();
        ap.axpy(s, v);
        am.axpy(-s, v);
        Form fp = ip(X, ap);
        const Form fm = ip(X, am);
        fp.axpy(-1, fm);
        fp.scale(1 / (2 * s));
        return fp;
    };
    Form r = central(h / 2);
    r.scale(Real(4) / 3);
    r.axpy(Real(-1) / 3, central(h));
    return test::diff_max(r, dv) / std::max<Real>(dv.norm_max(), 1e-300);
}

PetscInt cells(int n, ExtrusionStencil st)
{
    if (n == 1) return 24;
    if (n == 2) return st == ExtrusionStencil::Block ? 10 : 12;
    return st == ExtrusionStencil::Block ? 6 : 10;
}

} // namespace

TEST(ExactJacobiansBlocks, DifferentiableSchemes)
{
    for (ExtrusionStencil st : block_stencils) {
        for (const char* s : smooth_specs)
            EXPECT_TRUE(block_scheme(s, st)->is_differentiable_in_form()) << s << " " << stencil_label(st);
        // The sharp TENO cutoff, the presets (domain-mean epsilon) and face bounds are not.
        for (const char* s : {"teno:5:eps=1e-6", "weno5", "weno3", "weno:5:z"})
            EXPECT_FALSE(block_scheme(s, st)->is_differentiable_in_form()) << s << " " << stencil_label(st);
        ExtrusionScheme::Options o;
        test::apply_recon_spec("weno:5:z:eps=1e-6", o);
        o.stencil = st;
        o.bound = FaceBound::Positive;
        EXPECT_FALSE(ExtrusionScheme::create(o)->is_differentiable_in_form()) << stencil_label(st);
    }
    // The block limiters select branches.
    for (const char* s : {"limited:barth_jespersen", "limited:venkatakrishnan", "limited:mlp"})
        EXPECT_FALSE(block_scheme(s, ExtrusionStencil::Block)->is_differentiable_in_form()) << s;
}

TEST(ExactJacobiansBlocks, MatchCentralDifferences)
{
    // Every differentiable block rule on the three block stencils, 1D to 3D,
    // periodic and bounded (blocks shifted inward at walls, exterior cells
    // upstream), straight and twisted forms of every degree.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (ExtrusionStencil st : block_stencils) {
                if (n == 1 && st == ExtrusionStencil::Sector) continue; // = Directional in 1D
                for (const char* spec : smooth_specs) {
                    const std::string sp = spec;
                    // 3D: one rule per stencil (the sectors have eight one-sided candidates).
                    if (n == 3 && sp != (st == ExtrusionStencil::Block ? "weno:5:z:eps=1e-6" : "weno:3:jiang_shu:eps=1e-6"))
                        continue;
                    const auto s = block_scheme(spec, st);
                    const auto M = test::make_manifold(n, cells(n, st), periodic, GridMapping::straight_on_primal(), 1,
                                                       PETSC_COMM_WORLD, s->stencil_width());
                    const auto XS = M->space(n - 1, Orientation::Twisted);
                    const Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k)
                        for (Orientation ori : {Orientation::Straight, Orientation::Twisted}) {
                            // Block stencils host forms on the primal complex of bounded grids.
                            if ((n == 3 || !periodic) && ori == Orientation::Twisted) continue;
                            const auto V = M->space(k, ori);
                            const Form a = test::random_form(V);
                            const Form v = test::random_form(V);
                            const auto ip = InteriorProduct::create(XS, V, s);
                            ASSERT_TRUE(ip->has_exact_jacobian_right());
                            const OpPtr D = ip->derivative_in_form(X, a);
                            const std::string what = sp + " " + stencil_label(st) + " " + std::to_string(n) +
                                                     "D k=" + std::to_string(k) + (periodic ? " periodic" : " bounded") +
                                                     (ori == Orientation::Straight ? " straight" : " twisted");
                            EXPECT_LT(fd_error(*ip, X, a, D, v, 1e-5), 1e-7) << what;
                        }
                }
            }
}

TEST(ExactJacobiansBlocks, ProductTermsSwitchesAndInflow)
{
    // Velocity order 4 (the product terms read the derivative weights), a
    // smooth upwind switch (both sides), and a bounded grid with exterior
    // values of alpha (inflow data held fixed).
    for (ExtrusionStencil st : block_stencils)
        for (bool periodic : {true, false}) {
            const auto s0 = block_scheme("weno:5:z:eps=1e-6", st, 4);
            const auto M = test::make_manifold(2, 12, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                               s0->stencil_width());
            const auto XS = M->space(1, Orientation::Twisted);
            const Form X = test::random_form(XS);
            const auto V = M->space(2, Orientation::Straight);
            Form a = test::random_form(V);
            if (!periodic)
                a.set_exterior_values([](std::span<const Real> x, std::span<Scalar> v) {
                    for (auto& c : v) c = 1 + 0.5 * std::sin(3 * x[0] + 2 * x[1]);
                }, test::components_kind(*V));
            const Form v = test::random_form(V);
            for (const char* spec : {"weno:5:z:eps=1e-6", "weno:3:jiang_shu:eps=1e-6", "teno:5:smooth:eps=1e-6"})
                for (UpwindSwitch sw : {UpwindSwitch::Sign, UpwindSwitch::Tanh}) {
                    const auto s = block_scheme(spec, st, 4, sw);
                    const auto ip = InteriorProduct::create(XS, V, s);
                    const std::string what = std::string(spec) + " " + stencil_label(st) +
                                             (sw == UpwindSwitch::Sign ? "" : " tanh") +
                                             (periodic ? " periodic" : " bounded");
                    EXPECT_LT(fd_error(*ip, X, a, ip->derivative_in_form(X, a), v, 1e-5), 1e-7) << what;
                }
        }
}

TEST(ExactJacobiansBlocks, PhysicalIndicators)
{
    // IndicatorSpace::Physical on a smooth map: the weights read the physical
    // densities and an epsilon floor from the density of the upwind cell,
    // both differentiated.
    const mp::Perturbed P{2, Real(0.1)};
    for (ExtrusionStencil st : block_stencils) {
        ExtrusionScheme::Options o;
        test::apply_recon_spec("weno:5:z:eps=1e-6", o);
        o.stencil = st;
        o.velocity_order = 4;
        o.indicators = IndicatorSpace::Physical;
        const auto s = ExtrusionScheme::create(o);
        const auto M = mp::analytic_manifold(2, {true, true, true}, [&](auto& g) {
            g.map = P.map();
            g.jacobian = P.jacobian();
        }, {12, 12, 12}, GridMapping::straight_on_primal(), s->stencil_width());
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const Form a = test::random_form(V);
            const Form v = test::random_form(V);
            const auto ip = InteriorProduct::create(XS, V, s);
            EXPECT_LT(fd_error(*ip, X, a, ip->derivative_in_form(X, a), v, 1e-5), 1e-7)
                << stencil_label(st) << " k=" << k;
        }
    }
}

TEST(ExactJacobiansBlocks, EulerIdentityForActiveBranches)
{
    // Scale-invariant rules (tiny epsilon): J(a) a = i_X a, also for the
    // sharp TENO cutoff and the Barth-Jespersen and MLP block limiters (the
    // derivative of the active branch). Venkatakrishnan's epsilon scales
    // with the densities (K^3 times the domain-mean scale) but is held
    // fixed, so the identity needs a small K (K = 1e-2 leaves up to 1e-2
    // relative where an increment is small). (The multi-resolution Jiang-Shu
    // rule squares its global indicator and is not scale invariant.)
    struct Case {
        const char* spec;
        ExtrusionStencil st;
        Real tol;
    };
    const Case cases[] = {{"weno:5:z:eps=1e-40", ExtrusionStencil::Block, 1e-10},
                          {"teno:5:eps=1e-40", ExtrusionStencil::Block, 1e-10},
                          {"weno:5:jiang_shu:eps=1e-40", ExtrusionStencil::Directional, 1e-10},
                          {"teno:5:eps=1e-40", ExtrusionStencil::Directional, 1e-10},
                          {"weno:3:z:eps=1e-40", ExtrusionStencil::Sector, 1e-10},
                          {"teno:5:eps=1e-40", ExtrusionStencil::Sector, 1e-10},
                          {"limited:barth_jespersen", ExtrusionStencil::Block, 1e-10},
                          {"limited:mlp", ExtrusionStencil::Block, 1e-10},
                          {"limited:venkatakrishnan:k=0.0001", ExtrusionStencil::Block, 1e-8}};
    for (bool periodic : {true, false})
        for (const Case& c : cases)
            for (int vo : {2, 4}) {
                const auto s = block_scheme(c.spec, c.st, vo);
                const auto M = test::make_manifold(2, 12, periodic, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, s->stencil_width());
                const auto XS = M->space(1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 1; k <= 2; ++k) {
                    const auto V = M->space(k, Orientation::Straight);
                    const Form a = test::random_form(V);
                    const auto ip = InteriorProduct::create(XS, V, s);
                    const Form want = (*ip)(X, a);
                    const Form got = (*ip->derivative_in_form(X, a))(a);
                    EXPECT_LT(test::diff_max(got, want), c.tol * want.norm_max())
                        << c.spec << " " << stencil_label(c.st) << " u" << vo << " k=" << k
                        << (periodic ? " periodic" : " bounded");
                }
            }
}

TEST(ExactJacobiansBlocks, BlockLimitersMatchCentralDifferences)
{
    // The block limiters on random data: phi is the limiter of one vertex
    // (Barth-Jespersen and MLP: the ratio of the bound to the increment;
    // Venkatakrishnan's smooth function), away from the kinks where the
    // active vertex or bound changes. Venkatakrishnan with a small K, so
    // that its domain-mean epsilon (held fixed) hardly moves.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (const char* spec : {"limited:barth_jespersen", "limited:mlp", "limited:venkatakrishnan:k=0.0001"})
                for (int vo : {2, 4}) {
                    if (n == 3 && vo == 4) continue;
                    const auto s = block_scheme(spec, ExtrusionStencil::Block, vo);
                    const PetscInt N = n == 1 ? 16 : n == 2 ? 10 : 6;
                    const auto M = test::make_manifold(n, N, periodic, GridMapping::straight_on_primal(), 1,
                                                       PETSC_COMM_WORLD, s->stencil_width());
                    const auto XS = M->space(n - 1, Orientation::Twisted);
                    const Form X = test::random_form(XS);
                    for (int k = 1; k <= n; ++k) {
                        const auto V = M->space(k, Orientation::Straight);
                        const Form a = test::random_form(V);
                        const Form v = test::random_form(V);
                        const auto ip = InteriorProduct::create(XS, V, s);
                        EXPECT_LT(fd_error(*ip, X, a, ip->derivative_in_form(X, a), v, 1e-5), 1e-7)
                            << spec << " " << n << "D k=" << k << " u" << vo << (periodic ? " periodic" : " bounded");
                    }
                }
}

TEST(ExactJacobiansBlocks, ContractsAndLieDerivative)
{
    // The derivative's operator contract (assembly, matrix-free apply,
    // transpose) on every block stencil, and the composed Lie derivative's
    // exact Jacobian (Taylor test in the contract) with the directional
    // Jiang-Shu weights, which have no global indicator and so no kinks.
    for (ExtrusionStencil st : block_stencils) {
        const auto s = block_scheme("weno:5:z:eps=1e-6", st, 4);
        const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                           s->stencil_width());
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const Form a = test::random_form(V);
            const auto ip = InteriorProduct::create(XS, V, s);
            test::check_linear_contract(ip->derivative_in_form(X, a), stencil_label(st) + " k=" + std::to_string(k));
        }
    }
    for (bool periodic : {true, false}) {
        const auto s = block_scheme("weno:5:jiang_shu:eps=1e-2", ExtrusionStencil::Directional, 4);
        const auto M = test::make_manifold(2, 12, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                           s->stencil_width());
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 0; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const auto L = LieDerivative::create(X, V, s);
            EXPECT_TRUE(L->has_exact_jacobian());
            const std::string what = "directional k=" + std::to_string(k) + (periodic ? " periodic" : " bounded");
            const Form a = test::random_form(V);
            test::check_nonlinear_contract(*L, a, what);
            const Form v = test::random_form(V);
            EXPECT_GT(test::diff_max((*L->approximate_jacobian(a))(v), (*L->jacobian(a))(v)), 1e-6) << what;
        }
    }
}

TEST(ExactJacobiansBlocks, Errors)
{
    // Face bounds and mixing ratios on blocks still throw.
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::random_form(XS);
    const Form a = test::random_form(V);
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:z:eps=1e-6", o);
    o.stencil = ExtrusionStencil::Block;
    o.bound = FaceBound::Positive;
    EXPECT_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::create(o))->derivative_in_form(X, a), TypeError);
    o.bound = FaceBound::None;
    Form rho = V->zeros();
    rho.fill(3);
    const auto ipm = InteriorProduct::create(XS, V, ExtrusionScheme::create(o), MixingRatio{&rho});
    EXPECT_THROW((void)ipm->derivative_in_form(X, a), TypeError);
    // The block limiters: exact_jacobian_right() throws, derivative_in_form() works.
    const auto ipl = InteriorProduct::create(XS, V, block_scheme("limited:barth_jespersen", ExtrusionStencil::Block));
    EXPECT_FALSE(ipl->has_exact_jacobian_right());
    EXPECT_THROW((void)ipl->exact_jacobian_right(X, a), TypeError);
    EXPECT_NO_THROW((void)ipl->derivative_in_form(X, a));
}
