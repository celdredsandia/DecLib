// Face bounds, mixing ratios and smooth upwind switches on the block stencils
// of the extrusion interior product (ExtrusionStencil::Block and
// Directional): SSPRK3 runs of the transport of twisted n-forms keep the
// bounds, a uniform ratio is transported exactly, the frozen linearizations
// reproduce the operator, smooth switches keep the order and are smooth in
// the velocity, and the operators keep their contracts.
#include <limits>

#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

const ExtrusionStencil stencils[] = {ExtrusionStencil::Block, ExtrusionStencil::Directional};

const char* stencil_name(ExtrusionStencil s) { return s == ExtrusionStencil::Block ? "block" : "directional"; }

Real vec_min(const Form& f)
{
    Real m;
    VecMin(f.global_vec(), nullptr, &m);
    return m;
}

// A compressive velocity of one sign (the one of test_limiter.cpp).
test::VectorField velocity(int n)
{
    return [n](std::span<const Real> x, Real* v) {
        v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]);
        if (n > 1) v[1] = 0.6 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
        if (n > 2) v[2] = 0.7 + 0.3 * std::sin(2 * test::pi * (x[1] - x[2]));
    };
}

// Near vacuum: rho = 1 on a box, 1e-10 elsewhere; sigma in three pieces.
bool in_box(std::span<const Real> x)
{
    bool in = true;
    for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
    return in;
}

Real step_sigma(std::span<const Real> x) { return x[0] < 0.45 ? 1.0 : (x[0] < 0.5 ? 5.0 : 0.2); }

void step_density(std::span<const Real> x, std::span<Scalar> o) { o[0] = in_box(x) ? 1.0 : 1e-10; }

void step_entropy(std::span<const Real> x, std::span<Scalar> o) { o[0] = (in_box(x) ? 1.0 : 1e-10) * step_sigma(x); }

struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V;
    Form X;
    Real h;
};

Problem make_problem(int n, PetscInt N, int width)
{
    const auto M = test::make_manifold(n, N, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, width);
    const auto V = M->space(n, Orientation::Twisted);
    Form X = test::from_components(M->space(n - 1, Orientation::Twisted), test::flux_of(velocity(n), n), {4});
    return {M, V, std::move(X), Real(1) / N};
}

std::shared_ptr<const ExtrusionScheme> scheme(ExtrusionStencil st, FaceBound bound,
                                              RatioBounds ratio = RatioBounds::Local, int velocity_order = 2,
                                              Reconstruction r = Reconstruction::WENO5)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.bound = bound;
    o.ratio_bounds = ratio;
    o.velocity_order = velocity_order;
    o.stencil = st;
    return ExtrusionScheme::create(o);
}

std::shared_ptr<const ExtrusionScheme> switched(ExtrusionStencil st, Reconstruction r, UpwindSwitch sw, Real width,
                                                int velocity_order = 2)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.upwind_switch = sw;
    o.switch_width = width;
    o.velocity_order = velocity_order;
    o.stencil = st;
    return ExtrusionScheme::create(o);
}

struct Extremes {
    Real rho = std::numeric_limits<Real>::infinity();
    Real lower = std::numeric_limits<Real>::infinity();
    Real upper = std::numeric_limits<Real>::infinity();
};

// SSPRK3 steps of (rho, s) with s carried by rho (when carrier); returns the
// smallest density and the smallest s - sigma_lo rho and sigma_hi rho - s over
// every stage.
Extremes run(const Problem& p, const std::shared_ptr<const ExtrusionScheme>& sc, bool carrier, Form& rho, Form& s,
             Real dt, int steps, Real sigma_lo, Real sigma_hi)
{
    Form cr = rho.copy(), cs = s.copy();
    const auto Lr = LieDerivative::create(p.X, p.V, sc);
    LieOptions so;
    if (carrier) so.mixing_ratio = MixingRatio{&cr, sigma_lo, sigma_hi};
    const auto Ls = LieDerivative::create(p.X, p.V, sc, so);
    Form kr = p.V->zeros(), ks = p.V->zeros();
    Extremes e;
    auto record = [&](const Form& r, const Form& q) {
        e.rho = std::min(e.rho, vec_min(r));
        Form t = q.copy();
        t.axpy(-sigma_lo, r);
        e.lower = std::min(e.lower, vec_min(t));
        t = r.copy();
        t.scale(sigma_hi).axpy(-1, q);
        e.upper = std::min(e.upper, vec_min(t));
    };
    auto euler = [&](Form& r, Form& q) {
        Lr->apply(cr, kr);
        Ls->apply(cs, ks);
        VecCopy(cr.global_vec(), r.global_vec());
        VecCopy(cs.global_vec(), q.global_vec());
        r.axpy(-dt, kr);
        q.axpy(-dt, ks);
    };
    Form r1 = rho.copy(), q1 = s.copy();
    for (int k = 0; k < steps; ++k) {
        VecCopy(rho.global_vec(), cr.global_vec());
        VecCopy(s.global_vec(), cs.global_vec());
        euler(r1, q1);
        record(r1, q1);
        VecCopy(r1.global_vec(), cr.global_vec());
        VecCopy(q1.global_vec(), cs.global_vec());
        euler(r1, q1);
        r1.scale(0.25).axpy(0.75, rho);
        q1.scale(0.25).axpy(0.75, s);
        record(r1, q1);
        VecCopy(r1.global_vec(), cr.global_vec());
        VecCopy(q1.global_vec(), cs.global_vec());
        euler(r1, q1);
        rho.scale(Real(1) / 3).axpy(Real(2) / 3, r1);
        s.scale(Real(1) / 3).axpy(Real(2) / 3, q1);
        record(rho, s);
    }
    return e;
}

} // namespace

TEST(BlockLimiters, PositiveBoundKeepsDensitiesNonnegative)
{
    // 2D near vacuum under SSPRK3 at a quarter of the upwind CFL number,
    // with the product terms of velocity orders 2 and 4 (and 6 on blocks).
    const auto p = make_problem(2, 40, 5);
    const Real dt = 0.25 * p.h / 2.5;
    for (ExtrusionStencil st : stencils)
        for (int vo : {2, 4, 6}) {
            if (st == ExtrusionStencil::Directional && vo == 6) continue;
            for (bool limited : {false, true}) {
                Form rho = test::from_components(p.V, step_density, {4});
                Form s = test::from_components(p.V, step_entropy, {4});
                const auto sc = scheme(st, limited ? FaceBound::Positive : FaceBound::None, RatioBounds::Local, vo);
                const auto e = run(p, sc, false, rho, s, dt, 30, 0.2, 5.0);
                SCOPED_TRACE(sc->name());
                if (limited) EXPECT_GE(e.rho, -1e-14);
                else EXPECT_LT(e.rho, -1e-6); // the plain blocks undershoot near vacuum
            }
        }
}

TEST(BlockLimiters, MixingRatioKeepsTheEntropyBounds)
{
    const auto p = make_problem(2, 40, 5);
    const Real dt = 0.25 * p.h / 2.5;
    for (ExtrusionStencil st : stencils) {
        for (int vo : {2, 4})
            for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed}) {
                Form rho = test::from_components(p.V, step_density, {4});
                Form s = test::from_components(p.V, step_entropy, {4});
                const auto sc = scheme(st, FaceBound::Positive, rb, vo);
                const auto e = run(p, sc, true, rho, s, dt, 30, 0.2, 5.0);
                SCOPED_TRACE(sc->name() + " ratio bounds " + std::to_string(static_cast<int>(rb)));
                EXPECT_GE(e.rho, -1e-14);
                EXPECT_GE(e.lower, -1e-13);
                EXPECT_GE(e.upper, -1e-13);
            }
        // Without the mixing ratio the blocks break an entropy bound.
        Form rho = test::from_components(p.V, step_density, {4});
        Form s = test::from_components(p.V, step_entropy, {4});
        const auto e = run(p, scheme(st, FaceBound::Positive), false, rho, s, dt, 30, 0.2, 5.0);
        EXPECT_LT(std::min(e.lower, e.upper), -1e-6) << stencil_name(st);
    }
}

TEST(BlockLimiters, UniformRatioIsTransportedExactly)
{
    // Local and relaxed bounds collapse to the uniform ratio, so the face
    // ratio is exact whatever the weights. With global bounds the face ratio
    // is alpha's own reconstruction over the carrier's: exact for the
    // scale-invariant directional weights (up to the cancellation in carrier
    // face values of about 1e-10, differences of O(1) terms next to the
    // vacuum); the multi-resolution weights of Zhu and Shu are not scale
    // invariant (tau / (beta + eps) has degree 2 in the data), so alpha = c rho
    // has other weights than rho and the block stencil is left out there.
    const auto p = make_problem(2, 24, 5);
    const Form rho = test::from_components(p.V, step_density, {4});
    Form s = rho.copy();
    s.scale(3.7);
    for (ExtrusionStencil st : stencils)
        for (int vo : {2, 4})
            for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed}) {
                if (st == ExtrusionStencil::Block && rb == RatioBounds::Global) continue;
                const Real tol = rb == RatioBounds::Global ? 1e-8 : 1e-12;
                const auto sc = scheme(st, FaceBound::Positive, rb, vo);
                LieOptions o;
                o.mixing_ratio = {&rho, 0.0, 10.0};
                Form Lr = p.V->zeros(), Ls = p.V->zeros();
                LieDerivative::create(p.X, p.V, sc)->apply(rho, Lr);
                LieDerivative::create(p.X, p.V, sc, o)->apply(s, Ls);
                Ls.axpy(-3.7, Lr);
                EXPECT_LT(Ls.norm_max(), tol * Lr.norm_max()) << sc->name();
            }
}

TEST(BlockLimiters, MultiResolutionWeightsAreNotScaleInvariant)
{
    // The documented exception above: i_X (c rho) != c i_X rho for the
    // multi-resolution blocks on rough data, while the directional blocks
    // are homogeneous of degree 1.
    const auto p = make_problem(2, 24, 5);
    const Form rho = test::from_components(p.V, step_density, {4});
    Form s = rho.copy();
    s.scale(3.7);
    for (ExtrusionStencil st : stencils) {
        const auto sc = scheme(st, FaceBound::None);
        Form Lr = p.V->zeros(), Ls = p.V->zeros();
        LieDerivative::create(p.X, p.V, sc)->apply(rho, Lr);
        LieDerivative::create(p.X, p.V, sc)->apply(s, Ls);
        Ls.axpy(-3.7, Lr);
        if (st == ExtrusionStencil::Block) EXPECT_GT(Ls.norm_max(), 1e-3 * Lr.norm_max());
        else EXPECT_LT(Ls.norm_max(), 1e-12 * Lr.norm_max());
    }
}

TEST(BlockLimiters, UnclippedMixingRatioIsTheReconstructionOfTheForm)
{
    // Without ratio bounds, on positive data, the mixing-ratio face value is
    // the form's own reconstruction, product terms included.
    auto rho_f = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = 1 + 0.5 * std::sin(2 * test::pi * (x[0] + x[1]));
    };
    auto s_f = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = (1 + 0.5 * std::sin(2 * test::pi * (x[0] + x[1]))) * (2 + std::cos(2 * test::pi * (x[0] - 2 * x[1])));
    };
    const Real inf = std::numeric_limits<Real>::infinity();
    const auto p = make_problem(2, 20, 5);
    const Form rho = test::from_components(p.V, rho_f, {6});
    const Form s = test::from_components(p.V, s_f, {6});
    for (ExtrusionStencil st : stencils)
        for (int vo : {2, 4}) {
            const auto sc = scheme(st, FaceBound::Positive, RatioBounds::Global, vo);
            LieOptions o;
            o.mixing_ratio = {&rho, -inf, inf};
            Form mixed = p.V->zeros(), plain = p.V->zeros();
            LieDerivative::create(p.X, p.V, sc, o)->apply(s, mixed);
            LieDerivative::create(p.X, p.V, sc)->apply(s, plain);
            mixed.axpy(-1, plain);
            EXPECT_LT(mixed.norm_max(), 1e-12 * plain.norm_max()) << sc->name();
        }
}

TEST(BlockLimiters, FrozenLinearizationsAreConsistent)
{
    for (int n : {2, 3})
        for (ExtrusionStencil st : stencils) {
            if (n == 3 && st == ExtrusionStencil::Directional) continue;
            const PetscInt N = n == 2 ? 12 : 8;
            const auto p = make_problem(n, N, st == ExtrusionStencil::Directional ? 5 : 3);
            const Form rho = test::from_components(p.V, step_density, {4});
            const Form s = test::from_components(p.V, step_entropy, {4});
            for (bool carrier : {false, true}) {
                const auto sc = scheme(st, FaceBound::Positive, RatioBounds::Relaxed, 4);
                const auto ip = carrier ? InteriorProduct::create(p.X.space_ptr(), p.V, sc, {&rho, 0.2, 5.0})
                                        : InteriorProduct::create(p.X.space_ptr(), p.V, sc);
                const Form& a = carrier ? s : rho;
                const Form want = (*ip)(p.X, a);
                SCOPED_TRACE(std::to_string(n) + "D " + sc->name() + (carrier ? " mixing ratio" : " positive"));
                const OpPtr Lf = ip->linearization(p.X, a);
                Form got = (*Lf)(a);
                EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max());
                // Matrix, action and transpose agree to round-off in the entries: next to the vacuum the
                // mixing ratio's linearization has entries of order P_t(rho) / rho_f (the ratio's
                // sensitivity), so the tolerance scales with the norms of the matrix.
                const Form v = test::random_form(p.V), w = test::random_form(ip->range());
                Mat A = Lf->assemble(MATAIJ);
                Form Av = ip->range()->zeros(), ATw = p.V->zeros();
                MatMult(A, v.global_vec(), Av.global_vec());
                MatMultTranspose(A, w.global_vec(), ATw.global_vec());
                PetscReal n_inf, n_one;
                MatNorm(A, NORM_INFINITY, &n_inf);
                MatNorm(A, NORM_1, &n_one);
                MatDestroy(&A);
                EXPECT_LT(test::diff_max((*Lf)(v), Av), 1e-14 * n_inf * v.norm_max());
                Form t = p.V->zeros();
                Lf->apply_transpose(w, t);
                EXPECT_LT(test::diff_max(t, ATw), 1e-14 * n_one * w.norm_max());
                const OpPtr Lx = ip->approximate_jacobian_left(p.X, a);
                got = (*Lx)(p.X);
                EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max());
                const Form z = test::random_form(p.X.space_ptr());
                Form Tw = p.X.space_ptr()->zeros();
                Lx->apply_transpose(w, Tw);
                EXPECT_NEAR(test::dot((*Lx)(z), w), test::dot(z, Tw), 1e-11 * (1 + std::abs(test::dot(z, Tw))));
            }
        }
}

namespace {

// i_X alpha in 2D for the straight k-form alpha of test::TrigForm and the
// flux X of U; returns the relative max-norm error and, through out, the result.
Real switch_error(PetscInt N, int k, const std::shared_ptr<const ExtrusionScheme>& sc, const test::VectorField& U)
{
    const auto M = test::make_manifold(2, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                       sc->stencil_width());
    const test::TrigForm w{2, k};
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(k, Orientation::Straight);
    const Form X = XS->from_vector_field(test::vector_of(U, 2), FieldKind::NMinusOneForm, {6});
    const Form a = test::from_components(V, w.value(), {6});
    const auto ip = InteriorProduct::create(XS, V, sc);
    const Form got = (*ip)(X, a);
    const Form want = test::from_components(ip->range(), test::interior_of(U, w.value(), 2, k), {6});
    return test::diff_max(got, want) / want.norm_max();
}

} // namespace

TEST(BlockLimiters, SmoothSwitchesKeepTheOrder)
{
    // A velocity whose components change sign: the blended block
    // reconstructions keep the order of the one-sided ones.
    const test::VectorField U = [](std::span<const Real> x, Real* v) {
        v[0] = std::sin(2 * test::pi * x[1]) + Real(0.3);
        v[1] = Real(0.8) * std::cos(2 * test::pi * x[0]) - Real(0.2);
    };
    struct Case {
        Reconstruction r;
        Real min_rate;
    };
    for (ExtrusionStencil st : stencils)
        for (const Case c : {Case{Reconstruction::WENO3, 2.6}, Case{Reconstruction::WENO5, 4.4}})
            for (UpwindSwitch sw : {UpwindSwitch::Sign, UpwindSwitch::Tanh, UpwindSwitch::Algebraic})
                for (int k = 1; k <= 2; ++k) {
                    if (st == ExtrusionStencil::Directional && c.r == Reconstruction::WENO3) continue;
                    const auto sc = switched(st, c.r, sw, sw == UpwindSwitch::Sign ? 0 : 0.2, 6);
                    const Real e1 = switch_error(16, k, sc, U), e2 = switch_error(32, k, sc, U);
                    const Real rate = std::log2(e1 / e2);
                    PetscPrintf(PETSC_COMM_WORLD, "  k=%d %-36s error %.3e -> %.3e  rate %.2f\n", k, sc->name().c_str(),
                                e1, e2, rate);
                    EXPECT_GT(rate, c.min_rate) << "k=" << k << " " << sc->name() << " errors " << e1 << " " << e2;
                }
}

TEST(BlockLimiters, SmoothSwitchesAreSmoothInTheVelocity)
{
    // g(c) = i_X alpha for the constant velocity c (1, 0.5): with the sign
    // switch its one-sided derivatives at c = 0 are the left and the right
    // block reconstructions, which differ; a smooth switch makes them agree.
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const test::TrigForm w{2, 1};
    const Form a = test::from_components(V, w.value(), {6});
    auto kink = [&](const std::shared_ptr<const ExtrusionScheme>& sc) {
        const Real e = 1e-6;
        const auto ip = InteriorProduct::create(XS, V, sc);
        const auto at = [&](Real c) {
            const test::VectorField U = [c](std::span<const Real>, Real* v) {
                v[0] = c;
                v[1] = Real(0.5) * c;
            };
            return (*ip)(XS->from_vector_field(test::vector_of(U, 2), FieldKind::NMinusOneForm, {2}), a);
        };
        const Form gp = at(e), g0 = at(0), gm = at(-e);
        Form right = gp.copy();
        right.axpy(-1, g0).scale(1 / e);
        Form left = g0.copy();
        left.axpy(-1, gm).scale(1 / e);
        return test::diff_max(right, left);
    };
    for (ExtrusionStencil st : stencils)
        for (Reconstruction r : {Reconstruction::WENO3, Reconstruction::WENO5}) {
            const Real sign = kink(switched(st, r, UpwindSwitch::Sign, 0));
            EXPECT_GT(sign, 1e-9) << stencil_name(st) << " sign switch, reconstruction " << static_cast<int>(r);
            for (UpwindSwitch sw : {UpwindSwitch::Tanh, UpwindSwitch::Algebraic}) {
                const Real smooth = kink(switched(st, r, sw, 0.1));
                EXPECT_LT(smooth, 1e-3 * sign) << stencil_name(st) << " smooth switch " << static_cast<int>(sw)
                                               << ", reconstruction " << static_cast<int>(r);
            }
        }
}

TEST(BlockLimiters, SmoothSwitchesKeepTheContracts)
{
    // The frozen linearizations of the switched blocks reproduce the
    // operator; the linear operators, their transposes and the Lie
    // derivative's Jacobian keep their contracts.
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto U = test::smooth_velocity();
    const Form X = XS->from_vector_field(test::vector_of(U, 2), FieldKind::NMinusOneForm, {4});
    for (ExtrusionStencil st : stencils) {
        const auto sc = switched(st, Reconstruction::WENO5, UpwindSwitch::Algebraic, 0.3, 4);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const Form a = test::random_form(V);
            const auto ip = InteriorProduct::create(XS, V, sc);
            const Form want = (*ip)(X, a);
            const Form got = (*ip->linearization(X, a))(a);
            EXPECT_LT(test::diff_max(got, want), 1e-11 * (1 + want.norm_max())) << "k=" << k << " " << sc->name();
            test::check_linear_contract(ip->linearization(X, a), "k=" + std::to_string(k) + " " + sc->name());
        }
        for (int k = 0; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const Form a = test::random_form(V);
            // The first derivative has jumps where two of the indicators in tau are equal (|beta_i - beta_j|); with
            // k = 0 one is less than 1e-5 from this random state.
            test::ContractOptions o;
            o.second_taylor_step = 1e-7;
            test::check_nonlinear_contract(*LieDerivative::create(X, V, sc), a,
                                           "k=" + std::to_string(k) + " Lie " + sc->name(), o);
        }
    }
}


TEST(BlockLimiters, MixingRatioOfTheCarrierIsTheCarrier)
{
    // The carrier transported as its own mixing ratio (ratio 1) gets the
    // carrier's fluxes, also next to vacuum: there a block's face carrier can
    // be a small difference of O(1) terms, and the ratio weights lam / rho_f
    // amplified rounding to 1e-4 of the flux before the upwind-ratio
    // fallback (which broke the entropy bounds by 3e-12 after 30 steps on 4
    // ranks).
    const auto p = make_problem(2, 40, 5);
    for (ExtrusionStencil st : {ExtrusionStencil::Pencil, ExtrusionStencil::Block, ExtrusionStencil::Directional})
        for (int vo : {2, 4}) {
            Form rho = test::from_components(p.V, step_density, {4});
            const Form copy = rho.copy();
            const auto sc = scheme(st, FaceBound::Positive, RatioBounds::Local, vo);
            LieOptions so;
            so.mixing_ratio = MixingRatio{&rho, 0.2, 5.0};
            Form k1 = p.V->zeros(), k2 = p.V->zeros();
            LieDerivative::create(p.X, p.V, sc)->apply(rho, k1);
            LieDerivative::create(p.X, p.V, sc, so)->apply(copy, k2);
            EXPECT_LT(test::diff_max(k1, k2), 1e-14 * k1.norm_max()) << sc->name();
        }
}
