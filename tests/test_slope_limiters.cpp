// Limited reconstructions on pencils: the TVD (MUSCL) limited linear
// reconstruction with five slope limiters (Reconstruction::Limited), MP5,
// PPM with the extremum-preserving limiter, and the monotonicity-preserving
// clip after the WENO, TENO and adaptive-order families
// (ReconstructionOptions::monotonicity_preserving): reproduction of lines
// (uniform and irregular cells, the one-sided slopes at walls), orders on
// smooth periodic data, the step overshoot of every scheme, positivity and
// mixing-ratio bounds under SSP-RK3, the operator contract, and validation.
#include <limits>

#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

PetscInt cells(int n) { return n == 1 ? 20 : (n == 2 ? 12 : 10); }

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

// The limited schemes and the MP clip after one member of each family.
std::vector<ExtrusionScheme::Options> variants(int velocity_order = 2)
{
    std::vector<ExtrusionScheme::Options> v;
    for (SlopeLimiter l : {SlopeLimiter::Minmod, SlopeLimiter::VanLeer, SlopeLimiter::MonotonizedCentral,
                           SlopeLimiter::Koren, SlopeLimiter::Superbee})
        v.push_back(ExtrusionScheme::limited(l, velocity_order)->options());
    v.push_back(ExtrusionScheme::mp5(4, velocity_order)->options());
    v.push_back(ExtrusionScheme::ppm(velocity_order)->options());
    for (Reconstruction r : {Reconstruction::WENO, Reconstruction::TENO, Reconstruction::AdaptiveOrder}) {
        ExtrusionScheme::Options o;
        o.reconstruction = r;
        o.recon.order = r == Reconstruction::TENO ? 6 : 5;
        o.recon.weights = r == Reconstruction::WENO ? WenoWeights::Z : WenoWeights::JiangShu;
        o.recon.monotonicity_preserving = true;
        o.velocity_order = velocity_order;
        v.push_back(o);
    }
    return v;
}

std::string name_of(const ExtrusionScheme::Options& o) { return ExtrusionScheme::create(o)->name(); }

// A linear k-form (components differ).
FormFunction linear(int ncomp)
{
    return [ncomp](std::span<const Real> x, std::span<Scalar> v) {
        for (int c = 0; c < ncomp; ++c) {
            Real s = 0.4 + 0.2 * c;
            for (std::size_t a = 0; a < x.size(); ++a) s += (0.7 - 0.3 * c + 0.2 * a) * x[a];
            v[c] = s;
        }
    };
}

// i_X alpha of smooth periodic data on N cells per axis, relative error in
// the max norm or in the 2-norm of the coefficients.
Real periodic_error(int n, int k, PetscInt N, const ExtrusionScheme::Options& o, bool two_norm = false)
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
    if (!two_norm) return test::diff_max(got, want) / want.norm_max();
    Form e = got.copy();
    e.axpy(-1, want);
    return e.norm2() / want.norm2();
}

Real vec_min(const Form& f)
{
    Real m;
    VecMin(f.global_vec(), nullptr, &m);
    return m;
}

Real vec_max(const Form& f)
{
    Real m;
    VecMax(f.global_vec(), nullptr, &m);
    return m;
}

// One SSP-RK3 step of d_t q = rate(q).
template <class Rate>
void ssprk3(Form& q, Real dt, const Rate& rate)
{
    Form q1 = q.copy();
    q1.axpy(dt, rate(q));
    Form q2 = q.copy();
    q2.scale(0.75);
    Form t = q1.copy();
    t.axpy(dt, rate(q1));
    q2.axpy(0.25, t);
    Form t2 = q2.copy();
    t2.axpy(dt, rate(q2));
    q.scale(1.0 / 3.0);
    q.axpy(2.0 / 3.0, t2);
}

} // namespace

TEST(SlopeLimiters, ReproduceLines)
{
    // The limited slope of linear data is the slope of the data (all one-
    // sided slopes agree, also from the cell extents of irregular cells), the
    // MP interval and the PPM limiter keep linear data, and next to walls the
    // one-sided slope (TVD) and the WENO5 fallback (MP5, PPM; also on
    // irregular cells) are exact for lines; so with a constant velocity and inflow data from
    // the same line, i_X alpha of a primal-hosted form is exact on every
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
                    const FormFunction w = linear(test::binomial(n, k));
                    Form a = test::from_components(V, w, {6});
                    a.set_exterior_values(w, test::components_kind(*V), {6});
                    const Form want_base = test::from_components(M->space(k - 1, O), test::interior_of(U, w, n, k),
                                                                 {6});
                    for (const auto& o : variants()) {
                        const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
                        const Form got = (*ip)(X, a);
                        EXPECT_LT(rel_diff(got, want_base), 1e-10)
                            << n << "D " << test::layout_label(layout) << ", degree " << k
                            << (O == Orientation::Straight ? " straight, " : " twisted, ") << name_of(o);
                    }
                }
            }
}

TEST(SlopeLimiters, Converge)
{
    // Orders on smooth periodic data (velocity order 6, 32 and 64 cells per
    // axis), k-forms of every degree in 1D and 2D. The TVD limiters are
    // second order, measured in the 2-norm from 64 to 128 cells (1.9-3.0):
    // the cells where they clip the slope near the extrema of the data move
    // with N, so max-norm rates between coarser grids scatter (0.4 to 2.6).
    // MP5 and the MP clip after the families keep the order of the
    // unclipped value (5, TENO6 6), and PPM is fourth order (its interface
    // values; 4.0 measured).
    for (int n = 1; n <= 2; ++n)
        for (int k = 1; k <= n; ++k)
            for (auto o : variants(6)) {
                const bool tvd = o.reconstruction == Reconstruction::Limited;
                const PetscInt N = tvd ? 64 : 32;
                const Real e0 = periodic_error(n, k, N, o, tvd), e1 = periodic_error(n, k, 2 * N, o, tvd);
                const Real rate = std::log2(e0 / e1);
                Real want = 1.8;
                if (o.reconstruction == Reconstruction::MP5) want = n == 1 ? 4.6 : 4.4;
                if (o.reconstruction == Reconstruction::PPM) want = 3.7;
                if (o.recon.monotonicity_preserving) want = o.reconstruction == Reconstruction::TENO ? 5.3
                                                            : n == 1                                 ? 4.6
                                                                                                     : 4.4;
                PetscPrintf(PETSC_COMM_WORLD, "  %dD k=%d %-36s rate %.2f\n", n, k, name_of(o).c_str(), rate);
                EXPECT_GT(rate, want) << n << "D k=" << k << " " << name_of(o) << " errors " << e0 << " " << e1;
            }
}

TEST(SlopeLimiters, StepOvershoot)
{
    // Conservative advection d_t rho + L_X rho = 0 of a step density (a
    // twisted 1-form in 1D, constant velocity) with SSP-RK3 at CFL 0.4 (64
    // cells, 80 steps): the bound per scheme on the overshoot and the
    // undershoot of the cell averages. The TVD limiters keep the range to round-off (TVD up to CFL
    // 1/2 with the limiters' slopes at most twice the one-sided ones); MP5
    // and the MP clip are monotonicity preserving up to CFL 1/(1 + alpha) =
    // 0.2 and stay close above it; PPM is extremum preserving, not bounded.
    auto overshoot = [](const ExtrusionScheme::Options& o) {
        const auto M = test::make_manifold(1, 64, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto V = M->space(1, Orientation::Twisted);
        const auto XS = M->space(0, Orientation::Twisted);
        const Form X = test::from_components(XS, [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; });
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o));
        Form q = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = (x[0] > 0.25 && x[0] < 0.6) ? 1.0 : 0.0;
        });
        const Real h = Real(1) / 64;
        const auto rate = [&](const Form& v) {
            Form r = (*L)(v);
            r.scale(-1);
            return r;
        };
        for (int step = 0; step < 80; ++step) ssprk3(q, 0.4 * h, rate);
        return std::max(vec_max(q) / h - 1, -vec_min(q) / h);
    };
    auto schemes = variants();
    schemes.push_back(ExtrusionScheme::weno(5, WenoWeights::Z)->options()); // for comparison
    for (const auto& o : schemes) {
        const Real e = overshoot(o);
        PetscPrintf(PETSC_COMM_WORLD, "  step overshoot  %-36s %.3e\n", name_of(o).c_str(), e);
        Real bound = 1e-12;
        if (o.reconstruction == Reconstruction::MP5 || o.recon.monotonicity_preserving) bound = 2e-3;
        if (o.reconstruction == Reconstruction::WENO && !o.recon.monotonicity_preserving) bound = 0.05;
        if (o.reconstruction == Reconstruction::PPM) bound = 1e-2;
        EXPECT_LT(e, bound) << name_of(o);
    }
}

TEST(SlopeLimiters, BoundsUnderSspRk3)
{
    // FaceBound::Positive and MixingRatio act on the face value and its
    // upwind value, so they apply after every rule: with a compressive
    // velocity of one sign and a density near vacuum, SSP-RK3 at a quarter
    // of the upwind CFL keeps the density nonnegative and the ratio s / rho
    // in [0.2, 5] for every limited scheme and every family with the MP
    // clip, in 1D and 2D.
    const auto velocity = [](int n) -> test::VectorField {
        return [n](std::span<const Real> x, Real* v) {
            v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]);
            if (n > 1) v[1] = 0.6 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
        };
    };
    const auto box = [](std::span<const Real> x) {
        bool in = true;
        for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
        return in;
    };
    const auto sigma = [](std::span<const Real> x) { return x[0] < 0.45 ? 1.0 : (x[0] < 0.5 ? 5.0 : 0.2); };
    for (int n : {1, 2}) {
        const PetscInt N = n == 1 ? 100 : 24;
        const auto M = test::make_manifold(n, N, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto V = M->space(n, Orientation::Twisted);
        const Form X = test::from_components(M->space(n - 1, Orientation::Twisted), test::flux_of(velocity(n), n), {4});
        const Real umax = 1.5 + (n > 1 ? 1.0 : 0.0);
        const Real dt = 0.25 / (N * umax);
        const int steps = n == 1 ? 100 : 24;
        for (auto o : variants()) {
            o.bound = FaceBound::Positive;
            const auto scheme = ExtrusionScheme::create(o);
            Form rho = test::from_components(V, [&](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = box(x) ? 1.0 : 1e-10;
            });
            Form s = test::from_components(V, [&](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = (box(x) ? 1.0 : 1e-10) * sigma(x);
            });
            Form cr = rho.copy();
            LieOptions so;
            so.mixing_ratio = MixingRatio{&cr, 0.2, 5.0};
            const auto Lr = LieDerivative::create(X, V, scheme);
            const auto Ls = LieDerivative::create(X, V, scheme, so);
            Real rmin = std::numeric_limits<Real>::infinity(), lower = rmin, upper = rmin;
            // SSP-RK3 of the pair, the carrier of s being the stage of rho.
            auto euler = [&](const Form& r0, const Form& s0, Form& r, Form& q) {
                VecCopy(r0.global_vec(), cr.global_vec());
                Form kr = (*Lr)(r0), ks = (*Ls)(s0);
                VecCopy(r0.global_vec(), r.global_vec());
                VecCopy(s0.global_vec(), q.global_vec());
                r.axpy(-dt, kr);
                q.axpy(-dt, ks);
            };
            auto record = [&](const Form& r, const Form& q) {
                rmin = std::min(rmin, vec_min(r));
                Form t = q.copy();
                t.axpy(-0.2, r);
                lower = std::min(lower, vec_min(t));
                t = r.copy();
                t.scale(5.0).axpy(-1, q);
                upper = std::min(upper, vec_min(t));
            };
            Form r1 = rho.copy(), q1 = s.copy(), r2 = rho.copy(), q2 = s.copy();
            for (int step = 0; step < steps; ++step) {
                euler(rho, s, r1, q1);
                record(r1, q1);
                euler(r1, q1, r2, q2);
                r2.scale(0.25).axpy(0.75, rho);
                q2.scale(0.25).axpy(0.75, s);
                record(r2, q2);
                euler(r2, q2, r1, q1);
                rho.scale(Real(1) / 3).axpy(Real(2) / 3, r1);
                s.scale(Real(1) / 3).axpy(Real(2) / 3, q1);
                record(rho, s);
            }
            SCOPED_TRACE(std::to_string(n) + "D " + scheme->name());
            EXPECT_GE(rmin, -1e-14);
            EXPECT_GE(lower, -1e-13);
            EXPECT_GE(upper, -1e-13);
        }
    }
}

TEST(SlopeLimiters, Contract)
{
    // Frozen linearizations and Picard Jacobians of the Lie derivative keep
    // the linear-operator contract (adjoint, assembly, transposes) on every
    // grid kind.
    for (const auto& [periodic, layout] : test::grid_kinds) {
        const auto M = test::make_manifold(2, cells(2), periodic, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 4, layout);
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        for (int k = 1; k <= 2; ++k) {
            const auto V = M->space(k, Orientation::Twisted);
            const Form a = test::random_form(V);
            const std::string what = test::grid_label(periodic, layout) + ", degree " + std::to_string(k);
            for (const auto& o : variants(6)) {
                const auto s = ExtrusionScheme::create(o);
                test::check_linear_contract(InteriorProduct::create(XS, V, s)->linearization(X, a),
                                            what + " linearization " + s->name());
                test::check_nonlinear_contract(*LieDerivative::create(X, V, s), a, what + " Lie derivative " + s->name());
            }
        }
    }
}

TEST(SlopeLimiters, PicardJacobianReproducesTheOperator)
{
    // The weights of every limited face value are the coefficients of a
    // linear form whose value is the face value (the branches and the
    // ratios frozen), so the frozen linearization applied to alpha gives
    // i_X alpha (periodic, no inflow data).
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(1, Orientation::Twisted);
    const Form X = test::random_form(XS);
    for (int k = 1; k <= 2; ++k) {
        const auto V = M->space(k, Orientation::Twisted);
        const Form a = test::random_form(V);
        for (const auto& o : variants(6)) {
            const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
            const Form y = (*ip)(X, a);
            const Form z = (*ip->linearization(X, a))(a);
            EXPECT_LT(rel_diff(z, y), 1e-12) << "degree " << k << " " << name_of(o);
        }
    }
}

TEST(SlopeLimiters, Validation)
{
    EXPECT_EQ(ExtrusionScheme::limited(SlopeLimiter::Minmod)->name(), "extrusion-limited-minmod");
    EXPECT_EQ(ExtrusionScheme::limited(SlopeLimiter::VanLeer)->name(), "extrusion-limited-van-leer");
    EXPECT_EQ(ExtrusionScheme::limited()->name(), "extrusion-limited-mc");
    EXPECT_EQ(ExtrusionScheme::limited(SlopeLimiter::Koren)->name(), "extrusion-limited-koren");
    EXPECT_EQ(ExtrusionScheme::limited(SlopeLimiter::Superbee)->name(), "extrusion-limited-superbee");
    EXPECT_EQ(ExtrusionScheme::mp5()->name(), "extrusion-mp5");
    EXPECT_EQ(ExtrusionScheme::mp5(2)->name(), "extrusion-mp5-alpha2");
    EXPECT_EQ(ExtrusionScheme::ppm()->name(), "extrusion-ppm");
    EXPECT_EQ(ExtrusionScheme::limited()->stencil_width(), 2);
    EXPECT_EQ(ExtrusionScheme::mp5()->stencil_width(), 3);
    EXPECT_EQ(ExtrusionScheme::ppm()->stencil_width(), 3);
    EXPECT_FALSE(ExtrusionScheme::limited()->is_linear_in_form());
    EXPECT_FALSE(ExtrusionScheme::ppm()->is_linear_in_form());

    ExtrusionScheme::Options w;
    w.reconstruction = Reconstruction::WENO;
    w.recon.order = 3;
    w.recon.monotonicity_preserving = true;
    EXPECT_EQ(ExtrusionScheme::create(w)->name(), "extrusion-weno3-jiang-shu-mp");
    EXPECT_EQ(ExtrusionScheme::create(w)->stencil_width(), 3); // the MP interval reads two cells each side
    w.recon.mp_alpha = 2;
    EXPECT_EQ(ExtrusionScheme::create(w)->name(), "extrusion-weno3-jiang-shu-mp-alpha2");
    w.recon.mp_alpha = 0; // must be positive
    EXPECT_THROW(ExtrusionScheme::create(w), Error);
    w.recon.mp_alpha = 4;
    w.recon.monotonicity_preserving = false;
    w.recon.mp_alpha = 2; // alpha without the MP clip
    EXPECT_THROW(ExtrusionScheme::create(w), Error);
    w.recon.mp_alpha = 4;
    w.recon.limiter = SlopeLimiter::Minmod; // Limited only
    EXPECT_THROW(ExtrusionScheme::create(w), Error);

    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO5; // the MP clip applies to the families only
    o.recon.monotonicity_preserving = true;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.reconstruction = Reconstruction::MP5; // built in
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.monotonicity_preserving = false;
    o.recon.mp_alpha = -1;
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.mp_alpha = 4;
    o.reconstruction = Reconstruction::PPM;
    o.recon.mp_alpha = 2; // MP5 and the MP clip only
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.mp_alpha = 4;
    for (Reconstruction r : {Reconstruction::Limited, Reconstruction::MP5, Reconstruction::PPM}) {
        o.reconstruction = r;
        o.stencil = ExtrusionStencil::Block;
        // The limited linear reconstruction has a block form (test_limited_blocks.cpp).
        if (r == Reconstruction::Limited) EXPECT_NO_THROW(ExtrusionScheme::create(o));
        else EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
        o.stencil = ExtrusionStencil::Directional;
        EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
        o.stencil = ExtrusionStencil::Pencil;
        EXPECT_NO_THROW(ExtrusionScheme::create(o));
    }
    // MP5 and PPM need a halo of 3.
    const auto M = test::make_manifold(1, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    EXPECT_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                         ExtrusionScheme::mp5()),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                            ExtrusionScheme::limited()));
}
