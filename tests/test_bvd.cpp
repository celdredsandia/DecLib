// THINC-BVD on pencils (ReconstructionOptions::bvd): at each cell the
// face values of the THINC function replace those of the rule when they give
// the smaller total boundary variation at the cell's two faces. Covered:
// reproduction of lines (THINC is never picked where the rule is exact, and
// walls and irregular cells keep the rule), the design orders on smooth
// periodic data, sharper steps than the rule alone with the overshoot of
// each base, positivity and mixing-ratio bounds under SSP-RK3, the frozen
// linearization, the operator contract, and validation.
#include <limits>

#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

PetscInt cells(int n) { return n == 1 ? 20 : (n == 2 ? 12 : 10); }

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

ExtrusionScheme::Options family(Reconstruction r, int order, WenoWeights w, int velocity_order, bool fixed_eps)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.recon.order = order;
    o.recon.weights = w;
    o.velocity_order = velocity_order;
    if (fixed_eps) o.recon.epsilon_scale = EpsilonScale::Fixed;
    return o;
}

// The bases of the study (the best of each step) without BVD.
std::vector<ExtrusionScheme::Options> bases(int velocity_order = 2)
{
    std::vector<ExtrusionScheme::Options> v;
    v.push_back(family(Reconstruction::WENO, 3, WenoWeights::Z, velocity_order, false));
    v.push_back(family(Reconstruction::WENO, 5, WenoWeights::Z, velocity_order, true));
    v.push_back(family(Reconstruction::WENO, 6, WenoWeights::CentralUpwind, velocity_order, true));
    v.push_back(family(Reconstruction::TENO, 6, WenoWeights::JiangShu, velocity_order, true));
    v.push_back(family(Reconstruction::AdaptiveOrder, 5, WenoWeights::JiangShu, velocity_order, false));
    v.push_back(ExtrusionScheme::limited(SlopeLimiter::MonotonizedCentral, velocity_order)->options());
    v.push_back(ExtrusionScheme::limited(SlopeLimiter::Superbee, velocity_order)->options());
    v.push_back(ExtrusionScheme::mp5(4, velocity_order)->options());
    v.push_back(ExtrusionScheme::ppm(velocity_order)->options());
    return v;
}

// The same with THINC-BVD.
std::vector<ExtrusionScheme::Options> variants(int velocity_order = 2)
{
    auto v = bases(velocity_order);
    for (auto& o : v) o.recon.bvd = true;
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

TEST(Bvd, ReproduceLines)
{
    // Where the rule is exact (linear data) its boundary variation is zero
    // up to round-off and THINC is never picked; next to walls and on
    // irregular cells the rule stands. So with a constant velocity and inflow
    // data from the same line, i_X alpha of a primal-hosted form is exact on
    // every bounded layout.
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

TEST(Bvd, Converge)
{
    // Orders on smooth periodic data (velocity order 6, 32 and 64 cells per
    // axis), k-forms of every degree in 1D and 2D: on resolved data the rule
    // has the smaller boundary variation, so BVD keeps the order of its base
    // (WENO3-Z 3, the order-5 rules 5, WENO-CU6 and TENO6 6, PPM 4; the TVD
    // limiters 2, measured in the 2-norm from 64 to 128 cells as in
    // SlopeLimiters.Converge).
    for (int n = 1; n <= 2; ++n)
        for (int k = 1; k <= n; ++k)
            for (auto o : variants(6)) {
                const bool tvd = o.reconstruction == Reconstruction::Limited;
                const PetscInt N = tvd ? 64 : 32;
                const Real e0 = periodic_error(n, k, N, o, tvd), e1 = periodic_error(n, k, 2 * N, o, tvd);
                const Real rate = std::log2(e0 / e1);
                Real want = 1.8;
                if (o.reconstruction == Reconstruction::WENO && o.recon.order == 3) want = 2.6;
                if (o.reconstruction == Reconstruction::WENO && o.recon.order == 5) want = n == 1 ? 4.6 : 4.4;
                if (o.reconstruction == Reconstruction::AdaptiveOrder) want = n == 1 ? 4.6 : 4.4;
                if (o.reconstruction == Reconstruction::MP5) want = n == 1 ? 4.6 : 4.4;
                if (o.reconstruction == Reconstruction::PPM) want = 3.7;
                if (o.recon.order == 6) want = 5.3;
                PetscPrintf(PETSC_COMM_WORLD, "  %dD k=%d %-40s rate %.2f\n", n, k, name_of(o).c_str(), rate);
                EXPECT_GT(rate, want) << n << "D k=" << k << " " << name_of(o) << " errors " << e0 << " " << e1;
            }
}

TEST(Bvd, SharperSteps)
{
    // Conservative advection d_t rho + L_X rho = 0 of a step density (a
    // twisted 1-form in 1D, constant velocity) with SSP-RK3 at CFL 0.4 (64
    // cells, 80 steps, the exact solution the step moved by 0.5): THINC-BVD
    // cuts the L1 error by at least a fifth (55-70% measured) for WENO3-Z,
    // WENO5-Z, WENO-AO, the TVD limiters and MP5, and does not make it worse
    // for the bases that already keep a step within about two cells (TENO6,
    // WENO-CU6: 0-8% less; PPM 7% less) at the default steepness 1.6. The
    // overshoot stays round-off for the TVD limiters (their face values and
    // THINC's both lie between the upwind cell and its downwind neighbour),
    // within that of MP5 and PPM, and below 0.1 for the others (WENO-AO
    // with the domain-mean epsilon overshoots 5% alone, 7% with BVD). The
    // independent 1D script of the study reproduces these numbers.
    const PetscInt N = 64;
    const Real h = Real(1) / N;
    const auto step = [](Real shift) {
        return [shift](std::span<const Real> x, std::span<Scalar> v) {
            Real y = x[0] - shift;
            y -= std::floor(y);
            v[0] = (y > 0.25 && y < 0.6) ? 1.0 : 0.0;
        };
    };
    struct Result {
        Real l1, overshoot;
    };
    auto run = [&](const ExtrusionScheme::Options& o) {
        const auto M = test::make_manifold(1, N, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto V = M->space(1, Orientation::Twisted);
        const auto XS = M->space(0, Orientation::Twisted);
        const Form X = test::from_components(XS, [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; });
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o));
        Form q = test::from_components(V, step(0));
        const auto rate = [&](const Form& v) {
            Form r = (*L)(v);
            r.scale(-1);
            return r;
        };
        for (int s = 0; s < 80; ++s) ssprk3(q, 0.4 * h, rate);
        Form e = q.copy();
        e.axpy(-1, test::from_components(V, step(0.5), {8}));
        Real l1;
        VecNorm(e.global_vec(), NORM_1, &l1);
        return Result{l1, std::max(vec_max(q) / h - 1, -vec_min(q) / h)};
    };
    const auto b = bases(), v = variants();
    for (std::size_t i = 0; i < b.size(); ++i) {
        const Result base = run(b[i]), bvd = run(v[i]);
        PetscPrintf(PETSC_COMM_WORLD, "  step L1 %-40s %.3e -> %.3e, overshoot %.2e -> %.2e\n",
                    name_of(b[i]).c_str(), base.l1, bvd.l1, base.overshoot, bvd.overshoot);
        const bool compact = v[i].recon.order == 6 || v[i].reconstruction == Reconstruction::PPM;
        EXPECT_LT(bvd.l1, (compact ? 1.0 : 0.8) * base.l1) << name_of(v[i]);
        Real bound = 0.1;
        if (v[i].reconstruction == Reconstruction::Limited) bound = 1e-12;
        if (v[i].reconstruction == Reconstruction::MP5) bound = 2e-3;
        if (v[i].reconstruction == Reconstruction::PPM) bound = 1e-2;
        EXPECT_LT(bvd.overshoot, bound) << name_of(v[i]);
    }
}

TEST(Bvd, BoundsUnderSspRk3)
{
    // FaceBound::Positive and MixingRatio act on the face value after BVD:
    // with a compressive velocity of one sign and a density near vacuum,
    // SSP-RK3 at a quarter of the upwind CFL keeps the density nonnegative
    // and the ratio s / rho in [0.2, 5] for every BVD variant, in 1D and 2D.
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

TEST(Bvd, Contract)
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

TEST(Bvd, PicardJacobianReproducesTheOperator)
{
    // The THINC face value is a convex combination of the smallest and the
    // largest of the three cells around the face's upwind cell, so with the
    // selection and the combination frozen the linearization applied to
    // alpha gives i_X alpha (periodic, no inflow data). A step makes BVD
    // pick THINC at some cells.
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(1, Orientation::Twisted);
    const Form X = test::random_form(XS);
    for (int k = 1; k <= 2; ++k) {
        const auto V = M->space(k, Orientation::Twisted);
        for (const bool steps : {false, true}) {
            Form a = test::random_form(V);
            if (steps) {
                const int nc = test::binomial(2, k);
                a = test::from_components(V, [nc](std::span<const Real> x, std::span<Scalar> v) {
                    for (int c = 0; c < nc; ++c) v[c] = (x[0] > 0.3 && x[0] < 0.7 && x[1] < 0.6) ? 1.0 + c : 0.1;
                });
            }
            for (const auto& o : variants(6)) {
                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
                const Form y = (*ip)(X, a);
                const Form z = (*ip->linearization(X, a))(a);
                EXPECT_LT(rel_diff(z, y), 1e-12) << "degree " << k << (steps ? " steps " : " random ") << name_of(o);
            }
        }
    }
}

TEST(Bvd, Validation)
{
    auto o = family(Reconstruction::WENO, 5, WenoWeights::Z, 2, false);
    o.recon.bvd = true;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-bvd");
    EXPECT_EQ(ExtrusionScheme::create(o)->stencil_width(), 4); // the neighbours' face values read -3..3
    EXPECT_FALSE(ExtrusionScheme::create(o)->is_linear_in_form());
    o.recon.thinc_beta = 2;
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-bvd-beta2");
    o.recon.thinc_beta = 0; // must be positive
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.thinc_beta = 2;
    o.recon.bvd = false; // beta without BVD
    EXPECT_THROW(ExtrusionScheme::create(o), Error);
    o.recon.thinc_beta = Real(1.6);
    o.recon.bvd = true;
    o.recon.monotonicity_preserving = true; // the MP clip before the selection is allowed
    EXPECT_EQ(ExtrusionScheme::create(o)->name(), "extrusion-weno5-z-mp-bvd");
    o.recon.monotonicity_preserving = false;
    o.stencil = ExtrusionStencil::Block;
    EXPECT_THROW(ExtrusionScheme::create(o), TypeError);
    o.stencil = ExtrusionStencil::Pencil;

    // Rules that read three cells upwind leave no room for the shifted pencil.
    auto w7 = family(Reconstruction::WENO, 7, WenoWeights::Z, 2, false);
    w7.recon.bvd = true;
    EXPECT_THROW(ExtrusionScheme::create(w7), Error);
    auto t7 = family(Reconstruction::TENO, 7, WenoWeights::JiangShu, 2, false);
    t7.recon.bvd = true;
    EXPECT_THROW(ExtrusionScheme::create(t7), Error);
    t7.recon.order = 8;
    EXPECT_THROW(ExtrusionScheme::create(t7), Error);
    t7.recon.order = 6;
    EXPECT_EQ(ExtrusionScheme::create(t7)->name(), "extrusion-teno6-bvd");

    // The presets and the centered reconstruction have no BVD.
    for (Reconstruction r : {Reconstruction::Centered, Reconstruction::Upwind, Reconstruction::WENO3,
                             Reconstruction::WENO5}) {
        ExtrusionScheme::Options p;
        p.reconstruction = r;
        p.recon.bvd = true;
        EXPECT_THROW(ExtrusionScheme::create(p), Error);
    }
    auto l = ExtrusionScheme::limited(SlopeLimiter::Superbee)->options();
    l.recon.bvd = true;
    EXPECT_EQ(ExtrusionScheme::create(l)->name(), "extrusion-limited-superbee-bvd");
    EXPECT_EQ(ExtrusionScheme::create(l)->stencil_width(), 4);
    auto m = ExtrusionScheme::mp5(2)->options();
    m.recon.bvd = true;
    EXPECT_EQ(ExtrusionScheme::create(m)->name(), "extrusion-mp5-alpha2-bvd");
    auto p = ExtrusionScheme::ppm()->options();
    p.recon.bvd = true;
    EXPECT_EQ(ExtrusionScheme::create(p)->name(), "extrusion-ppm-bvd");
    p.stencil = ExtrusionStencil::Directional;
    EXPECT_THROW(ExtrusionScheme::create(p), TypeError);

    // BVD needs a halo of 4.
    const auto M = test::make_manifold(1, 16, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    EXPECT_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                         ExtrusionScheme::create(l)),
                 TypeError);
    EXPECT_NO_THROW(InteriorProduct::create(M->space(0, Orientation::Twisted), M->space(1, Orientation::Twisted),
                                            ExtrusionScheme::mp5()));
}
