// TRiSK upwinded mass flux (MassFluxRatio), the twisted_on_primal() wall
// closure (TriskWallClosure) and the shallow water equations built from
// the TRiSK operators: energy, mass, circulation and PV compatibility.
#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;
using stag::AxisLayout;

namespace {

const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
const DepthReconstruction recons[] = {DepthReconstruction::Centered, DepthReconstruction::Upwind,
                                      DepthReconstruction::Weno};
const QWallRule rules[] = {QWallRule::BoundaryData, QWallRule::LoopMean, QWallRule::Plain};

const char* recon_name(DepthReconstruction r)
{
    return r == DepthReconstruction::Centered ? "centered" : (r == DepthReconstruction::Upwind ? "upwind" : "weno");
}
const char* rule_name(QWallRule r)
{
    return r == QWallRule::BoundaryData ? "boundary-data" : (r == QWallRule::LoopMean ? "loop-mean" : "plain");
}

struct Case {
    std::string label;
    std::shared_ptr<const DiscreteManifold> M;
    bool periodic = false;
};

// Periodic, box, channels, a stretched box, a perturbed periodic map and an
// annulus sector (stencil width 3 for WENO5; at least 4 cells per rank).
std::vector<Case> cases(const GridMapping& m)
{
    std::vector<Case> out;
    const std::string mn = test::mapping_name(m);
    out.push_back({mn + " periodic", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, true, true}, m, 3), true});
    out.push_back({mn + " box", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m, 3)});
    out.push_back({mn + " channel x", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, false, true}, m, 3)});
    out.push_back({mn + " channel y", test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, true, true}, m, 3)});
    out.push_back({mn + " stretched box",
                   test::make_box_manifold(2, {12, 16, 1}, {2.0, 0.7, 1}, {false, false, true}, m, 3,
                                           {AxisLayout::UniformDual, AxisLayout::UniformPrimal, AxisLayout::UniformPrimal})});
    const test::mapped::Perturbed pm{2};
    out.push_back({mn + " perturbed map",
                   test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& o) {
                       o.map = pm.map();
                       o.jacobian = pm.jacobian();
                   }, {12, 12, 1}, m, 3),
                   true});
    out.push_back({mn + " annulus",
                   test::mapped::analytic_manifold(2, {false, false, false}, [&](auto& o) {
                       o.map = test::mapped::polar(2);
                       test::mapped::annulus(2, o);
                   }, {12, 12, 1}, m, 3)});
    return out;
}

bool mapping1(const DiscreteManifold& M) { return M.mapping().host(Orientation::Twisted) == Complex::Primal; }

SpacePtr primal_edges(const DiscreteManifold& M)
{
    return M.space(1, mapping1(M) ? Orientation::Twisted : Orientation::Straight);
}

bool has_walls(const DiscreteManifold& M)
{
    IS is = nullptr;
    try {
        is = primal_edges(M)->boundary_indices(BoundaryRegion::all());
    } catch (const Error&) {
        return false;
    }
    PetscInt n = 0;
    ISGetSize(is, &n);
    ISDestroy(&is);
    return n > 0;
}

// Zero the values of a 1-form (straight or twisted) on the walls under
// twisted_on_primal(): the wall fluxes and the wall-crossing velocities.
void zero_walls(Form& f)
{
    const DiscreteManifold& M = f.space().manifold();
    if (!mapping1(M) || !has_walls(M)) return;
    IS is = primal_edges(M)->boundary_indices(BoundaryRegion::all());
    VecISSet(f.global_vec(), is, 0.0);
    ISDestroy(&is);
}

Real vsum(const Form& f)
{
    PetscScalar s;
    VecSum(f.global_vec(), &s);
    return PetscRealPart(s);
}

Real pair(const Form& a, const Form& b) { return (*TopologicalPairing::create(a.space_ptr()))(a, b); }

Real vmax(const Form& f)
{
    Real v;
    VecMax(f.global_vec(), nullptr, &v);
    return v;
}
Real vmin(const Form& f)
{
    Real v;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

// A positive mass: smooth plus random depth times the cell measures.
Form positive_mass(const SpacePtr& T2, Real noise = 0.2)
{
    const Form meas = trisk_cell_measures(T2);
    Form depth = T2->zeros();
    VecSet(depth.global_vec(), 1.0);
    Form r = test::random_form(T2);
    depth.axpy(noise, r);
    Form h = T2->zeros();
    VecPointwiseMult(h.global_vec(), depth.global_vec(), meas.global_vec());
    return h;
}

// The rotating shallow water equations from the TRiSK operators,
//   h_t = -d~(r F),  u_t = -Q(q) F - r dB,  q = (d u + f) / (R h),
// F = MassFlux(h, u), B = (K + g h) / |c|, r the MassFluxRatio. Under
// twisted_on_primal() with walls, u carries the wall circulation u_b as
// natural data and the closure gives B_w and du_b/dt.
struct Swe {
    std::shared_ptr<const DiscreteManifold> M;
    bool m1 = false, walls = false;
    SpacePtr S0, S1, S2, T0, T1, T2;
    OpPtr star;
    std::shared_ptr<const KineticEnergy> K;
    std::shared_ptr<const MassFlux> MF;
    std::shared_ptr<const TriskR> R;
    std::shared_ptr<const TriskQ> Q;
    std::shared_ptr<const TriskWallClosure> closure;
    OpPtr d0, d1, dt1;
    std::optional<Form> meas_;
    MassFluxRatioOptions ratio;
    Real g = 1.0;
    Real qb = 1.0; // boundary q (straight_on_primal with walls)

    Swe(std::shared_ptr<const DiscreteManifold> m, QWallRule rule, DepthReconstruction rec)
        : M(std::move(m))
    {
        m1 = mapping1(*M);
        walls = has_walls(*M);
        S0 = M->space(0, Orientation::Straight);
        S1 = M->space(1, Orientation::Straight);
        S2 = M->space(2, Orientation::Straight);
        T0 = M->space(0, Orientation::Twisted);
        T1 = M->space(1, Orientation::Twisted);
        T2 = M->space(2, Orientation::Twisted);
        if (!M->geometry().is_orthogonal()) star = HodgeStar::create(S1, HodgeOptions::galerkin());
        K = KineticEnergy::create(S1, PhiScheme::Combinatorial, star);
        MF = MassFlux::create(S1, PhiScheme::Combinatorial, star);
        star = MF->star();
        R = TriskR::create(T2);
        TriskQOptions qo;
        qo.wall_rule = rule;
        qo.star = star;
        Q = TriskQ::create(T1, qo);
        if (m1 && walls) closure = TriskWallClosure::create(S1, star);
        d0 = ExteriorDerivative::create(S0);
        d1 = ExteriorDerivative::create(S1);
        dt1 = ExteriorDerivative::create(T1);
        meas_ = trisk_cell_measures(T2);
        ratio.reconstruction = rec;
    }

    Form bernoulli(const Form& h, const Form& u) const
    {
        Form kg = (*K)(u);
        kg.axpy(g, h);
        Form B = S0->zeros();
        VecPointwiseDivide(B.global_vec(), kg.global_vec(), meas_->global_vec());
        return B;
    }

    Real energy(const Form& h, const Form& u) const
    {
        Form depth = T2->zeros();
        VecPointwiseDivide(depth.global_vec(), h.global_vec(), meas_->global_vec());
        return test::dot(depth, (*K)(u)) + 0.5 * g * test::dot(depth, h);
    }

    Form pv(const Form& h, const Form& u, const Form& f) const
    {
        Form eta = (*d1)(u);
        eta.axpy(1, f);
        Form q = trisk_potential_vorticity(eta, h, *R);
        if (!m1 && walls) {
            const Real b = qb;
            q.set_boundary_values(BoundaryRegion::all(), [b](auto, auto v) { v[0] = b; });
        }
        return q;
    }

    // u must carry the wall circulation as natural data (twisted_on_primal with walls).
    void tendency(const Form& h, const Form& u, const Form& f, Form& ht, Form& ut, Form* ubt = nullptr) const
    {
        const Form q = pv(h, u, f);
        const Form F = (*MF)(h, u);
        Form B = bernoulli(h, u);
        const Form QF = (*Q)(q, F);
        const auto r = MassFluxRatio::create(h, F, ratio);
        const Form rF = (*r)(F);
        dt1->apply(rF, ht);
        ht.scale(-1);
        if (closure) closure->set_wall_bernoulli(QF, B);
        const Form dB = (*d0)(B);
        r->pairing_adjoint()->apply(dB, ut);
        ut.axpy(1, QF);
        ut.scale(-1);
        if (closure && ubt) closure->wall_circulation_tendency(B, *ubt);
    }
};

} // namespace

TEST(MassFluxRatio, CenteredIsOneAndUniformDensityIsKept)
{
    // r = 1 for the centred rule, and for every rule at a uniform density.
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (DepthReconstruction rec : recons) {
                const std::string what = c.label + " " + recon_name(rec);
                const auto T2 = c.M->space(2, Orientation::Twisted);
                const auto T1 = c.M->space(1, Orientation::Twisted);
                MassFluxRatioOptions o;
                o.reconstruction = rec;
                Form F = test::random_form(T1);
                Form h = trisk_cell_measures(T2);
                h.scale(1.7);
                const auto r = MassFluxRatio::create(h, F, o);
                Form rr = T1->zeros();
                r->ratio(rr);
                EXPECT_NEAR(vmin(rr), 1.0, 1e-13) << what;
                EXPECT_NEAR(vmax(rr), 1.0, 1e-13) << what;
                if (rec == DepthReconstruction::Centered) {
                    const Form h2 = positive_mass(T2);
                    const auto r2 = MassFluxRatio::create(h2, F, o);
                    EXPECT_LT(test::diff_max((*r2)(F), F), 1e-15) << what;
                }
            }
}

TEST(MassFluxRatio, UpwindTakesTheDensityTheFluxComesFrom)
{
    // A periodic grid of 12 cells along x, densities 1, 2, 4 on thirds:
    // with flow along +x the upwind ratios on the three jumps are 1/1.5,
    // 2/3 and 4/2.5; reversed, 2/1.5, 4/3 and 1/2.5.
    for (const auto& m : mappings) {
        const auto M = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {true, true, true}, m, 3);
        const auto T2 = M->space(2, Orientation::Twisted);
        const auto T1 = M->space(1, Orientation::Twisted);
        // Jumps on cell faces: primal cells under twisted_on_primal(), dual cells otherwise.
        const Real off = mapping1(*M) ? 0.0 : 0.5 / 12;
        const Form h = T2->from_function([off](auto x, auto v) {
            const Real s = x[0] + off;
            v[0] = s < 4.0 / 12 ? 1.0 : (s < 8.0 / 12 ? 2.0 : 4.0);
            if (s >= 1.0) v[0] = 1.0;
        });
        Form F = T1->from_function([](auto, auto v) {
            v[0] = 1.0;
            v[1] = 0.0;
        }, FieldKind::NMinusOneForm);
        MassFluxRatioOptions o;
        o.reconstruction = DepthReconstruction::Upwind;
        Form rr = T1->zeros();
        MassFluxRatio::create(h, F, o)->ratio(rr);
        EXPECT_NEAR(vmin(rr), 2.0 / 3, 1e-12) << test::mapping_name(m);
        EXPECT_NEAR(vmax(rr), 1.6, 1e-12) << test::mapping_name(m);
        F.scale(-1);
        MassFluxRatio::create(h, F, o)->ratio(rr);
        EXPECT_NEAR(vmin(rr), 0.4, 1e-12) << test::mapping_name(m);
        EXPECT_NEAR(vmax(rr), 4.0 / 3, 1e-12) << test::mapping_name(m);
    }
}

TEST(MassFluxRatio, ConvergesToOne)
{
    // r - 1 = (h^ - h_e) / h_e: first order for upwind, second order for
    // WENO (the centred h_e limits it), on a smooth density and flux.
    for (const auto& m : mappings)
        for (DepthReconstruction rec : {DepthReconstruction::Upwind, DepthReconstruction::Weno}) {
            std::vector<Real> err;
            for (PetscInt N : {16, 32, 64}) {
                const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true}, m, 3);
                const auto T2 = M->space(2, Orientation::Twisted);
                const auto T1 = M->space(1, Orientation::Twisted);
                const Form h = T2->from_function([](auto x, auto v) {
                    v[0] = 2 + std::sin(2 * M_PI * x[0]) * std::cos(2 * M_PI * x[1]);
                });
                const Form F = T1->from_function([](auto x, auto v) {
                    v[0] = std::cos(2 * M_PI * x[1]) + 0.3;
                    v[1] = std::sin(2 * M_PI * x[0]) - 0.2;
                }, FieldKind::NMinusOneForm);
                MassFluxRatioOptions o;
                o.reconstruction = rec;
                o.weno_epsilon = 1e-40;
                Form rr = T1->zeros();
                MassFluxRatio::create(h, F, o)->ratio(rr);
                VecShift(rr.global_vec(), -1.0);
                Real e;
                VecNorm(rr.global_vec(), NORM_INFINITY, &e);
                err.push_back(e);
            }
            const Real rate = std::log2(err[1] / err[2]);
            const Real want = rec == DepthReconstruction::Upwind ? 0.9 : 1.8;
            EXPECT_GT(rate, want) << test::mapping_name(m) << " " << recon_name(rec) << " " << err[1] << " " << err[2];
        }
}

TEST(MassFluxRatio, AdjointsAndMassDerivative)
{
    for (const auto& m : mappings)
        for (const auto& c : cases(m))
            for (DepthReconstruction rec : recons) {
                const std::string what = c.label + " " + recon_name(rec);
                const auto T2 = c.M->space(2, Orientation::Twisted);
                const auto T1 = c.M->space(1, Orientation::Twisted);
                const auto S1 = c.M->space(1, Orientation::Straight);
                MassFluxRatioOptions o;
                o.reconstruction = rec;
                const Form h = positive_mass(T2);
                const Form F = test::random_form(T1);
                const auto r = MassFluxRatio::create(h, F, o);
                // The straight ratio is the pairing adjoint: <r x, y> = <x, r y>.
                const Form x = test::random_form(S1);
                const Form y = test::random_form(T1);
                const Real lhs = pair((*r->pairing_adjoint())(x), y);
                EXPECT_NEAR(lhs, pair(x, (*r)(y)), 1e-12 * (1 + std::abs(lhs))) << what;
                // Assembled diagonal = action.
                Mat A = r->assemble(MATAIJ);
                Form Ay = T1->zeros();
                MatMult(A, y.global_vec(), Ay.global_vec());
                MatDestroy(&A);
                EXPECT_LT(test::diff_max(Ay, (*r)(y)), 1e-14) << what;
                // Mass derivative: transpose consistency for every rule, finite
                // differences for the linear rules (WENO is frozen-weight).
                const Form G = test::random_form(T1);
                const auto D = r->mass_derivative(G);
                // A perturbation of the depth of the size of the depth itself.
                Form dh = test::random_form(T2);
                VecPointwiseMult(dh.global_vec(), dh.global_vec(), trisk_cell_measures(T2).global_vec());
                const Form w = test::random_form(T1);
                const Real a = test::dot(w, (*D)(dh));
                Form Dtw = T2->zeros();
                D->apply_transpose(w, Dtw);
                EXPECT_NEAR(a, test::dot(Dtw, dh), 1e-11 * (1 + std::abs(a))) << what;
                if (rec != DepthReconstruction::Weno) {
                    const Real eps = 1e-6;
                    Form hp = h.copy(), hm = h.copy();
                    hp.axpy(eps, dh);
                    hm.axpy(-eps, dh);
                    Form fd = (*MassFluxRatio::create(hp, F, o))(G);
                    fd.axpy(-1, (*MassFluxRatio::create(hm, F, o))(G));
                    fd.scale(0.5 / eps);
                    EXPECT_LT(test::diff_max(fd, (*D)(dh)), 1e-8) << what;
                }
            }
}

TEST(TriskShallowWater, EnergyMassAndCirculation)
{
    // dE/dt = sum B h_t + <F, u_t> = 0 for every depth reconstruction and
    // wall closure; mass exact; total circulation exact for every depth
    // (the ratio is 1 on edges next to walls) except with QWallRule::Plain.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const bool m1 = mapping1(*c.M);
            const bool walls = has_walls(*c.M);
            // Under twisted_on_primal() the no-flux condition needs the diagonal star.
            if (m1 && walls && !c.M->geometry().is_orthogonal()) continue;
            for (QWallRule rule : rules) {
                if ((m1 || !walls) && rule != QWallRule::BoundaryData) continue;
                for (DepthReconstruction rec : recons) {
                    const std::string what = c.label + " " + rule_name(rule) + " " + recon_name(rec);
                    const Swe s(c.M, rule, rec);
                    const Form h = positive_mass(s.T2);
                    Form u = test::random_form(s.S1);
                    zero_walls(u);
                    if (s.closure) u.set_boundary_values(test::random_form(s.S1->boundary_space()));
                    const Form f = test::random_form(s.S2);
                    Form ht = s.T2->zeros(), ut = s.S1->zeros();
                    std::optional<Form> ubt;
                    if (s.closure) ubt = s.closure->wall_circulation_space()->zeros();
                    s.tendency(h, u, f, ht, ut, ubt ? &*ubt : nullptr);
                    // Energy.
                    const Form F = (*s.MF)(h, u);
                    const Real dE = test::dot(s.bernoulli(h, u), ht) + pair(ut, F);
                    const Real scale = std::abs(test::dot(s.bernoulli(h, u), ht)) + std::abs(pair(ut, F));
                    EXPECT_LT(std::abs(dE), 1e-12 * (1 + scale)) << what;
                    // Mass.
                    EXPECT_LT(std::abs(vsum(ht)), 1e-12) << what;
                    // The wall-crossing velocities stay zero.
                    if (s.closure) {
                        Form w = ut.copy();
                        zero_walls(w);
                        EXPECT_LT(test::diff_max(w, ut), 1e-12) << what;
                    }
                    // Total circulation.
                    if (s.closure) ut.set_boundary_values(*ubt);
                    // r = 1 on the edges next to walls, so Kelvin holds for every depth.
                    const bool kelvin = !walls || rule != QWallRule::Plain;
                    if (kelvin) EXPECT_LT(std::abs(vsum((*s.d1)(ut))), 1e-11) << what;
                }
            }
        }
}

TEST(TriskShallowWater, BoundsKeepEnergyAndMass)
{
    // Layers with nearly dry cells and a bound on the thickness: the gradient takes the same ratio, so energy and mass
    // stay exact, and so does the total circulation with twisted_on_primal(), whose walls carry no ratio. The bound of
    // the potential vorticity changes the edge values only, so the product still does no work.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const bool m1 = mapping1(*c.M), walls = has_walls(*c.M);
            if (m1 && walls && !c.M->geometry().is_orthogonal()) continue;
            for (EdgeBound bound : {EdgeBound::Positive, EdgeBound::Local}) {
                const std::string what = c.label + (bound == EdgeBound::Positive ? " positive" : " local");
                Swe s(c.M, QWallRule::BoundaryData, DepthReconstruction::Weno);
                s.ratio.bound = bound;
                Form h = positive_mass(s.T2, 0.95);
                VecAbs(h.global_vec());
                Form u = test::random_form(s.S1);
                zero_walls(u);
                if (s.closure) u.set_boundary_values(test::random_form(s.S1->boundary_space()));
                const Form f = test::random_form(s.S2), F = (*s.MF)(h, u);
                TriskQOptions qo;
                qo.star = s.star;
                qo.bound = bound;
                qo.flux = &F;
                s.Q = TriskQ::create(s.T1, qo);
                Form ht = s.T2->zeros(), ut = s.S1->zeros();
                std::optional<Form> ubt;
                if (s.closure) ubt = s.closure->wall_circulation_space()->zeros();
                s.tendency(h, u, f, ht, ut, ubt ? &*ubt : nullptr);
                const Real work = test::dot(s.bernoulli(h, u), ht), dE = work + pair(ut, F);
                EXPECT_LT(std::abs(dE), 1e-12 * (1 + 2 * std::abs(work))) << what;
                EXPECT_LT(std::abs(vsum(ht)), 1e-12) << what;
                if (s.closure) ut.set_boundary_values(*ubt);
                if (m1 || !walls) EXPECT_LT(std::abs(vsum((*s.d1)(ut))), 1e-11) << what;
            }
        }
}

TEST(TriskShallowWater, PotentialVorticityStaysOne)
{
    // With f = R h - d u (so q = 1) and r = 1: d u_t = R h_t, the discrete
    // statement that q stays 1, on half and quarter cells at walls too.
    for (const auto& m : mappings)
        for (const auto& c : cases(m)) {
            const bool m1 = mapping1(*c.M);
            const bool walls = has_walls(*c.M);
            if (m1 && walls && !c.M->geometry().is_orthogonal()) continue;
            for (QWallRule rule : rules) {
                if ((m1 || !walls) && rule != QWallRule::BoundaryData) continue;
                const std::string what = c.label + " " + rule_name(rule);
                const Swe s(c.M, rule, DepthReconstruction::Centered);
                const Form h = positive_mass(s.T2);
                Form u = test::random_form(s.S1);
                zero_walls(u);
                if (s.closure) u.set_boundary_values(test::random_form(s.S1->boundary_space()));
                Form f = (*s.R)(h);
                f.axpy(-1, (*s.d1)(u));
                const Form q = s.pv(h, u, f);
                Form one = q.space_ptr()->zeros();
                VecSet(one.global_vec(), 1.0);
                ASSERT_LT(test::diff_max(q, one), 1e-12) << what;
                Form ht = s.T2->zeros(), ut = s.S1->zeros();
                std::optional<Form> ubt;
                if (s.closure) ubt = s.closure->wall_circulation_space()->zeros();
                s.tendency(h, u, f, ht, ut, ubt ? &*ubt : nullptr);
                // The wall-crossing velocities are held at zero (essential).
                zero_walls(ut);
                if (s.closure) ut.set_boundary_values(*ubt);
                EXPECT_LT(test::diff_max((*s.d1)(ut), (*s.R)(ht)), 1e-11) << what;
            }
        }
}

TEST(TriskWallClosure, WallValuesAndValidation)
{
    const auto m1 = GridMapping::twisted_on_primal();
    const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true}, m1, 1);
    const auto S1 = M->space(1, Orientation::Straight);
    const auto closure = TriskWallClosure::create(S1);
    EXPECT_TRUE(closure->bernoulli_space()->same_type_as(*M->space(0, Orientation::Straight)));
    EXPECT_TRUE(closure->wall_circulation_space()->same_type_as(*S1->boundary_space()));
    // B_w makes dB cancel Q F on the wall-crossing edges and nowhere else.
    const Form QF = test::random_form(S1);
    Form B = test::random_form(closure->bernoulli_space());
    const Form B0 = B.copy();
    closure->set_wall_bernoulli(QF, B);
    EXPECT_LT(test::diff_max(B, B0), 1e-15); // owned values unchanged
    Form r = (*ExteriorDerivative::create(B.space_ptr()))(B);
    r.axpy(1, QF);
    Form rw = r.copy();
    zero_walls(rw);
    Real rmax;
    VecNorm(rw.global_vec(), NORM_INFINITY, &rmax);
    EXPECT_GT(rmax, 0.1); // interior edges untouched
    rw.axpy(-1, r);
    Real wmax;
    VecNorm(rw.global_vec(), NORM_INFINITY, &wmax);
    EXPECT_LT(wmax, 1e-13); // zero on the wall-crossing edges
    // Kelvin: du_b/dt sums to zero around the wall loop.
    const Form ubt = closure->wall_circulation_tendency(B);
    EXPECT_LT(std::abs(vsum(ubt)), 1e-12);
    // Wrong mapping, no walls, wrong spaces.
    const auto M2 = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true},
                                            GridMapping::straight_on_primal(), 1);
    EXPECT_THROW((void)TriskWallClosure::create(M2->space(1, Orientation::Straight)), TypeError);
    const auto Mp = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {true, true, true}, m1, 1);
    EXPECT_THROW((void)TriskWallClosure::create(Mp->space(1, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)TriskWallClosure::create(M->space(1, Orientation::Twisted)), TypeError);
    EXPECT_NO_THROW((void)TriskWallClosure::create(S1, HodgeStar::create(S1)));
    EXPECT_THROW((void)TriskWallClosure::create(S1, HodgeStar::create(S1, HodgeOptions::galerkin())), TypeError);
    Form wrong = M->space(0, Orientation::Twisted)->zeros();
    EXPECT_THROW(closure->set_wall_bernoulli(QF, wrong), TypeError);
    // MassFluxRatio validation.
    const auto T2 = M->space(2, Orientation::Twisted);
    const auto T1 = M->space(1, Orientation::Twisted);
    MassFluxRatioOptions o;
    o.reconstruction = DepthReconstruction::Weno;
    EXPECT_THROW((void)MassFluxRatio::create(T2->zeros(), T1->zeros(), o), TypeError); // stencil width 1
    EXPECT_THROW((void)MassFluxRatio::create(T1->zeros(), T1->zeros()), TypeError);
    o.weno_order = 7;
    EXPECT_THROW((void)MassFluxRatio::create(T2->zeros(), T1->zeros(), o), TypeError);
    EXPECT_THROW((void)trisk_cell_measures(T1), TypeError);
}
