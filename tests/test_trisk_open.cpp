// TRiSK open boundaries: under twisted_on_primal(), W and Q with open faces
// and the wall closure with open edges; under straight_on_primal(), the
// boundary flux slots of W and Q and TriskOpenBoundary. The balance laws of
// the shallow water equations (mass, energy, total circulation change only
// by boundary fluxes; PV compatibility on every cell) and the radiation
// condition, for both.
#include "common.hpp"

using namespace declib;
using stag::AxisLayout;

namespace {

struct OpenCase {
    std::string label;
    std::shared_ptr<const DiscreteManifold> M;
    std::vector<BoundaryRegion> open;
    bool uniform = true; // a uniform grid bounded on both axes
};

const GridMapping m1 = GridMapping::twisted_on_primal();

// Channels, a box with one open face, an open corner, every face open, a
// stretched box (at least 4 cells per rank on 4 ranks).
std::vector<OpenCase> cases()
{
    std::vector<OpenCase> out;
    const auto box = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m1, 1);
    out.push_back({"channel open at both ends", box,
                   {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(0, Side::High)}});
    out.push_back({"box open on one face", box, {BoundaryRegion::face(0, Side::High)}});
    out.push_back({"box with an open corner", box,
                   {BoundaryRegion::face(0, Side::High), BoundaryRegion::face(1, Side::Low)}});
    out.push_back({"box open everywhere", box, {BoundaryRegion::all()}});
    out.push_back({"periodic channel open at both ends",
                   test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, true, true}, m1, 1),
                   {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(0, Side::High)}, false});
    out.push_back({"stretched box with an open corner",
                   test::make_box_manifold(2, {12, 16, 1}, {2.0, 0.7, 1}, {false, false, true}, m1, 1,
                                           {AxisLayout::UniformDual, AxisLayout::UniformPrimal,
                                            AxisLayout::UniformPrimal}),
                   {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(1, Side::High)}, false});
    return out;
}

Real vsum(const Form& f)
{
    PetscScalar s;
    VecSum(f.global_vec(), &s);
    return PetscRealPart(s);
}

Real pair(const Form& a, const Form& b) { return (*TopologicalPairing::create(a.space_ptr()))(a, b); }

// The outward fluxes through the boundary edges, a form of the flux's
// boundary space: the trace of F times the orientation signs (the boundary
// values of natural data 1 on a straight 0-form).
Form outward_flux(const Form& F)
{
    const DiscreteManifold& M = F.space().manifold();
    Form one = M.space(0, Orientation::Straight)->zeros();
    one.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1.0; });
    const Form sign = one.boundary_values();
    Form out = F.boundary_values();
    VecPointwiseMult(out.global_vec(), out.global_vec(), sign.global_vec());
    return out;
}

// Zero the values of a primal-edge 1-form on the closed walls (the faces
// that are not open).
void zero_closed(Form& f, const std::vector<BoundaryRegion>& open)
{
    const DiscreteManifold& M = f.space().manifold();
    // The primal edges (the twisted 1-forms; the straight ones share their layout).
    const SpacePtr V = M.space(1, Orientation::Twisted);
    for (int a = 0; a < 2; ++a)
        for (Side s : {Side::Low, Side::High}) {
            if (dynamic_cast<const stag::Topology<2>&>(M.topology()).periodic(a)) continue;
            bool is_open = false;
            for (const BoundaryRegion& r : open)
                is_open |= r.is_all() || (r.axis() && *r.axis() == a && r.side() == s);
            if (is_open) continue;
            IS is = V->boundary_indices(BoundaryRegion::face(a, s));
            VecISSet(f.global_vec(), is, 0.0);
            ISDestroy(&is);
        }
}

// A positive mass: depth 1 plus noise, times the cell measures.
Form positive_mass(const SpacePtr& T2)
{
    const Form meas = trisk_cell_measures(T2);
    Form depth = T2->zeros();
    VecSet(depth.global_vec(), 1.0);
    depth.axpy(0.2, test::random_form(T2));
    Form h = T2->zeros();
    VecPointwiseMult(h.global_vec(), depth.global_vec(), meas.global_vec());
    return h;
}

// The rotating shallow water equations with open faces:
//   h_t = -d~ F,  u_t = -Q(q) F - dB,  q = (d u + f) / (R h),
// B carrying the closed-wall multipliers and the open-edge data, and the
// closure's tendency of the tangential circulation u_b.
struct OpenSwe {
    OpenCase c;
    SpacePtr S0, S1, S2, T0, T1, T2;
    std::shared_ptr<const KineticEnergy> K;
    std::shared_ptr<const MassFlux> MF;
    std::shared_ptr<const TriskR> R;
    std::shared_ptr<const TriskQ> Q;
    std::shared_ptr<const TriskWallClosure> closure;
    OpPtr d0, d1, dt1;
    std::optional<Form> meas;
    Real g = 1.3;

    explicit OpenSwe(OpenCase cs) : c(std::move(cs))
    {
        const DiscreteManifold& M = *c.M;
        S0 = M.space(0, Orientation::Straight);
        S1 = M.space(1, Orientation::Straight);
        S2 = M.space(2, Orientation::Straight);
        T0 = M.space(0, Orientation::Twisted);
        T1 = M.space(1, Orientation::Twisted);
        T2 = M.space(2, Orientation::Twisted);
        K = KineticEnergy::create(S1);
        MF = MassFlux::create(S1);
        R = TriskR::create(T2);
        TriskQOptions qo;
        qo.open = c.open;
        Q = TriskQ::create(T1, qo);
        closure = TriskWallClosure::create(S1, MF->star(), c.open);
        d0 = ExteriorDerivative::create(S0);
        d1 = ExteriorDerivative::create(S1);
        dt1 = ExteriorDerivative::create(T1);
        meas = trisk_cell_measures(T2);
    }

    Form bernoulli(const Form& h, const Form& u) const
    {
        Form kg = (*K)(u);
        kg.axpy(g, h);
        Form B = S0->zeros();
        VecPointwiseDivide(B.global_vec(), kg.global_vec(), meas->global_vec());
        return B;
    }

    Real energy(const Form& h, const Form& u) const
    {
        Form depth = T2->zeros();
        VecPointwiseDivide(depth.global_vec(), h.global_vec(), meas->global_vec());
        return test::dot(depth, (*K)(u)) + 0.5 * g * test::dot(depth, h);
    }

    Form pv(const Form& h, const Form& u, const Form& f) const
    {
        Form eta = (*d1)(u);
        eta.axpy(1, f);
        return trisk_potential_vorticity(eta, h, *R);
    }

    // Tendencies; `open_B` sets the Bernoulli data on the open edges (from F).
    // `B` returns the Bernoulli function with its boundary data.
    void tendency(const Form& h, const Form& u, const Form& q, const Form& q_in,
                  const std::function<void(const Form&, Form&)>& open_B, Form& ht, Form& ut, Form& ubt,
                  Form* Bout = nullptr) const
    {
        const Form F = (*MF)(h, u);
        Form B = bernoulli(h, u);
        const Form QF = (*Q)(q, F);
        dt1->apply(F, ht);
        ht.scale(-1);
        open_B(F, B);
        closure->set_wall_bernoulli(QF, B);
        d0->apply(B, ut);
        ut.axpy(1, QF);
        ut.scale(-1);
        closure->wall_circulation_tendency(B, q, F, q_in, ubt);
        if (Bout) *Bout = B.copy();
    }

    // A velocity zero on the closed walls, with random tangential circulation.
    Form velocity() const
    {
        Form u = test::random_form(S1);
        zero_closed(u, c.open);
        u.set_boundary_values(test::random_form(S1->boundary_space()));
        return u;
    }

    // Smooth Bernoulli data on the open edges.
    std::function<void(const Form&, Form&)> smooth_data() const
    {
        const auto open = c.open;
        return [open](const Form&, Form& B) {
            for (const BoundaryRegion& r : open)
                B.set_boundary_values(r, [](auto x, auto v) { v[0] = 1.1 + 0.3 * x[0] - 0.4 * x[1] * x[1]; });
        };
    }
};

} // namespace

TEST(TriskOpen, WAndQAreAntisymmetricOnInteriorAndOpenEdges)
{
    for (const auto& c : cases()) {
        const auto T1 = c.M->space(1, Orientation::Twisted);
        const auto T0 = c.M->space(0, Orientation::Twisted);
        const auto W = TriskW::create(T1, TriskWeights::Metric, c.open);
        Form F = test::random_form(T1), G = test::random_form(T1);
        zero_closed(F, c.open);
        zero_closed(G, c.open);
        const Real a = pair((*W)(F), G), b = pair((*W)(G), F);
        EXPECT_NEAR(a, -b, 1e-12 * (std::abs(a) + 1)) << c.label;
        // The open fluxes are read: W differs from the closed-wall W.
        const Form wc = (*TriskW::create(T1))(F);
        EXPECT_GT(test::diff_max(wc, (*W)(F)), 1e-3) << c.label;
        // Q, energy conserving, for a random q.
        TriskQOptions o;
        o.open = c.open;
        const auto Q = TriskQ::create(T1, o);
        const Form q = test::random_form(T0);
        const Real qa = pair((*Q)(q, F), G), qb = pair((*Q)(q, G), F);
        EXPECT_NEAR(qa, -qb, 1e-12 * (std::abs(qa) + 1)) << c.label;
        // q = 1 gives W.
        Form one = T0->zeros();
        VecSet(one.global_vec(), 1.0);
        EXPECT_LT(test::diff_max((*Q)(one, F), (*W)(F)), 1e-13) << c.label;
    }
}

TEST(TriskOpen, MassEnergyAndCirculationChangeOnlyByBoundaryFluxes)
{
    for (const auto& c : cases()) {
        const OpenSwe s(c);
        const auto bpair = BoundaryTopologicalPairing::create(s.T1);
        const Form h = positive_mass(s.T2);
        const Form u = s.velocity();
        // A linear q, so that the mean of q at the ends of an edge is its
        // value at the midpoint: f = q (R h) - d u.
        const auto qfun = [](auto x, auto v) { v[0] = 0.8 + 0.3 * x[0] - 0.2 * x[1]; };
        Form q = s.T0->from_function(qfun);
        Form f = s.S2->zeros();
        VecPointwiseMult(f.global_vec(), q.global_vec(), (*s.R)(h).global_vec());
        f.axpy(-1, (*s.d1)(u));
        ASSERT_LT(test::diff_max(s.pv(h, u, f), q), 1e-12) << c.label;
        Form ht = s.T2->zeros(), ut = s.S1->zeros();
        Form ubt = s.closure->wall_circulation_space()->zeros();
        Form B = s.S0->zeros();
        s.tendency(h, u, q, q, s.smooth_data(), ht, ut, ubt, &B);
        const Form F = (*s.MF)(h, u);
        const Form Fout = outward_flux(F);
        Real fmax;
        VecNorm(Fout.global_vec(), NORM_INFINITY, &fmax);
        ASSERT_GT(fmax, 1e-3) << c.label;
        // Mass.
        EXPECT_NEAR(vsum(ht), -vsum(Fout), 1e-12) << c.label;
        // Energy: dE/dt = -sum B_w F_out.
        const Real dE = test::dot(s.bernoulli(h, u), ht) + pair(ut, F);
        const Real scale = std::abs(test::dot(s.bernoulli(h, u), ht)) + std::abs(pair(ut, F));
        EXPECT_NEAR(dE, -PetscRealPart((*bpair)(F, B)), 1e-12 * (1 + scale)) << c.label;
        // The closed wall-crossing velocities stay zero.
        Form w = ut.copy();
        zero_closed(w, c.open);
        EXPECT_LT(test::diff_max(w, ut), 1e-12) << c.label;
        // Total circulation: -sum q_w F_out (inflow data q itself here). On
        // uniform boxes the wall-edge midpoints are the dual boundary vertices,
        // where the linear q is the mean of its values at the edge's ends.
        Form utb = ut.copy();
        utb.set_boundary_values(ubt);
        const Real circ = vsum((*s.d1)(utb));
        if (c.uniform) {
            Form qmid = s.S0->zeros();
            qmid.set_boundary_values(BoundaryRegion::all(), qfun);
            EXPECT_NEAR(circ, -PetscRealPart((*bpair)(F, qmid)), 1e-11) << c.label;
        }
        // Inflow data q + 1 add the inflow flux, -sum_{F_out < 0} F_out.
        Form q_in = q.copy();
        VecShift(q_in.global_vec(), 1.0);
        Form ht2 = s.T2->zeros(), ut2 = s.S1->zeros();
        Form ubt2 = s.closure->wall_circulation_space()->zeros();
        s.tendency(h, u, q, q_in, s.smooth_data(), ht2, ut2, ubt2);
        ut2.set_boundary_values(ubt2);
        Form neg = Fout.copy();
        Form zero = Fout.space_ptr()->zeros();
        VecPointwiseMin(neg.global_vec(), Fout.global_vec(), zero.global_vec());
        ASSERT_LT(vsum(neg), -1e-3) << c.label; // some inflow
        EXPECT_NEAR(vsum((*s.d1)(ut2)) - circ, -vsum(neg), 1e-11) << c.label;
        // A uniform q = q0 (inflow q0 too): the circulation changes by q0 times the mass.
        Form q0 = s.T0->zeros();
        VecSet(q0.global_vec(), 0.7);
        Form ht3 = s.T2->zeros(), ut3 = s.S1->zeros();
        Form ubt3 = s.closure->wall_circulation_space()->zeros();
        s.tendency(h, u, q0, q0, s.smooth_data(), ht3, ut3, ubt3);
        ut3.set_boundary_values(ubt3);
        EXPECT_NEAR(vsum((*s.d1)(ut3)), 0.7 * vsum(ht3), 1e-11) << c.label;
    }
}

TEST(TriskOpen, PotentialVorticityStaysOne)
{
    // q = 1 and inflow q = 1: d u_t = R h_t on every dual cell, the half and
    // quarter cells at closed and open walls included.
    for (const auto& c : cases()) {
        const OpenSwe s(c);
        const Form h = positive_mass(s.T2);
        const Form u = s.velocity();
        Form f = (*s.R)(h);
        f.axpy(-1, (*s.d1)(u));
        const Form q = s.pv(h, u, f);
        Form one = s.T0->zeros();
        VecSet(one.global_vec(), 1.0);
        ASSERT_LT(test::diff_max(q, one), 1e-12) << c.label;
        Form ht = s.T2->zeros(), ut = s.S1->zeros();
        Form ubt = s.closure->wall_circulation_space()->zeros();
        s.tendency(h, u, q, one, s.smooth_data(), ht, ut, ubt);
        zero_closed(ut, c.open);
        ut.set_boundary_values(ubt);
        EXPECT_LT(test::diff_max((*s.d1)(ut), (*s.R)(ht)), 1e-11) << c.label;
    }
}

TEST(TriskOpen, RadiationDissipatesAvailableEnergy)
{
    // B_w = g H + F_out / lambda: d/dt (E - g H M) = -sum F_out^2 / lambda <= 0.
    const Real H = 0.9;
    for (const auto& c : cases()) {
        const OpenSwe s(c);
        const Form h = positive_mass(s.T2);
        const Form u = s.velocity();
        const Form f = test::random_form(s.S2);
        const Form q = s.pv(h, u, f);
        const auto radiation = [&](const Form& F, Form& B) { s.closure->set_radiation_bernoulli(F, s.g, H, B); };
        Form ht = s.T2->zeros(), ut = s.S1->zeros();
        Form ubt = s.closure->wall_circulation_space()->zeros();
        s.tendency(h, u, q, q, radiation, ht, ut, ubt);
        const Form F = (*s.MF)(h, u);
        const Real dEa = test::dot(s.bernoulli(h, u), ht) + pair(ut, F) - s.g * H * vsum(ht);
        // -sum F_out^2 / lambda, lambda = |w| sqrt(g H) / g.
        const Form Fb = outward_flux(F);
        Form sq = Fb.copy();
        VecPointwiseMult(sq.global_vec(), Fb.global_vec(), Fb.global_vec());
        const auto& bd = dynamic_cast<const BoundaryFormSpace&>(Fb.space());
        VecPointwiseDivide(sq.global_vec(), sq.global_vec(), bd.primal_measures());
        const Real want = -vsum(sq) * s.g / std::sqrt(s.g * H);
        EXPECT_LT(want, -1e-4) << c.label;
        EXPECT_NEAR(dEa, want, 1e-11 * (1 + std::abs(want))) << c.label;
    }
}

TEST(TriskOpen, Validation)
{
    const auto box = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true}, m1, 1);
    const auto chan = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, true, true}, m1, 1);
    const auto m2 = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true},
                                            GridMapping::straight_on_primal(), 1);
    const std::vector<BoundaryRegion> periodic_face{BoundaryRegion::face(1, Side::Low)};
    const std::vector<BoundaryRegion> label{BoundaryRegion::label("inflow", 1)};
    const std::vector<BoundaryRegion> right{BoundaryRegion::face(0, Side::High)};
    EXPECT_THROW((void)TriskW::create(chan->space(1, Orientation::Twisted), TriskWeights::Metric, periodic_face),
                 TypeError);
    EXPECT_THROW((void)TriskW::create(box->space(1, Orientation::Twisted), TriskWeights::Metric, label), TypeError);
    // The boundary helper of straight_on_primal rejects twisted_on_primal.
    EXPECT_THROW((void)TriskOpenBoundary::create(box->space(1, Orientation::Twisted), right), TypeError);
    EXPECT_NO_THROW((void)TriskOpenBoundary::create(m2->space(1, Orientation::Twisted), right));
    EXPECT_THROW((void)TriskWallClosure::create(chan->space(1, Orientation::Straight), nullptr, periodic_face),
                 TypeError);
    const auto closure = TriskWallClosure::create(box->space(1, Orientation::Straight), nullptr, right);
    EXPECT_EQ(closure->open().size(), 1u);
    const Form F = box->space(1, Orientation::Twisted)->zeros();
    Form B = box->space(0, Orientation::Straight)->zeros();
    EXPECT_THROW(closure->set_radiation_bernoulli(F, -1.0, 1.0, B), TypeError);
    EXPECT_THROW(closure->set_radiation_bernoulli(B, 1.0, 1.0, B), TypeError);
    // set_wall_bernoulli keeps the open data and replaces the closed walls.
    B.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 7.0; });
    closure->set_wall_bernoulli(box->space(1, Orientation::Straight)->zeros(), B);
    const Form Bb = B.boundary_values();
    Real bmax, bmin;
    VecMax(Bb.global_vec(), nullptr, &bmax);
    VecMin(Bb.global_vec(), nullptr, &bmin);
    EXPECT_NEAR(bmax, 7.0, 1e-14);
    EXPECT_NEAR(bmin, 0.0, 1e-14);
}

// ------------------------------------------------------------ straight_on_primal

namespace {

const GridMapping m2 = GridMapping::straight_on_primal();

std::vector<OpenCase> cases2()
{
    std::vector<OpenCase> out;
    const auto box = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m2, 1);
    out.push_back({"channel open at both ends", box,
                   {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(0, Side::High)}});
    out.push_back({"box open on one face", box, {BoundaryRegion::face(0, Side::High)}});
    out.push_back({"box with an open corner", box,
                   {BoundaryRegion::face(0, Side::High), BoundaryRegion::face(1, Side::Low)}});
    out.push_back({"box open everywhere", box, {BoundaryRegion::all()}});
    out.push_back({"periodic channel open at both ends",
                   test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, true, true}, m2, 1),
                   {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(0, Side::High)}, false});
    out.push_back({"stretched box with an open corner",
                   test::make_box_manifold(2, {12, 16, 1}, {2.0, 0.7, 1}, {false, false, true}, m2, 1,
                                           {AxisLayout::UniformDual, AxisLayout::UniformPrimal,
                                            AxisLayout::UniformPrimal}),
                   {BoundaryRegion::face(0, Side::Low), BoundaryRegion::face(1, Side::High)}, false});
    return out;
}

// The rotating shallow water equations with open faces under
// straight_on_primal: h on the dual cells, the slot fluxes as natural data
// of F, q with boundary data on the wall-edge midpoints.
struct OpenSwe2 {
    OpenCase c;
    SpacePtr S0, S1, S2, T0, T1, T2;
    std::shared_ptr<const KineticEnergy> K;
    std::shared_ptr<const MassFlux> MF;
    std::shared_ptr<const TriskR> R;
    std::shared_ptr<const TriskQ> Q;
    std::shared_ptr<const TriskW> W;
    std::shared_ptr<const TriskOpenBoundary> ob;
    OpPtr d0, d1, dt1;
    std::optional<Form> meas;
    Real g = 1.3;

    explicit OpenSwe2(OpenCase cs) : c(std::move(cs))
    {
        const DiscreteManifold& M = *c.M;
        S0 = M.space(0, Orientation::Straight);
        S1 = M.space(1, Orientation::Straight);
        S2 = M.space(2, Orientation::Straight);
        T0 = M.space(0, Orientation::Twisted);
        T1 = M.space(1, Orientation::Twisted);
        T2 = M.space(2, Orientation::Twisted);
        K = KineticEnergy::create(S1);
        MF = MassFlux::create(S1);
        R = TriskR::create(T2);
        TriskQOptions qo;
        qo.open = c.open;
        qo.wall_rule = QWallRule::LoopMean;
        Q = TriskQ::create(T1, qo);
        W = TriskW::create(T1, TriskWeights::Metric, c.open);
        ob = TriskOpenBoundary::create(T1, c.open);
        d0 = ExteriorDerivative::create(S0);
        d1 = ExteriorDerivative::create(S1);
        dt1 = ExteriorDerivative::create(T1);
        meas = trisk_cell_measures(T2);
    }

    Form bernoulli(const Form& h, const Form& u) const
    {
        Form kg = (*K)(u);
        kg.axpy(g, h);
        Form B = S0->zeros();
        VecPointwiseDivide(B.global_vec(), kg.global_vec(), meas->global_vec());
        return B;
    }

    Form pv(const Form& h, const Form& u, const Form& f) const
    {
        Form eta = (*d1)(u);
        eta.axpy(1, f);
        return trisk_potential_vorticity(eta, h, *R);
    }

    // The flux with radiation slot data (depth H) for the boundary data of q.
    Form flux(const Form& h, const Form& u, const Form& q, Real H) const
    {
        Form F = (*MF)(h, u);
        ob->set_radiation_flux(bernoulli(h, u), q, g, H, F);
        return F;
    }

    void tendency(const Form& h, const Form& u, const Form& q, const Form& F, Form& ht, Form& ut) const
    {
        dt1->apply(F, ht);
        ht.scale(-1);
        d0->apply(bernoulli(h, u), ut);
        ut.axpy(1, (*Q)(q, F));
        ut.scale(-1);
    }
};

} // namespace

TEST(TriskOpenStraight, WReadsTheSlotFluxesWithPvCompatibility)
{
    for (const auto& c : cases2()) {
        const OpenSwe2 s(c);
        const Form h = positive_mass(s.T2);
        const Form u = test::random_form(s.S1);
        Form q = test::random_form(s.T0);
        q.set_boundary_values(BoundaryRegion::all(), [](auto x, auto v) { v[0] = 0.9 + 0.2 * x[0]; });
        const Form F = s.flux(h, u, q, 0.8);
        ASSERT_GT(std::abs(s.ob->outward_flux(F)) + std::abs(s.ob->energy_flux(s.bernoulli(h, u), q, F)), 1e-6)
            << c.label;
        // d_S W F = R d_T F with the slot fluxes, on every primal cell.
        EXPECT_LT(test::diff_max((*s.d1)((*s.W)(F)), (*s.R)((*s.dt1)(F))), 1e-12) << c.label;
        // Without slot data W is the closed W and antisymmetric.
        Form G = test::random_form(s.T1), Fz = (*s.MF)(h, u);
        const Real a = pair((*s.W)(Fz), G), b = pair((*s.W)(G), Fz);
        EXPECT_NEAR(a, -b, 1e-12 * (std::abs(a) + 1)) << c.label;
        EXPECT_LT(test::diff_max((*s.W)(Fz), (*TriskW::create(s.T1))(Fz)), 1e-14) << c.label;
        EXPECT_GT(test::diff_max((*s.W)(F), (*TriskW::create(s.T1))(F)), 1e-6) << c.label;
        // q = 1 with boundary data 1 gives W, also through fix_left.
        Form one = s.T0->zeros();
        VecSet(one.global_vec(), 1.0);
        one.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1.0; });
        EXPECT_LT(test::diff_max((*s.Q)(one, F), (*s.W)(F)), 1e-13) << c.label;
        EXPECT_LT(test::diff_max((*s.Q->fix_left(one))(F), (*s.W)(F)), 1e-13) << c.label;
        // fix_right reads the boundary data of its argument with the slot fluxes.
        EXPECT_LT(test::diff_max((*s.Q->fix_right(F))(q), (*s.Q)(q, F)), 1e-13) << c.label;
    }
}

TEST(TriskOpenStraight, MassEnergyAndCirculationChangeOnlyByBoundaryFluxes)
{
    for (const auto& c : cases2()) {
        const OpenSwe2 s(c);
        const Form h = positive_mass(s.T2);
        const Form u = test::random_form(s.S1);
        const Form f = test::random_form(s.S2);
        Form q = s.pv(h, u, f);
        q.set_boundary_values(BoundaryRegion::all(), [](auto x, auto v) { v[0] = 0.8 + 0.3 * x[0] - 0.2 * x[1]; });
        const Form F = s.flux(h, u, q, 0.8);
        Form ht = s.T2->zeros(), ut = s.S1->zeros();
        s.tendency(h, u, q, F, ht, ut);
        const Real out = s.ob->outward_flux(F);
        ASSERT_GT(std::abs(out), 1e-6) << c.label;
        // Mass.
        EXPECT_NEAR(vsum(ht), -out, 1e-12) << c.label;
        // Energy: dE/dt = -sum B* F_b.
        const Form B = s.bernoulli(h, u);
        const Real dE = test::dot(B, ht) + pair(ut, F);
        const Real scale = std::abs(test::dot(B, ht)) + std::abs(pair(ut, F));
        EXPECT_NEAR(dE, -s.ob->energy_flux(B, q, F), 1e-12 * (1 + scale)) << c.label;
        // Total circulation (loop mean wall rule): -sum q_b F_b.
        EXPECT_NEAR(vsum((*s.d1)(ut)), -s.ob->pv_flux(q, F), 1e-11) << c.label;
        // A uniform q = q0 with data q0: the circulation changes by q0 times the mass.
        Form q0 = s.T0->zeros();
        VecSet(q0.global_vec(), 0.7);
        q0.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 0.7; });
        Form ht3 = s.T2->zeros(), ut3 = s.S1->zeros();
        s.tendency(h, u, q0, F, ht3, ut3);
        EXPECT_NEAR(vsum((*s.d1)(ut3)), 0.7 * vsum(ht3), 1e-11) << c.label;
    }
}

TEST(TriskOpenStraight, PotentialVorticityStaysOne)
{
    for (const auto& c : cases2()) {
        const OpenSwe2 s(c);
        const Form h = positive_mass(s.T2);
        const Form u = test::random_form(s.S1);
        Form f = (*s.R)(h);
        f.axpy(-1, (*s.d1)(u));
        Form q = s.pv(h, u, f);
        Form one = s.T0->zeros();
        VecSet(one.global_vec(), 1.0);
        ASSERT_LT(test::diff_max(q, one), 1e-12) << c.label;
        q.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1.0; });
        const Form F = s.flux(h, u, q, 0.8);
        Form ht = s.T2->zeros(), ut = s.S1->zeros();
        s.tendency(h, u, q, F, ht, ut);
        EXPECT_LT(test::diff_max((*s.d1)(ut), (*s.R)(ht)), 1e-11) << c.label;
    }
}

TEST(TriskOpenStraight, RadiationDissipatesAvailableEnergy)
{
    // F_b = lambda (B* - g H): d/dt (E - g H M) = -sum F_b (B* - g H) = -sum F_b^2 / lambda <= 0.
    const Real H = 0.9;
    for (const auto& c : cases2()) {
        const OpenSwe2 s(c);
        const Form h = positive_mass(s.T2);
        // A slow flow: B is close to g times the depth (0.8 to 1.2).
        Form u = test::random_form(s.S1);
        u.scale(0.01);
        // q = 1.3 in every cell.
        Form f = (*s.R)(h);
        f.scale(1.3);
        f.axpy(-1, (*s.d1)(u));
        Form q = s.pv(h, u, f);
        // Inflow data 2, outflow the cell values 1.3, from the flux with outflow data.
        Form q_in = s.T0->zeros();
        q_in.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 2.0; });
        q.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1.0; });
        const Form F0 = s.flux(h, u, q, H);
        s.ob->set_open_pv(F0, q_in, q);
        const Form F = s.flux(h, u, q, H);
        Form ht = s.T2->zeros(), ut = s.S1->zeros();
        s.tendency(h, u, q, F, ht, ut);
        const Form B = s.bernoulli(h, u);
        const Real dEa = test::dot(B, ht) + pair(ut, F) - s.g * H * vsum(ht);
        const Real dissipation = s.ob->energy_flux(B, q, F) - s.g * H * s.ob->outward_flux(F);
        EXPECT_GT(dissipation, 1e-6) << c.label;
        EXPECT_NEAR(dEa, -dissipation, 1e-11 * (1 + dissipation)) << c.label;
        // set_open_pv: with a deep exterior (B* < g H) every slot flux enters
        // and the open data are the inflow data 2; with a shallow one every
        // flux leaves and they are the cell values 1.3. The closed walls keep
        // their data 1. (Boundary values carry orientation signs: compare
        // magnitudes.)
        for (const Real Hx : {4.0, 0.3}) {
            Form qx = q.copy();
            qx.set_boundary_values(BoundaryRegion::all(), [](auto, auto v) { v[0] = 1.0; });
            const Form Fx = s.flux(h, u, qx, Hx);
            s.ob->set_open_pv(Fx, q_in, qx);
            Form qb = qx.boundary_values();
            VecAbs(qb.global_vec());
            Real qmax, qmin;
            VecMax(qb.global_vec(), nullptr, &qmax);
            VecMin(qb.global_vec(), nullptr, &qmin);
            EXPECT_NEAR(qmax, Hx > 1 ? 2.0 : 1.3, 1e-12) << c.label;
            const bool all_open = c.open.front().is_all() || c.label.find("periodic") != std::string::npos;
            EXPECT_NEAR(qmin, all_open ? (Hx > 1 ? 2.0 : 1.3) : 1.0, 1e-12) << c.label;
            EXPECT_TRUE(Hx > 1 ? s.ob->outward_flux(Fx) < 0 : s.ob->outward_flux(Fx) > 0) << c.label;
        }
    }
}

TEST(TriskOpenStraight, UniformFlowThroughAndAlongTheFacesIsExact)
{
    // P^+ W P of a uniform flow is exact on every edge of a uniform box,
    // corners between walls and open faces and between two open faces
    // included. The flow of a box with closed walls runs along them.
    struct Flow {
        std::vector<BoundaryRegion> open;
        Real u, v;
    };
    const auto low = [](int a) { return BoundaryRegion::face(a, Side::Low); };
    const auto high = [](int a) { return BoundaryRegion::face(a, Side::High); };
    for (const Flow& c : {Flow{{low(0), high(0)}, 0.8, 0}, Flow{{low(1), high(1)}, 0, 1.1}, Flow{{BoundaryRegion::all()}, 0.8, 0},
                          Flow{{BoundaryRegion::all()}, 0.8, -0.5}}) {
        const std::string what = std::to_string(c.open.size()) + " regions, " + std::to_string(c.u) + " " + std::to_string(c.v);
        const auto M = test::make_box_manifold(2, {8, 12, 1}, {1, 1.2, 1}, {false, false, true}, m2, 1);
        const auto T1 = M->space(1, Orientation::Twisted);
        const auto flow = [&](std::span<const Real>, std::span<Scalar> v) { v[0] = c.u, v[1] = c.v; };
        const Form F = T1->from_function(flow, FieldKind::NMinusOneForm);
        const Form want = M->space(1, Orientation::Straight)
                              ->from_function([&](auto, auto v) { v[0] = -c.v, v[1] = c.u; }, FieldKind::OneForm);
        // The slots of each face from the boundary form of the flux through that face, which bends around the corners.
        std::vector<Form> in;
        in.push_back(F.copy());
        for (int a = 0; a < 2; ++a)
            for (Side side : {Side::Low, Side::High}) {
                const bool open = std::any_of(c.open.begin(), c.open.end(), [&](const BoundaryRegion& r) {
                    return r.is_all() || (r.axis() && *r.axis() == a && r.side() == side);
                });
                if (!open) continue;
                Form one = T1->zeros(), bent = T1->zeros();
                one.set_boundary_values(BoundaryRegion::face(a, side), flow, FieldKind::NMinusOneForm);
                bent.set_boundary_values(one.boundary_values());
                in.push_back(std::move(bent));
            }
        const auto slots = TriskOpenBoundary::create(T1, c.open)->slot_flux_node();
        ASSERT_EQ(slots->num_inputs(), static_cast<int>(in.size())) << what;
        const auto with_slots = [&](const Form& owned) {
            std::vector<const Form*> x{&owned};
            for (std::size_t k = 1; k < in.size(); ++k) x.push_back(&in[k]);
            Form out = T1->zeros();
            slots->apply(x, out);
            return out;
        };
        const Form Fs = with_slots(F);
        EXPECT_LT((*ExteriorDerivative::create(T1))(Fs).norm_max(), 1e-14) << what;
        const auto W = TriskW::create(T1, TriskWeights::Metric, c.open);
        const OpPtr P = TriskHalfCellFlux::correction(T1);
        const Form y = (*P->pairing_adjoint())((*W)(with_slots((*P)(Fs))));
        EXPECT_LT(test::diff_max(y, want), 1e-14) << what;
        // The boundary data of the whole flow, written on the domain, are the same slots.
        Form G = F.copy();
        for (const BoundaryRegion& r : c.open) G.set_boundary_values(r, flow, FieldKind::NMinusOneForm);
        EXPECT_LT(test::diff_max((*W)(G), (*W)(Fs)), 1e-14) << what;
    }
}

TEST(TriskOpenStraight, Validation)
{
    const auto chan = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, true, true}, m2, 1);
    const auto box = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, {false, false, true}, m2, 1);
    const std::vector<BoundaryRegion> right{BoundaryRegion::face(0, Side::High)};
    EXPECT_THROW((void)TriskOpenBoundary::create(chan->space(1, Orientation::Twisted),
                                                 {BoundaryRegion::face(1, Side::Low)}),
                 TypeError);
    EXPECT_THROW((void)TriskOpenBoundary::create(box->space(1, Orientation::Twisted),
                                                 {BoundaryRegion::label("inflow", 1)}),
                 TypeError);
    EXPECT_THROW((void)TriskOpenBoundary::create(box->space(1, Orientation::Straight), right), TypeError);
    const auto ob = TriskOpenBoundary::create(box->space(1, Orientation::Twisted), right);
    EXPECT_EQ(ob->open().size(), 1u);
    Form F = box->space(1, Orientation::Twisted)->zeros();
    const Form B = box->space(0, Orientation::Straight)->zeros();
    const Form q = box->space(0, Orientation::Twisted)->zeros();
    EXPECT_THROW(ob->set_radiation_flux(B, q, -1.0, 1.0, F), TypeError);
    EXPECT_THROW(ob->set_radiation_flux(B, q, 1.0, 0.0, F), TypeError);
    EXPECT_THROW((void)ob->energy_flux(q, q, F), TypeError);
    Form qq = q.copy();
    EXPECT_THROW(ob->set_open_pv(B, q, qq), TypeError);
    // Zero state: zero fluxes.
    ob->set_radiation_flux(B, q, 1.0, 1.0, F);
    // B* = 0 and g = H = 1: F_b = -lambda g H = -|b|, and the slots of the face add up to its length 1.
    EXPECT_NEAR(ob->outward_flux(F), -1.0, 1e-12);
}

// ------------------------------------------------------------ closures as graph nodes

namespace {

// The owned values and the data of two forms, compared.
Real full_diff(const Form& a, const Form& b)
{
    Form d = a.copy();
    d.axpy(-1, b);
    d.add_data(-1, b);
    return std::max(d.norm_max(), std::sqrt(std::abs(PetscRealPart(d.data_dot(d)))));
}

// The pairing of a form with a covector, data included.
Real full_dot(const Form& a, const Form& w) { return test::dot(a, w) + PetscRealPart(a.data_dot(w)); }

// A random form, with random natural data where its space has them (dual-hosted forms).
Form with_data(const SpacePtr& V)
{
    Form f = test::random_form(V);
    if (V->cells().complex == Complex::Dual && V->type().degree < V->manifold().dimension())
        f.set_boundary_values(test::random_form(V->boundary_space()));
    return f;
}

Form shifted(const Form& x, Real h, const Form& v)
{
    Form p = x.copy();
    p.axpy(h, v);
    p.add_data(h, v);
    return p;
}

Form node_value(const NaryOperator& N, const std::vector<const Form*>& x)
{
    Form y = N.range()->zeros();
    N.apply(x, y);
    return y;
}

// A node of degree at most two in its inputs (data included): every
// derivative against central differences (exact up to round-off), its
// transpose with the data parts, and every second derivative and its
// transpose.
void check_data_node(const NaryOperator& N, const std::vector<const Form*>& x, const std::string& what)
{
    const Real h = 1e-6;
    const int n = N.num_inputs();
    for (int k = 0; k < n; ++k) {
        SCOPED_TRACE(what + ", input " + std::to_string(k));
        const auto ku = static_cast<std::size_t>(k);
        const Form v = with_data(N.input(k)), w = with_data(N.range());
        const OpPtr J = N.piecewise_derivative(k, x);
        const Form jv = (*J)(v);
        const Form p = shifted(*x[ku], h, v), m = shifted(*x[ku], -h, v);
        std::vector<const Form*> xp = x, xm = x;
        xp[ku] = &p;
        xm[ku] = &m;
        Form fd = node_value(N, xp);
        const Form ym = node_value(N, xm);
        fd.axpy(-1, ym);
        fd.add_data(-1, ym);
        fd.scale(1 / (2 * h));
        fd.scale_data(1 / (2 * h));
        const Real scale = std::max<Real>(1, std::sqrt(std::abs(full_dot(jv, jv))));
        EXPECT_LT(full_diff(fd, jv), 1e-7 * scale) << "derivative";
        Form jt = N.input(k)->zeros();
        J->apply_transpose(w, jt);
        EXPECT_NEAR(full_dot(jv, w), full_dot(v, jt), 1e-11 * scale * std::max<Real>(1, std::sqrt(full_dot(w, w))))
            << "transpose";
        for (int t = 0; t < n; ++t) {
            SCOPED_TRACE("second derivative in " + std::to_string(t));
            ASSERT_TRUE(N.has_second_derivative(k, t));
            const Form u = with_data(N.input(t));
            Form y = N.range()->zeros();
            N.apply_second_derivative(k, t, x, v, u, y);
            Form d2 = (*N.piecewise_derivative(t, xp))(u);
            const Form d2m = (*N.piecewise_derivative(t, xm))(u);
            d2.axpy(-1, d2m);
            d2.add_data(-1, d2m);
            d2.scale(1 / (2 * h));
            d2.scale_data(1 / (2 * h));
            EXPECT_LT(full_diff(d2, y), 1e-7 * std::max<Real>(1, std::sqrt(std::abs(full_dot(y, y)))));
            Form z = N.input(t)->zeros();
            N.apply_second_derivative_transpose(k, t, x, v, w, z);
            EXPECT_NEAR(full_dot(y, w), full_dot(u, z), 1e-11 * std::max<Real>(1, std::sqrt(std::abs(full_dot(y, y)))) *
                                                            std::max<Real>(1, std::sqrt(full_dot(w, w))))
                << "second-order adjoint";
        }
    }
}

// The dot-product test of the derivative graphs of G at x with the data
// parts in the pairing: <DG v, w> against <v, DG^T w>, relative.
Real graph_adjoint(const ComposedOperator& G, const std::vector<Form>& x, const std::vector<Form>& v,
                   const std::vector<Form>& w)
{
    const ComposedPtr T = G.tangent_operator({}, Linearization::Piecewise);
    const ComposedPtr A = G.adjoint_operator({}, Linearization::Piecewise);
    std::vector<Form> tv, atw;
    for (std::size_t j = 0; j < w.size(); ++j) tv.push_back(w[j].space_ptr()->zeros());
    for (std::size_t j = 0; j < v.size(); ++j) atw.push_back(v[j].space_ptr()->zeros());
    std::vector<const Form*> in;
    std::vector<Form*> out;
    for (const Form& f : x) in.push_back(&f);
    for (const Form& f : v) in.push_back(&f);
    for (Form& f : tv) out.push_back(&f);
    T->apply(in, out);
    in.clear();
    out.clear();
    for (const Form& f : x) in.push_back(&f);
    for (const Form& f : w) in.push_back(&f);
    for (Form& f : atw) out.push_back(&f);
    A->apply(in, out);
    Real a = 0, b = 0, sa = 0, sb = 0;
    for (std::size_t j = 0; j < w.size(); ++j) {
        a += full_dot(tv[j], w[j]);
        sa += std::abs(full_dot(tv[j], tv[j])) * std::abs(full_dot(w[j], w[j]));
    }
    for (std::size_t j = 0; j < v.size(); ++j) {
        b += full_dot(v[j], atw[j]);
        sb += std::abs(full_dot(v[j], v[j])) * std::abs(full_dot(atw[j], atw[j]));
    }
    return std::abs(a - b) / std::max<Real>(1e-300, std::sqrt(sa) + std::sqrt(sb));
}

} // namespace

TEST(TriskClosureNodes, WallClosureNodesMatchTheClosure)
{
    // TriskWallClosure's nodes (twisted_on_primal): the values (owned and
    // natural data) of set_wall_bernoulli(), set_radiation_bernoulli() and
    // wall_circulation_tendency() (with the open edges' PV flux), and their
    // derivatives, transposes and second derivatives.
    for (const auto& c : cases()) {
        SCOPED_TRACE(c.label);
        const DiscreteManifold& M = *c.M;
        const SpacePtr S0 = M.space(0, Orientation::Straight), S1 = M.space(1, Orientation::Straight),
                       T0 = M.space(0, Orientation::Twisted), T1 = M.space(1, Orientation::Twisted);
        const auto wc = TriskWallClosure::create(S1, nullptr, c.open);
        const Form QF = test::random_form(S1), F = test::random_form(T1);
        const Form q = test::random_form(T0), qin = test::random_form(T0);
        const Form B = with_data(S0);
        // The wall values.
        const auto Nb = wc->wall_bernoulli_node();
        const Form yb = node_value(*Nb, {&QF, &B});
        Form want = B.copy();
        wc->set_wall_bernoulli(QF, want);
        EXPECT_LT(full_diff(yb, want), 1e-13) << "wall Bernoulli";
        EXPECT_TRUE(Nb->is_linear());
        check_data_node(*Nb, {&QF, &B}, "wall Bernoulli");
        // The radiation values on the open walls.
        const auto Nr = wc->radiation_bernoulli_node(1.3, 0.8);
        const Form yr = node_value(*Nr, {&F, &yb});
        want = yb.copy();
        wc->set_radiation_bernoulli(F, 1.3, 0.8, want);
        EXPECT_LT(full_diff(yr, want), 1e-13) << "radiation Bernoulli";
        check_data_node(*Nr, {&F, &yb}, "radiation Bernoulli");
        // The circulation tendency, as the data of the velocity tendency (whose own data it replaces).
        const auto Nt = wc->circulation_tendency_node();
        const bool open = !c.open.empty();
        ASSERT_EQ(Nt->num_inputs(), open ? 5 : 2);
        const Form ut0 = with_data(S1);
        std::vector<const Form*> xt = {&ut0, &yr};
        if (open) xt = {&ut0, &yr, &q, &F, &qin};
        const Form yt = node_value(*Nt, xt);
        Form tend = ut0.copy();
        tend.set_boundary_values(open ? wc->wall_circulation_tendency(yr, q, F, qin) : wc->wall_circulation_tendency(yr));
        EXPECT_LT(full_diff(yt, tend), 1e-12 * std::max<Real>(1, std::sqrt(full_dot(tend, tend)))) << "tendency";
        EXPECT_GT(PetscRealPart(tend.data_dot(tend)), 1e-6);
        check_data_node(*Nt, xt, "circulation tendency");
        // In a graph: dB + QF with the closure's B, plus the circulation tendency as data; on the closed
        // wall-crossing edges dB + QF vanishes. The derivative graphs carry the data of B.
        const Expr eQF = Expr::argument(S1, "QF"), eB = Expr::argument(S0, "B"), eF = Expr::argument(T1, "F"),
                   eq = Expr::argument(T0, "q"), ein = Expr::argument(T0, "q_in");
        const Expr eBr = (*Nr)({eF, (*Nb)({eQF, eB})});
        const Expr ut0e = (*ExteriorDerivative::create(S0))(eBr) + eQF;
        const Expr ut = open ? (*Nt)({ut0e, eBr, eq, eF, ein}) : (*Nt)({ut0e, eBr});
        const auto G = ComposedOperator::create({ut}, {eQF, eB, eF, eq, ein}, "closure");
        std::vector<Form> X, V;
        for (const Form* f : {&QF, &B, &F, &q, &qin}) X.push_back(f->copy());
        {
            // The graph's value: d B_r + QF with the circulation tendency of B_r as its data.
            Form yg0 = S1->zeros();
            std::vector<const Form*> in;
            for (const Form& f : X) in.push_back(&f);
            std::vector<Form*> out{&yg0};
            G->apply(in, out);
            Form Bw = B.copy();
            wc->set_wall_bernoulli(QF, Bw);
            if (open) wc->set_radiation_bernoulli(F, 1.3, 0.8, Bw);
            Form wantg = (*ExteriorDerivative::create(S0))(Bw);
            wantg.axpy(1, QF);
            wantg.set_boundary_values(open ? wc->wall_circulation_tendency(Bw, q, F, qin) : wc->wall_circulation_tendency(Bw));
            EXPECT_LT(full_diff(yg0, wantg), 1e-12 * std::max<Real>(1, std::sqrt(full_dot(wantg, wantg)))) << "graph value";
            EXPECT_GT(PetscRealPart(yg0.data_dot(yg0)), 1e-6) << "graph value carries the data";
        }
        for (int j = 0; j < 5; ++j) V.push_back(with_data(G->domain(j)));
        std::vector<Form> W;
        W.push_back(with_data(G->range(0)));
        EXPECT_LT(graph_adjoint(*G, X, V, W), 1e-12) << "graph";
        // The matrices of its blocks hold what d reads of the values that the closure writes on the walls.
        std::vector<const Form*> at;
        for (const Form& f : X) at.push_back(&f);
        for (int j = 0; j < (open ? 5 : 2); ++j) {
            const OpPtr J = G->jacobian(at, j, Linearization::Piecewise);
            const Form v = test::random_form(G->domain(j));
            Form Jv = G->range(0)->zeros();
            J->apply(v, Jv);
            Mat A = J->assemble(MATAIJ);
            Form Av = G->range(0)->zeros();
            ASSERT_EQ(MatMult(A, v.global_vec(), Av.global_vec()), PETSC_SUCCESS);
            ASSERT_EQ(MatDestroy(&A), PETSC_SUCCESS);
            EXPECT_LT(test::diff_max(Av, Jv), 1e-12 * std::max<Real>(1, Jv.norm_max())) << "matrix in input " << j;
        }
    }
    // Closed walls only.
    const auto box = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, true}, m1, 1);
    const SpacePtr S0 = box->space(0, Orientation::Straight), S1 = box->space(1, Orientation::Straight);
    const auto wc = TriskWallClosure::create(S1);
    const Form QF = test::random_form(S1), B = with_data(S0);
    Form want = B.copy();
    wc->set_wall_bernoulli(QF, want);
    EXPECT_LT(full_diff(node_value(*wc->wall_bernoulli_node(), {&QF, &B}), want), 1e-13);
    const auto Nt = wc->circulation_tendency_node();
    const Form ut0 = test::random_form(S1);
    Form tend = ut0.copy();
    tend.set_boundary_values(wc->wall_circulation_tendency(want));
    EXPECT_LT(full_diff(node_value(*Nt, {&ut0, &want}), tend), 1e-12);
    check_data_node(*Nt, {&ut0, &want}, "closed tendency");
    EXPECT_THROW((void)wc->radiation_bernoulli_node(0, 1), TypeError);
}

TEST(TriskClosureNodes, OpenBoundaryNodesMatchTheClosure)
{
    // TriskOpenBoundary's nodes (straight_on_primal): set_open_pv() and
    // set_radiation_flux() as graph nodes, their values and derivatives.
    for (const auto& c : cases2()) {
        SCOPED_TRACE(c.label);
        const OpenSwe2 s(c);
        const Form F = with_data(s.T1), qin = with_data(s.T0), q = with_data(s.T0), B = test::random_form(s.S0);
        const auto Np = s.ob->open_pv_node();
        const Form yp = node_value(*Np, {&F, &qin, &q});
        Form want = q.copy();
        s.ob->set_open_pv(F, qin, want);
        EXPECT_LT(full_diff(yp, want), 1e-13) << "open PV";
        check_data_node(*Np, {&F, &qin, &q}, "open PV");
        const auto Nf = s.ob->radiation_flux_node(s.g, 0.8);
        const Form yf = node_value(*Nf, {&B, &yp, &F});
        want = F.copy();
        s.ob->set_radiation_flux(B, yp, s.g, 0.8, want);
        EXPECT_LT(full_diff(yf, want), 1e-13) << "radiation flux";
        check_data_node(*Nf, {&B, &yp, &F}, "radiation flux");
        const auto Ns = s.ob->slot_flux_node();
        std::vector<Form> fluxes;
        for (int k = 0; k < Ns->num_inputs(); ++k) fluxes.push_back(with_data(s.T1));
        std::vector<const Form*> flux_in;
        for (const Form& f : fluxes) flux_in.push_back(&f);
        check_data_node(*Ns, flux_in, "slot flux");
        // In a graph: the mass tendency -d F with the radiation slot fluxes, and Q(q) F with the open PV.
        const Expr eB = Expr::argument(s.S0, "B"), eq = Expr::argument(s.T0, "q"), eF = Expr::argument(s.T1, "F"),
                   ein = Expr::argument(s.T0, "q_in");
        const Expr eqd = (*Np)({eF, ein, eq});
        const Expr eFr = (*Nf)({eB, eqd, eF});
        const auto G = ComposedOperator::create({-(*s.dt1)(eFr), (*s.Q)(eqd, eFr)}, {eB, eq, eF, ein}, "open");
        std::vector<Form> X, V, W;
        for (const Form* f : {&B, &q, &F, &qin}) X.push_back(f->copy());
        for (int j = 0; j < 4; ++j) V.push_back(with_data(G->domain(j)));
        for (int j = 0; j < 2; ++j) W.push_back(with_data(G->range(j)));
        EXPECT_LT(graph_adjoint(*G, X, V, W), 1e-12) << "graph";
    }
}
