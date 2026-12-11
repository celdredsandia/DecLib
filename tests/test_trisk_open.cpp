// TRiSK open boundaries under twisted_on_primal(): W and Q with open faces,
// the wall closure with open edges, the balance laws of the shallow water
// equations (mass, energy, total circulation change only by boundary
// fluxes; PV compatibility on every dual cell) and the radiation condition.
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
    EXPECT_THROW((void)TriskW::create(m2->space(1, Orientation::Twisted), TriskWeights::Metric, right), TypeError);
    TriskQOptions o;
    o.open = right;
    EXPECT_THROW((void)TriskQ::create(m2->space(1, Orientation::Twisted), o), TypeError);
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
