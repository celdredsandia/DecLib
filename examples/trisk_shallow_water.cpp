// The rotating shallow water equations with the TRiSK operators.
//
// Mass h (twisted 2-form), velocity u (straight 1-form):
//
//     h_t = -d~(r F),   u_t = -Q(q) F - r dB,   q = (d u + f) / (R h),
//
// with the mass flux F = MassFlux(h, u), the Bernoulli function
// B = (K + g h) / |c| (K the kinetic energy) and r the MassFluxRatio of
// the depth reconstruction (r = 1 for the centred rule). The energy
// E = sum (h/|c|) K + g/2 sum h^2/|c| is conserved by the semi-discrete
// equations for every depth reconstruction and every wall closure; RK4
// (in user code) keeps it to time-stepping error. Mass and total
// circulation are exact (the ratio is 1 on edges next to walls), except
// circulation under QWallRule::Plain; q = 1 (potential vorticity
// compatibility) is kept exactly with the centred depth.
//
// Walls: with GridMapping::straight_on_primal() the flux through the
// walls is zero natural data and Q takes a QWallRule (q's boundary data
// set once and held). With GridMapping::twisted_on_primal() the
// wall-crossing velocities are held at zero, TriskWallClosure writes the
// wall Bernoulli values B_w and evolves the wall circulation u_b (the
// velocity's natural data) by du_b/dt = -d_b B_w.
//
// Each run starts at rest with a Gaussian bump (geostrophic adjustment);
// the "q = 1" runs take the Coriolis parameter f = R h so that q starts at 1.
//
// The last runs let a column of fluid fall onto a layer a thousandth as deep,
// with and without bounds (EdgeBound) of the thickness and of the potential
// vorticity f / h, which is large in the layer. The step follows the condition
// of the bound, so that the layer stays nonnegative.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <declib/declib.hpp>

using namespace declib;

namespace {

struct Swe {
    std::shared_ptr<const DiscreteManifold> M;
    bool walls = false, mapping1 = false;
    SpacePtr S0, S1, S2, T1, T2;
    std::shared_ptr<const KineticEnergy> K;
    std::shared_ptr<const MassFlux> MF;
    std::shared_ptr<const TriskR> R;
    std::shared_ptr<const TriskQ> Q;
    std::shared_ptr<const TriskWallClosure> closure;
    OpPtr d0, d1, dt1;
    Form meas;
    MassFluxRatioOptions ratio;
    Real g = 10.0;
    Real qb = 1.0; // boundary q (straight_on_primal with walls), set from the initial state

    Swe(std::shared_ptr<const DiscreteManifold> m, bool w, QWallRule rule, DepthReconstruction rec)
        : M(std::move(m)), walls(w), S0(M->space(0, Orientation::Straight)), S1(M->space(1, Orientation::Straight)),
          S2(M->space(2, Orientation::Straight)), T1(M->space(1, Orientation::Twisted)),
          T2(M->space(2, Orientation::Twisted)), meas(trisk_cell_measures(T2))
    {
        mapping1 = M->mapping().host(Orientation::Twisted) == Complex::Primal;
        K = KineticEnergy::create(S1);
        MF = MassFlux::create(S1);
        R = TriskR::create(T2);
        TriskQOptions qo;
        qo.wall_rule = rule;
        Q = TriskQ::create(T1, qo);
        if (walls && mapping1) closure = TriskWallClosure::create(S1, MF->star());
        d0 = ExteriorDerivative::create(S0);
        d1 = ExteriorDerivative::create(S1);
        dt1 = ExteriorDerivative::create(T1);
        ratio.reconstruction = rec;
    }

    Form bernoulli(const Form& h, const Form& u) const
    {
        Form kg = (*K)(u);
        kg.axpy(g, h);
        Form B = S0->zeros();
        VecPointwiseDivide(B.global_vec(), kg.global_vec(), meas.global_vec());
        return B;
    }

    Real energy(const Form& h, const Form& u) const
    {
        Form depth = T2->zeros();
        VecPointwiseDivide(depth.global_vec(), h.global_vec(), meas.global_vec());
        PetscScalar ek, ep;
        VecDot(depth.global_vec(), (*K)(u).global_vec(), &ek);
        VecDot(depth.global_vec(), h.global_vec(), &ep);
        return PetscRealPart(ek) + 0.5 * g * PetscRealPart(ep);
    }

    Form pv(const Form& h, const Form& u, const Form& f) const
    {
        Form eta = (*d1)(u);
        eta.axpy(1, f);
        Form q = trisk_potential_vorticity(eta, h, *R);
        // straight_on_primal with walls: boundary q, one constant per wall loop.
        if (walls && !mapping1) {
            const Real b = qb;
            q.set_boundary_values(BoundaryRegion::all(), [b](auto, auto v) { v[0] = b; });
        }
        return q;
    }

    // Tendencies; u carries the wall circulation as natural data (twisted_on_primal with walls).
    void tendency(const Form& h, const Form& u, const Form& f, Form& ht, Form& ut, Form* ubt) const
    {
        const Form q = pv(h, u, f);
        const Form F = (*MF)(h, u);
        Form B = bernoulli(h, u);
        const Form QF = (*Q)(q, F);
        const auto r = MassFluxRatio::create(h, F, ratio);
        dt1->apply((*r)(F), ht);
        ht.scale(-1);
        if (closure) {
            closure->set_wall_bernoulli(QF, B);
            closure->wall_circulation_tendency(B, *ubt);
        }
        r->pairing_adjoint()->apply((*d0)(B), ut);
        ut.axpy(1, QF);
        ut.scale(-1);
    }
};

Real sum(const Form& f)
{
    PetscScalar s;
    VecSum(f.global_vec(), &s);
    return PetscRealPart(s);
}

Real max_abs(const Form& f)
{
    Real v;
    VecNorm(f.global_vec(), NORM_INFINITY, &v);
    return v;
}

// Runs 100 RK4 steps; returns false if a conserved quantity drifts.
bool run(const GridMapping& mapping, bool walls, QWallRule rule, DepthReconstruction rec, bool q_one,
         const std::string& label)
{
    const PetscInt N = 16;
    const stag::Boundary b = walls ? stag::Boundary::Ghosted : stag::Boundary::Periodic;
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {N, N}, .boundary = {b, b}, .stencil_width = 3});
    auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
    Swe s(DiscreteManifold::create(topo, geom, mapping), walls, rule, rec);

    Form h = s.T2->from_function([](auto x, auto v) {
        v[0] = 1 + 0.05 * std::exp(-((x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.6) * (x[1] - 0.6)) / 0.02);
    });
    Form u = s.S1->zeros();
    std::optional<Form> ub;
    if (s.closure) {
        ub = s.closure->wall_circulation_space()->zeros();
        u.set_boundary_values(*ub);
    }
    // Coriolis: constant 10, or R h so that q starts at 1.
    Form f = q_one ? (*s.R)(h) : s.S2->from_function([](auto, auto v) { v[0] = 10.0; });
    s.qb = q_one ? 1.0 : 10.0; // q at the walls, where h = 1

    auto circulation = [&](const Form& vel) { return sum((*s.d1)(vel)); };
    const Real e0 = s.energy(h, u), m0 = sum(h), c0 = circulation(u);
    const Real dt = 0.2 / N / std::sqrt(s.g);

    for (int n = 0; n < 100; ++n) {
        // Classical RK4 on (h, u, u_b).
        Form kh[4] = {s.T2->zeros(), s.T2->zeros(), s.T2->zeros(), s.T2->zeros()};
        Form ku[4] = {s.S1->zeros(), s.S1->zeros(), s.S1->zeros(), s.S1->zeros()};
        std::optional<Form> kb[4];
        const Real a[4] = {0, 0.5, 0.5, 1};
        for (int st = 0; st < 4; ++st) {
            Form hs = h.copy(), us = u.copy();
            std::optional<Form> bs;
            if (ub) bs = ub->copy();
            if (st > 0) {
                hs.axpy(a[st] * dt, kh[st - 1]);
                us.axpy(a[st] * dt, ku[st - 1]);
                if (ub) bs->axpy(a[st] * dt, *kb[st - 1]);
            }
            if (ub) {
                us.set_boundary_values(*bs);
                kb[st] = ub->space_ptr()->zeros();
            }
            s.tendency(hs, us, f, kh[st], ku[st], ub ? &*kb[st] : nullptr);
        }
        const Real w[4] = {1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6};
        for (int st = 0; st < 4; ++st) {
            h.axpy(w[st] * dt, kh[st]);
            u.axpy(w[st] * dt, ku[st]);
            if (ub) ub->axpy(w[st] * dt, *kb[st]);
        }
        if (ub) u.set_boundary_values(*ub);
    }

    const Real de = std::abs(s.energy(h, u) - e0) / e0;
    const Real dm = std::abs(sum(h) - m0) / m0;
    const Real dc = std::abs(circulation(u) - c0);
    Real dq = 0;
    if (q_one) {
        Form q = s.pv(h, u, f);
        VecShift(q.global_vec(), -1.0);
        dq = max_abs(q);
    }
    PetscPrintf(PETSC_COMM_WORLD, "%-44s energy %.1e  mass %.1e  circulation %.1e", label.c_str(), de, dm, dc);
    if (q_one) PetscPrintf(PETSC_COMM_WORLD, "  |q - 1| %.1e", dq);
    PetscPrintf(PETSC_COMM_WORLD, "\n");

    const bool centered = rec == DepthReconstruction::Centered;
    bool ok = de < 1e-6 && dm < 1e-13;
    // Kelvin: exact but with QWallRule::Plain (r = 1 on the edges next to walls).
    if (!walls || s.mapping1 || rule != QWallRule::Plain) ok = ok && dc < 1e-11;
    if (q_one && centered) ok = ok && dq < 1e-11;
    if (!ok) PetscPrintf(PETSC_COMM_WORLD, "  ^ a conserved quantity drifted\n");
    return ok;
}

// A column that falls onto a thin layer, SSP-RK3: the smallest depth, or a negative one as soon as there is, and
// whether the run reached its end. In fast rotation the fluid speeds up without limit unless the coefficients of Q
// are capped by the depth (depth_ratio).
struct ThinLayer {
    Real least;
    bool done;
};
ThinLayer thin_layer(bool bounded, const char* label, Real rotation = 2, Real depth_ratio = 0)
{
    const PetscInt N = 16;
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {N, N}, .stencil_width = 3});
    auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
    Swe s(DiscreteManifold::create(topo, geom, GridMapping::twisted_on_primal()), false, QWallRule::BoundaryData,
          DepthReconstruction::Weno);
    Form h = s.T2->from_function([](auto x, auto v) {
        const Real r2 = (x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5);
        v[0] = 1e-3 + 0.5 * std::max(0.0, 1 - r2 / 0.06);
    });
    Form u = s.S1->zeros(), F = s.T1->zeros();
    const Form f = s.S2->from_function([&](auto, auto v) { v[0] = rotation; });
    if (bounded) {
        s.ratio.bound = EdgeBound::Positive;
        TriskQOptions qo;
        qo.bound = EdgeBound::Local;
        qo.flux = &F; // whose signs give the upwind sides
        qo.depth_ratio = depth_ratio;
        qo.mass = &h;
        s.Q = TriskQ::create(s.T1, qo);
    }
    const Real e0 = s.energy(h, u), m0 = sum(h), end = 1.25 / std::sqrt(0.5 * s.g);
    Real t = 0, least = 1;
    int steps = 0;
    for (; t < end && least >= -1e-12 && N * max_abs(u) < 100; ++steps) {
        // kappa dt (volume out of a cell) <= its measure, with a margin of 2 for the later stages: at most four edges
        // with the volume flux |u_e|, kappa = 2. And the gravity waves.
        const Real dt = std::min({0.2 / N / std::sqrt(0.5 * s.g), 0.5 / (N * N * 2 * 4 * std::max(max_abs(u), 1e-12)), end - t});
        const Form h0 = h.copy(), u0 = u.copy();
        for (const auto& [a, b] : {std::pair{0.0, 1.0}, {0.75, 0.25}, {1.0 / 3, 2.0 / 3}}) {
            Form kh = s.T2->zeros(), ku = s.S1->zeros();
            VecCopy((*s.MF)(h, u).global_vec(), F.global_vec());
            s.tendency(h, u, f, kh, ku, nullptr);
            h.axpy(dt, kh);
            u.axpy(dt, ku);
            h.scale(b);
            h.axpy(a, h0);
            u.scale(b);
            u.axpy(a, u0);
        }
        Real low;
        VecMin(h.global_vec(), nullptr, &low);
        least = std::min(least, low * N * N);
        t += dt;
    }
    PetscPrintf(PETSC_COMM_WORLD, "%-44s energy %.1e  mass %.1e  smallest depth %.1e%s\n", label,
                std::abs(s.energy(h, u) - e0) / e0, std::abs(sum(h) - m0) / m0, least, t < end ? "  (stopped)" : "");
    return {least, t >= end};
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    bool ok = true;
    {
        const auto m2 = GridMapping::straight_on_primal();
        const auto m1 = GridMapping::twisted_on_primal();
        const auto bd = QWallRule::BoundaryData;
        const auto centered = DepthReconstruction::Centered;
        ok &= run(m2, false, bd, centered, false, "straight_on_primal periodic");
        ok &= run(m1, false, bd, centered, false, "twisted_on_primal periodic");
        ok &= run(m2, true, QWallRule::BoundaryData, centered, false, "straight_on_primal box, boundary-data");
        ok &= run(m2, true, QWallRule::LoopMean, centered, false, "straight_on_primal box, loop-mean");
        ok &= run(m2, true, QWallRule::Plain, centered, false, "straight_on_primal box, plain");
        ok &= run(m1, true, bd, centered, false, "twisted_on_primal box, wall closure");
        ok &= run(m2, true, bd, centered, true, "straight_on_primal box, q = 1");
        ok &= run(m1, true, bd, centered, true, "twisted_on_primal box, q = 1");
        ok &= run(m2, true, bd, DepthReconstruction::Upwind, false, "straight_on_primal box, upwind depth");
        ok &= run(m2, true, bd, DepthReconstruction::Weno, false, "straight_on_primal box, WENO5 depth");
        ok &= run(m1, true, bd, DepthReconstruction::Weno, false, "twisted_on_primal box, WENO5 depth");
        ok &= thin_layer(false, "thin layer, WENO5 depth without bounds").least < 0;
        ok &= thin_layer(true, "thin layer, bounds of h and q").least > -1e-12;
        ok &= !thin_layer(true, "thin layer, fast rotation, bounds", 10).done;
        ok &= thin_layer(true, "thin layer, fast rotation, bounds and cap", 10, 2).done;
    }
    PetscFinalize();
    return ok ? 0 : 1;
}
