// Local bounds of densities: the volume form as the carrier of a mixing ratio
// (MixingRatio::volume()) and the neighbourhoods of the ratio bounds
// (RatioNeighbourhood). Every forward Euler step of a run keeps the density of
// a cell, relative to the transported volume, in the range of its neighbours
// at the stated time step, on pencil and block stencils, with walls and inflow
// data and on mapped grids; the same for a stored carrier; uniform densities
// are steady; a backward Euler step of any size makes no new extrema; without clipping the operator is the form's own reconstruction;
// and it is affine covariant and conservative. RatioBounds::SmoothExtrema:
// the range widened at resolved extrema only, which it does not clip.
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

namespace mp = test::mapped;
using Near = RatioNeighbourhood;
using St = ExtrusionStencil;

const Near all_near[] = {Near::Axis, Near::Star, Near::Block};

ExtrusionOptions options(St st, Reconstruction r, Near near, int velocity_order = 4,
                         RatioBounds bounds = RatioBounds::Local)
{
    ExtrusionOptions o;
    o.stencil = st;
    o.reconstruction = r;
    o.velocity_order = velocity_order;
    o.ratio_bounds = bounds;
    o.ratio_neighbourhood = near;
    return o;
}

struct Grid {
    std::string name;
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr XS, V;
    Form mu; // the cell volumes
};

FormFunction constant(Real c)
{
    return [c](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = c;
    };
}

Grid grid(std::string name, std::shared_ptr<const DiscreteManifold> M)
{
    const int n = M->dimension();
    const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
    return {std::move(name), M, XS, V, V->from_function(constant(1), FieldKind::Components)};
}

Grid box(int n, PetscInt N, bool periodic, int width)
{
    return grid(std::to_string(n) + "D " + (periodic ? "periodic" : "walls"),
                test::make_manifold(n, N, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, width));
}

// The mapped grids: the perturbed box, periodic, and the terrain-following one between two walls.
std::vector<Grid> mapped_grids(int n, PetscInt N, int width)
{
    std::vector<Grid> out;
    const mp::Perturbed P{n, Real(0.1)};
    out.push_back(grid(std::to_string(n) + "D perturbed",
                       mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
                           o.map = P.map();
                           o.jacobian = P.jacobian();
                       }, {N, N, N}, GridMapping::twisted_on_primal(), width)));
    if (n < 2) return out;
    const mp::Terrain T{n};
    std::array<bool, 3> per{true, true, true};
    per[static_cast<std::size_t>(n - 1)] = false;
    out.push_back(grid(std::to_string(n) + "D terrain",
                       mp::analytic_manifold(n, per, [&](auto& o) {
                           o.map = T.map();
                           o.jacobian = T.jacobian();
                       }, {N, N, N}, GridMapping::twisted_on_primal(), width)));
    return out;
}

bool has_walls(const Grid& g)
{
    for (int a = 0; a < g.M->dimension(); ++a) {
        DMBoundaryType bt[3];
        DMStagGetBoundaryTypes(g.V->dm(), &bt[0], &bt[1], &bt[2]);
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    }
    return false;
}

// Densities with values of size 0.1 to 3 and no smoothness at all, times the volumes. With walls the density
// `inflow` beyond them.
Form rough_density(const Grid& g, Real lo, Real hi, Real inflow)
{
    Form a = test::random_form(g.V);
    a.scale((hi - lo) / 2);
    VecShift(a.global_vec(), (hi + lo) / 2);
    VecPointwiseMult(a.global_vec(), a.global_vec(), g.mu.global_vec());
    if (has_walls(g)) a.set_exterior_values(constant(inflow), FieldKind::Components);
    return a;
}

// Fluxes of both signs, compressive and expansive, scaled to the grid's faces.
Form rough_flux(const Grid& g)
{
    const int n = g.M->dimension();
    Form X = test::from_components(g.XS, test::flux_of([n](std::span<const Real> x, Real* v) {
                                       v[0] = 0.4 + std::sin(2 * test::pi * x[0]);
                                       if (n > 1) v[1] = 0.3 + std::cos(2 * test::pi * (x[0] + x[1]));
                                       if (n > 2) v[2] = 0.7 * std::sin(2 * test::pi * (x[1] - x[2]));
                                   }, n), {2});
    Form noise = test::random_form(g.XS);
    VecPointwiseMult(noise.global_vec(), noise.global_vec(), X.global_vec());
    X.axpy(0.5, noise);
    return X;
}

// The smallest and largest value of q over the neighbourhood of every cell (one value per cell, the cells of the
// grid in each direction), `beyond` in the cells outside the domain. With `widening` = r > 0 the range that
// RatioBounds::SmoothExtrema states: widened by the largest amount over the axes, from the five cells of each.
void neighbour_range(const Grid& g, const Form& q, bool corners, Real beyond, Form& lo, Form& hi, Real widening = 0)
{
    const int n = g.M->dimension();
    const DM dm = g.V->dm();
    Vec loc;
    DMGetLocalVector(dm, &loc);
    DMGlobalToLocal(dm, q.global_vec(), INSERT_VALUES, loc);
    PetscInt gx[3] = {0, 0, 0}, gm[3] = {1, 1, 1}, x[3] = {0, 0, 0}, m[3] = {1, 1, 1}, N[3] = {1, 1, 1}, r0, r1;
    DMStagGetGhostCorners(dm, &gx[0], &gx[1], &gx[2], &gm[0], &gm[1], &gm[2]);
    DMStagGetCorners(dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], nullptr, nullptr, nullptr);
    DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]);
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]);
    for (int a = n; a < 3; ++a) gx[a] = x[a] = 0, gm[a] = m[a] = N[a] = 1;
    const PetscScalar* p;
    PetscScalar *l, *h;
    VecGetOwnershipRange(q.global_vec(), &r0, &r1);
    ASSERT_EQ(r1 - r0, m[0] * m[1] * m[2]) << "one value per cell";
    VecGetArrayRead(loc, &p);
    VecGetArray(lo.global_vec(), &l);
    VecGetArray(hi.global_vec(), &h);
    PetscInt at = 0;
    const auto value = [&](const PetscInt* c) {
        for (int a = 0; a < n; ++a)
            if (bt[a] != DM_BOUNDARY_PERIODIC && (c[a] < 0 || c[a] >= N[a])) return beyond;
        return PetscRealPart(p[((c[2] - gx[2]) * gm[1] + c[1] - gx[1]) * gm[0] + c[0] - gx[0]]);
    };
    for (PetscInt k = x[2]; k < x[2] + m[2]; ++k)
        for (PetscInt j = x[1]; j < x[1] + m[1]; ++j)
            for (PetscInt i = x[0]; i < x[0] + m[0]; ++i, ++at) {
                l[at] = std::numeric_limits<Real>::infinity();
                h[at] = -l[at];
                for (int dk = n > 2 ? -1 : 0; dk <= (n > 2 ? 1 : 0); ++dk)
                    for (int dj = n > 1 ? -1 : 0; dj <= (n > 1 ? 1 : 0); ++dj)
                        for (int di = -1; di <= 1; ++di) {
                            if (!corners && std::abs(di) + std::abs(dj) + std::abs(dk) > 1) continue;
                            const PetscInt c[3] = {i + di, j + dj, k + dk};
                            const Real v = value(c);
                            l[at] = std::min(PetscRealPart(l[at]), v);
                            h[at] = std::max(PetscRealPart(h[at]), v);
                        }
                Real down = 0, up = 0;
                for (int a = 0; a < n && widening > 0; ++a) {
                    Real v[5], rise = 0, fall = 0;
                    for (int e = 0; e < 5; ++e) {
                        PetscInt c[3] = {i, j, k};
                        c[a] += e - 2;
                        v[e] = value(c);
                        if (e > 0) {
                            rise = std::max(rise, v[e] - v[e - 1]);
                            fall = std::max(fall, v[e - 1] - v[e]);
                        }
                    }
                    const Real d[3] = {v[0] - 2 * v[1] + v[2], v[1] - 2 * v[2] + v[3], v[2] - 2 * v[3] + v[4]};
                    const Real mn = std::min({d[0], d[1], d[2]}), mx = std::max({d[0], d[1], d[2]});
                    down = std::max(down, widening * std::min(2 * mn - mx, std::min(rise, fall)));
                    up = std::max(up, widening * std::min(mn - 2 * mx, std::min(rise, fall)));
                }
                l[at] -= down;
                h[at] += up;
            }
    VecRestoreArray(hi.global_vec(), &h);
    VecRestoreArray(lo.global_vec(), &l);
    VecRestoreArrayRead(loc, &p);
    DMRestoreLocalVector(dm, &loc);
}

// The largest dt with dt sum_{f out} F_f <= m_c in every cell, for the flux F and the contents m: Courant number 1.
Real courant_step(const Grid& g, const Form& F, const Form& m)
{
    Mat D = ExteriorDerivative::create(F.space_ptr())->assemble(MATAIJ);
    MatDiagonalScale(D, nullptr, F.global_vec());
    PetscInt r0, r1;
    MatGetOwnershipRange(D, &r0, &r1);
    const PetscScalar* v;
    VecGetArrayRead(m.global_vec(), &v);
    Real dt = std::numeric_limits<Real>::infinity();
    for (PetscInt r = r0; r < r1; ++r) {
        PetscInt nc;
        const PetscScalar* a;
        MatGetRow(D, r, &nc, nullptr, &a);
        Real out = 0;
        for (PetscInt c = 0; c < nc; ++c) out += std::max<Real>(0, PetscRealPart(a[c]));
        if (out > 0) dt = std::min(dt, PetscRealPart(v[r - r0]) / out);
        MatRestoreRow(D, r, &nc, nullptr, &a);
    }
    VecRestoreArrayRead(m.global_vec(), &v);
    MatDestroy(&D);
    MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPIU_REAL, MPI_MIN, PETSC_COMM_WORLD);
    return dt;
}

Form over(const Form& a, const Form& b)
{
    Form q = a.copy();
    VecPointwiseDivide(q.global_vec(), a.global_vec(), b.global_vec());
    return q;
}

// a - dt d f.
Form euler(const Form& a, const Form& f, Real dt)
{
    Form out = a.copy();
    out.axpy(-dt, (*ExteriorDerivative::create(f.space_ptr()))(f));
    return out;
}

// The largest violation of the neighbours' range over the forward Euler steps of `steps` SSPRK3 steps of
// d_t alpha + d i_X alpha = 0, for the ratio of alpha to its carrier (the volume, or the density rho moved with
// it), at Courant number `courant` (relative to the largest one, computed per step from the carrier's flux).
// `reference`: a ratio reference, or with the volume an offset one (its ratio smooth), whose bounds are those of the
// full ratio.
Real violation(const Grid& g, const std::shared_ptr<const ExtrusionScheme>& scheme, const Form& X, Form alpha,
               bool stored, bool limited, int steps, Real courant, Real inflow, bool reference = false,
               bool strict = false)
{
    // The range of RatioBounds::SmoothExtrema is the widened one, unless the strict one is asked for.
    const Real widening = scheme->options().ratio_bounds == RatioBounds::SmoothExtrema && !strict
                              ? scheme->options().ratio_relaxation
                              : 0;
    const bool corners = scheme->options().ratio_neighbourhood == Near::Block;
    const Form one = g.mu.copy();
    Form unit = g.mu.copy();
    if (has_walls(g)) unit.set_exterior_values(constant(1), FieldKind::Components);
    Form rho = stored ? rough_density(g, 0.2, 2, 1) : unit.copy();
    // The stages: held by the operator.
    Form ca = alpha.copy(), cr = rho.copy();
    const auto plain = InteriorProduct::create(g.XS, g.V, scheme);
    Form ref = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 1.5 + std::sin(2 * test::pi * x[0]);
    });
    if (has_walls(g)) ref.set_exterior_values(constant(1.5), FieldKind::Components);
    const auto ip = !limited    ? plain
                    : reference && !stored
                        ? InteriorProduct::create(g.XS, g.V, scheme, MixingRatio::volume(), ReferenceState{&ref})
                    : reference ? InteriorProduct::create(g.XS, g.V, scheme, MixingRatio{&cr, -1e300, 1e300},
                                                          ReferenceState{&ref, ReferenceFace::Centered, &unit})
                                : InteriorProduct::create(g.XS, g.V, scheme,
                                                          stored ? MixingRatio{&cr} : MixingRatio::volume());
    // The flux of the volume.
    auto up = scheme->options();
    up.reconstruction = Reconstruction::Upwind;
    up.stencil = St::Pencil;
    up.geometric_carrier = true;
    const Form vol = (*InteriorProduct::create(g.XS, g.V, ExtrusionScheme::create(up)))(X, unit);
    Real worst = 0;
    Form lo = g.V->zeros(), hi = g.V->zeros();
    Real dt = 0;
    auto stage = [&]() {
        const Form fa = (*ip)(X, ca), fr = stored ? (*plain)(X, cr) : vol.copy();
        // (1 + c) kappa C <= 1 with the outflow of the volume.
        if (dt == 0) dt = courant * courant_step(g, vol, one);
        neighbour_range(g, over(ca, cr), corners, inflow, lo, hi, widening);
        // The carrier: rho, or the volume, which a run moves from the grid's volumes in every stage.
        const Form a1 = euler(ca, fa, dt), r1 = euler(stored ? cr : one, fr, dt);
        const Form q = over(a1, r1);
        Form d = q.copy();
        d.axpy(-1, hi);
        Real m;
        VecMax(d.global_vec(), nullptr, &m);
        worst = std::max(worst, m);
        d = lo.copy();
        d.axpy(-1, q);
        VecMax(d.global_vec(), nullptr, &m);
        worst = std::max(worst, m);
        VecCopy(a1.global_vec(), ca.global_vec());
        if (stored) VecCopy(r1.global_vec(), cr.global_vec());
    };
    auto combine = [&](Real w) {
        ca.scale(w).axpy(1 - w, alpha);
        if (stored) cr.scale(w).axpy(1 - w, rho);
    };
    for (int s = 0; s < steps; ++s) {
        stage();
        stage();
        combine(0.25);
        stage();
        combine(Real(2) / 3);
        VecCopy(ca.global_vec(), alpha.global_vec());
        VecCopy(cr.global_vec(), rho.global_vec());
    }
    return worst;
}

// A discretely divergence-free flux: d of a twisted (n-2)-form that vanishes at walls normal to the last axis
// (a constant in 1D).
Form free_flux(const Grid& g)
{
    const int n = g.M->dimension();
    if (n == 1) {
        Form F = g.XS->zeros();
        F.fill(0.7);
        return F;
    }
    const auto Psi = g.M->space(n - 2, Orientation::Twisted);
    return (*ExteriorDerivative::create(Psi))(test::random_form(Psi));
}

} // namespace

TEST(VolumeCarrier, NamesAndOptions)
{
    const auto g = box(2, 8, true, 3);
    auto name = [&](Near near, RatioBounds rb = RatioBounds::Local) {
        return ExtrusionScheme::create(options(St::Pencil, Reconstruction::WENO5, near, 2, rb))->name();
    };
    EXPECT_EQ(name(Near::Star).find("ratio"), std::string::npos); // the default is not named
    EXPECT_NE(name(Near::Axis).find("-ratio-axis"), std::string::npos);
    EXPECT_NE(name(Near::Block).find("-ratio-block"), std::string::npos);
    EXPECT_NE(name(Near::Block, RatioBounds::SmoothExtrema).find("-ratio-smooth-ratio-block"), std::string::npos);
    EXPECT_EQ(ExtrusionOptions{}.ratio_neighbourhood, Near::Star);
    EXPECT_EQ(EdgeBoundOptions{}.neighbourhood, Near::Star);
    EXPECT_EQ(RatioLimitedFluxOptions{}.neighbourhood, Near::Star);
    EXPECT_EQ(LimitedFluxOptions{}.neighbourhood, Near::Star);
    // The widening reads two cells beyond those of the face.
    EXPECT_EQ(ExtrusionScheme::create(options(St::Pencil, Reconstruction::WENO3, Near::Axis, 2))->stencil_width(), 2);
    EXPECT_EQ(ExtrusionScheme::create(options(St::Pencil, Reconstruction::WENO3, Near::Axis, 2,
                                              RatioBounds::SmoothExtrema))->stencil_width(), 3);
    const auto sc = ExtrusionScheme::weno(5);
    const auto ip = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(0, 2));
    EXPECT_NE(ip->name().find("volume carrier"), std::string::npos) << ip->name();
    EXPECT_TRUE(ip->mixing_ratio().volume_form);
    EXPECT_EQ(ip->mixing_ratio().carrier, nullptr);
    EXPECT_EQ(ip->mixing_ratio().lower, 0);
    EXPECT_EQ(ip->mixing_ratio().upper, 2);
    EXPECT_TRUE(MixingRatio::volume().active());
    EXPECT_FALSE(MixingRatio{}.active());
    LieOptions lo;
    lo.mixing_ratio = MixingRatio::volume();
    const Form X = test::random_form(g.XS), a = test::random_form(g.V);
    const auto L = LieDerivative::create(X, g.V, sc, lo);
    EXPECT_NE(L->name().find("volume carrier"), std::string::npos) << L->name();
    const auto I = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume());
    const Form want = (*ExteriorDerivative::create(I->range()))((*I)(X, a));
    EXPECT_LT(test::diff_max((*L)(a), want), 1e-12 * want.norm_max());
}

TEST(VolumeCarrier, Refusals)
{
    const auto g = box(2, 8, true, 3);
    const auto sc = ExtrusionScheme::weno(5);
    const auto vol = MixingRatio::volume();
    const Form rho = rough_density(g, 1, 2, 1);
    // Twisted densities only, an upwind-biased scheme, one carrier, an offset reference with the volume form.
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.M->space(1, Orientation::Straight), sc, vol), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.M->space(2, Orientation::Straight), sc, vol), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, ExtrusionScheme::centered(), vol), TypeError);
    MixingRatio both = vol;
    both.carrier = &rho;
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, sc, both), TypeError);
    const ReferenceState offset{&rho}, ratio{&rho, ReferenceFace::Centered, &rho};
    EXPECT_NO_THROW((void)InteriorProduct::create(g.XS, g.V, sc, vol, offset));
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, sc, vol, ratio), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, sc, both, offset), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, ExtrusionScheme::centered(), vol, offset), TypeError);
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(2, 1), offset), std::exception);
    EXPECT_THROW((void)InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(2, 1)), std::exception);
    LieOptions lo;
    lo.mixing_ratio = both;
    const Form X = test::random_form(g.XS);
    EXPECT_THROW((void)LieDerivative::create(X, g.V, sc, lo), TypeError);
    lo.mixing_ratio = vol;
    lo.reference = ratio;
    EXPECT_THROW((void)LieDerivative::create(X, g.V, sc, lo), TypeError);
    lo.reference = offset;
    EXPECT_NO_THROW((void)LieDerivative::create(X, g.V, sc, lo));
    // No argument for a carrier that is not stored.
    const auto ip = InteriorProduct::create(g.XS, g.V, sc, vol);
    const Expr eX = Expr::argument(g.XS, "X"), ea = Expr::argument(g.V, "alpha"), er = Expr::argument(g.V, "rho");
    EXPECT_THROW((void)ip->with_carrier(eX, ea, er), std::exception);
    // Cut cells at walls (cells of the dual complex) need the velocity as a flux.
    const auto M = test::make_manifold(2, 8, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    EXPECT_NO_THROW((void)InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted), sc,
                                                  vol));
    EXPECT_THROW((void)InteriorProduct::create(M->space(0, Orientation::Straight, Bundle::tangent(2)),
                                               M->space(2, Orientation::Twisted), sc, vol),
                 TypeError);
}

TEST(VolumeCarrier, DensitiesStayInTheRangeOfTheirNeighbours)
{
    // Rough densities and fluxes at the largest time step of the bound, (1 + c) C = 1 (c = 1), on every stencil and
    // neighbourhood. The unlimited schemes leave the range.
    struct Case {
        St stencil;
        Reconstruction r;
    };
    const Case cases[] = {{St::Pencil, Reconstruction::WENO5}, {St::Pencil, Reconstruction::PPM},
                          {St::Pencil, Reconstruction::Upwind}, {St::Block, Reconstruction::WENO5},
                          {St::Directional, Reconstruction::WENO3}, {St::Sector, Reconstruction::WENO3}};
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto g = box(n, n == 1 ? 40 : n == 2 ? 16 : 10, periodic, n == 3 ? 4 : 5);
            const Form X = rough_flux(g);
            const Form a = rough_density(g, 0.1, 3, 5);
            for (const auto& c : cases) {
                if (c.stencil != St::Pencil && n == 1) continue;
                if ((c.stencil == St::Directional || c.stencil == St::Sector) && n == 3) continue;
                for (Near near : all_near)
                    for (int vo : {2, 4}) {
                        // (Upwind above order 2: TheUpwindProductCorrectionKeepsTheBounds.)
                        const bool upwind = c.r == Reconstruction::Upwind;
                        if (upwind ? vo != 2 : vo == 2 && n != 2) continue;
                        const auto sc = ExtrusionScheme::create(options(c.stencil, c.r, near, vo));
                        const std::string what = g.name + " " + sc->name();
                        EXPECT_LT(violation(g, sc, X, a.copy(), false, true, 3, 0.5, 5), 1e-13) << what;
                        if (c.r == Reconstruction::WENO5 && near == Near::Block)
                            EXPECT_GT(violation(g, sc, X, a.copy(), false, false, 3, 0.5, 5), 1e-3) << what;
                    }
            }
        }
}

TEST(VolumeCarrier, StoredCarriersKeepTheBoundsOfEveryNeighbourhood)
{
    // The same for alpha carried by a stored density with its face bound, at (1 + c) kappa C = 1 with kappa = 2;
    // also with a ratio reference, whose limiter bounds the full ratio.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto g = box(n, n == 1 ? 40 : n == 2 ? 16 : 10, periodic, n == 3 ? 4 : 5);
            const Form X = rough_flux(g);
            for (St st : {St::Pencil, St::Block})
                for (Near near : all_near) {
                    if (n == 1 && st == St::Block) continue;
                    auto o = options(st, Reconstruction::WENO5, near);
                    o.bound = FaceBound::Positive;
                    const auto sc = ExtrusionScheme::create(o);
                    // alpha = q rho is not needed: any alpha over a carrier in [0.2, 2] (1 beyond the walls).
                    const Form a = rough_density(g, 0.1, 3, 5);
                    EXPECT_LT(violation(g, sc, X, a.copy(), true, true, 2, 0.25, 5), 1e-12) << g.name << " " << sc->name();
                    if (n < 3)
                        EXPECT_LT(violation(g, sc, X, a.copy(), true, true, 2, 0.25, 5, true), 1e-12)
                            << g.name << " " << sc->name() << ", ratio reference";
                }
        }
}

TEST(VolumeCarrier, TheUpwindProductCorrectionKeepsTheBounds)
{
    // The upwind reconstruction above velocity order 2: its product correction alone leaves the range. With the
    // volume and with a stored density as the carrier, with walls and on mapped grids.
    for (St st : {St::Pencil, St::Block})
        for (Near near : all_near)
            for (int vo : {4, 6}) {
                auto o = options(st, Reconstruction::Upwind, near, vo);
                const auto sc = ExtrusionScheme::create(o);
                o.bound = FaceBound::Positive;
                const auto positive = ExtrusionScheme::create(o);
                std::vector<Grid> grids;
                for (bool periodic : {true, false}) grids.push_back(box(2, 16, periodic, 5));
                if (st == St::Pencil && vo == 4) {
                    grids.push_back(box(3, 8, true, 4));
                    for (auto& g : mapped_grids(2, 16, 5)) grids.push_back(std::move(g));
                }
                for (const Grid& g : grids) {
                    // Cells at 0.1 or 3, at random.
                    const Form X = rough_flux(g);
                    Form a = over(rough_density(g, -1, 1, 0), g.mu);
                    PetscInt size;
                    PetscScalar* v;
                    VecGetLocalSize(a.global_vec(), &size);
                    VecGetArray(a.global_vec(), &v);
                    for (PetscInt i = 0; i < size; ++i) v[i] = PetscRealPart(v[i]) > 0 ? 3 : 0.1;
                    VecRestoreArray(a.global_vec(), &v);
                    VecPointwiseMult(a.global_vec(), a.global_vec(), g.mu.global_vec());
                    if (has_walls(g)) a.set_exterior_values(constant(5), FieldKind::Components);
                    const std::string what = g.name + " " + sc->name();
                    EXPECT_LT(violation(g, sc, X, a.copy(), false, true, 2, 0.5, 5), 1e-13) << what;
                    EXPECT_GT(violation(g, sc, X, a.copy(), false, false, 2, 0.5, 5), 1e-3) << what;
                    if (g.name.find("terrain") != std::string::npos || g.name.find("perturbed") != std::string::npos) continue;
                    EXPECT_LT(violation(g, positive, X, a.copy(), true, true, 2, 0.25, 5), 1e-12) << what << ", stored carrier";
                }
            }
}

TEST(VolumeCarrier, BackwardEulerStepsMakeNoNewExtrema)
{
    // A converged backward Euler step under a divergence-free flux: a cell that is the largest or the smallest of
    // its neighbourhood after the step lies below or above its value before it, for every size of the step (here
    // 2 and 6 times the content of a cell through it), so that the global range is kept.
    for (int n = 1; n <= 2; ++n) {
        const auto g = box(n, n == 1 ? 32 : 12, true, 4);
        const Form X = free_flux(g), a = rough_density(g, 0.1, 3, 5), q0 = over(a, g.mu);
        const Real unit = courant_step(g, X, g.mu);
        // By how much an extremum of the step's result lies beyond the cell's old value.
        const auto beyond = [&](Near near, bool limited, Real courant) {
            const auto sc = ExtrusionScheme::create(options(St::Pencil, Reconstruction::WENO5, near, 2));
            LieOptions lo;
            if (limited) lo.mixing_ratio = MixingRatio::volume();
            const auto L = LieDerivative::create(X, g.V, sc, lo);
            // b + dt L b = a, by steps of a pseudo-time that are small enough for the bounds.
            Form b = a.copy(), r = g.V->zeros();
            Real residual = 1;
            for (int it = 0; it < 8000 && residual > 1e-13; ++it) {
                L->apply(b, r);
                r.scale(-courant * unit).axpy(1, a).axpy(-1, b);
                residual = r.norm_max() / a.norm_max();
                b.axpy(1 / (1 + 2 * courant), r);
            }
            EXPECT_LE(residual, 1e-13);
            const Form q1 = over(b, g.mu);
            Form lo1 = g.V->zeros(), hi1 = g.V->zeros();
            neighbour_range(g, q1, near == Near::Block, 0, lo1, hi1);
            PetscInt size;
            VecGetLocalSize(q1.global_vec(), &size);
            const PetscScalar *before, *after, *l, *h;
            VecGetArrayRead(q0.global_vec(), &before);
            VecGetArrayRead(q1.global_vec(), &after);
            VecGetArrayRead(lo1.global_vec(), &l);
            VecGetArrayRead(hi1.global_vec(), &h);
            Real worst = 0;
            for (PetscInt i = 0; i < size; ++i) {
                if (after[i] == h[i]) worst = std::max(worst, PetscRealPart(after[i] - before[i]));
                if (after[i] == l[i]) worst = std::max(worst, PetscRealPart(before[i] - after[i]));
            }
            VecRestoreArrayRead(hi1.global_vec(), &h);
            VecRestoreArrayRead(lo1.global_vec(), &l);
            VecRestoreArrayRead(q1.global_vec(), &after);
            VecRestoreArrayRead(q0.global_vec(), &before);
            MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
            return worst;
        };
        for (Real courant : {2, 6}) {
            const std::string what = g.name + ", Courant number " + std::to_string(courant);
            for (Near near : all_near) EXPECT_LT(beyond(near, true, courant), 1e-11) << what;
            EXPECT_GT(beyond(Near::Star, false, courant), 1e-3) << what << ": WENO5 without a limiter";
        }
    }
}

TEST(VolumeCarrier, SmoothExtremaKeepTheWidenedRange)
{
    // RatioBounds::SmoothExtrema at the largest time step: the range of the neighbours, widened where the density has
    // a resolved extremum along an axis. Waves with noise and jumps, so that some cells widen and others do not; the
    // strict range is left there.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto g = box(n, n == 1 ? 40 : n == 2 ? 20 : 12, periodic, n == 3 ? 4 : 5);
            const Form X = rough_flux(g);
            Form a = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 2;
                for (const Real y : x) v[0] += 0.5 * std::sin(4 * test::pi * y) + (y > 0.7 ? 0.3 : 0);
            });
            Form noise = test::random_form(g.V);
            VecPointwiseMult(noise.global_vec(), noise.global_vec(), g.mu.global_vec());
            a.axpy(0.02, noise);
            if (!periodic) a.set_exterior_values(constant(2), FieldKind::Components);
            for (bool stored : {false, true})
                for (St st : {St::Pencil, St::Block})
                    for (Near near : all_near) {
                        if (n == 1 && st == St::Block) continue;
                        auto o = options(st, st == St::Pencil && near == Near::Star ? Reconstruction::WENO3
                                                                                    : Reconstruction::WENO5,
                                         near, 4, RatioBounds::SmoothExtrema);
                        if (stored) o.bound = FaceBound::Positive;
                        const auto sc = ExtrusionScheme::create(o);
                        const std::string what = g.name + " " + sc->name() + (stored ? ", stored" : "");
                        const Real courant = stored ? 0.25 : 0.5;
                        EXPECT_LT(violation(g, sc, X, a.copy(), stored, true, 3, courant, 2), 1e-12) << what;
                        if (n > 1 && !stored && st == St::Pencil && near == Near::Block)
                            EXPECT_GT(violation(g, sc, X, a.copy(), false, true, 3, courant, 2, false, true), 1e-5)
                                << what << ": nothing widened";
                    }
        }
}

TEST(VolumeCarrier, SmoothExtremaAreStrictOnMonotoneData)
{
    // Fronts that are monotone over the five cells of every bound, sharp and smeared, between long plateaus, in a
    // constant velocity: no cell leaves the range of its neighbours, and no new extremum appears, for as many steps
    // as the fronts stay apart.
    const auto g = box(1, 120, true, 4);
    Form X = g.XS->zeros();
    X.fill(1);
    for (Reconstruction r : {Reconstruction::WENO5, Reconstruction::PPM, Reconstruction::Limited})
        for (Real width : {0.0, 0.004, 0.02}) {
            Form a = test::from_components(g.V, [width](std::span<const Real> x, std::span<Scalar> v) {
                const auto front = [width](Real s) {
                    return width > 0 ? 0.5 * (1 + std::tanh(s / width)) : s > 0 ? Real(1) : Real(0);
                };
                v[0] = 0.5 + front(x[0] - 0.25) - front(x[0] - 0.75);
            });
            // The plateaus exactly flat.
            PetscScalar* p;
            PetscInt m;
            VecGetLocalSize(a.global_vec(), &m);
            VecGetArray(a.global_vec(), &p);
            const Real h = Real(1) / 120;
            for (PetscInt i = 0; i < m; ++i) p[i] = h * std::round(PetscRealPart(p[i]) / h * 1e6) / 1e6;
            VecRestoreArray(a.global_vec(), &p);
            const auto sc = ExtrusionScheme::create(options(St::Pencil, r, Near::Axis, 2, RatioBounds::SmoothExtrema));
            EXPECT_LT(violation(g, sc, X, a.copy(), false, true, 20, 0.4, 0, false, true), 1e-13)
                << sc->name() << ", front of width " << width;
        }
}

TEST(VolumeCarrier, SmoothExtremaAreNotClippedWhereTheGridResolvesThem)
{
    // Waves with 16 cells per wavelength or more: with RatioBounds::SmoothExtrema the scheme's own reconstruction to
    // round-off, extrema included, where RatioBounds::Local clips them; on pencils and blocks, for the volume form and
    // a stored carrier, and with walls (their inflow data continue the wave: every cell has its five).
    const auto wave = [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 2;
        for (std::size_t q = 0; q < x.size(); ++q) v[0] += 0.4 * std::sin(2 * test::pi * (x[q] + 0.13 * Real(q + 1)));
    };
    for (int n = 1; n <= 3; ++n) {
        const auto g = box(n, n == 3 ? 16 : 24, true, 4);
        const Form X = rough_flux(g), a = test::from_components(g.V, wave, {4});
        const Form rho = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 1 + 0.1 * std::cos(2 * test::pi * x[0]);
        });
        const auto free = [](const Form* c) {
            constexpr Real inf = std::numeric_limits<Real>::infinity();
            return c ? MixingRatio{c, -inf, inf} : MixingRatio::volume();
        };
        for (const Form* c : {static_cast<const Form*>(nullptr), &rho})
            for (St st : {St::Pencil, St::Block}) {
                if (n == 1 && st == St::Block) continue;
                const auto apply = [&](RatioBounds rb) {
                    const auto sc = ExtrusionScheme::create(options(st, Reconstruction::WENO5, Near::Axis, 2, rb));
                    return (*InteriorProduct::create(g.XS, g.V, sc, free(c)))(X, a);
                };
                const Form want = apply(RatioBounds::Global);
                const std::string what = g.name + (st == St::Block ? " block" : " pencil") + (c ? ", stored" : "");
                EXPECT_LT(test::diff_max(apply(RatioBounds::SmoothExtrema), want), 1e-13 * want.norm_max()) << what;
                EXPECT_GT(test::diff_max(apply(RatioBounds::Local), want), 1e-4 * want.norm_max()) << what;
            }
    }
}

TEST(VolumeCarrier, SmoothExtremaJacobiansAssembleWithTheirWholeStencil)
{
    // The widening reads cells that a WENO3 reconstruction does not: the assembled derivative of the active branch
    // against its action.
    for (int n = 1; n <= 2; ++n) {
        const auto g = box(n, n == 1 ? 24 : 12, true, 3);
        const Form X = rough_flux(g);
        Form a = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 2;
            for (const Real y : x) v[0] += 0.5 * std::sin(2 * test::pi * (y + 0.07));
        });
        for (RatioBounds rb : {RatioBounds::Relaxed, RatioBounds::SmoothExtrema}) {
            auto o = options(St::Pencil, Reconstruction::WENO, Near::Star, 2, rb);
            o.recon.order = 3;
            o.recon.epsilon_scale = EpsilonScale::Fixed;
            o.recon.fixed_epsilon = 1e-2;
            o.ratio_relaxation = 0.05; // little: the bounds clip, and read the widening
            const auto ip = InteriorProduct::create(g.XS, g.V, ExtrusionScheme::create(o), MixingRatio::volume());
            const OpPtr J = ip->piecewise_jacobian_right(X, a);
            const Form v = test::random_form(g.V);
            const Form want = (*J)(v);
            Mat A = J->assemble(MATAIJ);
            Form got = ip->range()->zeros();
            MatMult(A, v.global_vec(), got.global_vec());
            MatDestroy(&A);
            EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << ip->name();
        }
    }
}

TEST(VolumeCarrier, MappedGridsKeepTheBounds)
{
    // Physical densities on the perturbed and on the terrain-following grid; a uniform density under a
    // divergence-free flux is steady.
    for (int n = 1; n <= 3; ++n)
        for (const auto& g : mapped_grids(n, n == 1 ? 24 : n == 2 ? 12 : 10, n == 3 ? 4 : 5)) {
            const Form X = rough_flux(g), F = free_flux(g);
            const Form a = rough_density(g, 0.1, 3, 5);
            Form u = g.mu.copy();
            u.scale(1.7);
            if (has_walls(g)) u.set_exterior_values(constant(1.7), FieldKind::Components);
            for (St st : {St::Pencil, St::Block})
                for (Near near : all_near) {
                    if (n == 1 && st == St::Block) continue;
                    const auto sc = ExtrusionScheme::create(options(
                        st, Reconstruction::WENO5, near, 4,
                        near == Near::Star ? RatioBounds::SmoothExtrema : RatioBounds::Local));
                    const std::string what = g.name + " " + sc->name();
                    EXPECT_LT(violation(g, sc, X, a.copy(), false, true, 2, 0.5, 5), 1e-12) << what;
                    const auto ip = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume());
                    const Form f = (*ip)(F, u);
                    EXPECT_LT((*ExteriorDerivative::create(ip->range()))(f).norm_max(), 1e-12 * f.norm_max()) << what;
                }
        }
}

TEST(VolumeCarrier, AffineCovarianceAndConservation)
{
    // The bounds are those of the density up to scale and shift: for a rule that has no scale of its own,
    // i_X (s alpha + c mu) = s i_X alpha + c i_X mu, with i_X mu the flux itself; and the total is kept.
    for (int n = 1; n <= 3; ++n) {
        const auto g = box(n, n == 1 ? 40 : n == 2 ? 16 : 10, true, 4);
        const Form X = rough_flux(g), a = rough_density(g, 0.1, 3, 5);
        Form b = a.copy();
        b.scale(-2.5).axpy(0.7, g.mu);
        for (Near near : all_near)
            for (RatioBounds rb : {RatioBounds::Local, RatioBounds::Relaxed, RatioBounds::SmoothExtrema})
                for (St st : {St::Pencil, St::Block}) {
                    if (n == 1 && st == St::Block) continue;
                    const auto sc = ExtrusionScheme::create(options(st, Reconstruction::Limited, near, 4, rb));
                    const auto ip = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume());
                    const Form fa = (*ip)(X, a), fb = (*ip)(X, b), fm = (*ip)(X, g.mu);
                    Form want = fa.copy();
                    want.scale(-2.5).axpy(0.7, fm);
                    const std::string what = g.name + " " + sc->name();
                    EXPECT_LT(test::diff_max(fb, want), 1e-12 * want.norm_max()) << what;
                    PetscScalar sum;
                    const Form d = (*ExteriorDerivative::create(ip->range()))(fa);
                    VecSum(d.global_vec(), &sum);
                    EXPECT_LT(std::abs(sum), 1e-11 * d.norm_max()) << what;
                }
    }
}

TEST(VolumeCarrier, UnclippedDensitiesAreReconstructedByTheScheme)
{
    // Without bounds the limiter changes nothing: the scheme's own reconstruction of the density, product terms
    // included, on a mapped grid that of the geometric carrier.
    const auto smooth = [](std::span<const Real> x, std::span<Scalar> o) {
        Real s = 2;
        for (std::size_t q = 0; q < x.size(); ++q) s += 0.4 * std::sin(2 * test::pi * (x[q] + 0.2 * Real(q)));
        o[0] = s;
    };
    for (int n = 1; n <= 3; ++n) {
        const PetscInt N = n == 1 ? 32 : n == 2 ? 14 : 10;
        std::vector<Grid> gs = mapped_grids(n, N, n == 3 ? 4 : 5);
        gs.push_back(box(n, N, true, n == 3 ? 4 : 5));
        gs.push_back(box(n, N, false, n == 3 ? 4 : 5));
        for (const auto& g : gs) {
            const Form X = rough_flux(g);
            Form a = test::from_components(g.V, smooth, {4});
            if (has_walls(g)) a.set_exterior_values(smooth, FieldKind::Components, {4});
            for (St st : {St::Pencil, St::Block})
                for (int vo : {2, 4}) {
                    if (n == 1 && st == St::Block) continue;
                    auto o = options(st, Reconstruction::WENO5, Near::Block, vo, RatioBounds::Global);
                    const auto sc = ExtrusionScheme::create(o);
                    o.geometric_carrier = true;
                    const auto plain = InteriorProduct::create(g.XS, g.V, ExtrusionScheme::create(o));
                    const auto ip = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume());
                    const Form want = (*plain)(X, a);
                    EXPECT_LT(test::diff_max((*ip)(X, a), want), 1e-12 * want.norm_max()) << g.name << " " << sc->name();
                }
        }
    }
}

TEST(VolumeCarrier, NeighbourhoodsAreTheSameInOneDimension)
{
    const auto g = box(1, 40, false, 5);
    const Form X = rough_flux(g), a = rough_density(g, 0.1, 3, 5), rho = rough_density(g, 0.2, 2, 1);
    for (bool stored : {false, true})
        for (RatioBounds rb : {RatioBounds::Local, RatioBounds::Relaxed, RatioBounds::SmoothExtrema}) {
            auto apply = [&](Near near) {
                const auto sc = ExtrusionScheme::create(options(St::Pencil, Reconstruction::WENO5, near, 4, rb));
                return (*InteriorProduct::create(g.XS, g.V, sc, stored ? MixingRatio{&rho} : MixingRatio::volume()))(X, a);
            };
            const Form axis = apply(Near::Axis);
            EXPECT_EQ(test::diff_max(apply(Near::Star), axis), 0);
            EXPECT_EQ(test::diff_max(apply(Near::Block), axis), 0);
        }
}

TEST(VolumeCarrier, AStoredVolumeFormIsTheVolumeCarrier)
{
    // The same limiter with the cell volumes stored as the carrier: every bound and neighbourhood, periodic and
    // with inflow data.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto g = box(n, n == 1 ? 40 : n == 2 ? 16 : 10, periodic, n == 3 ? 4 : 5);
            const Form X = rough_flux(g), a = rough_density(g, 0.1, 3, 5);
            Form mu = g.mu.copy();
            if (!periodic) mu.set_exterior_values(constant(1), FieldKind::Components);
            for (St st : {St::Pencil, St::Block})
                for (Near near : all_near)
                    for (RatioBounds rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed,
                                           RatioBounds::SmoothExtrema}) {
                        if (n == 1 && st == St::Block) continue;
                        const auto sc = ExtrusionScheme::create(options(st, Reconstruction::WENO5, near, 4, rb));
                        const Form want = (*InteriorProduct::create(g.XS, g.V, sc, {&mu, 0.3, 2.5}))(X, a);
                        const Form got =
                            (*InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(0.3, 2.5)))(X, a);
                        EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << g.name << " " << sc->name();
                    }
        }
}

// ---- A reference state with the volume form as the carrier: the deviation is reconstructed, the whole density bounded.

TEST(VolumeCarrier, TheWholeDensityKeepsItsBoundsWithAReference)
{
    // The runs of DensitiesStayInTheRangeOfTheirNeighbours and of MappedGridsKeepTheBounds with a reference that is as
    // large as the density.
    struct Case {
        St stencil;
        Reconstruction r;
        int velocity_order;
    };
    const Case cases[] = {{St::Pencil, Reconstruction::WENO5, 4}, {St::Pencil, Reconstruction::WENO5, 2},
                          {St::Pencil, Reconstruction::Upwind, 4}, {St::Block, Reconstruction::WENO5, 4},
                          {St::Directional, Reconstruction::WENO3, 4}};
    std::vector<Grid> grids;
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) grids.push_back(box(n, n == 1 ? 40 : n == 2 ? 16 : 10, periodic, n == 3 ? 4 : 5));
    for (auto& g : mapped_grids(2, 12, 5)) grids.push_back(std::move(g));
    for (const auto& g : grids) {
        const int n = g.M->dimension();
        const Form X = rough_flux(g), a = rough_density(g, 0.1, 3, 5);
        for (const auto& c : cases) {
            if (c.stencil != St::Pencil && (n == 1 || (n == 3 && c.stencil == St::Directional))) continue;
            for (Near near : all_near) {
                if (n == 3 && near == Near::Axis) continue;
                const auto sc = ExtrusionScheme::create(options(c.stencil, c.r, near, c.velocity_order));
                const std::string what = g.name + " " + sc->name();
                EXPECT_LT(violation(g, sc, X, a.copy(), false, true, 2, 0.5, 5, true), 1e-12) << what;
            }
        }
    }
}

namespace {

// A depth over the bottom -ref: `ref` plus a level, and a smooth wave of height `wave`.
Form over_bottom(const Grid& g, const Form& ref, Real level, Real wave)
{
    Form a = g.V->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = level + wave * std::sin(2 * test::pi * x[0]) * (x.size() > 1 ? std::cos(2 * test::pi * x[1]) : 1);
    }, FieldKind::Components);
    a.axpy(1, ref);
    return a;
}

} // namespace

TEST(VolumeCarrier, UnclippedDeviationsAreReconstructedByTheScheme)
{
    // Where no bound acts the product is that of the reference state without bounds, for every face of the reference.
    std::vector<Grid> grids;
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) grids.push_back(box(n, n == 1 ? 24 : 10, periodic, n == 3 ? 4 : 5));
    for (auto& g : mapped_grids(2, 12, 5)) grids.push_back(std::move(g));
    for (const auto& g : grids) {
        const int n = g.M->dimension();
        const Form X = rough_flux(g), ref = rough_density(g, 0.5, 1, 0.7);
        Form a = over_bottom(g, ref, 0.3, 0.1);
        if (has_walls(g)) a.set_exterior_values(constant(1.1), FieldKind::Components);
        const Form faces = [&] {
            Form f = test::random_form(g.XS);
            VecShift(f.global_vec(), 3);
            return f;
        }();
        for (St st : {St::Pencil, St::Block, St::Directional})
            for (int vo : {2, 4})
                for (int kind = 0; kind < 3; ++kind) { // centered faces of order 2 and 4, supplied faces
                    if (st != St::Pencil && (n == 1 || kind == 1)) continue;
                    if (n == 3 && (st == St::Directional || kind == 1)) continue;
                    ExtrusionOptions o = options(st, st == St::Directional ? Reconstruction::WENO3 : Reconstruction::WENO5,
                                                 Near::Star, vo, RatioBounds::Global);
                    o.geometric_carrier = true;
                    const auto sc = ExtrusionScheme::create(o);
                    ReferenceState r{&ref};
                    if (kind == 1) r.face_order = 4;
                    if (kind == 2) {
                        r.face = ReferenceFace::Supplied;
                        r.face_values = &faces;
                    }
                    const auto free = InteriorProduct::create(g.XS, g.V, sc, r);
                    const auto volume = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(-100, 100), r);
                    const Form want = (*free)(X, a), got = (*volume)(X, a);
                    // (Supplied faces without bounds scale the transport of the unit density, product correction included:
                    // at velocity order 4 that is another correction.)
                    if (kind == 2 && vo == 4 && n > 1) continue;
                    EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << g.name << " " << volume->name();
                }
    }
}

TEST(VolumeCarrier, LakesAtRestKeepTheirFaceValues)
{
    // A depth with a flat surface has the face values of its bottom plus the level, from both sides, whatever the limits:
    // the strict local bounds keep them where the bottom is monotone, those of SmoothExtrema at its extrema too. A wave
    // of 1e-9 on it changes what the bounds do by no more than a twentieth of itself.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto g = box(n, 32, periodic, 5);
            const auto bottom = [&](bool hill) {
                return [hill](std::span<const Real> x, std::span<Scalar> v) {
                    v[0] = hill ? 0.3 * std::cos(2 * test::pi * x[0]) : 0.8 * x[0];
                };
            };
            for (bool hill : {true, false}) {
                if (periodic && !hill) continue;
                Form ref = g.V->from_function(bottom(hill), FieldKind::Components);
                Form a = over_bottom(g, ref, 1, 0), wave = over_bottom(g, ref, 1, 1e-9);
                if (!periodic) {
                    const FormFunction b = bottom(hill);
                    ref.set_exterior_values(b, FieldKind::Components);
                    for (Form* f : {&a, &wave})
                        f->set_exterior_values([b](std::span<const Real> x, std::span<Scalar> v) {
                            b(x, v);
                            v[0] += 1;
                        }, FieldKind::Components);
                }
                // (The product correction is relative to the velocity of the face: where that is small beside its
                // differences the correction is clipped, also on a lake. A uniform flow has none.)
                const Form rough = rough_flux(g);
                Form uniform = g.XS->zeros();
                uniform.fill(0.3);
                for (RatioBounds rb : {RatioBounds::Local, RatioBounds::SmoothExtrema, RatioBounds::Global})
                    for (int vo : {2, 4}) {
                        const Form& X = n > 1 && vo == 4 ? uniform : rough;
                        ExtrusionOptions o = options(St::Pencil, Reconstruction::WENO5, Near::Star, vo, rb);
                        o.ratio_relaxation = 1; // (half the curvature is just short of what the centered faces need)
                        const auto sc = ExtrusionScheme::create(o);
                        const auto free = InteriorProduct::create(g.XS, g.V, sc, ReferenceState{&ref});
                        const auto lake = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(0), ReferenceState{&ref});
                        const auto plain = InteriorProduct::create(g.XS, g.V, sc, MixingRatio::volume(0));
                        const Form want = (*free)(X, a), got = (*lake)(X, a);
                        const std::string what = g.name + (hill ? " hill " : " slope ") + lake->name();
                        const Real off = test::diff_max(got, want) / want.norm_max();
                        if (hill && rb == RatioBounds::Local) {
                            EXPECT_GT(off, 1e-6) << what << ": an extremum that the strict bounds clip";
                            continue;
                        }
                        EXPECT_LT(off, 1e-13) << what;
                        // Without the reference the face values of the two sides differ (not on a straight slope).
                        if (hill) EXPECT_GT(test::diff_max((*plain)(X, a), want), 1e-7 * want.norm_max()) << what;
                        EXPECT_LT(test::diff_max((*lake)(X, wave), (*free)(X, wave)), 5e-2 * 1e-9 * X.norm_max()) << what;
                    }
            }
        }
}

namespace {

// The operator contract of the Lie derivative of a whole density with bounds, and its derivatives in the form and in the
// vector field against central differences.
void check_derivatives(const Grid& g, St st, Reconstruction rec, RatioBounds rb, int vo)
{
    const Form X = rough_flux(g), ref = rough_density(g, 0.5, 1.5, 1);
    const Form a = rough_density(g, 0.1, 3, 5);
    const auto sc = ExtrusionScheme::create(options(st, rec, Near::Star, vo, rb));
    LieOptions lo;
    lo.mixing_ratio = MixingRatio::volume(0);
    lo.reference = ReferenceState{&ref};
    const auto L = LieDerivative::create(X, g.V, sc, lo);
    const std::string what = g.name + " " + L->name();
    EXPECT_TRUE(L->has_piecewise_jacobian()) << what;
    test::check_nonlinear_contract(*L, a, what);
    const auto ik = InteriorProduct::create(g.XS, g.V, sc, lo.mixing_ratio, lo.reference);
    const auto free = InteriorProduct::create(g.XS, g.V, sc, lo.reference);
    EXPECT_GT(test::diff_max((*ik)(X, a), (*free)(X, a)), 1e-3 * (*free)(X, a).norm_max()) << what << ": nothing clipped";
    const Form dX = test::random_form(g.XS);
    Form da = test::random_form(g.V);
    VecPointwiseMult(da.global_vec(), da.global_vec(), g.mu.global_vec());
    for (int s : {0, 1}) {
        const Real h = 1e-7;
        Form Xp = X.copy(), Xm = X.copy(), ap = a.copy(), am = a.copy();
        if (s == 0) {
            Xp.axpy(h, dX);
            Xm.axpy(-h, dX);
        } else {
            ap.axpy(h, da);
            am.axpy(-h, da);
        }
        Form d = (*ik)(Xp, ap);
        d.axpy(-1, (*ik)(Xm, am));
        d.scale(1 / (2 * h));
        const Form D = s == 0 ? (*ik->piecewise_jacobian_left(X, a))(dX) : (*ik->piecewise_jacobian_right(X, a))(da);
        EXPECT_LT(test::diff_max(d, D), 2e-6 * D.norm_max()) << what << " in argument " << s;
    }
}

} // namespace

TEST(VolumeCarrier, DerivativesOfBoundedDensitiesWithAReference)
{
    check_derivatives(box(1, 24, true, 5), St::Pencil, Reconstruction::WENO5, RatioBounds::SmoothExtrema, 2);
    check_derivatives(box(1, 24, false, 5), St::Pencil, Reconstruction::WENO5, RatioBounds::Local, 2);
    for (bool periodic : {true, false}) {
        const auto g = box(2, 10, periodic, 5);
        check_derivatives(g, St::Pencil, Reconstruction::WENO3, RatioBounds::Local, 4);
        check_derivatives(g, St::Pencil, Reconstruction::Upwind, RatioBounds::Local, 4);
    }
    check_derivatives(mapped_grids(2, 10, 5).back(), St::Pencil, Reconstruction::WENO3, RatioBounds::Local, 4);
}

TEST(VolumeCarrier, DerivativesOfBoundedDensitiesWithAReferenceOnBlocks)
{
    check_derivatives(box(2, 10, true, 5), St::Block, Reconstruction::WENO3, RatioBounds::Local, 4);
}
