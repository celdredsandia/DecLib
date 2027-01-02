// Comparison study of the extrusion reconstructions on 1D periodic grids
// (benchmarks J.1 to J.3 of the reconstruction study). Not part of CTest;
// run on one rank as
//
//     ./build/tests/declib_extrusion_study critical <specs> [N]
//     ./build/tests/declib_extrusion_study spectral <specs> [N]
//     ./build/tests/declib_extrusion_study jiangshu <specs> [N] [periods] [cfl] [profile]
//     ./build/tests/declib_extrusion_study smooth <specs> [N] [dim] [levels] [cfl]
//     ./build/tests/declib_extrusion_study transport2d <case> <form> <specs> [N] [cfl] [profile]
//     ./build/tests/declib_extrusion_study curvilinear <geometry> <form> <specs> [N] [cfl]
//     ./build/tests/declib_extrusion_study transport3d <specs> [N] [cfl]
//     ./build/tests/declib_extrusion_study implicit <specs> [N] [cfl] [periods] [profile]
//     ./build/tests/declib_extrusion_study implicit2d <specs> [N] [cfl] [profile]
//     ./build/tests/declib_extrusion_study cost <specs> [N] [dim]
//
// with <specs> a comma-separated list of reconstruction specs
// (recon_spec.hpp: centered, upwind, weno3, weno5, weno:<order>:<weights>).
// Every case transports a twisted 1-form (a density, on the primal cells
// of GridMapping::twisted_on_primal()) on [-1, 1] with the unit flux, so
// that i_X a is the face value and L_X a = d i_X a.
//
// - critical: face-value errors of i_X a for Henrick, Aslam and Powers'
//   sin(pi x - sin(pi x) / pi), which has critical points where the first
//   derivative vanishes and the third does not, on N, 2N, ..., 32N cells
//   (default N = 10): max-norm error and rate.
// - spectral: the approximate dispersion relation of Pirozzoli (JCP 2006):
//   for each wavenumber phi = k h of the grid (default N = 64) the modified
//   wavenumber phi' = h F(L_X a) / (i F(a)) of the sine mode a, with F the
//   Fourier coefficient at that mode. Re phi' against phi is the
//   dispersion, -Im phi' the dissipation; the exact operator has phi' = phi.
// - jiangshu: the combination of Jiang and Shu (Gaussians, square wave,
//   triangle, ellipse) advected for `periods` periods (default 1) on N cells
//   (default 200) with SSP-RK3 at the given CFL number (default 0.4): L1
//   and max errors of the cell averages, overshoot max(a) - 1, undershoot
//   -min(a), total variation increase. With a profile prefix, writes
//   "<profile>-<spec>.txt" (cell centre, final average, initial average).
//   Spec tokens as for transport2d.
// - smooth: 1 + sin(2 pi x) / 2 (dim 1, default) or 1 + sin(2 pi x)
//   sin(2 pi y) / 2 (dim 2, along the diagonal) on the periodic unit box for
//   one period on N, 2N, ... cells (default 40, 4 levels) with SSP-RK3 and
//   dt of order h^(5/3): L1 and max errors and rates; spec tokens as for
//   transport2d.
//
// - transport2d (benchmark J.4): 2D transport on the periodic unit square,
//   N x N cells (default 100), SSP-RK3 at the given CFL number (default
//   0.4, relative to the largest speed), for one period after which the
//   exact solution is the initial one. <case> is "rotation" (solid-body
//   rotation of LeVeque's slotted cylinder, cone and hump, Zalesak 1979 and
//   LeVeque 1996, one revolution) or "deform" (LeVeque's reversible swirling
//   deformation u = sin^2(pi x) sin(2 pi y) cos(pi t / T), v = -sin^2(pi y)
//   sin(2 pi x) cos(pi t / T), T = 1.5, the planar counterpart of the
//   deformational flows of Nair and Lauritzen, JCP 2010, with the same
//   initial data). <form> is "density" (a twisted 2-form, L_X rho =
//   d i_X rho; in the deformational flow also the two correlated cosine-bell
//   tracers of Lauritzen and Thuburn, QJRMS 2012, and their mixing
//   diagnostics l_r, l_u, l_o), "ratio" (s carried by a non-uniform density
//   rho, both twisted 2-forms; reports the ratio q = s / rho), "scalar" (a
//   straight 0-form, L_X f = i_X d f) or "oneform" (a straight 1-form, the
//   Lie advection i_X d a + d i_X a of the smooth hump times dx + 0.5 dy).
//   A spec may end in "/<token>..." with the tokens block, directional, sector (the
//   extrusion stencil), pos, mono, peaks (FaceBound::Positive, Monotone,
//   SmoothExtrema; the last two bound the "scalar" form), mr (the mixing
//   ratio, form ratio, bounds [0, 1]), vol (MixingRatio::volume(), densities, without
//   global bounds), 01 (global bounds [0, 1], after vol), local, global, relaxed, smooth
//   (RatioBounds), axis, star, cube (RatioNeighbourhood), fct (LieOptions::flux_limiter, densities: the
//   bounds of these tokens inside the time step of each stage, star by default), classic, pass2, pass3, pre
//   (its low_order_range, passes and prelimit; for 0-forms fct is LieOptions::rate_limiter), r=<x>
//   (ratio_relaxation), zero (jiangshu, smooth and cost: transport a
//   straight 0-form, L_X f = i_X d f, in place of the density), u4, u6 (the velocity order) and ref, phys
//   (IndicatorSpace::Reference or Physical). Reports L1,
//   L2, Linf errors relative to the norms of the initial data, the minimum
//   and the maximum (of q for the ratio form) and, for "density" and
//   "scalar" in the deformational flow, l_r, l_u, l_o; for all but "oneform"
//   the largest excursion of a cell or vertex in one Euler stage beyond the
//   range of itself and its four neighbours before the stage. With a profile prefix, writes
//   "<profile>-<spec>.txt" (x, y, final value) for the density, ratio and
//   scalar forms.
//
// - curvilinear (benchmark J.7): 2D transport of a twisted 2-form on mapped
//   grids, with a discretely divergence-free flux X = d psi (psi the stream
//   function at the vertices), SSP-RK3 at the given CFL number (relative to
//   the largest speed and the smallest cell, sqrt of its area), for one
//   period. <geometry> is "annulus" (the analytic polar map of r in [1, 2],
//   theta periodic, walls at r = 1, 2; solid-body rotation psi = -pi r^2,
//   one revolution; a slotted cylinder, cone and hump of radius 0.35 at
//   r = 1.5), "wavy" (degree-2 polynomial coordinates of x = xi + 0.05
//   sin(2 pi eta), y = eta + 0.05 sin(2 pi xi) on the periodic unit
//   square), "jitter" (a vertex grid, degree 1, with every vertex moved
//   pseudo-randomly by up to a quarter cell) or "cartesian" (the unit
//   square); the last three with LeVeque's swirl psi = sin^2(pi x)
//   sin^2(pi y) cos(pi t / T) / pi, T = 1.5, and LeVeque's data. <form> is
//   "density" (L1, L2 (area weighted), Linf of the physical cell averages
//   against the initial ones, min, max) or "uniform" (the uniform-state
//   test: rho = 1, which the exact flow keeps; Linf = max |rho - 1| after
//   the period, and |L_X rho|_max relative to the largest outflow per area
//   at t = 0 in place of L2). N is the number of cells per unit length along
//   theta / 2 pi or along x (default 64).
// - transport3d (benchmark J.5): LeVeque's 3D swirling deformation of a
//   twisted 3-form (a sphere of ones and a cosine bell) on the periodic unit
//   cube, N^3 cells (default 32), SSP-RK3 at the given CFL number (default
//   0.4), one period; spec tokens as for transport2d. Reports L1, L2, Linf,
//   min, max and the wall time.
// - implicit (benchmark J.6): the 1D transport of the jiangshu mode with the
//   implicit midpoint rule at the given CFL number (default 1, N = 200, one
//   period), each step solved to a relative residual of 1e-10 by defect
//   correction with the Picard linearization (reconstruction frozen at the
//   midpoint) and, where LieDerivative::has_exact_jacobian(), Newton with
//   the exact Jacobian, without and with backtracking (the step halved until
//   the residual falls); every linear system is assembled and solved by LU.
//   <profile> is "jiangshu" (default) or "sine" (sin(pi x)). Reports the
//   mean and largest number of nonlinear iterations per step, the steps
//   not converged in 30 iterations, the L1 error of the cell averages,
//   max(a) - 1 and the wall time; "diverged" when a residual exceeds 1e8
//   times the solution.
// - implicit2d (J.6 on blocks): the same solves for the solid-body rotation
//   of a twisted 2-form ("bells", default, or "leveque") on the periodic
//   unit square, N^2 cells (default 48), one revolution at the given CFL
//   number (default 1); spec tokens as for transport2d. Reports the
//   iterations, failed steps, L1, min, max and the wall time.
// - cost (benchmark J.8): the time of one application of L_X to a twisted
//   n-form (the LeVeque data in 2D, the sphere and bell of transport3d in
//   3D) on the periodic unit square or cube of N^n cells (default 128 in 2D;
//   dim 2 or 3, default 2) with the flux u_i = 1 + 0.5 sin(2 pi x_{i+1}),
//   and of the assembly of its Picard (frozen) and, where it has one, exact
//   Jacobian, on the Kokkos backend the library was built with; spec tokens
//   as for transport2d. Each time is the best of repeated runs; the ratios
//   are to the first spec's apply.
//
// Time stepping lives in this driver: the library has none.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "mapped_common.hpp"
#include "recon_spec.hpp"

#include "declib/operators/flux_limiter.hpp"

using namespace declib;

namespace {

constexpr Real domain_length = 2;

std::shared_ptr<const ExtrusionScheme> scheme(const std::string& spec)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    return ExtrusionScheme::create(o);
}

struct Setup {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr XS, V;
    Form X;
};

Setup setup(PetscInt N, int width)
{
    const auto M = test::make_box_manifold(1, {N, 1, 1}, {domain_length, 1, 1}, {true, true, true},
                                           GridMapping::twisted_on_primal(), width);
    const SpacePtr XS = M->space(0, Orientation::Twisted);
    Form X = XS->from_vector_field([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; },
                                   FieldKind::NMinusOneForm);
    return Setup{M, XS, M->space(1, Orientation::Twisted), std::move(X)};
}

// A function of x in [-1, 1] as a FormFunction on the box [0, 2].
FormFunction shifted(Real (*f)(Real))
{
    return [f](std::span<const Real> x, std::span<Scalar> v) { v[0] = f(x[0] - 1); };
}

Real henrick(Real x) { return std::sin(test::pi * x - std::sin(test::pi * x) / test::pi); }

// Jiang and Shu, JCP 126 (1996), example 2 of section 8.1.
Real jiang_shu(Real x)
{
    const Real a = 0.5, z = -0.7, delta = 0.005, alpha = 10, beta = std::log(Real(2)) / (36 * delta * delta);
    auto G = [&](Real c) { return std::exp(-beta * (x - c) * (x - c)); };
    auto F = [&](Real c) { return std::sqrt(std::max<Real>(1 - alpha * alpha * (x - c) * (x - c), 0)); };
    if (x >= -0.8 && x <= -0.6) return (G(z - delta) + G(z + delta) + 4 * G(z)) / 6;
    if (x >= -0.4 && x <= -0.2) return 1;
    if (x >= 0 && x <= 0.2) return 1 - std::abs(10 * (x - 0.1));
    if (x >= 0.4 && x <= 0.6) return (F(a - delta) + F(a + delta) + 4 * F(a)) / 6;
    return 0;
}

// The cell integrals of a twisted 1-form on one rank, in cell order.
std::vector<Real> values(const Form& f)
{
    const PetscScalar* p;
    PetscInt n;
    VecGetLocalSize(f.global_vec(), &n);
    VecGetArrayRead(f.global_vec(), &p);
    std::vector<Real> v(p, p + n);
    VecRestoreArrayRead(f.global_vec(), &p);
    return v;
}

void critical(const std::vector<std::string>& specs, PetscInt N0)
{
    PetscPrintf(PETSC_COMM_WORLD, "# critical points: max face-value error of i_X a and rate\n%-16s", "recon");
    for (int g = 0; g < 6; ++g) PetscPrintf(PETSC_COMM_WORLD, " %8d      ", int(N0 << g));
    PetscPrintf(PETSC_COMM_WORLD, "\n");
    for (const auto& spec : specs) {
        const auto s = scheme(spec);
        PetscPrintf(PETSC_COMM_WORLD, "%-16s", spec.c_str());
        Real prev = 0;
        for (int g = 0; g < 6; ++g) {
            const Setup S = setup(N0 << g, s->stencil_width());
            const Form a = S.V->from_function(shifted(henrick), {12});
            const auto ip = InteriorProduct::create(S.XS, S.V, s);
            Form got = (*ip)(S.X, a);
            const Form want = ip->range()->from_function(shifted(henrick));
            const Real e = test::diff_max(got, want) / want.norm_max();
            if (g == 0) PetscPrintf(PETSC_COMM_WORLD, " %.2e      ", e);
            else PetscPrintf(PETSC_COMM_WORLD, " %.2e %5.2f", e, std::log2(prev / e));
            prev = e;
        }
        PetscPrintf(PETSC_COMM_WORLD, "\n");
    }
}

void spectral(const std::vector<std::string>& specs, PetscInt N)
{
    const Real h = domain_length / Real(N);
    PetscPrintf(PETSC_COMM_WORLD, "# approximate dispersion relation, N = %d: phi, then Re phi' and Im phi' per scheme\n%-8s",
                int(N), "phi");
    for (const auto& spec : specs) PetscPrintf(PETSC_COMM_WORLD, " %-12s %-12s", (spec + ":re").c_str(), (spec + ":im").c_str());
    PetscPrintf(PETSC_COMM_WORLD, "\n");
    std::vector<std::shared_ptr<const LieDerivative>> ops;
    int width = 1;
    for (const auto& spec : specs) width = std::max(width, scheme(spec)->stencil_width() + 1);
    const Setup S = setup(N, width);
    for (const auto& spec : specs) ops.push_back(LieDerivative::create(S.X, S.V, scheme(spec)));
    for (PetscInt m = 1; m <= N / 2; ++m) {
        const Real k = 2 * test::pi * Real(m) / domain_length;
        auto mode = [k](Real phase) {
            return [k, phase](std::span<const Real> x, std::span<Scalar> v) { v[0] = std::sin(k * x[0] + phase); };
        };
        // Cell integrals of sin and cos: the same factor 2 sin(kh/2)/k times the point values at the centres.
        const Form ps = S.V->from_function(mode(0), {12}), pc = S.V->from_function(mode(test::pi / 2), {12});
        const Form a = ps.copy();
        PetscPrintf(PETSC_COMM_WORLD, "%-8.5f", k * h);
        for (const auto& L : ops) {
            Form l = S.V->zeros();
            L->apply(a, l);
            PetscScalar ac, as, lc, ls;
            VecDot(a.global_vec(), pc.global_vec(), &ac);
            VecDot(a.global_vec(), ps.global_vec(), &as);
            VecDot(l.global_vec(), pc.global_vec(), &lc);
            VecDot(l.global_vec(), ps.global_vec(), &ls);
            // F(f) = sum f_j e^{-i k x_j} ~ (f.c) - i (f.s); phi' = h F(l) / (i F(a)).
            const std::complex<Real> Fa(ac, -as), Fl(lc, -ls);
            const std::complex<Real> phi = h * Fl / (std::complex<Real>(0, 1) * Fa);
            PetscPrintf(PETSC_COMM_WORLD, " %-12.6f %-12.6f", phi.real(), phi.imag());
        }
        PetscPrintf(PETSC_COMM_WORLD, "\n");
    }
}

struct Spec2 {
    std::string name;
    ExtrusionScheme::Options o;
    bool mr = false;                                 // the carrier of the ratio form
    bool volume = false;                             // MixingRatio::volume()
    bool fct = false;                                // LieOptions::flux_limiter or rate_limiter
    LimitedFluxOptions limits;                       // its passes, prelimit and low_order_range
    bool zero = false; // transport a straight 0-form in place of the density
    Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
};

Spec2 parse2(const std::string& spec)
{
    Spec2 r;
    r.name = spec;
    std::vector<std::string> parts;
    for (std::size_t at = 0, next; at <= spec.size(); at = next + 1) {
        next = spec.find('/', at);
        if (next == std::string::npos) next = spec.size();
        parts.push_back(spec.substr(at, next - at));
    }
    test::apply_recon_spec(parts[0], r.o);
    for (std::size_t i = 1; i < parts.size(); ++i) {
        const std::string& t = parts[i];
        if (t == "block") r.o.stencil = ExtrusionStencil::Block;
        else if (t == "directional") r.o.stencil = ExtrusionStencil::Directional;
        else if (t == "sector") r.o.stencil = ExtrusionStencil::Sector;
        else if (t == "pos") r.o.bound = FaceBound::Positive;
        else if (t == "mono") r.o.bound = FaceBound::Monotone;
        else if (t == "peaks") r.o.bound = FaceBound::SmoothExtrema;
        else if (t == "mr") {
            r.mr = true;
            r.lower = 0;
            r.upper = 1;
        }
        else if (t == "vol") r.volume = true;
        else if (t == "fct") r.fct = true;
        else if (t == "classic") r.limits.low_order_range = true;
        else if (t == "pass2") r.limits.passes = 2;
        else if (t == "pass3") r.limits.passes = 3;
        else if (t == "pre") r.limits.prelimit = true;
        else if (t == "zero") r.zero = true;
        else if (t == "01") {
            r.lower = 0;
            r.upper = 1;
        }
        else if (t == "axis") r.o.ratio_neighbourhood = RatioNeighbourhood::Axis;
        else if (t == "star") r.o.ratio_neighbourhood = RatioNeighbourhood::Star;
        else if (t == "cube") r.o.ratio_neighbourhood = RatioNeighbourhood::Block;
        else if (t == "local") r.o.ratio_bounds = RatioBounds::Local;
        else if (t == "global") r.o.ratio_bounds = RatioBounds::Global;
        else if (t == "relaxed") r.o.ratio_bounds = RatioBounds::Relaxed;
        else if (t == "smooth") r.o.ratio_bounds = RatioBounds::SmoothExtrema;
        else if (t.rfind("r=", 0) == 0) r.o.ratio_relaxation = std::stod(t.substr(2));
        else if (t == "u4") r.o.velocity_order = 4;
        else if (t == "u6") r.o.velocity_order = 6;
        else if (t == "ref") r.o.indicators = IndicatorSpace::Reference;
        else if (t == "phys") r.o.indicators = IndicatorSpace::Physical;
        else throw std::invalid_argument("unknown spec token " + t);
    }
    return r;
}

// The options of L_X on the densities V for steps of size dt, and what they hold by reference.
struct Limits {
    LieOptions o;
    std::shared_ptr<const Form> dt;
};

Limits limits(const Spec2& sp, const SpacePtr& V, Real dt)
{
    Limits l;
    if (sp.volume) l.o.mixing_ratio = MixingRatio::volume(sp.lower, sp.upper);
    if (sp.fct && V->type().degree == 0) {
        LimitedRateOptions f;
        f.bounds = sp.o.ratio_bounds;
        f.neighbourhood = sp.o.ratio_neighbourhood == RatioNeighbourhood::Block ? RatioNeighbourhood::Block : RatioNeighbourhood::Star;
        f.relaxation = sp.o.ratio_relaxation;
        f.lower = sp.lower;
        f.upper = sp.upper;
        l.o.rate_limiter = LimitedRate::create(V, f);
        l.dt = std::make_shared<const Form>(l.o.rate_limiter->steps()->form(std::vector<Scalar>{dt}));
        l.o.time_step = l.dt.get();
    } else if (sp.fct) {
        LimitedFluxOptions f = sp.limits;
        f.bounds = sp.o.ratio_bounds;
        f.neighbourhood = sp.o.ratio_neighbourhood == RatioNeighbourhood::Block ? RatioNeighbourhood::Block : RatioNeighbourhood::Star;
        f.relaxation = sp.o.ratio_relaxation;
        f.lower = sp.lower;
        f.upper = sp.upper;
        l.o.flux_limiter = LimitedFlux::create(V, f);
        l.dt = std::make_shared<const Form>(l.o.flux_limiter->steps()->form(std::vector<Scalar>{dt}));
        l.o.time_step = l.dt.get();
    }
    return l;
}

// The volume that the most emptied cell loses in a step dt, over its own: the upwind Courant number.
Real emptied(const Form& X, const SpacePtr& V, Real dt)
{
    Form out = V->zeros();
    FluxLimiter::create(V)->outflow(X, out);
    out = valuewise::divide(out, V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components));
    PetscReal most = 0;
    VecMax(out.global_vec(), nullptr, &most);
    return dt * most;
}

void jiangshu(const std::vector<std::string>& specs, PetscInt N, int periods, Real cfl, const std::string& profile)
{
    const Real h = domain_length / Real(N);
    const Real T = periods * domain_length;
    const int steps = int(std::ceil(T / (cfl * h) - 1e-9));
    const Real dt = T / steps;
    PetscPrintf(PETSC_COMM_WORLD,
                "# Jiang-Shu combination, N = %d, %d period(s), CFL %.3f (%d SSP-RK3 steps)\n"
                "%-16s %-10s %-10s %-10s %-10s %-10s\n",
                int(N), periods, dt / h, steps, "recon", "L1", "Linf", "overshoot", "undershoot", "TV-incr");
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        const Setup S = setup(N, s->stencil_width() + 1);
        const SpacePtr V = sp.zero ? S.V->manifold().space(0, Orientation::Straight) : S.V;
        const Real w = sp.zero ? 1 : 1 / h; // values of the density, or of the 0-form
        const Limits lo = limits(sp, V, dt);
        const auto L = LieDerivative::create(S.X, V, s, lo.o);
        const Form a0 = V->from_function(shifted(jiang_shu), {16});
        Form a = a0.copy(), r = V->zeros();
        auto stage = [&](Form& y, const Form& x) { // y = x - dt L(x)
            L->apply(x, r);
            y = x.copy();
            y.axpy(-dt, r);
        };
        Form a1 = V->zeros(), a2 = V->zeros(), t = V->zeros();
        for (int n = 0; n < steps; ++n) {
            stage(a1, a);
            stage(t, a1);
            a2 = a.copy();
            a2.scale(0.75).axpy(0.25, t);
            stage(t, a2);
            a.scale(Real(1) / 3).axpy(Real(2) / 3, t);
        }
        const std::vector<Real> v = values(a), v0 = values(a0);
        Real l1 = 0, linf = 0, mx = -1e300, mn = 1e300, tv = 0, tv0 = 0;
        const std::size_t n = v.size();
        for (std::size_t j = 0; j < n; ++j) {
            const Real u = v[j] * w, u0 = v0[j] * w;
            l1 += h * std::abs(u - u0) / domain_length;
            linf = std::max(linf, std::abs(u - u0));
            mx = std::max(mx, u);
            mn = std::min(mn, u);
            tv += std::abs(v[(j + 1) % n] - v[j]) * w;
            tv0 += std::abs(v0[(j + 1) % n] - v0[j]) * w;
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-16s %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e\n", spec.c_str(), l1, linf, mx - 1,
                    -mn, tv - tv0);
        if (!profile.empty()) {
            std::string tag = spec;
            for (char& c : tag)
                if (c == ':' || c == '/') c = '-';
            std::ofstream f(profile + "-" + tag + ".txt");
            f << "# x final initial\n";
            for (std::size_t j = 0; j < n; ++j) f << -1 + (Real(j) + 0.5) * h << " " << v[j] * w << " " << v0[j] * w << "\n";
        }
    }
}


// ---- Implicit time stepping (J.6) ----

// Implicit midpoint a1 = a0 - dt L((a0 + a1) / 2), solved by defect
// correction (I + dt/2 J) delta = -R(a1) with J the exact Jacobian (Newton)
// or the Picard linearization (reconstruction frozen at the midpoint).
// Each linear system is assembled and solved directly (LU on one rank).
// method: 0 Picard, 1 Newton, 2 Newton with backtracking (the step halved
// until the residual falls). Advances a by `steps` steps of dt.
struct ImplicitStats {
    long total = 0;
    int most = 0, failed = 0;
    bool diverged = false;
    double secs = 0;
};

ImplicitStats implicit_steps(const LieDerivative& L, const SpacePtr& V, Form& a, Real dt, int steps, int method)
{
    ImplicitStats st;
    const bool newton = method > 0, search = method == 2;
    const auto start = std::chrono::steady_clock::now();
    Form y = V->zeros(), mid = V->zeros(), r = V->zeros(), delta = V->zeros();
    KSP ksp;
    KSPCreate(PETSC_COMM_WORLD, &ksp);
    KSPSetType(ksp, KSPPREONLY);
    PC pc;
    KSPGetPC(ksp, &pc);
    PCSetType(pc, PCLU);
    // R(y) = y - a + dt L((a + y) / 2), written into r; returns its 2-norm.
    auto residual = [&]() {
        mid = a.copy();
        mid.axpy(1, y).scale(0.5);
        L.apply(mid, r);
        r.scale(dt).axpy(1, y).axpy(-1, a);
        return r.norm2();
    };
    for (int n = 0; n < steps && !st.diverged; ++n) {
        y = a.copy();
        const Real scale = std::max(a.norm2(), Real(1e-300));
        Real res = residual();
        int it = 0;
        while (res > 1e-10 * scale && it < 30) {
            const OpPtr J = newton ? L.jacobian(mid) : L.approximate_jacobian(mid);
            Mat A = J->assemble(MATAIJ);
            MatScale(A, 0.5 * dt);
            MatShift(A, 1);
            KSPSetOperators(ksp, A, A);
            KSPSolve(ksp, r.global_vec(), delta.global_vec());
            MatDestroy(&A);
            y.axpy(-1, delta);
            const Real res0 = res;
            res = residual();
            Real step = 1;
            for (int b = 0; search && b < 12 && !(res < (1 - 1e-4 * step) * res0); ++b) {
                step *= 0.5;
                y.axpy(step, delta);
                res = residual();
            }
            ++it;
            if (!std::isfinite(res) || res > 1e8 * scale) {
                st.diverged = true;
                break;
            }
        }
        if (res > 1e-10 * scale) ++st.failed;
        st.total += it;
        st.most = std::max(st.most, it);
        a = y.copy();
    }
    KSPDestroy(&ksp);
    st.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return st;
}

const char* implicit_label(int method) { return method == 0 ? "Picard" : method == 1 ? "Newton" : "Newton+LS"; }

void implicit_midpoint(const std::vector<std::string>& specs, PetscInt N, Real cfl, int periods,
                       const std::string& profile)
{
    const Real h = domain_length / Real(N);
    const Real T = periods * domain_length;
    const int steps = int(std::ceil(T / (cfl * h) - 1e-9));
    const Real dt = T / steps;
    const bool smooth = profile == "sine";
    PetscPrintf(PETSC_COMM_WORLD,
                "# implicit midpoint, %s, N = %d, %d period(s), CFL %.3f (%d steps), tolerance 1e-10\n"
                "%-30s %-9s %-7s %-7s %-7s %-10s %-10s %-8s\n",
                smooth ? "sine" : "Jiang-Shu combination", int(N), periods, dt / h, steps, "recon", "jac",
                "iters", "max", "failed", "L1", "max-1", "time[s]");
    auto f0 = smooth ? +[](Real x) { return std::sin(test::pi * x); } : jiang_shu;
    for (const auto& spec : specs) {
        const auto s = scheme(spec);
        const Setup S = setup(N, s->stencil_width() + 1);
        const auto L = LieDerivative::create(S.X, S.V, s);
        const Form a0 = S.V->from_function(shifted(f0), {16});
        for (const int method : {0, 1, 2}) { // Picard, Newton, Newton with backtracking
            const char* label = implicit_label(method);
            if (method > 0 && !L->has_exact_jacobian()) {
                if (method == 1)
                    PetscPrintf(PETSC_COMM_WORLD, "%-30s %-9s (no exact Jacobian)\n", spec.c_str(), "Newton");
                continue;
            }
            Form a = a0.copy();
            const ImplicitStats st = implicit_steps(*L, S.V, a, dt, steps, method);
            if (st.diverged) {
                PetscPrintf(PETSC_COMM_WORLD, "%-30s %-9s diverged\n", spec.c_str(), label);
                continue;
            }
            const std::vector<Real> v = values(a), v0 = values(a0);
            Real l1 = 0, mx = -1e300;
            for (std::size_t j = 0; j < v.size(); ++j) {
                l1 += std::abs(v[j] - v0[j]) / domain_length;
                mx = std::max(mx, v[j] / h);
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-30s %-9s %-7.2f %-7d %-7d %-10.3e %-10.3e %-8.2f\n", spec.c_str(), label,
                        double(st.total) / steps, st.most, st.failed, l1, mx - 1, st.secs);
        }
    }
}

// ---- 2D transport (J.4) ----

// LeVeque's slotted cylinder, cone and hump (radius 0.15) on the unit square.
Real leveque(Real x, Real y)
{
    const Real r0 = 0.15;
    auto r = [&](Real cx, Real cy) { return std::hypot(x - cx, y - cy) / r0; };
    if (r(0.5, 0.75) <= 1 && (std::abs(x - 0.5) >= 0.025 || y >= 0.85)) return 1;
    if (r(0.5, 0.25) <= 1) return 1 - r(0.5, 0.25);
    if (r(0.25, 0.5) <= 1) return 0.25 * (1 + std::cos(test::pi * r(0.25, 0.5)));
    return 0;
}

// Two cosine bells (Nair and Lauritzen's q1 with background 0.1, peak 1),
// centred on the axis of the swirl's deformation.
Real bells(Real x, Real y)
{
    const Real r0 = 0.15;
    Real v = 0;
    for (Real cx : {0.35, 0.65}) {
        const Real r = std::hypot(x - cx, y - 0.5) / r0;
        if (r < 1) v += 0.5 * (1 + std::cos(test::pi * r));
    }
    return 0.1 + 0.9 * v;
}

Real correlated(Real q1) { return -0.8 * q1 * q1 + 0.9; }

struct Flow {
    bool rotation;
    Real period() const { return rotation ? 1 : 1.5; }
    Real umax() const { return rotation ? 2 * test::pi * std::sqrt(0.5) : 1; }
    void operator()(Real t, Real x, Real y, Real* v) const
    {
        if (rotation) {
            v[0] = 2 * test::pi * (0.5 - y);
            v[1] = 2 * test::pi * (x - 0.5);
        } else {
            const Real g = std::cos(test::pi * t / 1.5);
            v[0] = std::pow(std::sin(test::pi * x), 2) * std::sin(2 * test::pi * y) * g;
            v[1] = -std::pow(std::sin(test::pi * y), 2) * std::sin(2 * test::pi * x) * g;
        }
    }
};

// Error norms of the values v against v0 (relative to the norms of v0), with
// cell weights equal (uniform grid).
struct Norms {
    Real l1, l2, linf;
};

Norms norms(const std::vector<Real>& v, const std::vector<Real>& v0)
{
    Real e1 = 0, e2 = 0, ei = 0, n1 = 0, n2 = 0, ni = 0;
    for (std::size_t j = 0; j < v.size(); ++j) {
        const Real e = std::abs(v[j] - v0[j]);
        e1 += e;
        e2 += e * e;
        ei = std::max(ei, e);
        n1 += std::abs(v0[j]);
        n2 += v0[j] * v0[j];
        ni = std::max(ni, std::abs(v0[j]));
    }
    return {e1 / n1, std::sqrt(e2 / n2), ei / ni};
}

// The mixing diagnostics of Lauritzen and Thuburn (QJRMS 138, 2012) of the
// tracer pair (q1, q2) initially on the curve q2 = correlated(q1), q1 in
// [0.1, 1]: the area-weighted normalized distance to the curve of the points
// between the curve and its chord (real mixing l_r), of the points outside
// that region but inside the range of the initial data (range-preserving
// unmixing l_u), and of the points outside the range (overshooting l_o).
std::array<Real, 3> mixing(const std::vector<Real>& q1, const std::vector<Real>& q2)
{
    const Real lo1 = 0.1, hi1 = 1, lo2 = correlated(hi1), hi2 = correlated(lo1);
    const Real s1 = hi1 - lo1, s2 = hi2 - lo2;
    std::array<Real, 3> l{0, 0, 0};
    for (std::size_t j = 0; j < q1.size(); ++j) {
        const Real a = q1[j], b = q2[j];
        // The distance to the curve in the normalized plane, by sampling.
        Real d = 1e300;
        for (int m = 0; m <= 2000; ++m) {
            const Real c = lo1 + s1 * m / 2000;
            d = std::min(d, std::hypot((a - c) / s1, (b - correlated(c)) / s2));
        }
        const bool in_range = a >= lo1 && a <= hi1 && b >= lo2 && b <= hi2;
        // The curve is concave: the region between it and its chord.
        const Real chord = hi2 + (lo2 - hi2) * (a - lo1) / s1;
        const bool hull = in_range && b <= correlated(a) && b >= chord;
        l[hull ? 0 : in_range ? 1 : 2] += d;
    }
    for (Real& x : l) x /= Real(q1.size());
    return l;
}

// The largest excursion of the cell values y (times w) beyond the range of x over the cell and its four
// neighbours on the periodic N x N grid.
Real beyond_star(const std::vector<Real>& x, const std::vector<Real>& y, int N, Real w)
{
    Real worst = -1e300;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            const auto at = [&](int a, int b) { return x[std::size_t(((b + N) % N) * N + (a + N) % N)]; };
            const Real c = at(i, j), l = at(i - 1, j), r = at(i + 1, j), d = at(i, j - 1), u = at(i, j + 1);
            const Real mn = std::min({c, l, r, d, u}), mx = std::max({c, l, r, d, u});
            const Real v = y[std::size_t(j * N + i)];
            worst = std::max({worst, v - mx, mn - v});
        }
    return w * worst;
}

std::vector<Real> quotient(std::vector<Real> a, const std::vector<Real>& b)
{
    for (std::size_t j = 0; j < a.size(); ++j) a[j] /= b[j];
    return a;
}

void transport2d(const std::string& kase, const std::string& form, const std::vector<std::string>& specs, PetscInt N,
                 Real cfl, const std::string& profile)
{
    const Flow flow{kase == "rotation"};
    if (!flow.rotation && kase != "deform") throw std::invalid_argument("unknown case " + kase);
    const bool density = form == "density", ratio = form == "ratio", scalar = form == "scalar",
               oneform = form == "oneform";
    if (!(density || ratio || scalar || oneform)) throw std::invalid_argument("unknown form " + form);
    const bool mix = (density || scalar) && !flow.rotation;
    const Real h = Real(1) / Real(N);
    const Real T = flow.period();
    const int steps = int(std::ceil(T * flow.umax() / (cfl * h) - 1e-9));
    const Real dt = T / steps;
    PetscPrintf(PETSC_COMM_WORLD, "# 2D %s, %s, N = %d, CFL %.3f (%d SSP-RK3 steps)\n%-28s %-10s %-10s %-10s %-10s %-10s",
                kase.c_str(), form.c_str(), int(N), dt * flow.umax() / h, steps, "recon", "L1", "L2", "Linf", "min",
                "max");
    if (mix) PetscPrintf(PETSC_COMM_WORLD, " %-10s %-10s %-10s", "l_r", "l_u", "l_o");
    if (!oneform) PetscPrintf(PETSC_COMM_WORLD, " %-10s", "excursion");
    PetscPrintf(PETSC_COMM_WORLD, "\n");
    const GridMapping mapping = density || ratio ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
    const int k = density || ratio ? 2 : scalar ? 0 : 1;
    const Orientation O = density || ratio ? Orientation::Twisted : Orientation::Straight;
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true}, mapping,
                                               s->stencil_width() + 1);
        const SpacePtr XS = M->space(1, Orientation::Twisted), V = M->space(k, O);
        const auto vfield = [&](Real t) {
            return XS->from_vector_field(
                [&flow, t](std::span<const Real> x, std::span<Scalar> v) {
                    Real u[2];
                    flow(t, x[0], x[1], u);
                    v[0] = u[0];
                    v[1] = u[1];
                },
                FieldKind::NMinusOneForm, {6});
        };
        auto fn = [](Real (*f)(Real, Real)) {
            return [f](std::span<const Real> x, std::span<Scalar> v) { v[0] = f(x[0], x[1]); };
        };
        const FormFunction rho_f = [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]) * std::sin(2 * test::pi * x[1]);
        };
        const FormFunction ratio_s = [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = (1 + 0.5 * std::sin(2 * test::pi * x[0]) * std::sin(2 * test::pi * x[1])) * leveque(x[0], x[1]);
        };
        const FormFunction hump_1form = [](std::span<const Real> x, std::span<Scalar> v) {
            const Real r = std::min(std::hypot(x[0] - 0.25, x[1] - 0.5) / 0.15, Real(1));
            const Real f = 0.25 * (1 + std::cos(test::pi * r));
            v[0] = f;
            v[1] = 0.5 * f;
        };
        const FormFunction q2_f = [](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = correlated(bells(x[0], x[1]));
        };
        // The transported forms: [0] the main one, [1] the carrier (ratio) or
        // the cosine bells (mixing), [2] the correlated tracer (mixing).
        std::vector<Form> q;
        if (density) q.push_back(V->from_function(fn(leveque), {8}));
        else if (ratio) {
            q.push_back(V->from_function(ratio_s, {8}));
            q.push_back(V->from_function(rho_f, {8}));
        }
        else if (scalar) q.push_back(V->from_function(fn(leveque)));
        else q.push_back(test::from_components(V, hump_1form, {8}));
        if (mix) {
            q.push_back(V->from_function(fn(bells), {8}));
            q.push_back(V->from_function(q2_f, {8}));
        }
        const std::vector<Form> q0 = [&] {
            std::vector<Form> c;
            for (const Form& f : q) c.push_back(f.copy());
            return c;
        }();
        Form carrier = ratio ? q[1].copy() : V->zeros();
        // The rates of every form at time t from the stage x.
        Form X = vfield(0);
        const Limits lv = limits(sp, V, dt);
        if (&spec == &specs.front() && k == 2)
            PetscPrintf(PETSC_COMM_WORLD, "# upwind Courant number (volume leaving a cell in a step): %.3f\n", emptied(X, V, dt));
        std::shared_ptr<const LieDerivative> L, Lmr;
        auto build = [&](Real t) {
            if (!flow.rotation || !L) {
                X = vfield(t);
                L = LieDerivative::create(X, V, s, lv.o);
                if (ratio && sp.mr) {
                    LieOptions lo;
                    lo.mixing_ratio = MixingRatio{&carrier, sp.lower, sp.upper};
                    Lmr = LieDerivative::create(X, V, s, lo);
                }
            }
        };
        Real excursion = -1e300;
        auto euler = [&](Real t, const std::vector<Form>& x, std::vector<Form>& y) {
            build(t);
            if (ratio) VecCopy(x[1].global_vec(), carrier.global_vec());
            for (std::size_t i = 0; i < x.size(); ++i) {
                const Form r = (i == 0 && Lmr) ? (*Lmr)(x[i]) : (*L)(x[i]);
                VecCopy(x[i].global_vec(), y[i].global_vec());
                y[i].axpy(-dt, r);
            }
            if (density || scalar)
                excursion = std::max(excursion, beyond_star(values(x[0]), values(y[0]), int(N), density ? 1 / (h * h) : 1));
            if (ratio)
                excursion = std::max(excursion, beyond_star(quotient(values(x[0]), values(x[1])),
                                                            quotient(values(y[0]), values(y[1])), int(N), 1));
        };
        std::vector<Form> a1, a2;
        for (const Form& f : q) {
            a1.push_back(f.copy());
            a2.push_back(f.copy());
        }
        for (int n = 0; n < steps; ++n) {
            const Real t = n * dt;
            euler(t, q, a1);
            euler(t + dt, a1, a2);
            for (std::size_t i = 0; i < q.size(); ++i) a2[i].scale(0.25).axpy(0.75, q[i]);
            euler(t + 0.5 * dt, a2, a1);
            for (std::size_t i = 0; i < q.size(); ++i) q[i].scale(Real(1) / 3).axpy(Real(2) / 3, a1[i]);
        }
        // Values: densities as cell averages, the ratio q = s / rho.
        const Real w = density || ratio ? 1 / (h * h) : 1;
        std::vector<Real> v = values(q[0]), v0 = values(q0[0]);
        if (ratio) {
            const std::vector<Real> r = values(q[1]), r0 = values(q0[1]);
            for (std::size_t j = 0; j < v.size(); ++j) {
                v[j] /= r[j];
                v0[j] /= r0[j];
            }
        } else
            for (std::size_t j = 0; j < v.size(); ++j) {
                v[j] *= w;
                v0[j] *= w;
            }
        const Norms e = norms(v, v0);
        Real mn = 1e300, mx = -1e300;
        for (Real x : v) {
            mn = std::min(mn, x);
            mx = std::max(mx, x);
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-28s %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e", spec.c_str(), e.l1, e.l2, e.linf,
                    mn, mx);
        if (mix) {
            std::vector<Real> b1 = values(q[1]), b2 = values(q[2]);
            for (std::size_t j = 0; j < b1.size(); ++j) {
                b1[j] *= w;
                b2[j] *= w;
            }
            const auto l = mixing(b1, b2);
            PetscPrintf(PETSC_COMM_WORLD, " %-10.3e %-10.3e %-10.3e", l[0], l[1], l[2]);
        }
        if (!oneform) PetscPrintf(PETSC_COMM_WORLD, " %-10.3e", excursion);
        PetscPrintf(PETSC_COMM_WORLD, "\n");
        if (!profile.empty() && !oneform) {
            std::string tag = spec;
            for (char& c : tag)
                if (c == ':' || c == '/') c = '-';
            std::ofstream f(profile + "-" + tag + ".txt");
            f << "# x y final\n";
            const Real off = scalar ? 0 : 0.5;
            for (std::size_t j = 0; j < v.size(); ++j)
                f << (Real(j % N) + off) * h << " " << (Real(j / N) + off) * h << " " << v[j] << "\n";
        }
    }
}

// Orders on smooth data: the density 1 + sin(2 pi x) / 2 (dim 1) or 1 + sin(2 pi x) sin(2 pi y) / 2 (dim 2, moved
// along the diagonal) for one period of the unit box with SSP-RK3 and a time step of order h^(5/3).
void smooth(const std::vector<std::string>& specs, PetscInt N0, int dim, int levels, Real cfl0)
{
    PetscPrintf(PETSC_COMM_WORLD,
                "# smooth density, %dD, SSP-RK3, dt ~ h^(5/3): L1 and max errors and rates\n"
                "%-28s %-6s %-10s %-6s %-10s %-6s\n",
                dim, "recon", "N", "L1", "rate", "Linf", "rate");
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        Real e1 = 0, ei = 0;
        for (int l = 0; l < levels; ++l) {
            const PetscInt N = N0 << l;
            const Real h = Real(1) / Real(N);
            const int steps = int(std::ceil(dim / (cfl0 * std::pow(Real(N0) / Real(N), Real(2) / 3) * h)));
            const Real dt = Real(1) / steps;
            const auto M = test::make_box_manifold(dim, {N, dim > 1 ? N : 1, 1}, {1, 1, 1}, {true, true, true},
                                                   GridMapping::twisted_on_primal(), s->stencil_width() + 1);
            const SpacePtr XS = M->space(dim - 1, Orientation::Twisted),
                           V = sp.zero ? M->space(0, Orientation::Straight) : M->space(dim, Orientation::Twisted);
            const Form X = XS->from_vector_field(
                [dim](std::span<const Real>, std::span<Scalar> v) { for (int a = 0; a < dim; ++a) v[a] = 1; },
                FieldKind::NMinusOneForm);
            const Limits lo = limits(sp, V, dt);
            const auto L = LieDerivative::create(X, V, s, lo.o);
            const Form a0 = V->from_function(
                [dim](std::span<const Real> x, std::span<Scalar> v) {
                    v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]) * (dim > 1 ? std::sin(2 * test::pi * x[1]) : 1);
                },
                {10});
            Form a = a0.copy(), r = V->zeros();
            auto stage = [&](const Form& x) {
                L->apply(x, r);
                Form y = x.copy();
                y.axpy(-dt, r);
                return y;
            };
            for (int n = 0; n < steps; ++n) {
                Form t = stage(stage(a));
                t.scale(0.25).axpy(0.75, a);
                a.scale(Real(1) / 3).axpy(Real(2) / 3, stage(t));
            }
            const std::vector<Real> v = values(a), v0 = values(a0);
            const Real cell = std::pow(h, dim), w = sp.zero ? 1 : 1 / cell;
            Real l1 = 0, li = 0;
            for (std::size_t j = 0; j < v.size(); ++j) {
                l1 += cell * w * std::abs(v[j] - v0[j]);
                li = std::max(li, w * std::abs(v[j] - v0[j]));
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-28s %-6d %-10.3e %-6.2f %-10.3e %-6.2f\n", spec.c_str(), int(N), l1,
                        l ? std::log2(e1 / l1) : 0.0, li, l ? std::log2(ei / li) : 0.0);
            e1 = l1;
            ei = li;
        }
    }
}

// ---- 3D deformational flow (J.5) ----

// LeVeque's 3D swirl (SIAM J. Numer. Anal. 33, 1996): u = 2 sin^2(pi x)
// sin(2 pi y) sin(2 pi z) g, v = -sin(2 pi x) sin^2(pi y) sin(2 pi z) g,
// w = -sin(2 pi x) sin(2 pi y) sin^2(pi z) g, g = cos(pi t / T), T = 1.5,
// divergence free; a sphere of ones (radius 0.15 at (0.35, 0.35, 0.35)) and
// a cosine bell (radius 0.15 at (0.65, 0.65, 0.35), peak 1) on zero.
void transport3d(const std::vector<std::string>& specs, PetscInt N, Real cfl)
{
    const Real h = Real(1) / Real(N), T = 1.5, umax = 2;
    const int steps = int(std::ceil(T * umax / (cfl * h) - 1e-9));
    const Real dt = T / steps;
    PetscPrintf(PETSC_COMM_WORLD, "# 3D deform, density, N = %d, CFL %.3f (%d SSP-RK3 steps)\n%-28s %-10s %-10s %-10s %-10s %-10s %-8s\n",
                int(N), dt * umax / h, steps, "recon", "L1", "L2", "Linf", "min", "max", "seconds");
    const FormFunction init = [](std::span<const Real> x, std::span<Scalar> v) {
        const Real rs = std::hypot(std::hypot(x[0] - 0.35, x[1] - 0.35), x[2] - 0.35) / 0.15;
        const Real rb = std::hypot(std::hypot(x[0] - 0.65, x[1] - 0.65), x[2] - 0.35) / 0.15;
        v[0] = rs <= 1 ? 1 : rb < 1 ? 0.5 * (1 + std::cos(test::pi * rb)) : 0;
    };
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        const auto M = test::make_box_manifold(3, {N, N, N}, {1, 1, 1}, {true, true, true},
                                               GridMapping::twisted_on_primal(), s->stencil_width() + 1);
        const SpacePtr XS = M->space(2, Orientation::Twisted), V = M->space(3, Orientation::Twisted);
        // The flux at t = 0; it scales with cos(pi t / T).
        const Form X0 = XS->from_vector_field(
            [](std::span<const Real> x, std::span<Scalar> v) {
                const Real sx = std::sin(test::pi * x[0]), sy = std::sin(test::pi * x[1]),
                           sz = std::sin(test::pi * x[2]);
                const Real s2x = std::sin(2 * test::pi * x[0]), s2y = std::sin(2 * test::pi * x[1]),
                           s2z = std::sin(2 * test::pi * x[2]);
                v[0] = 2 * sx * sx * s2y * s2z;
                v[1] = -s2x * sy * sy * s2z;
                v[2] = -s2x * s2y * sz * sz;
            },
            FieldKind::NMinusOneForm, {4});
        const Limits lo = limits(sp, V, dt);
        Form q = V->from_function(init, {6});
        const Form q0 = q.copy();
        Form a1 = q.copy(), a2 = q.copy();
        const auto t0 = std::chrono::steady_clock::now();
        auto euler = [&](Real t, const Form& x, Form& y) {
            Form X = X0.copy();
            X.scale(std::cos(test::pi * t / T));
            const Form r = (*LieDerivative::create(X, V, s, lo.o))(x);
            VecCopy(x.global_vec(), y.global_vec());
            y.axpy(-dt, r);
        };
        for (int n = 0; n < steps; ++n) {
            const Real t = n * dt;
            euler(t, q, a1);
            euler(t + dt, a1, a2);
            a2.scale(0.25).axpy(0.75, q);
            euler(t + 0.5 * dt, a2, a1);
            q.scale(Real(1) / 3).axpy(Real(2) / 3, a1);
        }
        const Real secs = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
        std::vector<Real> v = values(q), v0 = values(q0);
        const Real w = 1 / (h * h * h);
        for (std::size_t j = 0; j < v.size(); ++j) {
            v[j] *= w;
            v0[j] *= w;
        }
        const Norms e = norms(v, v0);
        Real mn = 1e300, mx = -1e300;
        for (Real x : v) {
            mn = std::min(mn, x);
            mx = std::max(mx, x);
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-28s %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e %-8.1f\n", spec.c_str(), e.l1, e.l2,
                    e.linf, mn, mx, secs);
    }
}

// ---- curvilinear transport (J.7) ----

Real jitter_unit(std::uint64_t a, std::uint64_t b, std::uint64_t c)
{
    std::uint64_t z = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull) * 0xBF58476D1CE4E5B9ull ^
                      (c + 0x94D049BB133111EBull) * 0xD6E8FEB86969D7Bull;
    z ^= z >> 31;
    z *= 0xBF58476D1CE4E5B9ull;
    z ^= z >> 29;
    return Real(z >> 11) * Real(0x1.0p-53) * 2 - 1;
}

// The slotted cylinder, cone and hump (radius 0.35) on the annulus 1 <= r <= 2.
Real annulus_data(Real x, Real y)
{
    const Real r0 = 0.35;
    auto r = [&](Real cx, Real cy) { return std::hypot(x - cx, y - cy) / r0; };
    if (r(1.5, 0) <= 1 && (std::abs(y) >= 0.06 || x >= 1.75)) return 1;
    if (r(-1.5, 0) <= 1) return 1 - r(-1.5, 0);
    if (r(0, 1.5) <= 1) return 0.25 * (1 + std::cos(test::pi * r(0, 1.5)));
    return 0;
}

std::shared_ptr<const DiscreteManifold> curvilinear_manifold(const std::string& geo, PetscInt N, int width)
{
    namespace mp = test::mapped;
    const GridMapping m = GridMapping::twisted_on_primal();
    if (geo == "annulus") {
        const PetscInt Nr = std::max<PetscInt>(8, N / 6);
        return mp::analytic_manifold(2, {false, true, true}, [](auto& o) {
            o.map = mp::polar(2);
            o.jacobian = mp::per_point(2, [](const Real* xi, Real* J) {
                J[0] = std::cos(xi[1]);
                J[1] = -xi[0] * std::sin(xi[1]);
                J[2] = std::sin(xi[1]);
                J[3] = xi[0] * std::cos(xi[1]);
            }, 4);
            o.origin[0] = 1;
            o.lengths[0] = 1;
            o.lengths[1] = 2 * test::pi;
        }, {Nr, N, 1}, m, width);
    }
    if (geo == "wavy")
        return mp::polynomial_manifold(2, {true, true, true}, mp::per_point(2, [](const Real* xi, Real* x) {
            x[0] = xi[0] + 0.05 * std::sin(2 * test::pi * xi[1]);
            x[1] = xi[1] + 0.05 * std::sin(2 * test::pi * xi[0]);
        }, 2), [](auto& o) { o.degree = 2; }, {N, N, 1}, m, width);
    if (geo == "jitter")
        return mp::polynomial_manifold(2, {true, true, true}, mp::per_point(2, [N](const Real* xi, Real* x) {
            std::uint64_t i[2];
            for (int b = 0; b < 2; ++b) i[b] = std::uint64_t(((std::lround(xi[b] * N) % N) + N) % N);
            for (int a = 0; a < 2; ++a) x[a] = xi[a] + 0.25 / Real(N) * jitter_unit(i[0] + 7 * a, i[1], 0);
        }, 2), [](auto& o) { o.degree = 1; }, {N, N, 1}, m, width);
    if (geo == "cartesian") return test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true}, m, width);
    throw std::invalid_argument("unknown geometry " + geo);
}

// Implicit midpoint on 2D blocks (benchmark J.6 on block stencils): the
// solid-body rotation of a twisted 2-form (profile "bells", the two cosine
// bells, or "leveque", the slotted cylinder, cone and hump) on the periodic
// unit square, N^2 cells, one revolution at the given CFL number (of the
// largest speed), each step solved as in implicit_midpoint() with Picard,
// Newton and Newton with backtracking. Reports iterations per step, the
// steps not converged in 30 iterations, L1 (relative), min, max and the
// wall time.
void implicit2d(const std::vector<std::string>& specs, PetscInt N, Real cfl, const std::string& profile)
{
    const Flow flow{true};
    const Real h = Real(1) / Real(N);
    const int steps = int(std::ceil(flow.period() * flow.umax() / (cfl * h) - 1e-9));
    const Real dt = flow.period() / steps;
    const bool bell = profile != "leveque";
    PetscPrintf(PETSC_COMM_WORLD,
                "# implicit midpoint, 2D rotation, %s, N = %d, CFL %.3f (%d steps), tolerance 1e-10\n"
                "%-34s %-9s %-7s %-7s %-7s %-10s %-10s %-10s %-8s\n",
                bell ? "cosine bells" : "LeVeque", int(N), dt * flow.umax() / h, steps, "recon", "jac", "iters",
                "max", "failed", "L1", "min", "max", "time[s]");
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true},
                                               GridMapping::twisted_on_primal(), s->stencil_width() + 1);
        const SpacePtr XS = M->space(1, Orientation::Twisted), V = M->space(2, Orientation::Twisted);
        const Form X = XS->from_vector_field(
            [&flow](std::span<const Real> x, std::span<Scalar> v) {
                Real u[2];
                flow(0, x[0], x[1], u);
                v[0] = u[0];
                v[1] = u[1];
            },
            FieldKind::NMinusOneForm, {6});
        const auto L = LieDerivative::create(X, V, s);
        const Form a0 = V->from_function(
            [bell](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = bell ? bells(x[0], x[1]) : leveque(x[0], x[1]);
            },
            {8});
        for (const int method : {0, 1, 2}) {
            const char* label = implicit_label(method);
            if (method > 0 && !L->has_exact_jacobian()) {
                if (method == 1)
                    PetscPrintf(PETSC_COMM_WORLD, "%-34s %-9s (no exact Jacobian)\n", spec.c_str(), "Newton");
                continue;
            }
            Form a = a0.copy();
            const ImplicitStats st = implicit_steps(*L, V, a, dt, steps, method);
            if (st.diverged) {
                PetscPrintf(PETSC_COMM_WORLD, "%-34s %-9s diverged\n", spec.c_str(), label);
                continue;
            }
            std::vector<Real> v = values(a), v0 = values(a0);
            Real mn = 1e300, mx = -1e300;
            for (std::size_t j = 0; j < v.size(); ++j) {
                v[j] /= h * h;
                v0[j] /= h * h;
                mn = std::min(mn, v[j]);
                mx = std::max(mx, v[j]);
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-34s %-9s %-7.2f %-7d %-7d %-10.3e %-10.3e %-10.3e %-8.2f\n",
                        spec.c_str(), label, double(st.total) / steps, st.most, st.failed, norms(v, v0).l1, mn, mx,
                        st.secs);
        }
    }
}

void curvilinear(const std::string& geo, const std::string& form, const std::vector<std::string>& specs, PetscInt N,
                 Real cfl)
{
    const bool annulus = geo == "annulus", uniform = form == "uniform";
    if (!uniform && form != "density") throw std::invalid_argument("unknown form " + form);
    const Real T = annulus ? 1 : 1.5;
    const Real umax = annulus ? 4 * test::pi : 1;
    PetscPrintf(PETSC_COMM_WORLD, "# curvilinear %s, %s, N = %d, CFL %.2f\n%-36s %-10s %-10s %-10s %-10s %-10s\n",
                geo.c_str(), form.c_str(), int(N), cfl, "recon", "L1", uniform ? "L(1)" : "L2", "Linf", "min", "max");
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        const auto M = curvilinear_manifold(geo, N, s->stencil_width() + 1);
        const SpacePtr V = M->space(2, Orientation::Twisted), P = M->space(0, Orientation::Twisted);
        // psi at t = 0; the swirl scales with cos(pi t / T).
        const Form psi = P->from_function([annulus](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = annulus ? -test::pi * (x[0] * x[0] + x[1] * x[1])
                           : std::pow(std::sin(test::pi * x[0]) * std::sin(test::pi * x[1]), 2) / test::pi;
        });
        Form X0 = (*ExteriorDerivative::create(P))(psi);
        // The orientation of d psi against the flux of the velocity field.
        const Form Xv = X0.space_ptr()->from_vector_field(
            [annulus](std::span<const Real> x, std::span<Scalar> v) {
                if (annulus) {
                    v[0] = -2 * test::pi * x[1];
                    v[1] = 2 * test::pi * x[0];
                } else {
                    v[0] = std::pow(std::sin(test::pi * x[0]), 2) * std::sin(2 * test::pi * x[1]);
                    v[1] = -std::pow(std::sin(test::pi * x[1]), 2) * std::sin(2 * test::pi * x[0]);
                }
            },
            FieldKind::NMinusOneForm, {6});
        if (test::dot(X0, Xv) < 0) X0.scale(-1);
        const Form area = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, {6});
        Real amin = 1e300;
        for (Real a : values(area)) amin = std::min(amin, a);
        MPI_Allreduce(MPI_IN_PLACE, &amin, 1, MPIU_REAL, MPI_MIN, PETSC_COMM_WORLD);
        const int steps = int(std::ceil(T * umax / (cfl * std::sqrt(amin)) - 1e-9));
        const Real dt = T / steps;
        Form q = uniform ? area.copy()
                         : V->from_function([annulus](std::span<const Real> x, std::span<Scalar> v) {
                               v[0] = annulus ? annulus_data(x[0], x[1])
                                              : leveque(x[0] - std::floor(x[0]), x[1] - std::floor(x[1]));
                           }, {8});
        const Form q0 = q.copy();
        Form X = X0.copy();
        std::shared_ptr<const LieDerivative> L;
        auto rate = [&](Real t, const Form& x) {
            if (!L || !annulus) {
                VecCopy(X0.global_vec(), X.global_vec());
                if (!annulus) X.scale(std::cos(test::pi * t / T));
                L = LieDerivative::create(X, V, s);
            }
            return (*L)(x);
        };
        Real l_one = 0;
        if (uniform) {
            // |L_X rho| at t = 0 per area, relative to the largest outflow per area.
            const std::vector<Real> r = values(rate(0, q)), a = values(area);
            Real mx = 0;
            for (std::size_t j = 0; j < r.size(); ++j) mx = std::max(mx, std::abs(r[j]) / a[j]);
            MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
            l_one = mx * std::sqrt(amin) / umax;
        }
        Form a1 = q.copy(), a2 = q.copy();
        for (int n = 0; n < steps; ++n) {
            const Real t = n * dt;
            VecCopy(q.global_vec(), a1.global_vec());
            a1.axpy(-dt, rate(t, q));
            VecCopy(a1.global_vec(), a2.global_vec());
            a2.axpy(-dt, rate(t + dt, a1));
            a2.scale(0.25).axpy(0.75, q);
            VecCopy(a2.global_vec(), a1.global_vec());
            a1.axpy(-dt, rate(t + 0.5 * dt, a2));
            q.scale(Real(1) / 3).axpy(Real(2) / 3, a1);
        }
        // Physical cell averages; area-weighted norms.
        std::vector<Real> v = values(q), v0 = values(q0);
        const std::vector<Real> a = values(area);
        Real e1 = 0, e2 = 0, ei = 0, n1 = 0, n2 = 0, ni = 0, mn = 1e300, mx = -1e300;
        for (std::size_t j = 0; j < v.size(); ++j) {
            v[j] /= a[j];
            v0[j] /= a[j];
            const Real e = std::abs(v[j] - v0[j]);
            e1 += a[j] * e;
            e2 += a[j] * e * e;
            ei = std::max(ei, e);
            n1 += a[j] * std::abs(v0[j]);
            n2 += a[j] * v0[j] * v0[j];
            ni = std::max(ni, std::abs(v0[j]));
            mn = std::min(mn, v[j]);
            mx = std::max(mx, v[j]);
        }
        Real sums[4] = {e1, e2, n1, n2}, maxs[4] = {ei, ni, mx, -mn};
        MPI_Allreduce(MPI_IN_PLACE, sums, 4, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, maxs, 4, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
        PetscPrintf(PETSC_COMM_WORLD, "%-36s %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e\n", spec.c_str(), sums[0] / sums[2],
                    uniform ? l_one : std::sqrt(sums[1] / sums[3]), maxs[0] / maxs[1], -maxs[3], maxs[2]);
    }
}

// ---- Cost (J.8) ----

// Best-of time in seconds of f(): repeats until 0.5 s have passed (at least 3 runs).
template<class F>
double best_time(F&& f)
{
    f(); // warm-up (tables, caches)
    double best = 1e300, total = 0;
    for (int run = 0; run < 3 || total < 0.5; ++run) {
        const auto start = std::chrono::steady_clock::now();
        f();
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, t);
        total += t;
        if (run > 200) break;
    }
    return best;
}

void cost(const std::vector<std::string>& specs, PetscInt N, int dim)
{
    PetscPrintf(PETSC_COMM_WORLD,
                "# cost, %dD periodic, N = %d (%d cells), best of repeated runs; ratio to the first apply\n"
                "%-34s %-10s %-7s %-12s %-7s %-12s %-7s\n",
                dim, int(N), int(dim == 2 ? N * N : N * N * N), "recon", "apply[ms]", "ratio", "picard[ms]",
                "ratio", "exact[ms]", "ratio");
    double base = 0;
    for (const auto& spec : specs) {
        const Spec2 sp = parse2(spec);
        const auto s = ExtrusionScheme::create(sp.o);
        const auto M = test::make_box_manifold(dim, {N, N, dim == 3 ? N : 1}, {1, 1, 1}, {true, true, true},
                                               GridMapping::twisted_on_primal(), s->stencil_width() + 1);
        const SpacePtr XS = M->space(dim - 1, Orientation::Twisted),
                       V = sp.zero ? M->space(0, Orientation::Straight) : M->space(dim, Orientation::Twisted);
        const Form X = XS->from_vector_field(
            [dim](std::span<const Real> x, std::span<Scalar> v) {
                for (int i = 0; i < dim; ++i) v[i] = 1 + 0.5 * std::sin(2 * test::pi * x[(i + 1) % dim]);
            },
            FieldKind::NMinusOneForm, {6});
        const Limits lo = limits(sp, V, 0.8 / emptied(X, X.space().manifold().space(dim, Orientation::Twisted), 1));
        const auto L = LieDerivative::create(X, V, s, lo.o);
        const Form a = V->from_function(
            [dim](std::span<const Real> x, std::span<Scalar> v) {
                if (dim == 2) {
                    v[0] = leveque(x[0], x[1]);
                    return;
                }
                const Real rs = std::hypot(std::hypot(x[0] - 0.35, x[1] - 0.35), x[2] - 0.35) / 0.15;
                const Real rb = std::hypot(std::hypot(x[0] - 0.65, x[1] - 0.65), x[2] - 0.35) / 0.15;
                v[0] = rs <= 1 ? 1 : rb < 1 ? 0.5 * (1 + std::cos(test::pi * rb)) : 0;
            },
            {4});
        Form r = V->zeros();
        const double ta = best_time([&] { L->apply(a, r); });
        const double tp = best_time([&] {
            Mat A = L->approximate_jacobian(a)->assemble(MATAIJ);
            MatDestroy(&A);
        });
        double te = -1;
        if (L->has_exact_jacobian())
            te = best_time([&] {
                Mat A = L->jacobian(a)->assemble(MATAIJ);
                MatDestroy(&A);
            });
        if (base == 0) base = ta;
        if (te < 0)
            PetscPrintf(PETSC_COMM_WORLD, "%-34s %-10.3f %-7.2f %-12.3f %-7.2f %-12s %-7s\n", spec.c_str(), 1e3 * ta,
                        ta / base, 1e3 * tp, tp / base, "-", "-");
        else
            PetscPrintf(PETSC_COMM_WORLD, "%-34s %-10.3f %-7.2f %-12.3f %-7.2f %-12.3f %-7.2f\n", spec.c_str(),
                        1e3 * ta, ta / base, 1e3 * tp, tp / base, 1e3 * te, te / base);
    }
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        int size;
        MPI_Comm_size(PETSC_COMM_WORLD, &size);
        const std::string mode = argc > 1 ? argv[1] : "";
        const auto specs = test::split_specs(argc > 2 ? argv[2] : "upwind,centered,weno3,weno5");
        if (size != 1) PetscPrintf(PETSC_COMM_WORLD, "run on one rank\n");
        else if (mode == "critical") critical(specs, argc > 3 ? std::atoi(argv[3]) : 10);
        else if (mode == "spectral") spectral(specs, argc > 3 ? std::atoi(argv[3]) : 64);
        else if (mode == "jiangshu")
            jiangshu(specs, argc > 3 ? std::atoi(argv[3]) : 200, argc > 4 ? std::atoi(argv[4]) : 1,
                     argc > 5 ? std::atof(argv[5]) : 0.4, argc > 6 ? argv[6] : "");
        else if (mode == "transport2d" && argc > 4)
            transport2d(argv[2], argv[3], test::split_specs(argv[4]), argc > 5 ? std::atoi(argv[5]) : 100,
                        argc > 6 ? std::atof(argv[6]) : 0.4, argc > 7 ? argv[7] : "");
        else if (mode == "transport3d" && argc > 2)
            transport3d(specs, argc > 3 ? std::atoi(argv[3]) : 32, argc > 4 ? std::atof(argv[4]) : 0.4);
        else if (mode == "smooth")
            smooth(specs, argc > 3 ? std::atoi(argv[3]) : 40, argc > 4 ? std::atoi(argv[4]) : 1,
                   argc > 5 ? std::atoi(argv[5]) : 4, argc > 6 ? std::atof(argv[6]) : 0.4);
        else if (mode == "implicit")
            implicit_midpoint(specs, argc > 3 ? std::atoi(argv[3]) : 200, argc > 4 ? std::atof(argv[4]) : 1.0,
                              argc > 5 ? std::atoi(argv[5]) : 1, argc > 6 ? argv[6] : "jiangshu");
        else if (mode == "implicit2d" && argc > 2)
            implicit2d(specs, argc > 3 ? std::atoi(argv[3]) : 48, argc > 4 ? std::atof(argv[4]) : 1.0,
                       argc > 5 ? argv[5] : "bells");
        else if (mode == "curvilinear" && argc > 4)
            curvilinear(argv[2], argv[3], test::split_specs(argv[4]), argc > 5 ? std::atoi(argv[5]) : 64,
                        argc > 6 ? std::atof(argv[6]) : 0.4);
        else if (mode == "cost" && argc > 2)
            cost(specs, argc > 3 ? std::atoi(argv[3]) : 128, argc > 4 ? std::atoi(argv[4]) : 2);
        else PetscPrintf(PETSC_COMM_WORLD, "usage: %s critical|spectral|jiangshu|smooth <specs> [...] | transport2d <case> <form> <specs> [...] | curvilinear <geometry> <form> <specs> [N] [cfl] | transport3d <specs> [N] [cfl] | implicit <specs> [N] [cfl] [periods] [profile] | implicit2d <specs> [N] [cfl] [profile] | cost <specs> [N] [dim]\n", argv[0]);
    }
    PetscFinalize();
    return 0;
}
