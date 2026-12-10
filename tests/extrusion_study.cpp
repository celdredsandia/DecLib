// Comparison study of the extrusion reconstructions on 1D periodic grids
// (benchmarks J.1 to J.3 of the reconstruction study). Not part of CTest;
// run on one rank as
//
//     ./build/tests/declib_extrusion_study critical <specs> [N]
//     ./build/tests/declib_extrusion_study spectral <specs> [N]
//     ./build/tests/declib_extrusion_study jiangshu <specs> [N] [periods] [cfl] [profile]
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
//
// Time stepping lives in this driver: the library has none.
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "recon_spec.hpp"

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
        const auto s = scheme(spec);
        const Setup S = setup(N, s->stencil_width() + 1);
        const auto L = LieDerivative::create(S.X, S.V, s);
        const Form a0 = S.V->from_function(shifted(jiang_shu), {16});
        Form a = a0.copy(), r = S.V->zeros();
        auto stage = [&](Form& y, const Form& x) { // y = x - dt L(x)
            L->apply(x, r);
            y = x.copy();
            y.axpy(-dt, r);
        };
        Form a1 = S.V->zeros(), a2 = S.V->zeros(), t = S.V->zeros();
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
            const Real u = v[j] / h, u0 = v0[j] / h;
            l1 += h * std::abs(u - u0) / domain_length;
            linf = std::max(linf, std::abs(u - u0));
            mx = std::max(mx, u);
            mn = std::min(mn, u);
            tv += std::abs(v[(j + 1) % n] - v[j]) / h;
            tv0 += std::abs(v0[(j + 1) % n] - v0[j]) / h;
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-16s %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e\n", spec.c_str(), l1, linf, mx - 1,
                    -mn, tv - tv0);
        if (!profile.empty()) {
            std::string tag = spec;
            for (char& c : tag)
                if (c == ':') c = '-';
            std::ofstream f(profile + "-" + tag + ".txt");
            f << "# x final initial\n";
            for (std::size_t j = 0; j < n; ++j) f << -1 + (Real(j) + 0.5) * h << " " << v[j] / h << " " << v0[j] / h << "\n";
        }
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
        else PetscPrintf(PETSC_COMM_WORLD, "usage: %s critical|spectral|jiangshu <specs> [...]\n", argv[0]);
    }
    PetscFinalize();
    return 0;
}
