// Study of reference states (ReferenceState) on shallow water over
// bathymetry, 1D and 2D periodic grids. Not part of CTest; run on one rank
// as
//
//     ./build/tests/declib_well_balanced_study lake  <dim> <N> <specs> [bathymetry] [T]
//     ./build/tests/declib_well_balanced_study pulse <dim> <N> <specs> [bathymetry] [eps] [shape] [factor] [profile]
//     ./build/tests/declib_well_balanced_study cost  <dim> <N> <specs>
//
// with <specs> a comma-separated list of reconstruction specs
// (recon_spec.hpp). Every spec runs without and with a reference state.
//
// The model is the velocity form of shallow water on
// GridMapping::twisted_on_primal(): the depth h a twisted n-form (primal
// cells), the velocity u a straight 1-form (dual edges), the bathymetry b
// and the Bernoulli function B straight 0-forms (cell centres):
//
//     h_t = -d i_V h,   V = *u (the velocity flux, primal faces)
//     u_t = -d B,       B = g (*h + b) + K,  K = 1/2 *(u ^ *u)
//
// with the extrusion interior product of the spec (the mass flux i_V h)
// and the adjoint cup product for the kinetic energy. u_t = -d B keeps
// du = 0, so for the irrotational states here the rotational term of the
// full equations is zero and left out. With a reference the interior
// product reconstructs h - h_ref, h_ref = *(H0 - b) the depth of the lake
// at rest with surface H0 = 1.
//
// - lake: the lake at rest, with the cells set from the centre values
//   (h = *(H0 - b), a discrete equilibrium) and from the de Rham map of the
//   continuous depth. Prints the residual max |u_t| at rest and max |u|
//   and max |surface - H0| after time T (default 0.5) of SSP-RK3.
// - pulse: LeVeque's perturbed lake (JCP 146, 1998): surface 1 + eps on
//   1.1 < x < 1.2 (shape hat, default eps 1e-3), or 1 + eps times a
//   Gaussian of width 0.05 centred at 1.15 (shape smooth), on [0, 2]
//   (x [0, 1] in 2D), up to t = 0.2 (0.4 in 2D); the L1 and max errors of
//   the surface against WENO5-Z (fixed epsilon) with a reference on a grid
//   `factor` times finer (default 8 in 1D, 4 in 2D), relative to eps, and
//   the total variation of the surface over that of the fine solution.
//   With a profile prefix, writes "<profile>-<spec>[+ref].txt" (x, surface
//   - 1, fine surface - 1) along y = 1/2.
// - cost: seconds per apply of the interior product i_V h, without and
//   with a reference, and their ratio.
//
// Bathymetries: bump (LeVeque's cosine bump on 1.4 < x < 1.6; a Gaussian
// ridge in 2D), step (0.25 on 1.4 < x < 1.6), rough (0.1 plus a square
// wave of amplitude 0.05 and period 0.04 on 1.3 < x < 1.7). The edges of
// step sit on cell edges for N a multiple of 5, those of rough for N a
// multiple of 50.
//
// Time stepping lives in this driver: the library has none.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

constexpr Real gravity = 9.812;
constexpr Real H0 = 1;

std::shared_ptr<const ExtrusionScheme> scheme(const std::string& spec)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    return ExtrusionScheme::create(o);
}

std::function<Real(Real, Real)> bathymetry(const std::string& name, int dim)
{
    if (name == "bump") {
        if (dim == 1)
            return [](Real x, Real) { return std::abs(x - 1.5) < 0.1 ? 0.25 * (std::cos(10 * test::pi * (x - 1.5)) + 1) : 0.0; };
        return [](Real x, Real y) { return 0.8 * std::exp(-5 * (x - 0.9) * (x - 0.9) - 50 * (y - 0.5) * (y - 0.5)); };
    }
    if (name == "step") return [](Real x, Real) { return x > 1.4 && x < 1.6 ? 0.25 : 0.0; };
    if (name == "rough")
        return [](Real x, Real) {
            if (x <= 1.3 || x >= 1.7) return 0.0;
            return 0.1 + (std::fmod(x - 1.3, 0.04) < 0.02 ? 0.05 : -0.05);
        };
    throw std::invalid_argument("unknown bathymetry " + name);
}

// The model on a periodic box [0, 2] x [0, 1] with N cells per unit length.
struct Model {
    int dim;
    PetscInt N;
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr H, U, V, B;
    OpPtr star_u, star_h, star_b, d_v, d_b;
    std::shared_ptr<const Wedge> wedge;
    std::shared_ptr<const InteriorProduct> ip;
    Form b, href;

    Model(int dim_, PetscInt N_, const std::string& bathy, int width)
        : dim(dim_), N(N_),
          M(test::make_box_manifold(dim_, {2 * N_, N_, 1}, {2, 1, 1}, {true, true, true},
                                    GridMapping::twisted_on_primal(), width)),
          H(M->space(dim, Orientation::Twisted)), U(M->space(1, Orientation::Straight)),
          V(M->space(dim - 1, Orientation::Twisted)), B(M->space(0, Orientation::Straight)),
          star_u(HodgeStar::create(U)), star_h(HodgeStar::create(H)), star_b(HodgeStar::create(B)),
          d_v(ExteriorDerivative::create(V)), d_b(ExteriorDerivative::create(B)),
          wedge(Wedge::create(U, V, AdjointCup::create())), b(B->zeros()), href(H->zeros())
    {
        const auto f = bathymetry(bathy, dim);
        b = B->from_function([f](std::span<const Real> x, std::span<Scalar> v) { v[0] = f(x[0], x.size() > 1 ? x[1] : 0.5); });
        Form depth = B->zeros();
        VecSet(depth.global_vec(), H0);
        depth.axpy(-1, b);
        href = (*star_b)(depth);
    }

    // The interior product of a spec, with or without the reference.
    void use(const std::shared_ptr<const ExtrusionScheme>& s, bool reference)
    {
        ip = reference ? InteriorProduct::create(V, H, s, ReferenceState{&href}) : InteriorProduct::create(V, H, s);
    }

    // The surface *h + b at the cell centres.
    Form surface(const Form& h) const
    {
        Form s = (*star_h)(h);
        s.axpy(1, b);
        return s;
    }

    void rhs(const Form& h, const Form& u, Form& ht, Form& ut) const
    {
        const Form flux = (*star_u)(u);
        d_v->apply((*ip)(flux, h), ht);
        ht.scale(-1);
        Form Bf = surface(h);
        Bf.scale(gravity);
        Bf.axpy(0.5, (*star_h)((*wedge)(u, flux)));
        d_b->apply(Bf, ut);
        ut.scale(-1);
    }

    // One SSP-RK3 step.
    void step(Form& h, Form& u, Real dt) const
    {
        Form ht = H->zeros(), ut = U->zeros();
        auto euler = [&](const Form& h0, const Form& u0, Form& h1, Form& u1) {
            rhs(h0, u0, ht, ut);
            h1 = h0.copy();
            h1.axpy(dt, ht);
            u1 = u0.copy();
            u1.axpy(dt, ut);
        };
        Form h1 = H->zeros(), u1 = U->zeros(), h2 = H->zeros(), u2 = U->zeros(), h3 = H->zeros(), u3 = U->zeros();
        euler(h, u, h1, u1);
        euler(h1, u1, h2, u2);
        h2.scale(0.25).axpy(0.75, h);
        u2.scale(0.25).axpy(0.75, u);
        euler(h2, u2, h3, u3);
        h.scale(Real(1) / 3).axpy(Real(2) / 3, h3);
        u.scale(Real(1) / 3).axpy(Real(2) / 3, u3);
    }

    Real dx() const { return Real(1) / Real(N); }
};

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

struct Variant {
    std::string spec;
    bool reference;
    std::string label() const { return spec + (reference ? "+ref" : ""); }
};

std::vector<Variant> variants(const std::vector<std::string>& specs)
{
    std::vector<Variant> v;
    for (const auto& s : specs) {
        v.push_back({s, false});
        if (s != "centered") v.push_back({s, true});
    }
    return v;
}

int width_of(const std::vector<std::string>& specs)
{
    int w = 1;
    for (const auto& s : specs) w = std::max(w, scheme(s)->stencil_width() + 1);
    return w;
}

void lake(int dim, PetscInt N, const std::vector<std::string>& specs, const std::string& bathy, Real T)
{
    PetscPrintf(PETSC_COMM_WORLD, "# lake at rest, %dD, N = %d, %s bathymetry, T = %.2f\n%-22s %-8s %-10s %-10s %-10s\n", dim,
                int(N), bathy.c_str(), double(T), "recon", "cells", "|u_t|", "|u|(T)", "|eta|(T)");
    Model m(dim, N, bathy, width_of(specs));
    const auto f = bathymetry(bathy, dim);
    const Form h_derham = m.H->from_function(
        [f](std::span<const Real> x, std::span<Scalar> v) { v[0] = H0 - f(x[0], x.size() > 1 ? x[1] : 0.5); }, {8});
    const Real dt = 0.4 * m.dx() / std::sqrt(gravity * H0);
    const int steps = int(std::ceil(T / dt));
    for (const auto& var : variants(specs)) {
        m.use(scheme(var.spec), var.reference);
        for (int c = 0; c < 2; ++c) {
            Form h = (c == 0 ? m.href : h_derham).copy(), u = m.U->zeros();
            Form ht = m.H->zeros(), ut = m.U->zeros();
            m.rhs(h, u, ht, ut);
            const Real r0 = ut.norm_max();
            for (int s = 0; s < steps; ++s) m.step(h, u, T / steps);
            Form eta = m.surface(h);
            VecShift(eta.global_vec(), -H0);
            PetscPrintf(PETSC_COMM_WORLD, "%-22s %-8s %-10.2e %-10.2e %-10.2e\n", var.label().c_str(),
                        c == 0 ? "centre" : "deRham", double(r0), double(u.norm_max() / (m.dx())),
                        double(eta.norm_max()));
        }
    }
}

// Runs the pulse to time T and returns the surface minus H0 at the cell centres.
std::vector<Real> run_pulse(Model& m, Real eps, bool smooth, Real T)
{
    const auto lo = 1.1, hi = 1.2;
    Form depth = m.B->from_function([eps, lo, hi, smooth](std::span<const Real> x, std::span<Scalar> v) {
        if (smooth)
            v[0] = H0 + eps * std::exp(-(x[0] - 1.15) * (x[0] - 1.15) / (0.05 * 0.05));
        else
            v[0] = H0 + (x[0] > lo && x[0] < hi ? eps : 0.0);
    });
    depth.axpy(-1, m.b);
    Form h = (*m.star_b)(depth), u = m.U->zeros();
    const Real dt0 = 0.4 * m.dx() / std::sqrt(gravity * (H0 + eps));
    const int steps = int(std::ceil(T / dt0));
    for (int s = 0; s < steps; ++s) m.step(h, u, T / steps);
    Form eta = m.surface(h);
    VecShift(eta.global_vec(), -H0);
    return values(eta);
}

// Averages a fine field (cell centres, x fastest) onto the cells of a grid `factor` times coarser.
std::vector<Real> restrict_to(const std::vector<Real>& fine, PetscInt nx, PetscInt ny, int factor)
{
    const PetscInt cx = nx / factor, cy = std::max<PetscInt>(ny / factor, 1);
    std::vector<Real> c(std::size_t(cx * cy), 0);
    const Real w = 1.0 / Real(factor * (ny > 1 ? factor : 1));
    for (PetscInt j = 0; j < ny; ++j)
        for (PetscInt i = 0; i < nx; ++i) c[std::size_t((j / (ny > 1 ? factor : 1)) * cx + i / factor)] += w * fine[std::size_t(j * nx + i)];
    return c;
}

Real total_variation(const std::vector<Real>& v, PetscInt nx, PetscInt ny)
{
    Real tv = 0;
    for (PetscInt j = 0; j < ny; ++j)
        for (PetscInt i = 0; i < nx; ++i) {
            const Real a = v[std::size_t(j * nx + i)];
            tv += std::abs(v[std::size_t(j * nx + (i + 1) % nx)] - a);
            if (ny > 1) tv += std::abs(v[std::size_t(((j + 1) % ny) * nx + i)] - a);
        }
    return tv;
}

void pulse(int dim, PetscInt N, const std::vector<std::string>& specs, const std::string& bathy, Real eps,
           const std::string& shape, int factor, const std::string& profile)
{
    const Real T = dim == 1 ? 0.2 : 0.4;
    const PetscInt nx = 2 * N, ny = dim == 1 ? 1 : N;
    PetscPrintf(PETSC_COMM_WORLD,
                "# perturbed lake (%s), %dD, N = %d, %s bathymetry, eps = %.1e, t = %.2f, fine grid x%d\n"
                "%-22s %-12s %-12s %-10s\n",
                shape.c_str(), dim, int(N), bathy.c_str(), double(eps), double(T), factor, "recon", "L1/eps",
                "Linf/eps", "TV/TVfine");
    const bool smooth = shape == "smooth";
    if (!smooth && shape != "hat") throw std::invalid_argument("unknown pulse shape " + shape);
    const std::string fine_spec = "weno:5:z:eps=1e-40";
    const int width = std::max(width_of(specs), width_of({fine_spec}));
    // The fine solution: WENO5-Z with a reference.
    Model fine(dim, N * factor, bathy, width);
    fine.use(scheme(fine_spec), true);
    const std::vector<Real> ef =
        restrict_to(run_pulse(fine, eps, smooth, T), nx * factor, ny * (dim == 1 ? 1 : factor), factor);
    for (const auto& var : variants(specs)) {
        Model m(dim, N, bathy, width);
        m.use(scheme(var.spec), var.reference);
        const std::vector<Real> e = run_pulse(m, eps, smooth, T);
        Real l1 = 0, linf = 0;
        for (std::size_t i = 0; i < e.size(); ++i) {
            l1 += std::abs(e[i] - ef[i]);
            linf = std::max(linf, std::abs(e[i] - ef[i]));
        }
        l1 /= Real(e.size());
        PetscPrintf(PETSC_COMM_WORLD, "%-22s %-12.3e %-12.3e %-10.3f\n", var.label().c_str(), double(l1 / eps),
                    double(linf / eps), double(total_variation(e, nx, ny) / total_variation(ef, nx, ny)));
        if (!profile.empty()) {
            std::ofstream out(profile + "-" + var.label() + ".txt");
            const PetscInt j = ny / 2;
            for (PetscInt i = 0; i < nx; ++i)
                out << (Real(i) + 0.5) / Real(N) << " " << e[std::size_t(j * nx + i)] << " " << ef[std::size_t(j * nx + i)]
                    << "\n";
        }
    }
}

void cost(int dim, PetscInt N, const std::vector<std::string>& specs)
{
    PetscPrintf(PETSC_COMM_WORLD, "# cost of i_V h, %dD, N = %d\n%-22s %-12s %-12s %-6s\n", dim, int(N), "recon",
                "plain [s]", "ref [s]", "ratio");
    Model m(dim, N, "bump", width_of(specs));
    Form h = m.href.copy();
    VecShift(h.global_vec(), 1e-3);
    const Form flux = test::random_form(m.V);
    Form out = m.V->dual_space()->zeros();
    for (const auto& spec : specs) {
        double t[2];
        for (int r = 0; r < 2; ++r) {
            m.use(scheme(spec), r == 1);
            Form y = m.ip->range()->zeros();
            m.ip->apply(flux, h, y);
            const int reps = dim == 1 ? 400 : 40;
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < reps; ++k) m.ip->apply(flux, h, y);
            t[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-22s %-12.3e %-12.3e %-6.2f\n", spec.c_str(), t[0], t[1], t[1] / t[0]);
    }
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    int status = 0;
    try {
        int size;
        MPI_Comm_size(PETSC_COMM_WORLD, &size);
        if (size != 1) throw std::invalid_argument("run on one rank");
        if (argc < 5) throw std::invalid_argument("usage: lake|pulse|cost <dim> <N> <specs> [options]");
        const std::string mode = argv[1];
        const int dim = std::stoi(argv[2]);
        const PetscInt N = std::stoi(argv[3]);
        const auto specs = test::split_specs(argv[4]);
        if (mode == "lake")
            lake(dim, N, specs, argc > 5 ? argv[5] : "bump", argc > 6 ? std::stod(argv[6]) : 0.5);
        else if (mode == "pulse")
            pulse(dim, N, specs, argc > 5 ? argv[5] : "bump", argc > 6 ? std::stod(argv[6]) : 1e-3,
                  argc > 7 ? argv[7] : "hat", argc > 8 ? std::stoi(argv[8]) : (dim == 1 ? 8 : 4),
                  argc > 9 ? argv[9] : "");
        else if (mode == "cost")
            cost(dim, N, specs);
        else
            throw std::invalid_argument("unknown mode " + mode);
    } catch (const std::exception& e) {
        PetscPrintf(PETSC_COMM_WORLD, "error: %s\n", e.what());
        status = 1;
    }
    PetscFinalize();
    return status;
}
