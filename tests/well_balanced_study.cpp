// Study of reference states (ReferenceState) on shallow water over
// bathymetry, thermal shallow water and hydrostatic columns, 1D and 2D grids. Not part of CTest; run on one rank
// as
//
//     ./build/tests/declib_well_balanced_study lake  <dim> <N> <specs> [bathymetry] [T]
//     ./build/tests/declib_well_balanced_study pulse <dim> <N> <specs> [bathymetry] [eps] [shape] [factor] [profile]
//     ./build/tests/declib_well_balanced_study cost  <dim> <N> <specs>
//     ./build/tests/declib_well_balanced_study thermal       1 <N> <specs> [lake a|b|c] [T]
//     ./build/tests/declib_well_balanced_study thermal-pulse 1 <N> <specs> [lake] [eps] [factor]
//     ./build/tests/declib_well_balanced_study thermal-lp    2 <N> <specs>
//     ./build/tests/declib_well_balanced_study column        1 <N> <specs>
//     ./build/tests/declib_well_balanced_study ratio-cost    2 <N> <specs>
//     ./build/tests/declib_well_balanced_study transport     1 <N> <specs> [delta] [T]
//     ./build/tests/declib_well_balanced_study shore         1 <N> <specs> [T]
//     ./build/tests/declib_well_balanced_study bounded-ratio 1 <N> <specs>
//     ./build/tests/declib_well_balanced_study uniform       2 <N> <specs> [CFL]
//     ./build/tests/declib_well_balanced_study mountain      2 <N> <specs>
//     ./build/tests/declib_well_balanced_study implicit      1 <N> <specs> [delta] [CFL] [T] [smooth|hat]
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
// - cost: seconds per apply of the interior product i_V h, without a
//   reference and with one as two interior products and in one kernel
//   pass (ReferenceState::single_pass), and the ratios to the plain apply.
//
// Two-density models (thermal shallow water, compressible Euler columns) compare four transports of the
// second density: "none" (the plain scheme), "mr" (MixingRatio with the default ratio bounds), "ratio" (a
// ratio reference with centered faces: the state itself over its depth or density) and "secant" (a ratio
// reference with the supplied secant face ratios -dB_1 / dB_2 of the initial state):
//
// - thermal: GEMINA-DEC's thermal lakes at rest in a 1D velocity form (see Thermal) on LeVeque's bump,
//   cells from centre values and from the de Rham map: residual |u_t| at rest, |u| and |dh| after T
//   (both over dx).
// - thermal-pulse: a smooth surface pulse on a thermal lake, errors against WENO5-Z with secant faces on a
//   finer grid.
// - thermal-lp: the three lakes in GEMINA-DEC's collocated Lie-Poisson form, 2D: the rest residual.
// - column: hydrostatic columns of an ideal gas (isothermal, isentropic, constant Brunt-Vaisala
//   frequency, two lapse rates) in the same form: the rest residual away from the walls.
// - ratio-cost: seconds per apply of the four transports.
//
// - transport: linear transport of a smooth density over a stored smooth reference with a steady variable
//   velocity, against the exact cell integrals: no reference and centered reference faces of order 2, 4
//   and 6 (ReferenceState::face_order), errors relative to delta.
//
// Limiters with a reference (shore, bounded-ratio): see shore() and bounded_ratio(); on block stencils
// (blocks-dry, blocks-ratio): see blocks2d().
// Mapped grids (uniform, mountain): see uniform() and mountain().
// Exact Jacobians with a reference (implicit): see implicit_transport().
//
// Bathymetries: bump (LeVeque's cosine bump on 1.4 < x < 1.6; a Gaussian
// ridge in 2D), step (0.25 on 1.4 < x < 1.6), rough (0.1 plus a square
// wave of amplitude 0.05 and period 0.04 on 1.3 < x < 1.7). The edges of
// step sit on cell edges for N a multiple of 5, those of rough for N a
// multiple of 50.
//
// Time stepping lives in this driver: the library has none.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

constexpr Real gravity = 9.812;
constexpr Real H0 = 1;

// A spec of recon_spec.hpp, optionally followed by "/block", "/directional" or "/sector" for the stencil.
void apply_spec(const std::string& spec, ExtrusionScheme::Options& o)
{
    const auto slash = spec.find('/');
    test::apply_recon_spec(spec.substr(0, slash), o);
    if (slash == std::string::npos) return;
    const std::string st = spec.substr(slash + 1);
    if (st == "block") o.stencil = ExtrusionStencil::Block;
    else if (st == "directional") o.stencil = ExtrusionStencil::Directional;
    else if (st == "sector") o.stencil = ExtrusionStencil::Sector;
    else throw std::runtime_error("unknown stencil " + st);
}

std::shared_ptr<const ExtrusionScheme> scheme(const std::string& spec)
{
    ExtrusionScheme::Options o;
    apply_spec(spec, o);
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
    void use(const std::shared_ptr<const ExtrusionScheme>& s, bool reference, bool single_pass = true)
    {
        ReferenceState rs{&href};
        rs.single_pass = single_pass;
        ip = reference ? InteriorProduct::create(V, H, s, rs) : InteriorProduct::create(V, H, s);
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

// Writes v into the (one-rank) global vector of f.
void set_values(Form& f, const std::vector<Real>& v)
{
    PetscScalar* p;
    VecGetArray(f.global_vec(), &p);
    for (std::size_t i = 0; i < v.size(); ++i) p[i] = v[i];
    VecRestoreArray(f.global_vec(), &p);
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
    PetscPrintf(PETSC_COMM_WORLD, "# cost of i_V h, %dD, N = %d\n%-22s %-12s %-12s %-12s %-6s %-6s\n", dim, int(N),
                "recon", "plain [s]", "2-pass [s]", "1-pass [s]", "ratio2", "ratio1");
    Model m(dim, N, "bump", width_of(specs));
    Form h = m.href.copy();
    VecShift(h.global_vec(), 1e-3);
    const Form flux = test::random_form(m.V);
    Form out = m.V->dual_space()->zeros();
    for (const auto& spec : specs) {
        double t[3];
        for (int r = 0; r < 3; ++r) {
            m.use(scheme(spec), r >= 1, r == 2);
            Form y = m.ip->range()->zeros();
            m.ip->apply(flux, h, y);
            const int reps = dim == 1 ? 400 : 40;
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < reps; ++k) m.ip->apply(flux, h, y);
            t[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-22s %-12.3e %-12.3e %-12.3e %-6.2f %-6.2f\n", spec.c_str(), t[0], t[1], t[2],
                    t[1] / t[0], t[2] / t[0]);
    }
}


// ---------------------------------------------------------------- thermal shallow water and Euler columns

// How the buoyancy (entropy) flux is reconstructed: plain scheme, mixing ratio (limited ratio of the carrier),
// centered ratio reference, or ratio reference with the secant face ratios of the initial state.
const char* const ratio_options[] = {"none", "mr", "ratio", "secant"};

// The face values -dB1 / dB2 on every face (dB in the layout of the range space), the fallback where |dB2|
// is below 1e-12 times its maximum (dB1 vanishes there too at a rest state).
Form secant_faces(const Form& dB1, const Form& dB2, const Form& fallback)
{
    Form out = fallback.copy();
    const Real scale = dB2.norm_max();
    PetscInt m = 0;
    VecGetLocalSize(out.global_vec(), &m);
    const PetscScalar *p, *q;
    PetscScalar* o;
    VecGetArrayRead(dB1.global_vec(), &p);
    VecGetArrayRead(dB2.global_vec(), &q);
    VecGetArray(out.global_vec(), &o);
    for (PetscInt i = 0; i < m; ++i)
        if (std::abs(q[i]) > 1e-12 * scale) o[i] = -p[i] / q[i];
    VecRestoreArray(out.global_vec(), &o);
    VecRestoreArrayRead(dB2.global_vec(), &q);
    VecRestoreArrayRead(dB1.global_vec(), &p);
    return out;
}

// The quotient of the centered face densities of a and b (one number per face of the range of i_X on them).
Form centered_ratio(const SpacePtr& flux_space, const Form& a, const Form& b)
{
    Form one = flux_space->zeros();
    one.fill(1);
    const auto ic = InteriorProduct::create(flux_space, a.space_ptr(), ExtrusionScheme::centered());
    Form q = (*ic)(one, a);
    const Form r = (*ic)(one, b);
    VecPointwiseDivide(q.global_vec(), q.global_vec(), r.global_vec());
    return q;
}

// The interior product of the second density of a two-density model under a ratio option.
std::shared_ptr<const InteriorProduct> second_density(const SpacePtr& X, const SpacePtr& H,
                                                      const std::shared_ptr<const ExtrusionScheme>& s,
                                                      const std::string& option, const Form& carrier, const Form& ref,
                                                      const Form& ref_carrier, const Form& secant)
{
    if (option == "none") return InteriorProduct::create(X, H, s);
    if (option == "mr") return InteriorProduct::create(X, H, s, MixingRatio{&carrier});
    if (option == "ratio")
        return InteriorProduct::create(X, H, s, MixingRatio{&carrier},
                                       ReferenceState{&ref, ReferenceFace::Centered, &ref_carrier});
    if (option == "secant")
        return InteriorProduct::create(X, H, s, MixingRatio{&carrier},
                                       ReferenceState{&ref, ReferenceFace::Supplied, &ref_carrier, &secant});
    throw std::invalid_argument("unknown ratio option " + option);
}

// Thermal shallow water in the velocity form on [0, 2] (periodic, 2N cells), one dimension:
//   h_t = -d i_V h,  S_t = -d i_V S,  u_t = -d B_h - s_f dB_S,
//   B_h = *S / 2 + K,  B_S = *h / 2 + b,  V = *u,  K = 1/2 *(u ^ *u),
// S = s h the buoyancy density and s_f = S_f / h_f the face ratio of the two face densities with the upwind
// side and the weights frozen at the current flux (so that the S flux is s_f times the mass flux).
// Lakes at rest (GEMINA-DEC's three, on LeVeque's bump): a) s = s0, h + b = 1; b) b = 0, h^2 s constant;
// c) h = 1, s = s0 exp(-2 b).
struct Thermal {
    PetscInt N;
    char lake;
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr H, U, V, B;
    OpPtr star_u, star_h, star_b, d_v, d_b;
    std::shared_ptr<const Wedge> wedge;
    std::shared_ptr<const InteriorProduct> ih, iS;
    Form b, one, hcar, h0, S0, secant;

    static constexpr Real s0 = 9.812;

    Thermal(PetscInt N_, char lake_, int width)
        : N(N_), lake(lake_),
          M(test::make_box_manifold(1, {2 * N_, 1, 1}, {2, 1, 1}, {true, true, true}, GridMapping::twisted_on_primal(),
                                    width)),
          H(M->space(1, Orientation::Twisted)), U(M->space(1, Orientation::Straight)),
          V(M->space(0, Orientation::Twisted)), B(M->space(0, Orientation::Straight)), star_u(HodgeStar::create(U)),
          star_h(HodgeStar::create(H)), star_b(HodgeStar::create(B)), d_v(ExteriorDerivative::create(V)),
          d_b(ExteriorDerivative::create(B)), wedge(Wedge::create(U, V, AdjointCup::create())), b(B->zeros()),
          one(V->zeros()), hcar(H->zeros()), h0(H->zeros()), S0(H->zeros()), secant(V->zeros())
    {
        one.fill(1);
        const auto bump = bathymetry("bump", 1);
        if (lake != 'b') b = B->from_function([bump](std::span<const Real> x, std::span<Scalar> v) { v[0] = bump(x[0], 0); });
    }

    Real depth(Real x) const
    {
        const Real bb = lake == 'b' ? 0.0 : bathymetry("bump", 1)(x, 0);
        if (lake == 'a') return H0 - bb;
        if (lake == 'b') return H0 * (1 + 0.1 * std::sin(test::pi * x));
        return H0;
    }
    Real buoyancy(Real x) const
    {
        if (lake == 'a') return s0;
        if (lake == 'b') {
            const Real d = depth(x) / H0;
            return s0 / (d * d);
        }
        return s0 * std::exp(-2 * bathymetry("bump", 1)(x, 0) / H0);
    }

    // The rest state with a surface pulse eps g(x): from centre values (centre = true) or the de Rham map.
    void state(bool centre, Real eps, Form& h, Form& S) const
    {
        const auto g = [eps](Real x) { return eps * std::exp(-(x - 1.15) * (x - 1.15) / (0.05 * 0.05)); };
        const auto fh = [&](std::span<const Real> x, std::span<Scalar> v) { v[0] = depth(x[0]) + g(x[0]); };
        const auto fS = [&](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = (depth(x[0]) + g(x[0])) * buoyancy(x[0]);
        };
        if (centre) {
            h = (*star_b)(B->from_function(fh));
            S = (*star_b)(B->from_function(fS));
        } else {
            h = H->from_function(fh, {8});
            S = H->from_function(fS, {8});
        }
    }

    // The interior products of a spec and option, with the reference state (and secant faces) of these cells.
    void use(const std::shared_ptr<const ExtrusionScheme>& s, const std::string& option, const Form& h, const Form& S)
    {
        VecCopy(h.global_vec(), h0.global_vec());
        VecCopy(S.global_vec(), S0.global_vec());
        Form Bh = (*star_h)(S0), BS = (*star_h)(h0);
        Bh.scale(0.5);
        BS.scale(0.5);
        BS.axpy(1, b);
        const Form fallback = centered_ratio(V, S0, h0);
        secant = secant_faces((*d_b)(Bh), (*d_b)(BS), fallback);
        ih = InteriorProduct::create(V, H, s);
        iS = second_density(V, H, s, option, hcar, S0, h0, secant);
    }

    void rhs(const Form& h, const Form& S, const Form& u, Form& ht, Form& St, Form& ut)
    {
        VecCopy(h.global_vec(), hcar.global_vec());
        const Form flux = (*star_u)(u);
        d_v->apply((*ih)(flux, h), ht);
        ht.scale(-1);
        d_v->apply((*iS)(flux, S), St);
        St.scale(-1);
        Form sf = (*iS->approximate_jacobian_left(flux, S))(one);
        const Form hf = (*ih->approximate_jacobian_left(flux, h))(one);
        VecPointwiseDivide(sf.global_vec(), sf.global_vec(), hf.global_vec());
        Form Bh = (*star_h)(S);
        Bh.scale(0.5);
        Bh.axpy(0.5, (*star_h)((*wedge)(u, flux)));
        Form BS = (*star_h)(h);
        BS.scale(0.5);
        BS.axpy(1, b);
        d_b->apply(Bh, ut);
        Form dBS = (*d_b)(BS);
        VecPointwiseMult(dBS.global_vec(), dBS.global_vec(), sf.global_vec());
        ut.axpy(1, dBS);
        ut.scale(-1);
    }

    void step(Form& h, Form& S, Form& u, Real dt)
    {
        Form ht = H->zeros(), St = H->zeros(), ut = U->zeros();
        auto euler = [&](const Form& a, const Form& c, const Form& w, Form& a1, Form& c1, Form& w1) {
            rhs(a, c, w, ht, St, ut);
            a1 = a.copy();
            a1.axpy(dt, ht);
            c1 = c.copy();
            c1.axpy(dt, St);
            w1 = w.copy();
            w1.axpy(dt, ut);
        };
        Form h1 = H->zeros(), S1 = H->zeros(), u1 = U->zeros(), h2 = H->zeros(), S2 = H->zeros(), u2 = U->zeros();
        euler(h, S, u, h1, S1, u1);
        euler(h1, S1, u1, h2, S2, u2);
        h2.scale(0.25).axpy(0.75, h);
        S2.scale(0.25).axpy(0.75, S);
        u2.scale(0.25).axpy(0.75, u);
        euler(h2, S2, u2, h1, S1, u1);
        h.scale(Real(1) / 3).axpy(Real(2) / 3, h1);
        S.scale(Real(1) / 3).axpy(Real(2) / 3, S1);
        u.scale(Real(1) / 3).axpy(Real(2) / 3, u1);
    }

    Real dx() const { return Real(1) / Real(N); }
    Real dt() const { return 0.4 * dx() / std::sqrt(1.3 * s0 * H0); }

    Form surface(const Form& h) const
    {
        Form e = (*star_h)(h);
        e.axpy(1, b);
        return e;
    }
};

// Thermal lakes at rest in the velocity form: the residual |u_t| at rest and the motion after time T.
void thermal(PetscInt N, const std::vector<std::string>& specs, char lake, Real T)
{
    PetscPrintf(PETSC_COMM_WORLD, "# thermal lake (%c) at rest, 1D velocity form, N = %d, T = %.2f\n%-22s %-8s %-8s %-10s %-10s %-10s\n",
                lake, int(N), double(T), "recon", "flux", "cells", "|u_t|", "|u|(T)", "|dh|(T)");
    Thermal m(N, lake, width_of(specs));
    const int steps = int(std::ceil(T / m.dt()));
    for (const auto& spec : specs)
        for (const std::string option : ratio_options) {
            if (option == "mr" && spec == "centered") continue;
            for (bool centre : {true, false}) {
                Form h = m.H->zeros(), S = m.H->zeros(), u = m.U->zeros();
                m.state(centre, 0, h, S);
                m.use(scheme(spec), option, h, S);
                Form ht = m.H->zeros(), St = m.H->zeros(), ut = m.U->zeros();
                m.rhs(h, S, u, ht, St, ut);
                const Real r0 = ut.norm_max();
                const Form hstart = h.copy();
                for (int s = 0; s < steps; ++s) m.step(h, S, u, T / steps);
                h.axpy(-1, hstart);
                PetscPrintf(PETSC_COMM_WORLD, "%-22s %-8s %-8s %-10.2e %-10.2e %-10.2e\n", spec.c_str(), option.c_str(),
                            centre ? "centre" : "deRham", double(r0), double(u.norm_max() / m.dx()),
                            double(h.norm_max() / m.dx()));
            }
        }
}

// A surface pulse eps on a thermal lake (cells from centre values): L1 and max errors of the surface at t = 0.2
// over eps, against WENO5-Z (fixed epsilon) with secant faces on a grid `factor` times finer.
void thermal_pulse(PetscInt N, const std::vector<std::string>& specs, char lake, Real eps, int factor)
{
    const Real T = 0.2;
    PetscPrintf(PETSC_COMM_WORLD, "# thermal lake (%c), smooth surface pulse eps = %.1e, N = %d, t = %.2f, fine x%d\n%-22s %-8s %-12s %-12s\n",
                lake, double(eps), int(N), double(T), factor, "recon", "flux", "L1/eps", "Linf/eps");
    const std::string fine_spec = "weno:5:z:eps=1e-40";
    const int width = std::max(width_of(specs), width_of({fine_spec}));
    auto run = [&](Thermal& m, const std::string& spec, const std::string& option) {
        Form h = m.H->zeros(), S = m.H->zeros(), u = m.U->zeros(), hr = m.H->zeros(), Sr = m.H->zeros();
        m.state(true, 0, hr, Sr);
        m.use(scheme(spec), option, hr, Sr);
        m.state(true, eps, h, S);
        const int steps = int(std::ceil(T / m.dt()));
        for (int s = 0; s < steps; ++s) m.step(h, S, u, T / steps);
        // The surface minus that of the rest state (the cells of the bathymetry differ between the grids).
        Form e = m.surface(h);
        e.axpy(-1, m.surface(hr));
        return values(e);
    };
    Thermal fine(N * factor, lake, width);
    const std::vector<Real> ef = restrict_to(run(fine, fine_spec, "secant"), 2 * N * factor, 1, factor);
    for (const auto& spec : specs)
        for (const std::string option : ratio_options) {
            if (option == "mr" && spec == "centered") continue;
            Thermal m(N, lake, width);
            const std::vector<Real> e = run(m, spec, option);
            Real l1 = 0, linf = 0;
            for (std::size_t i = 0; i < e.size(); ++i) {
                l1 += std::abs(e[i] - ef[i]);
                linf = std::max(linf, std::abs(e[i] - ef[i]));
            }
            l1 /= Real(e.size());
            PetscPrintf(PETSC_COMM_WORLD, "%-22s %-8s %-12.3e %-12.3e\n", spec.c_str(), option.c_str(), double(l1 / eps),
                        double(linf / eps));
        }
}

// The rest residual of a two-density model in the collocated Lie-Poisson form of GEMINA-DEC,
//   R = T_1^dagger B_1 + T_2^dagger B_2,  T_i w = d K_i w,  K_i = approximate_jacobian_left at (u = 0, D_i),
// over the larger of the two terms (or over T_1^dagger of gravity_B1, the gravity force), on the cells selected by
// `mask` (all if empty).
Real lp_residual(const SpacePtr& U, const SpacePtr& H, const std::shared_ptr<const ExtrusionScheme>& s,
                 const std::string& option, const Form& D1, const Form& D2, const Form& B1, const Form& B2,
                 const std::vector<char>& mask = {}, const Form* gravity_B1 = nullptr)
{
    const auto i1 = InteriorProduct::create(U, H, s);
    const OpPtr d = ExteriorDerivative::create(i1->range());
    const OpPtr dC = ExteriorDerivative::create(B1.space_ptr());
    const Form fallback = centered_ratio(i1->range(), D2, D1);
    const Form secant = secant_faces((*dC)(B1), (*dC)(B2), fallback);
    const auto i2 = second_density(U, H, s, option, D1, D2, D1, secant);
    const Form u0 = U->zeros();
    const OpPtr T1 = d * i1->approximate_jacobian_left(u0, D1), T2 = d * i2->approximate_jacobian_left(u0, D2);
    const Form R2 = (*T2->pairing_adjoint())(B2);
    const Form R1 = (*T1->pairing_adjoint())(B1);
    Form R = R1.copy();
    R.axpy(1, R2);
    const std::vector<Real> r = values(R);
    const std::vector<Real> r1 = gravity_B1 ? values((*T1->pairing_adjoint())(*gravity_B1)) : values(R1);
    const std::vector<Real> r2 = gravity_B1 ? std::vector<Real>(r.size(), 0) : values(R2);
    Real a = 0, b = 0;
    for (std::size_t i = 0; i < r.size(); ++i)
        if (mask.empty() || mask[i % mask.size()])
            a = std::max(a, std::abs(r[i])), b = std::max({b, std::abs(r1[i]), std::abs(r2[i])});
    return a / b;
}

// GEMINA-DEC's thermal lakes in the collocated Lie-Poisson form, 2D periodic unit square, N x N cells.
void thermal_lp(PetscInt N, const std::vector<std::string>& specs)
{
    PetscPrintf(PETSC_COMM_WORLD, "# thermal lakes at rest, collocated Lie-Poisson form, 2D, N = %d: |R| / max term\n%-6s %-22s %-8s %-10s %-10s\n",
                int(N), "lake", "recon", "flux", "centre", "deRham");
    const Real h0 = 0.75, s0 = 9.8, amp = 0.15, width = 0.2;
    const auto bfun = [=](Real x, Real y) { return amp * std::exp(-((x - 0.5) * (x - 0.5) + (y - 0.45) * (y - 0.45)) / (width * width)); };
    const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true}, GridMapping::twisted_on_primal(),
                                           width_of(specs));
    const auto H = M->space(2, Orientation::Twisted);
    const auto C = H->dual_space();
    const auto U = M->space(FormType{2, Orientation::Twisted, Bundle::cotangent(2, Orientation::Straight)})->dual_space();
    const OpPtr star_H = HodgeStar::create(H), star_C = HodgeStar::create(C);
    for (char lake : {'a', 'b', 'c'}) {
        const auto topo = [&](Real x, Real y) { return lake == 'b' ? 0.0 : bfun(x, y); };
        const auto depth = [&](Real x, Real y) {
            if (lake == 'a') return h0 - bfun(x, y);
            if (lake == 'b') return h0 * (1 + 0.1 * std::sin(2 * test::pi * x) * std::cos(2 * test::pi * y));
            return h0;
        };
        const auto buoy = [&](Real x, Real y) {
            if (lake == 'a') return s0;
            if (lake == 'b') {
                const Real d = depth(x, y) / h0;
                return s0 / (d * d);
            }
            return s0 * std::exp(-2 * bfun(x, y) / h0);
        };
        const Form b = C->from_function([&](auto x, auto v) { v[0] = topo(x[0], x[1]); });
        std::vector<Form> h, S;
        h.push_back((*star_C)(C->from_function([&](auto x, auto v) { v[0] = depth(x[0], x[1]); })));
        S.push_back((*star_C)(C->from_function([&](auto x, auto v) { v[0] = depth(x[0], x[1]) * buoy(x[0], x[1]); })));
        h.push_back(H->from_function([&](auto x, auto v) { v[0] = depth(x[0], x[1]); }, {6}));
        S.push_back(H->from_function([&](auto x, auto v) { v[0] = depth(x[0], x[1]) * buoy(x[0], x[1]); }, {6}));
        for (const auto& spec : specs)
            for (const std::string option : ratio_options) {
                if (option == "mr" && spec == "centered") continue;
                Real r[2];
                for (int c = 0; c < 2; ++c) {
                    Form Bh = (*star_H)(S[c]), BS = (*star_H)(h[c]);
                    Bh.scale(0.5);
                    BS.scale(0.5);
                    BS.axpy(1, b);
                    r[c] = lp_residual(U, H, scheme(spec), option, h[c], S[c], Bh, BS);
                }
                PetscPrintf(PETSC_COMM_WORLD, "%-6c %-22s %-8s %-10.2e %-10.2e\n", lake, spec.c_str(), option.c_str(),
                            double(r[0]), double(r[1]));
            }
    }
}

// Hydrostatic columns of an ideal gas (compressible Euler with gravity) on [0, 10 km] with walls, N cells, in the
// same Lie-Poisson form with densities rho and S = rho s (s = c_p ln(theta / 250 K) the specific entropy):
// B_rho = mu + g z (mu = c_p T - T s), B_S = T, so rho_f dB_rho + S_f dB_S is the discrete dp + rho g dz. The
// residual is measured on the cells at least 5 cells from the walls (the walls need their own closure).
void column(PetscInt N, const std::vector<std::string>& specs)
{
    PetscPrintf(PETSC_COMM_WORLD, "# hydrostatic columns, 1D, N = %d: |R| / |gravity term|, away from the walls\n%-12s %-22s %-8s %-10s %-10s\n",
                int(N), "state", "recon", "flux", "centre", "deRham");
    const Real g = 9.80616, Rd = 287.0, cp = 1004.5, kappa = Rd / cp, gamma = cp / (cp - Rd), p0 = 1e5, Ztop = 1e4;
    const auto M = test::make_box_manifold(1, {N, 1, 1}, {Ztop, 1, 1}, {false, true, true}, GridMapping::twisted_on_primal(),
                                           width_of(specs));
    const auto H = M->space(1, Orientation::Twisted);
    const auto C = H->dual_space();
    const auto U = M->space(FormType{1, Orientation::Twisted, Bundle::cotangent(1, Orientation::Straight)})->dual_space();
    const OpPtr star_H = HodgeStar::create(H), star_C = HodgeStar::create(C);
    const Form z = C->from_function([](auto x, auto v) { v[0] = x[0]; });
    std::vector<char> mask(std::size_t(N), 0);
    for (PetscInt i = 5; i < N - 5; ++i) mask[std::size_t(i)] = 1;
    for (const std::string state : {"isothermal", "isentropic", "stable", "two-lapse"}) {
        // Temperature and pressure of the state at height x.
        const auto TP = [&](Real x, Real& T, Real& p) {
            if (state == "isothermal") {
                T = 250;
                p = p0 * std::exp(-g * x / (Rd * T));
            } else if (state == "isentropic") {
                T = 300 - g * x / cp;
                p = p0 * std::pow(T / 300, 1 / kappa);
            } else if (state == "stable") {
                const Real Nb = 0.01, th0 = 300, th = th0 * std::exp(Nb * Nb * x / g);
                const Real pi = 1 + g * g / (cp * th0 * Nb * Nb) * (std::exp(-Nb * Nb * x / g) - 1);
                T = th * pi;
                p = p0 * std::pow(pi, 1 / kappa);
            } else {
                const Real T0 = 288, G1 = 0.0065, G2 = 0.002, zk = 5000, Tk = T0 - G1 * zk;
                const Real pk = p0 * std::pow(Tk / T0, g / (Rd * G1));
                if (x < zk) {
                    T = T0 - G1 * x;
                    p = p0 * std::pow(T / T0, g / (Rd * G1));
                } else {
                    T = Tk - G2 * (x - zk);
                    p = pk * std::pow(T / Tk, g / (Rd * G2));
                }
            }
        };
        const auto rho_of = [&](Real x) {
            Real T, p;
            TP(x, T, p);
            return p / (Rd * T);
        };
        const auto S_of = [&](Real x) {
            Real T, p;
            TP(x, T, p);
            const Real theta = T * std::pow(p0 / p, kappa);
            return p / (Rd * T) * cp * std::log(theta / 250);
        };
        std::vector<Form> rho, S;
        rho.push_back((*star_C)(C->from_function([&](auto x, auto v) { v[0] = rho_of(x[0]); })));
        S.push_back((*star_C)(C->from_function([&](auto x, auto v) { v[0] = S_of(x[0]); })));
        rho.push_back(H->from_function([&](auto x, auto v) { v[0] = rho_of(x[0]); }, {6}));
        S.push_back(H->from_function([&](auto x, auto v) { v[0] = S_of(x[0]); }, {6}));
        for (const auto& spec : specs)
            for (const std::string option : ratio_options) {
                if (option == "mr" && spec == "centered") continue;
                Real r[2];
                for (int c = 0; c < 2; ++c) {
                    // B from the cell values at the centres: rho_c, S_c, then T, mu.
                    const std::vector<Real> rc = values((*star_H)(rho[c])), sc = values((*star_H)(S[c])), zc = values(z);
                    Form Br = C->zeros(), BS = C->zeros();
                    PetscScalar *br, *bs;
                    VecGetArray(Br.global_vec(), &br);
                    VecGetArray(BS.global_vec(), &bs);
                    for (std::size_t i = 0; i < rc.size(); ++i) {
                        const Real sp = sc[i] / rc[i], theta = 250 * std::exp(sp / cp);
                        const Real T = p0 * std::pow(rc[i] * Rd * theta / p0, gamma) / (rc[i] * Rd);
                        br[i] = cp * T - T * sp + g * zc[i];
                        bs[i] = T;
                    }
                    VecRestoreArray(BS.global_vec(), &bs);
                    VecRestoreArray(Br.global_vec(), &br);
                    // The extended dual vertices on the walls (natural boundary data): the continuous state.
                    Br.set_boundary_values(BoundaryRegion::all(), [&](auto x, auto v) {
                        Real T, p;
                        TP(x[0], T, p);
                        v[0] = cp * T - T * S_of(x[0]) / rho_of(x[0]) + g * x[0];
                    });
                    BS.set_boundary_values(BoundaryRegion::all(), [&](auto x, auto v) {
                        Real T, p;
                        TP(x[0], T, p);
                        v[0] = T;
                    });
                    Form phi = z.copy();
                    phi.scale(g);
                    r[c] = lp_residual(U, H, scheme(spec), option, rho[c], S[c], Br, BS, mask, &phi);
                }
                PetscPrintf(PETSC_COMM_WORLD, "%-12s %-22s %-8s %-10.2e %-10.2e\n", state.c_str(), spec.c_str(),
                            option.c_str(), double(r[0]), double(r[1]));
            }
    }
}

// Seconds per apply of i_V S on a 2D periodic grid: plain, with a mixing ratio, and with a ratio reference
// (centered and supplied faces), relative to plain.
void ratio_cost(PetscInt N, const std::vector<std::string>& specs)
{
    PetscPrintf(PETSC_COMM_WORLD, "# cost of i_V S, 2D, N = %d (ratios to plain)\n%-22s %-12s %-8s %-8s %-8s\n", int(N),
                "recon", "plain [s]", "mr", "ratio", "secant");
    const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true}, GridMapping::twisted_on_primal(),
                                           width_of(specs));
    const auto H = M->space(2, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Twisted);
    Form h = test::random_form(H), S = test::random_form(H);
    VecShift(h.global_vec(), 3);
    VecShift(S.global_vec(), 3);
    const Form h0 = h.copy(), S0 = S.copy(), flux = test::random_form(V), faces = centered_ratio(V, S0, h0);
    for (const auto& spec : specs) {
        double t[4];
        for (int o = 0; o < 4; ++o) {
            if (o == 1 && spec == "centered") {
                t[o] = 0;
                continue;
            }
            const auto ip = second_density(V, H, scheme(spec), ratio_options[o], h, S0, h0, faces);
            Form y = V->zeros();
            ip->apply(flux, S, y);
            const int reps = 40;
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < reps; ++k) ip->apply(flux, S, y);
            t[o] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        }
        PetscPrintf(PETSC_COMM_WORLD, "%-22s %-12.3e %-8.2f %-8.2f %-8.2f\n", spec.c_str(), t[0], t[1] / t[0], t[2] / t[0],
                    t[3] / t[0]);
    }
}

// ---------------------------------------------------------------- transport: order of the reference faces

// Linear transport alpha_t = -d i_X alpha on [0, 1] (periodic) with the steady velocity u = 1 + 0.5 sin(2 pi x),
// alpha = alpha_ref + delta p: a smooth density that moves away from a stored smooth reference. With a
// reference the moving part of alpha_ref is carried with its centered face values, whose order
// (ReferenceState::face_order) caps the accuracy. Exact cell integrals from the characteristics: the integral
// over [a, b] at time t is that of alpha_0 over [A, B], A and B the feet of a and b.
namespace transport_case {

Real velocity(Real x) { return 1 + 0.5 * std::sin(2 * test::pi * x); }

// tau(x) = int_0^x ds / u(s), by composite 10-point Gauss-Legendre (16 panels per unit length).
Real tau(Real x)
{
    static const Real gx[5] = {0.1488743389816312, 0.4333953941292472, 0.6794095682990244, 0.8650633666889845,
                               0.9739065285171717};
    static const Real gw[5] = {0.2955242247147529, 0.2692667193099963, 0.2190863625159820, 0.1494513491505806,
                               0.0666713443086881};
    const int panels = std::max(1, int(std::ceil(std::abs(x) * 16)));
    const Real hp = x / panels;
    Real s = 0;
    for (int p = 0; p < panels; ++p) {
        const Real c = (p + 0.5) * hp;
        for (int q = 0; q < 5; ++q)
            s += gw[q] * (1 / velocity(c + 0.5 * hp * gx[q]) + 1 / velocity(c - 0.5 * hp * gx[q]));
    }
    return 0.5 * hp * s;
}

// The foot A of the characteristic through x at time t: tau(A) = tau(x) - t (Newton).
Real foot(Real x, Real t)
{
    const Real target = tau(x) - t;
    Real A = x - t;
    for (int it = 0; it < 50; ++it) {
        const Real r = tau(A) - target;
        A -= r * velocity(A);
        if (std::abs(r) < 1e-15) break;
    }
    return A;
}

// alpha_ref = 2 + sin(2 pi x) + 0.3 cos(4 pi x), p = sin(6 pi x + 0.4), and their antiderivatives.
Real ref(Real x) { return 2 + std::sin(2 * test::pi * x) + 0.3 * std::cos(4 * test::pi * x); }
Real pert(Real x) { return std::sin(6 * test::pi * x + 0.4); }
Real ref_int(Real x)
{
    return 2 * x - std::cos(2 * test::pi * x) / (2 * test::pi) + 0.3 * std::sin(4 * test::pi * x) / (4 * test::pi);
}
Real pert_int(Real x) { return -std::cos(6 * test::pi * x + 0.4) / (6 * test::pi); }
// A periodic top hat (1 on [0.3, 0.5]) and its antiderivative.
Real hat(Real x)
{
    const Real f = x - std::floor(x);
    return f >= 0.3 && f <= 0.5 ? 1 : 0;
}
Real hat_int(Real x)
{
    const Real k = std::floor(x), f = x - k;
    return 0.2 * k + std::clamp(f - Real(0.3), Real(0), Real(0.2));
}

} // namespace transport_case

void transport(PetscInt N, const std::vector<std::string>& specs, Real delta, Real T)
{
    using namespace transport_case;
    const auto M = test::make_box_manifold(1, {N, 1, 1}, {1, 1, 1}, {true, true, true},
                                           GridMapping::twisted_on_primal(), 4);
    const auto V = M->space(1, Orientation::Twisted);
    const auto XS = M->space(0, Orientation::Twisted);
    const test::VectorField U = [](std::span<const Real> x, Real* v) { v[0] = velocity(x[0]); };
    const Form X = XS->from_vector_field(test::vector_of(U, 1), FieldKind::NMinusOneForm);
    const auto d = ExteriorDerivative::create(XS);
    const Form aref = V->from_function([](std::span<const Real> x, std::span<Scalar> v) { v[0] = ref(x[0]); }, {10});
    const Form a0 = V->from_function(
        [delta](std::span<const Real> x, std::span<Scalar> v) { v[0] = ref(x[0]) + delta * pert(x[0]); }, {10});
    // Exact cell integrals at T.
    const Real h = Real(1) / N;
    std::vector<Real> exact(N);
    for (PetscInt i = 0; i < N; ++i) {
        const Real A = foot(i * h, T), B = foot((i + 1) * h, T);
        exact[i] = ref_int(B) - ref_int(A) + delta * (pert_int(B) - pert_int(A));
    }
    // RK4 with dt = 0.05 h (the time error stays below the spatial one at every order here).
    const int steps = int(std::ceil(T / (0.05 * h)));
    const Real dt = T / steps;
    PetscPrintf(PETSC_COMM_WORLD, "# transport over a stored reference, 1D, N = %d, T = %.2f, delta = %.1e: density errors over delta\n",
                int(N), double(T), double(delta));
    PetscPrintf(PETSC_COMM_WORLD, "%-22s %-8s %-12s %-12s\n", "recon", "faces", "L1", "Linf");
    for (const auto& spec : specs)
        for (int fo : {0, 2, 4, 6}) {
            ReferenceState rs;
            if (fo) {
                rs.form = &aref;
                rs.face_order = fo;
            }
            const auto ip = InteriorProduct::create(XS, V, scheme(spec), rs);
            Form a = a0.copy(), k = V->zeros(), stage = V->zeros(), acc = V->zeros(), flux = XS->zeros();
            auto rhs = [&](const Form& in, Form& out) {
                ip->apply(X, in, flux);
                d->apply(flux, out);
                out.scale(-1);
            };
            for (int st = 0; st < steps; ++st) {
                VecSet(acc.global_vec(), 0);
                const Real c[4] = {0, 0.5, 0.5, 1}, w[4] = {1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6};
                for (int q = 0; q < 4; ++q) {
                    VecCopy(a.global_vec(), stage.global_vec());
                    if (q > 0) stage.axpy(c[q] * dt, k);
                    rhs(stage, k);
                    acc.axpy(w[q] * dt, k);
                }
                a.axpy(1, acc);
            }
            const std::vector<Real> got = values(a);
            Real l1 = 0, linf = 0;
            for (PetscInt i = 0; i < N; ++i) {
                const Real e = std::abs(got[i] - exact[i]);
                l1 += e;
                linf = std::max(linf, e);
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-22s %-8s %-12.3e %-12.3e\n", spec.c_str(),
                        fo ? std::to_string(fo).c_str() : "none", double(l1 / (delta * N * h)), double(linf / (delta * h)));
        }
}

// Implicit midpoint for the transport above: a1 = a0 - dt L((a0 + a1) / 2) with L = d i_X (the Lie derivative of
// the 1-form), solved by defect correction (I + dt/2 J) delta = R with J the exact Jacobian (Newton, where the
// rule is differentiable) or the Picard linearization, LU on one rank, tolerance 1e-10. Without and with the
// reference (centered faces of order 4, one kernel pass). Average and largest iteration counts, failed steps,
// L1 error over delta against the exact solution, seconds.
void implicit_transport(PetscInt N, const std::vector<std::string>& specs, Real delta, Real cfl, Real T,
                        const std::string& shape)
{
    const bool top = shape == "hat";
    using namespace transport_case;
    const auto M = test::make_box_manifold(1, {N, 1, 1}, {1, 1, 1}, {true, true, true},
                                           GridMapping::twisted_on_primal(), 4);
    const auto V = M->space(1, Orientation::Twisted);
    const auto XS = M->space(0, Orientation::Twisted);
    const test::VectorField U = [](std::span<const Real> x, Real* v) { v[0] = velocity(x[0]); };
    const Form X = XS->from_vector_field(test::vector_of(U, 1), FieldKind::NMinusOneForm);
    const Form aref = V->from_function([](std::span<const Real> x, std::span<Scalar> v) { v[0] = ref(x[0]); }, {10});
    const Real h = Real(1) / N;
    // Cell integrals from the antiderivatives (exact for the top hat too).
    const auto P = [top](Real x) { return top ? hat_int(x) : pert_int(x); };
    Form a0 = V->zeros();
    {
        std::vector<Real> c(N);
        for (PetscInt i = 0; i < N; ++i) c[i] = ref_int((i + 1) * h) - ref_int(i * h) + delta * (P((i + 1) * h) - P(i * h));
        set_values(a0, c);
    }
    std::vector<Real> exact(N);
    for (PetscInt i = 0; i < N; ++i) {
        const Real A = foot(i * h, T), B = foot((i + 1) * h, T);
        exact[i] = ref_int(B) - ref_int(A) + delta * (P(B) - P(A));
    }
    // CFL on the largest velocity, 1.5.
    const int steps = int(std::ceil(T * 1.5 / (cfl * h) - 1e-9));
    const Real dt = T / steps;
    PetscPrintf(PETSC_COMM_WORLD,
                "# implicit midpoint over a stored reference, 1D, %s perturbation, N = %d, T = %.2f, delta = %.1e, CFL %.2f (%d steps)\n"
                "%-26s %-5s %-7s %-7s %-5s %-6s %-11s %-8s\n",
                top ? "top-hat" : "smooth", int(N), double(T), double(delta), double(1.5 * dt / h), steps, "recon", "ref",
                "jac", "iters", "max",
                "failed", "L1/delta", "time[s]");
    for (const auto& spec : specs)
        for (bool with_ref : {false, true}) {
            LieOptions lo;
            if (with_ref) {
                lo.reference.form = &aref;
                lo.reference.face_order = 4;
            }
            const auto L = LieDerivative::create(X, V, scheme(spec), lo);
            for (bool newton : {false, true}) {
                if (newton && !L->has_exact_jacobian()) continue;
                const auto start = std::chrono::steady_clock::now();
                Form a = a0.copy(), y = V->zeros(), mid = V->zeros(), r = V->zeros(), dlt = V->zeros();
                KSP ksp;
                KSPCreate(PETSC_COMM_WORLD, &ksp);
                KSPSetType(ksp, KSPPREONLY);
                PC pc;
                KSPGetPC(ksp, &pc);
                PCSetType(pc, PCLU);
                long total = 0;
                int most = 0, failed = 0;
                bool diverged = false;
                auto residual = [&]() {
                    mid = a.copy();
                    mid.axpy(1, y).scale(0.5);
                    L->apply(mid, r);
                    r.scale(dt).axpy(1, y).axpy(-1, a);
                    return r.norm2();
                };
                for (int n = 0; n < steps && !diverged; ++n) {
                    y = a.copy();
                    const Real scale = std::max(a.norm2(), Real(1e-300));
                    Real res = residual();
                    int it = 0;
                    while (res > 1e-10 * scale && it < 40) {
                        const OpPtr J = newton ? L->jacobian(mid) : L->approximate_jacobian(mid);
                        Mat A = J->assemble(MATAIJ);
                        MatScale(A, 0.5 * dt);
                        MatShift(A, 1);
                        KSPSetOperators(ksp, A, A);
                        KSPSolve(ksp, r.global_vec(), dlt.global_vec());
                        MatDestroy(&A);
                        y.axpy(-1, dlt);
                        res = residual();
                        ++it;
                        if (!std::isfinite(res) || res > 1e8 * scale) {
                            diverged = true;
                            break;
                        }
                    }
                    if (res > 1e-10 * scale) ++failed;
                    total += it;
                    most = std::max(most, it);
                    a = y.copy();
                }
                KSPDestroy(&ksp);
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if (diverged) {
                    PetscPrintf(PETSC_COMM_WORLD, "%-26s %-5s %-7s diverged\n", spec.c_str(), with_ref ? "yes" : "no",
                                newton ? "Newton" : "Picard");
                    continue;
                }
                const std::vector<Real> got = values(a);
                Real l1 = 0;
                for (PetscInt i = 0; i < N; ++i) l1 += std::abs(got[i] - exact[i]);
                PetscPrintf(PETSC_COMM_WORLD, "%-26s %-5s %-7s %-7.2f %-5d %-6d %-11.3e %-8.2f\n", spec.c_str(),
                            with_ref ? "yes" : "no", newton ? "Newton" : "Picard", double(total) / steps, most, failed,
                            double(l1 / (delta * N * h)), secs);
            }
        }
}

} // namespace

// ---------------------------------------------------------------- limiters with a reference

namespace shore_case {

// The island: b = 1.25 exp(-((x - 1.5) / 0.15)^2) on [0, 2], dry where b > H0.
Real island(Real x) { return 1.25 * std::exp(-(x - 1.5) * (x - 1.5) / (0.15 * 0.15)); }

// Shallow water in the velocity form of Model (1D, periodic [0, 2], N cells per unit) with wet and dry cells:
// a cell is dry for the momentum where its depth density is below h_dry = 1e-4 (thinner layers only accelerate
// without bound in this frictionless form). A velocity edge between two dry cells, or between a dry
// cell and a wet one whose surface lies below the dry cell's bottom, carries no flow (u = u_t = 0 there); every
// other edge has u_t = -d B with B = g (h + b) + K (h = 0 on dry cells). So a lake at rest around the island
// stays at rest, and water flows up onto a dry cell only where the surface beside it is higher than its bottom.
struct Shore {
    static constexpr Real h_dry = 1e-4;
    PetscInt N;
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr H, U, V, B;
    OpPtr star_u, star_h, star_b, d_v, d_b;
    std::shared_ptr<const Wedge> wedge;
    std::shared_ptr<const InteriorProduct> ip;
    Form b, ref; // the bathymetry (cell centres) and the offset reference -b (cells)

    Shore(PetscInt N_, int width)
        : N(N_), M(test::make_box_manifold(1, {2 * N_, 1, 1}, {2, 1, 1}, {true, true, true},
                                           GridMapping::twisted_on_primal(), width)),
          H(M->space(1, Orientation::Twisted)), U(M->space(1, Orientation::Straight)),
          V(M->space(0, Orientation::Twisted)), B(M->space(0, Orientation::Straight)),
          star_u(HodgeStar::create(U)), star_h(HodgeStar::create(H)), star_b(HodgeStar::create(B)),
          d_v(ExteriorDerivative::create(V)), d_b(ExteriorDerivative::create(B)),
          wedge(Wedge::create(U, V, AdjointCup::create())), b(B->zeros()), ref(H->zeros())
    {
        b = B->from_function([](std::span<const Real> x, std::span<Scalar> v) { v[0] = island(x[0]); });
        Form mb = b.copy();
        mb.scale(-1);
        ref = (*star_b)(mb);
    }

    // The interior product of a spec, with the reference -b (centered faces of order face_order, 0 for none).
    void use(const std::string& spec, int face_order, bool bound)
    {
        ExtrusionScheme::Options o;
        test::apply_recon_spec(spec, o);
        if (bound) o.bound = FaceBound::Positive;
        const auto s = ExtrusionScheme::create(o);
        ReferenceState r{&ref};
        r.face_order = face_order;
        ip = face_order ? InteriorProduct::create(V, H, s, r) : InteriorProduct::create(V, H, s);
    }

    // Zeroes u and u_t on the edges that carry no flow (edge i lies between cells i - 1 and i).
    void mask(const Form& h, Form& u, Form* ut) const
    {
        const std::vector<Real> hv = values((*star_h)(h)), bv = values(b);
        const PetscInt n = PetscInt(hv.size());
        PetscScalar *pu, *pt = nullptr;
        VecGetArray(u.global_vec(), &pu);
        if (ut) VecGetArray(ut->global_vec(), &pt);
        for (PetscInt i = 0; i < n; ++i) {
            const PetscInt l = (i + n - 1) % n, r = i;
            const bool wl = hv[l] > h_dry, wr = hv[r] > h_dry;
            bool stop = !wl && !wr;
            if (wl && !wr) stop = hv[l] + bv[l] <= bv[r];
            if (wr && !wl) stop = hv[r] + bv[r] <= bv[l];
            if (stop) {
                pu[i] = 0;
                if (pt) pt[i] = 0;
            }
        }
        if (ut) VecRestoreArray(ut->global_vec(), &pt);
        VecRestoreArray(u.global_vec(), &pu);
    }

    void rhs(const Form& h, Form& u, Form& ht, Form& ut) const
    {
        mask(h, u, nullptr);
        const Form flux = (*star_u)(u);
        d_v->apply((*ip)(flux, h), ht);
        ht.scale(-1);
        Form Bf = (*star_h)(h);
        Bf.axpy(1, b);
        Bf.scale(gravity);
        Bf.axpy(0.5, (*star_h)((*wedge)(u, flux)));
        d_b->apply(Bf, ut);
        ut.scale(-1);
        mask(h, u, &ut);
    }

    // One SSP-RK3 step; returns the smallest depth density of its stages.
    Real step(Form& h, Form& u, Real dt) const
    {
        Form ht = H->zeros(), ut = U->zeros();
        Real lo = std::numeric_limits<Real>::infinity();
        auto euler = [&](const Form& h0, const Form& u0, Form& h1, Form& u1) {
            Form uu = u0.copy();
            rhs(h0, uu, ht, ut);
            h1 = h0.copy();
            h1.axpy(dt, ht);
            u1 = uu.copy();
            u1.axpy(dt, ut);
            Real m;
            VecMin(h1.global_vec(), nullptr, &m);
            lo = std::min(lo, m * Real(N));
        };
        Form h1 = H->zeros(), u1 = U->zeros(), h2 = H->zeros(), u2 = U->zeros(), h3 = H->zeros(), u3 = U->zeros();
        euler(h, u, h1, u1);
        euler(h1, u1, h2, u2);
        h2.scale(0.25).axpy(0.75, h);
        u2.scale(0.25).axpy(0.75, u);
        euler(h2, u2, h3, u3);
        h.scale(Real(1) / 3).axpy(Real(2) / 3, h3);
        u.scale(Real(1) / 3).axpy(Real(2) / 3, u3);
        Real m;
        VecMin(h.global_vec(), nullptr, &m);
        return std::min(lo, m * Real(N));
    }

    // A time step of CFL 0.2 for the fastest of |u| + sqrt(g h) (velocities as values over edges of length dx).
    Real dt(const Form& h, const Form& u) const
    {
        Real hm, um;
        VecMax(h.global_vec(), nullptr, &hm);
        VecNorm(u.global_vec(), NORM_INFINITY, &um);
        const Real dx = Real(1) / Real(N);
        return 0.2 * dx / (um / dx + std::sqrt(gravity * std::max<Real>(hm * Real(N), 1e-12)));
    }

    // The depth of a surface eta(x) over the island (zero where the bottom is above it).
    Form depth(const std::function<Real(Real)>& eta) const
    {
        Form d = B->from_function(
            [eta](std::span<const Real> x, std::span<Scalar> v) { v[0] = std::max<Real>(0, eta(x[0]) - island(x[0])); });
        return (*star_b)(d);
    }
};

struct Run {
    Real min_h = std::numeric_limits<Real>::infinity();
    Real mass = 0, umax = 0, eta = 0; // relative mass change, max |u| and max |eta - H0| over wet cells at T
    std::vector<Real> h;
    bool finite = true;
};

Run run(Shore& m, Form h, Real T)
{
    Run r;
    Form u = m.U->zeros();
    Real m0;
    VecSum(h.global_vec(), &m0);
    Real t = 0;
    while (t < T - 1e-12) {
        const Real dt = std::min(m.dt(h, u), T - t);
        r.min_h = std::min(r.min_h, m.step(h, u, dt));
        t += dt;
        Real n2;
        VecNorm(h.global_vec(), NORM_2, &n2);
        if (!std::isfinite(n2)) {
            r.finite = false;
            break;
        }
    }
    Real m1;
    VecSum(h.global_vec(), &m1);
    r.mass = std::abs(m1 - m0) / m0;
    VecNorm(u.global_vec(), NORM_INFINITY, &r.umax);
    r.umax *= Real(m.N);
    r.h = values((*m.star_h)(h));
    const std::vector<Real> bv = values(m.b);
    for (std::size_t i = 0; i < r.h.size(); ++i)
        if (r.h[i] > Shore::h_dry) r.eta = std::max(r.eta, std::abs(r.h[i] + bv[i] - H0));
    return r;
}

// Variants: plain, positive bound, reference -b with faces of order 2, and of order 6, each without and with
// the bound.
const char* const shore_variants[] = {"", "+pos", "+ref", "+ref+pos", "+ref6", "+ref6+pos"};
const int shore_face_order[] = {0, 0, 2, 2, 6, 6};

} // namespace shore_case

// Near-dry shore: a lake at rest around a dry island, and a hump of the surface (0.2 on 0.9 < x < 1.1) running
// up the island, with six variants of each spec (plain, positive bound, reference -b with centered faces of
// order 2 or 6, each without and with the bound). Prints the smallest depth density over every stage, the
// mass change, and at T the largest |u| and |eta - H0| over wet cells (rest) or the largest |u| and the L1
// error of the depth against the fine run (WENO5-Z with the bound and no reference, 4 times finer).
void shore(PetscInt N, const std::vector<std::string>& specs, Real T)
{
    using namespace shore_case;
    PetscPrintf(PETSC_COMM_WORLD, "# near-dry shore, 1D, N = %d, T = %.2f\n%-26s %-6s %-11s %-10s %-10s %-10s\n",
                int(N), double(T), "recon", "case", "min h", "mass", "|u|/|eta|", "L1 h");
    const int width = std::max({width_of(specs), width_of({"weno:5:z:eps=1e-40"}), 3}) + 1;
    auto hump = [](Real x) { return H0 + (x > 0.9 && x < 1.1 ? 0.2 : 0.0); };
    const int factor = 4;
    Shore fine(N * factor, width);
    fine.use("weno:5:z:eps=1e-40", 0, true);
    const Run rf = run(fine, fine.depth(hump), T);
    PetscPrintf(PETSC_COMM_WORLD, "# fine run (WENO5-Z+pos, N = %d): min h %.2e, mass %.2e, |u| %.2e%s\n",
                int(N * factor), double(rf.min_h), double(rf.mass), double(rf.umax), rf.finite ? "" : ", NOT FINITE");
    std::vector<Real> ef(std::size_t(2 * N), 0);
    for (std::size_t i = 0; i < rf.h.size(); ++i) ef[i / factor] += rf.h[i] / factor;
    for (const auto& spec : specs)
        for (int v = 0; v < 6; ++v) {
            Shore m(N, width);
            m.use(spec, shore_face_order[v], v % 2 == 1);
            const std::string label = spec + shore_variants[v];
            const Run rest = run(m, m.depth([](Real) { return H0; }), T);
            PetscPrintf(PETSC_COMM_WORLD, "%-26s %-6s %-11.2e %-10.2e %-10.2e %-10s\n", label.c_str(), "rest",
                        double(rest.min_h), double(rest.mass), double(rest.finite ? std::max(rest.umax, rest.eta) : NAN),
                        "-");
            const Run wave = run(m, m.depth(hump), T);
            Real l1 = 0;
            for (std::size_t i = 0; i < ef.size(); ++i) l1 += std::abs(wave.h[i] - ef[i]);
            l1 /= Real(N); // integral over [0, 2] of |h - h_fine|
            PetscPrintf(PETSC_COMM_WORLD, "%-26s %-6s %-11.2e %-10.2e %-10.2e %-10.3e\n", label.c_str(), "wave",
                        double(wave.min_h), double(wave.mass), double(wave.umax), double(wave.finite ? l1 : NAN));
        }
}

namespace bounded_ratio_case {

// Transport of a carrier rho (1 on 0.6 < x < 1.4, 1e-8 elsewhere, smoothed over 0.05) and s = sigma rho
// with the velocity 1 on the periodic [0, 2] for one period (the exact solution is the initial state), with
// sigma = sigma_ref + a jump of 0.5 on 0.9 < x < 1.0 and the smooth reference ratio sigma_ref = 1.5 +
// 0.5 sin(pi x).
Real carrier(Real x)
{
    auto edge = [](Real t) { return 0.5 * (1 + std::tanh(t / 0.05)); };
    return 1e-8 + edge(x - 0.6) * edge(1.4 - x);
}
Real sigma_ref(Real x) { return 1.5 + 0.5 * std::sin(test::pi * x); }
Real sigma(Real x) { return sigma_ref(x) + (x > 0.9 && x < 1.0 ? 0.5 : 0.0); }

} // namespace bounded_ratio_case

// Bounded ratio: the transport above with five ways to reconstruct s: "mr" (MixingRatio with bounds [1, 2.5],
// no reference), "ref" (centered ratio reference, unbounded), and "ref-local", "ref-relaxed", "ref-global" (the
// reference with bounds [1, 2.5] and those RatioBounds). Prints the largest excursion of sigma outside the
// bounds on cells where rho > 1e-4 over every stage, and the L1 errors of s and of sigma (rho > 1e-4) at T = 2.
void bounded_ratio(PetscInt N, const std::vector<std::string>& specs)
{
    using namespace bounded_ratio_case;
    PetscPrintf(PETSC_COMM_WORLD, "# bounded ratio, 1D, N = %d, one period\n%-22s %-12s %-11s %-11s %-11s\n",
                int(N), "recon", "option", "excursion", "L1 s", "L1 sigma");
    const auto M = test::make_box_manifold(1, {2 * N, 1, 1}, {2, 1, 1}, {true, true, true},
                                           GridMapping::twisted_on_primal(), width_of(specs) + 1);
    const SpacePtr H = M->space(1, Orientation::Twisted), V = M->space(0, Orientation::Twisted);
    auto cells = [&](const std::function<Real(Real)>& f) {
        return H->from_function([f](std::span<const Real> x, std::span<Scalar> v) { v[0] = f(x[0]); }, {8});
    };
    const Form rho0 = cells(carrier), s0 = cells([](Real x) { return sigma(x) * carrier(x); });
    const Form ref = cells([](Real x) { return sigma_ref(x) * carrier(x); }), ref_rho = rho0.copy();
    Form X = V->zeros();
    X.fill(1);
    const Real lo = 1, hi = 2.5;
    const char* const options[] = {"mr", "ref", "ref-local", "ref-relaxed", "ref-global"};
    for (const auto& spec : specs)
        for (const char* opt : options) {
            ExtrusionScheme::Options o;
            test::apply_recon_spec(spec, o);
            const std::string os = opt;
            const bool bounded = os != "ref";
            if (bounded) o.bound = FaceBound::Positive;
            if (os == "ref-relaxed") o.ratio_bounds = RatioBounds::Relaxed;
            if (os == "ref-global") o.ratio_bounds = RatioBounds::Global;
            const auto sc = ExtrusionScheme::create(o);
            Form rho = rho0.copy(), s = s0.copy(), cr = rho0.copy();
            const auto ir = InteriorProduct::create(V, H, sc);
            const MixingRatio mr = bounded ? MixingRatio{&cr, lo, hi} : MixingRatio{&cr};
            const auto is = os == "mr" ? InteriorProduct::create(V, H, sc, mr)
                                       : InteriorProduct::create(V, H, sc, mr,
                                                                 ReferenceState{&ref, ReferenceFace::Centered, &ref_rho});
            const auto d = ExteriorDerivative::create(V);
            Real excursion = 0;
            auto record = [&](const Form& r, const Form& q) {
                const std::vector<Real> rv = values(r), qv = values(q);
                for (std::size_t i = 0; i < rv.size(); ++i)
                    if (rv[i] * Real(N) > 1e-4) {
                        const Real sg = qv[i] / rv[i];
                        excursion = std::max({excursion, lo - sg, sg - hi});
                    }
            };
            const Real dx = Real(1) / Real(N), dt = 0.2 * dx;
            const int steps = int(std::lround(2 / dt));
            auto euler = [&](const Form& r0, const Form& q0, Form& r1, Form& q1) {
                VecCopy(r0.global_vec(), cr.global_vec());
                const Form kr = (*d)((*ir)(X, cr)), ks = (*d)((*is)(X, q0));
                r1 = r0.copy();
                r1.axpy(-dt, kr);
                q1 = q0.copy();
                q1.axpy(-dt, ks);
            };
            Form r1 = H->zeros(), q1 = H->zeros(), r2 = H->zeros(), q2 = H->zeros();
            for (int k = 0; k < steps; ++k) {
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
            const std::vector<Real> sv = values(s), se = values(s0), rv = values(rho), re = values(rho0);
            Real l1s = 0, l1g = 0;
            for (std::size_t i = 0; i < sv.size(); ++i) {
                l1s += std::abs(sv[i] - se[i]);
                if (re[i] * Real(N) > 1e-4) l1g += std::abs(sv[i] / rv[i] - se[i] / re[i]) * dx;
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-22s %-12s %-11.2e %-11.3e %-11.3e\n", spec.c_str(), opt,
                        double(excursion), double(l1s), double(l1g));
        }
}

// ---------------------------------------------------------------- limiters with a reference on block stencils

namespace blocks2d_case {

// The unit square, periodic, velocity (1, 1): after T = 1 the exact solution is the initial state.
Real smooth_box(Real x, Real a, Real b)
{
    auto edge = [](Real t) { return 0.5 * (1 + std::tanh(t / 0.04)); };
    return edge(x - a) * edge(b - x);
}

} // namespace blocks2d_case

// Limiters with a reference on block stencils (specs may end in /block, /directional or /sector), 2D periodic
// unit square, transport by the velocity (1, 1) for one period with SSP-RK3 at dt = cfl dx (argument 5,
// default 0.2; exact solution: the initial state).
// - dry: h = max(0, 1 - b) + a hump of 0.3 on 0.15 < x < 0.3 over the island b = 1.25 exp(-r^2 / 0.15^2)
//   centred at (0.55, 0.55), with the offset reference -b: plain, +pos (FaceBound::Positive), +ref, +ref+pos.
//   The reference is not an equilibrium of this transport; the case measures what the bound and the reference
//   cost or gain in accuracy, and positivity. Prints the smallest depth density over every stage and the L1
//   error of h at T.
// - ratio: a carrier (1 on a smoothed square 0.25 < x, y < 0.75, 1e-8 elsewhere) and s = sigma rho with sigma =
//   sigma_ref + 0.5 on 0.45 < x < 0.55, sigma_ref = 1.5 + 0.5 sin(2 pi x) sin(2 pi y), bounds [1, 2.5]: the
//   options of bounded_ratio() (mr, ref, ref-local, ref-relaxed, ref-global). Prints the largest excursion of
//   sigma outside the bounds (rho > 1e-4, every stage) and the L1 errors of s and sigma at T.
void blocks2d(const std::string& what, PetscInt N, const std::vector<std::string>& specs, Real cfl)
{
    using namespace blocks2d_case;
    const auto M = test::make_box_manifold(2, {N, N, 1}, {1, 1, 1}, {true, true, true},
                                           GridMapping::twisted_on_primal(), width_of(specs) + 1);
    const SpacePtr H = M->space(2, Orientation::Twisted), V = M->space(1, Orientation::Twisted);
    auto cells = [&](const std::function<Real(Real, Real)>& f) {
        return H->from_function([f](std::span<const Real> x, std::span<Scalar> v) { v[0] = f(x[0], x[1]); }, {6});
    };
    const Form X = test::from_components(V, test::flux_of([](std::span<const Real>, Real* v) { v[0] = v[1] = 1; }, 2),
                                         {4});
    const auto d = ExteriorDerivative::create(V);
    const int steps = int(std::lround(Real(N) / cfl));
    const Real dx = Real(1) / Real(N), dt = Real(1) / Real(steps);
    const Real area = dx * dx;
    // SSP-RK3 of the pair (r, q) (r unused when null), recording every stage.
    auto rk3 = [&](auto&& rhs, Form* r, Form& q, auto&& record) {
        Form r1 = H->zeros(), q1 = H->zeros(), r2 = H->zeros(), q2 = H->zeros();
        Form kr = H->zeros(), kq = H->zeros();
        auto euler = [&](const Form* r0, const Form& q0, Form& ro, Form& qo) {
            rhs(r0, q0, kr, kq);
            if (r0) {
                ro = r0->copy();
                ro.axpy(-dt, kr);
            }
            qo = q0.copy();
            qo.axpy(-dt, kq);
        };
        for (int k = 0; k < steps; ++k) {
            euler(r, q, r1, q1);
            record(r ? &r1 : nullptr, q1);
            euler(r ? &r1 : nullptr, q1, r2, q2);
            if (r) r2.scale(0.25).axpy(0.75, *r);
            q2.scale(0.25).axpy(0.75, q);
            record(r ? &r2 : nullptr, q2);
            euler(r ? &r2 : nullptr, q2, r1, q1);
            if (r) r->scale(Real(1) / 3).axpy(Real(2) / 3, r1);
            q.scale(Real(1) / 3).axpy(Real(2) / 3, q1);
            record(r, q);
        }
    };
    if (what == "dry") {
        PetscPrintf(PETSC_COMM_WORLD, "# dry island, 2D, N = %d, one period\n%-40s %-11s %-11s\n", int(N), "recon",
                    "min h", "L1 h");
        auto island = [](Real x, Real y) {
            return 1.25 * std::exp(-((x - 0.55) * (x - 0.55) + (y - 0.55) * (y - 0.55)) / (0.15 * 0.15));
        };
        const Form h0 = cells([&](Real x, Real y) {
            return std::max<Real>(0, 1 - island(x, y)) + (x > 0.15 && x < 0.3 ? 0.3 : 0.0);
        });
        const Form ref = cells([&](Real x, Real y) { return -island(x, y); });
        const char* const variants[] = {"", "+pos", "+ref", "+ref+pos"};
        for (const auto& spec : specs)
            for (int v = 0; v < 4; ++v) {
                ExtrusionScheme::Options o;
                apply_spec(spec, o);
                if (v % 2 == 1) o.bound = FaceBound::Positive;
                const auto sc = ExtrusionScheme::create(o);
                const auto ip = v >= 2 ? InteriorProduct::create(V, H, sc, ReferenceState{&ref})
                                       : InteriorProduct::create(V, H, sc);
                Form h = h0.copy();
                Real lo = std::numeric_limits<Real>::infinity();
                rk3([&](const Form*, const Form& q0, Form&, Form& kq) { d->apply((*ip)(X, q0), kq); }, nullptr, h,
                    [&](const Form*, const Form& q) {
                        Real m;
                        VecMin(q.global_vec(), nullptr, &m);
                        lo = std::min(lo, m / area);
                    });
                const std::vector<Real> hv = values(h), ev = values(h0);
                Real l1 = 0;
                for (std::size_t i = 0; i < hv.size(); ++i) l1 += std::abs(hv[i] - ev[i]);
                const std::string label = spec + variants[v];
                PetscPrintf(PETSC_COMM_WORLD, "%-40s %-11.2e %-11.3e\n", label.c_str(), double(lo), double(l1));
            }
        return;
    }
    PetscPrintf(PETSC_COMM_WORLD, "# bounded ratio, 2D, N = %d, one period\n%-40s %-12s %-11s %-11s %-11s\n", int(N),
                "recon", "option", "excursion", "L1 s", "L1 sigma");
    auto carrier = [](Real x, Real y) { return 1e-8 + smooth_box(x, 0.25, 0.75) * smooth_box(y, 0.25, 0.75); };
    auto sref = [](Real x, Real y) { return 1.5 + 0.5 * std::sin(2 * test::pi * x) * std::sin(2 * test::pi * y); };
    const Form rho0 = cells(carrier);
    const Form s0 = cells([&](Real x, Real y) { return (sref(x, y) + (x > 0.45 && x < 0.55 ? 0.5 : 0.0)) * carrier(x, y); });
    const Form ref = cells([&](Real x, Real y) { return sref(x, y) * carrier(x, y); }), ref_rho = rho0.copy();
    const Real lo = 1, hi = 2.5;
    const char* const options[] = {"mr", "ref", "ref-local", "ref-relaxed", "ref-global"};
    for (const auto& spec : specs)
        for (const char* opt : options) {
            ExtrusionScheme::Options o;
            apply_spec(spec, o);
            const std::string os = opt;
            const bool bounded = os != "ref";
            if (bounded) o.bound = FaceBound::Positive;
            if (os == "ref-relaxed") o.ratio_bounds = RatioBounds::Relaxed;
            if (os == "ref-global") o.ratio_bounds = RatioBounds::Global;
            const auto sc = ExtrusionScheme::create(o);
            Form rho = rho0.copy(), s = s0.copy(), cr = rho0.copy();
            const auto ir = InteriorProduct::create(V, H, sc);
            const MixingRatio mr = bounded ? MixingRatio{&cr, lo, hi} : MixingRatio{&cr};
            const auto is = os == "mr" ? InteriorProduct::create(V, H, sc, mr)
                                       : InteriorProduct::create(V, H, sc, mr,
                                                                 ReferenceState{&ref, ReferenceFace::Centered, &ref_rho});
            Real excursion = 0;
            rk3(
                [&](const Form* r0, const Form& q0, Form& kr, Form& kq) {
                    VecCopy(r0->global_vec(), cr.global_vec());
                    d->apply((*ir)(X, cr), kr);
                    d->apply((*is)(X, q0), kq);
                },
                &rho, s,
                [&](const Form* r, const Form& q) {
                    const std::vector<Real> rv = values(*r), qv = values(q);
                    for (std::size_t i = 0; i < rv.size(); ++i)
                        if (rv[i] / area > 1e-4) {
                            const Real sg = qv[i] / rv[i];
                            excursion = std::max({excursion, lo - sg, sg - hi});
                        }
                });
            const std::vector<Real> sv = values(s), se = values(s0), rv = values(rho), re = values(rho0);
            Real l1s = 0, l1g = 0;
            for (std::size_t i = 0; i < sv.size(); ++i) {
                l1s += std::abs(sv[i] - se[i]);
                if (re[i] / area > 1e-4) l1g += std::abs(sv[i] / rv[i] - se[i] / re[i]) * area;
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-40s %-12s %-11.2e %-11.3e %-11.3e\n", spec.c_str(), opt,
                        double(excursion), double(l1s), double(l1g));
        }
}

// ---------------------------------------------------------------- mapped grids: the geometric carrier

namespace mapped_case {

namespace mp = test::mapped;

std::shared_ptr<const ExtrusionScheme> geometric(const std::string& spec, bool on)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.geometric_carrier = on;
    return ExtrusionScheme::create(o);
}

// The cell integrals of 1 (with exterior values beyond walls).
Form unit_density(const SpacePtr& V, bool walls)
{
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; };
    Form u = V->from_function(one, FieldKind::Components);
    if (walls) u.set_exterior_values(one, FieldKind::Components);
    return u;
}

// The grids of the uniform-state table: the periodic perturbation of the identity (eps 0.1), its degree-1
// interpolant (det J jumps across cells: a "jittered" grid), and the terrain-following box with walls.
std::shared_ptr<const DiscreteManifold> grid(const std::string& name, PetscInt N, int width)
{
    const int n = 2;
    const mp::Perturbed P{n, Real(0.1)};
    if (name == "perturbed")
        return mp::analytic_manifold(n, {true, true, true}, [&](auto& o) {
            o.map = P.map();
            o.jacobian = P.jacobian();
        }, {N, N, 1}, GridMapping::twisted_on_primal(), width);
    if (name == "polynomial1")
        return mp::polynomial_manifold(n, {true, true, true}, P.map(), [](auto& o) { o.degree = 1; }, {N, N, 1},
                                       GridMapping::twisted_on_primal(), width);
    const mp::Terrain T{n};
    return mp::analytic_manifold(n, {true, false, true}, [&](auto& o) {
        o.map = T.map();
        o.jacobian = T.jacobian();
    }, {N, N, 1}, GridMapping::twisted_on_primal(), width);
}

} // namespace mapped_case

// Uniform states and transport on mapped grids, 2D, N x N cells, without and with the geometric carrier
// (ExtrusionOptions::geometric_carrier):
// - the residual max |d i_F alpha| / max |i_F alpha| of alpha = 1.3 times the cell integrals of 1 under the
//   divergence-free flux F = d psi (psi vanishing at the walls), on the three grids of grid();
// - transport of a smooth periodic bump of physical density sigma = 1 + 0.5 exp(-(sin^2(pi (x - 1/2)) +
//   sin^2(pi (y - 1/2))) / 0.15^2) by the constant velocity (1, 1/2) on the perturbed and degree-1 grids for
//   t = 2 (back to the start; SSP-RK3, CFL 0.2 by default): L1 error of the physical density and its drift max |sigma - 1.3|
//   of the uniform state 1.3 under the same flux (its de Rham map, divergence free to quadrature).
void uniform(PetscInt N, const std::vector<std::string>& specs, Real cfl)
{
    using namespace mapped_case;
    PetscPrintf(PETSC_COMM_WORLD, "# uniform states on mapped grids, 2D, N = %d (ref: reference densities; geo: geometric carrier)\n"
                "%-12s %-22s %-10s %-10s %-10s %-10s %-10s %-10s\n",
                int(N), "grid", "recon", "res ref", "res geo", "L1 ref", "L1 geo", "drift ref", "drift geo");
    const int width = width_of(specs);
    for (const std::string gname : {"perturbed", "polynomial1", "terrain"}) {
        const auto M = grid(gname, N, width);
        const bool walls = gname == "terrain";
        const auto V = M->space(2, Orientation::Twisted);
        const auto XS = M->space(1, Orientation::Twisted);
        const auto Psi = M->space(0, Orientation::Twisted);
        const mp::Terrain T{2};
        const Form psi = Psi->from_function([&](std::span<const Real> x, std::span<Scalar> v) {
            if (walls) {
                Real xi[3] = {x[0], 0, 0}, b, db[2];
                T.bottom(xi, b, db);
                const Real eta = (x[1] - b) / (1 - b / T.height());
                v[0] = std::sin(test::pi * eta) * (1 + 0.5 * std::cos(2 * test::pi * x[0]));
            } else {
                v[0] = std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]) + 0.3 * std::cos(2 * test::pi * x[1]);
            }
        });
        const Form F = (*ExteriorDerivative::create(Psi))(psi);
        const Form unit = unit_density(V, walls);
        Form alpha = unit.copy();
        alpha.scale(1.3);
        const OpPtr dV = ExteriorDerivative::create(XS);
        // Transport (periodic grids only): flux of the constant velocity, the bump, and the uniform state.
        const Form U = walls ? XS->zeros() : XS->from_function([](std::span<const Real>, std::span<Scalar> v) {
            v[0] = 1;
            v[1] = 0.5;
        }, FieldKind::NMinusOneForm, {12});
        const auto bump = [](std::span<const Real> x, std::span<Scalar> v) {
            const Real a = std::sin(test::pi * (x[0] - 0.5)), b = std::sin(test::pi * (x[1] - 0.5));
            v[0] = 1 + 0.5 * std::exp(-(a * a + b * b) / (0.15 * 0.15));
        };
        const Form a0 = walls ? V->zeros() : V->from_function(bump, FieldKind::Components, {8});
        for (const auto& spec : specs) {
            Real res[2], l1[2] = {0, 0}, drift[2] = {0, 0};
            for (int geo = 0; geo < 2; ++geo) {
                const auto s = geometric(spec, geo == 1);
                const auto ip = InteriorProduct::create(XS, V, s);
                const Form f = (*ip)(F, alpha);
                res[geo] = (*dV)(f).norm_max() / f.norm_max();
                if (walls) continue;
                const Real t_end = 2, dt0 = cfl / (Real(N) * 1.12);
                const int steps = int(std::ceil(t_end / dt0));
                const Real dt = t_end / steps;
                auto rhs = [&](const Form& a) {
                    Form r = (*dV)((*ip)(U, a));
                    r.scale(-1);
                    return r;
                };
                auto run = [&](Form a) {
                    for (int k = 0; k < steps; ++k) {
                        Form a1 = a.copy();
                        a1.axpy(dt, rhs(a));
                        Form a2 = a.copy();
                        a2.scale(0.75);
                        a2.axpy(0.25, a1);
                        a2.axpy(0.25 * dt, rhs(a1));
                        Form a3 = a.copy();
                        a3.scale(1.0 / 3);
                        a3.axpy(2.0 / 3, a2);
                        a3.axpy(2.0 / 3 * dt, rhs(a2));
                        a = std::move(a3);
                    }
                    return a;
                };
                const std::vector<Real> u = values(unit), e0 = values(a0), e1 = values(run(a0.copy())),
                                        w1 = values(run(alpha.copy()));
                Real area = 0;
                for (std::size_t i = 0; i < u.size(); ++i) {
                    l1[geo] += std::abs(e1[i] - e0[i]);
                    area += u[i];
                    drift[geo] = std::max(drift[geo], std::abs(w1[i] / u[i] - 1.3));
                }
                l1[geo] /= area;
            }
            PetscPrintf(PETSC_COMM_WORLD, "%-12s %-22s %-10.2e %-10.2e %-10.3e %-10.3e %-10.2e %-10.2e\n", gname.c_str(),
                        spec.c_str(), double(res[0]), double(res[1]), double(l1[0]), double(l1[1]), double(drift[0]),
                        double(drift[1]));
        }
    }
}

// The atmosphere at rest over a mountain: compressible Euler in the collocated Lie-Poisson form of column()
// on a terrain-following grid of [0, 20 km] x [0, 10 km] (2N x N cells, periodic in x, walls at the ground
// and the lid) over the mountain b = 1 km exp(-(sin(pi (x - 10 km) / 20 km) / 0.15)^2). States isothermal
// and stable (constant Brunt-Vaisala frequency), cells from the centre values (the value at the image of the
// reference centre times the cell integral of 1) and from the de Rham map, B from the physical cell
// densities. Prints |R| / |gravity term| over the whole domain for the four transports of the second
// density, without and with the geometric carrier.
void mountain(PetscInt N, const std::vector<std::string>& specs)
{
    using namespace mapped_case;
    PetscPrintf(PETSC_COMM_WORLD, "# atmosphere at rest over a mountain, 2D terrain-following, %d x %d: |R| / |gravity term|\n"
                "%-12s %-22s %-8s %-10s %-10s %-10s %-10s\n",
                int(2 * N), int(N), "state", "recon", "flux", "centre", "deRham", "centre geo", "deRham geo");
    const Real g = 9.80616, Rd = 287.0, cp = 1004.5, kappa = Rd / cp, gamma = cp / (cp - Rd), p0 = 1e5;
    mp::Terrain T{2};
    T.h0 = 1000;
    T.L = {20e3, 10e3, 1};
    const auto M = mp::analytic_manifold(2, {true, false, true}, [&](auto& o) {
        o.map = T.map();
        o.jacobian = T.jacobian();
        for (std::size_t a = 0; a < o.lengths.size(); ++a) o.lengths[a] = T.L[a];
    }, {2 * N, N, 1}, GridMapping::twisted_on_primal(), width_of(specs));
    const auto H = M->space(2, Orientation::Twisted);
    const auto C = H->dual_space();
    const auto U = M->space(FormType{2, Orientation::Twisted, Bundle::cotangent(2, Orientation::Straight)})->dual_space();
    const Form unit = unit_density(H, true);
    const Form z = C->from_function([](auto x, auto v) { v[0] = x[1]; });
    for (const std::string state : {"isothermal", "stable"}) {
        const auto TP = [&](Real x, Real& Tz, Real& p) {
            if (state == "isothermal") {
                Tz = 250;
                p = p0 * std::exp(-g * x / (Rd * Tz));
            } else {
                const Real Nb = 0.01, th0 = 300, th = th0 * std::exp(Nb * Nb * x / g);
                const Real pi = 1 + g * g / (cp * th0 * Nb * Nb) * (std::exp(-Nb * Nb * x / g) - 1);
                Tz = th * pi;
                p = p0 * std::pow(pi, 1 / kappa);
            }
        };
        const auto rho_of = [&](Real x) {
            Real Tz, p;
            TP(x, Tz, p);
            return p / (Rd * Tz);
        };
        const auto s_of = [&](Real x) {
            Real Tz, p;
            TP(x, Tz, p);
            return cp * std::log(Tz * std::pow(p0 / p, kappa) / 250);
        };
        // Centre values (z_c the height of the image of the reference centre) and de Rham cells.
        std::vector<Form> D1s, D2s, B1s, B2s;
        {
            Form r = unit.copy(), sv = unit.copy();
            const std::vector<Real> zc = values(z);
            PetscScalar *pr, *ps;
            VecGetArray(r.global_vec(), &pr);
            VecGetArray(sv.global_vec(), &ps);
            for (std::size_t i = 0; i < zc.size(); ++i) {
                ps[i] *= rho_of(zc[i]) * s_of(zc[i]);
                pr[i] *= rho_of(zc[i]);
            }
            VecRestoreArray(sv.global_vec(), &ps);
            VecRestoreArray(r.global_vec(), &pr);
            D1s.push_back(std::move(r));
            D2s.push_back(std::move(sv));
        }
        D1s.push_back(H->from_function([&](auto x, auto v) { v[0] = rho_of(x[1]); }, FieldKind::Components, {6}));
        D2s.push_back(
            H->from_function([&](auto x, auto v) { v[0] = rho_of(x[1]) * s_of(x[1]); }, FieldKind::Components, {6}));
        for (int c = 0; c < 2; ++c) {
        const Form& D1 = D1s[std::size_t(c)];
        const Form& D2 = D2s[std::size_t(c)];
        Form B1 = C->zeros(), B2 = C->zeros();
        {
            const std::vector<Real> r = values(D1), sv = values(D2), u = values(unit), zc = values(z);
            PetscScalar *b1, *b2;
            VecGetArray(B1.global_vec(), &b1);
            VecGetArray(B2.global_vec(), &b2);
            for (std::size_t i = 0; i < r.size(); ++i) {
                const Real rc = r[i] / u[i], sp = sv[i] / r[i], theta = 250 * std::exp(sp / cp);
                const Real Tc = p0 * std::pow(rc * Rd * theta / p0, gamma) / (rc * Rd);
                b1[i] = cp * Tc - Tc * sp + g * zc[i];
                b2[i] = Tc;
            }
            VecRestoreArray(B2.global_vec(), &b2);
            VecRestoreArray(B1.global_vec(), &b1);
        }
        B1.set_boundary_values(BoundaryRegion::all(), [&](auto x, auto v) {
            Real Tz, p;
            TP(x[1], Tz, p);
            v[0] = cp * Tz - Tz * s_of(x[1]) + g * x[1];
        });
        B2.set_boundary_values(BoundaryRegion::all(), [&](auto x, auto v) {
            Real Tz, p;
            TP(x[1], Tz, p);
            v[0] = Tz;
        });
        B1s.push_back(std::move(B1));
        B2s.push_back(std::move(B2));
        }
        Form phi = z.copy();
        phi.scale(g);
        for (const auto& spec : specs)
            for (const std::string option : ratio_options) {
                if (option == "mr" && spec == "centered") continue;
                Real r[4];
                for (int geo = 0; geo < 2; ++geo)
                    for (std::size_t c = 0; c < 2; ++c)
                        r[2 * geo + int(c)] = lp_residual(U, H, geometric(spec, geo == 1), option, D1s[c], D2s[c],
                                                          B1s[c], B2s[c], {}, &phi);
                PetscPrintf(PETSC_COMM_WORLD, "%-12s %-22s %-8s %-10.2e %-10.2e %-10.2e %-10.2e\n", state.c_str(),
                            spec.c_str(), option.c_str(), double(r[0]), double(r[1]), double(r[2]), double(r[3]));
            }
    }
}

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
        else if (mode == "thermal")
            thermal(N, specs, argc > 5 ? argv[5][0] : 'c', argc > 6 ? std::stod(argv[6]) : 0.5);
        else if (mode == "thermal-pulse")
            thermal_pulse(N, specs, argc > 5 ? argv[5][0] : 'c', argc > 6 ? std::stod(argv[6]) : 1e-3,
                          argc > 7 ? std::stoi(argv[7]) : 8);
        else if (mode == "thermal-lp")
            thermal_lp(N, specs);
        else if (mode == "column")
            column(N, specs);
        else if (mode == "ratio-cost")
            ratio_cost(N, specs);
        else if (mode == "shore")
            shore(N, specs, argc > 5 ? std::stod(argv[5]) : 0.4);
        else if (mode == "bounded-ratio")
            bounded_ratio(N, specs);
        else if (mode == "blocks-dry")
            blocks2d("dry", N, specs, argc > 5 ? std::stod(argv[5]) : 0.2);
        else if (mode == "blocks-ratio")
            blocks2d("ratio", N, specs, argc > 5 ? std::stod(argv[5]) : 0.2);
        else if (mode == "uniform")
            uniform(N, specs, argc > 5 ? std::stod(argv[5]) : 0.2);
        else if (mode == "mountain")
            mountain(N, specs);
        else if (mode == "transport")
            transport(N, specs, argc > 5 ? std::stod(argv[5]) : 0.1, argc > 6 ? std::stod(argv[6]) : 0.25);
        else if (mode == "implicit")
            implicit_transport(N, specs, argc > 5 ? std::stod(argv[5]) : 0.1, argc > 6 ? std::stod(argv[6]) : 1.0,
                               argc > 7 ? std::stod(argv[7]) : 1.0, argc > 8 ? argv[8] : "smooth");
        else
            throw std::invalid_argument("unknown mode " + mode);
    } catch (const std::exception& e) {
        PetscPrintf(PETSC_COMM_WORLD, "error: %s\n", e.what());
        status = 1;
    }
    PetscFinalize();
    return status;
}
