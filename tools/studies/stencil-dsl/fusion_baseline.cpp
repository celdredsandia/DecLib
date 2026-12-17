// Baseline for the stencil DSL plan (plans/TODO-stencil-dsl.md): what a
// ComposedOperator costs today against the single kernel a compiler would
// generate for the same expression. See FINDINGS.md.
//
// Two operators on straight 0-forms u of a periodic box:
//
//   A(u) = star^-1 d star d u + u^3               (nonlinear Poisson residual)
//   B(u) = star^-1 d star ((1 + u^2) ^ d u)       (nonlinear diffusion)
//
// each evaluated (1) as a ComposedOperator with one node per operator,
// (2) by one hand-written Kokkos kernel that reads the ghosted local
// vector of u and the same measure fields and writes a local vector
// (then DMLocalToGlobal, as the library's kernels do), and (3) by the same
// kernel writing the owned values of the global vector directly, and (4)
// by the kernel an optimizing code generator would emit: the expression
// specialized at compile time, the state-independent ratios of measures
// hoisted into coefficient fields computed once, and one vectorized loop
// per grid row (also timed under Kokkos::MDRangePolicy and without the
// hoisting, to separate the effects). The tangent of A, DA(u) v, is timed
// the same way. Kernels
// launched per application are counted with the Kokkos profiling hooks.
#include <petscvec_kokkos.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <string>
#include <vector>

#include <declib/declib.hpp>
#include <declib/stag/detail/layout.hpp>

namespace {

using namespace declib;
namespace sd = declib::stag::detail;

long g_kernels = 0;
void count_kernel(const char*, const uint32_t, uint64_t*) { ++g_kernels; }

struct Timing {
    double best_ms = 0, mean_ms = 0;
    long kernels = 0;
};

Timing time_it(const std::function<void()>& f, int reps)
{
    for (int i = 0; i < 3; ++i) f();
    Kokkos::fence();
    g_kernels = 0;
    f();
    Kokkos::fence();
    Timing t;
    t.kernels = g_kernels;
    t.best_ms = 1e300;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        Kokkos::fence();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        t.best_ms = std::min(t.best_ms, ms);
        t.mean_ms += ms / reps;
    }
    return t;
}

// The fields a fused kernel reads: ghosted local views and their layouts.
struct Fields {
    sd::LocalLayout ul, el, vl; // layouts of 0-forms, edge fields, vertex fields
    int uslot = 0, eslot[3] = {0, 0, 0}, vslot = 0;
    Vec m_edge, m_dual_face, m_vertex, m_dual_cell;
    sd::Box box;
    int n[3] = {1, 1, 1}; // owned extent (periodic, one rank)
};

Fields fields_of(const DiscreteManifold& M, const FormSpace& V0)
{
    const int dim = M.dimension();
    const Geometry& G = M.geometry();
    Fields f;
    f.m_edge = G.measure(CellSet{Complex::Primal, 1}).local_vec();
    f.m_dual_face = G.measure(CellSet{Complex::Dual, dim - 1}).local_vec();
    f.m_vertex = G.measure(CellSet{Complex::Primal, 0}).local_vec();
    f.m_dual_cell = G.measure(CellSet{Complex::Dual, dim}).local_vec();
    DM edm, vdm;
    PetscCallAbort(PETSC_COMM_WORLD, VecGetDM(f.m_edge, &edm));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetDM(f.m_vertex, &vdm));
    f.ul = sd::local_layout(V0.dm());
    f.el = sd::local_layout(edm);
    f.vl = sd::local_layout(vdm);
    f.uslot = sd::slots_of(V0.dm(), dim).s[sd::stratum_index(0u, dim)][0];
    f.vslot = sd::slots_of(vdm, dim).s[sd::stratum_index(0u, dim)][0];
    for (int a = 0; a < dim; ++a) f.eslot[a] = sd::slots_of(edm, dim).s[sd::stratum_index(1u << a, dim)][0];
    f.box = sd::owned_cells(V0.dm(), 0u);
    for (int a = 0; a < 3; ++a) f.n[a] = f.box.hi[a] - f.box.lo[a];
    return f;
}

enum class Kind { Poisson, PoissonTangent, Diffusion };

// One kernel for the whole expression. `direct`: write the owned values of
// the global vector (valid here: periodic axes on one rank, one dof per
// element); otherwise write a local vector and scatter.
void fused(Kind kind, const Fields& f, int dim, const Form& u, const Form* v, Form& y, bool direct)
{
    using CView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    CView x, t, me, md, mv, mc;
    View out;
    Vec uloc = u.local_vec();
    Vec vloc = v ? v->local_vec() : nullptr;
    Vec yloc = nullptr;
    DM ydm = y.space().dm();
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(uloc, &x));
    if (vloc) PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(vloc, &t));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_edge, &me));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_dual_face, &md));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_vertex, &mv));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_dual_cell, &mc));
    if (direct) {
        PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosViewWrite(y.global_vec(), &out));
    } else {
        PetscCallAbort(PETSC_COMM_WORLD, DMGetLocalVector(ydm, &yloc));
        PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(yloc, &out));
    }
    const sd::LocalLayout ul = f.ul, el = f.el, vl = f.vl;
    const int us = f.uslot, vs = f.vslot;
    const int es[3] = {f.eslot[0], f.eslot[1], f.eslot[2]};
    const int lo[3] = {f.box.lo[0], f.box.lo[1], f.box.lo[2]};
    const int nn[3] = {f.n[0], f.n[1], f.n[2]};
    const int nd = dim;
    const Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({f.box.lo[0], f.box.lo[1], f.box.lo[2]},
                                                                   {f.box.hi[0], f.box.hi[1], f.box.hi[2]});
    Kokkos::parallel_for(
        "fused", policy, KOKKOS_LAMBDA(int i, int j, int k) {
            const int p[3] = {i, j, k};
            const Scalar xc = x(ul.index(i, j, k, us));
            Scalar acc = 0;
            for (int a = 0; a < nd; ++a) {
                int q[3] = {i, j, k}, m[3] = {i, j, k};
                q[a] += 1;
                m[a] -= 1;
                const int ep = el.index(p[0], p[1], p[2], es[a]);
                const int em = el.index(m[0], m[1], m[2], es[a]);
                const Scalar rp = md(ep) / me(ep);
                const Scalar rm = md(em) / me(em);
                const Scalar xp = x(ul.index(q[0], q[1], q[2], us));
                const Scalar xm = x(ul.index(m[0], m[1], m[2], us));
                if (kind == Kind::Poisson) {
                    acc += rp * (xp - xc) - rm * (xc - xm);
                } else if (kind == Kind::PoissonTangent) {
                    const Scalar tc = t(ul.index(i, j, k, us));
                    const Scalar tp = t(ul.index(q[0], q[1], q[2], us));
                    const Scalar tm = t(ul.index(m[0], m[1], m[2], us));
                    acc += rp * (tp - tc) - rm * (tc - tm);
                } else {
                    // Plain cup product of a 0-form and a 1-form: the value at
                    // the tail vertex of the edge times the edge value.
                    const Scalar kc = 1 + xc * xc;
                    const Scalar km = 1 + xm * xm;
                    acc += rp * kc * (xp - xc) - rm * km * (xc - xm);
                }
            }
            Scalar r = acc * mv(vl.index(i, j, k, vs)) / mc(vl.index(i, j, k, vs));
            if (kind == Kind::Poisson) r += xc * xc * xc;
            if (kind == Kind::PoissonTangent) r += 3 * xc * xc * t(ul.index(i, j, k, us));
            const int o = direct ? (((k - lo[2]) * nn[1] + (j - lo[1])) * nn[0] + (i - lo[0])) : ul.index(i, j, k, us);
            out(o) = r;
        });
    Kokkos::fence();
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(uloc, &x));
    if (vloc) PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(vloc, &t));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_edge, &me));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_dual_face, &md));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_vertex, &mv));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_dual_cell, &mc));
    if (direct) {
        PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosViewWrite(y.global_vec(), &out));
    } else {
        PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(yloc, &out));
        PetscCallAbort(PETSC_COMM_WORLD, DMLocalToGlobal(ydm, yloc, INSERT_VALUES, y.global_vec()));
        PetscCallAbort(PETSC_COMM_WORLD, DMRestoreLocalVector(ydm, &yloc));
    }
}


// Coefficient fields hoisted out of the kernels: the star ratios, which do
// not depend on the state.
struct Hoisted {
    Kokkos::View<PetscScalar*, MemSpace> edge;   // |dual face| / |edge|, laid out like the edge measures
    Kokkos::View<PetscScalar*, MemSpace> vertex; // |vertex| / |dual cell|
};

Hoisted hoist(const Fields& f)
{
    using CView = Kokkos::View<const PetscScalar*, MemSpace>;
    CView me, md, mv, mc;
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_edge, &me));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_dual_face, &md));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_vertex, &mv));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_dual_cell, &mc));
    Hoisted h;
    h.edge = Kokkos::View<PetscScalar*, MemSpace>("edge ratio", me.extent(0));
    h.vertex = Kokkos::View<PetscScalar*, MemSpace>("vertex ratio", mv.extent(0));
    auto he = h.edge;
    auto hv = h.vertex;
    Kokkos::parallel_for(
        "hoist edge", Kokkos::RangePolicy<ExecSpace>(0, me.extent(0)),
        KOKKOS_LAMBDA(std::size_t q) { he(q) = me(q) != 0 ? md(q) / me(q) : 0; });
    Kokkos::parallel_for(
        "hoist vertex", Kokkos::RangePolicy<ExecSpace>(0, mv.extent(0)),
        KOKKOS_LAMBDA(std::size_t q) { hv(q) = mc(q) != 0 ? mv(q) / mc(q) : 0; });
    Kokkos::fence();
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_edge, &me));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_dual_face, &md));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_vertex, &mv));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_dual_cell, &mc));
    return h;
}

// The kernel of a code generator: specialized on the expression and the
// dimension, hoisted coefficients, one vectorized loop per grid row,
// writing the owned values of the global vector.
//
// With Hoist = false the ratios are divided inside the loop, as the
// library's star kernels do, to separate the two effects.
template <Kind K, int Dim, bool Hoist = true>
void tuned(const Fields& f, const Hoisted& h, const Form& u, const Form* v, Form& y)
{
    using CView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    CView x, t;
    View out;
    Vec uloc = u.local_vec();
    Vec vloc = v ? v->local_vec() : nullptr;
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(uloc, &x));
    if (vloc) PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(vloc, &t));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosViewWrite(y.global_vec(), &out));
    const sd::LocalLayout ul = f.ul, el = f.el, vl = f.vl;
    const int us = f.uslot, vs = f.vslot;
    const int es[3] = {f.eslot[0], f.eslot[1], f.eslot[2]};
    const int lo[3] = {f.box.lo[0], f.box.lo[1], f.box.lo[2]};
    const int nn[3] = {f.n[0], f.n[1], f.n[2]};
    // Strides of one step along each axis, in entries.
    const int su[3] = {ul.epe, ul.epe * ul.gn[0], ul.epe * ul.gn[0] * ul.gn[1]};
    const int se[3] = {el.epe, el.epe * el.gn[0], el.epe * el.gn[0] * el.gn[1]};
    const PetscScalar* xp = x.data();
    const PetscScalar* tp = vloc ? t.data() : nullptr;
    CView me, md, mv, mc;
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_edge, &me));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_dual_face, &md));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_vertex, &mv));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(f.m_dual_cell, &mc));
    const PetscScalar* re = Hoist ? h.edge.data() : md.data();
    const PetscScalar* rv = Hoist ? h.vertex.data() : mv.data();
    const PetscScalar* de = me.data(); // denominators, read when not hoisted
    const PetscScalar* dv = mc.data();
    PetscScalar* op = out.data();
    const int nx = nn[0];
    Kokkos::parallel_for(
        "tuned", Kokkos::RangePolicy<ExecSpace>(0, nn[1] * nn[2]), KOKKOS_LAMBDA(int row) {
            const int j = lo[1] + row % nn[1];
            const int k = lo[2] + row / nn[1];
            const PetscScalar* xr = xp + ul.index(lo[0], j, k, us);
            const PetscScalar* tr = tp ? tp + ul.index(lo[0], j, k, us) : nullptr;
            const PetscScalar* er = re + el.index(lo[0], j, k, 0);
            const PetscScalar* vr = rv + vl.index(lo[0], j, k, vs);
            const PetscScalar* ed = de + el.index(lo[0], j, k, 0);
            const PetscScalar* vd = dv + vl.index(lo[0], j, k, vs);
            PetscScalar* orow = op + static_cast<std::ptrdiff_t>(row) * nx;
            const int ue = ul.epe, ee = el.epe, ve = vl.epe;
#pragma omp simd
            for (int i = 0; i < nx; ++i) {
                const PetscScalar xc = xr[i * ue];
                PetscScalar acc = 0;
                for (int a = 0; a < Dim; ++a) {
                    PetscScalar rp = er[i * ee + es[a]];
                    PetscScalar rm = er[i * ee + es[a] - se[a]];
                    if constexpr (!Hoist) {
                        rp /= ed[i * ee + es[a]];
                        rm /= ed[i * ee + es[a] - se[a]];
                    }
                    if constexpr (K == Kind::Poisson) {
                        acc += rp * (xr[i * ue + su[a]] - xc) - rm * (xc - xr[i * ue - su[a]]);
                    } else if constexpr (K == Kind::PoissonTangent) {
                        const PetscScalar tc = tr[i * ue];
                        acc += rp * (tr[i * ue + su[a]] - tc) - rm * (tc - tr[i * ue - su[a]]);
                    } else {
                        const PetscScalar xm = xr[i * ue - su[a]];
                        acc += rp * (1 + xc * xc) * (xr[i * ue + su[a]] - xc) - rm * (1 + xm * xm) * (xc - xm);
                    }
                }
                PetscScalar r = acc * vr[i * ve];
                if constexpr (!Hoist) r /= vd[i * ve];
                if constexpr (K == Kind::Poisson) r += xc * xc * xc;
                if constexpr (K == Kind::PoissonTangent) r += 3 * xc * xc * tr[i * ue];
                orow[i] = r;
            }
        });
    Kokkos::fence();
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(uloc, &x));
    if (vloc) PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(vloc, &t));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosViewWrite(y.global_vec(), &out));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_edge, &me));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_dual_face, &md));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_vertex, &mv));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(f.m_dual_cell, &mc));
}

// The specialized, hoisted kernel of A under Kokkos::MDRangePolicy instead
// of row loops, to separate the loop structure from the specialization.
template <int Dim> void tuned_mdrange(const Fields& f, const Hoisted& h, const Form& u, Form& y)
{
    using CView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    CView x;
    View out;
    Vec uloc = u.local_vec();
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosView(uloc, &x));
    PetscCallAbort(PETSC_COMM_WORLD, VecGetKokkosViewWrite(y.global_vec(), &out));
    const sd::LocalLayout ul = f.ul, el = f.el, vl = f.vl;
    const int us = f.uslot, vs = f.vslot;
    const int es[3] = {f.eslot[0], f.eslot[1], f.eslot[2]};
    const int lo[3] = {f.box.lo[0], f.box.lo[1], f.box.lo[2]};
    const int nn[3] = {f.n[0], f.n[1], f.n[2]};
    const int su[3] = {ul.epe, ul.epe * ul.gn[0], ul.epe * ul.gn[0] * ul.gn[1]};
    const int se[3] = {el.epe, el.epe * el.gn[0], el.epe * el.gn[0] * el.gn[1]};
    const auto re = h.edge;
    const auto rv = h.vertex;
    const Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({f.box.lo[0], f.box.lo[1], f.box.lo[2]},
                                                                   {f.box.hi[0], f.box.hi[1], f.box.hi[2]});
    Kokkos::parallel_for(
        "tuned_mdrange", policy, KOKKOS_LAMBDA(int i, int j, int k) {
            const int c = ul.index(i, j, k, us);
            const int e = el.index(i, j, k, 0);
            const PetscScalar xc = x(c);
            PetscScalar acc = 0;
            for (int a = 0; a < Dim; ++a)
                acc += re(e + es[a]) * (x(c + su[a]) - xc) - re(e + es[a] - se[a]) * (xc - x(c - su[a]));
            out(((k - lo[2]) * nn[1] + (j - lo[1])) * nn[0] + (i - lo[0])) = acc * rv(vl.index(i, j, k, vs)) + xc * xc * xc;
        });
    Kokkos::fence();
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosView(uloc, &x));
    PetscCallAbort(PETSC_COMM_WORLD, VecRestoreKokkosViewWrite(y.global_vec(), &out));
}

Real rel_diff(const Form& a, const Form& b)
{
    Form e = a.copy();
    e.axpy(-1, b);
    return e.norm_max() / std::max(a.norm_max(), Real(1e-300));
}

void report(const char* what, const char* how, const Timing& t, PetscInt dofs)
{
    PetscCallAbort(PETSC_COMM_WORLD,
                   PetscPrintf(PETSC_COMM_WORLD, "%-20s %-26s %9.3f ms (mean %9.3f)  %7.1f Mdof/s  %3ld kernels\n", what,
                               how, t.best_ms, t.mean_ms, 1e-3 * static_cast<double>(dofs) / t.best_ms, t.kernels));
}

template <int Dim> int run(PetscInt N, int reps)
{
    constexpr double pi = std::numbers::pi;
    typename stag::Topology<Dim>::Options topt;
    typename stag::RectilinearGeometry<Dim>::Options gopt;
    for (int a = 0; a < Dim; ++a) {
        topt.cells[a] = N;
        gopt.lengths[a] = 1.0;
    }
    auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, topt);
    auto geom = stag::RectilinearGeometry<Dim>::create(topo, gopt);
    auto M = DiscreteManifold::create(topo, geom);
    auto V0 = M->space(0, Orientation::Straight);
    auto V1 = M->space(1, Orientation::Straight);

    const OpPtr d0 = ExteriorDerivative::create(V0);
    const OpPtr s1 = HodgeStar::create(V1);
    const OpPtr d1 = ExteriorDerivative::create(s1->range());
    const OpPtr s0i = inverse(HodgeStar::create(V0));
    const auto w01 = Wedge::create(V0, V1, CupProduct::create());

    const Expr u = Expr::argument(V0, "u");
    const Expr du = (*d0)(u);
    const auto A = ComposedOperator::create((*s0i)((*d1)((*s1)(du))) + u * u * u, {u}, "poisson");
    const auto B = ComposedOperator::create((*s0i)((*d1)((*s1)((*w01)(u * u + 1.0, du)))), {u}, "diffusion");
    // The same graphs with generated kernels (plans/TODO-stencil-dsl.md, step 2).
    const ComposedOptions compiled{Evaluation::Compiled};
    const auto Ac = ComposedOperator::create((*s0i)((*d1)((*s1)(du))) + u * u * u, {u}, "poisson", compiled);
    // Blocked row loops (-row_tile J,K: J rows times K planes per tile).
    ComposedOptions tiled = compiled;
    PetscInt tile[2] = {1, 1}, ntile = 2;
    PetscBool has_tile = PETSC_FALSE;
    PetscCall(PetscOptionsGetIntArray(nullptr, nullptr, "-row_tile", tile, &ntile, &has_tile));
    tiled.row_tile = {static_cast<int>(tile[0]), static_cast<int>(tile[1])};
    const auto At = ComposedOperator::create((*s0i)((*d1)((*s1)(du))) + u * u * u, {u}, "poisson", tiled);
    const auto Bc = ComposedOperator::create((*s0i)((*d1)((*s1)((*w01)(u * u + 1.0, du)))), {u}, "diffusion", compiled);

    const Form x = V0->from_function([&](std::span<const Real> c, std::span<Scalar> val) {
        Real p = 1;
        for (int a = 0; a < Dim; ++a) p *= std::sin(2 * pi * c[a] + 0.3 * a);
        val[0] = 1 + 0.5 * p;
    });
    const Form v = V0->from_function([&](std::span<const Real> c, std::span<Scalar> val) {
        Real p = 1;
        for (int a = 0; a < Dim; ++a) p *= std::cos(2 * pi * c[a] + 0.1);
        val[0] = p;
    });
    Form y = V0->zeros(), z = V0->zeros();
    PetscInt dofs;
    PetscCall(VecGetSize(x.global_vec(), &dofs));
    const Fields f = fields_of(*M, *V0);

    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "dim %d, N %d, %d dofs, %d threads, graph nodes: A %zu, B %zu\n", Dim,
                          static_cast<int>(N), static_cast<int>(dofs), ExecSpace().concurrency(), A->num_nodes(),
                          B->num_nodes()));

    // Agreement first.
    A->apply(x, y);
    fused(Kind::Poisson, f, Dim, x, nullptr, z, false);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "A: fused vs composed, relative max difference %.2e\n",
                          static_cast<double>(rel_diff(y, z))));
    fused(Kind::Poisson, f, Dim, x, nullptr, z, true);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "A: fused (direct) vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    A->apply_jacobian(x, v, y);
    fused(Kind::PoissonTangent, f, Dim, x, &v, z, false);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "DA v: fused vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    B->apply(x, y);
    fused(Kind::Diffusion, f, Dim, x, nullptr, z, false);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "B: fused vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    const Hoisted h = hoist(f);
    tuned<Kind::Diffusion, Dim>(f, h, x, nullptr, z);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "B: generated-style vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    A->apply(x, y);
    tuned_mdrange<Dim>(f, h, x, z);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "A: specialized under MDRangePolicy vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    tuned<Kind::Poisson, Dim, false>(f, h, x, nullptr, z);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "A: generated-style without hoisting vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    tuned<Kind::Poisson, Dim>(f, h, x, nullptr, z);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "A: generated-style vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
    A->apply_jacobian(x, v, y);
    tuned<Kind::PoissonTangent, Dim>(f, h, x, &v, z);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "DA v: generated-style vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));

    {
        const auto t0 = std::chrono::steady_clock::now();
        Ac->apply(x, z);
        const double first = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        A->apply(x, y);
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "A: compiled vs composed %.2e (first application %.2f s)\n",
                              static_cast<double>(rel_diff(y, z)), first));
        Bc->apply(x, z);
        B->apply(x, y);
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "B: compiled vs composed %.2e\n", static_cast<double>(rel_diff(y, z))));
        for (const auto& G : {Ac, Bc}) {
            const std::string e = G->explain();
            const auto k = e.find("kernels: ");
            const auto g = e.find("groups: ");
            PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: %s; %s\n", G->name().c_str(),
                                  e.substr(k, e.find('\n', k) - k).c_str(),
                                  g == std::string::npos ? "no groups" : e.substr(g, e.find('\n', g) - g).c_str()));
        }
    }

    // Each application sees a changed argument, as in a time step or a
    // Krylov iteration: the ghost exchange of u is part of the cost.
    Form xx = x.copy(), vv = v.copy();
    auto touch = [](Form& g) { g.update_ghosts(); };

    report("A(u)", "composed", time_it([&] { touch(xx); A->apply(xx, y); }, reps), dofs);
    report("A(u)", "fused, local + scatter", time_it([&] { touch(xx); fused(Kind::Poisson, f, Dim, xx, nullptr, z, false); }, reps), dofs);
    report("A(u)", "fused, direct", time_it([&] { touch(xx); fused(Kind::Poisson, f, Dim, xx, nullptr, z, true); }, reps), dofs);
    report("A(u)", "specialized, MDRangePolicy", time_it([&] { touch(xx); tuned_mdrange<Dim>(f, h, xx, z); }, reps), dofs);
    report("A(u)", "generated-style, no hoist", time_it([&] { touch(xx); tuned<Kind::Poisson, Dim, false>(f, h, xx, nullptr, z); }, reps), dofs);
    report("A(u)", "generated-style", time_it([&] { touch(xx); tuned<Kind::Poisson, Dim>(f, h, xx, nullptr, z); }, reps), dofs);
    report("A(u)", "compiled (generated kernels)",
           time_it(
               [&] {
                   touch(xx);
                   Ac->apply(xx, z);
               },
               reps),
           dofs);
    if (has_tile) {
        const std::string how = "compiled, row tile " + std::to_string(tile[0]) + "x" + std::to_string(tile[1]);
        report("A(u)", how.c_str(),
               time_it(
                   [&] {
                       touch(xx);
                       At->apply(xx, z);
                   },
                   reps),
               dofs);
    }
    report("B(u)", "composed", time_it([&] { touch(xx); B->apply(xx, y); }, reps), dofs);
    report("B(u)", "fused, local + scatter", time_it([&] { touch(xx); fused(Kind::Diffusion, f, Dim, xx, nullptr, z, false); }, reps), dofs);
    report("B(u)", "fused, direct", time_it([&] { touch(xx); fused(Kind::Diffusion, f, Dim, xx, nullptr, z, true); }, reps), dofs);
    report("B(u)", "generated-style", time_it([&] { touch(xx); tuned<Kind::Diffusion, Dim>(f, h, xx, nullptr, z); }, reps), dofs);
    report("B(u)", "compiled (generated kernels)",
           time_it(
               [&] {
                   touch(xx);
                   Bc->apply(xx, z);
               },
               reps),
           dofs);

    // Tangent at a fixed point (a Krylov iteration inside a Newton step).
    const OpPtr J = A->jacobian(xx);
    report("DA(u) v", "composed, forward sweep", time_it([&] { touch(vv); J->apply(vv, y); }, reps), dofs);
    report("DA(u) v", "fused, local + scatter", time_it([&] { touch(vv); fused(Kind::PoissonTangent, f, Dim, xx, &vv, z, false); }, reps), dofs);
    report("DA(u) v", "fused, direct", time_it([&] { touch(vv); fused(Kind::PoissonTangent, f, Dim, xx, &vv, z, true); }, reps), dofs);
    report("DA(u) v", "generated-style", time_it([&] { touch(vv); tuned<Kind::PoissonTangent, Dim>(f, h, xx, &vv, z); }, reps), dofs);
    report("DA(u)^T w", "composed, reverse sweep", time_it([&] { touch(vv); J->apply_transpose(vv, y); }, reps), dofs);

    // The pieces: one ghost exchange, one local-to-global copy, one d.
    report("ghost exchange of u", "DMGlobalToLocal", time_it([&] { touch(xx); }, reps), dofs);
    Form e = V1->zeros();
    report("d u alone", "library kernel", time_it([&] { touch(xx); d0->apply(xx, e); }, reps), dofs);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    PetscCall(PetscInitialize(&argc, &argv, nullptr, nullptr));
    {
        PetscInt dim = 3, N = 128, reps = 20;
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-dim", &dim, nullptr));
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-N", &N, nullptr));
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-reps", &reps, nullptr));
        PetscCall(PetscKokkosInitializeCheck());
        Kokkos::Tools::Experimental::set_begin_parallel_for_callback(count_kernel);
        Kokkos::Tools::Experimental::set_begin_parallel_reduce_callback(count_kernel);
        Kokkos::Tools::Experimental::set_begin_parallel_scan_callback(count_kernel);
        if (dim == 2)
            PetscCall(run<2>(N, static_cast<int>(reps)));
        else
            PetscCall(run<3>(N, static_cast<int>(reps)));
    }
    PetscCall(PetscFinalize());
    return 0;
}
