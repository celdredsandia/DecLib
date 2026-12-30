// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/galerkin.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/polynomial_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "stag/global_index.hpp"
#include "stag/mgd_basis.hpp"
#include "stag/reference_grid.hpp"
#include "stag/small_matrix.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

using stag::AxisGrid;
using stag::complement_sign;
using stag::detail::AxisBasis;

// A piece of one axis of a source cell: the part between two primal planes,
// inside primal cell `cell` (for piecewise-constant materials).
struct Piece {
    Real lo = 0, hi = 1;
    int cell = 0;
};

// One axis of a source cell: its interval in the source complex and its
// pieces.
struct CellAxis {
    Real lo = 0, hi = 1;
    Piece pieces[2];
    int npieces = 1;
};

// A basis function active on a source cell: the axes of its source cell
// and, per axis, its position in the stencil of the cell (an edge function
// along the axes it spans, a nodal function across).
struct LocalFunction {
    unsigned axes = 0;
    int loc[3] = {0, 0, 0};
};

// A column a basis function writes into: a dof, or (boundary) an extended
// boundary cell of the domain, with a weight (1 except for extrapolated
// edge and corner nodes).
struct Target {
    int idx[3] = {0, 0, 0};
    Real w = 1;
    bool boundary = false;
};

// One axis of source cell s (an interval of the source complex of b): its
// interval and its pieces between primal planes (two for a dual cell, cut
// at the walls).
CellAxis cell_pieces(const AxisBasis& b, int s)
{
    CellAxis c;
    c.lo = b.node(s);
    c.hi = b.node(s + 1);
    if (!b.dual) {
        c.pieces[0] = {c.lo, c.hi, s};
        c.npieces = 1;
        return c;
    }
    const bool low_wall = !b.periodic && s == 0;
    const bool high_wall = !b.periodic && s == b.N;
    const Real v = b.grid.vertex(s);
    c.npieces = 0;
    if (!low_wall) c.pieces[c.npieces++] = {c.lo, v, s - 1};
    if (!high_wall) c.pieces[c.npieces++] = {v, c.hi, s};
    return c;
}

// Storage index of function t of b (edge or nodal), unwrapped on periodic
// axes; without natural data the wall nodes join the next node in.
int raw_storage(const AxisBasis& b, int t, bool edge, bool natural)
{
    if (edge) return t;
    int r = b.dual ? t - 1 : t;
    if (!natural && b.extended(t)) r = std::clamp(r, 0, b.N - 1);
    return r;
}

// The 1D mass matrix entries of one axis between dof functions: calls
// add(row edge, column edge, row storage, column storage, value) for every
// cell, quadrature point and pair (storage unwrapped on periodic axes).
template <class Add>
void axis_mass_entries(const AxisBasis& b, int q, bool natural, Add&& add)
{
    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(q, gx, gw);
    const int p = b.p;
    Real ph[8], ed[8];
    for (int sa = 0; sa < b.M; ++sa) {
        const CellAxis c = cell_pieces(b, sa);
        const int s0 = b.stencil_start(sa);
        for (int ip = 0; ip < c.npieces; ++ip) {
            const Real len = c.pieces[ip].hi - c.pieces[ip].lo;
            for (int g = 0; g < q; ++g) {
                const Real z = c.pieces[ip].lo + gx[static_cast<std::size_t>(g)] * len;
                const Real w = gw[static_cast<std::size_t>(g)] * len;
                b.eval(sa, z, ph, ed);
                for (int re = 0; re < 2; ++re)
                    for (int l = 0; l < (re ? p : p + 1); ++l) {
                        if (!re && natural && b.extended(s0 + l)) continue;
                        const int row = raw_storage(b, s0 + l, re, natural);
                        for (int ce = 0; ce < 2; ++ce)
                            for (int m = 0; m < (ce ? p : p + 1); ++m) {
                                if (!ce && natural && b.extended(s0 + m)) continue;
                                add(re, ce, row, raw_storage(b, s0 + m, ce, natural),
                                    w * (re ? ed[l] : ph[l]) * (ce ? ed[m] : ph[m]));
                            }
                    }
            }
        }
    }
}

Real wrap(const AxisGrid& g, Real x)
{
    if (!g.periodic) return x;
    Real t = std::fmod(x - g.origin, g.length);
    if (t < 0) t += g.length;
    return g.origin + t;
}

} // namespace

// One accumulator block (pair of row and column strata): dense over the
// column offsets lo + [0, w) per axis for each owned row point (row box
// extents ext), at offset `off` of the accumulator array.
struct SfBlock {
    long off = 0, size = 1;
    int lo[3] = {0, 0, 0}, w[3] = {1, 1, 1}, ext[3] = {1, 1, 1};
};

struct SfParams {
    int n = 1, p = 1, ns = 1, npair = 1;
    unsigned strata[3] = {0, 0, 0};
    Real sign[3] = {1, 1, 1};
    int pair[3][3] = {};
    SfBlock block[9];
    int lmax[3] = {1, 1, 1}, pmax[3] = {1, 1, 1};
};

// Adds the local mass matrices of the cells [begin, end) of `cells` (three
// axis cell indices per cell) between dof functions into the accumulator
// blocks of owned rows: per pair of strata, M_fg = sum_pt K_AB(pt) prod_a
// psi_f,a psi_g,a contracted axis by axis, K at [cell][pt][pair] (pt axis 0
// fastest, pair = prm.pair[A][B]). The cells of one call must not share a
// row (one colour), so the additions need no atomics. At most p = 5.
void sf_accumulate(const SfParams& prm, const SfAxis& ax0, const SfAxis& ax1, const SfAxis& ax2,
                   const Kokkos::View<const int*, MemSpace>& cells, long begin, long end,
                   const Kokkos::View<const Real*, MemSpace>& K, long kstride, const Kokkos::View<Real*, MemSpace>& acc)
{
    using Policy = Kokkos::TeamPolicy<ExecSpace>;
    using Scratch = Kokkos::View<Real*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    if (end <= begin) return;
    constexpr int L = 6; // at most p + 1 functions per axis
    const int pm = std::max({prm.pmax[0], prm.pmax[1], prm.pmax[2]});
    const int s0n = prm.lmax[0] * prm.pmax[1] * prm.pmax[2];
    const int s1n = prm.lmax[0] * prm.lmax[1] * prm.pmax[2];
    const int s2n = prm.lmax[2] * prm.pmax[2]; // axis-2 weights
    const int tn = 6 * pm * L; // psi of both strata on the three axes
    int nloc = 1;
    for (int a = 0; a < prm.n; ++a) nloc *= (prm.p + 1);
    const int mn = nloc * nloc; // local block
    const std::size_t bytes = Scratch::shmem_size(s0n) + Scratch::shmem_size(s1n) + Scratch::shmem_size(s2n) +
                              Scratch::shmem_size(tn) + Scratch::shmem_size(mn);
    Policy policy(static_cast<int>(end - begin), 1);
    policy.set_scratch_size(1, Kokkos::PerTeam(bytes));
    const SfParams P = prm;
    const SfAxis a0 = ax0, a1 = ax1, a2 = ax2;
    Kokkos::parallel_for(
        "declib::galerkin_sum_factorization", policy, KOKKOS_LAMBDA(const Policy::member_type& team) {
            const long c = begin + team.league_rank();
            Scratch sf0(team.team_scratch(1), s0n), sf1(team.team_scratch(1), s1n), w2(team.team_scratch(1), s2n),
                tb(team.team_scratch(1), tn), ml(team.team_scratch(1), mn);
            const SfAxis* A[3] = {&a0, &a1, &a2};
            const int ci[3] = {cells(3 * c), cells(3 * c + 1), cells(3 * c + 2)};
            const int np[3] = {a0.npt(ci[0]), a1.npt(ci[1]), a2.npt(ci[2])};
            const Real* Kc = K.data() + c * kstride;
            for (int ia = 0; ia < P.ns; ++ia)
                for (int ib = ia; ib < P.ns; ++ib) {
                    const SfBlock& bd = P.block[ia * P.ns + ib]; // rows of A, columns of B
                    const SfBlock& bm = P.block[ib * P.ns + ia]; // rows of B, columns of A
                    const bool mirror = ia != ib;
                    int la[3], lb[3];
                    // Per axis: psi tables, row offsets (-1: not an owned
                    // dof row), column flags and column offsets.
                    int rA[3][L], rB[3][L], cA[3][L], cB[3][L], oD[3][L * L], oM[3][L * L];
                    Real* pA[3];
                    Real* pB[3];
                    long rs_d = 1, rs_m = 1, ws_d = 1, ws_m = 1;
                    for (int a = 0; a < 3; ++a) {
                        const SfAxis& x = *A[a];
                        const int ka = (P.strata[ia] >> a) & 1u, kb = (P.strata[ib] >> a) & 1u;
                        la[a] = a < P.n ? (ka ? P.p : P.p + 1) : 1;
                        lb[a] = a < P.n ? (kb ? P.p : P.p + 1) : 1;
                        pA[a] = &tb((2 * a) * pm * L);
                        pB[a] = &tb((2 * a + 1) * pm * L);
                        for (int q = 0; q < np[a]; ++q) {
                            for (int l = 0; l < la[a]; ++l) pA[a][q * L + l] = x.tab(((ci[a] * 2 + ka) * x.pmax + q) * x.p1 + l);
                            for (int m = 0; m < lb[a]; ++m) pB[a][q * L + m] = x.tab(((ci[a] * 2 + kb) * x.pmax + q) * x.p1 + m);
                        }
                        const int fa = (ci[a] * 2 + ka) * x.p1, fb = (ci[a] * 2 + kb) * x.p1;
                        for (int l = 0; l < la[a]; ++l) {
                            rA[a][l] = x.rowc(fa + l) < 0 ? -1 : static_cast<int>(x.rowc(fa + l) * rs_d);
                            cA[a][l] = x.dof(fa + l);
                        }
                        for (int m = 0; m < lb[a]; ++m) {
                            rB[a][m] = x.rowc(fb + m) < 0 ? -1 : static_cast<int>(x.rowc(fb + m) * rs_m);
                            cB[a][m] = x.dof(fb + m);
                        }
                        for (int l = 0; l < la[a]; ++l)
                            for (int m = 0; m < lb[a]; ++m) {
                                const int d = x.raw(fb + m) - x.raw(fa + l);
                                oD[a][l * L + m] = static_cast<int>((d - bd.lo[a]) * ws_d);
                                oM[a][m * L + l] = static_cast<int>((-d - bm.lo[a]) * ws_m);
                            }
                        rs_d *= bd.ext[a];
                        rs_m *= bm.ext[a];
                        ws_d *= bd.w[a];
                        ws_m *= bm.w[a];
                    }
                    const int pr = P.pair[ia][ib];
                    const int L0 = la[0] * lb[0], L1 = la[1] * lb[1];
                    // Axis 0: sf0[(l0 m0)][q1][q2].
                    for (int i = 0; i < L0 * np[1] * np[2]; ++i) sf0(i) = 0;
                    for (int q2 = 0; q2 < np[2]; ++q2)
                        for (int q1 = 0; q1 < np[1]; ++q1)
                            for (int q0 = 0; q0 < np[0]; ++q0) {
                                const Real k = Kc[((q2 * np[1] + q1) * np[0] + q0) * P.npair + pr];
                                if (k == 0) continue;
                                const Real* ya = &pA[0][q0 * L];
                                const Real* yb = &pB[0][q0 * L];
                                for (int l = 0; l < la[0]; ++l) {
                                    const Real kl = k * ya[l];
                                    for (int m = 0; m < lb[0]; ++m) sf0(((l * lb[0] + m) * np[1] + q1) * np[2] + q2) += kl * yb[m];
                                }
                            }
                    // Axis 1: sf1[(l0 m0)][(l1 m1)][q2].
                    for (int i = 0; i < L0 * L1 * np[2]; ++i) sf1(i) = 0;
                    for (int i0 = 0; i0 < L0; ++i0)
                        for (int q1 = 0; q1 < np[1]; ++q1) {
                            const Real* in = &sf0((i0 * np[1] + q1) * np[2]);
                            for (int l = 0; l < la[1]; ++l)
                                for (int m = 0; m < lb[1]; ++m) {
                                    const Real w = pA[1][q1 * L + l] * pB[1][q1 * L + m];
                                    Real* out = &sf1((i0 * L1 + l * lb[1] + m) * np[2]);
                                    for (int q2 = 0; q2 < np[2]; ++q2) out[q2] += w * in[q2];
                                }
                        }
                    // Axis 2 into the local block ml[(l0 m0)][(l1 m1)][(l2 m2)], as a
                    // product with the axis-2 weights w2[q2][(l2 m2)].
                    const int L2 = la[2] * lb[2];
                    for (int l = 0; l < la[2]; ++l)
                        for (int m = 0; m < lb[2]; ++m)
                            for (int q2 = 0; q2 < np[2]; ++q2)
                                w2(q2 * L2 + l * lb[2] + m) = pA[2][q2 * L + l] * pB[2][q2 * L + m];
                    for (int r = 0; r < L0 * L1; ++r) {
                        Real* out = &ml(r * L2);
                        for (int i2 = 0; i2 < L2; ++i2) out[i2] = 0;
                        const Real* in = &sf1(r * np[2]);
                        for (int q2 = 0; q2 < np[2]; ++q2) {
                            const Real a = in[q2];
                            const Real* w = &w2(q2 * L2);
                            for (int i2 = 0; i2 < L2; ++i2) out[i2] += a * w[i2];
                        }
                    }
                    const int nfa = la[0] * la[1] * la[2], nfb = lb[0] * lb[1] * lb[2];
                    auto mloc = [&](int l0, int l1, int l2, int m0, int m1, int m2) {
                        return ml(((l0 * lb[0] + m0) * L1 + l1 * lb[1] + m1) * L2 + l2 * lb[2] + m2);
                    };
                    // Rows of A (columns of B), then for distinct strata rows of B
                    // (columns of A), row by row.
                    const Real sa = P.sign[ia], sb = P.sign[ib];
                    for (int f = 0; f < nfa; ++f) {
                        const int l0 = f % la[0], l1 = (f / la[0]) % la[1], l2 = f / (la[0] * la[1]);
                        if (rA[0][l0] < 0 || rA[1][l1] < 0 || rA[2][l2] < 0) continue;
                        Real* row = &acc(bd.off + (rA[0][l0] + rA[1][l1] + rA[2][l2]) * bd.size);
                        for (int g = 0; g < nfb; ++g) {
                            const int m0 = g % lb[0], m1 = (g / lb[0]) % lb[1], m2 = g / (lb[0] * lb[1]);
                            if (!cB[0][m0] || !cB[1][m1] || !cB[2][m2]) continue;
                            row[oD[0][l0 * L + m0] + oD[1][l1 * L + m1] + oD[2][l2 * L + m2]] +=
                                sa * mloc(l0, l1, l2, m0, m1, m2);
                        }
                    }
                    if (!mirror) continue;
                    for (int g = 0; g < nfb; ++g) {
                        const int m0 = g % lb[0], m1 = (g / lb[0]) % lb[1], m2 = g / (lb[0] * lb[1]);
                        if (rB[0][m0] < 0 || rB[1][m1] < 0 || rB[2][m2] < 0) continue;
                        Real* row = &acc(bm.off + (rB[0][m0] + rB[1][m1] + rB[2][m2]) * bm.size);
                        for (int f = 0; f < nfa; ++f) {
                            const int l0 = f % la[0], l1 = (f / la[0]) % la[1], l2 = f / (la[0] * la[1]);
                            if (!cA[0][l0] || !cA[1][l1] || !cA[2][l2]) continue;
                            row[oM[0][m0 * L + l0] + oM[1][m1 * L + l1] + oM[2][m2 * L + l2]] +=
                                sb * mloc(l0, l1, l2, m0, m1, m2);
                        }
                    }
                }
        });
}

namespace {

// Scratch sizes of the matrix-free kernels: the interpolated values of every
// stratum, two contraction buffers and the local coefficients.
struct MfSizes {
    int ppc, buf, loc;
};

MfSizes mf_sizes(const GalerkinMassKernel& k)
{
    MfSizes z{1, 1, 1};
    const int pm = std::max({k.pmax[0], k.pmax[1], k.pmax[2], k.p + 1});
    for (int a = 0; a < 3; ++a) z.ppc *= k.pmax[a];
    for (int a = 0; a < k.n; ++a) {
        z.buf *= pm;
        z.loc *= k.p + 1;
    }
    return z;
}

} // namespace

namespace {

// GalerkinMassKernel::apply(), with K at each point times `weight` unless that is empty.
void apply_mass(const GalerkinMassKernel& km, const Kokkos::View<const Scalar*, MemSpace>& in,
                const Kokkos::View<Scalar*, MemSpace>& out, bool transpose, const Kokkos::View<const Real*, MemSpace>& weight)
{
    const auto& strata = km.strata;
    const auto& sign = km.sign;
    const auto& pair = km.pair;
    const auto& ax = km.ax;
    const auto& cells = km.cells;
    const auto& cstart = km.cstart;
    const auto& K = km.K;
    const auto& xl = km.xl, &yl = km.yl;
    const auto& xslot = km.xslot, &yslot = km.yslot;
    const int n = km.n, p = km.p, ns = km.ns, npair = km.npair, ncomp = km.ncomp;
    const long kstride = km.kstride;
    using Policy = Kokkos::TeamPolicy<ExecSpace>;
    using Scratch = Kokkos::View<Real*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const MfSizes z = mf_sizes(km);
    const std::size_t bytes = Scratch::shmem_size(static_cast<std::size_t>(ns * z.ppc)) + 2 * Scratch::shmem_size(z.buf) +
                              Scratch::shmem_size(z.loc) + Scratch::shmem_size(z.ppc);
    const SfAxis a0 = ax[0], a1 = ax[1], a2 = ax[2];
    const auto cl = cells;
    const auto Kv = K;
    const auto wv = weight;
    const bool weighted = weight.extent(0) > 0;
    const long ks = kstride;
    const stag::detail::LocalLayout gl = transpose ? yl : xl, sl = transpose ? xl : yl;
    struct Small {
        int n, p, ns, npair, ncomp, ppc;
        unsigned strata[3];
        Real gsign[3], ssign[3];
        int pair[3][3];
        int gslot[3][stag::detail::max_components], sslot[3][stag::detail::max_components];
    } P{};
    P.n = n;
    P.p = p;
    P.ns = ns;
    P.npair = npair;
    P.ncomp = ncomp;
    P.ppc = z.ppc;
    for (int i = 0; i < ns; ++i) {
        P.strata[i] = strata[i];
        P.gsign[i] = transpose ? sign[i] : 1;
        P.ssign[i] = transpose ? 1 : sign[i];
        for (int j = 0; j < 3; ++j) P.pair[i][j] = pair[i][j];
        for (int c = 0; c < ncomp; ++c) {
            P.gslot[i][c] = transpose ? yslot[i][c] : xslot[i][c];
            P.sslot[i][c] = transpose ? xslot[i][c] : yslot[i][c];
        }
    }
    for (std::size_t g = 0; g + 1 < cstart.size(); ++g) {
        const long begin = cstart[g], count = cstart[g + 1] - cstart[g];
        if (count <= 0) continue;
        Policy policy(static_cast<int>(count), 1);
        policy.set_scratch_size(1, Kokkos::PerTeam(bytes));
        Kokkos::parallel_for(
            "declib::galerkin_mass_apply", policy, KOKKOS_LAMBDA(const Policy::member_type& team) {
                const long c = begin + team.league_rank();
                Scratch U(team.team_scratch(1), P.ns * P.ppc), t1(team.team_scratch(1), z.buf),
                    t2(team.team_scratch(1), z.buf), u(team.team_scratch(1), z.loc), V(team.team_scratch(1), P.ppc);
                const SfAxis* A[3] = {&a0, &a1, &a2};
                const int ci[3] = {cl(3 * c), cl(3 * c + 1), cl(3 * c + 2)};
                const int np[3] = {a0.npt(ci[0]), a1.npt(ci[1]), a2.npt(ci[2])};
                const Real* Kc = Kv.data() + c * ks;
                auto psi = [&](int a, int kind, int pt, int l) {
                    const SfAxis& x = *A[a];
                    return x.tab(((ci[a] * 2 + kind) * x.pmax + pt) * x.p1 + l);
                };
                auto fidx = [&](int a, int kind, int l) { return (ci[a] * 2 + kind) * A[a]->p1 + l; };
                for (int comp = 0; comp < P.ncomp; ++comp) {
                    // Interpolate every stratum to the points.
                    for (int ib = 0; ib < P.ns; ++ib) {
                        int kb[3], lb[3];
                        for (int a = 0; a < 3; ++a) {
                            kb[a] = (P.strata[ib] >> a) & 1u;
                            lb[a] = a < P.n ? (kb[a] ? P.p : P.p + 1) : 1;
                        }
                        for (int m2 = 0; m2 < lb[2]; ++m2)
                            for (int m1 = 0; m1 < lb[1]; ++m1)
                                for (int m0 = 0; m0 < lb[0]; ++m0) {
                                    const int f0 = fidx(0, kb[0], m0), f1 = fidx(1, kb[1], m1), f2 = fidx(2, kb[2], m2);
                                    Real v = 0;
                                    if (a0.dof(f0) && a1.dof(f1) && a2.dof(f2))
                                        v = P.gsign[ib] * in(gl.index(a0.raw(f0), a1.raw(f1), a2.raw(f2), P.gslot[ib][comp]));
                                    u((m2 * lb[1] + m1) * lb[0] + m0) = v;
                                }
                        // t1[m2][m1][q0], t2[m2][q1][q0], U[q2][q1][q0].
                        for (int m2 = 0; m2 < lb[2]; ++m2)
                            for (int m1 = 0; m1 < lb[1]; ++m1)
                                for (int q0 = 0; q0 < np[0]; ++q0) {
                                    Real v = 0;
                                    for (int m0 = 0; m0 < lb[0]; ++m0) v += psi(0, kb[0], q0, m0) * u((m2 * lb[1] + m1) * lb[0] + m0);
                                    t1((m2 * lb[1] + m1) * np[0] + q0) = v;
                                }
                        for (int m2 = 0; m2 < lb[2]; ++m2)
                            for (int q1 = 0; q1 < np[1]; ++q1)
                                for (int q0 = 0; q0 < np[0]; ++q0) {
                                    Real v = 0;
                                    for (int m1 = 0; m1 < lb[1]; ++m1) v += psi(1, kb[1], q1, m1) * t1((m2 * lb[1] + m1) * np[0] + q0);
                                    t2((m2 * np[1] + q1) * np[0] + q0) = v;
                                }
                        for (int q2 = 0; q2 < np[2]; ++q2)
                            for (int q1 = 0; q1 < np[1]; ++q1)
                                for (int q0 = 0; q0 < np[0]; ++q0) {
                                    Real v = 0;
                                    for (int m2 = 0; m2 < lb[2]; ++m2) v += psi(2, kb[2], q2, m2) * t2((m2 * np[1] + q1) * np[0] + q0);
                                    U(ib * P.ppc + (q2 * np[1] + q1) * np[0] + q0) = v;
                                }
                    }
                    const int npts = np[0] * np[1] * np[2];
                    for (int ia = 0; ia < P.ns; ++ia) {
                        int ka[3], la[3];
                        for (int a = 0; a < 3; ++a) {
                            ka[a] = (P.strata[ia] >> a) & 1u;
                            la[a] = a < P.n ? (ka[a] ? P.p : P.p + 1) : 1;
                        }
                        for (int pt = 0; pt < npts; ++pt) {
                            Real v = 0;
                            for (int ib = 0; ib < P.ns; ++ib) v += Kc[pt * P.npair + P.pair[ia][ib]] * U(ib * P.ppc + pt);
                            V(pt) = weighted ? v * wv(c * P.ppc + pt) : v;
                        }
                        // t2[q0][q1][l2] = sum_q2, t1[q0][l1][l2] = sum_q1, u[l0][l1][l2] = sum_q0.
                        for (int l2 = 0; l2 < la[2]; ++l2)
                            for (int q1 = 0; q1 < np[1]; ++q1)
                                for (int q0 = 0; q0 < np[0]; ++q0) {
                                    Real v = 0;
                                    for (int q2 = 0; q2 < np[2]; ++q2) v += psi(2, ka[2], q2, l2) * V((q2 * np[1] + q1) * np[0] + q0);
                                    t2((l2 * np[1] + q1) * np[0] + q0) = v;
                                }
                        for (int l2 = 0; l2 < la[2]; ++l2)
                            for (int l1 = 0; l1 < la[1]; ++l1)
                                for (int q0 = 0; q0 < np[0]; ++q0) {
                                    Real v = 0;
                                    for (int q1 = 0; q1 < np[1]; ++q1) v += psi(1, ka[1], q1, l1) * t2((l2 * np[1] + q1) * np[0] + q0);
                                    t1((l2 * la[1] + l1) * np[0] + q0) = v;
                                }
                        for (int l2 = 0; l2 < la[2]; ++l2)
                            for (int l1 = 0; l1 < la[1]; ++l1)
                                for (int l0 = 0; l0 < la[0]; ++l0) {
                                    const int f0 = fidx(0, ka[0], l0), f1 = fidx(1, ka[1], l1), f2 = fidx(2, ka[2], l2);
                                    if (!a0.dof(f0) || !a1.dof(f1) || !a2.dof(f2)) continue;
                                    Real v = 0;
                                    for (int q0 = 0; q0 < np[0]; ++q0) v += psi(0, ka[0], q0, l0) * t1((l2 * la[1] + l1) * np[0] + q0);
                                    out(sl.index(a0.raw(f0), a1.raw(f1), a2.raw(f2), P.sslot[ia][comp])) += P.ssign[ia] * v;
                                }
                    }
                }
            });
    }
    Kokkos::fence();
}

} // namespace

void GalerkinMassKernel::apply(const Kokkos::View<const Scalar*, MemSpace>& in, const Kokkos::View<Scalar*, MemSpace>& out,
                               bool transpose) const
{
    apply_mass(*this, in, out, transpose, {});
}

void GalerkinMassKernel::apply_weighted(const Kokkos::View<const Real*, MemSpace>& weight,
                                        const Kokkos::View<const Scalar*, MemSpace>& in,
                                        const Kokkos::View<Scalar*, MemSpace>& out) const
{
    apply_mass(*this, in, out, false, weight);
}

Kokkos::View<Real*, MemSpace> GalerkinMassKernel::point_weights(const Kokkos::View<const Scalar*, MemSpace>& w,
                                                                const stag::detail::LocalLayout& vl, int vslot) const
{
    const long ncell = static_cast<long>(cells.extent(0) / 3), ppc = mf_sizes(*this).ppc;
    Kokkos::View<Real*, MemSpace> out("declib::sf_weight", static_cast<std::size_t>(std::max<long>(1, ncell * ppc)));
    const SfAxis a0 = ax[0], a1 = ax[1], a2 = ax[2];
    const auto cl = cells;
    const int dim = n;
    Kokkos::parallel_for(
        "declib::galerkin_mass_weights", Kokkos::RangePolicy<ExecSpace>(0, ncell), KOKKOS_LAMBDA(long c) {
            const SfAxis* A[3] = {&a0, &a1, &a2};
            const int ci[3] = {cl(3 * c), cl(3 * c + 1), cl(3 * c + 2)};
            const int np[3] = {a0.npt(ci[0]), a1.npt(ci[1]), a2.npt(ci[2])};
            for (int pt = 0; pt < np[0] * np[1] * np[2]; ++pt) {
                const int q[3] = {pt % np[0], (pt / np[0]) % np[1], pt / (np[0] * np[1])};
                Real v = 0;
                for (int e = 0; e < (1 << dim); ++e) {
                    int s[3] = {0, 0, 0};
                    Real h = 1;
                    for (int a = 0; a < dim; ++a) {
                        const int b = (e >> a) & 1;
                        s[a] = A[a]->end(ci[a] * 2 + b);
                        h *= A[a]->hat((ci[a] * A[a]->pmax + q[a]) * 2 + b);
                    }
                    v += h * w(vl.index(s[0], s[1], s[2], vslot));
                }
                out(c * ppc + pt) = v;
            }
        });
    Kokkos::fence();
    return out;
}

void GalerkinMassKernel::density(const Kokkos::View<const Scalar*, MemSpace>& e, const Kokkos::View<const Scalar*, MemSpace>& f,
                                 const Kokkos::View<Scalar*, MemSpace>& out, const stag::detail::LocalLayout& vl, int vslot) const
{
    using Policy = Kokkos::TeamPolicy<ExecSpace>;
    using Scratch = Kokkos::View<Real*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const MfSizes z = mf_sizes(*this);
    const std::size_t bytes = 2 * Scratch::shmem_size(static_cast<std::size_t>(ns * z.ppc)) + 2 * Scratch::shmem_size(z.buf);
    const SfAxis a0 = ax[0], a1 = ax[1], a2 = ax[2];
    const auto cl = cells;
    const auto Kv = K;
    const long ks = kstride;
    const stag::detail::LocalLayout gl = xl;
    struct Small {
        int n, p, ns, npair, ppc;
        unsigned strata[3];
        int pair[3][3];
        int slot[3];
    } P{};
    P.n = n;
    P.p = p;
    P.ns = ns;
    P.npair = npair;
    P.ppc = z.ppc;
    if (ncomp != 1) throw Error("GalerkinMassKernel::density: scalar-valued forms only");
    for (int i = 0; i < ns; ++i) {
        P.strata[i] = strata[i];
        P.slot[i] = xslot[i][0];
        for (int j = 0; j < 3; ++j) P.pair[i][j] = pair[i][j];
    }
    // Cells of one colour share no basis function, so no vertex either.
    for (std::size_t g = 0; g + 1 < cstart.size(); ++g) {
        const long begin = cstart[g], count = cstart[g + 1] - cstart[g];
        if (count <= 0) continue;
        Policy policy(static_cast<int>(count), 1);
        policy.set_scratch_size(1, Kokkos::PerTeam(bytes));
        Kokkos::parallel_for(
            "declib::galerkin_mass_density", policy, KOKKOS_LAMBDA(const Policy::member_type& team) {
                const long c = begin + team.league_rank();
                Scratch Ue(team.team_scratch(1), P.ns * P.ppc), Uf(team.team_scratch(1), P.ns * P.ppc),
                    t1(team.team_scratch(1), z.buf), t2(team.team_scratch(1), z.buf);
                const SfAxis* A[3] = {&a0, &a1, &a2};
                const int ci[3] = {cl(3 * c), cl(3 * c + 1), cl(3 * c + 2)};
                const int np[3] = {a0.npt(ci[0]), a1.npt(ci[1]), a2.npt(ci[2])};
                const int nq = np[0] * np[1] * np[2];
                const Real* Kc = Kv.data() + c * ks;
                auto psi = [&](int a, int kind, int pt, int l) {
                    const SfAxis& x = *A[a];
                    return x.tab(((ci[a] * 2 + kind) * x.pmax + pt) * x.p1 + l);
                };
                auto fidx = [&](int a, int kind, int l) { return (ci[a] * 2 + kind) * A[a]->p1 + l; };
                // The values of `in` at the points, stratum by stratum.
                auto interpolate = [&](const Kokkos::View<const Scalar*, MemSpace>& in, const Scratch& U) {
                    for (int ib = 0; ib < P.ns; ++ib) {
                        int kb[3], lb[3];
                        for (int a = 0; a < 3; ++a) {
                            kb[a] = (P.strata[ib] >> a) & 1u;
                            lb[a] = a < P.n ? (kb[a] ? P.p : P.p + 1) : 1;
                        }
                        for (int m2 = 0; m2 < lb[2]; ++m2)
                            for (int m1 = 0; m1 < lb[1]; ++m1) {
                                const int f1 = fidx(1, kb[1], m1), f2 = fidx(2, kb[2], m2);
                                for (int q0 = 0; q0 < np[0]; ++q0) t1((m2 * lb[1] + m1) * np[0] + q0) = 0;
                                if (!a1.dof(f1) || !a2.dof(f2)) continue;
                                for (int m0 = 0; m0 < lb[0]; ++m0) {
                                    const int f0 = fidx(0, kb[0], m0);
                                    if (!a0.dof(f0)) continue;
                                    const Real v = in(gl.index(a0.raw(f0), a1.raw(f1), a2.raw(f2), P.slot[ib]));
                                    for (int q0 = 0; q0 < np[0]; ++q0) t1((m2 * lb[1] + m1) * np[0] + q0) += psi(0, kb[0], q0, m0) * v;
                                }
                            }
                        for (int m2 = 0; m2 < lb[2]; ++m2)
                            for (int q1 = 0; q1 < np[1]; ++q1)
                                for (int q0 = 0; q0 < np[0]; ++q0) {
                                    Real v = 0;
                                    for (int m1 = 0; m1 < lb[1]; ++m1) v += psi(1, kb[1], q1, m1) * t1((m2 * lb[1] + m1) * np[0] + q0);
                                    t2((m2 * np[1] + q1) * np[0] + q0) = v;
                                }
                        for (int pt = 0; pt < nq; ++pt) {
                            Real v = 0;
                            for (int m2 = 0; m2 < lb[2]; ++m2)
                                v += psi(2, kb[2], pt / (np[0] * np[1]), m2) * t2(m2 * np[1] * np[0] + pt % (np[0] * np[1]));
                            U(ib * P.ppc + pt) = v;
                        }
                    }
                };
                interpolate(e, Ue);
                interpolate(f, Uf);
                Real sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int pt = 0; pt < nq; ++pt) {
                    Real v = 0;
                    for (int ia = 0; ia < P.ns; ++ia)
                        for (int ib = 0; ib < P.ns; ++ib)
                            v += Ue(ia * P.ppc + pt) * Kc[pt * P.npair + P.pair[ia][ib]] * Uf(ib * P.ppc + pt);
                    const int q[3] = {pt % np[0], (pt / np[0]) % np[1], pt / (np[0] * np[1])};
                    for (int b = 0; b < (1 << P.n); ++b) {
                        Real h = v;
                        for (int a = 0; a < P.n; ++a) h *= A[a]->hat((ci[a] * A[a]->pmax + q[a]) * 2 + ((b >> a) & 1));
                        sum[b] += h;
                    }
                }
                for (int b = 0; b < (1 << P.n); ++b) {
                    int s[3] = {0, 0, 0};
                    for (int a = 0; a < P.n; ++a) s[a] = A[a]->end(ci[a] * 2 + ((b >> a) & 1));
                    out(vl.index(s[0], s[1], s[2], vslot)) += sum[b];
                }
            });
    }
    Kokkos::fence();
}

void GalerkinMassKernel::diagonal(const Kokkos::View<Scalar*, MemSpace>& out) const
{
    using Policy = Kokkos::TeamPolicy<ExecSpace>;
    using Scratch = Kokkos::View<Real*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const MfSizes z = mf_sizes(*this);
    constexpr int L = 6;
    const int pm = std::max({pmax[0], pmax[1], pmax[2]});
    const std::size_t bytes = 2 * Scratch::shmem_size(z.buf) + Scratch::shmem_size(static_cast<std::size_t>(3 * pm * L));
    const SfAxis a0 = ax[0], a1 = ax[1], a2 = ax[2];
    const auto cl = cells;
    const auto Kv = K;
    const long ks = kstride;
    const stag::detail::LocalLayout sl = yl;
    struct Small {
        int n, p, ns, npair, ncomp, pm;
        unsigned strata[3];
        Real sign[3];
        int pair[3][3];
        int slot[3][stag::detail::max_components];
    } P{};
    P.n = n;
    P.p = p;
    P.ns = ns;
    P.npair = npair;
    P.ncomp = ncomp;
    P.pm = pm;
    for (int i = 0; i < ns; ++i) {
        P.strata[i] = strata[i];
        P.sign[i] = sign[i];
        for (int j = 0; j < 3; ++j) P.pair[i][j] = pair[i][j];
        for (int c = 0; c < ncomp; ++c) P.slot[i][c] = yslot[i][c];
    }
    for (std::size_t g = 0; g + 1 < cstart.size(); ++g) {
        const long begin = cstart[g], count = cstart[g + 1] - cstart[g];
        if (count <= 0) continue;
        Policy policy(static_cast<int>(count), 1);
        policy.set_scratch_size(1, Kokkos::PerTeam(bytes));
        Kokkos::parallel_for(
            "declib::galerkin_mass_diagonal", policy, KOKKOS_LAMBDA(const Policy::member_type& team) {
                const long c = begin + team.league_rank();
                Scratch t1(team.team_scratch(1), z.buf), t2(team.team_scratch(1), z.buf),
                    sq(team.team_scratch(1), 3 * P.pm * L);
                const SfAxis* A[3] = {&a0, &a1, &a2};
                const int ci[3] = {cl(3 * c), cl(3 * c + 1), cl(3 * c + 2)};
                const int np[3] = {a0.npt(ci[0]), a1.npt(ci[1]), a2.npt(ci[2])};
                const Real* Kc = Kv.data() + c * ks;
                for (int ia = 0; ia < P.ns; ++ia) {
                    int ka[3], la[3];
                    // Per axis: functions with the same storage index (a merged
                    // wall node) act as one; rep[a][l] is the first of them.
                    int rep[3][L];
                    for (int a = 0; a < 3; ++a) {
                        const SfAxis& x = *A[a];
                        ka[a] = (P.strata[ia] >> a) & 1u;
                        la[a] = a < P.n ? (ka[a] ? P.p : P.p + 1) : 1;
                        const int fa = (ci[a] * 2 + ka[a]) * x.p1;
                        for (int l = 0; l < la[a]; ++l) {
                            rep[a][l] = l;
                            for (int e = 0; e < l; ++e)
                                if (x.raw(fa + e) == x.raw(fa + l)) {
                                    rep[a][l] = e;
                                    break;
                                }
                        }
                        // Squares of the combined functions at the points.
                        for (int q = 0; q < np[a]; ++q)
                            for (int l = 0; l < la[a]; ++l) {
                                if (rep[a][l] != l) continue;
                                Real v = 0;
                                for (int e = 0; e < la[a]; ++e)
                                    if (rep[a][e] == l) v += x.tab(((ci[a] * 2 + ka[a]) * x.pmax + q) * x.p1 + e);
                                sq((a * P.pm + q) * L + l) = v * v;
                            }
                    }
                    const int pr = P.pair[ia][ia];
                    for (int l2 = 0; l2 < la[2]; ++l2)
                        for (int q1 = 0; q1 < np[1]; ++q1)
                            for (int q0 = 0; q0 < np[0]; ++q0) {
                                Real v = 0;
                                if (rep[2][l2] == l2)
                                    for (int q2 = 0; q2 < np[2]; ++q2)
                                        v += sq((2 * P.pm + q2) * L + l2) * Kc[((q2 * np[1] + q1) * np[0] + q0) * P.npair + pr];
                                t2((l2 * np[1] + q1) * np[0] + q0) = v;
                            }
                    for (int l2 = 0; l2 < la[2]; ++l2)
                        for (int l1 = 0; l1 < la[1]; ++l1)
                            for (int q0 = 0; q0 < np[0]; ++q0) {
                                Real v = 0;
                                if (rep[1][l1] == l1)
                                    for (int q1 = 0; q1 < np[1]; ++q1)
                                        v += sq((1 * P.pm + q1) * L + l1) * t2((l2 * np[1] + q1) * np[0] + q0);
                                t1((l2 * la[1] + l1) * np[0] + q0) = v;
                            }
                    for (int l2 = 0; l2 < la[2]; ++l2)
                        for (int l1 = 0; l1 < la[1]; ++l1)
                            for (int l0 = 0; l0 < la[0]; ++l0) {
                                if (rep[0][l0] != l0 || rep[1][l1] != l1 || rep[2][l2] != l2) continue;
                                const int f0 = (ci[0] * 2 + ka[0]) * a0.p1 + l0, f1 = (ci[1] * 2 + ka[1]) * a1.p1 + l1,
                                          f2 = (ci[2] * 2 + ka[2]) * a2.p1 + l2;
                                if (!a0.dof(f0) || !a1.dof(f1) || !a2.dof(f2)) continue;
                                Real v = 0;
                                for (int q0 = 0; q0 < np[0]; ++q0)
                                    v += sq(q0 * L + l0) * t1((l2 * la[1] + l1) * np[0] + q0);
                                for (int comp = 0; comp < P.ncomp; ++comp)
                                    out(sl.index(a0.raw(f0), a1.raw(f1), a2.raw(f2), P.slot[ia][comp])) += P.sign[ia] * v;
                            }
                }
            });
    }
    Kokkos::fence();
}

int galerkin_default_points(const Geometry& geometry, int p)
{
    if (stag::axis_grids(geometry)) return p + 1;
    if (const auto* g = dynamic_cast<const stag::PolynomialGeometry<1>*>(&geometry)) return g->degree() + p + 1;
    if (const auto* g = dynamic_cast<const stag::PolynomialGeometry<2>*>(&geometry)) return g->degree() + p + 1;
    if (const auto* g = dynamic_cast<const stag::PolynomialGeometry<3>*>(&geometry)) return g->degree() + p + 1;
    return p + 4;
}

void apply_galerkin_boundary(const GalerkinBoundary& b, Vec xlocal, Vec y)
{
    if (!b.any) return;
    const PetscScalar* x;
    DECLIB_PETSC(VecGetArrayRead(xlocal, &x));
    std::vector<PetscScalar> v(b.vals.size());
    for (std::size_t e = 0; e < v.size(); ++e) v[e] = b.vals[e] * x[b.cols[e]];
    DECLIB_PETSC(VecRestoreArrayRead(xlocal, &x));
    DECLIB_PETSC(VecSetValues(y, static_cast<PetscInt>(v.size()), b.rows.data(), v.data(), ADD_VALUES));
    DECLIB_PETSC(VecAssemblyBegin(y));
    DECLIB_PETSC(VecAssemblyEnd(y));
}

void apply_galerkin_boundary_transpose(const GalerkinBoundary& b, Vec y, Vec xlocal)
{
    if (!b.any) return;
    // Gather the rows this rank's entries need (owned by any rank).
    const auto m = static_cast<PetscInt>(b.rows.size());
    IS is;
    Vec yr;
    VecScatter sc;
    DECLIB_PETSC(ISCreateGeneral(PETSC_COMM_SELF, m, b.rows.data(), PETSC_COPY_VALUES, &is));
    DECLIB_PETSC(VecCreateSeq(PETSC_COMM_SELF, m, &yr));
    DECLIB_PETSC(VecScatterCreate(y, is, yr, nullptr, &sc));
    DECLIB_PETSC(VecScatterBegin(sc, y, yr, INSERT_VALUES, SCATTER_FORWARD));
    DECLIB_PETSC(VecScatterEnd(sc, y, yr, INSERT_VALUES, SCATTER_FORWARD));
    const PetscScalar* r;
    PetscScalar* x;
    DECLIB_PETSC(VecGetArrayRead(yr, &r));
    DECLIB_PETSC(VecGetArray(xlocal, &x));
    for (std::size_t e = 0; e < b.vals.size(); ++e) x[b.cols[e]] += b.vals[e] * r[e];
    DECLIB_PETSC(VecRestoreArray(xlocal, &x));
    DECLIB_PETSC(VecRestoreArrayRead(yr, &r));
    VecScatterDestroy(&sc);
    VecDestroy(&yr);
    ISDestroy(&is);
}
void galerkin_row_signs(DM ydm, Complex source, int k, int ncomp, Vec y)
{
    PetscInt dim = 0;
    DECLIB_PETSC(DMGetDimension(ydm, &dim));
    const int n = static_cast<int>(dim);
    const unsigned all = (1u << n) - 1u;
    const auto yl = stag::detail::local_layout(ydm);
    const auto ys = stag::detail::slots_of(ydm, n);
    Vec loc;
    DECLIB_PETSC(DMGetLocalVector(ydm, &loc));
    DECLIB_PETSC(VecSet(loc, 0));
    PetscScalar* a;
    DECLIB_PETSC(VecGetArray(loc, &a));
    for (unsigned T = 0; T <= all; ++T) {
        // Rows on stratum T pair with source cells spanning A.
        const unsigned A = source == Complex::Primal ? T : (all & ~T);
        if (std::popcount(A) != k) continue;
        const int st = stag::detail::stratum_index(T, n);
        const Real sg = complement_sign(A, n);
        const auto b = stag::detail::owned_cells(ydm, T);
        for (int kk = b.lo[2]; kk < b.hi[2]; ++kk)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i)
                    for (int c = 0; c < ncomp; ++c) a[yl.index(i, j, kk, ys.s[st][c])] = sg;
    }
    DECLIB_PETSC(VecRestoreArray(loc, &a));
    DECLIB_PETSC(DMLocalToGlobal(ydm, loc, INSERT_VALUES, y));
    DECLIB_PETSC(DMRestoreLocalVector(ydm, &loc));
}

Mat galerkin_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q, int p,
                  const Material* material, GalerkinProxy proxy, MatType type, bool row_signs,
                  GalerkinBoundary* boundary, bool natural_walls, GalerkinMassKernel* kernel)
{
    const int n = geometry.topology().dimension();
    std::optional<std::array<AxisGrid, 3>> grids = stag::axis_grids(geometry);
    const MappedGeometry* mapped = nullptr;
    if (!grids) {
        grids = stag::reference_axis_grids(geometry);
        mapped = dynamic_cast<const MappedGeometry*>(&geometry);
        if (!grids || !mapped)
            throw TypeError("HodgeStar: the Galerkin scheme needs a rectilinear or structured mapped geometry");
    }
    if (q < 1) throw TypeError("HodgeStar: the Galerkin scheme needs at least one quadrature point per axis");
    PetscInt sw = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(xdm, &sw));
    if (sw < 1) throw TypeError("HodgeStar: the Galerkin scheme needs a topology stencil width of at least 1");
    const auto& G = *grids;
    const unsigned all = (1u << n) - 1u;
    const bool primal = source == Complex::Primal;

    std::array<AxisBasis, 3> B;
    for (int a = 0; a < n; ++a) B[a] = AxisBasis::make(G[a], !primal, p);
    // The wall nodes of the dual basis read natural data at orders 4 and 6;
    // the Whitney basis (p = 1) merges them into the next node in, unless
    // natural_walls asks for natural data there too.
    const bool natural = p > 1 || natural_walls;

    // Source strata of degree k and the basis functions active on a cell.
    std::vector<unsigned> strata;
    for (unsigned A = 0; A <= all; ++A)
        if (std::popcount(A) == k) strata.push_back(A);
    const int ns = static_cast<int>(strata.size());
    std::vector<LocalFunction> funcs;
    std::vector<int> fstratum;
    for (int si = 0; si < ns; ++si) {
        const unsigned A = strata[si];
        int ext[3] = {1, 1, 1};
        for (int a = 0; a < n; ++a) ext[a] = ((A >> a) & 1u) ? p : p + 1;
        for (int l2 = 0; l2 < ext[2]; ++l2)
            for (int l1 = 0; l1 < ext[1]; ++l1)
                for (int l0 = 0; l0 < ext[0]; ++l0) {
                    funcs.push_back({A, {l0, l1, l2}});
                    fstratum.push_back(si);
                }
    }
    const int nf = static_cast<int>(funcs.size());

    // Material setup.
    const bool tensor = material && material->is_tensor();
    if (tensor && proxy == GalerkinProxy::None)
        throw Error("galerkin_star: a tensor material needs a proxy");
    const bool pwc = material && material->is_piecewise_constant();
    // The material is stored as its n x n matrix per point (Material::matrix()).
    const int nmat = material ? n * n : 0;
    // On an orthogonal map the components of a diagonal tensor act along the grid lines.
    const bool frame = mapped && geometry.is_orthogonal() && n > 1 && tensor && !material->is_full_tensor();

    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(q, gx, gw);

    const auto xl = stag::detail::local_layout(xdm);
    const auto xs = stag::detail::slots_of(xdm, n);
    const stag::detail::GlobalIndex xg(xdm), yg(ydm);
    std::array<stag::detail::Box, stag::detail::max_strata> yowned, xowned;
    for (unsigned T = 0; T <= all; ++T) {
        yowned[stag::detail::stratum_index(T, n)] = stag::detail::owned_cells(ydm, T);
        xowned[stag::detail::stratum_index(T, n)] = stag::detail::owned_cells(xdm, T);
    }

    PetscInt c0[3] = {0, 0, 0}, cm[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetCorners(ydm, &c0[0], &c0[1], &c0[2], &cm[0], &cm[1], &cm[2], nullptr, nullptr, nullptr));

    // Source cells (intervals of the source complex) per axis that can touch
    // an owned row or a boundary cell in this rank's ghost layers.
    std::vector<int> cells[3];
    for (int a = 0; a < 3; ++a) {
        if (a >= n) {
            cells[a] = {0};
            continue;
        }
        const AxisBasis& b = B[a];
        const int lo = static_cast<int>(c0[a]) - p - 2, hi = static_cast<int>(c0[a] + cm[a]) + p + 2;
        if (b.periodic) {
            if (hi - lo >= b.M)
                for (int s = 0; s < b.M; ++s) cells[a].push_back(s);
            else
                for (int s = lo; s < hi; ++s) cells[a].push_back(b.wrap(s));
        } else {
            for (int s = std::max(lo, 0); s < std::min(hi, b.M); ++s) cells[a].push_back(s);
        }
    }

    // One axis of the source cell with interval s along axis a.
    auto cell_axis = [&](int a, int s) { return cell_pieces(B[a], s); };
    auto stratum_of = [&](unsigned A) { return primal ? A : (all & ~A); };
    auto in_box = [&](const stag::detail::Box& b, const int* o) {
        for (int a = 0; a < n; ++a)
            if (o[a] < b.lo[a] || o[a] >= b.hi[a]) return false;
        return true;
    };

    // Storage index of function t of axis a, unwrapped on periodic axes
    // (merged wall nodes join the next node in), so that differences
    // between functions on one cell are plain offsets.
    auto raw_index = [&](int a, int t, bool edge_a) { return raw_storage(B[a], t, edge_a, natural); };
    // Per axis and pair of function kinds (row edge, column edge): the
    // range [lo, lo + width) of column minus row storage index between two
    // dof functions active on one cell, the band of the 1D factor, so the
    // accumulators below hold exactly the pattern of the matrix.
    int off_lo[3][2][2] = {}, off_w[3][2][2] = {};
    for (int a = 0; a < n; ++a)
        for (int re = 0; re < 2; ++re)
            for (int ce = 0; ce < 2; ++ce) {
                int lo = 1 << 30, hi = -(1 << 30);
                for (int sa = 0; sa < B[a].M; ++sa) {
                    const int s0 = B[a].stencil_start(sa);
                    for (int l = 0; l < (re ? p : p + 1); ++l) {
                        if (!re && natural && B[a].extended(s0 + l)) continue;
                        for (int m = 0; m < (ce ? p : p + 1); ++m) {
                            if (!ce && natural && B[a].extended(s0 + m)) continue;
                            const int d = raw_index(a, s0 + m, ce) - raw_index(a, s0 + l, re);
                            lo = std::min(lo, d);
                            hi = std::max(hi, d);
                        }
                    }
                }
                off_lo[a][re][ce] = lo;
                off_w[a][re][ce] = hi >= lo ? hi - lo + 1 : 1;
            }
    // Accumulators of the dof entries of owned rows, one per pair of row and
    // column strata (positions in `strata`): per owned row point, a dense
    // block over the column offsets. Every cell adds its local matrix there,
    // and each nonzero becomes one COO entry (one global index) at the end.
    struct Block {
        int lo[3] = {0, 0, 0}, w[3] = {1, 1, 1}, ext[3] = {1, 1, 1};
        std::size_t size = 1; // entries per row point
        std::size_t off = 0;  // first entry in the accumulator array
    };
    std::vector<Block> acc(static_cast<std::size_t>(ns * ns));
    std::size_t acc_total = 0;
    for (int fi = 0; fi < ns; ++fi)
        for (int gi = 0; gi < ns; ++gi) {
            Block& bl = acc[static_cast<std::size_t>(fi * ns + gi)];
            const auto& box = yowned[stag::detail::stratum_index(stratum_of(strata[fi]), n)];
            std::size_t rows = 1;
            for (int a = 0; a < n; ++a) {
                const int re = (strata[fi] >> a) & 1u, ce = (strata[gi] >> a) & 1u;
                bl.lo[a] = off_lo[a][re][ce];
                bl.w[a] = off_w[a][re][ce];
                bl.size *= static_cast<std::size_t>(bl.w[a]);
                bl.ext[a] = std::max(box.hi[a] - box.lo[a], 0);
                rows *= static_cast<std::size_t>(bl.ext[a]);
            }
            bl.off = acc_total;
            acc_total += rows * bl.size;
        }
    DECLIB_PETSC(PetscKokkosInitializeCheck());
    Kokkos::View<Real*, MemSpace> accv("declib::galerkin_accumulators", kernel ? 0 : acc_total);
    auto acch = Kokkos::create_mirror_view(accv);
    // Separable cells: on a rectilinear geometry without a material the
    // local mass matrix is the tensor product of 1D cell matrices.
    const bool separable = !mapped && !material;
    // 1D cell matrices per axis: [kind of row][kind of column][l][m], kind 0 nodal, 1 edge.
    std::vector<Real> m1d(static_cast<std::size_t>(3 * 4 * (p + 1) * (p + 1)));
    auto m1 = [&](int a, int re, int ce, int l, int m) -> Real& {
        return m1d[static_cast<std::size_t>((((a * 2 + re) * 2 + ce) * (p + 1) + l) * (p + 1) + m)];
    };

    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> vals;
    std::vector<Real> xi, x, J, wq, mat, xc, K;
    std::vector<int> pcell;
    std::vector<Real> M(static_cast<std::size_t>(nf) * static_cast<std::size_t>(nf));
    std::vector<Target> targets;
    std::vector<int> toff(static_cast<std::size_t>(nf + 1));
    std::vector<char> frow(static_cast<std::size_t>(nf)), fdof(static_cast<std::size_t>(nf));
    std::vector<int> fsign(static_cast<std::size_t>(nf));
    for (int f = 0; f < nf; ++f) fsign[f] = row_signs ? complement_sign(funcs[f].axes, n) : 1;
    std::vector<Real> phi(static_cast<std::size_t>(3 * (p + 1))), edge(static_cast<std::size_t>(3 * (p + 1)));
    std::vector<Real> wex(static_cast<std::size_t>(p + 1));
    GalerkinBoundary bnd;

    // Separable: the dof part is the tensor product of 1D matrices, one
    // band per axis and pair of function kinds (rows by storage index,
    // wrapped on periodic axes, offset by one for the dual wall rows).
    if (separable && !kernel) {
        std::vector<Real> band[3][2][2];
        for (int a = 0; a < n; ++a) {
            const AxisBasis& b = B[a];
            for (int re = 0; re < 2; ++re)
                for (int ce = 0; ce < 2; ++ce)
                    band[a][re][ce].assign(static_cast<std::size_t>((b.N + 2) * off_w[a][re][ce]), 0);
            axis_mass_entries(b, q, natural, [&](int re, int ce, int row, int col, Real v) {
                const int d = col - row;
                const int r = b.periodic ? b.wrap(row) : row;
                band[a][re][ce][static_cast<std::size_t>((r + 1) * off_w[a][re][ce] + d - off_lo[a][re][ce])] += v;
            });
        }
        for (int fi = 0; fi < ns; ++fi) {
            Block& bl = acc[static_cast<std::size_t>(fi * ns + fi)];
            const unsigned A = strata[fi];
            const Real sg = row_signs ? complement_sign(A, n) : 1;
            const auto& box = yowned[stag::detail::stratum_index(stratum_of(A), n)];
            int ext[3] = {1, 1, 1};
            for (int a = 0; a < n; ++a) ext[a] = std::max(box.hi[a] - box.lo[a], 0);
            const Real* bd[3] = {nullptr, nullptr, nullptr};
            for (int a = 0; a < n; ++a) bd[a] = band[a][(A >> a) & 1u][(A >> a) & 1u].data();
            std::size_t pos = 0;
            for (int r2 = 0; r2 < ext[2]; ++r2)
                for (int r1 = 0; r1 < ext[1]; ++r1)
                    for (int r0 = 0; r0 < ext[0]; ++r0, ++pos) {
                        const int r[3] = {box.lo[0] + r0, box.lo[1] + r1, box.lo[2] + r2};
                        const Real* row[3] = {nullptr, nullptr, nullptr};
                        for (int a = 0; a < n; ++a) row[a] = bd[a] + static_cast<std::size_t>((r[a] + 1) * bl.w[a]);
                        Real* out = &acch(bl.off + pos * bl.size);
                        const int w0 = bl.w[0], w1 = n > 1 ? bl.w[1] : 1, w2 = n > 2 ? bl.w[2] : 1;
                        std::size_t o = 0;
                        for (int d2 = 0; d2 < w2; ++d2) {
                            const Real v2 = n > 2 ? sg * row[2][d2] : sg;
                            for (int d1 = 0; d1 < w1; ++d1) {
                                const Real v1 = n > 1 ? v2 * row[1][d1] : v2;
                                for (int d0 = 0; d0 < w0; ++d0, ++o) out[o] = v1 * row[0][d0];
                            }
                        }
                    }
        }
    }

    // Metric and material factors K[pt][A][B] (times the quadrature weight)
    // at the npts points in xi, wq, pcell.
    auto compute_k = [&](std::size_t npts) {
        // Metric at the points.
        J.assign(npts * n * n, 0);
        if (mapped) {
            // In batches that stay in cache (a finite-difference Jacobian
            // evaluates the map at 6 n shifted copies of the points).
            constexpr std::size_t batch = 2048;
            for (std::size_t b0 = 0; b0 < npts; b0 += batch) {
                const std::size_t nb = std::min(batch, npts - b0);
                mapped->jacobian(std::span<const Real>(&xi[b0 * n], nb * n),
                                 std::span<Real>(&J[b0 * n * n], nb * n * n));
            }
        } else {
            for (std::size_t pt = 0; pt < npts; ++pt)
                for (int a = 0; a < n; ++a) J[pt * n * n + a * n + a] = 1;
        }

        // Material at the points.
        if (material) {
            mat.assign(npts * static_cast<std::size_t>(nmat), 0);
            x.assign(npts * n, 0);
            if (pwc) {
                for (std::size_t pt = 0; pt < npts; ++pt)
                    for (int a = 0; a < n; ++a) {
                        int c = pcell[pt * n + a];
                        if (G[a].periodic) c = ((c % G[a].N) + G[a].N) % G[a].N;
                        x[pt * n + a] = G[a].centre(c);
                    }
                if (mapped) {
                    xc = x;
                    mapped->map(xc, x);
                }
            } else if (mapped) {
                mapped->map(xi, x);
            } else {
                x = xi;
            }
            for (std::size_t pt = 0; pt < npts; ++pt) {
                Real* Kp = &mat[pt * static_cast<std::size_t>(nmat)];
                material->matrix_at(std::span<const Real>(&x[pt * n], static_cast<std::size_t>(n)),
                                    std::span<Real>(Kp, static_cast<std::size_t>(nmat)));
                if (frame) stag::detail::rotate_to_grid_frame(&J[pt * n * n], n, Kp);
            }
        }

        // Local mass matrix: K[A][B] per point (metric and material
        // between the strata), then the basis functions.
        K.assign(npts * static_cast<std::size_t>(ns * ns), 0);
        // Pure arithmetic per point (the user callbacks above stay serial).
        int singular = 0;
        Kokkos::parallel_reduce(
            "declib::galerkin_metric_factors",
            Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, static_cast<long>(npts)),
            [&](long ipt, int& bad) {
            const std::size_t pt = static_cast<std::size_t>(ipt);
            Real* Kp = &K[pt * static_cast<std::size_t>(ns * ns)];
            const Real* Jp = &J[pt * n * n];
            const Real det = stag::detail::minor_det(Jp, n, all, all);
            const Real adet = std::abs(det);
            // Inverse metric g^{-1} = J^{-1} J^{-T} and the inverse Jacobian.
            Real Ji[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gi[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (int b = 0; b < n; ++b) {
                Real col[3] = {0, 0, 0};
                col[b] = 1;
                if (!stag::detail::solve_small(Jp, n, col)) {
                    bad = 1;
                    return;
                }
                for (int a = 0; a < n; ++a) Ji[a * n + b] = col[a];
            }
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b) {
                    Real sum = 0;
                    for (int m = 0; m < n; ++m) sum += Ji[a * n + m] * Ji[b * n + m];
                    gi[a * n + b] = sum;
                }
            const Real* w = material ? &mat[pt * static_cast<std::size_t>(nmat)] : nullptr;
            for (int ia = 0; ia < ns; ++ia)
                for (int ib = ia; ib < ns; ++ib) {
                    const unsigned A = strata[ia], Bm = strata[ib];
                    Real kab;
                    if (tensor) {
                        Real sum = 0;
                        if (proxy == GalerkinProxy::OneForm) {
                            const int a = std::countr_zero(A), b = std::countr_zero(Bm);
                            for (int m = 0; m < n; ++m)
                                for (int l = 0; l < n; ++l) sum += Ji[a * n + m] * w[m * n + l] * Ji[b * n + l];
                            kab = sum * adet;
                        } else {
                            const int a = std::countr_zero(all & ~A), b = std::countr_zero(all & ~Bm);
                            for (int m = 0; m < n; ++m)
                                for (int l = 0; l < n; ++l) sum += Jp[m * n + a] * w[m * n + l] * Jp[l * n + b];
                            kab = ((a + b) % 2 ? -sum : sum) / adet;
                        }
                    } else {
                        kab = stag::detail::minor_det(gi, n, A, Bm) * adet;
                        if (w) kab *= w[0];
                    }
                    Kp[ia * ns + ib] = kab * wq[pt];
                    Kp[ib * ns + ia] = kab * wq[pt];
                }
            },
            Kokkos::Max<int>(singular));
        if (singular > 0) throw Error("HodgeStar: the map of the geometry is singular at a quadrature point");
    };

    // Per-axis basis tables of the current cell (non-separable path) and the
    // sum factorization of the local matrix block between strata ia and ib
    // (upper triangle only when ia == ib is filled by the caller's mirror).
    std::array<std::vector<Real>, 3> tab;
    std::vector<Real> sf0, sf1;
    std::vector<int> fstart(static_cast<std::size_t>(ns + 1), 0);
    for (int f = 0; f < nf; ++f) fstart[static_cast<std::size_t>(fstratum[f] + 1)] = f + 1;
    for (int si = 0; si < ns; ++si) fstart[static_cast<std::size_t>(si + 1)] = std::max(fstart[si + 1], fstart[si]);
    auto sum_factorize = [&](int ia, int ib, const std::size_t* ppa) {
        const unsigned A = strata[ia], Bm = strata[ib];
        int la[3] = {1, 1, 1}, lb[3] = {1, 1, 1};
        std::size_t P[3] = {1, 1, 1};
        for (int a = 0; a < n; ++a) {
            la[a] = ((A >> a) & 1u) ? p : p + 1;
            lb[a] = ((Bm >> a) & 1u) ? p : p + 1;
            P[a] = ppa[a];
        }
        auto psi = [&](int a, unsigned S, std::size_t pt, int l) {
            if (a >= n) return Real(1);
            const auto& ta = tab[static_cast<std::size_t>(a)];
            const std::size_t kind = ((S >> a) & 1u) ? 1 : 0;
            return ta[(kind * P[a] + pt) * static_cast<std::size_t>(p + 1) + static_cast<std::size_t>(l)];
        };
        const std::size_t kk = static_cast<std::size_t>(ns * ns), kab = static_cast<std::size_t>(ia * ns + ib);
        const std::size_t L0 = static_cast<std::size_t>(la[0] * lb[0]), L1 = static_cast<std::size_t>(la[1] * lb[1]);
        // Axis 0: sf0[(l0 m0)][q1][q2].
        sf0.assign(L0 * P[1] * P[2], 0);
        for (std::size_t q2 = 0; q2 < P[2]; ++q2)
            for (std::size_t q1 = 0; q1 < P[1]; ++q1)
                for (std::size_t q0 = 0; q0 < P[0]; ++q0) {
                    const Real k = K[((q2 * P[1] + q1) * P[0] + q0) * kk + kab];
                    if (k == 0) continue;
                    for (int l = 0; l < la[0]; ++l) {
                        const Real kl = k * psi(0, A, q0, l);
                        Real* out = &sf0[((static_cast<std::size_t>(l * lb[0])) * P[1] + q1) * P[2] + q2];
                        for (int m = 0; m < lb[0]; ++m) out[static_cast<std::size_t>(m) * P[1] * P[2]] += kl * psi(0, Bm, q0, m);
                    }
                }
        // Axis 1: sf1[(l0 m0)][(l1 m1)][q2].
        sf1.assign(L0 * L1 * P[2], 0);
        for (std::size_t i0 = 0; i0 < L0; ++i0)
            for (std::size_t q1 = 0; q1 < P[1]; ++q1)
                for (int l = 0; l < la[1]; ++l) {
                    const Real pl = psi(1, A, q1, l);
                    for (int m = 0; m < lb[1]; ++m) {
                        const Real w = pl * psi(1, Bm, q1, m);
                        const Real* in = &sf0[(i0 * P[1] + q1) * P[2]];
                        Real* out = &sf1[(i0 * L1 + static_cast<std::size_t>(l * lb[1] + m)) * P[2]];
                        for (std::size_t q2 = 0; q2 < P[2]; ++q2) out[q2] += w * in[q2];
                    }
                }
        // Axis 2 into M.
        for (int l0 = 0; l0 < la[0]; ++l0)
            for (int m0 = 0; m0 < lb[0]; ++m0)
                for (int l1 = 0; l1 < la[1]; ++l1)
                    for (int m1 = 0; m1 < lb[1]; ++m1) {
                        const Real* in = &sf1[((static_cast<std::size_t>(l0 * lb[0] + m0)) * L1 +
                                               static_cast<std::size_t>(l1 * lb[1] + m1)) *
                                              P[2]];
                        for (int l2 = 0; l2 < la[2]; ++l2)
                            for (int m2 = 0; m2 < lb[2]; ++m2) {
                                Real v = 0;
                                for (std::size_t q2 = 0; q2 < P[2]; ++q2)
                                    v += in[q2] * psi(2, A, q2, l2) * psi(2, Bm, q2, m2);
                                const int f = fstart[ia] + (l2 * la[1] + l1) * la[0] + l0;
                                const int g = fstart[ib] + (m2 * lb[1] + m1) * lb[0] + m0;
                                if (ia == ib && g < f) continue;
                                M[static_cast<std::size_t>(f) * nf + g] = v;
                            }
                    }
    };

    // Not separable: the dof part by the sum-factorization kernel over the
    // cells with an owned dof row, in chunks along the last axis (the
    // metric factors K are computed on the host and stored per point).
    if (!separable && !kernel) {
        int ylo[3][2] = {}, yhi[3][2] = {};
        for (int a = 0; a < n; ++a)
            for (int bit = 0; bit < 2; ++bit) {
                const auto& box = yowned[stag::detail::stratum_index(static_cast<unsigned>(bit) << a, n)];
                ylo[a][bit] = box.lo[a];
                yhi[a][bit] = box.hi[a];
            }
        if (p > 5) throw Error("galerkin_star: the sum-factorization kernel handles orders up to 6");
        SfAxis ax[3];
        std::vector<int> kept[3], colour[3];
        int ncolour[3] = {1, 1, 1};
        for (int a = 0; a < 3; ++a) {
            SfAxis& X = ax[a];
            if (a >= n) {
                kept[a] = {0};
                colour[a] = {0};
                X.npt = Kokkos::View<int*, MemSpace>("declib::sf_npt", 1);
                X.tab = Kokkos::View<Real*, MemSpace>("declib::sf_tab", 2);
                X.raw = Kokkos::View<int*, MemSpace>("declib::sf_raw", 2);
                X.rowc = Kokkos::View<int*, MemSpace>("declib::sf_rowc", 2);
                X.dof = Kokkos::View<int*, MemSpace>("declib::sf_dof", 2);
                Kokkos::deep_copy(X.npt, 1);
                Kokkos::deep_copy(X.tab, Real(1));
                Kokkos::deep_copy(X.dof, 1);
                continue;
            }
            const AxisBasis& b = B[a];
            // Storage index (wrapped; merged wall nodes clamped) and dof flag
            // of function l of kind `kind` on interval sa.
            auto fun = [&](int sa, int kind, int l, int& idx, bool& dof) {
                const int t = b.stencil_start(sa) + l;
                dof = kind || !(natural && b.extended(t));
                idx = kind ? b.edge_storage(t) : b.node_storage(t);
                if (!kind && !natural && b.extended(t)) idx = std::clamp(idx, 0, b.N - 1);
            };
            for (int sa : cells[a]) {
                bool own = false;
                for (int kind = 0; kind < 2 && !own; ++kind)
                    for (int l = 0; l < (kind ? p : p + 1); ++l) {
                        int idx;
                        bool dof;
                        fun(sa, kind, l, idx, dof);
                        const int yb = primal ? kind : 1 - kind;
                        if (dof && idx >= ylo[a][yb] && idx < yhi[a][yb]) own = true;
                    }
                if (own) kept[a].push_back(sa);
            }
            // Greedy colouring of the kept cells: cells of one colour write
            // disjoint owned rows along this axis.
            {
                std::vector<std::vector<long>> rows(kept[a].size());
                for (std::size_t c = 0; c < kept[a].size(); ++c)
                    for (int kind = 0; kind < 2; ++kind)
                        for (int l = 0; l < (kind ? p : p + 1); ++l) {
                            int idx;
                            bool dof;
                            fun(kept[a][c], kind, l, idx, dof);
                            const int yb = primal ? kind : 1 - kind;
                            if (dof && idx >= ylo[a][yb] && idx < yhi[a][yb]) rows[c].push_back(2L * idx + kind);
                        }
                colour[a].assign(kept[a].size(), 0);
                for (std::size_t c = 0; c < kept[a].size(); ++c) {
                    std::vector<char> used(kept[a].size() + 1, 0);
                    for (std::size_t e = 0; e < c; ++e) {
                        bool clash = false;
                        for (long r : rows[c])
                            if (std::find(rows[e].begin(), rows[e].end(), r) != rows[e].end()) clash = true;
                        if (clash) used[static_cast<std::size_t>(colour[a][e])] = 1;
                    }
                    int col = 0;
                    while (used[static_cast<std::size_t>(col)]) ++col;
                    colour[a][c] = col;
                    ncolour[a] = std::max(ncolour[a], col + 1);
                }
            }
            const int nc = static_cast<int>(kept[a].size());
            X.p1 = p + 1;
            X.pmax = 1;
            for (int sa : kept[a]) X.pmax = std::max(X.pmax, cell_pieces(b, sa).npieces * q);
            const std::size_t nfun = static_cast<std::size_t>(std::max(nc, 1)) * 2 * static_cast<std::size_t>(p + 1);
            X.npt = Kokkos::View<int*, MemSpace>("declib::sf_npt", static_cast<std::size_t>(std::max(nc, 1)));
            X.tab = Kokkos::View<Real*, MemSpace>("declib::sf_tab", nfun * static_cast<std::size_t>(X.pmax));
            X.raw = Kokkos::View<int*, MemSpace>("declib::sf_raw", nfun);
            X.rowc = Kokkos::View<int*, MemSpace>("declib::sf_rowc", nfun);
            X.dof = Kokkos::View<int*, MemSpace>("declib::sf_dof", nfun);
            auto hnpt = Kokkos::create_mirror_view(X.npt);
            auto htab = Kokkos::create_mirror_view(X.tab);
            auto hraw = Kokkos::create_mirror_view(X.raw);
            auto hrowc = Kokkos::create_mirror_view(X.rowc);
            auto hdof = Kokkos::create_mirror_view(X.dof);
            Kokkos::deep_copy(htab, Real(0));
            for (int c = 0; c < nc; ++c) {
                const int sa = kept[a][static_cast<std::size_t>(c)];
                const CellAxis cx = cell_pieces(b, sa);
                hnpt(c) = cx.npieces * q;
                Real* ph = &phi[0];
                Real* ed = &edge[0];
                for (int pt = 0; pt < cx.npieces * q; ++pt) {
                    const Piece& pc = cx.pieces[pt / q];
                    b.eval(sa, pc.lo + gx[static_cast<std::size_t>(pt % q)] * (pc.hi - pc.lo), ph, ed);
                    for (int l = 0; l <= p; ++l) {
                        htab(((c * 2 + 0) * X.pmax + pt) * X.p1 + l) = ph[l];
                        if (l < p) htab(((c * 2 + 1) * X.pmax + pt) * X.p1 + l) = ed[l];
                    }
                }
                for (int kind = 0; kind < 2; ++kind)
                    for (int l = 0; l <= p; ++l) {
                        const int i = (c * 2 + kind) * X.p1 + l;
                        hraw(i) = 0;
                        hrowc(i) = -1;
                        hdof(i) = 0;
                        if (kind && l == p) continue;
                        int idx;
                        bool dof;
                        fun(sa, kind, l, idx, dof);
                        const int yb = primal ? kind : 1 - kind;
                        hraw(i) = raw_index(a, b.stencil_start(sa) + l, kind != 0);
                        hdof(i) = dof ? 1 : 0;
                        if (dof && idx >= ylo[a][yb] && idx < yhi[a][yb]) hrowc(i) = idx - ylo[a][yb];
                    }
            }
            Kokkos::deep_copy(X.npt, hnpt);
            Kokkos::deep_copy(X.tab, htab);
            Kokkos::deep_copy(X.raw, hraw);
            Kokkos::deep_copy(X.rowc, hrowc);
            Kokkos::deep_copy(X.dof, hdof);
        }

        SfParams prm;
        prm.n = n;
        prm.p = p;
        prm.ns = ns;
        int npair = 0;
        for (int ia = 0; ia < ns; ++ia) {
            prm.strata[ia] = strata[static_cast<std::size_t>(ia)];
            prm.sign[ia] = row_signs ? complement_sign(strata[static_cast<std::size_t>(ia)], n) : 1;
            for (int ib = ia; ib < ns; ++ib) prm.pair[ia][ib] = prm.pair[ib][ia] = npair++;
        }
        prm.npair = npair;
        for (int i = 0; i < ns * ns; ++i) {
            const Block& bl = acc[static_cast<std::size_t>(i)];
            SfBlock& sb = prm.block[i];
            sb.off = static_cast<long>(bl.off);
            sb.size = static_cast<long>(bl.size);
            for (int a = 0; a < 3; ++a) {
                sb.lo[a] = a < n ? bl.lo[a] : 0;
                sb.w[a] = a < n ? bl.w[a] : 1;
                sb.ext[a] = a < n ? bl.ext[a] : 1;
            }
        }
        for (int a = 0; a < 3; ++a) {
            prm.lmax[a] = a < n ? (p + 1) * (p + 1) : 1;
            prm.pmax[a] = ax[a].pmax;
        }

        // Chunks of planes of the last axis, at most about 2^20 points each.
        const int last = n - 1;
        std::size_t plane = 1, ppc = 1;
        for (int a = 0; a < n; ++a) {
            ppc *= static_cast<std::size_t>(ax[a].pmax);
            if (a != last) plane *= kept[a].size();
        }
        const std::size_t per_chunk =
            std::max<std::size_t>(1, (std::size_t{1} << 16) / std::max<std::size_t>(1, plane * ppc));
        const long kstride = static_cast<long>(ppc) * npair;
        CellAxis cxs[3];
        for (std::size_t z0 = 0; z0 < kept[last].size(); z0 += per_chunk) {
            const std::size_t z1 = std::min(kept[last].size(), z0 + per_chunk);
            std::vector<int> clist;
            std::vector<std::size_t> cbase;
            std::size_t npts = 0;
            int lc[3] = {0, 0, 0}, lo3[3] = {0, 0, 0}, hi3[3] = {1, 1, 1};
            for (int a = 0; a < n; ++a) hi3[a] = static_cast<int>(kept[a].size());
            lo3[last] = static_cast<int>(z0);
            hi3[last] = static_cast<int>(z1);
            // Cells grouped by colour (the tuple of the axis colours).
            std::vector<std::array<int, 4>> order;
            for (lc[2] = lo3[2]; lc[2] < hi3[2]; ++lc[2])
                for (lc[1] = lo3[1]; lc[1] < hi3[1]; ++lc[1])
                    for (lc[0] = lo3[0]; lc[0] < hi3[0]; ++lc[0]) {
                        const int col = colour[0][static_cast<std::size_t>(lc[0])] +
                                        ncolour[0] * (colour[1][static_cast<std::size_t>(lc[1])] +
                                                      ncolour[1] * colour[2][static_cast<std::size_t>(lc[2])]);
                        order.push_back({col, lc[0], lc[1], lc[2]});
                    }
            std::stable_sort(order.begin(), order.end(),
                             [](const std::array<int, 4>& x, const std::array<int, 4>& y) { return x[0] < y[0]; });
            std::vector<long> cstart;
            for (std::size_t i = 0; i < order.size(); ++i) {
                if (i == 0 || order[i][0] != order[i - 1][0]) cstart.push_back(static_cast<long>(i));
                lc[0] = order[i][1];
                lc[1] = order[i][2];
                lc[2] = order[i][3];
                std::size_t np_c = 1;
                for (int a = 0; a < n; ++a)
                    np_c *= static_cast<std::size_t>(cell_pieces(B[a], kept[a][static_cast<std::size_t>(lc[a])]).npieces * q);
                clist.insert(clist.end(), {lc[0], lc[1], lc[2]});
                cbase.push_back(npts);
                npts += np_c;
            }
            const std::size_t nc = cbase.size();
            xi.assign(npts * n, 0);
            wq.assign(npts, 1);
            pcell.assign(npts * n, 0);
            for (std::size_t c = 0; c < nc; ++c) {
                std::size_t ppa[3] = {1, 1, 1}, np_c = 1;
                for (int a = 0; a < n; ++a) {
                    cxs[a] = cell_pieces(B[a], kept[a][static_cast<std::size_t>(clist[3 * c + a])]);
                    ppa[a] = static_cast<std::size_t>(cxs[a].npieces * q);
                    np_c *= ppa[a];
                }
                for (std::size_t pt = 0; pt < np_c; ++pt) {
                    const std::size_t gp = cbase[c] + pt;
                    std::size_t r = pt;
                    for (int a = 0; a < n; ++a) {
                        const std::size_t ia = r % ppa[a];
                        r /= ppa[a];
                        const Piece& pc = cxs[a].pieces[ia / static_cast<std::size_t>(q)];
                        const int g = static_cast<int>(ia % static_cast<std::size_t>(q));
                        const Real len = pc.hi - pc.lo;
                        xi[gp * n + a] = wrap(G[a], pc.lo + gx[static_cast<std::size_t>(g)] * len);
                        wq[gp] *= gw[static_cast<std::size_t>(g)] * len;
                        pcell[gp * n + a] = pc.cell;
                    }
                }
            }
            compute_k(npts);
            Kokkos::View<Real*, MemSpace> Kd("declib::sf_k", nc * static_cast<std::size_t>(kstride));
            auto Kh = Kokkos::create_mirror_view(Kd);
            for (std::size_t c = 0; c < nc; ++c) {
                const std::size_t np_c = (c + 1 < nc ? cbase[c + 1] : npts) - cbase[c];
                for (std::size_t pt = 0; pt < np_c; ++pt) {
                    const Real* Kp = &K[(cbase[c] + pt) * static_cast<std::size_t>(ns * ns)];
                    for (int ia = 0; ia < ns; ++ia)
                        for (int ib = ia; ib < ns; ++ib)
                            Kh(c * static_cast<std::size_t>(kstride) + pt * static_cast<std::size_t>(npair) +
                               static_cast<std::size_t>(prm.pair[ia][ib])) = Kp[ia * ns + ib];
                }
            }
            Kokkos::deep_copy(Kd, Kh);
            Kokkos::View<int*, MemSpace> cd("declib::sf_cells", clist.size());
            auto ch = Kokkos::create_mirror_view(cd);
            for (std::size_t i = 0; i < clist.size(); ++i) ch(i) = clist[i];
            Kokkos::deep_copy(cd, ch);
            cstart.push_back(static_cast<long>(order.size()));
            for (std::size_t g = 0; g + 1 < cstart.size(); ++g)
                sf_accumulate(prm, ax[0], ax[1], ax[2], cd, cstart[g], cstart[g + 1], Kd, kstride, accv);
        }
        Kokkos::deep_copy(acch, accv);
    }

    // Matrix-free: the tables, metric factors and colouring of the cells
    // this rank owns (dual cells by their primal vertex).
    if (kernel) {
        if (p > 5) throw Error("galerkin_star: the sum-factorization kernel handles orders up to 6");
        GalerkinMassKernel& km = *kernel;
        km = GalerkinMassKernel{};
        km.n = n;
        km.p = p;
        km.ns = ns;
        km.ncomp = ncomp;
        km.xl = xl;
        km.yl = stag::detail::local_layout(ydm);
        const auto ys = stag::detail::slots_of(ydm, n);
        int npair = 0;
        for (int ia = 0; ia < ns; ++ia) {
            const unsigned A = strata[static_cast<std::size_t>(ia)];
            km.strata[ia] = A;
            km.sign[ia] = row_signs ? complement_sign(A, n) : 1;
            const int si = stag::detail::stratum_index(stratum_of(A), n);
            for (int c = 0; c < ncomp; ++c) {
                km.xslot[ia][c] = xs.s[si][c];
                km.yslot[ia][c] = ys.s[si][c];
            }
            for (int ib = ia; ib < ns; ++ib) km.pair[ia][ib] = km.pair[ib][ia] = npair++;
        }
        km.npair = npair;
        std::vector<int> own[3], colour[3];
        int ncolour[3] = {1, 1, 1};
        for (int a = 0; a < 3; ++a) {
            SfAxis& X = km.ax[a];
            if (a >= n) {
                own[a] = {0};
                colour[a] = {0};
                X.npt = Kokkos::View<int*, MemSpace>("declib::sf_npt", 1);
                X.tab = Kokkos::View<Real*, MemSpace>("declib::sf_tab", 2);
                X.raw = Kokkos::View<int*, MemSpace>("declib::sf_raw", 2);
                X.rowc = Kokkos::View<int*, MemSpace>("declib::sf_rowc", 2);
                X.dof = Kokkos::View<int*, MemSpace>("declib::sf_dof", 2);
                Kokkos::deep_copy(X.npt, 1);
                Kokkos::deep_copy(X.tab, Real(1));
                Kokkos::deep_copy(X.dof, 1);
                continue;
            }
            const AxisBasis& b = B[a];
            const int lo = static_cast<int>(c0[a]), hi = static_cast<int>(c0[a] + cm[a]);
            for (int sa = lo; sa < hi; ++sa) own[a].push_back(sa);
            if (!primal && !b.periodic && hi == b.N) own[a].push_back(b.N);
            // Raw indices (local element index) of the dof functions, checked
            // against the ghost layers of both layouts.
            auto dof_of = [&](int sa, int kind, int l) {
                const int t = b.stencil_start(sa) + l;
                return kind || !(natural && b.extended(t));
            };
            const auto& yl = km.yl;
            std::vector<std::vector<long>> rows(own[a].size());
            for (std::size_t c = 0; c < own[a].size(); ++c)
                for (int kind = 0; kind < 2; ++kind)
                    for (int l = 0; l < (kind ? p : p + 1); ++l) {
                        if (!dof_of(own[a][c], kind, l)) continue;
                        const int r = raw_index(a, b.stencil_start(own[a][c]) + l, kind != 0);
                        if (r < xl.g0[a] || r >= xl.g0[a] + xl.gn[a] || r < yl.g0[a] || r >= yl.g0[a] + yl.gn[a])
                            throw TypeError("HodgeStar: the matrix-free Galerkin star of order " + std::to_string(p + 1) +
                                            " needs a topology stencil width of at least " + std::to_string(p + 2) +
                                            " (stag::Topology options stencil_width)");
                        rows[c].push_back(2L * r + kind);
                    }
            colour[a].assign(own[a].size(), 0);
            for (std::size_t c = 0; c < own[a].size(); ++c) {
                std::vector<char> used(own[a].size() + 1, 0);
                for (std::size_t e = 0; e < c; ++e) {
                    bool clash = false;
                    for (long r : rows[c])
                        if (std::find(rows[e].begin(), rows[e].end(), r) != rows[e].end()) clash = true;
                    if (clash) used[static_cast<std::size_t>(colour[a][e])] = 1;
                }
                int col = 0;
                while (used[static_cast<std::size_t>(col)]) ++col;
                colour[a][c] = col;
                ncolour[a] = std::max(ncolour[a], col + 1);
            }
            const int nc = static_cast<int>(own[a].size());
            X.p1 = p + 1;
            X.pmax = 1;
            for (int sa : own[a]) X.pmax = std::max(X.pmax, cell_pieces(b, sa).npieces * q);
            const std::size_t nfun = static_cast<std::size_t>(std::max(nc, 1)) * 2 * static_cast<std::size_t>(p + 1);
            X.npt = Kokkos::View<int*, MemSpace>("declib::sf_npt", static_cast<std::size_t>(std::max(nc, 1)));
            X.tab = Kokkos::View<Real*, MemSpace>("declib::sf_tab", nfun * static_cast<std::size_t>(X.pmax));
            X.raw = Kokkos::View<int*, MemSpace>("declib::sf_raw", nfun);
            X.rowc = Kokkos::View<int*, MemSpace>("declib::sf_rowc", nfun);
            X.dof = Kokkos::View<int*, MemSpace>("declib::sf_dof", nfun);
            auto hnpt = Kokkos::create_mirror_view(X.npt);
            auto htab = Kokkos::create_mirror_view(X.tab);
            auto hraw = Kokkos::create_mirror_view(X.raw);
            auto hdof = Kokkos::create_mirror_view(X.dof);
            Kokkos::deep_copy(htab, Real(0));
            for (int c = 0; c < nc; ++c) {
                const int sa = own[a][static_cast<std::size_t>(c)];
                const CellAxis cx = cell_pieces(b, sa);
                hnpt(c) = cx.npieces * q;
                for (int pt = 0; pt < cx.npieces * q; ++pt) {
                    const Piece& pc = cx.pieces[pt / q];
                    b.eval(sa, pc.lo + gx[static_cast<std::size_t>(pt % q)] * (pc.hi - pc.lo), phi.data(), edge.data());
                    for (int l = 0; l <= p; ++l) {
                        htab(((c * 2 + 0) * X.pmax + pt) * X.p1 + l) = phi[static_cast<std::size_t>(l)];
                        if (l < p) htab(((c * 2 + 1) * X.pmax + pt) * X.p1 + l) = edge[static_cast<std::size_t>(l)];
                    }
                }
                for (int kind = 0; kind < 2; ++kind)
                    for (int l = 0; l <= p; ++l) {
                        const int i = (c * 2 + kind) * X.p1 + l;
                        hraw(i) = 0;
                        hdof(i) = 0;
                        if (kind && l == p) continue;
                        hraw(i) = raw_index(a, b.stencil_start(sa) + l, kind != 0);
                        hdof(i) = dof_of(sa, kind, l) ? 1 : 0;
                    }
            }
            Kokkos::deep_copy(X.npt, hnpt);
            Kokkos::deep_copy(X.tab, htab);
            Kokkos::deep_copy(X.raw, hraw);
            Kokkos::deep_copy(X.dof, hdof);
            Kokkos::deep_copy(X.rowc, -1);
            if (primal) {
                // A primal cell is one piece, with its q Gauss points.
                X.hat = Kokkos::View<Real*, MemSpace>("declib::sf_hat", static_cast<std::size_t>(std::max(nc, 1) * X.pmax * 2));
                X.end = Kokkos::View<int*, MemSpace>("declib::sf_end", static_cast<std::size_t>(std::max(nc, 1) * 2));
                auto hhat = Kokkos::create_mirror_view(X.hat);
                auto hend = Kokkos::create_mirror_view(X.end);
                for (int c = 0; c < nc; ++c) {
                    for (int pt = 0; pt < q; ++pt) {
                        hhat((c * X.pmax + pt) * 2) = 1 - gx[static_cast<std::size_t>(pt)];
                        hhat((c * X.pmax + pt) * 2 + 1) = gx[static_cast<std::size_t>(pt)];
                    }
                    hend(c * 2) = own[a][static_cast<std::size_t>(c)];
                    hend(c * 2 + 1) = own[a][static_cast<std::size_t>(c)] + 1;
                }
                Kokkos::deep_copy(X.hat, hhat);
                Kokkos::deep_copy(X.end, hend);
            }
        }
        std::size_t ppc = 1;
        for (int a = 0; a < 3; ++a) {
            km.pmax[a] = km.ax[a].pmax;
            ppc *= static_cast<std::size_t>(km.ax[a].pmax);
        }
        km.kstride = static_cast<long>(ppc) * npair;
        // Cells grouped by colour.
        std::vector<std::array<int, 4>> order;
        int lc[3] = {0, 0, 0};
        for (lc[2] = 0; lc[2] < static_cast<int>(own[2].size()); ++lc[2])
            for (lc[1] = 0; lc[1] < static_cast<int>(own[1].size()); ++lc[1])
                for (lc[0] = 0; lc[0] < static_cast<int>(own[0].size()); ++lc[0])
                    order.push_back({colour[0][static_cast<std::size_t>(lc[0])] +
                                         ncolour[0] * (colour[1][static_cast<std::size_t>(lc[1])] +
                                                       ncolour[1] * colour[2][static_cast<std::size_t>(lc[2])]),
                                     lc[0], lc[1], lc[2]});
        std::stable_sort(order.begin(), order.end(),
                         [](const std::array<int, 4>& u, const std::array<int, 4>& v) { return u[0] < v[0]; });
        const std::size_t ncell = order.size();
        km.cells = Kokkos::View<int*, MemSpace>("declib::sf_cells", 3 * ncell);
        auto ch = Kokkos::create_mirror_view(km.cells);
        for (std::size_t i = 0; i < ncell; ++i) {
            if (i == 0 || order[i][0] != order[i - 1][0]) km.cstart.push_back(static_cast<long>(i));
            for (int a = 0; a < 3; ++a) ch(3 * i + a) = order[i][static_cast<std::size_t>(a + 1)];
        }
        km.cstart.push_back(static_cast<long>(ncell));
        Kokkos::deep_copy(km.cells, ch);
        // Metric factors, in chunks of about 2^16 points.
        km.K = Kokkos::View<Real*, MemSpace>("declib::sf_k", std::max<std::size_t>(1, ncell) * ppc * npair);
        auto Kh = Kokkos::create_mirror_view(km.K);
        CellAxis cxs[3];
        for (std::size_t c0i = 0; c0i < ncell;) {
            std::vector<std::size_t> cbase;
            std::size_t npts = 0, c1i = c0i;
            for (; c1i < ncell && npts < (std::size_t{1} << 16); ++c1i) {
                std::size_t np_c = 1;
                for (int a = 0; a < n; ++a)
                    np_c *= static_cast<std::size_t>(
                        cell_pieces(B[a], own[a][static_cast<std::size_t>(order[c1i][static_cast<std::size_t>(a + 1)])])
                            .npieces *
                        q);
                cbase.push_back(npts);
                npts += np_c;
            }
            xi.assign(npts * n, 0);
            wq.assign(npts, 1);
            pcell.assign(npts * n, 0);
            for (std::size_t c = c0i; c < c1i; ++c) {
                std::size_t ppa[3] = {1, 1, 1}, np_c = 1;
                for (int a = 0; a < n; ++a) {
                    cxs[a] = cell_pieces(B[a], own[a][static_cast<std::size_t>(order[c][static_cast<std::size_t>(a + 1)])]);
                    ppa[a] = static_cast<std::size_t>(cxs[a].npieces * q);
                    np_c *= ppa[a];
                }
                for (std::size_t pt = 0; pt < np_c; ++pt) {
                    const std::size_t gp = cbase[c - c0i] + pt;
                    std::size_t r = pt;
                    for (int a = 0; a < n; ++a) {
                        const std::size_t ia = r % ppa[a];
                        r /= ppa[a];
                        const Piece& pc = cxs[a].pieces[ia / static_cast<std::size_t>(q)];
                        const int g = static_cast<int>(ia % static_cast<std::size_t>(q));
                        const Real len = pc.hi - pc.lo;
                        xi[gp * n + a] = wrap(G[a], pc.lo + gx[static_cast<std::size_t>(g)] * len);
                        wq[gp] *= gw[static_cast<std::size_t>(g)] * len;
                        pcell[gp * n + a] = pc.cell;
                    }
                }
            }
            compute_k(npts);
            for (std::size_t c = c0i; c < c1i; ++c) {
                const std::size_t b0 = cbase[c - c0i];
                const std::size_t np_c = (c + 1 < c1i ? cbase[c + 1 - c0i] : npts) - b0;
                for (std::size_t pt = 0; pt < np_c; ++pt)
                    for (int ia = 0; ia < ns; ++ia)
                        for (int ib = ia; ib < ns; ++ib)
                            Kh(c * static_cast<std::size_t>(km.kstride) + pt * static_cast<std::size_t>(npair) +
                               static_cast<std::size_t>(km.pair[ia][ib])) =
                                K[(b0 + pt) * static_cast<std::size_t>(ns * ns) + static_cast<std::size_t>(ia * ns + ib)];
            }
            c0i = c1i;
        }
        Kokkos::deep_copy(km.K, Kh);
    }

    int s[3];
    for (int c2 : cells[2])
        for (int c1 : cells[1])
            for (int c0i : cells[0]) {
                s[0] = c0i;
                s[1] = c1;
                s[2] = c2;
                int st[3] = {0, 0, 0};
                for (int a = 0; a < n; ++a) st[a] = B[a].stencil_start(s[a]);

                // Rows and columns of the active functions.
                targets.clear();
                bool any = false;
                for (int f = 0; f < nf; ++f) {
                    toff[f] = static_cast<int>(targets.size());
                    const LocalFunction& lf = funcs[f];
                    int idx[3] = {0, 0, 0};
                    unsigned ext = 0;
                    for (int a = 0; a < n; ++a) {
                        const int t = st[a] + lf.loc[a];
                        const bool edge_a = (lf.axes >> a) & 1u;
                        idx[a] = edge_a ? B[a].edge_storage(t) : B[a].node_storage(t);
                        if (!edge_a && B[a].extended(t)) ext |= 1u << a;
                    }
                    const int si = stag::detail::stratum_index(stratum_of(lf.axes), n);
                    if (ext != 0 && !natural) {
                        // Merge: the wall node's function joins that of the
                        // next node in (constant extension to the wall), as
                        // a row and as a column.
                        for (int a = 0; a < n; ++a)
                            if ((ext >> a) & 1u) idx[a] = std::clamp(idx[a], 0, B[a].N - 1);
                        ext = 0;
                    }
                    fdof[f] = ext == 0;
                    frow[f] = 0;
                    if (ext == 0) {
                        frow[f] = in_box(yowned[si], idx);
                        any = any || frow[f];
                        targets.push_back({{idx[0], idx[1], idx[2]}, 1, false});
                        continue;
                    }
                    // A wall node: the first wall axis keeps its extended
                    // cell, the others extrapolate along the face.
                    const int a0 = std::countr_zero(ext);
                    std::vector<Target> list{{{idx[0], idx[1], idx[2]}, 1, true}};
                    for (int a = a0 + 1; a < n; ++a) {
                        if (!((ext >> a) & 1u)) continue;
                        const int first = B[a].wall_extrapolation(st[a] + lf.loc[a], wex.data());
                        std::vector<Target> next;
                        for (const Target& tg : list)
                            for (int l = 0; l <= p; ++l) {
                                Target t2 = tg;
                                t2.idx[a] = B[a].node_storage(first + l);
                                t2.w *= wex[l];
                                next.push_back(t2);
                            }
                        list.swap(next);
                    }
                    const auto& xb = xowned[si];
                    for (const Target& tg : list) {
                        // Is the boundary cell in this rank's ghost layer?
                        bool mine = tg.idx[a0] < 0 ? xb.lo[a0] == 0 : xb.hi[a0] == B[a0].N;
                        for (int a = 0; a < n && mine; ++a)
                            if (a != a0) mine = tg.idx[a] >= xb.lo[a] && tg.idx[a] < xb.hi[a];
                        if (!mine) continue;
                        targets.push_back(tg);
                        any = true;
                    }
                }
                toff[nf] = static_cast<int>(targets.size());
                if (!any) continue;
                // The dof part is already in the accumulators (tensor-product
                // rows or the sum-factorization kernel); only cells with
                // natural-data columns remain.
                if (std::all_of(fdof.begin(), fdof.end(), [](char c) { return c != 0; })) continue;

                CellAxis ax[3];
                for (int a = 0; a < n; ++a) ax[a] = cell_axis(a, s[a]);
                if (separable) {
                    // 1D cell matrices along each axis, over the pieces of the cell.
                    std::fill(m1d.begin(), m1d.end(), Real(0));
                    for (int a = 0; a < n; ++a)
                        for (int ip = 0; ip < ax[a].npieces; ++ip) {
                            const Piece& pc = ax[a].pieces[ip];
                            const Real len = pc.hi - pc.lo;
                            Real* ph = &phi[static_cast<std::size_t>(a * (p + 1))];
                            Real* ed = &edge[static_cast<std::size_t>(a * (p + 1))];
                            for (int g = 0; g < q; ++g) {
                                const Real z = pc.lo + gx[g] * len, w = gw[g] * len;
                                B[a].eval(s[a], z, ph, ed);
                                for (int re = 0; re < 2; ++re)
                                    for (int ce = 0; ce < 2; ++ce)
                                        for (int l = 0; l < (re ? p : p + 1); ++l)
                                            for (int m = 0; m < (ce ? p : p + 1); ++m)
                                                m1(a, re, ce, l, m) += w * (re ? ed[l] : ph[l]) * (ce ? ed[m] : ph[m]);
                            }
                        }
                    for (int f = 0; f < nf; ++f)
                        for (int g = 0; g < nf; ++g) {
                            Real v = 0;
                            if (fstratum[f] == fstratum[g]) {
                                v = 1;
                                for (int a = 0; a < n; ++a)
                                    v *= m1(a, (funcs[f].axes >> a) & 1u, (funcs[g].axes >> a) & 1u, funcs[f].loc[a],
                                            funcs[g].loc[a]);
                            }
                            M[static_cast<std::size_t>(f) * nf + g] = v;
                        }
                } else {
                    // Quadrature points of the source cell.
                    std::size_t npts = 1, ppa[3] = {1, 1, 1};
                    for (int a = 0; a < n; ++a) {
                        ppa[a] = static_cast<std::size_t>(ax[a].npieces * q);
                        npts *= ppa[a];
                    }
                    xi.assign(npts * n, 0);
                    wq.assign(npts, 1);
                    pcell.assign(npts * n, 0);
                    // Basis values along each axis at its points: [axis][kind][point][l].
                    for (int a = 0; a < n; ++a) {
                        auto& ta = tab[static_cast<std::size_t>(a)];
                        ta.assign(2 * ppa[a] * static_cast<std::size_t>(p + 1), 0);
                        for (std::size_t ia = 0; ia < ppa[a]; ++ia) {
                            const Piece& pc = ax[a].pieces[ia / static_cast<std::size_t>(q)];
                            const Real z = pc.lo + gx[ia % static_cast<std::size_t>(q)] * (pc.hi - pc.lo);
                            B[a].eval(s[a], z, &ta[ia * static_cast<std::size_t>(p + 1)],
                                      &ta[(ppa[a] + ia) * static_cast<std::size_t>(p + 1)]);
                        }
                    }
                    for (std::size_t pt = 0; pt < npts; ++pt) {
                        std::size_t r = pt;
                        for (int a = 0; a < n; ++a) {
                            const std::size_t ia = r % ppa[a];
                            r /= ppa[a];
                            const Piece& pc = ax[a].pieces[ia / static_cast<std::size_t>(q)];
                            const int g = static_cast<int>(ia % static_cast<std::size_t>(q));
                            const Real len = pc.hi - pc.lo;
                            const Real z = pc.lo + gx[g] * len;
                            xi[pt * n + a] = wrap(G[a], z);
                            wq[pt] *= gw[g] * len;
                            pcell[pt * n + a] = pc.cell;
                        }
                    }

                    std::fill(M.begin(), M.end(), Real(0));
                    compute_k(npts);
                    // Sum factorization per pair of strata: contract the points
                    // axis by axis, M_fg = sum_pt K_AB(pt) prod_a psi_f,a psi_g,a.
                    for (int ia = 0; ia < ns; ++ia)
                        for (int ib = ia; ib < ns; ++ib)
                            sum_factorize(ia, ib, ppa);
                    for (int f = 0; f < nf; ++f)
                        for (int g = 0; g < f; ++g)
                            M[static_cast<std::size_t>(f) * nf + g] = M[static_cast<std::size_t>(g) * nf + f];
                }

                // Rows of the dofs: owned rows with dof columns go to the
                // accumulators; every row with the boundary cells in this
                // rank's ghost layers gets their columns.
                for (int f = 0; f < nf; ++f) {
                    if (!fdof[f]) continue;
                    const Target& rt = targets[static_cast<std::size_t>(toff[f])];
                    const unsigned rT = stratum_of(funcs[f].axes);
                    for (int g = 0; g < nf; ++g) {
                        const Real v = fsign[f] * M[static_cast<std::size_t>(f) * nf + g];
                        if (v == 0) continue;
                        if (fdof[g]) continue;
                        const unsigned cT = stratum_of(funcs[g].axes);
                        const int cs = stag::detail::stratum_index(cT, n);
                        for (int e = toff[g]; e < toff[g + 1]; ++e) {
                            const Target& tg = targets[static_cast<std::size_t>(e)];
                            for (int c = 0; c < ncomp; ++c) {
                                bnd.rows.push_back(yg(rT, rt.idx[0], rt.idx[1], rt.idx[2], c));
                                bnd.cols.push_back(xl.index(tg.idx[0], tg.idx[1], tg.idx[2], xs.s[cs][c]));
                                bnd.vals.push_back(v * tg.w);
                            }
                        }
                    }
                }
            }

    // One COO entry per nonzero of the accumulators (per component): count
    // per row point, then fill, both in parallel on the host.
    if (!kernel) {
        using HostRange = Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>;
        struct Seg {
            int fi, gi;
            long first, rows; // first row point of the segment in the global count
        };
        std::vector<Seg> segs;
        long nrows = 0;
        for (int fi = 0; fi < ns; ++fi)
            for (int gi = 0; gi < ns; ++gi) {
                const Block& bl = acc[static_cast<std::size_t>(fi * ns + gi)];
                const long rows = static_cast<long>(bl.ext[0]) * (n > 1 ? bl.ext[1] : 1) * (n > 2 ? bl.ext[2] : 1);
                segs.push_back({fi, gi, nrows, rows});
                nrows += rows;
            }
        auto seg_of = [&](long r) {
            std::size_t k = 0;
            while (k + 1 < segs.size() && segs[k + 1].first <= r) ++k;
            return k;
        };
        std::vector<long> start(static_cast<std::size_t>(nrows) + 1, 0);
        Kokkos::parallel_for("declib::galerkin_coo_count", HostRange(0, nrows), [&](long r) {
            const Seg& sg = segs[seg_of(r)];
            const Block& bl = acc[static_cast<std::size_t>(sg.fi * ns + sg.gi)];
            const Real* bv = &acch(bl.off + static_cast<std::size_t>(r - sg.first) * bl.size);
            long c = 0;
            for (std::size_t o = 0; o < bl.size; ++o) c += bv[o] != 0;
            start[static_cast<std::size_t>(r) + 1] = c * ncomp;
        });
        for (long r = 0; r < nrows; ++r) start[static_cast<std::size_t>(r) + 1] += start[static_cast<std::size_t>(r)];
        const std::size_t base = ri.size(), total = static_cast<std::size_t>(start.back());
        ri.resize(base + total);
        ci.resize(base + total);
        vals.resize(base + total);
        Kokkos::parallel_for("declib::galerkin_coo_fill", HostRange(0, nrows), [&](long rr) {
            const Seg& sg = segs[seg_of(rr)];
            const Block& bl = acc[static_cast<std::size_t>(sg.fi * ns + sg.gi)];
            const unsigned rT = stratum_of(strata[static_cast<std::size_t>(sg.fi)]);
            const unsigned cT = stratum_of(strata[static_cast<std::size_t>(sg.gi)]);
            const auto& box = yowned[stag::detail::stratum_index(rT, n)];
            const long pos = rr - sg.first;
            int r[3] = {box.lo[0], box.lo[1], box.lo[2]};
            {
                long t = pos;
                for (int a = 0; a < n; ++a) {
                    r[a] += static_cast<int>(t % bl.ext[a]);
                    t /= bl.ext[a];
                }
            }
            const Real* bv = &acch(bl.off + static_cast<std::size_t>(pos) * bl.size);
            std::size_t e = base + static_cast<std::size_t>(start[static_cast<std::size_t>(rr)]);
            for (std::size_t o = 0; o < bl.size; ++o) {
                if (bv[o] == 0) continue;
                int col[3] = {0, 0, 0};
                std::size_t t = o;
                for (int a = 0; a < n; ++a) {
                    const int d = static_cast<int>(t % static_cast<std::size_t>(bl.w[a])) + bl.lo[a];
                    t /= static_cast<std::size_t>(bl.w[a]);
                    col[a] = r[a] + d;
                    if (B[a].periodic) col[a] = B[a].wrap(col[a]);
                }
                for (int c = 0; c < ncomp; ++c, ++e) {
                    ri[e] = yg(rT, r[0], r[1], r[2], c);
                    ci[e] = xg(cT, col[0], col[1], col[2], c);
                    vals[e] = bv[o];
                }
            }
        });
    }
    if (boundary) {
        int mine = bnd.vals.empty() ? 0 : 1, some = 0;
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
        if (MPI_Allreduce(&mine, &some, 1, MPI_INT, MPI_MAX, comm) != MPI_SUCCESS)
            throw Error("galerkin_star: MPI_Allreduce failed");
        bnd.any = some != 0;
        *boundary = std::move(bnd);
    }
    if (kernel) return nullptr;
    return assemble_coo_global(ydm, xdm, ri, ci, vals, type);
}

std::vector<Real> galerkin_axis_matrix(const stag::AxisGrid& g, bool dual, int p, int q, bool natural, bool edge,
                                       int& size)
{
    const AxisBasis b = AxisBasis::make(g, dual, p);
    // Dof storage range: nodes 0..N (primal, bounded), 0..N-1 (dual or
    // periodic); edges 0..M-1.
    size = edge ? b.M : (g.periodic || dual ? g.N : g.N + 1);
    std::vector<Real> a(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), 0);
    axis_mass_entries(b, q, natural, [&](int re, int ce, int row, int col, Real v) {
        if (re != edge || ce != edge) return;
        if (g.periodic) {
            row = b.wrap(row);
            col = b.wrap(col);
        }
        a[static_cast<std::size_t>(row) * static_cast<std::size_t>(size) + col] += v;
    });
    return a;
}

GalerkinProxy material_proxy(int degree, bool straight, int n, const Material* material)
{
    if (!material || !material->is_tensor()) return GalerkinProxy::None;
    // The pair's straight form has degree k (straight source) or n - k; the
    // reading names the degree whose proxy the tensor acts on.
    const int ds = straight ? degree : n - degree;
    const bool one = material->reading() == FieldKind::OneForm;
    if (ds != (one ? 1 : n - 1))
        throw TypeError("HodgeStar: a tensor read as " + std::string(one ? "a 1-form" : "an (n-1)-form") +
                        " does not apply to the star of " + std::to_string(degree) +
                        "-forms of this orientation; use a scalar coefficient");
    // A straight source is the form of the reading; a twisted source is its star.
    return straight == one ? GalerkinProxy::OneForm : GalerkinProxy::Flux;
}

} // namespace declib::detail
