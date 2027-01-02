// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/interior.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <bit>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/orientation.hpp"
#include "declib/stag/topology.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/polynomial_geometry.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "stag/small_matrix.hpp"
#include "stag/reference_grid.hpp"
#include "detail/petsc.hpp"
#include "stag/cell_field.hpp"
#include "stag/moments.hpp"
#include "forms/boundary_writer.hpp"
#include "stag/boundary.hpp"
#include "stag/stencil.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/program.hpp"

namespace declib::detail {

namespace {

using stag::detail::LocalLayout;

// A number of the lowering to statements (InteriorKernel::lower()): an
// expression of the scalar DAG of the program being built, so that the
// reconstructions below, written as arithmetic, write their statements.
// Constants fold as the kernels would compute them (the same double operations), and
// the identities that are exact in floating point (x + 0, x 0, 0 / x) drop the
// zero terms of the tables.
struct LNum {
    static thread_local ir::Program* prog;
    ir::Ref r = -1;
    LNum() : r(prog->constant(0)) {}
    LNum(Scalar c) : r(prog->constant(c)) {} // NOLINT: implicit, so that constants mix in
    static LNum of(ir::Ref x)
    {
        LNum n(0);
        n.r = x;
        return n;
    }
    [[nodiscard]] bool constant() const { return prog->node(r).op == ir::Op::Constant; }
    [[nodiscard]] Scalar value() const { return prog->node(r).value; }
    [[nodiscard]] bool is(Scalar c) const { return constant() && value() == c; }
    friend LNum operator+(const LNum& a, const LNum& b)
    {
        if (a.constant() && b.constant()) return LNum(a.value() + b.value());
        if (a.is(0)) return b;
        if (b.is(0)) return a;
        return of(prog->add(a.r, b.r));
    }
    friend LNum operator-(const LNum& a, const LNum& b)
    {
        if (a.constant() && b.constant()) return LNum(a.value() - b.value());
        if (b.is(0)) return a;
        if (a.is(0)) return of(prog->negate(b.r));
        return of(prog->subtract(a.r, b.r));
    }
    friend LNum operator*(const LNum& a, const LNum& b)
    {
        if (a.constant() && b.constant()) return LNum(a.value() * b.value());
        if (a.is(0) || b.is(0)) return LNum(0);
        return of(prog->multiply(a.r, b.r));
    }
    friend LNum operator/(const LNum& a, const LNum& b)
    {
        if (a.constant() && b.constant()) return LNum(a.value() / b.value());
        if (a.is(0)) return LNum(0);
        return of(prog->divide(a.r, b.r));
    }
    friend LNum operator-(const LNum& a) { return a.constant() ? LNum(-a.value()) : of(prog->negate(a.r)); }
    LNum& operator+=(const LNum& b) { return *this = *this + b; }
    LNum& operator-=(const LNum& b) { return *this = *this - b; }
    LNum& operator*=(const LNum& b) { return *this = *this * b; }
    LNum& operator/=(const LNum& b) { return *this = *this / b; }
};
thread_local ir::Program* LNum::prog = nullptr;

namespace ad {
inline LNum abs(const LNum& x)
{
    return x.constant() ? LNum(Kokkos::abs(x.value())) : LNum::of(LNum::prog->function(PointwiseFunction::Abs, x.r));
}
inline LNum min(const LNum& a, const LNum& b)
{
    if (a.constant() && b.constant()) return b.value() < a.value() ? b : a;
    return LNum::of(LNum::prog->binary(PointwiseBinary::Min, a.r, b.r));
}
inline LNum max(const LNum& a, const LNum& b)
{
    if (a.constant() && b.constant()) return b.value() > a.value() ? b : a;
    return LNum::of(LNum::prog->binary(PointwiseBinary::Max, a.r, b.r));
}
inline LNum pow(const LNum& x, Real e)
{
    return x.constant() ? LNum(Kokkos::pow(x.value(), Scalar(e))) : LNum::of(LNum::prog->power(x.r, Scalar(e)));
}
inline LNum exp(const LNum& x)
{
    return x.constant() ? LNum(Kokkos::exp(x.value())) : LNum::of(LNum::prog->function(PointwiseFunction::Exp, x.r));
}
inline LNum tanh(const LNum& x)
{
    return x.constant() ? LNum(Kokkos::tanh(x.value()))
                        : LNum::of(LNum::prog->function(PointwiseFunction::Tanh, x.r));
}
// x >= 0 ? a : b, only the branch taken evaluated.
inline LNum select(const LNum& x, const LNum& a, const LNum& b)
{
    if (x.constant()) return x.value() >= 0 ? a : b;
    return LNum::of(LNum::prog->select(x.r, a.r, b.r));
}
inline LNum below(const LNum& x, const LNum& lim, const LNum& yes, const LNum& no) { return select(x - lim, no, yes); }
template <class F>
inline LNum positive(const LNum& x, F&& f, const LNum& no)
{
    return select(-x, no, f());
}
inline bool is_zero(const LNum& x) { return x.is(0); }
} // namespace ad

// What a reconstruction knows of the slots of one target cell, component and direction besides the densities.
struct IxCellMeta {
    int aidx[ix_slots] = {};     // local indices into alpha (-1: outside the ghosted box)
    Scalar ainv[ix_slots] = {};  // 1 / |T + b|
    unsigned valid = 0;          // bit m: slot m is a full cell inside the domain
    unsigned ext = 0;            // bit m: slot m holds exterior data (outside the domain, or a cut cell)
    unsigned bare = 0;           // bit m: slot m lies outside and has no exterior values (order 7 and more)
    // Next to the boundary of an axis b with uniform dual cells: the extent
    // along b of the cell behind each slot and the position of the face, for
    // reconstructions from the actual cell widths.
    int irregular = 0;
    Real lo[ix_slots] = {}, hi[ix_slots] = {};
    Real xf = 0;
    Real h = 0;      // width of the uniform cells along b
    int inward = 1;  // +1 if the domain lies to the right of the face (next to the low boundary), else -1
    int tab = -1;    // entry of the face in the reconstruction tables (IxGrid::rt), when irregular
    int axis = 0;    // the axis b of the reconstruction
};
// The densities alpha / |T + b| of the slots; with IndicatorSpace::Physical also the ratios
// |T + b|_ref / |T + b|_phys that the indicators read.
struct IxCell : IxCellMeta {
    LNum v[ix_slots] = {};
    bool physical = false;
    LNum ratio[ix_slots];
};

// Floor of the WENO epsilon, for densities that do not change along b (scale
// zero). Second derivatives of the weights multiply up to five powers of its
// reciprocal before the zero they belong to: with 1e-100 those overflowed and
// gave NaN derivatives where a density is constant.
constexpr Scalar eps_floor = 1e-60;

// Where index i along axis a lies: inside the domain, on a cut (half) dual
// cell, or beyond the boundary. `along` says whether a is in the storage
// mask of the cells.
enum IxClass : int { IxInside = 0, IxHalf = 1, IxBeyond = 2 };

int classify(const IxGrid& g, int a, int i, bool along, bool dual)
{
    if (a >= g.n || g.periodic[a]) return IxInside;
    const int N = g.N[a];
    if (along) return (i >= 0 && i <= N - 1) ? IxInside : IxBeyond;
    if (i < 0 || i > N) return IxBeyond;
    return (dual && (i == 0 || i == N)) ? IxHalf : IxInside;
}

bool in_box(const LocalLayout& l, const int* idx)
{
    for (int a = 0; a < 3; ++a)
        if (idx[a] < l.g0[a] || idx[a] >= l.g0[a] + l.gn[a]) return false;
    return true;
}

// True if index i along axis a is a full cell of its kind inside the domain.
// `along` says whether a is in the storage mask of the cells.
bool full_index(const IxGrid& g, int a, int i, bool along, bool dual)
{
    if (a >= g.n || g.periodic[a]) return true;
    const int N = g.N[a];
    if (along) return i >= 0 && i <= N - 1;
    return dual ? (i >= 1 && i <= N - 1) : (i >= 0 && i <= N);
}

// The stencil of the interpolation of u^b along axis a for the target index i: cnt
// points from i + lo with weights w. The uniform one of the highest order
// index up to `top` whose points are usable (inside the ghosted box, and
// without exterior values full cells inside the domain), or next to the
// boundary of an irregular axis (uniform dual cells, shifted layouts) one of
// 2, 4 or 6 points (the highest order whose points are usable, centred on
// the target if it can be, else shifted inward) with weights from the
// positions of the points.
void velocity_axis(const IxGrid& g, const IxDir& d, int a, int i, bool ext, int top, int& slo, int& scnt, Scalar* wa)
{
    const IxAxis& s = d.vel[a];
    const bool src_dual = d.x_dual != 0, src_along = ((d.x_mask >> a) & 1u) != 0;
    auto usable = [&](int j) {
        return j >= g.xl.g0[a] && j < g.xl.g0[a] + g.xl.gn[a] && (ext || full_index(g, a, j, src_along, src_dual));
    };
    int ord = 0;
    if (a < g.n)
        for (int o = top; o > 0; --o) {
            bool ok = true;
            for (int q = 0; q < s.cnt[o] && ok; ++q) ok = usable(i + s.lo[o] + q);
            if (ok) {
                ord = o;
                break;
            }
        }
    slo = s.lo[ord];
    scnt = s.cnt[ord];
    for (int q = 0; q < scnt; ++q) wa[q] = s.w[ord][q];
    if (a >= g.n || !g.ax[a].irregular()) return;
    const int N = g.N[a];
    const int margin = g.ax[a].dual_uniform() ? 4 : 6;
    if (i > margin && i < N - margin) return;
    const stag::AxisGrid& G = g.ax[a];
    const bool src_ext = src_dual ? !src_along : src_along;
    Real tlo, thi;
    stag::detail::cell_extent(G, i, ((d.t_span >> a) & 1u) != 0, d.t_dual != 0, false, tlo, thi);
    const Real tc = Real(0.5) * (tlo + thi);
    const int inward = 2 * i < N ? 1 : -1;
    for (int o = top; o >= 0; --o) {
        const int cnt = 2 * (o + 1);
        Real lo0, hi0;
        stag::detail::cell_extent(G, i, src_ext, src_dual, true, lo0, hi0);
        const int base = -cnt / 2 + (Real(0.5) * (lo0 + hi0) <= tc ? 1 : 0);
        for (int sh = 0; sh <= cnt; ++sh) {
            const int l = base + inward * sh;
            bool ok = true;
            for (int q = 0; q < cnt && ok; ++q) ok = usable(i + l + q);
            if (!ok) continue;
            Real lo[ix_vel_pts], hi[ix_vel_pts], w[ix_vel_pts];
            for (int q = 0; q < cnt; ++q) stag::detail::cell_extent(G, i + l + q, src_ext, src_dual, true, lo[q], hi[q]);
            if (!stag::detail::moment_weights(cnt, lo, hi, tlo, thi, 0, w)) continue;
            slo = l;
            scnt = cnt;
            for (int q = 0; q < cnt; ++q) wa[q] = w[q];
            return;
        }
    }
}

// The density of the part inside the domain of a dual cell cut by the
// boundary at index j (0 or N) along axis a, a quarter cell from the whole
// cell's centre, interpolated between the whole cell (win) and the next cell
// inward (wnext): (3/4, 1/4) with uniform primal cells, from the positions of
// the cells on irregular axes.
void cut_weights(const stag::AxisGrid& G, int j, Scalar& win, Scalar& wnext)
{
    if (!G.irregular()) {
        win = Scalar(0.75);
        wnext = Scalar(0.25);
        return;
    }
    Real wl, wh, il, ih, nl, nh;
    stag::detail::cell_extent(G, j, true, true, true, wl, wh);
    stag::detail::cell_extent(G, j, true, true, false, il, ih);
    stag::detail::cell_extent(G, j == 0 ? 1 : j - 1, true, true, true, nl, nh);
    const Real cw = Real(0.5) * (wl + wh), ci = Real(0.5) * (il + ih), cn = Real(0.5) * (nl + nh);
    wnext = (ci - cw) / (cn - cw);
    win = Scalar(1) - wnext;
}

// The density at the centre of a whole dual cell cut by the boundary at
// index j along b, interpolated between its inner part (win) and the next
// cell out (wout): (4/5, 1/5) with uniform primal cells.
void corner_weights(const stag::AxisGrid& G, int j, Scalar& win, Scalar& wout)
{
    if (!G.irregular()) {
        win = Scalar(0.8);
        wout = Scalar(0.2);
        return;
    }
    Real wl, wh, il, ih, ol, oh;
    stag::detail::cell_extent(G, j, true, true, true, wl, wh);
    stag::detail::cell_extent(G, j, true, true, false, il, ih);
    stag::detail::cell_extent(G, j == 0 ? -1 : j + 1, true, true, true, ol, oh);
    const Real cw = Real(0.5) * (wl + wh), ci = Real(0.5) * (il + ih), co = Real(0.5) * (ol + oh);
    wout = (ci - cw) / (ci - co);
    win = Scalar(1) - wout;
}

// Stored measure of the cell at jdx over its whole measure: 2^-r for a cell
// cut along r axes (the measure field halves the same planes beyond the
// boundary).
Scalar whole_factor(const IxGrid& g, const IxDir& d, const int* jdx)
{
    Scalar whole = 1;
    for (int a = 0; a < g.n; ++a)
        if (classify(g, a, jdx[a], ((d.a_mask >> a) & 1u) != 0, d.alpha_dual != 0) == IxHalf) whole /= 2;
    return whole;
}

// Density of the part inside the domain of the cell at jdx, beyond the
// boundary along b, from the exterior values AE, which are integrals over
// whole cells. Along each other axis where the cell is cut, the faces read
// it on their part inside the domain, a quarter cell from its centre: the
// densities of the whole cells are interpolated there, (3/4, 1/4) with the
// next cell inward.
// The terms of clipped_exterior(): calls f(idx, w) for each exterior value AE[idx] it reads, with w its weight
// times `scale`, so that the density is sum w AE[idx].
template <class F>
void clipped_exterior_terms(const IxGrid& g, const IxDir& d, const int* jdx, int c, const Scalar* ma, Scalar scale,
                            F&& f)
{
    int cut[3] = {0, 0, 0}, step[3] = {0, 0, 0}, nc = 0;
    Scalar win[3] = {1, 1, 1}, wnext[3] = {0, 0, 0};
    for (int a = 0; a < g.n; ++a)
        if (a != d.b && classify(g, a, jdx[a], ((d.a_mask >> a) & 1u) != 0, d.alpha_dual != 0) == IxHalf) {
            cut[nc] = a;
            step[nc] = jdx[a] == 0 ? 1 : -1;
            cut_weights(g.ax[a], jdx[a], win[nc], wnext[nc]);
            ++nc;
        }
    for (int q = 0; q < (1 << nc); ++q) {
        int kdx[3] = {jdx[0], jdx[1], jdx[2]};
        Scalar w = 1;
        for (int t = 0; t < nc; ++t) {
            if ((q >> t) & 1) {
                kdx[cut[t]] += step[t];
                w *= wnext[t];
            } else {
                w *= win[t];
            }
        }
        if (!in_box(g.al, kdx)) {
            for (int a = 0; a < 3; ++a) kdx[a] = jdx[a];
        }
        const int idx = g.al.index(kdx[0], kdx[1], kdx[2], d.a_slot[c]);
        f(idx, scale * w * whole_factor(g, d, kdx) / ma[g.mal.index(kdx[0], kdx[1], kdx[2], d.ma_slot)]);
    }
}

// Densities of the cells T + b along b. Slots beyond the boundary hold the
// exterior values AE (zero without them) and count as exterior data; with
// AE a dual cell cut along b holds its inner part (alpha) plus its outer
// part (AE) over the whole cell and counts as exterior data too, without AE
// it holds the inner part over the half cell and is not a full cell. A cell
// cut only along other axes holds its inner part. Along the other axes the
// faces are cut where the cells are, so that slots beyond the boundary hold
// the density of their part inside along those axes (clipped_exterior), and
// a cell cut along b and along other axes holds the density interpolated
// along b between its inner part and the next cell out. aidx is -1 for
// slots that are not degrees of freedom.
// The entry of the reconstruction tables for the face whose left neighbour
// along axis b has index jL (see IxGrid::rt_lo), or -1.
int rt_index(const IxGrid& g, int b, int jL)
{
    for (int s = 0; s < 2; ++s)
        if (jL >= g.rt_lo[b][s] && jL < g.rt_lo[b][s] + g.rt_cnt[b][s]) return g.rt_off[b][s] + jL - g.rt_lo[b][s];
    return -1;
}

// The exterior values that slot m of density() reads (with them: AE set), for the cells T + b of the target at p:
// calls f(idx, w) for each, so that the slot's density is the part of the owned values plus sum w AE[idx]. It
// follows density() branch for branch (density() adds them with it).
template <class F>
void slot_exterior_terms(const IxGrid& g, const IxDir& d, int c, const int* p, int m, const Scalar* ma, F&& f)
{
    const stag::AxisGrid& G = g.ax[d.b];
    const bool dual_uniform = d.b < g.n && G.dual_uniform();
    const bool shift_out = dual_uniform && d.alpha_dual != 0;
    int jdx[3] = {p[0], p[1], p[2]};
    jdx[d.b] += d.left_off + m - ix_left;
    if (shift_out && (jdx[d.b] < 0 || jdx[d.b] > g.N[d.b])) {
        const int j = jdx[d.b], N = g.N[d.b];
        const bool outer = j == -1 || j == N + 1;
        jdx[d.b] += j < 0 ? 1 : -1;
        if (!in_box(g.al, jdx)) return;
        bool corner = false;
        for (int a = 0; a < g.n; ++a)
            if (a != d.b && classify(g, a, jdx[a], ((d.a_mask >> a) & 1u) != 0, true) == IxHalf) corner = true;
        if (!outer) {
            clipped_exterior_terms(g, d, jdx, c, ma, Scalar(1), f);
        } else if (!corner) {
            clipped_exterior_terms(g, d, jdx, c, ma, Scalar(2), f);
        } else {
            const int out = j < 0 ? -1 : 1;
            int cnt = 0;
            for (; cnt < 3; ++cnt) {
                int jq[3] = {jdx[0], jdx[1], jdx[2]};
                jq[d.b] += (cnt + 1) * out;
                if (!in_box(g.al, jq)) break;
            }
            const Scalar w3[3] = {3, -3, 1}, w2[2] = {2, -1};
            for (int q = 0; q < cnt; ++q) {
                int jq[3] = {jdx[0], jdx[1], jdx[2]};
                jq[d.b] += (q + 1) * out;
                const Scalar wq = cnt == 3 ? w3[q] : cnt == 2 ? w2[q] : Scalar(1);
                clipped_exterior_terms(g, d, jq, c, ma, wq, f);
            }
        }
        return;
    }
    if (!in_box(g.al, jdx)) return;
    const int cls = classify(g, d.b, jdx[d.b], d.alpha_dual == 0, d.alpha_dual != 0);
    bool beyond = cls == IxBeyond, cut_other = false;
    for (int a = 0; a < g.n; ++a) {
        const int ca = classify(g, a, jdx[a], ((d.a_mask >> a) & 1u) != 0, d.alpha_dual != 0);
        if (ca == IxBeyond) beyond = true;
        if (ca == IxHalf && a != d.b) cut_other = true;
    }
    if (beyond) {
        clipped_exterior_terms(g, d, jdx, c, ma, Scalar(1), f);
    } else if (cls == IxHalf && cut_other && !shift_out) {
        int jb[3] = {jdx[0], jdx[1], jdx[2]};
        jb[d.b] += jdx[d.b] == 0 ? -1 : 1;
        if (!in_box(g.al, jb)) return;
        Scalar win, wout;
        corner_weights(G, jdx[d.b], win, wout);
        clipped_exterior_terms(g, d, jb, c, ma, wout, f);
    } else if (cls == IxHalf && !shift_out) {
        const int idx = g.al.index(jdx[0], jdx[1], jdx[2], d.a_slot[c]);
        f(idx, whole_factor(g, d, jdx) / ma[g.mal.index(jdx[0], jdx[1], jdx[2], d.ma_slot)]);
    }
}

// The slots m0..m1 only (density() reads those of the reconstruction).
void density_slots(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A, const Scalar* AE,
                   const Scalar* ma, int m0, int m1, IxCell& cell)
{
    cell.valid = 0;
    cell.ext = 0;
    cell.bare = 0;
    cell.axis = d.b;
    const stag::AxisGrid& G = g.ax[d.b];
    const bool dual_uniform = d.b < g.n && G.dual_uniform();
    {
        // Slots that reach cells whose positions differ from the uniform
        // primal grid: the boundary cells with uniform dual cells, the first
        // three cells (and their mirror images) on the shifted layouts.
        const int j0 = p[d.b] + d.left_off + g.slot_lo - ix_left;
        const int reach = G.shifted() ? 3 : 1;
        cell.irregular = d.b < g.n && G.irregular() && (j0 <= reach || j0 + g.slot_hi - g.slot_lo >= g.N[d.b] - reach) ? 1 : 0;
        if (cell.irregular) {
            cell.tab = rt_index(g, d.b, p[d.b] + d.left_off);
            cell.xf = d.alpha_dual ? G.centre(p[d.b]) : G.vertex(p[d.b]);
            cell.h = G.h;
            cell.inward = 2 * p[d.b] < g.N[d.b] ? 1 : -1;
        }
    }
    // With uniform dual cells the dual cells cut along b are a whole cell of
    // width h inside and a whole cell outside: the slots beyond the boundary
    // read the outer part first (the exterior value of the cut cell, over a
    // cell as wide as its inner part), then the exterior cells, so that the
    // slots are cells of width h in a row (shift_out). The exterior values
    // are added by slot_exterior_terms(), which follows the branches below.
    const bool shift_out = dual_uniform && d.alpha_dual != 0;
    for (int m = 0; m < ix_slots; ++m) {
        cell.aidx[m] = -1;
        cell.ainv[m] = 0;
        cell.v[m] = 0;
        cell.lo[m] = cell.hi[m] = 0;
    }
    for (int m = m0; m <= m1; ++m) {
        int jdx[3] = {p[0], p[1], p[2]};
        jdx[d.b] += d.left_off + m - ix_left;
        if (shift_out && (jdx[d.b] < 0 || jdx[d.b] > g.N[d.b])) {
            const int j = jdx[d.b], N = g.N[d.b];
            if (cell.irregular) {
                cell.lo[m] = j < 0 ? G.origin + j * G.h : G.origin + G.length + (j - N - 1) * G.h;
                cell.hi[m] = cell.lo[m] + G.h;
            }
            cell.ext |= 1u << m;
            continue;
        }
        // The cells T + b extend along b; the whole extent, unless the slot
        // holds the inner part of a cut cell (below).
        if (cell.irregular)
            stag::detail::cell_extent(G, jdx[d.b], true, d.alpha_dual != 0, true, cell.lo[m], cell.hi[m]);
        if (!in_box(g.al, jdx)) continue;
        const int idx = g.al.index(jdx[0], jdx[1], jdx[2], d.a_slot[c]);
        const Scalar inv = Scalar(1) / ma[g.mal.index(jdx[0], jdx[1], jdx[2], d.ma_slot)];
        // The cells T + b extend along b: for primal hosts b is in their
        // storage mask, for dual hosts it is not.
        const int cls = classify(g, d.b, jdx[d.b], d.alpha_dual == 0, d.alpha_dual != 0);
        bool beyond = cls == IxBeyond;
        bool cut_other = false;
        if (AE) {
            for (int a = 0; a < g.n; ++a) {
                const int ca = classify(g, a, jdx[a], ((d.a_mask >> a) & 1u) != 0, d.alpha_dual != 0);
                if (ca == IxBeyond) beyond = true;
                if (ca == IxHalf && a != d.b) cut_other = true;
            }
        }
        if (beyond) {
            // The exterior values alone (zero without them).
            cell.ext |= 1u << m;
        } else if (cls == IxHalf && AE && cut_other && !shift_out) {
            // Inner part at a quarter cell along b, the next cell out at a
            // cell and a quarter: (4/5, 1/5) to the centre.
            int jb[3] = {jdx[0], jdx[1], jdx[2]};
            jb[d.b] += jdx[d.b] == 0 ? -1 : 1;
            const bool out = in_box(g.al, jb);
            Scalar win, wout;
            corner_weights(G, jdx[d.b], win, wout);
            cell.aidx[m] = idx;
            cell.ainv[m] = out ? win * inv : inv;
            cell.v[m] = (A ? A[idx] : Scalar(0)) * cell.ainv[m];
            cell.ext |= 1u << m;
        } else if (cls == IxHalf && AE && !shift_out) {
            cell.aidx[m] = idx;
            cell.ainv[m] = inv * whole_factor(g, d, jdx);
            cell.v[m] = (A ? A[idx] : Scalar(0)) * cell.ainv[m];
            cell.ext |= 1u << m;
        } else {
            cell.aidx[m] = idx;
            cell.ainv[m] = inv;
            cell.v[m] = A ? A[idx] * inv : Scalar(0);
            if (cls == IxInside) cell.valid |= 1u << m;
            // With uniform dual cells the inner part of a cut cell is a whole
            // cell of width h, as usable as any other.
            if (cls == IxHalf && dual_uniform) {
                cell.valid |= 1u << m;
                stag::detail::cell_extent(G, jdx[d.b], true, true, false, cell.lo[m], cell.hi[m]);
            }
        }
    }
    if (AE)
        for (int m = m0; m <= m1; ++m)
            slot_exterior_terms(g, d, c, p, m, ma, [&](int idx, Scalar w) { cell.v[m] += w * AE[idx]; });
    else if (g.order > 6 && g.kind != ReconCentered)
        cell.bare = cell.ext;
}

void density(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A, const Scalar* AE, const Scalar* ma,
             IxCell& cell)
{
    density_slots(g, d, c, p, A, AE, ma, g.slot_lo, g.slot_hi, cell);
}

// Jiang and Shu's weights a_k = d_k / (eps + beta_k)^2 (to be normalized) of
// the candidates k in `use`, times (eps + the least beta_k)^2. The common
// factor cancels in the normalized weights; it keeps the largest of them of
// order one, however small eps is, and the smoothest candidate's is d_k
// itself: as a quotient of equal terms its derivatives would be differences of
// equal terms of order 1 / beta_k^2, nothing but round-off where neighbouring
// densities are nearly equal. Where every indicator is zero (data that do not
// vary) they are the linear weights, whatever eps, with zero derivatives.
// Without this, eps at its floor gives derivatives that multiply an overflow
// by zero.
void jiang_shu_weights(int nk, const Real* d, const LNum* beta, unsigned use, const LNum& eps, LNum* a)
{
    LNum least = 0, total = 0;
    bool first = true;
    for (int k = 0; k < nk; ++k) {
        if (!((use >> k) & 1u)) continue;
        least = first ? beta[k] : ad::min(least, beta[k]);
        total += beta[k];
        first = false;
    }
    const LNum m = eps + least;
    for (int k = 0; k < nk; ++k) {
        if ((use >> k) & 1u) {
            const LNum r = ad::positive(total, [&] { return m / (eps + beta[k]); }, LNum(1));
            // 1 for the smoothest candidate, the first of them at a tie.
            LNum q = 1;
            for (int j = 0; j < nk; ++j) {
                if (j == k || !((use >> j) & 1u)) continue;
                q = j < k ? ad::positive(beta[j] - beta[k], [&] { return q; }, r)
                          : ad::positive(beta[k] - beta[j], [&] { return r; }, q);
            }
            a[k] = d[k] * (q * q);
        } else {
            a[k] = LNum(0);
        }
    }
}

// Reconstruction weights lam (over the slots) of the density at the face
// between slots ix_left and ix_right, upwind with respect to u. A slot is usable if it is
// a full cell inside the domain, or holds exterior data and lies on the
// upwind side of the face (the upwind cell or beyond it): exterior data are
// inflow data. Stencils that need an unusable slot fall back: WENO5 to its
// substencils that are usable (linear weights renormalized), WENO3 to
// one-sided linear extrapolation from the upwind cell and its upwind
// neighbour, then to the upwind cell. The centered reconstruction averages
// the two cells beside the face whatever they are.
// The same reconstructions from the cells' actual extents, with the
// geometric data (candidate and derivative weights) from the
// reconstruction table T of the face (see RtSide and make_recon_tables()):
// the candidate polynomials matching the cell averages, the linear weights
// that combine them into the polynomial of the whole stencil, and the
// smoothness indicators
//   beta = sum_{l >= 1} D^(2l-1) int_U (p^(l))^2 dx
// over the upwind cell U of width D (Jiang and Shu's definition, which gives
// their formulas on uniform cells).
void recon_side_irregular(int kind, LNum eps, const IxCell& cell, bool right, LNum* lam, const RtSide& T)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const LNum* v = cell.v;
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    const Real D = T.D;
    auto value = [&](int j0, int cnt, const Real* w) {
        LNum s = 0;
        for (int q = 0; q < cnt; ++q) s += w[q] * v[S(j0 + q)];
        return s;
    };
    if (kind == ReconWeno5 && ok(-2) && ok(-1) && ok(0)) {
        const bool use1 = ok(1), use2 = use1 && ok(2);
        LNum beta[3], a[3];
        for (int k = 0; k < 3; ++k) {
            const LNum p1 = value(k - 2, 3, T.w51[k]), p2 = value(k - 2, 3, T.w52[k]);
            beta[k] = D * D * (p1 * p1 + p2 * p2 * D * D / 12) + D * D * D * D * p2 * p2;
        }
        jiang_shu_weights(3, T.d5, beta, 1u | (use1 ? 2u : 0u) | (use2 ? 4u : 0u), eps, a);
        const LNum sum = a[0] + a[1] + a[2];
        const LNum w[3] = {a[0] / sum, a[1] / sum, a[2] / sum};
        for (int k = 0; k < 3; ++k)
            if (!ad::is_zero(w[k]))
                for (int q = 0; q < 3; ++q) lam[S(k - 2 + q)] += w[k] * T.c5[k][q];
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0) && ok(1)) {
        LNum beta[2], a[2];
        for (int k = 0; k < 2; ++k) {
            const LNum p1 = value(k - 1, 2, T.w31[k]);
            beta[k] = D * D * p1 * p1;
        }
        jiang_shu_weights(2, T.d3, beta, 3u, eps, a);
        const LNum w0 = a[0] / (a[0] + a[1]), w1 = a[1] / (a[0] + a[1]);
        for (int q = 0; q < 2; ++q) {
            lam[S(-1 + q)] += w0 * T.c3[0][q];
            lam[S(q)] += w1 * T.c3[1][q];
        }
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0)) {
        lam[S(-1)] = T.e2[0];
        lam[S(0)] = T.e2[1];
        return;
    }
    lam[S(0)] = 1;
}

// Global smoothness indicator of the Z weights from the indicators of the
// nk candidates (candidate 0 fully upwind): Borges et al. tau_5 =
// |beta_0 - beta_2|, Don and Borges tau_3 = |beta_0 - beta_1|, Castro et al.
// tau_7 = |beta_0 + 3 beta_1 - 3 beta_2 - beta_3|.
LNum z_tau(int nk, const LNum* beta)
{
    if (nk == 2) return ad::abs(beta[0] - beta[1]);
    if (nk == 3) return ad::abs(beta[0] - beta[2]);
    return ad::abs(beta[0] + 3 * beta[1] - 3 * beta[2] - beta[3]);
}

// Nonlinear weights w of the usable candidates (bit k of `use`) from their
// linear weights d and smoothness indicators beta, by the weight rule of g
// (a WeightRuleKind) along `axis`:
// - Jiang and Shu: w_k proportional to d_k / (eps + beta_k)^2;
// - mapped (Henrick, Aslam and Powers): the Jiang-Shu weights mapped by
//   g_k(w) = w (d_k + d_k^2 - 3 d_k w + w^2) / (d_k^2 + w (1 - 2 d_k)), then
//   normalized;
// - Z (Borges et al.; Don and Borges for order 3): d_k (1 + (tau / (beta_k
//   + eps))^p);
// - Z+ (Acker, Borges and Costa): d_k (1 + ((tau + eps) / (beta_k + eps))^2
//   + lambda (beta_k + eps) / (tau + eps)).
// The mapped, Z and Z+ rules need every candidate; with fewer (next to a
// wall) the weights are Jiang and Shu's.
void weno_weights(const IxGrid& g, int axis, int nk, const Real* d, const LNum* beta, unsigned use, LNum eps, LNum* w)
{
    LNum a[rt_max_r], sum = 0;
    const int rule = use == (1u << nk) - 1u ? g.weights : int(WeightsJiangShu);
    if (rule == WeightsZ || rule == WeightsZPlus) {
        const LNum tau = z_tau(nk, beta);
        for (int k = 0; k < nk; ++k) {
            if (rule == WeightsZ) {
                const LNum q = tau / (beta[k] + eps);
                a[k] = d[k] * (LNum(1) + (g.z_power == Real(2) ? q * q : ad::pow(q, Real(g.z_power))));
            } else {
                const LNum q = (tau + eps) / (beta[k] + eps);
                a[k] = d[k] * (LNum(1) + q * q + LNum(g.zplus_lambda[axis]) / q);
            }
            sum += a[k];
        }
        for (int k = 0; k < nk; ++k) w[k] = a[k] / sum;
        return;
    }
    jiang_shu_weights(nk, d, beta, use, eps, a);
    for (int k = 0; k < nk; ++k) sum += a[k];
    for (int k = 0; k < nk; ++k) w[k] = a[k] / sum;
}

// The WENO family of the reconstruction framework (ReconWeno), on uniform
// and irregular cells alike: the candidates of r = (order + 1) / 2 cells
// from the table of the face (entry 0 on uniform cells). Near a wall it falls
// back as the presets do: if the fully upwind candidate is usable, the
// usable candidates with renormalized linear weights; otherwise the family
// of order 2r - 3, down to the upwind cell.
// Upwind cells beyond the boundary without exterior values are zeros, a jump
// from which the weights turn away, to the candidates inside. For r > 3 those
// are centred and downwind stencils once fewer than r - 1 upwind cells lie
// inside, and transport through that side is unstable: such a face takes a
// smaller r, down to 3.
// rstart overrides the starting candidate size (the fallback of the
// candidate-set schemes, whose IxGrid::weights is Jiang-Shu).
void recon_side_weno(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam, int rstart = 0)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    const RtSide& T = g.rt[cell.irregular && cell.tab >= 0 ? cell.tab : 0].side[right ? 1 : 0];
    for (int r = rstart > 0 ? rstart : (g.order + 1) / 2; r >= 2; --r) {
        bool upwind_ok = true;
        for (int j = 1 - r; j <= 0; ++j) upwind_ok = upwind_ok && ok(j);
        for (int j = 2 - r; r > 3 && j <= 0; ++j) upwind_ok = upwind_ok && !((cell.bare >> S(j)) & 1u);
        if (!upwind_ok) continue;
        const RtLevel& L = T.lev[r - 2];
        unsigned use = 1u;
        for (int k = 1; k < r && ok(k); ++k) use |= 1u << k;
        LNum beta[rt_max_r] = {};
        for (int k = 0; k < r; ++k) {
            if (!((use >> k) & 1u)) continue;
            LNum v[rt_max_r];
            for (int q = 0; q < r; ++q) v[q] = cell.v[S(k - r + 1 + q)];
            LNum b = 0;
            for (int q = 0; q < r; ++q) {
                LNum row = 0;
                for (int q2 = 0; q2 < r; ++q2) row += L.B[k][q][q2] * v[q2];
                b += v[q] * row;
            }
            beta[k] = b;
        }
        LNum w[rt_max_r];
        weno_weights(g, cell.axis, r, L.d, beta, use, eps, w);
        for (int k = 0; k < r; ++k)
            if ((use >> k) & 1u)
                for (int q = 0; q < r; ++q) lam[S(k - r + 1 + q)] += w[k] * L.C[k][q];
        return;
    }
    lam[S(0)] = 1;
}

// x^q for the smoothness measures: integer powers by multiplication.
LNum cs_pow(LNum x, Real q)
{
    const int iq = int(q);
    if (Real(iq) == q && iq >= 0 && iq <= 16) {
        LNum r = 1;
        for (int i = 0; i < iq; ++i) r *= x;
        return r;
    }
    return ad::pow(x, q);
}

// The cutoff C_T of TENO-A (Fu, Hu and Adams): C_T = 10^(-floor(a1 - a2 (1 -
// g(m)))) with g(m) = (1 - m)^4 (1 + 4 m), m = 1 - min(1, eta / C_r) and eta
// the smallest of the sensors
//   eta_j = (|2 D_{j+1/2} D_{j-1/2}| + e) / (D_{j+1/2}^2 + D_{j-1/2}^2 + e)
// over the cells j = jmin .. jmax (counted downwind from the upwind cell;
// -1 .. 1 for TENO5, -1 .. 2 for TENO6 and TENO8),
// D_{j+1/2} the difference of neighbouring densities and e = 0.9 C_r / (1 -
// 0.9 C_r) xi^2 times the domain-mean scale (the papers' xi^2 unscaled with
// EpsilonScale::Fixed). a1 = 10.5, a2 = 3.5, xi = 1e-3, C_r = 0.25 for
// TENO5-A and 0.23 for the wider stencils.
LNum teno_adaptive_ct(const IxGrid& g, LNum eps, const IxCell& cell, bool right)
{
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    const Real Cr = g.cset == CandTeno5 ? Real(0.25) : Real(0.23);
    const int jmin = -1;
    const int jmax = g.cset == CandTeno5 ? 1 : 2;
    // The domain-mean scale of these densities (eps = g.eps scale + eps_floor).
    const LNum scale = g.eps_fixed ? LNum(1) : (eps - eps_floor) / LNum(g.eps);
    const LNum e = LNum(0.9 * Cr / (1 - 0.9 * Cr) * 1e-6) * scale + eps_floor;
    LNum eta = 1e300;
    for (int j = jmin; j <= jmax; ++j) {
        const LNum dp = cell.v[S(j + 1)] - cell.v[S(j)], dm = cell.v[S(j)] - cell.v[S(j - 1)];
        const LNum ej = (ad::abs(2 * dp * dm) + e) / (dp * dp + dm * dm + e);
        eta = ad::min(eta, ej);
    }
    const LNum m = LNum(1) - ad::min(LNum(1), eta / LNum(Cr));
    const LNum om = LNum(1) - m;
    const LNum gm = om * om * om * om * (LNum(1) + 4 * m);
    const LNum beta = LNum(10.5) - LNum(3.5) * (LNum(1) - gm);
    // Piecewise constant in the densities (the floor): no derivative.
    // beta lies in [7, 10.5].
    auto power = [](int k) { return LNum(Kokkos::pow(Scalar(10), Scalar(-k))); };
    return ad::select(beta - LNum(10), power(10),
                      ad::select(beta - LNum(9), power(9), ad::select(beta - LNum(8), power(8), power(7))));
}

// The candidate-set schemes (IxGrid::cset), from the tables of the face:
//
// - TENO5, TENO6, TENO8 (Fu, Hu and Adams, J. Comput. Phys. 305, 2016):
//   gamma_k = (C + tau / (beta_k + eps))^q, chi_k = gamma_k / sum gamma,
//   delta_k = 0 if chi_k < C_T else 1 (sharp) or chi_k^s / (chi_k^s + C_T^s)
//   (smooth), w_k = d_k delta_k / sum d delta. tau_5 = |beta_up -
//   beta_down|; tau_6 and tau_8 = |beta_big - (beta_up + beta_down + 4
//   beta_cen) / 6| with beta_big the indicator of the big stencil.
// - WENO-CU6 (Hu, Wang and Adams, J. Comput. Phys. 229, 2010): alpha_k =
//   d_k (C + tau_6 / (beta_k + eps))^q with the downwind candidate's
//   indicator replaced by beta_big, w = alpha / sum alpha.
//
// gamma is normalized by its largest base before the power, so large q
// cannot overflow. Without every cell of the big stencil usable (walls) or
// without valid tables (irregular cells), the WENO family of Jiang-Shu
// weights from the candidate size (order + 1) / 2 down (fallback).
void recon_side_cand(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam)
{
    const CandSet cs = cand_set(g.cset);
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    const RtCands& T = g.rt[cell.irregular && cell.tab >= 0 ? cell.tab : 0].side[right ? 1 : 0].tc;
    bool full = T.ok != 0;
    for (int j = cs.blo; j <= cs.bhi && full; ++j) full = ok(j);
    if (!full) {
        recon_side_weno(g, eps, cell, right, lam, g.cset == CandTeno8 ? 4 : 3);
        return;
    }
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    LNum beta[cs_max_k];
    for (int k = 0; k < cs.nc; ++k) {
        const int r = cs.r[k];
        LNum b = 0;
        for (int q = 0; q < r; ++q) {
            LNum row = 0;
            for (int q2 = 0; q2 < r; ++q2) row += T.B[k][q][q2] * cell.v[S(cs.lo[k] + q2)];
            b += cell.v[S(cs.lo[k] + q)] * row;
        }
        // A quadratic form of the densities: round-off makes it negative where they are constant, and then every
        // C + tau / (beta + eps) can be negative, which leaves no largest one to divide by.
        beta[k] = ad::max(b, LNum(0));
    }
    LNum tau;
    if (g.cset == CandTeno5) {
        tau = ad::abs(beta[cs.up] - beta[cs.down]);
    } else {
        const int nb = cs.bhi - cs.blo + 1;
        LNum bb = 0;
        for (int q = 0; q < nb; ++q) {
            LNum row = 0;
            for (int q2 = 0; q2 < nb; ++q2) row += T.Bb[q][q2] * cell.v[S(cs.blo + q2)];
            bb += cell.v[S(cs.blo + q)] * row;
        }
        tau = ad::abs(bb - (beta[cs.up] + beta[cs.down] + 4 * beta[cs.cen]) / 6);
        if (g.cset == CandCU6) beta[3] = ad::max(bb, LNum(0));
    }
    LNum x[cs_max_k], xmax = 0;
    for (int k = 0; k < cs.nc; ++k) {
        x[k] = LNum(g.gam_c) + tau / (beta[k] + eps);
        xmax = ad::max(xmax, x[k]);
    }
    LNum w[cs_max_k], sum = 0;
    if (g.cset == CandCU6) {
        for (int k = 0; k < cs.nc; ++k) {
            w[k] = LNum(T.d[k]) * cs_pow(x[k] / xmax, g.gam_q);
            sum += w[k];
        }
    } else {
        LNum chi[cs_max_k], gs = 0;
        for (int k = 0; k < cs.nc; ++k) {
            chi[k] = cs_pow(x[k] / xmax, g.gam_q);
            gs += chi[k];
        }
        const LNum ct = g.teno_adaptive ? teno_adaptive_ct(g, eps, cell, right) : LNum(g.teno_ct);
        for (int k = 0; k < cs.nc; ++k) {
            const LNum c = chi[k] / gs;
            LNum delta;
            if (!g.teno_smooth) delta = ad::below(c, ct, LNum(0), LNum(1));
            else delta = ad::positive(c, [&] { return LNum(1) / (LNum(1) + cs_pow(ct / c, g.teno_s)); }, LNum(0));
            w[k] = LNum(T.d[k]) * delta;
            sum += w[k];
        }
    }
    for (int k = 0; k < cs.nc; ++k) {
        const LNum wk = w[k] / sum;
        if (ad::is_zero(wk)) continue;
        for (int q = 0; q < cs.r[k]; ++q) lam[S(cs.lo[k] + q)] += wk * T.C[k][q];
    }
}

// Limited reconstructions (ReconLimited, ReconMP5, ReconPPM and the MP clip
// of the families, IxGrid::mp): face values built from linear forms over the
// cells -2..2 of the upwind side (offsets counted downwind) by selections
// (minmod, median, min, max) and by products with frozen ratios. A form
// carries its weights and its value; the value is always the weights applied
// to the cell values, so the weights are the lam of the face and the Picard
// linearization freezes the branches and the ratios. The derivative of the
// statements is that of the active branch, the ratios differentiated.
struct LimForm {
    LNum w[5] = {};
    LNum val = 0;
};

LimForm lf_cell(const LNum* v5, int j)
{
    LimForm f;
    f.w[j + 2] = 1;
    f.val = v5[j + 2];
    return f;
}

// c >= 0 ? a : b, weight by weight.
inline LimForm lf_select(const LNum& c, const LimForm& a, const LimForm& b)
{
    LimForm f;
    for (int q = 0; q < 5; ++q) f.w[q] = ad::select(c, a.w[q], b.w[q]);
    f.val = ad::select(c, a.val, b.val);
    return f;
}

// minmod(a, b) as selections: zero unless a and b have one sign, else the
// one of smaller magnitude (a on a tie), as lf_minmod() picks it.
inline LimForm lf_minmod_pair(const LimForm& a, const LimForm& b)
{
    const LimForm zero{};
    const LimForm pick = lf_select(ad::abs(b.val) - ad::abs(a.val), a, b);
    const LimForm apos = lf_select(-b.val, zero, pick); // a > 0: b > 0 too
    const LimForm aneg = lf_select(b.val, zero, pick);  // a < 0: b < 0 too
    return lf_select(-a.val, lf_select(a.val, zero, aneg), apos);
}

// a * x + b * y.
LimForm lf_comb(const LNum& a, const LimForm& x, const LNum& b, const LimForm& y)
{
    LimForm f;
    for (int q = 0; q < 5; ++q) f.w[q] = a * x.w[q] + b * y.w[q];
    f.val = a * x.val + b * y.val;
    return f;
}

LimForm lf_scale(const LNum& a, const LimForm& x)
{
    return lf_comb(a, x, LNum(0), x);
}

// The argument of smallest magnitude if all have the same sign, else zero.
LimForm lf_minmod(const LimForm* x, int m)
{
    // minmod is associative, and the chain keeps the first argument of
    // smallest magnitude as the loop below does.
    LimForm r = x[0];
    for (int i = 1; i < m; ++i) r = lf_minmod_pair(r, x[i]);
    return r;
}

LimForm lf_minmod2(const LimForm& a, const LimForm& b)
{
    const LimForm x[2] = {a, b};
    return lf_minmod(x, 2);
}

LimForm lf_min(const LimForm& a, const LimForm& b)
{
    return lf_select(b.val - a.val, a, b);
}
LimForm lf_max(const LimForm& a, const LimForm& b)
{
    return lf_select(a.val - b.val, a, b);
}

// The median of x, lo and hi for lo <= hi: x clipped into [lo, hi].
LimForm lf_clip(const LimForm& x, const LimForm& lo, const LimForm& hi, bool& clipped)
{
    clipped = true;
    return lf_select(x.val - lo.val, lf_select(hi.val - x.val, x, hi), lo);
}

// The limited slope of the cell at offset 0 from the one-sided slopes sm
// (towards offset -1) and sp (towards offset +1), per unit length.
LimForm limited_slope(int limiter, const LimForm& sm, const LimForm& sp)
{
    switch (limiter) {
    case SlopeKoren: {
        // phi(r) sm with phi(r) = max(0, min(2 r, (1 + 2 r) / 3, 2)), r = sp / sm.
        const LimForm x[3] = {lf_scale(2, sp), lf_comb(LNum(1) / 3, sm, LNum(2) / 3, sp), lf_scale(2, sm)};
        return lf_minmod(x, 3);
    }
    case SlopeSuperbee: {
        const LimForm a = lf_minmod2(lf_scale(2, sm), sp), b = lf_minmod2(sm, lf_scale(2, sp));
        return lf_select(ad::abs(a.val) - ad::abs(b.val), a, b);
    }
    default: { // SlopeMC
        const LimForm x[3] = {lf_scale(2, sm), lf_comb(LNum(0.5), sm, LNum(0.5), sp), lf_scale(2, sp)};
        return lf_minmod(x, 3);
    }
    }
}

// Writes the form f (over offsets -2..2) into lam.
void lf_store(const LimForm& f, bool right, LNum* lam)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    for (int j = -2; j <= 2; ++j) lam[right ? ix_right - j : ix_left + j] = f.w[j + 2];
}

// The TVD (MUSCL) reconstruction v_0 + (x_f - x_0) s with the limited slope s
// of the cell centres x_j (unit cells on uniform grids, the actual extents on
// irregular cells): second order, exact for linear data. Next to a wall
// that leaves only one of the cells -1 and 1, the slope towards it is the
// slope of the cell (the one-sided linear extrapolation, as the WENO3
// candidate that remains there); the upwind value if neither is usable.
void recon_side_limited(int limiter, const IxCell& cell, bool right, LNum* lam)
{
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const bool okm = ok(-1), okp = ok(1);
    if (!ok(0) || !(okm || okp)) {
        lam[S(0)] = 1;
        return;
    }
    LNum v5[5] = {};
    for (int j = -1; j <= 1; ++j)
        if (j == 0 || (j < 0 ? okm : okp)) v5[j + 2] = cell.v[S(j)];
    // Signed positions along the downwind direction.
    Real x[3], xf;
    if (cell.irregular) {
        const Real sgn = right ? -1 : 1;
        for (int j = -1; j <= 1; ++j) x[j + 1] = sgn * Real(0.5) * (cell.lo[S(j)] + cell.hi[S(j)]);
        xf = sgn * cell.xf;
    }
    else {
        for (int j = -1; j <= 1; ++j) x[j + 1] = j;
        xf = Real(0.5);
    }
    const LimForm vm = lf_cell(v5, -1), v0 = lf_cell(v5, 0), vp = lf_cell(v5, 1);
    const LimForm sm = okm ? lf_scale(LNum(1) / (x[1] - x[0]), lf_comb(1, v0, -1, vm)) : LimForm{};
    const LimForm sp = okp ? lf_scale(LNum(1) / (x[2] - x[1]), lf_comb(1, vp, -1, v0)) : LimForm{};
    const LimForm s = okm && okp ? limited_slope(limiter, sm, sp) : okm ? sm : sp;
    lf_store(lf_comb(1, v0, xf - x[1], s), right, lam);
}

// The monotonicity-preserving interval of Suresh and Huynh (J. Comput. Phys.
// 136, 1997) for the face value f of the upwind cell (offsets -2..2,
// uniform cells): f is kept if it lies between v_0 and
// v_0 + minmod(v_1 - v_0, alpha (v_0 - v_{-1})), else clipped into
// [f_min, f_max] built from the curvatures d_j = v_{j-1} - 2 v_j + v_{j+1}.
struct MpBounds {
    LimForm v0, f_mp, f_min, f_max;
};

MpBounds mp_bounds(const LNum* v5, Real alpha, const LimForm* f = nullptr, bool* inside = nullptr)
{
    MpBounds B;
    const LimForm vm2 = lf_cell(v5, -2), vm = lf_cell(v5, -1), v0 = lf_cell(v5, 0), vp = lf_cell(v5, 1),
                  vp2 = lf_cell(v5, 2);
    B.v0 = v0;
    B.f_mp = lf_comb(1, v0, 1, lf_minmod2(lf_comb(1, vp, -1, v0), lf_scale(alpha, lf_comb(1, v0, -1, vm))));
    auto curv = [](const LimForm& a, const LimForm& b, const LimForm& c) {
        return lf_comb(1, lf_comb(1, a, -2, b), 1, c);
    };
    const LimForm dm = curv(vm2, vm, v0), d0 = curv(vm, v0, vp), dp = curv(v0, vp, vp2);
    const LimForm xr[4] = {lf_comb(4, d0, -1, dp), lf_comb(4, dp, -1, d0), d0, dp};
    const LimForm xl[4] = {lf_comb(4, dm, -1, d0), lf_comb(4, d0, -1, dm), dm, d0};
    const LimForm dm4r = lf_minmod(xr, 4), dm4l = lf_minmod(xl, 4);
    const LimForm f_ul = lf_comb(1, v0, alpha, lf_comb(1, v0, -1, vm));
    const LimForm f_av = lf_comb(LNum(0.5), v0, LNum(0.5), vp);
    const LimForm f_md = lf_comb(1, f_av, LNum(-0.5), dm4r);
    const LimForm f_lc = lf_comb(1, lf_comb(LNum(1.5), v0, LNum(-0.5), vm), LNum(4) / 3, dm4l);
    B.f_min = lf_max(lf_min(lf_min(v0, vp), f_md), lf_min(lf_min(v0, f_ul), f_lc));
    B.f_max = lf_min(lf_max(lf_max(v0, vp), f_md), lf_max(lf_max(v0, f_ul), f_lc));
    return B;
}

LimForm mp_limit(const LimForm& f, const LNum* v5, Real alpha, bool& clipped)
{
    clipped = false;
    bool inside = false;
    const MpBounds B = mp_bounds(v5, alpha, &f, &inside);
    const LNum keep = -((f.val - B.v0.val) * (f.val - B.f_mp.val));
    return lf_select(keep, f, lf_clip(f, B.f_min, B.f_max, clipped));
}

// minmod(x_0, ..., x_{m-1}) = max(0, min x) + min(0, max x): one of the two is
// zero, both where the signs differ. (Zero comes first: the derivative is
// zero where every argument is, as lf_minmod() has it.)
inline LNum lower_minmod(std::initializer_list<LNum> x)
{
    LNum lo = *x.begin(), hi = lo;
    for (auto y = x.begin() + 1; y != x.end(); ++y) {
        lo = ad::min(lo, *y);
        hi = ad::max(hi, *y);
    }
    return ad::max(LNum(0), lo) + ad::min(LNum(0), hi);
}

// The value of mp_limit() alone, without the weights of the cells, as
// statements: minima and maxima, whose operands are all computed, so the loops
// of a kernel have no branches in it. The interval between v_0 and f_mp lies in
// [f_min, f_max], so clipping into the latter gives what mp_limit() does.
inline LNum lower_mp_value(const LNum& f, const LNum* v5, Real alpha)
{
    const LNum &vm2 = v5[0], &vm = v5[1], &v0 = v5[2], &vp = v5[3], &vp2 = v5[4];
    const LNum dm = vm2 - LNum(2) * vm + v0, d0 = vm - LNum(2) * v0 + vp, dp = v0 - LNum(2) * vp + vp2;
    const LNum dm4r = lower_minmod({LNum(4) * d0 - dp, LNum(4) * dp - d0, d0, dp});
    const LNum dm4l = lower_minmod({LNum(4) * dm - d0, LNum(4) * d0 - dm, dm, d0});
    const LNum f_ul = v0 + LNum(alpha) * (v0 - vm);
    const LNum f_md = LNum(0.5) * (v0 + vp) - LNum(0.5) * dm4r;
    const LNum f_lc = LNum(1.5) * v0 - LNum(0.5) * vm + LNum(Real(4) / 3) * dm4l;
    const LNum f_min = ad::max(ad::min(ad::min(v0, vp), f_md), ad::min(ad::min(v0, f_ul), f_lc));
    const LNum f_max = ad::min(ad::max(ad::max(v0, vp), f_md), ad::max(ad::max(v0, f_ul), f_lc));
    return ad::max(ad::min(f, f_max), f_min);
}

// The face value of the piecewise parabolic method with the extremum-
// preserving limiter of Colella and Sekora (J. Comput. Phys. 227, 2008), in
// the form of McCorquodale and Colella (Commun. Appl. Math. Comput. Sci. 6,
// 2011), C = 1.25: the right edge value of the limited parabola of the
// upwind cell (offsets -2..2, uniform cells).
LimForm ppm_face(const LNum* v5)
{
    const LNum C = LNum(1.25);
    LimForm v[5];
    for (int j = -2; j <= 2; ++j) v[j + 2] = lf_cell(v5, j);
    auto V = [&](int j) -> const LimForm& { return v[j + 2]; };
    auto curv = [](const LimForm& a, const LimForm& b, const LimForm& c) {
        return lf_comb(1, lf_comb(1, a, -2, b), 1, c);
    };
    // sign * min(|x_i|) if all x_i share a sign, else zero (with x_i the
    // argument chosen: its sign is the common one).
    auto lim2 = [&](const LimForm* x, const LNum* c, int m) {
        // The minmod of the scaled arguments (c > 0 keeps their signs
        // and order of magnitudes).
        LimForm y[4];
        for (int i = 0; i < m; ++i) y[i] = lf_scale(c[i], x[i]);
        return lf_minmod(y, m);
    };
    // The interface value between offsets jl and jl + 1, fourth-order
    // interpolation limited where it leaves the range of its neighbours.
    auto iface = [&](int jl) {
        LimForm a = lf_comb(LNum(7) / 12, lf_comb(1, V(jl), 1, V(jl + 1)), LNum(-1) / 12,
                            lf_comb(1, V(jl - 1), 1, V(jl + 2)));
        const LimForm x[3] = {lf_scale(3, curv(V(jl), a, V(jl + 1))), curv(V(jl - 1), V(jl), V(jl + 1)),
                                    curv(V(jl), V(jl + 1), V(jl + 2))};
        const LNum c[3] = {1, C, C};
        const LimForm alt = lf_comb(LNum(0.5), lf_comb(1, V(jl), 1, V(jl + 1)), LNum(-1) / 6, lim2(x, c, 3));
        return lf_select((a.val - V(jl).val) * (V(jl + 1).val - a.val), a, alt);
    };
    const LimForm aL = iface(-1), c0 = V(0);
    LimForm aR = iface(0);
    const LimForm dR = lf_comb(1, aR, -1, c0), dL = lf_comb(1, aL, -1, c0);
    const LimForm d2a = lf_scale(6, curv(aL, c0, aR));
    const LimForm x[4] = {d2a, curv(V(-2), V(-1), c0), curv(V(-1), c0, V(1)), curv(c0, V(1), V(2))};
    const LNum c[4] = {1, C, C, C};
    const LimForm d2lim = lim2(x, c, 4);
    const LNum rho = ad::select(-ad::abs(d2a.val), LNum(0), d2lim.val / d2a.val);
    const LimForm ext = lf_comb(1, c0, rho, dR);
    const LimForm mono = lf_select(ad::abs(dR.val) - 2 * ad::abs(dL.val), lf_comb(1, c0, -2, dL), aR);
    return lf_select(dR.val * dL.val, ext, lf_select(-((V(1).val - c0.val) * (c0.val - V(-1).val)), ext, mono));
}

// ReconMP5 and ReconPPM: on uniform cells with -2..2 usable, the MP5 value
// (the fifth-order linear value with the MP clip) or the PPM edge value;
// elsewhere (walls, irregular cells) the TVD value with the MC limiter.
bool recon_side_mp_ppm(const IxGrid& g, const IxCell& cell, bool right, LNum* lam)
{
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    bool full = !cell.irregular;
    for (int j = -2; j <= 2 && full; ++j) full = ok(j);
    if (!full) return false;
    LNum v5[5];
    for (int j = -2; j <= 2; ++j) v5[j + 2] = cell.v[S(j)];
    if (g.kind == ReconPPM) {
        lf_store(ppm_face(v5), right, lam);
        return true;
    }
    LimForm f;
    const LNum c[5] = {LNum(2) / 60, LNum(-13) / 60, LNum(47) / 60, LNum(27) / 60, LNum(-3) / 60};
    for (int q = 0; q < 5; ++q) {
        f.w[q] = c[q];
        f.val += c[q] * v5[q];
    }
    bool clipped;
    lf_store(mp_limit(f, v5, g.mp_alpha, clipped), right, lam);
    return true;
}

// The face value of ReconMP5 on uniform cells with -2..2 usable
// (recon_side_mp_ppm()) as statements, without its weights; false elsewhere.
inline bool lower_mp5(const IxGrid& g, const IxCell& cell, bool right, LNum& value)
{
    if (cell.irregular) return false;
    LNum v5[5];
    for (int j = -2; j <= 2; ++j) {
        const int m = right ? ix_right - j : ix_left + j;
        if (!((cell.valid >> m) & 1u) && !(j <= 0 && ((cell.ext >> m) & 1u))) return false;
        v5[j + 2] = cell.v[m];
    }
    const Real c[5] = {Real(2) / 60, Real(-13) / 60, Real(47) / 60, Real(27) / 60, Real(-3) / 60};
    LNum f = 0;
    for (int q = 0; q < 5; ++q) f += LNum(c[q]) * v5[q];
    value = lower_mp_value(f, v5, g.mp_alpha);
    return true;
}

// The MP clip of Balsara and Shu (J. Comput. Phys. 160, 2000) after a family
// reconstruction lam (IxGrid::mp), on uniform cells with -2..2 usable: lam is
// kept where its face value lies in the monotonicity-preserving interval,
// else replaced by the clipped value.
void mp_clip(const IxGrid& g, const IxCell& cell, bool right, LNum* lam)
{
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    if (cell.irregular) return;
    for (int j = -2; j <= 2; ++j)
        if (!ok(j)) return;
    LNum v5[5];
    for (int j = -2; j <= 2; ++j) v5[j + 2] = cell.v[S(j)];
    // The family's value (it may read cells beyond -2..2); kept unless clipped.
    LimForm f;
    for (int m = 0; m < ix_slots; ++m) f.val += lam[m] * cell.v[m];
    // lam where f lies in the interval or between f_min and f_max, else
    // the weights of the bound it passes.
    const MpBounds B = mp_bounds(v5, g.mp_alpha);
    const LNum keep = -((f.val - B.v0.val) * (f.val - B.f_mp.val));
    LNum lo[ix_slots], hi[ix_slots];
    lf_store(B.f_min, right, lo);
    lf_store(B.f_max, right, hi);
    for (int m = 0; m < ix_slots; ++m)
        lam[m] = ad::select(keep, lam[m],
                            ad::select(f.val - B.f_min.val, ad::select(B.f_max.val - f.val, lam[m], hi[m]), lo[m]));
}

// The adaptive-order and multi-resolution schemes (IxGrid::ao), from the
// tables of the face (AoTables): a polynomial P_0 of the big stencil -2..2
// and smaller candidates P_k with positive linear weights g_k summing to 1,
// recombined as
//
//   (w_0 / g_0) (P_0 - sum_{k >= 1} g_k P_k) + sum_{k >= 1} w_k P_k,
//
// which is P_0 for w = g. The nonlinear weights w = alpha / sum alpha:
// - WENO-AO(5,3) (Balsara, Garain and Shu, J. Comput. Phys. 326, 2016):
//   alpha_k = g_k (1 + (tau / (beta_k + eps))^2), tau the mean of |beta_0 -
//   beta_k| over the three parabolas;
// - CWENO-Z (Cravero, Puppo, Semplice and Visconti, Comput. Fluids 156,
//   2017): alpha_k = g_k (1 + (tau / (beta_k + eps))^p), tau = |beta_1 -
//   beta_3| (the outer parabolas), p = IxGrid::z_power;
// Without every cell of -2..2 usable (walls) the WENO family of Jiang-Shu
// weights from three-cell candidates down (fallback).
void recon_side_ao(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam)
{
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    const AoTables& T = g.rt[cell.irregular && cell.tab >= 0 ? cell.tab : 0].side[right ? 1 : 0].ao;
    bool full = T.ok != 0;
    for (int j = -2; j <= 2 && full; ++j) full = ok(j);
    if (!full) {
        recon_side_weno(g, eps, cell, right, lam, 3);
        return;
    }
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    LNum v[5];
    for (int q = 0; q < 5; ++q) v[q] = cell.v[S(q - 2)];
    auto quad = [&](int k) {
        LNum b = 0;
        for (int q = 0; q < 5; ++q) {
            LNum row = 0;
            for (int q2 = 0; q2 < 5; ++q2) row += T.B[k][q][q2] * v[q2];
            b += v[q] * row;
        }
        return b;
    };
    const int K = T.nk;
    LNum beta[ao_max_k] = {}, a[ao_max_k] = {}, W[ao_max_k] = {}, sum = 0;
    for (int k = 0; k < K; ++k) beta[k] = quad(k);
    LNum tau = 0;
    if (g.ao == AoWenoAO) {
        for (int k = 1; k < K; ++k) tau += ad::abs(beta[0] - beta[k]);
        tau /= LNum(K - 1);
    } else { // AoCWenoZ
        tau = ad::abs(beta[1] - beta[3]);
    }
    for (int k = 0; k < K; ++k) {
        const LNum q = tau / (beta[k] + eps);
        LNum f;
        if (g.ao == AoWenoAO) f = q * q;
        else f = g.z_power == Real(2) ? q * q : ad::pow(q, Real(g.z_power));
        a[k] = LNum(T.gam[k]) * (LNum(1) + f);
        sum += a[k];
    }
    const LNum w0 = a[0] / sum;
    W[0] = w0 / LNum(T.gam[0]);
    for (int k = 1; k < K; ++k) W[k] = a[k] / sum - w0 * LNum(T.gam[k]) / LNum(T.gam[0]);
    for (int k = 0; k < K; ++k)
        for (int q = 0; q < 5; ++q) lam[S(q - 2)] += W[k] * T.c[k][q];
}

void recon_side_presets(int kind, LNum eps, const IxCell& cell, bool right, LNum* lam);

void recon_side_values(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam,
                       const IxCell* clip_cell = nullptr)
{
    int kind = g.kind;
    if (kind == ReconLimited) {
        recon_side_limited(g.limiter, cell, right, lam);
        return;
    }
    if (kind == ReconMP5 || kind == ReconPPM) {
        if (recon_side_mp_ppm(g, cell, right, lam)) return;
        // Next to walls and on irregular cells: WENO5 over the usable
        // substencils (the cell lengths' tables on irregular cells).
        kind = ReconWeno5;
    }
    if (g.ao != AoNone || g.cset != CandNone || kind == ReconWeno) {
        if (g.ao != AoNone) recon_side_ao(g, eps, cell, right, lam);
        else if (g.cset != CandNone) recon_side_cand(g, eps, cell, right, lam);
        else recon_side_weno(g, eps, cell, right, lam);
        if (g.mp) mp_clip(g, clip_cell ? *clip_cell : cell, right, lam);
        return;
    }
    if (cell.irregular) {
        recon_side_irregular(kind, eps, cell, right, lam, g.rt[cell.tab].side[right ? 1 : 0]);
        return;
    }
    recon_side_presets(kind, eps, cell, right, lam);
}

// The presets on regular cells (recon_side_values()): Jiang and Shu's WENO5
// and WENO3 with their literal formulas, their fallbacks near walls, and the
// upwind cell.
void recon_side_presets(int kind, LNum eps, const IxCell& cell, bool right, LNum* lam)
{
    const LNum* v = cell.v;
    const unsigned valid = cell.valid, ext = cell.ext;
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    // Slot of the cell at offset j from the upwind cell, counted downwind.
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    if (kind == ReconWeno5 && ok(-2) && ok(-1) && ok(0)) {
        // Jiang and Shu (1996), over the substencils that are usable.
        const bool use1 = ok(1), use2 = use1 && ok(2);
        const LNum a = v[S(-2)], b = v[S(-1)], c = v[S(0)];
        const LNum d = use1 ? v[S(1)] : LNum(0), e = use2 ? v[S(2)] : LNum(0);
        const LNum b0 = LNum(13) / 12 * (a - 2 * b + c) * (a - 2 * b + c) + LNum(0.25) * (a - 4 * b + 3 * c) * (a - 4 * b + 3 * c);
        const LNum b1 = LNum(13) / 12 * (b - 2 * c + d) * (b - 2 * c + d) + LNum(0.25) * (b - d) * (b - d);
        const LNum b2 = LNum(13) / 12 * (c - 2 * d + e) * (c - 2 * d + e) + LNum(0.25) * (3 * c - 4 * d + e) * (3 * c - 4 * d + e);
        const Real linear[3] = {Real(0.1), Real(0.6), Real(0.3)};
        const LNum beta[3] = {b0, b1, b2};
        LNum w[3];
        jiang_shu_weights(3, linear, beta, 1u | (use1 ? 2u : 0u) | (use2 ? 4u : 0u), eps, w);
        const LNum s = w[0] + w[1] + w[2];
        const LNum w0 = w[0] / s, w1 = w[1] / s, w2 = w[2] / s;
        lam[S(-2)] = w0 * LNum(2) / 6;
        lam[S(-1)] = w0 * LNum(-7) / 6 + w1 * LNum(-1) / 6;
        lam[S(0)] = w0 * LNum(11) / 6 + w1 * LNum(5) / 6 + w2 * LNum(2) / 6;
        if (use1) lam[S(1)] = w1 * LNum(2) / 6 + w2 * LNum(5) / 6;
        if (use2) lam[S(2)] = w2 * LNum(-1) / 6;
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0) && ok(1)) {
        const LNum b = v[S(-1)], c = v[S(0)], d = v[S(1)];
        const LNum b0 = (c - b) * (c - b);
        const LNum b1 = (d - c) * (d - c);
        const Real linear[2] = {Real(1) / 3, Real(2) / 3};
        const LNum beta[2] = {b0, b1};
        LNum w[2];
        jiang_shu_weights(2, linear, beta, 3u, eps, w);
        const LNum w0 = w[0] / (w[0] + w[1]), w1 = w[1] / (w[0] + w[1]);
        lam[S(-1)] = -w0 / 2;
        lam[S(0)] = LNum(1.5) * w0 + w1 / 2;
        lam[S(1)] = w1 / 2;
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0)) {
        lam[S(-1)] = LNum(-0.5);
        lam[S(0)] = LNum(1.5);
        return;
    }
    lam[S(0)] = 1;
}

// The densities of `cell` as physical densities, the reference density times the ratio |T + b|_ref / |T + b|_phys
// of the measures of the cell (IxCell::ratio): slots without a local index (exterior data) take the
// ratio of the nearest slot toward the face that has one.
void indicator_cell(const IxCell& cell, IxCell& out)
{
    out = cell;
    LNum r[ix_slots];
    bool has[ix_slots];
    for (int m = 0; m < ix_slots; ++m) {
        has[m] = cell.aidx[m] >= 0;
        r[m] = LNum(1);
        if (!has[m]) continue;
        r[m] = cell.ratio[m];
    }
    auto take = [&](int m, int from) {
        if (has[m]) return;
        r[m] = r[from];
        has[m] = has[from];
    };
    for (int m = ix_left - 1; m >= 0; --m) take(m, m + 1);
    for (int m = ix_right + 1; m < ix_slots; ++m) take(m, m - 1);
    take(ix_left, ix_right);
    take(ix_right, ix_left);
    for (int m = 0; m < ix_slots; ++m) out.v[m] = cell.v[m] * r[m];
}

// IndicatorSpace::Physical: an epsilon floor (1e-10 scale)^2, with `scale`
// the magnitude of the physical densities, so that constant physical
// densities (a uniform state, whose indicators are rounding noise of about
// (1e-15 scale)^2) give the linear weights to about 1e-9 instead of weights
// of the noise. Genuine variations above 1e-10 relative are not affected.
LNum indicator_floor(LNum eps, LNum scale)
{
    const LNum r = LNum(1e-10) * scale;
    return eps + r * r;
}

// The reconstruction weights of one side (recon_side_values()). With
// IndicatorSpace::Physical the nonlinear weights and cutoffs
// (WENO, TENO, adaptive order) are those of the physical densities, applied
// to the reference densities of `cell`; limiter decisions (TVD slopes,
// MP5, PPM and the MP clip) always read the reference densities.
void recon_side_base(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam)
{
    if (!cell.physical || g.kind == ReconUpwind || g.kind == ReconLimited || g.kind == ReconMP5 || g.kind == ReconPPM) {
        recon_side_values(g, eps, cell, right, lam);
        return;
    }
    IxCell ic;
    indicator_cell(cell, ic);
    LNum scale = 0;
    for (int m = 0; m < ix_slots; ++m) scale = ad::max(scale, ad::abs(ic.v[m]));
    // The weights are invariant under a constant shift of the densities;
    // shifting by the density next to the face keeps the indicators that are
    // quadratic forms in the values (the tables of the general WENO, TENO and
    // adaptive-order rules) free of the cancellation of O(scale^2) terms, so
    // constant physical densities give indicators of rounding noise squared.
    const LNum c = ic.v[right ? ix_right : ix_left];
    for (int m = 0; m < ix_slots; ++m) ic.v[m] -= c;
    recon_side_values(g, indicator_floor(eps, scale), ic, right, lam, &cell);
}

// The THINC face value (Xiao, Honma and Kono, Int. J. Numer. Methods Fluids
// 48, 2005; in the form of Sun, Inaba and Xiao, J. Comput. Phys. 322, 2016)
// of the upwind cell: where v_{-1}, v_0, v_1 are strictly monotone, the
// hyperbolic tangent q_min + dq/2 (1 + theta tanh(beta (x - x_d))) over the
// cell (unit width) whose average is v_0, evaluated at the downwind face,
//
//   q_min + dq/2 (1 + theta (tanh beta + A) / (1 + A tanh beta)),
//   A = (B / cosh beta - 1) / tanh beta, B = exp(theta beta (2C - 1)),
//   C = (v_0 - q_min) / dq,
//
// with q_min, dq the minimum and the range of v_{-1}, v_1 and theta the sign
// of v_1 - v_{-1}; else the upwind value. The value is the convex
// combination (1 - r) q_min + r q_max, so the weights are r frozen.
void thinc_side(Real beta, const IxCell& cell, bool right, LNum* lam)
{
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const LNum vm = cell.v[S(-1)], v0 = cell.v[S(0)], vp = cell.v[S(1)];
    const Scalar tb = Kokkos::tanh(Scalar(beta));
    auto ratio = [&](const LNum& qmin, const LNum& dq, Scalar th) {
        const LNum C = (v0 - qmin) / dq;
        const LNum B = ad::exp(th * Scalar(beta) * (Scalar(2) * C - Scalar(1)));
        const LNum A = (B / Kokkos::cosh(Scalar(beta)) - Scalar(1)) / tb;
        return Scalar(0.5) * (Scalar(1) + th * (tb + A) / (Scalar(1) + A * tb));
    };
    // Not strictly monotone: the upwind cell; else by the direction of growth.
    const LNum flat = -((vp - v0) * (v0 - vm));
    const LNum r_up = ratio(vm, vp - vm, Scalar(1)), r_dn = ratio(vp, vm - vp, Scalar(-1));
    lam[S(0)] = ad::select(flat, LNum(1), LNum(0));
    lam[S(-1)] = ad::select(flat, LNum(0), ad::select(vm - vp, r_dn, Scalar(1) - r_up));
    lam[S(1)] = ad::select(flat, LNum(0), ad::select(vm - vp, Scalar(1) - r_dn, r_up));
}

LNum lam_value(const LNum* lam, const IxCell& cell)
{
    LNum s = 0;
    for (int m = 0; m < ix_slots; ++m) s += lam[m] * cell.v[m];
    return s;
}

// The pencil of the face one cell upwind of the face of `cell` (towards
// lower slots for the reconstruction from the left, higher from the right):
// densities, local indices and the valid and exterior bits move by one slot (uniform cells
// only, which is where the BVD selection runs).
IxCell shifted_upwind(const IxCell& cell, bool right)
{
    IxCell s = cell;
    const unsigned mask = (1u << ix_slots) - 1u;
    if (!right) {
        for (int m = ix_slots - 1; m > 0; --m) s.v[m] = cell.v[m - 1];
        s.v[0] = 0;
        s.aidx[0] = -1;
        for (int m = ix_slots - 1; m > 0; --m) s.aidx[m] = cell.aidx[m - 1];
        s.valid = (cell.valid << 1) & mask;
        s.ext = (cell.ext << 1) & mask;
        s.bare = (cell.bare << 1) & mask;
    } else {
        for (int m = 0; m < ix_slots - 1; ++m) s.v[m] = cell.v[m + 1];
        s.v[ix_slots - 1] = 0;
        s.aidx[ix_slots - 1] = -1;
        for (int m = 0; m < ix_slots - 1; ++m) s.aidx[m] = cell.aidx[m + 1];
        s.valid = cell.valid >> 1;
        s.ext = cell.ext >> 1;
        s.bare = cell.bare >> 1;
    }
    return s;
}

// THINC-BVD (Sun, Inaba and Xiao 2016; Deng, Shimizu and Xiao, J. Comput.
// Phys. 371, 2018): the upwind cell takes its face value from the rule
// (lam) or from THINC, whichever gives the smaller total boundary variation
// of the cell, |q^L - q^R| summed over its two faces with the face values
// of the cell and its neighbours all from that scheme. Runs on uniform cells
// with -3..3 inside the domain (the face values of the neighbours read
// three cells either side); the rule's value stands elsewhere.
void bvd_select(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam)
{
    if (cell.irregular) return;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    for (int j = -3; j <= 3; ++j)
        if (!((cell.valid >> S(j)) & 1u)) return;
    LNum w_r[ix_slots], t_l[ix_slots], t_r[ix_slots], u_l[ix_slots], u_r[ix_slots], s_l[ix_slots], s_r[ix_slots];
    // The face of the cell downwind: q^L from the cell, q^R from its downwind neighbour.
    recon_side_base(g, eps, cell, !right, w_r);
    thinc_side(g.thinc_beta, cell, right, t_l);
    thinc_side(g.thinc_beta, cell, !right, t_r);
    // The face upwind: q^L from the upwind neighbour, q^R from the cell.
    const IxCell sh = shifted_upwind(cell, right);
    recon_side_base(g, eps, sh, right, u_l);
    recon_side_base(g, eps, sh, !right, u_r);
    thinc_side(g.thinc_beta, sh, right, s_l);
    thinc_side(g.thinc_beta, sh, !right, s_r);
    const LNum tbv_w = ad::abs(lam_value(lam, cell) - lam_value(w_r, cell)) + ad::abs(lam_value(u_l, sh) - lam_value(u_r, sh));
    const LNum tbv_t = ad::abs(lam_value(t_l, cell) - lam_value(t_r, cell)) + ad::abs(lam_value(s_l, sh) - lam_value(s_r, sh));
    for (int m = 0; m < ix_slots; ++m) lam[m] = ad::select(tbv_t - tbv_w, lam[m], t_l[m]);
}

void recon_side(const IxGrid& g, LNum eps, const IxCell& cell, bool right, LNum* lam)
{
    recon_side_base(g, eps, cell, right, lam);
    if (g.bvd) bvd_select(g, eps, cell, right, lam);
}

// The reconstruction at the face between slots ix_left and ix_right for velocity u: the
// centered average, or theta(u) times the reconstruction from the left plus
// (1 - theta(u)) times the one from the right (recon_side()).
// The centered reconstruction of order 4 or 6 (IxGrid::order) at the face
// between slots ix_left and ix_right: the point value at the face of the
// polynomial matching the averages of the 4 or 6 cells around it, with the
// weights (-1, 7, 7, -1) / 12 and (1, -8, 37, 37, -8, 1) / 60 on uniform
// cells and from the cell extents next to irregular cells. Where the cells
// of order 6 are not all full cells inside the domain, order 4; where those
// of order 4 are not either, false (the average of the two cells).
bool recon_centered_high(const IxGrid& g, const IxCellMeta& cell, LNum* lam)
{
    for (int o = g.order; o >= 4; o -= 2) {
        const int r = o / 2;
        bool full = true;
        for (int m = ix_left - (r - 1); m <= ix_right + (r - 1); ++m) full = full && ((cell.valid >> m) & 1u);
        if (!full) continue;
        if (cell.irregular && cell.tab >= 0) {
            const RtEntry& E = g.rt[cell.tab];
            if (o == 6 && E.c6ok) {
                for (int q = 0; q < 6; ++q) lam[ix_left - 2 + q] = LNum(E.cw6[q]);
                return true;
            }
            if (o == 4 && E.c4ok) {
                for (int q = 0; q < 4; ++q) lam[ix_left - 1 + q] = LNum(E.cw4[q]);
                return true;
            }
            continue;
        }
        if (o == 6) {
            const Scalar w6[6] = {1, -8, 37, 37, -8, 1};
            for (int q = 0; q < 6; ++q) lam[ix_left - 2 + q] = LNum(w6[q] / Scalar(60));
        } else {
            const Scalar w4[4] = {-1, 7, 7, -1};
            for (int q = 0; q < 4; ++q) lam[ix_left - 1 + q] = LNum(w4[q] / Scalar(12));
        }
        return true;
    }
    return false;
}

// The centered reconstruction (ReconCentered): independent of u, so that it
// stays bilinear: it reads exterior data on both sides of a boundary face.
// The average of the two cells, or next to irregular cells the linear
// function through their averages; of order 4 or 6 where the cells around
// the face are all inside (recon_centered_high()).
void recon_centered(const IxGrid& g, const IxCellMeta& cell, LNum* lam)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    if (g.order >= 4 && recon_centered_high(g, cell, lam)) return;
    lam[ix_left] = lam[ix_right] = LNum(0.5);
    if (cell.irregular) {
        // On uniform cells the average of the two cells is the value at
        // the face plus h^2/6 times the second derivative; next to
        // irregular cells three cells (the third on the inner side) give
        // the same, so that differences of neighbouring faces stay
        // second order.
        const int s3 = cell.inward > 0 ? ix_right + 1 : ix_left - 1;
        const RtEntry& E = g.rt[cell.tab];
        if ((cell.aidx[s3] >= 0 || ((cell.ext >> s3) & 1u)) && E.c3ok) {
            lam[ix_left] = E.cw3[0];
            lam[ix_right] = E.cw3[1];
            lam[s3] = E.cw3[2];
        } else if (E.c2ok) {
            lam[ix_left] = E.cw2[0];
            lam[ix_right] = E.cw2[1];
        }
    }
}

// True if the limiter (FaceBound, MixingRatio) runs for the reconstruction
// of g: the upwind-biased ones; with a reference state the upwind one too
// (its face value r_f + w_u of the total need not lie in the bounds).
bool limit_kind(const IxGrid& g)
{
    return g.kind >= ReconWeno3 || (g.refkind != RefNone && g.kind == ReconUpwind);
}

// The largest theta in [0, 1] with base + theta (target - base) in [lo, hi],
// for base in [lo, hi]. A base outside [lo, hi] by round-off (a bounded
// face value just past its bound) gives 0 when the target lies further out:
// the unclamped quotient would be negative, and huge when target - base is
// tiny.
LNum clip_theta(const LNum& base, const LNum& target, const LNum& lo, const LNum& hi)
{
    const LNum below = ad::select(target - base, LNum(1), ad::max(LNum(0), (base - lo) / (base - target)));
    const LNum above = ad::select(base - target, LNum(1), ad::max(LNum(0), (hi - base) / (target - base)));
    return ad::select(target - lo, ad::select(hi - target, LNum(1), above), below);
}

// Blends the weights lam of a face value with the upwind slot `up` so that
// 0 <= face value <= kappa v[up] (FaceBound::Positive): the largest theta in
// [0, 1] of up + theta (lam - up). A nonpositive upwind density gives the
// upwind value itself.
LNum positive_theta(Real kappa, const LNum* v, int up, const LNum* lam)
{
    const LNum a = v[up];
    LNum f(0);
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
    const LNum above = ad::select(LNum(Scalar(kappa)) * a - f, LNum(1),
                                 (LNum(Scalar(kappa)) - LNum(1)) * a / (f - a));
    return ad::select(-a, LNum(0), ad::select(f, above, a / (a - f)));
}

// lam <- up + theta (lam - up).
void blend_upwind(const LNum& th, int up, LNum* lam)
{
    for (int m = 0; m < ix_slots; ++m) {
        LNum b = lam[m] * th;
        if (m == up) b += LNum(1) - th;
        lam[m] = ad::select(th - LNum(1), lam[m], b);
    }
}

void bound_positive(Real kappa, const LNum* v, int up, LNum* lam)
{
    blend_upwind(positive_theta(kappa, v, up, lam), up, lam);
}

// The interval of a face value (and of a face value with its product correction) around the upwind density a:
// [0, kappa a] for a > 0; for a < 0 the bound of densities (BoundPositive) leaves the point 0, that of either
// sign (BoundMonotone, BoundSmooth) [kappa a, 0].
void face_interval(const IxGrid& g, const LNum& a, LNum& lo, LNum& hi)
{
    const LNum kap(Scalar(g.kappa));
    lo = g.bound == BoundPositive ? LNum(0) : kap * ad::min(a, LNum(0));
    hi = kap * ad::max(a, LNum(0));
}

// r times the steady second difference of cells around an extremum: from the three second differences d in a row
// (mn and mx the smallest and largest) `down` = max(0, 2 mn - mx) where they are convex and `up` = max(0, mn -
// 2 mx) where they are concave, at most `least`; zero from where one is twice another.
void steady_curvature(Real r, const LNum* d, const LNum& least, LNum& down, LNum& up)
{
    const LNum mn = ad::min(ad::min(d[0], d[1]), d[2]), mx = ad::max(ad::max(d[0], d[1]), d[2]);
    down = LNum(r) * ad::min(ad::max(LNum(0), LNum(2) * mn - mx), least);
    up = LNum(r) * ad::min(ad::max(LNum(0), mn - LNum(2) * mx), least);
}

// The widening of the interval of a 0-form's face value (BoundSmooth), in the densities a of the four edges
// around the vertex between slots 1 and 2: kappa r times the second difference of the 0-form over the edge length,
// d_k = a_{k+1} - a_k, where the 0-form has an extremum that the grid resolves (steady_curvature(); `least` the
// smaller of the largest rise and the largest fall along the four edges, zero where it is monotone).
LNum slope_widening(Real kappa, Real r, const LNum* a)
{
    const LNum d[3] = {a[1] - a[0], a[2] - a[1], a[3] - a[2]};
    LNum rise(0), fall(0);
    for (int k = 0; k < 4; ++k) {
        rise = ad::max(rise, a[k]);
        fall = ad::max(fall, -a[k]);
    }
    LNum down, up;
    steady_curvature(r, d, ad::min(rise, fall), down, up);
    return LNum(Scalar(kappa)) * (down + up); // one of them is zero
}

// The widening at the face of the pencil cell: zero without BoundSmooth, and where one of the four edges has no
// value.
LNum face_widening(const IxGrid& g, const IxCell& cell)
{
    constexpr unsigned four = 0xfu << (ix_left - 1);
    if (g.bound != BoundSmooth || ((cell.valid | cell.ext) & four) != four) return LNum(0);
    return slope_widening(g.kappa, g.ratio_relax, &cell.v[ix_left - 1]);
}

// The face bound of weights lam at a face without a reference state: the largest theta in [0, 1] of
// up + theta (lam - up) that keeps the face value of the densities v in face_interval(), widened by `wider`
// (face_widening()).
void bound_face(const IxGrid& g, const LNum* v, const LNum& wider, int up, LNum* lam)
{
    if (g.bound == BoundPositive) {
        bound_positive(g.kappa, v, up, lam);
        return;
    }
    LNum f(0), lo, hi;
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
    face_interval(g, v[up], lo, hi);
    blend_upwind(clip_theta(v[up], f, lo - wider, hi + wider), up, lam);
}

// The cells off the pencil that the bounds of a ratio read (NeighboursStar and NeighboursBlock): of the
// neighbours of the cells at ix_left and ix_right that lie off the pencil, those with the smallest and with the
// largest ratio (near_ratios()). A bound is a minimum or a maximum, so these four cells carry both its value and
// the derivative of the active branch. Entry 2 s + e belongs to the cell at ix_left + s, with the smallest
// ratio for e = 0 and the largest for e = 1.
inline constexpr int ix_near = 4;
// The widening of the local bounds of a cell at a smooth extremum (RatioSmooth), from the ratios v of the five
// cells around it along the axis: the lower bound by `down`, the upper one by `up`. With mn and mx the smallest
// and the largest of the three second differences, the data are convex where mn > 0 and concave where mx < 0:
//
//   down = r min(max(0, 2 mn - mx), least),   up = r min(max(0, mn - 2 mx), least),
//
// r times the second difference where the three are equal, and zero from where one of them is twice another (data
// that the grid does not resolve). `least` is the smaller of the largest rise and the largest fall between two of
// the five cells: zero where they are monotone. Continuous, and covariant under v -> a v + b.
void smooth_widening(Real r, const LNum* v, LNum& down, LNum& up)
{
    LNum d[3], rise(0), fall(0);
    for (int k = 1; k <= 3; ++k) d[k - 1] = v[k - 1] - LNum(2) * v[k] + v[k + 1];
    for (int k = 0; k < 4; ++k) {
        const LNum s = v[k + 1] - v[k];
        rise = ad::max(rise, s);
        fall = ad::max(fall, -s);
    }
    steady_curvature(r, d, ad::min(rise, fall), down, up);
}

// FaceBound::Positive with an offset reference: the densities v are those of
// the deviation w, ru the reference's density in the upwind cell and rf its
// face value, so that the total face value is lam . w + rf and the upwind
// total a_u = w_u + ru. The low-order value is the upwind deviation carried
// to the face, a_L = rf + w_u, clamped into [0, kappa a_u] (with rf = -b the
// hydrostatic reconstruction of Audusse et al.), and the face value is
// blended toward it by the largest theta that keeps it in that interval:
//
//   a_f = a_L + theta (lam . w + rf - a_L).
//
// The result is written back as weights lam over w and a constant k: the
// constant is rf where a_L is not clamped, so that unlimited (theta = 1) the
// face value is the composition lam . w + rf, and at an equilibrium (w
// uniform) nothing is blended unless the clamp acts. A nonpositive a_u gives
// the upwind total itself.
void bound_positive_ref(Real kappa, const LNum* v, int up, const LNum& ru, const LNum& rf, LNum* lam, LNum& k)
{
    // The clamps of a_L and the nonpositive upwind total as selections.
    const LNum wu = v[up], au = wu + ru;
    const LNum top = LNum(Scalar(kappa)) * au;
    const LNum aL0 = rf + wu;
    const LNum aL = ad::select(aL0, ad::select(top - aL0, aL0, top), LNum(0));
    LNum f = rf;
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
    const LNum th = clip_theta(aL, f, LNum(0), top);
    const LNum kk = ad::select(aL0, ad::select(top - aL0, rf, th * rf + (LNum(1) - th) * (LNum(Scalar(kappa)) * ru)),
                              th * rf);
    const LNum lup = ad::select(aL0, ad::select(top - aL0, LNum(1) - th, (LNum(1) - th) * LNum(Scalar(kappa))), LNum(0));
    for (int m = 0; m < ix_slots; ++m) {
        const LNum l = th * lam[m] + (m == up ? lup : LNum(0));
        lam[m] = ad::select(-au, LNum(m == up ? 1 : 0), l);
    }
    k = ad::select(-au, ru, kk);
    return;
}

// The face bound of weights lam at a face with an offset reference, for the bounds of either sign too: as
// bound_positive_ref(), with the total upwind density a_u = w_u + ru in the interval [lo, hi] of face_interval(),
// widened by `wider`. The low-order value rf + w_u is clamped into the interval, and the face value blended toward it.
void bound_face_ref(const IxGrid& g, const LNum* v, const LNum& wider, int up, const LNum& ru,
                    const LNum& rf, LNum* lam, LNum& k)
{
    if (g.bound == BoundPositive) {
        bound_positive_ref(g.kappa, v, up, ru, rf, lam, k);
        return;
    }
    const LNum wu = v[up], au = wu + ru, one(1), kap(Scalar(g.kappa));
    LNum lo, hi;
    face_interval(g, au, lo, hi);
    lo = lo - wider;
    hi = hi + wider;
    const LNum x = rf + wu;
    // The value of a branch: that of the balanced value inside the interval, at its lower and at its upper end.
    const auto at = [&](const LNum& inside, const LNum& low, const LNum& high) {
        return ad::select(x - lo, ad::select(hi - x, inside, high), low);
    };
    LNum f = rf;
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
    const LNum th = clip_theta(at(x, lo, hi), f, lo, hi), rest = one - th;
    // The ends as multiples of a_u and the widening.
    const LNum cl = ad::select(au, LNum(0), kap), ch = ad::select(au, kap, LNum(0));
    k = at(rf, th * rf + rest * (cl * ru - wider), th * rf + rest * (ch * ru + wider));
    const LNum lup = rest * at(one, cl, ch);
    for (int m = 0; m < ix_slots; ++m) lam[m] = th * lam[m] + (m == up ? lup : LNum(0));
}

// True if g transports alpha as a mixing ratio.
bool mixing(const IxGrid& g)
{
    return limit_kind(g) && g.ratio != RatioNone;
}

// The pencils beside the one of a target along b that hold the neighbours off it, as offsets o along the other
// axes: `row` in 0..near_rows() - 1 (2 per axis for the cells that share a face, 3^(n-1) - 1 for those that share
// a vertex).
int near_rows(const IxGrid& g)
{
    if (g.near == NeighboursAxis || g.ratio == RatioNone || g.ratio == RatioGlobal || g.n < 2) return 0;
    return g.n == 2 ? 2 : (g.near == NeighboursStar ? 4 : 8);
}
void near_offset(const IxGrid& g, int b, int row, int* o)
{
    o[0] = o[1] = o[2] = 0;
    if (g.n == 2) {
        o[1 - b] = 2 * row - 1;
        return;
    }
    const int a1 = b == 0 ? 1 : 0, a2 = b == 2 ? 1 : 2;
    if (g.near == NeighboursStar) {
        o[row / 2 == 0 ? a1 : a2] = 2 * (row % 2) - 1;
        return;
    }
    const int q = row < 4 ? row : row + 1; // the centre is the pencil itself
    o[a1] = q % 3 - 1;
    o[a2] = q / 3 - 1;
}
// The slots of such a pencil that neighbour the cell at slot j.
int near_reach(const IxGrid& g) { return g.near == NeighboursBlock ? 1 : 0; }

// The densities of a form (exterior values AE, or null) in the slots m0..m1 of the pencil of the target t, which
// lies beside the pencil of a target p of the plan and may lie beyond the boundary along another axis than b:
// its cells are then exterior data, zero without exterior values.
void beside_density(const IxGrid& g, const IxDir& d, int c, const int* t, const Scalar* A, const Scalar* AE,
                    const Scalar* ma, int m0, int m1, IxCell& cell)
{
    density_slots(g, d, c, t, A, AE, ma, m0, m1, cell);
    if (AE) return;
    bool beyond = false;
    for (int a = 0; a < g.n; ++a)
        if (a != d.b && classify(g, a, t[a], ((d.a_mask >> a) & 1u) != 0, d.alpha_dual != 0) == IxBeyond) beyond = true;
    if (!beyond) return;
    cell.valid = 0;
    for (int m = m0; m <= m1; ++m) {
        cell.ext |= 1u << m;
        cell.aidx[m] = -1;
        cell.v[m] = cell.ainv[m] = 0;
    }
}

// True if the face bound (FaceBound without a mixing ratio) runs at the faces of g.
bool face_bounded(const IxGrid& g)
{
    return limit_kind(g) && g.bound != BoundNone && !mixing(g);
}

// True if the product correction along axis a applies at p: the target and
// both its neighbours along a are full cells.
bool product_axis(const IxGrid& g, const IxGroup& gr, const int* p, int a)
{
    if (!g.product || !((gr.span >> a) & 1u)) return false;
    const bool along = (gr.dst_axes >> a) & 1u;
    for (int s = -1; s <= 1; ++s)
        if (!full_index(g, a, p[a] + s, along, gr.t_dual != 0)) return false;
    return true;
}

// The product correction along axis a at p from x, the product of the central
// differences of u^b and of the density: x h_a^2 / 12 over the squared
// distance of the neighbouring targets, x / 48 on uniform cells.
Scalar product_term(const IxGrid& g, const IxGroup& gr, const int* p, int a, Scalar x)
{
    if (!g.ax[a].irregular()) return x / Scalar(48);
    const bool dual = gr.t_dual != 0;
    Real lo, hi, ml, mh, pl, ph;
    stag::detail::cell_extent(g.ax[a], p[a], true, dual, false, lo, hi);
    stag::detail::cell_extent(g.ax[a], p[a] - 1, true, dual, false, ml, mh);
    stag::detail::cell_extent(g.ax[a], p[a] + 1, true, dual, false, pl, ph);
    const Real w = hi - lo, dist = Real(0.5) * (pl + ph - ml - mh);
    return x * Scalar(w * w / (12 * dist * dist));
}

// True if the sixth-order product correction applies along axis a at p
// (IxGrid::product = 2): the fourth-order one does, the targets two away
// along a are full cells too, and the five targets along a have the same
// width (uniform cells there).
bool product6_axis(const IxGrid& g, const IxGroup& gr, const int* p, int a)
{
    if (g.product != 2 || !product_axis(g, gr, p, a)) return false;
    const bool along = (gr.dst_axes >> a) & 1u;
    const bool dual = gr.t_dual != 0;
    if (!full_index(g, a, p[a] + 2, along, dual) || !full_index(g, a, p[a] - 2, along, dual)) return false;
    if (!g.ax[a].irregular()) return true;
    for (int s = -2; s <= 2; ++s) {
        Real lo, hi;
        stag::detail::cell_extent(g.ax[a], p[a] + s, true, dual, false, lo, hi);
        if (Kokkos::abs(hi - lo - g.ax[a].h) > Real(1e-12) * g.ax[a].h) return false;
    }
    return true;
}

// The flux through a target p along direction d is the bilinear form
//
//   sum_{q, r} C[q][r] u_q (lam_r . alpha_r),
//
// over velocity samples u_q (the velocity at a target, of some order) and
// the reconstructions lam_r . alpha_r at targets r: p itself (r = 0) and its
// neighbours along the axes of the product correction, which averages u^b
// times the density over p. In index units, with F = the target average of
// u and G that of the density as functions of the target position (exact
// derivatives at p),
//
//   <u a> = F G + sum_a [F_a G_a / 12 + (F_aa G_aa - F_a G_aaa - F_aaa G_a) / 720]
//           + F_xy G_xy / 144 + O(h^6)
//
// (the last term for two product axes x, y). The fourth-order correction
// (IxGrid::product = 1, velocity order 4) is k (u_+ - u_-)(a_+ - a_-) per
// axis, k from product_term() (1/48 on uniform cells: the central
// difference of averages for F_a). The sixth-order one (product = 2,
// velocity order 6, pencils) adds per axis, with the central difference
// delta = (f_+ - f_-)/2 (which carries F_aaa / 6), D2 = f_+ - 2 f_0 + f_-
// and D3 = (f_++ - 2 f_+ + 2 f_- - f_--)/2,
//
//   (D2u D2a - 11 (delta u D3a + D3u delta a)) / 720,
//
// and for two product axes Dxy u Dxy a / 144, Dxy the centred mixed
// difference over the four diagonal targets: up to 13 targets. The
// corrections need second-order differences only, so their velocities are
// of order 4 at every target (so that the differences of the interpolation
// errors stay small, and the stencil width stays that of the fourth-order
// correction); u_0 of the main term keeps order 6. Each correction term is
// c (Lu . u)(La . a) with vectors Lu, La over the targets.
//
// With a face bound the product stays fourth order (with velocities of the
// velocity order, as before the sixth-order terms): those terms reach
// targets two cells away, and near vacuum clipping their part of a mixing
// ratio's correction drove the outflow ratios of nearly empty cells to the
// ends of the ratio interval, which broke the cell bounds. The choice
// depends on the scheme only, so a carrier and its ratio keep the same
// fluxes. The same with the volume form as the carrier (IxGrid::car_unit).
//
// With FaceBound::Positive the correction is scaled by the largest theta
// that keeps the effective face value a_0 + theta P / u_0 within [0, kappa
// a_up], P the correction. With a mixing ratio the weights are those of the
// face ratio sigma = a_f / rho_f (mu), and the flux is F sigma_0 + theta_s
// P_s, with F = u_0 rho_0 + theta_r P(rho_f) the carrier's flux (its own
// correction limited the same way), P_s = P(rho_f sigma) - sigma_0
// P(rho_f), and theta_s keeping the effective ratio sigma_0 + theta_s P_s /
// F within the ratio interval: the flux is F times a bounded ratio, a
// uniform ratio is exact, and unclipped it is u_0 a_0 + P(a_f), the
// unlimited correction.
//
// The statements are written from this layout (InteriorKernel::lower_terms()).
inline constexpr int ix_plan_max = 14; // velocity samples (targets: one fewer)
inline constexpr int ix_plan_terms = 9;

struct IxPlan {
    int n = 1;                   // targets in use
    int q[ix_plan_max][3] = {};  // their indices
    int nu = 1;                  // velocity samples in use
    int uq[ix_plan_max][3] = {}; // their targets
    int uo[ix_plan_max] = {};    // and order indices (see velocity_points)
};

// The correction terms c (Lu . u)(La . a) of a plan (see above); Lu over the
// targets r maps to the velocity samples ucor(r).
struct IxTerms {
    int nt = 0;
    Scalar c[ix_plan_terms] = {};
    Scalar Lu[ix_plan_terms][ix_plan_max] = {};
    Scalar La[ix_plan_terms][ix_plan_max] = {};
};

// The layout of a plan at the face p: the targets, the correction terms T and the velocity
// samples (their targets and orders); `split` is set when u_0 has its own sample (the sixth-order correction).
// No values are read.
void plan_layout(const IxGrid& g, const IxGroup& gr, const int* p, IxPlan& P, IxTerms& T, bool& split)
{
    P.n = 1;
    for (int a = 0; a < 3; ++a) P.q[0][a] = p[a];
    auto add_target = [&](int a1, int s1, int a2, int s2) {
        int* t = P.q[P.n];
        for (int a = 0; a < 3; ++a) t[a] = p[a];
        t[a1] += s1;
        if (a2 >= 0) t[a2] += s2;
        return P.n++;
    };
    T = IxTerms{};
    int axl[2] = {}, ip[2] = {}, im[2] = {}, ipp[2] = {}, imm[2] = {};
    bool six[2] = {false, false};
    int nax = 0;
    for (int ax = 0; ax < g.n && nax < 2; ++ax) {
        if (!product_axis(g, gr, p, ax)) continue;
        axl[nax] = ax;
        ip[nax] = add_target(ax, 1, -1, 0);
        im[nax] = add_target(ax, -1, -1, 0);
        six[nax] = g.bound == BoundNone && !g.car_unit && product6_axis(g, gr, p, ax);
        ++nax;
    }
    for (int s2 = 0; s2 < nax; ++s2) {
        const int t = T.nt++;
        T.c[t] = product_term(g, gr, p, axl[s2], Scalar(1));
        T.Lu[t][ip[s2]] = T.La[t][ip[s2]] = 1;
        T.Lu[t][im[s2]] = T.La[t][im[s2]] = -1;
    }
    for (int s2 = 0; s2 < nax; ++s2) {
        if (!six[s2]) continue;
        ipp[s2] = add_target(axl[s2], 2, -1, 0);
        imm[s2] = add_target(axl[s2], -2, -1, 0);
        Scalar D2[ix_plan_max] = {}, D3[ix_plan_max] = {}, dl[ix_plan_max] = {};
        D2[ip[s2]] = 1, D2[0] = -2, D2[im[s2]] = 1;
        D3[ipp[s2]] = Scalar(0.5), D3[ip[s2]] = -1, D3[im[s2]] = 1, D3[imm[s2]] = Scalar(-0.5);
        dl[ip[s2]] = Scalar(0.5), dl[im[s2]] = Scalar(-0.5);
        const int t0 = T.nt;
        T.nt += 3;
        T.c[t0] = Scalar(1) / 720;
        T.c[t0 + 1] = T.c[t0 + 2] = Scalar(-11) / 720;
        for (int r = 0; r < ix_plan_max; ++r) {
            T.Lu[t0][r] = T.La[t0][r] = D2[r];
            T.Lu[t0 + 1][r] = dl[r], T.La[t0 + 1][r] = D3[r];
            T.Lu[t0 + 2][r] = D3[r], T.La[t0 + 2][r] = dl[r];
        }
    }
    if (nax == 2 && six[0] && six[1]) {
        const int t = T.nt++;
        T.c[t] = Scalar(1) / 144;
        const int sg[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        for (int e = 0; e < 4; ++e) {
            const int r = add_target(axl[0], sg[e][0], axl[1], sg[e][1]);
            T.Lu[t][r] = T.La[t][r] = Scalar(0.25 * sg[e][0] * sg[e][1]);
        }
    }
    // Velocity samples: the targets at the velocity order, or with the
    // sixth-order correction u_0 at order 6 and the corrections' samples
    // (every target, order 4) after it.
    split = g.product == 2 && (six[0] || six[1]);
    P.nu = split ? P.n + 1 : P.n;
    for (int qv = 0; qv < P.nu; ++qv) {
        const int r = split ? (qv == 0 ? 0 : qv - 1) : qv;
        for (int a = 0; a < 3; ++a) P.uq[qv][a] = P.q[r][a];
        P.uo[qv] = split && qv > 0 ? 1 : g.vel_order;
    }
}

// ---------------------------------------------------------------- derivatives with a mixing ratio

// The targets of a block stencil at a face: the face and its neighbours along the product axes.
struct BlockLayout {
    int n = 1;       // 1, 3 or 5
    int q[5][3] = {};
    int nax = 0;
    int pax[2] = {}; // the product axes
    Scalar k[2] = {}; // their product terms
};

// The indices along each axis that a block from a cell at its face sigma / 2
// along b may read: the cells inside the domain, and along b also the cells
// beyond the wall upstream of the face (exterior values: inflow data, as for
// the pencils). Periodic axes are unbounded.
struct BlockRange {
    int lo[3] = {-1 << 28, -1 << 28, -1 << 28};
    int hi[3] = {1 << 28, 1 << 28, 1 << 28};
    bool inside(int a, int j) const { return j >= lo[a] && j <= hi[a]; }
};

BlockRange block_range(const IxGrid& g, const IxDir& d, int sigma)
{
    BlockRange r;
    for (int a = 0; a < g.n; ++a) {
        if (g.periodic[a]) continue;
        const int top = ((d.a_mask >> a) & 1u) ? g.N[a] - 1 : g.N[a];
        if (a != d.b || sigma < 0) r.lo[a] = 0;
        if (a != d.b || sigma > 0) r.hi[a] = top;
    }
    return r;
}

// The smallest shift along a that keeps the cells j - L .. j + L in range.
int block_shift(const BlockRange& r, int a, int j, int L)
{
    if (j - L < r.lo[a]) return r.lo[a] - (j - L);
    if (j + L > r.hi[a]) return r.hi[a] - (j + L);
    return 0;
}

// True if index j along axis a is a cell of the orientation of d's cells inside the domain.
bool block_inside(const IxGrid& g, const IxDir& d, int a, int j)
{
    if (a >= g.n || g.periodic[a]) return true;
    const int hi = ((d.a_mask >> a) & 1u) ? g.N[a] - 1 : g.N[a];
    return j >= 0 && j <= hi;
}

Scalar ipow(Scalar x, int e)
{
    Scalar r = 1;
    for (int i = 0; i < e; ++i) r *= x;
    return r;
}

// The functional of monomial i at the face of C: the point sigma / 2 along
// b, the average over [-1/2, 1/2] along the axes of T, the point 0 along the
// others; with dax >= 0 the derivative along dax (an axis of T) at 0.
Scalar block_functional(const IxGrid& g, int i, int b, int sigma, unsigned span, int dax)
{
    Scalar w = 1;
    for (int a = 0; a < g.n; ++a) {
        const int e = g.blk_exp[i][a];
        if (a == dax) w *= e == 1 ? Scalar(1) : Scalar(0);
        else if (a == b) w *= ipow(Scalar(0.5) * Scalar(sigma), e);
        else if ((span >> a) & 1u) w *= (e % 2 != 0) ? Scalar(0) : ipow(Scalar(0.5), e) / Scalar(e + 1);
        else w *= e == 0 ? Scalar(1) : Scalar(0);
        if (w == Scalar(0)) return w;
    }
    return w;
}

enum BlockMode : int { BlockUpwind = 0, BlockLinear = 1, BlockWeno3 = 2, BlockWeno5 = 3, BlockLimited = 4 };

// The TENO selection of the block stencils (WeightsTeno) over K candidates
// with linear weights d, indicators beta and global indicator tau: gamma_k
// = (C + tau / (beta_k + eps))^q, chi_k = gamma_k / sum gamma, delta_k = 0
// if chi_k < C_T else 1 (or the smooth cutoff), w_k = d_k delta_k / sum d
// delta. Candidate `keep` is never cut (the lowest level of the nested
// multi-resolution candidates; -1: the smoothest candidate), so something
// is left whatever C_T. Normalized weights in o.
void block_teno(const IxGrid& g, int K, const Scalar* d, const LNum* beta, LNum tau, LNum eps, int keep, LNum* o)
{
    LNum x[15], xmax = 0;
    for (int k = 0; k < K; ++k) {
        x[k] = LNum(Scalar(g.gam_c)) + tau / (beta[k] + eps);
        xmax = ad::max(xmax, x[k]);
    }
    LNum chi[15], gs = 0;
    for (int k = 0; k < K; ++k) {
        chi[k] = cs_pow(x[k] / xmax, g.gam_q);
        gs += chi[k];
    }
    // The cutoff as selects; candidate `keep` (keep < 0: the first
    // largest x, as the comparisons below pick it) is never cut.
    const LNum ct = LNum(Scalar(g.teno_ct));
    LNum sum = 0;
    for (int k = 0; k < K; ++k) {
        const LNum c = chi[k] / gs;
        const LNum cut = !g.teno_smooth ? ad::select(c - ct, LNum(1), LNum(0))
                                       : ad::select(-c, LNum(0), LNum(1) / (LNum(1) + cs_pow(ct / c, g.teno_s)));
        LNum delta = cut;
        if (keep >= 0) {
            if (k == keep) delta = 1;
        } else {
            LNum r = 1;
            for (int j = K - 1; j > k; --j) r = ad::select(x[k] - x[j], r, cut);
            for (int j = k - 1; j >= 0; --j) r = ad::select(x[j] - x[k], cut, r);
            delta = r;
        }
        o[k] = LNum(d[k]) * delta;
        sum += o[k];
    }
    for (int k = 0; k < K; ++k) o[k] /= sum;
    return;
}

// The weight-rule hook of the multi-resolution blocks (Zhu and Shu 2018):
// the normalized nonlinear weights o of K = 2 or 3 nested candidates with
// linear weights gam and smoothness indicators beta.
// - WeightsJiangShu, their published rule: gam_k (1 + tau / (beta_k + eps))
//   with tau the squared difference of the indicators (K = 2) or the
//   squared mean of |beta_K - beta_k| (K = 3). tau is quartic in the data
//   and beta quadratic: not scale invariant.
// - WeightsZ: gam_k (1 + (tau / (beta_k + eps))^p) with tau = |beta_2 -
//   beta_1| (K = 2) or the mean of |beta_3 - beta_k| (K = 3), unsquared:
//   scale invariant (for eps small against beta), as the Z weights of the
//   pencils.
// - WeightsTeno: block_teno() with the tau of WeightsZ, the constant
//   candidate q_1 always kept.
void mr_block_weights(const IxGrid& g, int K, const Scalar* gam, const LNum* beta, LNum eps, LNum* o)
{
    LNum w[3], ws = 0;
    switch (g.weights) {
    case WeightsZ:
    case WeightsTeno: {
        const LNum tau = K == 2 ? ad::abs(beta[1] - beta[0])
                               : LNum(0.5) * (ad::abs(beta[2] - beta[0]) + ad::abs(beta[2] - beta[1]));
        if (g.weights == WeightsTeno) {
            block_teno(g, K, gam, beta, tau, eps, 0, o);
            return;
        }
        for (int k = 0; k < K; ++k) w[k] = LNum(gam[k]) * (LNum(1) + cs_pow(tau / (beta[k] + eps), g.z_power));
        break;
    }
    default: {
        LNum tau;
        if (K == 2) tau = (beta[1] - beta[0]) * (beta[1] - beta[0]);
        else {
            tau = LNum(0.5) * (ad::abs(beta[2] - beta[0]) + ad::abs(beta[2] - beta[1]));
            tau *= tau;
        }
        for (int k = 0; k < K; ++k) w[k] = LNum(gam[k]) * (LNum(1) + tau / (beta[k] + eps));
        break;
    }
    }
    for (int k = 0; k < K; ++k) ws += w[k];
    for (int k = 0; k < K; ++k) o[k] = w[k] / ws;
}

// The effective weights W of the multi-resolution candidates q_1, q_2 (K =
// 2) and q_3 (K = 3) in the face density: the nonlinear weights of the
// nested p_l (mr_block_weights()) with beta_1 from the slopes of
// the cell and the indicators b2, b3 of q_2, q_3.
void mr_block_combination(const IxGrid& g, int K, LNum b1, LNum b2, LNum b3, LNum eps, LNum* W)
{
    const Scalar g12 = Scalar(1) / 11, g22 = Scalar(10) / 11;
    if (K == 2) {
        const Scalar gam[2] = {g12, g22};
        const LNum beta[2] = {b1, b2};
        LNum o[2];
        mr_block_weights(g, 2, gam, beta, eps, o);
        W[0] = o[0] - o[1] * LNum(g12) / LNum(g22);
        W[1] = o[1] / LNum(g22);
        W[2] = 0;
        return;
    }
    const Scalar g13 = Scalar(1) / 111, g23 = Scalar(10) / 111, g33 = Scalar(100) / 111;
    const Scalar gam[3] = {g13, g23, g33};
    const LNum beta[3] = {b1, b2, b3};
    LNum o[3];
    mr_block_weights(g, 3, gam, beta, eps, o);
    W[2] = o[2] / LNum(g33);
    W[1] = o[1] / LNum(g22) - o[2] * LNum(g23) / LNum(g33 * g22);
    W[0] = o[0] - o[1] * LNum(g12) / LNum(g22) - o[2] * LNum(g13) / LNum(g33) + o[2] * LNum(g23) * LNum(g12) / LNum(g33 * g22);
}

// Dumbser-Kaeser directional WENO on blocks (ExtrusionStencil::Directional):
// the candidates are the degree-2L polynomials on the central block and on
// the 2n one-sided blocks shifted by +-L along each axis (shifts clamped to
// stay in range at walls), all matching the cell C exactly. Weights
// lambda_s / (sigma_s + eps)^4 with lambda = 1e5 for the central block and 1
// for the others, sigma_s = beta(p_s) (Dumbser and Kaeser, J. Comput. Phys.
// 221, 2007). The cells of all candidates form one list (a cross of blocks).
// With sector candidates (ExtrusionStencil::Sector, IxGrid::blk_dir 2) the
// one-sided blocks are the 2^n corner blocks shifted by +-L along every axis
// (the finite-volume TENO of Ji, Fu et al. uses such sectors), and the list
// is the (4L + 1)^n cube. Weight rules: dk_block_weights().
inline constexpr Scalar dk_central_weight = 1e5;
inline constexpr int dk_power = 4;

// The weight-rule hook of the directional blocks: the normalized weights o
// of the ns candidates (0 the central block) with indicators sigma_s and
// epsilon eps; linear weights lambda_s = 1e5 for the central block and 1 for
// the others.
// - WeightsJiangShu, Dumbser and Kaeser's lambda_s / (sigma_s + eps)^4.
// - WeightsZ: lambda_s (1 + (tau / (sigma_s + eps))^p), tau the mean of
//   |sigma_s - sigma_0| over the one-sided candidates.
// - WeightsTeno: block_teno() with that tau over lambda_s (the smoothest
//   candidate always kept).
void dk_block_weights(const IxGrid& g, int ns, const LNum* sigma, LNum eps, LNum* o)
{
    Scalar lam[15];
    for (int s = 0; s < ns; ++s) lam[s] = s == 0 ? dk_central_weight : Scalar(1);
    LNum tau = 0;
    for (int s = 1; s < ns; ++s) tau += ad::abs(sigma[s] - sigma[0]);
    tau /= LNum(Scalar(ns > 1 ? ns - 1 : 1));
    LNum sum = 0;
    switch (g.weights) {
    case WeightsTeno: {
        Scalar ls = 0;
        for (int s = 0; s < ns; ++s) ls += lam[s];
        for (int s = 0; s < ns; ++s) lam[s] /= ls;
        block_teno(g, ns, lam, sigma, tau, eps, -1, o);
        return;
    }
    case WeightsZ:
        for (int s = 0; s < ns; ++s) {
            o[s] = LNum(lam[s]) * (LNum(1) + cs_pow(tau / (sigma[s] + eps), g.z_power));
            sum += o[s];
        }
        break;
    default:
        for (int s = 0; s < ns; ++s) {
            const LNum sg = sigma[s] + eps;
            LNum den = 1;
            for (int r = 0; r < dk_power; ++r) den *= sg;
            o[s] = LNum(lam[s]) / den;
            sum += o[s];
        }
        break;
    }
    for (int s = 0; s < ns; ++s) o[s] /= sum;
}

// The targets at the face p: the face and its neighbours along the product axes, with the product terms k.
void block_layout(const IxGrid& g, const IxGroup& gr, const int* p, BlockLayout& P)
{
    for (int a = 0; a < 3; ++a) P.q[0][a] = p[a];
    int nax = 0;
    for (int ax = 0; ax < g.n && nax < 2; ++ax) {
        if (!product_axis(g, gr, p, ax)) continue;
        for (int s2 = 0; s2 < 2; ++s2) {
            int* t = P.q[1 + 2 * nax + s2];
            for (int a = 0; a < 3; ++a) t[a] = p[a];
            t[ax] += s2 == 0 ? 1 : -1;
        }
        P.k[nax] = product_term(g, gr, p, ax, Scalar(1));
        P.pax[nax] = ax;
        ++nax;
    }
    P.nax = nax;
    P.n = 1 + 2 * nax;
}

// The blend of a face density f toward the upwind density a: the largest
// theta in [0, 1] with theta f + (1 - theta) a in [0, kappa a] (0 if a <= 0).
LNum block_positive(Real kappa, const LNum& f, const LNum& a)
{
    const LNum above = ad::select(LNum(Scalar(kappa)) * a - f, LNum(1), LNum(Scalar(kappa - 1)) * a / (f - a));
    return ad::select(-a, LNum(0), ad::select(f, above, a / (a - f)));
}

struct TopologyInfo {
    int N[3] = {1, 1, 1};
    int periodic[3] = {1, 1, 1};
    int width = 1;
};

template <int Dim>
bool topology_info(const declib::Topology& t, TopologyInfo& info)
{
    const auto* st = dynamic_cast<const stag::Topology<Dim>*>(&t);
    if (!st) return false;
    for (int a = 0; a < Dim; ++a) {
        info.N[a] = static_cast<int>(st->options().cells[a]);
        info.periodic[a] = st->periodic(a) ? 1 : 0;
    }
    info.width = st->stencil_width();
    return true;
}

const stag::detail::StagCellField& stag_field(const CellField& f)
{
    const auto* s = dynamic_cast<const stag::detail::StagCellField*>(&f);
    if (!s) throw TypeError("interior product: geometry is not a structured-grid geometry");
    return *s;
}

// Spacing along axis a of a rectilinear geometry, 0 for any other.
Real uniform_spacing(const Geometry& g, int a)
{
    if (const auto axes = stag::axis_grids(g)) return (*axes)[a].h;
    return 0;
}

// Storage mask of the cell with form axes F on `complex`.
unsigned storage_of(unsigned F, Complex complex, int n) { return complex == Complex::Primal ? F : stag::complement(F, n); }

} // namespace

void InteriorKernel::set_reference(IxReference ref)
{
    if (ref.kind == RefNone) return;
    if (!ref.form || (ref.kind == RefRatio && !ref.carrier))
        throw Error("interior product: incomplete reference state for the limiter");
    grid_.refkind = ref.kind;
    reference_ = std::move(ref);
}

void InteriorKernel::set_limiter(const IxLimiter& lim)
{
    grid_.bound = lim.bound;
    grid_.kappa = lim.kappa;
    grid_.car_unit = lim.unit ? 1 : 0;
    grid_.ratio = lim.carrier || lim.unit ? lim.ratio : RatioNone;
    grid_.near = lim.near;
    grid_.ratio_lo = lim.lo;
    grid_.ratio_hi = lim.hi;
    grid_.ratio_c = lim.c;
    grid_.ratio_relax = lim.relax;
    if (lim.bound == BoundSmooth) { // the widening reads the four edges around the face's vertex
        grid_.slot_lo = std::min(grid_.slot_lo, ix_left - 1);
        grid_.slot_hi = std::max(grid_.slot_hi, ix_right + 1);
    }
    if (lim.ratio == RatioSmooth) { // the widening reads two cells beyond the face's
        grid_.slot_lo = std::min(grid_.slot_lo, ix_left - 2);
        grid_.slot_hi = std::max(grid_.slot_hi, ix_right + 2);
    }
    carrier_ = lim.unit ? nullptr : lim.carrier;
}

InteriorKernel::InteriorKernel(IxGrid grid, std::vector<IxGroup> groups, DM xdm, DM adm, DM tdm, Vec mx, Vec ma,
                               Vec mt, std::shared_ptr<_p_Vec> jinv, std::shared_ptr<_p_Vec> owned_mx,
                               std::shared_ptr<const BlockTables> blocks, std::vector<RtEntry> recon_tables,
                               std::shared_ptr<_p_Vec> owned_ma)
    : grid_(grid), groups_(std::move(groups)), xdm_(xdm), adm_(adm), tdm_(tdm), mx_(mx), ma_(ma), mt_(mt),
      jinv_(std::move(jinv)), owned_mx_(std::move(owned_mx)), owned_ma_(std::move(owned_ma)),
      blocks_(std::move(blocks))
{
    if (!recon_tables.empty()) {
        recon_ = std::make_shared<const std::vector<RtEntry>>(std::move(recon_tables));
        grid_.rt = recon_->data();
    }
}

void InteriorKernel::set_indicator_table(std::shared_ptr<_p_Vec> table)
{
    ind_ = std::move(table);
    grid_.ind_phys = ind_ ? 1 : 0;
}

Vec InteriorKernel::inverse_jacobian(int b, bool exterior) const
{
    auto& v = jinv_axes_[static_cast<std::size_t>(b + (exterior ? 3 : 0))];
    if (v) return v.get();
    Vec x;
    DECLIB_PETSC(DMCreateLocalVector(xdm_, &x));
    v = std::shared_ptr<_p_Vec>(x, [](Vec y) { VecDestroy(&y); });
    PetscInt size = 0;
    DECLIB_PETSC(VecGetLocalSize(x, &size));
    PetscScalar* to = nullptr;
    const PetscScalar* from = nullptr;
    DECLIB_PETSC(VecGetArray(x, &to));
    DECLIB_PETSC(VecGetArrayRead(jinv_.get(), &from));
    const PetscInt base = exterior ? 3 * size : 0;
    for (PetscInt i = 0; i < size; ++i) to[i] = from[base + 3 * i + b];
    DECLIB_PETSC(VecRestoreArrayRead(jinv_.get(), &from));
    DECLIB_PETSC(VecRestoreArray(x, &to));
    return x;
}

bool InteriorKernel::limits_faces() const noexcept
{
    return limit_kind(grid_) &&
           (grid_.bound != BoundNone || (grid_.ratio != RatioNone && (carrier_ != nullptr || grid_.car_unit)));
}

bool InteriorKernel::reads_epsilon() const noexcept
{
    const IxGrid& g = grid_;
    if (g.kind < ReconWeno3 || g.kind == ReconLimited) return false;
    if (g.kind != ReconMP5 && g.kind != ReconPPM) return true;
    if (g.irregular) return true;
    for (int a = 0; a < g.n; ++a)
        if (!g.periodic[a]) return true;
    return false;
}

namespace {

// Moment of x^m for a functional at position y: the point value, or the
// average over [y - 1/2, y + 1/2].
double moment(bool average, double y, int m)
{
    if (!average) return std::pow(y, m);
    return (std::pow(y + 0.5, m + 1) - std::pow(y - 0.5, m + 1)) / (m + 1);
}

// Centered one-dimensional interpolation of order `order` from sources (point
// values or unit averages, centred at integer + ds) to a target (point value
// or unit average, centred at integer + dt), in index units. The weights are
// exact for polynomials of degree < order.
void axis_stencil(int order, bool source_average, bool target_average, double ds, double dt, int& lo, int& cnt,
                  Scalar* w)
{
    if (source_average == target_average && ds == dt) {
        lo = 0;
        cnt = 1;
        w[0] = 1;
        return;
    }
    // Source j sits at j + ds - dt relative to the target, so the offsets
    // run symmetric around it.
    const double shift = ds - dt;
    if (shift == 0) {
        cnt = order - 1;
        lo = -(cnt - 1) / 2;
    } else {
        cnt = order;
        lo = shift > 0 ? -order / 2 : -order / 2 + 1;
    }
    double A[ix_vel_pts][ix_vel_pts + 1];
    for (int m = 0; m < cnt; ++m) {
        for (int q = 0; q < cnt; ++q) A[m][q] = moment(source_average, lo + q + shift, m);
        A[m][cnt] = moment(target_average, 0.0, m);
    }
    for (int col = 0; col < cnt; ++col) {
        int piv = col;
        for (int r = col + 1; r < cnt; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        for (int q = 0; q <= cnt; ++q) std::swap(A[col][q], A[piv][q]);
        for (int r = 0; r < cnt; ++r) {
            if (r == col) continue;
            const double f = A[r][col] / A[col][col];
            for (int q = col; q <= cnt; ++q) A[r][q] -= f * A[col][q];
        }
    }
    for (int q = 0; q < cnt; ++q) w[q] = Scalar(A[q][cnt] / A[q][q]);
}

} // namespace

namespace {

// Reference coordinate along axis G of the centre of the cell at index i
// that extends along the axis or not, on `complex`. Dual cells beyond a wall
// that do not extend along it: the extended boundary cells, in the wall, for
// the values; outside (as Geometry::de_rham_exterior integrates them) for the
// exterior values. Cut dual cells: the centre of the whole cell (the kernel
// reads them whole).
// Extent along axis b of the cell behind a slot at index j, as density()
// sets it on irregular axes: whole cells, the inner part of a cut dual cell
// on a dual-uniform axis, and beyond its walls cells of width h in a row.
void slot_extent(const IxGrid& g, int b, int alpha_dual, int j, Real& lo, Real& hi)
{
    const stag::AxisGrid& G = g.ax[b];
    const int N = g.N[b];
    const bool shift_out = G.dual_uniform() && alpha_dual != 0;
    if (shift_out && (j < 0 || j > N)) {
        lo = j < 0 ? G.origin + j * G.h : G.origin + G.length + (j - N - 1) * G.h;
        hi = lo + G.h;
        return;
    }
    stag::detail::cell_extent(G, j, true, alpha_dual != 0, true, lo, hi);
    if (shift_out && classify(g, b, j, false, true) == IxHalf) stag::detail::cell_extent(G, j, true, true, false, lo, hi);
}

// The table entry of a face from the extents of its slots, the face position
// xf, the uniform width h and the side of the domain (inward, see IxCell).
// Gauss-Legendre nodes and weights on [-1, 1] with m points (Newton on the
// Legendre polynomial).
void gauss_legendre(int m, Real* x, Real* w)
{
    for (int i = 0; i < m; ++i) {
        double z = std::cos(M_PI * (i + 0.75) / (m + 0.5)), dp = 0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1, p1 = z;
            for (int k = 2; k <= m; ++k) {
                const double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            if (m == 1) p0 = 1, p1 = z;
            dp = m * (z * p1 - p0) / (z * z - 1);
            const double dz = p1 / dp;
            z -= dz;
            if (std::abs(dz) < 1e-16) break;
        }
        x[i] = Real(z);
        w[i] = Real(2 / ((1 - z * z) * dp * dp));
    }
}

// The tables of candidate set `cset` (see RtCands) for one side, from the
// cell extents behind the offsets (S maps an offset to its slot) and the
// face xf; um and D the centre and width of the upwind cell.
template <class SlotOf>
void make_cand_tables(int cset, const Real* lo, const Real* hi, Real xf, Real um, Real D, SlotOf S, RtCands& T)
{
    using stag::detail::moment_weights;
    const CandSet cs = cand_set(cset);
    auto poly = [&](int j0, int cnt, int deriv, Real x, Real* w) {
        Real l[ix_slots], u[ix_slots];
        for (int q = 0; q < cnt; ++q) {
            l[q] = lo[S(j0 + q)];
            u[q] = hi[S(j0 + q)];
        }
        return moment_weights(cnt, l, u, x, x, deriv, w);
    };
    T.ok = 1;
    for (int k = 0; k < cs.nc; ++k)
        if (!poly(cs.lo[k], cs.r[k], 0, xf, T.C[k])) T.ok = 0;
    const int nb = cs.bhi - cs.blo + 1;
    Real W[cs_max_b];
    if (!poly(cs.blo, nb, 0, xf, W)) T.ok = 0;
    // Linear weights: least squares on sum_k d_k C_k = W over the big
    // stencil (consistent on uniform cells), checked afterwards.
    double A[cs_max_b][cs_max_k] = {};
    for (int k = 0; k < cs.nc; ++k)
        for (int q = 0; q < cs.r[k]; ++q) A[cs.lo[k] + q - cs.blo][k] = T.C[k][q];
    double N[cs_max_k][cs_max_k + 1] = {};
    for (int a = 0; a < cs.nc; ++a) {
        for (int b = 0; b < cs.nc; ++b)
            for (int j = 0; j < nb; ++j) N[a][b] += A[j][a] * A[j][b];
        for (int j = 0; j < nb; ++j) N[a][cs.nc] += A[j][a] * W[j];
    }
    for (int col = 0; col < cs.nc; ++col) {
        int piv = col;
        for (int r = col + 1; r < cs.nc; ++r)
            if (std::abs(N[r][col]) > std::abs(N[piv][col])) piv = r;
        for (int q = 0; q <= cs.nc; ++q) std::swap(N[col][q], N[piv][q]);
        if (N[col][col] == 0) {
            T.ok = 0;
            break;
        }
        for (int r = 0; r < cs.nc; ++r) {
            if (r == col) continue;
            const double f = N[r][col] / N[col][col];
            for (int q = col; q <= cs.nc; ++q) N[r][q] -= f * N[col][q];
        }
    }
    double wmax = 0;
    for (int j = 0; j < nb; ++j) wmax = std::max(wmax, std::abs(double(W[j])));
    for (int k = 0; k < cs.nc && T.ok; ++k) {
        T.d[k] = Real(N[k][cs.nc] / N[k][k]);
        if (!(T.d[k] > 0)) T.ok = 0;
    }
    for (int j = 0; j < nb && T.ok; ++j) {
        double r = -double(W[j]);
        for (int k = 0; k < cs.nc; ++k) r += A[j][k] * double(T.d[k]);
        if (std::abs(r) > 1e-10 * wmax) T.ok = 0;
    }
    // Indicator matrices over the upwind cell, by 7-point Gauss quadrature
    // (exact for the big stencil of 8 cells).
    Real gx[7], gw[7];
    gauss_legendre(7, gx, gw);
    auto indicator = [&](int j0, int cnt, Real* B, int ld) {
        for (int l = 1; l < cnt; ++l) {
            const Real scale = std::pow(D, 2 * l - 1) * D * Real(0.5);
            for (int qp = 0; qp < 7; ++qp) {
                Real w[ix_slots];
                if (!poly(j0, cnt, l, um + Real(0.5) * D * gx[qp], w)) T.ok = 0;
                for (int q = 0; q < cnt; ++q)
                    for (int q2 = 0; q2 < cnt; ++q2) B[q * ld + q2] += scale * gw[qp] * w[q] * w[q2];
            }
        }
    };
    for (int k = 0; k < cs.nc; ++k) indicator(cs.lo[k], cs.r[k], &T.B[k][0][0], cs_max_r);
    if (cset != CandTeno5) indicator(cs.blo, nb, &T.Bb[0][0], cs_max_b);
}

// The tables of adaptive-order scheme `ao` (see AoTables) for one side,
// with the linear weights gamma_Hi = hi and gamma_Lo = lo; arguments as for
// make_cand_tables().
template <class SlotOf>
void make_ao_tables(Real ghi, Real glo, const Real* lo, const Real* hi, Real xf, Real um, Real D, SlotOf S, AoTables& T)
{
    using stag::detail::moment_weights;
    // Weights over the five cells -2..2 of the polynomial matching the cells
    // j0 .. j0 + cnt - 1: its value at xf (deriv 0) or derivative at x.
    auto poly = [&](int j0, int cnt, int deriv, Real x, Real* w5) {
        Real l[ix_slots], u[ix_slots], w[ix_slots];
        for (int q = 0; q < cnt; ++q) {
            l[q] = lo[S(j0 + q)];
            u[q] = hi[S(j0 + q)];
        }
        for (int q = 0; q < 5; ++q) w5[q] = 0;
        const bool good = moment_weights(cnt, l, u, x, x, deriv, w);
        for (int q = 0; q < cnt; ++q) w5[j0 + q + 2] = w[q];
        return good;
    };
    // The components (first cell, cell count) and linear weights.
    int j0[ao_max_k] = {}, cnt[ao_max_k] = {};
    T.ok = 1;
    T.nk = 4;
    j0[0] = -2, cnt[0] = 5;
    for (int k = 1; k < 4; ++k) j0[k] = k - 3, cnt[k] = 3;
    T.gam[0] = ghi;
    T.gam[2] = (1 - ghi) * glo;
    T.gam[1] = T.gam[3] = (1 - ghi) * (1 - glo) / 2;
    for (int k = 0; k < T.nk; ++k)
        if (!poly(j0[k], cnt[k], 0, xf, T.c[k])) T.ok = 0;
    // Derivative weights of the polynomial whose indicator component k uses.
    auto deriv = [&](int k, int l, Real x, Real* w5) { poly(j0[k], cnt[k], l, x, w5); };
    // Indicator matrices over the upwind cell (7-point Gauss quadrature).
    Real gx[7], gw[7];
    gauss_legendre(7, gx, gw);
    for (int k = 0; k < T.nk; ++k) {
        const int lmax = cnt[k] - 1;
        for (int l = 1; l <= lmax; ++l) {
            const Real scale = std::pow(D, 2 * l - 1) * D * Real(0.5);
            for (int qp = 0; qp < 7; ++qp) {
                Real w[5];
                deriv(k, l, um + Real(0.5) * D * gx[qp], w);
                for (int q = 0; q < 5; ++q)
                    for (int q2 = 0; q2 < 5; ++q2) T.B[k][q][q2] += scale * gw[qp] * w[q] * w[q2];
            }
        }
    }
}

RtEntry make_recon_entry(const Real* lo, const Real* hi, Real xf, Real h, int inward, const IxGrid& g)
{
    const int cset = g.cset;
    using stag::detail::moment_weights;
    RtEntry E;
    for (int side = 0; side < 2; ++side) {
        const bool right = side == 1;
        RtSide& T = E.side[side];
        auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
        const Real ul = lo[S(0)], uh = hi[S(0)], um = Real(0.5) * (ul + uh);
        T.D = uh - ul;
        // Weights of the polynomial matching the cells j0 .. j0 + cnt - 1: at
        // the face, its derivative of order deriv at x (deriv > 0).
        auto poly = [&](int j0, int cnt, int deriv, Real x, Real* w) {
            Real l[ix_slots], u[ix_slots];
            for (int q = 0; q < cnt; ++q) {
                l[q] = lo[S(j0 + q)];
                u[q] = hi[S(j0 + q)];
            }
            moment_weights(cnt, l, u, x, x, deriv, w);
        };
        // The presets, in the arithmetic of their literal formulas.
        Real W[2 * rt_max_r - 1];
        for (int k = 0; k < 3; ++k) {
            poly(k - 2, 3, 0, xf, T.c5[k]);
            poly(k - 2, 3, 1, um, T.w51[k]);
            poly(k - 2, 3, 2, um, T.w52[k]);
        }
        poly(-2, 5, 0, xf, W);
        T.d5[0] = W[0] / T.c5[0][0];
        T.d5[2] = W[4] / T.c5[2][2];
        T.d5[1] = Real(1) - T.d5[0] - T.d5[2];
        for (int k = 0; k < 2; ++k) {
            poly(k - 1, 2, 0, xf, T.c3[k]);
            poly(k - 1, 2, 1, um, T.w31[k]);
        }
        poly(-1, 3, 0, xf, W);
        T.d3[0] = W[0] / T.c3[0][0];
        T.d3[1] = Real(1) - T.d3[0];
        poly(-1, 2, 0, xf, T.e2);
        // The WENO family: candidate weights, linear weights by forward
        // substitution on the first r cells of the big stencil, and the
        // indicator matrices by 3-point Gauss quadrature over the upwind cell
        // (exact up to r = 4).
        const Real gx[3] = {-std::sqrt(Real(0.6)), 0, std::sqrt(Real(0.6))};
        const Real gw[3] = {Real(5) / 18, Real(8) / 18, Real(5) / 18};
        for (int r = 2; r <= rt_max_r; ++r) {
            RtLevel& L = T.lev[r - 2];
            for (int k = 0; k < r; ++k) poly(k - r + 1, r, 0, xf, L.C[k]);
            poly(1 - r, 2 * r - 1, 0, xf, W);
            for (int m = 0; m < r; ++m) {
                Real rest = W[m];
                for (int k = 0; k < m; ++k) rest -= L.d[k] * L.C[k][m - k];
                L.d[m] = L.C[m][0] != Real(0) ? rest / L.C[m][0] : Real(0);
            }
            for (int k = 0; k < r; ++k)
                for (int l = 1; l < r; ++l) {
                    const Real scale = std::pow(T.D, 2 * l - 1) * T.D;
                    for (int qp = 0; qp < 3; ++qp) {
                        Real w[ix_slots];
                        poly(k - r + 1, r, l, um + Real(0.5) * T.D * gx[qp], w);
                        for (int q = 0; q < r; ++q)
                            for (int q2 = 0; q2 < r; ++q2) L.B[k][q][q2] += scale * gw[qp] * w[q] * w[q2];
                    }
                }
        }
        if (cset != CandNone) make_cand_tables(cset, lo, hi, xf, um, T.D, S, T.tc);
        if (g.ao != AoNone) make_ao_tables(g.ao_hi, g.ao_lo, lo, hi, xf, um, T.D, S, T.ao);
    }
    // The centered reconstructions of order 4 and 6.
    {
        Real l6[6], u6[6];
        for (int q = 0; q < 6; ++q) {
            l6[q] = lo[ix_left - 2 + q];
            u6[q] = hi[ix_left - 2 + q];
        }
        E.c4ok = moment_weights(4, l6 + 1, u6 + 1, xf, xf, 0, E.cw4) ? 1 : 0;
        E.c6ok = moment_weights(6, l6, u6, xf, xf, 0, E.cw6) ? 1 : 0;
    }
    // The centered reconstruction next to irregular cells.
    const int s3 = inward > 0 ? ix_right + 1 : ix_left - 1;
    const Real l3[3] = {lo[ix_left], lo[ix_right], lo[s3]}, u3[3] = {hi[ix_left], hi[ix_right], hi[s3]};
    E.c3ok = moment_weights(3, l3, u3, xf, xf, 0, E.cw3, h * h / 6) ? 1 : 0;
    E.c2ok = moment_weights(2, l3, u3, xf, xf, 0, E.cw2) ? 1 : 0;
    return E;
}

// The reconstruction tables of a kernel (see RtEntry): the uniform grid
// first, then on every bounded axis with irregular cells the faces near
// each wall whose slots reach them, keyed by the index jL of their left
// neighbour (left_off from the target, the same for every direction).
std::vector<RtEntry> make_recon_tables(IxGrid& g, int alpha_dual, int left_off)
{
    std::vector<RtEntry> t;
    Real lo[ix_slots], hi[ix_slots];
    for (int m = 0; m < ix_slots; ++m) {
        lo[m] = Real(m - ix_left - 1);
        hi[m] = lo[m] + 1;
    }
    t.push_back(make_recon_entry(lo, hi, 0, 1, 1, g));
    for (int b = 0; b < g.n; ++b) {
        const stag::AxisGrid& G = g.ax[b];
        if (!G.irregular()) continue;
        const int N = g.N[b];
        const int reach = G.shifted() ? 3 : 1;
        // Targets have indices 0..N along b, so jL = p + left_off lies in -1..N.
        const int ranges[2][2] = {{-1, reach - g.slot_lo + ix_left}, {N - reach - g.slot_hi + ix_left, N}};
        for (int s = 0; s < 2; ++s) {
            const int j0 = ranges[s][0], j1 = std::max(ranges[s][0], ranges[s][1]);
            g.rt_lo[b][s] = j0;
            g.rt_cnt[b][s] = j1 - j0 + 1;
            g.rt_off[b][s] = static_cast<int>(t.size());
            for (int jL = j0; jL <= j1; ++jL) {
                for (int m = 0; m < ix_slots; ++m) slot_extent(g, b, alpha_dual, jL + m - ix_left, lo[m], hi[m]);
                const int p = jL - left_off;
                const Real xf = alpha_dual ? G.centre(p) : G.vertex(p);
                t.push_back(make_recon_entry(lo, hi, xf, G.h, 2 * p < N ? 1 : -1, g));
            }
        }
    }
    return t;
}

// The centered reconstruction reads a third cell next to irregular cells (recon_centered()), two cells from the
// target: on one side of it that is beyond a single ghost layer. Throws if a rank holds so few cells at a wall that
// it computes such a face without having that cell; with a formula of its own there, the result would depend on the
// number of ranks. Every rank comes to the same answer. dm: the DMStag of the form (its ghost layers and partition).
void require_third_cells(const IxGrid& g, const std::vector<RtEntry>& tables, DM dm, int alpha_dual, int left_off)
{
    PetscInt width = 0, ranks[3] = {1, 1, 1};
    const PetscInt* sizes[3] = {nullptr, nullptr, nullptr};
    DECLIB_PETSC(DMStagGetStencilWidth(dm, &width));
    DECLIB_PETSC(DMStagGetNumRanks(dm, &ranks[0], &ranks[1], &ranks[2]));
    DECLIB_PETSC(DMStagGetOwnershipRanges(dm, &sizes[0], &sizes[1], &sizes[2]));
    for (int b = 0; b < g.n; ++b) {
        if (!g.ax[b].irregular() || ranks[b] == 1) continue;
        const int N = g.N[b];
        const int last = alpha_dual ? N : N - 1; // the last cell of the form along b
        for (int s = 0; s < 2; ++s)
            for (int q = 0; q < g.rt_cnt[b][s]; ++q) {
                const int jL = g.rt_lo[b][s] + q, p = jL - left_off;
                const int third = 2 * p < N ? jL + 2 : jL - 1;
                const RtEntry& E = tables[static_cast<std::size_t>(g.rt_off[b][s] + q)];
                if (p < 0 || p > N || third < 0 || third > last || !E.c3ok || std::abs(E.cw3[2]) < Real(1e-12)) continue;
                PetscInt start = 0;
                int r = 0;
                while (r + 1 < ranks[b] && p >= start + sizes[b][r]) start += sizes[b][r++];
                if (third < start - width || (r + 1 < ranks[b] && third >= start + sizes[b][r] + width))
                    throw Error("interior product: next to the walls of a grid whose cells differ in width there, the "
                                "centered reconstruction reads two cells from a face, and a rank has only " +
                                std::to_string(sizes[b][r]) + " cells along axis " + std::to_string(b) + " and " +
                                std::to_string(width) + " ghost layer(s); create the topology with a stencil_width of "
                                "2, or use fewer ranks");
            }
    }
}

Real cell_centre(const stag::AxisGrid& G, int i, bool extends, Complex complex, bool exterior)
{
    double lo, hi;
    stag::detail::cell_extent(G, i, extends, complex, lo, hi);
    if (complex == Complex::Dual && !G.periodic && !extends && !exterior && (i < 0 || i >= G.N))
        lo = hi = i < 0 ? G.low() : G.high();
    return Real(0.5 * (lo + hi));
}

// The table IxGrid::jinv, then jinve: (J^{-1})_{bc} at every ghosted point of
// a vector 0-form X hosted on `complex` (vertices of that complex, slots[c]
// its components), J read from the map at the reference position of the
// point (of the values, then of the exterior values).
std::shared_ptr<_p_Vec> inverse_jacobian_table(const MappedGeometry& geom, const IxGrid& g, const int* slots,
                                               Complex complex, bool adjugate = false)
{
    const int n = g.n;
    const stag::detail::LocalLayout& l = g.xl;
    const PetscInt size = static_cast<PetscInt>(l.gn[0]) * l.gn[1] * l.gn[2] * l.epe;
    std::vector<Real> xi;
    std::vector<PetscInt> where;
    for (int pass = 0; pass < 2; ++pass)
        for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
            for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                    const int p[3] = {i, j, k};
                    for (int a = 0; a < n; ++a) xi.push_back(cell_centre(g.ax[a], p[a], false, complex, pass == 1));
                    where.push_back(pass * size + l.index(i, j, k, 0));
                }
    std::vector<Real> J(where.size() * static_cast<std::size_t>(n * n));
    stag::grid_jacobian(geom, xi, J);
    Vec v;
    DECLIB_PETSC(VecCreate(PETSC_COMM_SELF, &v));
    DECLIB_PETSC(VecSetSizes(v, 6 * size, 6 * size));
    DECLIB_PETSC(VecSetType(v, VECKOKKOS));
    DECLIB_PETSC(VecSet(v, 0));
    PetscScalar* t;
    DECLIB_PETSC(VecGetArray(v, &t));
    for (std::size_t q = 0; q < where.size(); ++q) {
        Real inv[9];
        const bool ok = stag::detail::inverse_jacobian(J.data() + q * static_cast<std::size_t>(n * n), n, inv,
                                                       geom.is_orthogonal());
        if (!ok) {
            VecRestoreArray(v, &t);
            VecDestroy(&v);
            throw Error("interior product: singular Jacobian of the map");
        }
        // adj J = det J J^{-1} with the geometric carrier: the physical flux density.
        const Real det = adjugate ? stag::detail::minor_det(J.data() + q * static_cast<std::size_t>(n * n), n,
                                                            (1u << n) - 1u, (1u << n) - 1u)
                                  : Real(1);
        const PetscInt base = where[q];
        for (int c = 0; c < n; ++c)
            for (int b = 0; b < n; ++b) t[3 * (base + slots[c]) + b] = det * inv[b * n + c];
    }
    DECLIB_PETSC(VecRestoreArray(v, &t));
    return std::shared_ptr<_p_Vec>(v, [](Vec x) { VecDestroy(&x); });
}

// The measures by which a flux X is divided on a mapped geometry: the
// pull-back of i_X vol is i_{X^} (det J) vol^, so the reference velocity is
// flux / (|f^| det J), with det J at the centre of the reference face (see
// cell_centre(): of the values or, with `exterior`, of the exterior values).
// A copy of the reference measures `mref` with the strata (storage mask,
// slot) scaled.
std::shared_ptr<_p_Vec> flux_measure_table(const MappedGeometry& geom, const IxGrid& g, Vec mref,
                                           const std::vector<std::pair<unsigned, int>>& strata, Complex complex,
                                           bool exterior)
{
    const int n = g.n;
    const stag::detail::LocalLayout& l = g.mxl;
    std::vector<Real> xi;
    std::vector<PetscInt> where;
    for (const auto& [mask, slot] : strata) {
        const unsigned span = complex == Complex::Primal ? mask : stag::complement(mask, n);
        for (int k = l.g0[2]; k < l.g0[2] + l.gn[2]; ++k)
            for (int j = l.g0[1]; j < l.g0[1] + l.gn[1]; ++j)
                for (int i = l.g0[0]; i < l.g0[0] + l.gn[0]; ++i) {
                    const int p[3] = {i, j, k};
                    for (int a = 0; a < n; ++a)
                        xi.push_back(cell_centre(g.ax[a], p[a], (span >> a) & 1u, complex, exterior));
                    where.push_back(l.index(i, j, k, slot));
                }
    }
    std::vector<Real> J(where.size() * static_cast<std::size_t>(n * n));
    stag::grid_jacobian(geom, xi, J);
    Vec v;
    DECLIB_PETSC(VecDuplicate(mref, &v));
    DECLIB_PETSC(VecCopy(mref, v));
    PetscScalar* t;
    DECLIB_PETSC(VecGetArray(v, &t));
    const unsigned all = (1u << n) - 1u;
    for (std::size_t q = 0; q < where.size(); ++q)
        t[where[q]] *= stag::detail::minor_det(J.data() + q * static_cast<std::size_t>(n * n), n, all, all);
    DECLIB_PETSC(VecRestoreArray(v, &t));
    return std::shared_ptr<_p_Vec>(v, [](Vec x) { VecDestroy(&x); });
}

// The measures of the geometric carrier: a copy of the reference measures
// `mref` with the cells of the scalar n-form alpha (slot `a_slot` of its
// layout, `m_slot` of the measures') replaced by their cell integrals of 1 in
// physical space, read from the de Rham map of the unit density (and its
// exterior values beyond the walls), so that alpha / measure is the physical
// density and alpha = c times that map is uniform exactly.
//
// Dual cells that a wall cuts (`cut`) hold a value, the part inside the
// domain, and an exterior value, the part outside. The first table then has
// the measures of the values and the second one those of the exterior values
// in the convention of the reference measures, by which the kernel divides the
// exterior value of a cut cell as if it had the extent of the part inside:
// with m the reference measure of an entry and |c| and |c^| the physical and
// the reference cell integral of 1 over what its exterior value covers, that
// is m |c| / |c^|. Cells inside the domain have no exterior value and hold -1
// there: a coefficient whose owned values all agree is compiled as one number,
// which the values outside need not have. Without cut cells there is no second
// table.
std::pair<std::shared_ptr<_p_Vec>, std::shared_ptr<_p_Vec>>
physical_measure_tables(const FormSpace& aspace, const Geometry& reference, const IxGrid& g, Vec mref, bool cut,
                        int a_slot, int m_slot)
{
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = 1;
    };
    Form unit = aspace.from_function(one, FieldKind::Components), flat = aspace.zeros();
    bool open = false;
    for (int a = 0; a < g.n; ++a)
        if (!g.periodic[a]) open = true;
    if (open) unit.set_exterior_values(one, FieldKind::Components);
    if (cut) reference.de_rham_exterior(one, flat, flat.exterior_vec_mut());
    Vec in, out = nullptr;
    DECLIB_PETSC(VecDuplicate(mref, &in));
    DECLIB_PETSC(VecCopy(mref, in));
    if (cut) DECLIB_PETSC(VecDuplicate(mref, &out));
    if (cut) DECLIB_PETSC(VecCopy(mref, out));
    const PetscScalar *u, *ue = nullptr, *fe = nullptr;
    PetscScalar *ti, *to = nullptr;
    DECLIB_PETSC(VecGetArrayRead(unit.local_vec(), &u));
    if (open) DECLIB_PETSC(VecGetArrayRead(unit.exterior_vec(), &ue));
    if (cut) DECLIB_PETSC(VecGetArrayRead(flat.exterior_vec(), &fe));
    DECLIB_PETSC(VecGetArray(in, &ti));
    if (cut) DECLIB_PETSC(VecGetArray(out, &to));
    const stag::detail::LocalLayout& al = g.al;
    for (int k = al.g0[2]; k < al.g0[2] + al.gn[2]; ++k)
        for (int j = al.g0[1]; j < al.g0[1] + al.gn[1]; ++j)
            for (int i = al.g0[0]; i < al.g0[0] + al.gn[0]; ++i) {
                const int p[3] = {i, j, k};
                if (!in_box(g.mal, p)) continue;
                const int ia = al.index(i, j, k, a_slot), im = g.mal.index(i, j, k, m_slot);
                const Real m = Real(u[ia]) + (ue && !cut ? Real(ue[ia]) : Real(0));
                // Cells with neither a value nor an exterior value keep the reference measure (never read as
                // a density).
                if (m > 0) ti[im] = m;
                if (cut) to[im] = Real(ue[ia]) > 0 && Real(fe[ia]) > 0 ? to[im] * ue[ia] / fe[ia] : PetscScalar(-1);
            }
    if (cut) DECLIB_PETSC(VecRestoreArray(out, &to));
    DECLIB_PETSC(VecRestoreArray(in, &ti));
    if (cut) DECLIB_PETSC(VecRestoreArrayRead(flat.exterior_vec(), &fe));
    if (open) DECLIB_PETSC(VecRestoreArrayRead(unit.exterior_vec(), &ue));
    DECLIB_PETSC(VecRestoreArrayRead(unit.local_vec(), &u));
    const auto held = [](Vec v) { return std::shared_ptr<_p_Vec>(v, [](Vec x) { VecDestroy(&x); }); };
    return {held(in), cut ? held(out) : nullptr};
}

} // namespace

InteriorKernel make_interior_kernel(const FormSpace& xspace, const FormSpace& aspace, const FormSpace& tspace,
                                    int velocity, int kind, Real eps, int velocity_order, int upwind_switch,
                                    Real switch_width, int stencil, int order, WeightParams weights, bool geometric)
{
    const bool block = stencil != 0;
    const DiscreteManifold& M = aspace.manifold();
    const int n = M.dimension();
    TopologyInfo info;
    if (!topology_info<1>(M.topology(), info) && !topology_info<2>(M.topology(), info) &&
        !topology_info<3>(M.topology(), info))
        throw TypeError("interior product: needs a structured grid");
    if (velocity_order != 2 && velocity_order != 4 && velocity_order != 6)
        throw Error("interior product: the velocity order must be 2, 4 or 6");
    const int ncomp = aspace.type().bundle.rank();

    const Complex ac = aspace.cells().complex;
    const Complex xc = xspace.cells().complex;
    const int k = aspace.type().degree;
    // On a structured mapped geometry the extrusion runs on the reference
    // grid: cochains do not change under the pull-back, and
    // Phi^*(i_X alpha) = i_{J^{-1} X} Phi^* alpha.
    const Geometry& physical = M.geometry();
    const Geometry* reference = stag::reference_geometry(physical);
    const Geometry& geom = reference ? *reference : physical;
    if (!stag::axis_grids(geom))
        throw TypeError("interior product: only rectilinear and structured mapped geometries are supported");
    const auto& fx = stag_field(geom.measure(xspace.cells()));
    const auto& fa = stag_field(geom.measure(aspace.cells()));
    const auto& ft = stag_field(geom.measure(tspace.cells()));

    IxGrid g;
    g.n = n;
    g.ncomp = ncomp;
    g.to_points = tspace.type().degree == 0;
    g.kind = kind;
    const bool family = kind == ReconWeno || kind == ReconTeno || kind == ReconAdaptive;
    g.order = family ? order : 0;
    if (kind == ReconCentered) {
        g.order = order == 0 ? 2 : order;
        if (g.order != 2 && g.order != 4 && g.order != 6)
            throw Error("interior product: the centered reconstruction has orders 2, 4 and 6");
        if (g.order > 2 && block)
            throw TypeError("interior product: centered reconstructions of order 4 and 6 run on pencil stencils only");
    }
    g.weights = weights.rule;
    g.z_power = weights.z_power;
    g.eps_fixed = weights.eps_fixed;
    g.cset = family ? weights.cset : int(CandNone);
    g.ao = kind == ReconAdaptive ? weights.ao : int(AoNone);
    g.ao_hi = weights.ao_hi;
    g.ao_lo = weights.ao_lo;
    // The weights of the fallback near walls.
    if (g.cset != CandNone || g.ao != AoNone) g.weights = WeightsJiangShu;
    g.gam_c = weights.gam_c;
    g.gam_q = weights.gam_q;
    g.teno_ct = weights.teno_ct;
    g.teno_smooth = weights.teno_smooth;
    g.teno_s = weights.teno_s;
    g.teno_adaptive = weights.teno_adaptive;
    g.limiter = weights.limiter;
    g.mp = family ? weights.mp : 0;
    g.mp_alpha = weights.mp_alpha;
    g.bvd = weights.bvd;
    g.thinc_beta = weights.thinc_beta;
    if (g.bvd && !(family || kind == ReconLimited || kind == ReconMP5 || kind == ReconPPM))
        throw Error("interior product: BVD applies to the reconstruction families and the limited reconstructions");
    if (g.bvd && !(g.thinc_beta > 0)) throw Error("interior product: the THINC beta must be positive");
    if (g.bvd && block) throw TypeError("interior product: BVD runs on pencil stencils only");
    if (weights.mp && !family) throw Error("interior product: the MP clip applies to the reconstruction families");
    if ((g.mp || kind == ReconMP5) && !(g.mp_alpha > 0)) throw Error("interior product: the MP alpha must be positive");
    if (kind == ReconLimited && (g.limiter < SlopeMC || g.limiter > SlopeSuperbee))
        throw Error("interior product: unknown slope limiter");
    if ((kind == ReconMP5 || kind == ReconPPM) && block)
        throw TypeError("interior product: MP5 and PPM run on pencil stencils only");
    if (kind == ReconLimited && stencil >= 2)
        throw TypeError("interior product: the limited linear reconstruction on blocks has no directional or "
                        "sector candidates (use the plain block stencil)");
    for (int a = 0; a < 3; ++a)
        g.zplus_lambda[a] = weights.zplus_lambda > 0 ? weights.zplus_lambda
                            : a < n                  ? std::pow(Real(info.N[a]), Real(-2) / 3)
                                                     : Real(0);
    if (kind == ReconWeno && g.cset == CandNone && (order < 3 || order > 2 * rt_max_r - 1 || order % 2 == 0))
        throw Error("interior product: the WENO family has orders 3 to " + std::to_string(2 * rt_max_r - 1));
    if (kind == ReconWeno && g.cset != CandNone && g.cset != CandCU6)
        throw Error("interior product: the WENO family's only candidate set is WENO-CU6");
    if (kind == ReconTeno && g.cset != CandTeno5 && g.cset != CandTeno6 && g.cset != CandTeno8)
        throw Error("interior product: TENO needs the candidate set of TENO5, TENO6 or TENO8");
    if (kind == ReconAdaptive && (g.ao == AoNone || g.cset != CandNone))
        throw Error("interior product: the adaptive-order family needs one of its schemes");
    if (g.ao != AoNone && !(g.ao_hi > 0 && g.ao_hi < 1))
        throw Error("interior product: the linear weight of the big stencil must lie in (0, 1)");
    if ((g.ao == AoWenoAO || g.ao == AoCWenoZ) && !(g.ao_lo > 0 && g.ao_lo < 1))
        throw Error("interior product: the linear weight of the central candidate must lie in (0, 1)");
    if (family && block)
        throw TypeError("interior product: the reconstruction families run on pencil stencils only");
    // The slots the reconstruction reads: r - 1 cells beyond the faces'
    // neighbours, or the big stencil of a candidate set from either side.
    if (g.cset != CandNone) {
        const CandSet cs = cand_set(g.cset);
        g.slot_lo = std::min(ix_left + cs.blo, ix_right - cs.bhi);
        g.slot_hi = std::max(ix_left + cs.bhi, ix_right - cs.blo);
    } else {
        int reach = kind == ReconWeno ? (order + 1) / 2 - 1 : 2;
        if (g.mp) reach = std::max(reach, 2); // the MP interval reads -2..2
        g.slot_lo = ix_left - reach;
        g.slot_hi = ix_right + reach;
    }
    if (g.bvd) { // the face values of the neighbours read -3..3
        g.slot_lo = std::min(g.slot_lo, ix_left - 3);
        g.slot_hi = std::max(g.slot_hi, ix_right + 3);
    }
    g.eps = eps;
    g.vel_order = velocity_order / 2 - 1;
    g.product = velocity_order > 2 ? (velocity_order == 6 && !block ? 2 : 1) : 0;
    g.upwind_switch = upwind_switch;
    g.switch_width = switch_width;
    for (int a = 0; a < 3; ++a) {
        g.N[a] = info.N[a];
        g.periodic[a] = info.periodic[a];
    }
    for (int a = 0; a < n; ++a) g.h[a] = uniform_spacing(geom, a);
    if (const auto axes = stag::axis_grids(geom))
        for (int a = 0; a < n; ++a) {
            g.ax[a] = (*axes)[a];
            if (g.ax[a].irregular()) g.irregular = 1;
        }
    g.xl = stag::detail::local_layout(xspace.dm());
    g.al = stag::detail::local_layout(aspace.dm());
    g.tl = stag::detail::local_layout(tspace.dm());
    g.mxl = stag::detail::local_layout(fx.dm());
    g.mal = stag::detail::local_layout(fa.dm());
    g.mtl = stag::detail::local_layout(ft.dm());
    const auto xs = stag::detail::slots_of(xspace.dm(), n);
    const auto as = stag::detail::slots_of(aspace.dm(), n);
    const auto ts = stag::detail::slots_of(tspace.dm(), n);
    const auto mxs = stag::detail::slots_of(fx.dm(), n);
    const auto mas = stag::detail::slots_of(fa.dm(), n);
    const auto mts = stag::detail::slots_of(ft.dm(), n);

    std::vector<IxGroup> groups;
    for (unsigned FT = 0; FT < (1u << n); ++FT) {
        if (std::popcount(FT) != k - 1) continue;
        IxGroup grp;
        const unsigned MT = storage_of(FT, ac, n);
        const int st = stag::detail::stratum_index(MT, n);
        grp.dst_axes = MT;
        grp.span = FT;
        grp.t_dual = ac == Complex::Dual ? 1 : 0;
        for (int c = 0; c < ncomp; ++c) grp.out_slot[c] = ts.s[st][c];
        grp.mt_slot = mts.s[st][0];
        for (int b = 0; b < n; ++b) {
            if ((FT >> b) & 1u) continue;
            IxDir& d = grp.dirs[grp.ndir++];
            const unsigned FS = FT | (1u << b);
            const unsigned MS = storage_of(FS, ac, n);
            const int ss = stag::detail::stratum_index(MS, n);
            d.b = b;
            d.sign = Scalar(stag::boundary_sign(FS, b));
            for (int c = 0; c < ncomp; ++c) d.a_slot[c] = as.s[ss][c];
            d.ma_slot = mas.s[ss][0];
            d.a_mask = MS;
            // Centres sit at half-integer positions along the axes of their
            // storage mask. T is between its two neighbours along b.
            d.left_off = ((MT >> b) & 1u) ? 0 : -1;
            d.alpha_dual = ac == Complex::Dual ? 1 : 0;
            // The cells of X that carry u^b, and what they hold: the flux
            // through faces normal to b (i_{e_b} vol = (-1)^b dx^{b^c}, so
            // u^b = (-1)^b flux / area), or component b of a vector 0-form
            // (point values).
            const unsigned FX = velocity == VelocityFlux ? stag::complement(1u << b, n) : 0u;
            const unsigned MX = storage_of(FX, xc, n);
            const int sx = stag::detail::stratum_index(MX, n);
            d.x_slot = xs.s[sx][velocity == VelocityVector ? b : 0];
            if (velocity == VelocityVector)
                for (int c = 0; c < n; ++c) d.x_slots[c] = xs.s[sx][c];
            d.mx_slot = mxs.s[sx][0];
            d.x_mask = MX;
            d.x_dual = xc == Complex::Dual ? 1 : 0;
            d.rep_sign = velocity == VelocityFlux ? Scalar((b % 2 == 0) ? 1 : -1) : Scalar(1);
            d.t_span = FT;
            d.t_dual = grp.t_dual;
            // Interpolation to the target: a point value along b and along
            // the axes T does not extend along, its average along the others.
            for (int a = 0; a < n; ++a) {
                const bool src_avg = (FX >> a) & 1u;
                const bool dst_avg = (FT >> a) & 1u;
                const double ds = ((MX >> a) & 1u) ? 0.5 : 0.0;
                const double dt = ((MT >> a) & 1u) ? 0.5 : 0.0;
                for (int o = 0; o < ix_orders; ++o)
                    axis_stencil(2 * (o + 1), src_avg, dst_avg, ds, dt, d.vel[a].lo[o], d.vel[a].cnt[o],
                                 d.vel[a].w[o]);
            }
        }
        groups.push_back(grp);
    }
    std::shared_ptr<_p_Vec> jinv, flux_measures, physical_ma, exterior_ma;
    // The geometric carrier: physical densities of scalar n-forms moved by the physical flux.
    const bool geom_on = geometric && reference && k == n && ncomp == 1;
    if (reference && velocity == VelocityVector) {
        g.convert = 1;
        jinv = inverse_jacobian_table(dynamic_cast<const MappedGeometry&>(physical), g,
                                      xs.s[stag::detail::stratum_index(storage_of(0u, xc, n), n)], xc, geom_on);
    }
    if (geom_on) {
        const unsigned MS = storage_of((1u << n) - 1u, ac, n);
        const int ss = stag::detail::stratum_index(MS, n);
        bool cut = false;
        for (int a = 0; a < n; ++a) cut = cut || (ac == Complex::Dual && !g.periodic[a]);
        std::tie(physical_ma, exterior_ma) =
            physical_measure_tables(aspace, geom, g, fa.local_vec(), cut, as.s[ss][0], mas.s[ss][0]);
    }
    if (reference && velocity == VelocityFlux && !geom_on) {
        std::vector<std::pair<unsigned, int>> strata;
        for (const auto& grp : groups)
            for (int dd = 0; dd < grp.ndir; ++dd) {
                const std::pair<unsigned, int> s{grp.dirs[dd].x_mask, grp.dirs[dd].mx_slot};
                if (std::find(strata.begin(), strata.end(), s) == strata.end()) strata.push_back(s);
            }
        const auto& mg = dynamic_cast<const MappedGeometry&>(physical);
        g.convert = 2;
        flux_measures = flux_measure_table(mg, g, fx.local_vec(), strata, xc, false);
        jinv = flux_measure_table(mg, g, fx.local_vec(), strata, xc, true);
    }
    std::shared_ptr<const BlockTables> tables;
    if (block) {
        const int L = kind == ReconWeno5 ? 2 : 1;
        for (int a = 0; a < n; ++a) {
            if (g.periodic[a]) continue;
            if (g.ax[a].irregular())
                throw TypeError("interior product: block stencils need uniform cells along every bounded axis "
                                "(the uniform-primal layout)");
            if (ac == Complex::Dual)
                throw TypeError("interior product: block stencils do not support forms hosted on the dual complex "
                                "of a grid with walls");
            if (g.N[a] < 2 * L + 1)
                throw TypeError("interior product: block stencils need at least " + std::to_string(2 * L + 1) +
                                " cells along every bounded axis");
        }
        tables = std::make_shared<const BlockTables>(make_block_tables(n, L));
        g.block = 1;
        g.blk_dir = stencil == 2 ? 1 : stencil == 3 ? 2 : 0;
        g.blk_L = L;
        for (int l = 0; l < 3; ++l) g.blk_ncoef[l] = tables->ncoef[l];
        for (int i = 0; i < ix_block_coef; ++i)
            for (int a = 0; a < 3; ++a) g.blk_exp[i][a] = tables->exps[i][a];
    }
    std::vector<RtEntry> recon_tables;
    if (family || g.irregular)
        recon_tables = make_recon_tables(g, ac == Complex::Dual ? 1 : 0, ac == Complex::Dual ? 0 : -1);
    if (kind == ReconCentered && g.irregular)
        require_third_cells(g, recon_tables, aspace.dm(), ac == Complex::Dual ? 1 : 0, ac == Complex::Dual ? 0 : -1);
    // The densities the indicators read (IndicatorSpace): on a mapped
    // geometry the physical ones where asked, or by default on vertex grids
    // (degree-1 polynomial coordinates), whose reference densities jump with
    // det J from cell to cell.
    std::shared_ptr<_p_Vec> indicator_table;
    const bool nonlinear = kind != ReconCentered && kind != ReconUpwind;
    if (weights.indicators != IndicatorAuto && weights.indicators != IndicatorReference &&
        weights.indicators != IndicatorPhysical)
        throw Error("interior product: unknown indicator space");
    bool physical_indicators = weights.indicators == IndicatorPhysical;
    if (weights.indicators == IndicatorAuto) {
        int degree = 0;
        if (const auto* p1 = dynamic_cast<const stag::PolynomialGeometry<1>*>(&physical)) degree = p1->degree();
        if (const auto* p2 = dynamic_cast<const stag::PolynomialGeometry<2>*>(&physical)) degree = p2->degree();
        if (const auto* p3 = dynamic_cast<const stag::PolynomialGeometry<3>*>(&physical)) degree = p3->degree();
        physical_indicators = degree == 1;
    }
    // With the geometric carrier the reconstruction reads physical densities already: the table would scale them
    // twice, and the indicators of a uniform physical density would see the grid.
    if (geom_on) physical_indicators = false;
    if (reference && nonlinear && physical_indicators) {
        const auto& fp = stag_field(physical.measure(aspace.cells()));
        const auto pl = stag::detail::local_layout(fp.dm());
        const auto ps = stag::detail::slots_of(fp.dm(), n);
        Vec tab;
        DECLIB_PETSC(DMCreateLocalVector(aspace.dm(), &tab));
        DECLIB_PETSC(VecSet(tab, 1));
        PetscScalar* t;
        const PetscScalar *ra, *rp;
        DECLIB_PETSC(VecGetArray(tab, &t));
        DECLIB_PETSC(VecGetArrayRead(fa.local_vec(), &ra));
        DECLIB_PETSC(VecGetArrayRead(fp.local_vec(), &rp));
        for (const auto& grp : groups)
            for (int dd = 0; dd < grp.ndir; ++dd) {
                const IxDir& d = grp.dirs[dd];
                const int pslot = ps.s[stag::detail::stratum_index(d.a_mask, n)][0];
                for (int k = g.al.g0[2]; k < g.al.g0[2] + g.al.gn[2]; ++k)
                    for (int j = g.al.g0[1]; j < g.al.g0[1] + g.al.gn[1]; ++j)
                        for (int i = g.al.g0[0]; i < g.al.g0[0] + g.al.gn[0]; ++i) {
                            const PetscScalar mr = ra[g.mal.index(i, j, k, d.ma_slot)];
                            const PetscScalar mp = rp[pl.index(i, j, k, pslot)];
                            const PetscScalar r = mr > 0 && mp > 0 ? mr / mp : PetscScalar(1);
                            for (int c = 0; c < ncomp; ++c) t[g.al.index(i, j, k, d.a_slot[c])] = r;
                        }
            }
        DECLIB_PETSC(VecRestoreArrayRead(fp.local_vec(), &rp));
        DECLIB_PETSC(VecRestoreArrayRead(fa.local_vec(), &ra));
        DECLIB_PETSC(VecRestoreArray(tab, &t));
        indicator_table = std::shared_ptr<_p_Vec>(tab, [](Vec v) { VecDestroy(&v); });
    }
    Vec mx = flux_measures ? flux_measures.get() : fx.local_vec();
    Vec ma = physical_ma ? physical_ma.get() : fa.local_vec();
    InteriorKernel kernel(g, std::move(groups), xspace.dm(), aspace.dm(), tspace.dm(), mx, ma, ft.local_vec(),
                          std::move(jinv), std::move(flux_measures), std::move(tables), std::move(recon_tables),
                          std::move(physical_ma));
    if (indicator_table) kernel.set_indicator_table(std::move(indicator_table));
    kernel.set_measure_grids(fx.dm(), fa.dm());
    kernel.set_form_space(aspace.shared_from_this());
    if (exterior_ma) kernel.set_exterior_measures(std::move(exterior_ma), fa.local_vec());
    return kernel;
}

// ---------------------------------------------------------------- lowering to statements

namespace {

// Sets LNum::prog for the lowering and clears it after.
struct LoweringProgram {
    explicit LoweringProgram(ir::Program& p) { LNum::prog = &p; }
    ~LoweringProgram() { LNum::prog = nullptr; }
    LoweringProgram(const LoweringProgram&) = delete;
    LoweringProgram& operator=(const LoweringProgram&) = delete;
};

// The component c whose slot in stratum `axes` of dm is `slot` (-1 if none).
int component_of_slot(DM dm, int n, unsigned axes, int slot)
{
    const auto sl = stag::detail::slots_of(dm, n);
    const int st = stag::detail::stratum_index(axes, n);
    for (int c = 0; c < stag::detail::max_components; ++c)
        if (sl.s[st][c] == slot) return c;
    return -1;
}

} // namespace

bool InteriorKernel::lower(ir::NodeBuilder& b, std::string& why) const
{
    if (reference_.kind != RefNone) {
        why = "a kernel with a reference state lowers with its face values (lower_passes())";
        return false;
    }
    IxLowering L;
    L.passes.push_back(IxLowerPass{this, {}, false});
    return lower_passes(b, L, why);
}

bool InteriorKernel::lower_passes(ir::NodeBuilder& b, const IxLowering& L, std::string& why)
{
    const IxLowerInputs& in = L.inputs;
    if (L.passes.empty() || b.inputs() <= std::max({in.side, in.velocity, in.weights, in.data, in.carrier})) {
        why = "needs the vector field and the form";
        return false;
    }
    ir::Program& p = b.program();
    const LoweringProgram scope(p);
    const InteriorKernel& k0 = *L.passes.front().kernel;
    const int ncomp = k0.grid_.ncomp;
    std::vector<int> sum;
    for (const auto& pass : L.passes) {
        const InteriorKernel& k = *pass.kernel;
        // Every pass writes the same groups of faces (kernels of the same spaces).
        if (k.groups_.size() != k0.groups_.size() || k.grid_.ncomp != ncomp) {
            why = "the passes write different faces";
            return false;
        }
        for (std::size_t i = 0; i < k.groups_.size(); ++i)
            if (k.groups_[i].dst_axes != k0.groups_[i].dst_axes) {
                why = "the passes write different faces";
                return false;
            }
        std::vector<int> t;
        if (!k.lower_terms(b, why, pass.density, L.faces, pass.scaled, in, t)) return false;
        if (sum.empty()) {
            sum = std::move(t);
        } else {
            for (std::size_t i = 0; i < sum.size(); ++i) sum[i] = (LNum::of(sum[i]) + LNum::of(t[i])).r;
        }
    }
    b.set_clamps_at_walls();
    // The statements in terms of the inputs, and of the temporaries where there are some.
    std::map<std::tuple<int, unsigned, int>, ir::Ref> value_of;
    ir::ShiftMemo shifts;
    ir::RefMemo written_out;
    const auto temporary = [&](const ir::Access& a) -> ir::Ref {
        const auto it = value_of.find({a.field, a.stratum, a.component});
        return it == value_of.end() ? ir::Ref(-1) : ir::shifted(p, it->second, a.offset, &shifts);
    };
    // (A temporary reads those before it.)
    for (const auto& t : b.locals())
        value_of[{t.field, t.stratum, t.component}] = ir::substituted(p, t.value, temporary, &written_out);
    for (std::size_t i = 0; i < k0.groups_.size(); ++i)
        for (int c = 0; c < ncomp; ++c) {
            const unsigned axes = k0.groups_[i].dst_axes;
            const ir::Ref v = ir::clamped_at_walls(
                p, sum[i * static_cast<std::size_t>(ncomp) + static_cast<std::size_t>(c)], axes);
            if (value_of.empty()) {
                b.assign(axes, c, v);
                continue;
            }
            const ir::Ref e = ir::substituted(p, v, temporary, &written_out);
            // (Clamped again: a temporary read beside the point reads further than the point's own statement.)
            b.add(ir::Statement{b.output(), axes, c, ir::Region{}, ir::clamped_at_walls(p, e, axes)}, v);
        }
    return ir::reads_fit(p, b.statements(), why);
}

bool InteriorKernel::lower_terms(ir::NodeBuilder& b, std::string& why, const IxLowerDensity& density,
                                 const IxLowerFaces& faces, bool scaled, const IxLowerInputs& in,
                                 std::vector<int>& terms) const
{
    auto refuse = [&](const std::string& w) {
        why = w;
        return false;
    };
    const IxGrid& g0 = grid_;
    const int n = g0.n;
    bool walls = false;
    for (int a = 0; a < n; ++a)
        if (!g0.periodic[a]) walls = true;
    if (reference_.kind == RefRatio && !(carrier_ && g0.ratio != RatioNone && limit_kind(g0)))
        return refuse("a ratio reference without a mixing ratio");

    IxGrid g = g0;
    if (g.block && !blocks_) return refuse("block stencils without their tables");
    ir::Program& p = b.program();
    // The frozen extrusion node reads the side and the velocity samples from two vector fields, the weights and
    // the densities they are applied to from two forms (IxLowerInputs).
    const int fs = b.input(in.side), fx = b.input(in.velocity), fom = b.input(in.weights), fa = b.input(in.data);
    const int out = b.output();
    if (b.field(fx).dm != xdm_ || b.field(fs).dm != xdm_ || b.field(fa).dm != adm_ || b.field(fom).dm != adm_ ||
        b.field(out).dm != tdm_)
        return refuse("the fields are not on the kernel's grids");
    const bool frozen = in.frozen();
    // Its omega and beta are the deviations where the kernel reads a reference state.
    if (frozen && (scaled || density.held || density.minus || density.ratio_num))
        return refuse("the frozen extrusion node is one pass on its own forms");
    DM mxdm = mxdm_, madm = madm_, mtdm = nullptr;
    DECLIB_PETSC(VecGetDM(mt_, &mtdm));
    if (!mxdm || !madm || !mtdm) return refuse("the measures have no grid");
    const int cmx = p.add_coefficient(mx_, mxdm, true, "measures of the cells of the vector field");
    const int cma = p.add_coefficient(ma_, madm, true, "measures of the cells of the form");
    const int cmt = p.add_coefficient(mt_, mtdm, true, "measures of the cells of the result");
    // Of the exterior values, where they differ (set_exterior_measures()).
    const int cmae = mae_ ? p.add_coefficient(mae_.get(), madm, true, "measures of the exterior values of the form") : cma;
    // On a mapped geometry: the measures of a flux beyond the walls, the inverse Jacobians that take a
    // vector 0-form to its component along b, and the ratios of the reference and the physical
    // measures that the indicators read.
    const int cmxe = g.convert == 2 && walls
                         ? p.add_coefficient(jinv_.get(), mxdm, true, "measures of the flux beyond the walls")
                         : -1;
    std::map<std::pair<int, bool>, int> cjinv;
    auto jacobian = [&](int bb, bool exterior) {
        const auto key = std::make_pair(bb, exterior);
        if (auto it = cjinv.find(key); it != cjinv.end()) return it->second;
        const int f = p.add_coefficient(inverse_jacobian(bb, exterior), xdm_, true,
                                        std::string("the inverse Jacobian of the map along ") + "xyz"[bb] +
                                            (exterior ? " (at exterior values)" : ""));
        cjinv.emplace(key, f);
        return f;
    };
    const int cind = ind_ ? p.add_coefficient(ind_.get(), adm_, true, "reference over physical measures") : -1;
    // At walls the statements of a face are built at a representative face
    // prep of its wall class (see below): `off` turns the indices of the
    // cells read there into offsets from the face, `roff` takes offsets as
    // they are. Away from walls prep is the origin.
    int prep[3] = {0, 0, 0};
    auto off = [&prep](const int* o) { return ir::Offset{o[0] - prep[0], o[1] - prep[1], o[2] - prep[2]}; };
    auto roff = [](const int* o) { return ir::Offset{o[0], o[1], o[2]}; };

    // The density the pass reconstructs (IxLowerDensity): the form argument or a held form, less an offset
    // reference or less a ratio reference times the carrier, as deviation_into() forms it. At walls a held
    // form is read with its exterior values, which may come and go.
    auto held = [&](const Form* f, const char* what) {
        if (!f) return -1;
        if (!walls) return p.add_coefficient(f->global_vec(), adm_, false, what);
        return p.add_held_form(std::shared_ptr<const Form>(std::shared_ptr<const Form>(), f), what, false);
    };
    const int fsrc = density.held ? held(density.held, "the form of a reference pass") : fa;
    const int fminus = held(density.minus, "the offset reference state");
    const int fnum = held(density.ratio_num, "the ratio reference state");
    const int fden = held(density.ratio_den, "the carrier of the ratio reference state");
    const int fmul = held(density.ratio_mul, "the carrier of the mixing ratio");
    auto dof = [&](int mask, int c, ir::Offset o) {
        LNum v = LNum::of(p.read(fsrc, mask, c, o));
        if (fminus >= 0) v -= LNum::of(p.read(fminus, mask, c, o));
        if (fnum >= 0)
            v -= LNum::of(p.read(fnum, mask, c, o)) / LNum::of(p.read(fden, mask, 0, o)) *
                 LNum::of(p.read(fmul, mask, 0, o));
        return v;
    };
    // The densities of a pencil: the owned values, the exterior ones (times the flag of the field, so that a
    // direction's stay out of the derivative of a form without) and whether the cells are laid out with
    // exterior values.
    using DofRead = std::function<LNum(int, int, ir::Offset)>;
    struct Density {
        DofRead in, ex;
        LNum flag;
    };
    auto field_dof = [&](int f) {
        return DofRead([&p, f](int mask, int c, ir::Offset o) { return LNum::of(p.read(f, mask, c, o)); });
    };
    // With `layout`, the exterior values count where that field has some (the frozen node's beta in the layout
    // of omega).
    auto field_density = [&](int f, int layout = -1) {
        Density D;
        D.in = field_dof(f);
        D.flag = LNum::of(p.exterior_flag(layout < 0 ? f : layout));
        const LNum flag = D.flag;
        D.ex = [&p, f, flag](int mask, int c, ir::Offset o) {
            return flag.is(0) ? LNum(0) : flag * LNum::of(p.read_exterior(f, mask, c, o));
        };
        return D;
    };
    // The density of the pass (dof()), its exterior values those of deviation_into().
    const Density data = [&] {
        Density D = field_density(fsrc, frozen ? fom : -1);
        D.in = dof;
        if (fminus < 0 && fnum < 0) return D;
        const DofRead source = D.ex;
        if (fminus >= 0) {
            const Density m = field_density(fminus);
            D.flag = ad::max(D.flag, m.flag);
            D.ex = [source, m](int mask, int c, ir::Offset o) { return source(mask, c, o) - m.ex(mask, c, o); };
            return D;
        }
        const Density a = field_density(fnum), r = field_density(fden), m = field_density(fmul);
        D.ex = [source, a, r, m](int mask, int c, ir::Offset o) {
            const LNum den = r.ex(mask, 0, o);
            const LNum none = -ad::abs(den); // >= 0: no carrier there
            return source(mask, c, o) - ad::select(none, LNum(0), a.ex(mask, c, o) / den * m.ex(mask, 0, o));
        };
        return D;
    }();
    // The densities the reconstruction weights are computed from: the form itself, or the frozen node's omega.
    const Density weigh = frozen ? field_density(fom) : data;
    const DofRead wdof = weigh.in;

    // A term of the domain mean of the squared differences of neighbouring
    // densities along d.b: only where both cells are full
    // cells inside the domain (a table along a wall axis), with `cells` the
    // number of such pairs.
    auto full_pairs = [&](const IxDir& d, const LNum& term, Real& cells) {
        const int bb = d.b;
        LNum t = term;
        cells = 1;
        for (int a = 0; a < n; ++a) {
            const bool along = ((d.a_mask >> a) & 1u) != 0;
            if (a != bb) {
                cells *= Real(g.periodic[a] || along ? g.N[a] : g.N[a] + 1);
                continue;
            }
            if (g.periodic[a]) {
                cells *= Real(g.N[a]);
                continue;
            }
            const int cnt = along ? g.N[a] : g.N[a] + 1;
            std::vector<Scalar> ok(static_cast<std::size_t>(cnt), Scalar(0));
            Real pairs = 0;
            for (int j = 0; j < cnt; ++j)
                if (full_index(g, a, j, along, d.alpha_dual != 0) && full_index(g, a, j + 1, along, d.alpha_dual != 0)) {
                    ok[static_cast<std::size_t>(j)] = 1;
                    pairs += 1;
                }
            static const char* names = "xyz";
            const int tab = p.add_table(a, 1, false, std::move(ok),
                                        std::string("the pairs of full cells along ") + names[a]);
            t = ad::select(LNum::of(p.table(tab, 0)) - LNum(0.5), t, LNum(0));
            cells *= pairs;
        }
        return t;
    };

    // The epsilon along b of fiber component c (the WENO family and presets):
    // eps * s + floor, s the domain mean of the squared differences of
    // neighbouring densities along b (a reduction), or 1 with a fixed epsilon.
    // (MP5 and PPM fall back to WENO5 at walls.)
    const bool reads_eps = reads_epsilon();
    std::map<std::pair<int, int>, LNum> eps_of;
    auto epsilon = [&](int bb, int c) -> LNum {
        if (auto it = eps_of.find({bb, c}); it != eps_of.end()) return it->second;
        LNum e;
        if (g.eps_fixed) {
            e = LNum(g.eps * Scalar(1) + eps_floor);
        } else {
            ir::Reduction red;
            red.op = ir::Reduce::Sum;
            const ir::Ref sref = p.reduced_scalar();
            red.scalar = p.node(sref).index;
            Real cnt = 0;
            for (const auto& gr : groups_)
                for (int dd = 0; dd < gr.ndir; ++dd) {
                    const IxDir& d = gr.dirs[dd];
                    if (d.b != bb) continue;
                    int q[3] = {0, 0, 0};
                    ++q[bb];
                    const LNum ap = wdof(d.a_mask, c, {}), aq = wdof(d.a_mask, c, roff(q));
                    LNum ip = LNum(1) / LNum::of(p.read(cma, d.a_mask, 0));
                    LNum iq = LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, roff(q)));
                    if (cind >= 0) {
                        ip *= LNum::of(p.read(cind, d.a_mask, c));
                        iq *= LNum::of(p.read(cind, d.a_mask, c, roff(q)));
                    }
                    const LNum diff = aq * iq - ap * ip;
                    Real cells = 1;
                    const LNum term = full_pairs(d, diff * diff, cells);
                    red.terms.push_back(ir::Statement{fom, d.a_mask, c, {}, term.r});
                    cnt += cells;
                }
            b.reduce(std::move(red));
            const LNum scale = cnt > 0 ? LNum::of(sref) / LNum(Scalar(cnt)) : LNum(0);
            e = LNum(g.eps) * scale + LNum(eps_floor);
        }
        eps_of.emplace(std::make_pair(bb, c), e);
        return e;
    };

    // At walls the statement of a face follows the facts that density(), plan_layout() and
    // velocity_axis() give at a face of its class. They read no values: `at` is the kernel's grid
    // around the face p with the ghosted boxes of a grid on one rank, measures of one and no exterior values,
    // so that a factor they return is what multiplies the reciprocal measure of the cell.
    constexpr int around = 12; // cells kept on each side of a face
    const int a_epe = std::max(g.al.epe, g.mal.epe);
    std::vector<Scalar> ones, none;
    if (walls) {
        std::size_t size = static_cast<std::size_t>(a_epe);
        for (int a = 0; a < n; ++a) size *= static_cast<std::size_t>(2 * around + 1);
        ones.assign(size, Scalar(1));
        none.assign(size, Scalar(0));
    }
    PetscInt a_width = 0, x_width = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(adm_, &a_width));
    DECLIB_PETSC(DMStagGetStencilWidth(xdm_, &x_width));
    auto around_face = [&](IxGrid at, const int* q) {
        auto place = [&](stag::detail::LocalLayout& l, int width) {
            for (int a = 0; a < 3; ++a) {
                l.g0[a] = a < n ? q[a] - around : 0;
                int hi = a < n ? q[a] + around + 1 : 1;
                if (a < n && !at.periodic[a]) {
                    l.g0[a] = std::max(l.g0[a], -width);
                    hi = std::min(hi, at.N[a] + width);
                }
                l.gn[a] = hi - l.g0[a];
            }
        };
        place(at.al, static_cast<int>(a_width));
        place(at.mal, static_cast<int>(a_width));
        place(at.xl, static_cast<int>(x_width));
        return at;
    };
    struct Slots {
        int lo = 0, hi = 0;
    };
    // The cells T + b of the target t as density() lays them out with (ext) or without exterior values, or
    // those of the slots `only` as beside_density() does:
    // the cell and the factor of the owned value of each slot, and the exterior values it adds.
    struct WallCell {
        IxCellMeta meta;
        std::array<int, 3> own[ix_slots] = {};
        std::vector<std::pair<std::array<int, 3>, Scalar>> out[ix_slots];
        // Whether both place the slots alike.
        [[nodiscard]] bool alike(const WallCell& o) const
        {
            if (meta.valid != o.meta.valid || meta.ext != o.meta.ext || meta.bare != o.meta.bare || meta.irregular != o.meta.irregular) return false;
            for (int m = 0; m < ix_slots; ++m)
                if ((meta.aidx[m] < 0) != (o.meta.aidx[m] < 0) || meta.ainv[m] != o.meta.ainv[m] || own[m] != o.own[m] ||
                    meta.lo[m] != o.meta.lo[m] || meta.hi[m] != o.meta.hi[m])
                    return false;
            return true;
        }
    };
    // The cell of the entry idx of the form in the box of around_face().
    auto cell_at = [](const IxGrid& at, int idx) {
        const stag::detail::LocalLayout& l = at.al;
        int e = idx / l.epe;
        std::array<int, 3> q{};
        q[0] = l.g0[0] + e % l.gn[0];
        e /= l.gn[0];
        q[1] = l.g0[1] + e % l.gn[1];
        q[2] = l.g0[2] + e / l.gn[1];
        return q;
    };
    auto wall_cell = [&](const IxGrid& at, const IxDir& d, const int* t, bool ext, const Slots* only = nullptr) {
        auto cell_of = [&](int idx) { return cell_at(at, idx); };
        WallCell W;
        IxCell cell;
        const Slots slots = only ? *only : Slots{at.slot_lo, at.slot_hi};
        const Scalar* AE = ext ? none.data() : nullptr;
        if (only) beside_density(at, d, 0, t, nullptr, AE, ones.data(), slots.lo, slots.hi, cell);
        else detail::density(at, d, 0, t, nullptr, AE, ones.data(), cell);
        W.meta = cell;
        for (int m = 0; m < ix_slots; ++m)
            if (cell.aidx[m] >= 0) W.own[m] = cell_of(cell.aidx[m]);
        if (ext)
            for (int m = slots.lo; m <= slots.hi; ++m)
                slot_exterior_terms(at, d, 0, t, m, ones.data(),
                                    [&](int idx, Scalar w) { W.out[m].emplace_back(cell_of(idx), w); });
        return W;
    };

    // u^b at the target t of the velocity interpolation of order index `top`: the sum of w / |cell| X over the
    // tensor product of the axes' stencils. With the exterior values every ghosted point is a full cell: its value
    // is the part inside (X) plus the part outside, over the measure of the whole cell.
    // At walls (velocity_axis()): along each wall axis tables by target
    // index of the weights of the stencil without exterior values (on full
    // cells of X) and with them, each point then read inside (X) and
    // outside (its exterior values) as it lies: tables of the full cells
    // along a (1 inside the domain, read beyond it as 0) and of the cut
    // cells (1/2). Which of the two applies depends on whether the
    // side field has exterior values: an exterior flag.
    struct VelWeights {
        int table = -1, lo = 0, cnt = 0; // the weights by target index, the lowest offset and the number of their slots
    };
    struct VelTables {
        VelWeights plain, ext;
        int inside = -1, cut = -1; // the full and the cut cells of X
    };
    // u^b at the point o of X: its value over the measure of the cell, or on
    // a mapped geometry the component along b of the vector there; with
    // `beyond` that of the exterior values.
    auto sample = [&](const IxDir& d, int field, ir::Offset o, bool beyond, const LNum& w) -> LNum {
        auto value = [&](int comp) {
            return LNum::of(beyond ? p.read_exterior(field, d.x_mask, comp, o) : p.read(field, d.x_mask, comp, o));
        };
        if (g.convert != 1)
            return w / LNum::of(p.read(cmx, d.x_mask, 0, o)) * value(component_of_slot(xdm_, n, d.x_mask, d.x_slot));
        LNum u = 0;
        for (int c = 0; c < n; ++c) {
            const int comp = component_of_slot(xdm_, n, d.x_mask, d.x_slots[c]);
            u += LNum::of(p.read(jacobian(d.b, beyond), d.x_mask, comp, o)) * value(comp);
        }
        return w / LNum::of(p.read(cmx, d.x_mask, 0, o)) * u;
    };
    std::map<std::tuple<const IxDir*, int, int, int>, VelTables> vel_tables;
    auto vel_tables_of = [&](const IxDir& d, int a, int top, int count) -> const VelTables& {
        const auto key = std::make_tuple(&d, a, top, count);
        if (auto it = vel_tables.find(key); it != vel_tables.end()) return it->second;
        VelTables vt;
        const bool xalong = ((d.x_mask >> a) & 1u) != 0, xdual = d.x_dual != 0;
        auto weights = [&](bool ext) {
            struct Row {
                int lo = 0, cnt = 0;
                Scalar w[ix_vel_pts] = {};
            };
            std::vector<Row> rows(static_cast<std::size_t>(count));
            VelWeights W;
            int hi = 0;
            for (int i = 0; i < count; ++i) {
                Row& r = rows[static_cast<std::size_t>(i)];
                int q[3] = {0, 0, 0};
                q[a] = i;
                velocity_axis(around_face(g, q), d, a, i, ext, top, r.lo, r.cnt, r.w);
                W.lo = i == 0 ? r.lo : std::min(W.lo, r.lo);
                hi = i == 0 ? r.lo + r.cnt : std::max(hi, r.lo + r.cnt);
            }
            W.cnt = hi - W.lo;
            std::vector<Scalar> w(static_cast<std::size_t>(count * W.cnt), Scalar(0));
            for (int i = 0; i < count; ++i) {
                const Row& r = rows[static_cast<std::size_t>(i)];
                for (int q = 0; q < r.cnt; ++q) w[static_cast<std::size_t>(i * W.cnt + r.lo - W.lo + q)] = r.w[q];
            }
            static const char* names = "xyz";
            W.table = p.add_table(a, W.cnt, false, std::move(w),
                                  std::string("the weights of the velocity samples along ") + names[a] + " at walls" +
                                      (ext ? " (with exterior values)" : ""));
            return W;
        };
        vt.plain = weights(false);
        if (g.ax[a].irregular()) vt.ext = weights(true);
        static const char* names = "xyz";
        const int xcount = xalong ? g.N[a] : g.N[a] + 1;
        vt.inside = p.add_table(a, 1, false, std::vector<Scalar>(static_cast<std::size_t>(xcount), Scalar(1)),
                                std::string("the cells of the vector field inside the domain along ") + names[a]);
        if (xdual && !xalong) {
            std::vector<Scalar> h(static_cast<std::size_t>(xcount), Scalar(0));
            h.front() = h.back() = Scalar(0.5);
            vt.cut = p.add_table(a, 1, false, std::move(h),
                                 std::string("the cut cells of the vector field along ") + names[a]);
        }
        return vel_tables.emplace(key, vt).first->second;
    };
    auto velocity_walls = [&](const IxDir& d, const int* t, int top, int field, int count_of_axis[3]) {
        int rel[3];
        for (int a = 0; a < 3; ++a) rel[a] = t[a] - prep[a];
        auto at = [&](const int* o) { return ir::Offset{o[0], o[1], o[2]}; };
        // Without exterior values: the weights of the tables.
        int slo[3] = {0, 0, 0}, scnt[3] = {1, 1, 1};
        const VelTables* vt[3] = {nullptr, nullptr, nullptr};
        for (int a = 0; a < n; ++a) {
            const IxAxis& s = d.vel[a];
            if (g.periodic[a]) {
                slo[a] = s.lo[top];
                scnt[a] = s.cnt[top];
                continue;
            }
            vt[a] = &vel_tables_of(d, a, top, count_of_axis[a]);
            slo[a] = vt[a]->plain.lo;
            scnt[a] = vt[a]->plain.cnt;
        }
        auto weight = [&](int a, int q, bool plain) -> LNum {
            if (a >= n) return LNum(1);
            const IxAxis& s = d.vel[a];
            if (g.periodic[a]) return LNum(s.w[top][q]);
            const int table = plain ? vt[a]->plain.table : vt[a]->ext.table;
            if (table < 0) return LNum(s.w[top][q]);
            return LNum::of(p.table(table, q, rel[a]));
        };
        LNum up = 0;
        for (int q2 = 0; q2 < scnt[2]; ++q2)
            for (int q1 = 0; q1 < scnt[1]; ++q1)
                for (int q0 = 0; q0 < scnt[0]; ++q0) {
                    const int q[3] = {q0, q1, q2};
                    const int o[3] = {rel[0] + slo[0] + q0, rel[1] + slo[1] + q1, rel[2] + slo[2] + q2};
                    LNum w = LNum(d.rep_sign);
                    for (int a = 0; a < n; ++a) w *= weight(a, q[a], true);
                    up += sample(d, field, at(o), false, w);
                }
        const LNum flag = LNum::of(p.exterior_flag(fs));
        if (flag.is(0)) return up;
        // With exterior values: the configured order, inside and outside parts.
        LNum ue = 0;
        for (int a = 0; a < n; ++a) {
            const bool own = !g.periodic[a] && vt[a]->ext.table >= 0;
            slo[a] = own ? vt[a]->ext.lo : d.vel[a].lo[top];
            scnt[a] = own ? vt[a]->ext.cnt : d.vel[a].cnt[top];
        }
        for (int q2 = 0; q2 < scnt[2]; ++q2)
            for (int q1 = 0; q1 < scnt[1]; ++q1)
                for (int q0 = 0; q0 < scnt[0]; ++q0) {
                    const int q[3] = {q0, q1, q2};
                    const int o[3] = {rel[0] + slo[0] + q0, rel[1] + slo[1] + q1, rel[2] + slo[2] + q2};
                    LNum w = LNum(d.rep_sign);
                    for (int a = 0; a < n; ++a) w *= weight(a, q[a], false);
                    if (w.is(0)) continue;
                    LNum in = 1, half = 1, whole = 1;
                    for (int a = 0; a < n; ++a) {
                        if (g.periodic[a]) continue;
                        in *= LNum::of(p.table(vt[a]->inside, 0, o[a]));
                        if (vt[a]->cut >= 0) {
                            const LNum h = LNum::of(p.table(vt[a]->cut, 0, o[a]));
                            half *= LNum(1) - h;
                            whole *= LNum(1) - LNum(2) * h;
                        }
                    }
                    // Inside: the part of the whole cell; beyond the wall the
                    // exterior values over their own measure.
                    LNum ce = w * half * (LNum(1) - in * whole);
                    if (cmxe >= 0)
                        ce *= ad::select(in - LNum(0.5), LNum(1),
                                         LNum::of(p.read(cmx, d.x_mask, 0, at(o))) / LNum::of(p.read(cmxe, d.x_mask, 0, at(o))));
                    ue += sample(d, field, at(o), false, w * in * half) + sample(d, field, at(o), true, ce);
                }
        if (flag.is(1)) return ue;
        return ad::select(flag - LNum(0.5), ue, up);
    };
    // The number of targets along each axis (the indices of the velocity samples' tables).
    int target_count[3] = {1, 1, 1};
    auto velocity_at = [&](const IxDir& d, const int* t, int top, int field = -1) {
        if (field < 0) field = fx;
        if (top < 0 || top > g.vel_order) top = g.vel_order;
        if (walls) return velocity_walls(d, t, top, field, target_count);
        int slo[3], scnt[3];
        Scalar wa[3][ix_vel_pts];
        for (int a = 0; a < 3; ++a) {
            const IxAxis& s = d.vel[a];
            const int o = a < g.n ? top : 0;
            slo[a] = s.lo[o];
            scnt[a] = s.cnt[o];
            for (int q = 0; q < scnt[a]; ++q) wa[a][q] = s.w[o][q];
        }
        LNum u = 0;
        for (int q2 = 0; q2 < scnt[2]; ++q2)
            for (int q1 = 0; q1 < scnt[1]; ++q1)
                for (int q0 = 0; q0 < scnt[0]; ++q0) {
                    const int jdx[3] = {t[0] + slo[0] + q0, t[1] + slo[1] + q1, t[2] + slo[2] + q2};
                    const Scalar w = d.rep_sign * wa[0][q0] * wa[1][q1] * wa[2][q2];
                    if (w == Scalar(0)) continue;
                    u += sample(d, field, off(jdx), false, LNum(w));
                }
        return u;
    };

    // The densities of component c of a field (alpha, or the carrier) in the
    // pencil of target t along d on the grid gk (the kernel's, or that of a
    // reference's face values). At walls t is a target of the representative
    // face prep, whose slots density() lays out as those of every face of
    // its wall class. The layout can depend on whether the field has
    // exterior values (dual cells cut by the wall): then both are formed and
    // the flag picks one (`layout`: the flag of the frozen node's weights
    // for the densities they are applied to). `only`: these slots of a pencil
    // beside a target's (beside_density()).
    struct Pencil {
        IxCell plain, with; // without and with exterior values
        bool two = false;          // whether they differ
        LNum flag;
        LNum v[ix_slots]; // the densities
    };
    auto pencil_on = [&](const IxGrid& gk, const Density& D, int c, const IxDir& d, const int* t,
                         const LNum* layout = nullptr, const Slots* only = nullptr) {
        Pencil P;
        const Slots slots = only ? *only : Slots{gk.slot_lo, gk.slot_hi};
        if (!walls) {
            IxCell& cell = P.plain;
            cell.axis = d.b;
            for (int m = slots.lo; m <= slots.hi; ++m) {
                int jdx[3] = {t[0], t[1], t[2]};
                jdx[d.b] += d.left_off + m - ix_left;
                const LNum inv = LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jdx)));
                P.v[m] = cell.v[m] = D.in(d.a_mask, c, off(jdx)) * inv;
                cell.valid |= 1u << m;
                cell.aidx[m] = 0;
                cell.physical = cind >= 0;
                if (cell.physical) cell.ratio[m] = LNum::of(p.read(cind, d.a_mask, c, off(jdx)));
            }
            return P;
        }
        const IxGrid at = around_face(gk, t);
        const WallCell W[2] = {wall_cell(at, d, t, false, only), wall_cell(at, d, t, true, only)};
        auto fill = [&](const WallCell& own, const WallCell& out, bool ext, IxCell& cell) {
            static_cast<IxCellMeta&>(cell) = own.meta;
            cell.physical = cind >= 0;
            for (int m = slots.lo; m <= slots.hi; ++m) {
                if (own.meta.aidx[m] >= 0) {
                    const ir::Offset o = off(own.own[m].data());
                    cell.v[m] = D.in(d.a_mask, c, o) *
                                (LNum(own.meta.ainv[m]) / LNum::of(p.read(cma, d.a_mask, 0, o)));
                    if (cell.physical) cell.ratio[m] = LNum::of(p.read(cind, d.a_mask, c, o));
                }
                if (!ext) continue;
                for (const auto& [q, w] : out.out[m]) {
                    const ir::Offset o = off(q.data());
                    cell.v[m] += D.ex(d.a_mask, c, o) * (LNum(w) / LNum::of(p.read(cmae, d.a_mask, 0, o)));
                }
            }
        };
        P.flag = layout ? *layout : D.flag;
        P.two = !P.flag.constant() && !W[0].alike(W[1]);
        if (P.two) {
            fill(W[0], W[0], false, P.plain);
            fill(W[1], W[1], true, P.with);
            for (int m = 0; m < ix_slots; ++m) P.v[m] = ad::select(P.flag - LNum(0.5), P.with.v[m], P.plain.v[m]);
        } else {
            fill(P.flag.is(1) ? W[1] : W[0], W[1], !P.flag.is(0), P.plain);
            for (int m = 0; m < ix_slots; ++m) P.v[m] = P.plain.v[m];
        }
        return P;
    };
    auto pencil = [&](const Density& D, int c, const IxDir& d, const int* t, const LNum* layout = nullptr) {
        return pencil_on(g, D, c, d, t, layout);
    };
    // The reconstruction weights for the upwind slot of either sign of u
    // (lam[0]: u >= 0, the left cell upwind; lam[1]: u < 0): the side's rule
    // with the sign switch, the blend of both sides with a smooth one. Where
    // the weights are only applied to the densities they come from, a rule may
    // give its face value in `add` instead (MP5, whose choices between forms
    // are many times as long as those between values), with zero weights.
    auto recon_layout = [&](const IxCell& cell, const LNum& eps, const LNum& u, LNum (*lam)[ix_slots], LNum* add) {
        if (g.kind == ReconCentered) {
            recon_centered(g, cell, lam[0]);
            for (int m = 0; m < ix_slots; ++m) lam[1][m] = lam[0][m];
            return;
        }
        LNum side[2][ix_slots], value[2] = {0, 0};
        for (int s = 0; s < 2; ++s)
            if (!(add && g.kind == ReconMP5 && !g.bvd && lower_mp5(g, cell, s == 1, value[s])))
                recon_side(g, eps, cell, s == 1, side[s]);
        if (g.upwind_switch == UpwindSign) {
            for (int s = 0; s < 2; ++s) {
                for (int m = 0; m < ix_slots; ++m) lam[s][m] = side[s][m];
                if (add) add[s] = value[s];
            }
            return;
        }
        const Real delta = g.switch_width;
        LNum th;
        if (g.upwind_switch == UpwindTanh) {
            th = LNum(0.5) * (LNum(1) + ad::tanh(u / LNum(delta)));
        } else {
            const LNum r = u * u + LNum(delta * delta);
            th = LNum(0.5) * (LNum(1) + u / LNum::of(p.function(PointwiseFunction::Sqrt, r.r)));
        }
        for (int m = 0; m < ix_slots; ++m) lam[0][m] = lam[1][m] = th * side[0][m] + (LNum(1) - th) * side[1][m];
        if (add) add[0] = add[1] = th * value[0] + (LNum(1) - th) * value[1];
    };
    auto recon_both = [&](const Pencil& cell, const LNum& eps, const LNum& u, LNum (*lam)[ix_slots], LNum* add) {
        recon_layout(cell.plain, eps, u, lam, add);
        if (!cell.two) return;
        LNum le[2][ix_slots], ae[2] = {0, 0};
        recon_layout(cell.with, eps, u, le, add ? ae : nullptr);
        for (int s = 0; s < 2; ++s) {
            for (int m = 0; m < ix_slots; ++m) lam[s][m] = ad::select(cell.flag - LNum(0.5), le[s][m], lam[s][m]);
            if (add) add[s] = ad::select(cell.flag - LNum(0.5), ae[s], add[s]);
        }
    };
    // The widening of the interval of a 0-form's face value (face_widening()).
    auto widening = [&](const Pencil& cell) {
        const LNum w = face_widening(g, cell.plain);
        return cell.two ? ad::select(cell.flag - LNum(0.5), face_widening(g, cell.with), w) : w;
    };
    // The densities of two pencils in one layout, added.
    auto summed = [](Pencil a, const Pencil& b) {
        for (int m = 0; m < ix_slots; ++m) {
            a.plain.v[m] += b.plain.v[m];
            a.with.v[m] += b.with.v[m];
            a.v[m] += b.v[m];
        }
        return a;
    };
    auto dot_of = [](const LNum* lam, const LNum* v) {
        LNum s = 0;
        for (int m = 0; m < ix_slots; ++m) s += lam[m] * v[m];
        return s;
    };
    auto dot = [&](const LNum* lam, const Pencil& cell) { return dot_of(lam, cell.v); };
    const int ups[2] = {ix_left, ix_right};

    // A reference state read by the kernel (single pass): its densities and
    // face values r_f (an offset reference) or sigma_ref,f (a ratio one).
    const bool offset_ref = reference_.kind == RefOffset, ratio_ref = reference_.kind == RefRatio;
    const int fref = reference_.kind != RefNone ? held(reference_.form, "the reference state") : -1;
    const int frcar = ratio_ref ? held(reference_.carrier, "the carrier of the reference state") : -1;
    const bool reads_faces = reference_.kind != RefNone || scaled;
    if (reads_faces && !faces.supplied && !faces.num)
        return refuse("the reference's face values are not given");
    if (scaled)
        for (const auto& gr : groups_)
            if (gr.ndir != 1) return refuse("face values scale n-forms only");
    const int fsup = reads_faces && faces.supplied
                         ? p.add_coefficient(faces.supplied->global_vec(), tdm_, false, "the reference's face values")
                         : -1;
    const int ffn = reads_faces && fsup < 0 ? held(faces.num, "the reference state (face values)") : -1;
    const int ffd = reads_faces && fsup < 0 ? held(faces.den, "the denominator of the reference's face values") : -1;
    // The face value of the reference at target t along d (ReferenceFaces):
    // supplied, or the centered reconstruction of order faces.order of num's
    // densities over den's (up to the factor that the quotient cancels), or
    // of num's alone.
    IxGrid gf = g;
    std::vector<RtEntry> face_tables;
    if (reads_faces && fsup < 0) {
        const int r = faces.order / 2;
        gf.kind = ReconCentered;
        gf.order = faces.order;
        gf.slot_lo = ix_left - std::max(r - 1, 1);
        gf.slot_hi = ix_right + std::max(r - 1, 1);
        gf.cset = CandNone;
        gf.ao = AoNone;
        if (gf.irregular) {
            const IxDir& d0 = groups_.front().dirs[0];
            face_tables = make_recon_tables(gf, d0.alpha_dual, d0.left_off);
            gf.rt = face_tables.data();
        }
    }
    auto face_at = [&](const IxDir& d, const IxGroup& gr, int c, const int* t) -> LNum {
        if (fsup >= 0) return LNum::of(p.read(fsup, gr.dst_axes, c, off(t)));
        auto centered = [&](int f) {
            const Pencil cell = pencil_on(gf, field_density(f), c, d, t);
            LNum lam[ix_slots];
            recon_centered(gf, cell.plain, lam);
            LNum s = dot_of(lam, cell.plain.v);
            if (cell.two) {
                recon_centered(gf, cell.with, lam);
                s = ad::select(cell.flag - LNum(0.5), dot_of(lam, cell.with.v), s);
            }
            return s;
        };
        return ffd < 0 ? centered(ffn) : centered(ffn) / centered(ffd);
    };

    // The face value at target t along d of component c, upwind for u, and
    // the upwind density aup there (the cell the face bound blends toward);
    // rf the face value of an offset reference.
    const bool bounded = face_bounded(g);
    // The frozen node computes the weights (and the face bound's blend and
    // upwind density) from omega and applies them to beta: fw is then the
    // value of the weights on omega, which the clip of the product
    // correction reads.
    auto face_value = [&](const IxDir& d, int c, const int* t, const LNum& u, const LNum& rf, LNum& aup,
                          LNum* fw = nullptr) {
        const Pencil cell = pencil(data, c, d, t, frozen ? &weigh.flag : nullptr);
        const Pencil wc = frozen ? pencil(weigh, c, d, t) : cell;
        // With an offset reference, its densities in the layout of the deviation's, and the total ones.
        LNum ru[2] = {0, 0};
        Pencil total = wc;
        if (offset_ref) {
            const Pencil rc = pencil(field_density(fref), c, d, t, &weigh.flag);
            for (int s = 0; s < 2; ++s) ru[s] = rc.v[ups[s]];
            total = summed(wc, rc);
        }
        aup = ad::select(u, wc.v[ix_left] + ru[0], wc.v[ix_right] + ru[1]);
        const LNum k0 = offset_ref ? rf : LNum(0);
        const LNum eps = reads_eps ? epsilon(d.b, c) : LNum(0);
        LNum lam[2][ix_slots];
        LNum add[2] = {0, 0};
        recon_both(wc, eps, u, lam, frozen || bounded ? nullptr : add);
        LNum k[2] = {k0 + add[0], k0 + add[1]};
        // The face bound: the weights blended toward the
        // upwind cell, which the sign of u picks (with an offset reference
        // toward the upwind total, bound_face_ref()).
        if (bounded && g.kind != ReconCentered) {
            const LNum wider = widening(total);
            for (int s = 0; s < 2; ++s) {
                if (offset_ref) bound_face_ref(g, wc.v, wider, ups[s], ru[s], rf, lam[s], k[s]);
                else bound_face(g, wc.v, wider, ups[s], lam[s]);
            }
        }
        auto value = [&](const Pencil& x) {
            if (g.kind == ReconCentered || (g.upwind_switch != UpwindSign && !bounded)) return dot(lam[0], x) + k[0];
            return ad::select(u, dot(lam[0], x) + k[0], dot(lam[1], x) + k[1]);
        };
        if (fw) *fw = value(wc);
        return value(cell);
    };

    // MixingRatio (mixing_ratio_cells() without a reference): per target the
    // weights mu of the face ratio, the carrier's face value rho_f, the
    // carrier upwind, the ratio interval and the face ratio sigma that the
    // plan reads (the bound itself where the clip holds it there).
    struct Mix {
        LNum mu[ix_slots];
        LNum ks, rho_f, rho_up, lo, hi, sig;
    };
    const bool mix = mixing(g);
    int fcar = -1; // none for the volume form
    if (mix && !g.car_unit)
        fcar = in.carrier >= 0
                   ? b.input(in.carrier)
                   : held(carrier_, "the carrier of the mixing ratio");
    // The carrier's epsilon along b (cscale: the domain mean of its squared differences).
    std::map<int, LNum> ceps_of;
    auto carrier_epsilon = [&](int bb) -> LNum {
        if (auto it = ceps_of.find(bb); it != ceps_of.end()) return it->second;
        LNum e;
        if (g.eps_fixed) {
            e = LNum(g.eps * Scalar(1) + eps_floor);
        } else {
            ir::Reduction red;
            red.op = ir::Reduce::Sum;
            const ir::Ref sref = p.reduced_scalar();
            red.scalar = p.node(sref).index;
            Real cnt = 0;
            for (const auto& gr : groups_)
                for (int dd = 0; dd < gr.ndir; ++dd) {
                    const IxDir& d = gr.dirs[dd];
                    if (d.b != bb) continue;
                    int q[3] = {0, 0, 0};
                    ++q[bb];
                    const ir::Ref rp = p.read(fcar, d.a_mask, 0), rq = p.read(fcar, d.a_mask, 0, roff(q));
                    const LNum mp = LNum::of(p.read(cma, d.a_mask, 0)), mq = LNum::of(p.read(cma, d.a_mask, 0, roff(q)));
                    const LNum ip = cind >= 0 ? LNum::of(p.read(cind, d.a_mask, 0)) : LNum(1),
                               iq = cind >= 0 ? LNum::of(p.read(cind, d.a_mask, 0, roff(q))) : LNum(1);
                    const LNum dr = LNum::of(rq) * iq / mq - LNum::of(rp) * ip / mp;
                    Real cells = 1;
                    const LNum term = full_pairs(d, dr * dr, cells);
                    red.terms.push_back(ir::Statement{fcar, d.a_mask, 0, {}, term.r});
                    cnt += cells;
                }
            b.reduce(std::move(red));
            const LNum scale = cnt > 0 ? LNum::of(sref) / LNum(Scalar(cnt)) : LNum(0);
            e = LNum(g.eps) * scale + LNum(eps_floor);
        }
        ceps_of.emplace(bb, e);
        return e;
    };
    // The volume form as the carrier in the slots of alpha's pencil (unit_density()): 1 in the cells of the
    // domain, an exterior slot counts where alpha has a nonzero exterior value.
    auto unit_pencil = [&](const Pencil& cell) {
        Pencil rc = cell;
        auto unit = [](IxCell& at) {
            for (int m = 0; m < ix_slots; ++m)
                at.v[m] = (at.valid >> m) & 1u ? LNum(1)
                          : (at.ext >> m) & 1u ? ad::select(-ad::abs(at.v[m]), LNum(0), LNum(1))
                                               : LNum(0);
        };
        unit(rc.plain);
        if (rc.two) unit(rc.with);
        for (int m = 0; m < ix_slots; ++m)
            rc.v[m] = rc.two ? ad::select(rc.flag - LNum(0.5), rc.with.v[m], rc.plain.v[m]) : rc.plain.v[m];
        return rc;
    };
    // The neighbours off the pencil of target t that bound the ratios of the cells at ix_left (cells[0]) and
    // ix_right (cells[1]): their ratios and carrier densities (near_pencils()).
    struct NearCells {
        std::vector<std::pair<LNum, LNum>> cells[2];
    };
    const Slots beside{ix_left - near_reach(g), ix_right + near_reach(g)};
    auto near_cells = [&](int c, const IxDir& d, const int* t) {
        NearCells N;
        for (int row = 0; row < near_rows(g); ++row) {
            int o[3];
            near_offset(g, d.b, row, o);
            const int q[3] = {t[0] + o[0], t[1] + o[1], t[2] + o[2]};
            const Pencil cell = pencil_on(g, weigh, c, d, q, nullptr, &beside);
            const Pencil rc =
                g.car_unit ? unit_pencil(cell) : pencil_on(g, field_density(fcar), 0, d, q, nullptr, &beside);
            LNum sref[ix_slots];
            if (ratio_ref) {
                const Pencil qa = pencil_on(g, field_density(fref), 0, d, q, nullptr, &beside),
                             qc = pencil_on(g, field_density(frcar), 0, d, q, nullptr, &beside);
                for (int m = beside.lo; m <= beside.hi; ++m)
                    sref[m] = ad::select(-qc.v[m], LNum(0), qa.v[m] / qc.v[m]);
            }
            for (int m = beside.lo; m <= beside.hi; ++m) {
                const LNum r = ad::select(-rc.v[m], LNum(0), cell.v[m] / rc.v[m] + sref[m]);
                for (int s = 0; s < 2; ++s)
                    if (std::abs(m - ix_left - s) <= near_reach(g)) N.cells[s].emplace_back(r, rc.v[m]);
            }
        }
        return N;
    };
    // ratio_interval() of the sign-upwind slot up over the pencil cells of
    // alpha (cell) and the carrier (rc) and the neighbours off the pencil (near), with the reference's ratios
    // sref.
    auto ratio_interval_of = [&](const Pencil& cell, const Pencil& rc, const IxCellMeta& layout, const NearCells& near,
                                 int up, const LNum* sref, LNum& lo, LNum& hi) {
        const int dn = up == ix_left ? ix_right : ix_left;
        // Whether slot m holds a positive carrier: f(yes) where it does.
        const unsigned usable = layout.valid | layout.ext;
        auto when = [&](int m, const LNum& yes, const LNum& no) {
            if (m < g.slot_lo || m > g.slot_hi) return no;
            if (m == up) return yes;
            if (!((usable >> m) & 1u)) return no;
            return ad::select(-rc.v[m], no, yes);
        };
        LNum sc[ix_slots];
        for (int m = 0; m < ix_slots; ++m)
            sc[m] = m < g.slot_lo || m > g.slot_hi ? LNum(0)
                                                   : ad::select(-rc.v[m], LNum(0), cell.v[m] / rc.v[m] + sref[m]);
        // ratio_bounds() of slot j over the cells with a positive carrier.
        auto bounds = [&](int j, LNum& blo, LNum& bhi) {
            constexpr Real big = 1e300;
            if (g.ratio == RatioGlobal) {
                blo = when(j, LNum(g.ratio_lo), LNum(-big));
                bhi = when(j, LNum(g.ratio_hi), LNum(big));
                return;
            }
            LNum mn = sc[j], mx = sc[j];
            for (int m = j - 1; m <= j + 1; m += 2) {
                mn = when(m, ad::min(mn, sc[m]), mn);
                mx = when(m, ad::max(mx, sc[m]), mx);
            }
            for (const auto& [r, c] : near.cells[j - ix_left]) {
                mn = ad::select(-c, mn, ad::min(mn, r));
                mx = ad::select(-c, mx, ad::max(mx, r));
            }
            if (g.ratio == RatioRelaxed) {
                LNum dd(0);
                for (int k = j - 1; k <= j + 1; ++k) {
                    const LNum cand = ad::max(dd, ad::abs(sc[k - 1] - LNum(2) * sc[k] + sc[k + 1]));
                    dd = when(k - 1, when(k, when(k + 1, cand, dd), dd), dd);
                }
                mn -= LNum(g.ratio_relax) * dd;
                mx += LNum(g.ratio_relax) * dd;
            }
            if (g.ratio == RatioSmooth) {
                LNum down, up;
                smooth_widening(g.ratio_relax, &sc[j - 2], down, up);
                auto inside = [&](LNum w) {
                    for (int m = j - 2; m <= j + 2; ++m) w = when(m, w, LNum(0));
                    return w;
                };
                mn -= inside(down);
                mx += inside(up);
            }
            blo = when(j, ad::max(mn, LNum(g.ratio_lo)), LNum(-big));
            bhi = when(j, ad::min(mx, LNum(g.ratio_hi)), LNum(big));
        };
        LNum lo_d, hi_d, lo_u, hi_u;
        bounds(dn, lo_d, hi_d);
        bounds(up, lo_u, hi_u);
        const LNum su = sc[up];
        const LNum l = ad::max(lo_d, su - LNum(g.ratio_c) * (hi_u - su));
        const LNum h = ad::min(hi_d, su + LNum(g.ratio_c) * (su - lo_u));
        lo = ad::min(l, su);
        hi = ad::max(h, su);
    };
    auto ratio_bounds = [&](const Pencil& cell, const Pencil& rc, const NearCells& near, int up,
                                      const LNum* sref, LNum& lo, LNum& hi) {
        ratio_interval_of(cell, rc, rc.plain, near, up, sref, lo, hi);
        if (!rc.two || (rc.plain.valid | rc.plain.ext) == (rc.with.valid | rc.with.ext)) return;
        LNum le, he;
        ratio_interval_of(cell, rc, rc.with, near, up, sref, le, he);
        lo = ad::select(rc.flag - LNum(0.5), le, lo);
        hi = ad::select(rc.flag - LNum(0.5), he, hi);
    };
    // The frozen node computes the weights, the ratio interval and the face ratio the clips read from omega
    // (cell), and applies the weights mu to beta (dcell).
    auto mixing_face = [&](const IxDir& d, int c, const int* t, const LNum& u, const LNum& sf) {
        const Pencil cell = pencil(weigh, c, d, t);
        const Pencil rc = g.car_unit ? unit_pencil(cell) : pencil(field_density(fcar), 0, d, t);
        const NearCells near = near_cells(c, d, t);
        const Pencil dcell = frozen ? pencil(data, c, d, t, &weigh.flag) : cell;
        // A ratio reference: its ratios sigma_ref (zero where its carrier is
        // not positive) and its face ratio sf.
        LNum sref[ix_slots];
        if (ratio_ref) {
            const Pencil qa = pencil(field_density(fref), 0, d, t), qc = pencil(field_density(frcar), 0, d, t);
            for (int m = g.slot_lo; m <= g.slot_hi; ++m) sref[m] = ad::select(-qc.v[m], LNum(0), qa.v[m] / qc.v[m]);
        }
        const LNum eps = reads_eps ? epsilon(d.b, c) : LNum(0);
        LNum lam[2][ix_slots], lrc[2][ix_slots];
        recon_both(cell, eps, u, lam, nullptr);
        // The volume form's face value is 1: no reconstruction and no face bound.
        if (!g.car_unit) recon_both(rc, reads_eps ? carrier_epsilon(d.b) : LNum(0), u, lrc, nullptr);
        Mix M[2];
        for (int s = 0; s < 2; ++s) {
            const int up = ups[s];
            Mix& R = M[s];
            const LNum rup = rc.v[up];
            LNum lo, hi;
            ratio_bounds(cell, rc, near, up, sref, lo, hi);
            const LNum su = cell.v[up] / rup + sref[up];
            // The carrier's face value, bounded like alpha's would be.
            LNum thr = 1, rho_f = 1;
            if (!g.car_unit) {
                LNum lr[ix_slots];
                for (int m = 0; m < ix_slots; ++m) lr[m] = lrc[s][m];
                if (g.bound == BoundPositive) thr = positive_theta(g.kappa, rc.v, up, lr);
                const LNum f0 = dot(lr, rc);
                blend_upwind(thr, up, lr);
                const LNum rho_b = dot(lr, rc);
                rho_f = ad::select(thr - LNum(1), rho_b, ad::select(f0, LNum(Scalar(g.kappa)) * rup, LNum(0)));
            }
            // The target ratio, clipped toward the upwind ratio into [lo, hi].
            LNum ls[ix_slots];
            for (int m = 0; m < ix_slots; ++m) ls[m] = lam[s][m];
            blend_upwind(thr, up, ls);
            // With a ratio reference the clip starts from the balanced base
            // beta = sf + (sigma_up - sigma_ref,up) where it lies in [lo, hi].
            const LNum target = sf + dot(ls, cell) / rho_f;
            const LNum beta = sf + cell.v[up] / rup;
            const LNum balanced = ratio_ref ? ad::select(beta - lo, ad::select(hi - beta, LNum(1), LNum(0)), LNum(0))
                                            : LNum(0);
            const LNum base = ratio_ref ? ad::select(balanced - LNum(1), beta, su) : su;
            const LNum th = clip_theta(base, target, lo, hi);
            LNum mu[ix_slots];
            for (int m = 0; m < ix_slots; ++m) mu[m] = th * ls[m] / rho_f;
            mu[up] += (LNum(1) - th) / rup;
            const LNum ks = ratio_ref ? ad::select(balanced - LNum(1), sf, (LNum(1) - th) * sref[up] + th * sf) : LNum(0);
            const LNum sig_free = dot(mu, cell) + ks;
            const LNum sig_full = ad::select(th - LNum(1), sig_free, ad::select(hi - target, lo, hi));
            // No carrier at the face (rho_f <= 0): the upwind ratio.
            LNum mu0[ix_slots];
            for (int m = 0; m < ix_slots; ++m) mu0[m] = LNum(0);
            mu0[up] = LNum(1) / rup;
            const LNum sig0 = dot(mu0, cell) + sref[up];
            const LNum nof = -rho_f; // >= 0: no carrier at the face
            // No carrier upwind (rc_up <= 0): nothing leaves the cell.
            const LNum none = -rup;
            for (int m = 0; m < ix_slots; ++m)
                R.mu[m] = ad::select(none, LNum(0), ad::select(nof, mu0[m], mu[m]));
            R.ks = ad::select(none, LNum(0), ad::select(nof, sref[up], ks));
            R.rho_f = ad::select(none, LNum(0), ad::select(nof, LNum(0), rho_f));
            R.rho_up = rup;
            R.lo = ad::select(none, LNum(0), lo);
            R.hi = ad::select(none, LNum(0), hi);
            R.sig = ad::select(none, LNum(0) + LNum(0), ad::select(nof, sig0, sig_full));
        }
        // The sign-upwind side.
        Mix R;
        for (int m = 0; m < ix_slots; ++m) R.mu[m] = ad::select(u, M[0].mu[m], M[1].mu[m]);
        R.ks = ad::select(u, M[0].ks, M[1].ks);
        R.rho_f = ad::select(u, M[0].rho_f, M[1].rho_f);
        R.rho_up = ad::select(u, M[0].rho_up, M[1].rho_up);
        R.lo = ad::select(u, M[0].lo, M[1].lo);
        R.hi = ad::select(u, M[0].hi, M[1].hi);
        R.sig = ad::select(u, M[0].sig, M[1].sig);
        // The face ratio mu . v + ks the flux reads.
        return std::make_pair(R, dot(R.mu, dcell) + R.ks);
    };

    // The flux of a face with a mixing ratio: the carrier's
    // flux u0 rho_f and the ratio's product correction, both clipped with
    // the face bound, over the face ratios sigma_r = mu_r . v_r.
    // With a ratio reference sf holds its face ratios at the targets: the
    // ratio's part is that of the deviation sigma - sf.
    // us: the side velocities (the frozen node's s), which the clips read; u the samples the flux holds; R and
    // fr what mixing_face() gives at the targets.
    auto mixing_flux = [&](const IxPlan& P, const IxTerms& T, bool split, const LNum* u, const LNum* us,
                           const LNum* sf, const Mix* R, const LNum* fr) {
        auto ucor = [split](int r) { return split ? r + 1 : r; };
        const int nt = P.n;
        LNum sig[ix_plan_max], rho[ix_plan_max], rs[ix_plan_max], rr[ix_plan_max];
        for (int r = 0; r < nt; ++r) {
            sig[r] = R[r].sig;
            rho[r] = R[r].rho_f;
            rs[r] = rho[r] * (sig[r] - sf[r]);
            rr[r] = rho[r] * sf[r];
        }
        LNum K[ix_plan_max];
        LNum C[ix_plan_max][ix_plan_max];
        C[0][0] = R[0].rho_f;
        if (T.nt > 0) {
            auto lu = [&](int t) {
                LNum s = 0;
                for (int r = 0; r < nt; ++r)
                    if (T.Lu[t][r] != Scalar(0)) s += LNum(T.Lu[t][r]) * us[ucor(r)];
                return s;
            };
            auto la = [&](int t, const LNum* x) {
                LNum s = 0;
                for (int r = 0; r < nt; ++r)
                    if (T.La[t][r] != Scalar(0)) s += LNum(T.La[t][r]) * x[r];
                return s;
            };
            const LNum u0 = us[0];
            LNum pr = 0;
            for (int t = 0; t < T.nt; ++t) pr += LNum(T.c[t]) * lu(t) * la(t, rho);
            LNum thr = 1;
            LNum F = u0 * R[0].rho_f + pr;
            if (g.bound == BoundPositive) {
                const LNum top = LNum(Scalar(g.kappa)) * ad::max(R[0].rho_up, LNum(0));
                const LNum target = R[0].rho_f + pr / u0;
                const LNum th = clip_theta(R[0].rho_f, target, LNum(0), top);
                // Clipped, the carrier's effective face value is the bound itself.
                const LNum Fc = ad::select(th - LNum(1), F, ad::select(target, u0 * top, LNum(0)));
                const LNum th0 = ad::select(-ad::abs(pr), LNum(1), LNum(0));
                const LNum zero_u = -ad::abs(u0); // >= 0 where u0 == 0
                thr = ad::select(zero_u, th0, th);
                F = ad::select(zero_u, th0 * pr, Fc);
            }
            LNum ps = 0;
            for (int t = 0; t < T.nt; ++t) ps += LNum(T.c[t]) * lu(t) * (la(t, rs) - (sig[0] - sf[0]) * la(t, rho));
            // ths: the clip of the ratio's correction (F != 0 and a positive upwind carrier), else 1 where
            // there is nothing to correct and 0 otherwise.
            const LNum none = ad::select(-ad::abs(ps), LNum(1), LNum(0));
            const LNum clip = clip_theta(sig[0], sig[0] + ps / F, R[0].lo, R[0].hi);
            const LNum ths = ad::select(-ad::abs(F), none, ad::select(-R[0].rho_up, none, clip));
            for (int t = 0; t < T.nt; ++t) {
                const LNum lr = la(t, rho);
                const LNum k0 = (thr - ths) * LNum(T.c[t]);
                const LNum ks = ths * LNum(T.c[t]);
                for (int q = 0; q < nt; ++q) {
                    if (T.Lu[t][q] == Scalar(0)) continue;
                    C[ucor(q)][0] += k0 * LNum(T.Lu[t][q]) * lr;
                    for (int r = 0; r < nt; ++r)
                        if (T.La[t][r] != Scalar(0)) C[ucor(q)][r] += ks * LNum(T.Lu[t][q] * T.La[t][r]) * rho[r];
                    if (ratio_ref) K[ucor(q)] += ks * LNum(T.Lu[t][q]) * (sf[0] * lr - la(t, rr));
                }
            }
        }
        LNum val = 0;
        for (int r = 0; r < nt; ++r) {
            LNum coef = 0;
            for (int q = 0; q < P.nu; ++q) coef += C[q][r] * u[q];
            if (coef.is(0)) continue;
            val += coef * fr[r];
        }
        for (int q = 0; q < P.nu; ++q) val += K[q] * u[q];
        return val;
    };

    // ---- Block stencils (ExtrusionStencil::Block, Directional and Sector). The shift of a block is a constant at
    // every face of a wall class (0, and +-L for the one-sided candidates, away from walls).
    std::map<const Scalar*, int> block_tables;
    auto block_table = [&](const Scalar* M, int rows, int cols, const char* what) {
        if (auto it = block_tables.find(M); it != block_tables.end()) return it->second;
        const int t = p.add_matrix(rows, cols,
                                   std::vector<Scalar>(M, M + static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)),
                                   what);
        block_tables.emplace(M, t);
        return t;
    };
    // The densities the blocks read: alpha's (dof), or the carrier's of a mixing ratio.
    const Density* block_read = &weigh;
    int block_id = 0; // 0: weigh, 1: the frozen node's beta, 2: the carrier
    // The densities the weights are applied to, when they differ from block_read's (the frozen node's beta).
    bool block_split = frozen;
    // Whether the sides' face values come with their size (the cancellation guard of a mixing ratio's face ratio).
    bool block_sizes = false;
    // Whether the cell j is one of the ghosted box: beyond walls it ends with the ghost layers.
    auto in_ghosts = [&](const int* j) {
        for (int a = 0; a < n; ++a)
            if (!g.periodic[a] && (j[a] < -static_cast<int>(a_width) || j[a] >= g.N[a] + static_cast<int>(a_width))) return false;
        return true;
    };
    // Whether the cell j holds an owned value: along b the blocks also reach beyond the wall upstream (BlockRange).
    auto block_owned = [&](const IxDir& d, const int* j) { return in_ghosts(j) && block_inside(g, d, d.b, j[d.b]); };
    // The density of D in the cell j of a block: beyond the wall upstream that of the exterior
    // values.
    auto block_density = [&](const Density& D, const IxDir& d, int c, const int* j) -> LNum {
        if (block_owned(d, j)) return D.in(d.a_mask, c, off(j)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(j))));
        if (!in_ghosts(j) || D.flag.is(0)) return LNum(0);
        const IxGrid at = around_face(g, j);
        LNum s = 0;
        clipped_exterior_terms(at, d, j, 0, ones.data(), Scalar(1), [&](int idx, Scalar w) {
            const ir::Offset o = off(cell_at(at, idx).data());
            s += D.ex(d.a_mask, c, o) * (LNum(w) / LNum::of(p.read(cmae, d.a_mask, 0, o)));
        });
        return s;
    };
    // The densities the indicators read: the physical ones with IndicatorSpace::Physical (as recon_side() does
    // for the pencils), beyond a wall with the ratio of the cell jC of the block.
    auto indicated = [&](const IxDir& d, int c, const int* jC, const int* j, const LNum& v) {
        if (cind < 0) return v;
        const int* at = block_owned(d, j) ? j : jC;
        return block_owned(d, at) ? v * LNum::of(p.read(cind, d.a_mask, c, off(at))) : v;
    };
    // The candidate polynomials of the blocks, fitted axis by axis (AxisFit). The sums over a block along the axes
    // other than b are temporaries on the cells of the form, which the faces around them share; along b the faces
    // sum them, since beyond the wall upstream the blocks reach the exterior values. The shift of a block along
    // each of the other axes is that of its cell there.
    std::map<std::tuple<int, int, bool>, AxisFit> axis_fits;
    auto axis_fit = [&](int L, int s, bool averaged) -> const AxisFit& {
        const auto key = std::make_tuple(L, s, averaged);
        auto it = axis_fits.find(key);
        if (it == axis_fits.end()) it = axis_fits.emplace(key, make_axis_fit(L, s, averaged)).first;
        return it->second;
    };
    // The shift along a of the blocks of level L of the cell j: `lean` -1 or 1 for the one-sided blocks, as far as
    // the walls allow.
    auto axis_shift = [&](int a, int count, int j, int L, int lean) {
        if (g.periodic[a]) return lean * L;
        return std::min(std::max(lean * L, L - j), count - 1 - j - L);
    };
    auto cells_along = [&](const IxDir& d, int a) { return ((d.a_mask >> a) & 1u) ? g.N[a] : g.N[a] + 1; };
    auto averaged_along = [&](const IxDir& d, int a) { return (((d.a_mask >> a) & 1u) != 0) != (d.alpha_dual != 0); };
    static const char* const axis_names = "xyz";
    // values(k) where case_of(j) is the k-th of its values along a, the commonest first.
    auto by_case = [&](int a, int count, const std::function<int(int)>& case_of, const std::string& what,
                       const std::function<std::vector<LNum>(int)>& values) {
        std::vector<int> cases;
        std::vector<Scalar> id(static_cast<std::size_t>(count));
        std::map<int, int> times;
        for (int j = 0; j < count; ++j) ++times[case_of(j)];
        for (const auto& kv : times) cases.push_back(kv.first);
        std::stable_sort(cases.begin(), cases.end(), [&](int x, int y) { return times[x] > times[y]; });
        for (int j = 0; j < count; ++j)
            id[static_cast<std::size_t>(j)] =
                Scalar(static_cast<Real>(std::find(cases.begin(), cases.end(), case_of(j)) - cases.begin()));
        std::vector<LNum> chain = values(cases.back());
        if (cases.size() == 1) return chain;
        const int t = p.add_table(a, 1, false, std::move(id), what);
        for (std::size_t k = cases.size() - 1; k-- > 0;) {
            const LNum here = LNum(Scalar(static_cast<Real>(k) + 0.5)) - LNum::of(p.table(t, 0));
            const std::vector<LNum> v = values(cases[k]);
            for (std::size_t i = 0; i < chain.size(); ++i) chain[i] = ad::select(here, v[i], chain[i]);
        }
        return chain;
    };
    auto by_shift = [&](const IxDir& d, int a, int L, int lean, const std::function<std::vector<LNum>(int)>& values) {
        if (g.periodic[a]) return values(lean * L);
        const int count = cells_along(d, a);
        return by_case(a, count, [&](int j) { return axis_shift(a, count, j, L, lean); },
                       std::string("the shifts of the blocks along ") + axis_names[a], values);
    };
    // What a sum over a block reads: the densities D (`id` tells them apart), those the indicators read or
    // (`plain`) the reference ones, or their absolute values.
    enum BlockValues : int { BlockIndicated, BlockPlain, BlockAbsolute };
    // The layers beyond a wall that hold exterior values.
    const int layers = static_cast<int>(a_width);
    // The temporaries sums[(i, k)] of the block of level L of a cell over the axes `other` of d (without b, at most
    // two), leaning by lean[a], in the polynomials i and k along them. With beyond = -1 or 1 (exterior values):
    // the cells within `layers` of the low or the high wall along b hold the sums of the cells `layers` further out,
    // which lie beyond it. (One set for each wall: with a single one a face would list reads that no face does.)
    using BlockSums = std::map<std::pair<int, int>, int>;
    std::map<std::vector<int>, BlockSums> block_sums;
    auto other_axes = [&](const IxDir& d) {
        std::vector<int> other;
        for (int a = 0; a < n; ++a)
            if (a != d.b) other.push_back(a);
        return other;
    };
    std::function<const BlockSums&(const IxDir&, int, const std::vector<int>&, int, const int*, BlockValues, int)>
        sums_of = [&](const IxDir& d, int c, const std::vector<int>& axes, int L, const int* lean, BlockValues kind,
                      int beyond) -> const BlockSums& {
        const Density& D = *block_read;
        std::vector<int> key{static_cast<int>(d.a_mask), c, block_id, L, static_cast<int>(kind), beyond, beyond != 0 ? d.b : -1};
        for (int a : axes) key.insert(key.end(), {a, lean[a]});
        if (auto it = block_sums.find(key); it != block_sums.end()) return it->second;
        const int a = axes.back(), w = 2 * L + 1;
        const int degree = kind == BlockAbsolute ? 0 : 2 * L;
        const BlockSums* before = nullptr;
        if (axes.size() > 1) before = &sums_of(d, c, {axes.front()}, L, lean, kind, beyond);
        std::vector<std::pair<int, int>> names; // the polynomials along the first axis and along a
        if (before) {
            for (int i = 0; i <= degree; ++i)
                for (int k = 0; i + k <= degree; ++k) names.emplace_back(i, k);
        } else {
            for (int i = 0; i <= degree; ++i) names.emplace_back(i, 0);
        }
        // The value at the offset o along a of what is summed.
        auto value = [&](int i, int o) -> LNum {
            int at[3] = {0, 0, 0};
            at[a] = o;
            if (before) {
                const ir::Offset r = roff(at);
                LNum x = LNum::of(p.read(before->at({i, 0}), d.a_mask, c, r));
                if (walls && o != 0) x = LNum::of(p.guard(x.r, fom, d.a_mask, r));
                return x;
            }
            LNum v;
            if (beyond != 0) {
                at[d.b] = beyond * layers;
                // Read by the cells next to the wall only (guard_clamped): what reads them is on the wall's rank.
                v = D.ex(d.a_mask, c, roff(at)) * (LNum(1) / LNum::of(p.read(cmae, d.a_mask, 0, roff(at))));
                v = LNum::of(p.guard(v.r, fom, d.a_mask, {0, 0, 0}, ir::guard_clamped));
            } else {
                v = D.in(d.a_mask, c, roff(at)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, roff(at))));
                if (kind != BlockPlain && cind >= 0) v *= LNum::of(p.read(cind, d.a_mask, c, roff(at)));
            }
            return kind == BlockAbsolute ? ad::abs(v) : v;
        };
        auto summed = [&] {
            return by_shift(d, a, L, lean[a], [&](int s) {
                const AxisFit& f = axis_fit(L, s, averaged_along(d, a));
                std::map<std::pair<int, int>, LNum> read;
                std::vector<LNum> out;
                for (const auto& [i, k] : names) {
                    const int mine = before ? k : i, of = before ? i : 0;
                    LNum sum = 0;
                    for (int q = 0; q < w; ++q) {
                        const Scalar m = kind == BlockAbsolute ? Scalar(1) / Scalar(w) : f.at[static_cast<std::size_t>(mine * w + q)];
                        if (m == Scalar(0)) continue;
                        auto it = read.find({of, q});
                        if (it == read.end()) it = read.emplace(std::make_pair(of, q), value(of, s - L + q)).first;
                        sum += LNum(m) * it->second;
                    }
                    out.push_back(sum);
                }
                return out;
            });
        };
        std::vector<LNum> v;
        if (beyond != 0 && !before) {
            const int count = cells_along(d, d.b);
            v = by_case(d.b, count, [&](int j) { return beyond < 0 ? j < layers : j >= count - layers; },
                        std::string("the cells next to the ") + (beyond < 0 ? "low" : "high") + " wall along " + axis_names[d.b],
                        [&](int near) { return near ? summed() : std::vector<LNum>(names.size()); });
        } else {
            v = summed();
        }
        BlockSums out;
        const int group = p.new_local_group();
        std::string along(1, axis_names[a]);
        if (before) along = std::string(1, axis_names[axes.front()]) + " and " + along;
        for (std::size_t i = 0; i < names.size(); ++i) {
            const int t = p.add_temporary(aspace_,
                                          "sum " + std::to_string(i) + " over the blocks along " + along, group);
            b.define_local(ir::Statement{t, d.a_mask, c, ir::Region{}, ir::clamped_at_walls(p, v[i].r, d.a_mask)});
            out.emplace(names[i], t);
        }
        return block_sums.emplace(key, std::move(out)).first->second;
    };
    // The sum (i, k) for the cell j, which along b may lie beyond a wall.
    auto block_sum = [&](const IxDir& d, int c, const std::vector<int>& other, int L, const int* lean, BlockValues kind,
                         const std::pair<int, int>& name, const int* j) -> LNum {
        int at[3] = {j[0], j[1], j[2]}, beyond = 0;
        if (!block_inside(g, d, d.b, j[d.b])) {
            if (!in_ghosts(j) || block_read->flag.is(0)) return LNum(0);
            beyond = j[d.b] < 0 ? -1 : 1;
            at[d.b] -= beyond * layers;
        }
        if (other.empty()) {
            const LNum v = block_density(*block_read, d, c, j);
            const LNum x = kind == BlockPlain || beyond != 0 || cind < 0 ? v : v * LNum::of(p.read(cind, d.a_mask, c, off(j)));
            return kind == BlockAbsolute ? ad::abs(x) : x;
        }
        const int t = sums_of(d, c, other, L, lean, kind, beyond).at(name);
        const ir::Offset o = off(at);
        LNum x = LNum::of(p.read(t, d.a_mask, c, o));
        if (walls && o != ir::Offset{0, 0, 0}) x = LNum::of(p.guard(x.r, fom, d.a_mask, o));
        return x;
    };
    // The factor of the exterior densities that the indicators of the cell jC read (indicated()).
    auto beyond_factor = [&](const IxDir& d, int c, const int* jC, BlockValues kind) {
        return kind == BlockPlain || cind < 0 || !block_owned(d, jC) ? LNum(1) : LNum::of(p.read(cind, d.a_mask, c, off(jC)));
    };
    // The entries values(s) along a by the shift s of the blocks of level L, from tables along the axis.
    auto entries_by_shift = [&](const IxDir& d, int a, int L, int lean, const char* what,
                                const std::function<std::vector<Scalar>(int)>& values) {
        std::vector<LNum> out;
        if (g.periodic[a]) {
            for (Scalar x : values(lean * L)) out.push_back(LNum(x));
            return out;
        }
        const int count = cells_along(d, a);
        std::vector<Scalar> all;
        std::size_t width = 0;
        for (int j = 0; j < count; ++j) {
            const std::vector<Scalar> v = values(axis_shift(a, count, j, L, lean));
            width = v.size();
            all.insert(all.end(), v.begin(), v.end());
        }
        const int t = p.add_table(a, static_cast<int>(width), false, std::move(all), std::string(what) + axis_names[a]);
        for (std::size_t k = 0; k < width; ++k) out.push_back(LNum::of(p.table(t, static_cast<int>(k))));
        return out;
    };
    // The coefficients, in the monomials of IxGrid::blk_exp, of the polynomial of level L on the block of the cell jC
    // that is shifted by sb along b and leans by lean[a] along the others: the least-squares one with the density of
    // jC matched exactly. That is the unconstrained one u plus phi(C) (v_C - u(C)) / |phi(C)|^2, phi the orthonormal
    // products.
    auto fit_block = [&](const IxDir& d, int c, const int* jC, int L, int sb, const int* lean, BlockValues kind,
                         std::vector<LNum>& coef) {
        const std::vector<int> other = other_axes(d);
        const int w = 2 * L + 1, D = 2 * L;
        const AxisFit& fb = axis_fit(L, sb, averaged_along(d, d.b));
        const LNum beyond = beyond_factor(d, c, jC, kind);
        const int i_top = !other.empty() ? D : 0, k_top = other.size() > 1 ? D : 0;
        auto at = [&](int i, int k, int l) { return static_cast<std::size_t>((i * w + k) * w + l); };
        std::vector<LNum> u(at(w, 0, 0));
        for (int i = 0; i <= i_top; ++i)
            for (int k = 0; k <= k_top && i + k <= D; ++k) {
                LNum v[5];
                for (int r = 0; r < w; ++r) {
                    int j[3] = {jC[0], jC[1], jC[2]};
                    j[d.b] += sb - L + r;
                    v[r] = block_sum(d, c, other, L, lean, kind, {i, k}, j);
                    if (!block_owned(d, j)) v[r] *= beyond;
                }
                for (int l = 0; i + k + l <= D; ++l) {
                    LNum s = 0;
                    for (int r = 0; r < w; ++r) s += LNum(fb.at[static_cast<std::size_t>(l * w + r)]) * v[r];
                    u[at(i, k, l)] = s;
                }
            }
        // The polynomials along the other axes at C.
        std::vector<LNum> centre[2];
        for (std::size_t x = 0; x < 2; ++x) {
            if (x >= other.size()) {
                centre[x].assign(1, LNum(1));
                continue;
            }
            const int a = other[x];
            centre[x] = entries_by_shift(d, a, L, lean[a], "the polynomials of the blocks on their cell along ",
                                         [&](int s) { return axis_fit(L, s, averaged_along(d, a)).centre; });
        }
        LNum here = 0, norm = 0;
        for (int i = 0; i <= i_top; ++i)
            for (int k = 0; k <= k_top && i + k <= D; ++k) {
                const LNum f = centre[0][static_cast<std::size_t>(i)] * centre[1][static_cast<std::size_t>(k)];
                LNum s = 0;
                Scalar q = 0;
                for (int l = 0; i + k + l <= D; ++l) {
                    const Scalar e = fb.centre[static_cast<std::size_t>(l)];
                    s += LNum(e) * u[at(i, k, l)];
                    q += e * e;
                }
                here += f * s;
                norm += f * f * LNum(q);
            }
        const int cell[3] = {jC[0], jC[1], jC[2]};
        LNum vC = block_density(*block_read, d, c, cell);
        if (kind != BlockPlain) vC = indicated(d, c, cell, cell, vC);
        const LNum miss = (vC - here) / norm;
        for (int i = 0; i <= i_top; ++i)
            for (int k = 0; k <= k_top && i + k <= D; ++k) {
                const LNum f = centre[0][static_cast<std::size_t>(i)] * centre[1][static_cast<std::size_t>(k)] * miss;
                for (int l = 0; i + k + l <= D; ++l) u[at(i, k, l)] += LNum(fb.centre[static_cast<std::size_t>(l)]) * f;
            }
        // To the monomials, along one axis after the other.
        {
            const auto from = u;
            for (int i = 0; i <= i_top; ++i)
                for (int k = 0; k <= k_top && i + k <= D; ++k)
                    for (int m = 0; i + k + m <= D; ++m) {
                        LNum s = 0;
                        for (int l = m; i + k + l <= D; ++l)
                            s += LNum(fb.monomial[static_cast<std::size_t>(m * w + l)]) * from[at(i, k, l)];
                        u[at(i, k, m)] = s;
                    }
        }
        for (std::size_t x = 0; x < other.size(); ++x) {
            const int a = other[x];
            const std::vector<LNum> M =
                entries_by_shift(d, a, L, lean[a], "the coefficients of the polynomials of the blocks along ",
                                 [&](int s) { return axis_fit(L, s, averaged_along(d, a)).monomial; });
            const auto from = u;
            for (int i = 0; i <= i_top; ++i)
                for (int k = 0; k <= k_top && i + k <= D; ++k)
                    for (int l = 0; i + k + l <= D; ++l) {
                        const int m = x == 0 ? i : k, rest = i + k + l - m;
                        LNum s = 0;
                        for (int e = m; e + rest <= D; ++e)
                            s += M[static_cast<std::size_t>(m * w + e)] * from[x == 0 ? at(e, k, l) : at(i, e, l)];
                        u[at(i, k, l)] = s;
                    }
        }
        coef.clear();
        for (int q = 0; q < g.blk_ncoef[L]; ++q) {
            const int i = !other.empty() ? g.blk_exp[q][other[0]] : 0, k = other.size() > 1 ? g.blk_exp[q][other[1]] : 0;
            coef.push_back(u[at(i, k, g.blk_exp[q][d.b])]);
        }
    };
    // What the weights and the face values of a face are functions of are temporaries at the face (candidates_of()): the
    // coefficients of its candidate polynomials, and the values these give for data of their own (the frozen node's).
    // They are few, so an adjoint (NodeBuilder::for_adjoint()) stores its derivatives in them and not in every sum that
    // the polynomials read.
    // `fitted` lists them in the order the face asks for them, `candidates` has the reads that stand for them.
    std::vector<LNum>* fitted = nullptr;
    const std::vector<LNum>* candidates = nullptr;
    std::size_t candidate = 0; // the next one of `candidates`
    auto of_candidate = [&](const std::function<LNum()>& value) {
        if (candidates) return (*candidates)[candidate++];
        const LNum v = value();
        if (fitted) fitted->push_back(v);
        return v;
    };
    // fit_block(), of the densities of the weights.
    auto block_coefs = [&](const IxDir& d, int c, const int* jC, int L, int sb, const int* lean,
                           std::vector<LNum>& coef) {
        if (!candidates) fit_block(d, c, jC, L, sb, lean, BlockIndicated, coef);
        else coef.resize(static_cast<std::size_t>(g.blk_ncoef[L]));
        for (LNum& x : coef) x = of_candidate([&] { return x; });
    };
    // The mean of the absolute densities of that block: the size of what its face value may cancel.
    auto block_size = [&](const IxDir& d, int c, const int* jC, int L, int sb, const int* lean) {
        const std::vector<int> other = other_axes(d);
        LNum s = 0;
        for (int r = 0; r <= 2 * L; ++r) {
            int j[3] = {jC[0], jC[1], jC[2]};
            j[d.b] += sb - L + r;
            s += block_sum(d, c, other, L, lean, BlockAbsolute, {0, 0}, j);
        }
        return s / LNum(Scalar(2 * L + 1));
    };
    // c^T H c, H the matrix of the smoothness indicator of level L.
    auto block_quadratic = [&](int L, const std::vector<LNum>& coef) {
        const int nc = g.blk_ncoef[L];
        const int t = block_table(blocks_->indicator[L].data(), nc, nc, "smoothness indicator matrix of a block");
        std::vector<ir::Ref> cs;
        for (const LNum& x : coef) cs.push_back(x.r);
        const ir::Ref pk = p.pack(cs);
        LNum s = 0;
        for (int i = 0; i < nc; ++i) s += coef[static_cast<std::size_t>(i)] * LNum::of(p.dot(t, i, pk));
        return s;
    };
    // The face density a0 and twice its derivatives at along the product axes, of one side.
    struct BlockFace {
        LNum a0, at[2];
        LNum size; // with block_sizes: of the terms that a0 is the sum of
    };
    // e . c for the functional e of the face (dax < 0) or of the derivative along dax.
    auto block_apply = [&](const IxDir& d, int sigma, int dax, const std::vector<LNum>& coef) {
        LNum s = 0;
        const Scalar f = dax < 0 ? Scalar(1) : Scalar(2);
        for (std::size_t i = 0; i < coef.size(); ++i) {
            const Scalar e = f * block_functional(g, static_cast<int>(i), d.b, sigma, d.t_span, dax);
            if (e != Scalar(0)) s += LNum(e) * coef[i];
        }
        return s;
    };
    // block_apply() of the polynomials of the densities the weights are applied to, whose coefficients are `wcoef` where
    // these are the densities of the indicators.
    auto block_data_apply = [&](const IxDir& d, int c, const int* jC, int face, int L, int sb, const int* lean,
                                const std::vector<LNum>& wcoef) -> std::function<LNum(int)> {
        if (!block_split && cind < 0) return [&, face](int dax) { return block_apply(d, face, dax, wcoef); };
        std::vector<LNum> coef;
        if (!candidates) {
            const Density* keep = block_read;
            const int id = block_id;
            if (block_split) {
                block_read = &data;
                block_id = 1;
            }
            fit_block(d, c, jC, L, sb, lean, BlockPlain, coef);
            block_read = keep;
            block_id = id;
        }
        // All of them, whether or not the faces of this wall class have a product correction.
        std::map<int, LNum> values;
        for (int dax = -1; dax < n; ++dax)
            if (dax != d.b) values.emplace(dax, of_candidate([&] { return block_apply(d, face, dax, coef); }));
        return [values = std::move(values)](int dax) { return values.at(dax); };
    };
    auto block_data_value = [&](const IxDir& d, int c, const int* j) {
        return block_density(block_split ? data : *block_read, d, c, j);
    };
    // beta_1 of the slopes sl (block_beta1_of()). Next to a wall the one slope there is along an axis stands in for
    // both: the corner stencils count twice then, which leaves their weights as they are, and tau, the mean over
    // the pairs of the `corners` different ones, is scaled.
    auto block_beta1 = [&](const LNum (*sl)[2], const LNum& corners, const LNum& eps) {
        const int K = 1 << n;
        std::vector<LNum> beta(static_cast<std::size_t>(K));
        for (int i = 0; i < K; ++i)
            for (int a = 0; a < n; ++a) beta[static_cast<std::size_t>(i)] += sl[a][(i >> a) & 1] * sl[a][(i >> a) & 1];
        LNum tau = 0;
        for (int i = 0; i < K; ++i)
            for (int j = i + 1; j < K; ++j) tau += ad::abs(beta[static_cast<std::size_t>(i)] - beta[static_cast<std::size_t>(j)]);
        // Each pair is there (K / corners)^2 times.
        tau *= LNum(Scalar(2) / Scalar(K * K)) * corners / ad::max(corners - LNum(1), LNum(1));
        if (g.weights != WeightsZ && g.weights != WeightsTeno) tau *= tau;
        std::vector<LNum> weight;
        LNum sum = 0, b1 = 0;
        for (const LNum& x : beta) {
            weight.push_back(LNum(1) + tau / (x + eps));
            sum += weight.back();
        }
        for (int a = 0; a < n; ++a) {
            LNum s = 0;
            for (int i = 0; i < K; ++i) s += weight[static_cast<std::size_t>(i)] * sl[a][(i >> a) & 1];
            s /= sum;
            b1 += s * s;
        }
        return b1;
    };
    // The densities that the cell jC gives at its face sigma / 2, without a limiter.
    auto block_side = [&](const IxDir& d, int c, const int* jC, int sigma, int mode, const LNum& eps0, int nax,
                                  const int* pax, BlockFace& F) {
        // The blocks shifted into the domain at walls.
        const BlockRange range = block_range(g, d, sigma);
        const int s1 = block_shift(range, d.b, jC[d.b], 1), sb = block_shift(range, d.b, jC[d.b], 2);
        const int central[3] = {0, 0, 0};
        const bool fifth = mode == BlockWeno5;
        std::vector<LNum> c2, c3;
        block_coefs(d, c, jC, 1, s1, central, c2);
        if (fifth) block_coefs(d, c, jC, 2, sb, central, c3);
        const auto p2 = block_data_apply(d, c, jC, sigma, 1, s1, central, c2);
        std::function<LNum(int)> p3;
        if (fifth) p3 = block_data_apply(d, c, jC, sigma, 2, sb, central, c3);
        const LNum vcd = block_data_value(d, c, jC);
        LNum W[3] = {0, 0, 0}, Wd[3] = {0, 0, 0};
        const LNum vc = block_density(*block_read, d, c, jC);
        if (mode == BlockUpwind) {
            W[0] = 1;
            Wd[1] = 1;
        } else if (mode == BlockLinear) {
            W[1] = Wd[1] = 1;
        } else {
            const LNum vi = indicated(d, c, jC, jC, vc);
            const LNum eps = cind >= 0 ? indicator_floor(eps0, ad::abs(vi)) : eps0;
            // The one-sided slopes, both along an axis the same where there is one.
            LNum sl[3][2], corners = 1;
            for (int a = 0; a < n; ++a) {
                auto slope = [&](int side) {
                    int j[3] = {jC[0], jC[1], jC[2]};
                    j[a] += side;
                    const LNum v = indicated(d, c, jC, j, block_density(*block_read, d, c, j));
                    return side < 0 ? vi - v : v - vi;
                };
                if (a == d.b) {
                    const bool low = range.inside(a, jC[a] - 1), high = range.inside(a, jC[a] + 1);
                    sl[a][0] = slope(low ? -1 : 1);
                    sl[a][1] = slope(high ? 1 : -1);
                    if (low && high) corners *= LNum(2);
                    continue;
                }
                const int count = cells_along(d, a);
                const std::vector<LNum> v = g.periodic[a] ? std::vector<LNum>{slope(-1), slope(1), LNum(2)}
                                                          : by_case(a, count, [&](int j) { return j == 0 ? 1 : j == count - 1 ? -1 : 0; },
                                                                    std::string("the first and the last cell along ") + axis_names[a],
                                                                    [&](int only) {
                                                                        return std::vector<LNum>{slope(only ? only : -1), slope(only ? only : 1),
                                                                                                 LNum(only ? 1 : 2)};
                                                                    });
                sl[a][0] = v[0];
                sl[a][1] = v[1];
                corners *= v[2];
            }
            const LNum b2 = block_quadratic(1, c2), b3 = fifth ? block_quadratic(2, c3) : LNum(0);
            mr_block_combination(g, fifth ? 3 : 2, block_beta1(sl, corners, eps), b2, b3, eps, W);
            for (int l = 0; l < 3; ++l) Wd[l] = W[l];
        }
        F.a0 = W[0] * vcd + W[1] * p2(-1);
        if (fifth) F.a0 += W[2] * p3(-1);
        for (int t = 0; t < nax; ++t) {
            F.at[t] = Wd[1] * p2(pax[t]);
            if (fifth) F.at[t] += Wd[2] * p3(pax[t]);
        }
        if (block_sizes) {
            F.size = ad::abs(W[0] * vc);
            if (!W[1].is(0)) F.size += ad::abs(W[1]) * block_size(d, c, jC, 1, s1, central);
            if (fifth) F.size += ad::abs(W[2]) * block_size(d, c, jC, 2, sb, central);
        }
    };
    // The same with directional candidates: the central block and the one-sided ones (sectors).
    auto block_side_dir = [&](const IxDir& d, int c, const int* jC, int sigma, int L, const LNum& eps0, int nax,
                              const int* pax, BlockFace& F) {
        LNum eps = eps0;
        if (cind >= 0) {
            eps = indicator_floor(eps0, ad::abs(indicated(d, c, jC, jC, block_density(*block_read, d, c, jC))));
        }
        const bool sectors = g.blk_dir == 2;
        const int ns = 1 + (sectors ? (1 << g.n) : 2 * g.n);
        std::vector<LNum> coef[15];
        LNum ind[15], omega[15];
        int lean[15][3], sb[15];
        const BlockRange range = block_range(g, d, sigma);
        for (int s = 0; s < ns; ++s) {
            for (int a = 0; a < 3; ++a) {
                lean[s][a] = 0;
                if (a >= g.n || s == 0) continue;
                if (sectors) lean[s][a] = ((s - 1) >> a) & 1 ? 1 : -1;
                else if ((s - 1) / 2 == a) lean[s][a] = (s - 1) % 2 == 0 ? -1 : 1;
            }
            // Clamped to the shifts that stay in range.
            const int e = d.b, lo = std::max(-L, range.lo[e] - jC[e] + L), hi = std::min(L, range.hi[e] - jC[e] - L);
            sb[s] = lean[s][e] == 0 ? block_shift(range, e, jC[e], L) : std::min(std::max(lean[s][e] * L, lo), hi);
            block_coefs(d, c, jC, L, sb[s], lean[s], coef[s]);
            // Where the walls leave a block that leans no other shift than the central one's, the two are one block. Its
            // indicator is that of the central block itself: the weights take |sigma_s - sigma_0|, and the sign of a
            // difference that is only rounding need not be the same in all parts of an adjoint.
            const LNum own = block_quadratic(L, coef[s]);
            std::vector<int> leaning;
            for (int a : other_axes(d))
                if (lean[s][a] != 0) leaning.push_back(a);
            const std::function<LNum(std::size_t)> indicator = [&](std::size_t k) -> LNum {
                if (k == leaning.size()) return ind[0];
                const int a = leaning[k];
                if (g.periodic[a]) return own;
                const int count = cells_along(d, a);
                return by_case(a, count,
                               [&](int j) { return axis_shift(a, count, j, L, lean[s][a]) == axis_shift(a, count, j, L, 0); },
                               std::string("the cells whose leaning block along ") + axis_names[a] + " is the central one",
                               [&](int same) { return std::vector<LNum>{same ? indicator(k + 1) : own}; })
                    .front();
            };
            ind[s] = s == 0 || sb[s] != sb[0] ? own : indicator(0);
        }
        dk_block_weights(g, ns, ind, eps, omega);
        F.a0 = 0;
        F.size = 0;
        for (int t = 0; t < nax; ++t) F.at[t] = 0;
        for (int s = 0; s < ns; ++s) {
            const auto value = block_data_apply(d, c, jC, sigma, L, sb[s], lean[s], coef[s]);
            F.a0 += omega[s] * value(-1);
            for (int t = 0; t < nax; ++t) F.at[t] += omega[s] * value(pax[t]);
            if (block_sizes) F.size += ad::abs(omega[s]) * block_size(d, c, jC, L, sb[s], lean[s]);
        }
    };
    // The same limited: the least-squares linear polynomial on the 3^n
    // block, its slope limited by Barth and Jespersen's phi. The weights of
    // the fit are constants of the shift: a matrix table over the differences
    // v_q - v_C.
    struct LimitedBlock {
        int table = -1;
        std::vector<std::array<int, 3>> cells; // offsets from C, without C and the cells beyond the ghost layers
        std::vector<Scalar> w;                 // [axis][cell]
    };
    std::map<std::pair<std::array<int, 3>, unsigned>, LimitedBlock> limited_blocks;
    auto limited_block = [&](const int* sb, const int* jC) -> const LimitedBlock& {
        LimitedBlock B;
        unsigned mask = 0;
        const int ncell = g.n == 1 ? 3 : g.n == 2 ? 9 : 27;
        for (int q = 0; q < ncell; ++q) {
            std::array<int, 3> o{0, 0, 0};
            int rest = q, j[3] = {jC[0], jC[1], jC[2]};
            for (int a = 0; a < g.n; ++a) {
                o[static_cast<std::size_t>(a)] = sb[a] + rest % 3 - 1;
                j[a] += sb[a] + rest % 3 - 1;
                rest /= 3;
            }
            if (o == std::array<int, 3>{0, 0, 0} || !in_ghosts(j)) continue;
            mask |= 1u << q;
            B.cells.push_back(o);
        }
        const auto key = std::make_pair(std::array<int, 3>{sb[0], sb[1], sb[2]}, mask);
        if (auto it = limited_blocks.find(key); it != limited_blocks.end()) return it->second;
        // N G = sum_q o_q (v_q - v_C), N = sum_q o_q o_q^T; the weights of cell q in G are N^{-1} o_q.
        Scalar N[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (int a = 0; a < g.n; ++a)
            for (int e = 0; e < g.n; ++e) {
                N[a][e] = 0;
                for (const auto& o : B.cells) N[a][e] += Scalar(o[static_cast<std::size_t>(a)] * o[static_cast<std::size_t>(e)]);
            }
        // The inverse by its cofactors.
        auto minor = [&](int a, int e) {
            const int a1 = (a + 1) % 3, a2 = (a + 2) % 3, e1 = (e + 1) % 3, e2 = (e + 2) % 3;
            return N[a1][e1] * N[a2][e2] - N[a1][e2] * N[a2][e1];
        };
        const Scalar det = N[0][0] * minor(0, 0) + N[0][1] * minor(0, 1) + N[0][2] * minor(0, 2);
        for (int a = 0; a < g.n; ++a)
            for (const auto& o : B.cells) {
                Scalar s = 0;
                for (int e = 0; e < g.n; ++e) s += minor(e, a) / det * Scalar(o[static_cast<std::size_t>(e)]);
                B.w.push_back(s);
            }
        B.table = p.add_matrix(g.n, static_cast<int>(B.cells.size()), B.w, "least-squares slopes of a limited block");
        return limited_blocks.emplace(key, std::move(B)).first->second;
    };
    auto block_side_bj = [&](const IxDir& d, int c, const int* jC, int sigma, int nax, const int* pax, BlockFace& F) {
        const BlockRange range = block_range(g, d, sigma);
        int sb[3] = {0, 0, 0};
        for (int a = 0; a < g.n; ++a) sb[a] = block_shift(range, a, jC[a], 1);
        const LimitedBlock& B = limited_block(sb, jC);
        // The slopes G of the densities D, and the bounds M and m of them.
        auto slopes = [&](const Density& D, const LNum& vc, LNum* G, LNum* M, LNum* m) {
            std::vector<ir::Ref> diffs;
            for (const auto& o : B.cells) {
                const int j[3] = {jC[0] + o[0], jC[1] + o[1], jC[2] + o[2]};
                const LNum v = block_density(D, d, c, j);
                if (M) *M = ad::max(*M, v);
                if (m) *m = ad::min(*m, v);
                diffs.push_back((v - vc).r);
            }
            const ir::Ref pk = p.pack(diffs);
            for (int a = 0; a < g.n; ++a) G[a] = LNum::of(p.dot(B.table, a, pk));
        };
        const LNum vc = block_density(*block_read, d, c, jC);
        LNum M = vc, m = vc, G[3] = {0, 0, 0};
        slopes(*block_read, vc, G, &M, &m);
        // phi = min over the vertices of max(0, min(1, (bound - v_C) / D)), D = G . x_v (vertices with D = 0
        // left out, and those on a wall that shifted the block).
        LNum phi = 1;
        for (int v = 0; v < (1 << g.n); ++v) {
            LNum D = 0;
            bool wall = false;
            for (int a = 0; a < g.n; ++a) {
                D += G[a] * LNum(((v >> a) & 1) ? 0.5 : -0.5);
                if ((sb[a] > 0 && !((v >> a) & 1)) || (sb[a] < 0 && ((v >> a) & 1))) wall = true;
            }
            if (wall) continue;
            const LNum up = ad::max(LNum(0), ad::min(LNum(1), (M - vc) / D));
            const LNum dn = ad::max(LNum(0), ad::min(LNum(1), (m - vc) / D));
            phi = ad::min(phi, ad::select(D, ad::select(-D, LNum(1), up), dn));
        }
        const LNum half = LNum(Scalar(0.5) * Scalar(sigma));
        if (block_split) {
            // The frozen node: phi from omega, the slopes of beta.
            const LNum vcd = block_density(data, d, c, jC);
            LNum Gd[3] = {0, 0, 0};
            slopes(data, vcd, Gd, nullptr, nullptr);
            F.a0 = vcd + half * phi * Gd[d.b];
            for (int t = 0; t < nax; ++t) F.at[t] = LNum(2) * phi * Gd[pax[t]];
            return;
        }
        F.a0 = vc + half * phi * G[d.b];
        for (int t = 0; t < nax; ++t) F.at[t] = LNum(2) * phi * G[pax[t]];
        if (block_sizes) {
            LNum sum = ad::abs(vc);
            for (const auto& o : B.cells) {
                const int j[3] = {jC[0] + o[0], jC[1] + o[1], jC[2] + o[2]};
                sum += ad::abs(block_density(*block_read, d, c, j));
            }
            F.size = sum / LNum(Scalar(static_cast<Real>(B.cells.size() + 1)));
        }
    };
    // The flux through the face prep along d of component c.
    auto block_flux = [&](const IxGroup& gr, const IxDir& d, int c) -> LNum {
        LNum flux;
        BlockLayout B;
        block_layout(g, gr, prep, B);
        LNum u[5];
        for (int r = 0; r < B.n; ++r) u[r] = velocity_at(d, B.q[r], -1);
        // The side velocities (the frozen node's s; else the samples themselves).
        LNum usv[5];
        for (int r = 0; r < B.n; ++r) usv[r] = frozen ? velocity_at(d, B.q[r], -1, fs) : u[r];
        const LNum us0 = usv[0];
        int jl[3] = {prep[0], prep[1], prep[2]};
        jl[d.b] += d.left_off;
        int jr[3] = {jl[0], jl[1], jl[2]};
        ++jr[d.b];
        const int mode = g.kind == ReconCentered  ? BlockLinear
                         : g.kind == ReconUpwind  ? BlockUpwind
                         : g.kind == ReconWeno3   ? BlockWeno3
                         : g.kind == ReconLimited ? BlockLimited
                                                  : BlockWeno5;
        const bool dir = g.blk_dir && mode != BlockUpwind && g.kind != ReconCentered;
        // Barth and Jespersen's limiter (on Block only) reads no epsilon.
        const LNum eps = g.kind >= ReconWeno3 && mode != BlockLimited ? epsilon(d.b, c) : LNum(0);
        BlockFace F;
        if (g.kind == ReconCentered) {
            BlockFace L, R;
            block_side(d, c, jl, 1, BlockLinear, eps, B.nax, B.pax, L);
            block_side(d, c, jr, -1, BlockLinear, eps, B.nax, B.pax, R);
            F.a0 = LNum(0.5) * L.a0 + LNum(0.5) * R.a0;
            for (int t = 0; t < B.nax; ++t) F.at[t] = LNum(0.5) * L.at[t] + LNum(0.5) * R.at[t];
            flux = u[0] * F.a0;
            for (int t = 0; t < B.nax; ++t) flux += (u[1 + 2 * t] - u[2 + 2 * t]) * (LNum(B.k[t]) * F.at[t]);
            return flux;
        }
        auto side = [&](bool from_left, int cc, const LNum& ee, BlockFace& S) {
            const int* jC = from_left ? jl : jr;
            const int sg = from_left ? 1 : -1;
            if (mode == BlockLimited) block_side_bj(d, cc, jC, sg, B.nax, B.pax, S);
            else if (dir) block_side_dir(d, cc, jC, sg, mode == BlockWeno5 ? 2 : 1, ee, B.nax, B.pax, S);
            else block_side(d, cc, jC, sg, mode, ee, B.nax, B.pax, S);
        };
        // The upwind switch: theta(u_0) (1 or 0 with the sign switch, where the selection picks the side).
        const bool sign = g.upwind_switch == UpwindSign;
        LNum th = 1;
        if (!sign) {
            const Real delta = g.switch_width;
            if (g.upwind_switch == UpwindTanh) {
                th = LNum(0.5) * (LNum(1) + ad::tanh(us0 / LNum(delta)));
            } else {
                const LNum r = us0 * us0 + LNum(delta * delta);
                th = LNum(0.5) * (LNum(1) + us0 / LNum::of(p.function(PointwiseFunction::Sqrt, r.r)));
            }
        }
        auto combine = [&](const BlockFace& L, const BlockFace& R, BlockFace& S) {
            if (sign) {
                S.a0 = ad::select(us0, L.a0, R.a0);
                for (int t = 0; t < B.nax; ++t) S.at[t] = ad::select(us0, L.at[t], R.at[t]);
            } else {
                S.a0 = th * L.a0 + (LNum(1) - th) * R.a0;
                for (int t = 0; t < B.nax; ++t) S.at[t] = th * L.at[t] + (LNum(1) - th) * R.at[t];
            }
        };
        BlockFace L, R;
        side(true, c, eps, L);
        side(false, c, eps, R);
        combine(L, R, F);
        // The limiters' coefficients read the faces of the weights' densities (the frozen node's omega; F holds
        // those of beta) and the side velocities.
        const bool limits = mix || (limit_kind(g) && g.bound != BoundNone);
        BlockFace Fw = F;
        if (frozen && limits) {
            BlockFace Lw, Rw;
            block_split = false;
            side(true, c, eps, Lw);
            side(false, c, eps, Rw);
            block_split = true;
            combine(Lw, Rw, Fw);
        }
        auto du = [&](int t) { return LNum(B.k[t]) * (u[1 + 2 * t] - u[2 + 2 * t]); };
        auto dus = [&](int t) { return LNum(B.k[t]) * (usv[1 + 2 * t] - usv[2 + 2 * t]); };
        // The reference's face values: r_f at the target, and the differences
        // of its neighbours' along the product axes (an offset reference).
        LNum rf0 = 0, rfd[2] = {0, 0};
        if (offset_ref) {
            rf0 = face_at(d, gr, c, prep);
            for (int t = 0; t < B.nax; ++t)
                rfd[t] = face_at(d, gr, c, B.q[1 + 2 * t]) - face_at(d, gr, c, B.q[2 + 2 * t]);
        }
        if (mix) {
            // MixingRatio, with or without a ratio reference: the carrier's reconstruction on the same blocks
            // (bounded like alpha's would be), the face ratio clipped into the
            // ratio interval of the pencil cells, the clips of the product
            // correction. Nothing leaves a cell without carrier.
            // The volume form is 1 at the face, without a correction.
            BlockFace Lr, Rr, Fr;
            Fr.a0 = 1;
            for (int t = 0; t < 2; ++t) Fr.at[t] = 0;
            if (!g.car_unit) {
                const LNum ceps = g.kind >= ReconWeno3 && mode != BlockLimited ? carrier_epsilon(d.b) : LNum(0);
                const Density carrier = field_density(fcar);
                block_read = &carrier;
                block_id = 2;
                block_sizes = true;
                block_split = false;
                side(true, 0, ceps, Lr);
                side(false, 0, ceps, Rr);
                block_read = &weigh;
                block_id = 0;
                block_sizes = false;
                block_split = frozen;
                combine(Lr, Rr, Fr);
            }
            const bool bounded_c = g.bound == BoundPositive;
            const LNum kap(Scalar(g.kappa)), one(1), zero(0);
            auto upwind = [&](const Density& D, int cc) {
                return ad::select(us0, block_density(D, d, cc, jl), block_density(D, d, cc, jr));
            };
            const LNum rup = g.car_unit ? one : upwind(field_density(fcar), 0);
            // The sign-upwind density of the weights' densities (vmc) and of the data (vmd, the frozen node's beta).
            const LNum vmd = upwind(data, c);
            const LNum vmc = frozen ? upwind(weigh, c) : vmd;
            const LNum thr = bounded_c ? block_positive(g.kappa, Fr.a0, rup) : one;
            LNum rho_f0 = thr * Fr.a0 + (one - thr) * rup;
            // Held at a bound by the carrier's face bound: the bound itself (no reference).
            if (bounded_c && !ratio_ref)
                rho_f0 = ad::select(thr - one, rho_f0, ad::select(-rup, rho_f0, ad::select(Fr.a0, kap * rup, zero)));
            LNum pr = 0;
            for (int t = 0; t < B.nax; ++t) pr += dus(t) * Fr.at[t];
            const LNum top = kap * ad::max(rup, zero);
            LNum thc = one, Fc = us0 * rho_f0 + pr;
            if (bounded_c && B.nax > 0) {
                const LNum target = rho_f0 + pr / us0;
                const LNum tc = clip_theta(rho_f0, target, zero, top);
                const LNum zero_u = -ad::abs(us0); // >= 0 where u0 == 0
                const LNum th0 = ad::select(-ad::abs(pr), one, zero);
                thc = ad::select(zero_u, th0, tc);
                // Clipped, the carrier's effective face value is the bound itself (no reference).
                const LNum Fb = ratio_ref ? us0 * rho_f0 + tc * pr
                                          : ad::select(tc - one, us0 * rho_f0 + tc * pr,
                                                       ad::select(target, us0 * top, zero));
                Fc = ad::select(zero_u, th0 * pr, Fb);
            }
            // The cancellation guard of the face ratio: the size of the terms that the carrier's face value is the
            // sum of (blended by thr toward the sign-upwind cell).
            const LNum size = sign ? ad::select(us0, Lr.size, Rr.size) : th * Lr.size + (one - th) * Rr.size;
            const LNum amp = g.car_unit ? zero : thr * size + (one - thr) * ad::abs(rup);
            // The ratio interval of the sign-upwind slot over the pencil cells.
            const Pencil acell = pencil(weigh, c, d, prep);
            const Pencil rcell = g.car_unit ? unit_pencil(acell) : pencil(field_density(fcar), 0, d, prep);
            const NearCells near = near_cells(c, d, prep);
            LNum sref[ix_slots];
            if (ratio_ref) {
                const Pencil qa = pencil(field_density(fref), 0, d, prep),
                             qc = pencil(field_density(frcar), 0, d, prep);
                for (int m = g.slot_lo; m <= g.slot_hi; ++m)
                    sref[m] = ad::select(-qc.v[m], LNum(0), qa.v[m] / qc.v[m]);
            }
            LNum lo_l, hi_l, lo_r, hi_r;
            ratio_bounds(acell, rcell, near, ix_left, sref, lo_l, hi_l);
            ratio_bounds(acell, rcell, near, ix_right, sref, lo_r, hi_r);
            const LNum lo = ad::select(us0, lo_l, lo_r), hi = ad::select(us0, hi_l, hi_r);
            const LNum sref_up = ratio_ref ? ad::select(us0, sref[ix_left], sref[ix_right]) : zero;
            const LNum sf0 = ratio_ref ? face_at(d, gr, c, prep) : zero;
            const LNum su = vmc / rup + sref_up;
            const LNum ab = thr * Fw.a0 + (one - thr) * vmc; // alpha's face value, blended by thr
            const LNum target = sf0 + ab / rho_f0;
            // With a ratio reference the clip starts from the balanced base
            // beta = sf + w_u / rho_u where that lies in [lo, hi].
            const LNum beta = sf0 + vmc / rup;
            const LNum balanced = ratio_ref ? ad::select(beta - lo, ad::select(hi - beta, one, zero), zero) : zero;
            const LNum base = ratio_ref ? ad::select(balanced - one, beta, su) : su;
            const LNum tsc = clip_theta(base, target, lo, hi);
            const LNum guard = LNum(Scalar(1e6)) * rho_f0 - amp; // >= 0: no cancellation to fear
            const LNum ts = ad::select(-rho_f0, zero, ad::select(guard, tsc, zero));
            const LNum sl = ad::select(-rho_f0, zero, ts / rho_f0);
            const LNum mu0 = sl * thr, mum = sl * (one - thr) + (one - ts) / rup;
            const LNum ks = ratio_ref ? ad::select(balanced - one, sf0, (one - ts) * sref_up + ts * sf0) : zero;
            const LNum sig_free = mu0 * Fw.a0 + mum * vmc + ks;
            // Without a reference the face ratio held at a bound by the clip is the bound itself.
            const LNum held = ad::select(tsc - one, sig_free, ad::select(hi - target, lo, hi));
            const LNum sig0 =
                ratio_ref ? sig_free : ad::select(-rho_f0, sig_free, ad::select(guard, held, sig_free));
            LNum ths = one;
            if (B.nax > 0) {
                LNum ps = 0;
                for (int t = 0; t < B.nax; ++t) ps += dus(t) * (Fw.at[t] + (sf0 - sig0) * Fr.at[t]);
                const LNum none = ad::select(-ad::abs(ps), one, zero);
                ths = ad::select(-ad::abs(Fc), none, clip_theta(sig0, sig0 + ps / Fc, lo, hi));
            }
            if (ratio_ref) {
                flux = u[0] * rho_f0 * sig0;
                for (int t = 0; t < B.nax; ++t)
                    flux += du(t) * ((thc - ths) * Fr.at[t] * sig0 + ths * (F.at[t] + sf0 * Fr.at[t]));
            } else {
                // The face ratio of the data (of beta in the frozen node), with the coefficients above.
                const LNum sv = mu0 * F.a0 + mum * vmd;
                flux = u[0] * (rho_f0 * sv);
                for (int t = 0; t < B.nax; ++t) flux += du(t) * ((thc - ths) * Fr.at[t] * sv + ths * F.at[t]);
            }
            flux = ad::select(-rup, zero, flux);
            return flux;
        }
        if (!(limit_kind(g) && g.bound != BoundNone)) {
            flux = u[0] * (F.a0 + rf0);
            for (int t = 0; t < B.nax; ++t) flux += du(t) * (F.at[t] + rfd[t]);
            return flux;
        }
        // The face bound: the face value
        // blended toward the sign-upwind density into its interval, the
        // correction scaled into the same interval.
        auto upwind = [&](const Density& D) {
            return ad::select(us0, block_density(D, d, c, jl), block_density(D, d, c, jr));
        };
        // The sign-upwind density of the weights' densities (wu) and of the data (wd, the frozen node's beta).
        const LNum wu = upwind(weigh);
        const LNum wd = frozen ? upwind(data) : wu;
        const LNum kap(Scalar(g.kappa));
        const bool positive = g.bound == BoundPositive;
        LNum a = wu, face, b0, lo, hi;
        face_interval(g, a, lo, hi);
        if (offset_ref) {
            // bound_face_ref() on the block's weights: the upwind total
            // a = w_u + r_u, the face value blended toward r_f + w_u clamped
            // into its interval; nothing but u_0 a where a density a <= 0. In the frozen node the coefficients
            // are those of omega (Fw, wu), the values those of beta.
            const LNum ru = upwind(field_density(fref));
            a = wu + ru;
            face_interval(g, a, lo, hi);
            LNum bot = lo, top = positive ? kap * a : hi;
            if (g.bound == BoundSmooth) {
                const LNum w = widening(
                    summed(pencil(frozen ? weigh : data, c, d, prep), pencil(field_density(fref), c, d, prep)));
                bot = bot - w;
                top = top + w;
            }
            const LNum x = rf0 + wu;
            const LNum aL = ad::select(x - bot, ad::select(top - x, x, top), bot);
            const LNum th = clip_theta(aL, Fw.a0 + rf0, bot, top);
            auto blended = [&](const LNum& at_face, const LNum& up) {
                const LNum low = th * (at_face + rf0);
                return ad::select(x - bot, ad::select(top - x, th * at_face + (LNum(1) - th) * up + rf0,
                                                      low + (LNum(1) - th) * top),
                                  low + (LNum(1) - th) * bot);
            };
            b0 = blended(Fw.a0, wu);
            face = frozen ? blended(F.a0, wd) : b0;
        } else {
            LNum th;
            if (positive) {
                th = block_positive(g.kappa, Fw.a0, a);
            } else {
                const LNum w = widening(pencil(frozen ? weigh : data, c, d, prep));
                th = clip_theta(a, Fw.a0, lo - w, hi + w);
            }
            const LNum fw = th * Fw.a0 + (LNum(1) - th) * a;
            face = frozen ? th * F.a0 + (LNum(1) - th) * wd : fw;
            // The base of the correction's clip at a clip of the face value is
            // the clip's bound.
            b0 = ad::select(th - LNum(1), fw,
                            positive ? ad::select(-a, fw, ad::select(Fw.a0, hi, LNum(0)))
                                     : ad::select(-ad::abs(a), fw, ad::select(Fw.a0 - lo, hi, lo)));
        }
        flux = u[0] * face;
        if (B.nax > 0) {
            // The clip reads the correction of the side velocities and the weights' densities; it scales that of
            // the data.
            LNum corr = 0, corrd = 0;
            for (int t = 0; t < B.nax; ++t) corr += dus(t) * (Fw.at[t] + rfd[t]);
            for (int t = 0; t < B.nax && frozen; ++t) corrd += du(t) * (F.at[t] + rfd[t]);
            const LNum tc = ad::select(-ad::abs(us0), ad::select(-ad::abs(corr), LNum(1), LNum(0)),
                                       clip_theta(b0, b0 + corr / us0, lo, hi));
            flux += tc * (frozen ? corrd : corr);
        }
        if (offset_ref && positive) flux = ad::select(-a, u[0] * a, flux);
        return flux;
    };

    // ---- Walls. What the kernel does at a face of direction d depends on
    // where the face lies along each wall axis only through a few facts:
    // how density() lays out the pencils of its targets, and which product
    // corrections plan_layout() applies there. The faces along an axis fall
    // into classes of equal facts whatever their place along the other axes
    // (class 0 that of the faces away from the walls); the statement of a
    // face is a chain of selects on a table of its class along each wall
    // axis, each branch built at a representative face of its classes
    // (prep). The velocity samples read their own tables (velocity_walls()),
    // so that the classes do not depend on them.
    struct WallAxis {
        int axis = 0;
        int table = -1;
        std::vector<int> rep; // a face of each class
    };
    // The facts of a face, as numbers: offsets from it, factors and tables.
    using Facts = std::function<void(const int*, std::vector<Real>&)>;
    // Those of the pencil of target t, seen from the face q.
    auto pencil_facts = [&](const IxGrid& gk, const IxDir& d, const int* q, const int* t, const Slots* only,
                            std::vector<Real>& v) {
        const IxGrid ae = around_face(gk, t);
        for (int a = 0; a < 3; ++a) v.push_back(t[a] - q[a]);
        for (int x = 0; x < 2; ++x) {
            const WallCell W = wall_cell(ae, d, t, x == 1, only);
            v.push_back(W.meta.valid);
            v.push_back(W.meta.ext);
            v.push_back(W.meta.irregular ? W.meta.tab : -2);
            for (int m = 0; m < ix_slots; ++m) {
                v.push_back(W.meta.ainv[m]);
                for (int a = 0; a < 3 && W.meta.aidx[m] >= 0; ++a)
                    v.push_back(W.own[m][static_cast<std::size_t>(a)] - q[a]);
                v.push_back(static_cast<Real>(W.out[m].size()));
                for (const auto& [o, w] : W.out[m]) {
                    for (int a = 0; a < 3; ++a) v.push_back(o[static_cast<std::size_t>(a)] - q[a]);
                    v.push_back(w);
                }
            }
        }
    };
    // Every pencil that the values at the target t read.
    auto target_facts = [&](const IxDir& d, const int* q, const int* t, std::vector<Real>& v) {
        pencil_facts(g, d, q, t, nullptr, v);
        if (reads_faces && fsup < 0) pencil_facts(gf, d, q, t, nullptr, v);
        for (int row = 0; mix && row < near_rows(g); ++row) {
            int o[3];
            near_offset(g, d.b, row, o);
            const int near[3] = {t[0] + o[0], t[1] + o[1], t[2] + o[2]};
            pencil_facts(g, d, q, near, &beside, v);
        }
    };
    // The product corrections of the face q.
    auto plan_facts = [&](const IxGroup& gr, const int* q, IxPlan& P, std::vector<Real>& v) {
        const IxGrid at = around_face(g, q);
        IxTerms T;
        bool split = false;
        plan_layout(at, gr, q, P, T, split);
        v.push_back(P.n);
        v.push_back(P.nu);
        v.push_back(T.nt);
        for (int t = 0; t < T.nt; ++t) v.push_back(T.c[t]);
        for (int r = 0; r < P.n; ++r)
            for (int a = 0; a < 3; ++a) v.push_back(P.q[r][a] - q[a]);
    };
    // The product corrections of the face q on block stencils, and what its blocks read: the cells of every shift
    // that lie in range, and those beyond the wall upstream. (Along the axes but b the temporaries of the blocks have
    // their own classes; the limited blocks read all cells themselves.)
    auto block_facts = [&](const IxGroup& gr, const IxDir& d, const int* q, std::vector<Real>& v) {
        BlockLayout B;
        block_layout(around_face(g, q), gr, q, B);
        v.push_back(B.n);
        for (int t = 0; t < B.nax; ++t) {
            v.push_back(B.pax[t]);
            v.push_back(B.k[t]);
        }
        const bool fifth = g.kind != ReconCentered && g.kind != ReconUpwind && g.kind != ReconWeno3 && g.kind != ReconLimited;
        const int reach = (fifth ? 2 : 1) * (g.blk_dir ? 2 : 1);
        const bool limited = g.kind == ReconLimited;
        for (int s = 0; s < 2; ++s) {
            int jC[3] = {q[0], q[1], q[2]};
            jC[d.b] += d.left_off + s;
            const BlockRange range = block_range(g, d, s == 0 ? 1 : -1);
            for (int a = 0; a < n; ++a) {
                if (g.periodic[a] || !(a == d.b || limited)) continue;
                for (int o = -reach; o <= reach; ++o) {
                    int j[3] = {jC[0], jC[1], jC[2]};
                    j[a] += o;
                    v.push_back(range.inside(a, j[a]));
                    v.push_back(in_ghosts(j));
                }
            }
            for (int o = -reach; o <= reach; ++o) {
                int at_b[3] = {jC[0], jC[1], jC[2]};
                at_b[d.b] += o;
                const bool outside = !block_inside(g, d, d.b, at_b[d.b]);
                v.push_back(outside);
                if (!limited || !outside || !range.inside(d.b, at_b[d.b])) continue;
                int span = 1;
                for (int a = 0; a < n; ++a)
                    if (a != d.b) span *= 2 * reach + 1;
                for (int k = 0; k < span; ++k) {
                    int j[3] = {at_b[0], at_b[1], at_b[2]}, rest = k;
                    bool in = true;
                    for (int a = 0; a < n; ++a) {
                        if (a == d.b) continue;
                        j[a] += rest % (2 * reach + 1) - reach;
                        rest /= 2 * reach + 1;
                        in = in && range.inside(a, j[a]);
                    }
                    if (!in || !in_ghosts(j)) continue;
                    const IxGrid at = around_face(g, j);
                    clipped_exterior_terms(at, d, j, 0, ones.data(), Scalar(1), [&](int idx, Scalar w) {
                        const auto e = cell_at(at, idx);
                        for (int a = 0; a < 3; ++a) v.push_back(e[static_cast<std::size_t>(a)] - q[a]);
                        v.push_back(w);
                    });
                }
            }
        }
        // The pencils of the ratio bounds and of the face bound's interval, and those of the reference's faces.
        if (mix || g.bound == BoundSmooth) target_facts(d, q, q, v);
        if (reads_faces && fsup < 0)
            for (int r = 0; r < B.n; ++r) pencil_facts(gf, d, q, B.q[r], nullptr, v);
    };
    // The faces along a whose facts can differ from those in the middle:
    // those within `reach` of a wall, and the middle one.
    auto near_walls = [&](int a, int reach) {
        const int cnt = target_count[a];
        std::vector<int> out;
        for (int i = 0; i < cnt; ++i)
            if (i < reach || i >= cnt - reach || i == cnt / 2) out.push_back(i);
        return out;
    };
    auto wall_axes = [&](const IxDir& d, const Facts& facts) {
        std::vector<WallAxis> out;
        for (int a = 0; a < n; ++a) {
            if (g.periodic[a]) continue;
            const int cnt = target_count[a];
            std::vector<std::vector<Real>> sig(static_cast<std::size_t>(cnt));
            // The places along the other wall axes that change what a face's place along a decides.
            std::vector<std::array<int, 3>> others{{0, 0, 0}};
            for (int e = 0; e < n; ++e) {
                if (e == a || g.periodic[e]) continue;
                std::vector<std::array<int, 3>> more;
                for (const auto& q : others)
                    for (int i : near_walls(e, e == d.b ? 5 : mix && near_rows(g) > 0 ? 3 : 2)) {
                        more.push_back(q);
                        more.back()[static_cast<std::size_t>(e)] = i;
                    }
                others = std::move(more);
            }
            const std::vector<int> mine = near_walls(a, a == d.b || g.ax[a].irregular() ? 8 : 4);
            for (int i : mine)
                for (auto q : others) {
                    q[static_cast<std::size_t>(a)] = i;
                    facts(q.data(), sig[static_cast<std::size_t>(i)]);
                }
            for (int i = 0; i < cnt; ++i)
                if (sig[static_cast<std::size_t>(i)].empty()) sig[static_cast<std::size_t>(i)] = sig[static_cast<std::size_t>(cnt / 2)];
            WallAxis W;
            W.axis = a;
            std::vector<std::vector<Real>> classes{sig[static_cast<std::size_t>(cnt / 2)]};
            W.rep.push_back(cnt / 2);
            std::vector<Scalar> id(static_cast<std::size_t>(cnt), Scalar(0));
            for (int i = 0; i < cnt; ++i) {
                const auto& v = sig[static_cast<std::size_t>(i)];
                std::size_t k = 0;
                while (k < classes.size() && classes[k] != v) ++k;
                if (k == classes.size()) {
                    classes.push_back(v);
                    W.rep.push_back(i);
                }
                id[static_cast<std::size_t>(i)] = Scalar(static_cast<Real>(k));
            }
            prep[a] = cnt / 2;
            if (classes.size() == 1) continue;
            static const char* names = "xyz";
            W.table = p.add_table(a, 1, false, std::move(id), std::string("the wall classes of the faces along ") +
                                                                   names[a] + " (direction " + names[d.b] + ")");
            out.push_back(std::move(W));
        }
        return out;
    };
    // The values that `make` builds at the face prep, by the wall classes of `facts`.
    auto at_walls = [&](const IxDir& d, const Facts& facts,
                        const std::function<std::vector<LNum>()>& make) -> std::vector<LNum> {
        const std::array<int, 3> outer{prep[0], prep[1], prep[2]};
        for (int a = 0; a < 3; ++a) prep[a] = 0;
        std::vector<LNum> values;
        if (!walls) {
            values = make();
        } else {
            const std::vector<WallAxis> axes = wall_axes(d, facts);
            std::function<std::vector<LNum>(std::size_t)> build = [&](std::size_t k) -> std::vector<LNum> {
                if (k == axes.size()) return make();
                const WallAxis& W = axes[k];
                std::vector<std::vector<LNum>> v;
                for (int r : W.rep) {
                    prep[W.axis] = r;
                    v.push_back(build(k + 1));
                }
                prep[W.axis] = W.rep.front();
                const LNum cls = LNum::of(p.table(W.table, 0));
                std::vector<LNum> chain = v.back();
                for (std::size_t c = v.size() - 1; c-- > 0;)
                    for (std::size_t i = 0; i < chain.size(); ++i)
                        chain[i] = ad::select(LNum(Scalar(static_cast<Real>(c) + 0.5)) - cls, v[c][i], chain[i]);
                return chain;
            };
            values = build(0);
        }
        for (int a = 0; a < 3; ++a) prep[a] = outer[static_cast<std::size_t>(a)];
        return values;
    };

    // ---- The values at one target t of a face of direction d on pencils: the velocity samples of order
    // `order`, the face value with what the limiters read of it, and the reference's face value.
    struct Target {
        LNum u, us;       // the velocity sample, and that of the side
        LNum fv, aup, fw; // face_value()
        LNum rf;          // face_at()
        Mix mix;          // mixing_face(), with its face ratio fr
        LNum fr;
        // The values as a list (in the order of names()), without those the scheme does not read.
        void visit(bool mixes, bool frozen, bool refs, const std::function<void(LNum&, const char*)>& f)
        {
            f(u, "the velocity");
            if (frozen) f(us, "the side velocity");
            else us = u;
            if (refs) f(rf, "the reference's face value");
            if (!mixes) {
                f(fv, "the face value");
                f(aup, "the upwind density");
                if (frozen) f(fw, "the face value of the weights' form");
                else fw = fv;
                return;
            }
            f(fr, "the face ratio");
            f(mix.sig, "the face ratio of the clips");
            f(mix.rho_f, "the carrier's face value");
            f(mix.rho_up, "the upwind carrier");
            f(mix.lo, "the lower bound of the ratio");
            f(mix.hi, "the upper bound of the ratio");
        }
    };
    auto target_at = [&](const IxGroup& gr, const IxDir& d, int c, const int* t, int order) {
        Target V;
        V.u = velocity_at(d, t, order);
        V.us = frozen ? velocity_at(d, t, order, fs) : V.u;
        V.rf = reads_faces ? face_at(d, gr, c, t) : LNum(0);
        const LNum k = reference_.kind != RefNone ? V.rf : LNum(0);
        if (mix) std::tie(V.mix, V.fr) = mixing_face(d, c, t, V.us, k);
        else V.fv = face_value(d, c, t, V.us, k, V.aup, &V.fw);
        return V;
    };
    // The product correction reads the values at the face and at its neighbours along the product axes: they are
    // temporaries (Step::locals), computed once per target (into buffers, on the host) instead of once per face
    // that reads them. With one target per face there is nothing to share.
    std::map<std::tuple<int, int, int>, int> target_fields; // by direction, order and value
    std::map<std::tuple<const IxDir*, int, int>, std::vector<LNum>> target_values; // constants, or reads at the target
    const SpacePtr target_space = p.field(out).space;
    auto target_read = [&](const IxGroup& gr, int dd, int c, const int* t, int order) {
        const IxDir& d = gr.dirs[dd];
        const bool refs = reads_faces;
        const auto key = std::make_tuple(&d, c, order);
        auto it = target_values.find(key);
        if (it == target_values.end()) {
            std::vector<LNum> v = at_walls(
                d, [&](const int* q, std::vector<Real>& f) { target_facts(d, q, q, f); },
                [&] {
                    std::vector<LNum> w;
                    target_at(gr, d, c, prep, order).visit(mix, frozen, refs, [&](LNum& x, const char*) { w.push_back(x); });
                    return w;
                });
            std::vector<const char*> what;
            Target().visit(mix, frozen, refs, [&](LNum&, const char* s) { what.push_back(s); });
            int group = -1;
            for (std::size_t j = 0; j < v.size(); ++j) {
                if (v[j].constant()) continue;
                const auto fkey = std::make_tuple(dd, order, static_cast<int>(j));
                auto at = target_fields.find(fkey);
                if (at == target_fields.end()) {
                    if (group < 0) {
                        // One group per direction and order.
                        for (const auto& [k, f] : target_fields)
                            if (std::get<0>(k) == dd && std::get<1>(k) == order) group = p.field(f).local_group;
                        if (group < 0) group = p.new_local_group();
                    }
                    at = target_fields.emplace(fkey, p.add_temporary(target_space, std::string(what[j]) +
                                                                                       " at the targets of direction " +
                                                                                       std::to_string(dd), group)).first;
                }
                b.define_local(ir::Statement{at->second, gr.dst_axes, c, ir::Region{},
                                             ir::clamped_at_walls(p, v[j].r, gr.dst_axes)});
                v[j] = LNum::of(p.read(at->second, gr.dst_axes, c));
            }
            it = target_values.emplace(key, std::move(v)).first;
        }
        // The reads at t: those of a target beyond a wall, in the classes that do not read it, are zero.
        const ir::Offset o = off(t);
        std::size_t j = 0;
        Target V;
        V.visit(mix, frozen, refs, [&](LNum& x, const char*) {
            x = it->second[j++];
            if (x.constant() || o == ir::Offset{0, 0, 0}) return;
            const ir::Access a = p.accesses()[static_cast<std::size_t>(p.node(x.r).index)];
            x = LNum::of(p.read(a.field, a.stratum, a.component, o));
            if (walls) x = LNum::of(p.guard(x.r, out, a.stratum, o));
        });
        return V;
    };

    // What of_candidate() gives the faces of direction dd with a nonlinear rule on blocks: reads of temporaries there, in
    // the order block_flux() asks for them, and the statements of these.
    std::map<std::pair<int, std::size_t>, int> candidate_fields; // by direction and place in the list
    auto candidates_of = [&](const IxGroup& gr, int dd, int c) {
        if (!b.for_adjoint() || g.kind < ReconWeno3 || g.kind == ReconLimited)
            return std::make_pair(std::vector<LNum>{}, std::vector<ir::Statement>{});
        const IxDir& d = gr.dirs[dd];
        std::vector<LNum> v = at_walls(
            d, [&](const int* q, std::vector<Real>& f) { block_facts(gr, d, q, f); },
            [&] {
                std::vector<LNum> w;
                fitted = &w;
                block_flux(gr, d, c);
                fitted = nullptr;
                return w;
            });
        int group = -1;
        std::vector<ir::Statement> statements;
        std::map<ir::Ref, std::size_t> same; // by value: the first place in the list
        for (std::size_t j = 0; j < v.size(); ++j) {
            if (v[j].constant()) continue;
            // (A frozen node asks for the weights' polynomials twice.)
            const auto [known, added] = same.try_emplace(v[j].r, j);
            if (!added) {
                v[j] = v[known->second];
                continue;
            }
            auto at = candidate_fields.find({dd, j});
            if (at == candidate_fields.end()) {
                if (group < 0) group = p.new_local_group();
                at = candidate_fields.emplace(std::make_pair(dd, j),
                                              p.add_temporary(target_space, "value " + std::to_string(j) +
                                                                                " of the candidates at the faces of direction " +
                                                                                std::to_string(dd), group)).first;
            }
            statements.push_back(ir::Statement{at->second, gr.dst_axes, c, ir::Region{},
                                               ir::clamped_at_walls(p, v[j].r, gr.dst_axes)});
            v[j] = LNum::of(p.read(at->second, gr.dst_axes, c));
        }
        return std::make_pair(std::move(v), std::move(statements));
    };

    for (const auto& gr : groups_) {
        for (int a = 0; a < 3; ++a)
            target_count[a] = a < n && !g.periodic[a] && !((gr.dst_axes >> a) & 1u) ? g.N[a] + 1 : (a < n ? g.N[a] : 1);
        for (int c = 0; c < g.ncomp; ++c) {
            LNum acc = 0;
            for (int dd = 0; dd < gr.ndir; ++dd) {
                const IxDir& d = gr.dirs[dd];
                if (g.block) {
                    const auto [values, statements] = candidates_of(gr, dd, c);
                    const std::vector<LNum>& given = values;
                    const LNum all = at_walls(
                        d, [&](const int* q, std::vector<Real>& f) { block_facts(gr, d, q, f); },
                        [&] {
                            candidates = given.empty() ? nullptr : &given;
                            candidate = 0;
                            LNum flux = block_flux(gr, d, c);
                            candidates = nullptr;
                            if (scaled) flux *= face_at(d, gr, c, prep);
                            return std::vector<LNum>{LNum(d.sign) * LNum::of(p.read(cmt, gr.dst_axes, 0)) * flux};
                        })[0];
                    acc += all;
                    // Those it reads: no wall class may have a product correction.
                    const ir::ReadSets reads(p, all.r, [](const ir::Access&) { return true; });
                    for (const auto& t : statements)
                        if (std::any_of(reads.reads().begin(), reads.reads().end(),
                                        [&](const ir::Access& a) { return a.field == t.field; }))
                            b.define_local(t);
                    continue;
                }
                // The plan of the face prep: its layout and the
                // coefficients C of the velocity samples (no limiter).
                bool corrected = false; // some face has a product correction
                auto flux = [&]() -> LNum {
                IxPlan P;
                IxTerms T;
                bool split = false;
                plan_layout(g, gr, prep, P, T, split);
                auto ucor = [split](int r) { return split ? r + 1 : r; };
                // The values at the targets: of the face at the full order, of the corrections at theirs.
                LNum u[ix_plan_max], us[ix_plan_max], rf[ix_plan_max], fr[ix_plan_max];
                LNum fv[ix_plan_max], aup[ix_plan_max], fw[ix_plan_max];
                Mix R[ix_plan_max];
                for (int qv = 0; qv < P.nu; ++qv) {
                    const Target V = corrected ? target_read(gr, dd, c, P.uq[qv], P.uo[qv])
                                               : target_at(gr, d, c, P.uq[qv], P.uo[qv]);
                    u[qv] = V.u;
                    us[qv] = V.us;
                    if (split && qv == 1) continue; // the face's own values are those of the full order
                    const int at = split && qv > 0 ? qv - 1 : qv;
                    rf[at] = V.rf;
                    fv[at] = V.fv;
                    aup[at] = V.aup;
                    fw[at] = V.fw;
                    fr[at] = V.fr;
                    R[at] = V.mix;
                }
                const LNum scale = scaled ? rf[0] : LNum(1);
                const LNum tm = LNum::of(p.read(cmt, gr.dst_axes, 0));
                if (mix) return scale * (LNum(d.sign) * tm * mixing_flux(P, T, split, u, us, rf, R, fr));
                // The face bound's clip theta of the product correction (from the side velocities
                // and the values of the weights' densities).
                const bool clip = bounded && T.nt > 0;
                LNum th = 1;
                if (clip) {
                    LNum a[ix_plan_max];
                    for (int r = 0; r < P.n; ++r) {
                        // A value at a bound to round-off is that bound.
                        const bool positive = g.bound == BoundPositive;
                        const LNum size = positive ? aup[r] : ad::abs(aup[r]);
                        const LNum tol = LNum(1e-13) * size, top = LNum(Scalar(g.kappa)) * aup[r];
                        const LNum snapped = ad::select(tol - ad::abs(fw[r]), LNum(0),
                                                        ad::select(tol * LNum(Scalar(g.kappa)) - ad::abs(fw[r] - top),
                                                                   top, fw[r]));
                        a[r] = ad::select(-size, fw[r], snapped);
                    }
                    auto lu = [&](int t) {
                        LNum s = 0;
                        for (int r = 0; r < P.n; ++r)
                            if (T.Lu[t][r] != Scalar(0)) s += LNum(T.Lu[t][r]) * us[ucor(r)];
                        return s;
                    };
                    auto la = [&](int t) {
                        LNum s = 0;
                        for (int r = 0; r < P.n; ++r)
                            if (T.La[t][r] != Scalar(0)) s += LNum(T.La[t][r]) * a[r];
                        return s;
                    };
                    LNum corr = 0;
                    for (int t = 0; t < T.nt; ++t) corr += LNum(T.c[t]) * lu(t) * la(t);
                    const LNum u0 = us[0];
                    LNum lo, hi;
                    face_interval(g, aup[0], lo, hi);
                    th = ad::select(-ad::abs(u0), ad::select(-ad::abs(corr), LNum(1), LNum(0)),
                                    clip_theta(a[0], a[0] + corr / u0, lo, hi));
                }
                LNum C[ix_plan_max][ix_plan_max];
                C[0][0] = 1;
                for (int t = 0; t < T.nt; ++t) {
                    const LNum k = th * LNum(T.c[t]);
                    for (int q = 0; q < P.n; ++q) {
                        if (T.Lu[t][q] == Scalar(0)) continue;
                        for (int r = 0; r < P.n; ++r)
                            if (T.La[t][r] != Scalar(0)) C[ucor(q)][r] += k * LNum(T.Lu[t][q]) * LNum(T.La[t][r]);
                    }
                }
                LNum val = 0;
                for (int r = 0; r < P.n; ++r) {
                    LNum coef = 0;
                    for (int q = 0; q < P.nu; ++q) coef += C[q][r] * u[q];
                    if (coef.is(0)) continue;
                    val += coef * fv[r];
                }
                return scale * (LNum(d.sign) * tm * val);
                };
                // Whether a face in the middle of the domain has a product correction.
                {
                    int mid[3];
                    for (int a = 0; a < 3; ++a) mid[a] = target_count[a] / 2;
                    IxPlan P;
                    std::vector<Real> none_of;
                    plan_facts(gr, mid, P, none_of);
                    corrected = P.nu > 1;
                }
                acc += at_walls(
                    d,
                    [&](const int* q, std::vector<Real>& f) {
                        IxPlan P;
                        plan_facts(gr, q, P, f);
                        if (corrected) return; // the targets have their own classes
                        for (int r = 0; r < P.n; ++r) target_facts(d, q, P.q[r], f);
                    },
                    [&] { return std::vector<LNum>{flux()}; })[0];
            }
            terms.push_back(acc.r);
        }
    }
    return true;
}

} // namespace declib::detail
