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
#include <type_traits>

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

// Forward-mode derivatives for the exact Jacobians of the pencil
// reconstructions: a value with its derivatives with respect to N inputs
// (the densities of the slots). The reconstructions are templates on their
// number type (Scalar, or Dual for the derivative); comparisons read the
// values, so branches (walls, cutoffs, limiters) take the branch of the
// values and the derivative is that of the active branch. T is the number
// type of the value and the derivatives: Scalar, or a Dual for second
// derivatives (a Dual over a Dual<1> carries the derivative along a fixed
// direction in its inner part, so its derivatives hold the second
// derivatives along that direction).
template <int N, class T = Scalar>
struct Dual {
    T v = T(0);
    T d[N] = {};
    Dual() = default;
    KOKKOS_INLINE_FUNCTION Dual(Scalar x) : v(x) {} // NOLINT: implicit, so that constants mix in
    // The input k with value x.
    KOKKOS_INLINE_FUNCTION static Dual input(const T& x, int k)
    {
        Dual r;
        r.v = x;
        r.d[k] = T(1);
        return r;
    }
    KOKKOS_INLINE_FUNCTION Dual& operator+=(const Dual& b)
    {
        v += b.v;
        for (int k = 0; k < N; ++k) d[k] += b.d[k];
        return *this;
    }
    KOKKOS_INLINE_FUNCTION Dual& operator-=(const Dual& b)
    {
        v -= b.v;
        for (int k = 0; k < N; ++k) d[k] -= b.d[k];
        return *this;
    }
    KOKKOS_INLINE_FUNCTION Dual& operator*=(const Dual& b)
    {
        for (int k = 0; k < N; ++k) d[k] = d[k] * b.v + v * b.d[k];
        v *= b.v;
        return *this;
    }
    KOKKOS_INLINE_FUNCTION Dual& operator/=(const Dual& b)
    {
        const T q = v / b.v;
        for (int k = 0; k < N; ++k) d[k] = (d[k] - q * b.d[k]) / b.v;
        v = q;
        return *this;
    }
    KOKKOS_INLINE_FUNCTION friend Dual operator+(Dual a, const Dual& b) { return a += b; }
    KOKKOS_INLINE_FUNCTION friend Dual operator-(Dual a, const Dual& b) { return a -= b; }
    KOKKOS_INLINE_FUNCTION friend Dual operator*(Dual a, const Dual& b) { return a *= b; }
    KOKKOS_INLINE_FUNCTION friend Dual operator/(Dual a, const Dual& b) { return a /= b; }
    KOKKOS_INLINE_FUNCTION friend Dual operator-(Dual a)
    {
        a.v = -a.v;
        for (int k = 0; k < N; ++k) a.d[k] = -a.d[k];
        return a;
    }
    KOKKOS_INLINE_FUNCTION friend bool operator<(const Dual& a, const Dual& b) { return a.v < b.v; }
    KOKKOS_INLINE_FUNCTION friend bool operator>(const Dual& a, const Dual& b) { return a.v > b.v; }
    KOKKOS_INLINE_FUNCTION friend bool operator<=(const Dual& a, const Dual& b) { return a.v <= b.v; }
    KOKKOS_INLINE_FUNCTION friend bool operator>=(const Dual& a, const Dual& b) { return a.v >= b.v; }
    KOKKOS_INLINE_FUNCTION friend bool operator==(const Dual& a, const Dual& b) { return a.v == b.v; }
    KOKKOS_INLINE_FUNCTION friend bool operator!=(const Dual& a, const Dual& b) { return a.v != b.v; }
};

// Second derivatives along a direction: the inner Dual<1> carries the
// directional derivative, the outer Dual the gradient in the N inputs.
template <int N>
using Dual2 = Dual<N, Dual<1>>;

// Math functions of the reconstructions for Scalar and Dual (nested ones
// included).
namespace ad {
KOKKOS_INLINE_FUNCTION Scalar value(Scalar x) { return x; }
template <int N, class T>
KOKKOS_INLINE_FUNCTION Scalar value(const Dual<N, T>& x)
{
    return value(x.v);
}
KOKKOS_INLINE_FUNCTION Scalar abs(Scalar x) { return Kokkos::abs(x); }
template <int N, class T>
KOKKOS_INLINE_FUNCTION Dual<N, T> abs(const Dual<N, T>& x)
{
    return value(x.v) < Scalar(0) ? -x : x;
}
template <class Num>
KOKKOS_INLINE_FUNCTION Num min(const Num& a, const Num& b)
{
    return b < a ? b : a;
}
template <class Num>
KOKKOS_INLINE_FUNCTION Num max(const Num& a, const Num& b)
{
    return b > a ? b : a;
}
KOKKOS_INLINE_FUNCTION Scalar pow(Scalar x, Real e) { return Kokkos::pow(x, Scalar(e)); }
template <int N, class T>
KOKKOS_INLINE_FUNCTION Dual<N, T> pow(const Dual<N, T>& x, Real e)
{
    Dual<N, T> r;
    r.v = pow(x.v, e);
    // d x^e = e x^(e-1) dx, with x^(e-1) from the value type (zero derivative at x = 0, as before).
    const T s = value(x.v) != Scalar(0) ? T(Scalar(e)) * pow(x.v, e - Real(1)) : T(Scalar(0));
    for (int k = 0; k < N; ++k) r.d[k] = s * x.d[k];
    return r;
}
KOKKOS_INLINE_FUNCTION Scalar exp(Scalar x) { return Kokkos::exp(x); }
template <int N, class T>
KOKKOS_INLINE_FUNCTION Dual<N, T> exp(const Dual<N, T>& x)
{
    Dual<N, T> r;
    r.v = exp(x.v);
    for (int k = 0; k < N; ++k) r.d[k] = r.v * x.d[k];
    return r;
}
// Comparisons of the reconstructions, written so that the lowering to
// statements (LNum below) can turn them into selections: below(x, lim, yes,
// no) is x < lim ? yes : no; positive(x, f, no) is x > 0 ? f() : no;
// is_zero(x) whether x is known to be zero (the value, for numbers).
template <class Num>
KOKKOS_INLINE_FUNCTION Num below(const Num& x, const Num& lim, const Num& yes, const Num& no)
{
    return x < lim ? yes : no;
}
template <class Num, class F>
KOKKOS_INLINE_FUNCTION Num positive(const Num& x, F&& f, const Num& no)
{
    return x > Num(0) ? f() : no;
}
template <class Num>
KOKKOS_INLINE_FUNCTION bool is_zero(const Num& x)
{
    return x == Num(0);
}
KOKKOS_INLINE_FUNCTION Scalar tanh(Scalar x) { return Kokkos::tanh(x); }
template <int N, class T>
KOKKOS_INLINE_FUNCTION Dual<N, T> tanh(const Dual<N, T>& x)
{
    Dual<N, T> r;
    r.v = tanh(x.v);
    const T s = T(Scalar(1)) - r.v * r.v;
    for (int k = 0; k < N; ++k) r.d[k] = s * x.d[k];
    return r;
}
} // namespace ad

// A number of the lowering to statements (InteriorKernel::lower()): an
// expression of the scalar DAG of the program being built, so that the
// reconstructions, written for any number type, write their statements.
// Constants fold as the kernels compute them (the same double operations), and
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
inline Scalar value(const LNum&) { throw Error("interior product: no value while lowering"); }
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

// Densities gathered for one target cell, component and direction (Num:
// the number type of the densities, see Dual).
struct IxCellMeta {
    int aidx[ix_slots] = {};     // local indices into alpha (-1: outside the ghosted box)
    Scalar ainv[ix_slots] = {};  // 1 / |T + b|
    unsigned valid = 0;          // bit m: slot m is a full cell inside the domain
    unsigned ext = 0;            // bit m: slot m holds exterior data (outside the domain, or a cut cell)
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
// What the indicators read besides the densities (IndicatorSpace::Physical):
// nothing for the kernels, which read IxGrid::ind; the lowering gives the
// ratios of indicator_ratio() as numbers, -1 where a slot has none.
template <class Num>
struct IxIndicators {
};
template <>
struct IxIndicators<LNum> {
    bool physical = false;
    LNum ratio[ix_slots];
};
template <class Num>
struct IxCellT : IxCellMeta, IxIndicators<Num> {
    Num v[ix_slots] = {}; // densities alpha / |T + b|
};
using IxCell = IxCellT<Scalar>;

// Floor of the WENO epsilon, for densities that do not change along b (scale
// zero). The weights divide by (epsilon + beta)^2, so the floor must stay
// representable when squared: 1e-300 underflowed to 0 and gave NaN weights.
constexpr Scalar eps_floor = 1e-100;

// Where index i along axis a lies: inside the domain, on a cut (half) dual
// cell, or beyond the boundary. `along` says whether a is in the storage
// mask of the cells.
enum IxClass : int { IxInside = 0, IxHalf = 1, IxBeyond = 2 };

KOKKOS_INLINE_FUNCTION int classify(const IxGrid& g, int a, int i, bool along, bool dual)
{
    if (a >= g.n || g.periodic[a]) return IxInside;
    const int N = g.N[a];
    if (along) return (i >= 0 && i <= N - 1) ? IxInside : IxBeyond;
    if (i < 0 || i > N) return IxBeyond;
    return (dual && (i == 0 || i == N)) ? IxHalf : IxInside;
}

KOKKOS_INLINE_FUNCTION bool in_box(const LocalLayout& l, const int* idx)
{
    for (int a = 0; a < 3; ++a)
        if (idx[a] < l.g0[a] || idx[a] >= l.g0[a] + l.gn[a]) return false;
    return true;
}

// True if index i along axis a is a full cell of its kind inside the domain.
// `along` says whether a is in the storage mask of the cells.
KOKKOS_INLINE_FUNCTION bool full_index(const IxGrid& g, int a, int i, bool along, bool dual)
{
    if (a >= g.n || g.periodic[a]) return true;
    const int N = g.N[a];
    if (along) return i >= 0 && i <= N - 1;
    return dual ? (i >= 1 && i <= N - 1) : (i >= 0 && i <= N);
}

// The stencil of velocity_points() along axis a for the target index i: cnt
// points from i + lo with weights w. The uniform one of the highest order
// index up to `top` whose points are usable (inside the ghosted box, and
// without exterior values full cells inside the domain), or next to the
// boundary of an irregular axis (uniform dual cells, shifted layouts) one of
// 2, 4 or 6 points (the highest order whose points are usable, centred on
// the target if it can be, else shifted inward) with weights from the
// positions of the points.
KOKKOS_INLINE_FUNCTION void velocity_axis(const IxGrid& g, const IxDir& d, int a, int i, bool ext, int top, int& slo,
                                          int& scnt, Scalar* wa)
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

// Calls f(index, cx, ce) for each point of the interpolation of u^b to the
// target at p, so that u^b = sum cx * X[index] + ce * E[index], E the
// exterior values of X. Without them (ext false) only full cells inside
// the domain count, and along each axis the highest order, up to the
// configured one, whose stencil stays on them is used; order 2 is the
// fallback everywhere. With them every ghosted point is a full cell: its
// value is the part inside (X) plus the part outside (E), over the measure
// of the whole cell.
// `top` is the highest order index used (g.vel_order by default; the
// sixth-order product correction reads velocities of order 4).
template <class F>
KOKKOS_INLINE_FUNCTION void velocity_points(const IxGrid& g, const IxDir& d, const int* p, const Scalar* mx, bool ext,
                                            F&& f, int top = -1)
{
    if (top < 0 || top > g.vel_order) top = g.vel_order;
    const bool along_dual = d.x_dual != 0;
    int slo[3], scnt[3];
    Scalar wa[3][ix_vel_pts];
    for (int a = 0; a < 3; ++a) velocity_axis(g, d, a, p[a], ext, top, slo[a], scnt[a], wa[a]);
    for (int q2 = 0; q2 < scnt[2]; ++q2)
        for (int q1 = 0; q1 < scnt[1]; ++q1)
            for (int q0 = 0; q0 < scnt[0]; ++q0) {
                const int jdx[3] = {p[0] + slo[0] + q0, p[1] + slo[1] + q1, p[2] + slo[2] + q2};
                if (!in_box(g.xl, jdx)) continue;
                const Scalar w = d.rep_sign * wa[0][q0] * wa[1][q1] * wa[2][q2];
                if (w == Scalar(0)) continue;
                const int idx = g.xl.index(jdx[0], jdx[1], jdx[2], d.x_slot);
                const int midx = g.mxl.index(jdx[0], jdx[1], jdx[2], d.mx_slot);
                Scalar m = mx[midx];
                // On a mapped geometry u^b = sum_c (J^{-1})_{bc} X_c at the point.
                auto emit = [&](Scalar cx, Scalar ce) {
                    if (g.convert != 1) {
                        f(idx, cx, ce);
                        return;
                    }
                    for (int c = 0; c < g.n; ++c) {
                        const int ic = g.xl.index(jdx[0], jdx[1], jdx[2], d.x_slots[c]);
                        const Scalar jc = g.jinv[3 * ic + d.b], je = g.jinve[3 * ic + d.b];
                        if (jc != Scalar(0) || je != Scalar(0)) f(ic, cx * jc, ce * je);
                    }
                };
                if (!ext) {
                    emit(w / m, Scalar(0));
                    continue;
                }
                bool beyond = false, cut = false;
                for (int a = 0; a < g.n; ++a) {
                    const int cls = classify(g, a, jdx[a], (d.x_mask >> a) & 1u, along_dual);
                    if (cls == IxBeyond) beyond = true;
                    if (cls == IxHalf) {
                        cut = true;
                        m *= 2;
                    }
                }
                // Beyond the wall the exterior values may sit elsewhere than the
                // values (mapped geometries: mxe); cut cells are read whole.
                const Scalar me = beyond && g.mxe ? g.mxe[midx] * (m / mx[midx]) : m;
                emit(beyond ? Scalar(0) : w / m, beyond ? w / me : cut ? w / m : Scalar(0));
            }
}

KOKKOS_INLINE_FUNCTION Scalar velocity(const IxGrid& g, const IxDir& d, const int* p, const Scalar* X, const Scalar* XE,
                                       const Scalar* mx, int top = -1)
{
    Scalar u = 0;
    velocity_points(
        g, d, p, mx, XE != nullptr,
        [&](int idx, Scalar cx, Scalar ce) {
            u += cx * X[idx];
            if (XE) u += ce * XE[idx];
        },
        top);
    return u;
}

// The part of u^b linear in the values X inside the domain, on the stencil
// that velocity() uses with (ext true) or without exterior values: the
// derivative of u^b in X, the exterior values held fixed.
KOKKOS_INLINE_FUNCTION Scalar velocity_lin(const IxGrid& g, const IxDir& d, const int* p, const Scalar* X, bool ext,
                                           const Scalar* mx, int top = -1)
{
    Scalar u = 0;
    velocity_points(g, d, p, mx, ext, [&](int idx, Scalar cx, Scalar) { u += cx * X[idx]; }, top);
    return u;
}

// u^b of a direction X (exterior values XE, or null) on the stencil that velocity() uses with (ext true) or
// without exterior values: velocity_lin() plus the part of XE where ext.
KOKKOS_INLINE_FUNCTION Scalar velocity_dir(const IxGrid& g, const IxDir& d, const int* p, const Scalar* X,
                                           const Scalar* XE, bool ext, const Scalar* mx, int top = -1)
{
    Scalar u = 0;
    velocity_points(
        g, d, p, mx, ext,
        [&](int idx, Scalar cx, Scalar ce) {
            u += cx * X[idx];
            if (XE) u += ce * XE[idx];
        },
        top);
    return u;
}

// Whole width [c_{j-1}, c_j] of the dual cell crossing primal vertex j.
KOKKOS_INLINE_FUNCTION Real whole_dual_width(const stag::AxisGrid& G, int j) { return G.centre(j) - G.centre(j - 1); }

// The density of the part inside the domain of a dual cell cut by the
// boundary at index j (0 or N) along axis a, a quarter cell from the whole
// cell's centre, interpolated between the whole cell (win) and the next cell
// inward (wnext): (3/4, 1/4) with uniform primal cells, from the positions of
// the cells on irregular axes.
KOKKOS_INLINE_FUNCTION void cut_weights(const stag::AxisGrid& G, int j, Scalar& win, Scalar& wnext)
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
KOKKOS_INLINE_FUNCTION void corner_weights(const stag::AxisGrid& G, int j, Scalar& win, Scalar& wout)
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
KOKKOS_INLINE_FUNCTION Scalar whole_factor(const IxGrid& g, const IxDir& d, const int* jdx)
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
KOKKOS_INLINE_FUNCTION void clipped_exterior_terms(const IxGrid& g, const IxDir& d, const int* jdx, int c,
                                                   const Scalar* ma, Scalar scale, F&& f)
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

KOKKOS_INLINE_FUNCTION Scalar clipped_exterior(const IxGrid& g, const IxDir& d, const int* jdx, int c,
                                               const Scalar* AE, const Scalar* ma)
{
    Scalar s = 0;
    clipped_exterior_terms(g, d, jdx, c, ma, Scalar(1), [&](int idx, Scalar w) { s += w * AE[idx]; });
    return s;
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
KOKKOS_INLINE_FUNCTION int rt_index(const IxGrid& g, int b, int jL)
{
    for (int s = 0; s < 2; ++s)
        if (jL >= g.rt_lo[b][s] && jL < g.rt_lo[b][s] + g.rt_cnt[b][s]) return g.rt_off[b][s] + jL - g.rt_lo[b][s];
    return -1;
}

// The exterior values that slot m of density() reads (with them: AE set), for the cells T + b of the target at p:
// calls f(idx, w) for each, so that the slot's density is the part of the owned values plus sum w AE[idx]. It
// follows density() branch for branch (density() adds them with it).
template <class F>
KOKKOS_INLINE_FUNCTION void slot_exterior_terms(const IxGrid& g, const IxDir& d, int c, const int* p, int m,
                                                const Scalar* ma, F&& f)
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
KOKKOS_INLINE_FUNCTION void density_slots(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A,
                                          const Scalar* AE, const Scalar* ma, int m0, int m1, IxCell& cell)
{
    cell.valid = 0;
    cell.ext = 0;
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
}

KOKKOS_INLINE_FUNCTION void density(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A,
                                    const Scalar* AE, const Scalar* ma, IxCell& cell)
{
    density_slots(g, d, c, p, A, AE, ma, g.slot_lo, g.slot_hi, cell);
}

// The exterior part of the densities of a cell: sum_m coef[m] times the exterior values that slot m reads, from
// the exterior values E (zero if null).
KOKKOS_INLINE_FUNCTION Scalar cell_exterior(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* coef,
                                            const Scalar* E, const Scalar* ma)
{
    Scalar s = 0;
    if (!E) return s;
    for (int m = g.slot_lo; m <= g.slot_hi; ++m)
        if (coef[m] != Scalar(0))
            slot_exterior_terms(g, d, c, p, m, ma, [&](int idx, Scalar w) { s += coef[m] * w * E[idx]; });
    return s;
}

// Its transpose: adds sum_m coef[m] times the weights of the exterior values slot m reads to `to` (atomics).
template <class View>
KOKKOS_INLINE_FUNCTION void cell_exterior_transpose(const IxGrid& g, const IxDir& d, int c, const int* p,
                                                    const Scalar* coef, const Scalar* ma, const View& to)
{
    for (int m = g.slot_lo; m <= g.slot_hi; ++m)
        if (coef[m] != Scalar(0))
            slot_exterior_terms(g, d, c, p, m, ma,
                                [&](int idx, Scalar w) { Kokkos::atomic_add(&to(idx), coef[m] * w); });
}

// The density of a form F (exterior values FE, or null) at slot m of a cell of the target at t, as density()
// reads it (FE only in the exterior layout).
KOKKOS_INLINE_FUNCTION Scalar slot_density(const IxGrid& g, const IxDir& d, int c, const int* t, const IxCell& cell,
                                           int m, const Scalar* F, const Scalar* FE, const Scalar* ma)
{
    Scalar v = cell.aidx[m] >= 0 ? cell.ainv[m] * F[cell.aidx[m]] : Scalar(0);
    if (FE) slot_exterior_terms(g, d, c, t, m, ma, [&](int idx, Scalar w) { v += w * FE[idx]; });
    return v;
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
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_irregular(int kind, Num eps, const IxCellT<Num>& cell, bool right, Num* lam,
                                                 const RtSide& T)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const Num* v = cell.v;
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    const Real D = T.D;
    auto value = [&](int j0, int cnt, const Real* w) {
        Num s = 0;
        for (int q = 0; q < cnt; ++q) s += w[q] * v[S(j0 + q)];
        return s;
    };
    if (kind == ReconWeno5 && ok(-2) && ok(-1) && ok(0)) {
        const bool use1 = ok(1), use2 = use1 && ok(2);
        const Real d0 = T.d5[0], d1 = T.d5[1], d2 = T.d5[2];
        Num beta[3];
        for (int k = 0; k < 3; ++k) {
            const Num p1 = value(k - 2, 3, T.w51[k]), p2 = value(k - 2, 3, T.w52[k]);
            beta[k] = D * D * (p1 * p1 + p2 * p2 * D * D / 12) + D * D * D * D * p2 * p2;
        }
        const Num a0 = d0 / ((eps + beta[0]) * (eps + beta[0]));
        const Num a1 = use1 ? d1 / ((eps + beta[1]) * (eps + beta[1])) : Num(0);
        const Num a2 = use2 ? d2 / ((eps + beta[2]) * (eps + beta[2])) : Num(0);
        const Num sum = a0 + a1 + a2;
        const Num w[3] = {a0 / sum, a1 / sum, a2 / sum};
        for (int k = 0; k < 3; ++k)
            if (!ad::is_zero(w[k]))
                for (int q = 0; q < 3; ++q) lam[S(k - 2 + q)] += w[k] * T.c5[k][q];
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0) && ok(1)) {
        const Real d0 = T.d3[0], d1 = T.d3[1];
        Num beta[2];
        for (int k = 0; k < 2; ++k) {
            const Num p1 = value(k - 1, 2, T.w31[k]);
            beta[k] = D * D * p1 * p1;
        }
        const Num a0 = d0 / ((eps + beta[0]) * (eps + beta[0]));
        const Num a1 = d1 / ((eps + beta[1]) * (eps + beta[1]));
        const Num w0 = a0 / (a0 + a1), w1 = a1 / (a0 + a1);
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
template <class Num>
KOKKOS_INLINE_FUNCTION Num z_tau(int nk, const Num* beta)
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
template <class Num>
KOKKOS_INLINE_FUNCTION void weno_weights(const IxGrid& g, int axis, int nk, const Real* d, const Num* beta,
                                         unsigned use, Num eps, Num* w)
{
    Num a[rt_max_r], sum = 0;
    const int rule = use == (1u << nk) - 1u ? g.weights : int(WeightsJiangShu);
    if (rule == WeightsZ || rule == WeightsZPlus) {
        const Num tau = z_tau(nk, beta);
        for (int k = 0; k < nk; ++k) {
            if (rule == WeightsZ) {
                const Num q = tau / (beta[k] + eps);
                a[k] = d[k] * (Num(1) + (g.z_power == Real(2) ? q * q : ad::pow(q, Real(g.z_power))));
            } else {
                const Num q = (tau + eps) / (beta[k] + eps);
                a[k] = d[k] * (Num(1) + q * q + Num(g.zplus_lambda[axis]) / q);
            }
            sum += a[k];
        }
        for (int k = 0; k < nk; ++k) w[k] = a[k] / sum;
        return;
    }
    for (int k = 0; k < nk; ++k) {
        a[k] = ((use >> k) & 1u) ? d[k] / ((eps + beta[k]) * (eps + beta[k])) : Num(0);
        sum += a[k];
    }
    for (int k = 0; k < nk; ++k) w[k] = a[k] / sum;
}

// The WENO family of the reconstruction framework (ReconWeno), on uniform
// and irregular cells alike: the candidates of r = (order + 1) / 2 cells
// from the table of the face (entry 0 on uniform cells). Near a wall it falls
// back as the presets do: if the fully upwind candidate is usable, the
// usable candidates with renormalized linear weights; otherwise the family
// of order 2r - 3, down to the upwind cell.
// rstart overrides the starting candidate size (the fallback of the
// candidate-set schemes, whose IxGrid::weights is Jiang-Shu).
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_weno(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right, Num* lam,
                                            int rstart = 0)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    const RtSide& T = g.rt[cell.irregular && cell.tab >= 0 ? cell.tab : 0].side[right ? 1 : 0];
    for (int r = rstart > 0 ? rstart : (g.order + 1) / 2; r >= 2; --r) {
        bool upwind_ok = true;
        for (int j = 1 - r; j <= 0; ++j) upwind_ok = upwind_ok && ok(j);
        if (!upwind_ok) continue;
        const RtLevel& L = T.lev[r - 2];
        unsigned use = 1u;
        for (int k = 1; k < r && ok(k); ++k) use |= 1u << k;
        Num beta[rt_max_r] = {};
        for (int k = 0; k < r; ++k) {
            if (!((use >> k) & 1u)) continue;
            Num v[rt_max_r];
            for (int q = 0; q < r; ++q) v[q] = cell.v[S(k - r + 1 + q)];
            Num b = 0;
            for (int q = 0; q < r; ++q) {
                Num row = 0;
                for (int q2 = 0; q2 < r; ++q2) row += L.B[k][q][q2] * v[q2];
                b += v[q] * row;
            }
            beta[k] = b;
        }
        Num w[rt_max_r];
        weno_weights(g, cell.axis, r, L.d, beta, use, eps, w);
        for (int k = 0; k < r; ++k)
            if ((use >> k) & 1u)
                for (int q = 0; q < r; ++q) lam[S(k - r + 1 + q)] += w[k] * L.C[k][q];
        return;
    }
    lam[S(0)] = 1;
}

// x^q for the smoothness measures: integer powers by multiplication.
template <class Num>
KOKKOS_INLINE_FUNCTION Num cs_pow(Num x, Real q)
{
    const int iq = int(q);
    if (Real(iq) == q && iq >= 0 && iq <= 16) {
        Num r = 1;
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
template <class Num>
KOKKOS_INLINE_FUNCTION Num teno_adaptive_ct(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right)
{
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    const Real Cr = g.cset == CandTeno5 ? Real(0.25) : Real(0.23);
    const int jmin = -1;
    const int jmax = g.cset == CandTeno5 ? 1 : 2;
    // The domain-mean scale of these densities (eps = g.eps scale + eps_floor).
    const Num scale = g.eps_fixed ? Num(1) : (eps - eps_floor) / Num(g.eps);
    const Num e = Num(0.9 * Cr / (1 - 0.9 * Cr) * 1e-6) * scale + eps_floor;
    Num eta = 1e300;
    for (int j = jmin; j <= jmax; ++j) {
        const Num dp = cell.v[S(j + 1)] - cell.v[S(j)], dm = cell.v[S(j)] - cell.v[S(j - 1)];
        const Num ej = (ad::abs(2 * dp * dm) + e) / (dp * dp + dm * dm + e);
        eta = ad::min(eta, ej);
    }
    const Num m = Num(1) - ad::min(Num(1), eta / Num(Cr));
    const Num om = Num(1) - m;
    const Num gm = om * om * om * om * (Num(1) + 4 * m);
    const Num beta = Num(10.5) - Num(3.5) * (Num(1) - gm);
    // Piecewise constant in the densities (the floor): no derivative.
    if constexpr (std::is_same_v<Num, LNum>) {
        // beta lies in [7, 10.5].
        auto power = [](int k) { return Num(Kokkos::pow(Scalar(10), Scalar(-k))); };
        return ad::select(beta - Num(10), power(10),
                          ad::select(beta - Num(9), power(9), ad::select(beta - Num(8), power(8), power(7))));
    } else
    return Num(Kokkos::pow(Scalar(10), -Kokkos::floor(ad::value(beta))));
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
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_cand(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right, Num* lam)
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
    Num beta[cs_max_k];
    for (int k = 0; k < cs.nc; ++k) {
        const int r = cs.r[k];
        Num b = 0;
        for (int q = 0; q < r; ++q) {
            Num row = 0;
            for (int q2 = 0; q2 < r; ++q2) row += T.B[k][q][q2] * cell.v[S(cs.lo[k] + q2)];
            b += cell.v[S(cs.lo[k] + q)] * row;
        }
        beta[k] = b;
    }
    Num tau;
    if (g.cset == CandTeno5) {
        tau = ad::abs(beta[cs.up] - beta[cs.down]);
    } else {
        const int nb = cs.bhi - cs.blo + 1;
        Num bb = 0;
        for (int q = 0; q < nb; ++q) {
            Num row = 0;
            for (int q2 = 0; q2 < nb; ++q2) row += T.Bb[q][q2] * cell.v[S(cs.blo + q2)];
            bb += cell.v[S(cs.blo + q)] * row;
        }
        tau = ad::abs(bb - (beta[cs.up] + beta[cs.down] + 4 * beta[cs.cen]) / 6);
        if (g.cset == CandCU6) beta[3] = bb;
    }
    Num x[cs_max_k], xmax = 0;
    for (int k = 0; k < cs.nc; ++k) {
        x[k] = Num(g.gam_c) + tau / (beta[k] + eps);
        xmax = ad::max(xmax, x[k]);
    }
    Num w[cs_max_k], sum = 0;
    if (g.cset == CandCU6) {
        for (int k = 0; k < cs.nc; ++k) {
            w[k] = Num(T.d[k]) * cs_pow(x[k] / xmax, g.gam_q);
            sum += w[k];
        }
    } else {
        Num chi[cs_max_k], gs = 0;
        for (int k = 0; k < cs.nc; ++k) {
            chi[k] = cs_pow(x[k] / xmax, g.gam_q);
            gs += chi[k];
        }
        const Num ct = g.teno_adaptive ? teno_adaptive_ct(g, eps, cell, right) : Num(g.teno_ct);
        for (int k = 0; k < cs.nc; ++k) {
            const Num c = chi[k] / gs;
            Num delta;
            if (!g.teno_smooth) delta = ad::below(c, ct, Num(0), Num(1));
            else delta = ad::positive(c, [&] { return Num(1) / (Num(1) + cs_pow(ct / c, g.teno_s)); }, Num(0));
            w[k] = Num(T.d[k]) * delta;
            sum += w[k];
        }
    }
    for (int k = 0; k < cs.nc; ++k) {
        const Num wk = w[k] / sum;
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
// linearization freezes the branches and the ratios. With dual numbers
// (recon_derivative) the selections compare values and keep the derivative of
// the selected branch, and the ratios are differentiated: the derivative of the
// active branch.
template <class Num>
struct LimFormT {
    Num w[5] = {};
    Num val = 0;
};

template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_cell(const Num* v5, int j)
{
    LimFormT<Num> f;
    f.w[j + 2] = 1;
    f.val = v5[j + 2];
    return f;
}

// Whether Num builds statements (the lowering, LNum): the comparisons of the
// limiters then become selections of every weight and of the value, the
// branch taken by the numbers as the kernels take it.
template <class Num>
inline constexpr bool lowering_v = std::is_same_v<Num, LNum>;

// c >= 0 ? a : b, weight by weight.
inline LimFormT<LNum> lf_select(const LNum& c, const LimFormT<LNum>& a, const LimFormT<LNum>& b)
{
    LimFormT<LNum> f;
    for (int q = 0; q < 5; ++q) f.w[q] = ad::select(c, a.w[q], b.w[q]);
    f.val = ad::select(c, a.val, b.val);
    return f;
}

// minmod(a, b) as selections: zero unless a and b have one sign, else the
// one of smaller magnitude (a on a tie), as lf_minmod() picks it.
inline LimFormT<LNum> lf_minmod2_lowered(const LimFormT<LNum>& a, const LimFormT<LNum>& b)
{
    const LimFormT<LNum> zero{};
    const LimFormT<LNum> pick = lf_select(ad::abs(b.val) - ad::abs(a.val), a, b);
    const LimFormT<LNum> apos = lf_select(-b.val, zero, pick); // a > 0: b > 0 too
    const LimFormT<LNum> aneg = lf_select(b.val, zero, pick);  // a < 0: b < 0 too
    return lf_select(-a.val, lf_select(a.val, zero, aneg), apos);
}

// a * x + b * y.
template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_comb(std::type_identity_t<Num> a, const LimFormT<Num>& x,
                                             std::type_identity_t<Num> b, const LimFormT<Num>& y)
{
    LimFormT<Num> f;
    for (int q = 0; q < 5; ++q) f.w[q] = a * x.w[q] + b * y.w[q];
    f.val = a * x.val + b * y.val;
    return f;
}

template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_scale(std::type_identity_t<Num> a, const LimFormT<Num>& x)
{
    return lf_comb(a, x, Num(0), x);
}

// The argument of smallest magnitude if all have the same sign, else zero.
template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_minmod(const LimFormT<Num>* x, int m)
{
    if constexpr (lowering_v<Num>) {
        // minmod is associative, and the chain keeps the first argument of
        // smallest magnitude as the loop below does.
        LimFormT<Num> r = x[0];
        for (int i = 1; i < m; ++i) r = lf_minmod2_lowered(r, x[i]);
        return r;
    } else {
        bool pos = true, neg = true;
        int k = 0;
        for (int i = 0; i < m; ++i) {
            pos = pos && x[i].val > 0;
            neg = neg && x[i].val < 0;
            if (ad::abs(x[i].val) < ad::abs(x[k].val)) k = i;
        }
        return pos || neg ? x[k] : LimFormT<Num>{};
    }
}

template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_minmod2(const LimFormT<Num>& a, const LimFormT<Num>& b)
{
    const LimFormT<Num> x[2] = {a, b};
    return lf_minmod(x, 2);
}

template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_min(const LimFormT<Num>& a, const LimFormT<Num>& b)
{
    if constexpr (lowering_v<Num>) return lf_select(b.val - a.val, a, b);
    else return b.val < a.val ? b : a;
}
template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_max(const LimFormT<Num>& a, const LimFormT<Num>& b)
{
    if constexpr (lowering_v<Num>) return lf_select(a.val - b.val, a, b);
    else return b.val > a.val ? b : a;
}

// The median of x, lo and hi for lo <= hi: x clipped into [lo, hi].
template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> lf_clip(const LimFormT<Num>& x, const LimFormT<Num>& lo, const LimFormT<Num>& hi, bool& clipped)
{
    clipped = true;
    if constexpr (lowering_v<Num>) {
        return lf_select(x.val - lo.val, lf_select(hi.val - x.val, x, hi), lo);
    } else {
        if (x.val < lo.val) return lo;
        if (x.val > hi.val) return hi;
        clipped = false;
        return x;
    }
}

// The limited slope of the cell at offset 0 from the one-sided slopes sm
// (towards offset -1) and sp (towards offset +1), per unit length.
template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> limited_slope(int limiter, const LimFormT<Num>& sm, const LimFormT<Num>& sp)
{
    switch (limiter) {
    case SlopeKoren: {
        // phi(r) sm with phi(r) = max(0, min(2 r, (1 + 2 r) / 3, 2)), r = sp / sm.
        const LimFormT<Num> x[3] = {lf_scale(2, sp), lf_comb(Num(1) / 3, sm, Num(2) / 3, sp), lf_scale(2, sm)};
        return lf_minmod(x, 3);
    }
    case SlopeSuperbee: {
        const LimFormT<Num> a = lf_minmod2(lf_scale(2, sm), sp), b = lf_minmod2(sm, lf_scale(2, sp));
        if constexpr (lowering_v<Num>) return lf_select(ad::abs(a.val) - ad::abs(b.val), a, b);
        else return ad::abs(b.val) > ad::abs(a.val) ? b : a;
    }
    default: { // SlopeMC
        const LimFormT<Num> x[3] = {lf_scale(2, sm), lf_comb(Num(0.5), sm, Num(0.5), sp), lf_scale(2, sp)};
        return lf_minmod(x, 3);
    }
    }
}

// Writes the form f (over offsets -2..2) into lam.
template <class Num>
KOKKOS_INLINE_FUNCTION void lf_store(const LimFormT<Num>& f, bool right, Num* lam)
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
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_limited(int limiter, const IxCellT<Num>& cell, bool right, Num* lam)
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
    Num v5[5] = {};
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
    const LimFormT<Num> vm = lf_cell(v5, -1), v0 = lf_cell(v5, 0), vp = lf_cell(v5, 1);
    const LimFormT<Num> sm = okm ? lf_scale(Num(1) / (x[1] - x[0]), lf_comb(1, v0, -1, vm)) : LimFormT<Num>{};
    const LimFormT<Num> sp = okp ? lf_scale(Num(1) / (x[2] - x[1]), lf_comb(1, vp, -1, v0)) : LimFormT<Num>{};
    const LimFormT<Num> s = okm && okp ? limited_slope(limiter, sm, sp) : okm ? sm : sp;
    lf_store(lf_comb(1, v0, xf - x[1], s), right, lam);
}

// The monotonicity-preserving interval of Suresh and Huynh (J. Comput. Phys.
// 136, 1997) for the face value f of the upwind cell (offsets -2..2,
// uniform cells): f is kept if it lies between v_0 and
// v_0 + minmod(v_1 - v_0, alpha (v_0 - v_{-1})), else clipped into
// [f_min, f_max] built from the curvatures d_j = v_{j-1} - 2 v_j + v_{j+1}.
template <class Num>
struct MpBoundsT {
    LimFormT<Num> v0, f_mp, f_min, f_max;
};

template <class Num>
KOKKOS_INLINE_FUNCTION MpBoundsT<Num> mp_bounds(const Num* v5, Real alpha, const LimFormT<Num>* f = nullptr,
                                                bool* inside = nullptr)
{
    MpBoundsT<Num> B;
    const LimFormT<Num> vm2 = lf_cell(v5, -2), vm = lf_cell(v5, -1), v0 = lf_cell(v5, 0), vp = lf_cell(v5, 1),
                  vp2 = lf_cell(v5, 2);
    B.v0 = v0;
    B.f_mp = lf_comb(1, v0, 1, lf_minmod2(lf_comb(1, vp, -1, v0), lf_scale(alpha, lf_comb(1, v0, -1, vm))));
    if constexpr (!lowering_v<Num>) {
        // The kernels stop here when f lies in the interval.
        if (f && (f->val - v0.val) * (f->val - B.f_mp.val) <= 0) {
            *inside = true;
            return B;
        }
    }
    auto curv = [](const LimFormT<Num>& a, const LimFormT<Num>& b, const LimFormT<Num>& c) {
        return lf_comb(1, lf_comb(1, a, -2, b), 1, c);
    };
    const LimFormT<Num> dm = curv(vm2, vm, v0), d0 = curv(vm, v0, vp), dp = curv(v0, vp, vp2);
    const LimFormT<Num> xr[4] = {lf_comb(4, d0, -1, dp), lf_comb(4, dp, -1, d0), d0, dp};
    const LimFormT<Num> xl[4] = {lf_comb(4, dm, -1, d0), lf_comb(4, d0, -1, dm), dm, d0};
    const LimFormT<Num> dm4r = lf_minmod(xr, 4), dm4l = lf_minmod(xl, 4);
    const LimFormT<Num> f_ul = lf_comb(1, v0, alpha, lf_comb(1, v0, -1, vm));
    const LimFormT<Num> f_av = lf_comb(Num(0.5), v0, Num(0.5), vp);
    const LimFormT<Num> f_md = lf_comb(1, f_av, Num(-0.5), dm4r);
    const LimFormT<Num> f_lc = lf_comb(1, lf_comb(Num(1.5), v0, Num(-0.5), vm), Num(4) / 3, dm4l);
    B.f_min = lf_max(lf_min(lf_min(v0, vp), f_md), lf_min(lf_min(v0, f_ul), f_lc));
    B.f_max = lf_min(lf_max(lf_max(v0, vp), f_md), lf_max(lf_max(v0, f_ul), f_lc));
    return B;
}

template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> mp_limit(const LimFormT<Num>& f, const Num* v5, Real alpha, bool& clipped)
{
    clipped = false;
    bool inside = false;
    const MpBoundsT<Num> B = mp_bounds(v5, alpha, &f, &inside);
    if constexpr (lowering_v<Num>) {
        const LNum keep = -((f.val - B.v0.val) * (f.val - B.f_mp.val));
        return lf_select(keep, f, lf_clip(f, B.f_min, B.f_max, clipped));
    } else {
        if (inside) return f;
        return lf_clip(f, B.f_min, B.f_max, clipped);
    }
}

// The face value of the piecewise parabolic method with the extremum-
// preserving limiter of Colella and Sekora (J. Comput. Phys. 227, 2008), in
// the form of McCorquodale and Colella (Commun. Appl. Math. Comput. Sci. 6,
// 2011), C = 1.25: the right edge value of the limited parabola of the
// upwind cell (offsets -2..2, uniform cells).
template <class Num>
KOKKOS_INLINE_FUNCTION LimFormT<Num> ppm_face(const Num* v5)
{
    const Num C = Num(1.25);
    LimFormT<Num> v[5];
    for (int j = -2; j <= 2; ++j) v[j + 2] = lf_cell(v5, j);
    auto V = [&](int j) -> const LimFormT<Num>& { return v[j + 2]; };
    auto curv = [](const LimFormT<Num>& a, const LimFormT<Num>& b, const LimFormT<Num>& c) {
        return lf_comb(1, lf_comb(1, a, -2, b), 1, c);
    };
    // sign * min(|x_i|) if all x_i share a sign, else zero (with x_i the
    // argument chosen: its sign is the common one).
    auto lim2 = [&](const LimFormT<Num>* x, const Num* c, int m) {
        if constexpr (lowering_v<Num>) {
            // The minmod of the scaled arguments (c > 0 keeps their signs
            // and order of magnitudes).
            LimFormT<Num> y[4];
            for (int i = 0; i < m; ++i) y[i] = lf_scale(c[i], x[i]);
            return lf_minmod(y, m);
        } else {
            bool pos = true, neg = true;
            int k = 0;
            for (int i = 0; i < m; ++i) {
                pos = pos && x[i].val > 0;
                neg = neg && x[i].val < 0;
                if (c[i] * ad::abs(x[i].val) < c[k] * ad::abs(x[k].val)) k = i;
            }
            return pos || neg ? lf_scale(c[k], x[k]) : LimFormT<Num>{};
        }
    };
    // The interface value between offsets jl and jl + 1, fourth-order
    // interpolation limited where it leaves the range of its neighbours.
    auto iface = [&](int jl) {
        LimFormT<Num> a = lf_comb(Num(7) / 12, lf_comb(1, V(jl), 1, V(jl + 1)), Num(-1) / 12,
                            lf_comb(1, V(jl - 1), 1, V(jl + 2)));
        if constexpr (lowering_v<Num>) {
            const LimFormT<Num> x[3] = {lf_scale(3, curv(V(jl), a, V(jl + 1))), curv(V(jl - 1), V(jl), V(jl + 1)),
                                        curv(V(jl), V(jl + 1), V(jl + 2))};
            const Num c[3] = {1, C, C};
            const LimFormT<Num> alt = lf_comb(Num(0.5), lf_comb(1, V(jl), 1, V(jl + 1)), Num(-1) / 6, lim2(x, c, 3));
            return lf_select((a.val - V(jl).val) * (V(jl + 1).val - a.val), a, alt);
        } else {
            if ((a.val - V(jl).val) * (V(jl + 1).val - a.val) < 0) {
                const LimFormT<Num> x[3] = {lf_scale(3, curv(V(jl), a, V(jl + 1))), curv(V(jl - 1), V(jl), V(jl + 1)),
                                      curv(V(jl), V(jl + 1), V(jl + 2))};
                const Num c[3] = {1, C, C};
                a = lf_comb(Num(0.5), lf_comb(1, V(jl), 1, V(jl + 1)), Num(-1) / 6, lim2(x, c, 3));
            }
            return a;
        }
    };
    const LimFormT<Num> aL = iface(-1), c0 = V(0);
    LimFormT<Num> aR = iface(0);
    const LimFormT<Num> dR = lf_comb(1, aR, -1, c0), dL = lf_comb(1, aL, -1, c0);
    if constexpr (lowering_v<Num>) {
        const LimFormT<Num> d2a = lf_scale(6, curv(aL, c0, aR));
        const LimFormT<Num> x[4] = {d2a, curv(V(-2), V(-1), c0), curv(V(-1), c0, V(1)), curv(c0, V(1), V(2))};
        const Num c[4] = {1, C, C, C};
        const LimFormT<Num> d2lim = lim2(x, c, 4);
        const Num rho = ad::select(-ad::abs(d2a.val), Num(0), d2lim.val / d2a.val);
        const LimFormT<Num> ext = lf_comb(1, c0, rho, dR);
        const LimFormT<Num> mono = lf_select(ad::abs(dR.val) - 2 * ad::abs(dL.val), lf_comb(1, c0, -2, dL), aR);
        return lf_select(dR.val * dL.val, ext, lf_select(-((V(1).val - c0.val) * (c0.val - V(-1).val)), ext, mono));
    } else {
        if (dR.val * dL.val >= 0 || (V(1).val - c0.val) * (c0.val - V(-1).val) <= 0) {
            // A local extremum: scale the parabola's deviation by D2lim / D2a.
            const LimFormT<Num> d2a = lf_scale(6, curv(aL, c0, aR));
            const LimFormT<Num> x[4] = {d2a, curv(V(-2), V(-1), c0), curv(V(-1), c0, V(1)), curv(c0, V(1), V(2))};
            const Num c[4] = {1, C, C, C};
            const LimFormT<Num> d2lim = lim2(x, c, 4);
            const Num rho = d2a.val != 0 ? d2lim.val / d2a.val : Num(0);
            return lf_comb(1, c0, rho, dR);
        }
        // Monotone: keep the parabola monotone in the cell.
        if (ad::abs(dR.val) >= 2 * ad::abs(dL.val)) aR = lf_comb(1, c0, -2, dL);
        return aR;
    }
}

// ReconMP5 and ReconPPM: on uniform cells with -2..2 usable, the MP5 value
// (the fifth-order linear value with the MP clip) or the PPM edge value;
// elsewhere (walls, irregular cells) the TVD value with the MC limiter.
template <class Num>
KOKKOS_INLINE_FUNCTION bool recon_side_mp_ppm(const IxGrid& g, const IxCellT<Num>& cell, bool right, Num* lam)
{
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    bool full = !cell.irregular;
    for (int j = -2; j <= 2 && full; ++j) full = ok(j);
    if (!full) return false;
    Num v5[5];
    for (int j = -2; j <= 2; ++j) v5[j + 2] = cell.v[S(j)];
    if (g.kind == ReconPPM) {
        lf_store(ppm_face(v5), right, lam);
        return true;
    }
    LimFormT<Num> f;
    const Num c[5] = {Num(2) / 60, Num(-13) / 60, Num(47) / 60, Num(27) / 60, Num(-3) / 60};
    for (int q = 0; q < 5; ++q) {
        f.w[q] = c[q];
        f.val += c[q] * v5[q];
    }
    bool clipped;
    lf_store(mp_limit(f, v5, g.mp_alpha, clipped), right, lam);
    return true;
}

// The MP clip of Balsara and Shu (J. Comput. Phys. 160, 2000) after a family
// reconstruction lam (IxGrid::mp), on uniform cells with -2..2 usable: lam is
// kept where its face value lies in the monotonicity-preserving interval,
// else replaced by the clipped value.
template <class Num>
KOKKOS_INLINE_FUNCTION void mp_clip(const IxGrid& g, const IxCellT<Num>& cell, bool right, Num* lam)
{
    const unsigned valid = cell.valid, ext = cell.ext;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    if (cell.irregular) return;
    for (int j = -2; j <= 2; ++j)
        if (!ok(j)) return;
    Num v5[5];
    for (int j = -2; j <= 2; ++j) v5[j + 2] = cell.v[S(j)];
    // The family's value (it may read cells beyond -2..2); kept unless clipped.
    LimFormT<Num> f;
    for (int m = 0; m < ix_slots; ++m) f.val += lam[m] * cell.v[m];
    if constexpr (lowering_v<Num>) {
        // lam where f lies in the interval or between f_min and f_max, else
        // the weights of the bound it passes.
        const MpBoundsT<Num> B = mp_bounds(v5, g.mp_alpha);
        const LNum keep = -((f.val - B.v0.val) * (f.val - B.f_mp.val));
        Num lo[ix_slots], hi[ix_slots];
        lf_store(B.f_min, right, lo);
        lf_store(B.f_max, right, hi);
        for (int m = 0; m < ix_slots; ++m)
            lam[m] = ad::select(keep, lam[m],
                                ad::select(f.val - B.f_min.val, ad::select(B.f_max.val - f.val, lam[m], hi[m]), lo[m]));
    } else {
        bool clipped;
        const LimFormT<Num> h = mp_limit(f, v5, g.mp_alpha, clipped);
        if (clipped) lf_store(h, right, lam);
    }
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
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_ao(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right, Num* lam)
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
    Num v[5];
    for (int q = 0; q < 5; ++q) v[q] = cell.v[S(q - 2)];
    auto quad = [&](int k) {
        Num b = 0;
        for (int q = 0; q < 5; ++q) {
            Num row = 0;
            for (int q2 = 0; q2 < 5; ++q2) row += T.B[k][q][q2] * v[q2];
            b += v[q] * row;
        }
        return b;
    };
    const int K = T.nk;
    Num beta[ao_max_k] = {}, a[ao_max_k] = {}, W[ao_max_k] = {}, sum = 0;
    for (int k = 0; k < K; ++k) beta[k] = quad(k);
    Num tau = 0;
    if (g.ao == AoWenoAO) {
        for (int k = 1; k < K; ++k) tau += ad::abs(beta[0] - beta[k]);
        tau /= Num(K - 1);
    } else { // AoCWenoZ
        tau = ad::abs(beta[1] - beta[3]);
    }
    for (int k = 0; k < K; ++k) {
        const Num q = tau / (beta[k] + eps);
        Num f;
        if (g.ao == AoWenoAO) f = q * q;
        else f = g.z_power == Real(2) ? q * q : ad::pow(q, Real(g.z_power));
        a[k] = Num(T.gam[k]) * (Num(1) + f);
        sum += a[k];
    }
    const Num w0 = a[0] / sum;
    W[0] = w0 / Num(T.gam[0]);
    for (int k = 1; k < K; ++k) W[k] = a[k] / sum - w0 * Num(T.gam[k]) / Num(T.gam[0]);
    for (int k = 0; k < K; ++k)
        for (int q = 0; q < 5; ++q) lam[S(q - 2)] += W[k] * T.c[k][q];
}

template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_presets(int kind, Num eps, const IxCellT<Num>& cell, bool right, Num* lam);

template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_values(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right,
                                              Num* lam, const IxCellT<Num>* clip_cell = nullptr)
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
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_presets(int kind, Num eps, const IxCellT<Num>& cell, bool right, Num* lam)
{
    const Num* v = cell.v;
    const unsigned valid = cell.valid, ext = cell.ext;
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    // Slot of the cell at offset j from the upwind cell, counted downwind.
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    auto ok = [&](int j) { return ((valid >> S(j)) & 1u) != 0 || (j <= 0 && ((ext >> S(j)) & 1u) != 0); };
    if (kind == ReconWeno5 && ok(-2) && ok(-1) && ok(0)) {
        // Jiang and Shu (1996), over the substencils that are usable.
        const bool use1 = ok(1), use2 = use1 && ok(2);
        const Num a = v[S(-2)], b = v[S(-1)], c = v[S(0)];
        const Num d = use1 ? v[S(1)] : Num(0), e = use2 ? v[S(2)] : Num(0);
        const Num b0 = Num(13) / 12 * (a - 2 * b + c) * (a - 2 * b + c) + Num(0.25) * (a - 4 * b + 3 * c) * (a - 4 * b + 3 * c);
        const Num b1 = Num(13) / 12 * (b - 2 * c + d) * (b - 2 * c + d) + Num(0.25) * (b - d) * (b - d);
        const Num b2 = Num(13) / 12 * (c - 2 * d + e) * (c - 2 * d + e) + Num(0.25) * (3 * c - 4 * d + e) * (3 * c - 4 * d + e);
        const Num a0 = Num(0.1) / ((eps + b0) * (eps + b0));
        const Num a1 = use1 ? Num(0.6) / ((eps + b1) * (eps + b1)) : Num(0);
        const Num a2 = use2 ? Num(0.3) / ((eps + b2) * (eps + b2)) : Num(0);
        const Num s = a0 + a1 + a2;
        const Num w0 = a0 / s, w1 = a1 / s, w2 = a2 / s;
        lam[S(-2)] = w0 * Num(2) / 6;
        lam[S(-1)] = w0 * Num(-7) / 6 + w1 * Num(-1) / 6;
        lam[S(0)] = w0 * Num(11) / 6 + w1 * Num(5) / 6 + w2 * Num(2) / 6;
        if (use1) lam[S(1)] = w1 * Num(2) / 6 + w2 * Num(5) / 6;
        if (use2) lam[S(2)] = w2 * Num(-1) / 6;
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0) && ok(1)) {
        const Num b = v[S(-1)], c = v[S(0)], d = v[S(1)];
        const Num b0 = (c - b) * (c - b);
        const Num b1 = (d - c) * (d - c);
        const Num a0 = (Num(1) / 3) / ((eps + b0) * (eps + b0));
        const Num a1 = (Num(2) / 3) / ((eps + b1) * (eps + b1));
        const Num w0 = a0 / (a0 + a1), w1 = a1 / (a0 + a1);
        lam[S(-1)] = -w0 / 2;
        lam[S(0)] = Num(1.5) * w0 + w1 / 2;
        lam[S(1)] = w1 / 2;
        return;
    }
    if (kind >= ReconWeno3 && ok(-1) && ok(0)) {
        lam[S(-1)] = Num(-0.5);
        lam[S(0)] = Num(1.5);
        return;
    }
    lam[S(0)] = 1;
}

// The ratio |T + b|_ref / |T + b|_phys of the reference and the physical
// measures of the cell behind alpha's local index `idx` (IndicatorSpace::Physical).
KOKKOS_INLINE_FUNCTION Scalar indicator_ratio(const IxGrid& g, int idx) { return g.ind[idx]; }

// Whether the indicators of the cell read physical densities.
template <class Num>
KOKKOS_INLINE_FUNCTION bool physical_indicators(const IxGrid& g, const IxCellT<Num>& cell)
{
    if constexpr (std::is_same_v<Num, LNum>) return cell.physical;
    else return g.ind != nullptr;
}

// The densities of `cell` as physical densities (reference density times
// indicator_ratio()): slots without a local index (exterior data) take the
// ratio of the nearest slot toward the face that has one.
template <class Num>
KOKKOS_INLINE_FUNCTION void indicator_cell(const IxGrid& g, const IxCellT<Num>& cell, IxCellT<Num>& out)
{
    out = cell;
    using Ratio = std::conditional_t<std::is_same_v<Num, LNum>, Num, Scalar>;
    Ratio r[ix_slots];
    bool has[ix_slots];
    for (int m = 0; m < ix_slots; ++m) {
        has[m] = cell.aidx[m] >= 0;
        r[m] = Ratio(1);
        if (!has[m]) continue;
        if constexpr (std::is_same_v<Num, LNum>) r[m] = cell.ratio[m];
        else r[m] = indicator_ratio(g, cell.aidx[m]);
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
template <class Num>
KOKKOS_INLINE_FUNCTION Num indicator_floor(Num eps, Num scale)
{
    const Num r = Num(1e-10) * scale;
    return eps + r * r;
}

// The reconstruction weights of one side (recon_side_values()). With
// IndicatorSpace::Physical (g.ind set) the nonlinear weights and cutoffs
// (WENO, TENO, adaptive order) are those of the physical densities, applied
// to the reference densities of `cell`; limiter decisions (TVD slopes,
// MP5, PPM and the MP clip) always read the reference densities.
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side_base(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right, Num* lam)
{
    if (!physical_indicators(g, cell) || g.kind == ReconUpwind || g.kind == ReconLimited || g.kind == ReconMP5 || g.kind == ReconPPM) {
        recon_side_values(g, eps, cell, right, lam);
        return;
    }
    IxCellT<Num> ic;
    indicator_cell(g, cell, ic);
    Num scale = 0;
    for (int m = 0; m < ix_slots; ++m) scale = ad::max(scale, ad::abs(ic.v[m]));
    // The weights are invariant under a constant shift of the densities;
    // shifting by the density next to the face keeps the indicators that are
    // quadratic forms in the values (the tables of the general WENO, TENO and
    // adaptive-order rules) free of the cancellation of O(scale^2) terms, so
    // constant physical densities give indicators of rounding noise squared.
    const Num c = ic.v[right ? ix_right : ix_left];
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
template <class Num>
KOKKOS_INLINE_FUNCTION void thinc_side(Real beta, const IxCellT<Num>& cell, bool right, Num* lam)
{
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    const Num vm = cell.v[S(-1)], v0 = cell.v[S(0)], vp = cell.v[S(1)];
    if constexpr (lowering_v<Num>) {
        const Scalar tb = Kokkos::tanh(Scalar(beta));
        auto ratio = [&](const Num& qmin, const Num& dq, Scalar th) {
            const Num C = (v0 - qmin) / dq;
            const Num B = ad::exp(th * Scalar(beta) * (Scalar(2) * C - Scalar(1)));
            const Num A = (B / Kokkos::cosh(Scalar(beta)) - Scalar(1)) / tb;
            return Scalar(0.5) * (Scalar(1) + th * (tb + A) / (Scalar(1) + A * tb));
        };
        // Not strictly monotone: the upwind cell; else by the direction of growth.
        const Num flat = -((vp - v0) * (v0 - vm));
        const Num r_up = ratio(vm, vp - vm, Scalar(1)), r_dn = ratio(vp, vm - vp, Scalar(-1));
        lam[S(0)] = ad::select(flat, Num(1), Num(0));
        lam[S(-1)] = ad::select(flat, Num(0), ad::select(vm - vp, r_dn, Scalar(1) - r_up));
        lam[S(1)] = ad::select(flat, Num(0), ad::select(vm - vp, Scalar(1) - r_dn, r_up));
        return;
    }
    if (!(ad::value(vp - v0) * ad::value(v0 - vm) > 0)) {
        lam[S(0)] = 1;
        return;
    }
    const bool up = ad::value(vp) > ad::value(vm);
    const Num qmin = up ? vm : vp, dq = up ? vp - vm : vm - vp;
    const Scalar th = up ? Scalar(1) : Scalar(-1);
    const Num C = (v0 - qmin) / dq;
    const Scalar tb = Kokkos::tanh(Scalar(beta));
    const Num B = ad::exp(th * Scalar(beta) * (Scalar(2) * C - Scalar(1)));
    const Num A = (B / Kokkos::cosh(Scalar(beta)) - Scalar(1)) / tb;
    const Num r = Scalar(0.5) * (Scalar(1) + th * (tb + A) / (Scalar(1) + A * tb));
    lam[S(up ? -1 : 1)] = Scalar(1) - r;
    lam[S(up ? 1 : -1)] = r;
}

template <class Num>
KOKKOS_INLINE_FUNCTION Num lam_value(const Num* lam, const IxCellT<Num>& cell)
{
    Num s = 0;
    for (int m = 0; m < ix_slots; ++m) s += lam[m] * cell.v[m];
    return s;
}

// The pencil of the face one cell upwind of the face of `cell` (towards
// lower slots for the reconstruction from the left, higher from the right):
// densities, local indices and the valid and exterior bits move by one slot (uniform cells
// only, which is where the BVD selection runs).
template <class Num>
KOKKOS_INLINE_FUNCTION IxCellT<Num> shifted_upwind(const IxCellT<Num>& cell, bool right)
{
    IxCellT<Num> s = cell;
    const unsigned mask = (1u << ix_slots) - 1u;
    if (!right) {
        for (int m = ix_slots - 1; m > 0; --m) s.v[m] = cell.v[m - 1];
        s.v[0] = 0;
        s.aidx[0] = -1;
        for (int m = ix_slots - 1; m > 0; --m) s.aidx[m] = cell.aidx[m - 1];
        s.valid = (cell.valid << 1) & mask;
        s.ext = (cell.ext << 1) & mask;
    } else {
        for (int m = 0; m < ix_slots - 1; ++m) s.v[m] = cell.v[m + 1];
        s.v[ix_slots - 1] = 0;
        s.aidx[ix_slots - 1] = -1;
        for (int m = 0; m < ix_slots - 1; ++m) s.aidx[m] = cell.aidx[m + 1];
        s.valid = cell.valid >> 1;
        s.ext = cell.ext >> 1;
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
template <class Num>
KOKKOS_INLINE_FUNCTION void bvd_select(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right, Num* lam)
{
    if (cell.irregular) return;
    auto S = [right](int j) { return right ? ix_right - j : ix_left + j; };
    for (int j = -3; j <= 3; ++j)
        if (!((cell.valid >> S(j)) & 1u)) return;
    Num w_r[ix_slots], t_l[ix_slots], t_r[ix_slots], u_l[ix_slots], u_r[ix_slots], s_l[ix_slots], s_r[ix_slots];
    // The face of the cell downwind: q^L from the cell, q^R from its downwind neighbour.
    recon_side_base(g, eps, cell, !right, w_r);
    thinc_side(g.thinc_beta, cell, right, t_l);
    thinc_side(g.thinc_beta, cell, !right, t_r);
    // The face upwind: q^L from the upwind neighbour, q^R from the cell.
    const IxCellT<Num> sh = shifted_upwind(cell, right);
    recon_side_base(g, eps, sh, right, u_l);
    recon_side_base(g, eps, sh, !right, u_r);
    thinc_side(g.thinc_beta, sh, right, s_l);
    thinc_side(g.thinc_beta, sh, !right, s_r);
    if constexpr (lowering_v<Num>) {
        const Num tbv_w = ad::abs(lam_value(lam, cell) - lam_value(w_r, cell)) + ad::abs(lam_value(u_l, sh) - lam_value(u_r, sh));
        const Num tbv_t = ad::abs(lam_value(t_l, cell) - lam_value(t_r, cell)) + ad::abs(lam_value(s_l, sh) - lam_value(s_r, sh));
        for (int m = 0; m < ix_slots; ++m) lam[m] = ad::select(tbv_t - tbv_w, lam[m], t_l[m]);
        return;
    }
    // The selection compares values: with dual numbers the derivative of the selected branch.
    const Scalar tbv_w = Kokkos::abs(ad::value(lam_value(lam, cell) - lam_value(w_r, cell))) +
                         Kokkos::abs(ad::value(lam_value(u_l, sh) - lam_value(u_r, sh)));
    const Scalar tbv_t = Kokkos::abs(ad::value(lam_value(t_l, cell) - lam_value(t_r, cell))) +
                         Kokkos::abs(ad::value(lam_value(s_l, sh) - lam_value(s_r, sh)));
    if (tbv_t < tbv_w)
        for (int m = 0; m < ix_slots; ++m) lam[m] = t_l[m];
}

template <class Num>
KOKKOS_INLINE_FUNCTION void recon_side(const IxGrid& g, Num eps, const IxCellT<Num>& cell, bool right, Num* lam)
{
    recon_side_base(g, eps, cell, right, lam);
    if (g.bvd) bvd_select(g, eps, cell, right, lam);
}

// Weight theta(u) of the reconstruction from the left (u > 0) in the upwind
// switch: the step 1(u > 0) for UpwindSign (theta(0) = 1, the left cell),
// (1 + tanh(u / delta)) / 2 for UpwindTanh and (1 + u / sqrt(u^2 + delta^2)) / 2
// for UpwindAlgebraic.
KOKKOS_INLINE_FUNCTION Scalar upwind_weight(int sw, Real delta, Scalar u)
{
    if (sw == UpwindTanh) return Scalar(0.5) * (Scalar(1) + Kokkos::tanh(u / delta));
    if (sw == UpwindAlgebraic) return Scalar(0.5) * (Scalar(1) + u / Kokkos::sqrt(u * u + delta * delta));
    return u < 0 ? Scalar(0) : Scalar(1);
}

// theta'(u) of upwind_weight(): zero for UpwindSign (away from u = 0).
KOKKOS_INLINE_FUNCTION Scalar upwind_slope(int sw, Real delta, Scalar u)
{
    if (sw == UpwindTanh) {
        const Scalar t = Kokkos::tanh(u / delta);
        return Scalar(0.5) * (Scalar(1) - t * t) / delta;
    }
    if (sw == UpwindAlgebraic) {
        const Scalar r = u * u + delta * delta;
        return Scalar(0.5) * delta * delta / (r * Kokkos::sqrt(r));
    }
    return 0;
}

// theta''(u) of upwind_weight(): zero for UpwindSign (away from u = 0).
KOKKOS_INLINE_FUNCTION Scalar upwind_curvature(int sw, Real delta, Scalar u)
{
    if (sw == UpwindTanh) {
        const Scalar t = Kokkos::tanh(u / delta);
        return -t * (Scalar(1) - t * t) / (delta * delta);
    }
    if (sw == UpwindAlgebraic) {
        const Scalar r = u * u + delta * delta;
        return Scalar(-1.5) * delta * delta * u / (r * r * Kokkos::sqrt(r));
    }
    return 0;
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
template <class Num>
KOKKOS_INLINE_FUNCTION bool recon_centered_high(const IxGrid& g, const IxCellMeta& cell, Num* lam)
{
    for (int o = g.order; o >= 4; o -= 2) {
        const int r = o / 2;
        bool full = true;
        for (int m = ix_left - (r - 1); m <= ix_right + (r - 1); ++m) full = full && ((cell.valid >> m) & 1u);
        if (!full) continue;
        if (cell.irregular && cell.tab >= 0) {
            const RtEntry& E = g.rt[cell.tab];
            if (o == 6 && E.c6ok) {
                for (int q = 0; q < 6; ++q) lam[ix_left - 2 + q] = Num(E.cw6[q]);
                return true;
            }
            if (o == 4 && E.c4ok) {
                for (int q = 0; q < 4; ++q) lam[ix_left - 1 + q] = Num(E.cw4[q]);
                return true;
            }
            continue;
        }
        if (o == 6) {
            const Scalar w6[6] = {1, -8, 37, 37, -8, 1};
            for (int q = 0; q < 6; ++q) lam[ix_left - 2 + q] = Num(w6[q] / Scalar(60));
        } else {
            const Scalar w4[4] = {-1, 7, 7, -1};
            for (int q = 0; q < 4; ++q) lam[ix_left - 1 + q] = Num(w4[q] / Scalar(12));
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
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_centered(const IxGrid& g, const IxCellMeta& cell, Num* lam)
{
    for (int m = 0; m < ix_slots; ++m) lam[m] = 0;
    if (g.order >= 4 && recon_centered_high(g, cell, lam)) return;
    lam[ix_left] = lam[ix_right] = Num(0.5);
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

// The WENO epsilon along b (eps here) is IxGrid::eps times the mean over the
// domain of the squared difference of neighbouring densities along b, for
// each fiber component on its own (so the components of a trivial bundle
// are reconstructed independently). It is of order h^2 for smooth data,
// which keeps WENO3 at third order near critical points, much smaller than
// the jump squared at a discontinuity, and unchanged when alpha is scaled
// or shifted.
template <class Num>
KOKKOS_INLINE_FUNCTION void recon(const IxGrid& g, Num eps, const IxCellT<Num>& cell, Scalar u, Num* lam)
{
    if (g.kind == ReconCentered) {
        recon_centered(g, cell, lam);
        return;
    }
    const Scalar th = upwind_weight(g.upwind_switch, g.switch_width, u);
    if (th == Scalar(1) || th == Scalar(0)) {
        recon_side(g, eps, cell, th == Scalar(0), lam);
        return;
    }
    Num lr[ix_slots];
    recon_side(g, eps, cell, false, lam);
    recon_side(g, eps, cell, true, lr);
    for (int m = 0; m < ix_slots; ++m) lam[m] = th * lam[m] + (Num(1) - th) * lr[m];
}

// The derivative of the face density sum_m lam_m(v) v_m of recon() with
// respect to the densities v of the slots (IxGrid::derivative), written as
// weights: lam plus the derivative of the weights applied to v, by
// forward-mode differentiation of the reconstruction (Dual). The epsilon is
// held fixed (its domain-mean scale is not differentiated). For the
// piecewise-smooth rules (sharp TENO cutoff, limiters, MP clip) it is the
// derivative of the branch the values select.
KOKKOS_INLINE_FUNCTION void recon_derivative(const IxGrid& g, Scalar eps, const IxCell& cell, Scalar u, Scalar* grad)
{
    using D = Dual<ix_slots>;
    IxCellT<D> dc;
    static_cast<IxCellMeta&>(dc) = cell;
    for (int m = 0; m < ix_slots; ++m) dc.v[m] = D::input(cell.v[m], m);
    D lam[ix_slots];
    recon(g, D(eps), dc, u, lam);
    D f(0);
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * dc.v[m];
    for (int m = 0; m < ix_slots; ++m) grad[m] = f.d[m];
}

// The derivative of the weights lam(v) of recon() in the densities v of the
// slots (IxGrid::derivative 2 and 3), by forward-mode differentiation as in
// recon_derivative(): with mode 2 contracted with the densities w,
// out_k = sum_m dlam_m/dv_k w_m; with mode 3 applied to them,
// out_m = sum_k dlam_m/dv_k w_k. The epsilon is held fixed; for the
// piecewise-smooth rules it is the derivative of the branch the values select.
KOKKOS_INLINE_FUNCTION void recon_weight_derivative(const IxGrid& g, Scalar eps, const IxCell& cell, Scalar u,
                                                    const Scalar* w, int mode, Scalar* out)
{
    using D = Dual<ix_slots>;
    IxCellT<D> dc;
    static_cast<IxCellMeta&>(dc) = cell;
    for (int m = 0; m < ix_slots; ++m) dc.v[m] = D::input(cell.v[m], m);
    D lam[ix_slots];
    recon(g, D(eps), dc, u, lam);
    for (int m = 0; m < ix_slots; ++m) out[m] = 0;
    for (int m = 0; m < ix_slots; ++m)
        for (int k = 0; k < ix_slots; ++k) {
            if (mode == 2) out[k] += lam[m].d[k] * w[m];
            else out[m] += lam[m].d[k] * w[k];
        }
}

// The second derivative of the weights lam(v) of recon() in the densities v
// of the slots along the direction o (IxGrid::derivative 4 and 5), by
// forward-mode differentiation over forward-mode differentiation (Dual2: the
// inner part carries the derivative along o): with mode 4 contracted with
// the densities w, out_k = sum_{m,j} d2lam_m/dv_k dv_j o_j w_m; with mode 5
// applied to them, out_m = sum_{k,j} d2lam_m/dv_k dv_j o_j w_k. The epsilon
// is held fixed; for the piecewise-smooth rules it is the second derivative
// of the branch the values select.
KOKKOS_INLINE_FUNCTION void recon_weight_second_derivative(const IxGrid& g, Scalar eps, const IxCell& cell, Scalar u,
                                                           const Scalar* o, const Scalar* w, int mode, Scalar* out)
{
    using D = Dual2<ix_slots>;
    IxCellT<D> dc;
    static_cast<IxCellMeta&>(dc) = cell;
    for (int m = 0; m < ix_slots; ++m) {
        Dual<1> x(cell.v[m]);
        x.d[0] = o[m];
        dc.v[m] = D::input(x, m);
    }
    D lam[ix_slots];
    recon(g, D(eps), dc, u, lam);
    for (int m = 0; m < ix_slots; ++m) out[m] = 0;
    for (int m = 0; m < ix_slots; ++m)
        for (int k = 0; k < ix_slots; ++k) {
            if (mode == 4) out[k] += lam[m].d[k].d[0] * w[m];
            else out[m] += lam[m].d[k].d[0] * w[k];
        }
}

// The second derivative of the face density sum_m lam_m(v) v_m of recon()
// in the densities v of the slots along the direction o (IxGrid::derivative
// 6), written as weights: out_k = d/dv_k (D_o (lam(v) . v)), the Hessian of
// the face density applied to o, by forward-mode differentiation over
// forward-mode differentiation as in recon_weight_second_derivative(). The
// densities v include the exterior values (data), as in recon_derivative().
KOKKOS_INLINE_FUNCTION void recon_hessian(const IxGrid& g, Scalar eps, const IxCell& cell, Scalar u, const Scalar* o,
                                          Scalar* out)
{
    using D = Dual2<ix_slots>;
    IxCellT<D> dc;
    static_cast<IxCellMeta&>(dc) = cell;
    for (int m = 0; m < ix_slots; ++m) {
        Dual<1> x(cell.v[m]);
        x.d[0] = o[m];
        dc.v[m] = D::input(x, m);
    }
    D lam[ix_slots];
    recon(g, D(eps), dc, u, lam);
    D f(0);
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * dc.v[m];
    for (int m = 0; m < ix_slots; ++m) out[m] = f.d[m].d[0];
}

KOKKOS_INLINE_FUNCTION Scalar dot6(const Scalar* a, const Scalar* b)
{
    Scalar s = 0;
    for (int m = 0; m < ix_slots; ++m) s += a[m] * b[m];
    return s;
}

// True if the limiter (FaceBound, MixingRatio) runs for the reconstruction
// of g: the upwind-biased ones; with a reference state the upwind one too
// (its face value r_f + w_u of the total need not lie in the bounds).
KOKKOS_INLINE_FUNCTION bool limit_kind(const IxGrid& g)
{
    return g.kind >= ReconWeno3 || (g.refkind != RefNone && g.kind == ReconUpwind);
}

// Blends the weights lam of a face value with the upwind slot `up` so that
// 0 <= face value <= kappa v[up] (FaceBound::Positive): the largest theta in
// [0, 1] of up + theta (lam - up). A nonpositive upwind density gives the
// upwind value itself.
template <class Num>
KOKKOS_INLINE_FUNCTION Num positive_theta(Real kappa, const Num* v, int up, const Num* lam)
{
    const Num a = v[up];
    Num f(0);
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
    if constexpr (lowering_v<Num>) {
        const Num above = ad::select(Num(Scalar(kappa)) * a - f, Num(1),
                                     (Num(Scalar(kappa)) - Num(1)) * a / (f - a));
        return ad::select(-a, Num(0), ad::select(f, above, a / (a - f)));
    } else {
        if (!(a > Num(0))) return Num(0);
        if (f < Num(0)) return a / (a - f);
        if (f > Num(Scalar(kappa)) * a) return (Num(Scalar(kappa)) - Num(1)) * a / (f - a);
        return Num(1);
    }
}

// lam <- up + theta (lam - up).
template <class Num>
KOKKOS_INLINE_FUNCTION void blend_upwind(const Num& th, int up, Num* lam)
{
    if constexpr (lowering_v<Num>) {
        for (int m = 0; m < ix_slots; ++m) {
            Num b = lam[m] * th;
            if (m == up) b += Num(1) - th;
            lam[m] = ad::select(th - Num(1), lam[m], b);
        }
    } else {
        if (th >= Num(1)) return;
        for (int m = 0; m < ix_slots; ++m) lam[m] *= th;
        lam[up] += Num(1) - th;
    }
}

template <class Num>
KOKKOS_INLINE_FUNCTION void bound_positive(Real kappa, const Num* v, int up, Num* lam)
{
    blend_upwind(positive_theta(kappa, v, up, lam), up, lam);
}

// The cells off the pencil that the bounds of a ratio read (NeighboursStar and NeighboursBlock): of the
// neighbours of the cells at ix_left and ix_right that lie off the pencil, those with the smallest and with the
// largest ratio (near_ratios()). A bound is a minimum or a maximum, so these four cells carry both its value and
// the derivative of the active branch. Entry 2 s + e belongs to the cell at ix_left + s, with the smallest
// ratio for e = 0 and the largest for e = 1.
inline constexpr int ix_near = 4;
struct IxNearMeta {
    int n = 0;                                  // ix_near, or 0 without such cells (NeighboursAxis)
    bool on[ix_near] = {};                      // false: the cell has no usable neighbour off the pencil
    int aidx[ix_near] = {}, cidx[ix_near] = {}; // local indices of the cells in alpha and the carrier (-1: data)
    Scalar ainv[ix_near] = {}, cinv[ix_near] = {};
    Scalar sref[ix_near] = {};                  // the reference's ratios there (zero without a ratio reference)
};
template <class Num>
struct IxNearT : IxNearMeta {
    Num a[ix_near] = {}, c[ix_near] = {};       // the densities of alpha and of the carrier there
};
using IxNear = IxNearT<Scalar>;

// Bounds [lo, hi] of the ratio in the cell at slot j (ix_left or ix_right) of a ratio
// cell r (usable slots: valid or exterior data), for the RatioKind of g, over the cell, its neighbours on the
// pencil and those off it (near).
// A cell that is not usable (beyond an outflow boundary) gets no bounds.
template <class Num>
KOKKOS_INLINE_FUNCTION void ratio_bounds(const IxGrid& g, const IxCellT<Num>& r, const IxNearT<Num>& near, int j,
                                         Num& lo, Num& hi)
{
    constexpr Real big = 1e300;
    auto usable = [&](int m) { return m >= 0 && m < ix_slots && (((r.valid | r.ext) >> m) & 1u) != 0; };
    if (!usable(j)) {
        lo = Num(-big);
        hi = Num(big);
        return;
    }
    if (g.ratio == RatioGlobal) {
        lo = Num(g.ratio_lo);
        hi = Num(g.ratio_hi);
        return;
    }
    Num mn = r.v[j], mx = r.v[j];
    for (int m = j - 1; m <= j + 1; m += 2)
        if (usable(m)) {
            mn = ad::min(mn, r.v[m]);
            mx = ad::max(mx, r.v[m]);
        }
    for (int e = 2 * (j - ix_left); near.n > 0 && e < 2 * (j - ix_left) + 2; ++e)
        if (near.on[e]) {
            const Num sn = near.a[e] / near.c[e] + Num(near.sref[e]);
            mn = ad::min(mn, sn);
            mx = ad::max(mx, sn);
        }
    if (g.ratio == RatioRelaxed) {
        Num dd(0);
        for (int k = j - 1; k <= j + 1; ++k)
            if (usable(k - 1) && usable(k) && usable(k + 1))
                dd = ad::max(dd, ad::abs(r.v[k - 1] - Num(2) * r.v[k] + r.v[k + 1]));
        mn -= Num(g.ratio_relax) * dd;
        mx += Num(g.ratio_relax) * dd;
    }
    lo = ad::max(mn, Num(g.ratio_lo));
    hi = ad::min(mx, Num(g.ratio_hi));
}

// The largest theta in [0, 1] with base + theta (target - base) in [lo, hi],
// for base in [lo, hi]. A base outside [lo, hi] by round-off (a bounded
// face value just past its bound) gives 0 when the target lies further out:
// the unclamped quotient would be negative, and huge when target - base is
// tiny.
template <class Num, class L, class H>
KOKKOS_INLINE_FUNCTION Num clip_theta(const Num& base, const Num& target, const L& lo_, const H& hi_)
{
    const Num lo(lo_), hi(hi_);
    if constexpr (lowering_v<Num>) {
        const Num below = ad::select(target - base, Num(1), ad::max(Num(0), (base - lo) / (base - target)));
        const Num above = ad::select(base - target, Num(1), ad::max(Num(0), (hi - base) / (target - base)));
        return ad::select(target - lo, ad::select(hi - target, Num(1), above), below);
    } else {
        if (target < lo) return target < base ? ad::max(Num(0), (base - lo) / (base - target)) : Num(1);
        if (target > hi) return target > base ? ad::max(Num(0), (hi - base) / (target - base)) : Num(1);
        return Num(1);
    }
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
template <class Num, class S>
KOKKOS_INLINE_FUNCTION void bound_positive_ref(Real kappa, const Num* v, int up, const S& ru, const S& rf, Num* lam,
                                               Num& k)
{
    if constexpr (lowering_v<Num>) {
        // The clamps of a_L and the nonpositive upwind total as selections.
        const Num wu = v[up], au = wu + ru;
        const Num top = Num(Scalar(kappa)) * au;
        const Num aL0 = rf + wu;
        const Num aL = ad::select(aL0, ad::select(top - aL0, aL0, top), Num(0));
        Num f = rf;
        for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
        const Num th = clip_theta(aL, f, Num(0), top);
        const Num kk = ad::select(aL0, ad::select(top - aL0, rf, th * rf + (Num(1) - th) * (Num(Scalar(kappa)) * ru)),
                                  th * rf);
        const Num lup = ad::select(aL0, ad::select(top - aL0, Num(1) - th, (Num(1) - th) * Num(Scalar(kappa))), Num(0));
        for (int m = 0; m < ix_slots; ++m) {
            const Num l = th * lam[m] + (m == up ? lup : Num(0));
            lam[m] = ad::select(-au, Num(m == up ? 1 : 0), l);
        }
        k = ad::select(-au, ru, kk);
        return;
    } else {
    const Num wu = v[up], au = wu + Num(ru);
    if (!(au > Num(0))) {
        for (int m = 0; m < ix_slots; ++m) lam[m] = Num(0);
        lam[up] = Num(1);
        k = Num(ru);
        return;
    }
    const Num top = Num(Scalar(kappa)) * au;
    Num aL = Num(rf) + wu;
    int clamp = 0;
    if (aL < Num(0)) {
        aL = Num(0);
        clamp = 1;
    } else if (aL > top) {
        aL = top;
        clamp = 2;
    }
    Num f(rf);
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * v[m];
    const Num th = clip_theta(aL, f, Num(0), top);
    for (int m = 0; m < ix_slots; ++m) lam[m] *= th;
    k = th * Num(rf);
    if (clamp == 0) {
        lam[up] += Num(1) - th;
        k = Num(rf);
    } else if (clamp == 2) {
        lam[up] += (Num(1) - th) * Num(Scalar(kappa));
        k += (Num(1) - th) * Num(Scalar(kappa) * ru);
    }
    }
}

// True if g transports alpha as a mixing ratio.
KOKKOS_INLINE_FUNCTION bool mixing(const IxGrid& g)
{
    return limit_kind(g) && g.ratio != RatioNone && (g.car || g.car_unit);
}

// The densities of the volume form as the carrier (IxGrid::car_unit), on the slots of the cell of alpha: 1 in
// the cells of the domain. An exterior slot counts where alpha has an exterior value there: a zero one is the
// same as none (an outflow boundary), and leaves the cell out of the ratio bounds. The slots have no index:
// nothing depends on the carrier.
KOKKOS_INLINE_FUNCTION void unit_density(const IxCell& cell, IxCell& rc)
{
    static_cast<IxCellMeta&>(rc) = cell;
    for (int m = 0; m < ix_slots; ++m) {
        rc.aidx[m] = -1;
        rc.ainv[m] = 0;
        const bool in = (cell.valid >> m) & 1u, ex = (cell.ext >> m) & 1u;
        rc.v[m] = in || (ex && cell.v[m] != Scalar(0)) ? Scalar(1) : Scalar(0);
    }
}

// The densities of the carrier of a mixing ratio in the slots of density(), cell those of alpha at the target p.
KOKKOS_INLINE_FUNCTION void carrier_density(const IxGrid& g, const IxDir& d, const int* p, const Scalar* ma,
                                            const IxCell& cell, IxCell& rc)
{
    if (g.car_unit) unit_density(cell, rc);
    else density(g, d, 0, p, g.car, g.care, ma, rc);
}

// The pencils beside the one of a target along b that hold the neighbours off it, as offsets o along the other
// axes: `row` in 0..near_rows() - 1 (2 per axis for the cells that share a face, 3^(n-1) - 1 for those that share
// a vertex).
KOKKOS_INLINE_FUNCTION int near_rows(const IxGrid& g)
{
    if (g.near == NeighboursAxis || g.ratio == RatioNone || g.ratio == RatioGlobal || g.n < 2) return 0;
    return g.n == 2 ? 2 : (g.near == NeighboursStar ? 4 : 8);
}
KOKKOS_INLINE_FUNCTION void near_offset(const IxGrid& g, int b, int row, int* o)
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
KOKKOS_INLINE_FUNCTION int near_reach(const IxGrid& g) { return g.near == NeighboursBlock ? 1 : 0; }

// The densities of a form (exterior values AE, or null) in the slots m0..m1 of the pencil of the target t, which
// lies beside the pencil of a target p of the plan and may lie beyond the boundary along another axis than b:
// its cells are then exterior data, zero without exterior values.
KOKKOS_INLINE_FUNCTION void beside_density(const IxGrid& g, const IxDir& d, int c, const int* t, const Scalar* A,
                                           const Scalar* AE, const Scalar* ma, int m0, int m1, IxCell& cell)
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

// Calls f(row, cell, rc, sref) with the densities of alpha (component c, values A, AE), of the carrier and the
// ratios of a ratio reference (zeros without) in the slots ix_left - near_reach() .. ix_right + near_reach() of
// every pencil beside that of the target p.
template <class F>
KOKKOS_INLINE_FUNCTION void near_pencils(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A,
                                         const Scalar* AE, const Scalar* ma, const F& f)
{
    const int rows = near_rows(g), m0 = ix_left - near_reach(g), m1 = ix_right + near_reach(g);
    for (int row = 0; row < rows; ++row) {
        int o[3];
        near_offset(g, d.b, row, o);
        const int t[3] = {p[0] + o[0], p[1] + o[1], p[2] + o[2]};
        IxCell cell, rc;
        beside_density(g, d, c, t, A, AE, ma, m0, m1, cell);
        if (g.car_unit) unit_density(cell, rc);
        else beside_density(g, d, 0, t, g.car, g.care, ma, m0, m1, rc);
        Scalar sref[ix_slots] = {};
        if (g.refkind == RefRatio) {
            IxCell qa, qc;
            beside_density(g, d, 0, t, g.rref, g.rrefe, ma, m0, m1, qa);
            beside_density(g, d, 0, t, g.rcar, g.rcare, ma, m0, m1, qc);
            for (int m = m0; m <= m1; ++m) sref[m] = qc.v[m] > Scalar(0) ? qa.v[m] / qc.v[m] : Scalar(0);
        }
        f(cell, rc, sref);
    }
}

// The neighbours off the pencil that bound the ratios at the target p (IxNearMeta).
KOKKOS_INLINE_FUNCTION void near_ratios(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A,
                                        const Scalar* AE, const Scalar* ma, IxNear& near)
{
    near = IxNear{};
    if (near_rows(g) == 0) return;
    near.n = ix_near;
    Scalar best[ix_near] = {};
    const int reach = near_reach(g);
    near_pencils(g, d, c, p, A, AE, ma, [&](const IxCell& cell, const IxCell& rc, const Scalar* sref) {
        for (int s = 0; s < 2; ++s)
            for (int m = ix_left + s - reach; m <= ix_left + s + reach; ++m) {
                if (!(((rc.valid | rc.ext) >> m) & 1u) || !(rc.v[m] > Scalar(0))) continue;
                const Scalar r = cell.v[m] / rc.v[m] + sref[m];
                for (int e = 0; e < 2; ++e) {
                    const int k = 2 * s + e;
                    if (near.on[k] && !(e == 0 ? r < best[k] : r > best[k])) continue;
                    near.on[k] = true;
                    best[k] = r;
                    near.a[k] = cell.v[m];
                    near.c[k] = rc.v[m];
                    near.aidx[k] = cell.aidx[m];
                    near.ainv[k] = cell.ainv[m];
                    near.cidx[k] = rc.aidx[m];
                    near.cinv[k] = rc.ainv[m];
                    near.sref[k] = sref[m];
                }
            }
    });
}

// The ratio interval [lo, hi] of a face (MixingRatio): from the ratios of
// the pencil cells of alpha (cell) and its carrier (rc, positive at the
// sign-upwind slot up) along b, and of the neighbours off the pencil (near); slots where the carrier is not
// positive are left out. It contains the upwind ratio. With sref (a ratio reference) the
// densities of cell are those of the deviation and a cell's ratio is
// cell / rc + sref.
template <class Num, class Lo>
KOKKOS_INLINE_FUNCTION void ratio_interval(const IxGrid& g, const IxCellT<Num>& cell, const IxCellT<Num>& rc,
                                           const IxNearT<Num>& near, int up, Lo& lo, Lo& hi,
                                           const Scalar* sref = nullptr)
{
    IxCellT<Num> sc = rc;
    for (int m = 0; m < ix_slots; ++m) {
        if (rc.v[m] > Num(0)) {
            sc.v[m] = cell.v[m] / rc.v[m] + Num(sref ? sref[m] : Scalar(0));
        } else {
            sc.v[m] = Num(0);
            sc.valid &= ~(1u << m);
            sc.ext &= ~(1u << m);
        }
    }
    sc.valid |= 1u << up; // the upwind cell is always read
    const int dn = up == ix_left ? ix_right : ix_left;
    Num lo_d, hi_d, lo_u, hi_u;
    ratio_bounds(g, sc, near, dn, lo_d, hi_d);
    ratio_bounds(g, sc, near, up, lo_u, hi_u);
    const Num su = sc.v[up];
    Num l = ad::max(lo_d, su - Num(g.ratio_c) * (hi_u - su));
    Num h = ad::min(hi_d, su + Num(g.ratio_c) * (su - lo_u));
    lo = ad::min(l, su);
    hi = ad::max(h, su);
}

// The face value of alpha transported as a mixing ratio sigma = alpha / rho
// of the carrier rho (MixingRatio), by sequential limiting: rho_f is the
// carrier's face value (bounded like alpha's would be, by theta_rho toward
// the upwind cell), the target face value a_H of alpha is its own
// reconstruction lam blended toward the upwind cell by the same theta_rho
// (so that alpha = c rho gives a_H = c rho_f), and the ratio a_H / rho_f is
// clipped toward the upwind ratio sigma_up into the ratio interval [lo, hi]:
//
//   a_f = rho_f (sigma_up + theta_s (a_H / rho_f - sigma_up)).
//
// Where nothing is clipped the face value is alpha's own reconstruction,
// at its full order. R.mu holds the weights of the face ratio a_f / rho_f
// over the slots of alpha (densities cell.v); also rho_f, the upwind
// carrier and [lo, hi]. `up` is the sign-upwind slot. A nonpositive
// upwind carrier gives mu = 0: nothing leaves that cell; rho_f = 0 the
// upwind ratio, which the product correction may still carry.
//
// With a ratio reference (RefRatio) the densities cell.v are those of the
// deviation w = alpha - sigma_ref rho, sf is the reference's face ratio
// sigma_ref,f, and the ratio of a cell is sigma = w / rho + sigma_ref (the
// bounds stay bounds of sigma itself). The target ratio is sigma_ref,f +
// a_H(w) / rho_f, and the clip starts from the balanced base beta =
// sigma_ref,f + (sigma_up - sigma_ref,up) where that lies in [lo, hi], from
// sigma_up otherwise. The face ratio is then mu . w + R.ks, with the
// constant ks = sigma_ref,f where the base is beta (so that unclipped the
// ratio is that of the composition) and (1 - theta_s) sigma_ref,up +
// theta_s sigma_ref,f otherwise.
template <class Num>
struct IxRatioT {
    Num mu[ix_slots] = {};
    Num ks = Num(0);
    Num rho_f = Num(0), rho_up = Num(0);
    Num lo = Num(0), hi = Num(0);
    // The clip of the face ratio holds it at hi (1) or lo (-1), or not (0). The face ratio is then that bound
    // itself (see make_plan()).
    int clip = 0;
};
using IxRatio = IxRatioT<Scalar>;

// dot6() for any number type.
template <class Num>
KOKKOS_INLINE_FUNCTION Num dot6n(const Num* a, const Num* b)
{
    Num s(0);
    for (int m = 0; m < ix_slots; ++m) s += a[m] * b[m];
    return s;
}

// mixing_ratio() with the carrier's densities rc given, for any number type (Dual: the derivative of the
// branch the values select, in the densities of alpha and of the carrier).
template <class Num>
KOKKOS_INLINE_FUNCTION void mixing_ratio_cells(const IxGrid& g, const IxDir& d, const int* p, const Scalar* ma,
                                               Scalar u, int up, const IxCellT<Num>& cell, const IxCellT<Num>& rc,
                                               const IxNearT<Num>& near, const Num* lam, Scalar sf,
                                               IxRatioT<Num>& R)
{
    for (int m = 0; m < ix_slots; ++m) R.mu[m] = Num(0);
    R.ks = Num(0);
    R.rho_up = rc.v[up];
    R.rho_f = Num(0);
    R.lo = R.hi = Num(0);
    R.clip = 0;
    if (!(rc.v[up] > Num(0))) return;
    // The volume form's face value is 1: no reconstruction and no face bound.
    Num thr(1);
    if (g.car_unit) {
        R.rho_f = Num(1);
    } else {
        Num lr[ix_slots];
        recon(g, Num(g.eps * g.cscale[d.b] + eps_floor), rc, u, lr);
        if (g.bound == BoundPositive) thr = positive_theta(g.kappa, rc.v, up, lr);
        const Num f0 = dot6n(lr, rc.v);
        blend_upwind(thr, up, lr);
        R.rho_f = dot6n(lr, rc.v);
        // Held at a bound by the carrier's face bound: the bound itself (0 or kappa rho_up), so that round-off
        // in rho_f (which the face ratio divides by) and in its derivatives does not reach the ratio.
        if (thr < Num(1)) R.rho_f = f0 < Num(0) ? Num(0) : Num(Scalar(g.kappa)) * rc.v[up];
    }
    // The reference's ratios (zero without a ratio reference).
    Scalar sref[ix_slots] = {};
    const bool ref = g.refkind == RefRatio;
    if (ref) {
        IxCell qa, qc;
        density(g, d, 0, p, g.rref, g.rrefe, ma, qa);
        density(g, d, 0, p, g.rcar, g.rcare, ma, qc);
        for (int m = 0; m < ix_slots; ++m) sref[m] = qc.v[m] > Scalar(0) ? qa.v[m] / qc.v[m] : Scalar(0);
    } else {
        sf = 0;
    }
    Num lo, hi;
    ratio_interval(g, cell, rc, near, up, lo, hi, sref);
    const Num su = cell.v[up] / rc.v[up] + Num(sref[up]);
    R.lo = lo;
    R.hi = hi;
    if (!(R.rho_f > Num(0))) {
        // No carrier at the face: the upwind ratio, for the product correction.
        R.rho_f = Num(0);
        R.mu[up] = Num(1) / rc.v[up];
        R.ks = Num(sref[up]);
        return;
    }
    Num ls[ix_slots];
    for (int m = 0; m < ix_slots; ++m) ls[m] = lam[m];
    blend_upwind(thr, up, ls);
    const Num beta = Num(sf) + cell.v[up] / rc.v[up];
    const bool balanced = ref && beta >= lo && beta <= hi;
    const Num target = Num(sf) + dot6n(ls, cell.v) / R.rho_f;
    const Num th = clip_theta(balanced ? beta : su, target, lo, hi);
    if (th < Num(1)) R.clip = target > hi ? 1 : -1;
    // a_f = th a_H + (1 - th) rho_f (base): the base's part on w is w_up / rho_up either way.
    for (int m = 0; m < ix_slots; ++m) R.mu[m] = th * ls[m] / R.rho_f;
    R.mu[up] += (Num(1) - th) / rc.v[up];
    R.ks = balanced ? Num(sf) : (Num(1) - th) * Num(sref[up]) + th * Num(sf);
}

KOKKOS_INLINE_FUNCTION void mixing_ratio(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* A,
                                         const Scalar* AE, const Scalar* ma, Scalar u, int up, const IxCell& cell,
                                         const Scalar* lam, Scalar sf, IxRatio& R)
{
    IxCell rc;
    carrier_density(g, d, p, ma, cell, rc);
    IxNear near;
    near_ratios(g, d, c, p, A, AE, ma, near);
    mixing_ratio_cells(g, d, p, ma, u, up, cell, rc, near, lam, sf, R);
}

// The face bound of upwind-biased reconstructions (FaceBound, without a mixing ratio: make_plan() calls
// mixing_ratio() for those), applied to the weights lam of the face value: nothing for the centered and
// upwind reconstructions, which need none (with a reference state the
// upwind one is limited too).
// The face value is lam . cell.v + k; k is zero without a reference state.
// With one, rf is the reference's face value (r_f, or sigma_ref,f of a
// ratio reference) at the face; aup returns the upwind total density
// (FaceBound::Positive without a mixing ratio).
KOKKOS_INLINE_FUNCTION void limit_face(const IxGrid& g, const IxDir& d, int c, const int* p, const Scalar* ma,
                                       Scalar u, const IxCell& cell, Scalar* lam, Scalar rf, Scalar& k, Scalar& aup)
{
    const int up = u < Scalar(0) ? ix_right : ix_left;
    // An offset reference without a limiter (or where none applies) adds its
    // face value: the total is lam . w + r_f.
    k = g.refkind == RefOffset ? rf : Scalar(0);
    aup = cell.v[up];
    if (!limit_kind(g)) return;
    if (g.bound == BoundPositive) {
        if (g.refkind == RefOffset) {
            IxCell rc;
            density(g, d, c, p, g.rref, g.rrefe, ma, rc);
            aup = cell.v[up] + rc.v[up];
            bound_positive_ref(g.kappa, cell.v, up, rc.v[up], rf, lam, k);
        } else {
            bound_positive(g.kappa, cell.v, up, lam);
        }
    }
}

// True if the reconstruction at a face depends on more than the WENO weights
// (a limiter is set): the derivative of a smooth upwind switch is then left out.
KOKKOS_INLINE_FUNCTION bool limited(const IxGrid& g)
{
    return (limit_kind(g) && g.bound != BoundNone) || mixing(g);
}



// True if the face bound (FaceBound::Positive without a mixing ratio) runs at the faces of g.
KOKKOS_INLINE_FUNCTION bool face_bounded(const IxGrid& g)
{
    return limit_kind(g) && g.bound == BoundPositive && !mixing(g);
}

// recon() followed by the face bound of limit_face() (FaceBound::Positive, also with an offset reference:
// ru its density in the upwind cell, rf its face value), as weights lam and a constant k, for any number
// type (Dual: the derivative of the branch the values select).
template <class Num>
KOKKOS_INLINE_FUNCTION void recon_bounded(const IxGrid& g, Scalar eps, const IxCellT<Num>& cell, Scalar u, Scalar ru,
                                          Scalar rf, Num* lam, Num& k)
{
    recon(g, Num(eps), cell, u, lam);
    k = Num(g.refkind == RefOffset ? rf : Scalar(0));
    if (!face_bounded(g)) return;
    const int up = u < Scalar(0) ? ix_right : ix_left;
    if (g.refkind == RefOffset) bound_positive_ref(g.kappa, cell.v, up, ru, rf, lam, k);
    else bound_positive(g.kappa, cell.v, up, lam);
}

// The derivatives of the bounded weights lam(v) and of the face value a(v) = lam . v + k of one target in
// its densities v (recon_bounded()), by forward mode over forward mode with the inner part along z:
// dl[k][m] = dlam_m/dv_k, dlz[m] = dlam_m[z], ddl[k][m] = d/dv_k dlam_m[z], g = grad a, Hz = (Hess a) z,
// gz = g . z.
// Not initialized: target_derivatives() writes every member (make_plan() keeps a few on the stack).
struct IxTargetDer {
    Scalar lam[ix_slots], dlz[ix_slots];
    Scalar dl[ix_slots][ix_slots], ddl[ix_slots][ix_slots];
    Scalar a, gz;
    Scalar g[ix_slots], Hz[ix_slots];
};

KOKKOS_INLINE_FUNCTION void target_derivatives(const IxGrid& g, Scalar eps, const IxCell& cell, Scalar u, Scalar ru,
                                               Scalar rf, const Scalar* z, IxTargetDer& T)
{
    using D = Dual2<ix_slots>;
    IxCellT<D> dc;
    static_cast<IxCellMeta&>(dc) = cell;
    for (int m = 0; m < ix_slots; ++m) {
        Dual<1> x(cell.v[m]);
        x.d[0] = z[m];
        dc.v[m] = D::input(x, m);
    }
    D lam[ix_slots], k;
    recon_bounded(g, eps, dc, u, ru, rf, lam, k);
    D f = k;
    for (int m = 0; m < ix_slots; ++m) f += lam[m] * dc.v[m];
    for (int m = 0; m < ix_slots; ++m) {
        T.lam[m] = lam[m].v.v;
        T.dlz[m] = lam[m].v.d[0];
        for (int q = 0; q < ix_slots; ++q) {
            T.dl[q][m] = lam[m].d[q].v;
            T.ddl[q][m] = lam[m].d[q].d[0];
        }
        T.g[m] = f.d[m].v;
        T.Hz[m] = f.d[m].d[0];
    }
    T.a = f.v.v;
    T.gz = f.v.d[0];
}

// True if the product correction along axis a applies at p: the target and
// both its neighbours along a are full cells.
KOKKOS_INLINE_FUNCTION bool product_axis(const IxGrid& g, const IxGroup& gr, const int* p, int a)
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
KOKKOS_INLINE_FUNCTION Scalar product_term(const IxGrid& g, const IxGroup& gr, const int* p, int a, Scalar x)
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
KOKKOS_INLINE_FUNCTION bool product6_axis(const IxGrid& g, const IxGroup& gr, const int* p, int a)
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
// The weights and coefficients are frozen from the reference velocity:
// XD (with its exterior values XDE) if given, else X (with XE); u_q is that
// of X (with XE unless XD is given; zero if X is null).
inline constexpr int ix_plan_max = 14; // velocity samples (targets: one fewer)
inline constexpr int ix_plan_terms = 9;

inline constexpr int ix_bound_max = 5;                        // targets of a plan with a face bound
inline constexpr int ix_theta_inputs = 2 * ix_bound_max + 1; // a_r, aup, ud_q

struct IxPlan {
    int n = 1;                   // targets in use
    int q[ix_plan_max][3] = {};  // their indices
    IxCell cell[ix_plan_max];
    Scalar lam[ix_plan_max][ix_slots] = {};
    // Constant part of the reconstructed value (face value, or face ratio
    // with a mixing ratio) at each target: nonzero with a reference state
    // only, frozen with the weights. The value is lam . cell.v + k.
    Scalar k[ix_plan_max] = {};
    int nu = 1;                  // velocity samples in use
    // Constant coefficient of each velocity sample: the flux holds sum_q K[q] u_q besides the targets'
    // values (nonzero with a ratio reference only, see make_plan).
    Scalar K[ix_plan_max] = {};
    int uq[ix_plan_max][3] = {}; // their targets
    int uo[ix_plan_max] = {};    // and order indices (see velocity_points)
    Scalar u[ix_plan_max] = {}, ud[ix_plan_max] = {}; // velocity of X and reference velocity
    Scalar C[ix_plan_max][ix_plan_max] = {};          // [velocity sample][target]
    // The face bound's clip of the product correction (FaceBound::Positive without a mixing ratio, with the
    // correction): C = C0 + theta Cc with Cc the correction without theta and
    //   theta = clip_theta(a_0, a_0 + corr / ud_0, 0, kappa max(aup, 0)),  corr = sum_{q,r} ud_q Cc[q][r] a_r,
    // a_r the bounded values of the targets and aup the upwind total density at target 0 (slot up0 of its
    // cell). theta reads the side velocities ud and the densities (bound_theta()). bth false: theta = 1.
    bool bth = false;
    int up0 = 0;
    // a_0 at a bound of the face bound's limiter (to round-off): -1 at 0, 1 at kappa aup. The limiter holds it
    // there in a neighbourhood, so bound_theta() reads the bound itself (round-off in a_0 and its derivatives
    // would otherwise reach theta's derivatives where the clip starts at that bound).
    int clamp0 = 0;
    Scalar th = 1, aup = 0;
    Scalar a[ix_bound_max] = {};
    Scalar Cc[ix_bound_max][ix_bound_max] = {};
    // The weights hold the coefficients of the velocity samples already (derivative modes 1, 4 and 6 with a
    // face bound): plan_form_coef() is 1, and the plan has no per-sample form.
    bool direct = false;
};

// The correction terms c (Lu . u)(La . a) of a plan (see above); Lu over the
// targets r maps to the velocity samples ucor(r).
struct IxTerms {
    int nt = 0;
    Scalar c[ix_plan_terms] = {};
    Scalar Lu[ix_plan_terms][ix_plan_max] = {};
    Scalar La[ix_plan_terms][ix_plan_max] = {};
};

// sum_q C[q][r] u_q: the coefficient of the reconstruction at target r.
KOKKOS_INLINE_FUNCTION Scalar plan_form_coef(const IxPlan& P, int r)
{
    if (P.direct) return Scalar(1);
    Scalar s = 0;
    for (int q = 0; q < P.nu; ++q) s += P.C[q][r] * P.u[q];
    return s;
}

// theta of the face bound's clip of a plan (IxPlan::bth) by forward mode over forward mode in its inputs
// x = (a_0 .. a_{n-1}, aup, ud_0 .. ud_{nu-1}) (aup at index n, ud_q at n + 1 + q), the inner part along xdot
// (zero if null): v = theta, d[i] = dtheta/dx_i, dz[i] = sum_j d2theta/dx_i dx_j xdot_j and
// vz = sum_j dtheta/dx_j xdot_j. The derivative is that of the branch the values select (the clip, max(aup, 0),
// ud_0 = 0). Without the clip theta is 1.
struct IxBoundTheta {
    Scalar v = 1, vz = 0;
    Scalar d[ix_theta_inputs] = {}, dz[ix_theta_inputs] = {};
};

KOKKOS_INLINE_FUNCTION void bound_theta(const IxGrid& g, const IxPlan& P, const Scalar* xdot, IxBoundTheta& B)
{
    B = IxBoundTheta{};
    if (!P.bth) return;
    using D = Dual2<ix_theta_inputs>;
    auto in = [&](Scalar v, int i) {
        Dual<1> x(v);
        x.d[0] = xdot ? xdot[i] : Scalar(0);
        return D::input(x, i);
    };
    const int n = P.n;
    D a[ix_bound_max], ud[ix_bound_max];
    for (int r = 0; r < n; ++r) a[r] = in(P.a[r], r);
    const D aup = in(P.aup, n);
    if (P.clamp0 < 0) a[0] = D(0);
    else if (P.clamp0 > 0) a[0] = D(Scalar(g.kappa)) * ad::max(aup, D(0));
    for (int q = 0; q < P.nu; ++q) ud[q] = in(P.ud[q], n + 1 + q);
    D corr(0);
    for (int q = 0; q < P.nu; ++q)
        for (int r = 0; r < n; ++r)
            if (P.Cc[q][r] != Scalar(0)) corr += ud[q] * D(P.Cc[q][r]) * a[r];
    D th;
    if (ud[0] == D(0)) th = D(corr == D(0) ? Scalar(1) : Scalar(0));
    else th = clip_theta(a[0], a[0] + corr / ud[0], D(0), D(Scalar(g.kappa)) * ad::max(aup, D(0)));
    B.v = th.v.v;
    B.vz = th.v.d[0];
    for (int i = 0; i < ix_theta_inputs; ++i) {
        B.d[i] = th.d[i].v;
        B.dz[i] = th.d[i].d[0];
    }
}

// The weights of the derivative modes (IxGrid::derivative) of a plan with a face bound (see make_plan()), from
// its frozen coefficients C = C0 + theta Cc, the derivatives TD of the targets' bounded values
// (target_derivatives() along z: the form `wform` for mode 3, the direction `wdir` for modes 4 to 6, zero
// otherwise) and the densities W of `wform` and Z of z at the targets. With x_i the inputs of theta and
// grad x_i their gradients in the densities (g_r of a_r at target r; slot up0 of target 0 for aup):
//   1  direct: coefw_r g_r + (sum_s cc_s a_s) grad theta
//   2  per sample: (dlam_r)^T W_r, and at a copy of every target grad theta with coefficients
//      sum_s Cc[q][s] (lam_s . W_s)
//   3  per sample: dlam_r[W_r], and at a copy lam_r with coefficients theta'[W] Cc[q][r]
//   4  direct: coefw_r (d2lam_r[o, .])^T W_r + theta'[o] cc_r (dlam_r)^T W_r + (sum_s cc_s dlam_s[o] . W_s)
//      grad theta + (sum_s cc_s lam_s . W_s) (Hess theta) o
//   5  per sample: d2lam_r[o, W_r], and at a copy theta'[o] dlam_r[W_r] + theta'[W] dlam_r[o]
//      + theta''[o, W] lam_r with coefficients Cc[q][r]
//   6  direct: coefw_r (Hess a_r) o + theta'[o] cc_r g_r + (sum_s cc_s g_s . o_s) grad theta
//      + (sum_s cc_s a_s) (Hess theta) o
// with coefw_r = sum_q u_q C[q][r] and cc_r = sum_q u_q Cc[q][r]. The direct modes hold the coefficients of the
// velocity samples in the weights (IxPlan::direct).
KOKKOS_INLINE_FUNCTION void bound_plan_weights(const IxGrid& g, IxPlan& P, const IxTargetDer* TD,
                                               const Scalar (*W)[ix_slots], const Scalar (*Z)[ix_slots])
{
    const int mode = g.derivative, n = P.n, up0 = P.up0;
    Scalar xdot[ix_theta_inputs] = {};
    for (int r = 0; r < n; ++r) xdot[r] = TD[r].gz;
    xdot[n] = Z[0][up0];
    IxBoundTheta B;
    bound_theta(g, P, xdot, B);
    Scalar coefw[ix_bound_max] = {}, cc[ix_bound_max] = {};
    for (int r = 0; r < n; ++r) {
        coefw[r] = plan_form_coef(P, r);
        for (int q = 0; q < P.nu; ++q) cc[r] += P.u[q] * P.Cc[q][r];
    }
    // grad theta and (Hess theta) o at target r, slot k.
    auto gth = [&](int r, int k) { return B.d[r] * TD[r].g[k] + (r == 0 && k == up0 ? B.d[n] : Scalar(0)); };
    auto hth = [&](int r, int k) {
        return B.dz[r] * TD[r].g[k] + B.d[r] * TD[r].Hz[k] + (r == 0 && k == up0 ? B.dz[n] : Scalar(0));
    };
    // (dlam_r)^T x and dlam_r[x] at slot k.
    auto dlt = [&](int r, const Scalar* x, int k) {
        Scalar s = 0;
        for (int m = 0; m < ix_slots; ++m) s += TD[r].dl[k][m] * x[m];
        return s;
    };
    auto dla = [&](int r, const Scalar* x, int m) {
        Scalar s = 0;
        for (int k = 0; k < ix_slots; ++k) s += TD[r].dl[k][m] * x[k];
        return s;
    };
    Scalar Sa = 0, Sg = 0, Sd = 0, Sl = 0;
    for (int s = 0; s < n; ++s) {
        Sa += cc[s] * P.a[s];
        Sg += cc[s] * TD[s].gz;
        Sd += cc[s] * dot6(TD[s].dlz, W[s]);
        Sl += cc[s] * dot6(TD[s].lam, W[s]);
    }
    if (mode == 1 || mode == 4 || mode == 6) {
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < ix_slots; ++k) {
                Scalar v = 0;
                if (mode == 1) v = coefw[r] * TD[r].g[k] + Sa * gth(r, k);
                else if (mode == 6)
                    v = coefw[r] * TD[r].Hz[k] + B.vz * cc[r] * TD[r].g[k] + Sg * gth(r, k) + Sa * hth(r, k);
                else {
                    Scalar dd = 0;
                    for (int m = 0; m < ix_slots; ++m) dd += TD[r].ddl[k][m] * W[r][m];
                    v = coefw[r] * dd + B.vz * cc[r] * dlt(r, W[r], k) + Sd * gth(r, k) + Sl * hth(r, k);
                }
                P.lam[r][k] = v;
            }
        P.direct = true;
        return;
    }
    // Per sample: the targets' own part, then their copies.
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < ix_slots; ++k) {
            if (mode == 2) P.lam[r][k] = dlt(r, W[r], k);
            else if (mode == 3) P.lam[r][k] = TD[r].dlz[k];
            else {
                Scalar s = 0;
                for (int j = 0; j < ix_slots; ++j) s += TD[r].ddl[j][k] * W[r][j];
                P.lam[r][k] = s;
            }
        }
    if (!P.bth) return;
    Scalar thW = B.d[n] * W[0][up0], th2 = B.dz[n] * W[0][up0];
    for (int r = 0; r < n; ++r) {
        const Scalar gw = dot6(TD[r].g, W[r]);
        thW += B.d[r] * gw;
        th2 += B.dz[r] * gw + B.d[r] * dot6(TD[r].Hz, W[r]);
    }
    for (int r = 0; r < n; ++r) {
        const int j = n + r;
        for (int a = 0; a < 3; ++a) P.q[j][a] = P.q[r][a];
        P.cell[j] = P.cell[r];
        P.k[j] = 0;
        for (int k = 0; k < ix_slots; ++k) {
            if (mode == 2) P.lam[j][k] = gth(r, k);
            else if (mode == 3) P.lam[j][k] = TD[r].lam[k];
            else P.lam[j][k] = B.vz * dla(r, W[r], k) + thW * TD[r].dlz[k] + th2 * TD[r].lam[k];
        }
        for (int q = 0; q < P.nu; ++q) {
            Scalar cq = 0;
            if (mode == 2)
                for (int s = 0; s < n; ++s) cq += P.Cc[q][s] * dot6(TD[s].lam, W[s]);
            else if (mode == 3) cq = B.vz * P.Cc[q][r];
            else cq = P.Cc[q][r];
            P.C[q][j] = cq;
        }
    }
    P.n = 2 * n;
}

// The layout of a plan at the face p (see make_plan()): the targets, the correction terms T and the velocity
// samples (their targets and orders); `split` is set when u_0 has its own sample (the sixth-order correction).
// No values are read.
KOKKOS_INLINE_FUNCTION void plan_layout(const IxGrid& g, const IxGroup& gr, const int* p, IxPlan& P, IxTerms& T,
                                        bool& split)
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

KOKKOS_INLINE_FUNCTION void make_plan(const IxGrid& g, const IxGroup& gr, const IxDir& d, int c, const int* p,
                                      const Scalar* X, const Scalar* XE, const Scalar* XD, const Scalar* XDE,
                                      const Scalar* A, const Scalar* AE, const Scalar* mx, const Scalar* ma, IxPlan& P)
{
    IxTerms T;
    bool split = false;
    plan_layout(g, gr, p, P, T, split);
    auto ucor = [split](int r) { return split ? r + 1 : r; };
    const bool mix = mixing(g);
    IxRatio R[ix_plan_max];
    Scalar aup0 = 0; // the upwind total density at the target (FaceBound::Positive)
    Scalar aups[ix_plan_max] = {}; // ... at every target
    Scalar rfs[ix_plan_max] = {}; // the reference's face values at the targets
    for (int qv = 0; qv < P.nu; ++qv) {
        const int* t = P.uq[qv];
        const int o = P.uo[qv];
        P.ud[qv] = XD ? velocity(g, d, t, XD, XDE, mx, o) : (X ? velocity(g, d, t, X, XE, mx, o) : Scalar(0));
        // With a side XD, the velocity of X on the stencils of the value at XD (with exterior values where XD has
        // them), its exterior values XE there being data: linear in (X, XE).
        P.u[qv] = XD ? (X ? velocity_dir(g, d, t, X, XE, XDE != nullptr, mx, o) : Scalar(0)) : P.ud[qv];
    }
    // The derivative modes with a face bound differentiate the bounded values of the targets and the clip of the
    // product correction (bound_plan_weights()).
    const bool bder = g.derivative && face_bounded(g);
    // The exterior values of the forms of the weight modes, read in the exterior layout (as those of alpha).
    const Scalar* WE = AE ? g.wforme : nullptr;
    const Scalar* DE = AE ? g.wdire : nullptr;
    IxTargetDer TD[ix_bound_max];
    Scalar WB[ix_bound_max][ix_slots], ZB[ix_bound_max][ix_slots];
    for (int r = 0; r < P.n; ++r) {
        const int* t = P.q[r];
        // The upwind side at each target from its velocity sample (of order 4
        // at the neighbours with the sixth-order correction).
        const Scalar ur = r == 0 ? P.ud[0] : P.ud[ucor(r)];
        density(g, d, c, t, A, AE, ma, P.cell[r]);
        if (bder) {
            const IxCell& cr = P.cell[r];
            const int up = ur < Scalar(0) ? ix_right : ix_left;
            Scalar ru = 0;
            if (g.refkind == RefOffset) {
                IxCell rc;
                density(g, d, c, t, g.rref, g.rrefe, ma, rc);
                ru = rc.v[up];
            }
            const Scalar rf = g.rface ? g.rface[g.tl.index(t[0], t[1], t[2], gr.out_slot[c])] : Scalar(0);
            rfs[r] = rf;
            for (int m = 0; m < ix_slots; ++m) {
                WB[r][m] = ZB[r][m] = 0;
                if (g.wform) WB[r][m] = slot_density(g, d, c, t, cr, m, g.wform, WE, ma);
                if (g.derivative >= 4 && g.wdir) ZB[r][m] = slot_density(g, d, c, t, cr, m, g.wdir, DE, ma);
            }
            if (g.derivative == 3)
                for (int m = 0; m < ix_slots; ++m) ZB[r][m] = WB[r][m];
            target_derivatives(g, g.eps * g.scale[d.b][c] + eps_floor, cr, ur, ru, rf, ZB[r], TD[r]);
            for (int m = 0; m < ix_slots; ++m) P.lam[r][m] = TD[r].lam[m];
            P.k[r] = TD[r].a - dot6(TD[r].lam, cr.v);
            aups[r] = cr.v[up] + ru;
            if (r == 0) aup0 = aups[r];
            continue;
        }
        if (g.derivative == 6) {
            // The densities of the direction, read as the frozen applications read their input.
            const IxCell& cr = P.cell[r];
            Scalar o[ix_slots];
            for (int m = 0; m < ix_slots; ++m) o[m] = slot_density(g, d, c, t, cr, m, g.wdir, DE, ma);
            recon_hessian(g, g.eps * g.scale[d.b][c] + eps_floor, cr, ur, o, P.lam[r]);
        } else if (g.derivative >= 4) {
            // The densities of the contracted form and of the direction, read as the frozen applications read
            // their input.
            const IxCell& cr = P.cell[r];
            Scalar w[ix_slots], o[ix_slots];
            for (int m = 0; m < ix_slots; ++m) {
                w[m] = slot_density(g, d, c, t, cr, m, g.wform, WE, ma);
                o[m] = slot_density(g, d, c, t, cr, m, g.wdir, DE, ma);
            }
            recon_weight_second_derivative(g, g.eps * g.scale[d.b][c] + eps_floor, cr, ur, o, w, g.derivative,
                                           P.lam[r]);
        } else if (g.derivative >= 2) {
            // The densities of the contracted form, read as the frozen applications read their input.
            const IxCell& cr = P.cell[r];
            Scalar w[ix_slots];
            for (int m = 0; m < ix_slots; ++m) w[m] = slot_density(g, d, c, t, cr, m, g.wform, WE, ma);
            recon_weight_derivative(g, g.eps * g.scale[d.b][c] + eps_floor, cr, ur, w, g.derivative, P.lam[r]);
        } else if (g.derivative)
            recon_derivative(g, g.eps * g.scale[d.b][c] + eps_floor, P.cell[r], ur, P.lam[r]);
        else
            recon(g, g.eps * g.scale[d.b][c] + eps_floor, P.cell[r], ur, P.lam[r]);
        const Scalar rf = g.rface ? g.rface[g.tl.index(t[0], t[1], t[2], gr.out_slot[c])] : Scalar(0);
        rfs[r] = rf;
        if (mix) {
            mixing_ratio(g, d, c, t, A, AE, ma, ur, ur < Scalar(0) ? ix_right : ix_left, P.cell[r], P.lam[r], rf,
                         R[r]);
            for (int m = 0; m < ix_slots; ++m) P.lam[r][m] = R[r].mu[m];
            P.k[r] = R[r].ks;
        } else {
            Scalar au;
            limit_face(g, d, c, t, ma, ur, P.cell[r], P.lam[r], rf, P.k[r], au);
            aups[r] = au;
            if (r == 0) aup0 = au;
        }
    }
    for (int a = 0; a < P.nu; ++a)
        for (int b = 0; b < P.n; ++b) P.C[a][b] = 0;
    // (Lu_t . ud) and (La_t . x) of the correction terms.
    auto lu = [&](int t) {
        Scalar s = 0;
        for (int r = 0; r < P.n; ++r)
            if (T.Lu[t][r] != Scalar(0)) s += T.Lu[t][r] * P.ud[ucor(r)];
        return s;
    };
    auto la = [&](int t, const Scalar* x) {
        Scalar s = 0;
        for (int r = 0; r < P.n; ++r)
            if (T.La[t][r] != Scalar(0)) s += T.La[t][r] * x[r];
        return s;
    };
    const bool bounded = limit_kind(g) && g.bound == BoundPositive;
    const Scalar u0 = P.ud[0];
    if (!mix) {
        P.C[0][0] = 1;
        Scalar th = 1;
        if (bounded) {
            // The bounded values; a value the limiter holds at a bound (0 or kappa aup) to round-off is that
            // bound, so that a correction between targets held at the same bound is zero, not round-off whose
            // sign the clip would read (theta jumps between 0 and 1 where the correction crosses zero at a
            // value at a bound).
            Scalar a[ix_plan_max];
            int clamp[ix_plan_max] = {};
            for (int r = 0; r < P.n; ++r) {
                a[r] = dot6(P.lam[r], P.cell[r].v) + P.k[r];
                if (!(aups[r] > Scalar(0))) continue;
                const Scalar tol = Scalar(1e-13) * aups[r], top = Scalar(g.kappa) * aups[r];
                if (Kokkos::abs(a[r]) <= tol) a[r] = 0, clamp[r] = -1;
                else if (Kokkos::abs(a[r] - top) <= tol * Scalar(g.kappa)) a[r] = top, clamp[r] = 1;
            }
            if (T.nt > 0) {
                Scalar corr = 0;
                for (int t = 0; t < T.nt; ++t) corr += T.c[t] * lu(t) * la(t, a);
                if (u0 == Scalar(0)) th = corr == Scalar(0) ? Scalar(1) : Scalar(0);
                else th = clip_theta(a[0], a[0] + corr / u0, 0, g.kappa * Real(Kokkos::max(aup0, Scalar(0))));
            }
            // What the derivatives of theta read (bound_theta()).
            P.bth = T.nt > 0;
            P.th = th;
            P.aup = aup0;
            P.up0 = u0 < Scalar(0) ? ix_right : ix_left;
            P.clamp0 = clamp[0];
            for (int r = 0; r < P.n && r < ix_bound_max; ++r) P.a[r] = a[r];
            for (int t = 0; t < T.nt; ++t)
                for (int q = 0; q < P.n; ++q) {
                    if (T.Lu[t][q] == Scalar(0)) continue;
                    for (int r = 0; r < P.n; ++r)
                        if (T.La[t][r] != Scalar(0)) P.Cc[ucor(q)][r] += T.c[t] * T.Lu[t][q] * T.La[t][r];
                }
        }
        for (int t = 0; t < T.nt; ++t) {
            const Scalar k = th * T.c[t];
            for (int q = 0; q < P.n; ++q) {
                if (T.Lu[t][q] == Scalar(0)) continue;
                for (int r = 0; r < P.n; ++r)
                    if (T.La[t][r] != Scalar(0)) P.C[ucor(q)][r] += k * T.Lu[t][q] * T.La[t][r];
            }
        }
        if (bder) bound_plan_weights(g, P, TD, WB, ZB);
        return;
    }
    // Mixing ratio: the carrier's flux and the ratio's product correction.
    P.C[0][0] = R[0].rho_f;
    if (T.nt == 0) return;
    // With a ratio reference the ratio's part is that of the deviation d = sigma - sigma_ref,f of the face
    // ratios, P(rho_f d) - d_0 P(rho_f): unclipped the flux is then sigma_ref,f times the carrier's flux plus
    // the deviation's (the composition), and every sigma = sigma_ref + c is carried as sigma_f times the
    // carrier's flux, as a uniform ratio is without a reference.
    const bool rref = g.refkind == RefRatio;
    Scalar sig[ix_plan_max], rho[ix_plan_max], rs[ix_plan_max], rr[ix_plan_max];
    for (int r = 0; r < P.n; ++r) {
        // A face ratio the clip holds at a bound of the ratio interval is that bound (as the carrier's face value
        // in mixing_ratio()): round-off in it would reach the clip of the product correction.
        sig[r] = R[r].clip > 0 ? Scalar(R[r].hi) : R[r].clip < 0 ? Scalar(R[r].lo) : dot6(P.lam[r], P.cell[r].v) + P.k[r];
        rho[r] = R[r].rho_f;
        const Scalar sf = rref ? rfs[r] : Scalar(0);
        rs[r] = R[r].rho_f * (sig[r] - sf);
        rr[r] = R[r].rho_f * sf;
    }
    const Scalar sf0 = rref ? rfs[0] : Scalar(0);
    Scalar pr = 0;
    for (int t = 0; t < T.nt; ++t) pr += T.c[t] * lu(t) * la(t, rho);
    Scalar thr = 1;
    Scalar F = u0 * R[0].rho_f + pr;
    if (bounded) {
        if (u0 == Scalar(0)) {
            thr = pr == Scalar(0) ? Scalar(1) : Scalar(0);
            F = thr * pr;
        } else {
            const Scalar top = Scalar(g.kappa * Real(Kokkos::max(R[0].rho_up, Scalar(0)))), target = R[0].rho_f + pr / u0;
            thr = clip_theta(R[0].rho_f, target, 0, top);
            // Clipped, the carrier's effective face value is the bound itself (see mix_face()).
            if (thr < Scalar(1)) F = target < Scalar(0) ? Scalar(0) : u0 * top;
        }
    }
    // The ratio's part: P(rho_f sigma) - sigma_0 P(rho_f), so that unclipped
    // the flux is u_0 a_0 + P(a_f).
    Scalar ps = 0;
    for (int t = 0; t < T.nt; ++t) ps += T.c[t] * lu(t) * (la(t, rs) - (sig[0] - sf0) * la(t, rho));
    Scalar ths = 0;
    if (F != Scalar(0) && R[0].rho_up > Scalar(0)) ths = clip_theta(sig[0], sig[0] + ps / F, R[0].lo, R[0].hi);
    else if (ps == Scalar(0)) ths = 1;
    for (int t = 0; t < T.nt; ++t) {
        const Scalar lr = la(t, rho);
        const Scalar k0 = (thr - ths) * T.c[t];
        const Scalar ks = ths * T.c[t];
        for (int q = 0; q < P.n; ++q) {
            if (T.Lu[t][q] == Scalar(0)) continue;
            P.C[ucor(q)][0] += k0 * T.Lu[t][q] * lr;
            for (int r = 0; r < P.n; ++r)
                if (T.La[t][r] != Scalar(0)) P.C[ucor(q)][r] += ks * T.Lu[t][q] * T.La[t][r] * rho[r];
            if (rref) P.K[ucor(q)] += ks * T.Lu[t][q] * (sf0 * lr - la(t, rr));
        }
    }
}

// ---------------------------------------------------------------- derivatives with a mixing ratio

// The gradient of the derivatives with a mixing ratio (InteriorKernel::apply_limited_derivative()) is taken over the
// densities of the targets' cells (ix_slots per target) or the velocity samples: at most this many inputs.
inline constexpr int ix_mix_grad = ix_slots * ix_bound_max;

// The plan of a face with a mixing ratio (make_plan(), no reference state) for any number type: from the layout P
// (plan_layout(), and the cells of alpha at the targets for their metadata), the side velocities ud of the velocity
// samples (the side of each target is read from their values), and the densities oc of alpha (omega) and rc of the
// carrier at the targets with their neighbours off the pencils (near), the coefficients C[q][r] of the velocity samples and the weights mu[r] of the face ratio:
// the flux is sum_q u_q sum_r C[q][r] (mu_r . beta_r). With a Dual the derivatives are those of the branch the
// values select (the upwind sides, the clips, the ratio interval's min and max). At most ix_bound_max targets and
// samples.
template <class Num>
KOKKOS_INLINE_FUNCTION void mix_face(const IxGrid& g, const IxDir& d, int c, const IxPlan& P, const IxTerms& T,
                                     bool split, const Scalar* ma, const Num* ud, const IxCellT<Num>* oc,
                                     const IxCellT<Num>* rc, const IxNearT<Num>* near, Num (*C)[ix_bound_max],
                                     Num (*mu)[ix_slots])
{
    auto ucor = [split](int r) { return split ? r + 1 : r; };
    const int n = P.n;
    IxRatioT<Num> R[ix_bound_max];
    Num sig[ix_bound_max], rho[ix_bound_max], rs[ix_bound_max];
    for (int r = 0; r < n; ++r) {
        const Scalar ur = ad::value(r == 0 ? ud[0] : ud[ucor(r)]);
        const int up = ur < Scalar(0) ? ix_right : ix_left;
        Num lam[ix_slots];
        recon(g, Num(g.eps * g.scale[d.b][c] + eps_floor), oc[r], ur, lam);
        mixing_ratio_cells(g, d, P.q[r], ma, ur, up, oc[r], rc[r], near[r], lam, Scalar(0), R[r]);
        for (int m = 0; m < ix_slots; ++m) mu[r][m] = R[r].mu[m];
        sig[r] = R[r].clip > 0 ? R[r].hi : R[r].clip < 0 ? R[r].lo : dot6n(mu[r], oc[r].v) + R[r].ks;
        rho[r] = R[r].rho_f;
        rs[r] = rho[r] * sig[r];
    }
    for (int q = 0; q < P.nu; ++q)
        for (int r = 0; r < n; ++r) C[q][r] = Num(0);
    // The carrier's flux and the ratio's product correction, as in make_plan().
    C[0][0] = R[0].rho_f;
    if (T.nt == 0) return;
    auto lu = [&](int t) {
        Num s(0);
        for (int r = 0; r < n; ++r)
            if (T.Lu[t][r] != Scalar(0)) s += Num(T.Lu[t][r]) * ud[ucor(r)];
        return s;
    };
    auto la = [&](int t, const Num* x) {
        Num s(0);
        for (int r = 0; r < n; ++r)
            if (T.La[t][r] != Scalar(0)) s += Num(T.La[t][r]) * x[r];
        return s;
    };
    const Num u0 = ud[0];
    Num pr(0);
    for (int t = 0; t < T.nt; ++t) pr += Num(T.c[t]) * lu(t) * la(t, rho);
    Num thr(1);
    Num F = u0 * R[0].rho_f + pr;
    if (g.bound == BoundPositive) {
        if (u0 == Num(0)) {
            thr = Num(pr == Num(0) ? Scalar(1) : Scalar(0));
            F = thr * pr;
        } else {
            const Num top = Num(Scalar(g.kappa)) * ad::max(R[0].rho_up, Num(0)), target = R[0].rho_f + pr / u0;
            thr = clip_theta(R[0].rho_f, target, Num(0), top);
            // Clipped, the carrier's effective face value is the bound itself.
            if (thr < Num(1)) F = target < Num(0) ? Num(0) : u0 * top;
        }
    }
    Num ps(0);
    for (int t = 0; t < T.nt; ++t) ps += Num(T.c[t]) * lu(t) * (la(t, rs) - sig[0] * la(t, rho));
    Num ths(0);
    if (F != Num(0) && R[0].rho_up > Num(0)) ths = clip_theta(sig[0], sig[0] + ps / F, R[0].lo, R[0].hi);
    else if (ps == Num(0)) ths = Num(1);
    for (int t = 0; t < T.nt; ++t) {
        const Num lr = la(t, rho);
        const Num k0 = (thr - ths) * Num(T.c[t]);
        const Num ks = ths * Num(T.c[t]);
        for (int q = 0; q < n; ++q) {
            if (T.Lu[t][q] == Scalar(0)) continue;
            C[ucor(q)][0] += k0 * Num(T.Lu[t][q]) * lr;
            for (int r = 0; r < n; ++r)
                if (T.La[t][r] != Scalar(0)) C[ucor(q)][r] += ks * Num(T.Lu[t][q] * T.La[t][r]) * rho[r];
        }
    }
}

// The slots of InteriorKernel::LimitedSpec.
enum IxMixSlot : int { MixY = 0, MixW = 1, MixBeta = 2, MixS = 3, MixOmega = 4, MixRho = 5 };

// The values of one face that apply_limited_derivative() reads: the layout and cells of the plan, the velocity
// samples of s (ud) and w (u), the densities of omega, the carrier and beta at the targets, and those of the
// nonlinear directions (dS over the samples, dC over the cells).
struct IxMixFace {
    IxPlan P;
    IxTerms T;
    bool split = false;
    IxCell rcell[ix_bound_max];
    Scalar ud[ix_bound_max] = {}, u[ix_bound_max] = {};
    Scalar b[ix_bound_max][ix_slots] = {};
    Scalar dS[2][ix_bound_max] = {};
    Scalar dC[2][ix_bound_max][ix_slots] = {};
    IxNear near[ix_bound_max];                       // the neighbours off the pencils (near_ratios())
    Scalar dN[2][ix_bound_max][ix_near] = {};        // their densities in the directions
};

// The face's part of apply_limited_derivative() in the number type Num: Dual<1, Dual<1>> for an output in a linear
// slot (the directions in the outer and the inner part), Dual<ix_mix_grad, Dual<1>> for the gradient in a nonlinear
// slot (the direction in the inner part). wt is the factor of the face (sign, measure, covector); `emit(i, v)`
// receives entry i of the output's slot (the velocity sample q, or the slot r * ix_slots + m of target r), or i = -1
// for the face's value. With `off_pencil` the gradient in omega or the carrier is that in the neighbours off the
// pencils instead: i = r * ix_near + e for the neighbour e of target r (IxNearMeta).
template <class Num, class Emit>
KOKKOS_INLINE_FUNCTION void mix_face_derivative(const IxGrid& g, const IxDir& d, int c, const Scalar* ma,
                                                const IxMixFace& M, int out, int ndir, const int* dslot, Scalar wt,
                                                bool off_pencil, const Emit& emit)
{
    const IxPlan& P = M.P;
    const int n = P.n, nu = P.nu;
    const bool grad = out >= MixS;
    // Input k of the face along the directions, and seeded for the gradient at entry gi (-1: none).
    auto make = [&](Scalar v, int slot, int r, int m, int gi, bool beside = false) {
        Num x(v);
        auto dir = [&](int k) {
            if (dslot[k] == MixS) return slot == MixS ? M.dS[k][r] : Scalar(0);
            return slot == dslot[k] ? (beside ? M.dN[k][r][m] : M.dC[k][r][m]) : Scalar(0);
        };
        if (grad) {
            if (ndir > 0) x.v.d[0] = dir(0);
            if (gi >= 0 && gi < static_cast<int>(std::extent_v<decltype(x.d)>)) x.d[gi].v = Scalar(1);
        } else {
            if (ndir > 0) x.d[0].v = dir(0);
            if (ndir > 1) x.v.d[0] = dir(1);
        }
        return x;
    };
    Num ud[ix_bound_max];
    for (int q = 0; q < nu; ++q) ud[q] = make(M.ud[q], MixS, q, 0, out == MixS ? q : -1);
    IxCellT<Num> oc[ix_bound_max], rc[ix_bound_max];
    for (int r = 0; r < n; ++r) {
        static_cast<IxCellMeta&>(oc[r]) = P.cell[r];
        static_cast<IxCellMeta&>(rc[r]) = M.rcell[r];
        for (int m = 0; m < ix_slots; ++m) {
            oc[r].v[m] = make(P.cell[r].v[m], MixOmega, r, m, out == MixOmega && !off_pencil ? r * ix_slots + m : -1);
            rc[r].v[m] = make(M.rcell[r].v[m], MixRho, r, m, out == MixRho && !off_pencil ? r * ix_slots + m : -1);
        }
    }
    IxNearT<Num> near[ix_bound_max];
    for (int r = 0; r < n; ++r) {
        static_cast<IxNearMeta&>(near[r]) = M.near[r];
        for (int e = 0; e < M.near[r].n; ++e) {
            const int gi = off_pencil ? r * ix_near + e : -1;
            near[r].a[e] = make(M.near[r].a[e], MixOmega, r, e, out == MixOmega ? gi : -1, true);
            near[r].c[e] = make(M.near[r].c[e], MixRho, r, e, out == MixRho ? gi : -1, true);
        }
    }
    Num C[ix_bound_max][ix_bound_max], mu[ix_bound_max][ix_slots];
    mix_face(g, d, c, P, M.T, M.split, ma, ud, oc, rc, near, C, mu);
    // The part of the number the output reads.
    auto part = [&](const Num& x, int i) {
        if (grad) return ndir > 0 ? x.d[i].d[0] : x.d[i].v;
        return ndir == 0 ? x.v.v : ndir == 1 ? x.d[0].v : x.d[0].d[0];
    };
    if (out == MixBeta) {
        for (int r = 0; r < n; ++r)
            for (int m = 0; m < ix_slots; ++m) {
                Num h(0);
                for (int q = 0; q < nu; ++q)
                    if (M.u[q] != Scalar(0)) h += Num(M.u[q]) * C[q][r];
                emit(r * ix_slots + m, wt * part(h * mu[r][m], 0));
            }
        return;
    }
    Num a[ix_bound_max];
    for (int r = 0; r < n; ++r) {
        a[r] = Num(0);
        for (int m = 0; m < ix_slots; ++m)
            if (M.b[r][m] != Scalar(0)) a[r] += mu[r][m] * Num(M.b[r][m]);
    }
    if (out == MixW) {
        for (int q = 0; q < nu; ++q) {
            Num gq(0);
            for (int r = 0; r < n; ++r) gq += C[q][r] * a[r];
            emit(q, wt * part(gq, 0));
        }
        return;
    }
    Num psi(0);
    for (int q = 0; q < nu; ++q) {
        if (M.u[q] == Scalar(0)) continue;
        Num gq(0);
        for (int r = 0; r < n; ++r) gq += C[q][r] * a[r];
        psi += Num(M.u[q]) * gq;
    }
    if (out == MixY) {
        emit(-1, wt * part(psi, 0));
        return;
    }
    const int ne = out == MixS ? nu : n * (off_pencil ? ix_near : ix_slots);
    for (int i = 0; i < ne; ++i) emit(i, wt * part(psi, i));
}

// The velocity sample of target r of a plan: the upwind side of r is read from it.
KOKKOS_INLINE_FUNCTION int plan_side_sample(const IxPlan& P, int r) { return r == 0 ? 0 : (P.nu > P.n ? r + 1 : r); }

// The derivative of the weights of target r in its side velocity u_r under a
// smooth upwind switch, theta'(u_r) (lam_left - lam_right); false where it is
// zero (the sign switch, theta' = 0, the centered reconstruction).
KOKKOS_INLINE_FUNCTION bool plan_side_weights(const IxGrid& g, const IxDir& d, int c, const IxPlan& P, int r,
                                              Scalar* dl)
{
    if (g.kind == ReconCentered) return false;
    const Scalar ts = upwind_slope(g.upwind_switch, g.switch_width, P.ud[plan_side_sample(P, r)]);
    if (ts == Scalar(0)) return false;
    const Scalar eps = g.eps * g.scale[d.b][c] + eps_floor;
    Scalar lr[ix_slots];
    recon_side(g, eps, P.cell[r], false, dl);
    recon_side(g, eps, P.cell[r], true, lr);
    for (int m = 0; m < ix_slots; ++m) dl[m] = ts * (dl[m] - lr[m]);
    return true;
}

// The variants of plan_side_weights() for the second derivatives of
// InteriorKernel::apply_side_derivative() (SideSecond::Kind): 1 theta''(u_r)
// (lam_left - lam_right); 2 theta'(u_r) (dlam_left - dlam_right) o, the
// derivative of the weights in the densities along o; 3 theta'(u_r)
// (dlam_left - dlam_right)^T o, contracted with o. o holds the densities of
// the slots of target r (unused by 1). The epsilon is held fixed.
KOKKOS_INLINE_FUNCTION bool plan_side_weights_second(const IxGrid& g, const IxDir& d, int c, const IxPlan& P, int r,
                                                     int kind, const Scalar* o, Scalar* dl)
{
    if (g.kind == ReconCentered) return false;
    const Scalar u = P.ud[plan_side_sample(P, r)];
    const Scalar ts = kind == 1 ? upwind_curvature(g.upwind_switch, g.switch_width, u)
                                : upwind_slope(g.upwind_switch, g.switch_width, u);
    if (ts == Scalar(0)) return false;
    const Scalar eps = g.eps * g.scale[d.b][c] + eps_floor;
    if (kind == 1) {
        Scalar lr[ix_slots];
        recon_side(g, eps, P.cell[r], false, dl);
        recon_side(g, eps, P.cell[r], true, lr);
        for (int m = 0; m < ix_slots; ++m) dl[m] = ts * (dl[m] - lr[m]);
        return true;
    }
    using D = Dual<ix_slots>;
    IxCellT<D> dc;
    static_cast<IxCellMeta&>(dc) = P.cell[r];
    for (int m = 0; m < ix_slots; ++m) dc.v[m] = D::input(P.cell[r].v[m], m);
    D ll[ix_slots], lr[ix_slots];
    recon_side(g, D(eps), dc, false, ll);
    recon_side(g, D(eps), dc, true, lr);
    for (int m = 0; m < ix_slots; ++m) dl[m] = 0;
    for (int m = 0; m < ix_slots; ++m)
        for (int k = 0; k < ix_slots; ++k) {
            const Scalar e = ts * (ll[m].d[k] - lr[m].d[k]);
            if (kind == 2) dl[m] += e * o[k];
            else dl[k] += e * o[m];
        }
    return true;
}

// The term of the face bound's clip theta(ud, a, aup) of a plan (IxPlan::bth) in the derivative in the side s
// of InteriorKernel::apply_side_derivative() (imode: Forward, TransposeSide, TransposeVelocity, TransposeForm;
// skind a SideSecond::Kind): with ts = sum_p dtheta/dud_p Du_p[sdot] the derivative of theta along sdot and
// S(beta) = sum_{q,r} u_q Cc[q][r] (lam_r . beta_r) (u_q from w), the derivative of the face's flux in s is
// ts S(beta); InSide differentiates ts along sdot2 (theta's Hessian in ud), AlongWeights the product along the
// densities o of `dir` (theta's mixed derivative and dlam[o]), ContractedWeights is the transpose of the latter
// into the densities (c = `dir` in place of beta). Returns the forward value (times wt); the transposes add
// into `to`. The sides are piecewise constant (the sign switch).
template <class View>
KOKKOS_INLINE_FUNCTION Scalar bound_side_term(const IxGrid& g, const IxDir& d, int c, const IxPlan& P, int imode,
                                              int skind, Scalar wt, const Scalar* sdd, const Scalar* sd2, bool sext,
                                              const Scalar* bd, const Scalar* ord, const Scalar* mx, const View& to)
{
    const int n = P.n, nu = P.nu, up0 = P.up0;
    auto dens = [&](const Scalar* f, int r, Scalar* out) {
        const IxCell& cell = P.cell[r];
        for (int m = 0; m < ix_slots; ++m)
            out[m] = f && cell.aidx[m] >= 0 ? cell.ainv[m] * f[cell.aidx[m]] : Scalar(0);
    };
    Scalar du[ix_bound_max] = {}, du2[ix_bound_max] = {};
    if (imode != 1)
        for (int q = 0; q < nu; ++q) du[q] = velocity_lin(g, d, P.uq[q], sdd, sext, mx, P.uo[q]);
    if (skind == 1)
        for (int q = 0; q < nu; ++q) du2[q] = velocity_lin(g, d, P.uq[q], sd2, sext, mx, P.uo[q]);
    // The targets' derivatives where the second kinds need them (along o for AlongWeights).
    IxTargetDer TD[ix_bound_max];
    Scalar O[ix_bound_max][ix_slots] = {};
    if (skind >= 2) {
        const Scalar eps = g.eps * g.scale[d.b][c] + eps_floor;
        for (int r = 0; r < n; ++r) {
            if (skind == 2) dens(ord, r, O[r]);
            const Scalar ur = P.ud[plan_side_sample(P, r)];
            target_derivatives(g, eps, P.cell[r], ur, Scalar(0), Scalar(0), O[r], TD[r]);
        }
    }
    Scalar xdot[ix_theta_inputs] = {};
    if (skind == 1)
        for (int q = 0; q < nu; ++q) xdot[n + 1 + q] = du2[q];
    else if (skind == 2) {
        for (int r = 0; r < n; ++r) xdot[r] = TD[r].gz;
        xdot[n] = O[0][up0];
    } else if (skind == 3)
        for (int q = 0; q < nu; ++q) xdot[n + 1 + q] = du[q];
    IxBoundTheta B;
    bound_theta(g, P, xdot, B);
    // th[p]: the coefficient of Du_p[sdot] (theta's derivative, or its derivative along the second direction).
    Scalar th[ix_bound_max] = {}, th1[ix_bound_max] = {};
    for (int q = 0; q < nu; ++q) {
        th1[q] = B.d[n + 1 + q];
        th[q] = skind == 1 || skind == 2 ? B.dz[n + 1 + q] : th1[q];
    }
    Scalar ts = 0, ts1 = 0;
    for (int q = 0; q < nu; ++q) {
        ts += th[q] * du[q];
        ts1 += th1[q] * du[q];
    }
    Scalar cc[ix_bound_max] = {};
    for (int r = 0; r < n; ++r)
        for (int q = 0; q < nu; ++q) cc[r] += P.u[q] * P.Cc[q][r];
    if (skind == 3) {
        // The transpose into the densities of D_omega (ts S(c)) with c = dir: (grad_omega ts) S(c) + ts cc_r
        // (dlam_r)^T c_r, ts along sdot (theta's mixed derivative from the inner part along du).
        Scalar C[ix_bound_max][ix_slots], Sc = 0;
        for (int r = 0; r < n; ++r) {
            dens(ord, r, C[r]);
            Sc += cc[r] * dot6(TD[r].lam, C[r]);
        }
        for (int r = 0; r < n; ++r) {
            const IxCell& cell = P.cell[r];
            for (int k = 0; k < ix_slots; ++k) {
                if (cell.aidx[k] < 0) continue;
                Scalar dt = 0;
                for (int m = 0; m < ix_slots; ++m) dt += TD[r].dl[k][m] * C[r][m];
                const Scalar gt = B.dz[r] * TD[r].g[k] + (r == 0 && k == up0 ? B.dz[n] : Scalar(0));
                const Scalar v = wt * (gt * Sc + ts1 * cc[r] * dt);
                if (v != Scalar(0)) Kokkos::atomic_add(&to(cell.aidx[k]), v * cell.ainv[k]);
            }
        }
        return 0;
    }
    // lam_r . beta_r and (AlongWeights) dlam_r[o] . beta_r.
    Scalar Lb[ix_bound_max] = {}, Lo[ix_bound_max] = {};
    if (imode != 3)
        for (int r = 0; r < n; ++r) {
            Scalar b[ix_slots];
            dens(bd, r, b);
            Lb[r] = dot6(P.lam[r], b);
            if (skind == 2) Lo[r] = dot6(TD[r].dlz, b);
        }
    Scalar Sb = 0, So = 0;
    for (int r = 0; r < n; ++r) {
        Sb += cc[r] * Lb[r];
        So += cc[r] * Lo[r];
    }
    const bool along = skind == 2;
    if (imode == 0) return wt * (ts * Sb + (along ? ts1 * So : Scalar(0)));
    if (imode == 1) {
        for (int q = 0; q < nu; ++q) {
            const Scalar coef = wt * (th[q] * Sb + (along ? th1[q] * So : Scalar(0)));
            if (coef == Scalar(0)) continue;
            velocity_points(
                g, d, P.uq[q], mx, sext, [&](int idx, Scalar cx, Scalar) { Kokkos::atomic_add(&to(idx), coef * cx); },
                P.uo[q]);
        }
    } else if (imode == 2) {
        for (int q = 0; q < nu; ++q) {
            Scalar cb = 0, co = 0;
            for (int r = 0; r < n; ++r) {
                cb += P.Cc[q][r] * Lb[r];
                co += P.Cc[q][r] * Lo[r];
            }
            const Scalar coef = wt * (ts * cb + (along ? ts1 * co : Scalar(0)));
            if (coef == Scalar(0)) continue;
            velocity_points(
                g, d, P.uq[q], mx, false, [&](int idx, Scalar cx, Scalar) { Kokkos::atomic_add(&to(idx), coef * cx); },
                P.uo[q]);
        }
    } else {
        for (int r = 0; r < n; ++r) {
            const IxCell& cell = P.cell[r];
            for (int m = 0; m < ix_slots; ++m) {
                if (cell.aidx[m] < 0) continue;
                const Scalar v = wt * cc[r] * (ts * P.lam[r][m] + (along ? ts1 * TD[r].dlz[m] : Scalar(0)));
                if (v != Scalar(0)) Kokkos::atomic_add(&to(cell.aidx[m]), v * cell.ainv[m]);
            }
        }
    }
    return 0;
}

// The coefficients cq of the velocity samples of the derivative in X of the
// flux through target p along d, sum_q cq[q] u_q(Xdot): with Xdir the
// upwind side and the weights frozen at (Xdir, A) plus the derivative of a
// smooth switch, cf_r(Xdir) (dlam_r . a_r) at the side sample of every
// target r (at the face only with a mixing ratio, none with a face bound or
// a mixing ratio's limiter); without, the centered reconstruction. The
// densities a_r include the exterior values of A (data).
KOKKOS_INLINE_FUNCTION void plan_vector_coefs(const IxGrid& g, const IxGroup& gr, const IxDir& d, int c, const int* p,
                                              const Scalar* XD, const Scalar* XDE, const Scalar* A, const Scalar* AE,
                                              const Scalar* mx, const Scalar* ma, IxPlan& P, Scalar* cq)
{
    make_plan(g, gr, d, c, p, nullptr, nullptr, XD, XDE, A, AE, mx, ma, P);
    Scalar a[ix_plan_max];
    for (int r = 0; r < P.n; ++r) a[r] = dot6(P.lam[r], P.cell[r].v) + P.k[r];
    for (int q = 0; q < P.nu; ++q) {
        cq[q] = P.K[q];
        for (int r = 0; r < P.n; ++r) cq[q] += P.C[q][r] * a[r];
    }
    if (XD && P.bth) {
        // The face bound's clip reads the side velocities: (dtheta/dud_q) sum_{p,r} ud_p Cc[p][r] a_r.
        IxBoundTheta B;
        bound_theta(g, P, nullptr, B);
        Scalar S = 0;
        for (int q = 0; q < P.nu; ++q)
            for (int r = 0; r < P.n; ++r) S += P.ud[q] * P.Cc[q][r] * a[r];
        for (int q = 0; q < P.nu; ++q) cq[q] += B.d[P.n + 1 + q] * S;
    }
    if (!XD || g.kind == ReconCentered || limited(g)) return;
    const int nr = mixing(g) ? 1 : P.n;
    for (int r = 0; r < nr; ++r) {
        Scalar dl[ix_slots];
        if (!plan_side_weights(g, d, c, P, r, dl)) continue;
        Scalar cf = 0;
        if (mixing(g)) cf = P.ud[0];
        else
            for (int q = 0; q < P.nu; ++q) cf += P.C[q][r] * P.ud[q];
        cq[plan_side_sample(P, r)] += cf * dot6(dl, P.cell[r].v);
    }
}


KOKKOS_INLINE_FUNCTION int block_code_dev(const int* s, int n)
{
    int code = 0, f = 1;
    for (int a = 0; a < n; ++a, f *= 5) code += (s[a] + 2) * f;
    return code;
}

// ---------------------------------------------------------------------------
// Block stencils (ExtrusionStencil::Block).
//
// The density at T along b is reconstructed from a block of cells of the
// orientation of T + b around a cell C beside T (the upwind one, or both for
// the centered reconstruction): least-squares polynomials of degree 2 (3^n
// cells) and 4 (5^n cells) in the index coordinates around C (BlockTables),
// combined with the multi-resolution WENO weights of Zhu and Shu ("A new type
// of multi-resolution WENO schemes with increasingly higher order of
// accuracy", J. Comput. Phys. 375, 2018). The flux through T along b is
//
//   |T| (u_0 a_0 + sum_t k_t (u_{t+} - u_{t-}) a_t),
//
// a_0 = lam . v the face density and a_t = dlam_t . v twice its derivative
// along the product axis t (the fourth-order average of u a over T), u_q
// the velocities at T and at its neighbours along the product axes, k_t
// from product_term(). The weights lam and dlam are frozen with the WENO
// weights in the linearizations.
inline constexpr int ix_dk_span = 11;   // offsets -5..5 per axis from the plan origin (directional cells)
inline constexpr int ix_dk_where = 1331; // ix_dk_span^3

struct BlockPlan {
    int n = 1;                 // velocity targets: 1, 3 or 5
    int q[5][3] = {};
    Scalar u[5] = {}, ud[5] = {};
    int nax = 0;
    int pax[2] = {};           // the product axes
    Scalar k[2] = {};
    int ncell = 0;
    int aidx[ix_block_cells];  // local index into alpha, or -1 (exterior datum, or outside the ghosted box)
    Scalar ainv[ix_block_cells];
    Scalar v[ix_block_cells];  // densities
    unsigned char ext[ix_block_cells];
    Scalar lam[ix_block_cells];
    Scalar dlam[2][ix_block_cells];
    int mc = 0;                // the sign-upwind cell (face bounds and mixing ratios)
    // Constant parts of a_0 and a_t (nonzero with a reference state only,
    // frozen with the weights): a_0 = lam . v + k0, a_t = dlam_t . v + kd_t.
    Scalar k0 = 0;
    Scalar kd[2] = {};
    int org[3] = {};           // origin of the directional cell map
    short where[ix_dk_where];  // directional cells by offset from org, or -1
};

// The indices along each axis that a block from a cell at its face sigma / 2
// along b may read: the cells inside the domain, and along b also the cells
// beyond the wall upstream of the face (exterior values: inflow data, as for
// the pencils). Periodic axes are unbounded.
struct BlockRange {
    int lo[3] = {-1 << 28, -1 << 28, -1 << 28};
    int hi[3] = {1 << 28, 1 << 28, 1 << 28};
    KOKKOS_INLINE_FUNCTION bool inside(int a, int j) const { return j >= lo[a] && j <= hi[a]; }
};

KOKKOS_INLINE_FUNCTION BlockRange block_range(const IxGrid& g, const IxDir& d, int sigma)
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
KOKKOS_INLINE_FUNCTION int block_shift(const BlockRange& r, int a, int j, int L)
{
    if (j - L < r.lo[a]) return r.lo[a] - (j - L);
    if (j + L > r.hi[a]) return r.hi[a] - (j + L);
    return 0;
}

// True if index j along axis a is a cell of the orientation of d's cells inside the domain.
KOKKOS_INLINE_FUNCTION bool block_inside(const IxGrid& g, const IxDir& d, int a, int j)
{
    if (a >= g.n || g.periodic[a]) return true;
    const int hi = ((d.a_mask >> a) & 1u) ? g.N[a] - 1 : g.N[a];
    return j >= 0 && j <= hi;
}

KOKKOS_INLINE_FUNCTION Scalar ipow(Scalar x, int e)
{
    Scalar r = 1;
    for (int i = 0; i < e; ++i) r *= x;
    return r;
}

// The functional of monomial i at the face of C: the point sigma / 2 along
// b, the average over [-1/2, 1/2] along the axes of T, the point 0 along the
// others; with dax >= 0 the derivative along dax (an axis of T) at 0.
KOKKOS_INLINE_FUNCTION Scalar block_functional(const IxGrid& g, int i, int b, int sigma, unsigned span, int dax)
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

KOKKOS_INLINE_FUNCTION Scalar block_quad(const Scalar* H, const Scalar* p, int m)
{
    Scalar s = 0;
    for (int i = 0; i < m; ++i) {
        Scalar r = 0;
        for (int j = 0; j < m; ++j) r += H[i * m + j] * p[j];
        s += p[i] * r;
    }
    return s;
}

// Zhu and Shu's beta_1: the linear polynomials on the corner stencils
// {C, C +- e_a} (one neighbour per axis, inside the domain), combined with
// their own nonlinear weights 1 + tau / (beta + eps); then the squared
// gradient of the combination. tau is the squared mean difference of the
// corner indicators in their rule, the unsquared one with the Z and TENO
// block rules (scale invariant).
// The one-sided slopes of the corner stencils: sl[a][k] = sgn[a][k]
// (val(cell[a][k]) - val(mc)), ns[a] of them along a.
struct BlockSlopes {
    Scalar sl[3][2] = {};
    int cell[3][2] = {};
    int sgn[3][2] = {};
    int ns[3] = {1, 1, 1};
};

// at(o) gives the plan index of the cell at offset o from C.
template <class At, class Val>
KOKKOS_INLINE_FUNCTION void block_slopes(const IxGrid& g, const BlockRange& range, const int* jC, int mc, At&& at,
                                         Val&& val, BlockSlopes& S)
{
    for (int a = 0; a < g.n; ++a) {
        int cnt = 0;
        for (int side = -1; side <= 1; side += 2) {
            if (!range.inside(a, jC[a] + side)) continue;
            int o[3] = {0, 0, 0};
            o[a] = side;
            const int m = at(o);
            const Scalar dv = val(m) - val(mc);
            S.cell[a][cnt] = m;
            S.sgn[a][cnt] = side;
            S.sl[a][cnt++] = side > 0 ? dv : -dv;
        }
        S.ns[a] = cnt > 0 ? cnt : 1;
    }
}

// beta_1 from the slopes (Num: Scalar, or Dual for the exact Jacobians).
template <class Num>
KOKKOS_INLINE_FUNCTION Num block_beta1_of(const IxGrid& g, const Num (*sl)[2], const int* ns, Num eps)
{
    Num beta[8], slope[8][3];
    int K = 0;
    for (int c2 = 0; c2 < (g.n > 2 ? ns[2] : 1); ++c2)
        for (int c1 = 0; c1 < (g.n > 1 ? ns[1] : 1); ++c1)
            for (int c0 = 0; c0 < ns[0]; ++c0) {
                const int ch[3] = {c0, c1, c2};
                Num bsum = 0;
                for (int a = 0; a < 3; ++a) {
                    slope[K][a] = a < g.n ? sl[a][ch[a]] : Num(0);
                    bsum += slope[K][a] * slope[K][a];
                }
                beta[K++] = bsum;
            }
    Num tau = 0;
    if (K > 1) {
        for (int i = 0; i < K; ++i)
            for (int j = i + 1; j < K; ++j) tau += ad::abs(beta[i] - beta[j]);
        tau /= Num(Scalar(K * (K - 1) / 2));
        // Squared in Zhu and Shu's rule; unsquared (scale invariant) with
        // the Z and TENO block rules.
        if (g.weights != WeightsZ && g.weights != WeightsTeno) tau *= tau;
    }
    Num w[8], ws = 0;
    for (int i = 0; i < K; ++i) {
        w[i] = Num(1) + tau / (beta[i] + eps);
        ws += w[i];
    }
    Num b1 = 0;
    for (int a = 0; a < g.n; ++a) {
        Num s = 0;
        for (int i = 0; i < K; ++i) s += w[i] * slope[i][a];
        s /= ws;
        b1 += s * s;
    }
    return b1;
}

enum BlockMode : int { BlockUpwind = 0, BlockLinear = 1, BlockWeno3 = 2, BlockWeno5 = 3, BlockLimited = 4 };

// The TENO selection of the block stencils (WeightsTeno) over K candidates
// with linear weights d, indicators beta and global indicator tau: gamma_k
// = (C + tau / (beta_k + eps))^q, chi_k = gamma_k / sum gamma, delta_k = 0
// if chi_k < C_T else 1 (or the smooth cutoff), w_k = d_k delta_k / sum d
// delta. Candidate `keep` is never cut (the lowest level of the nested
// multi-resolution candidates; -1: the smoothest candidate), so something
// is left whatever C_T. Normalized weights in o.
template <class Num>
KOKKOS_INLINE_FUNCTION void block_teno(const IxGrid& g, int K, const Scalar* d, const Num* beta, Num tau, Num eps,
                                       int keep, Num* o)
{
    Num x[15], xmax = 0;
    for (int k = 0; k < K; ++k) {
        x[k] = Num(Scalar(g.gam_c)) + tau / (beta[k] + eps);
        xmax = ad::max(xmax, x[k]);
    }
    Num chi[15], gs = 0;
    for (int k = 0; k < K; ++k) {
        chi[k] = cs_pow(x[k] / xmax, g.gam_q);
        gs += chi[k];
    }
    if constexpr (lowering_v<Num>) {
        // The cutoff as selects; candidate `keep` (keep < 0: the first
        // largest x, as the comparisons below pick it) is never cut.
        const Num ct = Num(Scalar(g.teno_ct));
        Num sum = 0;
        for (int k = 0; k < K; ++k) {
            const Num c = chi[k] / gs;
            const Num cut = !g.teno_smooth ? ad::select(c - ct, Num(1), Num(0))
                                           : ad::select(-c, Num(0), Num(1) / (Num(1) + cs_pow(ct / c, g.teno_s)));
            Num delta = cut;
            if (keep >= 0) {
                if (k == keep) delta = 1;
            } else {
                Num r = 1;
                for (int j = K - 1; j > k; --j) r = ad::select(x[k] - x[j], r, cut);
                for (int j = k - 1; j >= 0; --j) r = ad::select(x[j] - x[k], cut, r);
                delta = r;
            }
            o[k] = Num(d[k]) * delta;
            sum += o[k];
        }
        for (int k = 0; k < K; ++k) o[k] /= sum;
        return;
    } else {
    if (keep < 0) {
        keep = 0;
        for (int k = 1; k < K; ++k)
            if (x[k] > x[keep]) keep = k;
    }
    const Num ct = Num(Scalar(g.teno_ct));
    Num sum = 0;
    for (int k = 0; k < K; ++k) {
        const Num c = chi[k] / gs;
        Num delta;
        if (k == keep) delta = 1;
        else if (!g.teno_smooth) delta = c < ct ? Num(0) : Num(1);
        else delta = c > Num(0) ? Num(1) / (Num(1) + cs_pow(ct / c, g.teno_s)) : Num(0);
        o[k] = Num(d[k]) * delta;
        sum += o[k];
    }
    for (int k = 0; k < K; ++k) o[k] /= sum;
    }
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
template <class Num>
KOKKOS_INLINE_FUNCTION void mr_block_weights(const IxGrid& g, int K, const Scalar* gam, const Num* beta, Num eps, Num* o)
{
    Num w[3], ws = 0;
    switch (g.weights) {
    case WeightsZ:
    case WeightsTeno: {
        const Num tau = K == 2 ? ad::abs(beta[1] - beta[0])
                               : Num(0.5) * (ad::abs(beta[2] - beta[0]) + ad::abs(beta[2] - beta[1]));
        if (g.weights == WeightsTeno) {
            block_teno(g, K, gam, beta, tau, eps, 0, o);
            return;
        }
        for (int k = 0; k < K; ++k) w[k] = Num(gam[k]) * (Num(1) + cs_pow(tau / (beta[k] + eps), g.z_power));
        break;
    }
    default: {
        Num tau;
        if (K == 2) tau = (beta[1] - beta[0]) * (beta[1] - beta[0]);
        else {
            tau = Num(0.5) * (ad::abs(beta[2] - beta[0]) + ad::abs(beta[2] - beta[1]));
            tau *= tau;
        }
        for (int k = 0; k < K; ++k) w[k] = Num(gam[k]) * (Num(1) + tau / (beta[k] + eps));
        break;
    }
    }
    for (int k = 0; k < K; ++k) ws += w[k];
    for (int k = 0; k < K; ++k) o[k] = w[k] / ws;
}

// The effective weights W of the multi-resolution candidates q_1, q_2 (K =
// 2) and q_3 (K = 3) in the face density: the nonlinear weights of the
// nested p_l (mr_block_weights()) with beta_1 from the slopes of
// block_slopes() and the indicators b2, b3 of q_2, q_3.
template <class Num>
KOKKOS_INLINE_FUNCTION void mr_block_combination(const IxGrid& g, int K, const Num (*sl)[2], const int* ns, Num b2,
                                                 Num b3, Num eps, Num* W)
{
    const Num b1 = block_beta1_of(g, sl, ns, eps);
    const Scalar g12 = Scalar(1) / 11, g22 = Scalar(10) / 11;
    if (K == 2) {
        const Scalar gam[2] = {g12, g22};
        const Num beta[2] = {b1, b2};
        Num o[2];
        mr_block_weights(g, 2, gam, beta, eps, o);
        W[0] = o[0] - o[1] * Num(g12) / Num(g22);
        W[1] = o[1] / Num(g22);
        W[2] = 0;
        return;
    }
    const Scalar g13 = Scalar(1) / 111, g23 = Scalar(10) / 111, g33 = Scalar(100) / 111;
    const Scalar gam[3] = {g13, g23, g33};
    const Num beta[3] = {b1, b2, b3};
    Num o[3];
    mr_block_weights(g, 3, gam, beta, eps, o);
    W[2] = o[2] / Num(g33);
    W[1] = o[1] / Num(g22) - o[2] * Num(g23) / Num(g33 * g22);
    W[0] = o[0] - o[1] * Num(g12) / Num(g22) - o[2] * Num(g13) / Num(g33) + o[2] * Num(g23) * Num(g12) / Num(g33 * g22);
}

// The exact Jacobians of the block reconstructions (IxGrid::derivative):
// the nonlinear weights depend on the densities only through a few inputs
// (the indicators of the candidates, the slopes of beta_1 and the density of
// C in the epsilon floor of physical indicators), so they are differentiated
// in forward mode in those inputs and chained to the densities through the
// gradients of the inputs (quadratic forms of linear maps, differences).
inline constexpr int block_dual_n = 10;
using BlockDual = Dual<block_dual_n>;

// Calls f(q, x) with x = (M^T (H + H^T) c)_q, the gradient in the cell data
// val of the indicator c^T H c for coefficients c = M val (M m x ncell).
template <class F>
KOKKOS_INLINE_FUNCTION void block_quad_gradient(const Scalar* H, const Scalar* c, int m, const Scalar* M, int ncell,
                                                F&& f)
{
    Scalar hc[ix_block_coef];
    for (int i = 0; i < m; ++i) {
        Scalar r = 0;
        for (int j = 0; j < m; ++j) r += (H[i * m + j] + H[j * m + i]) * c[j];
        hc[i] = r;
    }
    for (int q = 0; q < ncell; ++q) {
        Scalar x = 0;
        for (int i = 0; i < m; ++i) x += M[i * ncell + q] * hc[i];
        f(q, x);
    }
}

// a^T (H + H^T) b for coefficient vectors a, b of length m.
KOKKOS_INLINE_FUNCTION Scalar block_quad_form(const Scalar* H, const Scalar* a, const Scalar* b, int m)
{
    Scalar s = 0;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) s += a[i] * (H[i * m + j] + H[j * m + i]) * b[j];
    return s;
}

// The weight derivatives of the block reconstructions (IxGrid::derivative 2
// to 6, the pencils' recon_weight_derivative(), recon_weight_second_derivative()
// and recon_hessian()). The face density and its derivatives along the
// product axes (the outputs phi: 0 the face, 1 + t the axis t) are sums
// sum_l W_l(x(v)) Q_l(v) of candidates Q_l linear in the densities v,
// weighted by functions W_l of a few inputs x (indicators: quadratic forms
// of linear maps of v; slopes and densities: linear in v). With fields
// z = v (0), w (the contracted form, 1) and o (the direction, 2):
// - cand(l, z, out): the values Q_l(z) of candidate l for each output,
//   times the outputs' weights (wf, wd);
// - spread(l, s): adds s times the weights of candidate l to the outputs;
// - gdot(i, z): grad x_i . z;
// - sgrad(i, c): adds c[phi] grad x_i to output phi;
// - shess(i, z, c): adds c[phi] (Hess x_i) z to output phi;
// - hbil(i, z1, z2): z1^T (Hess x_i) z2;
// - weights(x, W): the weights of the nl candidates at the inputs x.
// The weights are differentiated by forward mode over forward mode in the
// inputs (BlockDual2: the inner part along o, or w for mode 3), chained to
// v through the gradients and Hessians of the inputs:
// - 2: out = sum_l Q_l(w) grad W_l;
// - 3: out = sum_l (grad W_l . w) (weights of Q_l);
// - 4: out = sum_l Q_l(w) (Hess W_l) o;
// - 5: out = sum_l (o^T (Hess W_l) w) (weights of Q_l);
// - 6: out = (Hess f) o of the face density f = sum_l W_l Q_l(v):
//   sum_l [Q_l(v) (Hess W_l) o + Q_l(o) grad W_l + (grad W_l . o) (weights of Q_l)].
// with grad W_l = sum_i dW_l/dx_i grad x_i and
// (Hess W_l) o = sum_ij d2W_l/dx_i dx_j (grad x_j . o) grad x_i + sum_i dW_l/dx_i (Hess x_i) o.
using BlockDual2 = Dual2<block_dual_n>;
inline constexpr int block_cand_max = 15;

template <class Cand, class Spread, class Dot, class Grad, class Hess, class Bil, class Weights>
KOKKOS_INLINE_FUNCTION void block_weight_modes(const IxGrid& g, int nphi, int nl, int ni, const Scalar* x, Cand&& cand,
                                               Spread&& spread, Dot&& gdot, Grad&& sgrad, Hess&& shess, Bil&& hbil,
                                               Weights&& weights)
{
    const int mode = g.derivative;
    const int dirf = mode >= 4 ? 2 : (mode == 3 ? 1 : -1);
    BlockDual2 xi[block_dual_n];
    for (int i = 0; i < ni; ++i) {
        Dual<1> y(x[i]);
        if (dirf >= 0) y.d[0] = gdot(i, dirf);
        xi[i] = BlockDual2::input(y, i);
    }
    BlockDual2 W[block_cand_max];
    weights(xi, W);
    if (mode == 3) {
        for (int l = 0; l < nl; ++l) spread(l, W[l].v.d[0]);
        return;
    }
    if (mode == 5) {
        Scalar gw[block_dual_n], hb[block_dual_n];
        for (int i = 0; i < ni; ++i) {
            gw[i] = gdot(i, 1);
            hb[i] = hbil(i, 2, 1);
        }
        for (int l = 0; l < nl; ++l) {
            Scalar s = 0;
            for (int i = 0; i < ni; ++i) s += W[l].d[i].d[0] * gw[i] + W[l].d[i].v * hb[i];
            spread(l, s);
        }
        return;
    }
    // Modes 2, 4 and 6: the gradients (and Hessians along o) of the inputs,
    // weighted per output.
    const int cf = mode == 6 ? 0 : 1;
    Scalar cq[block_cand_max][3] = {}, co[block_cand_max][3] = {};
    for (int l = 0; l < nl; ++l) {
        cand(l, cf, cq[l]);
        if (mode == 6) cand(l, 2, co[l]);
    }
    for (int i = 0; i < ni; ++i) {
        Scalar G[3] = {0, 0, 0}, H[3] = {0, 0, 0};
        for (int l = 0; l < nl; ++l)
            for (int ph = 0; ph < nphi; ++ph) {
                const Scalar d1 = W[l].d[i].v;
                if (mode == 2) {
                    G[ph] += cq[l][ph] * d1;
                    continue;
                }
                G[ph] += cq[l][ph] * W[l].d[i].d[0];
                H[ph] += cq[l][ph] * d1;
                if (mode == 6) G[ph] += co[l][ph] * d1;
            }
        sgrad(i, G);
        if (mode != 2) shess(i, 2, H);
    }
    if (mode == 6)
        for (int l = 0; l < nl; ++l) spread(l, W[l].v.d[0]);
}

// The limited linear reconstruction on the 3^n block (ReconLimited on
// ExtrusionStencil::Block): the linear polynomial p(x) = v_C + G . x in the
// index coordinates centred at the cell C at jC, exact on C and fitted in
// the least-squares sense to the other cells of the 3^n block (shifted
// inward at walls; upstream beyond a wall the exterior densities as inflow
// data), with its slope limited by a factor phi in [0, 1] (the densities
// read are the reference ones, as for every limiter), Barth and Jespersen's
// (AIAA 89-0366): phi = min over the 2^n vertices x_v of C of min(1, (M -
// v_C) / D_v) for increments D_v = G . x_v > 0 ((m - v_C) / D_v for D_v <
// 0), with M and m the largest and smallest densities of the block.
// Vertices on a wall that shifted the block are left out (the gradient
// extrapolates there, as the one-sided slopes of the pencils).
// Adds the face value v_C + phi G_b sigma / 2 (times wf) and twice the
// derivative phi G_t along each product axis (times wd); returns the plan
// index of C.
KOKKOS_INLINE_FUNCTION int block_side_limited(const IxGrid& g, const IxDir& d, int c, const int* jC, int sigma,
                                              const Scalar* A, const Scalar* AE, const Scalar* ma,
                                              Scalar wf, Scalar wd, BlockPlan& P)
{
    const BlockRange range = block_range(g, d, sigma);
    int sb[3] = {0, 0, 0};
    for (int a = 0; a < g.n; ++a) sb[a] = block_shift(range, a, jC[a], 1);
    const int base = P.ncell, cells = g.blk_ncell[1];
    int off[27][3];
    bool ok[27];
    for (int q = 0; q < cells; ++q) {
        int jdx[3] = {jC[0], jC[1], jC[2]}, rest = q;
        off[q][0] = off[q][1] = off[q][2] = 0;
        for (int a = 0; a < g.n; ++a) {
            off[q][a] = sb[a] - 1 + rest % 3;
            jdx[a] += off[q][a];
            rest /= 3;
        }
        const int m = base + q;
        P.ext[m] = 0;
        P.lam[m] = 0;
        P.dlam[0][m] = 0;
        P.dlam[1][m] = 0;
        P.aidx[m] = -1;
        P.ainv[m] = 0;
        P.v[m] = 0;
        ok[q] = false;
        if (!in_box(g.al, jdx)) continue;
        ok[q] = true;
        if (!block_inside(g, d, d.b, jdx[d.b])) {
            P.ext[m] = 1;
            P.v[m] = AE ? clipped_exterior(g, d, jdx, c, AE, ma) : Scalar(0);
            continue;
        }
        const int idx = g.al.index(jdx[0], jdx[1], jdx[2], d.a_slot[c]);
        P.aidx[m] = idx;
        P.ainv[m] = Scalar(1) / ma[g.mal.index(jdx[0], jdx[1], jdx[2], d.ma_slot)];
        P.v[m] = A ? A[idx] * P.ainv[m] : Scalar(0);
    }
    P.ncell += cells;
    int qc = 0;
    for (int a = g.n - 1; a >= 0; --a) qc = qc * 3 + (1 - sb[a]);
    const int mc = base + qc;
    const Scalar vc = P.v[mc];
    // Least squares: N G = sum_q o_q (v_q - v_C), N = sum_q o_q o_q^T; the
    // weights of cell q in G are N^{-1} o_q.
    Scalar N[3][3] = {}, Ni[3][3] = {};
    for (int q = 0; q < cells; ++q) {
        if (!ok[q] || q == qc) continue;
        for (int a = 0; a < g.n; ++a)
            for (int e = 0; e < g.n; ++e) N[a][e] += Scalar(off[q][a] * off[q][e]);
    }
    for (int a = 0; a < 3; ++a) Ni[a][a] = 1;
    if (g.n == 1) Ni[0][0] = Scalar(1) / N[0][0];
    else if (g.n == 2) {
        const Scalar det = N[0][0] * N[1][1] - N[0][1] * N[1][0];
        Ni[0][0] = N[1][1] / det;
        Ni[1][1] = N[0][0] / det;
        Ni[0][1] = -N[0][1] / det;
        Ni[1][0] = -N[1][0] / det;
    } else {
        const Scalar c00 = N[1][1] * N[2][2] - N[1][2] * N[2][1], c01 = N[1][2] * N[2][0] - N[1][0] * N[2][2],
                     c02 = N[1][0] * N[2][1] - N[1][1] * N[2][0];
        const Scalar det = N[0][0] * c00 + N[0][1] * c01 + N[0][2] * c02;
        Ni[0][0] = c00 / det;
        Ni[1][0] = c01 / det;
        Ni[2][0] = c02 / det;
        Ni[0][1] = (N[0][2] * N[2][1] - N[0][1] * N[2][2]) / det;
        Ni[1][1] = (N[0][0] * N[2][2] - N[0][2] * N[2][0]) / det;
        Ni[2][1] = (N[0][1] * N[2][0] - N[0][0] * N[2][1]) / det;
        Ni[0][2] = (N[0][1] * N[1][2] - N[0][2] * N[1][1]) / det;
        Ni[1][2] = (N[0][2] * N[1][0] - N[0][0] * N[1][2]) / det;
        Ni[2][2] = (N[0][0] * N[1][1] - N[0][1] * N[1][0]) / det;
    }
    auto weight = [&](int a, int q) {
        Scalar s = 0;
        for (int e = 0; e < g.n; ++e) s += Ni[a][e] * Scalar(off[q][e]);
        return s;
    };
    Scalar G[3] = {0, 0, 0};
    for (int q = 0; q < cells; ++q) {
        if (!ok[q] || q == qc) continue;
        for (int a = 0; a < g.n; ++a) G[a] += weight(a, q) * (P.v[base + q] - vc);
    }
    // The limiter over the 2^n vertices of C.
    // (iM, im: the cells of the bounds, for the derivative.)
    Scalar M = vc, m = vc;
    int iM = mc, im = mc;
    for (int q = 0; q < cells; ++q)
        if (ok[q]) {
            if (P.v[base + q] > M) iM = base + q;
            if (P.v[base + q] < m) im = base + q;
            M = Kokkos::max(M, P.v[base + q]);
            m = Kokkos::min(m, P.v[base + q]);
        }
    Scalar phi = 1;
    // The derivative (IxGrid::derivative): the vertex that sets phi, the cell
    // of its bound and the derivatives of phi in the bound's distance dp and
    // in the increment D (zero where phi is 1 or clipped at 0).
    int pv = -1, pcell = mc;
    Scalar pdp = 0, pdD = 0, pdp0 = 0, pD0 = 0;
    bool pact = false;
    for (int v = 0; v < (1 << g.n); ++v) {
        Scalar D = 0;
        for (int a = 0; a < g.n; ++a) D += G[a] * Scalar(((v >> a) & 1) ? 0.5 : -0.5);
        // A vertex on a wall that shifted the block (no cells beyond it): the
        // gradient extrapolates there unlimited, as the one-sided slopes of the
        // pencils do next to a wall.
        bool wall = false;
        for (int a = 0; a < g.n; ++a)
            if ((sb[a] > 0 && !((v >> a) & 1)) || (sb[a] < 0 && ((v >> a) & 1))) wall = true;
        if (D == Scalar(0) || wall) continue;
        const Scalar dp = D > Scalar(0) ? M - vc : m - vc;
        auto limiter = [&](auto x, auto y) {
            using Num = decltype(x);
            return ad::min(Num(1), x / y);
        };
        const Scalar f = limiter(dp, D);
        const Scalar fc = Kokkos::max(Scalar(0), f);
        if (g.derivative && fc < phi) {
            pv = v;
            pcell = D > Scalar(0) ? iM : im;
            pdp = pdD = 0;
            pdp0 = dp;
            pD0 = D;
            pact = f > Scalar(0);
            if (f > Scalar(0)) {
                const Dual<2> fd = limiter(Dual<2>::input(dp, 0), Dual<2>::input(D, 1));
                pdp = fd.d[0];
                pdD = fd.d[1];
            }
        }
        phi = Kokkos::min(phi, fc);
    }
    if (g.derivative >= 2) {
        // The weight derivatives (block_weight_modes()): one candidate, the slope term G(v) . (the face
        // offset, the product axes), weighted by phi(dp, D) of the active vertex; both inputs are linear in
        // v. Fixed where no vertex limits (phi 1) or phi is clipped at 0.
        if (pv < 0 || !pact) return mc;
        auto field = [&](int z, int m) {
            if (z == 0) return P.v[m];
            if (P.aidx[m] < 0) return Scalar(0);
            return P.ainv[m] * (z == 1 ? g.wform : g.wdir)[P.aidx[m]];
        };
        // The slope term's weights of cell q (minus their sum at C) per output.
        auto coefs = [&](int q, Scalar* c) {
            c[0] = wf * Scalar(0.5) * Scalar(sigma) * weight(d.b, q);
            for (int t = 0; t < P.nax; ++t) c[1 + t] = Scalar(2) * wd * weight(P.pax[t], q);
        };
        auto add = [&](int m, const Scalar* c, Scalar x) {
            P.lam[m] += c[0] * x;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += c[1 + t] * x;
        };
        auto cand = [&](int, int z, Scalar* out) {
            out[0] = out[1] = out[2] = 0;
            const Scalar zc = field(z, mc);
            for (int q = 0; q < cells; ++q) {
                if (!ok[q] || q == qc) continue;
                Scalar c[3];
                coefs(q, c);
                const Scalar x = field(z, base + q) - zc;
                for (int ph = 0; ph <= P.nax; ++ph) out[ph] += c[ph] * x;
            }
        };
        auto spread = [&](int, Scalar sv) {
            if (sv == Scalar(0)) return;
            for (int q = 0; q < cells; ++q) {
                if (!ok[q] || q == qc) continue;
                Scalar c[3];
                coefs(q, c);
                add(base + q, c, sv);
                add(mc, c, -sv);
            }
        };
        // D's weight of cell q: the slope weights at the active vertex.
        auto xq = [&](int q) {
            Scalar x = 0;
            for (int a = 0; a < g.n; ++a) x += weight(a, q) * Scalar(((pv >> a) & 1) ? 0.5 : -0.5);
            return x;
        };
        auto linear = [&](int i, auto&& f) {
            if (i == 0) {
                f(pcell, Scalar(1));
                f(mc, Scalar(-1));
                return;
            }
            for (int q = 0; q < cells; ++q) {
                if (!ok[q] || q == qc) continue;
                const Scalar x = xq(q);
                f(base + q, x);
                f(mc, -x);
            }
        };
        auto gdot = [&](int i, int z) {
            Scalar sv = 0;
            linear(i, [&](int m, Scalar x) { sv += x * field(z, m); });
            return sv;
        };
        auto sgrad = [&](int i, const Scalar* c) { linear(i, [&](int m, Scalar x) { add(m, c, x); }); };
        auto shess = [](int, int, const Scalar*) {};
        auto hbil = [](int, int, int) { return Scalar(0); };
        const Scalar xin[2] = {pdp0, pD0};
        auto weights = [&](const BlockDual2* x, BlockDual2* Wo) { Wo[0] = ad::min(BlockDual2(1), x[0] / x[1]); };
        block_weight_modes(g, 1 + P.nax, 1, 2, xin, cand, spread, gdot, sgrad, shess, hbil, weights);
        return mc;
    }
    // Spread: face value v_C + phi G_b sigma / 2, twice the derivative phi G_t.
    const Scalar hf = wf * phi * Scalar(0.5) * Scalar(sigma);
    P.lam[mc] += wf;
    for (int q = 0; q < cells; ++q) {
        if (!ok[q] || q == qc) continue;
        const Scalar wb = weight(d.b, q);
        P.lam[base + q] += hf * wb;
        P.lam[mc] -= hf * wb;
        for (int t = 0; t < P.nax; ++t) {
            const Scalar wt = Scalar(2) * wd * phi * weight(P.pax[t], q);
            P.dlam[t][base + q] += wt;
            P.dlam[t][mc] -= wt;
        }
    }
    if (g.derivative == 1 && pv >= 0) {
        // The derivative of phi in v (the branch of the active vertex):
        // pdp grad dp + pdD grad D with dp the bound minus v_C and D = G . x_v,
        // times the slope terms of the face density and its derivatives.
        auto add = [&](int m, Scalar x) {
            P.lam[m] += wf * Scalar(0.5) * Scalar(sigma) * G[d.b] * x;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += Scalar(2) * wd * G[P.pax[t]] * x;
        };
        add(pcell, pdp);
        add(mc, -pdp);
        for (int q = 0; q < cells; ++q) {
            if (!ok[q] || q == qc) continue;
            Scalar x = 0;
            for (int a = 0; a < g.n; ++a) x += weight(a, q) * Scalar(((pv >> a) & 1) ? 0.5 : -0.5);
            add(base + q, pdD * x);
            add(mc, -pdD * x);
        }
    }
    return mc;
}

// Adds to P the reconstruction from the cell at jC at its face sigma / 2
// along b: wf times the face density into lam and wd times twice its
// derivative along each product axis into dlam. BlockUpwind: q_1 (the
// derivative from q_2); BlockLinear: q_2; BlockWeno3 and BlockWeno5: the
// multi-resolution WENO combinations of {q_1, q_2} and {q_1, q_2, q_3}. Returns the plan index of the cell at jC.
KOKKOS_INLINE_FUNCTION int block_side(const IxGrid& g, const IxDir& d, int c, const int* jC, int sigma, int mode,
                                       Scalar eps, const Scalar* A, const Scalar* AE, const Scalar* ma, Scalar wf,
                                       Scalar wd, BlockPlan& P)
{
    if (mode == BlockLimited) return block_side_limited(g, d, c, jC, sigma, A, AE, ma, wf, wd, P);
    const BlockRange range = block_range(g, d, sigma);
    const int Lb = mode == BlockWeno5 ? 2 : 1, w = 2 * Lb + 1;
    int sb[3] = {0, 0, 0}, s1[3] = {0, 0, 0};
    for (int a = 0; a < g.n; ++a) {
        sb[a] = block_shift(range, a, jC[a], Lb);
        s1[a] = block_shift(range, a, jC[a], 1);
    }
    const int base = P.ncell, cells = g.blk_ncell[Lb];
    for (int q = 0; q < cells; ++q) {
        int jdx[3] = {jC[0], jC[1], jC[2]}, rest = q;
        for (int a = 0; a < g.n; ++a) {
            jdx[a] += sb[a] - Lb + rest % w;
            rest /= w;
        }
        const int m = base + q;
        P.ext[m] = 0;
        P.lam[m] = 0;
        P.dlam[0][m] = 0;
        P.dlam[1][m] = 0;
        if (!in_box(g.al, jdx)) {
            P.aidx[m] = -1;
            P.ainv[m] = 0;
            P.v[m] = 0;
            continue;
        }
        if (!block_inside(g, d, d.b, jdx[d.b])) {
            // Beyond the wall upstream: the exterior density (zero without exterior values).
            P.aidx[m] = -1;
            P.ainv[m] = 0;
            P.ext[m] = 1;
            P.v[m] = AE ? clipped_exterior(g, d, jdx, c, AE, ma) : Scalar(0);
            continue;
        }
        const int idx = g.al.index(jdx[0], jdx[1], jdx[2], d.a_slot[c]);
        P.aidx[m] = idx;
        P.ainv[m] = Scalar(1) / ma[g.mal.index(jdx[0], jdx[1], jdx[2], d.ma_slot)];
        P.v[m] = A ? A[idx] * P.ainv[m] : Scalar(0);
    }
    P.ncell += cells;
    auto at = [&](const int* o) {
        int q = 0, f = 1;
        for (int a = 0; a < g.n; ++a, f *= w) q += (o[a] - sb[a] + Lb) * f;
        return base + q;
    };
    const int zero[3] = {0, 0, 0};
    const int mc = at(zero);
    // The densities the indicators read: the reference densities, or with
    // IndicatorSpace::Physical the physical ones (exterior data take the
    // ratio of the cell C).
    const Scalar rc = g.ind && P.aidx[mc] >= 0 ? indicator_ratio(g, P.aidx[mc]) : Scalar(1);
    auto val = [&](int m) {
        if (!g.ind) return P.v[m];
        return P.v[m] * (P.aidx[m] >= 0 ? indicator_ratio(g, P.aidx[m]) : rc);
    };
    const unsigned emask = d.alpha_dual ? (~d.a_mask & ((1u << g.n) - 1u)) : d.a_mask;
    // Level 1: q_2 on the 3^n block shifted by s1.
    const int nc1 = g.blk_ncoef[1], ncell1 = g.blk_ncell[1];
    const Scalar* M1 = g.blk + g.blk_off[(emask * 3 + 1) * ix_block_codes + block_code_dev(s1, g.n)];
    int idx1[27];
    for (int q = 0; q < ncell1; ++q) {
        int o[3] = {0, 0, 0}, rest = q;
        for (int a = 0; a < g.n; ++a) {
            o[a] = s1[a] - 1 + rest % 3;
            rest /= 3;
        }
        idx1[q] = at(o);
    }
    Scalar c2[ix_block_coef] = {}, c3[ix_block_coef] = {};
    for (int i = 0; i < nc1; ++i) {
        Scalar s = 0;
        for (int q = 0; q < ncell1; ++q) s += M1[i * ncell1 + q] * val(idx1[q]);
        c2[i] = s;
    }
    const int nc2 = g.blk_ncoef[2], ncell2 = g.blk_ncell[2];
    const Scalar* M2 = nullptr;
    if (mode == BlockWeno5) {
        M2 = g.blk + g.blk_off[(emask * 3 + 2) * ix_block_codes + block_code_dev(sb, g.n)];
        for (int i = 0; i < nc2; ++i) {
            Scalar s = 0;
            for (int q = 0; q < ncell2; ++q) s += M2[i * ncell2 + q] * val(base + q);
            c3[i] = s;
        }
    }
    // Effective weights of q_1, q_2, q_3 in the face density and its derivatives.
    Scalar W[3] = {0, 0, 0}, Wd[3] = {0, 0, 0};
    BlockSlopes S;
    BlockDual WD[3];
    // The inputs of the weights (beta_2, beta_3, the density of C and the epsilon before its floor).
    Scalar b2 = 0, b3 = 0, vc = 0;
    const Scalar eps0 = eps;
    const int K = mode == BlockWeno5 ? 3 : 2;
    if (g.derivative >= 2 && (mode == BlockUpwind || mode == BlockLinear)) return mc; // fixed weights
    if (mode == BlockUpwind) {
        W[0] = 1;
        Wd[1] = 1;
    } else if (mode == BlockLinear) {
        W[1] = Wd[1] = 1;
    } else {
        vc = val(mc);
        if (g.ind) eps = indicator_floor(eps, Kokkos::abs(vc));
        block_slopes(g, range, jC, mc, at, val, S);
        // beta_2 and beta_3 measure q_2 and q_3: the indicators of the hierarchical p_2 and p_3
        // differ from beta_1 by O(h^2) relative on smooth data, which lets the weights leave the
        // linear ones at O(h^2) (order 3.7 instead of 5 on 1D 0-forms, 64 to 128 cells).
        b2 = block_quad(g.blk + g.blk_h1, c2, nc1);
        b3 = mode == BlockWeno5 ? block_quad(g.blk + g.blk_h2, c3, nc2) : Scalar(0);
        mr_block_combination(g, K, S.sl, S.ns, b2, b3, eps, W);
        for (int l = 0; l < 3; ++l) Wd[l] = W[l];
        if (g.derivative == 1) {
            // The weights as functions of beta_2, beta_3, the slopes of beta_1 and the
            // density of C (the epsilon floor of physical indicators).
            BlockDual sl[3][2];
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < 2; ++k) sl[a][k] = BlockDual::input(S.sl[a][k], 2 + 2 * a + k);
            const BlockDual e = g.ind ? indicator_floor(BlockDual(eps0), ad::abs(BlockDual::input(vc, 8)))
                                      : BlockDual(eps);
            mr_block_combination(g, K, sl, S.ns, BlockDual::input(b2, 0), BlockDual::input(b3, 1), e, WD);
        }
    }
    const int ncf = mode == BlockWeno5 ? nc2 : nc1;
    Scalar ef[ix_block_coef], ed[2][ix_block_coef];
    for (int i = 0; i < ncf; ++i) {
        ef[i] = block_functional(g, i, d.b, sigma, d.t_span, -1);
        for (int t = 0; t < P.nax; ++t) ed[t][i] = Scalar(2) * block_functional(g, i, d.b, sigma, d.t_span, P.pax[t]);
    }
    // d val(m) / d v(m): the ratio of the physical indicators.
    auto ratio = [&](int m) { return g.ind ? (P.aidx[m] >= 0 ? indicator_ratio(g, P.aidx[m]) : rc) : Scalar(1); };
    if (g.derivative >= 2) {
        // The weight derivatives (block_weight_modes()): candidates q_1 = v_C, q_2 (cells idx1, map M1) and
        // q_3 (cells base + q, map M2); inputs beta_2, beta_3 (quadratic), the slopes of beta_1 and the
        // density of C (linear).
        auto field = [&](int z, int m) {
            if (z == 0) return P.v[m];
            if (P.aidx[m] < 0) return Scalar(0);
            return P.ainv[m] * (z == 1 ? g.wform : g.wdir)[P.aidx[m]];
        };
        const int nl = M2 ? 3 : 2;
        auto cell_of = [&](int l, int q) { return l == 1 ? idx1[q] : base + q; };
        auto cand = [&](int l, int z, Scalar* out) {
            out[0] = out[1] = out[2] = 0;
            if (l == 0) {
                out[0] = wf * field(z, mc);
                return;
            }
            const Scalar* M = l == 1 ? M1 : M2;
            const int nc = l == 1 ? nc1 : nc2, ncell = l == 1 ? ncell1 : ncell2;
            for (int q = 0; q < ncell; ++q) {
                const Scalar x = field(z, cell_of(l, q));
                if (x == Scalar(0)) continue;
                for (int i = 0; i < nc; ++i) {
                    const Scalar mq = M[i * ncell + q] * x;
                    out[0] += wf * ef[i] * mq;
                    for (int t = 0; t < P.nax; ++t) out[1 + t] += wd * ed[t][i] * mq;
                }
            }
        };
        auto spread = [&](int l, Scalar sv) {
            if (sv == Scalar(0)) return;
            if (l == 0) {
                P.lam[mc] += wf * sv;
                return;
            }
            const Scalar* M = l == 1 ? M1 : M2;
            const int nc = l == 1 ? nc1 : nc2, ncell = l == 1 ? ncell1 : ncell2;
            for (int q = 0; q < ncell; ++q) {
                Scalar f = 0, dd[2] = {0, 0};
                for (int i = 0; i < nc; ++i) {
                    const Scalar mq = M[i * ncell + q];
                    f += ef[i] * mq;
                    for (int t = 0; t < P.nax; ++t) dd[t] += ed[t][i] * mq;
                }
                const int m = cell_of(l, q);
                P.lam[m] += wf * sv * f;
                for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += wd * sv * dd[t];
            }
        };
        auto add = [&](int m, const Scalar* c, Scalar x) {
            P.lam[m] += c[0] * x;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += c[1 + t] * x;
        };
        // The quadratic inputs 0 (beta_2) and 1 (beta_3): coefficients of a field.
        auto quad_coefs = [&](int i, int z, Scalar* cz) {
            const Scalar* M = i == 0 ? M1 : M2;
            const int nc = i == 0 ? nc1 : nc2, ncell = i == 0 ? ncell1 : ncell2;
            for (int j = 0; j < nc; ++j) {
                Scalar sv = 0;
                for (int q = 0; q < ncell; ++q) {
                    const int m = cell_of(i + 1, q);
                    sv += M[j * ncell + q] * ratio(m) * field(z, m);
                }
                cz[j] = sv;
            }
        };
        auto quad = [&](int i) { return i == 0 || (i == 1 && M2); };
        auto H = [&](int i) { return g.blk + (i == 0 ? g.blk_h1 : g.blk_h2); };
        auto ncq = [&](int i) { return i == 0 ? nc1 : nc2; };
        // The linear inputs: slope k along a (2 + 2 a + k) and the density of C (8).
        auto linear = [&](int i, auto&& f) {
            if (i == 8) {
                if (g.ind) f(mc, ratio(mc));
                return;
            }
            const int a = (i - 2) / 2, k = (i - 2) % 2;
            if (a >= g.n || k >= S.ns[a] || (k == 0 && S.sgn[a][0] == 0)) return;
            const Scalar sg = Scalar(S.sgn[a][k]);
            f(S.cell[a][k], sg * ratio(S.cell[a][k]));
            f(mc, -sg * ratio(mc));
        };
        auto gdot = [&](int i, int z) {
            if (quad(i)) {
                Scalar cz[ix_block_coef];
                quad_coefs(i, z, cz);
                return block_quad_form(H(i), cz, i == 0 ? c2 : c3, ncq(i));
            }
            if (i < 2) return Scalar(0);
            Scalar sv = 0;
            linear(i, [&](int m, Scalar x) { sv += x * field(z, m); });
            return sv;
        };
        auto sgrad = [&](int i, const Scalar* c) {
            if (quad(i)) {
                block_quad_gradient(H(i), i == 0 ? c2 : c3, ncq(i), i == 0 ? M1 : M2, i == 0 ? ncell1 : ncell2,
                                    [&](int q, Scalar x) {
                                        const int m = cell_of(i + 1, q);
                                        add(m, c, x * ratio(m));
                                    });
                return;
            }
            if (i >= 2) linear(i, [&](int m, Scalar x) { add(m, c, x); });
        };
        auto shess = [&](int i, int z, const Scalar* c) {
            if (!quad(i)) return;
            Scalar cz[ix_block_coef];
            quad_coefs(i, z, cz);
            block_quad_gradient(H(i), cz, ncq(i), i == 0 ? M1 : M2, i == 0 ? ncell1 : ncell2, [&](int q, Scalar x) {
                const int m = cell_of(i + 1, q);
                add(m, c, x * ratio(m));
            });
        };
        auto hbil = [&](int i, int z1, int z2) {
            if (!quad(i)) return Scalar(0);
            Scalar a1[ix_block_coef], a2[ix_block_coef];
            quad_coefs(i, z1, a1);
            quad_coefs(i, z2, a2);
            return block_quad_form(H(i), a1, a2, ncq(i));
        };
        Scalar xin[9] = {b2, b3, 0, 0, 0, 0, 0, 0, vc};
        for (int a = 0; a < 3; ++a)
            for (int k = 0; k < 2; ++k) xin[2 + 2 * a + k] = S.sl[a][k];
        auto weights = [&](const BlockDual2* x, BlockDual2* Wo) {
            BlockDual2 sl[3][2];
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < 2; ++k) sl[a][k] = x[2 + 2 * a + k];
            const BlockDual2 e = g.ind ? indicator_floor(BlockDual2(eps0), ad::abs(x[8])) : BlockDual2(eps);
            mr_block_combination(g, K, sl, S.ns, x[0], x[1], e, Wo);
        };
        block_weight_modes(g, 1 + P.nax, nl, 9, xin, cand, spread, gdot, sgrad, shess, hbil, weights);
        return mc;
    }
    // Spread over the cells.
    P.lam[mc] += wf * W[0];
    if (W[1] != Scalar(0) || Wd[1] != Scalar(0))
        for (int q = 0; q < ncell1; ++q) {
            Scalar f = 0, dd[2] = {0, 0};
            for (int i = 0; i < nc1; ++i) {
                const Scalar mq = M1[i * ncell1 + q];
                f += ef[i] * mq;
                for (int t = 0; t < P.nax; ++t) dd[t] += ed[t][i] * mq;
            }
            P.lam[idx1[q]] += wf * W[1] * f;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][idx1[q]] += wd * Wd[1] * dd[t];
        }
    if (M2 && (W[2] != Scalar(0) || Wd[2] != Scalar(0)))
        for (int q = 0; q < ncell2; ++q) {
            Scalar f = 0, dd[2] = {0, 0};
            for (int i = 0; i < nc2; ++i) {
                const Scalar mq = M2[i * ncell2 + q];
                f += ef[i] * mq;
                for (int t = 0; t < P.nax; ++t) dd[t] += ed[t][i] * mq;
            }
            P.lam[base + q] += wf * W[2] * f;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][base + q] += wd * Wd[2] * dd[t];
        }
    if (g.derivative == 1 && mode != BlockUpwind && mode != BlockLinear) {
        // The derivative of the face density sum_l W_l(v) q_l(v) (and of its
        // derivatives) in v: the weights above plus sum_l q_l grad W_l, with
        // grad W_l = sum_k dW_l/dx_k grad x_k through the inputs x of the
        // weights (BlockDual).
        Scalar fl[3] = {P.v[mc], 0, 0}, dl[2][3] = {};
        for (int q = 0; q < ncell1; ++q)
            for (int i = 0; i < nc1; ++i) {
                const Scalar mv = M1[i * ncell1 + q] * P.v[idx1[q]];
                fl[1] += ef[i] * mv;
                for (int t = 0; t < P.nax; ++t) dl[t][1] += ed[t][i] * mv;
            }
        if (M2)
            for (int q = 0; q < ncell2; ++q)
                for (int i = 0; i < nc2; ++i) {
                    const Scalar mv = M2[i * ncell2 + q] * P.v[base + q];
                    fl[2] += ef[i] * mv;
                    for (int t = 0; t < P.nax; ++t) dl[t][2] += ed[t][i] * mv;
                }
        Scalar gl[block_dual_n] = {}, gd[2][block_dual_n] = {};
        for (int k = 0; k < block_dual_n; ++k)
            for (int l = 0; l < 3; ++l) {
                gl[k] += wf * fl[l] * WD[l].d[k];
                for (int t = 0; t < P.nax; ++t) gd[t][k] += wd * dl[t][l] * WD[l].d[k];
            }
        auto add = [&](int m, int k, Scalar x) {
            P.lam[m] += gl[k] * x;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += gd[t][k] * x;
        };
        // beta_2 = c2^T H1 c2 with c2 = M1 val: grad = M1^T (H1 + H1^T) c2.
        block_quad_gradient(g.blk + g.blk_h1, c2, nc1, M1, ncell1, [&](int q, Scalar x) {
            add(idx1[q], 0, x * ratio(idx1[q]));
        });
        if (M2)
            block_quad_gradient(g.blk + g.blk_h2, c3, nc2, M2, ncell2, [&](int q, Scalar x) {
                add(base + q, 1, x * ratio(base + q));
            });
        for (int a = 0; a < g.n; ++a)
            for (int k = 0; k < 2; ++k) {
                if (k >= S.ns[a] || (k == 0 && S.sgn[a][0] == 0)) continue;
                const Scalar sg = Scalar(S.sgn[a][k]);
                add(S.cell[a][k], 2 + 2 * a + k, sg * ratio(S.cell[a][k]));
                add(mc, 2 + 2 * a + k, -sg * ratio(mc));
            }
        if (g.ind) add(mc, 8, ratio(mc));
    }
    return mc;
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
template <class Num>
KOKKOS_INLINE_FUNCTION void dk_block_weights(const IxGrid& g, int ns, const Num* sigma, Num eps, Num* o)
{
    Scalar lam[15];
    for (int s = 0; s < ns; ++s) lam[s] = s == 0 ? dk_central_weight : Scalar(1);
    Num tau = 0;
    for (int s = 1; s < ns; ++s) tau += ad::abs(sigma[s] - sigma[0]);
    tau /= Num(Scalar(ns > 1 ? ns - 1 : 1));
    Num sum = 0;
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
            o[s] = Num(lam[s]) * (Num(1) + cs_pow(tau / (sigma[s] + eps), g.z_power));
            sum += o[s];
        }
        break;
    default:
        for (int s = 0; s < ns; ++s) {
            const Num sg = sigma[s] + eps;
            Num den = 1;
            for (int r = 0; r < dk_power; ++r) den *= sg;
            o[s] = Num(lam[s]) / den;
            sum += o[s];
        }
        break;
    }
    for (int s = 0; s < ns; ++s) o[s] /= sum;
}

KOKKOS_INLINE_FUNCTION int block_side_directional(const IxGrid& g, const IxDir& d, int c, const int* jC, int sigma,
                                                   int L, Scalar eps, const Scalar* A, const Scalar* AE,
                                                   const Scalar* ma, Scalar wf, Scalar wd, BlockPlan& P)
{
    const BlockRange range = block_range(g, d, sigma);
    const int w = 2 * L + 1;
    // Index of offset o (in -2L..2L per axis) in the plan, or -1 before it
    // is gathered; the map P.where is keyed by the offset from P.org (both
    // sides of a face share it).
    auto cell_of = [&](const int* o) {
        int key = 0, f = 1;
        for (int a = 0; a < g.n; ++a, f *= ix_dk_span) key += (o[a] + jC[a] - P.org[a] + ix_dk_span / 2) * f;
        if (P.where[key] >= 0) return int(P.where[key]);
        const int m = P.ncell++;
        P.where[key] = static_cast<short>(m);
        int jdx[3] = {jC[0], jC[1], jC[2]};
        for (int a = 0; a < g.n; ++a) jdx[a] += o[a];
        P.ext[m] = 0;
        P.lam[m] = 0;
        P.dlam[0][m] = 0;
        P.dlam[1][m] = 0;
        if (!in_box(g.al, jdx)) {
            P.aidx[m] = -1;
            P.ainv[m] = 0;
            P.v[m] = 0;
        } else if (!block_inside(g, d, d.b, jdx[d.b])) {
            P.aidx[m] = -1;
            P.ainv[m] = 0;
            P.ext[m] = 1;
            P.v[m] = AE ? clipped_exterior(g, d, jdx, c, AE, ma) : Scalar(0);
        } else {
            const int idx = g.al.index(jdx[0], jdx[1], jdx[2], d.a_slot[c]);
            P.aidx[m] = idx;
            P.ainv[m] = Scalar(1) / ma[g.mal.index(jdx[0], jdx[1], jdx[2], d.ma_slot)];
            P.v[m] = A ? A[idx] * P.ainv[m] : Scalar(0);
        }
        return m;
    };
    const int zero[3] = {0, 0, 0};
    const int mcd = cell_of(zero); // the upwind cell first
    // IndicatorSpace::Physical: the indicators read physical densities
    // (exterior data with the ratio of the cell C).
    const Scalar rcd = g.ind && P.aidx[mcd] >= 0 ? indicator_ratio(g, P.aidx[mcd]) : Scalar(1);
    const Scalar eps0 = eps;
    if (g.ind) eps = indicator_floor(eps, Kokkos::abs(P.v[mcd] * rcd));
    const unsigned emask = d.alpha_dual ? (~d.a_mask & ((1u << g.n) - 1u)) : d.a_mask;
    const int nc = g.blk_ncoef[L], ncell = g.blk_ncell[L];
    const Scalar* H = g.blk + (L == 2 ? g.blk_h2 : g.blk_h1);
    Scalar ef[ix_block_coef], ed[2][ix_block_coef];
    for (int i = 0; i < nc; ++i) {
        ef[i] = block_functional(g, i, d.b, sigma, d.t_span, -1);
        for (int t = 0; t < P.nax; ++t) ed[t][i] = Scalar(2) * block_functional(g, i, d.b, sigma, d.t_span, P.pax[t]);
    }
    // Candidate s: shift, coefficients and indicator; then the weights and
    // the spread. The one-sided candidates are the 2n blocks shifted by +-L
    // along one axis (Directional) or the 2^n sector blocks shifted by +-L
    // along every axis (Sector), clamped to the shifts that stay in range.
    const bool sectors = g.blk_dir == 2;
    const int ns = 1 + (sectors ? (1 << g.n) : 2 * g.n);
    Scalar ind[15], omega[15];
    Scalar coef[15][ix_block_coef];
    int shifts[15][3];
    for (int s = 0; s < ns; ++s) {
        int* sh = shifts[s];
        for (int a = 0; a < 3; ++a) sh[a] = a < g.n ? block_shift(range, a, jC[a], L) : 0;
        for (int a = 0; a < g.n && s > 0; ++a) {
            int dir = 0;
            if (sectors) dir = ((s - 1) >> a) & 1 ? 1 : -1;
            else if ((s - 1) / 2 == a) dir = (s - 1) % 2 == 0 ? -1 : 1;
            if (dir == 0) continue;
            const int lo = Kokkos::max(-L, range.lo[a] - jC[a] + L), hi = Kokkos::min(L, range.hi[a] - jC[a] - L);
            sh[a] = Kokkos::min(Kokkos::max(dir * L, lo), hi);
        }
        const Scalar* M = g.blk + g.blk_off[(emask * 3 + L) * ix_block_codes + block_code_dev(sh, g.n)];
        Scalar* cs = coef[s];
        for (int i = 0; i < nc; ++i) cs[i] = 0;
        for (int q = 0; q < ncell; ++q) {
            int o[3] = {0, 0, 0}, rest = q;
            for (int a = 0; a < g.n; ++a) {
                o[a] = sh[a] - L + rest % w;
                rest /= w;
            }
            const int m = cell_of(o);
            Scalar x = P.v[m];
            if (g.ind) x *= P.aidx[m] >= 0 ? indicator_ratio(g, P.aidx[m]) : rcd;
            for (int i = 0; i < nc; ++i) cs[i] += M[i * ncell + q] * x;
        }
        ind[s] = block_quad(H, cs, nc);
    }
    dk_block_weights(g, ns, ind, eps, omega);
    if (g.derivative >= 2) {
        // The weight derivatives (block_weight_modes()): the candidates s with their maps M_s on the cells of
        // their shifts; inputs the indicators sigma_s (quadratic) and the density of C (linear, the epsilon
        // floor of physical indicators).
        auto field = [&](int z, int m) {
            if (z == 0) return P.v[m];
            if (P.aidx[m] < 0) return Scalar(0);
            return P.ainv[m] * (z == 1 ? g.wform : g.wdir)[P.aidx[m]];
        };
        auto ratio = [&](int m) {
            return g.ind ? (P.aidx[m] >= 0 ? indicator_ratio(g, P.aidx[m]) : rcd) : Scalar(1);
        };
        auto map_of = [&](int s) {
            return g.blk + g.blk_off[(emask * 3 + L) * ix_block_codes + block_code_dev(shifts[s], g.n)];
        };
        auto cell_at = [&](int s, int q) {
            int o[3] = {0, 0, 0}, rest = q;
            for (int a = 0; a < g.n; ++a) {
                o[a] = shifts[s][a] - L + rest % w;
                rest /= w;
            }
            return cell_of(o);
        };
        auto add = [&](int m, const Scalar* c, Scalar x) {
            P.lam[m] += c[0] * x;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += c[1 + t] * x;
        };
        auto cand = [&](int s, int z, Scalar* out) {
            out[0] = out[1] = out[2] = 0;
            const Scalar* M = map_of(s);
            for (int q = 0; q < ncell; ++q) {
                const Scalar x = field(z, cell_at(s, q));
                if (x == Scalar(0)) continue;
                for (int i = 0; i < nc; ++i) {
                    const Scalar mq = M[i * ncell + q] * x;
                    out[0] += wf * ef[i] * mq;
                    for (int t = 0; t < P.nax; ++t) out[1 + t] += wd * ed[t][i] * mq;
                }
            }
        };
        auto spread = [&](int s, Scalar sv) {
            if (sv == Scalar(0)) return;
            const Scalar* M = map_of(s);
            for (int q = 0; q < ncell; ++q) {
                Scalar c[3] = {0, 0, 0};
                for (int i = 0; i < nc; ++i) {
                    const Scalar mq = M[i * ncell + q];
                    c[0] += wf * ef[i] * mq;
                    for (int t = 0; t < P.nax; ++t) c[1 + t] += wd * ed[t][i] * mq;
                }
                add(cell_at(s, q), c, sv);
            }
        };
        auto quad_coefs = [&](int s, int z, Scalar* cz) {
            const Scalar* M = map_of(s);
            for (int j = 0; j < nc; ++j) cz[j] = 0;
            for (int q = 0; q < ncell; ++q) {
                const int m = cell_at(s, q);
                const Scalar x = ratio(m) * field(z, m);
                if (x == Scalar(0)) continue;
                for (int j = 0; j < nc; ++j) cz[j] += M[j * ncell + q] * x;
            }
        };
        auto gdot = [&](int i, int z) {
            if (i == ns) return g.ind ? field(z, mcd) : Scalar(0);
            Scalar cz[ix_block_coef];
            quad_coefs(i, z, cz);
            return block_quad_form(H, cz, coef[i], nc);
        };
        auto scatter = [&](int s, const Scalar* cs, const Scalar* c) {
            block_quad_gradient(H, cs, nc, map_of(s), ncell, [&](int q, Scalar x) {
                const int m = cell_at(s, q);
                add(m, c, x * ratio(m));
            });
        };
        auto sgrad = [&](int i, const Scalar* c) {
            if (i == ns) {
                if (g.ind) add(mcd, c, Scalar(1));
                return;
            }
            scatter(i, coef[i], c);
        };
        auto shess = [&](int i, int z, const Scalar* c) {
            if (i == ns) return;
            Scalar cz[ix_block_coef];
            quad_coefs(i, z, cz);
            scatter(i, cz, c);
        };
        auto hbil = [&](int i, int z1, int z2) {
            if (i == ns) return Scalar(0);
            Scalar a1[ix_block_coef], a2[ix_block_coef];
            quad_coefs(i, z1, a1);
            quad_coefs(i, z2, a2);
            return block_quad_form(H, a1, a2, nc);
        };
        Scalar xin[block_dual_n] = {};
        for (int s = 0; s < ns; ++s) xin[s] = ind[s];
        xin[ns] = P.v[mcd];
        auto weights = [&](const BlockDual2* x, BlockDual2* Wo) {
            const BlockDual2 e = g.ind ? indicator_floor(BlockDual2(eps0), ad::abs(x[ns] * BlockDual2(rcd)))
                                       : BlockDual2(eps);
            dk_block_weights(g, ns, x, e, Wo);
        };
        block_weight_modes(g, 1 + P.nax, ns, ns + 1, xin, cand, spread, gdot, sgrad, shess, hbil, weights);
        return mcd;
    }
    const bool deriv = g.derivative != 0;
    BlockDual od[15];
    if (deriv) {
        // The weights as functions of the indicators and of the density of C
        // (the epsilon floor of physical indicators).
        BlockDual id[15];
        for (int s = 0; s < ns; ++s) id[s] = BlockDual::input(ind[s], s);
        const BlockDual e = g.ind ? indicator_floor(BlockDual(eps0), ad::abs(BlockDual::input(P.v[mcd], ns) *
                                                                             BlockDual(rcd)))
                                  : BlockDual(eps);
        dk_block_weights(g, ns, id, e, od);
    }
    Scalar fs[15] = {}, ds[2][15] = {};
    for (int s = 0; s < ns; ++s) {
        const Scalar ws = omega[s];
        if (ws == Scalar(0) && !deriv) continue;
        const int* sh = shifts[s];
        const Scalar* M = g.blk + g.blk_off[(emask * 3 + L) * ix_block_codes + block_code_dev(sh, g.n)];
        for (int q = 0; q < ncell; ++q) {
            int o[3] = {0, 0, 0}, rest = q;
            for (int a = 0; a < g.n; ++a) {
                o[a] = sh[a] - L + rest % w;
                rest /= w;
            }
            Scalar f = 0, dd[2] = {0, 0};
            for (int i = 0; i < nc; ++i) {
                const Scalar mq = M[i * ncell + q];
                f += ef[i] * mq;
                for (int t = 0; t < P.nax; ++t) dd[t] += ed[t][i] * mq;
            }
            const int m = cell_of(o);
            P.lam[m] += wf * ws * f;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += wd * ws * dd[t];
            fs[s] += f * P.v[m];
            for (int t = 0; t < P.nax; ++t) ds[t][s] += dd[t] * P.v[m];
        }
    }
    if (deriv) {
        // The derivative of sum_s omega_s(v) p_s(v) in v: the weights above
        // plus sum_s p_s grad omega_s, through the indicators (quadratic
        // forms of the candidates' coefficients) and the epsilon floor.
        Scalar gl[block_dual_n] = {}, gd[2][block_dual_n] = {};
        for (int k = 0; k <= ns && k < block_dual_n; ++k)
            for (int s = 0; s < ns; ++s) {
                gl[k] += wf * fs[s] * od[s].d[k];
                for (int t = 0; t < P.nax; ++t) gd[t][k] += wd * ds[t][s] * od[s].d[k];
            }
        auto ratio = [&](int m) {
            return g.ind ? (P.aidx[m] >= 0 ? indicator_ratio(g, P.aidx[m]) : rcd) : Scalar(1);
        };
        auto add = [&](int m, int k, Scalar x) {
            P.lam[m] += gl[k] * x;
            for (int t = 0; t < P.nax; ++t) P.dlam[t][m] += gd[t][k] * x;
        };
        for (int s = 0; s < ns; ++s) {
            const int* sh = shifts[s];
            const Scalar* M = g.blk + g.blk_off[(emask * 3 + L) * ix_block_codes + block_code_dev(sh, g.n)];
            block_quad_gradient(H, coef[s], nc, M, ncell, [&](int q, Scalar x) {
                int o[3] = {0, 0, 0}, rest = q;
                for (int a = 0; a < g.n; ++a) {
                    o[a] = sh[a] - L + rest % w;
                    rest /= w;
                }
                const int m = cell_of(o);
                add(m, s, x * ratio(m));
            });
        }
        if (g.ind) add(mcd, ns, Scalar(1));
    }
    return mcd;
}

// The targets of a block plan at the face p along d (the face and its
// neighbours along the product axes, with the product terms k) and their
// velocities, as in make_plan.
KOKKOS_INLINE_FUNCTION void block_layout(const IxGrid& g, const IxGroup& gr, const IxDir& d, const int* p,
                                         const Scalar* X, const Scalar* XE, const Scalar* XD, const Scalar* XDE,
                                         const Scalar* mx, BlockPlan& P)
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
    for (int r = 0; r < P.n; ++r) {
        const int* t = P.q[r];
        P.ud[r] = XD ? velocity(g, d, t, XD, XDE, mx) : (X ? velocity(g, d, t, X, XE, mx) : Scalar(0));
        P.u[r] = XD ? (X ? velocity(g, d, t, X, nullptr, mx) : Scalar(0)) : P.ud[r];
    }
}

// The unlimited reconstruction of the density field AA (component cc,
// epsilon ee) at the face p into P (laid out by block_layout()): the upwind
// side, or with a smooth switch both sides weighted by theta(u); the centered
// one averages both. P.mc is the sign-upwind cell. The weight modes
// (IxGrid::derivative) are those of g.
KOKKOS_INLINE_FUNCTION void block_reconstruct(const IxGrid& g, const IxDir& d, int cc, const int* p,
                                              const Scalar* AA, const Scalar* AAE, Scalar ee, const Scalar* ma,
                                              BlockPlan& P)
{
    int jl[3] = {p[0], p[1], p[2]};
    jl[d.b] += d.left_off;
    int jr[3] = {jl[0], jl[1], jl[2]};
    ++jr[d.b];
    P.ncell = 0;
    if (g.kind == ReconCentered) {
        block_side(g, d, cc, jl, 1, BlockLinear, ee, AA, AAE, ma, Scalar(0.5), Scalar(0.5), P);
        block_side(g, d, cc, jr, -1, BlockLinear, ee, AA, AAE, ma, Scalar(0.5), Scalar(0.5), P);
        return;
    }
    const int mode = g.kind == ReconUpwind    ? BlockUpwind
                     : g.kind == ReconWeno3   ? BlockWeno3
                     : g.kind == ReconLimited ? BlockLimited
                                              : BlockWeno5;
    const Scalar u0 = P.ud[0];
    const bool left = u0 >= Scalar(0);
    const Scalar th = upwind_weight(g.upwind_switch, g.switch_width, u0);
    for (int a = 0; a < 3; ++a) P.org[a] = jl[a];
    const bool dir = g.blk_dir && mode != BlockUpwind;
    if (dir)
        for (int q = 0; q < ix_dk_where; ++q) P.where[q] = -1;
    auto side = [&](bool from_left, Scalar wt) {
        const int* jC = from_left ? jl : jr;
        const int sg = from_left ? 1 : -1;
        return dir ? block_side_directional(g, d, cc, jC, sg, mode == BlockWeno5 ? 2 : 1, ee, AA, AAE, ma, wt, wt, P)
                   : block_side(g, d, cc, jC, sg, mode, ee, AA, AAE, ma, wt, wt, P);
    };
    if (th == Scalar(1) || th == Scalar(0)) {
        P.mc = side(th == Scalar(1), Scalar(1));
    } else {
        const int ml = side(true, th), mr = side(false, Scalar(1) - th);
        P.mc = left ? ml : mr;
    }
}

// The limiters of a block face without a reference state (FaceBound,
// MixingRatio) as functions of a few inputs: the face value a0 and the
// product derivatives at of alpha's unlimited reconstruction, its density
// vmc in the sign-upwind cell and the side velocities ud of the targets; with
// a mixing ratio also r0, rt and rmc of the carrier and the densities of alpha
// (ac) and the carrier (rc) in the pencil cells (the ratio interval). amp and
// lmc: sum_{m != mc} |lam_m v_m| and lam_mc of the carrier's unlimited
// reconstruction (the cancellation guard of the face ratio, read as values).
template <class Num>
struct BlockLimIn {
    Num a0, at[2], vmc, ud[5];
    Num r0, rt[2], rmc;
    IxCellT<Num> ac, rc;
    IxNearT<Num> near; // the neighbours off the pencil that the ratio interval reads
    Scalar amp = 0, lmc = 0;
};

// The blend toward the upwind density a of make_block_plan(): the largest
// theta in [0, 1] with theta f + (1 - theta) a in [0, kappa a] (0 if a <= 0).
template <class Num>
KOKKOS_INLINE_FUNCTION Num block_positive(Real kappa, const Num& f, const Num& a)
{
    if constexpr (lowering_v<Num>) {
        const Num above = ad::select(Num(Scalar(kappa)) * a - f, Num(1), Num(Scalar(kappa - 1)) * a / (f - a));
        return ad::select(-a, Num(0), ad::select(f, above, a / (a - f)));
    } else {
        if (!(a > Num(0))) return Num(0);
        if (f < Num(0)) return a / (a - f);
        if (f > Num(Scalar(kappa)) * a) return Num(Scalar(kappa - 1)) * a / (f - a);
        return Num(1);
    }
}

// The limited block plan in the basis of the unlimited one (block_limit()):
// the face weights are sum_j C[0][j] e_j and those of the product axis t
// sum_j C[1 + t][j] e_j over e = (lam, dlam_0, dlam_1, the unit vector of the
// sign-upwind cell), so that the flux is u_0 C[0] . B + sum_t k_t (u_{t+} -
// u_{t-}) C[1 + t] . B with B_j = e_j . beta. The formulas are those of
// make_block_plan(), with the values at a clip snapped to the clip's bound
// (round-off would otherwise reach the derivatives of the next clip). For any
// number type: the derivatives are those of the branch the values select.
// up is the pencil slot of the sign-upwind cell.
template <class Num>
KOKKOS_INLINE_FUNCTION void block_limit(const IxGrid& g, int nax, const Scalar* k, const BlockLimIn<Num>& in, int up,
                                        Num (*C)[4])
{
    for (int r = 0; r < 3; ++r)
        for (int j = 0; j < 4; ++j) C[r][j] = Num(0);
    const Num kap(Scalar(g.kappa)), one(1), zero(0);
    const bool bounded = g.bound == BoundPositive;
    const Num& u0 = in.ud[0];
    auto du = [&](int t) { return Num(k[t]) * (in.ud[1 + 2 * t] - in.ud[2 + 2 * t]); };
    if (!mixing(g)) {
        // FaceBound::Positive: the face value blended toward the upwind density into [0, kappa a], the
        // correction scaled into the same interval.
        const Num& a = in.vmc;
        const Num th = block_positive(g.kappa, in.a0, a);
        C[0][0] = th;
        C[0][3] = one - th;
        for (int t = 0; t < nax; ++t) C[1 + t][1 + t] = one;
        if (nax == 0) return;
        Num b0 = th * in.a0 + (one - th) * a;
        if (th < one && a > zero) b0 = in.a0 < zero ? zero : kap * a;
        Num corr(0);
        for (int t = 0; t < nax; ++t) corr += du(t) * in.at[t];
        Num tc(1);
        if (u0 == zero) tc = corr == zero ? one : zero;
        else tc = clip_theta(b0, b0 + corr / u0, zero, kap * ad::max(a, zero));
        for (int t = 0; t < nax; ++t) C[1 + t][1 + t] = tc;
        return;
    }
    // Mixing ratio: the carrier's face value rho_f0 (bounded), its correction pr (scaled by thc), the face
    // ratio sigma_0 = mu . v clipped into the ratio interval (ts), the ratio's correction scaled by ths.
    const Num& rup = in.rmc;
    const Num thr = bounded ? block_positive(g.kappa, in.r0, rup) : one;
    Num rho_f0 = thr * in.r0 + (one - thr) * rup;
    if (thr < one && rup > zero) rho_f0 = in.r0 < zero ? zero : kap * rup;
    Num pr(0);
    for (int t = 0; t < nax; ++t) pr += du(t) * in.rt[t];
    Num thc(1);
    const Num top = kap * ad::max(rup, zero);
    Num F = u0 * rho_f0 + pr;
    if (bounded && nax > 0) {
        if (u0 == zero) {
            thc = pr == zero ? one : zero;
            F = thc * pr;
        } else {
            const Num target = rho_f0 + pr / u0;
            thc = clip_theta(rho_f0, target, zero, top);
            F = u0 * rho_f0 + thc * pr;
            // Clipped, the carrier's effective face value is the bound itself.
            if (thc < one) F = target < zero ? zero : u0 * top;
        }
    }
    if (!(rup > zero)) return; // nothing leaves a cell without carrier
    Num lo, hi;
    ratio_interval(g, in.ac, in.rc, in.near, up, lo, hi);
    const Num su = in.vmc / rup;
    const Num ab = thr * in.a0 + (one - thr) * in.vmc; // alpha's face value, blended by thr
    const Scalar tv = ad::value(thr);
    const Scalar amp = tv * in.amp + Kokkos::abs((tv * in.lmc + Scalar(1) - tv) * ad::value(rup));
    Num ts(0);
    int clip = 0;
    if (rho_f0 > zero && amp <= Scalar(1e6) * ad::value(rho_f0)) {
        const Num target = ab / rho_f0;
        ts = clip_theta(su, target, lo, hi);
        if (ts < one) clip = target > hi ? 1 : -1;
    }
    const Num sl = rho_f0 > zero ? ts / rho_f0 : zero;
    const Num mu0 = sl * thr, mum = sl * (one - thr) + (one - ts) / rup;
    const Num sig0 = clip > 0 ? hi : clip < 0 ? lo : mu0 * in.a0 + mum * in.vmc;
    Num ths(1);
    if (nax > 0) {
        Num ps(0);
        for (int t = 0; t < nax; ++t) ps += du(t) * (in.at[t] - sig0 * in.rt[t]);
        if (F != zero) ths = clip_theta(sig0, sig0 + ps / F, lo, hi);
        else ths = ps == zero ? one : zero;
    }
    C[0][0] = rho_f0 * mu0;
    C[0][3] = rho_f0 * mum;
    for (int t = 0; t < nax; ++t) {
        const Num kr = (thc - ths) * in.rt[t];
        C[1 + t][0] = kr * mu0;
        C[1 + t][3] = kr * mum;
        C[1 + t][1 + t] = ths;
    }
}

// The limited block plan (make_block_plan(), no reference state): the unlimited reconstructions of the
// carrier (with a mixing ratio) and of alpha, then block_limit().
KOKKOS_INLINE_FUNCTION void block_limited_plan(const IxGrid& g, const IxDir& d, int c, const int* p,
                                               const Scalar* A, const Scalar* AE, Scalar eps, const Scalar* ma,
                                               BlockPlan& P)
{
    BlockLimIn<Scalar> in;
    for (int q = 0; q < 5; ++q) in.ud[q] = q < P.n ? P.ud[q] : Scalar(0);
    in.at[0] = in.at[1] = in.rt[0] = in.rt[1] = in.r0 = in.rmc = 0;
    auto dot = [&](const Scalar* w) {
        Scalar r = 0;
        for (int m = 0; m < P.ncell; ++m) r += w[m] * P.v[m];
        return r;
    };
    const int up = P.ud[0] >= Scalar(0) ? ix_left : ix_right;
    if (mixing(g)) {
        density(g, d, c, p, A, AE, ma, in.ac);
        carrier_density(g, d, p, ma, in.ac, in.rc);
        near_ratios(g, d, c, p, A, AE, ma, in.near);
        if (g.car_unit) {
            // The volume form: 1 at the face, without a correction.
            in.r0 = in.rmc = in.rc.v[up];
        } else {
            block_reconstruct(g, d, 0, p, g.car, g.care, g.eps * g.cscale[d.b] + eps_floor, ma, P);
            in.r0 = dot(P.lam);
            for (int t = 0; t < P.nax; ++t) in.rt[t] = dot(P.dlam[t]);
            in.rmc = P.v[P.mc];
            for (int m = 0; m < P.ncell; ++m)
                if (m != P.mc) in.amp += Kokkos::abs(P.lam[m] * P.v[m]);
            in.lmc = P.lam[P.mc];
        }
    }
    block_reconstruct(g, d, c, p, A, AE, eps, ma, P);
    in.a0 = dot(P.lam);
    for (int t = 0; t < P.nax; ++t) in.at[t] = dot(P.dlam[t]);
    in.vmc = P.v[P.mc];
    Scalar C[3][4];
    block_limit(g, P.nax, P.k, in, up, C);
    for (int m = 0; m < P.ncell; ++m) {
        const Scalar e[4] = {P.lam[m], P.dlam[0][m], P.dlam[1][m], m == P.mc ? Scalar(1) : Scalar(0)};
        Scalar f = 0, dt[2] = {0, 0};
        for (int j = 0; j < 4; ++j) {
            f += C[0][j] * e[j];
            for (int t = 0; t < P.nax; ++t) dt[t] += C[1 + t][j] * e[j];
        }
        P.lam[m] = f;
        P.dlam[0][m] = dt[0];
        P.dlam[1][m] = dt[1];
    }
    P.k0 = P.kd[0] = P.kd[1] = 0;
}

// The block plan of the flux through the target at p along d, component c;
// velocities as in make_plan.
KOKKOS_INLINE_FUNCTION void make_block_plan(const IxGrid& g, const IxGroup& gr, const IxDir& d, int c, const int* p,
                                            const Scalar* X, const Scalar* XE, const Scalar* XD, const Scalar* XDE,
                                            const Scalar* A, const Scalar* AE, const Scalar* mx, const Scalar* ma,
                                            BlockPlan& P)
{
    block_layout(g, gr, d, p, X, XE, XD, XDE, mx, P);
    P.ncell = 0;
    const Scalar eps = g.eps * g.scale[d.b][c] + eps_floor;
    auto reconstruct = [&](int cc, const Scalar* AA, const Scalar* AAE, Scalar ee) {
        block_reconstruct(g, d, cc, p, AA, AAE, ee, ma, P);
    };
    if (g.kind == ReconCentered) {
        reconstruct(c, A, AE, eps);
        return;
    }
    const Scalar u0 = P.ud[0];
    const bool left = u0 >= Scalar(0);
    const bool mix = mixing(g);
    const bool bounded = limit_kind(g) && g.bound == BoundPositive;
    P.k0 = P.kd[0] = P.kd[1] = 0;
    // The reference's face values (r_f of an offset reference, the face ratio
    // sigma_ref,f of a ratio reference) at the target and its neighbours
    // along the product axes; an offset reference's part of a_t is the
    // difference of its neighbours' face values, as in the pencils'
    // correction (the centered reference).
    const int rslot = gr.out_slot[c];
    auto rface_at = [&](const int* t) { return g.rface ? g.rface[g.tl.index(t[0], t[1], t[2], rslot)] : Scalar(0); };
    const Scalar rf0 = g.refkind != RefNone ? rface_at(p) : Scalar(0);
    Scalar rfd[2] = {0, 0};
    if (g.refkind == RefOffset)
        for (int t = 0; t < P.nax; ++t) rfd[t] = rface_at(P.q[1 + 2 * t]) - rface_at(P.q[2 + 2 * t]);
    if (!mix && !bounded) {
        reconstruct(c, A, AE, eps);
        if (g.refkind == RefOffset) {
            P.k0 = rf0;
            for (int t = 0; t < P.nax; ++t) P.kd[t] = rfd[t];
        }
        return;
    }
    if (g.refkind == RefNone) {
        block_limited_plan(g, d, c, p, A, AE, eps, ma, P);
        return;
    }
    // Limiters (FaceBound, MixingRatio) with a reference state on the face value and the product
    // correction, as make_plan does on pencils: the face weights blended
    // toward the upwind cell, the correction scaled. The correction of the
    // blocks is sum_t k_t (u_{t+} - u_{t-}) a_t with a_t = dlam_t . v.
    auto dot = [&](const Scalar* w) {
        Scalar r = 0;
        for (int m = 0; m < P.ncell; ++m) r += w[m] * P.v[m];
        return r;
    };
    auto du = [&](int t) { return P.k[t] * (P.ud[1 + 2 * t] - P.ud[2 + 2 * t]); };
    auto blend = [&](Scalar t) {
        if (t >= Scalar(1)) return;
        for (int m = 0; m < P.ncell; ++m) P.lam[m] *= t;
        P.lam[P.mc] += Scalar(1) - t;
    };
    auto positive = [&](Scalar f, Scalar a) {
        if (!(a > Scalar(0))) return Scalar(0);
        if (f < Scalar(0)) return a / (a - f);
        if (f > Scalar(g.kappa) * a) return (Scalar(g.kappa) - Scalar(1)) * a / (f - a);
        return Scalar(1);
    };
    if (!mix) {
        reconstruct(c, A, AE, eps);
        Scalar a = P.v[P.mc];
        if (g.refkind == RefOffset) {
            // FaceBound::Positive with an offset reference (bound_positive_ref
            // on the block's weights): the densities are those of the
            // deviation w, the upwind total a_u = w_u + r_u, and the face value
            // is blended toward the upwind deviation carried to the face,
            // r_f + w_u, clamped into [0, kappa a_u].
            IxCell rc;
            density(g, d, c, p, g.rref, g.rrefe, ma, rc);
            const Scalar ru = rc.v[left ? ix_left : ix_right], wu = P.v[P.mc];
            a = wu + ru;
            if (!(a > Scalar(0))) {
                for (int m = 0; m < P.ncell; ++m) P.lam[m] = P.dlam[0][m] = P.dlam[1][m] = 0;
                P.lam[P.mc] = 1;
                P.k0 = ru;
                return;
            }
            const Scalar top = Scalar(g.kappa) * a;
            Scalar aL = rf0 + wu;
            int clamp = 0;
            if (aL < Scalar(0)) {
                aL = 0;
                clamp = 1;
            } else if (aL > top) {
                aL = top;
                clamp = 2;
            }
            const Scalar th = clip_theta(aL, dot(P.lam) + rf0, 0, Real(top));
            for (int m = 0; m < P.ncell; ++m) P.lam[m] *= th;
            P.k0 = th * rf0;
            if (clamp == 0) {
                P.lam[P.mc] += Scalar(1) - th;
                P.k0 = rf0;
            } else if (clamp == 2) {
                P.lam[P.mc] += (Scalar(1) - th) * Scalar(g.kappa);
                P.k0 += (Scalar(1) - th) * Scalar(g.kappa) * ru;
            }
            for (int t = 0; t < P.nax; ++t) P.kd[t] = rfd[t];
        } else {
            blend(positive(dot(P.lam), a));
        }
        if (P.nax == 0) return;
        const Scalar a0 = dot(P.lam) + P.k0;
        Scalar corr = 0;
        for (int t = 0; t < P.nax; ++t) corr += du(t) * (dot(P.dlam[t]) + P.kd[t]);
        Scalar tc = 1;
        if (u0 == Scalar(0)) tc = corr == Scalar(0) ? Scalar(1) : Scalar(0);
        else tc = clip_theta(a0, a0 + corr / u0, 0, g.kappa * Real(Kokkos::max(a, Scalar(0))));
        for (int t = 0; t < P.nax; ++t) {
            for (int m = 0; m < P.ncell; ++m) P.dlam[t][m] *= tc;
            P.kd[t] *= tc;
        }
        return;
    }
    // Mixing ratio: first the carrier on the same cells, then alpha.
    reconstruct(0, g.car, g.care, g.eps * g.cscale[d.b] + eps_floor);
    const Scalar rho_up = P.v[P.mc];
    const Scalar thr = bounded ? positive(dot(P.lam), rho_up) : Scalar(1);
    blend(thr);
    const Scalar rho_f0 = dot(P.lam);
    Scalar amp = 0; // sum |lam v| of the carrier, against rho_f0 (see mu below)
    for (int m = 0; m < P.ncell; ++m) amp += Kokkos::abs(P.lam[m] * P.v[m]);
    Scalar prt[2] = {0, 0}, pr = 0;
    for (int t = 0; t < P.nax; ++t) {
        prt[t] = dot(P.dlam[t]);
        pr += du(t) * prt[t];
    }
    Scalar thc = 1;
    if (bounded && P.nax > 0) {
        if (u0 == Scalar(0)) thc = pr == Scalar(0) ? Scalar(1) : Scalar(0);
        else thc = clip_theta(rho_f0, rho_f0 + pr / u0, 0, g.kappa * Real(Kokkos::max(rho_up, Scalar(0))));
    }
    // The ratio interval from the pencil cells of alpha and the carrier. With
    // a ratio reference (RefRatio) the densities are those of the deviation
    // w = alpha - sigma_ref rho, the cells' ratios w / rho + sigma_ref, and
    // the face ratio is clipped as in mixing_ratio(): toward the balanced
    // base sigma_ref,f + w_u / rho_u where that is admissible.
    const bool rref = g.refkind == RefRatio;
    const Scalar sf0 = rref ? rf0 : Scalar(0);
    Scalar sref_up = 0;
    Real lo = 0, hi = 0;
    if (rho_up > Scalar(0)) {
        IxCell ac, rc;
        density(g, d, c, p, A, AE, ma, ac);
        density(g, d, 0, p, g.car, g.care, ma, rc);
        Scalar sref[ix_slots] = {};
        if (rref) {
            IxCell qa, qc;
            density(g, d, 0, p, g.rref, g.rrefe, ma, qa);
            density(g, d, 0, p, g.rcar, g.rcare, ma, qc);
            for (int m = 0; m < ix_slots; ++m) sref[m] = qc.v[m] > Scalar(0) ? qa.v[m] / qc.v[m] : Scalar(0);
            sref_up = sref[left ? ix_left : ix_right];
        }
        IxNear near;
        near_ratios(g, d, c, p, A, AE, ma, near);
        ratio_interval(g, ac, rc, near, left ? ix_left : ix_right, lo, hi, sref);
    }
    reconstruct(c, A, AE, eps);
    if (!(rho_up > Scalar(0))) {
        // Nothing leaves a cell without carrier.
        for (int m = 0; m < P.ncell; ++m) {
            P.lam[m] = 0;
            P.dlam[0][m] = P.dlam[1][m] = 0;
        }
        return;
    }
    const int mc = P.mc;
    const Scalar su = P.v[mc] / rho_up + sref_up;
    blend(thr);
    // mu: the weights of the face ratio sigma_0 = mu . v. The block's face
    // carrier can be a small difference of O(1) terms (a face beside a
    // near-vacuum cell whose block reaches dense cells): then the weights
    // lam / rho_f0 are huge and their products with alpha cancel, so the
    // ratio is evaluated with an error of 1e-16 times that amplification,
    // past the ratio bounds. Beyond an amplification of 1e6 the face takes
    // the upwind ratio (mu = e_mc / rho_up, no cancellation).
    // The base of the clip: the balanced ratio beta = sigma_ref,f + w_u / rho_u
    // with a ratio reference where it lies in [lo, hi], the upwind ratio
    // otherwise; the face ratio is mu . v + ks.
    const Scalar beta = sf0 + P.v[mc] / rho_up;
    const bool balanced = rref && beta >= Scalar(lo) && beta <= Scalar(hi);
    Scalar ts = 0;
    if (rho_f0 > Scalar(0) && amp <= Scalar(1e6) * rho_f0)
        ts = clip_theta(balanced ? beta : su, sf0 + dot(P.lam) / rho_f0, lo, hi);
    const Scalar sl = rho_f0 > Scalar(0) ? ts / rho_f0 : Scalar(0);
    const Scalar ks = !rref ? Scalar(0) : balanced ? sf0 : (Scalar(1) - ts) * sref_up + ts * sf0;
    Scalar sig0 = ks;
    for (int m = 0; m < P.ncell; ++m) {
        P.lam[m] *= sl;
        if (m == mc) P.lam[m] += (Scalar(1) - ts) / rho_up;
        sig0 += P.lam[m] * P.v[m];
    }
    // The ratio's part of the correction, P(alpha) - sigma_0 P(rho), scaled
    // by ths so that the effective ratio stays in [lo, hi]; the flux is then
    // u_0 rho_f sigma_0 + sum_t du_t ((thc - ths) P_t(rho) sigma_0 + ths a_t).
    // With a ratio reference a_t = P_t(w) + sigma_ref,f P_t(rho) (the
    // composition), whose constant goes to kd.
    Scalar ths = 1;
    if (P.nax > 0) {
        const Scalar F = u0 * rho_f0 + thc * pr;
        Scalar ps = 0;
        for (int t = 0; t < P.nax; ++t) ps += du(t) * (dot(P.dlam[t]) + (sf0 - sig0) * prt[t]);
        if (F != Scalar(0)) ths = clip_theta(sig0, sig0 + ps / F, lo, hi);
        else ths = ps == Scalar(0) ? Scalar(1) : Scalar(0);
    }
    for (int t = 0; t < P.nax; ++t) {
        for (int m = 0; m < P.ncell; ++m) P.dlam[t][m] = (thc - ths) * prt[t] * P.lam[m] + ths * P.dlam[t][m];
        P.kd[t] = prt[t] * ((thc - ths) * ks + ths * sf0);
    }
    for (int m = 0; m < P.ncell; ++m) P.lam[m] *= rho_f0;
    P.k0 = rho_f0 * ks;
}

// ---------------------------------------------------------------- derivatives of limited block faces

// The inputs of block_limit() in the gradient of block_face_derivative(): a0, at (2), vmc, ud (5), r0, rt (2),
// rmc, ac (ix_slots), rc (ix_slots), the values B of the form beta (4), then the neighbours off the pencil
// (ix_near), of alpha or of the carrier.
enum BlockGrad : int {
    BgA0 = 0,
    BgAt = 1,
    BgVmc = 3,
    BgUd = 4,
    BgR0 = 9,
    BgRt = 10,
    BgRmc = 12,
    BgAc = 13,
    BgRc = BgAc + ix_slots,
    BgB = BgRc + ix_slots,
    BgNear = BgB + 4,
    BgCount = BgNear + ix_near
};
inline constexpr int ix_block_grad = BgCount;

// The local arrays one face of block_face_derivative() reads: s (with its exterior values se), omega (oe), w,
// beta and the directions (in the space of their slot: the vector space for s, the form space otherwise).
struct BlockFaceFields {
    const Scalar *s = nullptr, *se = nullptr, *omega = nullptr, *oe = nullptr, *w = nullptr, *beta = nullptr;
    const Scalar *mx = nullptr, *ma = nullptr;
    const Scalar* dir[2] = {nullptr, nullptr};
};

// The face's part of InteriorKernel::apply_limited_derivative() on block stencils, in the number type Num (as
// mix_face_derivative()). The limited flux is u_0 C[0] . B + sum_t k_t (u_{t+} - u_{t-}) C[1 + t] . B
// (block_limit()): its coefficients C depend on the few inputs x of block_limit(), and the values B_j = e_j(omega)
// . beta on omega through the weights. Both are derivatives of the unlimited reconstructions, which the block
// weight modes give (IxGrid::derivative: 1 the gradient of the face values, 2 (dlam)^T beta, 3 dlam[o], 4
// (d2lam[o, .])^T beta, 5 d2lam[o1, o2], 6 the Hessian of the face values along o), one unlimited reconstruction
// in the scratch plan Q per mode:
// - an output in a linear slot is a derivative along at most two directions: the inputs and B are seeded with
//   their derivatives along them (dot products of the mode vectors with the directions), and the gradient in
//   beta sums the vectors of lam_j and its derivatives;
// - the gradient in a nonlinear slot Z of the derivative D_0 along at most one direction is
//   sum_i (D_0 dPsi/dx_i) grad_Z x_i + (dPsi/dx_i) grad_Z (D_0 x_i), the first factors from the gradient over x
//   and B (Num = Dual<ix_block_grad, Dual<1>> with D_0 inner), the second the mode vectors.
// scatter(i, v) adds v at local index i of the output's form; svel(q, v) adds v times the velocity sample of
// target q. Returns the face's value of Psi for an output in y (wt included), else zero.
template <class Num, class Scatter, class ScatterVel>
KOKKOS_INLINE_FUNCTION Scalar block_face_derivative(const IxGrid& g, const IxGroup& gr, const IxDir& d, int c,
                                                    const int* p, const BlockFaceFields& f, int out, int ndir,
                                                    const int* dslot, Scalar wt, BlockPlan& Q, const Scatter& scatter,
                                                    const ScatterVel& svel)
{
    const bool grad = out >= MixS, mix = mixing(g);
    bool isO[2] = {false, false}, isR[2] = {false, false}, isS[2] = {false, false};
    for (int k = 0; k < ndir; ++k) {
        isO[k] = dslot[k] == MixOmega;
        isR[k] = dslot[k] == MixRho;
        isS[k] = dslot[k] == MixS;
    }
    IxGrid gm = g;
    const Scalar eps = g.eps * g.scale[d.b][c] + eps_floor, ceps = g.eps * g.cscale[d.b] + eps_floor;
    // The unlimited reconstruction of omega (or the carrier) with weight mode `mode`.
    auto raw = [&](bool car, int mode, const Scalar* wf, const Scalar* wdp) {
        gm.derivative = mode;
        gm.wform = wf;
        gm.wdir = wdp;
        block_layout(gm, gr, d, p, f.w, nullptr, f.s, f.se, f.mx, Q);
        block_reconstruct(gm, d, car ? 0 : c, p, car ? g.car : f.omega, car ? g.care : f.oe, car ? ceps : eps, f.ma,
                          Q);
    };
    auto cv = [&](const Scalar* a, int m) {
        return a && Q.aidx[m] >= 0 ? Q.ainv[m] * a[Q.aidx[m]] : Scalar(0);
    };
    auto vec = [&](int j, int m) { return j == 0 ? Q.lam[m] : Q.dlam[j - 1][m]; };
    // vec_j . a (a null: the plan's own densities).
    auto dotv = [&](int j, const Scalar* a) {
        Scalar r = 0;
        for (int m = 0; m < Q.ncell; ++m) r += vec(j, m) * (a ? cv(a, m) : Q.v[m]);
        return r;
    };
    // Adds wt sum_j cf[j] vec_j to the output.
    auto emit_vec = [&](const Scalar* cf) {
        for (int m = 0; m < Q.ncell; ++m) {
            if (Q.aidx[m] < 0) continue;
            Scalar v = 0;
            for (int j = 0; j < 1 + Q.nax; ++j) v += cf[j] * vec(j, m);
            if (v != Scalar(0)) scatter(Q.aidx[m], wt * v * Q.ainv[m]);
        }
    };
    // alpha (omega): the unlimited reconstruction and the layout.
    raw(false, 0, nullptr, nullptr);
    const int nax = Q.nax, n = Q.n, mc = Q.mc;
    const Scalar kk[2] = {Q.k[0], Q.k[1]};
    Scalar u[5] = {}, ud[5] = {};
    for (int q = 0; q < n; ++q) {
        u[q] = Q.u[q];
        ud[q] = Q.ud[q];
    }
    const int up = ud[0] >= Scalar(0) ? ix_left : ix_right;
    const int amc = Q.aidx[mc];
    const Scalar amci = Q.ainv[mc];
    Scalar xa[3] = {0, 0, 0}, B[4] = {0, 0, 0, 0};
    for (int j = 0; j < 1 + nax; ++j) {
        xa[j] = dotv(j, nullptr);
        if (out != MixBeta) B[j] = dotv(j, f.beta);
    }
    const Scalar vmc = Q.v[mc];
    if (out != MixBeta) B[3] = cv(f.beta, mc);
    Scalar dvmc[2] = {0, 0}, dS[2][5] = {};
    for (int k = 0; k < ndir; ++k) {
        if (isO[k]) dvmc[k] = cv(f.dir[k], mc);
        if (isS[k])
            for (int q = 0; q < n; ++q) dS[k][q] = velocity_lin(g, d, Q.q[q], f.dir[k], f.se != nullptr, f.mx);
    }
    // The pencil cells of the ratio interval and the carrier.
    IxCell ac, rc;
    Scalar dac[2][ix_slots] = {}, drc[2][ix_slots] = {};
    Scalar xr[3] = {0, 0, 0}, rmc = 0, amp = 0, lmc = 0, drmc[2] = {0, 0};
    int rmci = -1;
    Scalar rmcinv = 0;
    IxNear near;
    Scalar dna[2][ix_near] = {}, dnc[2][ix_near] = {};
    if (mix) {
        density(g, d, c, p, f.omega, f.oe, f.ma, ac);
        carrier_density(g, d, p, f.ma, ac, rc);
        near_ratios(g, d, c, p, f.omega, f.oe, f.ma, near);
        for (int k = 0; k < ndir; ++k) {
            for (int m = 0; m < ix_slots; ++m) {
                if (isO[k] && ac.aidx[m] >= 0) dac[k][m] = ac.ainv[m] * f.dir[k][ac.aidx[m]];
                if (isR[k] && rc.aidx[m] >= 0) drc[k][m] = rc.ainv[m] * f.dir[k][rc.aidx[m]];
            }
            for (int e = 0; e < near.n; ++e) {
                if (isO[k] && near.on[e] && near.aidx[e] >= 0) dna[k][e] = near.ainv[e] * f.dir[k][near.aidx[e]];
                if (isR[k] && near.on[e] && near.cidx[e] >= 0) dnc[k][e] = near.cinv[e] * f.dir[k][near.cidx[e]];
            }
        }
    }
    if (mix && g.car_unit) {
        xr[0] = rmc = rc.v[up];
    } else if (mix) {
        raw(true, 0, nullptr, nullptr);
        for (int j = 0; j < 1 + nax; ++j) xr[j] = dotv(j, nullptr);
        rmc = Q.v[Q.mc];
        rmci = Q.aidx[Q.mc];
        rmcinv = Q.ainv[Q.mc];
        for (int m = 0; m < Q.ncell; ++m)
            if (m != Q.mc) amp += Kokkos::abs(Q.lam[m] * Q.v[m]);
        lmc = Q.lam[Q.mc];
        for (int k = 0; k < ndir; ++k)
            if (isR[k]) drmc[k] = cv(f.dir[k], Q.mc);
    }
    // The derivatives of the inputs and of B along the directions.
    Scalar dA[2][3] = {}, dR[2][3] = {}, d2A[3] = {}, d2R[3] = {}, dB[2][3] = {}, d2B[3] = {};
    if (isO[0] || isO[1]) {
        raw(false, 1, nullptr, nullptr);
        for (int k = 0; k < ndir; ++k)
            if (isO[k])
                for (int j = 0; j < 1 + nax; ++j) dA[k][j] = dotv(j, f.dir[k]);
    }
    if (isR[0] || isR[1]) {
        raw(true, 1, nullptr, nullptr);
        for (int k = 0; k < ndir; ++k)
            if (isR[k])
                for (int j = 0; j < 1 + nax; ++j) dR[k][j] = dotv(j, f.dir[k]);
    }
    if (!grad && ndir == 2 && isO[0] && isO[1]) {
        raw(false, 6, nullptr, f.dir[1]);
        for (int j = 0; j < 1 + nax; ++j) d2A[j] = dotv(j, f.dir[0]);
        if (out != MixBeta) {
            raw(false, 5, f.dir[1], f.dir[0]);
            for (int j = 0; j < 1 + nax; ++j) d2B[j] = dotv(j, f.beta);
        }
    }
    if (!grad && ndir == 2 && isR[0] && isR[1]) {
        raw(true, 6, nullptr, f.dir[1]);
        for (int j = 0; j < 1 + nax; ++j) d2R[j] = dotv(j, f.dir[0]);
    }
    if (out != MixBeta)
        for (int k = 0; k < ndir; ++k)
            if (isO[k]) {
                raw(false, 3, f.dir[k], nullptr);
                for (int j = 0; j < 1 + nax; ++j) dB[k][j] = dotv(j, f.beta);
            }
    // The limiter in Num (gi: the entry of the gradient, -1 for none).
    auto jet = [&](Scalar v, Scalar d0, Scalar d1, Scalar d01, int gi) {
        Num x(v);
        if (grad) {
            if (ndir > 0) x.v.d[0] = d0;
            if (gi >= 0 && gi < static_cast<int>(std::extent_v<decltype(x.d)>)) x.d[gi].v = Scalar(1);
        } else {
            if (ndir > 0) x.d[0].v = d0;
            if (ndir > 1) {
                x.v.d[0] = d1;
                x.d[0].d[0] = d01;
            }
        }
        return x;
    };
    BlockLimIn<Num> in;
    in.a0 = jet(xa[0], dA[0][0], dA[1][0], d2A[0], BgA0);
    for (int t = 0; t < 2; ++t) {
        in.at[t] = jet(xa[1 + t], dA[0][1 + t], dA[1][1 + t], d2A[1 + t], BgAt + t);
        in.rt[t] = jet(xr[1 + t], dR[0][1 + t], dR[1][1 + t], d2R[1 + t], BgRt + t);
    }
    in.vmc = jet(vmc, dvmc[0], dvmc[1], 0, BgVmc);
    for (int q = 0; q < 5; ++q) in.ud[q] = jet(ud[q], dS[0][q], dS[1][q], 0, BgUd + q);
    in.r0 = jet(xr[0], dR[0][0], dR[1][0], d2R[0], BgR0);
    in.rmc = jet(rmc, drmc[0], drmc[1], 0, BgRmc);
    static_cast<IxCellMeta&>(in.ac) = ac;
    static_cast<IxCellMeta&>(in.rc) = rc;
    for (int m = 0; m < ix_slots; ++m) {
        in.ac.v[m] = jet(ac.v[m], dac[0][m], dac[1][m], 0, BgAc + m);
        in.rc.v[m] = jet(rc.v[m], drc[0][m], drc[1][m], 0, BgRc + m);
    }
    // The gradient has entries for the neighbours off the pencil in the slot of the output only.
    static_cast<IxNearMeta&>(in.near) = near;
    for (int e = 0; e < near.n; ++e) {
        in.near.a[e] = jet(near.a[e], dna[0][e], dna[1][e], 0, out == MixOmega ? BgNear + e : -1);
        in.near.c[e] = jet(near.c[e], dnc[0][e], dnc[1][e], 0, out == MixRho ? BgNear + e : -1);
    }
    in.amp = amp;
    in.lmc = lmc;
    Num C[3][4];
    block_limit(g, nax, kk, in, up, C);
    Num H[4];
    for (int j = 0; j < 4; ++j) {
        H[j] = Num(u[0]) * C[0][j];
        for (int t = 0; t < nax; ++t) H[j] += Num(kk[t] * (u[1 + 2 * t] - u[2 + 2 * t])) * C[1 + t][j];
    }
    if (out == MixBeta) {
        // sum_j H_j grad_beta B_j, B_j = e_j(omega) . beta along the directions in omega.
        auto at_mc = [&](Scalar v) {
            if (v != Scalar(0) && amc >= 0) scatter(amc, wt * v * amci);
        };
        Scalar cf[3];
        auto coefs = [&](auto&& part) {
            for (int j = 0; j < 3; ++j) cf[j] = part(H[j]);
        };
        if (ndir == 0) {
            coefs([](const Num& h) { return h.v.v; });
            raw(false, 0, nullptr, nullptr);
            emit_vec(cf);
            at_mc(H[3].v.v);
        } else if (ndir == 1) {
            coefs([](const Num& h) { return h.d[0].v; });
            raw(false, 0, nullptr, nullptr);
            emit_vec(cf);
            at_mc(H[3].d[0].v);
            if (isO[0]) {
                coefs([](const Num& h) { return h.v.v; });
                raw(false, 3, f.dir[0], nullptr);
                emit_vec(cf);
            }
        } else {
            coefs([](const Num& h) { return h.d[0].d[0]; });
            raw(false, 0, nullptr, nullptr);
            emit_vec(cf);
            at_mc(H[3].d[0].d[0]);
            if (isO[1]) {
                coefs([](const Num& h) { return h.d[0].v; });
                raw(false, 3, f.dir[1], nullptr);
                emit_vec(cf);
            }
            if (isO[0]) {
                coefs([](const Num& h) { return h.v.d[0]; });
                raw(false, 3, f.dir[0], nullptr);
                emit_vec(cf);
            }
            if (isO[0] && isO[1]) {
                coefs([](const Num& h) { return h.v.v; });
                raw(false, 5, f.dir[1], f.dir[0]);
                emit_vec(cf);
            }
        }
        return Scalar(0);
    }
    Num Bn[4];
    for (int j = 0; j < 4; ++j)
        Bn[j] = j < 3 ? jet(B[j], dB[0][j], dB[1][j], d2B[j], BgB + j) : jet(B[3], 0, 0, 0, BgB + 3);
    auto part = [&](const Num& x) { return ndir == 0 ? x.v.v : ndir == 1 ? x.d[0].v : x.d[0].d[0]; };
    if (out == MixW) {
        for (int r = 0; r < 1 + nax; ++r) {
            Num cb(0);
            for (int j = 0; j < 4; ++j) cb += C[r][j] * Bn[j];
            const Scalar v = part(cb);
            if (r == 0) svel(0, wt * v);
            else {
                svel(2 * r - 1, wt * kk[r - 1] * v);
                svel(2 * r, -wt * kk[r - 1] * v);
            }
        }
        return Scalar(0);
    }
    Num psi(0);
    for (int j = 0; j < 4; ++j) psi += H[j] * Bn[j];
    if (out == MixY) return wt * part(psi);
    // Gradients: cx[i] the factor of grad_Z x_i, gx[i] that of grad_Z (D_0 x_i).
    Scalar cx[BgCount], gx[BgCount];
    for (int i = 0; i < BgCount; ++i) {
        cx[i] = ndir > 0 ? psi.d[i].d[0] : psi.d[i].v;
        gx[i] = psi.d[i].v;
    }
    if (out == MixS) {
        for (int q = 0; q < n; ++q)
            if (cx[BgUd + q] != Scalar(0)) svel(q, wt * cx[BgUd + q]);
        return Scalar(0);
    }
    const bool second = ndir == 1 && dslot[0] == out;
    auto at_cell = [&](int idx, Scalar inv, Scalar v) {
        if (v != Scalar(0) && idx >= 0) scatter(idx, wt * v * inv);
    };
    if (out == MixOmega) {
        raw(false, 1, nullptr, nullptr);
        emit_vec(cx + BgA0);
        at_cell(amc, amci, cx[BgVmc]);
        if (mix)
            for (int m = 0; m < ix_slots; ++m) at_cell(ac.aidx[m], ac.ainv[m], cx[BgAc + m]);
        for (int e = 0; e < near.n; ++e)
            if (near.on[e]) at_cell(near.aidx[e], near.ainv[e], cx[BgNear + e]);
        raw(false, 2, f.beta, nullptr);
        emit_vec(cx + BgB);
        if (second) {
            raw(false, 6, nullptr, f.dir[0]);
            emit_vec(gx + BgA0);
            raw(false, 4, f.beta, f.dir[0]);
            emit_vec(gx + BgB);
        }
        return Scalar(0);
    }
    // The carrier.
    raw(true, 1, nullptr, nullptr);
    emit_vec(cx + BgR0);
    at_cell(rmci, rmcinv, cx[BgRmc]);
    for (int m = 0; m < ix_slots; ++m) at_cell(rc.aidx[m], rc.ainv[m], cx[BgRc + m]);
    for (int e = 0; e < near.n; ++e)
        if (near.on[e]) at_cell(near.cidx[e], near.cinv[e], cx[BgNear + e]);
    if (second) {
        raw(true, 6, nullptr, f.dir[0]);
        emit_vec(gx + BgR0);
    }
    return Scalar(0);
}

// The face density at the target p along d from one side alone (no product
// terms, no limiter), in the scratch plan P: the slope term of a smooth
// upwind switch.
KOKKOS_INLINE_FUNCTION Scalar block_side_value(const IxGrid& g, const IxDir& d, int c, const int* p, bool from_left,
                                               const Scalar* A, const Scalar* AE, const Scalar* ma, BlockPlan& P)
{
    int jl[3] = {p[0], p[1], p[2]};
    jl[d.b] += d.left_off;
    int jr[3] = {jl[0], jl[1], jl[2]};
    ++jr[d.b];
    const int mode = g.kind == ReconUpwind    ? BlockUpwind
                     : g.kind == ReconWeno3   ? BlockWeno3
                     : g.kind == ReconLimited ? BlockLimited
                                              : BlockWeno5;
    const bool dir = g.blk_dir && mode != BlockUpwind;
    P.ncell = 0;
    P.nax = 0;
    for (int a = 0; a < 3; ++a) P.org[a] = jl[a];
    if (dir)
        for (int q = 0; q < ix_dk_where; ++q) P.where[q] = -1;
    const Scalar eps = g.eps * g.scale[d.b][c] + eps_floor;
    const int* jC = from_left ? jl : jr;
    const int sg = from_left ? 1 : -1;
    if (dir)
        block_side_directional(g, d, c, jC, sg, mode == BlockWeno5 ? 2 : 1, eps, A, AE, ma, Scalar(1), Scalar(1), P);
    else
        block_side(g, d, c, jC, sg, mode, eps, A, AE, ma, Scalar(1), Scalar(1), P);
    Scalar r = 0;
    for (int m = 0; m < P.ncell; ++m) r += P.lam[m] * P.v[m];
    return r;
}

// sum_q u_q W_q[m]: the coefficient of the density of cell m in the flux.
KOKKOS_INLINE_FUNCTION Scalar block_form_coef(const BlockPlan& P, int m)
{
    Scalar s = P.u[0] * P.lam[m];
    for (int t = 0; t < P.nax; ++t) s += P.k[t] * (P.u[1 + 2 * t] - P.u[2 + 2 * t]) * P.dlam[t][m];
    return s;
}

// The weight of cell m in the coefficient of the velocity u_q.
KOKKOS_INLINE_FUNCTION Scalar block_cell_weight(const BlockPlan& P, int q, int m)
{
    if (q == 0) return P.lam[m];
    const int t = (q - 1) / 2;
    return (q % 2 == 1 ? P.k[t] : -P.k[t]) * P.dlam[t][m];
}

// The coefficient of u_q: sum_m block_cell_weight(q, m) val(m).
template <class V>
KOKKOS_INLINE_FUNCTION void block_vel_coefs(const BlockPlan& P, V&& val, Scalar* cq)
{
    Scalar a0 = 0, at[2] = {0, 0};
    for (int m = 0; m < P.ncell; ++m) {
        const Scalar x = val(m);
        if (x == Scalar(0)) continue;
        a0 += P.lam[m] * x;
        for (int t = 0; t < P.nax; ++t) at[t] += P.dlam[t][m] * x;
    }
    cq[0] = a0;
    for (int t = 0; t < P.nax; ++t) {
        cq[1 + 2 * t] = P.k[t] * at[t];
        cq[2 + 2 * t] = -P.k[t] * at[t];
    }
}

// Adds the constant parts k0, kd of a reference state to the coefficients
// of block_vel_coefs() of the form itself (the action, and the derivative in
// the vector field); the operators linear in the form leave them out.
KOKKOS_INLINE_FUNCTION void block_add_constants(const BlockPlan& P, Scalar* cq)
{
    cq[0] += P.k0;
    for (int t = 0; t < P.nax; ++t) {
        cq[1 + 2 * t] += P.k[t] * P.kd[t];
        cq[2 + 2 * t] -= P.k[t] * P.kd[t];
    }
}

// The coefficients cq of the velocity samples of the derivative in X of a
// block flux, as plan_vector_coefs() (the switch at the face only); T is
// scratch for the side values.
KOKKOS_INLINE_FUNCTION void block_vector_coefs(const IxGrid& g, const IxGroup& gr, const IxDir& d, int c, const int* p,
                                               const Scalar* XD, const Scalar* XDE, const Scalar* A, const Scalar* AE,
                                               const Scalar* mx, const Scalar* ma, BlockPlan& B, BlockPlan& T,
                                               Scalar* cq)
{
    make_block_plan(g, gr, d, c, p, nullptr, nullptr, XD, XDE, A, AE, mx, ma, B);
    block_vel_coefs(B, [&](int m) { return B.v[m]; }, cq);
    block_add_constants(B, cq);
    if (!XD || g.kind == ReconCentered || limited(g)) return;
    const Scalar ts = upwind_slope(g.upwind_switch, g.switch_width, B.ud[0]);
    if (ts == Scalar(0)) return;
    const Scalar al = block_side_value(g, d, c, p, true, A, AE, ma, T);
    const Scalar ar = block_side_value(g, d, c, p, false, A, AE, ma, T);
    cq[0] += B.ud[0] * ts * (al - ar);
}

// sum_q u_q cq[q] for the coefficients of block_vel_coefs(), with the
// product terms as k_t (u_{t+} - u_{t-}) a_t: the mixing ratio's derivative
// weights can be large next to the vacuum (of order P_t(rho) / rho_f) where
// u_{t+} = u_{t-}, and the two products would not cancel exactly.
KOKKOS_INLINE_FUNCTION Scalar block_flux(const BlockPlan& P, const Scalar* cq)
{
    Scalar s = P.u[0] * cq[0];
    for (int t = 0; t < P.nax; ++t) s += (P.u[1 + 2 * t] - P.u[2 + 2 * t]) * cq[1 + 2 * t];
    return s;
}

stag::detail::Box owned_box(DM dm, unsigned axes) { return stag::detail::owned_cells(dm, axes); }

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

// Binds the carrier of a mixing-ratio reconstruction (if any) to g for one
// call: its ghosted local values and exterior values, as device views for
// Kokkos kernels or host arrays for assembly.
// Sets IxGrid::derivative from `w` (see IxWeights) and binds the contracted
// form, host or device, after the carrier is bound. `what` names the caller.
struct WeightsAccess {
    // The form contracted with, the direction, and their exterior values.
    Vec vs[4] = {nullptr, nullptr, nullptr, nullptr};
    bool host = false;
    Kokkos::View<const PetscScalar*, MemSpace> dv[4];
    const PetscScalar* hv[4] = {nullptr, nullptr, nullptr, nullptr};
    WeightsAccess(const IxWeights& w, IxGrid& g, bool host_, bool reference) : host(host_)
    {
        g.wform = nullptr;
        g.wdir = nullptr;
        g.wforme = nullptr;
        g.wdire = nullptr;
        if (w.mode == 0) return;
        if (mixing(g) || (g.block && limit_kind(g) && g.bound != BoundNone))
            throw TypeError("interior product: the derivative in the form needs a reconstruction without mixing "
                            "ratios, and pencil stencils with a face bound");
        g.derivative = w.mode;
        if (w.mode < 2) return;
        if (reference || (!w.with && w.mode != 6))
            throw TypeError("interior product: the derivative of the reconstruction weights needs no reference "
                            "state and a form to contract with");
        if (w.mode >= 4 && !w.dir)
            throw TypeError("interior product: the second derivative of the reconstruction weights needs a direction");
        if (w.with) {
            vs[0] = w.with->local_vec();
            vs[2] = w.with->exterior_vec();
        }
        if (w.mode >= 4) {
            vs[1] = w.dir->local_vec();
            vs[3] = w.dir->exterior_vec();
        }
        const PetscScalar* p[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int i = 0; i < 4; ++i) {
            if (!vs[i]) continue;
            if (host) {
                DECLIB_PETSC(VecGetArrayRead(vs[i], &hv[i]));
                p[i] = hv[i];
            } else {
                DECLIB_PETSC(VecGetKokkosView(vs[i], &dv[i]));
                p[i] = dv[i].data();
            }
        }
        g.wform = p[0];
        g.wdir = p[1];
        g.wforme = p[2];
        g.wdire = p[3];
    }
    ~WeightsAccess()
    {
        for (int i = 0; i < 4; ++i) {
            if (!vs[i]) continue;
            if (host) VecRestoreArrayRead(vs[i], &hv[i]);
            else VecRestoreKokkosView(vs[i], &dv[i]);
        }
    }
    WeightsAccess(const WeightsAccess&) = delete;
    WeightsAccess& operator=(const WeightsAccess&) = delete;
};

struct CarrierAccess {
    Vec v = nullptr, ve = nullptr;
    bool host = false;
    Kokkos::View<const PetscScalar*, MemSpace> dv, dve;
    const PetscScalar *hv = nullptr, *hve = nullptr;
    Vec vj = nullptr;
    Kokkos::View<const PetscScalar*, MemSpace> dvj;
    const PetscScalar* hvj = nullptr;
    Vec vi = nullptr;
    Kokkos::View<const PetscScalar*, MemSpace> dvi;
    const PetscScalar* hvi = nullptr;
    CarrierAccess(const Form* carrier, IxGrid& g, bool host_, Vec jinv = nullptr, Vec ind = nullptr) : host(host_)
    {
        bind_jinv(g, jinv);
        bind_ind(g, ind);
        g.car = g.care = nullptr;
        if (!carrier || g.ratio == RatioNone || !limit_kind(g)) return;
        v = carrier->local_vec();
        ve = carrier->exterior_vec();
        if (host) {
            DECLIB_PETSC(VecGetArrayRead(v, &hv));
            if (ve) DECLIB_PETSC(VecGetArrayRead(ve, &hve));
            g.car = hv;
            g.care = hve;
        } else {
            DECLIB_PETSC(VecGetKokkosView(v, &dv));
            if (ve) DECLIB_PETSC(VecGetKokkosView(ve, &dve));
            g.car = dv.data();
            g.care = ve ? dve.data() : nullptr;
        }
    }
    // The J^{-1} table of a mapped geometry (IxGrid::jinv).
    void bind_jinv(IxGrid& g, Vec jinv)
    {
        g.jinv = g.jinve = g.mxe = nullptr;
        if (!g.convert) return;
        if (!jinv) throw Error("interior product: missing metric table");
        vj = jinv;
        const PetscScalar* t = nullptr;
        if (host) {
            DECLIB_PETSC(VecGetArrayRead(vj, &hvj));
            t = hvj;
        } else {
            DECLIB_PETSC(VecGetKokkosView(vj, &dvj));
            t = dvj.data();
        }
        if (g.convert == 2) {
            g.mxe = t;
        } else {
            g.jinv = t;
            g.jinve = t + 3 * static_cast<long>(g.xl.gn[0]) * g.xl.gn[1] * g.xl.gn[2] * g.xl.epe;
        }
    }
    // The indicator table (IxGrid::ind).
    void bind_ind(IxGrid& g, Vec ind)
    {
        g.ind = nullptr;
        if (!g.ind_phys || !ind) return;
        vi = ind;
        if (host) {
            DECLIB_PETSC(VecGetArrayRead(vi, &hvi));
            g.ind = hvi;
        } else {
            DECLIB_PETSC(VecGetKokkosView(vi, &dvi));
            g.ind = dvi.data();
        }
    }
    ~CarrierAccess()
    {
        if (vi) {
            if (host)
                VecRestoreArrayRead(vi, &hvi);
            else
                VecRestoreKokkosView(vi, &dvi);
        }
        if (vj) {
            if (host)
                VecRestoreArrayRead(vj, &hvj);
            else
                VecRestoreKokkosView(vj, &dvj);
        }
        if (!v) return;
        if (host) {
            VecRestoreArrayRead(v, &hv);
            if (ve) VecRestoreArrayRead(ve, &hve);
        } else {
            VecRestoreKokkosView(v, &dv);
            if (ve) VecRestoreKokkosView(ve, &dve);
        }
    }
    CarrierAccess(const CarrierAccess&) = delete;
    CarrierAccess& operator=(const CarrierAccess&) = delete;
};

// Binds the reference state of the limiters (IxGrid::refkind) to g for one
// call: the reference's and its carrier's ghosted local and exterior
// values, and the face values brought up to date, as device views or host
// arrays.
struct ReferenceAccess {
    bool host = false;
    struct One {
        Vec v = nullptr;
        Kokkos::View<const PetscScalar*, MemSpace> dv;
        const PetscScalar* hv = nullptr;
    };
    One parts[5];
    int n = 0;
    ReferenceAccess(const IxReference& ref, IxGrid& g, bool host_) : host(host_)
    {
        g.rref = g.rrefe = g.rcar = g.rcare = g.rface = nullptr;
        if (g.refkind == RefNone) return;
        g.rref = bind(ref.form->local_vec());
        g.rrefe = bind(ref.form->exterior_vec());
        if (ref.carrier) {
            g.rcar = bind(ref.carrier->local_vec());
            g.rcare = bind(ref.carrier->exterior_vec());
        }
        g.rface = bind(ref.faces().local_vec());
    }
    const Scalar* bind(Vec v)
    {
        if (!v) return nullptr;
        One& o = parts[n++];
        o.v = v;
        if (host) {
            DECLIB_PETSC(VecGetArrayRead(v, &o.hv));
            return o.hv;
        }
        DECLIB_PETSC(VecGetKokkosView(v, &o.dv));
        return o.dv.data();
    }
    ~ReferenceAccess()
    {
        for (int i = 0; i < n; ++i) {
            if (host)
                VecRestoreArrayRead(parts[i].v, &parts[i].hv);
            else
                VecRestoreKokkosView(parts[i].v, &parts[i].dv);
        }
    }
    ReferenceAccess(const ReferenceAccess&) = delete;
    ReferenceAccess& operator=(const ReferenceAccess&) = delete;
};

void InteriorKernel::set_reference(IxReference ref)
{
    if (ref.kind == RefNone) return;
    if (!ref.form || !ref.faces || (ref.kind == RefRatio && !ref.carrier))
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
    carrier_ = lim.unit ? nullptr : lim.carrier;
}

struct InteriorKernel::BlockStore {
    BlockTables host;
    Kokkos::View<Scalar*, MemSpace> data;
    Kokkos::View<int*, MemSpace> offsets;
};

struct InteriorKernel::ReconStore {
    std::vector<RtEntry> host;
    Kokkos::View<RtEntry*, MemSpace> data;
};

InteriorKernel::InteriorKernel(IxGrid grid, std::vector<IxGroup> groups, DM xdm, DM adm, DM tdm, Vec mx, Vec ma,
                               Vec mt, std::shared_ptr<_p_Vec> jinv, std::shared_ptr<_p_Vec> owned_mx,
                               const BlockTables* blocks, std::vector<RtEntry> recon_tables,
                               std::shared_ptr<_p_Vec> owned_ma)
    : grid_(grid), groups_(std::move(groups)), xdm_(xdm), adm_(adm), tdm_(tdm), mx_(mx), ma_(ma), mt_(mt),
      jinv_(std::move(jinv)), owned_mx_(std::move(owned_mx)), owned_ma_(std::move(owned_ma))
{
    if (!recon_tables.empty()) {
        DECLIB_PETSC(PetscKokkosInitializeCheck());
        auto rs = std::make_shared<ReconStore>();
        rs->host = std::move(recon_tables);
        rs->data = Kokkos::View<RtEntry*, MemSpace>("declib::recon_tables", rs->host.size());
        Kokkos::deep_copy(rs->data, Kokkos::View<const RtEntry*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                        rs->host.data(), rs->host.size()));
        recon_ = std::move(rs);
    }
    if (!blocks) return;
    DECLIB_PETSC(PetscKokkosInitializeCheck());
    auto store = std::make_shared<BlockStore>();
    store->host = *blocks;
    store->data = Kokkos::View<Scalar*, MemSpace>("declib::block_tables", store->host.data.size());
    store->offsets = Kokkos::View<int*, MemSpace>("declib::block_offsets", store->host.offsets.size());
    Kokkos::deep_copy(store->data, Kokkos::View<const Scalar*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                       store->host.data.data(), store->host.data.size()));
    Kokkos::deep_copy(store->offsets, Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                          store->host.offsets.data(), store->host.offsets.size()));
    blocks_ = std::move(store);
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

void InteriorKernel::bind_tables(IxGrid& g, bool host) const
{
    if (recon_) g.rt = host ? recon_->host.data() : recon_->data.data();
    if (!blocks_) return;
    g.blk = host ? blocks_->host.data.data() : blocks_->data.data();
    g.blk_off = host ? blocks_->host.offsets.data() : blocks_->offsets.data();
}

IxGrid InteriorKernel::grid_for(const Form* alpha) const
{
    IxGrid g = grid_;
    if (g.kind < ReconWeno3 || !alpha) return g;
    if (g.eps_fixed) {
        // The epsilon is grid_.eps itself.
        for (int b = 0; b < 3; ++b) {
            for (int c = 0; c < g.ncomp; ++c) g.scale[b][c] = 1;
            g.cscale[b] = 1;
        }
        return g;
    }
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    ConstView a, ma, r;
    Vec aloc = alpha->local_vec();
    DECLIB_PETSC(VecGetKokkosView(aloc, &a));
    DECLIB_PETSC(VecGetKokkosView(ma_, &ma));
    const bool with_carrier = carrier_ && g.ratio != RatioNone;
    Vec rloc = with_carrier ? carrier_->local_vec() : nullptr;
    if (rloc) DECLIB_PETSC(VecGetKokkosView(rloc, &r));
    // IndicatorSpace::Physical: the scales of the physical densities.
    ConstView ind;
    Vec iloc = ind_ ? ind_.get() : nullptr;
    if (iloc) DECLIB_PETSC(VecGetKokkosView(iloc, &ind));
    const bool phys = iloc != nullptr;
    // Per axis and component: sum of squared differences, then per axis their
    // number; then per axis those of the carrier and of the ratio.
    constexpr int mc = stag::detail::max_components;
    PetscReal acc[3 * mc + 6] = {};
    for (const auto& grp : groups_)
        for (int dd = 0; dd < grp.ndir; ++dd) {
            const IxDir d = grp.dirs[dd];
            const stag::detail::Box box = owned_box(adm_, d.a_mask);
            if (box.size() == 0) continue;
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                     {box.hi[0], box.hi[1], box.hi[2]});
            const bool along = (d.a_mask >> d.b) & 1u;
            for (int c = 0; c < g.ncomp; ++c) {
                PetscReal sum = 0, cnt = 0;
                const int slot = d.a_slot[c];
                Kokkos::parallel_reduce(
                    "declib::interior_scale", policy,
                    KOKKOS_LAMBDA(int i, int j, int k, PetscReal& s, PetscReal& n) {
                        int p[3] = {i, j, k};
                        int q[3] = {i, j, k};
                        ++q[d.b];
                        if (!in_box(g.al, q) || !full_index(g, d.b, p[d.b], along, d.alpha_dual != 0) ||
                            !full_index(g, d.b, q[d.b], along, d.alpha_dual != 0))
                            return;
                        const PetscInt aq = g.al.index(q[0], q[1], q[2], slot), ap = g.al.index(p[0], p[1], p[2], slot);
                        Scalar ip = Scalar(1) / ma(g.mal.index(p[0], p[1], p[2], d.ma_slot));
                        Scalar iq = Scalar(1) / ma(g.mal.index(q[0], q[1], q[2], d.ma_slot));
                        if (phys) {
                            ip *= ind(ap);
                            iq *= ind(aq);
                        }
                        const PetscReal diff = a(aq) * iq - a(ap) * ip;
                        s += diff * diff;
                        n += 1;
                    },
                    sum, cnt);
                acc[d.b * mc + c] += sum;
                if (c == 0) acc[3 * mc + d.b] += cnt;
            }
            if (with_carrier) {
                // The carrier's densities.
                PetscReal sr = 0;
                const int slot = d.a_slot[0];
                Kokkos::parallel_reduce(
                    "declib::interior_scale_carrier", policy,
                    KOKKOS_LAMBDA(int i, int j, int k, PetscReal& s1) {
                        int p[3] = {i, j, k};
                        int q[3] = {i, j, k};
                        ++q[d.b];
                        if (!in_box(g.al, q) || !full_index(g, d.b, p[d.b], along, d.alpha_dual != 0) ||
                            !full_index(g, d.b, q[d.b], along, d.alpha_dual != 0))
                            return;
                        const PetscInt ip = g.al.index(p[0], p[1], p[2], slot), iq = g.al.index(q[0], q[1], q[2], slot);
                        const Scalar mp = ma(g.mal.index(p[0], p[1], p[2], d.ma_slot));
                        const Scalar mq = ma(g.mal.index(q[0], q[1], q[2], d.ma_slot));
                        const PetscReal dr = phys ? r(iq) * ind(iq) / mq - r(ip) * ind(ip) / mp : r(iq) / mq - r(ip) / mp;
                        s1 += dr * dr;
                    },
                    sr);
                acc[3 * mc + 3 + d.b] += sr;
            }
        }
    DECLIB_PETSC(VecRestoreKokkosView(aloc, &a));
    DECLIB_PETSC(VecRestoreKokkosView(ma_, &ma));
    if (rloc) DECLIB_PETSC(VecRestoreKokkosView(rloc, &r));
    if (iloc) DECLIB_PETSC(VecRestoreKokkosView(iloc, &ind));
    MPI_Comm comm;
    DECLIB_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(adm_), &comm));
    if (MPI_Allreduce(MPI_IN_PLACE, acc, 3 * mc + 6, MPIU_REAL, MPI_SUM, comm) != MPI_SUCCESS)
        throw Error("interior product: MPI_Allreduce failed");
    for (int b = 0; b < 3; ++b) {
        const PetscReal cnt = acc[3 * mc + b];
        for (int c = 0; c < g.ncomp; ++c) g.scale[b][c] = cnt > 0 ? Scalar(acc[b * mc + c] / cnt) : Scalar(0);
        g.cscale[b] = cnt > 0 ? Scalar(acc[3 * mc + 3 + b] / cnt) : Scalar(0);
    }
    return g;
}

bool InteriorKernel::epsilon_chain() const noexcept
{
    if (grid_.kind < ReconWeno3 || grid_.eps_fixed || grid_.block) return false;
    for (const auto& grp : groups_)
        if (grp.ndir != 1) return false;
    return true;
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

void InteriorKernel::epsilon_values(const Form& alpha, EpsilonTable& out) const
{
    const IxGrid g = grid_for(&alpha);
    for (int b = 0; b < 3; ++b)
        for (int c = 0; c < stag::detail::max_components; ++c)
            out[b][c] = c < g.ncomp ? PetscRealPart(g.eps * g.scale[b][c] + eps_floor) : Real(0);
}

void InteriorKernel::pair_sums(const Form& af, const Form& vf, PetscReal* acc) const
{
    const IxGrid g = grid_;
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    ConstView a, v, ma, ind;
    Vec aloc = af.local_vec(), vloc = vf.local_vec();
    DECLIB_PETSC(VecGetKokkosView(aloc, &a));
    DECLIB_PETSC(VecGetKokkosView(vloc, &v));
    DECLIB_PETSC(VecGetKokkosView(ma_, &ma));
    Vec iloc = ind_ ? ind_.get() : nullptr;
    if (iloc) DECLIB_PETSC(VecGetKokkosView(iloc, &ind));
    const bool phys = iloc != nullptr;
    constexpr int mc = stag::detail::max_components;
    for (int i = 0; i < 3 * mc + 3; ++i) acc[i] = 0;
    for (const auto& grp : groups_)
        for (int dd = 0; dd < grp.ndir; ++dd) {
            const IxDir d = grp.dirs[dd];
            const stag::detail::Box box = owned_box(adm_, d.a_mask);
            if (box.size() == 0) continue;
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                     {box.hi[0], box.hi[1], box.hi[2]});
            const bool along = (d.a_mask >> d.b) & 1u;
            for (int c = 0; c < g.ncomp; ++c) {
                PetscReal sum = 0, cnt = 0;
                const int slot = d.a_slot[c];
                Kokkos::parallel_reduce(
                    "declib::interior_scale_pairs", policy,
                    KOKKOS_LAMBDA(int i, int j, int k, PetscReal& s, PetscReal& n) {
                        int p[3] = {i, j, k};
                        int q[3] = {i, j, k};
                        ++q[d.b];
                        if (!in_box(g.al, q) || !full_index(g, d.b, p[d.b], along, d.alpha_dual != 0) ||
                            !full_index(g, d.b, q[d.b], along, d.alpha_dual != 0))
                            return;
                        const PetscInt aq = g.al.index(q[0], q[1], q[2], slot), ap = g.al.index(p[0], p[1], p[2], slot);
                        Scalar ip = Scalar(1) / ma(g.mal.index(p[0], p[1], p[2], d.ma_slot));
                        Scalar iq = Scalar(1) / ma(g.mal.index(q[0], q[1], q[2], d.ma_slot));
                        if (phys) {
                            ip *= ind(ap);
                            iq *= ind(aq);
                        }
                        s += PetscRealPart((a(aq) * iq - a(ap) * ip) * (v(aq) * iq - v(ap) * ip));
                        n += 1;
                    },
                    sum, cnt);
                acc[d.b * mc + c] += sum;
                if (c == 0) acc[3 * mc + d.b] += cnt;
            }
        }
    DECLIB_PETSC(VecRestoreKokkosView(aloc, &a));
    DECLIB_PETSC(VecRestoreKokkosView(vloc, &v));
    DECLIB_PETSC(VecRestoreKokkosView(ma_, &ma));
    if (iloc) DECLIB_PETSC(VecRestoreKokkosView(iloc, &ind));
    MPI_Comm comm;
    DECLIB_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(adm_), &comm));
    if (MPI_Allreduce(MPI_IN_PLACE, acc, 3 * mc + 3, MPIU_REAL, MPI_SUM, comm) != MPI_SUCCESS)
        throw Error("interior product: MPI_Allreduce failed");
}

void InteriorKernel::epsilon_pairs(const Form& a, const Form& v, EpsilonTable& out) const
{
    constexpr int mc = stag::detail::max_components;
    PetscReal acc[3 * mc + 3];
    pair_sums(a, v, acc);
    for (int b = 0; b < 3; ++b) {
        const PetscReal cnt = acc[3 * mc + b];
        for (int c = 0; c < mc; ++c)
            out[b][c] = cnt > 0 && c < grid_.ncomp ? Real(grid_.eps * 2 * acc[b * mc + c] / cnt) : Real(0);
    }
}

void InteriorKernel::epsilon_gradient(const Form& af, int bb, int cc, Form& out) const
{
    // The number of pairs along bb, then the scatter of eps (2 / n) diff(a) (e_q iq - e_p ip).
    constexpr int mc = stag::detail::max_components;
    PetscReal acc[3 * mc + 3];
    pair_sums(af, af, acc);
    const PetscReal cnt = acc[3 * mc + bb];
    out.fill(0);
    if (!(cnt > 0)) return;
    const Scalar f = Scalar(grid_.eps * 2 / cnt);
    const IxGrid g = grid_;
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    ConstView a, ma, ind;
    Kokkos::View<PetscScalar*, MemSpace> to;
    Vec aloc = af.local_vec(), yl;
    DECLIB_PETSC(DMGetLocalVector(adm_, &yl));
    DECLIB_PETSC(VecSet(yl, 0));
    DECLIB_PETSC(VecGetKokkosView(aloc, &a));
    DECLIB_PETSC(VecGetKokkosView(ma_, &ma));
    DECLIB_PETSC(VecGetKokkosView(yl, &to));
    Vec iloc = ind_ ? ind_.get() : nullptr;
    if (iloc) DECLIB_PETSC(VecGetKokkosView(iloc, &ind));
    const bool phys = iloc != nullptr;
    for (const auto& grp : groups_)
        for (int dd = 0; dd < grp.ndir; ++dd) {
            const IxDir d = grp.dirs[dd];
            if (d.b != bb || cc >= g.ncomp) continue;
            const stag::detail::Box box = owned_box(adm_, d.a_mask);
            if (box.size() == 0) continue;
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                     {box.hi[0], box.hi[1], box.hi[2]});
            const bool along = (d.a_mask >> d.b) & 1u;
            const int slot = d.a_slot[cc];
            Kokkos::parallel_for(
                "declib::interior_scale_gradient", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    int p[3] = {i, j, k};
                    int q[3] = {i, j, k};
                    ++q[d.b];
                    if (!in_box(g.al, q) || !full_index(g, d.b, p[d.b], along, d.alpha_dual != 0) ||
                        !full_index(g, d.b, q[d.b], along, d.alpha_dual != 0))
                        return;
                    const PetscInt aq = g.al.index(q[0], q[1], q[2], slot), ap = g.al.index(p[0], p[1], p[2], slot);
                    Scalar ip = Scalar(1) / ma(g.mal.index(p[0], p[1], p[2], d.ma_slot));
                    Scalar iq = Scalar(1) / ma(g.mal.index(q[0], q[1], q[2], d.ma_slot));
                    if (phys) {
                        ip *= ind(ap);
                        iq *= ind(aq);
                    }
                    const Scalar diff = f * (a(aq) * iq - a(ap) * ip);
                    Kokkos::atomic_add(&to(aq), diff * iq);
                    Kokkos::atomic_add(&to(ap), -diff * ip);
                });
        }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(aloc, &a));
    DECLIB_PETSC(VecRestoreKokkosView(ma_, &ma));
    DECLIB_PETSC(VecRestoreKokkosView(yl, &to));
    if (iloc) DECLIB_PETSC(VecRestoreKokkosView(iloc, &ind));
    DECLIB_PETSC(DMLocalToGlobal(adm_, yl, ADD_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(adm_, &yl));
}

void InteriorKernel::epsilon_mask(int bb, int cc, Form& out) const
{
    const IxGrid g = grid_;
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
    DECLIB_PETSC(VecSet(yloc, 0));
    Kokkos::View<PetscScalar*, MemSpace> y;
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    for (const auto& grp : groups_) {
        if (grp.ndir != 1 || grp.dirs[0].b != bb || cc >= g.ncomp) continue;
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const int slot = grp.out_slot[cc];
        Kokkos::parallel_for(
            "declib::interior_epsilon_mask", policy,
            KOKKOS_LAMBDA(int i, int j, int k) { y(g.tl.index(i, j, k, slot)) = 1; });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
    DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
}

void InteriorKernel::apply(const Form& X, const Form& alpha, Form& out, bool x_exterior, bool alpha_exterior,
                           bool exterior_layout) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    ConstView x, a, mx, ma, mt, xe, ae;
    View y;
    Vec xloc = X.local_vec();
    Vec aloc = alpha.local_vec();
    Vec xext = x_exterior ? X.exterior_vec() : nullptr;
    Vec aext = alpha_exterior ? alpha.exterior_vec() : nullptr;
    Vec zero = nullptr;
    if (!aext && exterior_layout) {
        DECLIB_PETSC(DMGetLocalVector(adm_, &zero));
        DECLIB_PETSC(VecSet(zero, 0));
        aext = zero;
    }
    if (xext) DECLIB_PETSC(VecGetKokkosView(xext, &xe));
    if (aext) DECLIB_PETSC(VecGetKokkosView(aext, &ae));
    const PetscScalar* xep = xext ? xe.data() : nullptr;
    const PetscScalar* aep = aext ? ae.data() : nullptr;
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
    DECLIB_PETSC(VecSet(yloc, 0));
    DECLIB_PETSC(VecGetKokkosView(xloc, &x));
    DECLIB_PETSC(VecGetKokkosView(aloc, &a));
    DECLIB_PETSC(VecGetKokkosView(mx_, &mx));
    DECLIB_PETSC(VecGetKokkosView(ma_, &ma));
    DECLIB_PETSC(VecGetKokkosView(mt_, &mt));
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    IxGrid gm = grid_for(&alpha);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_block", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt(g.mtl.index(i, j, k, gr.mt_slot));
                    for (int c = 0; c < g.ncomp; ++c) {
                        Scalar acc = 0;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            BlockPlan P;
                            make_block_plan(g, gr, d, c, p, x.data(), xep, nullptr, nullptr, a.data(), aep, mx.data(),
                                            ma.data(), P);
                            Scalar cq[5];
                            block_vel_coefs(P, [&](int m) { return P.v[m]; }, cq);
                            block_add_constants(P, cq);
                            const Scalar val = block_flux(P, cq);
                            acc += d.sign * tm * val;
                        }
                        y(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt(g.mtl.index(i, j, k, gr.mt_slot));
                for (int c = 0; c < g.ncomp; ++c) {
                    Scalar acc = 0;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        IxPlan P;
                        make_plan(g, gr, d, c, p, x.data(), xep, nullptr, nullptr, a.data(), aep, mx.data(), ma.data(),
                                  P);
                        Scalar val = 0;
                        for (int r = 0; r < P.n; ++r)
                            val += plan_form_coef(P, r) * (dot6(P.lam[r], P.cell[r].v) + P.k[r]);
                        for (int q = 0; q < P.nu; ++q) val += P.K[q] * P.u[q];
                        acc += d.sign * tm * val;
                    }
                    y(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &x));
    DECLIB_PETSC(VecRestoreKokkosView(aloc, &a));
    if (xext) DECLIB_PETSC(VecRestoreKokkosView(xext, &xe));
    if (aext) DECLIB_PETSC(VecRestoreKokkosView(aext, &ae));
    if (zero) DECLIB_PETSC(DMRestoreLocalVector(adm_, &zero));
    DECLIB_PETSC(VecRestoreKokkosView(mx_, &mx));
    DECLIB_PETSC(VecRestoreKokkosView(ma_, &ma));
    DECLIB_PETSC(VecRestoreKokkosView(mt_, &mt));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
    DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, out.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
}

namespace {

// Host access to ghosted local vectors for assembly.
struct HostArrays {
    const PetscScalar *x = nullptr, *a = nullptr, *mx = nullptr, *ma = nullptr, *mt = nullptr;
    const PetscScalar *xe = nullptr, *ae = nullptr;
    Vec vx = nullptr, va = nullptr, vmx, vma, vmt, vxe = nullptr, vae = nullptr;
    HostArrays(Vec x_, Vec a_, Vec mx_, Vec ma_, Vec mt_, Vec xe_ = nullptr, Vec ae_ = nullptr)
        : vx(x_), va(a_), vmx(mx_), vma(ma_), vmt(mt_), vxe(xe_), vae(ae_)
    {
        if (vx) DECLIB_PETSC(VecGetArrayRead(vx, &x));
        if (va) DECLIB_PETSC(VecGetArrayRead(va, &a));
        if (vxe) DECLIB_PETSC(VecGetArrayRead(vxe, &xe));
        if (vae) DECLIB_PETSC(VecGetArrayRead(vae, &ae));
        DECLIB_PETSC(VecGetArrayRead(vmx, &mx));
        DECLIB_PETSC(VecGetArrayRead(vma, &ma));
        DECLIB_PETSC(VecGetArrayRead(vmt, &mt));
    }
    ~HostArrays()
    {
        if (vx) VecRestoreArrayRead(vx, &x);
        if (va) VecRestoreArrayRead(va, &a);
        if (vxe) VecRestoreArrayRead(vxe, &xe);
        if (vae) VecRestoreArrayRead(vae, &ae);
        VecRestoreArrayRead(vmx, &mx);
        VecRestoreArrayRead(vma, &ma);
        VecRestoreArrayRead(vmt, &mt);
    }
    HostArrays(const HostArrays&) = delete;
    HostArrays& operator=(const HostArrays&) = delete;
};

} // namespace

namespace {

// Weights of the value at the boundary from values at distances 1/2, 3/2,
// 5/2 cells: point values (quadratic, linear or constant extrapolation).
void point_weights(int m, Scalar* w)
{
    if (m >= 3) {
        w[0] = Scalar(15) / 8, w[1] = Scalar(-10) / 8, w[2] = Scalar(3) / 8;
    } else if (m == 2) {
        w[0] = Scalar(1.5), w[1] = Scalar(-0.5), w[2] = 0;
    } else {
        w[0] = 1, w[1] = 0, w[2] = 0;
    }
}

// Weights of the point value at the boundary from averages: over the outer
// half [0, 1/2] of the cut cell and the cells [1/2, 3/2], [3/2, 5/2] beyond
// it (half), or over the cells [1/2, 3/2], [3/2, 5/2], [5/2, 7/2] alone.
void average_weights(int m, bool half, Scalar* w)
{
    if (half) {
        if (m >= 3) w[0] = Scalar(23) / 15, w[1] = Scalar(-41) / 60, w[2] = Scalar(3) / 20;
        else if (m == 2) w[0] = Scalar(4) / 3, w[1] = Scalar(-1) / 3, w[2] = 0;
        else w[0] = 1, w[1] = 0, w[2] = 0;
    } else if (m >= 3) {
        w[0] = Scalar(71) / 24, w[1] = Scalar(-70) / 24, w[2] = Scalar(23) / 24;
    } else if (m == 2) {
        w[0] = 2, w[1] = -1, w[2] = 0;
    } else {
        w[0] = 1, w[1] = 0, w[2] = 0;
    }
}

// The exterior value at q of a whole cell beyond the boundary, for a piece
// that is cut along the axes in `cuts`, where it is the part inside the
// domain, a quarter cell from the cell's centre: the values of the whole
// cells are interpolated there, (3/4, 1/4) with the next cell inward. Still
// an integral over the whole cell, to divide by its whole measure.
// The terms of clipped_value(): f(idx, w) for each exterior value ae[idx] it reads, w its weight times scale.
template <class F>
void clipped_value_terms(const IxGrid& g, const stag::detail::LocalLayout& L, int slot, const int* q, unsigned cuts,
                         Scalar scale, F&& f)
{
    const int nq = 1 << g.n;
    for (int bits = 0; bits < nq; ++bits) {
        if (bits & ~static_cast<int>(cuts)) continue;
        int kdx[3] = {q[0], q[1], q[2]};
        Scalar w = 1;
        for (int a = 0; a < g.n; ++a) {
            if (!((cuts >> a) & 1u)) continue;
            Scalar win, wnext;
            cut_weights(g.ax[a], q[a], win, wnext);
            if ((bits >> a) & 1) {
                kdx[a] += q[a] == 0 ? 1 : -1;
                w *= wnext;
            } else {
                w *= win;
            }
        }
        if (!in_box(L, kdx)) {
            for (int a = 0; a < 3; ++a) kdx[a] = q[a];
        }
        // With uniform dual cells the whole cells interpolated differ in
        // width: scale each to the width of the cell at q.
        for (int a = 0; a < g.n; ++a)
            if (((cuts >> a) & 1u) && kdx[a] != q[a] && g.ax[a].irregular())
                w *= whole_dual_width(g.ax[a], q[a]) / whole_dual_width(g.ax[a], kdx[a]);
        f(static_cast<int>(L.index(kdx[0], kdx[1], kdx[2], slot)), scale * w);
    }
}

Scalar clipped_value(const IxGrid& g, const PetscScalar* ae, const stag::detail::LocalLayout& L, int slot,
                     const int* q, unsigned cuts)
{
    Scalar s = 0;
    clipped_value_terms(g, L, slot, q, cuts, Scalar(1), [&](int idx, Scalar w) { s += w * ae[idx]; });
    return s;
}

// Weights of the point value at the wall xw from point values at pos[0..m)
// (m <= 3): point_weights() with uniform primal cells along the axis,
// polynomial extrapolation from the positions with uniform dual cells.
void wall_point_weights(const stag::AxisGrid& G, int m, const Real* pos, Real xw, Scalar* w)
{
    if (!G.irregular()) {
        point_weights(m, w);
        return;
    }
    Real ww[3] = {0, 0, 0};
    stag::detail::moment_weights(std::min(m, 3), pos, pos, xw, xw, 0, ww);
    for (int q = 0; q < 3; ++q) w[q] = q < m ? Scalar(ww[q]) : Scalar(0);
}

// Weights of the point value at the wall xw from averages over [lo[q], hi[q]]
// (m <= 3): average_weights() with uniform primal cells along the axis.
void wall_average_weights(const stag::AxisGrid& G, int m, bool half, const Real* lo, const Real* hi, Real xw,
                          Scalar* w)
{
    if (!G.irregular()) {
        average_weights(m, half, w);
        return;
    }
    Real ww[3] = {0, 0, 0};
    stag::detail::moment_weights(std::min(m, 3), lo, hi, xw, xw, 0, ww);
    for (int q = 0; q < 3; ++q) w[q] = q < m ? Scalar(ww[q]) : Scalar(0);
}

// Axes other than `skip` along which a piece at p of cells extending along
// `extent` is cut by the boundary.
unsigned cut_axes(const IxGrid& g, const int* p, unsigned extent, unsigned skip)
{
    unsigned cuts = 0;
    for (int a = 0; a < g.n; ++a)
        if (!g.periodic[a] && !((skip >> a) & 1u) && ((extent >> a) & 1u) && (p[a] == 0 || p[a] == g.N[a]))
            cuts |= 1u << a;
    return cuts;
}

} // namespace

void InteriorKernel::boundary_walk(const Form& X, bool trace, const Form* data, std::vector<PetscInt>& ri,
                                   std::vector<PetscInt>& ci, std::vector<PetscScalar>& v, PetscScalar* yloc,
                                   PetscScalar* extloc, std::vector<IxInflowTerm>* inflow) const
{
    IxGrid gm = grid_;
    CarrierAccess jinv_access(nullptr, gm, true, jinv_.get(), ind_.get());
    const IxGrid& g = gm;
    for (int a = 0; a < g.n; ++a)
        if (!g.periodic[a] && !(g.h[a] > 0))
            throw TypeError("interior product: boundary fluxes of dual-hosted forms need a rectilinear geometry");
    const bool ext_x = X.has_exterior_values();
    // Flux: the exterior values of alpha (layout al); trace: those of the
    // traced form, in the layout of the targets (tl).
    HostArrays h(X.local_vec(), nullptr, mx_, ma_, mt_, ext_x ? X.exterior_vec() : nullptr,
                 data ? data->exterior_vec() : nullptr);
    // Outflow: the flux must be at least linear across the half cell, or its
    // divergence there is inconsistent; the trace is always quadratic.
    const int mout = g.kind == ReconUpwind && !trace ? 2 : 3;
    // Whole width along a of the cells at index j that extend along a (dual
    // cells): h with uniform primal cells.
    auto width = [&](int a, int j) { return g.ax[a].irregular() ? whole_dual_width(g.ax[a], j) : g.h[a]; };
    for (const auto& grp : groups_) {
        for (int nu = 0; nu < g.n; ++nu) {
            if (g.periodic[nu] || !((grp.dst_axes >> nu) & 1u)) continue;
            // The direction across the boundary: its cells T + nu are the cut cells.
            int dn = -1;
            for (int dd = 0; dd < grp.ndir; ++dd)
                if (grp.dirs[dd].b == nu) dn = dd;
            if (dn < 0) continue;
            const IxDir& dnu = grp.dirs[dn];
            const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
            const int N = g.N[nu];
            const stag::AxisGrid& G = g.ax[nu];
            for (int side = 0; side < 2; ++side) {
                const bool low = side == 0;
                if (low ? box.lo[nu] != 0 : box.hi[nu] != N) continue;
                // Inward step and the targets at h/2, 3h/2, 5h/2 from the
                // boundary (h, 2h, 3h with uniform dual cells).
                const int in = low ? 1 : -1;
                const int t0 = low ? 0 : N - 1;
                const Real xw = low ? G.origin : G.origin + G.length;
                Scalar wout[3];
                {
                    const Real pos[3] = {G.centre(t0), G.centre(t0 + in), G.centre(t0 + 2 * in)};
                    wall_point_weights(G, mout, pos, xw, wout);
                }
                Scalar wu[2] = {Scalar(1.5), Scalar(-0.5)};
                if (G.irregular()) {
                    const Real pos[2] = {G.centre(t0), G.centre(t0 + in)};
                    Real ww[2];
                    stag::detail::moment_weights(2, pos, pos, xw, xw, 0, ww);
                    wu[0] = ww[0];
                    wu[1] = ww[1];
                }
                const int cut = low ? 0 : N; // index of the cut cells along nu
                // Exterior cells along nu at 1, 2, 3 steps out: those extending
                // along nu (the cut cells' row) and those normal to nu.
                const int ext_along[3] = {low ? -1 : N + 1, low ? -2 : N + 2, low ? -3 : N + 3};
                const int ext_normal[3] = {low ? -1 : N, low ? -2 : N + 1, low ? -3 : N + 2};
                const Scalar inc = low ? -dnu.sign : dnu.sign; // incidence of the piece in the cut cell
                int lo[3] = {box.lo[0], box.lo[1], box.lo[2]}, hi[3] = {box.hi[0], box.hi[1], box.hi[2]};
                lo[nu] = 0;
                hi[nu] = 1;
                for (int kk = lo[2]; kk < hi[2]; ++kk)
                    for (int jj = lo[1]; jj < hi[1]; ++jj)
                        for (int ii = lo[0]; ii < hi[0]; ++ii) {
                            int p0[3] = {ii, jj, kk}, p1[3] = {ii, jj, kk};
                            p0[nu] = t0;
                            p1[nu] = t0 + in;
                            auto u_at = [&](const IxDir& d) {
                                const Scalar u0 = velocity(g, d, p0, h.x, h.xe, h.mx);
                                if (!in_box(g.tl, p1) || N < 2) return u0;
                                return wu[0] * u0 + wu[1] * velocity(g, d, p1, h.x, h.xe, h.mx);
                            };
                            const Scalar un = u_at(dnu);
                            const bool outflow = low ? un < 0 : un > 0;
                            int ps[3] = {ii, jj, kk};
                            ps[nu] = cut;
                            if (trace && h.ae) {
                                // The trace from the exterior values, at the parallel
                                // cells 1/2, 3/2, 5/2 out: it completes the outer part on
                                // every piece, and is the trace itself on inflow pieces.
                                int m = 0;
                                for (; m < 3; ++m) {
                                    int q[3] = {ii, jj, kk};
                                    q[nu] = ext_normal[m];
                                    if (!in_box(g.tl, q)) break;
                                }
                                Scalar w[3];
                                {
                                    const Real pos[3] = {G.centre(ext_normal[0]), G.centre(ext_normal[1]),
                                                         G.centre(ext_normal[2])};
                                    wall_point_weights(G, m, pos, xw, w);
                                }
                                // As densities: beyond the boundary the cells are whole even
                                // where the piece is cut along another axis.
                                const unsigned tcuts = cut_axes(g, ps, grp.span, 1u << nu);
                                Scalar meas = 1;
                                for (int a = 0; a < g.n; ++a)
                                    if ((grp.span >> a) & 1u) meas *= width(a, ps[a]);
                                const Scalar tm = h.mt[g.mtl.index(p0[0], p0[1], p0[2], grp.mt_slot)];
                                for (int c = 0; c < g.ncomp; ++c) {
                                    Scalar tr = 0;
                                    for (int q = 0; q < m; ++q) {
                                        int pq[3] = {ii, jj, kk};
                                        pq[nu] = ext_normal[q];
                                        tr += w[q] * clipped_value(g, h.ae, g.tl, grp.out_slot[c], pq, tcuts);
                                    }
                                    tr *= tm / meas;
                                    const int row = g.al.index(ps[0], ps[1], ps[2], dnu.a_slot[c]);
                                    if (extloc) extloc[row] -= inc * tr;
                                    if (yloc && !outflow) yloc[row] += inc * tr;
                                }
                            }
                            if (outflow) {
                                for (int q = 0; q < 3; ++q) {
                                    if (wout[q] == Scalar(0)) continue;
                                    int pq[3] = {ii, jj, kk};
                                    pq[nu] = t0 + q * in;
                                    if (pq[nu] < 0 || pq[nu] > N - 1 || !in_box(g.tl, pq))
                                        throw Error("interior product: the boundary fluxes of dual-hosted forms need 3 "
                                                    "cells along a non-periodic axis, 2 of them on each rank");
                                    for (int c = 0; c < g.ncomp; ++c) {
                                        ri.push_back(g.al.index(ps[0], ps[1], ps[2], dnu.a_slot[c]));
                                        ci.push_back(g.tl.index(pq[0], pq[1], pq[2], grp.out_slot[c]));
                                        v.push_back(inc * wout[q]);
                                    }
                                }
                                continue;
                            }
                            if (trace || (!inflow && (!yloc || !h.ae))) continue;
                            // Inflow: |tau| sum_b sign_b u^b a_b from the exterior values.
                            const Scalar tm = h.mt[g.mtl.index(p0[0], p0[1], p0[2], grp.mt_slot)];
                            for (int dd = 0; dd < grp.ndir; ++dd) {
                                const IxDir& d = grp.dirs[dd];
                                const Scalar u = u_at(d);
                                // Full measure of the cells T + b.
                                const unsigned FS = stag::complement(d.a_mask, g.n);
                                // Along nu h; along b != nu the first of the two cells beside tau.
                                Scalar meas = 1;
                                for (int a = 0; a < g.n; ++a)
                                    if ((FS >> a) & 1u)
                                        meas *= a == nu ? g.h[a] : width(a, a == d.b ? ps[a] + d.left_off : ps[a]);
                                // Across the boundary, the outer half of the cut cell
                                // comes first, unless the cell is cut along another axis
                                // too (its outer part is then not a half cell).
                                bool half = d.b == nu;
                                for (int a = 0; a < g.n && half; ++a)
                                    if (a != nu && !g.periodic[a] && ((FS >> a) & 1u) && (ps[a] == 0 || ps[a] == g.N[a]))
                                        half = false;
                                int ext_cells[3];
                                for (int q = 0; q < 3; ++q)
                                    ext_cells[q] = d.b != nu ? ext_normal[q] : half ? (q == 0 ? cut : ext_along[q - 1])
                                                                                    : ext_along[q];
                                const int* ext = ext_cells;
                                int m = 0;
                                for (; m < 3; ++m) {
                                    int q[3] = {ii, jj, kk};
                                    q[nu] = ext[m];
                                    if (!in_box(g.al, q)) break;
                                    if (d.b != nu) {
                                        q[d.b] += d.left_off + 1;
                                        if (!in_box(g.al, q)) break;
                                    }
                                }
                                if (m == 0)
                                    throw Error("interior product: inflow data of dual-hosted forms need a ghost layer");
                                const unsigned cuts = cut_axes(g, ps, FS, (1u << nu) | (1u << d.b));
                                // The pieces along nu: their outward extents (b == nu: the outer
                                // part of the cut cell, then whole cells), or the points where the
                                // cells normal to nu sit; with fac the ratio of h to their widths.
                                Real plo[3], phi[3];
                                Scalar fac[3] = {1, 1, 1};
                                for (int q = 0; q < 3; ++q) {
                                    if (d.b != nu) {
                                        plo[q] = phi[q] = G.centre(ext[q]);
                                        continue;
                                    }
                                    stag::detail::cell_extent(G, ext[q], true, true, true, plo[q], phi[q]);
                                    if (half && q == 0) {
                                        if (low) phi[q] = xw;
                                        else plo[q] = xw;
                                    }
                                    if (half && q == 0) fac[q] = 2;
                                    if (G.irregular()) fac[q] = G.h / (phi[q] - plo[q]);
                                }
                                Scalar w[3];
                                if (d.b == nu) wall_average_weights(G, m, half, plo, phi, xw, w);
                                else wall_point_weights(G, m, plo, xw, w);
                                // Centered along b != nu: the two cells beside tau, the second
                                // scaled to the width of the first.
                                Scalar wb[2] = {Scalar(0.5), Scalar(0.5)}, rb = 1;
                                if (d.b != nu && g.ax[d.b].irregular()) {
                                    const stag::AxisGrid& Gb = g.ax[d.b];
                                    const int j0 = ps[d.b] + d.left_off;
                                    Real lo[2], hi[2], ww[2];
                                    stag::detail::cell_extent(Gb, j0, true, true, true, lo[0], hi[0]);
                                    stag::detail::cell_extent(Gb, j0 + 1, true, true, true, lo[1], hi[1]);
                                    const Real xt = Gb.centre(ps[d.b]);
                                    if (stag::detail::moment_weights(2, lo, hi, xt, xt, 0, ww)) {
                                        wb[0] = ww[0];
                                        wb[1] = ww[1];
                                    }
                                    rb = (hi[0] - lo[0]) / (hi[1] - lo[1]);
                                }
                                for (int c = 0; c < g.ncomp; ++c) {
                                    // Linear in the exterior values: y[row] += K sum_terms wt ae[idx], recorded
                                    // as terms with `inflow`.
                                    const PetscInt row = g.al.index(ps[0], ps[1], ps[2], dnu.a_slot[c]);
                                    const Scalar K = inc * tm * d.sign * u / meas;
                                    auto term = [&](int idx, Scalar wt) {
                                        if (inflow) inflow->push_back({row, idx, K * wt});
                                        else yloc[row] += K * wt * h.ae[idx];
                                    };
                                    for (int q = 0; q < m; ++q) {
                                        int pq[3] = {ii, jj, kk};
                                        pq[nu] = ext[q];
                                        if (d.b == nu) {
                                            // The outer half has half the measure.
                                            clipped_value_terms(g, g.al, d.a_slot[c], pq, cuts, fac[q] * w[q], term);
                                        }
                                        else if (!g.ax[d.b].irregular()) {
                                            // Centered along b: the two cells beside tau.
                                            pq[d.b] += d.left_off;
                                            clipped_value_terms(g, g.al, d.a_slot[c], pq, cuts, w[q] / 2, term);
                                            ++pq[d.b];
                                            clipped_value_terms(g, g.al, d.a_slot[c], pq, cuts, w[q] / 2, term);
                                        }
                                        else {
                                            pq[d.b] += d.left_off;
                                            clipped_value_terms(g, g.al, d.a_slot[c], pq, cuts, w[q] * wb[0], term);
                                            ++pq[d.b];
                                            clipped_value_terms(g, g.al, d.a_slot[c], pq, cuts, w[q] * wb[1] * rb,
                                                                term);
                                        }
                                    }
                                }
                            }
                        }
            }
        }
    }
}

void InteriorKernel::add_boundary_fluxes(const Form& X, const Form& alpha, const Form& t, Form& y) const
{
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    Vec yl;
    DECLIB_PETSC(DMGetLocalVector(adm_, &yl));
    DECLIB_PETSC(VecSet(yl, 0));
    PetscScalar* ya;
    DECLIB_PETSC(VecGetArray(yl, &ya));
    boundary_walk(X, false, alpha.has_exterior_values() ? &alpha : nullptr, ri, ci, v, ya, nullptr);
    const PetscScalar* ta;
    Vec tl = t.local_vec();
    DECLIB_PETSC(VecGetArrayRead(tl, &ta));
    for (std::size_t e = 0; e < v.size(); ++e) ya[ri[e]] += v[e] * ta[ci[e]];
    DECLIB_PETSC(VecRestoreArrayRead(tl, &ta));
    DECLIB_PETSC(VecRestoreArray(yl, &ya));
    DECLIB_PETSC(DMLocalToGlobal(adm_, yl, ADD_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(adm_, &yl));
}

void InteriorKernel::inflow_fluxes(const Form& X, const Form& in, Form& out, bool transpose) const
{
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    std::vector<IxInflowTerm> terms;
    boundary_walk(X, false, nullptr, ri, ci, v, nullptr, nullptr, &terms);
    DECLIB_PETSC(VecSet(out.global_vec(), 0));
    out.clear_data();
    if (!transpose) {
        Vec ine = in.exterior_vec();
        if (!ine) return;
        Vec yl;
        DECLIB_PETSC(DMGetLocalVector(adm_, &yl));
        DECLIB_PETSC(VecSet(yl, 0));
        PetscScalar* ya;
        const PetscScalar* ea;
        DECLIB_PETSC(VecGetArray(yl, &ya));
        DECLIB_PETSC(VecGetArrayRead(ine, &ea));
        for (const auto& t : terms) ya[t.row] += t.v * ea[t.col];
        DECLIB_PETSC(VecRestoreArrayRead(ine, &ea));
        DECLIB_PETSC(VecRestoreArray(yl, &ya));
        DECLIB_PETSC(DMLocalToGlobal(adm_, yl, ADD_VALUES, out.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(adm_, &yl));
        return;
    }
    Vec e = out.exterior_vec_mut();
    DECLIB_PETSC(VecSet(e, 0));
    PetscScalar* ea;
    const PetscScalar* wa;
    Vec wl = in.local_vec();
    DECLIB_PETSC(VecGetArray(e, &ea));
    DECLIB_PETSC(VecGetArrayRead(wl, &wa));
    for (const auto& t : terms) ea[t.col] += t.v * wa[t.row];
    DECLIB_PETSC(VecRestoreArrayRead(wl, &wa));
    DECLIB_PETSC(VecRestoreArray(e, &ea));
    stag::detail::fold_exterior(adm_, e);
}

Mat InteriorKernel::assemble_boundary_closure(const Form& X, bool trace, MatType type) const
{
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    boundary_walk(X, trace, nullptr, ri, ci, v, nullptr, nullptr);
    return assemble_coo_local(adm_, tdm_, ri, ci, v, type);
}

void InteriorKernel::add_boundary_traces(const Form& X, const Form& alpha, Form& da) const
{
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    Vec yl;
    DECLIB_PETSC(DMGetLocalVector(adm_, &yl));
    DECLIB_PETSC(VecSet(yl, 0));
    PetscScalar *ya, *ea;
    DECLIB_PETSC(VecGetArray(yl, &ya));
    Vec ext = da.exterior_vec_mut();
    DECLIB_PETSC(VecGetArray(ext, &ea));
    boundary_walk(X, true, alpha.has_exterior_values() ? &alpha : nullptr, ri, ci, v, ya, ea);
    DECLIB_PETSC(VecRestoreArray(ext, &ea));
    const PetscScalar* ta;
    Vec tl = alpha.local_vec();
    DECLIB_PETSC(VecGetArrayRead(tl, &ta));
    for (std::size_t e = 0; e < v.size(); ++e) ya[ri[e]] += v[e] * ta[ci[e]];
    DECLIB_PETSC(VecRestoreArrayRead(tl, &ta));
    DECLIB_PETSC(VecRestoreArray(yl, &ya));
    DECLIB_PETSC(DMLocalToGlobal(adm_, yl, ADD_VALUES, da.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(adm_, &yl));
}

Mat InteriorKernel::assemble_in_form(const Form& X, const Form* alpha_ref, MatType type, bool exterior_layout,
                                     IxWeights weights, const Form* Xdir) const
{
    if (grid_.kind >= ReconWeno3 && !alpha_ref)
        throw Error("interior product: a nonlinear reconstruction needs a reference form to linearize at");
    IxGrid gm = grid_for(alpha_ref);
    CarrierAccess carrier_access(carrier_, gm, true, jinv_.get(), ind_.get());
    WeightsAccess weights_access(weights, gm, true, reference_.kind != RefNone);
    ReferenceAccess reference_access(reference_, gm, true);
    bind_tables(gm, true);
    const IxGrid g = gm;
    // The weights are frozen at alpha_ref with its exterior values; the
    // entries are the derivatives with respect to the degrees of freedom.
    Vec aext = alpha_ref ? alpha_ref->exterior_vec() : nullptr;
    Vec zero = nullptr;
    if (!aext && exterior_layout) {
        DECLIB_PETSC(DMGetLocalVector(adm_, &zero));
        DECLIB_PETSC(VecSet(zero, 0));
        aext = zero;
    }
    struct ZeroGuard {
        DM dm;
        Vec* v;
        ~ZeroGuard()
        {
            if (*v) DMRestoreLocalVector(dm, v);
        }
    } zero_guard{adm_, &zero};
    HostArrays h(X.local_vec(), alpha_ref ? alpha_ref->local_vec() : nullptr, mx_, ma_, mt_, X.exterior_vec(), aext);
    HostArrays hd(Xdir ? Xdir->local_vec() : nullptr, nullptr, mx_, ma_, mt_, Xdir ? Xdir->exterior_vec() : nullptr);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    // Adds coef * (reconstructed density) at a target, as matrix entries.
    auto add = [&](int row, const IxCell& cell, const Scalar* lam, Scalar coef) {
        for (int m = 0; m < ix_slots; ++m) {
            if (lam[m] == Scalar(0) || cell.aidx[m] < 0) continue;
            ri.push_back(row);
            ci.push_back(cell.aidx[m]);
            v.push_back(coef * lam[m] * cell.ainv[m]);
        }
    };
    auto block_plan = std::make_unique<BlockPlan>();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = h.mt[g.mtl.index(i, j, k, grp.mt_slot)];
                    for (int c = 0; c < g.ncomp; ++c) {
                        const int row = g.tl.index(i, j, k, grp.out_slot[c]);
                        for (int dd = 0; dd < grp.ndir; ++dd) {
                            const IxDir& d = grp.dirs[dd];
                            const Scalar w = d.sign * tm;
                            if (g.block) {
                                auto& B = *block_plan;
                                make_block_plan(g, grp, d, c, p, h.x, h.xe, hd.x, hd.xe, h.a, h.ae,
                                                h.mx, h.ma, B);
                                for (int m = 0; m < B.ncell; ++m) {
                                    if (B.aidx[m] < 0) continue;
                                    const Scalar coef = w * block_form_coef(B, m);
                                    if (coef == Scalar(0)) continue;
                                    ri.push_back(row);
                                    ci.push_back(B.aidx[m]);
                                    v.push_back(coef * B.ainv[m]);
                                }
                                continue;
                            }
                            IxPlan P;
                            make_plan(g, grp, d, c, p, h.x, h.xe, hd.x, hd.xe, h.a, h.ae, h.mx, h.ma, P);
                            for (int r = 0; r < P.n; ++r) add(row, P.cell[r], P.lam[r], w * plan_form_coef(P, r));
                        }
                    }
                }
    }
    return assemble_coo_local(tdm_, adm_, ri, ci, v, type);
}

Mat InteriorKernel::neighbour_pattern(MatType type) const
{
    if (near_rows(grid_) == 0 || !limits_faces()) return nullptr;
    const IxGrid& g = grid_;
    const int reach = near_reach(g);
    HostArrays h(nullptr, nullptr, mx_, ma_, mt_, nullptr, nullptr);
    std::vector<PetscInt> ri, ci;
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int p[3] = {i, j, k};
                    IxPlan P;
                    IxTerms T;
                    bool split = false;
                    plan_layout(g, grp, p, P, T, split);
                    for (int c = 0; c < g.ncomp; ++c)
                        for (int dd = 0; dd < grp.ndir; ++dd) {
                            const IxDir& d = grp.dirs[dd];
                            for (int r = 0; r < P.n; ++r)
                                for (int row = 0; row < near_rows(g); ++row) {
                                    int o[3];
                                    near_offset(g, d.b, row, o);
                                    const int t[3] = {P.q[r][0] + o[0], P.q[r][1] + o[1], P.q[r][2] + o[2]};
                                    IxCell cell;
                                    beside_density(g, d, c, t, nullptr, nullptr, h.ma, ix_left - reach,
                                                   ix_right + reach, cell);
                                    for (int m = 0; m < ix_slots; ++m)
                                        if (cell.aidx[m] >= 0) {
                                            ri.push_back(g.tl.index(i, j, k, grp.out_slot[c]));
                                            ci.push_back(cell.aidx[m]);
                                        }
                                }
                        }
                }
    }
    std::vector<PetscScalar> v(ri.size(), PetscScalar(1));
    return assemble_coo_local(tdm_, adm_, ri, ci, v, type);
}

Mat InteriorKernel::assemble_in_vector(const Form& alpha, MatType type, const Form* Xdir) const
{
    if (grid_.kind != ReconCentered && !Xdir)
        throw TypeError("interior product: only the centered reconstruction is linear in the vector field");
    IxGrid gm = grid_for(&alpha);
    CarrierAccess carrier_access(carrier_, gm, true, jinv_.get(), ind_.get());
    ReferenceAccess reference_access(reference_, gm, true);
    bind_tables(gm, true);
    const IxGrid g = gm;
    HostArrays h(nullptr, alpha.local_vec(), mx_, ma_, mt_, nullptr, alpha.exterior_vec());
    // The upwind side from Xdir, with its exterior values.
    Vec xdl = Xdir ? Xdir->local_vec() : nullptr, xde = Xdir ? Xdir->exterior_vec() : nullptr;
    const PetscScalar *xd = nullptr, *xdx = nullptr;
    if (xdl) DECLIB_PETSC(VecGetArrayRead(xdl, &xd));
    if (xde) DECLIB_PETSC(VecGetArrayRead(xde, &xdx));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    // Adds coef * u^b at the target q (order index o), as matrix entries.
    // On the stencils of the value at Xdir (with its exterior values where it has them).
    const bool xext = xdx != nullptr;
    auto add = [&](int row, const IxDir& d, const int* q, Scalar coef, int o = -1) {
        velocity_points(
            g, d, q, h.mx, xext,
            [&](int idx, Scalar cx, Scalar) {
                ri.push_back(row);
                ci.push_back(idx);
                v.push_back(coef * cx);
            },
            o);
    };
    auto block_plan = std::make_unique<BlockPlan>(), block_scratch = std::make_unique<BlockPlan>();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = h.mt[g.mtl.index(i, j, k, grp.mt_slot)];
                    for (int c = 0; c < g.ncomp; ++c) {
                        const int row = g.tl.index(i, j, k, grp.out_slot[c]);
                        for (int dd = 0; dd < grp.ndir; ++dd) {
                            const IxDir& d = grp.dirs[dd];
                            const Scalar w = d.sign * tm;
                            if (g.block) {
                                auto& B = *block_plan;
                                Scalar cq[5];
                                block_vector_coefs(g, grp, d, c, p, xd, xdx, h.a, h.ae, h.mx, h.ma, B, *block_scratch,
                                                   cq);
                                for (int q = 0; q < B.n; ++q)
                                    if (cq[q] != Scalar(0)) add(row, d, B.q[q], w * cq[q]);
                                continue;
                            }
                            IxPlan P;
                            Scalar cq[ix_plan_max];
                            plan_vector_coefs(g, grp, d, c, p, xd, xdx, h.a, h.ae, h.mx, h.ma, P, cq);
                            for (int q = 0; q < P.nu; ++q)
                                if (cq[q] != Scalar(0)) add(row, d, P.uq[q], w * cq[q], P.uo[q]);
                        }
                    }
                }
    }
    if (xde) DECLIB_PETSC(VecRestoreArrayRead(xde, &xdx));
    if (xdl) DECLIB_PETSC(VecRestoreArrayRead(xdl, &xd));
    return assemble_coo_local(tdm_, xdm_, ri, ci, v, type);
}

namespace {

// Scoped Kokkos views of a vector, read-only or writable.
struct ReadView {
    Vec v = nullptr;
    Kokkos::View<const PetscScalar*, MemSpace> view;
    explicit ReadView(Vec v_) : v(v_)
    {
        if (v) DECLIB_PETSC(VecGetKokkosView(v, &view));
    }
    ~ReadView()
    {
        if (v) VecRestoreKokkosView(v, &view);
    }
    const PetscScalar* data() const { return v ? view.data() : nullptr; }
    ReadView(const ReadView&) = delete;
    ReadView& operator=(const ReadView&) = delete;
};

// A zeroed local vector of `dm` if `need`, else none: zero exterior values
// for an exterior layout without data.
struct ZeroLocal {
    DM dm;
    Vec v = nullptr;
    ZeroLocal(DM dm_, bool need) : dm(dm_)
    {
        if (!need) return;
        DECLIB_PETSC(DMGetLocalVector(dm, &v));
        DECLIB_PETSC(VecSet(v, 0));
    }
    ~ZeroLocal()
    {
        if (v) DMRestoreLocalVector(dm, &v);
    }
    ZeroLocal(const ZeroLocal&) = delete;
    ZeroLocal& operator=(const ZeroLocal&) = delete;
};

// Zeroed local vector of `dm`, summed into `global` (ADD_VALUES over a
// zeroed global vector) when the scope ends normally.
struct TransposeTarget {
    DM dm;
    Vec local = nullptr;
    Kokkos::View<PetscScalar*, MemSpace> view;
    TransposeTarget(DM dm_) : dm(dm_)
    {
        DECLIB_PETSC(DMGetLocalVector(dm, &local));
        DECLIB_PETSC(VecSet(local, 0));
        DECLIB_PETSC(VecGetKokkosView(local, &view));
    }
    void finish(Vec global)
    {
        Kokkos::fence();
        DECLIB_PETSC(VecRestoreKokkosView(local, &view));
        DECLIB_PETSC(VecSet(global, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm, local, ADD_VALUES, global));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &local));
        local = nullptr;
    }
    // finish() into x, whose natural boundary data become the entries scattered to the cells outside the
    // domain (the covector of the natural data the forward map reads, as the velocity stencils do).
    void finish_with_natural(Form& x)
    {
        Kokkos::fence();
        DECLIB_PETSC(VecRestoreKokkosView(local, &view));
        Vec t;
        DECLIB_PETSC(DMGetLocalVector(dm, &t));
        DECLIB_PETSC(VecSet(t, 0));
        stag::detail::outside_axpy(dm, t, 1, local);
        PetscReal mine, any;
        DECLIB_PETSC(VecNorm(t, NORM_INFINITY, &mine));
        DECLIB_PETSC(MPIU_Allreduce(&mine, &any, 1, MPIU_REAL, MPIU_MAX, PetscObjectComm(reinterpret_cast<PetscObject>(dm))));
        Vec global = x.global_vec();
        DECLIB_PETSC(VecSet(global, 0));
        DECLIB_PETSC(DMLocalToGlobal(dm, local, ADD_VALUES, global));
        DECLIB_PETSC(DMRestoreLocalVector(dm, &local));
        local = nullptr;
        x.clear_boundary_values();
        if (any > 0) {
            stag::detail::outside_axpy(dm, x.local_vec(), 1, t);
            FormBoundaryWriter::mark_covector(x);
        }
        DECLIB_PETSC(DMRestoreLocalVector(dm, &t));
    }
    ~TransposeTarget()
    {
        if (!local) return;
        VecRestoreKokkosView(local, &view);
        DMRestoreLocalVector(dm, &local);
    }
    TransposeTarget(const TransposeTarget&) = delete;
    TransposeTarget& operator=(const TransposeTarget&) = delete;
};

// The exterior part of a covector x: its exterior values, zeroed and scattered into (atomics), then folded over
// the copies of each exterior cell (stag::detail::fold_exterior()) by finish(). Without `need` x gets none.
struct ExteriorTarget {
    DM dm;
    Vec e = nullptr;
    Kokkos::View<PetscScalar*, MemSpace> view;
    ExteriorTarget(DM dm_, Form& x, bool need) : dm(dm_)
    {
        if (!need) {
            x.clear_exterior_values();
            return;
        }
        e = x.exterior_vec_mut();
        DECLIB_PETSC(VecSet(e, 0));
        DECLIB_PETSC(VecGetKokkosView(e, &view));
    }
    bool on() const { return e != nullptr; }
    void finish()
    {
        if (!e) return;
        Kokkos::fence();
        DECLIB_PETSC(VecRestoreKokkosView(e, &view));
        stag::detail::fold_exterior(dm, e);
        e = nullptr;
    }
    ~ExteriorTarget()
    {
        if (e) VecRestoreKokkosView(e, &view);
    }
    ExteriorTarget(const ExteriorTarget&) = delete;
    ExteriorTarget& operator=(const ExteriorTarget&) = delete;
};

} // namespace

void InteriorKernel::apply_frozen(const Form& X, const Form* alpha_ref, const Form& x, Form& y, bool exterior_layout,
                                  IxWeights weights, const Form* Xdir) const
{
    if (grid_.kind >= ReconWeno3 && !alpha_ref)
        throw Error("interior product: a nonlinear reconstruction needs a reference form to linearize at");
    IxGrid gm = grid_for(alpha_ref);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    WeightsAccess weights_access(weights, gm, false, reference_.kind != RefNone);
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView xv(X.local_vec()), av(alpha_ref ? alpha_ref->local_vec() : nullptr), inv(x.local_vec());
    ReadView xev(X.exterior_vec()), aev(alpha_ref ? alpha_ref->exterior_vec() : nullptr);
    ReadView xdv(Xdir ? Xdir->local_vec() : nullptr), xdev(Xdir ? Xdir->exterior_vec() : nullptr);
    const PetscScalar *xdir = xdv.data(), *xdire = xdev.data();
    ZeroLocal zero(adm_, exterior_layout && !aev.data());
    ReadView zv(zero.v);
    // In the exterior layout the exterior values of the input are data, read with the same weights (pencils).
    const bool layout_ext = exterior_layout || aev.data();
    ReadView inev(layout_ext ? x.exterior_vec() : nullptr);
    const PetscScalar* ine = inev.data();
    ReadView mxv(mx_), mav(ma_), mtv(mt_);
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
    DECLIB_PETSC(VecSet(yloc, 0));
    Kokkos::View<PetscScalar*, MemSpace> o;
    DECLIB_PETSC(VecGetKokkosView(yloc, &o));
    const PetscScalar *xd = xv.data(), *ad = av.data(), *in = inv.data(), *mx = mxv.data(), *ma = mav.data(),
                      *mt = mtv.data();
    const PetscScalar *xe = xev.data(), *ae = aev.data() ? aev.data() : zv.data();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_frozen_block", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                    for (int c = 0; c < g.ncomp; ++c) {
                        Scalar acc = 0;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            BlockPlan P;
                            make_block_plan(g, gr, d, c, p, xd, xe, xdir, xdire, ad, ae, mx, ma, P);
                            Scalar cq[5];
                            block_vel_coefs(
                                P, [&](int m) { return P.aidx[m] >= 0 ? P.ainv[m] * in[P.aidx[m]] : Scalar(0); }, cq);
                            const Scalar val = block_flux(P, cq);
                            acc += d.sign * tm * val;
                        }
                        o(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product_frozen", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                auto gather = [&](const IxDir& d, int c, const int* t, const IxCell& cell, const Scalar* lam) {
                    Scalar s = 0;
                    for (int m = 0; m < ix_slots; ++m) {
                        if (lam[m] == Scalar(0) || cell.aidx[m] < 0) continue;
                        s += lam[m] * cell.ainv[m] * in[cell.aidx[m]];
                    }
                    return s + cell_exterior(g, d, c, t, lam, ine, ma);
                };
                for (int c = 0; c < g.ncomp; ++c) {
                    Scalar acc = 0;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        IxPlan P;
                        make_plan(g, gr, d, c, p, xd, xe, xdir, xdire, ad, ae, mx, ma, P);
                        Scalar val = 0;
                        for (int r = 0; r < P.n; ++r)
                            val += plan_form_coef(P, r) * gather(d, c, P.q[r], P.cell[r], P.lam[r]);
                        acc += d.sign * tm * val;
                    }
                    o(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &o));
    DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
}

void InteriorKernel::apply_transpose_in_form(const Form& X, const Form* alpha_ref, const Form& y, Form& x, bool exterior_layout,
                                             const Form* Xdir, IxWeights weights) const
{
    if (grid_.kind >= ReconWeno3 && !alpha_ref)
        throw Error("interior product: a nonlinear reconstruction needs a reference form to linearize at");
    IxGrid gm = grid_for(alpha_ref);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    WeightsAccess weights_access(weights, gm, false, reference_.kind != RefNone);
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView xv(X.local_vec()), av(alpha_ref ? alpha_ref->local_vec() : nullptr), yv(y.local_vec());
    ReadView xev(X.exterior_vec()), aev(alpha_ref ? alpha_ref->exterior_vec() : nullptr);
    ZeroLocal zero(adm_, exterior_layout && !aev.data());
    ReadView zv(zero.v);
    ReadView mxv(mx_), mav(ma_), mtv(mt_), xdv(Xdir ? Xdir->local_vec() : nullptr),
        xdev(Xdir ? Xdir->exterior_vec() : nullptr);
    TransposeTarget out(adm_);
    const auto o = out.view;
    // In the exterior layout the covector has an exterior part (pencils).
    ExteriorTarget ext(adm_, x, (exterior_layout || aev.data()) && !grid_.block);
    const auto oe = ext.view;
    const bool eon = ext.on();
    const PetscScalar *xd = xv.data(), *ad = av.data(), *yd = yv.data(), *mx = mxv.data(), *ma = mav.data(),
                      *mt = mtv.data();
    const PetscScalar *xe = xev.data(), *ae = aev.data() ? aev.data() : zv.data(), *xdir = xdv.data(),
                      *xdire = xdev.data();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_transpose_form_block", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                    for (int c = 0; c < g.ncomp; ++c) {
                        const Scalar yt = yd[g.tl.index(i, j, k, gr.out_slot[c])];
                        if (yt == Scalar(0)) continue;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            const Scalar w = d.sign * tm * yt;
                            BlockPlan P;
                            make_block_plan(g, gr, d, c, p, xd, xe, xdir, xdire, ad, ae, mx, ma, P);
                            for (int m = 0; m < P.ncell; ++m) {
                                if (P.aidx[m] < 0) continue;
                                const Scalar coef = block_form_coef(P, m);
                                if (coef != Scalar(0)) Kokkos::atomic_add(&o(P.aidx[m]), w * coef * P.ainv[m]);
                            }
                        }
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product_transpose_form", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                auto scatter = [&](const IxDir& d, int c, const int* t, const IxCell& cell, const Scalar* lam,
                                   Scalar coef) {
                    Scalar cm[ix_slots];
                    for (int m = 0; m < ix_slots; ++m) {
                        cm[m] = coef * lam[m];
                        if (lam[m] == Scalar(0) || cell.aidx[m] < 0) continue;
                        Kokkos::atomic_add(&o(cell.aidx[m]), cm[m] * cell.ainv[m]);
                    }
                    if (eon) cell_exterior_transpose(g, d, c, t, cm, ma, oe);
                };
                for (int c = 0; c < g.ncomp; ++c) {
                    const Scalar yt = yd[g.tl.index(i, j, k, gr.out_slot[c])];
                    if (yt == Scalar(0)) continue;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        const Scalar w = d.sign * tm * yt;
                        IxPlan P;
                        make_plan(g, gr, d, c, p, xd, xe, xdir, xdire, ad, ae, mx, ma, P);
                        for (int r = 0; r < P.n; ++r)
                            scatter(d, c, P.q[r], P.cell[r], P.lam[r], w * plan_form_coef(P, r));
                    }
                }
            });
    }
    out.finish(x.global_vec());
    ext.finish();
}

void InteriorKernel::apply_in_vector(const Form& alpha, const Form& x, Form& y, const Form* Xdir) const
{
    if (grid_.kind != ReconCentered && !Xdir)
        throw TypeError("interior product: only the centered reconstruction is linear in the vector field");
    IxGrid gm = grid_for(&alpha);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView av(alpha.local_vec()), aev(alpha.exterior_vec()), inv(x.local_vec()), mxv(mx_), mav(ma_), mtv(mt_);
    ReadView xdv(Xdir ? Xdir->local_vec() : nullptr), xdev(Xdir ? Xdir->exterior_vec() : nullptr);
    const PetscScalar *ad = av.data(), *ae = aev.data(), *in = inv.data(), *mx = mxv.data(), *ma = mav.data(),
                      *mt = mtv.data(), *xd = xdv.data(), *xdx = xdev.data();
    // The samples on the stencils of the value at Xdir (with its exterior values where it has them); there the
    // exterior values of the direction are data (pencils).
    const bool xext = xdx != nullptr;
    ReadView inev(xext ? x.exterior_vec() : nullptr);
    const PetscScalar* ine = inev.data();
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
    DECLIB_PETSC(VecSet(yloc, 0));
    Kokkos::View<PetscScalar*, MemSpace> o;
    DECLIB_PETSC(VecGetKokkosView(yloc, &o));
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_in_vector_block", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                    for (int c = 0; c < g.ncomp; ++c) {
                        Scalar acc = 0;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            BlockPlan B, T;
                            Scalar cq[5];
                            block_vector_coefs(g, gr, d, c, p, xd, xdx, ad, ae, mx, ma, B, T, cq);
                            Scalar val = 0;
                            for (int q = 0; q < B.n; ++q)
                                if (cq[q] != Scalar(0)) val += cq[q] * velocity_lin(g, d, B.q[q], in, xext, mx);
                            acc += d.sign * tm * val;
                        }
                        o(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product_in_vector", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                for (int c = 0; c < g.ncomp; ++c) {
                    Scalar acc = 0;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        IxPlan P;
                        Scalar cq[ix_plan_max];
                        plan_vector_coefs(g, gr, d, c, p, xd, xdx, ad, ae, mx, ma, P, cq);
                        Scalar val = 0;
                        for (int q = 0; q < P.nu; ++q)
                            if (cq[q] != Scalar(0))
                                val += cq[q] * velocity_dir(g, d, P.uq[q], in, ine, xext, mx, P.uo[q]);
                        acc += d.sign * tm * val;
                    }
                    o(g.tl.index(i, j, k, gr.out_slot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &o));
    DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
}

void InteriorKernel::apply_transpose_in_vector(const Form& alpha, const Form& y, Form& x, const Form* Xdir) const
{
    if (grid_.kind != ReconCentered && !Xdir)
        throw TypeError("interior product: only the centered reconstruction is linear in the vector field");
    IxGrid gm = grid_for(&alpha);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView av(alpha.local_vec()), aev(alpha.exterior_vec()), yv(y.local_vec()), mxv(mx_), mav(ma_), mtv(mt_);
    ReadView xdv(Xdir ? Xdir->local_vec() : nullptr), xdev(Xdir ? Xdir->exterior_vec() : nullptr);
    TransposeTarget out(xdm_);
    const auto o = out.view;
    const PetscScalar *ad = av.data(), *ae = aev.data(), *yd = yv.data(), *mx = mxv.data(), *ma = mav.data(),
                      *mt = mtv.data(), *xd = xdv.data(), *xdx = xdev.data();
    const bool xext = xdx != nullptr;
    // On the stencils with exterior values the covector has an exterior part (pencils).
    ExteriorTarget ext(xdm_, x, xext && !grid_.block);
    const auto oe = ext.view;
    const bool eon = ext.on();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_transpose_vector_block", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                    for (int c = 0; c < g.ncomp; ++c) {
                        const Scalar yt = yd[g.tl.index(i, j, k, gr.out_slot[c])];
                        if (yt == Scalar(0)) continue;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            const Scalar w = d.sign * tm * yt;
                            BlockPlan B, T;
                            Scalar cq[5];
                            block_vector_coefs(g, gr, d, c, p, xd, xdx, ad, ae, mx, ma, B, T, cq);
                            for (int q = 0; q < B.n; ++q) {
                                if (cq[q] == Scalar(0)) continue;
                                const Scalar coef = w * cq[q];
                                velocity_points(g, d, B.q[q], mx, xext, [&](int idx, Scalar cx, Scalar) {
                                    Kokkos::atomic_add(&o(idx), coef * cx);
                                });
                            }
                        }
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product_transpose_vector", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                for (int c = 0; c < g.ncomp; ++c) {
                    const Scalar yt = yd[g.tl.index(i, j, k, gr.out_slot[c])];
                    if (yt == Scalar(0)) continue;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        const Scalar w = d.sign * tm * yt;
                        IxPlan P;
                        Scalar cq[ix_plan_max];
                        plan_vector_coefs(g, gr, d, c, p, xd, xdx, ad, ae, mx, ma, P, cq);
                        for (int q = 0; q < P.nu; ++q) {
                            if (cq[q] == Scalar(0)) continue;
                            const Scalar coef = w * cq[q];
                            velocity_points(
                                g, d, P.uq[q], mx, xext,
                                [&](int idx, Scalar cx, Scalar ce) {
                                    Kokkos::atomic_add(&o(idx), coef * cx);
                                    if (eon && ce != Scalar(0)) Kokkos::atomic_add(&oe(idx), coef * ce);
                                },
                                P.uo[q]);
                        }
                    }
                }
            });
    }
    out.finish_with_natural(x);
    ext.finish();
}

void InteriorKernel::apply_side_derivative(Side mode, const Form& s, const Form& omega, const Form* w,
                                           const Form* beta, const Form* y, const Form* sdot, Form& out,
                                           SideSecond second) const
{
    if (grid_.block) throw TypeError("interior product: the derivative in the upwind side needs pencil stencils");
    if (reference_.kind != RefNone || carrier_ || grid_.car_unit)
        throw TypeError("interior product: the derivative in the upwind side needs no mixing ratio or reference "
                        "state");
    if (grid_.bound != BoundNone && limit_kind(grid_) && grid_.upwind_switch != UpwindSign)
        throw TypeError("interior product: the derivative in the upwind side with a face bound needs the sign "
                        "switch");
    const bool fwd = mode == Side::Forward, ts_mode = mode == Side::TransposeSide,
               tv_mode = mode == Side::TransposeVelocity, tf_mode = mode == Side::TransposeForm;
    const int skind = static_cast<int>(second.kind);
    // ContractedWeights takes the place of beta (the transpose into the omega space).
    const bool need_beta = !tf_mode && skind != SideSecond::ContractedWeights;
    if ((!tv_mode && !w) || (need_beta && !beta) || (!fwd && !y) || (!ts_mode && !sdot) ||
        (skind == SideSecond::InSide && !second.sdot) || (skind >= SideSecond::AlongWeights && !second.dir) ||
        (skind == SideSecond::ContractedWeights && !tf_mode))
        throw Error("interior product: apply_side_derivative is missing an input");
    IxGrid gm = grid_for(&omega);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView sv(s.local_vec()), sev(s.exterior_vec()), ov(omega.local_vec()), oev(omega.exterior_vec());
    ReadView wv(w ? w->local_vec() : nullptr), bv(beta ? beta->local_vec() : nullptr), yv(y ? y->local_vec() : nullptr),
        dv(sdot ? sdot->local_vec() : nullptr), mxv(mx_), mav(ma_), mtv(mt_),
        d2v(second.sdot ? second.sdot->local_vec() : nullptr), orv(second.dir ? second.dir->local_vec() : nullptr);
    const PetscScalar *sd = sv.data(), *se = sev.data(), *od = ov.data(), *oe = oev.data(), *wd = wv.data(),
                      *bd = bv.data(), *yd = yv.data(), *sdd = dv.data(), *mx = mxv.data(), *ma = mav.data(),
                      *mt = mtv.data(), *sd2 = d2v.data(), *ord = orv.data();
    const bool sext = se != nullptr;
    // The exterior values of the linear inputs are data: those of w and of the directions in s on the stencils
    // with exterior values (where s has them), those of beta and of the direction in omega in the exterior
    // layout (where omega has them).
    const bool aext = oe != nullptr;
    ReadView wev(w && sext ? w->exterior_vec() : nullptr), bev(beta && aext ? beta->exterior_vec() : nullptr),
        dev(sdot && sext ? sdot->exterior_vec() : nullptr),
        d2ev(second.sdot && sext ? second.sdot->exterior_vec() : nullptr),
        orev(second.dir && aext ? second.dir->exterior_vec() : nullptr);
    const PetscScalar *we = wev.data(), *be = bev.data(), *sde = dev.data(), *sd2e = d2ev.data(), *orde = orev.data();
    // Forward writes the range; the transposes scatter into the vector or the form space.
    Vec yloc = nullptr;
    Kokkos::View<PetscScalar*, MemSpace> fo;
    std::unique_ptr<TransposeTarget> target;
    if (fwd) {
        DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
        DECLIB_PETSC(VecSet(yloc, 0));
        DECLIB_PETSC(VecGetKokkosView(yloc, &fo));
    } else {
        target = std::make_unique<TransposeTarget>(tf_mode ? adm_ : xdm_);
    }
    const auto to = fwd ? Kokkos::View<PetscScalar*, MemSpace>() : target->view;
    // The exterior part of a transpose's covector (no face bound: its term reads owned values only).
    ExteriorTarget ext(tf_mode ? adm_ : xdm_, out, !fwd && (tf_mode ? aext : sext) && !face_bounded(grid_));
    const auto toe = ext.view;
    const bool eon = ext.on();
    const int imode = static_cast<int>(mode);
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        Kokkos::parallel_for(
            "declib::interior_product_side_derivative", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                for (int c = 0; c < g.ncomp; ++c) {
                    const int t = g.tl.index(i, j, k, gr.out_slot[c]);
                    const Scalar yt = imode == 0 ? Scalar(1) : yd[t];
                    if (yt == Scalar(0)) continue;
                    Scalar acc = 0;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        const Scalar wt = d.sign * tm * yt;
                        IxPlan P;
                        make_plan(g, gr, d, c, p, wd, we, sd, se, od, oe, mx, ma, P);
                        for (int r = 0; r < P.n; ++r) {
                            Scalar dl[ix_slots];
                            const IxCell& cell = P.cell[r];
                            if (skind >= 2) {
                                // The densities of the form along (or contracted with) the weight derivative.
                                Scalar o[ix_slots];
                                for (int m = 0; m < ix_slots; ++m)
                                    o[m] = slot_density(g, d, c, P.q[r], cell, m, ord, orde, ma);
                                if (!plan_side_weights_second(g, d, c, P, r, skind, o, dl)) continue;
                            } else if (skind == 1) {
                                if (!plan_side_weights_second(g, d, c, P, r, 1, nullptr, dl)) continue;
                            } else if (!plan_side_weights(g, d, c, P, r, dl))
                                continue;
                            const int sr = plan_side_sample(P, r);
                            // dlam_r . beta_r, with the densities of beta read as the frozen application reads them.
                            Scalar gb = 0;
                            if (imode != 3) {
                                for (int m = 0; m < ix_slots; ++m)
                                    if (dl[m] != Scalar(0) && cell.aidx[m] >= 0)
                                        gb += dl[m] * cell.ainv[m] * bd[cell.aidx[m]];
                                gb += cell_exterior(g, d, c, P.q[r], dl, be, ma);
                            }
                            // Du_r[sdot], on the stencil of u_r (s with its exterior values).
                            Scalar du = 0;
                            if (imode != 1) du = velocity_dir(g, d, P.uq[sr], sdd, sde, sext, mx, P.uo[sr]);
                            // The second direction in s: a further factor Du_r[sdot2].
                            if (skind == 1) {
                                const Scalar du2 = velocity_dir(g, d, P.uq[sr], sd2, sd2e, sext, mx, P.uo[sr]);
                                if (imode == 1) gb *= du2;
                                else du *= du2;
                            }
                            if (imode == 0) {
                                acc += wt * plan_form_coef(P, r) * gb * du;
                            } else if (imode == 1) {
                                const Scalar coef = wt * plan_form_coef(P, r) * gb;
                                if (coef == Scalar(0)) continue;
                                velocity_points(
                                    g, d, P.uq[sr], mx, sext,
                                    [&](int idx, Scalar cx, Scalar ce) {
                                        Kokkos::atomic_add(&to(idx), coef * cx);
                                        if (eon && ce != Scalar(0)) Kokkos::atomic_add(&toe(idx), coef * ce);
                                    },
                                    P.uo[sr]);
                            } else if (imode == 2) {
                                // u_q of w on the stencils of the side (as make_plan() reads it).
                                for (int q = 0; q < P.nu; ++q) {
                                    const Scalar coef = wt * P.C[q][r] * gb * du;
                                    if (coef == Scalar(0)) continue;
                                    velocity_points(
                                        g, d, P.uq[q], mx, sext,
                                        [&](int idx, Scalar cx, Scalar ce) {
                                            Kokkos::atomic_add(&to(idx), coef * cx);
                                            if (eon && ce != Scalar(0)) Kokkos::atomic_add(&toe(idx), coef * ce);
                                        },
                                        P.uo[q]);
                                }
                            } else {
                                const Scalar coef = wt * plan_form_coef(P, r) * du;
                                if (coef == Scalar(0)) continue;
                                Scalar cm[ix_slots];
                                for (int m = 0; m < ix_slots; ++m) {
                                    cm[m] = coef * dl[m];
                                    if (dl[m] != Scalar(0) && cell.aidx[m] >= 0)
                                        Kokkos::atomic_add(&to(cell.aidx[m]), cm[m] * cell.ainv[m]);
                                }
                                if (eon) cell_exterior_transpose(g, d, c, P.q[r], cm, ma, toe);
                            }
                        }
                        if (P.bth)
                            acc += bound_side_term(g, d, c, P, imode, skind, wt, sdd, sd2, sext, bd, ord, mx, to);
                    }
                    if (imode == 0) fo(t) = acc;
                }
            });
    }
    if (fwd) {
        Kokkos::fence();
        DECLIB_PETSC(VecRestoreKokkosView(yloc, &fo));
        DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, out.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
    } else {
        if (tf_mode)
            target->finish(out.global_vec());
        else
            target->finish_with_natural(out);
        ext.finish();
    }
}

InteriorKernel InteriorKernel::with_carrier(const Form* carrier) const
{
    InteriorKernel k = *this;
    k.carrier_ = carrier;
    return k;
}

void InteriorKernel::apply_limited_derivative(const Form& s, const Form& omega, const Form* rho,
                                              const LimitedSpec& sp, Form& out) const
{
    if (rho && carrier_ != rho) {
        with_carrier(rho).apply_limited_derivative(s, omega, rho, sp, out);
        return;
    }
    const bool mix = (rho || grid_.car_unit) && grid_.ratio != RatioNone && limit_kind(grid_);
    if (!mix && !(grid_.block && grid_.bound != BoundNone && limit_kind(grid_)))
        throw TypeError("interior product: apply_limited_derivative needs a mixing ratio with its carrier, or a face "
                        "bound on block stencils");
    if (rho && grid_.car_unit)
        throw TypeError("interior product: apply_limited_derivative: the volume form is the carrier, not a form");
    if (!rho && !grid_.car_unit && grid_.ratio != RatioNone)
        throw TypeError("interior product: apply_limited_derivative: a mixing ratio needs its carrier");
    if (reference_.kind != RefNone)
        throw TypeError("interior product: the derivatives of a limiter need no reference state");
    if (!grid_.block && grid_.product == 2 && grid_.bound == BoundNone && !grid_.car_unit)
        throw TypeError("interior product: the derivatives of a mixing ratio need the fourth-order product correction "
                        "(velocity order 2 or 4, or a face bound)");
    const int out_slot = sp.out;
    const bool grad = out_slot >= MixS;
    if (out_slot < MixY || out_slot > MixRho || sp.ndir < 0 || sp.ndir > (grad ? 1 : 2))
        throw Error("interior product: apply_limited_derivative: bad output or number of directions");
    bool side = out_slot == MixS;
    for (int k = 0; k < sp.ndir; ++k) {
        if (sp.dslot[k] < MixS || sp.dslot[k] > MixRho || !sp.dir[k])
            throw Error("interior product: apply_limited_derivative: a direction needs a nonlinear slot and a form");
        side = side || sp.dslot[k] == MixS;
        if (sp.dslot[k] == MixRho && !(mix && rho))
            throw Error("interior product: apply_limited_derivative: a direction in the carrier needs a mixing ratio");
    }
    if (out_slot == MixRho && !(mix && rho))
        throw Error("interior product: apply_limited_derivative: the gradient in the carrier needs a mixing ratio");
    if (side && grid_.upwind_switch != UpwindSign)
        throw TypeError("interior product: the derivative of a limiter in the upwind side needs the sign switch");
    if ((out_slot != MixY && !sp.y) || (out_slot != MixW && !sp.w) || (out_slot != MixBeta && !sp.beta))
        throw Error("interior product: apply_limited_derivative is missing an input");
    IxGrid gm = grid_for(&omega);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView sv(s.local_vec()), sev(s.exterior_vec()), ov(omega.local_vec()), oev(omega.exterior_vec());
    ReadView wv(sp.w ? sp.w->local_vec() : nullptr), bv(sp.beta ? sp.beta->local_vec() : nullptr),
        yv(sp.y ? sp.y->local_vec() : nullptr), d0v(sp.ndir > 0 ? sp.dir[0]->local_vec() : nullptr),
        d1v(sp.ndir > 1 ? sp.dir[1]->local_vec() : nullptr), mxv(mx_), mav(ma_), mtv(mt_);
    const PetscScalar *sd = sv.data(), *se = sev.data(), *od = ov.data(), *oe = oev.data(), *wd = wv.data(),
                      *bd = bv.data(), *yd = yv.data(), *mx = mxv.data(), *ma = mav.data(), *mt = mtv.data();
    const PetscScalar* dd_[2] = {d0v.data(), d1v.data()};
    const bool sext = se != nullptr;
    const int ndir = sp.ndir;
    const int dslot[2] = {sp.ndir > 0 ? sp.dslot[0] : MixY, sp.ndir > 1 ? sp.dslot[1] : MixY};
    Vec yloc = nullptr;
    Kokkos::View<PetscScalar*, MemSpace> fo;
    std::unique_ptr<TransposeTarget> target;
    if (out_slot == MixY) {
        DECLIB_PETSC(DMGetLocalVector(tdm_, &yloc));
        DECLIB_PETSC(VecSet(yloc, 0));
        DECLIB_PETSC(VecGetKokkosView(yloc, &fo));
    } else {
        target = std::make_unique<TransposeTarget>(out_slot == MixW || out_slot == MixS ? xdm_ : adm_);
    }
    const auto to = out_slot == MixY ? Kokkos::View<PetscScalar*, MemSpace>() : target->view;
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_block_limited_derivative", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                    BlockFaceFields f;
                    f.s = sd;
                    f.se = se;
                    f.omega = od;
                    f.oe = oe;
                    f.w = wd;
                    f.beta = bd;
                    f.mx = mx;
                    f.ma = ma;
                    f.dir[0] = dd_[0];
                    f.dir[1] = dd_[1];
                    BlockPlan Q;
                    for (int c = 0; c < g.ncomp; ++c) {
                        const int t = g.tl.index(i, j, k, gr.out_slot[c]);
                        const Scalar yt = out_slot == MixY ? Scalar(1) : yd[t];
                        if (yt == Scalar(0)) continue;
                        Scalar acc = 0;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            const Scalar wt = d.sign * tm * yt;
                            auto scatter = [&](int idx, Scalar v) { Kokkos::atomic_add(&to(idx), v); };
                            auto svel = [&](int q, Scalar v) {
                                if (v == Scalar(0)) return;
                                velocity_points(g, d, Q.q[q], mx, out_slot == MixS && sext,
                                                [&](int idx, Scalar cx, Scalar) {
                                                    Kokkos::atomic_add(&to(idx), v * cx);
                                                });
                            };
                            if (grad)
                                acc += block_face_derivative<Dual<ix_block_grad, Dual<1>>>(
                                    g, gr, d, c, p, f, out_slot, ndir, dslot, wt, Q, scatter, svel);
                            else
                                acc += block_face_derivative<Dual<1, Dual<1>>>(g, gr, d, c, p, f, out_slot, ndir,
                                                                              dslot, wt, Q, scatter, svel);
                        }
                        if (out_slot == MixY) fo(t) = acc;
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product_mixing_derivative", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                for (int c = 0; c < g.ncomp; ++c) {
                    const int t = g.tl.index(i, j, k, gr.out_slot[c]);
                    const Scalar yt = out_slot == MixY ? Scalar(1) : yd[t];
                    if (yt == Scalar(0)) continue;
                    Scalar acc = 0;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        const Scalar wt = d.sign * tm * yt;
                        IxMixFace M;
                        plan_layout(g, gr, p, M.P, M.T, M.split);
                        IxPlan& P = M.P;
                        for (int q = 0; q < P.nu; ++q) {
                            M.ud[q] = velocity(g, d, P.uq[q], sd, se, mx, P.uo[q]);
                            if (out_slot != MixW) M.u[q] = velocity(g, d, P.uq[q], wd, nullptr, mx, P.uo[q]);
                            for (int kd = 0; kd < ndir; ++kd)
                                if (dslot[kd] == MixS)
                                    M.dS[kd][q] = velocity_lin(g, d, P.uq[q], dd_[kd], sext, mx, P.uo[q]);
                        }
                        for (int r = 0; r < P.n; ++r) {
                            density(g, d, c, P.q[r], od, oe, ma, P.cell[r]);
                            carrier_density(g, d, P.q[r], ma, P.cell[r], M.rcell[r]);
                            near_ratios(g, d, c, P.q[r], od, oe, ma, M.near[r]);
                            for (int kd = 0; kd < ndir; ++kd)
                                for (int e = 0; e < M.near[r].n; ++e) {
                                    const IxNear& N = M.near[r];
                                    const int idx = dslot[kd] == MixOmega ? N.aidx[e] : N.cidx[e];
                                    if (dslot[kd] == MixS || !N.on[e] || idx < 0) continue;
                                    M.dN[kd][r][e] = (dslot[kd] == MixOmega ? N.ainv[e] : N.cinv[e]) * dd_[kd][idx];
                                }
                            const IxCell& cell = P.cell[r];
                            for (int m = 0; m < ix_slots; ++m) {
                                if (cell.aidx[m] < 0) continue;
                                if (out_slot != MixBeta) M.b[r][m] = cell.ainv[m] * bd[cell.aidx[m]];
                                for (int kd = 0; kd < ndir; ++kd)
                                    if (dslot[kd] != MixS) M.dC[kd][r][m] = cell.ainv[m] * dd_[kd][cell.aidx[m]];
                            }
                        }
                        auto emit = [&](int e, Scalar v) {
                            if (v == Scalar(0)) return;
                            if (e < 0) {
                                acc += v;
                            } else if (out_slot == MixW || out_slot == MixS) {
                                velocity_points(
                                    g, d, P.uq[e], mx, out_slot == MixS && sext,
                                    [&](int idx, Scalar cx, Scalar) { Kokkos::atomic_add(&to(idx), v * cx); },
                                    P.uo[e]);
                            } else {
                                const IxCell& cell = P.cell[e / ix_slots];
                                const int m = e % ix_slots;
                                if (cell.aidx[m] >= 0) Kokkos::atomic_add(&to(cell.aidx[m]), v * cell.ainv[m]);
                            }
                        };
                        if (grad)
                            mix_face_derivative<Dual<ix_mix_grad, Dual<1>>>(g, d, c, ma, M, out_slot, ndir, dslot,
                                                                            wt, false, emit);
                        else
                            mix_face_derivative<Dual<1, Dual<1>>>(g, d, c, ma, M, out_slot, ndir, dslot, wt, false,
                                                                  emit);
                        // The gradient in the neighbours off the pencils, which the ratio bounds read.
                        if (near_rows(g) > 0 && (out_slot == MixOmega || out_slot == MixRho))
                            mix_face_derivative<Dual<ix_near * ix_bound_max, Dual<1>>>(
                                g, d, c, ma, M, out_slot, ndir, dslot, wt, true, [&](int e, Scalar v) {
                                    const IxNear& N = M.near[e / ix_near];
                                    const int k = e % ix_near;
                                    const int idx = out_slot == MixOmega ? N.aidx[k] : N.cidx[k];
                                    if (v == Scalar(0) || !N.on[k] || idx < 0) return;
                                    Kokkos::atomic_add(&to(idx), v * (out_slot == MixOmega ? N.ainv[k] : N.cinv[k]));
                                });
                    }
                    if (out_slot == MixY) fo(t) = acc;
                }
            });
    }
    if (out_slot == MixY) {
        Kokkos::fence();
        DECLIB_PETSC(VecRestoreKokkosView(yloc, &fo));
        DECLIB_PETSC(DMLocalToGlobal(tdm_, yloc, INSERT_VALUES, out.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(tdm_, &yloc));
    } else {
        target->finish(out.global_vec());
    }
}

void InteriorKernel::apply_mixed(const Form& Xdir, const Form& alpha_ref, const Form& alpha, const Form& c, Form& z,
                                 bool alpha_exterior, IxWeights weights) const
{
    if (grid_.bound != BoundNone && (weights.mode == 1 || weights.mode == 4 || weights.mode == 6))
        throw Error("interior product: the transpose into the velocity has no per-sample form of weight mode " +
                    std::to_string(weights.mode) + " with a face bound");
    IxGrid gm = grid_for(&alpha_ref);
    CarrierAccess carrier_access(carrier_, gm, false, jinv_.get(), ind_.get());
    WeightsAccess weights_access(weights, gm, false, reference_.kind != RefNone);
    ReferenceAccess reference_access(reference_, gm, false);
    bind_tables(gm, false);
    const IxGrid g = gm;
    ReadView xdv(Xdir.local_vec()), xdev(Xdir.exterior_vec()), rv(alpha_ref.local_vec()),
        rev(alpha_ref.exterior_vec()), av(alpha.local_vec()), cv(c.local_vec());
    ReadView mxv(mx_), mav(ma_), mtv(mt_);
    TransposeTarget out(xdm_);
    const auto o = out.view;
    const PetscScalar *xdir = xdv.data(), *xdire = xdev.data(), *rd = rv.data(), *re = rev.data(), *ad = av.data(),
                      *cd = cv.data(), *mx = mxv.data(), *ma = mav.data(), *mt = mtv.data();
    const bool with_data = alpha_exterior && re != nullptr;
    // The velocity samples on the stencils of the side (with exterior values where Xdir has them, as make_plan()
    // reads the velocity): the covector z has an exterior part there; alpha's exterior values are data in the
    // exterior layout (pencils).
    const bool xext = xdire != nullptr;
    ExteriorTarget ext(xdm_, z, xext && !grid_.block);
    const auto oe = ext.view;
    const bool eon = ext.on();
    ReadView aev(re && !with_data ? alpha.exterior_vec() : nullptr);
    const PetscScalar* ae = aev.data();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        if (box.size() == 0) continue;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        const IxGroup gr = grp;
        if (g.block) {
            Kokkos::parallel_for(
                "declib::interior_product_mixed_block", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                    for (int cc = 0; cc < g.ncomp; ++cc) {
                        const Scalar ct = cd[g.tl.index(i, j, k, gr.out_slot[cc])];
                        if (ct == Scalar(0)) continue;
                        for (int dd = 0; dd < gr.ndir; ++dd) {
                            const IxDir& d = gr.dirs[dd];
                            const Scalar w = d.sign * tm * ct;
                            BlockPlan P;
                            make_block_plan(g, gr, d, cc, p, nullptr, nullptr, xdir, xdire, rd, re, mx, ma, P);
                            Scalar cq[5];
                            block_vel_coefs(
                                P,
                                [&](int m) {
                                    if (P.aidx[m] >= 0) return P.ainv[m] * ad[P.aidx[m]];
                                    return (with_data && P.ext[m]) ? P.v[m] : Scalar(0);
                                },
                                cq);
                            for (int q = 0; q < P.n; ++q) {
                                if (cq[q] == Scalar(0)) continue;
                                const Scalar coef = w * cq[q];
                                velocity_points(g, d, P.q[q], mx, false, [&](int idx, Scalar cx, Scalar) {
                                    Kokkos::atomic_add(&o(idx), coef * cx);
                                });
                            }
                        }
                    }
                });
            continue;
        }
        Kokkos::parallel_for(
            "declib::interior_product_mixed", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                const int p[3] = {i, j, k};
                const Scalar tm = mt[g.mtl.index(i, j, k, gr.mt_slot)];
                // The density of alpha reconstructed with the frozen weights
                // (and, with data, the exterior values beyond the boundary).
                auto gather = [&](const IxDir& d, int cc, const int* t, const IxCell& cell, const Scalar* lam) {
                    Scalar s = 0;
                    for (int m = 0; m < ix_slots; ++m) {
                        if (lam[m] == Scalar(0)) continue;
                        if (cell.aidx[m] >= 0)
                            s += lam[m] * cell.ainv[m] * ad[cell.aidx[m]];
                        else if (with_data && ((cell.ext >> m) & 1u))
                            s += lam[m] * cell.v[m];
                    }
                    return s + cell_exterior(g, d, cc, t, lam, ae, ma);
                };
                for (int cc = 0; cc < g.ncomp; ++cc) {
                    const Scalar ct = cd[g.tl.index(i, j, k, gr.out_slot[cc])];
                    if (ct == Scalar(0)) continue;
                    for (int dd = 0; dd < gr.ndir; ++dd) {
                        const IxDir& d = gr.dirs[dd];
                        const Scalar w = d.sign * tm * ct;
                        auto scatter = [&](const int* q, Scalar coef, int ord) {
                            velocity_points(
                                g, d, q, mx, xext,
                                [&](int idx, Scalar cx, Scalar ce) {
                                    Kokkos::atomic_add(&o(idx), coef * cx);
                                    if (eon && ce != Scalar(0)) Kokkos::atomic_add(&oe(idx), coef * ce);
                                },
                                ord);
                        };
                        IxPlan P;
                        make_plan(g, gr, d, cc, p, nullptr, nullptr, xdir, xdire, rd, re, mx, ma, P);
                        Scalar a[ix_plan_max];
                        for (int r = 0; r < P.n; ++r) a[r] = gather(d, cc, P.q[r], P.cell[r], P.lam[r]);
                        for (int q = 0; q < P.nu; ++q) {
                            Scalar cq = P.K[q];
                            for (int r = 0; r < P.n; ++r) cq += P.C[q][r] * a[r];
                            if (cq != Scalar(0)) scatter(P.uq[q], w * cq, P.uo[q]);
                        }
                    }
                }
            });
    }
    out.finish_with_natural(z);
    ext.finish();
}

Mat InteriorKernel::assemble_mixed(const Form& Xdir, const Form& alpha_ref, const Form& c, MatType type,
                                   IxWeights weights) const
{
    if (grid_.bound != BoundNone && (weights.mode == 1 || weights.mode == 4 || weights.mode == 6))
        throw Error("interior product: the transpose into the velocity has no per-sample form of weight mode " +
                    std::to_string(weights.mode) + " with a face bound");
    IxGrid gm = grid_for(&alpha_ref);
    CarrierAccess carrier_access(carrier_, gm, true, jinv_.get(), ind_.get());
    WeightsAccess weights_access(weights, gm, true, reference_.kind != RefNone);
    ReferenceAccess reference_access(reference_, gm, true);
    bind_tables(gm, true);
    const IxGrid g = gm;
    HostArrays h(Xdir.local_vec(), alpha_ref.local_vec(), mx_, ma_, mt_, Xdir.exterior_vec(), alpha_ref.exterior_vec());
    const PetscScalar* cd;
    Vec cloc = c.local_vec();
    DECLIB_PETSC(VecGetArrayRead(cloc, &cd));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    // Adds coef * u^b(z at q) * (density of alpha), as entries (z dof, alpha dof).
    auto add = [&](const IxDir& d, const int* q, const IxCell& cell, const Scalar* lam, Scalar coef, int o) {
        velocity_points(
            g, d, q, h.mx, h.xe != nullptr,
            [&](int idx, Scalar cx, Scalar) {
                for (int m = 0; m < ix_slots; ++m) {
                    if (lam[m] == Scalar(0) || cell.aidx[m] < 0) continue;
                    ri.push_back(idx);
                    ci.push_back(cell.aidx[m]);
                    v.push_back(coef * cx * lam[m] * cell.ainv[m]);
                }
            },
            o);
    };
    auto block_plan = std::make_unique<BlockPlan>();
    for (const auto& grp : groups_) {
        const stag::detail::Box box = owned_box(tdm_, grp.dst_axes);
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int p[3] = {i, j, k};
                    const Scalar tm = h.mt[g.mtl.index(i, j, k, grp.mt_slot)];
                    for (int cc = 0; cc < g.ncomp; ++cc) {
                        const Scalar ct = cd[g.tl.index(i, j, k, grp.out_slot[cc])];
                        if (ct == Scalar(0)) continue;
                        for (int dd = 0; dd < grp.ndir; ++dd) {
                            const IxDir& d = grp.dirs[dd];
                            const Scalar w = d.sign * tm * ct;
                            if (g.block) {
                                auto& B = *block_plan;
                                make_block_plan(g, grp, d, cc, p, nullptr, nullptr, h.x, h.xe, h.a, h.ae, h.mx, h.ma, B);
                                for (int q = 0; q < B.n; ++q)
                                    velocity_points(g, d, B.q[q], h.mx, false, [&](int idx, Scalar cx, Scalar) {
                                        for (int m = 0; m < B.ncell; ++m) {
                                            if (B.aidx[m] < 0) continue;
                                            const Scalar wt = block_cell_weight(B, q, m);
                                            if (wt == Scalar(0)) continue;
                                            ri.push_back(idx);
                                            ci.push_back(B.aidx[m]);
                                            v.push_back(w * cx * wt * B.ainv[m]);
                                        }
                                    });
                                continue;
                            }
                            IxPlan P;
                            make_plan(g, grp, d, cc, p, nullptr, nullptr, h.x, h.xe, h.a, h.ae, h.mx, h.ma, P);
                            for (int q = 0; q < P.nu; ++q)
                                for (int r = 0; r < P.n; ++r)
                                    if (P.C[q][r] != Scalar(0))
                                        add(d, P.uq[q], P.cell[r], P.lam[r], w * P.C[q][r], P.uo[q]);
                        }
                    }
                }
    }
    DECLIB_PETSC(VecRestoreArrayRead(cloc, &cd));
    return assemble_coo_local(xdm_, adm_, ri, ci, v, type);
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
void make_ao_tables(Real ghi, Real glo, const Real* lo, const Real* hi, Real xf, Real um, Real D, SlotOf S,
                    AoTables& T)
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
std::shared_ptr<_p_Vec> physical_measure_table(const FormSpace& aspace, const IxGrid& g, Vec mref, int a_slot,
                                               int m_slot)
{
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = 1;
    };
    Form unit = aspace.from_function(one, FieldKind::Components);
    bool open = false;
    for (int a = 0; a < g.n; ++a)
        if (!g.periodic[a]) open = true;
    if (open) unit.set_exterior_values(one, FieldKind::Components);
    Vec v;
    DECLIB_PETSC(VecDuplicate(mref, &v));
    DECLIB_PETSC(VecCopy(mref, v));
    const PetscScalar *u, *ue = nullptr;
    PetscScalar* t;
    DECLIB_PETSC(VecGetArrayRead(unit.local_vec(), &u));
    if (unit.exterior_vec()) DECLIB_PETSC(VecGetArrayRead(unit.exterior_vec(), &ue));
    DECLIB_PETSC(VecGetArray(v, &t));
    const stag::detail::LocalLayout& al = g.al;
    for (int k = al.g0[2]; k < al.g0[2] + al.gn[2]; ++k)
        for (int j = al.g0[1]; j < al.g0[1] + al.gn[1]; ++j)
            for (int i = al.g0[0]; i < al.g0[0] + al.gn[0]; ++i) {
                const int p[3] = {i, j, k};
                if (!in_box(g.mal, p)) continue;
                const int ia = al.index(i, j, k, a_slot);
                const Real m = Real(u[ia]) + (ue ? Real(ue[ia]) : Real(0));
                // Cells with neither a value nor an exterior value keep the reference measure (never read as
                // a density).
                if (m > 0) t[g.mal.index(i, j, k, m_slot)] = m;
            }
    DECLIB_PETSC(VecRestoreArray(v, &t));
    if (ue) DECLIB_PETSC(VecRestoreArrayRead(unit.exterior_vec(), &ue));
    DECLIB_PETSC(VecRestoreArrayRead(unit.local_vec(), &u));
    return std::shared_ptr<_p_Vec>(v, [](Vec x) { VecDestroy(&x); });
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
    std::shared_ptr<_p_Vec> jinv, flux_measures, physical_ma;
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
        physical_ma = physical_measure_table(aspace, g, fa.local_vec(), as.s[ss][0], mas.s[ss][0]);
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
    std::unique_ptr<BlockTables> tables;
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
        unsigned masks = 0;
        for (const auto& grp : groups)
            for (int dd = 0; dd < grp.ndir; ++dd) {
                const IxDir& d = grp.dirs[dd];
                const unsigned emask = d.alpha_dual ? stag::complement(d.a_mask, n) : d.a_mask;
                masks |= 1u << emask;
            }
        // Directional candidates shift along periodic axes too.
        const int bounded[3] = {0, 0, 0};
        tables = std::make_unique<BlockTables>(make_block_tables(n, L, masks, stencil >= 2 ? bounded : g.periodic));
        g.block = 1;
        g.blk_dir = stencil == 2 ? 1 : stencil == 3 ? 2 : 0;
        g.blk_L = L;
        for (int l = 0; l < 3; ++l) {
            g.blk_ncoef[l] = tables->ncoef[l];
            g.blk_ncell[l] = tables->ncell[l];
        }
        for (int i = 0; i < ix_block_coef; ++i)
            for (int a = 0; a < 3; ++a) g.blk_exp[i][a] = tables->exps[i][a];
        g.blk_h1 = tables->h_off[1];
        g.blk_h2 = L > 1 ? tables->h_off[2] : 0;
    }
    std::vector<RtEntry> recon_tables;
    if (family || g.irregular)
        recon_tables = make_recon_tables(g, ac == Complex::Dual ? 1 : 0, ac == Complex::Dual ? 0 : -1);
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
                          std::move(jinv), std::move(flux_measures), tables.get(), std::move(recon_tables),
                          std::move(physical_ma));
    if (indicator_table) kernel.set_indicator_table(std::move(indicator_table));
    kernel.set_measure_grids(fx.dm(), fa.dm());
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
    // The statements in terms of the inputs, and of the temporaries where there are some.
    std::map<std::tuple<int, unsigned, int>, ir::Ref> value_of;
    for (const auto& t : b.locals()) value_of[{t.field, t.stratum, t.component}] = t.value;
    for (std::size_t i = 0; i < k0.groups_.size(); ++i)
        for (int c = 0; c < ncomp; ++c) {
            const unsigned axes = k0.groups_[i].dst_axes;
            const ir::Ref v = ir::clamped_at_walls(
                p, sum[i * static_cast<std::size_t>(ncomp) + static_cast<std::size_t>(c)], axes);
            if (value_of.empty()) {
                b.assign(axes, c, v);
                continue;
            }
            const ir::Ref e = ir::substituted(p, v, [&](const ir::Access& a) -> ir::Ref {
                const auto it = value_of.find({a.field, a.stratum, a.component});
                return it == value_of.end() ? ir::Ref(-1) : ir::shifted(p, it->second, a.offset);
            });
            b.add(ir::Statement{b.output(), axes, c, ir::Region{}, e}, v);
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
    if (walls) {
        if (g0.block) return refuse("block stencils at walls are not lowered yet");
    }
    if (reference_.kind == RefRatio && !(carrier_ && g0.ratio != RatioNone && limit_kind(g0)))
        return refuse("a ratio reference without a mixing ratio");
    if (g0.derivative) return refuse("derivative modes are not lowered");

    IxGrid g = g0;
    bind_tables(g, true);
    // mixing() reads whether a carrier is bound (CarrierAccess at run time);
    // the lowering reads the carrier as a coefficient field, never g.car.
    static const Scalar bound_carrier = 0;
    g.car = carrier_ && g.ratio != RatioNone && limit_kind(g) ? &bound_carrier : nullptr;
    g.care = nullptr;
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
    // On a mapped geometry: the measures of a flux beyond the walls (IxGrid::mxe), the inverse Jacobians that take a
    // vector 0-form to its component along b (IxGrid::jinv), and the ratios of the reference and the physical
    // measures that the indicators read (IxGrid::ind).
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
    // densities along d.b (pair_sums()): only where both cells are full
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

    // At walls the statement of a face follows the facts of the kernel's own functions (density(),
    // plan_layout(), velocity_axis()) at a face of its class. They read no values: `at` is the kernel's grid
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
            if (meta.valid != o.meta.valid || meta.ext != o.meta.ext || meta.irregular != o.meta.irregular) return false;
            for (int m = 0; m < ix_slots; ++m)
                if ((meta.aidx[m] < 0) != (o.meta.aidx[m] < 0) || meta.ainv[m] != o.meta.ainv[m] || own[m] != o.own[m] ||
                    meta.lo[m] != o.meta.lo[m] || meta.hi[m] != o.meta.hi[m])
                    return false;
            return true;
        }
    };
    auto wall_cell = [&](const IxGrid& at, const IxDir& d, const int* t, bool ext, const Slots* only = nullptr) {
        auto cell_of = [&](int idx) {
            const stag::detail::LocalLayout& l = at.al;
            int e = idx / l.epe;
            std::array<int, 3> q{};
            q[0] = l.g0[0] + e % l.gn[0];
            e /= l.gn[0];
            q[1] = l.g0[1] + e % l.gn[1];
            q[2] = l.g0[2] + e / l.gn[1];
            return q;
        };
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

    // u^b at the target t of the velocity interpolation of order index `top`
    // (velocity_points() away from walls): sum of w / |cell| X over the
    // tensor product of the axes' stencils.
    // At walls (velocity_axis()): along each wall axis tables by target
    // index of the weights of the stencil without exterior values (on full
    // cells of X) and with them, each point then read inside (X) and
    // outside (its exterior values) as it lies: tables of the full cells
    // along a (1 inside the domain, read beyond it as 0) and of the cut
    // cells (1/2). Which of the two the kernel uses depends on whether the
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
        IxCellT<LNum> plain, with; // without and with exterior values
        bool two = false;          // whether they differ
        LNum flag;
        LNum v[ix_slots]; // the densities
    };
    auto pencil_on = [&](const IxGrid& gk, const Density& D, int c, const IxDir& d, const int* t,
                         const LNum* layout = nullptr, const Slots* only = nullptr) {
        Pencil P;
        const Slots slots = only ? *only : Slots{gk.slot_lo, gk.slot_hi};
        if (!walls) {
            IxCellT<LNum>& cell = P.plain;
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
        auto fill = [&](const WallCell& own, const WallCell& out, bool ext, IxCellT<LNum>& cell) {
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
                    cell.v[m] += D.ex(d.a_mask, c, o) * (LNum(w) / LNum::of(p.read(cma, d.a_mask, 0, o)));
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
    // The weights of recon() for the upwind slot of either sign of u
    // (lam[0]: u >= 0, the left cell upwind; lam[1]: u < 0): the side's rule
    // with the sign switch, the blend of both sides with a smooth one.
    auto recon_layout = [&](const IxCellT<LNum>& cell, const LNum& eps, const LNum& u, LNum (*lam)[ix_slots]) {
        if (g.kind == ReconCentered) {
            recon_centered(g, cell, lam[0]);
            for (int m = 0; m < ix_slots; ++m) lam[1][m] = lam[0][m];
            return;
        }
        LNum ll[ix_slots], lr[ix_slots];
        recon_side(g, eps, cell, false, ll);
        recon_side(g, eps, cell, true, lr);
        if (g.upwind_switch == UpwindSign) {
            for (int m = 0; m < ix_slots; ++m) {
                lam[0][m] = ll[m];
                lam[1][m] = lr[m];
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
        for (int m = 0; m < ix_slots; ++m) lam[0][m] = lam[1][m] = th * ll[m] + (LNum(1) - th) * lr[m];
    };
    auto recon_both = [&](const Pencil& cell, const LNum& eps, const LNum& u, LNum (*lam)[ix_slots]) {
        recon_layout(cell.plain, eps, u, lam);
        if (!cell.two) return;
        LNum le[2][ix_slots];
        recon_layout(cell.with, eps, u, le);
        for (int s = 0; s < 2; ++s)
            for (int m = 0; m < ix_slots; ++m) lam[s][m] = ad::select(cell.flag - LNum(0.5), le[s][m], lam[s][m]);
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
    if (reads_faces && !faces.supplied && !(faces.num && faces.den))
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
    // densities over den's (the kernel of ReferenceFaces up to the factor
    // that the quotient cancels).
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
        return centered(ffn) / centered(ffd);
    };

    // The face value at target t along d of component c, upwind for u, and
    // the upwind density aup there (the cell the face bound blends toward);
    // rf the face value of an offset reference (limit_face()).
    const bool bounded = face_bounded(g);
    // The frozen node computes the weights (and the face bound's blend and
    // upwind density) from omega and applies them to beta: fw is then the
    // value of the weights on omega, which the clip of the product
    // correction reads.
    auto face_value = [&](const IxDir& d, int c, const int* t, const LNum& u, const LNum& rf, LNum& aup,
                          LNum* fw = nullptr) {
        const Pencil cell = pencil(data, c, d, t, frozen ? &weigh.flag : nullptr);
        const Pencil wc = frozen ? pencil(weigh, c, d, t) : cell;
        LNum ru[2] = {0, 0};
        if (offset_ref) {
            const Pencil rc = pencil(field_density(fref), c, d, t);
            for (int s = 0; s < 2; ++s) ru[s] = rc.v[ups[s]];
        }
        aup = ad::select(u, wc.v[ix_left] + ru[0], wc.v[ix_right] + ru[1]);
        const LNum k0 = offset_ref ? rf : LNum(0);
        const LNum eps = reads_eps ? epsilon(d.b, c) : LNum(0);
        LNum lam[2][ix_slots];
        recon_both(wc, eps, u, lam);
        LNum k[2] = {k0, k0};
        // FaceBound::Positive (limit_face()): the weights blended toward the
        // upwind cell, which the sign of u picks (with an offset reference
        // toward the upwind total, bound_positive_ref()).
        if (bounded && g.kind != ReconCentered)
            for (int s = 0; s < 2; ++s) {
                if (offset_ref) bound_positive_ref(g.kappa, wc.v, ups[s], ru[s], rf, lam[s], k[s]);
                else bound_positive(g.kappa, wc.v, ups[s], lam[s]);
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
        auto unit = [](IxCellT<LNum>& at) {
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
    auto near_lowered = [&](int c, const IxDir& d, const int* t) {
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
    auto ratio_interval_lowered = [&](const Pencil& cell, const Pencil& rc, const NearCells& near, int up,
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
        const NearCells near = near_lowered(c, d, t);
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
        recon_both(cell, eps, u, lam);
        // The volume form's face value is 1: no reconstruction and no face bound.
        if (!g.car_unit) recon_both(rc, reads_eps ? carrier_epsilon(d.b) : LNum(0), u, lrc);
        Mix M[2];
        for (int s = 0; s < 2; ++s) {
            const int up = ups[s];
            Mix& R = M[s];
            const LNum rup = rc.v[up];
            LNum lo, hi;
            ratio_interval_lowered(cell, rc, near, up, sref, lo, hi);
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

    // The flux of a face with a mixing ratio (mix_face()): the carrier's
    // flux u0 rho_f and the ratio's product correction, both clipped with
    // the face bound, over the face ratios sigma_r = mu_r . v_r.
    // With a ratio reference sf holds its face ratios at the targets: the
    // ratio's part is that of the deviation sigma - sf (make_plan()).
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

    // ---- Block stencils (ExtrusionStencil::Block, Directional and Sector;
    // block_reconstruct()). On periodic axes the shifts of the blocks are
    // constants (0, and +-L for the one-sided candidates), so their
    // least-squares maps and indicator matrices are fixed: matrix tables that
    // Dot nodes read over Packs of the block's densities (the loop node).
    std::map<const Scalar*, int> block_tables;
    auto block_table = [&](const Scalar* M, int rows, int cols, const char* what) {
        if (auto it = block_tables.find(M); it != block_tables.end()) return it->second;
        const int t = p.add_matrix(rows, cols,
                                   std::vector<Scalar>(M, M + static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)),
                                   what);
        block_tables.emplace(M, t);
        return t;
    };
    std::string block_why;
    // The densities the blocks read: alpha's (dof), or the carrier's of a mixing ratio.
    std::function<LNum(int, int, ir::Offset)> block_read = wdof;
    // The densities the weights are applied to, when they differ from block_read's (the frozen node's beta).
    bool block_split = frozen;
    // Per-cell weights of a side's face value (lam . v), kept when block_cells is set (the cancellation guard
    // of a mixing ratio's face ratio): cell index -> (weight, density).
    using BlockCells = std::map<std::array<int, 3>, std::pair<LNum, LNum>>;
    bool block_cells = false;
    auto block_cell_add = [&](BlockCells& m, const int* j, const LNum& w, const LNum& v) {
        const std::array<int, 3> key{j[0], j[1], j[2]};
        auto it = m.find(key);
        if (it == m.end()) m.emplace(key, std::make_pair(w, v));
        else it->second.first += w;
    };
    // The densities the indicators read: the physical ones with IndicatorSpace::Physical (as recon_side() does
    // for the pencils).
    auto indicated = [&](const IxDir& d, int c, const ir::Offset& o, const LNum& v) {
        return cind >= 0 ? v * LNum::of(p.read(cind, d.a_mask, c, o)) : v;
    };
    // The coefficients M v of the polynomial of level L on the block shifted by sh around jC (null: untabulated),
    // of the densities the indicators read or (`plain`) of the reference ones.
    auto block_coefs = [&](const IxDir& d, int c, const int* jC, int L, const int* sh, std::vector<LNum>& coef,
                           int* table = nullptr, bool plain = false) {
        const unsigned emask = d.alpha_dual ? (~d.a_mask & ((1u << g.n) - 1u)) : d.a_mask;
        const int o = g.blk_off[(emask * 3 + L) * ix_block_codes + block_code_dev(sh, g.n)];
        if (o < 0) {
            block_why = "a block shift without a table";
            return false;
        }
        if (table) *table = o;
        const int nc = g.blk_ncoef[L], ncell = g.blk_ncell[L], w = 2 * L + 1;
        std::vector<ir::Ref> vals;
        for (int q = 0; q < ncell; ++q) {
            int jdx[3] = {jC[0], jC[1], jC[2]}, rest = q;
            for (int a = 0; a < g.n; ++a) {
                jdx[a] += sh[a] - L + rest % w;
                rest /= w;
            }
            const LNum inv = LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jdx)));
            const LNum v = block_read(d.a_mask, c, off(jdx)) * inv;
            vals.push_back((plain ? v : indicated(d, c, off(jdx), v)).r);
        }
        const int t = block_table(g.blk + o, nc, ncell, "least-squares map of a block");
        const ir::Ref pk = p.pack(vals);
        coef.clear();
        for (int i = 0; i < nc; ++i) coef.push_back(LNum::of(p.dot(t, i, pk)));
        return true;
    };
    // c^T H c (block_quad()).
    auto block_quadratic = [&](int h, int L, const std::vector<LNum>& coef) {
        const int nc = g.blk_ncoef[L];
        const int t = block_table(g.blk + h, nc, nc, "smoothness indicator matrix of a block");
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
        BlockCells cells; // with block_cells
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
    // Adds w times the face functional's weights over the cells of the block of level L shifted by sh around jC
    // (table offset o) to F.cells.
    auto block_cells_of = [&](const IxDir& d, int c, const int* jC, int L, const int* sh, int o, int sigma,
                              const LNum& w, BlockFace& F) {
        const int nc = g.blk_ncoef[L], ncell = g.blk_ncell[L], wd = 2 * L + 1;
        for (int q = 0; q < ncell; ++q) {
            Scalar r = 0;
            for (int i = 0; i < nc; ++i)
                r += block_functional(g, i, d.b, sigma, d.t_span, -1) * g.blk[o + i * ncell + q];
            int jdx[3] = {jC[0], jC[1], jC[2]}, rest = q;
            for (int a = 0; a < g.n; ++a) {
                jdx[a] += sh[a] - L + rest % wd;
                rest /= wd;
            }
            const LNum v = block_read(d.a_mask, c, off(jdx)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jdx))));
            block_cell_add(F.cells, jdx, w * LNum(r), v);
        }
    };
    // block_coefs() of the densities the weights are applied to, where they differ from those of the indicators.
    auto block_data_coefs = [&](const IxDir& d, int c, const int* jC, int L, const int* sh,
                                const std::vector<LNum>& wcoef, std::vector<LNum>& coef) {
        if (!block_split && cind < 0) {
            coef = wcoef;
            return true;
        }
        auto keep = block_read;
        if (block_split) block_read = dof;
        const bool ok = block_coefs(d, c, jC, L, sh, coef, nullptr, true);
        block_read = keep;
        return ok;
    };
    auto block_data_value = [&](const IxDir& d, int c, const int* j) {
        return (block_split ? dof : block_read)(d.a_mask, c, off(j)) *
               (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(j))));
    };
    // block_side() of the cell jC at its face sigma / 2 (no limiter).
    auto block_side_lowered = [&](const IxDir& d, int c, const int* jC, int sigma, int mode, const LNum& eps0, int nax,
                                  const int* pax, BlockFace& F) {
        const int zero[3] = {0, 0, 0};
        std::vector<LNum> c2, c3, c2d, c3d;
        int o2 = -1, o3 = -1;
        if (!block_coefs(d, c, jC, 1, zero, c2, &o2)) return false;
        if (mode == BlockWeno5 && !block_coefs(d, c, jC, 2, zero, c3, &o3)) return false;
        if (!block_data_coefs(d, c, jC, 1, zero, c2, c2d)) return false;
        if (mode == BlockWeno5 && !block_data_coefs(d, c, jC, 2, zero, c3, c3d)) return false;
        const LNum vcd = block_data_value(d, c, jC);
        LNum W[3] = {0, 0, 0}, Wd[3] = {0, 0, 0};
        const LNum vc = block_read(d.a_mask, c, off(jC)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jC))));
        if (mode == BlockUpwind) {
            W[0] = 1;
            Wd[1] = 1;
        } else if (mode == BlockLinear) {
            W[1] = Wd[1] = 1;
        } else {
            const LNum vi = indicated(d, c, off(jC), vc);
            const LNum eps = cind >= 0 ? indicator_floor(eps0, ad::abs(vi)) : eps0;
            LNum sl[3][2];
            int ns[3] = {1, 1, 1};
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < 2; ++k) sl[a][k] = 0;
            for (int a = 0; a < g.n; ++a) {
                for (int k = 0; k < 2; ++k) {
                    int jdx[3] = {jC[0], jC[1], jC[2]};
                    jdx[a] += k == 0 ? -1 : 1;
                    const LNum v = indicated(
                        d, c, off(jdx),
                        block_read(d.a_mask, c, off(jdx)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jdx)))));
                    sl[a][k] = k == 0 ? -(v - vi) : v - vi;
                }
                ns[a] = 2;
            }
            const LNum b2 = block_quadratic(g.blk_h1, 1, c2);
            const LNum b3 = mode == BlockWeno5 ? block_quadratic(g.blk_h2, 2, c3) : LNum(0);
            mr_block_combination(g, mode == BlockWeno5 ? 3 : 2, sl, ns, b2, b3, eps, W);
            for (int l = 0; l < 3; ++l) Wd[l] = W[l];
        }
        F.a0 = W[0] * vcd + W[1] * block_apply(d, sigma, -1, c2d);
        if (mode == BlockWeno5) F.a0 += W[2] * block_apply(d, sigma, -1, c3d);
        for (int t = 0; t < nax; ++t) {
            F.at[t] = Wd[1] * block_apply(d, sigma, pax[t], c2d);
            if (mode == BlockWeno5) F.at[t] += Wd[2] * block_apply(d, sigma, pax[t], c3d);
        }
        if (block_cells) {
            F.cells.clear();
            block_cell_add(F.cells, jC, W[0], vc);
            if (!W[1].is(0)) block_cells_of(d, c, jC, 1, zero, o2, sigma, W[1], F);
            if (mode == BlockWeno5) block_cells_of(d, c, jC, 2, zero, o3, sigma, W[2], F);
        }
        return true;
    };
    // block_side_directional(): the central block and the one-sided ones (sectors).
    auto block_side_dir = [&](const IxDir& d, int c, const int* jC, int sigma, int L, const LNum& eps0, int nax,
                              const int* pax, BlockFace& F) {
        LNum eps = eps0;
        if (cind >= 0) {
            const LNum v = block_read(d.a_mask, c, off(jC)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jC))));
            eps = indicator_floor(eps0, ad::abs(indicated(d, c, off(jC), v)));
        }
        const bool sectors = g.blk_dir == 2;
        const int ns = 1 + (sectors ? (1 << g.n) : 2 * g.n);
        std::vector<LNum> coef[15];
        LNum ind[15], omega[15];
        int tab[15], shs[15][3];
        for (int s = 0; s < ns; ++s) {
            int sh[3] = {0, 0, 0};
            for (int a = 0; a < g.n && s > 0; ++a) {
                int dir = 0;
                if (sectors) dir = ((s - 1) >> a) & 1 ? 1 : -1;
                else if ((s - 1) / 2 == a) dir = (s - 1) % 2 == 0 ? -1 : 1;
                sh[a] = dir * L;
            }
            if (!block_coefs(d, c, jC, L, sh, coef[s], &tab[s])) return false;
            for (int a = 0; a < 3; ++a) shs[s][a] = sh[a];
            ind[s] = block_quadratic(L == 2 ? g.blk_h2 : g.blk_h1, L, coef[s]);
        }
        dk_block_weights(g, ns, ind, eps, omega);
        F.a0 = 0;
        for (int t = 0; t < nax; ++t) F.at[t] = 0;
        for (int s = 0; s < ns; ++s) {
            std::vector<LNum> cd;
            if (!block_data_coefs(d, c, jC, L, shs[s], coef[s], cd)) return false;
            F.a0 += omega[s] * block_apply(d, sigma, -1, cd);
            for (int t = 0; t < nax; ++t) F.at[t] += omega[s] * block_apply(d, sigma, pax[t], cd);
        }
        if (block_cells) {
            F.cells.clear();
            for (int s = 0; s < ns; ++s) block_cells_of(d, c, jC, L, shs[s], tab[s], sigma, omega[s], F);
        }
        return true;
    };
    // block_side_limited(): the least-squares linear polynomial on the 3^n
    // block, its slope limited by Barth and Jespersen's phi. On periodic axes
    // every cell of the block takes part, so the least-squares weights are
    // constants: a matrix table over the differences v_q - v_C.
    int bj_table = -1;
    Scalar bj_norm[3] = {1, 1, 1};
    auto block_side_bj = [&](const IxDir& d, int c, const int* jC, int sigma, int nax, const int* pax, BlockFace& F) {
        const int cells = g.blk_ncell[1];
        int offs[27][3] = {};
        int qc = 0;
        for (int a = g.n - 1; a >= 0; --a) qc = qc * 3 + 1;
        for (int q = 0; q < cells; ++q) {
            int rest = q;
            for (int a = 0; a < g.n; ++a) {
                offs[q][a] = rest % 3 - 1;
                rest /= 3;
            }
        }
        if (bj_table < 0) {
            // N G = sum_q o_q (v_q - v_C), N = sum_q o_q o_q^T (diagonal on the full block).
            Scalar* N = bj_norm;
            for (int a = 0; a < g.n; ++a) N[a] = 0;
            for (int q = 0; q < cells; ++q)
                for (int a = 0; a < g.n; ++a) N[a] += Scalar(offs[q][a] * offs[q][a]);
            std::vector<Scalar> W;
            for (int a = 0; a < g.n; ++a)
                for (int q = 0; q < cells; ++q)
                    if (q != qc) W.push_back(Scalar(offs[q][a]) / N[a]);
            bj_table = p.add_matrix(g.n, cells - 1, W, "least-squares slopes of a limited block");
        }
        auto value = [&](const int* o) {
            int jdx[3] = {jC[0], jC[1], jC[2]};
            for (int a = 0; a < g.n; ++a) jdx[a] += o[a];
            return block_read(d.a_mask, c, off(jdx)) * (LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(jdx))));
        };
        const LNum vc = value(offs[qc]);
        LNum M = vc, m = vc;
        std::vector<ir::Ref> diffs;
        for (int q = 0; q < cells; ++q) {
            if (q == qc) continue;
            const LNum v = value(offs[q]);
            M = ad::max(M, v);
            m = ad::min(m, v);
            diffs.push_back((v - vc).r);
        }
        const ir::Ref pk = p.pack(diffs);
        LNum G[3] = {0, 0, 0};
        for (int a = 0; a < g.n; ++a) G[a] = LNum::of(p.dot(bj_table, a, pk));
        // phi = min over the vertices of max(0, min(1, (bound - v_C) / D)), D = G . x_v (vertices with D = 0
        // left out).
        LNum phi = 1;
        for (int v = 0; v < (1 << g.n); ++v) {
            LNum D = 0;
            for (int a = 0; a < g.n; ++a) D += G[a] * LNum(((v >> a) & 1) ? 0.5 : -0.5);
            const LNum up = ad::max(LNum(0), ad::min(LNum(1), (M - vc) / D));
            const LNum dn = ad::max(LNum(0), ad::min(LNum(1), (m - vc) / D));
            phi = ad::min(phi, ad::select(D, ad::select(-D, LNum(1), up), dn));
        }
        if (block_split) {
            // The frozen node: phi from omega, the slopes of beta.
            std::vector<ir::Ref> dd;
            int jc[3] = {jC[0], jC[1], jC[2]};
            const LNum vcd = block_data_value(d, c, jc);
            for (int q = 0; q < cells; ++q) {
                if (q == qc) continue;
                int jdx[3] = {jC[0], jC[1], jC[2]};
                for (int a = 0; a < g.n; ++a) jdx[a] += offs[q][a];
                dd.push_back((block_data_value(d, c, jdx) - vcd).r);
            }
            const ir::Ref pd = p.pack(dd);
            LNum Gd[3] = {0, 0, 0};
            for (int a = 0; a < g.n; ++a) Gd[a] = LNum::of(p.dot(bj_table, a, pd));
            F.a0 = vcd + LNum(Scalar(0.5) * Scalar(sigma)) * phi * Gd[d.b];
            for (int t = 0; t < nax; ++t) F.at[t] = LNum(2) * phi * Gd[pax[t]];
            return true;
        }
        F.a0 = vc + LNum(Scalar(0.5) * Scalar(sigma)) * phi * G[d.b];
        for (int t = 0; t < nax; ++t) F.at[t] = LNum(2) * phi * G[pax[t]];
        if (block_cells) {
            // v_C + hf sum_q w_q (v_q - v_C), hf = phi sigma / 2.
            F.cells.clear();
            const LNum hf = LNum(Scalar(0.5) * Scalar(sigma)) * phi;
            Scalar wsum = 0;
            for (int q = 0; q < cells; ++q) {
                if (q == qc) continue;
                const Scalar wq = Scalar(offs[q][d.b]) / bj_norm[d.b];
                wsum += wq;
                int jdx[3] = {jC[0], jC[1], jC[2]};
                for (int a = 0; a < g.n; ++a) jdx[a] += offs[q][a];
                block_cell_add(F.cells, jdx, hf * LNum(wq), value(offs[q]));
            }
            block_cell_add(F.cells, jC, LNum(1) - hf * LNum(wsum), vc);
        }
        return true;
    };
    // The flux of block_flux() through the face p = 0 along d of component c
    // (make_block_plan(): with a face bound, and an offset reference's face values).
    auto block_flux_lowered = [&](const IxGroup& gr, const IxDir& d, int c, LNum& flux) {
        const int origin[3] = {0, 0, 0};
        auto B = std::make_unique<BlockPlan>();
        block_layout(g, gr, d, origin, nullptr, nullptr, nullptr, nullptr, nullptr, *B);
        LNum u[5];
        for (int r = 0; r < B->n; ++r) u[r] = velocity_at(d, B->q[r], -1);
        // The side velocities (the frozen node's s; else the samples themselves).
        LNum usv[5];
        for (int r = 0; r < B->n; ++r) usv[r] = frozen ? velocity_at(d, B->q[r], -1, fs) : u[r];
        const LNum us0 = usv[0];
        int jl[3] = {0, 0, 0};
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
            if (!block_side_lowered(d, c, jl, 1, BlockLinear, eps, B->nax, B->pax, L) ||
                !block_side_lowered(d, c, jr, -1, BlockLinear, eps, B->nax, B->pax, R))
                return false;
            F.a0 = LNum(0.5) * L.a0 + LNum(0.5) * R.a0;
            for (int t = 0; t < B->nax; ++t) F.at[t] = LNum(0.5) * L.at[t] + LNum(0.5) * R.at[t];
            flux = u[0] * F.a0;
            for (int t = 0; t < B->nax; ++t) flux += (u[1 + 2 * t] - u[2 + 2 * t]) * (LNum(B->k[t]) * F.at[t]);
            return true;
        }
        auto side = [&](bool from_left, int cc, const LNum& ee, BlockFace& S) {
            const int* jC = from_left ? jl : jr;
            const int sg = from_left ? 1 : -1;
            if (mode == BlockLimited) return block_side_bj(d, cc, jC, sg, B->nax, B->pax, S);
            if (dir) return block_side_dir(d, cc, jC, sg, mode == BlockWeno5 ? 2 : 1, ee, B->nax, B->pax, S);
            return block_side_lowered(d, cc, jC, sg, mode, ee, B->nax, B->pax, S);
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
                for (int t = 0; t < B->nax; ++t) S.at[t] = ad::select(us0, L.at[t], R.at[t]);
            } else {
                S.a0 = th * L.a0 + (LNum(1) - th) * R.a0;
                for (int t = 0; t < B->nax; ++t) S.at[t] = th * L.at[t] + (LNum(1) - th) * R.at[t];
            }
        };
        BlockFace L, R;
        if (!side(true, c, eps, L) || !side(false, c, eps, R)) return false;
        combine(L, R, F);
        // The limiters' coefficients read the faces of the weights' densities (the frozen node's omega; F holds
        // those of beta) and the side velocities.
        const bool limits = mix || (limit_kind(g) && g.bound == BoundPositive);
        BlockFace Fw = F;
        if (frozen && limits) {
            BlockFace Lw, Rw;
            block_split = false;
            const bool ok = side(true, c, eps, Lw) && side(false, c, eps, Rw);
            block_split = true;
            if (!ok) return false;
            combine(Lw, Rw, Fw);
        }
        auto du = [&](int t) { return LNum(B->k[t]) * (u[1 + 2 * t] - u[2 + 2 * t]); };
        auto dus = [&](int t) { return LNum(B->k[t]) * (usv[1 + 2 * t] - usv[2 + 2 * t]); };
        // The reference's face values: r_f at the target, and the differences
        // of its neighbours' along the product axes (an offset reference).
        LNum rf0 = 0, rfd[2] = {0, 0};
        if (offset_ref) {
            rf0 = face_at(d, gr, c, origin);
            for (int t = 0; t < B->nax; ++t)
                rfd[t] = face_at(d, gr, c, B->q[1 + 2 * t]) - face_at(d, gr, c, B->q[2 + 2 * t]);
        }
        if (mix) {
            // MixingRatio (block_limit(), or make_block_plan() with a ratio
            // reference): the carrier's reconstruction on the same blocks
            // (bounded like alpha's would be), the face ratio clipped into the
            // ratio interval of the pencil cells, the clips of the product
            // correction. Nothing leaves a cell without carrier.
            // The volume form is 1 at the face, without a correction.
            BlockFace Lr, Rr, Fr;
            Fr.a0 = 1;
            for (int t = 0; t < 2; ++t) Fr.at[t] = 0;
            if (!g.car_unit) {
                const LNum ceps = g.kind >= ReconWeno3 && mode != BlockLimited ? carrier_epsilon(d.b) : LNum(0);
                block_read = field_dof(fcar);
                block_cells = true;
                block_split = false;
                const bool ok = side(true, 0, ceps, Lr) && side(false, 0, ceps, Rr);
                block_read = wdof;
                block_cells = false;
                block_split = frozen;
                if (!ok) return false;
                combine(Lr, Rr, Fr);
            }
            const bool bounded_c = g.bound == BoundPositive;
            const LNum kap(Scalar(g.kappa)), one(1), zero(0);
            auto at_cell = [&](int fld, int cc, const int* j) {
                const LNum inv = LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(j)));
                return (fld < 0 ? dof(d.a_mask, cc, off(j)) : LNum::of(p.read(fld, d.a_mask, cc, off(j)))) * inv;
            };
            const LNum rup = g.car_unit ? one : ad::select(us0, at_cell(fcar, 0, jl), at_cell(fcar, 0, jr));
            // The sign-upwind density of the weights' densities (vmc) and of the data (vmd, the frozen node's beta).
            const LNum vmd = ad::select(us0, at_cell(-1, c, jl), at_cell(-1, c, jr));
            const LNum vmc = frozen ? ad::select(us0, at_cell(fom, c, jl), at_cell(fom, c, jr)) : vmd;
            const LNum thr = bounded_c ? block_positive(g.kappa, Fr.a0, rup) : one;
            LNum rho_f0 = thr * Fr.a0 + (one - thr) * rup;
            // Held at a bound by the carrier's face bound: the bound itself (block_limit(), no reference).
            if (bounded_c && !ratio_ref)
                rho_f0 = ad::select(thr - one, rho_f0, ad::select(-rup, rho_f0, ad::select(Fr.a0, kap * rup, zero)));
            LNum pr = 0;
            for (int t = 0; t < B->nax; ++t) pr += dus(t) * Fr.at[t];
            const LNum top = kap * ad::max(rup, zero);
            LNum thc = one, Fc = us0 * rho_f0 + pr;
            if (bounded_c && B->nax > 0) {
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
            // The cancellation guard of the face ratio: sum_m |lam_m v_m| of the
            // carrier's weights (blended by thr toward the sign-upwind cell),
            // per plan cell of block_reconstruct() (the sides' cells apart on
            // Block, shared on Directional and Sector).
            auto amp_of = [&](bool left_up) {
                const int* jm = left_up ? jl : jr;
                const std::array<int, 3> km{jm[0], jm[1], jm[2]};
                LNum a = 0;
                auto add = [&](const BlockCells& cells, const LNum& w, bool has_mc) {
                    for (const auto& [key, wv] : cells) {
                        LNum lw = thr * (w * wv.first);
                        if (has_mc && key == km) lw += one - thr;
                        a += ad::abs(lw * wv.second);
                    }
                };
                if (sign) {
                    add(left_up ? Lr.cells : Rr.cells, one, true);
                } else if (dir) {
                    BlockCells m;
                    for (const auto& [key, wv] : Lr.cells) block_cell_add(m, key.data(), th * wv.first, wv.second);
                    for (const auto& [key, wv] : Rr.cells)
                        block_cell_add(m, key.data(), (one - th) * wv.first, wv.second);
                    add(m, one, true);
                } else {
                    add(Lr.cells, th, left_up);
                    add(Rr.cells, one - th, !left_up);
                }
                return a;
            };
            const LNum amp = g.car_unit ? zero : ad::select(us0, amp_of(true), amp_of(false));
            // The ratio interval of the sign-upwind slot over the pencil cells.
            const Pencil acell = pencil(weigh, c, d, origin);
            const Pencil rcell = g.car_unit ? unit_pencil(acell) : pencil(field_density(fcar), 0, d, origin);
            const NearCells near = near_lowered(c, d, origin);
            LNum sref[ix_slots];
            if (ratio_ref) {
                const Pencil qa = pencil(field_density(fref), 0, d, origin),
                             qc = pencil(field_density(frcar), 0, d, origin);
                for (int m = g.slot_lo; m <= g.slot_hi; ++m)
                    sref[m] = ad::select(-qc.v[m], LNum(0), qa.v[m] / qc.v[m]);
            }
            LNum lo_l, hi_l, lo_r, hi_r;
            ratio_interval_lowered(acell, rcell, near, ix_left, sref, lo_l, hi_l);
            ratio_interval_lowered(acell, rcell, near, ix_right, sref, lo_r, hi_r);
            const LNum lo = ad::select(us0, lo_l, lo_r), hi = ad::select(us0, hi_l, hi_r);
            const LNum sref_up = ratio_ref ? ad::select(us0, sref[ix_left], sref[ix_right]) : zero;
            const LNum sf0 = ratio_ref ? face_at(d, gr, c, origin) : zero;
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
            if (B->nax > 0) {
                LNum ps = 0;
                for (int t = 0; t < B->nax; ++t) ps += dus(t) * (Fw.at[t] + (sf0 - sig0) * Fr.at[t]);
                const LNum none = ad::select(-ad::abs(ps), one, zero);
                ths = ad::select(-ad::abs(Fc), none, clip_theta(sig0, sig0 + ps / Fc, lo, hi));
            }
            if (ratio_ref) {
                flux = u[0] * rho_f0 * sig0;
                for (int t = 0; t < B->nax; ++t)
                    flux += du(t) * ((thc - ths) * Fr.at[t] * sig0 + ths * (F.at[t] + sf0 * Fr.at[t]));
            } else {
                // The face ratio of the data (of beta in the frozen node), with the coefficients above.
                const LNum sv = mu0 * F.a0 + mum * vmd;
                flux = u[0] * (rho_f0 * sv);
                for (int t = 0; t < B->nax; ++t) flux += du(t) * ((thc - ths) * Fr.at[t] * sv + ths * F.at[t]);
            }
            flux = ad::select(-rup, zero, flux);
            return true;
        }
        if (!(limit_kind(g) && g.bound == BoundPositive)) {
            flux = u[0] * (F.a0 + rf0);
            for (int t = 0; t < B->nax; ++t) flux += du(t) * (F.at[t] + rfd[t]);
            return true;
        }
        // FaceBound::Positive (make_block_plan(), block_limit()): the face
        // value blended toward the sign-upwind density into [0, kappa a], the
        // correction scaled into the same interval.
        auto cell_value = [&](int fld, const int* j) {
            const LNum inv = LNum(1) / LNum::of(p.read(cma, d.a_mask, 0, off(j)));
            return (fld < 0 ? dof(d.a_mask, c, off(j)) : LNum::of(p.read(fld, d.a_mask, c, off(j)))) * inv;
        };
        // The sign-upwind density of the weights' densities (wu) and of the data (wd, the frozen node's beta).
        const LNum wu = ad::select(us0, cell_value(frozen ? fom : -1, jl), cell_value(frozen ? fom : -1, jr));
        const LNum wd = frozen ? ad::select(us0, cell_value(-1, jl), cell_value(-1, jr)) : wu;
        const LNum kap(Scalar(g.kappa));
        LNum a = wu, face, b0;
        if (offset_ref) {
            // bound_positive_ref on the block's weights: the upwind total
            // a = w_u + r_u, the face value blended toward r_f + w_u clamped
            // into [0, kappa a]; nothing but u_0 a where a <= 0. In the frozen node the coefficients are
            // those of omega (Fw, wu), the values those of beta.
            const LNum ru = ad::select(us0, cell_value(fref, jl), cell_value(fref, jr));
            a = wu + ru;
            const LNum top = kap * a, x = rf0 + wu;
            const LNum aL = ad::select(x, ad::select(top - x, x, top), LNum(0));
            const LNum th = clip_theta(aL, Fw.a0 + rf0, LNum(0), top);
            auto blended = [&](const LNum& at_face, const LNum& up) {
                const LNum low = th * (at_face + rf0);
                return ad::select(x, ad::select(top - x, th * at_face + (LNum(1) - th) * up + rf0,
                                                low + (LNum(1) - th) * top),
                                  low);
            };
            b0 = blended(Fw.a0, wu);
            face = frozen ? blended(F.a0, wd) : b0;
        } else {
            const LNum th = block_positive(g.kappa, Fw.a0, a);
            const LNum fw = th * Fw.a0 + (LNum(1) - th) * a;
            face = frozen ? th * F.a0 + (LNum(1) - th) * wd : fw;
            // The base of the correction's clip at a clip of the face value is
            // the clip's bound (block_limit()).
            b0 = ad::select(th - LNum(1), fw, ad::select(-a, fw, ad::select(Fw.a0, kap * a, LNum(0))));
        }
        flux = u[0] * face;
        if (B->nax > 0) {
            // The clip reads the correction of the side velocities and the weights' densities; it scales that of
            // the data.
            LNum corr = 0, corrd = 0;
            for (int t = 0; t < B->nax; ++t) corr += dus(t) * (Fw.at[t] + rfd[t]);
            for (int t = 0; t < B->nax && frozen; ++t) corrd += du(t) * (F.at[t] + rfd[t]);
            const LNum tc = ad::select(-ad::abs(us0), ad::select(-ad::abs(corr), LNum(1), LNum(0)),
                                       clip_theta(b0, b0 + corr / us0, LNum(0), kap * ad::max(a, LNum(0))));
            flux += tc * (frozen ? corrd : corr);
        }
        if (offset_ref) flux = ad::select(-a, u[0] * a, flux);
        return true;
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

    for (const auto& gr : groups_) {
        const int origin[3] = {0, 0, 0};
        for (int a = 0; a < 3; ++a)
            target_count[a] = a < n && !g.periodic[a] && !((gr.dst_axes >> a) & 1u) ? g.N[a] + 1 : (a < n ? g.N[a] : 1);
        for (int c = 0; c < g.ncomp; ++c) {
            LNum acc = 0;
            for (int dd = 0; dd < gr.ndir; ++dd) {
                const IxDir& d = gr.dirs[dd];
                if (g.block) {
                    LNum flux;
                    if (!block_flux_lowered(gr, d, c, flux)) return refuse(block_why);
                    acc += LNum(d.sign) * LNum::of(p.read(cmt, gr.dst_axes, 0)) * flux;
                    continue;
                }
                // The plan of make_plan() at the face prep: its layout and the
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
                // The face bound's clip theta of the product correction (make_plan(): from the side velocities
                // and the values of the weights' densities).
                const bool clip = bounded && T.nt > 0;
                LNum th = 1;
                if (clip) {
                    LNum a[ix_plan_max];
                    for (int r = 0; r < P.n; ++r) {
                        // A value at a bound to round-off is that bound.
                        const LNum tol = LNum(1e-13) * aup[r], top = LNum(Scalar(g.kappa)) * aup[r];
                        const LNum snapped = ad::select(tol - ad::abs(fw[r]), LNum(0),
                                                        ad::select(tol * LNum(Scalar(g.kappa)) - ad::abs(fw[r] - top),
                                                                   top, fw[r]));
                        a[r] = ad::select(-aup[r], fw[r], snapped);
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
                    const LNum hi = LNum(Scalar(g.kappa)) * ad::max(aup[0], LNum(0));
                    th = ad::select(-ad::abs(u0), ad::select(-ad::abs(corr), LNum(1), LNum(0)),
                                    clip_theta(a[0], a[0] + corr / u0, LNum(0), hi));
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
            if (scaled && g.block) acc *= face_at(gr.dirs[0], gr, c, origin);
            terms.push_back(acc.r);
        }
    }
    return true;
}

} // namespace declib::detail
