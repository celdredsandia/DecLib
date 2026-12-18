// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/hodge_high_order.hpp"

#include "stag/hodge_closure_tables.hpp"
#include "stag/hodge_sbp_tables.hpp"

#include <bit>
#include <map>

#include "declib/core/error.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

namespace {

// One-dimensional weights at offsets -r..r: cell average -> point value.
std::vector<Scalar> deconvolution_weights(int order)
{
    if (order == 4) return {-1.0 / 24, 26.0 / 24, -1.0 / 24};
    return {9.0 / 1920, -116.0 / 1920, 2134.0 / 1920, -116.0 / 1920, 9.0 / 1920};
}

// One-dimensional weights at offsets -r..r: point value -> cell average.
std::vector<Scalar> convolution_weights(int order)
{
    if (order == 4) return {1.0 / 24, 22.0 / 24, 1.0 / 24};
    return {-17.0 / 5760, 308.0 / 5760, 5178.0 / 5760, 308.0 / 5760, -17.0 / 5760};
}

// Regular cells of one family along one axis. `primal_type`: the index is a
// primal element (a primal interval, or a dual point at its centre);
// otherwise a primal vertex (a primal point, or the dual interval around
// it). A regular cell has the uniform width h and sits where its neighbours
// expect it, so the uniform 1D stencil is exact there.
struct AxisFamily {
    bool periodic = true;
    int count = 1;
    int lo = 0, hi = 1; // regular indices: lo <= i < hi

    [[nodiscard]] bool regular(int i) const { return periodic || (i >= lo && i < hi); }
};

AxisFamily family(const stag::AxisGrid& g, bool primal_type)
{
    AxisFamily f;
    f.periodic = g.periodic;
    if (g.periodic) {
        f.count = g.N;
        f.lo = 0;
        f.hi = g.N;
        return f;
    }
    // Regular cells: their positions match the uniform primal grid within
    // the stencil, so the uniform 1D stencil is exact there. The others are
    // decoupled (symmetric truncation). The shifted layouts use closure
    // tables instead (build), and only need the count here.
    if (primal_type) {
        // Primal intervals with their dual points: the 3h/2 cells at the
        // walls of a dual-uniform axis.
        f.count = g.N;
        const int irregular = g.dual_uniform() ? 1 : 0;
        f.lo = irregular;
        f.hi = g.N - irregular;
    } else {
        // Dual intervals around the vertices: the ones crossing a wall are cut.
        f.count = g.N + 1;
        f.lo = 1;
        f.hi = g.N;
    }
    return f;
}

// Fill one axis of an Sbp row: the edge factor A / h (`edge`) or the vertex
// factor Hn h (its reciprocal with `reciprocal`).
void fill_sbp_axis(HighOrderStar::Row& row, int a, const stag::AxisGrid& g, int order, bool edge, bool reciprocal)
{
    const SbpFactor f = sbp_factor(g, order, edge);
    const int width = 2 * f.radius + 1;
    row.radius[a] = f.radius;
    row.table[a] = Kokkos::View<Scalar**, Kokkos::LayoutRight, MemSpace>("declib::hodge_sbp_table", f.count, width);
    row.host[a] = Kokkos::create_mirror(row.table[a]);
    for (int i = 0; i < f.count; ++i)
        for (int o = 0; o < width; ++o) {
            const Scalar w = f.w[static_cast<std::size_t>(i * width + o)];
            row.host[a](i, o) = reciprocal ? 1 / w : w;
        }
    Kokkos::deep_copy(row.table[a], row.host[a]);
}

} // namespace

SbpFactor sbp_factor(const stag::AxisGrid& g, int order, bool edge)
{
    // Periodic axes: the interior stencil (the UniformPrimal table's interior row).
    const SbpTable st = sbp_table(g.periodic ? stag::AxisLayout::UniformPrimal : g.layout, order);
    if (!st.edge) throw Error("high-order Hodge star: no SBP table for this layout");
    const Scalar h = g.h;
    SbpFactor f;
    if (!edge) {
        f.count = g.periodic ? g.N : g.N + 1;
        f.radius = 0;
        f.w.assign(static_cast<std::size_t>(f.count), h);
        if (!g.periodic)
            for (int i = 0; i < f.count; ++i) {
                const int t = i < st.vertex_rows ? i : g.N - i; // distance to the nearer wall
                if (t < st.vertex_rows) f.w[static_cast<std::size_t>(i)] = st.vertex[t] * h;
            }
        return f;
    }
    // The interior row is padded to the wall radius; periodic axes use its nonzero part only.
    int ri = st.radius;
    while (ri > 0 && st.interior[st.radius - ri] == 0) --ri;
    f.radius = g.periodic ? ri : st.radius;
    f.count = g.N;
    const int ra = f.radius, width = 2 * st.radius + 1;
    f.w.assign(static_cast<std::size_t>(f.count * (2 * ra + 1)), 0);
    for (int i = 0; i < f.count; ++i) {
        const bool low = !g.periodic && i < st.edge_rows;
        const bool high = !g.periodic && !low && f.count - 1 - i < st.edge_rows;
        for (int o = -ra; o <= ra; ++o) {
            Scalar w;
            if (low)
                w = st.edge[i * width + o + st.radius];
            else if (high) // the mirror image of the low-wall row
                w = st.edge[(f.count - 1 - i) * width - o + st.radius];
            else
                w = st.interior[o + st.radius];
            f.w[static_cast<std::size_t>(i * (2 * ra + 1) + o + ra)] = w / h;
        }
    }
    return f;
}

SbpPointFactor sbp_point_factor(const stag::AxisGrid& g, int order)
{
    const SbpTable st = sbp_table(g.periodic ? stag::AxisLayout::UniformPrimal : g.layout, order);
    if (!st.smap) throw Error("high-order Hodge star: no SBP table for this layout");
    const int N = g.N, Rs = st.smap_radius;
    SbpPointFactor f;
    f.points.resize(static_cast<std::size_t>(N));
    if (g.periodic) {
        for (int i = 0; i < N; ++i)
            for (int o = -Rs; o <= Rs; ++o) { // S[j][i] = s[i - j]
                const int j = ((i - o) % N + N) % N;
                f.points[static_cast<std::size_t>(i)].emplace_back(g.centre(j), st.smap_interior[o + Rs]);
            }
        return f;
    }
    auto S = [&](int j, int i) -> Scalar {
        if (j < st.smap_rows) return i < st.smap_cols ? st.smap[j * st.smap_cols + i] : 0;
        if (N + 1 - j < st.smap_rows) { // the mirror image of the low wall
            const int jj = N + 1 - j, ii = N - 1 - i;
            return ii < st.smap_cols ? st.smap[jj * st.smap_cols + ii] : 0;
        }
        const int o = i - (j - 1);
        return o >= -Rs && o <= Rs ? st.smap_interior[o + Rs] : 0;
    };
    auto Hc = [&](int j) -> Scalar {
        if (j < st.hc_rows) return st.hc[j];
        if (N + 1 - j < st.hc_rows) return st.hc[N + 1 - j];
        return 1;
    };
    for (int j = 0; j <= N + 1; ++j) {
        const Real x = j == 0 ? g.vertex(0) : j == N + 1 ? g.vertex(N) : g.centre(j - 1);
        for (int i = 0; i < N; ++i) {
            const Scalar w = S(j, i);
            if (w != 0) f.points[static_cast<std::size_t>(i)].emplace_back(x, w * Hc(j));
        }
    }
    return f;
}

SbpPointMap sbp_point_map(const stag::AxisGrid& g, int order)
{
    const SbpTable st = sbp_table(g.periodic ? stag::AxisLayout::UniformPrimal : g.layout, order);
    if (!st.smap) throw Error("high-order Hodge star: no SBP table for this layout");
    const int N = g.N, Rs = st.smap_radius;
    SbpPointMap m;
    m.reads.resize(static_cast<std::size_t>(N));
    if (g.periodic) {
        m.points.resize(static_cast<std::size_t>(N));
        for (int j = 0; j < N; ++j) {
            auto& pt = m.points[static_cast<std::size_t>(j)];
            pt.x = g.centre(j);
            for (int o = -Rs; o <= Rs; ++o) { // S[j][j + o] = s[o]
                const Scalar w = st.smap_interior[o + Rs];
                if (w == 0) continue;
                pt.edges.emplace_back(j + o, w);
                m.reads[static_cast<std::size_t>(((j + o) % N + N) % N)].emplace_back(j, w);
            }
        }
        return m;
    }
    auto S = [&](int j, int i) -> Scalar {
        if (j < st.smap_rows) return i < st.smap_cols ? st.smap[j * st.smap_cols + i] : 0;
        if (N + 1 - j < st.smap_rows) { // the mirror image of the low wall
            const int jj = N + 1 - j, ii = N - 1 - i;
            return ii < st.smap_cols ? st.smap[jj * st.smap_cols + ii] : 0;
        }
        const int o = i - (j - 1);
        return o >= -Rs && o <= Rs ? st.smap_interior[o + Rs] : 0;
    };
    auto Hc = [&](int j) -> Scalar {
        if (j < st.hc_rows) return st.hc[j];
        if (N + 1 - j < st.hc_rows) return st.hc[N + 1 - j];
        return 1;
    };
    m.points.resize(static_cast<std::size_t>(N + 2));
    for (int j = 0; j <= N + 1; ++j) {
        auto& pt = m.points[static_cast<std::size_t>(j)];
        pt.x = j == 0 ? g.vertex(0) : j == N + 1 ? g.vertex(N) : g.centre(j - 1);
        pt.hc = Hc(j);
        for (int i = 0; i < N; ++i) {
            const Scalar w = S(j, i);
            if (w == 0) continue;
            pt.edges.emplace_back(i, w);
            m.reads[static_cast<std::size_t>(i)].emplace_back(j, w);
        }
    }
    return m;
}

HighOrderStar HighOrderStar::build_sbp_metric(int n, Complex host, int k, int ncomp, int order,
                                              const std::array<stag::AxisGrid, 3>& axes, const LameFunction& lame,
                                              DM xdm, DM ydm)
{
    if (order != 4 && order != 6) throw TypeError("high-order Hodge star: the order must be 4 or 6");
    ensure_kokkos();
    const int ks = host == Complex::Primal ? k : n - k;
    if (host == Complex::Dual && ks != 0)
        throw Error("high-order Hodge star: a dual-sourced SBP star is only built on primal vertices");
    HighOrderStar op;
    op.dim = n;
    op.ncomp = ncomp;
    op.scaled = false;
    std::array<SbpPointMap, 3> pm;
    std::array<SbpFactor, 3> vf;
    for (int a = 0; a < n; ++a) {
        pm[static_cast<std::size_t>(a)] = sbp_point_map(axes[a], order);
        vf[static_cast<std::size_t>(a)] = sbp_factor(axes[a], order, false);
    }
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, n);
    const auto ys = stag::detail::slots_of(ydm, n);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (unsigned T = 0; T < (1u << n); ++T) {
        if (std::popcount(T) != ks) continue;
        const int stratum = stag::detail::stratum_index(T, n);
        const unsigned form_axes = host == Complex::Primal ? T : stag::complement(T, n);
        const Scalar sign = Scalar(stag::complement_sign(form_axes, n));
        const auto box = stag::detail::owned_cells(ydm, T);
        if (box.size() == 0) continue;
        // Pass 1: the tensor-grid points (S point along E, vertex along the
        // others) the owned rows read, keyed by their per-axis indices.
        std::map<std::array<int, 3>, std::size_t> key;
        std::vector<Real> xi;
        auto point_of = [&](const std::array<int, 3>& q) {
            auto [it, fresh] = key.emplace(q, key.size());
            if (fresh)
                for (int a = 0; a < n; ++a) {
                    const auto u = static_cast<std::size_t>(a);
                    if ((T >> a) & 1u) {
                        const auto& pts = pm[u].points;
                        const int c = static_cast<int>(pts.size());
                        xi.push_back(pts[static_cast<std::size_t>(((q[u] % c) + c) % c)].x);
                    } else
                        xi.push_back(axes[a].vertex(q[u]));
                }
            return it->second;
        };
        auto for_points = [&](const int* idx, auto&& fn) { // the joint points reading cell idx, with S weights
            std::array<std::vector<std::pair<int, Scalar>>, 3> lists;
            for (int a = 0; a < 3; ++a) {
                const auto u = static_cast<std::size_t>(a);
                if (a < n && ((T >> a) & 1u)) {
                    const int N = axes[a].N;
                    for (const auto& [p, w] : pm[u].reads[static_cast<std::size_t>(((idx[a] % N) + N) % N)]) {
                        // Periodic: unwrap the point next to idx (point j is the centre of edge j).
                        int pp = p;
                        if (axes[a].periodic) pp = idx[a] + ((p - idx[a]) % N + N + N / 2) % N - N / 2;
                        lists[u].emplace_back(pp, w);
                    }
                } else
                    lists[u] = {{a < n ? idx[a] : 0, Scalar(1)}};
            }
            for (const auto& e2 : lists[2])
                for (const auto& e1 : lists[1])
                    for (const auto& e0 : lists[0])
                        fn(std::array<int, 3>{e0.first, e1.first, e2.first}, e0.second * e1.second * e2.second);
        };
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int idx[3] = {ii, jj, kk};
                    for_points(idx, [&](const std::array<int, 3>& q, Scalar) { (void)point_of(q); });
                }
        std::vector<Real> L(xi.size());
        lame(std::span<const Real>(xi), std::span<Real>(L));
        // The weight at each point: the norm of every axis times the metric factor.
        auto weight = [&](const std::array<int, 3>& q) {
            const std::size_t p = key.at(q);
            Scalar w = sign;
            for (int a = 0; a < n; ++a) {
                const auto u = static_cast<std::size_t>(a);
                const Real l = L[p * static_cast<std::size_t>(n) + u];
                if ((T >> a) & 1u) {
                    const auto& pts = pm[u].points;
                    const int c = static_cast<int>(pts.size());
                    w *= pts[static_cast<std::size_t>(((q[u] % c) + c) % c)].hc / (axes[a].h * l);
                } else
                    w *= vf[u].w[static_cast<std::size_t>(q[u])] * l;
            }
            return w;
        };
        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
            for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                    const int idx[3] = {ii, jj, kk};
                    std::map<std::array<int, 3>, Scalar> row; // column offsets -> value
                    if (host == Complex::Dual) {
                        row[{0, 0, 0}] = 1 / weight({ii, jj, kk}); // sign / (prod Hn h L)
                    } else {
                        for_points(idx, [&](const std::array<int, 3>& q, Scalar sq) {
                            const Scalar wq = sq * weight(q);
                            // The edges the point reads along E (identity on the other axes).
                            std::array<std::vector<std::pair<int, Scalar>>, 3> lists;
                            for (int a = 0; a < 3; ++a) {
                                const auto u = static_cast<std::size_t>(a);
                                if (a < n && ((T >> a) & 1u)) {
                                    const auto& pts = pm[u].points;
                                    const int c = static_cast<int>(pts.size());
                                    const int pw = ((q[u] % c) + c) % c, shift = q[u] - pw; // unwrap periodic
                                    for (const auto& [e, w] : pts[static_cast<std::size_t>(pw)].edges)
                                        lists[u].emplace_back(e + shift - idx[a], w);
                                } else
                                    lists[u] = {{0, Scalar(1)}};
                            }
                            for (const auto& e2 : lists[2])
                                for (const auto& e1 : lists[1])
                                    for (const auto& e0 : lists[0])
                                        row[{e0.first, e1.first, e2.first}] += wq * e0.second * e1.second * e2.second;
                        });
                    }
                    for (const auto& [o, val] : row) {
                        if (val == 0) continue;
                        for (int c = 0; c < ncomp; ++c) {
                            ri.push_back(yl.index(ii, jj, kk, ys.s[stratum][c]));
                            ci.push_back(xl.index(ii + o[0], jj + o[1], kk + o[2], xs.s[stratum][c]));
                            v.push_back(val);
                        }
                    }
                }
    }
    Mat A = assemble_coo_local(ydm, xdm, ri, ci, v, MATAIJKOKKOS);
    op.matrix = std::shared_ptr<_p_Mat>(A, [](Mat m) { MatDestroy(&m); });
    return op;
}

HighOrderStar HighOrderStar::build(int n, Complex host, int k, int ncomp, int order, HighOrderVariant variant,
                                   const std::array<stag::AxisGrid, 3>& axes)
{
    if (order != 4 && order != 6) throw TypeError("high-order Hodge star: the order must be 4 or 6");
    ensure_kokkos(); // the tables are Kokkos views, possibly the first ones built
    const bool full = variant == HighOrderVariant::Full;
    const bool sbp = variant == HighOrderVariant::Sbp;
    const std::vector<Scalar> dec = deconvolution_weights(order);
    const std::vector<Scalar> con = convolution_weights(order);
    const int r = order / 2 - 1;
    HighOrderStar op;
    op.dim = n;
    op.ncomp = ncomp;
    op.scaled = !sbp;
    const int ks = host == Complex::Primal ? k : n - k;
    if (sbp && host == Complex::Dual && ks != 0)
        throw Error("high-order Hodge star: a dual-sourced SBP star is only built on primal vertices");
    for (unsigned T = 0; T < (1u << n); ++T) {
        if (std::popcount(T) != ks) continue;
        Row row;
        row.axes = T;
        row.stratum = stag::detail::stratum_index(T, n);
        const unsigned form_axes = host == Complex::Primal ? T : stag::complement(T, n);
        row.sign = Scalar(stag::complement_sign(form_axes, n));
        const unsigned src_axes = host == Complex::Primal ? T : stag::complement(T, n);
        if (sbp) {
            for (int a = 0; a < 3; ++a) {
                if (a < n) {
                    fill_sbp_axis(row, a, axes[a], order, (T >> a) & 1u, host == Complex::Dual);
                    continue;
                }
                row.radius[a] = 0;
                row.table[a] = Kokkos::View<Scalar**, Kokkos::LayoutRight, MemSpace>("declib::hodge_sbp_table", 1, 1);
                row.host[a] = Kokkos::create_mirror(row.table[a]);
                row.host[a](0, 0) = 1;
                Kokkos::deep_copy(row.table[a], row.host[a]);
            }
            op.rows.push_back(std::move(row));
            continue;
        }
        for (int a = 0; a < 3; ++a) {
            const bool along_src = a < n && ((src_axes >> a) & 1u);
            const bool active = a < n && (along_src || full);
            const AxisFamily f = a < n ? family(axes[a], (T >> a) & 1u) : AxisFamily{};
            const int ra = active ? r : 0;
            row.radius[a] = ra;
            row.table[a] =
                Kokkos::View<Scalar**, Kokkos::LayoutRight, MemSpace>("declib::hodge_ho_table", f.count, 2 * ra + 1);
            row.host[a] = Kokkos::create_mirror(row.table[a]);
            const std::vector<Scalar>& w = along_src ? dec : con;
            // Shifted layouts: symmetric closure blocks at the walls (the high
            // wall mirrors the low one), the uniform stencil in between.
            const ClosureTable ct = active && axes[a].shifted()
                                        ? closure_table(axes[a].layout, order, (T >> a) & 1u, along_src)
                                        : ClosureTable{};
            if (active && axes[a].shifted() && (ct.rows == 0 || ct.width != 2 * ra + 1))
                throw Error("high-order Hodge star: no wall closure table for this layout");
            for (int i = 0; i < f.count; ++i) {
                if (!active) {
                    row.host[a](i, 0) = 1;
                    continue;
                }
                if (ct.rows > 0 && (i < ct.rows || i >= f.count - ct.rows)) {
                    const bool low = i < ct.rows && i < f.count - ct.rows;
                    const int t = low ? i : f.count - 1 - i;
                    for (int o = -ra; o <= ra; ++o) row.host[a](i, o + ra) = ct.w[t * ct.width + (low ? o : -o) + ra];
                    continue;
                }
                if (ct.rows > 0) {
                    for (int o = -ra; o <= ra; ++o) row.host[a](i, o + ra) = w[static_cast<std::size_t>(o + ra)];
                    continue;
                }
                Scalar off_sum = 0;
                bool all = true;
                for (int o = -ra; o <= ra; ++o) {
                    if (o == 0) continue;
                    const int j = i + o;
                    const bool kept = f.periodic || (j >= 0 && j < f.count && f.regular(i) && f.regular(j));
                    const Scalar v = kept ? w[static_cast<std::size_t>(o + ra)] : 0;
                    all = all && kept;
                    row.host[a](i, o + ra) = v;
                    off_sum += v;
                }
                // Removed edges move their weight to the diagonal, so rows still sum to 1.
                row.host[a](i, ra) = all ? w[static_cast<std::size_t>(ra)] : 1 - off_sum;
            }
            Kokkos::deep_copy(row.table[a], row.host[a]);
        }
        op.rows.push_back(std::move(row));
    }
    return op;
}

void HighOrderStar::apply(const Form& x, Form& y) const
{
    if (matrix) {
        DECLIB_PETSC(MatMult(matrix.get(), x.global_vec(), y.global_vec()));
        return;
    }
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    DM xdm = x.space().dm();
    DM ydm = y.space().dm();
    DM mdm;
    DECLIB_PETSC(VecGetDM(num, &mdm));
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto sl = stag::detail::local_layout(mdm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    const auto ss = stag::detail::slots_of(mdm, dim);
    Vec yloc;
    DECLIB_PETSC(DMGetLocalVector(ydm, &yloc));
    ConstView xv, nv, dv;
    View yv;
    DECLIB_PETSC(VecGetKokkosView(x.local_vec(), &xv));
    DECLIB_PETSC(VecGetKokkosView(num, &nv));
    DECLIB_PETSC(VecGetKokkosView(den, &dv));
    DECLIB_PETSC(VecGetKokkosView(yloc, &yv));
    const int nc = ncomp;
    const PetscScalar* xp = xv.data();
    const PetscScalar* np_ = nv.data();
    const PetscScalar* dp = dv.data();
    PetscScalar* yp = yv.data();
    for (const auto& row : rows) {
        const auto box = stag::detail::owned_cells(ydm, row.axes);
        if (box.size() == 0) continue;
        struct Slots {
            int x[stag::detail::max_components];
            int y[stag::detail::max_components];
        } sl_xy{};
        for (int c = 0; c < nc; ++c) {
            sl_xy.x[c] = xs.s[row.stratum][c];
            sl_xy.y[c] = ys.s[row.stratum][c];
        }
        const int sslot = ss.s[row.stratum][0];
        const Scalar sign = row.sign;
        const bool scaled = this->scaled;
        const int r0 = row.radius[0], r1 = row.radius[1], r2 = row.radius[2];
        // Raw pointers into the tables: [index * (2 r + 1) + offset + r].
        const Scalar* t0 = row.table[0].data();
        const Scalar* t1 = row.table[1].data();
        const Scalar* t2 = row.table[2].data();
        const int w0 = 2 * r0 + 1, w1 = 2 * r1 + 1, w2n = 2 * r2 + 1;
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>> policy({box.lo[0], box.lo[1], box.lo[2]},
                                                                 {box.hi[0], box.hi[1], box.hi[2]});
        Kokkos::parallel_for(
            "declib::hodge_high_order", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                for (int c = 0; c < nc; ++c) {
                    Scalar acc = 0;
                    for (int o2 = -r2; o2 <= r2; ++o2) {
                        const Scalar w2 = t2[k * w2n + o2 + r2];
                        if (w2 == 0) continue;
                        for (int o1 = -r1; o1 <= r1; ++o1) {
                            const Scalar w21 = w2 * t1[j * w1 + o1 + r1];
                            if (w21 == 0) continue;
                            for (int o0 = -r0; o0 <= r0; ++o0) {
                                const Scalar w = w21 * t0[i * w0 + o0 + r0];
                                if (w == 0) continue;
                                const Scalar xv = xp[xl.index(i + o0, j + o1, k + o2, sl_xy.x[c])];
                                acc += scaled ? w * xv / dp[sl.index(i + o0, j + o1, k + o2, sslot)] : w * xv;
                            }
                        }
                    }
                    yp[yl.index(i, j, k, sl_xy.y[c])] = scaled ? sign * np_[sl.index(i, j, k, sslot)] * acc : sign * acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(x.local_vec(), &xv));
    DECLIB_PETSC(VecRestoreKokkosView(num, &nv));
    DECLIB_PETSC(VecRestoreKokkosView(den, &dv));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &yv));
    DECLIB_PETSC(DMLocalToGlobal(ydm, yloc, INSERT_VALUES, y.global_vec()));
    DECLIB_PETSC(DMRestoreLocalVector(ydm, &yloc));
}

bool HighOrderStar::lower(ir::NodeBuilder& b, const std::string& what) const
{
    if (matrix || b.dimension() != dim || b.inputs() != 1) return false;
    ir::Program& p = b.program();
    const int x = b.input(0);
    DM mdm = nullptr;
    DECLIB_PETSC(VecGetDM(num, &mdm));
    if (!mdm) return false;
    const int fnum = scaled ? p.add_coefficient(num, mdm, true, "target measures of " + what) : -1;
    const int fden = scaled ? p.add_coefficient(den, mdm, true, "source measures of " + what) : -1;
    DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMStagGetBoundaryTypes(b.field(x).dm, &bt[0], &bt[1], &bt[2]));
    unsigned axes_of[stag::detail::max_strata] = {};
    for (unsigned axes = 0; axes < (1u << dim); ++axes) axes_of[stag::detail::stratum_index(axes, dim)] = axes;
    static const char* axis_name = "xyz";
    for (const auto& row : rows) {
        const unsigned stratum = axes_of[row.stratum];
        // The tables of the per-axis factors; a missing axis contributes its single entry.
        int table[3] = {-1, -1, -1};
        Scalar fixed = 1;
        for (int a = 0; a < 3; ++a) {
            const auto& h = row.host[a];
            const int width = 2 * row.radius[a] + 1;
            if (a >= dim) {
                fixed *= h(0, row.radius[a]);
                continue;
            }
            std::vector<Scalar> v(h.extent(0) * static_cast<std::size_t>(width));
            for (std::size_t i = 0; i < h.extent(0); ++i)
                for (int o = 0; o < width; ++o) v[i * static_cast<std::size_t>(width) + static_cast<std::size_t>(o)] = h(i, o);
            table[a] = p.add_table(a, width, bt[a] == DM_BOUNDARY_PERIODIC, std::move(v),
                                   std::string("factor along ") + axis_name[a] + " of " + what);
        }
        for (int c = 0; c < ncomp; ++c) {
            // sum_o2 T2[o2] (sum_o1 T1[o1] (sum_o0 T0[o0] x(p+o) / den(p+o))): the terms that
            // reach beyond a wall have weight zero, and are guarded (the measures there may be zero).
            ir::Ref s2 = -1;
            for (int o2 = -row.radius[2]; o2 <= row.radius[2]; ++o2) {
                ir::Ref s1 = -1;
                for (int o1 = -row.radius[1]; o1 <= row.radius[1]; ++o1) {
                    ir::Ref s0 = -1;
                    for (int o0 = -row.radius[0]; o0 <= row.radius[0]; ++o0) {
                        const ir::Offset o{o0, o1, o2};
                        ir::Ref t = p.read(x, stratum, c, o);
                        if (fden >= 0) t = p.divide(t, p.read(fden, stratum, 0, o));
                        t = p.multiply(p.table(table[0], o0 + row.radius[0]), t);
                        if (o != ir::Offset{0, 0, 0}) t = p.guard(t, x, stratum, o);
                        s0 = s0 < 0 ? t : p.add(s0, t);
                    }
                    if (table[1] >= 0) s0 = p.multiply(p.table(table[1], o1 + row.radius[1]), s0);
                    s1 = s1 < 0 ? s0 : p.add(s1, s0);
                }
                if (table[2] >= 0) s1 = p.multiply(p.table(table[2], o2 + row.radius[2]), s1);
                s2 = s2 < 0 ? s1 : p.add(s2, s1);
            }
            ir::Ref y = p.multiply(p.constant(row.sign * fixed), s2);
            if (fnum >= 0) y = p.multiply(y, p.read(fnum, stratum, 0));
            b.assign(stratum, c, y);
        }
    }
    return true;
}

Mat HighOrderStar::assemble(DM xdm, DM ydm, MatType type) const
{
    if (matrix) {
        Mat out;
        DECLIB_PETSC(MatConvert(matrix.get(), type, MAT_INITIAL_MATRIX, &out));
        return out;
    }
    DM mdm;
    DECLIB_PETSC(VecGetDM(num, &mdm));
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto sl = stag::detail::local_layout(mdm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    const auto ss = stag::detail::slots_of(mdm, dim);
    const PetscScalar* nv = nullptr;
    const PetscScalar* dv = nullptr;
    DECLIB_PETSC(VecGetArrayRead(num, &nv));
    DECLIB_PETSC(VecGetArrayRead(den, &dv));
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& row : rows) {
        const auto b = stag::detail::owned_cells(ydm, row.axes);
        const int sslot = ss.s[row.stratum][0];
        const int* r = row.radius;
        for (int k = b.lo[2]; k < b.hi[2]; ++k)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i) {
                    const Scalar f = scaled ? row.sign * nv[sl.index(i, j, k, sslot)] : row.sign;
                    for (int o2 = -r[2]; o2 <= r[2]; ++o2)
                        for (int o1 = -r[1]; o1 <= r[1]; ++o1)
                            for (int o0 = -r[0]; o0 <= r[0]; ++o0) {
                                const Scalar w = row.host[2](k, o2 + r[2]) * row.host[1](j, o1 + r[1]) *
                                                 row.host[0](i, o0 + r[0]);
                                if (w == 0) continue;
                                const Scalar d = scaled ? dv[sl.index(i + o0, j + o1, k + o2, sslot)] : 1;
                                for (int c = 0; c < ncomp; ++c) {
                                    ri.push_back(yl.index(i, j, k, ys.s[row.stratum][c]));
                                    ci.push_back(xl.index(i + o0, j + o1, k + o2, xs.s[row.stratum][c]));
                                    v.push_back(f * w / d);
                                }
                            }
                }
    }
    DECLIB_PETSC(VecRestoreArrayRead(num, &nv));
    DECLIB_PETSC(VecRestoreArrayRead(den, &dv));
    return assemble_coo_local(ydm, xdm, ri, ci, v, type);
}

} // namespace declib::detail
