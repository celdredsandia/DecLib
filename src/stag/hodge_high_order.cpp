// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/hodge_high_order.hpp"

#include "stag/hodge_closure_tables.hpp"

#include <bit>

#include "declib/core/error.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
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

} // namespace

HighOrderStar HighOrderStar::build(int n, Complex host, int k, int ncomp, int order, bool full,
                                   const std::array<stag::AxisGrid, 3>& axes)
{
    if (order != 4 && order != 6) throw TypeError("high-order Hodge star: the order must be 4 or 6");
    ensure_kokkos(); // the tables are Kokkos views, possibly the first ones built
    const std::vector<Scalar> dec = deconvolution_weights(order);
    const std::vector<Scalar> con = convolution_weights(order);
    const int r = order / 2 - 1;
    HighOrderStar op;
    op.dim = n;
    op.ncomp = ncomp;
    const int ks = host == Complex::Primal ? k : n - k;
    for (unsigned T = 0; T < (1u << n); ++T) {
        if (std::popcount(T) != ks) continue;
        Row row;
        row.axes = T;
        row.stratum = stag::detail::stratum_index(T, n);
        const unsigned form_axes = host == Complex::Primal ? T : stag::complement(T, n);
        row.sign = Scalar(stag::complement_sign(form_axes, n));
        const unsigned src_axes = host == Complex::Primal ? T : stag::complement(T, n);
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
                                acc += w * xp[xl.index(i + o0, j + o1, k + o2, sl_xy.x[c])] /
                                       dp[sl.index(i + o0, j + o1, k + o2, sslot)];
                            }
                        }
                    }
                    yp[yl.index(i, j, k, sl_xy.y[c])] = sign * np_[sl.index(i, j, k, sslot)] * acc;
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

Mat HighOrderStar::assemble(DM xdm, DM ydm, MatType type) const
{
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
                    const Scalar f = row.sign * nv[sl.index(i, j, k, sslot)];
                    for (int o2 = -r[2]; o2 <= r[2]; ++o2)
                        for (int o1 = -r[1]; o1 <= r[1]; ++o1)
                            for (int o0 = -r[0]; o0 <= r[0]; ++o0) {
                                const Scalar w = row.host[2](k, o2 + r[2]) * row.host[1](j, o1 + r[1]) *
                                                 row.host[0](i, o0 + r[0]);
                                if (w == 0) continue;
                                const Scalar d = dv[sl.index(i + o0, j + o1, k + o2, sslot)];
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
