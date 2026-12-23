// petscvec_kokkos.hpp must precede every other PETSc header.
#include <petscvec_kokkos.hpp>

#include "stag/stencil.hpp"

#include <algorithm>
#include <bit>
#include <type_traits>

#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

namespace {

constexpr int max_terms = 6;

// Device copy of one StencilRow with slots resolved.
struct RowData {
    int nterms = 0;
    int off[max_terms][3] = {};
    Scalar coef[max_terms] = {};
    int xslot[max_terms][stag::detail::max_components] = {};
    int yslot[stag::detail::max_components] = {};
    int sslot = -1;
};

RowData row_data(const StencilRow& row, int ncomp, const stag::detail::Slots& xs, const stag::detail::Slots& ys,
                 const stag::detail::Slots* ss)
{
    RowData r;
    if (row.terms.size() > static_cast<std::size_t>(max_terms)) throw Error("stencil has too many terms");
    r.nterms = static_cast<int>(row.terms.size());
    for (int t = 0; t < r.nterms; ++t) {
        for (int a = 0; a < 3; ++a) r.off[t][a] = row.terms[t].off[a];
        r.coef[t] = row.terms[t].coef;
        for (int c = 0; c < ncomp; ++c) r.xslot[t][c] = xs.s[row.terms[t].src][c];
    }
    for (int c = 0; c < ncomp; ++c) r.yslot[c] = ys.s[row.dst][c];
    if (ss) r.sslot = ss->s[row.dst][0];
    return r;
}

PetscInt global_local_size(DM dm)
{
    Vec g;
    PetscInt n;
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(VecGetLocalSize(g, &n));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
    return n;
}

// On host backends one parallel iteration is a grid row along the first
// axis and the terms are applied in passes over the row: loops with constant
// strides, which the compiler vectorizes. Device backends take one iteration
// per cell.
constexpr bool row_loops = std::is_same_v<ExecSpace, Kokkos::DefaultHostExecutionSpace>;

} // namespace

void StencilOp::apply_ghosted(DM xdm, Vec xloc, DM ydm, Vec yloc) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    if (scale) throw Error("StencilOp::apply_ghosted: scaled stencils are not supported");
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    ConstView x;
    View y;
    DECLIB_PETSC(VecGetKokkosView(xloc, &x));
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    const int nc = ncomp;
    for (const auto& row : rows) {
        const RowData r = row_data(row, nc, xs, ys, nullptr);
        if (row_loops) {
            // The cells of a row whose stencil stays inside the ghosted box
            // of x are one range of the first axis, the same for every row,
            // and a row has them only if its other two indices stay inside.
            int ilo = yl.g0[0], ihi = yl.g0[0] + yl.gn[0];
            for (int t = 0; t < r.nterms; ++t) {
                ilo = std::max(ilo, xl.g0[0] - r.off[t][0]);
                ihi = std::min(ihi, xl.g0[0] + xl.gn[0] - r.off[t][0]);
            }
            const int nin = ihi > ilo ? ihi - ilo : 0;
            const int g0 = yl.g0[0], g1 = yl.g0[1], g2 = yl.g0[2], n0 = yl.gn[0], n1 = yl.gn[1];
            Kokkos::parallel_for(
                "declib::stencil_ghosted", Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int>>(0, n1 * yl.gn[2]),
                KOKKOS_LAMBDA(int jk) {
                    const int j = g1 + jk % n1, k = g2 + jk / n1;
                    bool inside = nin > 0;
                    for (int t = 0; t < r.nterms && inside; ++t) {
                        const int q1 = j + r.off[t][1], q2 = k + r.off[t][2];
                        inside = q1 >= xl.g0[1] && q1 < xl.g0[1] + xl.gn[1] && q2 >= xl.g0[2] &&
                                 q2 < xl.g0[2] + xl.gn[2];
                    }
                    const int ystride = yl.epe, xstride = xl.epe;
                    for (int c = 0; c < nc; ++c) {
                        PetscScalar* PETSC_RESTRICT yr = y.data() + yl.index(g0, j, k, r.yslot[c]);
                        for (int i = 0; i < n0; ++i) yr[i * ystride] = 0;
                        if (!inside) continue;
                        yr += (ilo - g0) * ystride;
                        for (int t = 0; t < r.nterms; ++t) {
                            const PetscScalar* PETSC_RESTRICT xr =
                                x.data() + xl.index(ilo + r.off[t][0], j + r.off[t][1], k + r.off[t][2], r.xslot[t][c]);
                            const Scalar a = r.coef[t];
                            for (int i = 0; i < nin; ++i) yr[i * ystride] += a * xr[i * xstride];
                        }
                    }
                });
            continue;
        }
        // Ghost cells have negative indices: the default index type is unsigned.
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>, Kokkos::IndexType<int>> policy(
            {yl.g0[0], yl.g0[1], yl.g0[2]}, {yl.g0[0] + yl.gn[0], yl.g0[1] + yl.gn[1], yl.g0[2] + yl.gn[2]});
        Kokkos::parallel_for(
            "declib::stencil_ghosted", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                bool inside = true;
                for (int t = 0; t < r.nterms && inside; ++t) {
                    const int q[3] = {i + r.off[t][0], j + r.off[t][1], k + r.off[t][2]};
                    for (int a = 0; a < 3; ++a)
                        if (q[a] < xl.g0[a] || q[a] >= xl.g0[a] + xl.gn[a]) inside = false;
                }
                for (int c = 0; c < nc; ++c) {
                    Scalar acc = 0;
                    if (inside)
                        for (int t = 0; t < r.nterms; ++t)
                            acc += r.coef[t] *
                                   x(xl.index(i + r.off[t][0], j + r.off[t][1], k + r.off[t][2], r.xslot[t][c]));
                    y(yl.index(i, j, k, r.yslot[c])) = acc;
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &x));
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
}

void StencilOp::apply_ghosted_transpose(DM ydm, Vec yloc, DM xdm, Vec xloc) const
{
    using ConstView = Kokkos::View<const PetscScalar*, MemSpace>;
    using View = Kokkos::View<PetscScalar*, MemSpace>;
    if (scale) throw Error("StencilOp::apply_ghosted_transpose: scaled stencils are not supported");
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    ConstView y;
    View x;
    DECLIB_PETSC(VecGetKokkosView(yloc, &y));
    DECLIB_PETSC(VecGetKokkosView(xloc, &x));
    const int nc = ncomp;
    for (const auto& row : rows) {
        const RowData r = row_data(row, nc, xs, ys, nullptr);
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>, Kokkos::IndexType<int>> policy(
            {yl.g0[0], yl.g0[1], yl.g0[2]}, {yl.g0[0] + yl.gn[0], yl.g0[1] + yl.gn[1], yl.g0[2] + yl.gn[2]});
        Kokkos::parallel_for(
            "declib::stencil_ghosted_transpose", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                for (int t = 0; t < r.nterms; ++t) {
                    const int q[3] = {i + r.off[t][0], j + r.off[t][1], k + r.off[t][2]};
                    for (int a = 0; a < 3; ++a)
                        if (q[a] < xl.g0[a] || q[a] >= xl.g0[a] + xl.gn[a]) return;
                }
                for (int c = 0; c < nc; ++c) {
                    const Scalar v = y(yl.index(i, j, k, r.yslot[c]));
                    if (v == Scalar(0)) continue;
                    for (int t = 0; t < r.nterms; ++t)
                        Kokkos::atomic_add(
                            &x(xl.index(i + r.off[t][0], j + r.off[t][1], k + r.off[t][2], r.xslot[t][c])),
                            r.coef[t] * v);
                }
            });
    }
    Kokkos::fence();
    DECLIB_PETSC(VecRestoreKokkosView(yloc, &y));
    DECLIB_PETSC(VecRestoreKokkosView(xloc, &x));
}

Mat StencilOp::assemble(DM xdm, DM ydm, MatType type) const
{
    if (scale) throw Error("StencilOp::assemble: scaled stencils are not supported");
    const auto xl = stag::detail::local_layout(xdm);
    const auto yl = stag::detail::local_layout(ydm);
    const auto xs = stag::detail::slots_of(xdm, dim);
    const auto ys = stag::detail::slots_of(ydm, dim);
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
    for (const auto& row : rows) {
        const auto b = stag::detail::owned_cells(ydm, row.dst_axes);
        for (int k = b.lo[2]; k < b.hi[2]; ++k)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i)
                    for (int c = 0; c < ncomp; ++c)
                        for (const auto& t : row.terms) {
                            ri.push_back(yl.index(i, j, k, ys.s[row.dst][c]));
                            ci.push_back(xl.index(i + t.off[0], j + t.off[1], k + t.off[2], xs.s[t.src][c]));
                            v.push_back(t.coef);
                        }
    }
    return assemble_coo_local(ydm, xdm, ri, ci, v, type);
}

Mat assemble_coo_local(DM ydm, DM xdm, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                       std::vector<PetscScalar>& v, MatType type)
{
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
    ISLocalToGlobalMapping rmap, cmap;
    DECLIB_PETSC(DMGetLocalToGlobalMapping(ydm, &rmap));
    DECLIB_PETSC(DMGetLocalToGlobalMapping(xdm, &cmap));
    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, global_local_size(ydm), global_local_size(xdm), PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetLocalToGlobalMapping(A, rmap, cmap));
    DECLIB_PETSC(MatSetPreallocationCOOLocal(A, static_cast<PetscCount>(v.size()), ri.data(), ci.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, v.data(), INSERT_VALUES));
    return A;
}

Mat assemble_coo_global(DM ydm, DM xdm, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                        std::vector<PetscScalar>& v, MatType type)
{
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
    Mat A;
    DECLIB_PETSC(MatCreate(comm, &A));
    DECLIB_PETSC(MatSetSizes(A, global_local_size(ydm), global_local_size(xdm), PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(v.size()), ri.data(), ci.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, v.data(), INSERT_VALUES));
    return A;
}

StencilOp exterior_derivative_stencil(int n, Complex host, int k, int ncomp)
{
    if (k < 0 || k >= n) throw TypeError("exterior derivative needs 0 <= k < n");
    StencilOp op;
    op.dim = n;
    op.ncomp = ncomp;
    for (unsigned axes = 0; axes < (1u << n); ++axes) {
        StencilRow row;
        row.dst_axes = axes;
        row.dst = stag::detail::stratum_index(axes, n);
        if (host == Complex::Primal) {
            // Range: primal (k+1)-cells T; d w(T) = sum_m (-1)^m [w(T - b_m at +e_b) - w(T - b_m)].
            if (std::popcount(axes) != k + 1) continue;
            for (int b = 0; b < n; ++b) {
                if (!((axes >> b) & 1u)) continue;
                const int s = stag::boundary_sign(axes, b);
                const int src = stag::detail::stratum_index(axes & ~(1u << b), n);
                StencilTerm hi{src, {0, 0, 0}, Scalar(s)};
                hi.off[b] = 1;
                row.terms.push_back(hi);
                row.terms.push_back(StencilTerm{src, {0, 0, 0}, Scalar(-s)});
            }
        } else {
            // Range: dual (k+1)-cells crossing primal (n-k-1)-cells A, spanning B = A^c.
            if (std::popcount(axes) != n - k - 1) continue;
            const unsigned dual_axes = stag::complement(axes, n);
            for (int b = 0; b < n; ++b) {
                if (!((dual_axes >> b) & 1u)) continue;
                const int s = stag::boundary_sign(dual_axes, b);
                const int src = stag::detail::stratum_index(axes | (1u << b), n);
                row.terms.push_back(StencilTerm{src, {0, 0, 0}, Scalar(s)});
                StencilTerm lo{src, {0, 0, 0}, Scalar(-s)};
                lo.off[b] = -1;
                row.terms.push_back(lo);
            }
        }
        op.rows.push_back(std::move(row));
    }
    return op;
}

StencilOp hodge_stencil(int n, Complex host, int k, int ncomp)
{
    StencilOp op;
    op.dim = n;
    op.ncomp = ncomp;
    const int ks = host == Complex::Primal ? k : n - k;
    for (unsigned axes = 0; axes < (1u << n); ++axes) {
        if (std::popcount(axes) != ks) continue;
        const unsigned form_axes = host == Complex::Primal ? axes : stag::complement(axes, n);
        StencilRow row;
        row.dst_axes = axes;
        row.dst = stag::detail::stratum_index(axes, n);
        row.terms.push_back(
            StencilTerm{row.dst, {0, 0, 0}, Scalar(stag::complement_sign(form_axes, n))});
        op.rows.push_back(std::move(row));
    }
    return op;
}

} // namespace declib::detail
