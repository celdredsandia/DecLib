#include "stag/stencil.hpp"

#include <algorithm>
#include <bit>

#include "declib/stag/detail/layout.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

namespace {

PetscInt global_local_size(DM dm)
{
    Vec g;
    PetscInt n;
    DECLIB_PETSC(DMGetGlobalVector(dm, &g));
    DECLIB_PETSC(VecGetLocalSize(g, &n));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &g));
    return n;
}

} // namespace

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
