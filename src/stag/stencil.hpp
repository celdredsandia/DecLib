// Internal: structured stencil operators (exterior derivatives, diagonal
// Hodge stars) applied with Kokkos kernels or assembled into PETSc matrices.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"

namespace declib::detail {

// y(cell) += coef * x(src stratum, cell + off), per fiber component.
struct StencilTerm {
    int src = 0;          // stratum index of the source cell
    int off[3] = {0, 0, 0};
    Scalar coef = 0;
};

// All terms producing values on one destination stratum.
struct StencilRow {
    unsigned dst_axes = 0;
    int dst = 0; // stratum index
    std::vector<StencilTerm> terms;
};

struct StencilOp {
    int dim = 0;
    int ncomp = 1;
    std::vector<StencilRow> rows;
    // Optional pointwise factor num/den on destination cells. Both are ghosted
    // local vectors (not owned) on DMs with one dof on the destination strata.
    Vec scale_num = nullptr;
    Vec scale_den = nullptr;

    // Compute owned entries of the local vector `yloc` from the ghosted local `xloc`.
    void apply_local(DM xdm, Vec xloc, DM ydm, Vec yloc) const;

    // Compute every ghosted entry of `yloc` whose stencil stays inside the
    // ghosted box of `xloc`, and zero the others (unscaled stencils only).
    void apply_ghosted(DM xdm, Vec xloc, DM ydm, Vec yloc) const;

    // y = S x on global forms.
    void apply(const Form& x, Form& y) const;

    // Assembled matrix with rows in the layout of `ydm` and columns of `xdm`.
    Mat assemble(DM xdm, DM ydm, MatType type) const;
};

// Assemble COO entries given in the local numbering of `ydm` (rows) and
// `xdm` (columns). Entries whose indices map outside the global layout
// (ghosts beyond a non-periodic boundary) are dropped; duplicates are summed.
Mat assemble_coo_local(DM ydm, DM xdm, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                       std::vector<PetscScalar>& v, MatType type);

// d on k-cochains hosted on `host`, with `ncomp` fiber components.
StencilOp exterior_derivative_stencil(int n, Complex host, int k, int ncomp);

// Signs of the diagonal Hodge star on k-forms hosted on `host` (scale fields
// are attached by the caller).
StencilOp hodge_stencil(int n, Complex host, int k, int ncomp);

// The high-order Hodge star of `order` 4 or 6 on k-forms hosted on `host`
// with uniform index spacing: the signs of hodge_stencil() times the tensor
// product of the one-dimensional cell-average-to-point deconvolutions along
// the axes of the source cells and, if `full`, of the point-to-cell-average
// convolutions along the axes of the target cells (scale fields are attached
// by the caller).
StencilOp high_order_hodge_stencil(int n, Complex host, int k, int ncomp, int order, bool full);

} // namespace declib::detail
