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
    // Optional pointwise factor on destination cells: a ghosted local vector
    // (not owned) on a DM with one dof on the destination strata.
    Vec scale = nullptr;

    // Compute owned entries of the local vector `yloc` from the ghosted local `xloc`.
    void apply_local(DM xdm, Vec xloc, DM ydm, Vec yloc) const;

    // The same values written to the owned part of the global vector `yglob`.
    void apply_owned(DM xdm, Vec xloc, DM ydm, Vec yglob) const;

    // Compute every ghosted entry of `yloc` whose stencil stays inside the
    // ghosted box of `xloc`, and zero the others (unscaled stencils only).
    void apply_ghosted(DM xdm, Vec xloc, DM ydm, Vec yloc) const;

    // The transpose of apply_ghosted(): adds S^T y to the local `xloc` from every ghosted entry of `yloc` whose
    // stencil stays inside the ghosted box of `xloc` (unscaled stencils only).
    void apply_ghosted_transpose(DM ydm, Vec yloc, DM xdm, Vec xloc) const;

    // y = S x on global forms.
    void apply(const Form& x, Form& y) const;

    // The data part of S^T y: adds coef * y(dst) to every source cell of
    // the local vector `xloc` that lies outside the domain (natural data
    // beyond a non-periodic boundary), for the destination cells this rank
    // owns. Unscaled stencils only; reads y's owned values from `yloc`.
    void transpose_outside(DM xdm, Vec xloc, DM ydm, Vec yloc) const;

    // Assembled matrix with rows in the layout of `ydm` and columns of `xdm`.
    Mat assemble(DM xdm, DM ydm, MatType type) const;

    // apply_local() (`owned` false) or apply_owned().
    void apply_cells(DM xdm, Vec xloc, DM ydm, Vec y, bool owned) const;
};

// Assemble COO entries given in the local numbering of `ydm` (rows) and
// `xdm` (columns). Entries whose indices map outside the global layout
// (ghosts beyond a non-periodic boundary) are dropped; duplicates are summed.
Mat assemble_coo_local(DM ydm, DM xdm, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                       std::vector<PetscScalar>& v, MatType type);

// Assemble COO entries given as global indices (rows owned by this rank);
// duplicates are summed.
Mat assemble_coo_global(DM ydm, DM xdm, std::vector<PetscInt>& ri, std::vector<PetscInt>& ci,
                        std::vector<PetscScalar>& v, MatType type);

// d on k-cochains hosted on `host`, with `ncomp` fiber components.
StencilOp exterior_derivative_stencil(int n, Complex host, int k, int ncomp);

// Signs of the diagonal Hodge star on k-forms hosted on `host` (scale fields
// are attached by the caller).
StencilOp hodge_stencil(int n, Complex host, int k, int ncomp);

} // namespace declib::detail
