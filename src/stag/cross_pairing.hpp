// Internal: the cross pairing of the primal and dual MGD bases on structured grids.
#pragma once

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "stag/galerkin.hpp"

namespace declib::detail {

// The cross pairing of the mimetic Galerkin difference bases of degree `p`
// (stag::detail::AxisBasis) between primal k-forms and dual (n-k)-forms,
//
//   C_ij = int W~_i ^ W_j ,
//
// W_j the primal k-basis function of primal k-cell j and W~_i the dual
// (n-k)-basis function of the dual cell crossing primal k-cell i, with the
// orientation of the pairing, so that C is the identity for biorthogonal
// bases. It is metric free: on the reference grid it is block diagonal over
// the strata A of primal k-cells, and each block is the tensor product over
// the axes of the 1D cross matrices int phi~_t e_j (axes in A) and
// int e~_s phi_j (axes not in A), integrated exactly on the common
// refinement of the two node sets with p + 1 Gauss points per piece.
//
// On a bounded axis the dual nodal functions of the wall nodes are not dofs:
// they multiply the natural boundary data in the extended boundary cells of
// a dual form (edge and corner wall nodes extrapolated as in galerkin_star()).
//
// Two layouts, with `ncomp` fiber components (componentwise):
//
// - transpose false: rows i (the dual functions, dofs only) in the layout of
//   `rdm` at the primal k-cell they cross, columns j in the layout of `cdm`
//   (primal k-form dofs, or any layout on the same primal strata). The wall
//   functions are not rows.
// - transpose true: C^T, rows j (the primal functions) in the layout of
//   `rdm`, columns i (dual (n-k)-form dofs) in `cdm`; the columns of the wall
//   functions go to `boundary` (indices into the ghosted local vector of
//   `cdm`, held by the rank whose ghost layer has the boundary cell).
//
// Rows are owned by this rank, columns global (COO), so rows may reach
// p + 1 cells beyond the ghost layers. Collective. Throws TypeError for a
// geometry without a structured reference grid or an axis with fewer than
// p + 1 cells.
Mat cross_pairing(DM rdm, DM cdm, const Geometry& geometry, int k, int ncomp, int p, bool transpose, MatType type,
                  GalerkinBoundary* boundary = nullptr);

} // namespace declib::detail
