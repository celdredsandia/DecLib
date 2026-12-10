// Internal: the collocation Hodge star (HodgeScheme::Collocation) on
// structured grids: the mass matrix by quadrature at the staggered points
// and the one-dimensional deconvolutions of its cross pairing.
#pragma once

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "declib/operators/hodge_star.hpp"
#include "stag/stencil.hpp"

namespace declib::detail {

// Throws TypeError unless the collocation star of `order` can be built on
// `geometry` with the layout of `dm`: orders 4 and 6, a rectilinear or
// structured mapped geometry with reference-centre dual vertices, every
// axis periodic (bounded axes are not implemented yet) with at least
// `order` cells, and a topology stencil width that holds the deconvolution
// (order / 2 - 1).
void check_collocation(DM dm, const Geometry& geometry, int order, MetricStencil stencil, const Material* material);

// Assembled mass-form collocation star from primal k-forms (dofs in the
// layout of `xdm`) to the (n-k)-forms on the dual cells of the same primal
// strata (rows in the layout of `ydm`), with `ncomp` fiber components:
//
//   (star a)_i = s_i sum_j M_ij a_j ,   M = G^T H T G ,
//
// where, for cells spanning the axes A, G = prod_{a in A} D_a / h_a turns
// cell integrals into the values of the component A at the points of the
// cells (the deconvolution D of collocation_tables.hpp along each axis the
// cell spans), H = prod_a h_a is the quadrature weight of a point and T is
// the point stencil of kappa_AB = sqrt(g) det(g^{-1}[A, B]) (with a scalar
// material inside), read at points through grid_jacobian():
//
//   T_AA = kappa_AA at the component's own points,
//   T_AB = (kappa_AB(x_A) I + I kappa_AB(x_B)) / 2   (MetricStencil::Averaged),
//
// with I the midpoint interpolation along the two axes in which A and B
// differ. On rectilinear geometries and orthogonal maps T is diagonal and M
// is the Sbp high-order star. s_i = complement_sign of the cell axes (the
// sign of the diagonal star); with `row_signs` false the result is the
// symmetric matrix M.
//
// Rows are those this rank owns and columns are global indices, so the
// stencil may reach beyond the ghost layers. Collective. Throws TypeError
// as check_collocation(), and when M of the Averaged stencil on a map that
// is not orthogonal fails the positivity check of the metric-averaged star.
Mat collocation_star(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                     const Material* material, MatType type, bool row_signs = true);

// The deconvolution D_a along `axis` on forms stored on the primal
// ks-cells: (D v)(c) = sum_o D[o] v(c + o e_a) on every stratum and
// component, between any two layouts with dofs on those strata. Symmetric
// on a periodic axis.
StencilOp collocation_deconvolution(int n, int ks, int ncomp, int axis, int order);

// The cross pairing of the collocation star, assembled: the tensor product
// over all axes of the deconvolution D on forms stored on the primal
// ks-cells, rows in the layout of `rdm` and columns of `cdm` (global
// indices). On periodic axes D^T = D, so it is P and P^T at once.
// Collective. Throws TypeError as check_collocation().
Mat collocation_pairing(DM rdm, DM cdm, const Geometry& geometry, int ks, int ncomp, int order, MatType type);

} // namespace declib::detail
