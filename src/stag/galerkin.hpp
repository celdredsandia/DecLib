// Internal: the Galerkin Hodge star (Whitney mass matrices) on structured grids.
#pragma once

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"

namespace declib::detail {

// The proxy a diagonal tensor material acts on, for the Galerkin star of
// forms of one orientation and degree (see galerkin_star()).
enum class GalerkinProxy { None, OneForm, Flux };

// Assembled Galerkin star from k-forms hosted on `source` (dofs in the
// layout of `xdm`) to the (n-k)-forms of the opposite complex on the same
// primal strata (rows in the layout of `ydm`), with `ncomp` fiber
// components:
//
//   (star a)_i = s_i sum_j (W_i, w W_j)_{L^2} a_j ,
//
// where W_j are the lowest-order tensor-product Whitney k-forms of the
// source complex (on the primal n-cells, or on the dual n-cells, which are
// the images of the reference dual boxes cut at the walls), pulled back by
// the map of the geometry, s_i = complement_sign of the source cell axes
// (the sign of the diagonal star), and w the material (1 when null): a
// scalar, or a diagonal tensor acting on the physical proxy `proxy` of the
// source forms. In a dual cell cut at a wall the Whitney functions of the
// extended boundary cells are merged into those of the inner dofs (constant
// extension to the wall), so the star never reads boundary data and stays
// exact for constants. `q` Gauss points per axis on every piece of a cell
// between primal planes.
//
// Collective on the DM's communicator. Throws TypeError for a geometry
// without a structured reference grid.
//
// With `row_signs` false the rows are not multiplied by s_i: the result is
// the symmetric positive definite mass matrix M itself, and the star is
// D M with D = galerkin_row_signs().
Mat galerkin_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q,
                  const Material* material, GalerkinProxy proxy, MatType type, bool row_signs = true);

// The row signs s_i of galerkin_star() from `source` k-forms, as the global
// vector `y` of `ydm` (the layout of the range): complement_sign of the axes
// of the source cell paired with each row.
void galerkin_row_signs(DM ydm, Complex source, int k, int ncomp, Vec y);

// The default number of Gauss points per axis for the Galerkin star on
// `geometry`: 2 on rectilinear geometries (exact), p + 2 for CG coordinates
// of degree p, 5 for an analytic map.
int galerkin_default_points(const Geometry& geometry);

} // namespace declib::detail
