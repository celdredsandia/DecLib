// Internal: the discrete geometric Hodge star (Codecasa, Specogna and
// Trevisan) on structured grids.
#pragma once

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "stag/galerkin.hpp"

namespace declib::detail {

// Assembled discrete geometric star from k-forms hosted on `source` (dofs
// in the layout of `xdm`) to the (n-k)-forms of the opposite complex on the
// same primal strata (rows in the layout of `ydm`), with `ncomp` fiber
// components:
//
//   (star a)_i = s_i sum_j M_ij a_j ,   M = sum_v P_v^T M_v P_v ,
//
// with s_i the sign of the diagonal star on source cell i (as for
// galerkin_star()) and M_v the matrix of one source n-cell v (a primal
// n-cell, or the dual n-cell around a primal vertex, cut at the walls):
//
//   (M_v)_ij = sum_r |tau_r| w_i(tau_r) . K_r w_j(tau_r) ,
//   w_i(tau_r) = delta_ir b_r / t_r + (I - b_r a_r^T / t_r) b_i / V ,
//
// where a_i is the vector that measures a uniform field on source cell i
// (the chord of an edge, the vector area of an (n-1)-cell), b_i the vector
// of the part of its partner cell inside v (vector area or chord, oriented
// to agree with a_i), t_r = a_r . b_r, |tau_r| = t_r / n the region of dof
// r and V = sum_r |tau_r|; K_r is the material averaged over the region
// (identity when null). Degrees 0 and n are diagonal (measure ratios).
//
// The partner pieces are those of the geometry's dual complex, moved by
// amounts that cancel between neighbouring cells (the edge points to chord
// midpoints, and face-local corrections of the corners of the partner
// pieces), so that sum_i b_i a_i^T = V I holds on every cell where that is
// possible: the star is then symmetric positive definite and exact for
// uniform fields. See the user guide (discrete geometric star) for the
// conditions.
//
// With `row_signs` false the result is M itself (symmetric positive
// definite); the star is D M with D = galerkin_row_signs().
//
// Collective on the DM's communicator. Throws TypeError for a geometry
// without a structured reference grid.
Mat discrete_geometric_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q,
                            const Material* material, GalerkinProxy proxy, MatType type, bool row_signs = true);

} // namespace declib::detail
