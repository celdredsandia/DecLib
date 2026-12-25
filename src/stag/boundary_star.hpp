// Internal: the Galerkin, discrete geometric and metric-averaged Hodge stars
// of the boundary on structured grids.
#pragma once

#include <petscmat.h>

#include "declib/forms/form_space.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/operators/hodge_star.hpp"

namespace declib::detail {

// One face of a box: the low or high end of an axis.
struct BoundaryFace {
    int axis = 0;
    bool high = false;
};

// True when the boundary star of the scheme on primal boundary kc-cells
// (boundary degree kc, boundary dimension n - 1) is the diagonal ratio of
// measures |sigma'| / |sigma|: the Diagonal scheme, the top degree of the
// boundary (kc = n - 1) except for the MGD Galerkin stars (orders 4 and 6)
// above one dimension, and boundary 0-forms for the discrete geometric and
// metric-averaged schemes (their degree-0 stars are diagonal).
[[nodiscard]] bool boundary_star_is_diagonal(const HodgeOptions& options, int n, int kc);

// The symmetric positive definite boundary mass matrix M of a non-diagonal
// scheme on the primal-hosted boundary space `space` (rows and columns in
// the layout of its values), the sum over the boundary faces F of the
// codimension-1 star of the face as an (n-1)-dimensional grid of its own:
//
//   Galerkin: the Whitney (Q1 nodal or edge) mass matrices of the face cells
//     with the surface metric g_F = J_F^T J_F (J_F the tangential columns of
//     the Jacobian), Gauss quadrature;
//   discrete geometric (boundary 1-forms in 3D): per face cell the matrix
//     sum_r |tau_r| w_i(tau_r) . w_j(tau_r) of the 2D construction, with a_i
//     the edge chords and b_i = nu x (c - m_i) (nu the unit normal of the
//     chord quadrilateral, c the image of the reference centre, m_i the
//     chord midpoint), oriented to agree with a_i;
//   metric-averaged (boundary 1-forms in 3D): the 2D formula with the
//     surface metric, |sigma'_F| / |sigma| sqrt(g_pp g_qq / g) on the
//     diagonal per face piece and kappa_pq / 4 = -g_pq / (4 sqrt(g)) per face
//     cell between its edges along p and along q.
//
//   Galerkin of order 4 and 6: the same with the mimetic Galerkin difference
//     basis of degree order - 1 on the primal nodes of the face (shifted
//     inward next to the face's edges), also for faces (kc = n - 1), where
//     the functions overlap.
//
// `mgd_degree` > 0 forces the MGD basis of that degree for the Galerkin
// scheme (tests compare degree 1 with the Whitney matrices).
// With `only`, the matrix of that face alone (zero rows elsewhere).
// Throws TypeError for a geometry without a structured reference grid.
// Collective on the communicator of the space.
[[nodiscard]] Mat boundary_mass(const FormSpace& space, const HodgeOptions& options, MatType type,
                                int mgd_degree = 0, const BoundaryFace* only = nullptr);

// Adds M_F R_F(star_F^{-1} omega) to `load`, a vector of the primal-hosted
// boundary space `space` of j-forms: M_F the matrix of `options` on the face
// (diagonal: |sigma'_F| / |sigma|), R_F the de Rham map of the face, omega the
// Cartesian components of an (n-1-j)-form, F oriented by the outward normal.
// Collective.
void add_natural_load(const FormSpace& space, const HodgeOptions& options, const BoundaryFace& face,
                      const FormFunction& omega, Quadrature quad, Vec load);

} // namespace declib::detail
