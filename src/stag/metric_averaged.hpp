// Internal: the metric-averaged Hodge star (after Toy and Nair) on
// structured grids.
#pragma once

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "stag/galerkin.hpp"

namespace declib::detail {

// Assembled metric-averaged star from k-forms hosted on `source` (dofs in
// the layout of `xdm`) to the (n-k)-forms of the opposite complex on the
// same primal strata (rows in the layout of `ydm`), with `ncomp` fiber
// components: (star a)_i = s_i sum_j M_ij a_j, with s_i the sign of the
// diagonal star on source cell i (as for galerkin_star()) and
//
//   M_aa = |a*| / |a| * kappa_AA(x_a) sqrt(G_A / G_{A^c})(x_a) ,
//   M_ab = sum_U w_a w_b |U| kappa_AB(x_U) / (|a| |b|) ,
//
// where a spans the axes A, |.| are measures (physical on the diagonal,
// reference boxes off it), kappa_AB = sqrt(g) det(g^{-1}[A, B]) the k-th
// compound of the inverse metric times the volume element (with the
// material inside), G_A the Gram determinant of the columns A of the
// Jacobian, and x_a the centre of the reference box of the pair. The
// cross terms couple a with the source cells b spanning A - p + q
// (p in A, q not in A) that share a source (k+1)-cell U spanning A + q:
// |U| is the reference box of U and its complementary cell, x_U its
// centre, and w = 1/2 (or 1 when the other face of U is an extended
// boundary cell). Degrees 0 and n are diagonal. On orthogonal grids M is
// the diagonal star (point-evaluated material).
//
// With `row_signs` false the result is M itself (symmetric). Throws
// TypeError for a geometry without a structured reference grid, and when M
// is not positive definite: the scaled matrix S = D^{-1/2} M D^{-1/2}
// (D = diag(M)) passes when it is strictly diagonally dominant (a proof),
// and otherwise when the Lanczos estimate of its smallest eigenvalue from
// a CG solve exceeds 1e-3.
//
// Collective on the DM's communicator.
Mat metric_averaged_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp,
                         const Material* material, GalerkinProxy proxy, MatType type, bool row_signs = true);

// kappa_AB = sqrt(g) det(g^{-1}[A, B]) at a point with Jacobian J (row
// major, n x n) and the material w inside: null for none, a scalar w[0], or
// with `tensor` the n x n matrix of the material acting on the proxy
// `proxy` (J^{-1} K J^{-T} det J on 1-form proxies, J^T K J / det J on
// fluxes, with the signs of the complementary axes).
Real metric_kappa(const Real* J, int n, const Real* w, bool tensor, GalerkinProxy proxy, unsigned A, unsigned B);

// The positivity check of a symmetric matrix M (rows and columns in the same
// numbering) after symmetric diagonal scaling S = D^{-1/2} M D^{-1/2},
// D = |diag(M)|: the largest off-diagonal row sum of |S| (strict diagonal
// dominance, below 1, proves positive definiteness), and when that bound
// fails an estimate of the smallest eigenvalue of S from the Lanczos process
// of a CG solve (0 when CG meets a direction of non-positive curvature).
struct Positivity {
    Real row_sum = 0;
    Real lambda_min = 1;
    bool estimated = false;
};

// The smallest eigenvalue of the symmetric S estimated by CG (Lanczos) from
// a fixed right-hand side in the layout of `like`; 0 when CG finds S
// indefinite. Collective.
Real lanczos_lambda_min(Mat S, Vec like);

// The smallest scaled eigenvalue accepted when diagonal dominance fails.
inline constexpr Real positivity_floor = 1e-3;

// Collective on the matrix's communicator.
Positivity check_positivity(Mat M);

} // namespace declib::detail
