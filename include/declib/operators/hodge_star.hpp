/**
 * @file hodge_star.hpp
 * @brief The discrete Hodge stars of the domain and of its boundary.
 */
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/geometry/material.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

class HodgeStar;
struct HodgeOptions;

namespace ir {
class MatrixStencil;
} // namespace ir

namespace detail {
struct StencilOp;
struct HighOrderStar;
struct GalerkinBoundary;
class TensorSolve;
// The star whose matrix is the mass matrix of the inner product on `space`
// with `scheme` (src/operators/hodge_star.cpp).
std::shared_ptr<const HodgeStar> mass_star(SpacePtr space, const HodgeOptions& scheme, MaterialPtr material,
                                           const char* who);
} // namespace detail

/// @brief Discretization of the Hodge star.
enum class HodgeScheme {
    /**
     * Ratio of measures, \f$(\star_k)_{\sigma\sigma} = |\star\sigma| / |\sigma|\f$
     * for straight-to-twisted. Requires an orthogonal geometry
     * (Geometry::is_orthogonal()).
     */
    Diagonal,
    /**
     * Mass matrix of the tensor-product mimetic Galerkin difference (MGD)
     * forms of the source complex, pulled back by the map of the geometry:
     * \f[ (\star\alpha)_i = s_i \sum_j (W_i, w\,W_j)_{L^2}\,\alpha_j , \f]
     * with \f$s_i\f$ the sign of the diagonal star on the source cell
     * \f$i\f$ and \f$w\f$ the material. HodgeOptions::order picks the
     * basis: order 2 (the default) is the lowest-order Whitney basis, orders
     * 4 and 6 the MGD bases of degree \f$p = 3, 5\f$ (Galerkin difference
     * nodal functions of Banks and Hagstrom, with the edge functions
     * \f$e_j = -\sum_{l \le j}\phi_l'\f$, so the reconstruction
     * interpolates on 0-cells, histopolates on \f$k\f$-cells and commutes
     * with \f$d\f$). The forms of primal sources live on the primal
     * \f$n\f$-cells, those of dual sources on the dual \f$n\f$-cells
     * (the reference dual boxes, cut at the walls, mapped by the
     * geometry). Next to a wall the nodal stencils shift inward (no ghost
     * dofs); for dual sources the wall nodes are the extended boundary
     * cells, so the star reads natural boundary data there (affine; the
     * matrix holds the linear part). Symmetric positive definite up to the
     * row signs on any rectilinear or structured mapped geometry,
     * orthogonal or not, at every order. Of each primal-dual pair one
     * direction is this sparse matrix and the other its inverse, a Krylov
     * solve (HodgeOptions::sparse_from; primal sources are sparse by
     * default), so \f$\star\star = (-1)^{k(n-k)}\f$ and the
     * codifferential is the exact adjoint of \f$d\f$. On a uniform grid
     * at order 2 it is the tensor product of \f$[1, 4, 1]/6\f$ across the
     * source cells and the identity along them. The range side holds the
     * basis-weighted integrals \f$\int W_i \wedge \star\alpha\f$, which
     * are of order \f$p + 1\f$ and differ from integrals over the target
     * cells by \f$O(h^2)\f$; problems posed with the star and its inverse
     * (Hodge Laplacians, codifferentials) converge at order \f$p + 1\f$.
     * Every axis needs at least \f$p + 1\f$ cells.
     */
    Galerkin,
    /**
     * The discrete geometric star of Codecasa, Specogna and Trevisan:
     * piecewise-uniform basis functions built from geometric vectors only,
     * on the regions of each source \f$n\f$-cell around its edges or
     * faces,
     * \f[ w_i(\tau_r) = \delta_{ir}\frac{b_r}{t_r} + \Big(I - \frac{b_r a_r^T}{t_r}\Big)\frac{b_i}{V}, \qquad
     *     (\star\alpha)_i = s_i \sum_j \sum_r |\tau_r|\, w_i(\tau_r)\cdot w\, w_j(\tau_r)\, \alpha_j , \f]
     * where \f$a_i\f$ measures a uniform field on source cell \f$i\f$
     * (the chord of an edge, the vector area of an \f$(n-1)\f$-cell),
     * \f$b_i\f$ is the vector of the piece of its partner cell inside the
     * \f$n\f$-cell (vector area or chord), \f$t_r = a_r\cdot b_r\f$,
     * \f$|\tau_r| = t_r/n\f$ and \f$V = \sum_r |\tau_r|\f$. Degrees 0 and
     * \f$n\f$ are diagonal. Symmetric positive definite up to the row
     * signs; exact for uniform fields on every cell where the identity
     * \f$\sum_i b_i a_i^T = V I\f$ can be met: edges (and every 2D star) on
     * any quadrilateral or hexahedron, faces of hexahedra with planar faces
     * (see the user guide for the face-local corrections that make the
     * identity hold, and for the cells at walls). Source cells, directions
     * and inverses as for Galerkin.
     */
    DiscreteGeometric,
    /**
     * The metric-averaged star, after Toy and Nair: a point stencil from
     * the compound inverse metric of the reference coordinates. For a
     * source cell \f$a\f$ spanning the axes \f$A\f$,
     * \f[ M_{aa} = \frac{|\star a|}{|a|}\,\kappa_{AA}\sqrt{\frac{G_A}{G_{A^c}}}, \qquad
     *     M_{ab} = \sum_U w_a w_b\,\frac{|U|\,\kappa_{AB}(x_U)}{|a|\,|b|}, \qquad
     *     (\star\alpha)_a = s_a \sum_b M_{ab}\,\alpha_b , \f]
     * with \f$\kappa_{AB} = \sqrt{g}\,\det(g^{-1})_{AB}\f$ the
     * \f$k\f$-th compound of the inverse metric times the volume element
     * (the material inside), \f$G_A\f$ the Gram determinant of the
     * columns \f$A\f$ of the Jacobian, both at the centre of the pair,
     * and \f$s_a\f$ the sign of the diagonal star. The cross terms couple
     * \f$a\f$ with the source cells \f$b\f$ that swap one axis of
     * \f$a\f$ and share a source \f$(k+1)\f$-cell \f$U\f$ with it:
     * four neighbours per pair of swapped axes, weights \f$w = 1/2\f$,
     * \f$|U|\f$ the reference box of \f$U\f$ times its complementary
     * cell and the metric read at its centre (reference measures off the
     * diagonal). Degrees 0 and \f$n\f$ are diagonal. It reduces to the
     * Diagonal scheme on orthogonal geometries, is symmetric up to the row
     * signs, and is positive definite when the scaled matrix
     * \f$\operatorname{diag}(M)^{-1/2} M \operatorname{diag}(M)^{-1/2}\f$
     * is strictly diagonally dominant, which HodgeStar::create() checks
     * (TypeError otherwise; see the user guide for the bound on the grid
     * skewness). Source cells, directions and inverses as for Galerkin:
     * HodgeOptions::sparse_from Complex::Dual makes the dual-sourced
     * direction the sparse one, which never reads natural data, so
     * Maxwell with one pair on each side keeps its energy exactly with
     * perfectly conducting walls.
     */
    MetricAveraged,
    /**
     * Wider-stencil stars of order 4 or 6 (HodgeOptions::order) on
     * rectilinear geometries (HighOrderVariant::Sbp also on orthogonal
     * maps): the diagonal ratio of measures composed with
     * one-dimensional cell-average-to-point deconvolutions along the axes
     * of the source cells (and point-to-cell-average convolutions along the
     * axes of the target cells with HighOrderVariant::Full), combined as a
     * tensor product. Symmetric positive definite up to the measure
     * scalings. Of each primal-dual pair one direction is this sparse
     * stencil and the other its exact inverse, a Krylov solve
     * (HodgeOptions::sparse_from), so \f$\star\star = (-1)^{k(n-k)}\f$ and
     * the codifferential is the exact adjoint of \f$d\f$. On non-periodic
     * axes with a uniform layout the stencil is symmetrically truncated:
     * couplings to the irregular cells next to a wall are removed and their
     * weight moved to the diagonal, so the star stays symmetric positive
     * definite and reduces to the diagonal star at those cells. On axes
     * with a shifted layout (stag::AxisLayout::ShiftedDual, ShiftedBoth)
     * the rows next to each wall are symmetric positive definite closure
     * blocks exact for linear functions (second order there); those axes
     * need at least 10 cells at order 4 and 12 at order 6.
     * HighOrderVariant::Sbp replaces the deconvolutions and the measure
     * ratio by the one-dimensional factors of staggered summation-by-parts
     * operators (see there).
     */
    HighOrder,
    /**
     * The collocation star of order 4 or 6 (HodgeOptions::order) on
     * rectilinear and structured mapped geometries, orthogonal or not: the
     * high-order form of the metric-averaged star, built from point values
     * at the staggered points of the grid. For primal \f$k\f$-cells
     * spanning the axes \f$A\f$, \f$G = \prod_{a \in A} D_a / h_a\f$
     * turns cell integrals into the values of the component \f$A\f$ at
     * the points of the cells, with \f$D\f$ the one-dimensional
     * deconvolution (\f$[-1, 26, -1]/24\f$ at order 4,
     * \f$[9, -116, 2134, -116, 9]/1920\f$ at order 6), and the mass
     * matrix is the quadrature
     * \f[ M = G^T H\, T\, G , \qquad H = \prod_a h_a , \f]
     * of the \f$L^2\f$ inner product, where \f$T\f$ is a symmetric
     * point stencil of \f$\kappa_{AB} = \sqrt{g}\,\det(g^{-1})_{AB}\f$
     * (the compound of the inverse metric of the reference coordinates
     * times the volume element, a scalar material inside), read at the
     * points through the Jacobian of the grid
     * (stag::GridMappedGeometry::grid_jacobian()); see MetricStencil.
     *
     * The metric-free cross pairing
     * \f$P = \prod_{a \in A} D_a^T \prod_{a \notin A} D_a\f$
     * (HodgeStar::cross_pairing()) turns \f$M\f$ into a star between cell
     * integrals (CollocationVariant::CrossPaired, the default),
     * \f[ \star = s\, P^{-T} M , \f]
     * with \f$s\f$ the signs of the diagonal star: the result holds the
     * integrals of \f$\star\alpha\f$ over the dual cells to the order,
     * and the star is symmetric positive definite in that pairing
     * (CrossPairing), \f$\langle \alpha, \star\beta \rangle_P =
     * \alpha^T M \beta\f$. The star applies \f$T G\f$ and then, along
     * each axis the dual cells span, \f$h D^{-1}\f$ by a fixed Chebyshev
     * polynomial in \f$D\f$ that reaches round-off (12 terms at order 4,
     * 13 at order 6), so it is exactly linear.
     * CollocationVariant::Mass is the star \f$s M\f$ itself, whose range
     * side holds norm-weighted values; on rectilinear geometries and
     * orthogonal maps it is HighOrderVariant::Sbp (with MetricStencil::Averaged).
     *
     * By default the metric is on the primal side: the primal-sourced
     * direction is the one above and the dual-sourced one its inverse
     * times \f$(-1)^{k(n-k)}\f$, a CG solve with \f$M\f$.
     * Stars of 0-forms have a diagonal \f$M\f$.
     *
     * Metric on the dual side (HodgeOptions::sparse_from set to
     * Complex::Dual for the pair, MetricStencil::Averaged and scalar
     * materials only): the same construction with the roles of the
     * complexes swapped. The dual cochain of component \f$A\f$ becomes
     * point values by \f$\tilde G = \prod_{b \notin A} \tilde S_b / h_b\f$
     * (the dual map of the tables; \f$D\f$ on periodic axes), the point
     * stencil reads \f$\tilde\kappa = \kappa^{-1}\f$ (inverted at each
     * point), and the star from dual forms is
     * \f[ \tilde\star = (-1)^{k(n-k)} \prod_{a \in A} h_a S_{\mathrm{int},a}^{-1}\, E^T\, \tilde T \tilde G , \f]
     * with \f$E^T\f$ keeping the points off the walls and
     * \f$S_{\mathrm{int}}\f$ the interior rows of \f$S\f$ (on periodic
     * axes \f$D\f$), applied by a fixed Chebyshev polynomial (14, 20, 28
     * and 57 terms for UniformPrimal 4, 6 and UniformDual 4, 6; 12 and 13
     * on periodic axes): explicit, no Krylov solve. The mass matrix is
     * \f$\tilde M = \tilde G^T (H \tilde T) \tilde G\f$ on the dual
     * cochains, with \f$P\,\tilde\star = \tilde s\,\tilde M\f$ exactly
     * (\f$\tilde s\f$ the signs of the dual source cells), so the star is
     * symmetric positive definite in the cross pairing; the star from
     * primal forms is its inverse, a CG solve with \f$\tilde M\f$, and
     * CollocationVariant::Mass is \f$\tilde s \tilde M\f$. Without cross
     * terms in the metric (1D, \f$k = 0, n\f$, rectilinear grids) both
     * sides give the same operator; with them the two stars of a pair
     * agree to the order. Materials follow the rule of the primal side:
     * the star from dual forms with \f$1/w\f$ (Material::reciprocal())
     * inverts the star from primal forms with \f$w\f$. With walls the cross terms
     * at the points next to a wall read the dual argument's natural data
     * (the wall points along \f$A\f$; Form::set_boundary_values with the
     * options); the star from primal forms reads those of its result. The
     * wall rows are of order 2 and 3 as on the primal side, but the
     * dual-side star is symmetric only through the interior rows of the
     * pairing, so a scheme that mixes the two sides with walls (Maxwell
     * with \f$H\f$ on the primal side and \f$E\f$ on the dual side) does
     * not conserve energy at orders 4 and 6 (see TODO.md); periodic, it
     * does. MetricStencil::Collocated and MetricStencil::Split act on
     * \f$\tilde\kappa\f$ as on \f$\kappa\f$, and tensor materials follow
     * the rule of scalar ones (the star from dual forms with \f$K\f$
     * inverts the star from primal forms with \f$K^{-1}\f$). Scalar materials
     * multiply \f$\kappa\f$ at the points; diagonal and full tensors act
     * on the proxy of their reading as in HodgeScheme::MetricAveraged
     * (\f$J^{-1} K J^{-T} \det J\f$ on 1-form proxies,
     * \f$J^T K J / \det J\f$ on fluxes; a diagonal tensor along the grid
     * lines on an orthogonal map). A piecewise-constant material is read as
     * the mean of the primal \f$n\f$-cells that meet at the point. The
     * dual vertices must be the reference centres.
     *
     * Walls: non-periodic axes need the UniformPrimal or UniformDual
     * layout and at least 10 cells at order 4, 14 (UniformPrimal) or 19
     * (UniformDual) at order 6; periodic axes need `order` cells. Along a
     * bounded axis the points include the two walls, \f$D\f$ becomes the
     * map \f$S\f$ of the summation-by-parts tables (cell integrals to the
     * centres and the walls) with its norm \f$H_c\f$, the vertex norm
     * \f$H_n\f$ enters \f$H\f$ along the other axes, the midpoint
     * interpolations get wall rows adjoint in these norms, and the pairing
     * solve uses the dual map \f$\tilde S\f$ (a Chebyshev polynomial of
     * 25 to 34 terms). The forward star writes the values at the wall
     * points as the natural boundary data of its result, also on the
     * cells beyond two or more walls (edges and corners of the box), and
     * the dual-sourced direction reads them: \f$\star\star = \pm 1\f$
     * from the primal side and the star stays symmetric in the cross
     * pairing. Natural data of an argument come from
     * Form::set_boundary_values(region, omega, kind, options, quad). The
     * wall rows are of order 2 (order 4) and 3 (order 6).
     * A polynomial geometry of degree 1 limits the star to second order
     * (its cells are second-order approximations); degree 2 and above keep
     * the order.
     */
    Collocation
};

/// @brief Which target the high-order Hodge star aims at (HodgeScheme::HighOrder).
enum class HighOrderVariant {
    /**
     * Deconvolve along the source cell's axes only: the result is the point
     * value of the continuum star at the centre of the target cell times
     * its measure. Exact to the order for target 0-cells and second order
     * as an integral over larger target cells; the stars of PAM
     * (`hodge_star.h`), combined as a tensor product instead of a sum.
     */
    Pam,
    /// Also convolve along the target cell's axes: the integral over the target cell, to the order.
    Full,
    /**
     * The norm weights of staggered summation-by-parts (SBP) operators,
     * interior order 4 or 6 with wall order 2 or 3. Per axis there are two
     * symmetric positive definite factors: on an axis the primal source
     * cell spans, the edge factor \f$A = S^T H_c S / h\f$ (\f$S\f$ maps edge
     * integrals to point values at the dual vertices and the wall points,
     * \f$H_c\f$ is their quadrature norm; in the interior the Pam
     * deconvolution applied twice); on the other axes the diagonal vertex
     * factor \f$H_n h\f$ (the node norm, which replaces the dual cell
     * lengths next to a wall). The star of primal \f$k\f$-forms on cells
     * spanning the axes \f$T\f$ is
     * \f[ \star = s_T \bigotimes_{a \in T} A_a \bigotimes_{a \notin T} H_{n,a} h_a , \f]
     * with \f$s_T\f$ the pairing sign, and the dual-sourced star of the
     * pair is its inverse times \f$(-1)^{k(n-k)}\f$. Besides the identities
     * of every high-order star, the discrete Gauss theorem holds with the
     * exact boundary term. The tables come from
     * `tools/generate_sbp_star.py`; their blocks and free parameters make
     * the 0-form Laplacian no stiffer than the interior stencil.
     *
     * Primal-hosted problems converge at order 3 (order 4) and 4 (order 6)
     * for 0-forms with Dirichlet and Neumann data, and at order 3 for the
     * Hodge Laplacian of 1-forms. The star is not consistent between cell
     * integrals: its dual cochains are norm-weighted values (the star of
     * the primal de Rham map of the Hodge dual), not dual cell integrals.
     *
     * The primal-sourced direction is the sparse one (HodgeOptions::sparse_from
     * set to Complex::Dual throws TypeError); a dual-sourced star whose
     * primal partner cells are vertices is the inverse of a diagonal matrix
     * and is applied directly. Non-periodic axes must have the layout
     * stag::AxisLayout::UniformPrimal or UniformDual, and at least 10
     * cells at order 4, 14 (UniformPrimal) or 18 (UniformDual) at order 6;
     * the topology stencil width must reach the wall rows: 3 at order 4, 5
     * at order 6, 7 at order 6 with a UniformDual axis (on periodic grids
     * 2 and 4).
     *
     * On an orthogonal map (Geometry::is_orthogonal(), \f$J = R\,
     * \mathrm{diag}(L)\f$ with Lame coefficients \f$L_a\f$) the Lame
     * coefficients go into the norms: per stratum the star is
     * \f$s_T\, S^T D S\f$ with the tensor-product \f$S\f$ of the axes in
     * \f$T\f$ and the diagonal \f$D = \prod_{a \in T} H_{c,a}/(h_a L_a)
     * \prod_{a \notin T} H_{n,a} h_a L_a\f$ at the points of the stencil
     * (the S points along \f$T\f$, the vertices along the other axes),
     * assembled once. It is the rectilinear star on the identity map and
     * stays symmetric positive definite with no condition on the map; the
     * Poisson problem on the annulus converges at order 3 (order 4) and 4
     * (order 6). Pam and Full throw on mapped geometries: with a varying
     * metric factor no symmetric version of them is better than second
     * order. Maps that are not orthogonal throw too (the off-diagonal
     * metric terms would need the positivity check of the
     * MetricAveraged star).
     */
    Sbp
};

/// @brief Which Galerkin star of a basis (HodgeScheme::Galerkin).
enum class GalerkinVariant {
    /// The mass matrix of the basis of the source complex.
    Mass,
    /**
     * The cross-paired star: one basis per complex, joined by the
     * metric-free cross pairing \f$P_{ij} = \int \tilde W_i \wedge W_j\f$
     * (HodgeStar::cross_pairing()). With the metric on the primal side
     * (HodgeOptions::sparse_from Primal) the star is \f$P^{-T} D M\f$ and
     * its inverse \f$M^{-1} D P^T\f$; with the metric on the dual side,
     * \f$P^{-1} \tilde D \tilde M\f$ and \f$(\tilde D \tilde M)^{-1} P\f$.
     * Both sides hold cell integrals; no direction is sparse (a solve each
     * way). The dual wall functions of both bases read natural data at
     * every order, also at order 2 (where the Mass star merges them), so
     * that \f$P\f$ commutes with \f$d\f$ up to the walls.
     */
    CrossPaired
};

/// @brief Which collocation star (HodgeScheme::Collocation).
enum class CollocationVariant {
    /**
     * The star between cell integrals, \f$s\,P^{-T} M\f$ from primal
     * \f$k\f$-forms and \f$(-1)^{k(n-k)} M^{-1} P^T s\f$ from dual
     * \f$(n-k)\f$-forms, with the cross pairing \f$P\f$ of the
     * deconvolutions (HodgeStar::cross_pairing()). No direction is a
     * sparse matrix: the first applies the polynomial inverse of
     * \f$P\f$, the second solves with \f$M\f$. With the metric on the
     * dual side (HodgeOptions::sparse_from Complex::Dual) the roles swap:
     * from dual forms \f$\tilde\star\f$ (polynomial solves with the
     * interior rows of \f$S\f$, explicit), from primal forms
     * \f$\tilde M^{-1} \tilde s\, P\f$ (a CG solve).
     */
    CrossPaired,
    /**
     * The mass matrix with the signs of the diagonal star, \f$s M\f$:
     * sparse from the primal complex, its inverse a CG solve (with the
     * metric on the dual side \f$\tilde s \tilde M\f$, sparse from the
     * dual complex). Its dual
     * cochains are norm-weighted values (\f$P^T\f$ applied to dual cell
     * integrals), not cell integrals. On rectilinear geometries and
     * orthogonal maps it is HighOrderVariant::Sbp (with MetricStencil::Averaged).
     */
    Mass
};

/// @brief How the collocation star reads the off-diagonal metric terms (HodgeScheme::Collocation).
enum class MetricStencil {
    /**
     * \f$T_{AA} = \kappa_{AA}\f$ at each component's own points and
     * \f$T_{AB} = (\kappa_{AB}(x_A)\, I + I\, \kappa_{AB}(x_B))/2\f$,
     * the mean of "interpolate, then multiply" and "multiply, then
     * interpolate", with \f$I\f$ the midpoint interpolation
     * (\f$[-1, 9, 9, -1]/16\f$ at order 4,
     * \f$[3, -25, 150, 150, -25, 3]/256\f$ at order 6) along the two
     * axes in which the cells differ. Diagonal on rectilinear geometries
     * and orthogonal maps. On other maps it is positive definite on
     * moderately skewed grids but not by construction: HodgeStar::create()
     * checks the mass matrix as for HodgeScheme::MetricAveraged (strict
     * diagonal dominance after scaling, else an estimate of the smallest
     * eigenvalue) and throws TypeError when it fails.
     */
    Averaged,
    /**
     * \f$T = \frac1m \sum_A E_A^T \kappa(x_A) E_A\f$ (in the adjoint of
     * the quadrature norms), where \f$E_A\f$ brings all \f$m\f$
     * components to the points of component \f$A\f$ (its own untouched,
     * the others by the midpoint interpolation). Each term is positive
     * semidefinite and they have no common null vector, so the star is
     * positive definite on every valid map, with no check. Its diagonal
     * blocks are interpolated too (also on rectilinear geometries), and it
     * damps the highest grid modes: on a Cartesian grid the smallest
     * eigenvalue of \f$T\f$ is \f$1/m\f$.
     */
    Collocated,
    /**
     * \f$\kappa = \mathrm{diag}(s)/m + \kappa_r\f$ with
     * \f$s_A = 1/(\kappa^{-1})_{AA}\f$: the diagonal part at each
     * component's own points as in Averaged, the rest
     * \f$\kappa_r\f$ (positive semidefinite) as in Collocated. Positive
     * definite on every valid map, with less damping than Collocated.
     */
    Split
};

/**
 * @brief Discretization of a Hodge star: the scheme and, for
 *        HodgeScheme::HighOrder, HodgeScheme::Galerkin and
 *        HodgeScheme::Collocation, its order, variant and directions.
 *
 * Implicitly constructible from HodgeScheme, so every function that takes
 * a HodgeOptions also takes a plain scheme. One HodgeOptions passed to
 * codifferential() or hodge_laplacian() fixes every star they build
 * consistently.
 */
struct HodgeOptions {
    HodgeScheme scheme = HodgeScheme::Diagonal; ///< The discretization.
    /**
     * 2, 4 or 6 for HodgeScheme::HighOrder (2 is the diagonal star) and
     * HodgeScheme::Galerkin (2 is the Whitney basis, 4 and 6 the MGD bases
     * of degree 3 and 5), 4 or 6 for HodgeScheme::Collocation; 0 picks the
     * scheme's default (effective_order()): 4 for HodgeScheme::HighOrder
     * and HodgeScheme::Collocation, 2 for HodgeScheme::Galerkin.
     */
    int order = 0;
    HighOrderVariant variant = HighOrderVariant::Pam; ///< The target of the high-order star.
    GalerkinVariant galerkin_variant = GalerkinVariant::Mass; ///< The Galerkin star of the basis.
    CollocationVariant collocation_variant = CollocationVariant::CrossPaired; ///< The collocation star.
    MetricStencil metric_stencil = MetricStencil::Averaged; ///< The point stencil of the collocation star.
    /**
     * Per primal cell dimension \f$k_s = 0, \dots, 3\f$ of a primal-dual
     * pair: the complex whose cells are the source of the sparse stencil
     * star of that pair (Complex::Primal: primal \f$\to\f$ dual is the
     * stencil and dual \f$\to\f$ primal its inverse, a solve;
     * Complex::Dual the reverse). Unset: the direction whose source cells
     * span more axes, primal \f$\to\f$ dual on a tie (\f$k_s = n/2\f$),
     * which gives PAM's \f$H_1\f$, \f$H_2\f$ and \f$\bar H_2\f$ for
     * HodgeScheme::HighOrder; Complex::Primal for every pair for
     * HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric,
     * HodgeScheme::MetricAveraged, HighOrderVariant::Sbp and
     * HodgeScheme::Collocation (Sbp accepts no other choice;
     * HodgeScheme::Collocation and HodgeScheme::MetricAveraged take
     * Complex::Dual to put the metric on the dual side of the pair).
     */
    std::array<std::optional<Complex>, 4> sparse_from{};
    /**
     * Gauss points per axis on each piece of a source cell (between two
     * primal planes) for HodgeScheme::Galerkin, and on each curved segment
     * and face of HodgeScheme::DiscreteGeometric; 0 picks the default. For
     * the Galerkin star of degree \f$p\f$ (order \f$p + 1\f$) it is
     * \f$p + 1\f$ on rectilinear geometries (exact without a material),
     * \f$p + 1 + r\f$ for coordinates of degree \f$r\f$
     * (stag::PolynomialGeometry), \f$p + 4\f$ for other maps; for the
     * discrete geometric star 2, \f$r + 2\f$ and 5.
     * HodgeScheme::MetricAveraged reads the metric at points and ignores it.
     */
    int quadrature_points = 0;
    /**
     * HodgeScheme::Galerkin only: apply the mass matrix without assembling
     * it. A Kokkos kernel integrates each cell by sum factorization from
     * the metric and material factors stored at its quadrature points
     * (built once). The sparse direction applies it (and its transpose);
     * the inverse direction runs CG on it, preconditioned as inverse_solver
     * says, unless the exact tensor-product solve applies (see
     * inverse_solver) or KSPOptions::preconditioner is set. assemble()
     * still assembles the matrix. Off by default: the kernel skips the
     * assembly, which dominates the build at orders 4 and 6, but costs
     * several times the arithmetic of a sparse matrix-vector product per
     * application on CPUs, and on curved grids its stored point data can
     * exceed the matrix. The topology's ghost layers must cover the basis
     * functions of the cells each rank owns: a stencil width of the order
     * plus one is enough (TypeError otherwise).
     */
    bool matrix_free = false;
    /**
     * Krylov solver of the inverse direction of a non-diagonal pair
     * (HodgeScheme::HighOrder, HodgeScheme::Galerkin,
     * HodgeScheme::DiscreteGeometric, HodgeScheme::MetricAveraged or
     * HodgeScheme::Collocation), relative tolerance \f$10^{-12}\f$ by
     * default. With no KSPOptions::preconditioner the high-order scheme
     * runs GMRES preconditioned by the diagonal star; the Galerkin,
     * discrete geometric, metric-averaged and collocation schemes flip the
     * pairing signs and solve with their symmetric positive definite matrix
     * by CG with Jacobi, unless KSPOptions::ksp_type or KSPOptions::pc_type
     * say otherwise. Left at its default, the Galerkin scheme preconditions
     * with the mass matrix of the reference grid
     * (HodgeStar::mass_approximate_inverse()) instead of Jacobi, and solves
     * exactly where its matrices are tensor products: the mass matrix on a
     * rectilinear geometry without a material, and the cross pairing of
     * GalerkinVariant::CrossPaired on every geometry (one LU solve of a 1D
     * matrix per grid line and axis; along an axis split between ranks the
     * ranks of a grid line exchange their pieces of the lines first);
     * setting any field (also KSPOptions::prefix) selects the Krylov solve.
     */
    KSPOptions inverse_solver = default_inverse_solver();

    /// @brief Options for @p s with the defaults above.
    HodgeOptions(HodgeScheme s = HodgeScheme::Diagonal) : scheme(s) {} // NOLINT(google-explicit-constructor)

    /// @brief The high-order star of @p order and @p variant.
    static HodgeOptions high_order(int order = 4, HighOrderVariant variant = HighOrderVariant::Pam)
    {
        HodgeOptions o(HodgeScheme::HighOrder);
        o.order = order;
        o.variant = variant;
        return o;
    }

    /**
     * @brief The Galerkin star of @p order (2: Whitney, 4 and 6: MGD) and
     *        @p variant, with @p quadrature_points Gauss points per axis
     *        (0: the default).
     */
    static HodgeOptions galerkin(int quadrature_points = 0, int order = 2,
                                 GalerkinVariant variant = GalerkinVariant::Mass)
    {
        HodgeOptions o(HodgeScheme::Galerkin);
        o.quadrature_points = quadrature_points;
        o.order = order;
        o.galerkin_variant = variant;
        return o;
    }

    /// @brief The Galerkin star of the mimetic Galerkin difference basis of @p order (4 or 6) and @p variant.
    static HodgeOptions mgd(int order = 4, GalerkinVariant variant = GalerkinVariant::Mass)
    {
        return galerkin(0, order, variant);
    }

    /// @brief The discrete geometric star with @p quadrature_points Gauss points (0: the default).
    static HodgeOptions discrete_geometric(int quadrature_points = 0)
    {
        HodgeOptions o(HodgeScheme::DiscreteGeometric);
        o.quadrature_points = quadrature_points;
        return o;
    }

    /// @brief The metric-averaged star.
    static HodgeOptions metric_averaged() { return HodgeOptions(HodgeScheme::MetricAveraged); }

    /// @brief The collocation star of @p order (4 or 6), @p variant and metric @p stencil.
    static HodgeOptions collocation(int order = 4, CollocationVariant variant = CollocationVariant::CrossPaired,
                                    MetricStencil stencil = MetricStencil::Averaged)
    {
        HodgeOptions o(HodgeScheme::Collocation);
        o.order = order;
        o.collocation_variant = variant;
        o.metric_stencil = stencil;
        return o;
    }

    /// @brief The default inverse_solver: KSPOptions with a relative tolerance of \f$10^{-12}\f$.
    static KSPOptions default_inverse_solver()
    {
        KSPOptions k;
        k.rtol = 1e-12;
        return k;
    }

    /**
     * @brief The complex that is the source of the sparse star of the pair
     *        of primal \f$k_s\f$-cells in dimension @p n (sparse_from, or
     *        the default rule).
     */
    [[nodiscard]] Complex sparse_source(int ks, int n) const
    {
        if (ks >= 0 && ks < 4 && sparse_from[static_cast<std::size_t>(ks)])
            return *sparse_from[static_cast<std::size_t>(ks)];
        if (scheme == HodgeScheme::Galerkin || scheme == HodgeScheme::DiscreteGeometric ||
            scheme == HodgeScheme::MetricAveraged || scheme == HodgeScheme::Collocation ||
            (scheme == HodgeScheme::HighOrder && variant == HighOrderVariant::Sbp))
            return Complex::Primal;
        return ks >= n - ks ? Complex::Primal : Complex::Dual;
    }

    /// @brief The order in use: order, or the scheme's default when it is 0 (4 for HighOrder and Collocation, 2 otherwise).
    [[nodiscard]] int effective_order() const noexcept
    {
        if (order != 0) return order;
        return scheme == HodgeScheme::HighOrder || scheme == HodgeScheme::Collocation ? 4 : 2;
    }

    /// @brief True for a star with a solve in each direction and a cross pairing (HodgeStar::cross_pairing()).
    [[nodiscard]] bool is_cross_paired() const noexcept
    {
        return (scheme == HodgeScheme::Galerkin && galerkin_variant == GalerkinVariant::CrossPaired) ||
               (scheme == HodgeScheme::Collocation && collocation_variant == CollocationVariant::CrossPaired);
    }

    /// @brief True for a star that is a ratio of measures (the Diagonal scheme, or HighOrder of order 2).
    [[nodiscard]] bool is_diagonal() const noexcept
    {
        return scheme == HodgeScheme::Diagonal || (scheme == HodgeScheme::HighOrder && effective_order() == 2);
    }
};

/**
 * @brief The Hodge star \f$\star_k : \Lambda^k \to \tilde\Lambda^{n-k}\f$.
 *
 * Maps a \f$k\f$-form to an \f$(n-k)\f$-form of the opposite orientation,
 * which under either GridMapping lives on the opposite complex but on the
 * same primal cells. It carries the metric: it is the only first-order
 * operator that reads the Geometry.
 *
 * In the continuum \f$\star\star = (-1)^{k(n-k)}\f$; the Diagonal scheme
 * builds \f$\star_{n-k}\f$ on the opposite complex so that this holds
 * exactly.
 *
 * This is the star of the domain: on a grid with boundaries it maps between
 * primal cells and the dual cells that cross them (half cells at the
 * boundary). The extended dual cells that lie in the boundary are reached by
 * BoundaryHodgeStar instead.
 *
 * **Material star.** With a Material \f$w\f$ the star is
 * \f$\star_w = w\star\f$: the Diagonal scheme multiplies the entry of every
 * primal–dual pair by the pair's diamond average \f$\bar w_\sigma\f$
 * (Material::pair_weights()),
 * \f[ (\star_w)_{\sigma\sigma} = \bar w_\sigma \frac{|\star\sigma|}{|\sigma|}, \f]
 * in both directions. Then \f$\star_w\star_w = (-1)^{k(n-k)} \bar w^2\f$,
 * \f$\star_w^{-1} = \star_{1/w}\f$ (Material::reciprocal()) and
 * \f$\langle \alpha, \star_w \alpha \rangle \ge 0\f$ hold exactly, and a
 * constant \f$w = c\f$ gives \f$c\star\f$. The Galerkin scheme puts
 * \f$w\f$ inside the mass matrix instead: a scalar multiplies the
 * integrand, and a diagonal tensor acts on the physical proxy of the
 * source forms (the vector \f$J^{-T}\hat e_a\f$ of a 1-form, the Piola
 * flux \f$J\hat F/\det J\f$ of an \f$(n-1)\f$-form), chosen by the
 * reading as for the Diagonal scheme. The discrete geometric scheme averages
 * \f$w\f$ over the region of each dof (the parts of the region in each
 * primal \f$n\f$-cell, read at their centroids) and acts with it on the
 * same proxies; the metric-averaged scheme reads it at the centre of each
 * pair and of each shared cell \f$U\f$, inside \f$\kappa\f$, on the
 * same proxies. Piecewise-constant materials are read at the centre of
 * each primal \f$n\f$-cell, so a dual cell sees the values of the primal
 * cells it crosses (the metric-averaged scheme averages them over its
 * reference boxes, weighted by volume). The inverse direction of a pair
 * is the inverse of the sparse star of the reciprocal material, so both
 * directions approximate \f$w\star\f$ and
 * \f$\star_w^{-1} = \star_{1/w}\f$ holds exactly, as for the Diagonal
 * scheme.
 */
class HodgeStar final : public LinearOperator {
public:
    /**
     * @brief Build \f$\star\f$ on @p domain.
     * @param domain Space of \f$k\f$-forms of either orientation.
     * @param options Discretization (a HodgeScheme converts to it).
     * @param material Optional material coefficient (null: \f$w = 1\f$).
     * @return Operator with range `manifold.space(n-k, opposite orientation, same bundle)`.
     * @throws TypeError if the scheme does not support the geometry, if
     *         @p material lives on another geometry, or for a tensor
     *         material on a degree with no proxy axis (see Material); for
     *         HodgeScheme::Diagonal with a non-orthogonal geometry, or with
     *         a full tensor material that is not diagonal along the grid
     *         lines; for
     *         HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric and
     *         HodgeScheme::MetricAveraged with a geometry other than a
     *         rectilinear or structured mapped one, or a topology stencil
     *         width of 0; for HodgeScheme::MetricAveraged also when the star
     *         is not diagonally dominant after diagonal scaling (a too
     *         skewed grid); for HodgeScheme::Galerkin also with an order
     *         other than 2, 4 or 6, with an axis of fewer than `order`
     *         cells, and at orders 4 and 6 with a dual source complex (or
     *         GalerkinVariant::CrossPaired, which always uses the dual
     *         basis) on a mapped geometry with DualPlacement::Barycentric; for
     *         HodgeScheme::HighOrder also with an order other than 2, 4 or
     *         6 and, at orders 4 and 6, with a material, a
     *         non-rectilinear geometry (HighOrderVariant::Sbp: neither
     *         rectilinear nor an orthogonal map) or a topology stencil
     *         width below `order / 2 - 1`; for HodgeScheme::Collocation
     *         with an order other than 4 or 6, a geometry other than a
     *         rectilinear or structured mapped one, DualPlacement::Barycentric,
     *         a tensor material whose reading does not apply to the
     *         degree (as for the other schemes), a periodic axis of fewer than
     *         `order` cells, a non-periodic axis with a shifted layout or
     *         fewer cells than its wall tables need (10; 14 or 19), a
     *         topology stencil width of 0 with walls, HodgeOptions::sparse_from set to
     *         Complex::Dual, and when the mass matrix of
     *         MetricStencil::Averaged fails the positivity check (a too
     *         skewed grid; MetricStencil::Collocated and
     *         MetricStencil::Split need no check).
     */
    [[nodiscard]] static std::shared_ptr<const HodgeStar> create(SpacePtr domain, HodgeOptions options = {},
                                                                 MaterialPtr material = nullptr);

    ~HodgeStar() override;

    /// @brief The discretization in use.
    [[nodiscard]] HodgeScheme scheme() const noexcept;

    /// @brief The options it was built with.
    [[nodiscard]] const HodgeOptions& options() const noexcept { return options_; }

    /**
     * @brief True if this direction is the sparse stencil or matrix of a
     *        high-order or Galerkin pair (or a diagonal star); false for the
     *        inverse, a solve.
     */
    [[nodiscard]] bool is_sparse() const noexcept { return !inverse_ && cross_mode_ == 0; }

    /// @brief The material coefficient, or null for \f$w = 1\f$.
    [[nodiscard]] const MaterialPtr& material() const noexcept { return material_; }

    /**
     * @brief The sparse star \f$D M\f$ of this pair, for block and mixed
     *        formulations and energies.
     *
     * For HodgeScheme::Galerkin, HodgeScheme::DiscreteGeometric,
     * HodgeScheme::MetricAveraged and HodgeScheme::Collocation: the sparse
     * direction of the pair (the pairing signs \f$D\f$ times the
     * symmetric positive definite matrix \f$M\f$), from the source
     * complex of HodgeOptions::sparse_from. On
     * the sparse direction it is this star; on the inverse direction it is
     * the sparse star of the range with the reciprocal material, so that
     * this star is \f$(-1)^{k(n-k)}\f$ times its inverse. Assemblable.
     * For GalerkinVariant::CrossPaired it is the mass-matrix star
     * (GalerkinVariant::Mass) of the side that carries the metric, so that
     * \f$P^T \star = D M\f$ (metric on the primal side) or
     * \f$P \star = \tilde D \tilde M\f$ (dual side); at order 2 with the
     * metric on the dual side of a bounded grid its dual wall functions read
     * natural data, where those of the Mass star are merged. For
     * CollocationVariant::CrossPaired it is the CollocationVariant::Mass
     * star of the primal side, \f$P^T \star = D M\f$.
     *
     * @throws TypeError for the other schemes.
     */
    [[nodiscard]] OpPtr mass() const;

    /**
     * @brief A symmetric positive definite approximate inverse of the matrix
     *        \f$M\f$ in mass() \f$= D M\f$ (without the signs \f$D\f$), for
     *        KSPOptions::approximate_inverse, or null.
     *
     * For HodgeScheme::Galerkin: \f$C \hat M^{-1} C\f$ from the range of
     * mass() to its domain, where \f$\hat M\f$ is the mass matrix of the
     * rectilinear reference grid, a tensor product solved exactly axis by
     * axis, and the diagonal \f$C = (\mathrm{diag}\,\hat M /
     * \mathrm{diag}\,M)^{1/2}\f$ carries the metric and the material. It is
     * exact on rectilinear grids without a material. On mapped grids the
     * number of CG iterations does not grow with the grid; it depends on how
     * far the map is from orthogonal, since \f$\hat M\f$ does not couple the
     * components of a form. The inverse direction of the pair uses it by
     * default (HodgeOptions::inverse_solver).
     *
     * With @p essential faces it approximates \f$(P M P + (I - P)\,
     * \mathrm{diag} M)^{-1}\f$, where \f$P\f$ = boundary_projection()
     * zeroes the forms' values on the cells in those faces: a preconditioner
     * for \f$P M P + I - P\f$, which is exact on the values that \f$P\f$
     * keeps if \f$M\f$ is a tensor product.
     *
     * @return Null for the other schemes, whose matrices CG with Jacobi
     *         solves in few iterations or that are no tensor products.
     * @throws TypeError for label regions and for essential faces of a pair
     *         that is sparse from the dual complex.
     */
    [[nodiscard]] OpPtr mass_approximate_inverse(const std::vector<BoundaryRegion>& essential = {}) const;

    /**
     * @brief The cross pairing \f$P\f$ of a cross-paired pair, from the
     *        primal \f$k\f$-forms of the pair to its dual
     *        \f$(n-k)\f$-forms: \f$P_{ij} = \int \tilde W_i \wedge W_j\f$
     *        for the Galerkin star, the tensor product of the
     *        deconvolutions for the collocation star.
     *
     * For CollocationVariant::CrossPaired,
     * \f$P = \prod_{a \in A} D_a^T \prod_{a \notin A} D_a\f$ on the
     * cells spanning the axes \f$A\f$: along the axes of the primal cell
     * the transpose of the map from primal cell integrals to point values,
     * along the others the map from dual cell integrals to point values
     * (times the cell widths, which cancel). Metric free, sparse and
     * assemblable; on periodic axes it is symmetric.
     *
     * For GalerkinVariant::CrossPaired:
     * \f$W_j\f$ is the primal basis function of primal \f$k\f$-cell
     * \f$j\f$ and \f$\tilde W_i\f$ the dual basis function of the dual
     * cell crossing primal cell \f$i\f$, oriented so that \f$P\f$ is the
     * identity for biorthogonal bases. Metric free (the reference grid's
     * tensor product of 1D cross matrices), the same on every map, sparse
     * and assemblable; \f$a^T P^T \tilde b\f$ is the pairing
     * \f$\int \Pi a \wedge \tilde\Pi \tilde b\f$ of the
     * reconstructions (CrossPairing). It reads no natural data: the dual
     * wall functions of orders 4 and 6 are not rows.
     *
     * @throws TypeError unless the star is GalerkinVariant::CrossPaired or
     *         CollocationVariant::CrossPaired.
     */
    [[nodiscard]] OpPtr cross_pairing() const;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    /// @throws TypeError for the inverse direction of a high-order or Galerkin pair, and for both
    ///         directions of a cross-paired pair (dense matrices).
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] bool is_diagonal() const noexcept override;
    /**
     * @brief True for a star with wall columns that read the natural data of
     *        its argument: the sparse Galerkin, MGD, discrete geometric and
     *        metric-averaged stars from dual forms at walls, and the cross-paired
     *        stars that apply them. The inverse direction of a sparse star reads
     *        the natural data of its result instead (data that the solve
     *        holds fixed), which is not a dependence on the argument.
     */
    [[nodiscard]] bool reads_boundary_data() const noexcept override;
    /// @brief True for the forward cross-paired collocation star, which writes the natural boundary data of its result.
    [[nodiscard]] bool writes_boundary_data() const noexcept override;
    /// @brief True: apply_transpose() gives the data parts (the transposed wall columns, or none).
    [[nodiscard]] bool has_data_transpose() const noexcept override { return true; }
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    [[nodiscard]] bool lower_transpose(ir::NodeBuilder& b) const override;
    [[nodiscard]] std::shared_ptr<const ComposedOperator> kernel_chain(bool transpose) const override;
    /// @endcond

private:
    // natural_walls: the Galerkin basis of order 2 reads natural data at
    // walls instead of merging its dual wall functions (the Mass stars of a
    // cross-paired star of order 2).
    HodgeStar(SpacePtr domain, HodgeOptions options, MaterialPtr material, bool natural_walls = false);
    friend std::shared_ptr<const HodgeStar> detail::mass_star(SpacePtr, const HodgeOptions&, MaterialPtr,
                                                              const char*);
    [[nodiscard]] Mat assemble_galerkin(MatType type) const;
    void build_cross_paired();
    [[nodiscard]] std::shared_ptr<const detail::TensorSolve>
    tensor_mass_solve(const SpacePtr& rows, const SpacePtr& cols, int r, Complex source,
                      const std::vector<BoundaryRegion>& essential) const;
    [[nodiscard]] OpPtr tensor_cross_inverse(int ks, bool transpose) const;
    void apply_cross(const Form& x, Form& y) const;
    void apply_transpose_cross(const Form& y, Form& x) const;

    SpacePtr domain_;
    SpacePtr range_;
    HodgeOptions options_;
    MaterialPtr material_;
    bool natural_walls_ = false; // order 2: natural data at walls (cross-paired Mass stars)
    OpPtr inverse_;              // the inverse direction: (-1)^{k(n-k)} (star of the range)^{-1}
    Vec scale_ = nullptr; // diagonal star: measure(range) (* pair weights) / measure(domain) per cell
    std::shared_ptr<const detail::StencilOp> stencil_;
    std::shared_ptr<const detail::HighOrderStar> high_; // the sparse high-order star
    Mat galerkin_ = nullptr;                            // the sparse Galerkin star (MATAIJKOKKOS)
    OpPtr galerkin_mf_;                                 // the same, matrix free (HodgeOptions::matrix_free)
    OpPtr collocation_;                                 // the mass-form collocation star, applied factored
    // Columns of the sparse Galerkin star that read natural data: of this
    // star (sparse direction), or of the sparse star of the range without
    // its row signs (inverse direction, applied to the data of the result).
    std::shared_ptr<const detail::GalerkinBoundary> boundary_;
    OpPtr signs_;              // inverse direction with boundary_: the row signs D
    Scalar inverse_sign_ = 1;  // inverse direction with boundary_: (-1)^{k(n-k)}
    mutable OpPtr mass_;                                // mass(), built on first use
    // A cross-paired star (Galerkin or collocation): 1 and 2 metric on the
    // primal side (forward, inverse), 3 and 4 on the dual side; 0 otherwise.
    int cross_mode_ = 0;
    OpPtr cross_mass_;     // the Mass star of this direction (sparse or its inverse)
    OpPtr cross_x_;        // P^T on the dual space (primal metric) or P on the primal space (dual metric)
    OpPtr cross_x_inv_;    // its Krylov inverse
    std::shared_ptr<const detail::GalerkinBoundary> cross_boundary_; // wall columns of P^T
    mutable OpPtr cross_pairing_;                                    // cross_pairing(), built on first use
    // The rows of the sparse Galerkin, discrete geometric or metric-averaged
    // star (its wall columns included) for the stencil representation,
    // built on the first lowering.
    mutable std::shared_ptr<const ir::MatrixStencil> rows_;
    mutable bool rows_tried_ = false;
};

/**
 * @brief The Hodge star of the boundary,
 *        \f$\star_\partial : \Lambda^k(\partial M) \to \tilde\Lambda^{n-1-k}(\partial M)\f$.
 *
 * Maps between boundary spaces (BoundaryFormSpace): from forms on the primal
 * \f$k\f$-cells that lie in the boundary to forms on their dual cells in
 * the boundary, made of the extended dual cells that hold natural boundary
 * data, or back. Both are cells of the \f$(n-1)\f$-dimensional boundary, so
 * the ratio uses their measures in it (codimension-1 measures). A primal
 * boundary cell \f$\sigma\f$ and its boundary dual cell \f$\sigma'\f$
 * (made of one part \f$\sigma'_F\f$ per boundary face \f$F\f$ that holds
 * \f$\sigma\f$, \f$|\sigma'| = \sum_F |\sigma'_F|\f$) index the same value
 * in both spaces, so the diagonal star (HodgeScheme::Diagonal) is
 * \f[
 *   (\star_\partial \alpha)_{\sigma'} = \frac{|\sigma'|}{|\sigma|}\, \alpha_\sigma ,
 *   \qquad
 *   (\star_\partial \beta)_{\sigma} = (-1)^{k(n-1-k)} \frac{|\sigma|}{|\sigma'|}\, \beta_{\sigma'} ,
 * \f]
 * for a primal-hosted \f$\alpha\f$ and a dual-hosted \f$\beta\f$
 * (\f$k\f$ the dimension of \f$\sigma\f$). With the orientation of the
 * boundary dual cells (see BoundaryFormSpace),
 * \f$\langle \alpha, \star_\partial \alpha \rangle_\partial \ge 0\f$ and
 * \f$\star_\partial \star_\partial = (-1)^{k(n-1-k)}\f$ exactly.
 *
 * It needs an orthogonal geometry, like the diagonal star of the domain.
 *
 * **Curved and non-orthogonal boundaries.** The Galerkin, discrete
 * geometric and metric-averaged schemes give the codimension-1 version of
 * the domain star of the same scheme, on any rectilinear or structured
 * mapped geometry: the sum over the boundary faces \f$F\f$ of the star of
 * \f$F\f$ as an \f$(n-1)\f$-dimensional grid of its own, with the
 * surface metric \f$g_F = J_F^T J_F\f$ (\f$J_F\f$ the tangential columns
 * of the Jacobian) and the geometry's measures of the boundary cells. From
 * primal-hosted forms the star is a sparse symmetric positive definite mass
 * matrix \f$M_\partial\f$:
 * - the top degree of the boundary (\f$k = n-1\f$) is the diagonal ratio
 *   above for every scheme, and so are boundary 0-forms for the discrete
 *   geometric and metric-averaged schemes (their stars of 0-forms are
 *   diagonal); in 2D every boundary star of these two schemes is diagonal;
 * - Galerkin: the Q1 nodal (\f$k = 0\f$) and edge (\f$k = 1\f$ in 3D)
 *   Whitney mass matrices of the boundary face cells, integrated with
 *   HodgeOptions::quadrature_points Gauss points per axis;
 * - discrete geometric, boundary 1-forms in 3D: per boundary face cell the
 *   2D construction of the domain star, with \f$a_i\f$ the edge chords
 *   and \f$b_i = \nu \times (c - m_i)\f$ the rotated chords of the dual
 *   edge pieces in the plane of the cell (\f$\nu\f$ the unit normal of
 *   the chord quadrilateral, \f$c\f$ the image of the reference centre,
 *   \f$m_i\f$ the chord midpoint); exact for uniform tangential fields on
 *   planar cells;
 * - metric-averaged, boundary 1-forms in 3D: the 2D formula with the surface
 *   metric, \f$|\sigma'_F|/|\sigma| \sqrt{g_{pp} g_{qq}/g}\f$ per face
 *   piece on the diagonal and \f$-g_{pq}/(4\sqrt g)\f$ between the edges
 *   along \f$p\f$ and along \f$q\f$ of each face cell; exact for uniform
 *   fields on affine faces.
 *
 * **Summation-by-parts stars.** HodgeScheme::HighOrder with
 * HighOrderVariant::Sbp gives the codimension-1 version of the domain Sbp
 * star on rectilinear grids and orthogonal maps: on each face \f$F\f$ the tensor product over
 * its tangential axes of the edge factor \f$A/h\f$ (axes the boundary cell
 * spans) and the vertex factor \f$H_n h\f$ (the other tangential axes),
 * summed over the faces a cell lies in. Every degree, the top one
 * included, is a sparse symmetric positive definite matrix \f$M_\partial\f$
 * from primal-hosted forms. On an orthogonal map the Lame coefficients of
 * the tangential axes enter the norms as in the domain star (each wall is a
 * coordinate surface). It is the star whose dual cochains are the
 * natural data of the variant (Form::set_boundary_values with HodgeOptions).
 *
 * **Pam and Full.** HodgeScheme::HighOrder with these variants gives on each
 * face \f$F\f$ of a rectilinear grid the star of \f$F\f$ of the same
 * variant: the one-dimensional factors of the domain star along the
 * tangential axes, with its truncation or closures at the edges of the face,
 * times \f$|\sigma'_F| / |\sigma|\f$. Boundary 0-forms of Pam, and every
 * form in 1D, have the diagonal ratio above.
 *
 * **MGD stars.** HodgeScheme::Galerkin of order 4 or 6 (HodgeOptions::mgd)
 * gives, on each face \f$F\f$, the mimetic Galerkin difference mass matrix
 * of degree \f$p = \text{order} - 1\f$ of \f$F\f$ as an
 * \f$(n-1)\f$-dimensional grid: tensor products of the 1D edge functions
 * along the tangential axes the boundary cell spans and of the nodal
 * functions along the others, integrated against the surface metric
 * \f$g_F\f$ with HodgeOptions::quadrature_points Gauss points per axis.
 * It is sparse, symmetric and positive definite from primal-hosted forms in
 * every degree, the top one included (except in 1D, where it is the
 * diagonal ratio), and needs \f$p + 1\f$ cells along every tangential
 * axis. Both variants (GalerkinVariant) give this mass form. On a smooth
 * curved face the energy of the de Rham map converges at order 4 or 6.
 *
 * **Collocation stars.** HodgeScheme::Collocation gives, on each face
 * \f$F\f$, the mass form \f$G_F^T H_F T_F G_F\f$ of the domain collocation
 * star with \f$F\f$ as an \f$(n-1)\f$-dimensional grid of its own: the
 * maps \f$S\f$ of the tables along the tangential axes the boundary cell
 * spans, the vertex norm along the others, and the coefficients
 * \f$\kappa = \sqrt{g_F}\,(g_F^{-1})^{(k)}\f$ of the surface metric at the
 * staggered points of the face, joined by the metric stencil of the options
 * (Averaged, Collocated or Split). It is summed over the faces a cell lies
 * in, and is sparse, symmetric and positive definite from primal-hosted
 * forms on every map (Averaged with the positivity check of the domain
 * star). In 1D it is the diagonal ratio above. Without cross terms
 * (rectilinear grids, orthogonal maps) it equals the Sbp boundary star
 * entry by entry. Both variants (CollocationVariant) give this mass form.
 * On a smooth curved face the energy \f$\langle \alpha, \star_\partial
 * \alpha\rangle_\partial\f$ of the de Rham map converges at order 4 or 6.
 *
 * The opposite direction is \f$(-1)^{k(n-1-k)} M_\partial^{-1}\f$, applied
 * by CG with Jacobi (HodgeOptions::inverse_solver); it is not assembled.
 * HodgeOptions::sparse_from does not apply to the boundary (the primal side
 * is always the sparse one) and materials are not supported.
 *
 * It is a LinearOperator like the star of the domain: assemble() gives the
 * (diagonal or sparse) matrix, inverse() is exact for the diagonal one, and
 * pairing_adjoint() uses the signs of BoundaryTopologicalPairing. To start
 * from a form of the domain, take its boundary values first
 * (Form::boundary_values(), Trace); to turn the result into natural
 * boundary data, use Form::set_boundary_values(const Form&).
 */
class BoundaryHodgeStar final : public LinearOperator {
public:
    /**
     * @brief Build \f$\star_\partial\f$ on @p domain.
     * @param domain A boundary space of \f$k\f$-forms hosted on either complex,
     *        or a domain space, in which case its boundary_space() is used.
     * @param options Discretization: HodgeScheme::Diagonal, Galerkin,
     *        (order 2, 4 or 6), DiscreteGeometric, MetricAveraged, HighOrder with
     *        HighOrderVariant::Sbp, or Collocation (a HodgeScheme converts). The Sbp
     *        boundary star is, on each face, the domain Sbp star of the face
     *        as an \f$(n-1)\f$-dimensional grid (the edge factor along the
     *        axes the boundary cell spans, the vertex factor along the other
     *        tangential axes), summed over the faces a cell lies in; it is
     *        sparse from the primal complex, symmetric positive definite, and
     *        needs the tables of the domain star along every non-periodic
     *        axis (a uniform layout, enough cells).
     * @return Operator with range the boundary space of degree \f$n-1-k\f$,
     *         opposite orientation and the same bundle.
     * @throws TypeError for \f$n\f$-forms, the Pam and Full high-order
     *         variants, the Sbp variant or the Collocation scheme on a shifted
     *         layout or a short axis, the
     *         Galerkin scheme of an order other than 2, 4 and 6 or with
     *         fewer than order cells along a tangential axis, the
     *         Diagonal scheme on a non-orthogonal geometry, another scheme
     *         on a geometry without a structured reference grid, or a
     *         topology without extended dual boundary cells.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryHodgeStar> create(SpacePtr domain, HodgeOptions options = {});

    ~BoundaryHodgeStar() override;

    /// @brief The discretization in use.
    [[nodiscard]] HodgeScheme scheme() const noexcept;

    /// @brief The options it was built with.
    [[nodiscard]] const HodgeOptions& options() const noexcept { return options_; }

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    /// @throws TypeError for the opposite direction of a sparse star (a dense matrix).
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] bool is_diagonal() const noexcept override { return diagonal_ != nullptr; }
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    // The statements of a diagonal star; forms on the boundary are fields on the primal cells of the grid there.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    BoundaryHodgeStar(SpacePtr domain, HodgeOptions options);

    SpacePtr domain_;
    SpacePtr range_;
    HodgeOptions options_;
    Vec diagonal_ = nullptr; // the diagonal star
    Mat mass_ = nullptr;     // the sparse star from primal-hosted forms (MATAIJKOKKOS)
    OpPtr inverse_;          // the opposite direction: (-1)^{k(n-1-k)} M^{-1}
};

/**
 * @brief The boundary term \f$\int_{\Gamma} W_i \wedge \omega\f$ of the basis
 *        functions \f$W_i\f$ of a star, for natural data in weak forms.
 *
 * Integration by parts gives, for a \f$j\f$-form \f$\tau\f$ and a \f$(j+1)\f$-form
 * \f$u\f$ with the weight \f$w\f$,
 * \f$\langle d\tau, u\rangle_w = \langle\tau, \delta_w u\rangle +
 * \int_{\partial M}\tau\wedge\star_w u\f$. A weak or mixed form built from the mass
 * matrices of @p options, such as \f$D^T M_{j+1} u\f$, needs that integral with the
 * star's own basis. On each face \f$F\f$ of @p region it is
 * \f$M_F\, R_F(\star_F^{-1}\omega)\f$, with \f$M_F\f$ the matrix of the
 * BoundaryHodgeStar of @p options on that face alone, \f$R_F\f$ the de Rham map of the
 * face and \f$\star_F\f$ its smooth Hodge star for the outward orientation. The faces
 * are added one by one, so \f$\omega\f$ may jump where two of them meet, as
 * \f$\mathrm{tr}\star u\f$ does.
 *
 * The Hodge Laplacian of a primal-hosted \f$k\f$-form in the mixed form
 * \f$-M_{k-1}\sigma + D^T M_k u = \ell_0\f$,
 * \f$M_k D\sigma + D^T M_{k+1} D u = M_k f + \ell_1\f$ takes
 * \f$\ell_0\f$ from \f$\omega = \star_w u\f$ (on \f$(k-1)\f$-forms) and
 * \f$\ell_1\f$ from \f$\omega = \star_w du\f$ (on \f$k\f$-forms). hodge_laplacian_terms()
 * is the pointwise counterpart: its data are integrals of \f$\omega\f$ over dual boundary
 * cells, which agree with this load to second order for the diagonal star, but are \f$O(1)\f$
 * wrong in the rows next to a wall for the Galerkin stars of order 4 and 6 and the collocation
 * stars. The weight is part of \f$\omega\f$, so no Material is needed.
 *
 * @param space Domain space of \f$j\f$-forms hosted on the primal complex, \f$j \le n-1\f$.
 * @param region The faces: all of them, or one.
 * @param omega An \f$(n-1-j)\f$-form of the opposite orientation, given in Cartesian
 *        components at physical points, as in NaturalCondition.
 * @param kind How @p omega is read; degree-1 forms in 2D must say. See FieldKind.
 * @param options The star, as BoundaryHodgeStar::create() takes it.
 * @param quad Quadrature of \f$R_F\f$; raised to twice the order of the star.
 * @return A form on @p space that holds the load as a covector: the \f$i\f$-th value is the
 *         integral with \f$W_i\f$. Zero away from @p region.
 * @throws TypeError for a dual-hosted or boundary space, \f$n\f$-forms, a face of a periodic
 *         axis, a label region, a @p kind that does not fit, and as BoundaryHodgeStar::create().
 */
[[nodiscard]] Form natural_load(const SpacePtr& space, const BoundaryRegion& region, const FormFunction& omega,
                                FieldKind kind, const HodgeOptions& options = {}, Quadrature quad = {});

/**
 * @brief The values of a field on @p space as the Hodge stars of @p options
 *        read them.
 *
 * With \f$P\f$ the partner space of @p space (degree \f$n-k\f$, opposite
 * orientation, the other complex; the range of its star) and
 * \f$\eta = \star^{-1}\omega = (-1)^{k(n-k)} \star\omega\f$ the Hodge
 * dual of @p omega in the Cartesian metric:
 *
 * - for every star but one, and for primal-hosted spaces, the result is
 *   \f$\star_P\, R_P(\eta)\f$, with \f$R_P\f$ the de Rham map
 *   (FormSpace::from_function). For a star that is consistent between cell
 *   integrals it agrees with the de Rham map of @p omega to the order of the
 *   star.
 * - for the Sbp variant of HodgeScheme::HighOrder on a dual-hosted space,
 *   whose dual cochains are norm-weighted values, it is the point reduction:
 *   the value on the dual cell of the primal cell \f$\sigma\f$ is the
 *   tensor product over the axes of, along each axis \f$\sigma\f$ spans,
 *   \f$\sum_j S_{ji} H_{c,j}\, \eta(x_j)\f$ (the point norm
 *   \f$H_c\f$ applied to the values at the cell centres and the two walls,
 *   moved to edge \f$i\f$ by \f$S^T\f$, as in the edge factor
 *   \f$A = S^T H_c S\f$), and along each other axis
 *   \f$H_{n,i} h\, \eta(x_i)\f$ at the vertex, with the orientation sign
 *   of the dual cell. It agrees with \f$\star_P R_P(\eta)\f$ for
 *   linear fields, and dual-hosted Poisson problems with it converge at order
 *   3 (order 4) and 4 (order 6); the star of the de Rham map (\f$A\f$
 *   applied to edge integrals) gives only 2 and 3, and the dual-grid de
 *   Rham map 1.
 *
 * On an orthogonal map (Geometry::is_orthogonal()) only this Sbp case
 * applies, with the weights of the reference grid applied to the reference
 * components of the pull-back \f$\Phi^*\omega\f$ (the dual cell integral
 * of \f$\omega\f$ is the reference cell integral of its pull-back, so no
 * metric factor enters); dual-hosted Poisson problems on the annulus keep
 * orders 3 and 4.
 *
 * The natural boundary data of the same reduction are set with
 * Form::set_boundary_values(region, omega, kind, options).
 *
 * @param space Domain space of \f$k\f$-forms on either complex.
 * @param omega The field, read as @p kind (see FieldKind).
 * @param kind How @p omega is read.
 * @param options The stars of the partner pair; the star from \f$P\f$
 *        may be the inverse of a sparse one (a solve).
 * @param quad Quadrature of the de Rham map on \f$P\f$.
 * @throws TypeError for a boundary space, a geometry that is not
 *         rectilinear (except the Sbp case on an orthogonal map), a @p kind
 *         that does not fit @p space, or anything HodgeStar::create throws
 *         for the partner star.
 */
[[nodiscard]] Form star_reduction(const SpacePtr& space, const FormFunction& omega, FieldKind kind,
                                  const HodgeOptions& options, Quadrature quad = {});

} // namespace declib
