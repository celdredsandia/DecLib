// Internal: the collocation Hodge star (HodgeScheme::Collocation) on
// structured grids: the mass matrix by quadrature at the staggered points,
// the cross-paired star between cell integrals and its cross pairing, on
// periodic and bounded axes.
#pragma once

#include <memory>
#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "declib/operators/hodge_star.hpp"
#include "stag/galerkin.hpp"

namespace declib::detail {

// Throws TypeError unless the collocation star of `order` can be built on
// `geometry` with the layout of `dm`: orders 4 and 6, a rectilinear or
// structured mapped geometry with reference-centre dual vertices, every
// periodic axis with at least `order` cells and every bounded axis with the
// UniformPrimal or UniformDual layout and at least the number of cells of
// its wall tables (collocation_tables.hpp: 10 at order 4, 14 and 19 at
// order 6).
void check_collocation(DM dm, const Geometry& geometry, int order, MetricStencil stencil, const Material* material);

// The pieces of the collocation star between primal k-forms (dofs in the
// layout of `xdm`) and the dual (n-k)-forms on the dual cells of the same
// primal strata (layout of `ydm`), with `ncomp` fiber components.
//
// For cells spanning the axes A the construction runs on the points of the
// cells: along an axis of A the points of S (the cell centres and, on a
// bounded axis, the two walls), along the others the vertices. With the
// one-dimensional operators of collocation_tables.hpp and the Sbp tables
// (S from edge integrals to point values, its dual factor S~ from dual edge
// integrals to vertex values, the norms Hc and Hn, on a periodic axis S =
// S~ = D and Hc = Hn = 1):
//
//   G  = prod_{a in A} S_a / h_a          cochain to point values
//   T                                      the metric point stencil (below)
//   H  = prod_{a in A} Hc_a h_a  prod_{b not in A} Hn_b h_b
//   M  = G^T H T G                         mass matrix
//   star = prod_{b not in A} h_b S~_b^{-1}  T G      (cross-paired)
//   P^T  = G^T H prod_{b not in A} S~_b / h_b         so that P^T star = M.
//
// T holds kappa_AB = sqrt(g) det(g^{-1}[A, B]) (with a scalar material
// inside), read at the points through grid_jacobian(): T_AA = kappa_AA at
// the component's own points, T_AB = (kappa_AB(x_A) I + I kappa_AB(x_B)) / 2
// (MetricStencil::Averaged) with I the interpolation between vertices and
// points along the two axes in which A and B differ. H T is symmetric
// because the interpolations are adjoint in the norms (Hc Ixc = (Hn Icx)^T).
//
// The points of S on the walls are the extended dual boundary cells of the
// dual form: the cross-paired star writes its values there as the natural
// boundary data of its result (dropping the corner points, which have no
// cell), and P^T reads the natural data of a dual form there (a corner value
// is extrapolated along the face of its first wall axis from the face
// data, with the Lagrange polynomial through `order` points).
//
// Assembled with global COO indices, rows owned by this rank. Collective.
// Throws TypeError as check_collocation(), and when M of the Averaged
// stencil on a map that is not orthogonal fails the positivity check of the
// metric-averaged star.
class CollocationOperators {
public:
    enum Parts : unsigned { MassOnly = 0, Forward = 1, Pairing = 2 };

    CollocationOperators(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                         const Material* material, unsigned parts);
    ~CollocationOperators();
    CollocationOperators(const CollocationOperators&) = delete;
    CollocationOperators& operator=(const CollocationOperators&) = delete;

    // The mass-form star: s M (rows in the layout of ydm, columns of xdm,
    // s = complement_sign of the cell axes, the sign of the diagonal star),
    // or the symmetric M without `row_signs`. The caller owns it.
    [[nodiscard]] Mat mass(MatType type, bool row_signs) const;

    // y = s star x (Parts::Forward): x and y global vectors; the values on
    // the extended dual boundary cells go to the ghosted local vector
    // `ylocal` of y (no ghost exchange) unless it is null.
    void forward(Vec x, Vec y, Vec ylocal) const;
    // x = (s star)^T y on the owned values (the natural data are outputs).
    void forward_transpose(Vec y, Vec x) const;

    // The cross pairing P (Parts::Pairing), rows in the layout of ydm and
    // columns of xdm: (P x)_i pairs with the dual cochain value y_i. The
    // caller owns it.
    [[nodiscard]] Mat pairing(MatType type) const;
    // P^T, rows in the layout of xdm and columns of ydm.
    [[nodiscard]] Mat pairing_transpose(MatType type) const;
    // The wall columns of P^T: P^T y gains these entries applied to the
    // ghosted local vector of y (rows: global indices of the layout of xdm).
    [[nodiscard]] const GalerkinBoundary& pairing_boundary() const noexcept { return boundary_; }

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    Mat mass_ = nullptr;
    Mat pairing_ = nullptr;
    GalerkinBoundary boundary_;
};

// The assembled mass-form collocation star s M of CollocationOperators
// (or M without `row_signs`).
Mat collocation_star(DM xdm, DM ydm, const Geometry& geometry, int k, int ncomp, int order, MetricStencil stencil,
                     const Material* material, MatType type, bool row_signs = true);

} // namespace declib::detail
