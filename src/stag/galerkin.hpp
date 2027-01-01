// Internal: the Galerkin Hodge star (Whitney and MGD mass matrices) on structured grids.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/detail/layout.hpp"

namespace declib::detail {

// The proxy a diagonal tensor material acts on, for the Galerkin star of
// forms of one orientation and degree (see galerkin_star()).
enum class GalerkinProxy { None, OneForm, Flux };

// The proxy a tensor material acts on in the star of `degree`-forms of the
// given orientation in n dimensions (None for no material or a scalar one).
// Throws TypeError when the tensor's reading does not apply to that star.
GalerkinProxy material_proxy(int degree, bool straight, int n, const Material* material);

// The columns of a dual-sourced Galerkin star that read natural boundary
// data: y[rows[e]] += vals[e] * x_local[cols[e]], with `rows` global
// indices of the range and `cols` indices into the ghosted local vector of
// the domain (the extended boundary cells, which hold the data). Each rank
// holds the entries of the boundary cells in its own ghost layers, whatever
// rank owns the row. `any` is true when some rank holds entries.
struct GalerkinBoundary {
    std::vector<PetscInt> rows, cols;
    std::vector<PetscScalar> vals;
    bool any = false;
};

// y += the boundary part of `b` applied to the ghosted local vector
// `xlocal` of the domain. Collective; does nothing unless b.any.
void apply_galerkin_boundary(const GalerkinBoundary& b, Vec xlocal, Vec y);

// The transpose: adds the boundary part of `b` transposed, applied to the
// global vector `y` (rows on any rank), to the cells outside the domain of
// the ghosted local vector `xlocal` (the copies of a cell each get the
// entries of their own rank: fold them with stag::detail::fold_outside()).
// Collective; does nothing unless b.any.
void apply_galerkin_boundary_transpose(const GalerkinBoundary& b, Vec y, Vec xlocal);

// Device tables of one axis for the sum-factorized cell integrals, per cell
// c of the axis's cell list and function kind (0 nodal, 1 edge): basis
// values at the cell's points, unwrapped storage index (the element index
// in the ghosted local vector), coordinate of the row in this rank's owned
// box (-1 when the function is not an owned dof row; assembly only) and
// whether the function is a dof (not natural data at a wall).
struct SfAxis {
    int pmax = 1, p1 = 1;
    Kokkos::View<int*, MemSpace> npt;  // [c]
    Kokkos::View<Real*, MemSpace> tab; // [((c * 2 + kind) * pmax + pt) * p1 + l]
    Kokkos::View<int*, MemSpace> raw;  // [(c * 2 + kind) * p1 + l]
    Kokkos::View<int*, MemSpace> rowc; // [(c * 2 + kind) * p1 + l]
    Kokkos::View<int*, MemSpace> dof;  // [(c * 2 + kind) * p1 + l]
    // Primal cells of the matrix-free kernel only: the two linear hats of
    // the cell's end vertices at its points, and their storage indices.
    Kokkos::View<Real*, MemSpace> hat; // [(c * pmax + pt) * 2 + e]
    Kokkos::View<int*, MemSpace> end;  // [c * 2 + e]
};

// The matrix-free Galerkin mass matrix of galerkin_star() (the dof part):
// the basis tables of the cells this rank owns (each source cell on one
// rank), the metric and material factors K_AB at their quadrature points,
// and a colouring of the cells so that cells of one colour write disjoint
// entries of the local vector. Built by galerkin_star() with a non-null
// `kernel` argument.
struct GalerkinMassKernel {
    int n = 1, p = 1, ns = 1, npair = 1, ncomp = 1;
    unsigned strata[3] = {0, 0, 0}; // source strata
    Real sign[3] = {1, 1, 1};       // row signs (1 without row signs)
    int pair[3][3] = {};
    int pmax[3] = {1, 1, 1};
    SfAxis ax[3];
    Kokkos::View<int*, MemSpace> cells; // three axis cell indices per cell, grouped by colour
    std::vector<long> cstart;           // first cell of each colour, and the cell count
    Kokkos::View<Real*, MemSpace> K;    // [cell][pt][pair]
    long kstride = 1;
    stag::detail::LocalLayout xl, yl;   // local layouts of the domain and range
    int xslot[3][stag::detail::max_components] = {}, yslot[3][stag::detail::max_components] = {};

    // out += S in on ghosted local arrays: S = D M from the domain layout
    // to the range layout, or with `transpose` S^T = M D from the range
    // layout to the domain layout. Sum the ghost entries of `out` with
    // DMLocalToGlobal(..., ADD_VALUES, ...).
    void apply(const Kokkos::View<const Scalar*, MemSpace>& in, const Kokkos::View<Scalar*, MemSpace>& out,
               bool transpose) const;
    // The mass matrix weighted by a 0-form (WeightedMass), for primal
    // sources without row signs; `vl` and `vslot` are the local layout and
    // the slot of the 0-forms on the primal vertices.
    //
    // The weight at the points, per cell in the order of K: the multilinear
    // interpolation of the vertex values `w`.
    [[nodiscard]] Kokkos::View<Real*, MemSpace> point_weights(const Kokkos::View<const Scalar*, MemSpace>& w,
                                                              const stag::detail::LocalLayout& vl, int vslot) const;
    // out += M[weight] in: apply() with K at each point times its weight.
    void apply_weighted(const Kokkos::View<const Real*, MemSpace>& weight, const Kokkos::View<const Scalar*, MemSpace>& in,
                        const Kokkos::View<Scalar*, MemSpace>& out) const;
    // out_v += the sum over the points of hat_v (e . K f), so that
    // sum_v w_v out_v = e^T M[w] f (ghost entries to sum).
    void density(const Kokkos::View<const Scalar*, MemSpace>& e, const Kokkos::View<const Scalar*, MemSpace>& f,
                 const Kokkos::View<Scalar*, MemSpace>& out, const stag::detail::LocalLayout& vl, int vslot) const;
    // out += the diagonal of D M, in the range layout (ghost entries to sum).
    void diagonal(const Kokkos::View<Scalar*, MemSpace>& out) const;
};

// Assembled Galerkin star from k-forms hosted on `source` (dofs in the
// layout of `xdm`) to the (n-k)-forms of the opposite complex on the same
// primal strata (rows in the layout of `ydm`), with `ncomp` fiber
// components:
//
//   (star a)_i = s_i sum_j (W_i, w W_j)_{L^2} a_j ,
//
// where W_j are the tensor-product mimetic Galerkin difference k-forms of
// odd degree `p` of the source complex (stag::detail::AxisBasis; p = 1 is
// the lowest-order Whitney basis), on the reference grid and pulled back by
// the map of the geometry, s_i = complement_sign of the source cell axes
// (the sign of the diagonal star), and w the material (1 when null): a
// scalar, or a tensor acting on the physical proxy `proxy` of the source
// forms. The integrals run over the source n-cells (primal n-cells, or dual
// n-cells, the reference dual boxes cut at the walls), with `q` Gauss
// points per axis on every piece of a cell between primal planes.
//
// Dual sources on bounded axes: the basis functions of the wall nodes are
// not dofs; they multiply the natural boundary data in the extended
// boundary cells. The matrix holds the linear part; when `boundary` is not
// null the columns that read the data are returned there. Where a basis
// function sits on wall nodes of two or three axes (an edge or corner of
// the domain, which holds no data), its value is extrapolated to degree p
// along all of those axes but the first from the boundary cells of the
// face normal to the first.
//
// Rows are those this rank owns; columns are global indices, so the star
// reaches p + 1 cells beyond the topology's ghost layers.
//
// Collective on the DM's communicator. Throws TypeError for a geometry
// without a structured reference grid, or an axis with fewer than p + 1
// cells.
//
// With `row_signs` false the rows are not multiplied by s_i: the result is
// the symmetric positive definite mass matrix M itself, and the star is
// D M with D = galerkin_row_signs().
//
// The Whitney basis (p = 1) merges the function of each dual wall node into
// that of the next node in (constant extension to the wall), unless
// `natural_walls` is true: then its wall nodes read natural data as those
// of the MGD bases do (the cross-paired star of order 2, whose cross
// pairing must commute with the dual d).
//
// With a non-null `kernel` nothing is assembled (the result is null): the
// matrix-free data of the dof part go to `kernel` (the boundary columns
// still go to `boundary`). Throws TypeError when the topology's ghost
// layers do not cover the basis functions of the owned cells (a stencil
// width of p + 2 is enough).
Mat galerkin_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q, int p,
                  const Material* material, GalerkinProxy proxy, MatType type, bool row_signs = true,
                  GalerkinBoundary* boundary = nullptr, bool natural_walls = false,
                  GalerkinMassKernel* kernel = nullptr);

// The 1D factor of galerkin_star() on a rectilinear axis without a
// material: the dense matrix int psi_i psi_j over the axis between the dof
// functions (nodal, or edge with `edge`) of degree p of the primal (dual
// false) or dual complex, with q Gauss points per piece; rows and columns
// are storage indices from 0, `size` of them (wrapped on periodic axes).
// The star of a stratum is the sign of its rows times the tensor product of
// these factors (edge along the axes the source cells span).
std::vector<Real> galerkin_axis_matrix(const stag::AxisGrid& g, bool dual, int p, int q, bool natural, bool edge,
                                       int& size);

// The row signs s_i of galerkin_star() from `source` k-forms, as the global
// vector `y` of `ydm` (the layout of the range): complement_sign of the axes
// of the source cell paired with each row.
void galerkin_row_signs(DM ydm, Complex source, int k, int ncomp, Vec y);

// The default number of Gauss points per axis for the Galerkin star of
// degree `p` on `geometry`: p + 1 on rectilinear geometries (exact without
// a material), p + 1 + r for CG coordinates of degree r, p + 4 for an
// analytic map.
int galerkin_default_points(const Geometry& geometry, int p = 1);

} // namespace declib::detail
