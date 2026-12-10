// Internal: the Galerkin Hodge star (Whitney and MGD mass matrices) on structured grids.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/geometry/material.hpp"
#include "declib/stag/axis_grid.hpp"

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
Mat galerkin_star(DM xdm, DM ydm, const Geometry& geometry, Complex source, int k, int ncomp, int q, int p,
                  const Material* material, GalerkinProxy proxy, MatType type, bool row_signs = true,
                  GalerkinBoundary* boundary = nullptr, bool natural_walls = false);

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
