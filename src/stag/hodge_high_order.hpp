// Internal: the sparse direction of the high-order Hodge stars on
// rectilinear grids (HodgeScheme::HighOrder).
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include <Kokkos_Core.hpp>
#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/stag/axis_grid.hpp"

namespace declib::ir {
class NodeBuilder;
} // namespace declib::ir

namespace declib::detail {

// y(c) = sign * |target c| * sum_{c'} (prod_a W_a(c_a, c'_a - c_a)) x(c') / |source c'|
// over the cells c' of the same stratum, with W_a a one-dimensional
// tensor-product factor per axis: the cell-average-to-point deconvolution
// along the axes the source cells span and, for the Full variant, the
// point-to-cell-average convolution along the others (identity otherwise).
//
// On a non-periodic axis the factor is symmetrically truncated: an edge
// (i, j) of the 1D stencil graph is kept only if both cells are regular
// (inside the domain and of the uniform width, centred where their
// neighbours expect them) and the weight of every removed edge moves to the
// diagonal. W_a then stays symmetric, strictly diagonally dominant with a
// positive diagonal, and reproduces constants; irregular cells keep only the
// diagonal (second-order) entry.
//
// On a shifted axis (stag::AxisLayout::ShiftedDual or ShiftedBoth) the rows
// next to each wall come from precomputed closure tables
// (hodge_closure_tables.hpp): symmetric, positive definite and exact for
// linear functions there, the wall vertex cell decoupled.
//
// HighOrderVariant::Sbp: the tables hold the full one-dimensional factors
// of the summation-by-parts star (hodge_sbp_tables.hpp), the edge factor
// A / h on the axes the source cells span and the vertex factor Hn h on the
// others, and the measures are not used (scaled = false). A dual-sourced
// Sbp star is built only on primal vertices (the inverse of the diagonal
// star of primal 0-forms): reciprocal vertex factors.
// One-dimensional factor of the Sbp star along an axis: the edge factor
// A / h (`edge`, rows over the N cells of the axis) or the vertex factor
// Hn h (radius 0, rows over its N + 1 vertices, N on a periodic axis), with
// the wall blocks of hodge_sbp_tables.hpp on a bounded axis and the interior
// stencil on a periodic one. Row i holds the weights of offsets -radius to
// radius at w[i * (2 radius + 1) + offset + radius].
struct SbpFactor {
    int radius = 0;
    int count = 0;
    std::vector<Scalar> w;
};
[[nodiscard]] SbpFactor sbp_factor(const stag::AxisGrid& g, int order, bool edge);

// The point reduction S^T Hc of the Sbp star along an axis: S maps edge
// integrals to point values at the points of the axis (on a bounded axis the
// low wall, the N dual vertices and the high wall; on a periodic one the N
// dual vertices) and Hc is their norm, so A = S^T Hc S. For each edge i,
// points[i] lists the (coordinate, S[j][i] Hc[j]) of the points j it reads;
// the weights of each edge sum to 1 (wall units, independent of h).
struct SbpPointFactor {
    std::vector<std::vector<std::pair<Real, Scalar>>> points;
};
[[nodiscard]] SbpPointFactor sbp_point_factor(const stag::AxisGrid& g, int order);

// The map S of the Sbp star along an axis, by point: on a bounded axis the
// low wall, the N cell centres and the high wall (N + 2 points), on a
// periodic one the N cell centres. Each point has its reference coordinate,
// its norm Hc (wall units, 1 in the interior) and the edges it reads with
// their weights S[point][edge]; `reads[i]` lists the (point, S[point][i]) of
// edge i. On a periodic axis point j is the centre of edge j and the edge
// indices of `edges` are unwrapped (j + offset, possibly outside [0, N)).
struct SbpPointMap {
    struct Point {
        Real x = 0;
        Scalar hc = 1;
        std::vector<std::pair<int, Scalar>> edges;
    };
    std::vector<Point> points;
    std::vector<std::vector<std::pair<int, Scalar>>> reads;
};
[[nodiscard]] SbpPointMap sbp_point_map(const stag::AxisGrid& g, int order);

// The Lame coefficients |J e_a| of an orthogonal map at P reference points
// (xi row-major P x n, lame row-major P x n).
using LameFunction = std::function<void(std::span<const Real> xi, std::span<Real> lame)>;

struct HighOrderStar {
    int dim = 0;
    int ncomp = 1;
    struct Row {
        unsigned axes = 0; // primal axes of the stratum (source and target)
        int stratum = 0;
        Scalar sign = 1;
        int radius[3] = {0, 0, 0};
        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemSpace> table[3];               // [global index][offset + radius]
        Kokkos::View<Scalar**, Kokkos::LayoutRight, MemSpace>::host_mirror_type host[3]; // the same on the host
    };
    std::vector<Row> rows;
    bool scaled = true; // multiply by |target| / |source| (false for Sbp, whose factors carry the lengths)
    // Ghosted local measure vectors of the target and source cells (not owned).
    Vec num = nullptr;
    Vec den = nullptr;

    // The star of `order` 4 or 6 and `variant` on k-forms hosted on `host` over `axes`.
    static HighOrderStar build(int n, Complex host, int k, int ncomp, int order, HighOrderVariant variant,
                               const std::array<stag::AxisGrid, 3>& axes);

    // The Sbp star on an orthogonal mapped geometry, assembled: on each
    // stratum the edge factors become S^T diag(Hc w) S with the metric weight
    // w = prod_{a not in E} L_a / prod_{a in E} L_a (E the axes the source
    // cells span, L the Lame coefficients) at every point of the tensor grid
    // of S points along E and vertices along the other axes, and the vertex
    // factors Hn h carry w too. Symmetric and positive (it is S^T D S with D
    // a positive diagonal); on rectilinear maps (L = 1) it is the Sbp star of
    // build(). `axes` are the reference axes; a dual-sourced star is built on
    // primal vertices only (the reciprocal diagonal).
    static HighOrderStar build_sbp_metric(int n, Complex host, int k, int ncomp, int order,
                                          const std::array<stag::AxisGrid, 3>& axes, const LameFunction& lame,
                                          DM xdm, DM ydm);

    // The assembled star of build_sbp_metric() (MATAIJKOKKOS), used by
    // apply() and assemble() when set.
    std::shared_ptr<_p_Mat> matrix;

    // y = S x on global forms.
    void apply(const Form& x, Form& y) const;

    // The statements of apply() (the stencil representation, src/ir/): per
    // stratum and component, the tensor-product sum with the per-axis
    // factors as tables (ir::Table) indexed by the global element index,
    // each term guarded where it reaches beyond a wall (its weight is zero
    // there). False for the assembled star of a mapped geometry (`matrix`).
    bool lower(ir::NodeBuilder& b, const std::string& what) const;

    // Assembled matrix with rows in the layout of `ydm` and columns of `xdm`.
    Mat assemble(DM xdm, DM ydm, MatType type) const;
};

} // namespace declib::detail
