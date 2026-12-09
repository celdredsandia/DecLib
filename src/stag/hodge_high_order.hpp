// Internal: the sparse direction of the high-order Hodge stars on
// rectilinear grids (HodgeScheme::HighOrder).
#pragma once

#include <array>
#include <vector>

#include <Kokkos_Core.hpp>
#include <petscdmstag.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/stag/axis_grid.hpp"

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

    // y = S x on global forms.
    void apply(const Form& x, Form& y) const;

    // Assembled matrix with rows in the layout of `ydm` and columns of `xdm`.
    Mat assemble(DM xdm, DM ydm, MatType type) const;
};

} // namespace declib::detail
