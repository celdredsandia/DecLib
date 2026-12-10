// Internal: pairs of primal boundary cells and extended dual boundary cells
// on structured grids, used by the boundary Hodge star, pairing and inner
// product.
#pragma once

#include <vector>

#include <petscdmstag.h>
#include <petscvec.h>

#include "declib/core/types.hpp"

namespace declib::stag::detail {

// A primal k-cell lying in the boundary face normal to axis `nb` (low or
// high side), and the extended dual (n-1-k)-cell paired with it in that
// face. The primal cell spans `axes` and sits at element index `p`; the
// dual cell is stored on the stratum `axes | 1 << nb` at index `q`, one
// layer outside the domain on the low side.
struct BoundaryPair {
    int nb = 0;
    bool high = false;
    unsigned axes = 0;
    int p[3] = {0, 0, 0};
    int q[3] = {0, 0, 0};
    // Sign s of <tr a, b>_boundary = sum s a_p b_q, from discrete integration
    // by parts: <d a, b> = (-1)^(k+1) <a, d b> + <tr a, b>_boundary.
    Scalar sign = 1;
};

// The pairs whose cells this rank owns, for primal k-cells (0 <= k < n), on
// every non-periodic face. `dm` is any DMStag of the topology.
std::vector<BoundaryPair> boundary_pairs(DM dm, int n, int k);

// Copy the natural boundary data (one layer outside the domain) of the
// ghosted local vector `local` into its ghost region along the other axes
// (periodic images and neighbouring ranks), from the ranks that own the
// boundary cells. Collective.
void exchange_boundary_ghosts(DM dm, Vec local);

// Fill the boundary data of a dual-hosted k-form on the extended cells that
// lie outside the domain along two or more axes (where walls meet), so that
// the dual exterior derivative across them agrees with the measure-weighted
// split of merged boundary cells (Form::set_boundary_values(g)), and copy
// them into the ghost region. `measure` is the ghosted local vector of the
// measures of the dual (k+1)-cells. Collective.
void fill_corner_ghosts(DM dm, Vec local, int k, Vec measure);

} // namespace declib::stag::detail
