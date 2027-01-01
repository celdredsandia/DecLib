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

// The orientation of such a piece (BoundaryPair::sign), of a primal cell spanning `axes` beyond the low or high wall
// across `nb`.
Scalar boundary_piece_sign(unsigned axes, int nb, bool high, int n);

// The pairs whose cells this rank owns, for primal k-cells (0 <= k < n), on
// every non-periodic face. `dm` is any DMStag of the topology.
std::vector<BoundaryPair> boundary_pairs(DM dm, int n, int k);

// Fill the boundary data of a dual-hosted k-form on the extended cells that
// lie outside the domain along two or more axes (where walls meet), so that
// the dual exterior derivative across them agrees with the measure-weighted
// split of merged boundary cells (Form::set_boundary_values(g)), and copy
// them into the ghost region. `measure` is the ghosted local vector of the
// measures of the dual (k+1)-cells. Collective.
void fill_corner_ghosts(DM dm, Vec local, int k, Vec measure);

// The transpose of fill_corner_ghosts() without its ghost copy: given a
// covector on the cells of `local` (the corner cells this rank owns), adds
// what each corner cell received to the cells it was computed from (owned
// values, ghost values and face data, in `local`) and zeroes the corner
// cells. Fold the result with fold_outside() and DMLocalToGlobal(ADD_VALUES).
void fill_corner_ghosts_transpose(DM dm, Vec local, int k, Vec measure);

// The same as entries: local[row] += coef * (the covector before) [column], the columns the corner cells this rank owns
// (their own entries take them to zero).
struct CornerEntry {
    PetscInt row = 0, column = 0;
    Real coef = 0;
};
std::vector<CornerEntry> corner_ghosts_transpose(DM dm, int k, Vec measure);
// fill_corner_ghosts() as entries: local[row] = the sum of coef * local[column], the rows the corner cells this rank owns
// and the columns other cells.
std::vector<CornerEntry> corner_ghosts(DM dm, int k, Vec measure);

// Cells of a ghosted local vector outside the domain (natural boundary data
// one layer out, exterior values on the ghost layers beyond the walls). Each
// such cell is owned by one rank (the rank that owns its neighbour inside
// the domain), and other ranks or periodic images may hold copies.
//
// fold_outside(): sums the copies of every outside cell (the transpose of
// copying an owned cell to its copies) and gives every copy the sum, so the
// copies agree again. Collective.
void fold_outside(DM dm, Vec local);

// Gives every copy of an outside cell the value of the rank that owns it: natural boundary data written on the cells
// next to the rank's own cells, copied to the neighbouring ranks and the periodic images. Collective.
void share_outside(DM dm, Vec local);

// dst = src on the owned outside cells, 0 on their copies (other cells of dst untouched); with `plane` on the
// exterior cells.
void outside_canonical(DM dm, Vec dst, Vec src, bool plane = false);

// sum over owned outside cells of a_i b_i (copies counted once), over all ranks. Collective.
// With `plane` (exterior values), over the exterior cells: the outside cells and the cells in a boundary plane
// (see fold_exterior()).
Scalar outside_dot(DM dm, Vec a, Vec b, bool plane = false);

// y += alpha x on every outside cell of the local vectors (copies too); with `plane` on every exterior cell.
void outside_axpy(DM dm, Vec y, Scalar alpha, Vec x, bool plane = false);

// y *= alpha on every outside cell of the local vector; with `plane` on every exterior cell.
void outside_scale(DM dm, Vec y, Scalar alpha, bool plane = false);

// fold_outside() over the exterior cells: the outside cells and the cells inside the domain that lie in a
// boundary plane (index 0 or N along a bounded axis on which their stratum is not stored: the dual cells cut by
// the boundary, the primal cells in it), which hold exterior values too (Form::set_exterior_values()). For the
// exterior part of a covector. Collective.
void fold_exterior(DM dm, Vec local);

// Gives every copy of an exterior cell the value of the rank that owns it. Collective.
void share_exterior(DM dm, Vec local);

} // namespace declib::stag::detail
