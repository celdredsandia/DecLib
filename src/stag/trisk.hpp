// Internal: the TRiSK weights R, W and Phi as COO matrices on 2D structured grids.
#pragma once

#include <vector>

#include <petscmat.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "stag/trisk_grid.hpp"

namespace declib::detail {

// COO entries with global row and column indices (rows owned by this rank).
struct TriskCoo {
    std::vector<PetscInt> ri, ci;
    std::vector<PetscScalar> v;
};

// R: twisted 2-forms (columns, `t2`) to straight 2-forms (rows, `s2`).
// Metric weights are the areas of the primal cell / dual cell
// intersections (the kites), combinatorial weights count kites as 1.
TriskCoo trisk_r_coo(const FormSpace& t2, const FormSpace& s2, bool metric);

// One entry of W: the row (an owned straight edge) and the column (a
// twisted edge, unwrapped, so within one cell of the row) as cells and as
// global indices, and the weight.
struct TriskWEntry {
    trisk::Cell row, col;
    PetscInt ri = 0, ci = 0;
    Real v = 0;
};

// The entries of W, in the order of trisk_w_coo().
std::vector<TriskWEntry> trisk_w_entries(const FormSpace& t1, const FormSpace& s1, bool metric);

// W: twisted 1-forms (columns, `t1`) to straight 1-forms (rows, `s1`), from
// the R of the same weights by the rule of Thuburn et al. (2009) applied cell
// by cell; walls enter as corners of zero weight.
TriskCoo trisk_w_coo(const FormSpace& t1, const FormSpace& s1, bool metric);

// The weights phi_{c, e} of Phi: rows the twisted 2-cells c (`t2`), columns
// the edges e in the layout of `edges` (straight or twisted 1-forms; the
// paired spaces share their layout). Columns sum to 1.
TriskCoo trisk_phi_coo(const FormSpace& t2, const FormSpace& edges, bool metric);

// The measures of the 2-cells of a 2-form space as a new global vector
// (read from the geometry; any geometry, also non-orthogonal maps).
Vec trisk_cell_measures(const FormSpace& v2);

// Assembles a copy of `coo` (rows in the layout of `ydm`, columns of `xdm`).
Mat assemble_trisk(DM ydm, DM xdm, const TriskCoo& coo, MatType type);

} // namespace declib::detail
