// Internal: the TRiSK weights R, W and Phi as COO matrices on 2D structured grids.
#pragma once

#include <vector>

#include <petscmat.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/trisk.hpp"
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

// The entries of W, in the order of trisk_w_coo(). `open`: the faces whose
// wall edges carry flux under twisted_on_primal (their columns are read).
std::vector<TriskWEntry> trisk_w_entries(const FormSpace& t1, const FormSpace& s1, bool metric,
                                         const std::vector<BoundaryRegion>& open = {});

// W: twisted 1-forms (columns, `t1`) to straight 1-forms (rows, `s1`), from
// the R of the same weights by the rule of Thuburn et al. (2009) applied cell
// by cell; walls enter as corners of zero weight.
TriskCoo trisk_w_coo(const FormSpace& t1, const FormSpace& s1, bool metric,
                     const std::vector<BoundaryRegion>& open = {});

// The weights phi_{c, e} of Phi: rows the twisted 2-cells c (`t2`), columns
// the edges e in the layout of `edges` (straight or twisted 1-forms; the
// paired spaces share their layout). Columns sum to 1.
TriskCoo trisk_phi_coo(const FormSpace& t2, const FormSpace& edges, bool metric);

// Gassmann's blended Phi: alpha times the combinatorial Phi plus (1 - alpha)
// times the combinatorial Phi of the straight 2-cells spread over the
// twisted 2-cells by area (|v ∩ c| / |v|, metric kites). Columns sum to 1.
TriskCoo trisk_blended_phi_coo(const FormSpace& t2, const FormSpace& edges, Real alpha);

// The diagonal Phi of a scheme: Metric and Blended as above, every other
// scheme the combinatorial one (Hollingsworth and Custom sum energies of the
// combinatorial Phi). Throws TypeError for a blend outside [0, 1].
TriskCoo trisk_scheme_phi_coo(const FormSpace& t2, const FormSpace& edges, const PhiOptions& o, const char* who);

// The Hollingsworth cross average on straight 1-forms (`s1`): each row
// averages the two parallel edges one row away across the edge's velocity
// (weights 1/2; a neighbour outside the domain is replaced by the edge).
TriskCoo trisk_cross_average_coo(const FormSpace& s1);

// The measures of the 2-cells of a 2-form space as a new global vector
// (read from the geometry; any geometry, also non-orthogonal maps).
Vec trisk_cell_measures(const FormSpace& v2);

// Checks the open faces of a TRiSK operator on the grid of `V` (TypeError for
// labels, periodic axes, and any open face under straight_on_primal, which
// is not implemented yet).
void require_open_supported(const FormSpace& V, const std::vector<BoundaryRegion>& open, const char* who);

// Assembles a copy of `coo` (rows in the layout of `ydm`, columns of `xdm`).
Mat assemble_trisk(DM ydm, DM xdm, const TriskCoo& coo, MatType type);

} // namespace declib::detail
