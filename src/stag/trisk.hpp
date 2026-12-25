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

// The columns of W on the boundary flux slots under straight_on_primal with
// open faces: one slot per boundary vertex v and open face f, the extended
// boundary dual edge of v in f (the natural data of the twisted 1-forms,
// stored on the primal edge leaving v outward: `slot`, unwrapped). The rows
// are the owned wall edges e of f at v, with W_{e, slot} = D_T[v, slot]
// R[c(e), v] / D_S[c(e), e] for the cell c(e) next to e: the unique local
// weights that keep PV compatibility (d_S W = R d_T with the slot fluxes).
// At a corner of the box the two wall edges of c(e), one of them in the other
// face, take half of that each. Compatibility fixes only their sum; the equal
// shares are exact for a uniform flow across f.
// With `by_vertex`, the entries of every slot of the owned boundary vertices
// instead (rows possibly in the ghost region), grouped by slot.
struct TriskSlotEntry {
    trisk::Cell row, slot, vertex;
    trisk::Cell face_edge;  // the wall edge of f whose boundary datum of q is the coefficient (the row but for
                            // the edge of the other face at a corner)
    int axis = 0, side = 0; // the open face of the slot
    int outward = 1;        // D_T[v, slot]: the outward flux is outward * data
    int inc = 1;            // D_S[c(e), e]
    Real r = 0;             // R[c(e), v], or half of it at a corner
    Real v = 0;             // the weight
};
std::vector<TriskSlotEntry> trisk_w_slot_entries(const FormSpace& t1, const FormSpace& s1, bool metric,
                                                 const std::vector<BoundaryRegion>& open, bool by_vertex = false);

// The slot columns as local indices: rows in the ghosted local layout of the
// straight 1-forms, columns (the natural data) in that of the twisted ones.
struct TriskSlotLift {
    std::vector<int> row, col;
    std::vector<Real> w;
    [[nodiscard]] bool empty() const noexcept { return w.empty(); }
};
TriskSlotLift trisk_slot_lift(const FormSpace& t1, const FormSpace& s1, const std::vector<TriskSlotEntry>& entries);

// True if W on the grid of `t1` has slot columns (straight_on_primal with an
// open face); the same on every rank.
bool trisk_has_slots(const FormSpace& t1, const std::vector<BoundaryRegion>& open);

// y += the slot columns applied to the natural data of `x` (y global, rows
// owned), each entry scaled by `coef` (one per entry; null: 1). Collective:
// every rank calls it when trisk_has_slots(), also with no entries.
void add_slot_lift(const FormSpace& s1, const std::vector<int>& row, const std::vector<int>& col,
                   const std::vector<Real>& w, const Form& x, Vec y, const std::vector<PetscScalar>* coef = nullptr);

// The transpose of the slot columns: the natural-data part of the covector
// x (its owned values already set) from the covector y of the straight
// 1-forms. Collective, as add_slot_lift().
void slot_lift_transpose(const std::vector<int>& row, const std::vector<int>& col, const std::vector<Real>& w,
                         const Form& y, Form& x, const std::vector<PetscScalar>* coef = nullptr);

// TriskHalfCellFlux: twisted 2-forms (columns, `t2`) to twisted 1-forms
// (rows, `t1`), straight_on_primal. The rows of the first three edges of a
// line inward from a boundary vertex v have the weights -1, 2, -1 (uniform
// grid) times the incidence of the first edge in the cell of v.
TriskCoo trisk_half_cell_coo(const FormSpace& t2, const FormSpace& t1);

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
void require_phi_blend(const PhiOptions& o, const char* who);

// The Hollingsworth cross average on straight 1-forms (`s1`): each row
// averages the two parallel edges one row away across the edge's velocity
// (weights 1/2; a neighbour outside the domain is replaced by the edge).
TriskCoo trisk_cross_average_coo(const FormSpace& s1);

// The measures of the 2-cells of a 2-form space as a new global vector
// (read from the geometry; any geometry, also non-orthogonal maps).
Vec trisk_cell_measures(const FormSpace& v2);

// Checks the open faces of a TRiSK operator on the grid of `V` (TypeError for
// labels and periodic axes).
void require_open_supported(const FormSpace& V, const std::vector<BoundaryRegion>& open, const char* who);

// Assembles a copy of `coo` (rows in the layout of `ydm`, columns of `xdm`).
Mat assemble_trisk(DM ydm, DM xdm, const TriskCoo& coo, MatType type);

} // namespace declib::detail
