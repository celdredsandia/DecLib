// Internal: the cell data of a BoundaryFormSpace on structured grids, and
// the maps between domain forms and boundary forms.
#pragma once

#include <memory>
#include <vector>

#include <petscdm.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/boundary_space.hpp"
#include "declib/forms/form.hpp"
#include "stag/boundary.hpp"

namespace declib {

struct BoundaryFormSpace::Data {
    SpacePtr domain;      // the domain space of the same type
    int n = 0;            // dimension of the domain
    int kc = 0;           // dimension of the primal boundary cells indexing the values
    int r = 1;            // fiber rank
    bool primal = true;   // hosted on the primal complex
    PetscInt offset = 0;  // global index of the first local value

    // Pairs (primal boundary kc-cell, extended dual piece in one face) owned
    // by this rank, the value cell of each, and one pair of each cell.
    std::vector<stag::detail::BoundaryPair> pairs;
    std::vector<int> pair_cell;
    std::vector<int> cell_pair;

    // |sigma| and |sigma'| = sum_F |sigma'_F| per cell, |sigma'_F| per pair.
    std::vector<Real> primal_measure, dual_measure, piece_measure;

    // The space of forms on the domain whose primal cells the values sit on, and the places of the values in its
    // global vector (found on first use): forms/boundary_grid.hpp.
    SpacePtr grid;
    mutable std::shared_ptr<const void> grid_entries;

    DM dm = nullptr;
    Vec primal_vec = nullptr, dual_vec = nullptr;

    [[nodiscard]] std::size_t cells() const noexcept { return cell_pair.size(); }
    [[nodiscard]] PetscInt local_size() const noexcept { return static_cast<PetscInt>(cells()) * r; }
};

namespace detail {

// The boundary data of a BoundaryFormSpace.
[[nodiscard]] const BoundaryFormSpace::Data& boundary_data(const FormSpace& space);

// y = trace of x, for x in the primal-hosted domain space of y.
void trace_into(const Form& x, Form& y);

// x = zero extension of the trace values y.
void extend_into(const Form& y, Form& x);

// Global indices, in the domain space, of the cells behind each value of a
// primal-hosted boundary space.
[[nodiscard]] std::vector<PetscInt> trace_columns(const BoundaryFormSpace::Data& d);
// Those of the primal cell of each value, in a grid `dm` that has values on these cells.
[[nodiscard]] std::vector<PetscInt> value_columns(const BoundaryFormSpace::Data& d, DM dm);

// The transpose of writing natural boundary data on a dual-hosted form x
// (Form::set_boundary_values(g) on the faces, then the cells where walls
// meet derived from the faces and the owned values of x), applied to the
// data part of the covector w (a form of the space of x): adds the
// contribution of the owned values to `xbar` (its owned values, if not
// null) and sets `gbar` (a form of the boundary space, if not null) to the
// covector of g.
void natural_data_transpose(const Form& w, Form* xbar, Form* gbar);

// The transpose of reading the natural data of a dual-hosted form
// (Form::boundary_values()): x = the covector with zero owned values whose
// data part is, on each piece sigma'_F of a boundary dual cell, s_{sigma,F}
// g_sigma for the covector g (a form of the boundary space of x). Collective.
void natural_values_transpose(const Form& g, Form& x);

// The covector w (a form of a domain space) as the transpose of an operator
// that writes natural data of its result with derived corners
// (FormBoundaryWriter::mark()) reads it, into `out` (a ghosted local vector
// of w's DM): the owned and ghost values of w plus what its corner cells
// pass back to them (the transpose of the corner fill), and on the cells
// outside the domain the face data with that of the corners (zero there,
// copies agreeing). Without data, the values of w. Collective.
void written_data_covector(const Form& w, Vec out);
// The same as a form, whose data part is the one described. Collective.
[[nodiscard]] Form written_data_form(const Form& w);
// The owned values of w, without data.
[[nodiscard]] Form without_data(const Form& w);

// Whether natural boundary data of V have cells derived from the faces (dual
// k-forms, k <= n - 2, with two or more non-periodic axes).
[[nodiscard]] bool has_derived_corners(const FormSpace& V);

// A diagonal matrix with entries `diag` (a vector in the layout of `rows`).
[[nodiscard]] Mat diagonal_matrix(const FormSpace& rows, Vec diag, MatType type);

} // namespace detail

} // namespace declib
