// Internal: the values of forms on the boundary as values on the grid.
//
// A form of a boundary space stores one value per primal boundary cell, without a grid of its own. Generated kernels
// address values by their place on the grid, so there these forms are fields on the primal cells of the domain with
// the same dimension, zero on the cells inside it.
#pragma once

#include <petscdm.h>
#include <petscvec.h>

#include "declib/forms/form_space.hpp"

namespace declib::detail {

// The space of forms on the domain whose cells the values of the boundary space B sit on, hosted on the primal complex.
[[nodiscard]] const SpacePtr& boundary_grid_space(const FormSpace& B);

// Writes `packed` (a global vector of B) into the ghosted local vector `local` of the grid space: the values on the
// boundary cells and zero on the other cells inside the domain. The entries outside the domain stay as they are.
// Collective.
void spread_boundary(const FormSpace& B, Vec packed, Vec local);

// Writes the values that `global` (a global vector of the grid space) has on the boundary cells into `packed`.
void gather_boundary(const FormSpace& B, Vec global, Vec packed);

} // namespace declib::detail
