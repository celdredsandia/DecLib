#pragma once
// What the cells of forms on the dual complex miss where a wall cuts them, as stencil statements: the terms that close
// the Lie derivative there when the form has exterior values (inflow data).

#include "declib/operators/closed_walls.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/interior_product.hpp"

namespace declib::detail {

// A dual cell that a wall cuts has a face in the wall, a piece tau of one dimension less, which is no degree of freedom:
// d of a form misses it. Its value has the incidence s of tau with the cell.
//
// Where the velocity along the normal of the wall, extrapolated linearly from the two nearest targets, leaves the
// domain, the value on tau is extrapolated from the parallel targets inside. Where it enters (or rests), it comes from
// the exterior values, extrapolated to the wall from the three nearest cells beyond (the outer part of the cut cell the
// first of them where they extend across the wall). The velocities are the values of i_X on the forms with density 1 on
// one kind of cells. Rectilinear geometries, or the reference grid of a mapped one; a stencil width of 3. Zero where alpha has no exterior values.

// Whether the forms of `space` have cut cells and its grid the ghost layers and the geometry for these terms.
[[nodiscard]] bool has_cut_cell_closure(const FormSpace& space);

// The form to add to d t, t = i_X alpha by `scheme`: s t(tau). At the walls that `closed` marks the value on tau always
// comes from inside, and of n-forms nothing passes.
[[nodiscard]] Expr cut_cell_fluxes(const Expr& X, const Expr& alpha, const Expr& t, const InteriorScheme& scheme,
                                   const ClosedWalls* closed = nullptr);

// d alpha with its exterior values and the traces of alpha on the pieces tau: the owned values with s alpha(tau) added, as
// above, and the exterior values, d of those of alpha, with the trace from outside taken off, so that they hold d of alpha
// inside and outside the domain on each cut cell.
[[nodiscard]] Expr derivative_with_traces(const Expr& X, const Expr& alpha, const InteriorScheme& scheme);

} // namespace declib::detail
