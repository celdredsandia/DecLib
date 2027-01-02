// Internal: averages of velocities and back, to fourth order: the velocity of a flux on a mapped grid, and the values that
// the adjoint fiber term pairs.
#pragma once

#include "declib/operators/linear_operator.hpp"

namespace declib {
class InteriorScheme;
}

namespace declib::detail {

// The extrusion interior product reads a flux X on a mapped grid as |f^| det J u^, with the reference face f^ and det J at
// its centre, while X is the integral of det J u^ over f^: the velocity u^ that it gets is second order. The map from X to
// the flux that gives it the average of u^ over f^ to fourth order, or null where that is not needed: on rectilinear
// grids, in 1D, for other vector fields, with a velocity order of 2, and for schemes that read X itself
// (ExtrusionOptions::geometric_carrier). Exterior values pass as they are.
//
// With q the average of det J u^ over f^ and g = 1 / det J, the average of g q is avg(g) q + sum_t cov(g, xi_t) dq/dxi_t,
// t the axes along f^; cov is the covariance over f^, and dq/dxi_t a difference of the faces beside f^ in its plane (one-sided
// at walls). Faces in a wall read faces in that wall alone, so no flux through a wall stays none.
OpPtr averaged_velocity(const SpacePtr& vector_space, const InteriorScheme& scheme);

// From values at the centres of cells of a periodic uniform grid to averages over the cells, 1 + d^2 / 24 along every axis
// with the second difference d^2, or with `inverse` back, 1 - d^2 / 24; each to fourth order. On every component of a form
// whose cells lie at the corners or are the cells of the grid. Symmetric.
OpPtr cell_averages(const SpacePtr& space, bool inverse);

} // namespace declib::detail
