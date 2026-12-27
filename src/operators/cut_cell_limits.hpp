#pragma once
// The fluxes of a density on dual cells that walls cut, with the bounds of a mixing ratio: what LieDerivative and
// InteriorProduct share.

#include <memory>

#include "declib/operators/composed.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/wall_flux.hpp"

namespace declib::detail {

// True if `space` is hosted on the dual complex of a grid with a non-periodic axis: walls cut its cells.
[[nodiscard]] bool has_cut_cells(const FormSpace& space);

// The fluxes through the walls of `density` that go with the extrusion `scheme` (the upwind reconstruction extrapolates
// linearly to outflow walls, as the closure of the Lie derivative does), or null where the grid is too small for them.
[[nodiscard]] std::shared_ptr<const WallFlux> wall_fluxes(const SpacePtr& density, const InteriorScheme& scheme);

// `scheme` with physical densities on mapped grids (ExtrusionOptions::geometric_carrier); itself elsewhere and for
// schemes that are no extrusion.
[[nodiscard]] std::shared_ptr<const InteriorScheme> with_physical_densities(const std::shared_ptr<const InteriorScheme>& scheme,
                                                                            const Geometry& geometry);

// The fluxes of alpha that x moves, clipped by the ratio to the carrier `mu`, or to the volume where it is empty
// (RatioLimitedFlux with the options of the extrusion `scheme` and the bounds of `mr`), and through `walls` (null:
// closed). `picard`: the fluxes before the clip have their approximate linearization.
[[nodiscard]] LimitedFluxes ratio_limited_fluxes(const Expr& x, const Expr& alpha, const Expr& mu, const MixingRatio& mr,
                                                 const std::shared_ptr<const InteriorScheme>& scheme,
                                                 const std::shared_ptr<const WallFlux>& walls, bool picard);

} // namespace declib::detail
