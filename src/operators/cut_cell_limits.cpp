#include "operators/cut_cell_limits.hpp"

#include <petscdmstag.h>

#include "declib/geometry/geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"

namespace declib::detail {

bool has_cut_cells(const FormSpace& space)
{
    if (space.cells().complex != Complex::Dual) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(space.dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < space.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

std::shared_ptr<const WallFlux> wall_fluxes(const SpacePtr& density, const InteriorScheme& scheme)
{
    const DiscreteManifold& M = density->manifold();
    auto axes = stag::axis_grids(M.geometry());
    if (!axes) axes = stag::reference_axis_grids(M.geometry());
    if (!axes || M.topology().stencil_width() < 3) return nullptr;
    for (int a = 0; a < M.dimension(); ++a) {
        const stag::AxisGrid& G = (*axes)[static_cast<std::size_t>(a)];
        if (!G.periodic && G.N < 3) return nullptr;
    }
    const auto* e = dynamic_cast<const ExtrusionScheme*>(&scheme);
    return WallFlux::create(density, e && e->options().reconstruction == Reconstruction::Upwind ? 2 : 3);
}

std::shared_ptr<const InteriorScheme> with_physical_densities(const std::shared_ptr<const InteriorScheme>& scheme,
                                                              const Geometry& geometry)
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(scheme.get());
    if (!e || e->options().geometric_carrier || !stag::reference_geometry(geometry)) return scheme;
    ExtrusionOptions o = e->options();
    o.geometric_carrier = true;
    return ExtrusionScheme::create(o);
}

LimitedFluxes ratio_limited_fluxes(const Expr& x, const Expr& alpha, const Expr& mu, const MixingRatio& mr,
                                   const std::shared_ptr<const InteriorScheme>& scheme,
                                   const std::shared_ptr<const WallFlux>& walls, bool picard)
{
    const SpacePtr V = alpha.space();
    // The caller checks that the scheme is an extrusion. A stored carrier moves with the scheme as it is; the ratio to
    // the volume is the physical density.
    std::shared_ptr<const InteriorScheme> s = mu ? scheme : with_physical_densities(scheme, V->manifold().geometry());
    ExtrusionOptions o = dynamic_cast<const ExtrusionScheme&>(*s).options();
    if (o.bound == FaceBound::Monotone) {
        // The ratio bounds the range; the carrier itself stays positive, as in the extrusion.
        o.bound = FaceBound::Positive;
        s = ExtrusionScheme::create(o);
    }
    const auto ik = InteriorProduct::create(x.space(), V, s);
    const auto flux = [&](const Expr& a) {
        const Expr F = (*ik)(x, a);
        return picard ? F.linearized(Linearization::Approximate) : F;
    };
    RatioLimitedFluxOptions r;
    r.bounds = o.ratio_bounds;
    r.neighbourhood = o.ratio_neighbourhood;
    r.band = o.ratio_band;
    r.relaxation = o.ratio_relaxation;
    r.lower = mr.lower;
    r.upper = mr.upper;
    const Expr high = flux(alpha);
    const FluxCarrier carrier{mu ? flux(mu) : x, mu};
    const WallFluxes w = !walls ? WallFluxes{}
                         : mu   ? walls->fluxes(x, alpha, high, mu, carrier.flux)
                                : walls->fluxes(x, alpha, high);
    return (*RatioLimitedFlux::create(V, r))(alpha, high, carrier, w);
}

} // namespace declib::detail
