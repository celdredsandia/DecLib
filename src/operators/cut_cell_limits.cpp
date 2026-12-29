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
                                   const std::shared_ptr<const WallFlux>& walls, bool picard,
                                   const ReferenceState& reference)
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
    const auto transport = [&](const InteriorProduct& i, const Expr& a) {
        const Expr F = i(x, a);
        return picard ? F.linearized(Linearization::Approximate) : F;
    };
    const auto flux = [&](const Expr& a) { return transport(*ik, a); };
    RatioLimitedFluxOptions r;
    r.bounds = o.ratio_bounds;
    r.neighbourhood = o.ratio_neighbourhood;
    r.band = o.ratio_band;
    r.relaxation = o.ratio_relaxation;
    r.lower = mr.lower;
    r.upper = mr.upper;
    const Expr high = reference.form ? transport(*InteriorProduct::create(x.space(), V, s, MixingRatio{mr.carrier}, reference), alpha)
                                     : flux(alpha);
    const FluxCarrier carrier{mu ? flux(mu) : x, mu};
    const WallFluxes w = !walls ? WallFluxes{}
                         : mu   ? walls->fluxes(x, alpha, high, mu, carrier.flux)
                                : walls->fluxes(x, alpha, high);
    return (*RatioLimitedFlux::create(V, r))(alpha, high, carrier, w);
}

bool positive_with_reference(const InteriorScheme& scheme, const ReferenceState& reference)
{
    const auto* e = dynamic_cast<const ExtrusionScheme*>(&scheme);
    return reference.form && !reference.carrier && e && e->options().bound == FaceBound::Positive;
}

LimitedFluxes positive_fluxes(const Expr& x, const Expr& alpha, const std::shared_ptr<const InteriorScheme>& scheme,
                              const std::shared_ptr<const WallFlux>& walls, bool picard, const ReferenceState& reference)
{
    const SpacePtr V = alpha.space();
    ExtrusionOptions o = dynamic_cast<const ExtrusionScheme&>(*scheme).options();
    RatioLimitedFluxOptions r;
    r.bounds = RatioBounds::Global;
    r.lower = 0;
    r.band = o.bound_kappa - 1;
    o.bound = FaceBound::None;
    const Expr F = (*InteriorProduct::create(x.space(), V, ExtrusionScheme::create(o), reference))(x, alpha);
    const Expr high = picard ? F.linearized(Linearization::Approximate) : F;
    // The volume as a density of its own, whose flux is the velocity that the extrusion has on each face: on irregular
    // layouts it interpolates that of `x`.
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; };
    auto volume = std::make_shared<Form>(V->from_function(one, FieldKind::Components));
    volume->set_exterior_values(one, FieldKind::Components);
    const Expr mu = Expr::parameter(std::shared_ptr<const Form>(std::move(volume)), "volume");
    ExtrusionOptions c;
    c.velocity_order = o.velocity_order;
    c.geometric_carrier = o.geometric_carrier;
    const Expr G = (*InteriorProduct::create(x.space(), V, ExtrusionScheme::create(c)))(x, mu);
    return (*RatioLimitedFlux::create(V, r))(alpha, high, {G, mu}, walls ? walls->fluxes(x, alpha, high, mu, G) : WallFluxes{});
}

} // namespace declib::detail
