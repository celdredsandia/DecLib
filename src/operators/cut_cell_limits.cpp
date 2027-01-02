#include "operators/cut_cell_limits.hpp"

#include <petscdmstag.h>

#include "declib/geometry/geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/stencil.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "detail/petsc.hpp"
#include "operators/limiter_cells.hpp"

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

namespace {

// The part of a face value of the carrier that its FaceBound::Positive leaves, against the upwind value: the largest theta
// in [0, 1] that keeps G_up + theta (G - G_up) between zero and kappa G_up. In the inputs G and G_up, the fluxes.
std::shared_ptr<const StencilOperator> kept_by_positive_bound(const SpacePtr& density, Real kappa)
{
    const Cells c(density, "FaceBound::Positive");
    const SpacePtr flux = fluxes_of(density);
    return StencilOperator::create({flux, flux}, flux, [c, kappa](Stencil& s) {
        namespace sm = stencil_math;
        for (int b = 0; b < c.n; ++b) {
            const StencilValue G = s.read(0, c.face(b)), up = s.read(1, c.face(b)), one = s.constant(1);
            const StencilValue base = sm::abs(up), value = sm::select(up, G, -G);
            s.assign(c.face(b), sm::select(value, sm::select(kappa * base - value, one, (kappa - 1) * base / (value - base)),
                                           base / (base - value)));
        }
    }, "kept by the carrier's bound");
}

// The flux of alpha with a ratio `reference` before the clip, where the scheme `s` bounds the face values of the carrier
// (FaceBound::Positive), whose flux is G: the face ratio of the reference times G, and the deviation blended toward its
// upwind value as the carrier's is. That is what the kernel of the extrusion has on whole cells.
template <class Transport>
Expr with_bounded_carrier(const Expr& x, const Expr& alpha, const Expr& mu, const Expr& G, const MixingRatio& mr,
                          const ReferenceState& reference, const ExtrusionOptions& bounded, const Transport& transport)
{
    const SpacePtr V = alpha.space();
    ExtrusionOptions o = bounded, u;
    o.bound = FaceBound::None;
    u.reconstruction = Reconstruction::Upwind;
    u.velocity_order = o.velocity_order;
    u.geometric_carrier = o.geometric_carrier;
    const auto high = ExtrusionScheme::create(o), upwind = ExtrusionScheme::create(u);
    const auto product = [&](const std::shared_ptr<const InteriorScheme>& s, const Expr& a) {
        return transport(*InteriorProduct::create(x.space(), V, s), a);
    };
    const auto with_reference = [&](const std::shared_ptr<const InteriorScheme>& s) {
        return transport(*InteriorProduct::create(x.space(), V, s, MixingRatio{mr.carrier}, reference), alpha);
    };
    const Expr Gh = product(high, mu), Gu = product(upwind, mu), Fh = with_reference(high), Fu = with_reference(upwind);
    const Expr theta = (*kept_by_positive_bound(V, o.bound_kappa))({Gh, Gu});
    const auto blended = [&](const Expr& h, const Expr& l) { return l + valuewise::multiply(theta, h - l); };
    const Expr F = blended(Fh, Fu);
    if (o.velocity_order == 2) return F;
    // The bound clips the product correction of the carrier on its own: the reference moves with the flux that is left.
    Expr ratio;
    if (reference.face == ReferenceFace::Supplied) {
        ratio = Expr::parameter(*reference.face_values, "face ratios");
    } else {
        ExtrusionOptions c;
        c.centered_order = reference.face_order;
        c.geometric_carrier = o.geometric_carrier;
        const auto ik = InteriorProduct::create(x.space(), V, ExtrusionScheme::create(c));
        const Expr one = Expr::parameter(std::shared_ptr<const Form>(ones(x.space())), "unit flux");
        ratio = valuewise::divide((*ik)(one, Expr::parameter(*reference.form, "reference")),
                                  (*ik)(one, Expr::parameter(*reference.carrier, "reference carrier")));
    }
    return F + valuewise::multiply(ratio, G - blended(Gh, Gu));
}

} // namespace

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
    if (!mu && reference.form && o.bound != FaceBound::None) {
        // (The volume has nothing to bound; with a reference the bound would be one of the density.)
        o.bound = FaceBound::None;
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
    const FluxCarrier carrier{mu ? flux(mu) : x, mu};
    Expr high;
    if (!reference.form)
        high = flux(alpha);
    else if (!mu)
        high = transport(*InteriorProduct::create(x.space(), V, s, reference), alpha);
    else if (o.bound != FaceBound::None)
        high = with_bounded_carrier(x, alpha, mu, carrier.flux, mr, reference, o, transport);
    else
        high = transport(*InteriorProduct::create(x.space(), V, s, MixingRatio{mr.carrier}, reference), alpha);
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
