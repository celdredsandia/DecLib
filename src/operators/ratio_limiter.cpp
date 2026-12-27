// The local range of a ratio, and the clip of a flux into it (RatioLimitedFlux), as stencil statements.
#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include <petscdmstag.h>

#include "declib/geometry/geometry.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"
#include "detail/petsc.hpp"
#include "operators/limiter_cells.hpp"

namespace declib {

namespace sm = stencil_math;

namespace detail {

std::shared_ptr<Form> cell_volumes(const SpacePtr& density)
{
    return std::make_shared<Form>(
        density->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components));
}

bool has_whole_cells_at_walls(const SpacePtr& density)
{
    if (density->cells().complex != Complex::Primal) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DECLIB_PETSC(DMStagGetBoundaryTypes(density->dm(), &bt[0], &bt[1], &bt[2]));
    for (int a = 0; a < density->manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

std::shared_ptr<Form> cell_volumes_outside(const SpacePtr& density)
{
    auto volume = cell_volumes(density);
    if (has_whole_cells_at_walls(density))
        volume->set_exterior_values([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
    return volume;
}

std::shared_ptr<Form> exterior_reference_volumes(const SpacePtr& density)
{
    const Geometry* reference = stag::reference_geometry(density->manifold().geometry());
    if (!reference) throw TypeError("exterior_reference_volumes: needs a structured mapped geometry");
    const FormFunction one = [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; };
    Form physical = density->zeros();
    physical.set_exterior_values(one, FieldKind::Components);
    auto ratio = std::make_shared<Form>(density->zeros());
    reference->de_rham_exterior(one, *ratio, ratio->exterior_vec_mut());
    // Entries without a cell outside the domain hold zero in both, and VecPointwiseDivide gives zero there.
    DECLIB_PETSC(VecPointwiseDivide(ratio->exterior_vec_mut(), ratio->exterior_vec(), physical.exterior_vec()));
    return ratio;
}

void check_walls(const WallFluxes& w, const SpacePtr& density, const std::string& who)
{
    const std::size_t k = w.axes.size();
    for (const auto* forms : {&w.high, &w.carrier, &w.entering, &w.entering_carrier}) {
        const bool all = forms == &w.entering || forms == &w.entering_carrier;
        if (forms->size() != (all && k > 1 ? k + 1 : k))
            throw TypeError(who + ": WallFluxes needs one flux of each kind for every axis with walls, and what enters "
                                  "across each of them and, with more than one, across any");
        for (const Expr& e : *forms)
            if (!e || !e.space()->same_type_as(*density))
                throw TypeError(who + ": the fluxes through walls are densities, " + to_string(density->type()) + "s");
    }
}

std::shared_ptr<const StencilOperator> local_bound(const Cells& c, const SpacePtr& density,
                                                   const std::shared_ptr<const Form>& volume, Extremum side,
                                                   const LocalRange& o, bool carried)
{
    const auto definition = [c, side, o, carried](Stencil& s) {
        const bool low = side == Extremum::Minimum;
        // The ratios before the step (k = 0) and of the low-order update (k = 1).
        const auto missing = [&](int k, const std::array<int, 3>& at) { // >= 0 where there is none
            return -(carried ? s.read(1 + k, c.cell(), at) : s.coefficient(1, c.cell(), at));
        };
        const auto value = [&](int k, const std::array<int, 3>& at) {
            if (!carried) return s.read(k, c.cell(), at) * s.coefficient(1, c.cell(), at);
            const StencilValue mu = s.read(1 + k, c.cell(), at);
            return s.read(k == 0 ? 0 : 3, c.cell(), at) / sm::select(-mu, s.constant(1), mu);
        };
        const auto wider_of = [&](const StencilValue& a, const StencilValue& b) { return low ? sm::min(a, b) : sm::max(a, b); };
        const std::array<int, 3> here{0, 0, 0};
        const StencilValue own = value(0, here);
        StencilValue bound = own, none = missing(0, here); // none >= 0 as long as no ratio was found
        const auto cover = [&](int k, const std::array<int, 3>& at) {
            const StencilValue v = value(k, at), gone = missing(k, at);
            if (!carried) {
                bound = k == 1 && at == here ? wider_of(bound, v) : wider_of(bound, sm::select(gone, own, v));
                return;
            }
            bound = sm::select(gone, bound, sm::select(none, v, wider_of(bound, v)));
            none = sm::min(none, gone);
        };
        std::array<int, 3> at{0, 0, 0};
        for (at[2] = c.n > 2 ? -1 : 0; at[2] <= (c.n > 2 ? 1 : 0); ++at[2])
            for (at[1] = c.n > 1 ? -1 : 0; at[1] <= (c.n > 1 ? 1 : 0); ++at[1])
                for (at[0] = -1; at[0] <= 1; ++at[0]) {
                    const int distance = std::abs(at[0]) + std::abs(at[1]) + std::abs(at[2]);
                    if (o.neighbourhood != RatioNeighbourhood::Block && distance > 1) continue;
                    if (o.neighbourhood == RatioNeighbourhood::Axis && distance > 0 && at[static_cast<std::size_t>(o.axis)] == 0) continue;
                    for (int k = distance > 0 ? 0 : 1; k < (o.low_order_range ? 2 : 1); ++k) cover(k, at);
                }
        if (o.entering) {
            const int first = (carried ? 3 : 1) + (o.low_order_range ? 1 : 0);
            const StencilValue in = s.read(first + 1, c.cell()), gone = -in;
            const StencilValue v = s.read(first, c.cell()) / sm::select(gone, s.constant(1), in);
            bound = sm::select(gone, bound, carried ? sm::select(none, v, wider_of(bound, v)) : wider_of(bound, v));
            if (carried) none = sm::min(none, gone);
        }
        if (o.outside) {
            const int flux = (carried ? 3 : 1) + (o.low_order_range ? 1 : 0) + (o.entering ? 2 : 0);
            const StencilValue closed = 0.5 - s.has_exterior(0);
            for (int b = 0; b < c.n; ++b) {
                if (o.axis >= 0 && b != o.axis) continue;
                for (int p = 0; p < 2; ++p) {
                    const std::array<int, 3> beyond = Cells::along(b, p == 0 ? -1 : 1);
                    // Zero where there is no wall.
                    const StencilValue measure = carried ? s.exterior(1, c.cell(), beyond) : s.coefficient_exterior(0, c.cell(), beyond);
                    const StencilValue content = s.exterior(0, c.cell(), beyond);
                    const StencilValue v = content / sm::select(-measure, s.constant(1), measure);
                    const StencilValue leaving = (p == 0 ? -1.0 : 1.0) * c.sign(b) * s.read(flux, c.face(b), c.face_at(b, p));
                    // >= 0 where nothing enters. The flux of alpha itself has the sign of what enters times -1, or of what
                    // leaves; without either, zeros may enter.
                    const StencilValue one = s.constant(1);
                    const StencilValue stays =
                        carried ? leaving
                                : sm::select(-content * content, sm::select(-leaving * s.read(0, c.cell()), -one, one), leaving * content);
                    const StencilValue gone = sm::select(closed, one, sm::select(-measure, one, sm::select(stays, one, -one)));
                    bound = sm::select(gone, bound, carried ? sm::select(none, v, wider_of(bound, v)) : wider_of(bound, v));
                    if (carried) none = sm::min(none, gone);
                }
            }
        }
        if (o.bounds == RatioBounds::Relaxed || o.bounds == RatioBounds::SmoothExtrema) {
            const StencilValue zero = s.constant(0);
            StencilValue wider = zero;
            for (int b = 0; b < c.n; ++b) {
                if (o.axis >= 0 && b != o.axis) continue;
                std::array<StencilValue, 5> v;
                for (int k = 0; k < 5; ++k) v[static_cast<std::size_t>(k)] = k == 2 ? own : value(0, Cells::along(b, k - 2));
                const auto second = [&](std::size_t k) { return v[k - 1] - 2.0 * v[k] + v[k + 1]; };
                // `inside` where the cells at the places first to last (0 to 4) exist, else zero.
                const auto where = [&](int first, int last, StencilValue inside) {
                    for (int k = first; k <= last; ++k)
                        if (k != 2 || carried) inside = sm::select(missing(0, Cells::along(b, k - 2)), zero, inside);
                    return inside;
                };
                StencilValue w;
                if (o.bounds == RatioBounds::Relaxed) {
                    w = sm::max(sm::max(where(0, 2, sm::abs(second(1))), where(1, 3, sm::abs(second(2)))),
                                where(2, 4, sm::abs(second(3))));
                } else {
                    // The formulas of RatioBounds::SmoothExtrema.
                    StencilValue rise = zero, fall = zero;
                    for (std::size_t k = 0; k < 4; ++k) {
                        rise = sm::max(rise, v[k + 1] - v[k]);
                        fall = sm::max(fall, v[k] - v[k + 1]);
                    }
                    const StencilValue least = sm::min(rise, fall);
                    const StencilValue mn = sm::min(sm::min(second(1), second(2)), second(3));
                    const StencilValue mx = sm::max(sm::max(second(1), second(2)), second(3));
                    w = where(0, 4, sm::min(sm::max(zero, low ? 2.0 * mn - mx : mn - 2.0 * mx), least));
                }
                wider = sm::max(wider, w);
            }
            bound = low ? bound - o.relaxation * wider : bound + o.relaxation * wider;
        }
        if (low && std::isfinite(o.lower)) bound = sm::max(bound, s.constant(o.lower));
        if (!low && std::isfinite(o.upper)) bound = sm::min(bound, s.constant(o.upper));
        if (carried) bound = sm::select(none, s.constant(0), bound) * s.read(2, c.cell());
        else bound = bound * s.coefficient(0, c.cell());
        s.assign(c.cell(), bound);
    };
    std::vector<std::shared_ptr<const Form>> coefficients;
    if (!carried) coefficients = {volume, std::make_shared<Form>(valuewise::divide(1, *volume))};
    std::vector<SpacePtr> inputs((carried ? 3 : 1) + (o.low_order_range ? 1 : 0) + (o.entering ? 2 : 0), density);
    if (o.outside) inputs.push_back(fluxes_of(density));
    return StencilOperator::create(inputs, density, definition, side == Extremum::Minimum ? "lower-bound" : "upper-bound",
                                   std::move(coefficients));
}

} // namespace detail

using detail::Cells;

namespace {

// The ratios that may leave a cell of the ratio r and the range [m, M] while a step takes 1 / (1 + band) of it at most.
std::pair<StencilValue, StencilValue> exported(const StencilValue& r, const StencilValue& m, const StencilValue& M, Real band)
{
    return {r - band * (M - r), r + band * (r - m)};
}

// A bound that is not there, as a number that a flux can multiply.
Real finite(Real bound) { return std::clamp(bound, Real(-1e150), Real(1e150)); }

// F with F / G clipped to [m, M], without the division; zero where G is.
StencilValue clipped(const StencilValue& F, const StencilValue& G, const StencilValue& m, const StencilValue& M)
{
    const StencilValue a = G * m, b = G * M;
    return sm::select(G, sm::select(-G, 0.0 * G, sm::min(sm::max(F, a), b)), sm::min(sm::max(F, b), a));
}

} // namespace

RatioLimitedFlux::RatioLimitedFlux(SpacePtr density, const RatioLimitedFluxOptions& options)
    : density_(std::move(density)), options_(options)
{
    const std::string who = "RatioLimitedFlux";
    const Cells c(density_, who);
    flux_ = detail::fluxes_of(density_);
    if (!(options_.lower < options_.upper)) throw TypeError(who + ": the lower bound must be below the upper bound");
    if (!(options_.relaxation >= 0)) throw TypeError(who + ": the relaxation must not be negative");
    if (!(options_.band >= 0)) throw TypeError(who + ": the band must not be negative");
    volume_ = detail::cell_volumes_outside(density_);
    outside_ = detail::has_whole_cells_at_walls(density_);
    one_ = detail::ones(density_);
    const bool global = options_.bounds == RatioBounds::Global;
    if (global) {
        if (!std::isfinite(options_.lower) && !std::isfinite(options_.upper))
            throw TypeError(who + ": RatioBounds::Global needs a finite lower or upper bound");
    } else {
        if (options_.bounds != RatioBounds::Local) {
            PetscInt width = 0;
            DECLIB_PETSC(DMStagGetStencilWidth(density_->dm(), &width));
            if (width < 2)
                throw TypeError(who + ": bounds that second differences widen need a topology stencil width of at least 2, got " +
                                std::to_string(width));
        }
        // One range for each axis that faces cross, or one for all where nothing in it depends on the axis.
        const bool axis = options_.neighbourhood == RatioNeighbourhood::Axis || options_.bounds != RatioBounds::Local;
        for (int b = 0; b < (axis ? c.n : 1); ++b)
            for (bool entering : {false, true}) {
                const detail::LocalRange range{options_.bounds, options_.neighbourhood, options_.relaxation, options_.lower,
                                               options_.upper,  false,                  axis ? b : -1,       entering,
                                               outside_};
                lower_[entering].push_back(detail::local_bound(c, density_, nullptr, Extremum::Minimum, range, true));
                upper_[entering].push_back(detail::local_bound(c, density_, nullptr, Extremum::Maximum, range, true));
            }
    }
    // (F, G, alpha, mu, lower and upper bounds) -> F clipped.
    const std::size_t bounds = lower_[0].size();
    std::vector<SpacePtr> in{flux_, flux_, density_, density_};
    in.insert(in.end(), 2 * bounds, density_);
    clip_ = StencilOperator::create(
        in, flux_,
        [c, o = options_, bounds](Stencil& s) {
            for (int b = 0; b < c.n; ++b) {
                const int k = bounds > 1 ? b : 0;
                const auto low = [&](int p) { return bounds ? s.read(4 + 2 * k, c.cell(), c.cell_at(b, p)) : s.constant(finite(o.lower)); };
                const auto high = [&](int p) { return bounds ? s.read(5 + 2 * k, c.cell(), c.cell_at(b, p)) : s.constant(finite(o.upper)); };
                const auto there = [&](int p) { return s.coefficient(0, c.cell(), c.cell_at(b, p)) - 0.5; };
                const StencilValue F = s.read(0, c.face(b)), G = s.read(1, c.face(b));
                // G passes from the cell at place `up` to that at `down`; beyond a wall there is none.
                const auto from = [&](int up, int down) {
                    const StencilValue mu = s.read(3, c.cell(), c.cell_at(b, up));
                    const StencilValue ratio = s.read(2, c.cell(), c.cell_at(b, up)) / sm::select(-mu, s.constant(1), mu);
                    const auto [m, M] = exported(ratio, low(up), high(up), o.band);
                    const StencilValue least = sm::min(sm::select(there(down), sm::max(m, low(down)), m), ratio);
                    const StencilValue most = sm::max(sm::select(there(down), sm::min(M, high(down)), M), ratio);
                    return sm::select(there(up), sm::select(-mu, s.constant(0), clipped(F, G, least, most)),
                                      clipped(F, G, low(down), high(down)));
                };
                s.assign(c.face(b), sm::select(c.sign(b) * G, from(0, 1), from(1, 0)));
            }
        },
        "clipped-ratio", {one_});
}

std::shared_ptr<const RatioLimitedFlux> RatioLimitedFlux::create(const SpacePtr& density, const RatioLimitedFluxOptions& options)
{
    return std::shared_ptr<const RatioLimitedFlux>(new RatioLimitedFlux(density, options));
}

Expr RatioLimitedFlux::operator()(const Expr& alpha, const Expr& high, const FluxCarrier& carrier) const
{
    return (*this)(alpha, high, carrier, WallFluxes{}).flux;
}

LimitedFluxes RatioLimitedFlux::operator()(const Expr& alpha, const Expr& high, const FluxCarrier& carrier,
                                           const WallFluxes& walls) const
{
    const auto check = [](const Expr& e, const SpacePtr& V, const char* what) {
        if (!e) throw TypeError(std::string("RatioLimitedFlux: needs ") + what);
        if (!e.space()->same_type_as(*V))
            throw TypeError(std::string("RatioLimitedFlux: ") + what + " is a " + to_string(e.space()->type()) + ", expected a " +
                            to_string(V->type()) + " of the limiter's grid");
    };
    check(alpha, density_, "the density");
    check(high, flux_, "the flux");
    check(carrier.flux, flux_, "the flux of the carrier");
    if (carrier.density) check(carrier.density, density_, "the carrier");
    detail::check_walls(walls, density_, "RatioLimitedFlux");
    const Expr mu = carrier.density ? carrier.density : Expr::parameter(volume_, "volume"), one = Expr::parameter(one_, "1");
    const std::size_t bounds = lower_[0].size(), open = walls.axes.size();
    std::vector<Expr> ranges;
    for (std::size_t b = 0; b < bounds; ++b) {
        std::vector<Expr> x{alpha, mu, one};
        // What enters across the axis of the range, or across any of them.
        Expr content, carried;
        if (options_.neighbourhood != RatioNeighbourhood::Axis && open > 0) {
            content = walls.entering.back();
            carried = walls.entering_carrier.back();
        }
        for (std::size_t j = 0; j < open; ++j)
            if (options_.neighbourhood == RatioNeighbourhood::Axis && walls.axes[j] == static_cast<int>(b)) {
                content = walls.entering[j];
                carried = walls.entering_carrier[j];
            }
        if (content) x.insert(x.end(), {content, carried});
        if (outside_) x.push_back(carrier.flux);
        ranges.push_back((*lower_[content ? 1 : 0][b])(x));
        ranges.push_back((*upper_[content ? 1 : 0][b])(x));
    }
    std::vector<Expr> x{high, carrier.flux, alpha, mu};
    x.insert(x.end(), ranges.begin(), ranges.end());
    LimitedFluxes out;
    out.flux = (*clip_)(x);
    if (open == 0) return out;

    // (alpha, mu, bounds, F and G through the walls across each axis) -> the sum of the clipped fluxes.
    x = {alpha, mu};
    x.insert(x.end(), ranges.begin(), ranges.end());
    for (std::size_t j = 0; j < open; ++j) x.insert(x.end(), {walls.high[j], walls.carrier[j]});
    const Cells c(density_, "RatioLimitedFlux");
    out.walls = (*StencilOperator::create(
        std::vector<SpacePtr>(x.size(), density_), density_,
        [c, o = options_, bounds, axes = walls.axes](Stencil& s) {
            const StencilValue mu = s.read(1, c.cell()), ratio = s.read(0, c.cell()) / sm::select(-mu, s.constant(1), mu);
            StencilValue sum = s.constant(0);
            for (std::size_t j = 0; j < axes.size(); ++j) {
                const int k = bounds > 1 ? axes[j] : 0, first = 2 + 2 * static_cast<int>(bounds + j);
                const StencilValue F = s.read(first, c.cell()), G = s.read(first + 1, c.cell());
                const StencilValue low = bounds ? s.read(2 + 2 * k, c.cell()) : s.constant(finite(o.lower));
                const StencilValue high = bounds ? s.read(3 + 2 * k, c.cell()) : s.constant(finite(o.upper));
                const auto [m, M] = exported(ratio, low, high, o.band);
                const StencilValue leaving = sm::select(-mu, s.constant(0), clipped(F, G, sm::min(m, ratio), sm::max(M, ratio)));
                sum += sm::select(G, leaving, clipped(F, G, low, high));
            }
            s.assign(c.cell(), sum);
        },
        "clipped-ratio at walls"))(x);
    return out;
}

} // namespace declib
