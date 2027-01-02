#pragma once
// What the limiters of densities share (flux_limiter.cpp, ratio_limiter.cpp, wall_flux.cpp): the cells and faces of the
// twisted n-forms in the strata of the grid, and the local range of a ratio as stencil statements.

#include <array>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/forms/form.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/stencil.hpp"
#include "declib/stag/orientation.hpp"

namespace declib::detail {

// Where the cells and faces of the twisted n-forms sit in the grid's strata. A face crosses one axis b; the cells
// beside it are at positions 0 (low side of b) and 1 (high side), counted on along b in both directions.
struct Cells {
    int n = 0;
    unsigned full = 0;
    bool primal = true;

    Cells(const SpacePtr& density, const std::string& who)
    {
        if (!density) throw TypeError(who + ": needs a space of densities");
        const DiscreteManifold& M = density->manifold();
        n = M.dimension();
        if (density->type() != FormType{n, Orientation::Twisted, Bundle::scalar()})
            throw TypeError(who + ": needs scalar twisted " + std::to_string(n) + "-forms (densities), got " +
                            to_string(density->type()) + "s");
        if (M.topology().backend() != Backend::Stag) throw TypeError(who + ": needs a structured grid");
        full = (1u << n) - 1u;
        primal = density->cells().complex == Complex::Primal;
    }
    [[nodiscard]] unsigned cell() const { return primal ? full : 0u; }
    [[nodiscard]] unsigned face(int b) const { return primal ? full ^ (1u << b) : 1u << b; }
    // The incidence of a face across b with the cell on its low side (the cell's high face).
    [[nodiscard]] Scalar sign(int b) const { return stag::boundary_sign(full, b); }
    static std::array<int, 3> along(int b, int k)
    {
        std::array<int, 3> o{0, 0, 0};
        o[static_cast<std::size_t>(b)] = k;
        return o;
    }
    // From a face to the cell at position p, and from a cell to its face on side p (0 low, 1 high).
    [[nodiscard]] std::array<int, 3> cell_at(int b, int p) const { return along(b, primal ? p - 1 : p); }
    [[nodiscard]] std::array<int, 3> face_at(int b, int p) const { return along(b, primal ? p : p - 1); }
};

// The density with the value 1 in every cell.
[[nodiscard]] inline std::shared_ptr<Form> ones(const SpacePtr& V)
{
    auto f = std::make_shared<Form>(V->zeros());
    f->fill(1);
    return f;
}

[[nodiscard]] inline SpacePtr fluxes_of(const SpacePtr& density)
{
    const DiscreteManifold& M = density->manifold();
    return M.space(M.dimension() - 1, Orientation::Twisted);
}

// The cells |c|, as a density.
[[nodiscard]] std::shared_ptr<Form> cell_volumes(const SpacePtr& density);

// On a structured mapped geometry with walls: a density whose exterior values are the volumes of the reference grid over
// the physical ones, of the cells outside the domain and the parts of the cut cells there.
[[nodiscard]] std::shared_ptr<Form> exterior_reference_volumes(const SpacePtr& density);

// Refuses incomplete WallFluxes, and forms that are not densities of `density`.
void check_walls(const WallFluxes& walls, const SpacePtr& density, const std::string& who);

// The range of a ratio over a cell and its neighbours.
struct LocalRange {
    RatioBounds bounds = RatioBounds::Local;
    RatioNeighbourhood neighbourhood = RatioNeighbourhood::Star; // Axis: needs `axis`, the neighbours along it alone
    Real relaxation = 0.5;
    Real lower = -std::numeric_limits<Real>::infinity(), upper = std::numeric_limits<Real>::infinity();
    bool low_order_range = false; // cover the ratios of the low-order update too
    int axis = -1;         // the axis whose second differences widen the range, -1 for the widest of all
    bool entering = false; // cover the ratio of what enters through the walls of the cell too
    bool outside = false;  // whole cells: cover the ratios of the exterior values where they enter through a wall
};

// The widening of one side of a local range (`low` for the minimum) that RatioBounds::Relaxed or RatioBounds::SmoothExtrema
// makes of the five values v along an axis, v[2] the point's own, before the factor: zero where a value that it needs is
// missing, gone(k) >= 0.
template <class Gone>
[[nodiscard]] StencilValue widening(Stencil& s, RatioBounds bounds, bool low, const std::array<StencilValue, 5>& v, Gone&& gone)
{
    namespace sm = stencil_math;
    const StencilValue zero = s.constant(0);
    const auto second = [&](std::size_t k) { return v[k - 1] - 2.0 * v[k] + v[k + 1]; };
    // `inside` where the values at the places first to last (0 to 4) exist, else zero.
    const auto where = [&](int first, int last, StencilValue inside) {
        for (int k = first; k <= last; ++k)
            if (k != 2) inside = sm::select(gone(k), zero, inside);
        return inside;
    };
    if (bounds == RatioBounds::Relaxed)
        return sm::max(sm::max(where(0, 2, sm::abs(second(1))), where(1, 3, sm::abs(second(2)))), where(2, 4, sm::abs(second(3))));
    // The formulas of RatioBounds::SmoothExtrema.
    StencilValue rise = zero, fall = zero;
    for (std::size_t k = 0; k < 4; ++k) {
        rise = sm::max(rise, v[k + 1] - v[k]);
        fall = sm::max(fall, v[k] - v[k + 1]);
    }
    const StencilValue least = sm::min(rise, fall);
    const StencilValue mn = sm::min(sm::min(second(1), second(2)), second(3));
    const StencilValue mx = sm::max(sm::max(second(1), second(2)), second(3));
    return where(0, 4, sm::min(sm::max(zero, low ? 2.0 * mn - mx : mn - 2.0 * mx), least));
}

// True if cells of `density` that no wall cuts have a wall beside them: whole cells of a grid with a bounded axis.
[[nodiscard]] bool has_whole_cells_at_walls(const SpacePtr& density);

// The cells |c| with, on whole cells at walls, the volumes of the cells beyond as exterior values.
[[nodiscard]] std::shared_ptr<Form> cell_volumes_outside(const SpacePtr& density);

// The local bound of a cell on one side, as a density: m |c| or M |c| from (alpha[, alpha_L]) with the cells' measures
// `volume` and their inverses as coefficients, zero where there is no cell; or, `carried`, m mu_1 or M mu_1 from
// (alpha, mu_0, mu_1[, alpha_L]) with the carrier mu before and after the step. A cell without a positive carrier has
// no ratio and bounds nothing; a cell that finds no ratio at all gets the bound 0. With `entering` two more inputs,
// densities whose ratio is that of what enters through the walls (nothing enters where the second is not positive). With
// `outside` a last input, a flux: that of the carrier, whose sign says where the exterior values enter, or without
// `carried` the upwind flux of alpha itself, and the exterior values of mu_0, or of `volume`, are their measures.
[[nodiscard]] std::shared_ptr<const StencilOperator> local_bound(const Cells& c, const SpacePtr& density,
                                                                 const std::shared_ptr<const Form>& volume, Extremum side,
                                                                 const LocalRange& range, bool carried);

} // namespace declib::detail
