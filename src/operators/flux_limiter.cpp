// Face values of cell values, their extrema over the neighbours, the flux limiter of Zalesak and the limited flux,
// written as stencil statements (StencilOperator) and graphs of them.
#include "declib/operators/flux_limiter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <string>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/stag/orientation.hpp"
#include "detail/petsc.hpp"
#include "operators/frozen_extrusion.hpp"
#include "operators/limiter_cells.hpp"
#include "stag/trisk_weno.hpp"

namespace declib {

namespace {

namespace sm = stencil_math;
using detail::Cells;
using detail::fluxes_of;
using detail::ones;

// 1 on the cells whose faces all exist, 0 on those a wall cuts (the dual cells around wall vertices).
std::shared_ptr<Form> whole_cells(const Cells& c, const SpacePtr& density, const SpacePtr& flux)
{
    const auto op = StencilOperator::create({flux}, density, [c](Stencil& s) {
        StencilValue v = s.constant(1);
        for (int b = 0; b < c.n; ++b)
            for (int p : {0, 1}) v *= s.read(0, c.face(b), c.face_at(b, p));
        s.assign(c.cell(), v);
    }, "whole-cells", {}, ComposedOptions{Evaluation::PerNode});
    auto out = std::make_shared<Form>(density->zeros());
    op->apply({ones(flux).get()}, *out);
    return out;
}

// Whether the cells that no wall cuts (whole = 1; the others have 0 and are in no WENO line) have one volume, up to
// round-off.
bool equal_volumes(const Form& volumes, const Form& whole)
{
    Vec x = nullptr;
    Real largest = 0, below = 0;
    DECLIB_PETSC(VecDuplicate(volumes.global_vec(), &x));
    DECLIB_PETSC(VecPointwiseMult(x, volumes.global_vec(), whole.global_vec()));
    DECLIB_PETSC(VecMax(x, nullptr, &largest));
    // The volumes less the largest one, 0 for cut cells.
    DECLIB_PETSC(VecAXPY(x, -largest, whole.global_vec()));
    DECLIB_PETSC(VecMin(x, nullptr, &below));
    DECLIB_PETSC(VecDestroy(&x));
    return !(largest > 0) || -below <= 1e-11 * largest;
}

// The ratio of the exterior values of a density (input a) and its carrier (input h) in the cell beyond a wall, at `beyond` from
// the point of the statement; `inside` where the density has none or the carrier is not positive there.
StencilValue entering_ratio(Stencil& s, const Cells& c, int a, int h, const std::array<int, 3>& beyond, const StencilValue& inside)
{
    const StencilValue measure = s.exterior(h, c.cell(), beyond);
    const StencilValue ratio = s.exterior(a, c.cell(), beyond) / sm::select(-measure, s.constant(1), measure);
    return sm::select(s.has_exterior(a) - 0.5, sm::select(-measure, inside, ratio), inside);
}

// The cutoff weights of TENO5 (Fu, Hu and Adams): delta_k d_k with delta_k = 0 where chi_k < C_T.
struct TenoRule {
    Real eps, cutoff, steepness;
    bool smooth;
    template <class Weight, std::size_t K>
    std::array<StencilValue, K> operator()(const std::array<Weight, K>& g, const std::array<StencilValue, K>& b) const
    {
        const StencilValue tau = sm::abs(b[0] - b[K - 1]);
        std::array<StencilValue, K> x, a;
        for (std::size_t k = 0; k < K; ++k) x[k] = 1.0 + tau / (eps + b[k]);
        StencilValue most = x[0], sum;
        for (std::size_t k = 1; k < K; ++k) most = sm::max(most, x[k]);
        for (std::size_t k = 0; k < K; ++k) {
            // The sixth power, of numbers up to 1.
            const StencilValue r = x[k] / most, cube = r * r * r;
            x[k] = cube * cube;
            sum = k == 0 ? x[k] : sum + x[k];
        }
        for (std::size_t k = 0; k < K; ++k) {
            const StencilValue chi = x[k] / sum;
            if (smooth) {
                const StencilValue power = sm::pow(chi, steepness);
                a[k] = g[k] * (power / (power + std::pow(cutoff, steepness)));
            } else
                a[k] = g[k] * sm::select(chi - cutoff, chi.stencil()->constant(1), chi.stencil()->constant(0));
        }
        return a;
    }
};

// The value at the face between places 2 and 3 of a line, read from place 2, with a limited slope in cell 2: half the slope
// times the cell's width is no more than the jump to either neighbour. `w` are the widths of the cells, none for equal ones.
StencilValue limited_value(SlopeLimiter kind, const std::array<StencilValue, 6>& q, const std::array<StencilValue, 6>* w)
{
    const StencilValue back = q[2] - q[1], ahead = q[3] - q[2], zero = q[2].stencil()->constant(0);
    // The least of the same sign, zero for different signs.
    const auto minmod = [&](const StencilValue& a, const StencilValue& b, const StencilValue& m) {
        return sm::max(zero, sm::min(sm::min(a, b), m)) + sm::min(zero, sm::max(sm::max(a, b), m));
    };
    // The one-sided differences as slopes times half the width of the cell.
    StencilValue before = 0.5 * back, after = 0.5 * ahead;
    if (w) {
        before = back * ((*w)[2] / ((*w)[1] + (*w)[2]));
        after = ahead * ((*w)[2] / ((*w)[2] + (*w)[3]));
    }
    StencilValue half;
    if (kind == SlopeLimiter::Superbee) {
        half = sm::max(zero, sm::max(sm::min(back, after), sm::min(before, ahead))) +
               sm::min(zero, sm::min(sm::max(back, after), sm::max(before, ahead)));
    } else if (kind == SlopeLimiter::Koren) {
        // The value there of the parabola with the means of the three cells.
        StencilValue middle = (before + 2.0 * after) / 3.0;
        if (w) {
            const StencilValue all = (*w)[1] + (*w)[2] + (*w)[3];
            middle = ((*w)[3] * before + ((*w)[1] + (*w)[2]) * after) / all;
        }
        half = minmod(back, ahead, middle);
    } else {
        // Its slope in the middle of cell 2.
        StencilValue middle = 0.5 * (before + after);
        if (w) {
            const StencilValue all = (*w)[1] + (*w)[2] + (*w)[3];
            middle = before + (after - before) * (((*w)[1] + 0.5 * (*w)[2]) / all);
        }
        half = minmod(back, ahead, middle);
    }
    return q[2] + half;
}

void require(const FormSpace& of, const SpacePtr& V, const char* what)
{
    if (!of.same_type_as(*V))
        throw TypeError(std::string("FluxLimiter: ") + what + " is a " + to_string(of.type()) + ", expected a " +
                        to_string(V->type()) + " of the limiter's grid");
}

void require(const Form& f, const SpacePtr& V, const char* what) { require(f.space(), V, what); }

} // namespace

std::shared_ptr<const StencilOperator> FaceValue::create(const SpacePtr& density, const FaceValueOptions& o)
{
    const std::string who = "FaceValue";
    const Cells c(density, who);
    const bool weno = o.reconstruction == FaceReconstruction::Weno, teno = o.reconstruction == FaceReconstruction::Teno,
               limited = o.reconstruction == FaceReconstruction::Limited, lines = weno || teno || limited;
    const int order = teno ? 5 : weno ? o.weno_order : 3;
    if (weno && order != 3 && order != 5)
        throw TypeError(who + ": the WENO order must be 3 or 5, got " + std::to_string(o.weno_order));
    if (weno || teno) {
        if (!(o.weno_epsilon > 0)) throw TypeError(who + ": the WENO epsilon must be positive");
        detail::trisk::require_weno_weights(o.weno_weights, who);
    }
    if (teno && (!(o.teno_epsilon > 0) || !(o.teno_cutoff > 0) || !(o.teno_cutoff < 1) || !(o.teno_steepness > 0)))
        throw TypeError(who + ": TENO needs a positive epsilon, a cutoff between 0 and 1 and a positive steepness");
    if (lines) {
        const int need = order == 5 ? 3 : 2;
        PetscInt width = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(density->dm(), &width));
        if (width < need)
            throw TypeError(who + ": " + (limited ? std::string("a limited slope") : (teno ? "TENO" : "WENO") + std::string(" of order ") + std::to_string(order)) +
                            " needs a topology stencil width of at least " + std::to_string(need) + ", got " + std::to_string(width));
    }
    const SpacePtr flux = fluxes_of(density);
    std::vector<std::shared_ptr<const Form>> coefficients;
    bool uniform = true; // the cells that no wall cuts have one width
    if (lines) {
        const auto volumes = detail::cell_volumes(density);
        uniform = equal_volumes(*volumes, *whole_cells(c, density, flux));
        coefficients.push_back(volumes);
    }
    // By axis with walls: the number of cells on the low and on the high side of each face, up to 4.
    std::array<std::array<std::vector<Scalar>, 2>, 3> cells;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetBoundaryTypes(density->dm(), &bt[0], &bt[1], &bt[2]));
    DECLIB_PETSC(DMStagGetGlobalSizes(density->dm(), &N[0], &N[1], &N[2]));
    for (int b = 0; b < c.n; ++b) {
        if (bt[b] == DM_BOUNDARY_PERIODIC) continue;
        for (PetscInt i = 0; i <= N[b]; ++i) {
            const PetscInt low = c.primal ? i : i + 1, high = N[b] - i;
            cells[static_cast<std::size_t>(b)][0].push_back(static_cast<Real>(std::min<PetscInt>(low, 4)));
            cells[static_cast<std::size_t>(b)][1].push_back(static_cast<Real>(std::min<PetscInt>(high, 4)));
        }
    }
    const auto definition = [c, o, weno, teno, limited, lines, order, uniform, cells](Stencil& s) {
        for (int b = 0; b < c.n; ++b) {
            const auto& count = cells[static_cast<std::size_t>(b)];
            const bool walls = !count[0].empty();
            const auto value = [&](int p) { return s.read(0, c.cell(), c.cell_at(b, p)); };
            // `inside` where at least k cells are on that side of the face (0 low, 1 high), else `v`.
            const auto with = [&](int side, int k, const StencilValue& inside, const StencilValue& v) {
                return walls ? sm::select(s.table(b, count[static_cast<std::size_t>(side)]) - (k - 0.5), inside, v) : inside;
            };
            const StencilValue low = value(0), high = value(1);
            const bool upwind = o.reconstruction != FaceReconstruction::Centered;
            const StencilValue from_low = c.sign(b) * s.read(1, c.face(b));
            // A face in a wall has one cell, and what enters there may have a value of its own.
            const auto beside = [&](const StencilValue& inside) {
                StencilValue at_low = high, at_high = low;
                if (o.inflow && upwind && walls && c.primal) {
                    at_low = sm::select(-from_low, high, entering_ratio(s, c, 2, 3, c.cell_at(b, 0), high));
                    at_high = sm::select(from_low, low, entering_ratio(s, c, 2, 3, c.cell_at(b, 1), low));
                }
                return with(0, 1, with(1, 1, inside, at_high), at_low);
            };
            if (!upwind) {
                s.assign(c.face(b), beside(0.5 * (low + high)));
                continue;
            }
            if (!lines) {
                s.assign(c.face(b), beside(sm::select(from_low, low, high)));
                continue;
            }
            // Positions of a line of six cells read from the upwind side, whose cell is at place 2.
            const auto side = [&](bool left) {
                const auto place = [left](int m) { return left ? m - 2 : 3 - m; };
                // `inside` where k cells are upwind of the face and m downwind, else v.
                const auto line = [&](int k, int m, const StencilValue& inside, const StencilValue& v) {
                    return with(left ? 0 : 1, k, with(left ? 1 : 0, m, inside, v), v);
                };
                std::array<StencilValue, 6> q, w;
                const bool cut = walls && !c.primal; // the first and the last cell are parts of cells
                const auto read = [&](int m) {
                    q[static_cast<std::size_t>(m)] = value(place(m));
                    if (!uniform || cut) w[static_cast<std::size_t>(m)] = s.coefficient(0, c.cell(), c.cell_at(b, place(m)));
                };
                for (int m = 1; m < 4; ++m) read(m);
                const auto of = [&](int k, bool equal) {
                    if (limited) return limited_value(o.slope_limiter, q, equal ? nullptr : &w);
                    const auto with_rule = [&](const auto& rule) {
                        return equal ? detail::trisk::face_of_candidates(k, q, q, rule) : detail::trisk::face_of_candidates(k, q, q, w, rule);
                    };
                    if (teno && k == 5)
                        return with_rule(TenoRule{o.teno_epsilon, o.teno_cutoff, o.teno_steepness, o.teno_cutoff_kind == TenoCutoff::Smooth});
                    return with_rule(detail::trisk::WenoRule{o.weno_epsilon, o.weno_weights});
                };
                // The formula with k cells upwind and m downwind, by the widths of the cells only where they differ.
                const auto formula = [&](int k, int m, const StencilValue& v) {
                    const int of_order = k == 3 ? 5 : 3;
                    const StencilValue there = line(k, m, of(of_order, uniform && !cut), v);
                    return uniform && cut ? line(k + 1, m + 1, of(of_order, true), there) : there;
                };
                StencilValue v = formula(2, 1, limited ? q[2] : 0.5 * (low + high));
                if (order == 5) {
                    for (int m : {0, 4}) read(m);
                    v = formula(3, 2, v);
                }
                return v;
            };
            s.assign(c.face(b), beside(sm::select(from_low, side(true), side(false))));
        }
    };
    std::vector<SpacePtr> inputs{density, flux};
    if (o.inflow) inputs.insert(inputs.end(), {density, density});
    return StencilOperator::create(inputs, flux, definition, "face-value", std::move(coefficients));
}

std::shared_ptr<const StencilOperator> NeighbourExtremum::create(const SpacePtr& density, Extremum which, bool inflow)
{
    const Cells c(density, "NeighbourExtremum");
    const bool enters = inflow && detail::has_whole_cells_at_walls(density);
    const auto definition = [c, which, enters](Stencil& s) {
        const StencilValue own = s.read(0, c.cell());
        StencilValue v = own;
        const auto cover = [&](const StencilValue& next) { v = which == Extremum::Minimum ? sm::min(v, next) : sm::max(v, next); };
        for (int b = 0; b < c.n; ++b)
            for (int k : {-1, 1}) {
                const auto next = Cells::along(b, k);
                cover(sm::select(s.coefficient(0, c.cell(), next) - 0.5, s.read(0, c.cell(), next), own));
                if (!enters) continue;
                // (Exterior values are zero, and so is their carrier, where there is no wall.)
                const StencilValue leaving = (k * c.sign(b)) * s.read(1, c.face(b), c.face_at(b, k < 0 ? 0 : 1));
                cover(sm::select(leaving, own, entering_ratio(s, c, 2, 3, next, own)));
            }
        s.assign(c.cell(), v);
    };
    std::vector<SpacePtr> inputs{density};
    if (inflow) inputs.insert(inputs.end(), {fluxes_of(density), density, density});
    return StencilOperator::create(inputs, density, definition,
                                   which == Extremum::Minimum ? "neighbour-minimum" : "neighbour-maximum", {ones(density)});
}

FluxLimiter::FluxLimiter(SpacePtr density) : density_(std::move(density))
{
    const Cells c(density_, "FluxLimiter");
    flux_ = fluxes_of(density_);
    // The sum over the faces of a cell of the parts of input `k` that leave it (sign 1) or enter it (sign -1).
    const auto passing = [c](Stencil& s, int k, Scalar sign) {
        StencilValue sum;
        for (int b = 0; b < c.n; ++b)
            for (int p : {0, 1}) {
                // Out of the cell: with d's sign on the high face (p = 1), against it on the low one.
                const StencilValue out = (sign * c.sign(b) * (p == 1 ? 1.0 : -1.0)) * s.read(k, c.face(b), c.face_at(b, p));
                const StencilValue part = sm::max(out, s.constant(0));
                sum = sum.stencil() ? sum + part : part;
            }
        return sum;
    };
    outflow_ = StencilOperator::create({flux_}, density_, [c, passing](Stencil& s) { s.assign(c.cell(), passing(s, 0, 1)); },
                                       "outflow");
    // R = min(1, room / P), 1 where nothing passes; `open` with a flux through the walls of the cell, or a source in it, too.
    const auto ratio = [c, passing](Scalar sign, bool open) {
        return [c, passing, sign, open](Stencil& s) {
            const StencilValue room = sm::max(sign * (s.read(0, c.cell()) - s.read(1, c.cell())), s.constant(0));
            StencilValue P = passing(s, 2, sign);
            if (open) P += sm::max(sign * s.read(3, c.cell()), s.constant(0));
            s.assign(c.cell(), sm::select(room - P, s.constant(1), room / P));
        };
    };
    loss_ = StencilOperator::create({density_, density_, flux_}, density_, ratio(1, false), "limiter-losses");
    gain_ = StencilOperator::create({density_, density_, flux_}, density_, ratio(-1, false), "limiter-gains");
    open_loss_ = StencilOperator::create({density_, density_, flux_, density_}, density_, ratio(1, true), "limiter-losses");
    open_gain_ = StencilOperator::create({density_, density_, flux_, density_}, density_, ratio(-1, true), "limiter-gains");
    // (A through the walls, R^-, R^+) -> theta there: the one cell that a wall has.
    wall_theta_ = StencilOperator::create({density_, density_, density_}, density_, [c](Stencil& s) {
        s.assign(c.cell(), sm::select(s.read(0, c.cell()), s.read(1, c.cell()), s.read(2, c.cell())));
    }, "wall-limiter-factors");
    // (A, R^-, R^+, cap) -> theta; beyond a wall there is no cell to protect.
    theta_ = StencilOperator::create(
        {flux_, density_, density_, flux_}, flux_,
        [c](Stencil& s) {
            for (int b = 0; b < c.n; ++b) {
                const auto at = [&](int k, int p) {
                    return sm::select(s.coefficient(0, c.cell(), c.cell_at(b, p)) - 0.5, s.read(k, c.cell(), c.cell_at(b, p)),
                                      s.constant(1));
                };
                const StencilValue up = c.sign(b) * s.read(0, c.face(b)); // the flux along b
                s.assign(c.face(b), sm::min(s.read(3, c.face(b)),
                                            sm::select(up, sm::min(at(1, 0), at(2, 1)), sm::min(at(1, 1), at(2, 0)))));
            }
        },
        "limiter-factors", {ones(density_)});
    unit_ = ones(density_);
    whole_ = ones(flux_);
    minus_ = std::make_unique<Form>(density_->zeros());
    plus_ = std::make_unique<Form>(density_->zeros());
    cap_ = std::make_unique<Form>(flux_->zeros());
}

FluxLimiter::~FluxLimiter() = default;

std::shared_ptr<const FluxLimiter> FluxLimiter::create(const SpacePtr& density)
{
    return std::shared_ptr<const FluxLimiter>(new FluxLimiter(density));
}

void FluxLimiter::factors(const Form& state, const Form* lower, const Form* upper, const Form& A, Form& theta) const
{
    require(state, density_, "the state");
    if (lower) require(*lower, density_, "the lower bound");
    if (upper) require(*upper, density_, "the upper bound");
    require(A, flux_, "the flux");
    require(theta, flux_, "theta");
    if (lower) loss_->apply({&state, lower, &A}, *minus_);
    if (upper) gain_->apply({&state, upper, &A}, *plus_);
    DECLIB_PETSC(VecCopy(theta.global_vec(), cap_->global_vec()));
    theta_->apply({&A, lower ? minus_.get() : unit_.get(), upper ? plus_.get() : unit_.get(), cap_.get()}, theta);
}

Expr FluxLimiter::factors(const Expr& state, const Expr& lower, const Expr& upper, const Expr& A, const Expr& largest) const
{
    return factors(state, lower, upper, A, Expr(), largest).flux;
}

LimitedFluxes FluxLimiter::factors(const Expr& state, const Expr& lower, const Expr& upper, const Expr& A, const Expr& walls,
                                   const Expr& largest) const
{
    require(*state.space(), density_, "the state");
    if (lower) require(*lower.space(), density_, "the lower bound");
    if (upper) require(*upper.space(), density_, "the upper bound");
    require(*A.space(), flux_, "the flux");
    if (walls) require(*walls.space(), density_, "the flux through the walls");
    if (largest) require(*largest.space(), flux_, "the largest factor");
    const auto share = [&](const StencilOperator& closed, const StencilOperator& open, const Expr& bound) {
        if (!bound) return Expr::parameter(std::shared_ptr<const Form>(unit_), "1");
        return walls ? open({state, bound, A, walls}) : closed({state, bound, A});
    };
    const Expr minus = share(*loss_, *open_loss_, lower), plus = share(*gain_, *open_gain_, upper);
    LimitedFluxes theta;
    theta.flux = (*theta_)({A, minus, plus, largest ? largest : Expr::parameter(std::shared_ptr<const Form>(whole_), "1")});
    if (walls) theta.walls = (*wall_theta_)({walls, minus, plus});
    return theta;
}

LimitedExchange FluxLimiter::limit(const Expr& state, const Expr& lower, const Expr& upper, const Expr& A,
                                   const CellExchange& exchange, const Expr& largest) const
{
    require(*state.space(), density_, "the state");
    if (lower) require(*lower.space(), density_, "the lower bound");
    if (upper) require(*upper.space(), density_, "the upper bound");
    require(*A.space(), flux_, "the flux");
    if (exchange.losses) require(*exchange.losses.space(), density_, "the loss");
    if (exchange.gains) require(*exchange.gains.space(), density_, "the gain");
    if (largest) require(*largest.space(), flux_, "the largest factor");
    // What a source takes counts as a flux out of the cell, and what it brings as one into it.
    const auto share = [&](const Expr& bound, const Expr& out, const StencilOperator& closed, const StencilOperator& open) {
        if (!bound) return Expr::parameter(std::shared_ptr<const Form>(unit_), "1");
        return (out ? open({state, bound, A, out}) : closed({state, bound, A})).frozen();
    };
    LimitedExchange r;
    r.loss_factors = share(lower, exchange.losses, *loss_, *open_loss_);
    r.gain_factors = share(upper, exchange.gains ? -exchange.gains : Expr(), *gain_, *open_gain_);
    r.theta = (*theta_)({A, r.loss_factors, r.gain_factors,
                         largest ? largest : Expr::parameter(std::shared_ptr<const Form>(whole_), "1")}).frozen();
    r.flux = valuewise::multiply(r.theta, A);
    if (exchange.losses) r.losses = lower ? valuewise::multiply(r.loss_factors, exchange.losses) : exchange.losses;
    if (exchange.gains) r.gains = upper ? valuewise::multiply(r.gain_factors, exchange.gains) : exchange.gains;
    return r;
}

void FluxLimiter::outflow(const Form& F, Form& out) const
{
    require(F, flux_, "the flux");
    require(out, density_, "the outflow");
    outflow_->apply({&F}, out);
}

DonorCellFlux::DonorCellFlux(const SpacePtr& density, int substeps)
    : density_(density), substeps_(substeps), limiter_(FluxLimiter::create(density))
{
    if (substeps < 1) throw TypeError("DonorCellFlux: needs at least one substep");
    const Cells c(density, "DonorCellFlux");
    flux_ = limiter_->fluxes();
    d_ = ExteriorDerivative::create(flux_);
    volume_ = detail::cell_volumes_outside(density);
    FaceValueOptions upwind;
    upwind.inflow = detail::has_whole_cells_at_walls(density);
    upwind_ = FaceValue::create(density, upwind);
    ratio_ = StencilOperator::create({density, density}, density, [c](Stencil& s) {
        const StencilValue mu = s.read(1, c.cell());
        s.assign(c.cell(), sm::select(-mu, s.constant(0), s.read(0, c.cell()) / sm::select(-mu, s.constant(1), mu)));
    }, "ratio-to-carrier");
    // (outflow, mu_0, mu_1) -> the outflow over the least the cell holds, -1 where that is nothing.
    number_ = StencilOperator::create({density, density, density}, density, [c](Stencil& s) {
        const StencilValue out = s.read(0, c.cell()), least = sm::min(s.read(1, c.cell()), s.read(2, c.cell()));
        s.assign(c.cell(), sm::select(-out, s.constant(0),
                                      sm::select(-least, s.constant(-1), out / sm::select(-least, s.constant(1), least))));
    }, "outflow-number", {}, ComposedOptions{Evaluation::PerNode});
}

std::shared_ptr<const DonorCellFlux> DonorCellFlux::create(const SpacePtr& density, int substeps)
{
    return std::shared_ptr<const DonorCellFlux>(new DonorCellFlux(density, substeps));
}

Expr DonorCellFlux::face_value(const Expr& alpha, const ScalarExpr& dt, const FluxCarrier& carrier) const
{
    require(*alpha.space(), density_, "the density");
    if (!carrier.flux) throw TypeError("DonorCellFlux: needs the flux of the carrier");
    require(*carrier.flux.space(), flux_, "the carrier's flux");
    if (carrier.density) require(*carrier.density.space(), density_, "the carrier");
    const ScalarExpr part = dt / Scalar(substeps_);
    Expr a = alpha, mu = carrier.density ? carrier.density : Expr::parameter(volume_, "volume"), sum, moved;
    const Expr held = mu;
    if (substeps_ > 1) moved = part * (*d_)(carrier.flux);
    for (int k = 0; k < substeps_; ++k) {
        std::vector<Expr> x{(*ratio_)({a, mu}), carrier.flux};
        if (upwind_->num_inputs() > 2) x.insert(x.end(), {alpha, held}); // what enters through walls
        const Expr face = (*upwind_)(x);
        sum = sum ? sum + face : face;
        if (k + 1 == substeps_) break;
        a = a - part * (*d_)(valuewise::multiply(face, carrier.flux));
        mu = mu - moved;
    }
    return substeps_ == 1 ? sum : sum / Scalar(substeps_);
}

Expr DonorCellFlux::operator()(const Expr& alpha, const ScalarExpr& dt, const FluxCarrier& carrier) const
{
    return valuewise::multiply(face_value(alpha, dt, carrier), carrier.flux);
}

int DonorCellFlux::substeps_needed(const Form& carrier_flux, Real dt, const Form* carrier) const
{
    require(carrier_flux, flux_, "the carrier's flux");
    if (carrier) require(*carrier, density_, "the carrier");
    const Form& mu = carrier ? *carrier : *volume_;
    Form moved = carrier_flux.copy(), out = density_->zeros(), after = density_->zeros(), number = density_->zeros();
    moved.scale(dt);
    limiter_->outflow(moved, out);
    d_->apply(moved, after);
    after.scale(-1);
    after.axpy(1, mu);
    number_->apply({&out, &mu, &after}, number);
    PetscReal most = 0, least = 0;
    DECLIB_PETSC(VecMax(number.global_vec(), nullptr, &most));
    DECLIB_PETSC(VecMin(number.global_vec(), nullptr, &least));
    if (least < 0) throw Error("DonorCellFlux: the step takes all of the carrier out of a cell; reduce the time step");
    if (!(most < 1e9)) throw Error("DonorCellFlux: the step moves more than 1e9 times what a cell holds");
    return std::max(1, static_cast<int>(std::ceil(most * (1 - 1e-12))));
}

namespace {

// Zalesak's equation (14) for the correction A, the state alpha_L and what its values are measured by (the volumes, or
// the carrier after the step): 0 where A runs down the gradient between its two cells and down that of the next pair on
// one side, else 1. Pairs without two cells, or with a cell without a positive measure, have no gradient.
std::shared_ptr<const StencilOperator> prelimiter(const Cells& c, const SpacePtr& density)
{
    const auto definition = [c](Stencil& s) {
        for (int b = 0; b < c.n; ++b) {
            const auto measure = [&](int p) { return s.read(2, c.cell(), c.cell_at(b, p)); };
            const auto value = [&](int p) { return s.read(1, c.cell(), c.cell_at(b, p)) / sm::select(-measure(p), s.constant(1), measure(p)); };
            // The rise of the values from the cell at place p to the next one.
            const auto rise = [&](int p) {
                return sm::select(-measure(p), s.constant(0), sm::select(-measure(p + 1), s.constant(0), value(p + 1) - value(p)));
            };
            const StencilValue A = c.sign(b) * s.read(0, c.face(b));
            const auto down = [&](int p, const StencilValue& inside) { // `inside` where A (rise) < 0, else 1
                return sm::select(A * rise(p), s.constant(1), inside);
            };
            s.assign(c.face(b), down(0, sm::min(down(-1, s.constant(0)), down(1, s.constant(0)))));
        }
    };
    return StencilOperator::create({fluxes_of(density), density, density}, fluxes_of(density), definition, "prelimiter");
}

} // namespace

LimitedFlux::LimitedFlux(const SpacePtr& density, const LimitedFluxOptions& options, ComposedOptions evaluation)
    : options_(options), limiter_(FluxLimiter::create(density))
{
    const std::string who = "LimitedFlux";
    const Cells c(density, who);
    if (options_.neighbourhood == RatioNeighbourhood::Axis)
        throw TypeError(who + ": a cell has one pair of bounds for all its axes: the neighbourhood must be Star or Block");
    if (!(options_.lower < options_.upper)) throw TypeError(who + ": the lower bound must be below the upper bound");
    if (!(options_.relaxation >= 0)) throw TypeError(who + ": the relaxation must not be negative");
    if (options_.passes < 1) throw TypeError(who + ": the limiter needs at least one pass");
    if (options_.prelimit) {
        PetscInt width = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(density->dm(), &width));
        if (width < 2) throw TypeError(who + ": the prelimiter needs a topology stencil width of at least 2, got " + std::to_string(width));
        steepening_ = prelimiter(c, density);
    }
    volume_ = detail::cell_volumes_outside(density);
    outside_ = detail::has_whole_cells_at_walls(density);
    if (options_.bounds == RatioBounds::Global) {
        if (!std::isfinite(options_.lower) && !std::isfinite(options_.upper))
            throw TypeError(who + ": RatioBounds::Global needs a finite lower or upper bound");
        if (options_.low_order_range)
            throw TypeError(who + ": RatioBounds::Global has no local range that the low-order update could widen");
    } else {
        if (options_.bounds != RatioBounds::Local) {
            PetscInt width = 0;
            DECLIB_PETSC(DMStagGetStencilWidth(density->dm(), &width));
            if (width < 2)
                throw TypeError(who + ": bounds that second differences widen need a topology stencil width of at least 2, got " +
                                std::to_string(width));
        }
        detail::LocalRange range{options_.bounds, options_.neighbourhood, options_.relaxation, options_.lower,
                                 options_.upper,  options_.low_order_range};
        range.outside = outside_;
        const auto bound = [&](Extremum side, bool carried) {
            return detail::local_bound(c, density, volume_, side, range, carried);
        };
        for (bool carried : {false, true}) {
            range.entering = false;
            lower_[carried] = bound(Extremum::Minimum, carried);
            upper_[carried] = bound(Extremum::Maximum, carried);
            if (c.primal) continue; // no wall cuts these cells
            range.entering = true;
            open_lower_[carried] = bound(Extremum::Minimum, carried);
            open_upper_[carried] = bound(Extremum::Maximum, carried);
        }
        // Of deviations, whose ranges the bounds of the values do not cut.
        range.entering = false;
        range.lower = -std::numeric_limits<Real>::infinity();
        range.upper = std::numeric_limits<Real>::infinity();
        for (bool carried : {false, true}) {
            deviation_lower_[carried] = bound(Extremum::Minimum, carried);
            deviation_upper_[carried] = bound(Extremum::Maximum, carried);
        }
        range.entering = true;
        for (bool carried : {false, true}) {
            if (c.primal) continue;
            open_deviation_lower_[carried] = bound(Extremum::Minimum, carried);
            open_deviation_upper_[carried] = bound(Extremum::Maximum, carried);
        }
    }
    steps_ = GlobalSpace::create(density->manifold_ptr(), 1);
    d_ = ExteriorDerivative::create(fluxes());
    for (const FluxCarrierKind kind : {FluxCarrierKind::None, FluxCarrierKind::Volume, FluxCarrierKind::Density}) {
        const Expr a = Expr::argument(densities(), "alpha"), L = Expr::argument(fluxes(), "low"),
                   H = Expr::argument(fluxes(), "high"), dt = Expr::argument(steps_, "dt");
        std::vector<Expr> arguments{a, L, H, dt};
        FluxCarrier carrier;
        if (kind != FluxCarrierKind::None) arguments.push_back(carrier.flux = Expr::argument(fluxes(), "carrier_flux"));
        if (kind == FluxCarrierKind::Density) arguments.push_back(carrier.density = Expr::argument(densities(), "carrier"));
        const auto k = static_cast<std::size_t>(kind);
        flux_[k] = ComposedOperator::create((*this)(a, L, H, dt, carrier), arguments, "limited-flux", evaluation);
        blend_[k] = ComposedOperator::create(blend(a, L, H, dt, carrier), arguments, "limited-flux-blend", evaluation);
    }
}

LimitedFlux::~LimitedFlux() = default;

std::shared_ptr<const LimitedFlux> LimitedFlux::create(const SpacePtr& density, const LimitedFluxOptions& options,
                                                       ComposedOptions evaluation)
{
    return std::shared_ptr<const LimitedFlux>(new LimitedFlux(density, options, evaluation));
}

std::pair<LimitedFluxes, Expr> LimitedFlux::limit(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                                  const FluxCarrier& carrier, const WallFluxes& walls,
                                                  const FluxReference& reference) const
{
    require(*alpha.space(), densities(), "the density");
    require(*low.space(), fluxes(), "the low-order flux");
    require(*high.space(), fluxes(), "the high-order flux");
    if (carrier.density && !carrier.flux) throw TypeError("LimitedFlux: the density of a carrier needs its flux");
    detail::check_walls(walls, densities(), "LimitedFlux");
    const std::size_t axes = walls.axes.size();
    if (axes > 0 && Cells(densities(), "LimitedFlux").primal)
        throw TypeError("LimitedFlux: no wall cuts primal cells; the fluxes there are values of their faces");
    const bool carried = static_cast<bool>(carrier.flux);
    Expr before = Expr::parameter(volume_, "volume");
    if (carrier.density) {
        require(*carrier.density.space(), densities(), "the carrier");
        before = carrier.density;
    }
    // With a reference state the limiter works with the deviation from it.
    Expr values = alpha, entering = axes > 0 ? walls.entering.back() : Expr(), balanced_through;
    if (reference.density) {
        if (!reference.flux) throw TypeError("LimitedFlux: a reference state needs its flux");
        require(*reference.density.space(), densities(), "the reference state");
        require(*reference.flux.space(), fluxes(), "the flux of the reference state");
        detail::check_walls(reference.walls, densities(), "LimitedFlux");
        if (reference.walls.axes != walls.axes)
            throw TypeError("LimitedFlux: a reference state needs its fluxes through the walls (WallFlux::reference()) where "
                            "the density has them, and none elsewhere");
        values = detail::combination_with_data({1, -1}, {alpha, reference.density});
        if (axes > 0) entering = entering - reference.walls.entering.back();
        for (const Expr& W : reference.walls.high) balanced_through = balanced_through ? balanced_through + W : W;
    } else if (reference.flux) {
        throw TypeError("LimitedFlux: the flux of a reference state needs its density");
    }
    // Through the walls: the sums over their axes of the fluxes of the carrier and of the density, and the upwind flux.
    Expr leaving, through, upwind;
    if (axes > 0) {
        leaving = walls.carrier[0];
        through = walls.high[0];
        std::vector<Expr> x{values, before, entering, walls.entering_carrier.back()};
        for (std::size_t j = 0; j < axes; ++j) {
            if (j > 0) {
                leaving = leaving + walls.carrier[j];
                through = through + walls.high[j];
            }
            x.push_back(walls.carrier[j]);
        }
        upwind = (*StencilOperator::create(std::vector<SpacePtr>(x.size(), densities()), densities(),
                                           [c = Cells(densities(), "LimitedFlux"), axes](Stencil& s) {
            const auto ratio = [&](int content, int carrier) {
                const StencilValue mu = s.read(carrier, c.cell());
                return sm::select(-mu, s.constant(0), s.read(content, c.cell()) / mu);
            };
            StencilValue sum = s.constant(0);
            for (std::size_t j = 0; j < axes; ++j) {
                const StencilValue G = s.read(4 + static_cast<int>(j), c.cell());
                sum += sm::select(G, sm::select(-G, s.constant(0), G * ratio(0, 1)), G * ratio(2, 3));
            }
            s.assign(c.cell(), sum);
        }, "upwind flux at walls"))(x);
        if (balanced_through) upwind = upwind + balanced_through;
    }
    const auto divergence = [&](const Expr& F, const Expr& W) { return W ? (*d_)(F) + W : (*d_)(F); };
    Expr after = before;
    if (carried) {
        require(*carrier.flux.space(), fluxes(), "the carrier's flux");
        after = before - dt * divergence(carrier.flux, leaving);
    }
    Expr state = alpha - dt * divergence(low, upwind);
    // With a reference state the local bounds are those of the deviation: its values before the step and after the
    // low-order step, the upwind flux of it, and the reference after the step, which moves the bounds.
    Expr low_values = state, low_flux = low, balanced;
    if (reference.density) {
        balanced = reference.density - dt * divergence(reference.flux, balanced_through);
        low_values = state - balanced;
        low_flux = low - reference.flux;
    }
    // The bound of one side as a density, empty for none.
    const auto bound = [&](Extremum side, const std::array<std::shared_ptr<const StencilOperator>, 2>& local) -> Expr {
        const Real global = side == Extremum::Minimum ? options_.lower : options_.upper;
        if (const auto& op = local[carried]) {
            std::vector<Expr> inputs{values};
            if (carried) inputs.insert(inputs.end(), {before, after});
            if (options_.low_order_range) inputs.push_back(low_values);
            if (axes > 0) inputs.insert(inputs.end(), {entering, walls.entering_carrier.back()});
            if (outside_) inputs.push_back(carried ? carrier.flux : low_flux);
            const Expr b = (*op)(inputs);
            if (!balanced) return b;
            const Expr moved = b + balanced;
            if (!std::isfinite(global)) return moved;
            return side == Extremum::Minimum ? valuewise::max(moved, global * after) : valuewise::min(moved, global * after);
        }
        return std::isfinite(global) ? global * after : Expr();
    };
    const bool open = axes > 0;
    const Expr least = bound(Extremum::Minimum, balanced ? (open ? open_deviation_lower_ : deviation_lower_)
                                                         : (open ? open_lower_ : lower_)),
               most = bound(Extremum::Maximum, balanced ? (open ? open_deviation_upper_ : deviation_upper_)
                                                        : (open ? open_upper_ : upper_));
    Expr A = dt * (high - low), theta, W;
    if (axes > 0) W = dt * (through - upwind);
    if (steepening_) {
        theta = (*steepening_)({A, low_values, after});
        A = valuewise::multiply(theta, A);
    }
    // Each pass limits the rest A of the corrections (W through the walls) from the state that the passes before reached.
    LimitedFluxes passed;
    const auto grown = [](const Expr& sum, const Expr& share) {
        return sum ? sum + share - valuewise::multiply(sum, share) : share;
    };
    for (int pass = 0; pass < options_.passes; ++pass) {
        const LimitedFluxes share = limiter_->factors(state, least, most, A, W, Expr());
        passed.flux = grown(passed.flux, share.flux);
        if (W) passed.walls = grown(passed.walls, share.walls);
        if (pass + 1 == options_.passes) break;
        const Expr moved = valuewise::multiply(share.flux, A);
        Expr out;
        if (W) {
            out = valuewise::multiply(share.walls, W);
            W = W - out;
        }
        state = state - divergence(moved, out);
        A = A - moved;
    }
    passed.flux = (theta ? valuewise::multiply(theta, passed.flux) : passed.flux).frozen();
    if (passed.walls) passed.walls = passed.walls.frozen();
    return {passed, upwind};
}

LimitedFluxes LimitedFlux::blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                 const FluxCarrier& carrier, const WallFluxes& walls) const
{
    return blend(alpha, low, high, dt, carrier, walls, FluxReference{});
}

LimitedFluxes LimitedFlux::blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                 const FluxCarrier& carrier, const WallFluxes& walls, const FluxReference& reference) const
{
    return limit(alpha, low, high, dt, carrier, walls, reference).first;
}

LimitedFluxes LimitedFlux::operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                      const FluxCarrier& carrier, const WallFluxes& walls) const
{
    return (*this)(alpha, low, high, dt, carrier, walls, FluxReference{});
}

LimitedFluxes LimitedFlux::operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                                      const FluxCarrier& carrier, const WallFluxes& walls,
                                      const FluxReference& reference) const
{
    const auto [theta, upwind] = limit(alpha, low, high, dt, carrier, walls, reference);
    LimitedFluxes F;
    F.flux = low + valuewise::multiply(theta.flux, high - low);
    if (upwind) {
        Expr through = walls.high[0];
        for (std::size_t j = 1; j < walls.high.size(); ++j) through = through + walls.high[j];
        F.walls = upwind + valuewise::multiply(theta.walls, through - upwind);
    }
    return F;
}

Expr LimitedFlux::blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt, const FluxCarrier& carrier) const
{
    return limit(alpha, low, high, dt, carrier, {}, {}).first.flux;
}

Expr LimitedFlux::blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt, const FluxCarrier& carrier,
                        const FluxReference& reference) const
{
    return limit(alpha, low, high, dt, carrier, {}, reference).first.flux;
}

Expr LimitedFlux::operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                             const FluxCarrier& carrier, const FluxReference& reference) const
{
    return low + valuewise::multiply(blend(alpha, low, high, dt, carrier, reference), high - low);
}

Expr LimitedFlux::blend(const Expr& alpha, const Expr& low, const Expr& high, const Expr& dt, const FluxCarrier& carrier) const
{
    return blend(alpha, low, high, component(dt, 0), carrier);
}

Expr LimitedFlux::operator()(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                             const FluxCarrier& carrier) const
{
    return low + valuewise::multiply(blend(alpha, low, high, dt, carrier), high - low);
}

Expr LimitedFlux::operator()(const Expr& alpha, const Expr& low, const Expr& high, const Expr& dt,
                             const FluxCarrier& carrier) const
{
    return (*this)(alpha, low, high, component(dt, 0), carrier);
}

void LimitedFlux::run(const std::array<ComposedPtr, 3>& ops, const Form& alpha, const Form& low, const Form& high, Real dt,
                      const Form* carrier_flux, const Form* carrier, Form& y) const
{
    require(alpha, densities(), "the density");
    require(low, fluxes(), "the low-order flux");
    require(high, fluxes(), "the high-order flux");
    require(y, fluxes(), "the result");
    const Form step = steps_->form(std::vector<Scalar>{dt});
    std::vector<const Form*> x{&alpha, &low, &high, &step};
    if (carrier_flux) {
        require(*carrier_flux, fluxes(), "the carrier's flux");
        x.push_back(carrier_flux);
    }
    if (carrier) {
        require(*carrier, densities(), "the carrier");
        x.push_back(carrier);
    }
    for (const Form* f : x) {
        // The exterior values of whole cells: inflow data, whose range the bounds of the cells at the wall cover.
        const bool inflow = outside_ && (f == &alpha || f == carrier) && !f->has_boundary_values();
        if (f->has_data() && !inflow)
            throw TypeError("LimitedFlux: natural boundary data, exterior values of fluxes and those of cells that walls cut "
                            "do not enter the limited flux; pass forms without them");
    }
    if (carrier && alpha.has_exterior_values() && !carrier->has_exterior_values())
        throw TypeError("LimitedFlux: the density has exterior values and its carrier none; what enters has no ratio");
    ops[x.size() - 4]->apply(x, y);
}

void LimitedFlux::apply(const Form& alpha, const Form& low, const Form& high, Real dt, Form& flux) const
{
    run(flux_, alpha, low, high, dt, nullptr, nullptr, flux);
}

void LimitedFlux::apply(const Form& alpha, const Form& low, const Form& high, Real dt, const Form& carrier_flux,
                        const Form* carrier, Form& flux) const
{
    run(flux_, alpha, low, high, dt, &carrier_flux, carrier, flux);
}

void LimitedFlux::blend(const Form& alpha, const Form& low, const Form& high, Real dt, Form& theta) const
{
    run(blend_, alpha, low, high, dt, nullptr, nullptr, theta);
}

void LimitedFlux::blend(const Form& alpha, const Form& low, const Form& high, Real dt, const Form& carrier_flux,
                        const Form* carrier, Form& theta) const
{
    run(blend_, alpha, low, high, dt, &carrier_flux, carrier, theta);
}

} // namespace declib
