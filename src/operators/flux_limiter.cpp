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
#include "stag/trisk_weno.hpp"

namespace declib {

namespace {

namespace sm = stencil_math;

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

std::shared_ptr<Form> ones(const SpacePtr& V)
{
    auto f = std::make_shared<Form>(V->zeros());
    f->fill(1);
    return f;
}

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

SpacePtr fluxes_of(const SpacePtr& density)
{
    const DiscreteManifold& M = density->manifold();
    return M.space(M.dimension() - 1, Orientation::Twisted);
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
    const bool weno = o.reconstruction == FaceReconstruction::Weno;
    if (weno) {
        if (o.weno_order != 3 && o.weno_order != 5)
            throw TypeError(who + ": the WENO order must be 3 or 5, got " + std::to_string(o.weno_order));
        if (!(o.weno_epsilon > 0)) throw TypeError(who + ": the WENO epsilon must be positive");
        const int need = o.weno_order == 5 ? 3 : 2;
        PetscInt width = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(density->dm(), &width));
        if (width < need)
            throw TypeError(who + ": WENO of order " + std::to_string(o.weno_order) + " needs a topology stencil width of at least " +
                            std::to_string(need) + ", got " + std::to_string(width));
    }
    const SpacePtr flux = fluxes_of(density);
    std::vector<std::shared_ptr<const Form>> coefficients{ones(density)};
    if (weno) coefficients.push_back(whole_cells(c, density, flux));
    const auto definition = [c, o, weno](Stencil& s) {
        for (int b = 0; b < c.n; ++b) {
            const auto value = [&](int p) { return s.read(0, c.cell(), c.cell_at(b, p)); };
            const auto there = [&](int p) { return s.coefficient(0, c.cell(), c.cell_at(b, p)) - 0.5; };
            const StencilValue low = value(0), high = value(1);
            // Within the grid both cells exist; a face in a wall has one of them.
            const auto beside = [&](const StencilValue& inside) {
                return sm::select(there(0), sm::select(there(1), inside, low), high);
            };
            if (o.reconstruction == FaceReconstruction::Centered) {
                s.assign(c.face(b), beside(0.5 * (low + high)));
                continue;
            }
            const StencilValue from_low = c.sign(b) * s.read(1, c.face(b));
            if (!weno) {
                s.assign(c.face(b), beside(sm::select(from_low, low, high)));
                continue;
            }
            // Positions of a line of six cells read from the upwind side, whose cell is at place 2.
            const auto side = [&](bool left) {
                const auto place = [left](int m) { return left ? m - 2 : 3 - m; };
                const auto whole = [&](int first, int last) {
                    StencilValue v = s.coefficient(1, c.cell(), c.cell_at(b, place(first)));
                    for (int m = first + 1; m <= last; ++m) v *= s.coefficient(1, c.cell(), c.cell_at(b, place(m)));
                    return v - 0.5;
                };
                std::array<StencilValue, 6> q;
                for (int m = 1; m < 4; ++m) q[static_cast<std::size_t>(m)] = value(place(m));
                StencilValue v = sm::select(whole(1, 3), detail::trisk::weno_value(3, q, o.weno_epsilon), 0.5 * (low + high));
                if (o.weno_order == 5) {
                    for (int m : {0, 4}) q[static_cast<std::size_t>(m)] = value(place(m));
                    v = sm::select(whole(0, 4), detail::trisk::weno_value(5, q, o.weno_epsilon), v);
                }
                return v;
            };
            s.assign(c.face(b), beside(sm::select(from_low, side(true), side(false))));
        }
    };
    return StencilOperator::create({density, flux}, flux, definition, "face-value", std::move(coefficients));
}

std::shared_ptr<const StencilOperator> NeighbourExtremum::create(const SpacePtr& density, Extremum which)
{
    const Cells c(density, "NeighbourExtremum");
    const auto definition = [c, which](Stencil& s) {
        const StencilValue own = s.read(0, c.cell());
        StencilValue v = own;
        for (int b = 0; b < c.n; ++b)
            for (int k : {-1, 1}) {
                const StencilValue next = sm::select(s.coefficient(0, c.cell(), Cells::along(b, k)) - 0.5,
                                                     s.read(0, c.cell(), Cells::along(b, k)), own);
                v = which == Extremum::Minimum ? sm::min(v, next) : sm::max(v, next);
            }
        s.assign(c.cell(), v);
    };
    return StencilOperator::create({density}, density, definition,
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
    // R = min(1, room / P), 1 where nothing passes; with `source` the fourth input counts into P.
    const auto ratio = [c, passing](Scalar sign, bool source) {
        return [c, passing, sign, source](Stencil& s) {
            const StencilValue room = sm::max(sign * (s.read(0, c.cell()) - s.read(1, c.cell())), s.constant(0));
            StencilValue P = passing(s, 2, sign);
            if (source) P += sm::max(s.read(3, c.cell()), s.constant(0));
            s.assign(c.cell(), sm::select(room - P, s.constant(1), room / P));
        };
    };
    loss_ = StencilOperator::create({density_, density_, flux_}, density_, ratio(1, false), "limiter-losses");
    gain_ = StencilOperator::create({density_, density_, flux_}, density_, ratio(-1, false), "limiter-gains");
    shared_loss_ = StencilOperator::create({density_, density_, flux_, density_}, density_, ratio(1, true), "limiter-shared-losses");
    shared_gain_ = StencilOperator::create({density_, density_, flux_, density_}, density_, ratio(-1, true), "limiter-shared-gains");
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
    require(*state.space(), density_, "the state");
    if (lower) require(*lower.space(), density_, "the lower bound");
    if (upper) require(*upper.space(), density_, "the upper bound");
    require(*A.space(), flux_, "the flux");
    if (largest) require(*largest.space(), flux_, "the largest factor");
    const Expr none = Expr::parameter(std::shared_ptr<const Form>(unit_), "1");
    return (*theta_)({A, lower ? (*loss_)({state, lower, A}) : none, upper ? (*gain_)({state, upper, A}) : none,
                      largest ? largest : Expr::parameter(std::shared_ptr<const Form>(whole_), "1")});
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
    const auto share = [&](const Expr& bound, const Expr& source, const StencilOperator& alone, const StencilOperator& shared) {
        if (!bound) return Expr::parameter(std::shared_ptr<const Form>(unit_), "1");
        return (source ? shared({state, bound, A, source}) : alone({state, bound, A})).frozen();
    };
    LimitedExchange r;
    r.loss_factors = share(lower, exchange.losses, *loss_, *shared_loss_);
    r.gain_factors = share(upper, exchange.gains, *gain_, *shared_gain_);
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
    : density_(density), substeps_(substeps), upwind_(FaceValue::create(density)), limiter_(FluxLimiter::create(density))
{
    if (substeps < 1) throw TypeError("DonorCellFlux: needs at least one substep");
    const Cells c(density, "DonorCellFlux");
    flux_ = limiter_->fluxes();
    d_ = ExteriorDerivative::create(flux_);
    volume_ = std::make_shared<Form>(density->from_function(
        [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components));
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
    if (substeps_ > 1) moved = part * (*d_)(carrier.flux);
    for (int k = 0; k < substeps_; ++k) {
        const Expr face = (*upwind_)({(*ratio_)({a, mu}), carrier.flux});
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

// The local bound of a cell on one side, as a density: m |c| or M |c| from (alpha[, alpha_L]) with the cells' measures
// and their inverses as coefficients, zero where there is no cell; or, `carried`, m mu_1 or M mu_1 from
// (alpha, mu_0, mu_1[, alpha_L]) with the carrier mu before and after the step. A cell without a positive carrier has
// no ratio and bounds nothing; a cell that finds no ratio at all gets the bound 0.
std::shared_ptr<const StencilOperator> local_bound(const Cells& c, const SpacePtr& density,
                                                   const std::shared_ptr<const Form>& volume, Extremum side,
                                                   const LimitedFluxOptions& o, bool carried)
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
                    if (o.neighbourhood == RatioNeighbourhood::Star && distance > 1) continue;
                    for (int k = distance > 0 ? 0 : 1; k < (o.low_order_range ? 2 : 1); ++k) cover(k, at);
                }
        if (o.bounds == RatioBounds::Relaxed || o.bounds == RatioBounds::SmoothExtrema) {
            const StencilValue zero = s.constant(0);
            StencilValue wider = zero;
            for (int b = 0; b < c.n; ++b) {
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
    return StencilOperator::create(std::vector<SpacePtr>((carried ? 3 : 1) + (o.low_order_range ? 1 : 0), density), density,
                                   definition, side == Extremum::Minimum ? "lower-bound" : "upper-bound",
                                   std::move(coefficients));
}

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
    volume_ = std::make_shared<Form>(density->from_function(
        [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components));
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
        for (bool carried : {false, true}) {
            lower_[carried] = local_bound(c, density, volume_, Extremum::Minimum, options_, carried);
            upper_[carried] = local_bound(c, density, volume_, Extremum::Maximum, options_, carried);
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

Expr LimitedFlux::blend(const Expr& alpha, const Expr& low, const Expr& high, const ScalarExpr& dt,
                        const FluxCarrier& carrier) const
{
    require(*alpha.space(), densities(), "the density");
    require(*low.space(), fluxes(), "the low-order flux");
    require(*high.space(), fluxes(), "the high-order flux");
    if (carrier.density && !carrier.flux) throw TypeError("LimitedFlux: the density of a carrier needs its flux");
    const bool carried = static_cast<bool>(carrier.flux);
    Expr before = Expr::parameter(volume_, "volume");
    if (carrier.density) {
        require(*carrier.density.space(), densities(), "the carrier");
        before = carrier.density;
    }
    Expr after = before;
    if (carried) {
        require(*carrier.flux.space(), fluxes(), "the carrier's flux");
        after = before - dt * (*d_)(carrier.flux);
    }
    Expr state = alpha - dt * (*d_)(low);
    // The bound of one side as a density, empty for none.
    const auto bound = [&](const std::array<std::shared_ptr<const StencilOperator>, 2>& local, Real global) -> Expr {
        if (const auto& op = local[carried]) {
            std::vector<Expr> inputs{alpha};
            if (carried) inputs.insert(inputs.end(), {before, after});
            if (options_.low_order_range) inputs.push_back(state);
            return (*op)(inputs);
        }
        return std::isfinite(global) ? global * after : Expr();
    };
    const Expr least = bound(lower_, options_.lower), most = bound(upper_, options_.upper);
    Expr A = dt * (high - low), theta;
    if (steepening_) {
        theta = (*steepening_)({A, state, after});
        A = valuewise::multiply(theta, A);
    }
    // Each pass limits the rest A of the corrections from the state that the passes before reached.
    Expr passed;
    for (int pass = 0; pass < options_.passes; ++pass) {
        const Expr share = limiter_->factors(state, least, most, A);
        passed = passed ? passed + share - valuewise::multiply(passed, share) : share;
        if (pass + 1 == options_.passes) break;
        const Expr moved = valuewise::multiply(share, A);
        state = state - (*d_)(moved);
        A = A - moved;
    }
    return (theta ? valuewise::multiply(theta, passed) : passed).frozen();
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
    for (const Form* f : x)
        if (f->has_data())
            throw TypeError("LimitedFlux: natural boundary data and exterior values do not enter the limited flux; pass "
                            "forms without them");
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
