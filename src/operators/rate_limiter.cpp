// The limiter of the rate of change of 0-forms (LimitedRate), as stencil statements.
#include "declib/operators/rate_limiter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string>

#include <petscdmstag.h>

#include "declib/operators/pointwise.hpp"
#include "detail/petsc.hpp"
#include "operators/limiter_cells.hpp"

namespace declib {

namespace sm = stencil_math;

namespace {

using detail::Cells;

void require(const Expr& e, const SpacePtr& V, const char* what)
{
    if (!e || !e.space() || !e.space()->same_type_as(*V))
        throw TypeError(std::string("LimitedRate: ") + what + " must be a " + to_string(V->type()) + " of the limiter's grid");
}

// (f, dt R[, the smallest and the largest value that enters]) -> theta.
std::shared_ptr<const StencilOperator> rate_factors(const SpacePtr& V, const LimitedRateOptions& o, bool entering)
{
    const int n = V->manifold().dimension();
    const unsigned at_points = V->cells().complex == Complex::Primal ? 0u : (1u << n) - 1u;
    const auto definition = [=](Stencil& s) {
        using Offset = std::array<int, 3>;
        const StencilValue zero = s.constant(0), one = s.constant(1), own = s.read(0, at_points), A = s.read(1, at_points);
        const auto gone = [&](const Offset& at) { return 0.5 - s.coefficient(0, at_points, at); }; // >= 0 beyond a wall
        // Each side: how far the value may move towards it, and whether anything stops it there.
        const auto room = [&](bool low) -> StencilValue {
            StencilValue bound = own;
            if (o.bounds != RatioBounds::Global) {
                const auto cover = [&](const StencilValue& v) { bound = low ? sm::min(bound, v) : sm::max(bound, v); };
                Offset at{0, 0, 0};
                for (at[2] = n > 2 ? -1 : 0; at[2] <= (n > 2 ? 1 : 0); ++at[2])
                    for (at[1] = n > 1 ? -1 : 0; at[1] <= (n > 1 ? 1 : 0); ++at[1])
                        for (at[0] = -1; at[0] <= 1; ++at[0]) {
                            const int distance = std::abs(at[0]) + std::abs(at[1]) + std::abs(at[2]);
                            if (distance == 0 || (distance > 1 && o.neighbourhood != RatioNeighbourhood::Block)) continue;
                            cover(sm::select(gone(at), own, s.read(0, at_points, at)));
                        }
                if (entering) cover(s.read(low ? 2 : 3, at_points));
                if (o.bounds != RatioBounds::Local) {
                    StencilValue wider = zero;
                    for (int b = 0; b < n; ++b) {
                        std::array<StencilValue, 5> v;
                        for (int k = 0; k < 5; ++k)
                            v[static_cast<std::size_t>(k)] = k == 2 ? own : s.read(0, at_points, Cells::along(b, k - 2));
                        wider = sm::max(wider, detail::widening(s, o.bounds, low, v, [&](int k) { return gone(Cells::along(b, k - 2)); }));
                    }
                    bound = low ? bound - o.relaxation * wider : bound + o.relaxation * wider;
                }
            }
            const Real global = low ? o.lower : o.upper;
            if (std::isfinite(global)) {
                const StencilValue g = s.constant(global);
                bound = o.bounds == RatioBounds::Global ? g : low ? sm::max(bound, g) : sm::min(bound, g);
            }
            // A value beyond the global bounds may stay where it is.
            return sm::max(low ? own - bound : bound - own, zero);
        };
        const auto side = [&](bool low) -> StencilValue {
            if (o.bounds == RatioBounds::Global && !std::isfinite(low ? o.lower : o.upper)) return one;
            const StencilValue r = room(low), wanted = low ? A : -A;
            return sm::select(r - wanted, one, r / wanted); // wanted > r >= 0 where it divides
        };
        s.assign(at_points, sm::select(A, side(true), side(false)));
    };
    return StencilOperator::create(std::vector<SpacePtr>(entering ? 4 : 2, V), V, definition, "rate-limiter", {detail::ones(V)});
}

} // namespace

LimitedRate::LimitedRate(SpacePtr functions, const LimitedRateOptions& options, ComposedOptions evaluation)
    : functions_(std::move(functions)), options_(options)
{
    const std::string who = "LimitedRate";
    if (!functions_) throw TypeError(who + ": needs a space of 0-forms");
    const FormType& t = functions_->type();
    if (t.degree != 0 || t.bundle.kind() != BundleKind::Scalar)
        throw TypeError(who + ": needs scalar 0-forms, got " + to_string(t) + "s");
    if (functions_->manifold().topology().backend() != Backend::Stag) throw TypeError(who + ": needs a structured grid");
    if (options_.neighbourhood == RatioNeighbourhood::Axis)
        throw TypeError(who + ": a point has one pair of bounds for all its axes: the neighbourhood must be Star or Block");
    if (!(options_.lower < options_.upper)) throw TypeError(who + ": the lower bound must be below the upper bound");
    if (!(options_.relaxation >= 0)) throw TypeError(who + ": the relaxation must not be negative");
    if (options_.bounds == RatioBounds::Global && !std::isfinite(options_.lower) && !std::isfinite(options_.upper))
        throw TypeError(who + ": RatioBounds::Global needs a finite lower or upper bound");
    if (options_.bounds == RatioBounds::Relaxed || options_.bounds == RatioBounds::SmoothExtrema) {
        PetscInt width = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(functions_->dm(), &width));
        if (width < 2)
            throw TypeError(who + ": bounds that second differences widen need a topology stencil width of at least 2, got " +
                            std::to_string(width));
    }
    const bool local = options_.bounds != RatioBounds::Global;
    LimitedRateOptions of_deviation = options_, of_all = options_;
    of_deviation.lower = LimitedRateOptions{}.lower;
    of_deviation.upper = LimitedRateOptions{}.upper;
    of_all.bounds = RatioBounds::Global;
    for (bool entering : {false, true}) {
        theta_[entering] = rate_factors(functions_, options_, entering);
        if (local) deviation_[entering] = rate_factors(functions_, of_deviation, entering);
    }
    if (std::isfinite(options_.lower) || std::isfinite(options_.upper)) global_ = rate_factors(functions_, of_all, false);
    steps_ = GlobalSpace::create(functions_->manifold_ptr(), 1);
    const Expr f = Expr::argument(functions_, "f"), R = Expr::argument(functions_, "rate"), dt = Expr::argument(steps_, "dt");
    op_ = ComposedOperator::create((*this)(f, R, dt), {f, R, dt}, "limited-rate", evaluation);
}

std::shared_ptr<const LimitedRate> LimitedRate::create(const SpacePtr& functions, const LimitedRateOptions& options,
                                                       ComposedOptions evaluation)
{
    return std::shared_ptr<const LimitedRate>(new LimitedRate(functions, options, evaluation));
}

namespace {

// The factors of one of the operators above, held fixed by Linearization::Approximate.
Expr factors_of(const std::array<std::shared_ptr<const StencilOperator>, 2>& ops, const SpacePtr& V, const Expr& f, const Expr& step,
                const Expr& least, const Expr& most)
{
    if (static_cast<bool>(least) != static_cast<bool>(most))
        throw TypeError("LimitedRate: what enters through walls has a smallest and a largest value, both or none");
    if (!least) return (*ops[0])({f, step}).frozen();
    require(least, V, "the smallest value that enters");
    require(most, V, "the largest value that enters");
    return (*ops[1])({f, step, least, most}).frozen();
}

} // namespace

Expr LimitedRate::factors(const Expr& f, const Expr& rate, const ScalarExpr& dt, const Expr& least_entering,
                          const Expr& most_entering) const
{
    require(f, functions_, "the 0-form");
    require(rate, functions_, "its rate");
    return factors_of(theta_, functions_, f, dt * rate, least_entering, most_entering);
}

Expr LimitedRate::operator()(const Expr& f, const Expr& rate, const ScalarExpr& dt, const RateSurroundings& around) const
{
    if (static_cast<bool>(around.reference) != static_cast<bool>(around.reference_rate))
        throw TypeError("LimitedRate: a reference state needs its rate, and the rate its state");
    if (!around.reference) return valuewise::multiply(factors(f, rate, dt, around.least_entering, around.most_entering), rate);
    require(f, functions_, "the 0-form");
    require(rate, functions_, "its rate");
    require(around.reference, functions_, "the reference state");
    require(around.reference_rate, functions_, "the rate of the reference state");
    Expr limited = rate;
    if (deviation_[0]) {
        const Expr own = rate - around.reference_rate;
        const Expr theta = factors_of(deviation_, functions_, f - around.reference, dt * own, around.least_entering, around.most_entering);
        limited = around.reference_rate + valuewise::multiply(theta, own);
    }
    if (!global_) return limited;
    return valuewise::multiply((*global_)({f, dt * limited}).frozen(), limited);
}

Expr LimitedRate::operator()(const Expr& f, const Expr& rate, const Expr& dt, const RateSurroundings& around) const
{
    return (*this)(f, rate, component(dt, 0), around);
}

void LimitedRate::apply(const Form& f, const Form& rate, Real dt, Form& limited) const
{
    for (const Form* x : {&f, &rate, static_cast<const Form*>(&limited)})
        if (!x->space().same_type_as(*functions_))
            throw TypeError("LimitedRate: the forms must be " + to_string(functions_->type()) + "s of the limiter's grid");
    const Form step = steps_->form(std::vector<Scalar>{dt});
    op_->apply({&f, &rate, &step}, limited);
}

} // namespace declib
