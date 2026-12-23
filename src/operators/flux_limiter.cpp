// Face values of cell values, their extrema over the neighbours, and the flux limiter of Zalesak, written as
// stencil statements (StencilOperator).
#include "declib/operators/flux_limiter.hpp"

#include <array>
#include <functional>
#include <string>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/manifold/discrete_manifold.hpp"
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

void require(const Form& f, const SpacePtr& V, const char* what)
{
    if (!f.space().same_type_as(*V))
        throw TypeError(std::string("FluxLimiter: ") + what + " is a " + to_string(f.type()) + ", expected a " +
                        to_string(V->type()) + " of the limiter's grid");
}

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
    // R = min(1, room / P), 1 where nothing passes.
    const auto ratio = [c, passing](Scalar sign) {
        return [c, passing, sign](Stencil& s) {
            const StencilValue room = sm::max(sign * (s.read(0, c.cell()) - s.read(1, c.cell())), s.constant(0));
            const StencilValue P = passing(s, 2, sign);
            s.assign(c.cell(), sm::select(room - P, s.constant(1), room / P));
        };
    };
    loss_ = StencilOperator::create({density_, density_, flux_}, density_, ratio(1), "limiter-losses");
    gain_ = StencilOperator::create({density_, density_, flux_}, density_, ratio(-1), "limiter-gains");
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

void FluxLimiter::outflow(const Form& F, Form& out) const
{
    require(F, flux_, "the flux");
    require(out, density_, "the outflow");
    outflow_->apply({&F}, out);
}

} // namespace declib
