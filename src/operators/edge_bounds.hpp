// Internal: the bounds of the edge values of the TRiSK operators (EdgeBound), as statements: the interval
// limiter of the extrusion (src/stag/interior.cpp) for one face value between two cells, written over the
// values of the line of cells through them.
#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/operators/trisk.hpp"
#include "detail/petsc.hpp"
#include "ir/num.hpp"

namespace declib::detail {

// The options of a bound, checked.
class EdgeBoundRule {
public:
    using N = ir::Num;
    // A cell value, and whether the cell is there (1 or 0).
    struct Value {
        N v, have;
    };
    // The cells that the bounds of an edge value read. The edge lies between the places 2 and 3 of the line.
    struct Cells {
        std::array<Value, 6> line;
        std::array<std::vector<Value>, 2> near; // of cell 2 and of cell 3: the neighbours off the line
    };

    EdgeBoundRule() = default;
    EdgeBoundRule(const EdgeBoundOptions& o, const std::string& who) : o_(o)
    {
        if (!(o.kappa >= 1)) throw TypeError(who + ": the factor kappa of a bound must be at least 1");
        if (!(o.band > 0)) throw TypeError(who + ": the band of the local bounds must be positive");
        if (!(o.relaxation >= 0)) throw TypeError(who + ": the relaxation of the local bounds must not be negative");
        if (!(o.lower <= o.upper)) throw TypeError(who + ": the lower bound lies above the upper one");
    }
    const EdgeBoundOptions& options() const noexcept { return o_; }
    bool active() const noexcept { return o_.bound != EdgeBound::None; }
    // The first place of the line that is read (the last one is 5 less it), and the ghost layers that takes.
    int first() const noexcept
    {
        if (o_.bound != EdgeBound::Local || o_.ratio_bounds == RatioBounds::Global) return 2;
        return o_.ratio_bounds == RatioBounds::Local ? 1 : 0;
    }
    int stencil_width() const noexcept { return 3 - first(); }
    void require_width(DM dm, const std::string& who) const
    {
        PetscInt sw = 0;
        DECLIB_PETSC(DMStagGetStencilWidth(dm, &sw));
        if (active() && sw < stencil_width())
            throw TypeError(who + ": the bound of the edge values needs a topology stencil width of at least " +
                            std::to_string(stencil_width()) + ", got " + std::to_string(sw));
    }
    // The offsets of the neighbours off the line: along it and across it.
    std::vector<std::array<int, 2>> near() const
    {
        if (o_.bound != EdgeBound::Local || o_.ratio_bounds == RatioBounds::Global) return {};
        switch (o_.neighbourhood) {
        case RatioNeighbourhood::Axis: return {};
        case RatioNeighbourhood::Star: return {{0, -1}, {0, 1}};
        case RatioNeighbourhood::Block: return {{-1, -1}, {0, -1}, {1, -1}, {-1, 1}, {0, 1}, {1, 1}};
        }
        return {};
    }

    // The value `target` of an edge brought into its interval, for a flux of the carrier `flux` from cell 2 to
    // cell 3 (from 3 to 2 where it is negative; no bound where it is zero). `at`: the cells whose values give the
    // interval. With `x` and `x_target` the cells and the target of other data, the same blend of target and
    // upwind value of those, linear in them.
    N value(const Cells& at, const N& flux, const N& target) const
    {
        const Interval I = interval(at, flux);
        const N in = select(I.base - I.lo, select(I.hi - I.base, clip(target, I.lo, I.hi), I.base), I.base);
        return at_rest(flux, target, select(I.any - N(0.5), in, target));
    }
    N frozen(const Cells& at, const N& flux, const N& target, const Cells& x, const N& x_target) const
    {
        const Interval I = interval(at, flux);
        const N below = select(target - I.base, N(1), (I.base - I.lo) / (I.base - target));
        const N above = select(I.base - target, N(1), (I.hi - I.base) / (target - I.base));
        N th = select(target - I.lo, select(I.hi - target, N(1), above), below);
        th = select(I.base - I.lo, select(I.hi - I.base, th, N(0)), N(0));
        const N xb = base(x, upwind(at, flux));
        const N out = select(th - N(1), x_target, xb + th * (x_target - xb));
        return at_rest(flux, x_target, select(I.any - N(0.5), out, x_target));
    }

private:
    struct Interval {
        N lo, hi, base; // the interval and the upwind value, which lies in it
        N any;          // whether there is a bound
    };
    static N least(const N& a, const N& b) { return a.r == b.r ? a : select(a - b, b, a); }
    static N most(const N& a, const N& b) { return a.r == b.r ? a : select(a - b, a, b); }
    static N clip(const N& x, const N& lo, const N& hi) { return select(x - lo, select(hi - x, x, hi), lo); }
    static N at_rest(const N& flux, const N& rest, const N& moving)
    {
        return select(flux, select(-flux, rest, moving), moving);
    }
    // Whether cell 2 gives the base: the upwind cell where it is there, else the other one.
    static N upwind(const Cells& c, const N& flux)
    {
        const N one(1), half(0.5);
        return select(flux, select(c.line[2].have - half, one, N(0)), select(c.line[3].have - half, N(0), one));
    }
    static N base(const Cells& c, const N& first) { return select(first - N(0.5), c.line[2].v, c.line[3].v); }

    // The bounds of the cell at place 2 + s.
    void cell_bounds(const Cells& c, int s, N& lo, N& hi) const
    {
        const N half(0.5);
        const auto j = static_cast<std::size_t>(2 + s);
        const auto& L = c.line;
        const bool glo = std::isfinite(o_.lower), ghi = std::isfinite(o_.upper);
        if (o_.ratio_bounds == RatioBounds::Global) {
            lo = N(glo ? o_.lower : -big);
            hi = N(ghi ? o_.upper : big);
            return;
        }
        lo = hi = L[j].v;
        const auto take = [&](const Value& x) {
            lo = select(x.have - half, least(lo, x.v), lo);
            hi = select(x.have - half, most(hi, x.v), hi);
        };
        take(L[j - 1]);
        take(L[j + 1]);
        for (const Value& x : c.near[static_cast<std::size_t>(s)]) take(x);
        if (o_.ratio_bounds != RatioBounds::Local) {
            std::array<N, 3> d, all;
            for (std::size_t k = 0; k < 3; ++k) {
                const std::size_t m = j - 1 + k;
                d[k] = L[m - 1].v - N(2) * L[m].v + L[m + 1].v;
                all[k] = L[m - 1].have * L[m].have * L[m + 1].have - half;
            }
            if (o_.ratio_bounds == RatioBounds::Relaxed) {
                N dd(0);
                for (std::size_t k = 0; k < 3; ++k) dd = most(dd, select(all[k], abs(d[k]), N(0)));
                lo = lo - N(o_.relaxation) * dd;
                hi = hi + N(o_.relaxation) * dd;
            } else {
                N rise(0), fall(0);
                for (std::size_t m = j - 2; m < j + 2; ++m) {
                    const N step = L[m + 1].v - L[m].v;
                    rise = most(rise, step);
                    fall = most(fall, -step);
                }
                const N mn = least(least(d[0], d[1]), d[2]), mx = most(most(d[0], d[1]), d[2]);
                const N top = least(rise, fall), ok = all[0] + all[2]; // both are there: 1, else 0 or -1
                const N down = N(o_.relaxation) * least(most(N(0), N(2) * mn - mx), top);
                const N up = N(o_.relaxation) * least(most(N(0), mn - N(2) * mx), top);
                lo = select(ok - half, lo - down, lo);
                hi = select(ok - half, hi + up, hi);
            }
        }
        if (glo) lo = most(lo, N(o_.lower));
        if (ghi) hi = least(hi, N(o_.upper));
    }

    Interval interval(const Cells& c, const N& flux) const
    {
        const N one(1), zero(0), half(0.5);
        const N h2 = c.line[2].have, h3 = c.line[3].have;
        const N up = select(flux, h2, h3), down = select(flux, h3, h2);
        Interval I;
        I.base = base(c, upwind(c, flux));
        if (o_.bound == EdgeBound::Positive) {
            // A density that is not positive leaves only itself.
            I.any = up;
            I.lo = least(I.base, zero);
            I.hi = select(-I.base, I.base, N(o_.kappa) * I.base);
            return I;
        }
        N lo2, hi2, lo3, hi3;
        cell_bounds(c, 0, lo2, hi2);
        cell_bounds(c, 1, lo3, hi3);
        const N lu = select(flux, lo2, lo3), hu = select(flux, hi2, hi3), ld = select(flux, lo3, lo2),
                hd = select(flux, hi3, hi2);
        // Import: the bounds of the downwind cell. Export: the band around the upwind value.
        const N cb(o_.band);
        I.lo = most(select(down - half, ld, N(-big)), select(up - half, I.base - cb * (hu - I.base), N(-big)));
        I.hi = least(select(down - half, hd, N(big)), select(up - half, I.base + cb * (I.base - lu), N(big)));
        I.any = one;
        return I;
    }

    static constexpr Real big = 1e300;
    EdgeBoundOptions o_;
};

} // namespace declib::detail
