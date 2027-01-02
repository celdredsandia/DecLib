#include "ir/derivative.hpp"

#include <petscdmstag.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"
#include "ir/group.hpp"
#include "ir/known.hpp"
#include "ir/lower.hpp"
#include "operators/pointwise_functions.hpp"

namespace declib::ir {

namespace {

namespace pf = detail::pointwise_functions;

bool same(const Access& a, const Access& b) { return !(a < b) && !(b < a); }

// Sums and products of tangents, where -1 stands for zero.
struct Terms {
    Program& p;
    Ref add(Ref a, Ref b) const { return a < 0 ? b : b < 0 ? a : p.add(a, b); }
    Ref subtract(Ref a, Ref b) const { return b < 0 ? a : a < 0 ? p.negate(b) : p.subtract(a, b); }
    Ref times(Ref d, Ref t) const { return t < 0 ? -1 : p.multiply(d, t); } // d * t
};

// The values of a Pack (a copy: building nodes may add packs).
std::vector<Ref> arguments(const Program& p, Ref pack)
{
    const Node& k = p.node(pack);
    return {k.list, k.list + k.count};
}

Error third_derivative(const Program& p, const CallSpec& c)
{
    return Error("the function " + p.functions()[static_cast<std::size_t>(c.function)]->name() +
                 " gives no third derivatives");
}

// f'(a) of a built-in function as pointwise_derivative() writes it, with
// e = f(a); -1 for the functions whose derivative is zero.
Ref function_derivative(Program& p, PointwiseFunction f, Ref a, Ref e)
{
    using F = PointwiseFunction;
    auto one = [&] { return p.constant(1); };
    auto one_minus_square = [&](Ref u) { return p.subtract(one(), p.multiply(u, u)); };
    switch (f) {
    case F::Exp: return e;
    case F::Log: return p.divide(one(), a);
    case F::Sqrt: return p.divide(p.constant(0.5), e);
    case F::Sin: return p.function(F::Cos, a);
    case F::Cos: return p.negate(p.function(F::Sin, a));
    case F::Tan: return p.add(one(), p.multiply(e, e));
    case F::Asin: return p.power(one_minus_square(a), -0.5);
    case F::Acos: return p.negate(p.power(one_minus_square(a), -0.5));
    case F::Atan: return p.divide(one(), p.add(one(), p.multiply(a, a)));
    case F::Sinh: return p.function(F::Cosh, a);
    case F::Cosh: return p.function(F::Sinh, a);
    case F::Tanh: return one_minus_square(e);
    case F::Abs: return p.function(F::Sign, a);
    case F::Sign:
    case F::Step: return -1;
    }
    throw Error("ir::tangent: unknown pointwise function");
}

} // namespace

Ref tangent(Program& p, Ref r, const std::function<Ref(const Access&)>& dot, const std::function<Ref(int)>& scalar_dot,
            const std::function<bool(Ref)>& depends)
{
    const Terms t{p};
    std::unordered_map<Ref, Ref> memo;
    std::function<Ref(Ref)> walk = [&](Ref x) -> Ref {
        if (depends && !depends(x)) return -1;
        if (auto it = memo.find(x); it != memo.end()) return it->second;
        const Node n = p.node(x); // a copy: building nodes may grow the node list
        Ref d = -1;
        switch (n.op) {
        case Op::Constant:
        case Op::Table:
        case Op::StopGradient: break;
        case Op::Scalar:
            if (scalar_dot) d = scalar_dot(n.index);
            break;
        case Op::Read: d = dot(p.accesses()[static_cast<std::size_t>(n.index)]); break;
        case Op::Negate: {
            const Ref ta = walk(n.a);
            d = ta < 0 ? -1 : p.negate(ta);
            break;
        }
        case Op::Add: d = t.add(walk(n.a), walk(n.b)); break;
        case Op::Subtract: d = t.subtract(walk(n.a), walk(n.b)); break;
        case Op::Multiply: d = t.add(t.times(n.b, walk(n.a)), t.times(n.a, walk(n.b))); break;
        case Op::Divide: {
            // (a / b)' = a' / b - (e / b) b'
            const Ref ta = walk(n.a), tb = walk(n.b);
            const Ref first = ta < 0 ? -1 : p.divide(ta, n.b);
            d = t.subtract(first, t.times(p.divide(x, n.b), tb));
            break;
        }
        case Op::Function: {
            const Ref ta = walk(n.a);
            if (ta < 0) break;
            const Ref f = function_derivative(p, static_cast<PointwiseFunction>(n.index), n.a, x);
            d = f < 0 ? -1 : p.multiply(f, ta);
            break;
        }
        case Op::Power: {
            const Ref ta = walk(n.a);
            if (ta < 0 || n.value == Scalar(0)) break;
            if (n.value == Scalar(1))
                d = ta;
            else if (n.value == Scalar(2))
                d = p.multiply(p.multiply(p.constant(2), n.a), ta);
            else
                d = p.multiply(p.multiply(p.constant(n.value), p.power(n.a, n.value - Scalar(1))), ta);
            break;
        }
        case Op::Binary: {
            const Ref ta = walk(n.a), tb = walk(n.b);
            switch (static_cast<PointwiseBinary>(n.index)) {
            case PointwiseBinary::Power: {
                // d/da a^b = b a^(b - 1), d/db a^b = a^b log a.
                const Ref da =
                    ta < 0 ? -1
                           : p.multiply(p.binary(PointwiseBinary::Power, n.a, p.subtract(n.b, p.constant(1))), n.b);
                const Ref db = tb < 0 ? -1 : p.multiply(x, p.function(PointwiseFunction::Log, n.a));
                d = t.add(da < 0 ? -1 : p.multiply(da, ta), db < 0 ? -1 : p.multiply(db, tb));
                break;
            }
            case PointwiseBinary::Atan2: {
                // atan2(a, b): d/da = b / (a^2 + b^2), d/db = -a / (a^2 + b^2).
                const Ref r2 = p.add(p.multiply(n.a, n.a), p.multiply(n.b, n.b));
                d = t.subtract(t.times(p.divide(n.b, r2), ta), t.times(p.divide(n.a, r2), tb));
                break;
            }
            case PointwiseBinary::Min:
            case PointwiseBinary::Max: {
                // The branch taken, as the kernels choose it: the first argument on a tie.
                const bool min = static_cast<PointwiseBinary>(n.index) == PointwiseBinary::Min;
                const Ref first =
                    p.function(PointwiseFunction::Step, min ? p.subtract(n.b, n.a) : p.subtract(n.a, n.b));
                d = t.add(t.times(first, ta), t.times(p.subtract(p.constant(1), first), tb));
                break;
            }
            default: throw Error("ir::tangent: unexpected binary operation");
            }
            break;
        }
        case Op::Guard: {
            const Ref ta = walk(n.a);
            if (ta < 0) break;
            const GuardSpec g = p.guards()[static_cast<std::size_t>(n.index)];
            d = p.guard(ta, g.field, g.stratum, g.offset, g.axes);
            break;
        }
        case Op::Select: {
            // The derivative of the branch taken (the condition is piecewise constant).
            const Ref ta = walk(n.a), tb = walk(n.b);
            if (ta < 0 && tb < 0) break;
            d = p.select(n.index, ta < 0 ? p.constant(0) : ta, tb < 0 ? p.constant(0) : tb);
            break;
        }
        case Op::Pack: {
            // The pack of the tangents of its values (zeros kept), or zero.
            std::vector<Ref> ts(n.list, n.list + n.count);
            bool any = false;
            for (Ref& e : ts) {
                e = walk(e);
                any = any || e >= 0;
                if (e < 0) e = p.constant(0);
            }
            if (any) d = p.pack(ts);
            break;
        }
        case Op::Dot: {
            // Linear in the pack's values.
            const Ref ta = walk(n.a);
            if (ta < 0) break;
            const DotRow dr = p.dots()[static_cast<std::size_t>(n.index)];
            d = p.dot(dr.table, dr.row, ta);
            break;
        }
        case Op::Call: break; // not a scalar: its Entry nodes differentiate it
        case Op::Entry: {
            // Along the tangents dx of the arguments (and dv of a direction v):
            //   f(x):          f'(x) dx
            //   f'(x) v:       f'(x) dv + f''(x)[v, dx]
            //   df_o/dx_i (x): f''_o(x)[dx, e_i]
            const Node c = p.node(n.a);
            const CallSpec cs = p.calls()[static_cast<std::size_t>(c.index)];
            const Ref ta = walk(c.a);
            if (ta < 0) break;
            const std::vector<Ref> x = arguments(p, c.a), dx = arguments(p, ta);
            const auto entry = static_cast<std::size_t>(n.index);
            const auto m = static_cast<std::ptrdiff_t>(
                p.functions()[static_cast<std::size_t>(cs.function)]->num_inputs());
            const auto zero = [&](std::ptrdiff_t from) {
                return std::all_of(dx.begin() + from, dx.begin() + from + m, [&](Ref e) {
                    return p.node(e).op == Op::Constant && p.node(e).value == Scalar(0);
                });
            };
            const auto joined = [&](std::vector<Ref> a, std::ptrdiff_t from) {
                a.insert(a.end(), dx.begin() + from, dx.begin() + from + m);
                return a;
            };
            switch (cs.mode) {
            case CallMode::Value: d = p.call(cs.function, CallMode::Derivative, joined(x, 0))[entry]; break;
            case CallMode::Derivative:
                if (!zero(m)) d = p.call(cs.function, CallMode::Derivative, joined({x.begin(), x.begin() + m}, m))[entry];
                if (!zero(0)) d = t.add(d, p.call(cs.function, CallMode::Second, joined(x, 0))[entry]);
                break;
            case CallMode::Jacobian: d = p.call(cs.function, CallMode::Hessian, joined(x, 0))[entry]; break;
            default: throw third_derivative(p, cs);
            }
            break;
        }
        }
        memo[x] = d;
        return d;
    };
    return walk(r);
}

ReadSets::ReadSets(const Program& p, Ref r, const std::function<bool(const Access&)>& wanted) : root_(r)
{
    // The nodes, children before parents, and the reads among them.
    std::vector<Ref> order;
    RefSet seen;
    std::set<Access> reads;
    const auto access = [&](const Node& n) -> const Access& { return p.accesses()[static_cast<std::size_t>(n.index)]; };
    std::function<void(Ref)> walk = [&](Ref x) {
        if (!seen.insert(x)) return;
        const Node& n = p.node(x);
        if (n.op == Op::Read && wanted(access(n))) reads.insert(access(n));
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
        order.push_back(x);
    };
    walk(r);
    reads_.assign(reads.begin(), reads.end());
    const std::size_t words = (reads_.size() + 63) / 64;
    for (Ref x : order) {
        std::vector<std::uint64_t> set;
        const Node& n = p.node(x);
        if (n.op == Op::Read && wanted(access(n))) {
            const auto q = static_cast<std::size_t>(std::lower_bound(reads_.begin(), reads_.end(), access(n)) -
                                                    reads_.begin());
            set.resize(words);
            set[q / 64] |= std::uint64_t(1) << (q % 64);
        }
        for (Ref c : operands(n)) {
            const auto it = c >= 0 ? sets_.find(c) : sets_.end();
            if (it == sets_.end()) continue;
            set.resize(words);
            for (std::size_t w = 0; w < words; ++w) set[w] |= it->second[w];
        }
        if (!set.empty()) sets_.emplace(x, std::move(set));
    }
}

Ref ReadSets::partial(Program& p, std::size_t q) const
{
    const Access& a = reads_[q];
    return tangent(
        p, root_, [&](const Access& b) { return same(a, b) ? p.constant(1) : -1; }, {},
        [&](Ref x) {
            const auto it = sets_.find(x);
            return it != sets_.end() && ((it->second[q / 64] >> (q % 64)) & 1u);
        });
}

std::size_t ReadSets::size_apart() const
{
    std::size_t n = 0;
    for (const auto& [x, set] : sets_)
        for (const std::uint64_t w : set) n += static_cast<std::size_t>(std::popcount(w));
    return n;
}

namespace {

// Of a select whose adjoint is `a`: its reverse sweeps by branch, added to `out`; false: swept with the rest.
using SelectSweep = std::function<bool(const Node&, Ref a, std::map<Access, Ref>& out)>;

// The value of x beyond the walls, where the fields, the tables and what is guarded are zero (and 1 for the run-time
// scalars): not finite where x divides by one of them, whatever it takes of the result (the smaller of two values, a
// branch), since beside a wall only some of the values are zero.
Scalar beyond_walls(const Program& p, Ref x, std::unordered_map<Ref, Scalar>& memo)
{
    if (auto it = memo.find(x); it != memo.end()) return it->second;
    const Node& n = p.node(x);
    bool finite = true;
    const auto at = [&](Ref c) {
        const Scalar y = beyond_walls(p, c, memo);
        finite = finite && std::isfinite(PetscRealPart(y));
        return y;
    };
    Scalar v = 0;
    switch (n.op) {
    case Op::Constant: v = n.value; break;
    case Op::Scalar: v = 1; break;
    case Op::Negate: v = -at(n.a); break;
    case Op::Add: v = at(n.a) + at(n.b); break;
    case Op::Subtract: v = at(n.a) - at(n.b); break;
    case Op::Multiply: v = at(n.a) * at(n.b); break;
    case Op::Divide: v = at(n.a) / at(n.b); break;
    case Op::Function: {
        Scalar d;
        pf::unary_eval(n.index, at(n.a), v, d);
        break;
    }
    case Op::Power: v = pf::PowF{n.value}(at(n.a)); break;
    case Op::Binary: {
        Scalar da, db;
        pf::binary_eval(n.index, at(n.a), at(n.b), v, da, db);
        break;
    }
    case Op::StopGradient: v = at(n.a); break;
    case Op::Select: {
        const Scalar c = at(static_cast<Ref>(n.index)), a = at(n.a), b = at(n.b);
        v = PetscRealPart(c) >= 0 ? a : b;
        break;
    }
    default: break; // reads, tables, guards, and sums over them
    }
    return memo[x] = finite ? v : std::numeric_limits<PetscReal>::quiet_NaN();
}

// gradient(), with the selects that `apart` takes over.
std::map<Access, Ref> sweep(Program& p, Ref r, Ref seed, const std::function<bool(const Access&)>& wanted,
                            const SelectSweep& apart)
{
    // The operands an adjoint flows to (a select's condition and a table get none; a dot's go to its pack's values).
    auto children = [&](const Node& n) {
        std::vector<Ref> c;
        switch (n.op) {
        case Op::Negate:
        case Op::Function:
        case Op::Power:
        case Op::Guard: c = {n.a}; break;
        case Op::Add:
        case Op::Subtract:
        case Op::Multiply:
        case Op::Divide:
        case Op::Binary:
        case Op::Select: c = {n.a, n.b}; break;
        case Op::Dot: {
            const Node& pk = p.node(n.a);
            c.assign(pk.list, pk.list + pk.count);
            break;
        }
        case Op::Entry: c = arguments(p, p.node(n.a).a); break;
        default: break;
        }
        return c;
    };
    // The nodes on a path to a wanted read, children before parents.
    std::unordered_map<Ref, bool> active;
    std::vector<Ref> order;
    std::function<bool(Ref)> visit = [&](Ref x) -> bool {
        if (auto it = active.find(x); it != active.end()) return it->second;
        active[x] = false;
        const Node n = p.node(x);
        bool a = false;
        if (n.op == Op::Read) a = wanted(p.accesses()[static_cast<std::size_t>(n.index)]);
        for (Ref c : children(n)) a = visit(c) || a;
        active[x] = a;
        if (a) order.push_back(x);
        return a;
    };
    std::map<Access, Ref> out;
    if (!visit(r)) return out;
    const Terms t{p};
    std::unordered_map<Ref, Ref> adj{{r, seed}};
    // The adjoint of a select's branch is zero where the other branch is
    // taken. Products with it keep that zero as a branch, select(c, x, 0) * f
    // = select(c, x * f, 0), so that a factor that is not finite where the
    // branch is not taken (1 / sqrt(0) of a bound or a norm) multiplies
    // nothing, and sums of the adjoints of one branch stay one select. The
    // same for the adjoint of a guarded value, zero where a read lies beyond
    // the walls: a coefficient that is zero there divides nothing.
    const auto zero = [&](Ref x) { return p.node(x).op == Op::Constant && p.node(x).value == Scalar(0); };
    // Whether x is zero where some select's branch is not taken: such a
    // select, or a sum of them.
    std::unordered_map<Ref, bool> masked_memo;
    std::function<bool(Ref)> masked = [&](Ref x) -> bool {
        if (auto it = masked_memo.find(x); it != masked_memo.end()) return it->second;
        const Node n = p.node(x);
        bool m = false;
        if (n.op == Op::Select) m = zero(n.a) || zero(n.b);
        if (n.op == Op::Add) m = masked(n.a) && masked(n.b);
        masked_memo[x] = m;
        return m;
    };
    // Whether x is zero beyond the walls: a guarded value, a sum of such, or one times a factor that is finite there.
    std::unordered_map<Ref, Scalar> beyond;
    const auto finite = [&](Ref x) { return std::isfinite(PetscRealPart(beyond_walls(p, x, beyond))); };
    std::unordered_map<Ref, bool> guarded_memo;
    std::function<bool(Ref)> guarded = [&](Ref x) -> bool {
        if (auto it = guarded_memo.find(x); it != guarded_memo.end()) return it->second;
        const Node n = p.node(x);
        bool m = false;
        switch (n.op) {
        case Op::Constant: m = n.value == Scalar(0); break;
        case Op::Guard: m = !(p.guards()[static_cast<std::size_t>(n.index)].axes & guard_clamped); break;
        case Op::Negate: m = guarded(n.a); break;
        case Op::Add:
        case Op::Subtract: m = guarded(n.a) && guarded(n.b); break;
        case Op::Select: {
            m = guarded(n.a) && guarded(n.b);
            // The products of scaled(), select(-(a * a), 0, a * f), with such an a.
            const Node c = p.node(static_cast<Ref>(n.index));
            if (!m && zero(n.a) && c.op == Op::Negate) {
                const Node q = p.node(c.a);
                m = q.op == Op::Multiply && q.a == q.b && guarded(q.a);
            }
            break;
        }
        case Op::Multiply: m = (guarded(n.a) && finite(n.b)) || (guarded(n.b) && finite(n.a)); break;
        case Op::Divide: m = guarded(n.a) && finite(p.divide(p.constant(1), n.b)); break;
        default: break;
        }
        guarded_memo[x] = m;
        return m;
    };
    std::function<Ref(Ref, const std::function<Ref(Ref)>&)> scaled = [&](Ref a, const std::function<Ref(Ref)>& by) {
        const Node n = p.node(a);
        if (n.op == Op::Select) {
            if (zero(n.b)) return p.select(n.index, scaled(n.a, by), n.b);
            if (zero(n.a)) return p.select(n.index, n.a, scaled(n.b, by));
        }
        if (n.op == Op::Guard) {
            const GuardSpec g = p.guards()[static_cast<std::size_t>(n.index)];
            if (!(g.axes & guard_clamped)) return p.guard(scaled(n.a, by), g.field, g.stratum, g.offset, g.axes);
        }
        // A sum of them (the adjoints of the branches of several selects) is
        // zero where none is taken: its products are zero there too.
        // For what is zero beyond the walls only with a factor that is not finite there.
        if ((n.op == Op::Add && masked(a)) || (guarded(a) && !finite(by(p.constant(1)))))
            return p.select(p.negate(p.multiply(a, a)), p.constant(0), by(a));
        return by(a);
    };
    const auto times = [&](Ref a, Ref f) { return scaled(a, [&](Ref x) { return p.multiply(x, f); }); };
    const auto sum = [&](Ref a, Ref b) {
        const Node na = p.node(a), nb = p.node(b);
        if (na.op == Op::Select && nb.op == Op::Select && na.index == nb.index) {
            if (zero(na.b) && zero(nb.b)) return p.select(na.index, p.add(na.a, nb.a), na.b);
            if (zero(na.a) && zero(nb.a)) return p.select(na.index, na.a, p.add(na.b, nb.b));
        }
        return p.add(a, b);
    };
    auto add_to = [&](Ref c, Ref term) {
        if (term < 0 || !active[c]) return;
        auto [it, fresh] = adj.try_emplace(c, term);
        if (!fresh) it->second = sum(it->second, term);
    };
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const Ref x = *it;
        const auto ai = adj.find(x);
        if (ai == adj.end()) continue;
        const Ref a = ai->second;
        const Node n = p.node(x); // a copy: building nodes may grow the node list
        switch (n.op) {
        case Op::Read: {
            const Access& acc = p.accesses()[static_cast<std::size_t>(n.index)];
            auto [o, fresh] = out.try_emplace(acc, a);
            if (!fresh) o->second = p.add(o->second, a);
            break;
        }
        case Op::Negate: add_to(n.a, scaled(a, [&](Ref y) { return p.negate(y); })); break;
        case Op::Add:
            add_to(n.a, a);
            add_to(n.b, a);
            break;
        case Op::Subtract:
            add_to(n.a, a);
            add_to(n.b, scaled(a, [&](Ref y) { return p.negate(y); }));
            break;
        case Op::Multiply:
            add_to(n.a, times(a, n.b));
            add_to(n.b, times(a, n.a));
            break;
        case Op::Divide:
            // (a / b): da = 1 / b, db = -(e / b)
            add_to(n.a, scaled(a, [&](Ref y) { return p.divide(y, n.b); }));
            if (active[n.b]) add_to(n.b, scaled(a, [&](Ref y) { return p.negate(p.multiply(y, p.divide(x, n.b))); }));
            break;
        case Op::Function: {
            const Ref f = function_derivative(p, static_cast<PointwiseFunction>(n.index), n.a, x);
            if (f >= 0) add_to(n.a, times(a, f));
            break;
        }
        case Op::Power: {
            if (n.value == Scalar(0)) break;
            if (n.value == Scalar(1))
                add_to(n.a, a);
            else if (n.value == Scalar(2))
                add_to(n.a, times(a, p.multiply(p.constant(2), n.a)));
            else
                add_to(n.a, times(a, p.multiply(p.constant(n.value), p.power(n.a, n.value - Scalar(1)))));
            break;
        }
        case Op::Binary:
            switch (static_cast<PointwiseBinary>(n.index)) {
            case PointwiseBinary::Power:
                if (active[n.a])
                    add_to(n.a, times(a, p.multiply(p.binary(PointwiseBinary::Power, n.a, p.subtract(n.b, p.constant(1))),
                                                    n.b)));
                if (active[n.b]) add_to(n.b, times(a, p.multiply(x, p.function(PointwiseFunction::Log, n.a))));
                break;
            case PointwiseBinary::Atan2: {
                const Ref r2 = p.add(p.multiply(n.a, n.a), p.multiply(n.b, n.b));
                if (active[n.a]) add_to(n.a, times(a, p.divide(n.b, r2)));
                if (active[n.b]) add_to(n.b, times(a, p.negate(p.divide(n.a, r2))));
                break;
            }
            case PointwiseBinary::Min:
            case PointwiseBinary::Max: {
                const bool min = static_cast<PointwiseBinary>(n.index) == PointwiseBinary::Min;
                const Ref first =
                    p.function(PointwiseFunction::Step, min ? p.subtract(n.b, n.a) : p.subtract(n.a, n.b));
                if (active[n.a]) add_to(n.a, times(a, first));
                if (active[n.b]) add_to(n.b, times(a, p.subtract(p.constant(1), first)));
                break;
            }
            default: throw Error("ir::gradient: unexpected binary operation");
            }
            break;
        case Op::Guard: {
            const GuardSpec g = p.guards()[static_cast<std::size_t>(n.index)];
            add_to(n.a, p.guard(a, g.field, g.stratum, g.offset, g.axes));
            break;
        }
        case Op::Select:
            if (apart && apart(n, a, out)) break;
            // To the branch taken (the condition is piecewise constant). Differentiating the branches apart,
            // select(c, d then, d else), computes only the branch taken but measured 2.5 to 10 times slower
            // (the positive bound, the mixing ratio, PPM: branchy loops that no longer vectorize).
            if (active[n.a]) add_to(n.a, p.select(n.index, a, p.constant(0)));
            if (active[n.b]) add_to(n.b, p.select(n.index, p.constant(0), a));
            break;
        case Op::Dot: {
            const DotRow dr = p.dots()[static_cast<std::size_t>(n.index)];
            const Table& tb = p.tables()[static_cast<std::size_t>(dr.table)];
            const Node pk = p.node(n.a);
            const std::vector<Ref> list(pk.list, pk.list + pk.count);
            for (std::size_t q = 0; q < list.size(); ++q) {
                const Scalar w = tb.values[static_cast<std::size_t>(dr.row) * static_cast<std::size_t>(tb.width) + q];
                if (w != Scalar(0)) add_to(list[q], times(a, p.constant(w)));
            }
            break;
        }
        case Op::Entry: {
            // The rows of the Jacobian of the call (of its value, of f'(x) v in x and v, of df_o/dx_i).
            const Node c = p.node(n.a);
            const CallSpec cs = p.calls()[static_cast<std::size_t>(c.index)];
            const std::vector<Ref> x = arguments(p, c.a);
            const auto m = static_cast<std::size_t>(p.functions()[static_cast<std::size_t>(cs.function)]->num_inputs());
            const auto o = static_cast<std::size_t>(n.index);
            const auto any = [&](std::size_t from) {
                return std::any_of(x.begin() + static_cast<std::ptrdiff_t>(from),
                                   x.begin() + static_cast<std::ptrdiff_t>(from + m), [&](Ref e) { return active[e]; });
            };
            const auto to = [&](std::size_t from, const std::vector<Ref>& row, std::size_t out) {
                for (std::size_t i = 0; i < m; ++i)
                    if (active[x[from + i]]) add_to(x[from + i], times(a, row[out * m + i]));
            };
            const std::vector<Ref> x0(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(m));
            switch (cs.mode) {
            case CallMode::Value: to(0, p.call(cs.function, CallMode::Jacobian, x0), o); break;
            case CallMode::Derivative:
                if (any(m)) to(m, p.call(cs.function, CallMode::Jacobian, x0), o);
                if (any(0)) to(0, p.call(cs.function, CallMode::Hessian, x), o);
                break;
            case CallMode::Jacobian: {
                std::vector<Ref> xe = x0;
                for (std::size_t i = 0; i < m; ++i) xe.push_back(p.constant(i == o % m ? 1 : 0));
                to(0, p.call(cs.function, CallMode::Hessian, xe), o / m);
                break;
            }
            default: throw third_derivative(p, cs);
            }
            break;
        }
        default: break;
        }
    }
    (void)t;
    return out;
}

// Expression r with every read replaced by read(access moved by o) and every guard and table access moved by o,
// and with the selects whose condition is `decided` replaced by the branch taken. `guarded` gives the operand of a guard
// where it is not -1.
Ref rebuild(Program& p, Ref r, const Offset& o, const std::function<Ref(const Access&)>& read,
            const std::function<Ref(Ref)>& scalar = nullptr, RefMemo* kept = nullptr,
            const std::function<int(Ref)>& decided = nullptr,
            const std::function<Ref(const GuardSpec&, Ref)>& guarded = nullptr)
{
    RefMemo own;
    RefMemo& memo = kept ? *kept : own;
    std::function<Ref(Ref)> walk = [&](Ref x) -> Ref {
        if (const Ref y = memo.find(x); y >= 0) return y;
        const Node n = p.node(x);
        auto plus = [&](const Offset& a) {
            Offset s;
            for (std::size_t ax = 0; ax < 3; ++ax) s[ax] = a[ax] + o[ax];
            return s;
        };
        Ref y = x;
        switch (n.op) {
        case Op::Constant: break;
        case Op::Scalar:
            if (scalar) y = scalar(x);
            break;
        case Op::Read: {
            Access a = p.accesses()[static_cast<std::size_t>(n.index)];
            a.offset = plus(a.offset);
            y = read(a);
            break;
        }
        case Op::Negate: y = p.negate(walk(n.a)); break;
        case Op::Add: y = p.add(walk(n.a), walk(n.b)); break;
        case Op::Subtract: y = p.subtract(walk(n.a), walk(n.b)); break;
        case Op::Multiply: y = p.multiply(walk(n.a), walk(n.b)); break;
        case Op::Divide: y = p.divide(walk(n.a), walk(n.b)); break;
        case Op::Function: y = p.function(static_cast<PointwiseFunction>(n.index), walk(n.a)); break;
        case Op::Power: y = p.power(walk(n.a), n.value); break;
        case Op::Binary: y = p.binary(static_cast<PointwiseBinary>(n.index), walk(n.a), walk(n.b)); break;
        case Op::Guard: {
            const GuardSpec g = p.guards()[static_cast<std::size_t>(n.index)];
            const Ref a = guarded ? guarded(g, n.a) : Ref(-1);
            y = p.guard(a >= 0 ? a : walk(n.a), g.field, g.stratum, plus(g.offset), g.axes);
            break;
        }
        case Op::StopGradient: y = p.stop_gradient(walk(n.a)); break;
        case Op::Select:
            // `decided`: 1 where the condition is known to hold, 0 where it is known not to, else -1.
            if (const int d = decided ? decided(n.index) : -1; d >= 0)
                y = walk(d ? n.a : n.b);
            else
                y = p.select(walk(n.index), walk(n.a), walk(n.b));
            break;
        case Op::Table: {
            const TableAccess a = p.table_accesses()[static_cast<std::size_t>(n.index)];
            const int axis = p.tables()[static_cast<std::size_t>(a.table)].axis;
            y = p.table(a.table, a.slot, a.shift + o[static_cast<std::size_t>(axis)]);
            break;
        }
        case Op::Pack: {
            std::vector<Ref> v(n.list, n.list + n.count);
            for (Ref& e : v) e = walk(e);
            y = p.pack(v);
            break;
        }
        case Op::Dot: {
            const DotRow dr = p.dots()[static_cast<std::size_t>(n.index)];
            y = p.dot(dr.table, dr.row, walk(n.a));
            break;
        }
        case Op::Call: break; // not a scalar: its Entry nodes rebuild it
        case Op::Entry: {
            const Node c = p.node(n.a);
            const CallSpec cs = p.calls()[static_cast<std::size_t>(c.index)];
            const Ref args = walk(c.a);
            y = p.call(cs.function, cs.mode, arguments(p, args))[static_cast<std::size_t>(n.index)];
            break;
        }
        }
        memo.set(x, y);
        return y;
    };
    return walk(r);
}

// The partials of a sweep with the selects on the conditions of Known (known.hpp) differentiated by branch, so that a
// point computes those of its own class only. In the branches the conditions that follow are decided too. Null when that makes far
// more operations (branches that share most of their work, or classes along several axes).
class SweepByClass {
public:
    SweepByClass(Program& p, const std::function<bool(const Access&)>& wanted) : p_(p), wanted_(wanted) {}

    std::optional<std::map<Access, Ref>> run(Ref r, Ref seed)
    {
        if (!any(r)) return std::nullopt;
        auto out = flags(r, seed, Known(p_));
        if (left_ < 0) return std::nullopt;
        return out;
    }

private:
    using Partials = std::map<Access, Ref>;

    bool any(Ref r) const
    {
        const Known k(p_);
        return find_condition(p_, {r}, [&](Ref c) { return k.subject(c) >= 0; }) >= 0;
    }
    Ref with(Ref r, const Known& k)
    {
        return rebuild(
            p_, r, Offset{0, 0, 0}, [&](const Access& a) { return p_.read_like(a, a.field); }, nullptr, nullptr,
            [&](Ref c) { return k.decided(c); });
    }
    // select(c, a, b) by read.
    Partials joined(Ref c, const Partials& a, const Partials& b)
    {
        Partials out;
        const auto at = [&](const Partials& g, const Access& x) {
            const auto it = g.find(x);
            return it == g.end() ? p_.constant(0) : it->second;
        };
        for (const auto* g : {&a, &b})
            for (const auto& [x, v] : *g)
                if (!out.count(x)) out.emplace(x, p_.select(c, at(a, x), at(b, x)));
        return out;
    }
    // The flag of the form that r is differentiated in first: it holds on the whole grid, and is read all over r.
    Partials flags(Ref r, Ref seed, const Known& k)
    {
        const auto its_flag = [&](Ref x) {
            if (x < 0 || !k.is_flag(x)) return false;
            for (const auto& [s, f] : p_.exterior_flags())
                if (s == p_.node(x).index) return wanted_(Access{f, 0, 0, Offset{0, 0, 0}, true});
            return false;
        };
        const Ref c = find_condition(p_, {r}, [&](Ref x) { return its_flag(k.subject(x)); });
        if (c < 0 || --left_ < 0) return classes(r, seed, k);
        const Known yes = k.where(c, true), no = k.where(c, false);
        const Partials a = flags(with(r, yes), seed, yes);
        return joined(c, a, flags(with(r, no), seed, no));
    }
    Partials classes(Ref r, Ref seed, const Known& k)
    {
        if (left_ < 0) return {};
        return sweep(p_, r, seed, wanted_, [&](const Node& n, Ref a, Partials& out) {
            if (k.subject(n.index) < 0 || --left_ < 0) return false;
            const Known yes = k.where(n.index, true), no = k.where(n.index, false);
            const Partials ga = classes(with(n.a, yes), a, yes);
            for (const auto& [x, v] : joined(n.index, ga, classes(with(n.b, no), a, no))) {
                auto [it, fresh] = out.try_emplace(x, v);
                if (!fresh) it->second = p_.add(it->second, v);
            }
            return true;
        });
    }

    Program& p_;
    const std::function<bool(const Access&)>& wanted_;
    int left_ = 256; // the most branches
};

} // namespace

std::map<Access, Ref> gradient(Program& p, Ref r, Ref seed, const std::function<bool(const Access&)>& wanted)
{
    if (const auto by_class = SweepByClass(p, wanted).run(r, seed)) {
        // (The sweep of all branches at once, for comparison.)
        const auto all = sweep(p, r, seed, wanted, nullptr);
        const auto size_of = [&](const std::map<Access, Ref>& g) {
            std::vector<Statement> s;
            for (const auto& [a, v] : g) s.push_back(Statement{-1, 0, 0, Region{}, v});
            return size(p, s);
        };
        // By class a point computes less, for more code in all: up to three times as much where that is little. Large
        // ones (second derivatives of limited reconstructions, over 100,000 operations by statement) take the
        // smaller, or their kernels would be too large to build (max_stored_nodes).
        constexpr std::size_t large = 50000;
        const std::size_t split = size_of(*by_class), whole = size_of(all);
        if (split <= whole || (split <= large && split <= 3 * whole)) return *by_class;
        return all;
    }
    return sweep(p, r, seed, wanted, nullptr);
}

Ref shifted(Program& p, Ref r, const Offset& o, ShiftMemo* memo)
{
    if (o == Offset{0, 0, 0}) return r;
    return rebuild(
        p, r, o, [&](const Access& a) { return p.read_like(a, a.field); }, nullptr, memo ? &(*memo)[o] : nullptr);
}

Ref renamed(Program& p, Ref r, int from, int to, RefMemo* memo)
{
    const auto flags = p.exterior_flags();
    return rebuild(
        p, r, Offset{0, 0, 0}, [&](const Access& a) { return p.read_like(a, a.field == from ? to : a.field); },
        [&](Ref x) {
            for (const auto& [i, f] : flags)
                if (f == from && i == p.node(x).index) return p.exterior_flag(to);
            return x;
        },
        memo);
}

Ref substituted(Program& p, Ref r, const std::function<Ref(const Access&)>& read, RefMemo* memo)
{
    return rebuild(
        p, r, Offset{0, 0, 0},
        [&](const Access& a) {
            const Ref y = read(a);
            return y >= 0 ? y : p.read_like(a, a.field);
        },
        nullptr, memo);
}

Ref rewritten(Program& p, Ref r, const std::function<Ref(const Access&)>& read, const std::function<Ref(Ref)>& scalar,
              const std::function<Ref(const GuardSpec&, Ref)>& guarded, RefMemo& memo)
{
    return rebuild(p, r, Offset{0, 0, 0}, read, scalar, &memo, nullptr, guarded);
}

bool always_inside(int dim, unsigned stratum, unsigned reader, const Offset& o)
{
    for (int ax = 0; ax < dim; ++ax) {
        const int off = o[static_cast<std::size_t>(ax)];
        const int hi = (stratum >> ax) & 1u ? 1 : 0; // values up to N - hi
        const int rd = (reader >> ax) & 1u ? 1 : 0;  // the reader's points up to N - rd
        if (off < 0 || off - rd > -hi) return false;
    }
    return true;
}

std::vector<Statement> tangent_statements(Program& p, const std::vector<Statement>& forward, int out,
                                          const std::function<Ref(const Access&)>& dot,
                                          const std::function<Ref(int)>& scalar_dot)
{
    std::vector<Statement> s;
    for (const auto& st : forward) {
        const Ref t = tangent(p, st.value, dot, scalar_dot);
        s.push_back(Statement{out, st.stratum, st.component, st.region, t < 0 ? p.constant(0) : t});
    }
    return s;
}

int wall_cells(DM dm, int axis)
{
    const PetscInt* l[3] = {nullptr, nullptr, nullptr};
    PetscInt ranks[3] = {1, 1, 1}, dim = 0;
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    DECLIB_PETSC(DMStagGetNumRanks(dm, &ranks[0], dim > 1 ? &ranks[1] : nullptr, dim > 2 ? &ranks[2] : nullptr));
    DECLIB_PETSC(DMStagGetOwnershipRanges(dm, &l[0], dim > 1 ? &l[1] : nullptr, dim > 2 ? &l[2] : nullptr));
    const auto a = static_cast<std::size_t>(axis);
    return static_cast<int>(std::min(l[a][0], l[a][ranks[a] - 1]));
}

bool beyond_last_ghosts(const Field& f, unsigned stratum, const Offset& o)
{
    const auto per = periodic_axes(f.dm);
    const int w = stencil_width(f);
    for (std::size_t ax = 0; ax < 3; ++ax)
        if (!per[ax] && o[ax] > w - ((stratum >> ax) & 1u ? 0 : 1)) return true;
    return false;
}

bool beyond_ghosts(const Field& f, const Offset& o)
{
    const auto per = periodic_axes(f.dm);
    const int w = stencil_width(f);
    for (std::size_t ax = 0; ax < 3; ++ax)
        if (!per[ax] && std::abs(o[ax]) > w) return true;
    return false;
}

namespace {

// The gather form of the statements' derivatives with respect to `wrt`:
// cot(st, m) the cotangent of st at p + m, guard_field the field whose grid
// tells which points st writes (-1: st's own field).
std::vector<Statement> gather(Program& p, const std::vector<Statement>& forward, int wrt, int out, bool outside,
                              const std::function<Ref(const Statement&, const Offset&)>& cot, int guard_field,
                              GatherLocals* locals = nullptr, bool* folded = nullptr, bool sum_exterior = false)
{
    bool fold = folded && *folded;
    if (folded) *folded = false;
    // The terms again, as reads of temporaries (GatherLocals): the value at q, where the covector at q - m reads it.
    struct LocalTerm {
        unsigned stratum; // of the forward statement: the temporary's
        int component;
        int which;        // the temporary: the read's number in the statement
        Ref value;        // at q
        std::pair<unsigned, int> into; // the covector's stratum and component
        Offset m;
    };
    std::vector<LocalTerm> local_terms, exterior_terms; // of the exterior reads: only where the temporaries are stored
    bool use_locals = locals && guard_field >= 0;
    // Whether the values are written out (GatherLocals::max_expanded). Otherwise `raw` below is the partial alone,
    // not moved, for terms beside the point: it tells along which axes the term reads besides those of m.
    const bool expand = !use_locals || !too_large_to_expand(p, forward, wrt, locals->max_expanded);
    if (locals) locals->expanded = expand;
    std::map<std::pair<unsigned, int>, Ref> sum, sum_out, sum_ext, sum_extbd;
    // The exterior reads of wrt in statements in the domain, by the covector's stratum and component.
    struct OwnedExterior {
        Ref raw;
        int gf;
        unsigned stratum;
        Offset m;
        int local;       // its number in exterior_terms, or -1
        unsigned region; // the guard of the forward point: in the domain, or outside it (guard_outside)
        bool written;    // of a forward statement that writes exterior values at the boundary
        bool clamped = false; // read below a guard_clamped: by forward points next to a wall only
    };
    std::map<std::pair<unsigned, int>, std::vector<OwnedExterior>> owned_ext;
    // The terms of the data part (the cells outside the domain), summed below.
    struct OutsideTerm {
        std::pair<unsigned, int> key;
        Ref raw;
        int gf;
        unsigned stratum;
        Offset m;
        bool beyond; // of a forward statement outside the domain
        int local;   // its number in local_terms, or -1
    };
    std::vector<OutsideTerm> outside_terms;
    ShiftMemo shifts;
    for (const auto& st : forward) {
        const int gf = guard_field >= 0 ? guard_field : st.field;
        const bool ext_st = st.region.kind == Region::Kind::Exterior;
        const bool out_st = st.region.kind == Region::Kind::Outside;
        // Exterior values written at the boundary from the owned points beside it (this function's own output,
        // differentiated again).
        const bool bd_st = st.region.kind == Region::Kind::ExteriorBoundary;
        if (st.region.kind != Region::Kind::Owned) use_locals = false;
        // The reads of wrt in the statement, in a fixed order.
        const ReadSets sets(p, st.value, [&](const Access& b) { return b.field == wrt; });
        const std::vector<Access>& reads = sets.reads();
        RefSet seen;
        std::function<void(Ref)> walk = [&](Ref x) {
            if (!seen.insert(x)) return;
            const Node& n = p.node(x);
            if (n.op == Op::Guard && !ext_st && !out_st && (p.guards()[static_cast<std::size_t>(n.index)].axes & guard_ghosted))
                throw Error("ir: a statement whose reads are cut off at the ghosted box has no gather-form adjoint");
            for (Ref c : operands(n))
                if (c >= 0) walk(c);
        };
        walk(st.value);
        // The exterior reads that are not below a guard_clamped.
        std::set<Access> unclamped;
        RefSet above;
        const std::function<void(Ref)> walk_unclamped = [&](Ref x) {
            const Node& n = p.node(x);
            if (!above.insert(x) || (n.op == Op::Guard && (p.guards()[static_cast<std::size_t>(n.index)].axes & guard_clamped)))
                return;
            if (n.op == Op::Read && p.accesses()[static_cast<std::size_t>(n.index)].exterior)
                unclamped.insert(p.accesses()[static_cast<std::size_t>(n.index)]);
            for (Ref c : operands(n))
                if (c >= 0) walk_unclamped(c);
        };
        walk_unclamped(st.value);
        int which = 0, which_exterior = 0;
        // The temporaries: the partials times the cotangent at the point, by one reverse sweep.
        std::map<Access, Ref> grads;
        if (use_locals && st.region.kind == Region::Kind::Owned && !reads.empty())
            grads = gradient(p, st.value, cot(st, Offset{0, 0, 0}),
                             [&](const Access& b) { return b.field == wrt; });
        for (std::size_t read = 0; read < reads.size(); ++read) {
            const Access& a = reads[read];
            const Ref d = sets.partial(p, read);
            if (d < 0) continue;
            const Offset m{-a.offset[0], -a.offset[1], -a.offset[2]};
            Ref raw = expand || m == Offset{0, 0, 0} ? p.multiply(shifted(p, d, m, &shifts), cot(st, m)) : d;
            // Exterior values go to statements of their own, which keep their expanded values unless the
            // temporaries are stored.
            int local = -1;
            if (use_locals && !a.exterior)
                if (const auto g = grads.find(a); g != grads.end()) {
                    local = static_cast<int>(local_terms.size());
                    local_terms.push_back(LocalTerm{st.stratum, st.component, which++, g->second,
                                                    {a.stratum, a.component}, m});
                }
            if (out_st) {
                // The cells outside the domain that the forward statement writes: read by the covector's own
                // cells beside the walls, and by its data part. Those further away than the ghost layers are in the
                // ghosted box of the rank at the wall, which owns all cells that read them (adjoint_fits()).
                if (a.exterior)
                    throw Error("ir::adjoint_statements: exterior values read outside the domain (adjoint_fits())");
                if (beyond_ghosts(p.field(gf), m))
                    raw = p.guard(p.guard(raw, gf, st.stratum, {0, 0, 0}, guard_clamped), gf, st.stratum, m, guard_ghosted);
                if (!always_inside(p.dimension(), st.stratum, a.stratum, m)) {
                    // (From the last vertex the next cell but one beyond the wall, which is not written.)
                    const Ref read = beyond_last_ghosts(p.field(gf), a.stratum, m) ? p.guard(raw, gf, st.stratum, m, guard_ghosted) : raw;
                    const Ref term = p.guard(read, gf, st.stratum, m, guard_outside);
                    Ref& acc = sum.try_emplace({a.stratum, a.component}, -1).first->second;
                    acc = acc < 0 ? term : p.add(acc, term);
                }
                if (outside)
                    outside_terms.push_back(OutsideTerm{{a.stratum, a.component}, raw, gf, st.stratum, m, true, -1});
                continue;
            }
            if (bd_st) {
                // The covector there is read as exterior values, which are zero at the cells the forward statement
                // does not write.
                if (a.exterior) {
                    for (const unsigned region : {7u, guard_outside})
                        owned_ext[{a.stratum, a.component}].push_back(
                            OwnedExterior{raw, gf, st.stratum, m, -1, region, true});
                } else {
                    Ref& acc = sum.try_emplace({a.stratum, a.component}, -1).first->second;
                    acc = acc < 0 ? raw : p.add(acc, raw);
                }
                continue;
            }
            if (a.exterior && !ext_st) {
                // Decided below: pointwise, or at the boundary.
                int at = -1;
                if (use_locals)
                    if (const auto g = grads.find(a); g != grads.end()) {
                        at = static_cast<int>(exterior_terms.size());
                        exterior_terms.push_back(LocalTerm{st.stratum, st.component, which_exterior++, g->second,
                                                           {a.stratum, a.component}, m});
                    }
                owned_ext[{a.stratum, a.component}].push_back(OwnedExterior{raw, gf, st.stratum, m, at, 7u, false, unclamped.count(a) == 0});
                continue;
            }
            if (a.exterior || ext_st) {
                // Beside the point: the forward statement is cut off at the ghosted box, and so is its covector, whose
                // copies are equal on every rank.
                const Ref cut = m == Offset{0, 0, 0} ? raw : p.guard(raw, gf, st.stratum, m, guard_ghosted);
                // The exterior values of the covector: every cell of the ghosted box, where the forward
                // statement writes (an exterior statement writes all of them).
                if (a.exterior) {
                    const Ref term = ext_st ? cut : p.guard(raw, gf, st.stratum, m);
                    Ref& ae = sum_ext.try_emplace({a.stratum, a.component}, -1).first->second;
                    ae = ae < 0 ? term : p.add(ae, term);
                    continue;
                }
            }
            if (!expand) {
                // (Without a temporary the reverse sweep found the partial to be zero.)
                if (outside && local >= 0)
                    outside_terms.push_back(OutsideTerm{{a.stratum, a.component}, raw, gf, st.stratum, m, false, local});
                continue;
            }
            Ref term = ext_st && m != Offset{0, 0, 0} ? p.guard(raw, gf, st.stratum, m, guard_ghosted) : raw;
            if (!ext_st && !always_inside(p.dimension(), st.stratum, a.stratum, m))
                term = p.guard(raw, gf, st.stratum, m);
            Ref& acc = sum.try_emplace({a.stratum, a.component}, -1).first->second;
            acc = acc < 0 ? term : p.add(acc, term);
            if (outside && !ext_st) outside_terms.push_back(OutsideTerm{{a.stratum, a.component}, raw, gf, st.stratum, m, false, local});
        }
    }
    // The data part. Outside the domain no point p + m is known to be written, so every term is guarded. A
    // cell outside the domain anywhere in the ghosted box reads the forward points p + m: within the ghost
    // layers when m runs along one axis only (beyond a wall along that axis p + m is in the domain only if the
    // other coordinates of p are) and so do the partials (velocity samples across that axis reach further), not
    // in general when it runs along two (the wall columns of a tensor-product basis) or along one while the cell
    // is beyond a wall along another whose plane holds the forward point (index N, a face there): then the terms are
    // gathered over the forward points this rank owns and the copies of each cell are summed over the ranks
    // afterwards (DataWrite::fold, stag::detail::fold_outside()). So are the terms of forward points outside the
    // domain, unless they are the cell itself.
    std::unordered_map<Ref, unsigned> axes_read; // the axes along which an expression reads beside the point
    const std::function<unsigned(Ref)> reads_along = [&](Ref x) -> unsigned {
        if (const auto it = axes_read.find(x); it != axes_read.end()) return it->second;
        const Node& n = p.node(x);
        unsigned axes = 0;
        if (n.op == Op::Read)
            for (std::size_t ax = 0; ax < 3; ++ax)
                axes |= p.accesses()[static_cast<std::size_t>(n.index)].offset[ax] != 0 ? 1u << ax : 0u;
        for (Ref c : operands(n))
            if (c >= 0) axes |= reads_along(c);
        axes_read.emplace(x, axes);
        return axes;
    };
    for (const auto& t : outside_terms) {
        if (fold) break;
        unsigned along = 0;
        for (std::size_t ax = 0; ax < 3; ++ax) along |= t.m[ax] != 0 ? 1u << ax : 0u;
        // Beyond a high wall along an axis where the cell is an interval and the forward point a vertex.
        const unsigned plane = t.key.first & ~t.stratum & ~along;
        fold = std::popcount(along) > (t.beyond ? 0 : 1) || (along != 0 && plane != 0) ||
               (reads_along(t.raw) & ~along) != 0;
    }
    for (const auto& t : outside_terms) {
        if (!expand) break;
        const unsigned owned = fold ? guard_owned : 0u;
        const bool itself = t.beyond && !fold && t.stratum == t.key.first;
        const Ref g = itself ? t.raw : p.guard(t.raw, t.gf, t.stratum, t.m, (t.beyond ? guard_outside : 7u) | owned);
        Ref& ao = sum_out.try_emplace(t.key, -1).first->second;
        ao = ao < 0 ? g : p.add(ao, g);
    }
    if (folded) *folded = fold;
    // Exterior values read at the point only, by statements that read nothing else beside it: the covector's
    // exterior values everywhere in the ghosted box, where the forward statement writes. Otherwise (the inflow
    // data of a stencil): at the cells outside the domain and in boundary planes, over the forward points the
    // rank owns, the copies summed afterwards.
    // Whether r reads only at the point (reads, guards and tables at offset 0; not the temporaries of the statements,
    // whose values may read beside it).
    auto pointwise = [&](Ref r) {
        RefSet seen;
        bool ok = true;
        std::function<void(Ref)> walk = [&](Ref x) {
            if (!ok || !seen.insert(x)) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (a.offset != Offset{0, 0, 0} || (a.field != wrt && is_temporary(p, a.field))) ok = false;
            }
            if (n.op == Op::Guard && p.guards()[static_cast<std::size_t>(n.index)].offset != Offset{0, 0, 0}) ok = false;
            if (n.op == Op::Table && p.table_accesses()[static_cast<std::size_t>(n.index)].shift != 0) ok = false;
            for (Ref c : operands(n))
                if (c >= 0) walk(c);
        };
        walk(r);
        return ok;
    };
    std::map<std::pair<unsigned, int>, std::vector<int>> extbd_locals; // the terms of sum_extbd in exterior_terms
    // One kind for all strata and components: the sum over the copies takes in all exterior values of the field.
    bool beside = sum_exterior;
    for (const auto& [key, terms] : owned_ext)
        for (const auto& t : terms) beside = beside || t.written || t.m != Offset{0, 0, 0} || !pointwise(t.raw);
    for (const auto& [key, terms] : owned_ext) {
        const bool stored = std::all_of(terms.begin(), terms.end(), [](const OwnedExterior& t) { return t.local >= 0; });
        if (beside && (stored || !expand))
            for (const auto& t : terms)
                if (t.local >= 0) extbd_locals[key].push_back(t.local);
        for (const auto& t : terms) {
            if (beside && !expand) break; // from the temporaries, below
            const Ref raw = t.clamped ? p.guard(t.raw, t.gf, t.stratum, t.m, guard_clamped) : t.raw;
            const Ref term = beside ? p.guard(raw, t.gf, t.stratum, t.m, t.region | guard_owned)
                                    : p.guard(t.raw, t.gf, t.stratum, t.m);
            Ref& ae = (beside ? sum_extbd : sum_ext).try_emplace(key, -1).first->second;
            ae = ae < 0 ? term : p.add(ae, term);
        }
    }
    std::vector<Statement> s;
    const Field f = p.field(wrt); // a copy: adding the temporaries may grow the field list
    bool offsets = false;
    for (const auto& t : local_terms) offsets = offsets || t.m != Offset{0, 0, 0};
    std::map<std::pair<unsigned, int>, Ref> local_sum, local_out, local_ext;
    const bool in_domain = offsets || !expand || (use_locals && locals->at_point && !local_terms.empty());
    if (use_locals && (in_domain || !extbd_locals.empty())) {
        // (Statements may read exterior values only: the sums that block stencils take beyond a wall.)
        if (!in_domain) local_terms.clear();
        int count = 0;
        for (const auto& t : local_terms) count = std::max(count, t.which + 1);
        const SpacePtr space = p.field(guard_field).space;
        const std::string cname = p.field(guard_field).name, wname = p.field(wrt).name;
        const int group = p.new_local_group();
        for (int j = 0; j < count; ++j)
            locals->fields.push_back(p.add_temporary(space,
                                                     "partials in read " + std::to_string(j) + " of " + wname +
                                                         " times the cotangent " + cname,
                                                     group));
        for (const auto& t : local_terms) {
            const int tf = locals->fields[static_cast<std::size_t>(t.which)];
            locals->locals.push_back(Statement{tf, t.stratum, t.component, Region{}, t.value});
            // Guarded as the expanded terms are: the temporary holds values only where the forward statement
            // writes.
            Ref r = p.read(tf, t.stratum, t.component, t.m);
            if (!always_inside(p.dimension(), t.stratum, t.into.first, t.m))
                r = p.guard(r, guard_field, t.stratum, t.m);
            Ref& acc = local_sum.try_emplace(t.into, -1).first->second;
            acc = acc < 0 ? r : p.add(acc, r);
        }
        // The data part, gathered from the same temporaries, guarded as its expanded terms are.
        std::set<std::pair<unsigned, int>> expanded;
        for (const auto& t : outside_terms) {
            if (t.local < 0 || !in_domain) {
                expanded.insert(t.key);
                continue;
            }
            const LocalTerm& l = local_terms[static_cast<std::size_t>(t.local)];
            const Ref r = p.guard(p.read(locals->fields[static_cast<std::size_t>(l.which)], l.stratum, l.component, l.m),
                                  guard_field, l.stratum, l.m, 7u | (fold ? guard_owned : 0u));
            Ref& acc = local_out.try_emplace(t.key, -1).first->second;
            acc = acc < 0 ? r : p.add(acc, r);
        }
        for (const auto& k : expanded) local_out.erase(k);
        // The exterior values, gathered from temporaries of their own and guarded as their expanded terms are.
        if (!extbd_locals.empty()) {
            int more = 0;
            for (const auto& t : exterior_terms) more = std::max(more, t.which + 1);
            std::vector<int> ext_fields;
            for (int j = 0; j < more; ++j)
                ext_fields.push_back(p.add_temporary(space,
                                                     "partials in exterior read " + std::to_string(j) + " of " + wname +
                                                         " times the cotangent " + cname,
                                                     group));
            std::set<int> used;
            for (const auto& [key, terms] : extbd_locals)
                for (int k : terms) {
                    const LocalTerm& t = exterior_terms[static_cast<std::size_t>(k)];
                    const int tf = ext_fields[static_cast<std::size_t>(t.which)];
                    used.insert(tf);
                    locals->stored_locals.push_back(Statement{tf, t.stratum, t.component, Region{}, t.value});
                    const Ref r = p.guard(p.read(tf, t.stratum, t.component, t.m), guard_field, t.stratum, t.m,
                                          7u | guard_owned);
                    Ref& acc = local_ext.try_emplace(key, -1).first->second;
                    acc = acc < 0 ? r : p.add(acc, r);
                }
            locals->stored_fields.assign(used.begin(), used.end());
        }
    }
    if (!expand) {
        sum = local_sum;
        sum_out = local_out;
        sum_extbd = local_ext;
    }
    const bool any_locals = locals && (!locals->fields.empty() || !locals->stored_fields.empty());
    for (unsigned axes = 0; axes < 8; ++axes)
        if ((f.strata >> axes) & 1u)
            for (int c = 0; c < f.ncomp; ++c) {
                auto it = sum.find({axes, c});
                s.push_back(Statement{out, axes, c, Region{}, it == sum.end() ? p.constant(0) : it->second});
                if (any_locals) {
                    auto lt = local_sum.find({axes, c});
                    locals->values.push_back(lt == local_sum.end() ? Ref(-1) : lt->second);
                }
            }
    for (const auto& [key, v] : sum_ext) s.push_back(Statement{out, key.first, key.second, Region{Region::Kind::Exterior}, v});
    for (const auto& [key, v] : sum_extbd) {
        // Pointwise exterior parts would be summed over the ranks' copies with them.
        if (sum_ext.count(key))
            throw Error("ir::adjoint_statements: exterior values read both at the point and beside it (adjoint_fits())");
        s.push_back(Statement{out, key.first, key.second, Region{Region::Kind::ExteriorBoundary}, v});
        if (const auto lt = local_ext.find(key); lt != local_ext.end()) {
            locals->stored_values.resize(s.size(), Ref(-1));
            locals->stored_values.back() = lt->second;
        }
    }
    if (outside)
        for (unsigned axes = 0; axes < 8; ++axes)
            if ((f.strata >> axes) & 1u)
                for (int c = 0; c < f.ncomp; ++c) {
                    auto it = sum_out.find({axes, c});
                    s.push_back(Statement{out, axes, c, Region{Region::Kind::Outside},
                                          it == sum_out.end() ? p.constant(0) : it->second});
                    if (any_locals) {
                        locals->stored_values.resize(s.size(), Ref(-1));
                        if (auto lt = local_out.find({axes, c}); lt != local_out.end())
                            locals->stored_values.back() = lt->second;
                    }
                }
    // The covector's exterior values keep their expanded values, and its data part unless the temporaries are
    // stored.
    if (any_locals) {
        locals->values.resize(s.size(), Ref(-1));
        locals->stored_values.resize(s.size(), Ref(-1));
    }
    return s;
}

bool writes_exterior(const Statement& st)
{
    return st.region.kind == Region::Kind::Exterior || st.region.kind == Region::Kind::ExteriorBoundary;
}

} // namespace

bool too_large_to_expand(Program& p, const std::vector<Statement>& forward, int wrt, std::size_t most)
{
    if (most == std::numeric_limits<std::size_t>::max()) return false;
    // The partials that go to one offset share their operations, those at different offsets none.
    std::map<Offset, std::vector<Statement>> at;
    for (const auto& st : forward) {
        if (st.region.kind != Region::Kind::Owned) return false;
        const ReadSets sets(p, st.value, [&](const Access& b) { return b.field == wrt; });
        for (std::size_t q = 0; q < sets.reads().size(); ++q) {
            if (const Ref d = sets.partial(p, q); d >= 0) at[sets.reads()[q].offset].push_back(Statement{st.field, st.stratum, st.component, Region{}, d});
        }
    }
    std::size_t n = 0;
    for (const auto& [m, partials] : at) n += size(p, partials);
    return n > most && at.size() > 1;
}

namespace {

// What the caller asked of `l`, without results.
GatherLocals cleared(const GatherLocals& l)
{
    GatherLocals r;
    r.max_expanded = l.max_expanded;
    r.at_point = l.at_point;
    return r;
}

} // namespace

std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int cot, int out,
                                          bool outside, GatherLocals* locals, bool* folded)
{
    if (locals) *locals = cleared(*locals);
    return gather(
        p, forward, wrt, out, outside,
        [&](const Statement& st, const Offset& m) {
            return writes_exterior(st) ? p.read_exterior(cot, st.stratum, st.component, m)
                                       : p.read(cot, st.stratum, st.component, m);
        },
        cot, locals, folded);
}

void take_out_cotangent(Program& p, int cot, std::vector<Statement>& locals, std::vector<Statement>& gathered)
{
    // What every statement reads, in order. (Not by ReadSets, which keeps the reads below each node too.)
    std::vector<std::vector<Access>> reads_of;
    std::vector<std::size_t> last(p.nodes().size(), 0); // the statement that visited a node last, from 1 on
    std::vector<Ref> stack;
    for (const auto& t : locals) {
        const std::size_t now = reads_of.size() + 1;
        std::set<Access> found;
        stack.assign(1, t.value);
        while (!stack.empty()) {
            const Ref x = stack.back();
            stack.pop_back();
            if (x < 0 || last[static_cast<std::size_t>(x)] == now) continue;
            last[static_cast<std::size_t>(x)] = now;
            const Node& n = p.node(x);
            if (n.op == Op::Read) found.insert(p.accesses()[static_cast<std::size_t>(n.index)]);
            for (Ref c : operands(n)) stack.push_back(c);
        }
        reads_of.emplace_back(found.begin(), found.end());
    }
    std::map<int, std::vector<Access>> reads; // by temporary: what its statements read
    for (std::size_t k = 0; k < locals.size(); ++k) {
        auto& r = reads[locals[k].field];
        r.insert(r.end(), reads_of[k].begin(), reads_of[k].end());
    }
    // The temporaries whose values depend on the cotangent, themselves or through others.
    std::set<int> depend;
    for (bool more = true; more;) {
        more = false;
        for (const auto& [f, r] : reads)
            if (!depend.count(f) && std::any_of(r.begin(), r.end(), [&](const Access& a) {
                    return a.field == cot || depend.count(a.field) > 0;
                })) {
                depend.insert(f);
                more = true;
            }
    }
    std::map<std::tuple<int, unsigned, int>, Access> factor; // by temporary, stratum and component
    for (std::size_t k = 0; k < locals.size(); ++k) {
        const Statement& t = locals[k];
        std::vector<Access> r;
        for (const Access& a : reads_of[k])
            if (a.field == cot || depend.count(a.field) > 0) r.push_back(a);
        if (r.size() == 1 && r.front().field == cot && !r.front().exterior && r.front().offset == Offset{0, 0, 0})
            factor.emplace(std::tuple{t.field, t.stratum, t.component}, r.front());
    }
    if (factor.empty()) return;
    // The partials are linear in the cotangent.
    RefMemo ones;
    for (auto& t : locals)
        if (factor.count({t.field, t.stratum, t.component}))
            t.value = substituted(
                p, t.value, [&](const Access& a) { return a.field == cot ? p.constant(1) : Ref(-1); }, &ones);
    RefMemo memo;
    for (auto* statements : {&locals, &gathered}) // (some temporaries gather others: the covectors of a node's own)
        for (auto& t : *statements)
            t.value = substituted(
                p, t.value,
                [&](const Access& a) -> Ref {
                    const auto it = factor.find({a.field, a.stratum, a.component});
                    if (it == factor.end()) return -1;
                    return p.multiply(p.read_like(a, a.field), p.read_like(it->second, cot, a.offset));
                },
                &memo);
}

Ref store_reduced_term(Program& p, int cot, const Statement& term, std::vector<int>& more, std::vector<int>& fields,
                       std::vector<Statement>& locals)
{
    const ReadSets sets(p, term.value, [&](const Access& a) { return a.field == cot || p.field(a.field).node <= -2; });
    if (sets.reads().size() != 1) return -1;
    const Access a = sets.reads().front();
    if (a.field != cot || a.exterior || a.offset != Offset{0, 0, 0}) return -1;
    const auto taken = [&](int f) {
        return std::any_of(locals.begin(), locals.end(), [&](const Statement& t) {
            return t.field == f && t.stratum == a.stratum && t.component == a.component;
        });
    };
    auto it = std::find_if(more.begin(), more.end(), [&](int f) { return !taken(f); });
    if (it == more.end()) {
        const Field& c = p.field(cot);
        const std::string what = "partials in the reductions, " + std::to_string(more.size()) + ". term with " + c.name;
        const SpacePtr space = c.space;
        more.push_back(p.add_temporary(space, what, p.new_local_group()));
        fields.push_back(more.back());
        it = more.end() - 1;
    }
    const Ref partial =
        substituted(p, term.value, [&](const Access& x) { return x.field == cot ? p.constant(1) : Ref(-1); });
    locals.push_back(Statement{*it, a.stratum, a.component, Region{}, partial});
    return p.multiply(p.read(*it, a.stratum, a.component), p.read(cot, a.stratum, a.component));
}

bool worth_storing(const Program& p, const std::vector<Statement>& statements)
{
    constexpr std::size_t least = 40; // operations by statement
    return !statements.empty() && size(p, statements) >= least * statements.size();
}

std::optional<StoredTangent> stored_tangent(Program& p, const std::vector<Statement>& forward,
                                            const std::vector<Statement>& direct, int wrt, int dir, const SpacePtr& space,
                                            const std::vector<int>& active, const std::function<Ref(int)>& scalar_dot)
{
    constexpr std::size_t written_out = 6; // the most operations of a partial that is not stored
    constexpr std::size_t most = 64;       // the most partials of a statement
    if (!worth_storing(p, direct)) return std::nullopt;
    const auto size_of = [&](Ref r) { return size(p, {Statement{-1, 0, 0, Region{}, r}}); };
    StoredTangent out;
    out.values.assign(forward.size(), -1);
    int group = -1;
    std::vector<Statement> gathered, replaced;
    std::map<unsigned, RefMemo> clamped;
    for (std::size_t k = 0; k < forward.size(); ++k) {
        const Statement& st = forward[k];
        if (st.region.kind != Region::Kind::Owned) continue;
        std::vector<std::pair<Ref, Ref>> terms; // a partial, and what it is multiplied by
        for (const auto& [a, d] : gradient(p, st.value, p.constant(1), [&](const Access& x) { return x.field == wrt; }))
            if (!a.exterior) terms.emplace_back(d, p.read_like(a, dir));
        for (int s : active) {
            const Ref d = tangent(p, st.value, [](const Access&) { return Ref(-1); },
                                  [&](int q) { return q == s ? p.constant(1) : Ref(-1); });
            if (d >= 0) terms.emplace_back(d, scalar_dot(s));
        }
        std::size_t used = 0;
        Ref sum = -1;
        std::vector<Statement> mine;
        for (const auto& [partial, along] : terms) {
            Ref d = partial;
            if (size_of(partial) > written_out) {
                if (used == out.fields.size()) {
                    if (group < 0) group = p.new_local_group();
                    out.fields.push_back(p.add_temporary(space, "partial " + std::to_string(used), group));
                }
                const int f = out.fields[used++];
                mine.push_back(Statement{f, st.stratum, st.component, Region{}, partial});
                d = p.read(f, st.stratum, st.component);
            }
            const Ref t = p.multiply(d, along);
            sum = sum < 0 ? t : p.add(sum, t);
        }
        if (used == 0) continue;
        if (used > most) return std::nullopt;
        gathered.push_back(Statement{st.field, st.stratum, st.component, st.region, sum});
        replaced.push_back(direct[k]);
        const Ref beyond = tangent(p, st.value, [&](const Access& a) {
            return a.field == wrt && a.exterior ? p.read_like(a, dir) : Ref(-1);
        });
        if (beyond >= 0) {
            const Ref has = p.exterior_flag(dir);
            sum = p.add(sum, p.select(p.subtract(has, p.constant(0.5)), beyond, p.constant(0)));
        }
        // The stencils of all wall classes are read here: beyond the ghost layers only with a partial of zero.
        out.values[k] = clamped_at_walls(p, sum, st.stratum, &clamped[st.stratum]);
        out.locals.insert(out.locals.end(), mine.begin(), mine.end());
    }
    if (gathered.empty() || size(p, replaced) < 3 * size(p, gathered)) return std::nullopt;
    return out;
}

void relay_wide_reads(Program& p, int cot, std::vector<int>& fields, std::vector<Statement>& locals,
                      std::vector<Statement>& gathered)
{
    std::set<int> stored(fields.begin(), fields.end());
    std::map<int, std::vector<std::pair<unsigned, int>>> of; // the strata and components of each temporary
    for (const auto& t : locals) of[t.field].emplace_back(t.stratum, t.component);
    std::set<std::pair<unsigned, int>> of_cot;
    for (const auto& t : gathered) {
        const ReadSets sets(p, t.value, [&](const Access& a) { return a.field == cot && !a.exterior; });
        for (const Access& a : sets.reads()) of_cot.emplace(a.stratum, a.component);
    }
    of[cot].assign(of_cot.begin(), of_cot.end());
    stored.insert(cot);
    std::map<std::pair<int, Offset>, int> relay; // by temporary and shift
    int group = -1;
    for (auto& st : gathered)
        st.value = substituted(p, st.value, [&](const Access& a) -> Ref {
            if (!stored.count(a.field) || a.exterior) return -1;
            const int w = stencil_width(p.field(a.field));
            Offset beyond{0, 0, 0}, rest = a.offset;
            for (std::size_t ax = 0; ax < 3; ++ax) {
                rest[ax] = std::clamp(a.offset[ax], -w, w);
                beyond[ax] = a.offset[ax] - rest[ax];
            }
            if (beyond == Offset{0, 0, 0}) return -1;
            const auto [it, fresh] = relay.try_emplace({a.field, beyond}, -1);
            if (fresh) {
                if (group < 0) group = p.new_local_group();
                const SpacePtr space = p.field(a.field).space;
                const std::string what = p.field(a.field).what + ", " + std::to_string(relay.size()) + ". shift";
                it->second = p.add_temporary(space, what, group);
                fields.push_back(it->second);
                for (const auto& [stratum, component] : of[a.field])
                    locals.push_back(Statement{it->second, stratum, component, Region{},
                                               p.guard(p.read(a.field, stratum, component, beyond), a.field, stratum,
                                                       beyond)});
            }
            return p.read(it->second, a.stratum, a.component, rest);
        });
}

bool adjoint_fits(const Program& p, const std::vector<Statement>& forward, int wrt, bool beside)
{
    for (const auto& st : forward) {
        const bool out_st = st.region.kind == Region::Kind::Outside;
        std::array<RefSet, 2> seen;
        bool ok = true;
        // cut: under a guard at the ghosted box.
        std::function<void(Ref, bool)> walk = [&](Ref x, bool cut) {
            if (!ok || !seen[cut].insert(x)) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (a.field == wrt && out_st && !beside && a.offset != Offset{0, 0, 0}) ok = false;
                if (a.field == wrt && a.offset != Offset{0, 0, 0} && !cut && st.region.kind == Region::Kind::Exterior)
                    ok = false;
                if (a.field == wrt && a.exterior && out_st) ok = false;
                if (a.field == wrt && out_st && beyond_ghosts(p.field(wrt), a.offset))
                    for (int ax = 0; ax < p.dimension(); ++ax)
                        if (std::abs(a.offset[static_cast<std::size_t>(ax)]) > wall_cells(p.field(wrt).dm, ax)) ok = false;
            }
            cut = cut || (n.op == Op::Guard && (p.guards()[static_cast<std::size_t>(n.index)].axes & guard_ghosted));
            for (Ref c : operands(n))
                if (c >= 0) walk(c, cut);
        };
        walk(st.value, false);
        if (!ok) return false;
    }
    return true;
}

std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int out,
                                          const std::function<Ref(const Statement&, const Offset&)>& cot)
{
    return gather(p, forward, wrt, out, false, cot, -1);
}

std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int out,
                                          const std::function<Ref(const Statement&, const Offset&)>& cot,
                                          int guard_field, GatherLocals* locals, bool outside, bool* folded,
                                          bool sum_exterior)
{
    if (locals) *locals = cleared(*locals);
    return gather(p, forward, wrt, out, outside, cot, guard_field, locals, folded, sum_exterior);
}

std::size_t size(const Program& p, const std::vector<Statement>& statements)
{
    std::vector<char> seen(p.nodes().size(), 0);
    std::vector<Ref> stack;
    std::size_t n = 0;
    for (const auto& st : statements) stack.push_back(st.value);
    while (!stack.empty()) {
        const Ref r = stack.back();
        stack.pop_back();
        if (r < 0 || seen[static_cast<std::size_t>(r)]) continue;
        seen[static_cast<std::size_t>(r)] = 1;
        ++n;
        for (Ref c : operands(p.node(r))) stack.push_back(c);
    }
    return n;
}

bool reads_fit(const Program& p, const std::vector<Statement>& statements, std::string& why)
{
    // The most cells between a wall and a point whose stencil is picked by its distance to the wall.
    constexpr int near_wall = 8;
    // The nodes checked, by the stratum of the statement and the guards around them (walk() below).
    std::map<std::tuple<unsigned, unsigned, Offset, Offset>, RefSet> seen;
    for (const auto& st : statements) {
        bool ok = true;
        // guarded: the axes along which a guard around x cuts the reads off at walls; owned: with guard_owned in
        // it, the offset of the point that a guard around x has among those this rank owns; clamped: with
        // guard_clamped in it, the offset of the point whose distance to the walls picks the read.
        using Walk = std::function<void(Ref, unsigned, const Offset&, const Offset&, RefSet&)>;
        const Walk walk = [&](Ref x, unsigned guarded, const Offset& owned, const Offset& clamped, RefSet& done) {
            if (!ok || !done.insert(x)) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                const Field& fd = p.field(a.field);
                const int w = stencil_width(fd);
                const auto per = periodic_axes(fd.dm);
                for (int ax = 0; ax < p.dimension() && ok; ++ax) {
                    const std::size_t ua = static_cast<std::size_t>(ax);
                    const int off = a.offset[ua];
                    int need = std::abs(off);
                    if (guarded & guard_owned) need = std::abs(off - owned[ua]);
                    if (guarded & guard_ghosted) need = 0; // the guard cuts the read off at the ghosted box
                    // Beyond the ghost layers only next to a wall (clamped_at_walls()): on the wall's own rank. The
                    // gather form reads for a point beside it, which must be on that rank too.
                    else if (!per[ua] && (guarded & guard_clamped)) {
                        const int beside = std::abs(clamped[ua] - (guarded & guard_owned ? owned[ua] : 0));
                        const int cells = wall_cells(fd.dm, ax);
                        if (beside == 0 || cells >= near_wall + beside) need -= std::min(need, cells - 1);
                    }
                    else if (!per[ua] && !((guarded >> ax) & 1u) && !(guarded & guard_clamped)) {
                        const int top = (st.stratum >> ax) & 1u ? 1 : 0;
                        need = std::max({need, -off, off - top + 1});
                    }
                    if (need > w) {
                        why = "reading " + fd.name + " needs " + std::to_string(need) + " ghost layers along axis " +
                              std::to_string(ax) + ", its stencil width is " + std::to_string(w);
                        ok = false;
                    }
                }
            }
            if (n.op != Op::Guard) {
                for (Ref c : operands(n))
                    if (c >= 0) walk(c, guarded, owned, clamped, done);
                return;
            }
            const GuardSpec& spec = p.guards()[static_cast<std::size_t>(n.index)];
            const unsigned g = guarded | spec.axes;
            const Offset at = spec.axes & guard_owned ? spec.offset : owned;
            // (A guard below one at the owned point itself does not take back what that says.)
            const bool settled = (guarded & guard_clamped) && (guarded & guard_owned) && clamped == owned;
            const Offset picked = (spec.axes & guard_clamped) && !settled ? spec.offset : clamped;
            for (Ref c : operands(n))
                if (c >= 0) walk(c, g, at, picked, seen[{st.stratum, g, at, picked}]);
        };
        const Offset here{0, 0, 0};
        walk(st.value, 0u, here, here, seen[{st.stratum, 0u, here, here}]);
        if (!ok) return false;
    }
    return true;
}

Ref clamped_at_walls(Program& p, Ref r, unsigned stratum, RefMemo* memo)
{
    const auto read = [&](const Access& a) -> Ref {
        const Field& fd = p.field(a.field);
        const int w = stencil_width(fd);
        const auto per = periodic_axes(fd.dm);
        bool beyond = false;
        for (int ax = 0; ax < p.dimension(); ++ax) {
            const int off = a.offset[static_cast<std::size_t>(ax)], top = (stratum >> ax) & 1u ? 1 : 0;
            if (!per[static_cast<std::size_t>(ax)] && (off - top + 1 > w || -off > w)) beyond = true;
        }
        return beyond ? p.guard(p.read_like(a, a.field), a.field, a.stratum, {0, 0, 0}, guard_clamped) : Ref(-1);
    };
    return substituted(p, r, read, memo);
}

} // namespace declib::ir
