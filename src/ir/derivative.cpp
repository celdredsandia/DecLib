#include "ir/derivative.hpp"

#include <algorithm>
#include <map>
#include <set>

#include "declib/core/error.hpp"
#include "ir/group.hpp"

namespace declib::ir {

namespace {

bool same(const Access& a, const Access& b) { return !(a < b) && !(b < a); }

// Sums and products of tangents, where -1 stands for zero.
struct Terms {
    Program& p;
    Ref add(Ref a, Ref b) const { return a < 0 ? b : b < 0 ? a : p.add(a, b); }
    Ref subtract(Ref a, Ref b) const { return b < 0 ? a : a < 0 ? p.negate(b) : p.subtract(a, b); }
    Ref times(Ref d, Ref t) const { return t < 0 ? -1 : p.multiply(d, t); } // d * t
};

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

Ref tangent(Program& p, Ref r, const std::function<Ref(const Access&)>& dot, const std::function<Ref(int)>& scalar_dot)
{
    const Terms t{p};
    std::map<Ref, Ref> memo;
    std::function<Ref(Ref)> walk = [&](Ref x) -> Ref {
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
        }
        memo[x] = d;
        return d;
    };
    return walk(r);
}

namespace {

// Expression r with every read replaced by read(access moved by o) and every guard and table access moved by o.
Ref rebuild(Program& p, Ref r, const Offset& o, const std::function<Ref(const Access&)>& read,
            const std::function<Ref(Ref)>& scalar = nullptr)
{
    std::map<Ref, Ref> memo;
    std::function<Ref(Ref)> walk = [&](Ref x) -> Ref {
        if (auto it = memo.find(x); it != memo.end()) return it->second;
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
            y = p.guard(walk(n.a), g.field, g.stratum, plus(g.offset), g.axes);
            break;
        }
        case Op::StopGradient: y = p.stop_gradient(walk(n.a)); break;
        case Op::Select: y = p.select(walk(n.index), walk(n.a), walk(n.b)); break;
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
        }
        memo[x] = y;
        return y;
    };
    return walk(r);
}

} // namespace

Ref shifted(Program& p, Ref r, const Offset& o)
{
    if (o == Offset{0, 0, 0}) return r;
    return rebuild(p, r, o, [&](const Access& a) { return p.read_like(a, a.field); });
}

Ref without_exterior(Program& p, Ref r)
{
    // The exterior flags (Program::exterior_flag()) read 0 there too.
    const auto flags = p.exterior_flags();
    return rebuild(
        p, r, Offset{0, 0, 0}, [&](const Access& a) { return a.exterior ? p.constant(0) : p.read_like(a, a.field); },
        [&](Ref x) {
            for (const auto& [i, f] : flags)
                if (i == p.node(x).index) return p.constant(0);
            return x;
        });
}

Ref renamed(Program& p, Ref r, int from, int to)
{
    return rebuild(p, r, Offset{0, 0, 0},
                   [&](const Access& a) { return p.read_like(a, a.field == from ? to : a.field); });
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

namespace {

// The gather form of the statements' derivatives with respect to `wrt`:
// cot(st, m) the cotangent of st at p + m, guard_field the field whose grid
// tells which points st writes (-1: st's own field).
std::vector<Statement> gather(Program& p, const std::vector<Statement>& forward, int wrt, int out, bool outside,
                              const std::function<Ref(const Statement&, const Offset&)>& cot, int guard_field)
{
    std::map<std::pair<unsigned, int>, Ref> sum, sum_out, sum_ext, sum_extbd;
    // The exterior reads of wrt in statements in the domain, by the covector's stratum and component.
    struct OwnedExterior {
        Ref raw;
        int gf;
        unsigned stratum;
        Offset m;
    };
    std::map<std::pair<unsigned, int>, std::vector<OwnedExterior>> owned_ext;
    for (const auto& st : forward) {
        const int gf = guard_field >= 0 ? guard_field : st.field;
        const bool ext_st = st.region.kind == Region::Kind::Exterior;
        const bool out_st = st.region.kind == Region::Kind::Outside;
        // The reads of wrt in the statement, in a fixed order.
        std::set<Access> reads;
        std::set<Ref> seen;
        std::function<void(Ref)> walk = [&](Ref x) {
            if (!seen.insert(x).second) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (a.field == wrt) reads.insert(a);
            }
            for (Ref c : operands(n))
                if (c >= 0) walk(c);
        };
        walk(st.value);
        for (const Access& a : reads) {
            const Ref d = tangent(p, st.value, [&](const Access& b) { return same(a, b) ? p.constant(1) : -1; });
            if (d < 0) continue;
            const Offset m{-a.offset[0], -a.offset[1], -a.offset[2]};
            const Ref raw = p.multiply(shifted(p, d, m), cot(st, m));
            if (out_st) {
                // The data part written from the data part, pointwise (adjoint_fits()): every cell outside the
                // domain that the forward statement writes.
                if (m != Offset{0, 0, 0} || a.exterior || !outside)
                    throw Error("ir::adjoint_statements: a statement outside the domain that is not a pointwise "
                                "map of the data (adjoint_fits())");
                Ref& ao = sum_out.try_emplace({a.stratum, a.component}, -1).first->second;
                ao = ao < 0 ? raw : p.add(ao, raw);
                continue;
            }
            if (a.exterior && !ext_st) {
                // Decided below: pointwise, or at the boundary.
                owned_ext[{a.stratum, a.component}].push_back(OwnedExterior{raw, gf, st.stratum, m});
                continue;
            }
            if (a.exterior || ext_st) {
                if (m != Offset{0, 0, 0})
                    throw Error("ir::adjoint_statements: a read of exterior values at an offset (adjoint_fits())");
                // The exterior values of the covector: every cell of the ghosted box, where the forward
                // statement writes (an exterior statement writes all of them).
                if (a.exterior) {
                    const Ref term = ext_st ? raw : p.guard(raw, gf, st.stratum, m);
                    Ref& ae = sum_ext.try_emplace({a.stratum, a.component}, -1).first->second;
                    ae = ae < 0 ? term : p.add(ae, term);
                    continue;
                }
            }
            Ref term = raw;
            if (!ext_st && !always_inside(p.dimension(), st.stratum, a.stratum, m))
                term = p.guard(raw, gf, st.stratum, m);
            Ref& acc = sum.try_emplace({a.stratum, a.component}, -1).first->second;
            acc = acc < 0 ? term : p.add(acc, term);
            if (outside && !ext_st) {
                // Outside the domain no point q = p - o is known to be written.
                const Ref g = p.guard(raw, gf, st.stratum, m);
                Ref& ao = sum_out.try_emplace({a.stratum, a.component}, -1).first->second;
                ao = ao < 0 ? g : p.add(ao, g);
            }
        }
    }
    // Exterior values read at the point only, by statements that read nothing else beside it: the covector's
    // exterior values everywhere in the ghosted box, where the forward statement writes. Otherwise (the inflow
    // data of a stencil): at the cells outside the domain and in boundary planes, over the forward points the
    // rank owns, the copies summed afterwards.
    // Whether r reads only at the point (reads, guards and tables at offset 0).
    auto pointwise = [&](Ref r) {
        std::set<Ref> seen;
        bool ok = true;
        std::function<void(Ref)> walk = [&](Ref x) {
            if (!ok || !seen.insert(x).second) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read && p.accesses()[static_cast<std::size_t>(n.index)].offset != Offset{0, 0, 0}) ok = false;
            if (n.op == Op::Guard && p.guards()[static_cast<std::size_t>(n.index)].offset != Offset{0, 0, 0}) ok = false;
            if (n.op == Op::Table && p.table_accesses()[static_cast<std::size_t>(n.index)].shift != 0) ok = false;
            for (Ref c : operands(n))
                if (c >= 0) walk(c);
        };
        walk(r);
        return ok;
    };
    for (const auto& [key, terms] : owned_ext) {
        bool beside = false;
        for (const auto& t : terms) beside = beside || t.m != Offset{0, 0, 0} || !pointwise(t.raw);
        for (const auto& t : terms) {
            const Ref term = beside ? p.guard(t.raw, t.gf, t.stratum, t.m, 7u | guard_owned)
                                    : p.guard(t.raw, t.gf, t.stratum, t.m);
            Ref& ae = (beside ? sum_extbd : sum_ext).try_emplace(key, -1).first->second;
            ae = ae < 0 ? term : p.add(ae, term);
        }
    }
    std::vector<Statement> s;
    const Field& f = p.field(wrt);
    for (unsigned axes = 0; axes < 8; ++axes)
        if ((f.strata >> axes) & 1u)
            for (int c = 0; c < f.ncomp; ++c) {
                auto it = sum.find({axes, c});
                s.push_back(Statement{out, axes, c, Region{}, it == sum.end() ? p.constant(0) : it->second});
            }
    for (const auto& [key, v] : sum_ext) s.push_back(Statement{out, key.first, key.second, Region{Region::Kind::Exterior}, v});
    for (const auto& [key, v] : sum_extbd) {
        // Pointwise exterior parts would be summed over the ranks' copies with them.
        if (sum_ext.count(key))
            throw Error("ir::adjoint_statements: exterior values read both at the point and beside it (adjoint_fits())");
        s.push_back(Statement{out, key.first, key.second, Region{Region::Kind::ExteriorBoundary}, v});
    }
    if (outside)
        for (unsigned axes = 0; axes < 8; ++axes)
            if ((f.strata >> axes) & 1u)
                for (int c = 0; c < f.ncomp; ++c) {
                    auto it = sum_out.find({axes, c});
                    s.push_back(Statement{out, axes, c, Region{Region::Kind::Outside},
                                          it == sum_out.end() ? p.constant(0) : it->second});
                }
    return s;
}

} // namespace

std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int cot, int out,
                                          bool outside)
{
    return gather(
        p, forward, wrt, out, outside,
        [&](const Statement& st, const Offset& m) {
            return st.region.kind == Region::Kind::Exterior ? p.read_exterior(cot, st.stratum, st.component, m)
                                                            : p.read(cot, st.stratum, st.component, m);
        },
        cot);
}

bool adjoint_fits(const Program& p, const std::vector<Statement>& forward, int wrt)
{
    for (const auto& st : forward) {
        const bool out_st = st.region.kind == Region::Kind::Outside;
        std::set<Ref> seen;
        bool ok = true;
        std::function<void(Ref)> walk = [&](Ref x) {
            if (!ok || !seen.insert(x).second) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (a.field == wrt && out_st && a.offset != Offset{0, 0, 0}) ok = false;
                if (a.field == wrt && a.exterior && a.offset != Offset{0, 0, 0} &&
                    st.region.kind == Region::Kind::Exterior)
                    ok = false;
                if (a.field == wrt && a.exterior && out_st) ok = false;
            }
            for (Ref c : operands(n))
                if (c >= 0) walk(c);
        };
        walk(st.value);
        if (!ok) return false;
    }
    return true;
}

std::vector<Statement> adjoint_statements(Program& p, const std::vector<Statement>& forward, int wrt, int out,
                                          const std::function<Ref(const Statement&, const Offset&)>& cot)
{
    return gather(p, forward, wrt, out, false, cot, -1);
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
    for (const auto& st : statements) {
        std::set<std::pair<Ref, unsigned>> seen;
        bool ok = true;
        // guarded: the axes along which a guard around x cuts the reads off at walls.
        std::function<void(Ref, unsigned)> walk = [&](Ref x, unsigned guarded) {
            if (!ok || !seen.insert({x, guarded}).second) return;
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
                    if (!per[ua] && !((guarded >> ax) & 1u)) {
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
            const unsigned g =
                guarded | (n.op == Op::Guard ? p.guards()[static_cast<std::size_t>(n.index)].axes : 0u);
            for (Ref c : operands(n))
                if (c >= 0) walk(c, g);
        };
        walk(st.value, 0u);
        if (!ok) return false;
    }
    return true;
}

} // namespace declib::ir
