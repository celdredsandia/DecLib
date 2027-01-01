#include "ir/lower.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>

#include "declib/core/error.hpp"
#include "declib/forms/global_space.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "ir/builder.hpp"
#include "ir/derivative.hpp"
#include "ir/known.hpp"
#include "operators/composed_impl.hpp"
#include "stag/stencil.hpp"

namespace declib::ir {

namespace {

using detail::ExprNode;
using detail::NodeKind;

// Each value of the output field, in stratum and component order.
template <class F>
void for_each_value(const NodeBuilder& b, F&& f)
{
    const Field& out = b.field(b.output());
    for (unsigned axes = 0; axes < 8; ++axes)
        if ((out.strata >> axes) & 1u)
            for (int c = 0; c < out.ncomp; ++c) f(axes, c);
}

// A coefficient of a linear combination: a constant for +1 and -1 (the
// sums and differences), otherwise a run-time scalar.
Ref coefficient(Program& p, Scalar c)
{
    if (c == Scalar(1) || c == Scalar(-1)) return p.constant(c);
    return p.scalar(c);
}

// y = 0 + c_0 x_0 + c_1 x_1 + ..., as the node-by-node evaluation sums them.
bool lower_combination(NodeBuilder& b, const std::vector<Scalar>& coeffs)
{
    Program& p = b.program();
    std::vector<Ref> c;
    for (Scalar a : coeffs) c.push_back(coefficient(p, a));
    for_each_value(b, [&](unsigned axes, int comp) {
        Ref acc = -1;
        for (int s = 0; s < b.inputs(); ++s) {
            const Ref t = p.multiply(c[static_cast<std::size_t>(s)], p.read(b.input(s), axes, comp));
            acc = acc < 0 ? t : p.add(acc, t);
        }
        b.assign(axes, comp, acc);
    });
    return true;
}

// The measures of a pointwise operation on `space` (null on values and 0-forms).
Vec measures_of(const SpacePtr& space, bool on_values)
{
    if (on_values || space->type().degree == 0) return nullptr;
    return detail::cached_cell_measures(*space);
}

// The tape of a fused chain: out = m t(x_0 / m, ..., x_{L-1} / m).
bool lower_fused(NodeBuilder& b, const detail::FusedKernel& k)
{
    using I = detail::FusedInstruction;
    Program& p = b.program();
    bool linear = true;
    for (const auto& t : k.tape()) linear = linear && (t.op == I::Leaf || t.op == I::Scale || t.op == I::AddScaled);
    const Vec m = linear ? nullptr : measures_of(k.space(), k.on_values());
    const Field& out = b.field(b.output());
    const int mf = m ? p.add_coefficient(m, out.dm, false, "cell measures of the " + out.what) : -1;
    // The coefficients of Scale and AddScaled, one scalar per instruction.
    std::vector<Ref> coef(k.tape().size(), -1);
    for (std::size_t i = 0; i < k.tape().size(); ++i)
        if (k.tape()[i].op == I::Scale || k.tape()[i].op == I::AddScaled) coef[i] = coefficient(p, k.tape()[i].c);
    int regs = 0;
    for (const auto& t : k.tape()) regs = std::max({regs, t.dst + 1, t.a + 1, t.b + 1});
    for_each_value(b, [&](unsigned axes, int comp) {
        std::vector<Ref> v(static_cast<std::size_t>(std::max(regs, k.result() + 1)), -1);
        const Ref mr = mf >= 0 ? p.read(mf, axes, comp) : -1;
        for (std::size_t i = 0; i < k.tape().size(); ++i) {
            const I& t = k.tape()[i];
            Ref& d = v[static_cast<std::size_t>(t.dst)];
            const Ref a = t.a >= 0 && t.a < static_cast<int>(v.size()) ? v[static_cast<std::size_t>(t.a)] : -1;
            switch (t.op) {
            case I::Leaf: {
                const Ref x = p.read(b.input(t.code), axes, comp);
                d = mr >= 0 ? p.divide(x, mr) : x;
                break;
            }
            case I::Unary: d = p.function(static_cast<PointwiseFunction>(t.code), a); break;
            case I::Power: d = p.power(a, t.c); break;
            case I::Binary:
                d = p.binary(static_cast<PointwiseBinary>(t.code), a, v[static_cast<std::size_t>(t.b)]);
                break;
            case I::Scale: d = p.multiply(coef[i], a); break;
            case I::AddScaled: d = p.add(d, p.multiply(coef[i], a)); break;
            default: throw Error("ir::lower: unknown instruction in the fused chain " + k.name());
            }
        }
        const Ref r = v[static_cast<std::size_t>(k.result())];
        b.assign(axes, comp, mr >= 0 ? p.multiply(mr, r) : r);
    });
    return true;
}

// Whether the statements of the representation can read and write forms of `space`.
bool on_grid(const Program& p, const SpacePtr& space)
{
    if (!space || !is_stag(grid_of(*space))) return false;
    PetscInt dim;
    DECLIB_PETSC(DMGetDimension(grid_of(*space), &dim));
    return dim == p.dimension();
}

std::string describe(const SpacePtr& space)
{
    if (const auto* G = dynamic_cast<const GlobalSpace*>(space.get()))
        return std::to_string(G->size()) + " numbers (a GlobalSpace)";
    std::string s = to_string(space->type());
    if (space->is_boundary()) return s + " on the boundary";
    return s + (space->cells().complex == Complex::Primal ? " on the primal complex" : " on the dual complex");
}

} // namespace

bool lower_node(NodeBuilder& b, const ExprNode& n)
{
    switch (n.kind) {
    case NodeKind::Linear: return n.linear->lower(b);
    case NodeKind::Bilinear: return n.bilinear->lower(b);
    case NodeKind::Nonlinear: return n.nonlinear->lower(b);
    case NodeKind::Combination: return lower_combination(b, n.coeffs);
    case NodeKind::Pointwise: return lower_binary(b, n.binop, measures_of(n.space, n.on_values));
    case NodeKind::Fused: return lower_fused(b, *n.fused);
    case NodeKind::Nary: return n.nary->lower(b);
    default: return false;
    }
}

bool is_temporary(const Program& p, int f)
{
    const Field& fd = p.field(f);
    return fd.role == Role::Value && fd.node <= -2;
}

bool plain_temporaries(const Program& p, const std::vector<Ref>& roots)
{
    std::set<int> flags; // the run-time scalars that are exterior flags of temporaries
    for (const auto& [i, f] : p.exterior_flags())
        if (is_temporary(p, f)) flags.insert(i);
    RefSet seen;
    bool ok = true;
    std::function<void(Ref)> walk = [&](Ref x) {
        if (!ok || !seen.insert(x)) return;
        const Node& n = p.node(x);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (a.exterior && is_temporary(p, a.field)) ok = false;
        }
        if (n.op == Op::Scalar && flags.count(n.index)) ok = false;
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (Ref r : roots) walk(r);
    return ok;
}

bool inline_values(Program& p, const std::vector<Step>& steps, Ref r, Ref& out, std::string& why, bool beside)
{
    std::map<std::pair<int, std::pair<unsigned, int>>, Ref> writes, exterior;
    std::set<int> exterior_boundary;
    std::map<int, const Step*> step_of;
    for (const auto& s : steps) {
        step_of[s.output] = &s;
        for (const auto& st : s.statements) {
            if (st.region.kind == Region::Kind::Owned) writes[{st.field, {st.stratum, st.component}}] = st.value;
            if (st.region.kind == Region::Kind::Exterior)
                exterior[{st.field, {st.stratum, st.component}}] = st.value;
            if (st.region.kind == Region::Kind::ExteriorBoundary) exterior_boundary.insert(st.field);
        }
    }
    std::unordered_map<Ref, Ref> plain, uncut;
    bool ok = true;
    bool whole = false; // inside exterior values inlined without the guards at the ghosted box
    std::function<Ref(Ref)> walk = [&](Ref x) -> Ref {
        if (!ok) return x;
        auto& memo = whole ? uncut : plain;
        if (auto it = memo.find(x); it != memo.end()) return it->second;
        const Node n = p.node(x);
        Ref y = x;
        switch (n.op) {
        case Op::Constant:
        case Op::Table: break;
        case Op::Scalar: {
            // The exterior flag of an inlined value: whether one of the fields it copies its exterior values
            // from has some (Field::exterior_triggers), or 1 where it always writes them.
            const std::vector<std::pair<int, int>> flags = p.exterior_flags(); // exterior_flag() may add to them
            for (const auto& [i, f] : flags) {
                if (i != n.index) continue;
                const auto it = step_of.find(f);
                if (it == step_of.end()) break;
                const Field& fd = p.field(f);
                if (fd.exterior_always) {
                    y = p.constant(1);
                    break;
                }
                y = p.constant(0);
                for (int t : fd.exterior_triggers)
                    y = p.select(p.subtract(p.exterior_flag(t), p.constant(0.5)), p.constant(1), y);
                break;
            }
            break;
        }
        case Op::Read: {
            const Access a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (p.field(a.field).role != Role::Value) break;
            const auto it = step_of.find(a.field);
            if (it == step_of.end()) break; // a value written elsewhere: read as it is
            const Step* s = it->second;
            if (!s->lowered) {
                why = "node " + std::to_string(s->node) + " (" + s->name + ") is opaque";
                ok = false;
                return x;
            }
            if (a.exterior && (exterior_boundary.count(a.field) || (!beside && p.field(a.field).exterior_beside))) {
                why = "node " + std::to_string(s->node) + " (" + s->name + ") writes exterior values outside the domain";
                ok = false;
                return x;
            }
            if (a.exterior) {
                // Exterior values are written pointwise on the whole ghosted box: no guard.
                const auto e = exterior.find({a.field, {a.stratum, a.component}});
                if (e == exterior.end()) {
                    y = p.constant(0);
                    break;
                }
                const bool outer = std::exchange(whole, true);
                const Ref v = walk(e->second);
                whole = outer;
                y = shifted(p, v, a.offset);
                break;
            }
            const Ref v = walk(writes.at({a.field, {a.stratum, a.component}}));
            y = p.guard(shifted(p, v, a.offset), a.field, a.stratum, a.offset);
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
            const unsigned axes = whole ? g.axes & ~guard_ghosted : g.axes;
            y = axes ? p.guard(walk(n.a), g.field, g.stratum, g.offset, axes) : walk(n.a);
            break;
        }
        case Op::StopGradient: y = p.stop_gradient(walk(n.a)); break;
        case Op::Select: y = p.select(walk(n.index), walk(n.a), walk(n.b)); break;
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
            const Node args = p.node(walk(c.a));
            y = p.call(cs.function, cs.mode, {args.list, args.list + args.count})[static_cast<std::size_t>(n.index)];
            break;
        }
        }
        memo[x] = y;
        return y;
    };
    out = walk(r);
    return ok;
}

bool lower_subgraph(NodeBuilder& b, const ComposedOperator& G, std::string* why)
{
    std::string reason;
    auto refuse = [&](std::string r) {
        if (why) *why = std::move(r);
        return false;
    };
    const auto& g = G.impl();
    if (g.outs.size() != 1) return refuse("the graph has more than one output");
    Program& p = b.program();
    std::vector<int> field_of(g.nodes.size(), -1);
    std::vector<Step> steps;
    std::vector<Reduction> reductions;
    // The temporaries' statements in terms of each other (the steps' local
    // values where they have them), and those of the nodes' own lowerings.
    std::vector<std::vector<Statement>> local_steps;
    std::vector<Statement> inner_locals;
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const ExprNode& n = *g.nodes[i];
        if (n.kind == NodeKind::Argument) {
            const int k = g.arg_of[i];
            if (k < 0 || k >= b.inputs()) return refuse("argument " + std::to_string(k) + " is not an input");
            const Field& in = b.field(b.input(k));
            if (!in.space || !in.space->same_type_as(*n.space) || in.dm != grid_of(*n.space))
                return refuse("argument " + std::to_string(k) + " does not match its input");
            field_of[i] = b.input(k);
            continue;
        }
        if (!on_grid(p, n.space)) return refuse("node " + std::to_string(i) + " is not on the grid");
        if (n.kind == NodeKind::Parameter) {
            if (!n.form) return refuse("parameter " + std::to_string(i) + " holds no form");
            const std::string what = describe(n.space) + (n.name.empty() ? "" : " \"" + n.name + "\"");
            // A coefficient field holds the owned values only, not the natural data or the exterior values. A form
            // that G reads by reference can get them later, where the grid has walls.
            const bool varies = !n.owned && !is_periodic(n.space->dm());
            if (varies || n.space->is_boundary() || n.form->has_boundary_values() || n.form->has_exterior_values())
                field_of[i] = p.add_held_form(n.owned ? n.owned : std::shared_ptr<const Form>(n.owned, n.form), what,
                                              !varies);
            else
                field_of[i] = p.add_coefficient(n.form->global_vec(), n.space->dm(), false, what);
            continue;
        }
        Step s;
        s.node = static_cast<int>(i);
        s.name = n.name;
        s.output = p.add_temporary(n.space, describe(n.space) + " (" + n.name + ")");
        for (int c : g.inputs[i]) {
            const int f = field_of[static_cast<std::size_t>(c)];
            if (!is_stag(p.field(f).dm)) return refuse(n.name + " reads a form off the grid");
            s.inputs.push_back(f);
        }
        NodeBuilder nb(p, s.inputs, s.output);
        if (!lower_node(nb, n)) return refuse(n.name + " is opaque");
        if (nb.stored()) return refuse(n.name + " computes values into storage first");
        const bool is_output = static_cast<int>(i) == g.outs.front();
        for (const auto& st : nb.statements())
            if (st.region.kind != Region::Kind::Owned && !(is_output && st.region.kind == Region::Kind::Outside))
                return refuse(n.name + " writes data");
        if (is_output) {
            // The boundary data of the graph's value; no other node has some.
            b.set_data_write(nb.data_write());
        }
        s.lowered = true;
        s.statements = nb.statements();
        for (const auto& r : nb.reductions()) reductions.push_back(r);
        std::vector<Statement> mine = nb.statements();
        const std::vector<Ref> lv = nb.local_values();
        for (std::size_t k = 0; k < lv.size(); ++k)
            if (lv[k] >= 0) mine[k].value = lv[k];
        local_steps.push_back(std::move(mine));
        for (const auto& l : nb.locals()) inner_locals.push_back(l);
        if (nb.clamps_at_walls()) b.set_clamps_at_walls();
        field_of[i] = s.output;
        steps.push_back(std::move(s));
    }
    const int out = g.outs.front();
    const ExprNode& on = *g.nodes[static_cast<std::size_t>(out)];
    if (on.kind == NodeKind::Argument || on.kind == NodeKind::Parameter)
        return refuse("the output is an argument or a parameter");
    // The reductions, their terms inlined.
    for (auto r : reductions) {
        r.stored_terms.clear();
        for (auto& t : r.terms) {
            Ref e;
            if (!inline_values(p, steps, t.value, e, reason)) return refuse(reason);
            t.value = e;
        }
        b.reduce(std::move(r));
    }
    const Step* last = nullptr;
    std::size_t last_index = 0;
    for (std::size_t k = 0; k < steps.size(); ++k)
        if (steps[k].node == out) {
            last = &steps[k];
            last_index = k;
        }
    if (!last) return refuse("the output is not a node of its own");
    std::vector<Statement> written;
    for (const auto& st : last->statements) {
        Ref e;
        if (!inline_values(p, steps, st.value, e, reason)) return refuse(reason);
        written.push_back(Statement{b.output(), st.stratum, st.component, st.region, e});
    }
    std::vector<Statement> all = written;
    for (const auto& r : b.reductions()) all.insert(all.end(), r.terms.begin(), r.terms.end());
    if (!reads_fit(p, all, reason)) return refuse(reason);
    // The same statements with the temporaries kept (Step::locals), for the
    // emitter: every temporary's statements, and the output's in terms of
    // them; unless a temporary is read as the emitter does not inline it.
    std::vector<Statement> locals = inner_locals;
    for (std::size_t k = 0; k < steps.size(); ++k)
        if (k != last_index)
            for (const auto& st : local_steps[k]) locals.push_back(st);
    std::vector<Ref> roots;
    for (const auto& st : locals) roots.push_back(st.value);
    for (const auto& st : local_steps[last_index]) roots.push_back(st.value);
    const bool keep = plain_temporaries(p, roots);
    if (keep)
        for (const auto& st : locals) b.define_local(st);
    for (std::size_t k = 0; k < written.size(); ++k) {
        if (keep)
            b.add(written[k], local_steps[last_index][k].value);
        else
            b.add(written[k]);
    }
    return true;
}

bool lower_stencil(NodeBuilder& b, const detail::StencilOp& op, const std::string& scale_what)
{
    const int dim = b.dimension();
    if (op.dim != dim || b.inputs() != 1) return false;
    Program& p = b.program();
    unsigned axes_of[stag::detail::max_strata] = {};
    for (unsigned axes = 0; axes < (1u << dim); ++axes) axes_of[stag::detail::stratum_index(axes, dim)] = axes;
    int scale = -1;
    if (op.scale) {
        DM sdm;
        DECLIB_PETSC(VecGetDM(op.scale, &sdm));
        if (!sdm) return false;
        scale = p.add_coefficient(op.scale, sdm, true, scale_what.empty() ? "stencil scale" : scale_what);
    }
    const int x = b.input(0);
    for (const auto& row : op.rows)
        for (int c = 0; c < op.ncomp; ++c) {
            // The row kernels sum the terms in order into zero, then scale.
            Ref acc = -1;
            for (const auto& t : row.terms) {
                const Ref r =
                    p.multiply(p.constant(t.coef), p.read(x, axes_of[t.src], c, Offset{t.off[0], t.off[1], t.off[2]}));
                acc = acc < 0 ? r : p.add(acc, r);
            }
            if (acc < 0) acc = p.constant(0);
            if (scale >= 0) acc = p.multiply(acc, p.read(scale, row.dst_axes, 0));
            b.assign(row.dst_axes, c, acc);
        }
    return true;
}

bool lower_diagonal(NodeBuilder& b, Vec diagonal, const std::string& what)
{
    if (b.inputs() != 1 || !diagonal) return false;
    Program& p = b.program();
    const Field& out = b.field(b.output());
    if (!is_stag(out.dm) || out.strata == 0) return false;
    // A vector of a boundary space has the values on the walls only, not those of the grid out.dm.
    if (on_boundary(out)) return lower_boundary_diagonal(b, out.space, diagonal, what);
    const int d = p.add_coefficient(diagonal, out.dm, false, what);
    // VecPointwiseMult(y, d, x): y = d x.
    for_each_value(b, [&](unsigned axes, int comp) {
        b.assign(axes, comp, p.multiply(p.read(d, axes, comp), p.read(b.input(0), axes, comp)));
    });
    return true;
}

bool lower_boundary_diagonal(NodeBuilder& b, const SpacePtr& space, Vec diagonal, const std::string& what)
{
    if (b.inputs() != 1 || !diagonal) return false;
    Program& p = b.program();
    auto held = std::make_shared<Form>(space);
    DECLIB_PETSC(VecCopy(diagonal, held->global_vec()));
    const int d = p.add_held_form(std::move(held), what);
    for_each_value(b, [&](unsigned axes, int comp) {
        b.assign(axes, comp, p.multiply(p.read(d, axes, comp), p.read(b.input(0), axes, comp)));
    });
    return true;
}

bool lower_zero(NodeBuilder& b)
{
    const Field& out = b.field(b.output());
    if (!is_stag(out.dm) || out.strata == 0) return false;
    for_each_value(b, [&](unsigned axes, int comp) { b.assign(axes, comp, b.program().constant(0)); });
    return true;
}

bool lower_layout_identity(NodeBuilder& b)
{
    if (b.inputs() != 1) return false;
    const Field &out = b.field(b.output()), &in = b.field(b.input(0));
    // The two spaces store their values alike (the same strata and components on the same grid), possibly in
    // two DMStag objects.
    if (!is_stag(out.dm) || !is_stag(in.dm) || out.strata == 0 || in.strata != out.strata || in.ncomp != out.ncomp)
        return false;
    // VecCopy(x, y).
    for_each_value(b, [&](unsigned axes, int comp) { b.assign(axes, comp, b.program().read(b.input(0), axes, comp)); });
    return true;
}

namespace {

// Whether the natural boundary data of field f may be nonzero.
bool may_have_natural_data(const Field& f)
{
    if (on_boundary(f)) return false;
    switch (f.role) {
    case Role::Argument: return true;
    case Role::Parameter: return !f.fixed || !f.form || f.form->has_boundary_values();
    case Role::Value: return f.exterior == Exterior::Data;
    case Role::Coefficient: return false;
    }
    return false;
}

} // namespace

bool lower_data_sum(NodeBuilder& b, const std::vector<Scalar>& a)
{
    if (b.inputs() != static_cast<int>(a.size()) || a.empty()) return false;
    Program& p = b.program();
    const Field& out = b.field(b.output());
    if (!is_stag(out.dm) || out.strata == 0) return false;
    std::vector<bool> data(a.size(), false);
    DataWrite w;
    for (std::size_t s = 0; s < a.size(); ++s) {
        const Field& f = b.field(b.input(static_cast<int>(s)));
        if (f.role != Role::Value && f.role != Role::Argument && f.role != Role::Parameter) return false;
        if (f.dm != out.dm && (f.strata != out.strata || f.ncomp != out.ncomp)) return false;
        data[s] = may_have_natural_data(f);
        if (data[s]) w.triggers.push_back(b.input(static_cast<int>(s)));
    }
    std::vector<Ref> c;
    for (Scalar x : a) c.push_back(coefficient(p, x));
    const bool any = !w.triggers.empty();
    for_each_value(b, [&](unsigned axes, int comp) {
        Ref acc = -1, outside = -1, ext = -1;
        for (std::size_t s = 0; s < a.size(); ++s) {
            const int x = b.input(static_cast<int>(s));
            const Ref t = p.multiply(c[s], p.read(x, axes, comp));
            acc = acc < 0 ? t : p.add(acc, t);
            if (data[s]) outside = outside < 0 ? t : p.add(outside, t);
            const Ref e = p.read_exterior(x, axes, comp);
            if (!(p.node(e).op == Op::Constant)) {
                const Ref te = p.multiply(c[s], e);
                ext = ext < 0 ? te : p.add(ext, te);
            }
        }
        b.assign(axes, comp, acc);
        if (any) b.assign_outside(axes, comp, outside);
        if (ext >= 0) b.assign_exterior(axes, comp, ext);
    });
    if (any) b.set_data_write(std::move(w));
    return true;
}

void pass_data(NodeBuilder& b, int x, bool natural, bool exterior)
{
    Program& p = b.program();
    const Field& f = b.field(x);
    const bool nat = natural && may_have_natural_data(f);
    for_each_value(b, [&](unsigned axes, int comp) {
        if (nat) b.assign_outside(axes, comp, p.read(x, axes, comp));
        if (exterior) {
            const Ref e = p.read_exterior(x, axes, comp);
            if (p.node(e).op != Op::Constant) b.assign_exterior(axes, comp, e);
        }
    });
    if (nat) {
        DataWrite w;
        w.triggers = {x};
        b.set_data_write(std::move(w));
    }
}

bool lower_unary(NodeBuilder& b, int builtin, Scalar exponent, Vec measures)
{
    if (b.inputs() != 1 || (builtin < 0 && builtin != -2)) return false;
    Program& p = b.program();
    const Field& out = b.field(b.output());
    const int mf = measures ? p.add_coefficient(measures, out.dm, false, "cell measures of the " + out.what) : -1;
    for_each_value(b, [&](unsigned axes, int comp) {
        const Ref m = mf >= 0 ? p.read(mf, axes, comp) : -1;
        Ref x = p.read(b.input(0), axes, comp);
        if (m >= 0) x = p.divide(x, m);
        Ref y = builtin == -2 ? p.power(x, exponent) : p.function(static_cast<PointwiseFunction>(builtin), x);
        if (m >= 0) y = p.multiply(m, y);
        b.assign(axes, comp, y);
    });
    return true;
}

bool lower_binary(NodeBuilder& b, PointwiseBinary op, Vec measures)
{
    if (b.inputs() != 2) return false;
    Program& p = b.program();
    const Field& out = b.field(b.output());
    const int mf = measures ? p.add_coefficient(measures, out.dm, false, "cell measures of the " + out.what) : -1;
    for_each_value(b, [&](unsigned axes, int comp) {
        const Ref m = mf >= 0 ? p.read(mf, axes, comp) : -1;
        Ref x = p.read(b.input(0), axes, comp), y = p.read(b.input(1), axes, comp);
        if (m >= 0) {
            x = p.divide(x, m);
            y = p.divide(y, m);
        }
        Ref z = p.binary(op, x, y);
        if (m >= 0) z = p.multiply(m, z);
        b.assign(axes, comp, z);
    });
    return true;
}

bool exterior_write(Program& p, const Step& s, bool& always, std::vector<int>& triggers, bool& beside)
{
    always = beside = false;
    std::set<int> read;
    const auto flags = p.exterior_flags();
    std::vector<Ref> values; // of the exterior statements, in terms of the step's temporaries where they have them
    for (std::size_t k = 0; k < s.statements.size(); ++k) {
        const Statement& st = s.statements[k];
        if (st.region.kind != Region::Kind::Exterior && st.region.kind != Region::Kind::ExteriorBoundary) continue;
        values.push_back(k < s.local_values.size() && s.local_values[k] >= 0 ? s.local_values[k] : st.value);
        // Exterior: the statement covers the whole ghosted box, so its reads and guards are at the point or
        // under a guard that cuts them off at the box. ExteriorBoundary: the cells outside the domain, whose
        // reads reads_fit() checks.
        if (st.region.kind == Region::Kind::ExteriorBoundary) continue;
        std::array<RefSet, 2> seen;
        bool fits = true;
        std::function<void(Ref, bool)> walk = [&](Ref x, bool cut) {
            if (!seen[cut].insert(x)) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read && p.accesses()[static_cast<std::size_t>(n.index)].offset != Offset{0, 0, 0})
                (cut ? beside : fits) = cut;
            if (n.op == Op::Guard) {
                const GuardSpec& g = p.guards()[static_cast<std::size_t>(n.index)];
                cut = cut || (g.axes & guard_ghosted);
                if (g.offset != Offset{0, 0, 0}) (cut ? beside : fits) = cut;
            }
            for (Ref c : operands(n))
                if (c >= 0) walk(c, cut);
        };
        walk(st.value, false);
        if (!fits) return false;
    }
    // The fields whose exterior values, or the flag that they have some, these values read.
    std::map<int, std::vector<const Statement*>> locals;
    for (const auto& t : s.locals) locals[t.field].push_back(&t);
    RefSet seen;
    std::vector<Ref> next = values;
    while (!next.empty()) {
        const Ref x = next.back();
        next.pop_back();
        if (!seen.insert(x)) continue;
        const Node& n = p.node(x);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (a.exterior) read.insert(a.field);
            if (const auto it = locals.find(a.field); it != locals.end())
                for (const Statement* t : it->second) next.push_back(t->value);
        }
        if (n.op == Op::Scalar)
            for (const auto& [i, f] : flags)
                if (i == n.index) read.insert(f);
        for (Ref c : operands(n))
            if (c >= 0) next.push_back(c);
    }
    // Whether the values are zero where none of the forms `none` has exterior values.
    const auto zero_without = [&](const std::set<int>& none) {
        Known known(p);
        for (const auto& [i, f] : flags)
            if (none.count(f)) known = known.where(p.exterior_flag(f), Scalar(0));
        std::map<int, bool> zero_local;
        std::function<bool(const Access&)> zero;
        const auto zero_field = [&](int f) {
            const auto it = locals.find(f);
            if (it == locals.end()) return false;
            if (const auto z = zero_local.find(f); z != zero_local.end()) return z->second;
            const bool is = std::all_of(it->second.begin(), it->second.end(),
                                        [&](const Statement* t) { return vanishes(p, t->value, known, zero); });
            return zero_local[f] = is;
        };
        zero = [&](const Access& a) { return a.exterior ? none.count(a.field) != 0 : zero_field(a.field); };
        return std::all_of(values.begin(), values.end(), [&](Ref v) { return vanishes(p, v, known, zero); });
    };
    // Written only from forms that have such values: from one alone where the values are zero without its.
    for (int f : read)
        if (zero_without({f})) {
            triggers = {f};
            return true;
        }
    always = !zero_without(read);
    triggers.assign(read.begin(), read.end());
    return true;
}

namespace {

// Every temporary that step s reads is one of its own, defined at the stratum and component of the read: a kernel
// has no other value for it.
void check_temporaries(const Program& p, const Step& s)
{
    std::set<std::tuple<int, unsigned, int>> defined;
    for (const auto& t : s.locals) defined.insert({t.field, t.stratum, t.component});
    RefSet seen;
    std::vector<Ref> stack;
    for (std::size_t k = 0; k < s.statements.size(); ++k)
        stack.push_back(k < s.local_values.size() && s.local_values[k] >= 0 ? s.local_values[k] : s.statements[k].value);
    for (const auto& t : s.locals) stack.push_back(t.value);
    while (!stack.empty()) {
        const Ref r = stack.back();
        stack.pop_back();
        if (r < 0 || !seen.insert(r)) continue;
        const Node& n = p.node(r);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            // Of node -2 and below: the temporaries within one step (Step::locals).
            if (p.field(a.field).node <= -2 && !defined.count({a.field, a.stratum, a.component}))
                throw Error("ir::lower: " + s.name + " reads the temporary " + p.field(a.field).name + " (" +
                            p.field(a.field).what + ") on stratum " + std::to_string(a.stratum) + ", component " +
                            std::to_string(a.component) + ", where nothing defines it (internal error)");
        }
        for (Ref c : operands(n)) stack.push_back(c);
    }
}

// The statements in b as those of step s, with what its output field needs
// to know of them (the data part and the exterior values they write). Step
// s stays opaque when its exterior statements read beyond the ghosted box.
void take_statements(Program& p, Step& s, const NodeBuilder& b)
{
    s.lowered = true;
    s.statements = b.statements();
    s.reductions = b.reductions();
    s.local_values = b.local_values();
    if (!s.local_values.empty()) {
        s.locals = b.locals();
        s.stored = b.stored();
    }
    s.clamps = b.clamps_at_walls();
    s.direction = b.direction();
    check_temporaries(p, s);
    bool exterior = false;
    for (const auto& st : s.statements) {
        if (st.region.kind == Region::Kind::Outside) p.set_written_outside(s.output, b.data_write());
        exterior = exterior || st.region.kind == Region::Kind::Exterior ||
                   st.region.kind == Region::Kind::ExteriorBoundary;
    }
    if (!exterior) return;
    bool always = false, beside = false;
    std::vector<int> triggers;
    if (exterior_write(p, s, always, triggers, beside)) {
        if (b.exterior_with() >= 0) {
            always = false;
            triggers = {b.exterior_with()};
        }
        p.set_written_exterior(s.output, always, std::move(triggers), beside);
        return;
    }
    s.lowered = false;
    s.statements.clear();
    s.reductions.clear();
    s.locals.clear();
    s.local_values.clear();
    s.stored = false;
    s.direction = -1;
}

} // namespace

std::optional<Program> lower_call(const detail::ExprNode& n, std::string* why, bool keep_partials)
{
    Program p(n.name, n.space->manifold().dimension());
    if (!on_grid(p, n.space)) return std::nullopt;
    Step s;
    s.node = static_cast<int>(n.inputs.size());
    s.name = n.name;
    for (std::size_t i = 0; i < n.inputs.size(); ++i) {
        const SpacePtr& V = n.inputs[i]->space;
        if (!V || !on_grid(p, V)) return std::nullopt;
        const int k = static_cast<int>(i);
        s.inputs.push_back(p.add_form_field(Role::Argument, V, k, k, describe(V)));
    }
    s.output = p.add_form_field(Role::Value, n.space, -1, s.node, describe(n.space));
    NodeBuilder b(p, s.inputs, s.output);
    b.set_keeps_partials(keep_partials);
    const bool ok = lower_node(b, n);
    if (ok) take_statements(p, s, b);
    if (!s.lowered) {
        if (why) *why = b.why();
        return std::nullopt;
    }
    p.add_output(s.output);
    p.add_step(std::move(s));
    return p;
}

std::optional<Program> lower_operator(const LinearOperator& op, bool transpose, std::string* why)
{
    // A pointer that does not own op: op holds what is built from the program.
    const OpPtr A = transpose ? declib::transpose(OpPtr(OpPtr(), &op)) : OpPtr(OpPtr(), &op);
    if (!A->domain() || !A->range()) return std::nullopt;
    auto x = std::make_shared<detail::ExprNode>();
    x->kind = detail::NodeKind::Argument;
    x->space = A->domain();
    detail::ExprNode n;
    n.kind = detail::NodeKind::Linear;
    n.linear = A;
    n.space = A->range();
    n.inputs = {std::move(x)};
    n.name = A->name();
    return lower_call(n, why);
}

bool keeps_partials()
{
    PetscBool on = PETSC_TRUE;
    DECLIB_PETSC(PetscOptionsGetBool(nullptr, nullptr, "-declib_keep_partials", &on, nullptr));
    return on == PETSC_TRUE;
}

Program lower(const ComposedOperator& op, bool keep_alive, bool keep_partials)
{
    const auto& g = op.impl();
    const auto& out_space = g.nodes[static_cast<std::size_t>(g.out)]->space;
    Program p(op.name(), out_space->manifold().dimension());
    if (keep_alive) p.hold(op.shared_from_this());
    std::vector<int> field_of(g.nodes.size(), -1);
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const ExprNode& n = *g.nodes[i];
        const int node = static_cast<int>(i);
        if (n.kind == NodeKind::Argument) {
            field_of[i] = p.add_form_field(Role::Argument, n.space, g.arg_of[i], node,
                                           describe(n.space) + (n.name.empty() ? "" : " \"" + n.name + "\""));
            continue;
        }
        if (n.kind == NodeKind::Parameter) {
            field_of[i] = p.add_form_field(Role::Parameter, n.space, -1, node,
                                           describe(n.space) + (n.name.empty() ? "" : " \"" + n.name + "\""));
            p.set_parameter_form(field_of[i], n.form, n.owned != nullptr);
            continue;
        }
        const int f = p.add_form_field(Role::Value, n.space, -1, node, describe(n.space));
        field_of[i] = f;
        Step s;
        s.node = node;
        s.name = n.name;
        s.output = f;
        s.source = g.nodes[i];
        bool grid = on_grid(p, n.space), constants_off_grid = false;
        for (int c : g.inputs[i]) {
            s.inputs.push_back(field_of[static_cast<std::size_t>(c)]);
            // Numbers of a GlobalSpace enter as run-time scalars (Reduce::Component).
            const ExprNode& cn = *g.nodes[static_cast<std::size_t>(c)];
            const SpacePtr& in = cn.space;
            const bool ok = on_grid(p, in) || (in && in->is_global());
            // Constants off the grid (boundary data of with_boundary_values()) are read by the
            // lowering itself, which holds what it computes from them.
            if (!ok && cn.kind == NodeKind::Parameter && cn.owned && cn.form) {
                constants_off_grid = true;
                continue;
            }
            grid = grid && ok;
        }
        if (grid) {
            NodeBuilder b(p, s.inputs, f);
            b.set_keeps_partials(keep_partials);
            bool lowered = false;
            try {
                lowered = lower_node(b, n);
            } catch (const Error&) {
                // A lowering that reads such a constant as a field of the grid.
                if (!constants_off_grid) throw;
            }
            if (lowered) take_statements(p, s, b);
            else s.why = b.why();
        }
        // An opaque node's value is whatever its operator stores, data included.
        if (!s.lowered) p.set_exterior(f, Exterior::Data);
        p.add_step(std::move(s));
    }
    for (int o : g.outs) p.add_output(field_of[static_cast<std::size_t>(o)]);
    return p;
}

} // namespace declib::ir
