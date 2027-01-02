#include "ir/group.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <functional>
#include <set>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/operators/pointwise.hpp"
#include "detail/petsc.hpp"
#include "ir/known.hpp"
#include "ir/member_data.hpp"

namespace declib::ir {

int stencil_width(const Field& f)
{
    PetscInt w = 0;
    DECLIB_PETSC(DMStagGetStencilWidth(f.dm, &w));
    return static_cast<int>(w);
}

std::array<bool, 3> periodic_axes(DM dm)
{
    DMBoundaryType b[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
    DECLIB_PETSC(DMStagGetBoundaryTypes(dm, &b[0], &b[1], &b[2]));
    return {b[0] == DM_BOUNDARY_PERIODIC, b[1] == DM_BOUNDARY_PERIODIC, b[2] == DM_BOUNDARY_PERIODIC};
}

namespace {

using Reaches = std::map<int, Reach>;

void merge(Reaches& into, int field, const Reach& r)
{
    auto it = into.find(field);
    if (it == into.end()) {
        into.emplace(field, r);
        return;
    }
    for (std::size_t a = 0; a < 3; ++a) {
        it->second.lo[a] = std::min(it->second.lo[a], r.lo[a]);
        it->second.hi[a] = std::max(it->second.hi[a], r.hi[a]);
        it->second.wlo[a] = std::min(it->second.wlo[a], r.wlo[a]);
        it->second.whi[a] = std::max(it->second.whi[a], r.whi[a]);
    }
}

// The statements of the members, by field and (stratum, component).
using MemberValues = std::map<int, std::map<std::pair<unsigned, int>, Ref>>;
// Their reaches, by field and (stratum, component).
using MemberReaches = std::map<int, std::map<std::pair<unsigned, int>, Reaches>>;

// The fields a statement on `stratum` reads once the members are inlined.
Reaches reach_of(const Program& p, Ref root, unsigned stratum, const MemberReaches& members)
{
    // The exterior flags (Program::exterior_flag()), set at launch from the
    // kernel's inputs: their fields are inputs too (a tangent reads the flag
    // of the input it differentiates in, and the values of its direction).
    std::map<int, int> flag_field;
    for (const auto& [i, f] : p.exterior_flags()) flag_field[i] = f;
    Reaches out;
    std::array<RefSet, 2> seen; // by whether the loads are clamped (guard_clamped)
    std::function<void(Ref, bool)> walk = [&](Ref r, bool clamped) {
        if (!seen[clamped].insert(r)) return;
        const Node& n = p.node(r);
        if (n.op == Op::Scalar)
            if (const auto ff = flag_field.find(n.index); ff != flag_field.end() && !members.count(ff->second)) {
                Reach s;
                for (std::size_t ax = 0; ax < 3; ++ax) {
                    const int top = (stratum >> ax) & 1u ? 1 : 0;
                    s.lo[ax] = s.hi[ax] = s.wlo[ax] = 0;
                    s.whi[ax] = -top;
                }
                merge(out, ff->second, s);
            }
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (auto m = members.find(a.field); m != members.end() && !a.exterior) {
                // The member's reads, from the points q = p + o where it is read:
                // its own wall range holds for every q of its box, and q is
                // also within the reader's box shifted by o.
                for (const auto& [f, rr] : m->second.at({a.stratum, a.component})) {
                    Reach s;
                    for (std::size_t ax = 0; ax < 3; ++ax) {
                        const int top = (stratum >> ax) & 1u ? 1 : 0;
                        s.lo[ax] = a.offset[ax] + rr.lo[ax];
                        s.hi[ax] = a.offset[ax] + rr.hi[ax];
                        s.wlo[ax] = std::max(rr.wlo[ax], a.offset[ax] + rr.lo[ax]);
                        s.whi[ax] = std::min(rr.whi[ax], a.offset[ax] - top + rr.hi[ax]);
                    }
                    merge(out, f, s);
                }
            } else {
                Reach s;
                for (std::size_t ax = 0; ax < 3; ++ax) {
                    const int top = (stratum >> ax) & 1u ? 1 : 0;
                    s.lo[ax] = s.hi[ax] = s.wlo[ax] = a.offset[ax];
                    s.whi[ax] = a.offset[ax] - top;
                    if (clamped) s.whi[ax] = std::min(s.whi[ax], stencil_width(p.field(a.field)) - 1);
                }
                merge(out, a.field, s);
            }
        }
        const bool inside =
            clamped || (n.op == Op::Guard && p.guards()[static_cast<std::size_t>(n.index)].axes == guard_clamped);
        for (Ref c : operands(n))
            if (c >= 0) walk(c, inside);
    };
    walk(root, false);
    return out;
}

// Whether expression `root` reads field f.
bool reads_field(const Program& p, Ref root, int f)
{
    RefSet seen;
    bool found = false;
    std::function<void(Ref)> walk = [&](Ref x) {
        if (found || !seen.insert(x)) return;
        const Node& n = p.node(x);
        if (n.op == Op::Read && p.accesses()[static_cast<std::size_t>(n.index)].field == f) found = true;
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    walk(root);
    return found;
}

// Whether the reads stay within the ghost layers of the fields read: w
// layers between ranks and across periodic axes, and at a wall w layers
// below 0 and w - 1 above N (the extra plane at N is the first of them).
bool fits(const Program& p, const Reaches& r, std::string& why)
{
    for (const auto& [f, rr] : r) {
        const Field& fd = p.field(f);
        const int w = stencil_width(fd);
        const auto per = periodic_axes(fd.dm);
        for (int a = 0; a < p.dimension(); ++a) {
            const std::size_t ua = static_cast<std::size_t>(a);
            int need = std::max(-rr.lo[ua], rr.hi[ua]);
            if (!per[ua]) need = std::max({need, -rr.wlo[ua], rr.whi[ua] + 1});
            if (need > w) {
                why = "reading " + fd.name + " needs " + std::to_string(need) + " ghost layers along axis " +
                      std::to_string(a) + ", its stencil width is " + std::to_string(w);
                return false;
            }
        }
    }
    return true;
}

// The weighted operations of node n itself (its operands not included).
double node_cost(const Program& p, const Node& n)
{
    switch (n.op) {
    case Op::Constant:
    case Op::Scalar:
    case Op::Pack:
    case Op::Entry:
    case Op::StopGradient: return 0;
    case Op::Divide: return 4;
    case Op::Function: {
        const auto f = static_cast<PointwiseFunction>(n.index);
        if (f == PointwiseFunction::Abs || f == PointwiseFunction::Sign || f == PointwiseFunction::Step) return 1;
        if (f == PointwiseFunction::Sqrt) return 4;
        return 16;
    }
    case Op::Power: {
        const double e = static_cast<double>(n.value);
        if (e == std::round(e) && std::abs(e) <= 4) return std::max(1.0, std::abs(e) - 1 + (e < 0 ? 4 : 0));
        if (e == 0.5) return 4;
        return 16;
    }
    case Op::Binary: {
        const auto b = static_cast<PointwiseBinary>(n.index);
        if (b == PointwiseBinary::Divide) return 4;
        if (b == PointwiseBinary::Power || b == PointwiseBinary::Atan2) return 16;
        return 1;
    }
    case Op::Dot: return 2.0 * p.node(n.a).count;
    case Op::Call: return 200; // code the model cannot see: assumed to cost several elementary functions
    case Op::Select: return 8; // a branch: the row loop no longer vectorizes
    default: return 1;         // reads, arithmetic, guards, tables
    }
}

// The distinct reads of each field in expression `root` (each a Read node).
std::map<int, std::vector<Ref>> direct_reads(const Program& p, Ref root)
{
    std::map<int, std::vector<Ref>> out;
    RefSet seen;
    std::function<void(Ref)> walk = [&](Ref x) {
        if (!seen.insert(x)) return;
        const Node& n = p.node(x);
        if (n.op == Op::Read) out[p.accesses()[static_cast<std::size_t>(n.index)].field].push_back(x);
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    walk(root);
    return out;
}

} // namespace

double expression_cost(const Program& p, Ref root, const InlinedCosts& inlined)
{
    return expression_cost(p, std::vector<Ref>{root}, inlined);
}

double expression_cost(const Program& p, const std::vector<Ref>& roots, const InlinedCosts& inlined)
{
    RefSet seen;
    double cost = 0;
    const Known none(p);
    std::map<Ref, Known> interior; // by table entry: away from the walls
    std::function<void(Ref)> walk = [&](Ref x) {
        if (!seen.insert(x)) return;
        const Node& n = p.node(x);
        // The wall classes have loops of their own: most points take the branch of the interior.
        if (const Ref c = n.op == Op::Select ? none.subject(n.index) : -1; c >= 0 && !none.is_flag(c)) {
            auto it = interior.find(c);
            if (it == interior.end()) it = interior.emplace(c, none.where(c, none.interior_value(c))).first;
            if (const int taken = it->second.decided(n.index); taken >= 0) {
                walk(taken ? n.a : n.b);
                return;
            }
        }
        cost += node_cost(p, n);
        if (n.op == Op::Read) {
            const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (auto m = inlined.find(a.field); m != inlined.end() && !a.exterior)
                if (auto c = m->second.find({a.stratum, a.component}); c != m->second.end()) cost += c->second;
        }
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (Ref root : roots) walk(root);
    return cost;
}

namespace {

// The statements of the temporaries of step s, by field and (stratum, component).
MemberValues local_definitions(const Step& s)
{
    MemberValues defs;
    for (const auto& st : s.locals)
        if (st.region.kind == Region::Kind::Owned) defs[st.field][{st.stratum, st.component}] = st.value;
    return defs;
}

// The owned statements' values of step s, in terms of its temporaries where it has them.
std::vector<Ref> local_roots(const Step& s)
{
    std::vector<Ref> roots;
    for (std::size_t k = 0; k < s.statements.size(); ++k) {
        if (s.statements[k].region.kind != Region::Kind::Owned) continue;
        roots.push_back(k < s.local_values.size() && s.local_values[k] >= 0 ? s.local_values[k] : s.statements[k].value);
    }
    return roots;
}

// The temporaries of `defs` that each of them reads.
std::map<int, std::set<int>> reads_among(const Program& p, const MemberValues& defs)
{
    std::map<int, std::set<int>> out;
    for (const auto& [f, values] : defs) {
        out[f];
        for (const auto& kv : values)
            for (const auto& [g, refs] : direct_reads(p, kv.second))
                if (defs.count(g)) out[f].insert(g);
    }
    return out;
}

// The temporaries in an order where each comes after those it reads (reads_among()).
std::vector<int> bottom_up(const std::map<int, std::set<int>>& reads)
{
    std::vector<int> order;
    std::set<int> done;
    std::function<void(int)> visit = [&](int f) {
        if (!done.insert(f).second) return;
        for (int g : reads.at(f)) visit(g);
        order.push_back(f);
    };
    for (const auto& kv : reads) visit(kv.first);
    return order;
}

} // namespace

std::vector<StoredPass> stored_passes(const Program& p, const Step& s)
{
    const MemberValues defs = local_definitions(s);
    std::map<int, std::size_t> pass;
    std::size_t passes = 0;
    const auto reads = reads_among(p, defs);
    for (int f : bottom_up(reads)) {
        std::size_t n = 0;
        for (int g : reads.at(f))
            if (g != f) n = std::max(n, pass.at(g) + 1);
        pass[f] = n;
        passes = std::max(passes, n + 1);
    }
    // The statements that need each temporary, directly or through others (StoredPass::serves).
    std::map<int, unsigned> serves;
    const std::function<void(int, unsigned)> need = [&](int f, unsigned what) {
        if (serves[f] & what) return;
        serves[f] |= what;
        for (int g : reads.at(f)) need(g, what);
    };
    for (std::size_t k = 0; k < s.statements.size(); ++k) {
        const Region::Kind kind = s.statements[k].region.kind;
        const unsigned what = kind == Region::Kind::Owned     ? StoredPass::Owned
                              : kind == Region::Kind::Outside ? StoredPass::Outside
                                                              : StoredPass::Exterior;
        const Ref root =
            k < s.local_values.size() && s.local_values[k] >= 0 ? s.local_values[k] : s.statements[k].value;
        for (const auto& [f, refs] : direct_reads(p, root))
            if (defs.count(f)) need(f, what);
    }
    for (const auto& r : s.reductions)
        for (std::size_t t = 0; t < r.terms.size(); ++t)
            for (const auto& [f, refs] : direct_reads(p, term_value(s, r, t))) {
                if (defs.count(f)) need(f, StoredPass::Owned);
                else if (p.field(f).node <= -2)
                    throw Error("ir::stored_passes: a reduction of " + s.name + " reads " + p.field(f).name +
                                ", which the step does not store");
            }
    for (auto& kv : serves)
        if (kv.second & StoredPass::Owned) kv.second = StoredPass::Owned;
    // Those that depend on the direction (StoredPass::varies), themselves or through others.
    std::set<int> varies;
    for (int f : bottom_up(reads)) {
        bool is = std::any_of(reads.at(f).begin(), reads.at(f).end(), [&](int g) { return varies.count(g) > 0; });
        for (const auto& kv : defs.at(f)) is = is || direct_reads(p, kv.second).count(s.direction) > 0;
        if (is) varies.insert(f);
    }
    std::vector<StoredPass> out;
    for (std::size_t n = 0; n < passes; ++n)
        for (unsigned what = StoredPass::Owned; what < 8; ++what)
            for (const bool direction : {false, true}) {
                StoredPass at{{}, what, direction};
                for (const auto& t : s.locals) {
                    const auto level = pass.find(t.field);
                    const auto use = serves.find(t.field);
                    if (level != pass.end() && level->second == n && use != serves.end() && use->second == what &&
                        (varies.count(t.field) > 0) == direction)
                        at.statements.push_back(t);
                }
                if (!at.statements.empty()) out.push_back(std::move(at));
            }
    return out;
}

namespace {

// The reads of step s's owned statements, by (stratum, component), with the group's members inlined. The
// kernel computes the statements from the step's temporaries, which may read fields the expanded statements
// no longer do (a term that cancels in a derivative): those are inputs of the kernel too. Temporaries
// stored first are fields the statements read.
std::map<std::pair<unsigned, int>, Reaches> owned_reaches(const Program& p, const Step& s, const MemberReaches& members)
{
    const std::vector<Ref> roots = local_roots(s);
    const MemberValues defs = s.stored ? MemberValues{} : local_definitions(s);
    MemberReaches with_locals;
    if (!defs.empty()) {
        with_locals = members;
        for (int f : bottom_up(reads_among(p, defs)))
            for (const auto& [key, v] : defs.at(f)) with_locals[f][key] = reach_of(p, v, key.first, with_locals);
    }
    std::map<std::pair<unsigned, int>, Reaches> out;
    std::size_t r = 0;
    for (const auto& t : s.statements) {
        if (t.region.kind != Region::Kind::Owned) continue;
        const Ref root = roots[r++];
        Reaches all = reach_of(p, s.stored ? root : t.value, t.stratum, members);
        if (!defs.empty())
            for (const auto& [f, x] : reach_of(p, root, t.stratum, with_locals)) merge(all, f, x);
        out[{t.stratum, t.component}] = std::move(all);
    }
    return out;
}

// The costs of the temporaries of `defs` per point: buffered ones a load,
// the others their expressions (with the temporaries they read at their own
// cost and the members at `members`).
InlinedCosts local_costs(const Program& p, const MemberValues& defs, const std::set<int>& buffered,
                         const InlinedCosts& members)
{
    InlinedCosts out = members;
    for (int f : bottom_up(reads_among(p, defs)))
        for (const auto& [key, v] : defs.at(f)) out[f][key] = buffered.count(f) ? 1.0 : expression_cost(p, v, out);
    return out;
}

} // namespace

std::vector<int> buffered_locals(const Program& p, const Step& s, bool buffers, std::map<int, std::string>* notes)
{
    if (!buffers || s.stored || s.locals.empty() || s.local_values.empty()) return {};
    const MemberValues defs = local_definitions(s);
    // The choice is made for each group of temporaries (Field::local_group), filled together, or each temporary.
    std::map<int, std::vector<int>> unit_fields;
    std::map<int, int> unit_of;
    for (const auto& kv : defs) {
        const int g = p.field(kv.first).local_group;
        const int u = g >= 0 ? g : -2 - kv.first;
        unit_of[kv.first] = u;
        unit_fields[u].push_back(kv.first);
    }
    // The units in an order where each comes after those it reads.
    std::vector<int> up;
    std::set<int> done;
    std::function<void(int)> visit = [&](int u) {
        if (!done.insert(u).second) return;
        for (int f : unit_fields.at(u))
            for (const auto& kv : defs.at(f))
                for (const auto& [g, refs] : direct_reads(p, kv.second))
                    if (defs.count(g) && unit_of.at(g) != u) visit(unit_of.at(g));
        up.push_back(u);
    };
    for (const auto& kv : unit_fields) visit(kv.first);
    // What one point of each temporary costs with every temporary inlined.
    const InlinedCosts full = local_costs(p, defs, {}, {});
    // Top-down: how many times per point each value of a temporary is
    // evaluated (n), and the choice, which sets how many times it evaluates
    // what it reads.
    std::map<int, std::map<std::pair<unsigned, int>, double>> n;
    const std::vector<Ref> roots = local_roots(s);
    auto count_reads = [&](Ref v, double times) {
        for (const auto& [g, refs] : direct_reads(p, v)) {
            if (!defs.count(g)) continue;
            for (Ref x : refs) {
                const Access& a = p.accesses()[static_cast<std::size_t>(p.node(x).index)];
                if (a.exterior) continue;
                n[g][{a.stratum, a.component}] += times;
            }
        }
    };
    for (Ref r : roots) count_reads(r, 1.0);
    std::vector<int> out;
    for (auto it = up.rbegin(); it != up.rend(); ++it) {
        double inlined = 0, once = 0, reads = 0, values = 0;
        // The values of each stratum are filled together, their shared parts computed once (write_buffered_nest()).
        std::map<unsigned, std::vector<Ref>> joint;
        std::vector<int> read;
        for (int f : unit_fields.at(*it)) {
            const auto nf = n.find(f);
            if (nf == n.end()) continue;
            read.push_back(f);
            for (const auto& [key, times] : nf->second) {
                inlined += times * full.at(f).at(key);
                reads += times;
                values += 1;
                joint[key.first].push_back(defs.at(f).at(key));
            }
        }
        if (read.empty()) continue;
        for (const auto& kv : joint) once += expression_cost(p, kv.second, full);
        const double buffered = buffer_overhead * once + buffer_cost * values + reads;
        const bool buffer = buffered < inlined;
        for (int f : read) {
            if (buffer) out.push_back(f);
            for (const auto& [key, times] : n.at(f)) count_reads(defs.at(f).at(key), buffer ? buffer_overhead : times);
        }
        if (notes) {
            std::ostringstream o;
            o << "about " << std::lround(once / values) << " operations per point";
            if (read.size() > 1) o << " each, " << read.size() << " temporaries filled together,";
            o << " read " << std::lround(reads) << (std::lround(reads) == 1 ? " time" : " times") << " per point ("
              << std::lround(inlined) << " operations inlined, " << std::lround(buffered) << " buffered)";
            (*notes)[read.front()] = o.str();
        }
    }
    return out;
}

namespace {

// The calls of PointFunctions in the statements of each step (hash-consed: the same function of the same
// values is the same node), and the steps that use each call.
struct StepCalls {
    std::vector<std::set<Ref>> calls;
    std::map<Ref, std::vector<std::size_t>> users;
};

StepCalls calls_of_steps(const Program& p)
{
    const auto& steps = p.steps();
    StepCalls out;
    out.calls.resize(steps.size());
    if (p.functions().empty()) return out;
    for (std::size_t s = 0; s < steps.size(); ++s) {
        RefSet seen;
        std::vector<Ref> stack;
        for (const auto& t : steps[s].statements) stack.push_back(t.value);
        while (!stack.empty()) {
            const Ref r = stack.back();
            stack.pop_back();
            if (r < 0 || !seen.insert(r)) continue;
            const Node& n = p.node(r);
            if (n.op == Op::Call) out.calls[s].insert(r);
            for (Ref c : operands(n)) stack.push_back(c);
        }
        for (Ref c : out.calls[s]) out.users[c].push_back(s);
    }
    return out;
}

} // namespace

bool gather_calls(Program& p)
{
    if (p.functions().empty()) return false;
    const auto& steps = p.steps();
    const std::size_t N = steps.size();
    const StepCalls C = calls_of_steps(p);
    std::set<int> unwritten; // the values of the steps not placed yet
    for (const auto& s : steps) unwritten.insert(s.output);
    std::vector<int> order;
    std::vector<bool> placed(N, false);
    const std::function<void(std::size_t)> place = [&](std::size_t s) {
        placed[s] = true;
        order.push_back(static_cast<int>(s));
        unwritten.erase(steps[s].output);
        for (Ref c : C.calls[s])
            for (std::size_t t : C.users.at(c)) {
                if (placed[t]) continue;
                bool ready = true;
                for (int f : steps[t].inputs) ready = ready && !unwritten.count(f);
                if (ready) place(t);
            }
    };
    for (std::size_t s = 0; s < N; ++s)
        if (!placed[s]) place(s);
    if (std::is_sorted(order.begin(), order.end())) return false;
    p.order_steps(order);
    return true;
}

GroupPlan plan_groups(const Program& p, const std::vector<bool>& has_kernel, bool buffers, MemberData* data)
{
    GroupPlan plan;
    const auto& steps = p.steps();
    plan.group_of_step.assign(steps.size(), -1);
    // The step that writes each field.
    std::map<int, int> writer;
    for (std::size_t s = 0; s < steps.size(); ++s) writer[steps[s].output] = static_cast<int>(s);
    // The values whose call another step uses too: a buffer of one of them would make the call for it alone.
    const StepCalls calls = calls_of_steps(p);
    std::set<int> shares_call;
    for (const auto& [c, users] : calls.users)
        if (users.size() > 1)
            for (std::size_t s : users) shares_call.insert(steps[s].output);

    Group cur;
    MemberValues values;
    MemberReaches reaches;
    InlinedCosts costs;                // the members' values, inlined: their cost per point
    std::map<int, double> computed;    // by member: how many times the group computes it per point
    std::vector<int> skipped;          // steps without kernels since the group's first step
    std::set<int> buffered;            // members computed into buffers
    std::map<int, std::string> local_notes; // the temporaries' accounts
    auto close = [&](const std::string& why) {
        if (cur.steps.empty()) return;
        cur.split = why;
        // The skipped steps that run before its last step.
        for (int s : skipped)
            if (s < cur.steps.back()) cur.skipped.push_back(s);
        for (const auto& [f, n] : computed) {
            if (n <= 0) continue;
            double c = 0;
            for (const auto& kv : costs[f]) c = std::max(c, kv.second);
            std::ostringstream o;
            o << "about " << std::lround(c) << " operations per point, ";
            if (buffered.count(f))
                o << "computed once per point into a buffer, read " << std::lround(n)
                  << (std::lround(n) == 1 ? " time" : " times") << " per point";
            else
                o << "computed " << std::lround(n) << (std::lround(n) == 1 ? " time" : " times") << " per point";
            cur.notes[f] = o.str();
        }
        for (const auto& [f, note] : local_notes) cur.notes[f] = note;
        for (int f : buffered) cur.buffered.push_back(f);
        plan.groups.push_back(std::move(cur));
        cur = Group{};
        values.clear();
        reaches.clear();
        costs.clear();
        computed.clear();
        skipped.clear();
        buffered.clear();
        local_notes.clear();
    };
    for (std::size_t s = 0; s < steps.size(); ++s) {
        const Step& st = steps[s];
        if (!has_kernel[s]) {
            // It runs before the group's kernel, unless it reads one of the group's values.
            bool reads_member = false;
            for (int f : st.inputs) reads_member = reads_member || reaches.count(f) > 0;
            if (reads_member)
                close("");
            else if (!cur.steps.empty())
                skipped.push_back(static_cast<int>(s));
            continue;
        }
        // Inline what it reads from the group, if every such value can be
        // inlined and the reads stay within the ghost layers.
        std::string why;
        bool joins = !cur.steps.empty();
        // Its reductions run before the group's kernel and read stored values, none of the group's.
        for (const auto& r : st.reductions) {
            if (!joins) break;
            for (const auto& kv : reaches) {
                const bool reads = r.field == kv.first || std::any_of(r.terms.begin(), r.terms.end(), [&](const Statement& t) {
                    return reads_field(p, t.value, kv.first);
                });
                if (!reads) continue;
                joins = false;
                why = "it computes a reduction of " + p.field(kv.first).name;
                break;
            }
        }
        // Steps that compute values into storage by a kernel of their own first run alone.
        if (joins && st.stored) {
            joins = false;
            why = "it computes values into storage first";
        }
        if (joins && steps[static_cast<std::size_t>(cur.steps.back())].stored) {
            joins = false;
            why = "node " + std::to_string(steps[static_cast<std::size_t>(cur.steps.back())].node) +
                  " computes values into storage first";
        }
        bool joined = false; // `data` rewrote it
        if (joins) {
            std::set<int> with_data;
            for (int f : st.inputs)
                if (reaches.count(f) && reads_data_of(p, st, f)) with_data.insert(f);
            joined = data && !with_data.empty() && data->join(s, with_data);
            if (!with_data.empty() && !joined) {
                joins = false;
                why = "it reads " + p.field(*with_data.begin()).name + ", which has data outside the domain";
            }
        }
        std::map<std::pair<unsigned, int>, Reaches> mine;
        if (joins)
            for (const auto& t : st.statements)
                if (t.region.kind == Region::Kind::ExteriorBoundary ||
                    (t.region.kind == Region::Kind::Exterior && p.field(st.output).exterior_beside)) {
                    // Reads beside the boundary cells: members inlined there could reach past the ghost layers.
                    bool member = false;
                    for (const auto& kv : reaches)
                        if (reads_field(p, t.value, kv.first)) member = true;
                    if (member) {
                        joins = false;
                        why = "it writes exterior values at the boundary from values of the group";
                        break;
                    }
                }
        if (joins)
            for (const auto& t : st.statements) {
                // It covers the whole ghosted box and reads at its point only: a value of the group that
                // reads beside its point cannot be computed there on the outermost ghost layer.
                if (t.region.kind != Region::Kind::Exterior || p.field(st.output).exterior_beside) continue;
                const Reaches r = reach_of(p, t.value, t.stratum, reaches);
                const auto beside = std::find_if(r.begin(), r.end(), [](const auto& kv) {
                    return kv.second.lo != std::array<int, 3>{0, 0, 0} || kv.second.hi != std::array<int, 3>{0, 0, 0};
                });
                if (beside == r.end()) continue;
                joins = false;
                why = "it writes exterior values in the ghost layers from values of the group, which read " +
                      p.field(beside->first).name + " beside their points";
                break;
            }
        if (joins)
            for (const auto& t : st.statements) {
                // Beyond a wall next to the rank's own cells: along the wall it reads as far as from these.
                if (t.region.kind != Region::Kind::Outside) continue;
                Reaches r = reach_of(p, t.value, t.stratum, reaches);
                const Reaches own = reach_of(p, t.value, t.stratum, {});
                std::erase_if(r, [&](const auto& kv) {
                    const auto o = own.find(kv.first);
                    return o != own.end() && o->second.lo == kv.second.lo && o->second.hi == kv.second.hi;
                });
                for (auto& kv : r) {
                    kv.second.wlo = {0, 0, 0};
                    kv.second.whi = {-1, -1, -1};
                }
                joins = joins && fits(p, r, why);
            }
        if (joins) {
            mine = owned_reaches(p, st, reaches); // the other statements are guarded or pointwise, clamped
            for (const auto& kv : mine)
                if (!fits(p, kv.second, why)) {
                    joins = false;
                    break;
                }
        }
        // The schedule: per member it reads, the inlined evaluations (one per
        // distinct read in each statement, each statement its own loop nest)
        // against computing each of its values once and materializing them.
        std::map<int, double> inline_cost, once_cost, reads;
        std::map<int, std::set<std::pair<unsigned, int>>> values_read;
        std::vector<int> to_buffer;
        if (joins) {
            for (const auto& t : st.statements) {
                if (t.region.kind != Region::Kind::Owned) continue;
                for (const auto& [f, refs] : direct_reads(p, t.value)) {
                    auto m = costs.find(f);
                    if (m == costs.end()) continue;
                    for (Ref x : refs) {
                        const Access& a = p.accesses()[static_cast<std::size_t>(p.node(x).index)];
                        if (a.exterior) continue;
                        auto c = m->second.find({a.stratum, a.component});
                        if (c == m->second.end()) continue;
                        inline_cost[f] += c->second;
                        reads[f] += 1;
                        if (values_read[f].insert({a.stratum, a.component}).second) once_cost[f] += c->second;
                    }
                }
            }
            double gain = 0;
            std::ostringstream acct;
            for (const auto& [f, ic] : inline_cost) {
                const Schedule sc = p.schedule(p.field(f).node);
                if (sc == Schedule::Materialize) {
                    joins = false;
                    why = "it reads " + p.field(f).name + ", materialized by ComposedOptions::schedule";
                    break;
                }
                if (buffered.count(f)) continue; // read from its buffer
                if (sc == Schedule::Buffer) {
                    if (buffers) to_buffer.push_back(f);
                    continue;
                }
                if (sc == Schedule::Inline) continue;
                const double vr = static_cast<double>(values_read[f].size());
                const double mc = once_cost[f] + materialize_cost * vr;
                const double bc = buffer_overhead * once_cost[f] + buffer_cost * vr + reads[f];
                if (buffers && !shares_call.count(f) && bc < ic && bc <= mc) {
                    to_buffer.push_back(f);
                    continue;
                }
                const double g = ic - mc;
                gain += g;
                if (g > 0)
                    acct << (acct.tellp() > 0 ? ", " : "") << p.field(f).name << " at " << reads[f]
                         << (reads[f] == 1 ? " point" : " points") << " (" << std::lround(ic) << " operations against "
                         << std::lround(once_cost[f] + materialize_cost * static_cast<double>(values_read[f].size()))
                         << " materialized)";
            }
            if (joins && gain > 0) {
                joins = false;
                why = "recomputing " + acct.str() + " costs more than materializing";
            }
        }
        if (!joins && joined) data->undo();
        if (!joins) {
            close(cur.steps.empty()
                      ? ""
                      : "node " + std::to_string(st.node) + " (" + st.name + ") starts a new group: " + why);
            reads.clear();
            mine = owned_reaches(p, st, {});
        }
        if (joins)
            for (int f : to_buffer) buffered.insert(f);
        for (const auto& [f, n] : reads) computed[f] += n;
        cur.steps.push_back(static_cast<int>(s));
        plan.group_of_step[s] = static_cast<int>(plan.groups.size());
        // Its temporaries, buffered or inlined; its values' costs with them
        // (buffered members and temporaries a load each).
        std::map<int, std::string> notes;
        const std::vector<int> mine_buffered = buffered_locals(p, st, buffers, &notes);
        for (const auto& kv : notes) local_notes[kv.first] = kv.second;
        InlinedCosts read_costs = costs;
        for (int f : buffered)
            for (auto& kv : read_costs[f]) kv.second = 1.0;
        const MemberValues defs = local_definitions(st);
        if (!defs.empty()) {
            std::set<int> lb(mine_buffered.begin(), mine_buffered.end());
            if (st.stored)
                for (const auto& kv : defs) lb.insert(kv.first); // loads from storage
            read_costs = local_costs(p, defs, lb, read_costs);
        }
        for (int f : mine_buffered) buffered.insert(f);
        const std::vector<Ref> roots = local_roots(st);
        std::size_t r = 0;
        for (const auto& t : st.statements)
            if (t.region.kind == Region::Kind::Owned) {
                values[st.output][{t.stratum, t.component}] = t.value;
                costs[st.output][{t.stratum, t.component}] = expression_cost(p, roots[r++], read_costs);
            }
        reaches[st.output] = std::move(mine);
    }
    close("");

    // Written: the outputs and every value read outside its group.
    std::set<int> outputs(p.outputs().begin(), p.outputs().end());
    for (std::size_t g = 0; g < plan.groups.size(); ++g) {
        Group& G = plan.groups[g];
        std::set<int> members;
        for (int s : G.steps) members.insert(steps[static_cast<std::size_t>(s)].output);
        std::set<int> read_inside, read_outside;
        for (std::size_t s = 0; s < steps.size(); ++s) {
            const bool inside = plan.group_of_step[s] == static_cast<int>(g);
            for (int f : steps[s].inputs)
                if (members.count(f)) (inside ? read_inside : read_outside).insert(f);
        }
        for (int s : G.steps) {
            const int f = steps[static_cast<std::size_t>(s)].output;
            if (outputs.count(f) || read_outside.count(f)) G.writes.push_back(f);
            if (read_inside.count(f)) G.inlined.push_back(f);
        }
        // The reads of the written statements, with the members inlined.
        MemberReaches mr;
        for (int s : G.steps) {
            const Step& st = steps[static_cast<std::size_t>(s)];
            std::map<std::pair<unsigned, int>, Reaches> m = owned_reaches(p, st, mr);
            Reaches data; // the reads of its statements on the data (outside the domain, exterior values)
            for (const auto& t : st.statements)
                if (t.region.kind != Region::Kind::Owned)
                    for (const auto& [f, rr] : reach_of(p, t.value, t.stratum, mr)) merge(data, f, rr);
            // Stored temporaries: what their kernel reads.
            for (const auto& t : st.locals)
                for (const auto& [f, rr] : reach_of(p, t.value, t.stratum, {})) merge(data, f, rr);
            const bool written = std::find(G.writes.begin(), G.writes.end(), st.output) != G.writes.end();
            if (written) {
                for (const auto& [key, r] : m)
                    for (const auto& [f, rr] : r) merge(G.reads, f, rr);
                for (const auto& [f, rr] : data) merge(G.reads, f, rr);
            }
            mr[st.output] = std::move(m);
        }
    }
    return plan;
}

} // namespace declib::ir
