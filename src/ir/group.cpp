#include "ir/group.hpp"

#include <algorithm>
#include <functional>
#include <set>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"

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
    std::map<Ref, Reaches> memo;
    std::function<const Reaches&(Ref)> walk = [&](Ref r) -> const Reaches& {
        if (auto it = memo.find(r); it != memo.end()) return it->second;
        Reaches out;
        const Node& n = p.node(r);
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
                }
                merge(out, a.field, s);
            }
        }
        for (Ref c : operands(n))
            if (c >= 0)
                for (const auto& [f, rr] : walk(c)) merge(out, f, rr);
        return memo.emplace(r, std::move(out)).first->second;
    };
    return walk(root);
}

// Whether the reads stay within the ghost layers of the fields read: w
// layers between ranks and across periodic axes, and at a wall w layers
// below 0 and w - 1 above N (the extra plane at N is the first of them).
// Whether expression `root` reads field f.
bool reads_field(const Program& p, Ref root, int f)
{
    std::set<Ref> seen;
    bool found = false;
    std::function<void(Ref)> walk = [&](Ref x) {
        if (found || !seen.insert(x).second) return;
        const Node& n = p.node(x);
        if (n.op == Op::Read && p.accesses()[static_cast<std::size_t>(n.index)].field == f) found = true;
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    walk(root);
    return found;
}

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

} // namespace

GroupPlan plan_groups(const Program& p, const std::vector<bool>& has_kernel)
{
    GroupPlan plan;
    const auto& steps = p.steps();
    plan.group_of_step.assign(steps.size(), -1);
    // The step that writes each field.
    std::map<int, int> writer;
    for (std::size_t s = 0; s < steps.size(); ++s) writer[steps[s].output] = static_cast<int>(s);

    Group cur;
    MemberValues values;
    MemberReaches reaches;
    auto close = [&](const std::string& why) {
        if (cur.steps.empty()) return;
        cur.split = why;
        plan.groups.push_back(std::move(cur));
        cur = Group{};
        values.clear();
        reaches.clear();
    };
    for (std::size_t s = 0; s < steps.size(); ++s) {
        const Step& st = steps[s];
        if (!has_kernel[s]) {
            close("");
            continue;
        }
        // Inline what it reads from the group, if every such value can be
        // inlined and the reads stay within the ghost layers.
        std::string why;
        bool joins = !cur.steps.empty();
        // Its reductions run before the group's kernel and read stored values.
        if (joins && !st.reductions.empty()) {
            joins = false;
            why = "it computes reductions";
        }
        if (joins)
            for (int f : st.inputs)
                if (reaches.count(f) && (p.field(f).exterior != Exterior::Zero || p.field(f).written_exterior)) {
                    joins = false;
                    why = "it reads " + p.field(f).name + ", which has data outside the domain";
                }
        std::map<std::pair<unsigned, int>, Reaches> mine;
        if (joins)
            for (const auto& t : st.statements) {
                if (t.region.kind == Region::Kind::ExteriorBoundary) {
                    // Reads beside the boundary cells: members inlined there could reach past the ghost layers.
                    bool member = false;
                    for (const auto& kv : reaches)
                        if (reads_field(p, t.value, kv.first)) member = true;
                    if (member) {
                        joins = false;
                        why = "it writes exterior values at the boundary from values of the group";
                        break;
                    }
                    continue;
                }
                if (t.region.kind != Region::Kind::Owned) continue; // guarded or pointwise, clamped
                Reaches r = reach_of(p, t.value, t.stratum, reaches);
                if (!fits(p, r, why)) {
                    joins = false;
                    break;
                }
                mine[{t.stratum, t.component}] = std::move(r);
            }
        if (!joins) {
            close(cur.steps.empty()
                      ? ""
                      : "node " + std::to_string(st.node) + " (" + st.name + ") starts a new group: " + why);
            mine.clear();
            for (const auto& t : st.statements)
                if (t.region.kind == Region::Kind::Owned)
                    mine[{t.stratum, t.component}] = reach_of(p, t.value, t.stratum, {});
        }
        cur.steps.push_back(static_cast<int>(s));
        plan.group_of_step[s] = static_cast<int>(plan.groups.size());
        for (const auto& t : st.statements)
            if (t.region.kind == Region::Kind::Owned) values[st.output][{t.stratum, t.component}] = t.value;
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
            std::map<std::pair<unsigned, int>, Reaches> m;
            Reaches data; // the reads of its statements on the data (outside the domain, exterior values)
            for (const auto& t : st.statements) {
                if (t.region.kind == Region::Kind::Owned)
                    m[{t.stratum, t.component}] = reach_of(p, t.value, t.stratum, mr);
                else
                    for (const auto& [f, rr] : reach_of(p, t.value, t.stratum, mr)) merge(data, f, rr);
            }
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
