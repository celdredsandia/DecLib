#include "ir/member_data.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "forms/boundary_space_data.hpp"
#include "ir/group.hpp"
#include "ir/lower.hpp"
#include "operators/data_sites.hpp"

namespace declib::ir {

namespace {

constexpr unsigned guard_inside = 7u, guard_beyond = 7u | guard_outside;

// The expressions a kernel computes for step s, with the region and the stratum of the points.
template <class S, class F>
void each_value(S& s, F&& f)
{
    for (std::size_t k = 0; k < s.statements.size(); ++k) {
        auto& t = s.statements[k];
        f(t.value, t.region.kind, t.stratum);
        if (k < s.local_values.size() && s.local_values[k] >= 0) f(s.local_values[k], t.region.kind, t.stratum);
    }
    for (auto& t : s.locals) f(t.value, t.region.kind, t.stratum);
}

// Expression v, read where q = p + a.offset lies outside the domain (p a point of the domain on `reader`), without the
// parts that hold beyond walls that q cannot lie beyond: those under a guard that takes q back into the domain from there.
Ref within_reach(Program& p, Ref v, const Access& a, unsigned reader)
{
    const auto periodic = periodic_axes(p.field(a.field).dm);
    RefMemo memo;
    const std::function<Ref(Ref)> walk = [&](Ref r) -> Ref {
        const auto read = [&](const Access& x) { return p.read_like(x, x.field); };
        const auto guarded = [&](const GuardSpec& c, Ref x) -> Ref {
            if (c.axes == guard_inside && c.stratum == a.stratum) {
                bool possible = false;
                for (int ax = 0; ax < p.dimension(); ++ax) {
                    const auto u = static_cast<std::size_t>(ax);
                    const int back = c.offset[u] - a.offset[u], hi = (a.stratum >> ax) & 1u ? 1 : 0, rd = (reader >> ax) & 1u ? 1 : 0;
                    if (periodic[u]) continue;
                    possible = possible || (back > 0 && a.offset[u] < 0) || (back < 0 && a.offset[u] - rd > -hi);
                }
                if (!possible) return p.constant(0);
            }
            return p.guard(walk(x), c.field, c.stratum, c.offset, c.axes);
        };
        return rewritten(p, r, read, [](Ref x) { return x; }, guarded, memo);
    };
    return walk(v);
}

} // namespace

unsigned ways_out(int dim, const std::array<bool, 3>& periodic, unsigned stratum, unsigned reader, const Offset& o)
{
    unsigned out = 0;
    for (int ax = 0; ax < dim; ++ax) {
        const auto a = static_cast<std::size_t>(ax);
        const int hi = (stratum >> ax) & 1u ? 1 : 0, rd = (reader >> ax) & 1u ? 1 : 0;
        if (!periodic[a] && (o[a] < 0 || o[a] - rd > -hi)) out |= 1u << ax;
    }
    return out;
}

bool reads_data_of(const Program& p, const Step& s, int f)
{
    const Field &fd = p.field(f), &out = p.field(s.output);
    if (fd.exterior == Exterior::Zero && !fd.written_exterior) return false;
    const auto has = [&](const std::vector<int>& v) { return std::find(v.begin(), v.end(), f) != v.end(); };
    if (has(out.outside_triggers) || has(out.exterior_triggers)) return true;
    int flag = -1;
    for (const auto& [i, g] : p.exterior_flags())
        if (g == f) flag = i;
    const auto periodic = periodic_axes(fd.dm);
    bool found = false;
    each_value(s, [&](Ref root, Region::Kind region, unsigned stratum) {
        // By the innermost guard above the read: -1 none.
        std::map<int, RefSet> seen;
        const std::function<void(Ref, int)> walk = [&](Ref r, int g) {
            if (found || !seen[g].insert(r)) return;
            const Node& n = p.node(r);
            if (n.op == Op::Scalar && n.index == flag) found = true;
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (a.field != f) return;
                bool inside = !a.exterior && region == Region::Kind::Owned &&
                              !ways_out(p.dimension(), periodic, a.stratum, stratum, a.offset);
                if (g >= 0 && !a.exterior) {
                    const GuardSpec& c = p.guards()[static_cast<std::size_t>(g)];
                    inside = inside || (c.axes == guard_inside && c.stratum == a.stratum && c.offset == a.offset);
                }
                found = found || !inside;
                return;
            }
            const int next = n.op == Op::Guard ? n.index : g;
            for (Ref c : operands(n))
                if (c >= 0) walk(c, next);
        };
        walk(root, -1);
    });
    return found;
}

MemberData::MemberData(Program& p) : p_(p)
{
    for (std::size_t s = 0; s < p.steps().size(); ++s) step_of_[p.steps()[s].output] = s;
}

MemberData::~MemberData() = default;

bool MemberData::any() const
{
    return std::any_of(p_.steps().begin(), p_.steps().end(), [&](const Step& s) {
        const Field& f = p_.field(s.output);
        return s.lowered && (f.written_outside || f.written_exterior);
    });
}

void MemberData::drop_unread(const std::vector<bool>& compiled, bool returned)
{
    const std::size_t n = p_.steps().size();
    for (std::size_t i = n; i-- > 0;) {
        const Step before = p_.steps()[i];
        const Field was = p_.field(before.output);
        if (!compiled[i] || !(was.written_outside || was.written_exterior)) continue;
        const auto& outs = p_.outputs();
        if (returned && std::find(outs.begin(), outs.end(), before.output) != outs.end()) continue;
        bool read = false;
        for (std::size_t r = i + 1; r < n && !read; ++r) {
            const Step& s = p_.steps()[r];
            if (std::find(s.inputs.begin(), s.inputs.end(), before.output) == s.inputs.end()) continue;
            read = !compiled[r] || reads_data_of(p_, s, before.output);
            for (const auto& q : s.reductions)
                for (const auto& t : q.terms)
                    read = read || !ReadSets(p_, t.value, [&](const Access& a) { return a.field == before.output; }).reads().empty();
        }
        if (read) continue;
        Step s = before;
        s.statements.clear();
        s.local_values.clear();
        for (std::size_t k = 0; k < before.statements.size(); ++k) {
            if (before.statements[k].region.kind != Region::Kind::Owned) continue;
            s.statements.push_back(before.statements[k]);
            if (k < before.local_values.size()) s.local_values.push_back(before.local_values[k]);
        }
        // What is left reads: temporaries, and by their statements others; the fields.
        std::set<int> reads;
        std::vector<Ref> roots;
        for (const auto& t : s.statements) roots.push_back(t.value);
        for (const Ref r : s.local_values) roots.push_back(r);
        for (const auto& q : s.reductions) {
            if (q.field >= 0) reads.insert(q.field);
            for (const auto& t : q.terms) roots.push_back(t.value);
            for (const Ref r : q.stored_terms) roots.push_back(r);
        }
        while (!roots.empty()) {
            const Ref r = roots.back();
            roots.pop_back();
            if (r < 0) continue;
            const ReadSets sets(p_, r, [](const Access&) { return true; });
            for (const auto& a : sets.reads())
                if (reads.insert(a.field).second)
                    for (const auto& t : before.locals)
                        if (t.field == a.field) roots.push_back(t.value);
        }
        std::erase_if(s.locals, [&](const Statement& t) { return !reads.count(t.field); });
        std::erase_if(s.inputs, [&](int f) { return !reads.count(f); });
        Field out = was;
        out.exterior = Exterior::Zero;
        out.written_outside = out.outside_faces = out.outside_fold = out.outside_owned = out.outside_always = false;
        out.outside_layers = 0;
        out.written_exterior = out.exterior_beside = out.exterior_always = false;
        out.outside_triggers.clear();
        out.exterior_triggers.clear();
        joined_.emplace(static_cast<int>(i), std::pair{before, was});
        p_.replace_step(i, std::move(s), std::move(out));
    }
}

std::optional<MemberData::Source> MemberData::source(int f)
{
    const auto it = step_of_.find(f);
    if (it == step_of_.end()) return std::nullopt;
    const Step& s = p_.steps()[it->second];
    const Field fd = p_.field(f); // a copy: corner_values() adds fields
    // Data that no statement writes, that are summed over the ranks, or on some of the layers only.
    if (!s.lowered || s.stored || (fd.exterior != Exterior::Zero && !fd.written_outside) || fd.outside_fold ||
        fd.outside_layers > 0 || fd.exterior_beside)
        return std::nullopt;
    Source x;
    x.step = &s;
    // Without data in the fields that decide whether the value keeps its own, these are zero.
    const auto of = [](const std::vector<int>& v, int g) { return std::find(v.begin(), v.end(), g) != v.end(); };
    const bool outside_kept = fd.outside_always || (!fd.outside_faces && fd.outside_triggers.empty());
    for (const Statement& t : s.statements) {
        const auto key = std::pair{t.stratum, t.component};
        if (t.region.kind == Region::Kind::ExteriorBoundary) return std::nullopt;
        if (t.region.kind == Region::Kind::Outside) {
            if (!outside_kept && substituted(p_, t.value, [&](const Access& a) {
                    const bool data = !a.exterior && a.stratum == t.stratum && a.offset == Offset{0, 0, 0};
                    return data && of(fd.outside_triggers, a.field) ? p_.constant(0) : Ref(-1);
                }) != p_.constant(0))
                return std::nullopt;
            x.outside[key] = t.value;
        }
        if (t.region.kind == Region::Kind::Exterior) {
            if (!fd.exterior_always && substituted(p_, t.value, [&](const Access& a) {
                    return a.exterior && of(fd.exterior_triggers, a.field) ? p_.constant(0) : Ref(-1);
                }) != p_.constant(0))
                return std::nullopt;
            x.exterior[key] = t.value;
        }
    }
    x.corners = fd.outside_faces && detail::has_derived_corners(*fd.space);
    return x;
}

// The data part of field f at the point of read a, beyond a wall; `corners`: where walls meet too.
Ref MemberData::data_at(int f, const Source& x, const Access& a, bool corners)
{
    const auto statement = [&](unsigned stratum, int component, const Offset& o) {
        const auto it = x.outside.find({stratum, component});
        return it == x.outside.end() ? p_.constant(0) : shifted(p_, it->second, o, &shifts_[o]);
    };
    Ref v = statement(a.stratum, a.component, a.offset);
    if (!x.corners || !corners) return v;
    auto& c = corners_[f];
    if (!c) c = std::make_unique<detail::CornerValues>(detail::corner_values(p_, p_.field(f).space));
    if (c->keep >= 0) v = p_.multiply(p_.read(c->keep, a.stratum, a.component, a.offset), v);
    if (const auto it = c->terms.find({a.stratum, a.component}); it != c->terms.end())
        for (const auto& t : it->second) {
            Offset o = a.offset;
            for (std::size_t ax = 0; ax < 3; ++ax) o[ax] += t.offset[ax];
            const Ref y = t.outside ? p_.guard(statement(t.stratum, t.component, o), f, t.stratum, o, guard_beyond)
                                    : p_.guard(p_.read(f, t.stratum, t.component, o), f, t.stratum, o, guard_inside);
            v = p_.add(v, p_.multiply(p_.read(t.share, a.stratum, a.component, a.offset), y));
        }
    return v;
}

bool MemberData::join(std::size_t i, const std::set<int>& fields)
{
    std::map<int, Source> from;
    for (int f : fields) {
        auto x = source(f);
        if (!x) return false;
        from.emplace(f, std::move(*x));
    }
    const Step before = p_.steps()[i];
    if (before.stored || !before.reductions.empty()) return false;
    Step s = before;
    const int dim = p_.dimension();
    std::map<int, int> flags; // the flags of the fields' exterior values
    for (const auto& [k, f] : p_.exterior_flags())
        if (from.count(f)) flags[k] = f;
    const auto flag = [&](Ref r) {
        const auto it = flags.find(p_.node(r).index);
        if (it == flags.end()) return r;
        const Field fd = p_.field(it->second);
        if (fd.exterior_always) return p_.constant(1);
        Ref y = p_.constant(0);
        for (int t : fd.exterior_triggers)
            y = p_.select(p_.subtract(p_.exterior_flag(t), p_.constant(0.5)), p_.constant(1), y);
        return y;
    };
    bool ok = true;
    each_value(s, [&](Ref& root, Region::Kind region, unsigned stratum) {
        // Where the read's point is known to be: by guard, inside or outside the domain at its point.
        std::map<int, RefMemo> memo;
        const std::function<Ref(Ref, int)> walk = [&](Ref r, int g) -> Ref {
            const auto read = [&, g](const Access& a) -> Ref {
                const auto it = from.find(a.field);
                if (it == from.end()) return p_.read_like(a, a.field);
                const Source& x = it->second;
                if (a.exterior) {
                    // Written point by point on the whole ghosted box.
                    const auto e = x.exterior.find({a.stratum, a.component});
                    return e == x.exterior.end() ? p_.constant(0) : shifted(p_, e->second, a.offset, &shifts_[a.offset]);
                }
                const Ref v = p_.read_like(a, a.field);
                bool inside = false, beyond = false;
                if (g >= 0) {
                    const GuardSpec c = p_.guards()[static_cast<std::size_t>(g)];
                    const bool here = c.stratum == a.stratum && c.offset == a.offset;
                    inside = here && c.axes == guard_inside;
                    beyond = here && c.axes == guard_beyond;
                }
                if (inside) return v;
                const bool at_point = a.offset == Offset{0, 0, 0} && a.stratum == stratum;
                if (region != Region::Kind::Owned) {
                    // Beyond a wall at the point itself, where the statement that writes the data holds.
                    if (region != Region::Kind::Outside || !at_point) ok = false;
                    return ok ? data_at(a.field, x, a, true) : v;
                }
                const auto periodic = periodic_axes(p_.field(a.field).dm);
                const unsigned out = ways_out(dim, periodic, a.stratum, stratum, a.offset);
                if (!out) return v;
                const Ref d = within_reach(p_, data_at(a.field, x, a, (out & (out - 1u)) != 0), a, stratum);
                if (beyond) return d;
                return p_.add(p_.guard(v, a.field, a.stratum, a.offset, guard_inside),
                              p_.guard(d, a.field, a.stratum, a.offset, guard_beyond));
            };
            const auto guarded = [&](const GuardSpec& c, Ref a) -> Ref {
                if (c.axes != guard_inside && c.axes != guard_beyond) return walk(a, -1);
                const auto& all = p_.guards();
                for (std::size_t k = 0; k < all.size(); ++k)
                    if (all[k] == c) return walk(a, static_cast<int>(k));
                return -1;
            };
            return rewritten(p_, r, read, flag, guarded, memo[g]);
        };
        if (ok) root = walk(root, -1);
    });
    if (!ok) return false;
    Field out = p_.field(s.output);
    // Whether its value keeps its data: as the fields of `fields` decide it.
    const auto decided = [&](std::vector<int>& triggers, bool& always, bool natural) {
        std::vector<int> v;
        for (int t : triggers) {
            const auto it = from.find(t);
            const Field& fd = p_.field(t);
            if (it == from.end()) v.push_back(t);
            else if (natural ? fd.outside_always || (!fd.outside_faces && fd.outside_triggers.empty()) : fd.exterior_always)
                always = true;
            else {
                const auto& w = natural ? fd.outside_triggers : fd.exterior_triggers;
                v.insert(v.end(), w.begin(), w.end());
            }
        }
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        // (Without triggers and `always`, a value written at every cell outside the domain would be kept.)
        if (natural && !triggers.empty() && v.empty() && !always && !out.outside_faces) ok = false;
        triggers = std::move(v);
    };
    if (out.written_outside) decided(out.outside_triggers, out.outside_always, true);
    if (out.written_exterior) decided(out.exterior_triggers, out.exterior_always, false);
    if (!ok) return false;
    // The fields that it reads now.
    std::set<int> inputs(s.inputs.begin(), s.inputs.end());
    const auto reads = [&](int f) {
        if (f != s.output && !is_temporary(p_, f) && inputs.insert(f).second) s.inputs.push_back(f);
    };
    each_value(s, [&](Ref& root, Region::Kind, unsigned) {
        const ReadSets sets(p_, root, [](const Access&) { return true; });
        for (const auto& a : sets.reads()) reads(a.field);
    });
    for (int t : out.outside_triggers) reads(t);
    for (int t : out.exterior_triggers) reads(t);
    last_ = static_cast<int>(i);
    before_ = {before, p_.field(s.output)};
    joined_.emplace(last_, before_); // unless drop_unread() rewrote it first
    p_.replace_step(i, std::move(s), std::move(out));
    return true;
}

void MemberData::undo()
{
    if (last_ < 0) return;
    p_.replace_step(static_cast<std::size_t>(last_), std::move(before_.first), std::move(before_.second));
    last_ = -1;
}

} // namespace declib::ir
