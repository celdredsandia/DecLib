#include <petscvec_kokkos.hpp>

#include "ir/assemble.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <set>

#include <Kokkos_Core.hpp>
#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/operators/composed.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "ir/compile.hpp"
#include "ir/derivative.hpp"
#include "ir/evaluate.hpp"
#include "ir/group.hpp"
#include "ir/lower.hpp"
#include "ir/member_data.hpp"
#include "operators/composed_impl.hpp"
#include "stag/global_index.hpp"

namespace declib::ir {

namespace {

std::atomic<long> generated{0}, evaluated{0};
std::atomic<std::uintptr_t> serials{0};

// The name under which an assembled matrix carries the serial number of the
// block that built it, so that a refill knows the matrix has its pattern.
constexpr const char* tag_name = "declib::ir::GeneratedJacobian";
// And the nonzero state the matrix had then: a matrix whose pattern changed
// since (a sum that added another matrix's entries into it, say) keeps the
// tag, but no longer the layout its values are set in.
constexpr const char* state_name = "declib::ir::GeneratedJacobian::nonzero_state";

// The largest row (ReadSets::size_apart()) whose entries are written one by one. Each is the shortest form of its
// partial derivative, and a small fill is up to 30 % faster with them than with one sweep for the whole row, which
// shares more. The rows of a limited order-5 reconstruction over blocks in 3D, with a thousand entries of 20,000 values
// each, take gigabytes that way and are too long to compile. Rows without limiters stay below 20,000, those of
// limited ones in 3D start at 600,000.
constexpr std::size_t max_entries_apart = 100000;

void compose_number(Mat A, const char* name, std::uintptr_t n)
{
    PetscContainer c;
    DECLIB_PETSC(PetscContainerCreate(PETSC_COMM_SELF, &c));
    DECLIB_PETSC(PetscContainerSetPointer(c, reinterpret_cast<void*>(n)));
    DECLIB_PETSC(PetscObjectCompose(reinterpret_cast<PetscObject>(A), name, reinterpret_cast<PetscObject>(c)));
    DECLIB_PETSC(PetscContainerDestroy(&c));
}

// The number composed under `name`, or 0 for none.
std::uintptr_t composed_number(Mat A, const char* name)
{
    PetscObject c = nullptr;
    DECLIB_PETSC(PetscObjectQuery(reinterpret_cast<PetscObject>(A), name, &c));
    void* n = nullptr;
    if (c) DECLIB_PETSC(PetscContainerGetPointer(reinterpret_cast<PetscContainer>(c), &n));
    return reinterpret_cast<std::uintptr_t>(n);
}

std::uintptr_t nonzero_state(Mat A)
{
    PetscObjectState s;
    DECLIB_PETSC(MatGetNonzeroState(A, &s));
    return static_cast<std::uintptr_t>(s) + 1;
}

PetscInt owned_size(DM dm)
{
    Vec v;
    PetscInt n;
    DECLIB_PETSC(DMGetGlobalVector(dm, &v));
    DECLIB_PETSC(VecGetLocalSize(v, &n));
    DECLIB_PETSC(DMRestoreGlobalVector(dm, &v));
    return n;
}

// The argument and parameter fields that the expressions under `roots` read,
// in values or in exterior flags (the evaluator opens the coefficients and
// the held forms itself).
std::vector<int> inputs_of(const Program& p, const std::vector<Ref>& roots)
{
    std::set<int> inputs;
    RefSet seen;
    std::function<void(Ref)> walk = [&](Ref x) {
        if (!seen.insert(x)) return;
        const Node& n = p.node(x);
        int f = -1;
        if (n.op == Op::Read) f = p.accesses()[static_cast<std::size_t>(n.index)].field;
        if (n.op == Op::Scalar)
            for (const auto& [i, g] : p.exterior_flags())
                if (i == n.index) f = g;
        if (f >= 0 && (p.field(f).role == Role::Argument || (p.field(f).role == Role::Parameter && p.field(f).node >= 0)))
            inputs.insert(f);
        for (Ref c : operands(n))
            if (c >= 0) walk(c);
    };
    for (Ref r : roots) walk(r);
    return {inputs.begin(), inputs.end()};
}

// Whether the matrix with respect to xf can hold the reductions fixed: none
// reads xf, or a value that a step computes (which may depend on it). Such
// reductions are scalars that a step of their own computes before the fill.
bool independent_of(const Program& p, const std::vector<Reduction>& reductions, int xf)
{
    RefSet seen;
    std::function<bool(Ref)> free = [&](Ref x) {
        if (!seen.insert(x)) return true;
        const Node& n = p.node(x);
        if (n.op == Op::Read) {
            const int f = p.accesses()[static_cast<std::size_t>(n.index)].field;
            if (f == xf || p.field(f).role == Role::Value) return false;
        }
        for (Ref c : operands(n))
            if (c >= 0 && !free(c)) return false;
        return true;
    };
    for (const auto& r : reductions) {
        if (r.op == Reduce::Component && (r.field == xf || p.field(r.field).role == Role::Value)) return false;
        for (const auto& t : r.terms)
            if (!free(t.value)) return false;
    }
    return true;
}

// The fill of p as steps for the host evaluator: step q writes the entry
// number q of every row that has one into an output of its own.
void add_entry_steps(Program& p)
{
    const std::vector<FillRow> rows = p.fill();
    const SpacePtr space = p.field(p.fill_field()).space;
    std::size_t width = 0;
    for (const auto& r : rows) width = std::max(width, r.terms.size());
    for (std::size_t q = 0; q < width; ++q) {
        Step s;
        s.name = "entry " + std::to_string(q);
        s.lowered = true;
        s.output = p.add_form_field(Role::Value, space, -1, 0, "matrix entries");
        std::vector<Ref> roots;
        for (const auto& r : rows) {
            if (q >= r.terms.size()) continue;
            roots.push_back(r.terms[q].coef);
            s.statements.push_back(Statement{s.output, r.stratum, r.component, Region{}, r.terms[q].coef});
        }
        s.inputs = inputs_of(p, roots);
        const int y = s.output;
        p.add_step(std::move(s));
        p.add_output(y);
    }
}

// The steps that read natural boundary data other steps compute read them from the statements that write them
// (member_data.hpp): inline_values() takes the values of a step as zero outside the domain. False, with the reason,
// where that is not possible.
bool join_data(Program& p, std::string& why)
{
    MemberData data(p);
    std::vector<bool> lowered;
    for (const auto& s : p.steps()) lowered.push_back(s.lowered);
    data.drop_unread(lowered, false);
    for (std::size_t i = 0; i < p.steps().size(); ++i) {
        std::set<int> fields;
        for (int f : p.steps()[i].inputs)
            if (p.field(f).role == Role::Value && p.field(f).written_outside && reads_data_of(p, p.steps()[i], f)) fields.insert(f);
        if (fields.empty() || data.join(i, fields)) continue;
        why = "node " + std::to_string(p.steps()[i].node) + " (" + p.steps()[i].name +
              ") reads boundary data that another node computes in a way that the matrix cannot follow";
        return false;
    }
    return true;
}

// Expression r, the value of a statement on `reader`, with the reads beyond the ghost layers that hold only where a cell
// beyond a wall is read cut off at the ghosted box: the point and the cell read are then on the rank at that wall, if it
// has as many cells. (The last vertex reads for the cell beyond it, and that one for its neighbours, which exist beside
// other cells beyond the wall only.)
Ref cut_at_walls(Program& p, Ref r, unsigned reader)
{
    constexpr unsigned somewhere = 8u;
    std::map<unsigned, RefMemo> memo; // by the axis of the wall (bits; 0: in the domain; somewhere: beyond some wall)
    const std::function<Ref(Ref, unsigned)> walk = [&](Ref x, unsigned wall) -> Ref {
        const auto read = [&, wall](const Access& a) -> Ref {
            const Ref v = p.read_like(a, a.field);
            const Field& f = p.field(a.field);
            if (wall == 0 || !(beyond_ghosts(f, a.offset) || beyond_last_ghosts(f, reader, a.offset))) return v;
            for (int ax = 0; ax < p.dimension(); ++ax) {
                Offset along{0, 0, 0};
                along[static_cast<std::size_t>(ax)] = a.offset[static_cast<std::size_t>(ax)];
                if (!beyond_ghosts(f, along)) continue;
                if (!((wall >> ax) & 1u) || std::abs(along[static_cast<std::size_t>(ax)]) > wall_cells(f.dm, ax)) return v;
            }
            return p.guard(v, a.field, a.stratum, a.offset, guard_ghosted);
        };
        const auto guarded = [&, wall](const GuardSpec& c, Ref y) -> Ref {
            unsigned next = wall;
            if (c.axes & guard_outside) {
                const unsigned out = ways_out(p.dimension(), periodic_axes(p.field(c.field).dm), c.stratum, reader, c.offset);
                next = std::popcount(out) == 1 ? out : somewhere;
            }
            return p.guard(walk(y, next), c.field, c.stratum, c.offset, c.axes);
        };
        return rewritten(p, x, read, [](Ref y) { return y; }, guarded, memo[wall]);
    };
    return walk(r, 0);
}

// Whether the partial d counts only where the point that `a` reads lies outside the domain, which has no column.
bool beyond_walls(const Program& p, Ref d, const Access& a)
{
    const Node& n = p.node(d);
    if (n.op != Op::Guard) return false;
    const GuardSpec& g = p.guards()[static_cast<std::size_t>(n.index)];
    return (g.axes & guard_outside) != 0 && g.stratum == a.stratum && g.offset == a.offset;
}

// An entry of a matrix, for rows_read_their_ranks().
struct EntryTerm {
    unsigned stratum; // of the row
    Access column;
    Ref coefficient;
};

// Whether every rank holds, with its ghost layers, all cells that its rows read, along the axes with walls that several
// ranks share. Coefficients written in terms of the inputs read through the values at other points (the covectors at the
// faces around a cell), farther than any statement does: next to a wall such a read is often in a branch for another
// class of point, but next to another rank it is taken. So this follows, for each position of the row along the axis,
// the branches taken there: tables of small whole numbers (the wall classes) and guards are known. False, with the
// reason in `why`, where a read is of a cell that the rank does not hold.
bool rows_read_their_ranks(const Program& p, const std::vector<EntryTerm>& terms, std::string& why)
{
    if (terms.empty()) return true;
    const DM dm = p.field(terms.front().column.field).dm;
    const auto per = periodic_axes(dm);
    const PetscInt* cells[3] = {nullptr, nullptr, nullptr};
    PetscInt ranks[3] = {1, 1, 1}, dim = 0, size[3] = {1, 1, 1};
    DECLIB_PETSC(DMGetDimension(dm, &dim));
    DECLIB_PETSC(DMStagGetNumRanks(dm, &ranks[0], dim > 1 ? &ranks[1] : nullptr, dim > 2 ? &ranks[2] : nullptr));
    DECLIB_PETSC(DMStagGetOwnershipRanges(dm, &cells[0], dim > 1 ? &cells[1] : nullptr, dim > 2 ? &cells[2] : nullptr));
    DECLIB_PETSC(DMStagGetGlobalSizes(dm, &size[0], &size[1], &size[2]));
    std::map<unsigned, std::vector<const EntryTerm*>> rows;
    for (const auto& t : terms) rows[t.stratum].push_back(&t);
    for (int ax = 0; ax < static_cast<int>(dim); ++ax) {
        const auto ua = static_cast<std::size_t>(ax);
        if (per[ua] || ranks[ax] == 1) continue;
        const int n = static_cast<int>(size[ax]);
        // The entry of a table at the point; none where it is not a small whole number.
        const auto entry = [&](const TableAccess& a, int at) -> std::optional<Scalar> {
            const Table& t = p.tables()[static_cast<std::size_t>(a.table)];
            const int i = at + a.shift;
            if (i < 0 || i >= t.count) return Scalar(0);
            const Scalar v = t.values[static_cast<std::size_t>(i) * static_cast<std::size_t>(t.width) +
                                      static_cast<std::size_t>(a.slot)];
            if (std::abs(v) > Real(1 << 20) || Scalar(std::floor(PetscRealPart(v))) != v) return std::nullopt;
            return v;
        };
        // The values that a Dot node sums, without those of weight zero (each class of point has a row of its own).
        const auto summands = [&](const Node& dot, const std::function<void(Ref, Scalar)>& f) {
            const DotRow& row = p.dots()[static_cast<std::size_t>(dot.index)];
            const Table& t = p.tables()[static_cast<std::size_t>(row.table)];
            const Node& list = p.node(dot.a);
            for (int e = 0; e < list.count; ++e) {
                const Scalar m = t.values[static_cast<std::size_t>(row.row) * static_cast<std::size_t>(t.width) +
                                          static_cast<std::size_t>(e)];
                if (m != Scalar(0)) f(list.list[e], m);
            }
        };
        const auto cuts = [&](const GuardSpec& g) { // zero outside the domain along the axis
            return ((g.axes >> ax) & 1u) && !(g.axes & (guard_owned | guard_ghosted | guard_outside));
        };
        for (const auto& [stratum, group] : rows) {
            // What decides between branches along the axis, in the coefficients of these rows.
            std::set<TableAccess> tables;
            int farthest = 0; // offset of a guard
            RefSet met;
            const std::function<void(Ref)> collect = [&](Ref x) {
                if (x < 0 || !met.insert(x)) return;
                const Node& node = p.node(x);
                if (node.op == Op::Table) {
                    const TableAccess& a = p.table_accesses()[static_cast<std::size_t>(node.index)];
                    if (p.tables()[static_cast<std::size_t>(a.table)].axis == ax) tables.insert(a);
                }
                if (node.op == Op::Guard)
                    if (const GuardSpec& g = p.guards()[static_cast<std::size_t>(node.index)]; cuts(g))
                        farthest = std::max(farthest, std::abs(g.offset[ua]) + 1);
                for (Ref c : operands(node)) collect(c);
            };
            for (const EntryTerm* t : group) collect(t->coefficient);
            // The reads that are taken: the offset along the axis, whether the cell extends along it, the ghost layers
            // and the field.
            using Taken = std::set<std::tuple<int, bool, int, int>>;
            const auto taken_at = [&](int at) {
                Taken taken;
                std::vector<std::optional<Scalar>> values(p.nodes().size());
                std::vector<char> state(p.nodes().size(), 0); // 1: its value was looked for, 2: its reads are in `taken`
                const std::function<std::optional<Scalar>(Ref)> value = [&](Ref x) -> std::optional<Scalar> {
                    const auto ux = static_cast<std::size_t>(x);
                    if (state[ux]) return values[ux];
                    const Node& node = p.node(x);
                    std::optional<Scalar> v;
                    switch (node.op) {
                    case Op::Constant: v = node.value; break;
                    case Op::Table: {
                        const TableAccess& a = p.table_accesses()[static_cast<std::size_t>(node.index)];
                        if (p.tables()[static_cast<std::size_t>(a.table)].axis == ax) v = entry(a, at);
                        break;
                    }
                    case Op::Negate:
                        if (v = value(node.a); v) v = -*v;
                        break;
                    case Op::Add:
                    case Op::Subtract: {
                        const auto l = value(node.a), r = value(node.b);
                        if (l && r) v = node.op == Op::Add ? *l + *r : *l - *r;
                        break;
                    }
                    case Op::Multiply: {
                        const auto l = value(node.a), r = value(node.b);
                        if ((l && *l == Scalar(0)) || (r && *r == Scalar(0))) v = Scalar(0);
                        else if (l && r) v = *l * *r;
                        break;
                    }
                    case Op::Divide:
                        if (const auto l = value(node.a); l && *l == Scalar(0)) v = l;
                        break;
                    case Op::Select: {
                        const auto c = value(node.index);
                        const auto l = value(node.a), r = value(node.b);
                        if (c) v = PetscRealPart(*c) >= 0 ? l : r;
                        else if (l && r && *l == *r) v = l;
                        break;
                    }
                    case Op::Guard: {
                        const GuardSpec& g = p.guards()[static_cast<std::size_t>(node.index)];
                        const int q = at + g.offset[ua];
                        v = value(node.a);
                        if (cuts(g) && (q < 0 || q > n - static_cast<int>((g.stratum >> ax) & 1u))) v = Scalar(0);
                        break;
                    }
                    case Op::Dot: {
                        Scalar sum(0);
                        bool all = true;
                        summands(node, [&](Ref c, Scalar m) {
                            const auto e = value(c);
                            if (e) sum += m * *e;
                            else all = false;
                        });
                        if (all) v = sum;
                        break;
                    }
                    default: break;
                    }
                    state[ux] = 1;
                    values[ux] = v;
                    return v;
                };
                const auto record = [&](const Access& a) {
                    taken.emplace(a.offset[ua], ((a.stratum >> ax) & 1u) != 0, stencil_width(p.field(a.field)), a.field);
                };
                const std::function<void(Ref)> walk = [&](Ref x) {
                    if (value(x) || state[static_cast<std::size_t>(x)] == 2) return;
                    state[static_cast<std::size_t>(x)] = 2;
                    const Node& node = p.node(x);
                    if (node.op == Op::Read) record(p.accesses()[static_cast<std::size_t>(node.index)]);
                    if (node.op == Op::Select)
                        if (const auto c = value(node.index)) return walk(PetscRealPart(*c) >= 0 ? node.a : node.b);
                    if (node.op == Op::Dot) return summands(node, [&](Ref c, Scalar) { walk(c); });
                    for (Ref c : operands(node))
                        if (c >= 0) walk(c);
                };
                for (const EntryTerm* t : group) {
                    if (const auto v = value(t->coefficient); v && *v == Scalar(0)) continue;
                    record(t->column);
                    walk(t->coefficient);
                }
                return taken;
            };
            std::map<std::vector<Scalar>, Taken> known; // the same for the points where these agree
            PetscInt first = 0; // cell of rank r
            for (PetscInt r = 0; r < ranks[ax]; first += cells[ax][r], ++r) {
                const int lo = static_cast<int>(first), hi = static_cast<int>(first + cells[ax][r]);
                const bool plane = r + 1 == ranks[ax] && !((stratum >> ax) & 1u); // the last rank owns the wall too
                for (int at = lo; at < hi + (plane ? 1 : 0); ++at) {
                    std::vector<Scalar> key{Scalar(std::min(at, farthest)), Scalar(std::min(n - at, farthest))};
                    for (const auto& a : tables) key.push_back(entry(a, at).value_or(Scalar(0.5)));
                    auto it = known.find(key);
                    if (it == known.end()) it = known.emplace(std::move(key), taken_at(at)).first;
                    for (const auto& [offset, extends, w, field] : it->second) {
                        const int q = at + offset;
                        if (q < 0 || q > n - (extends ? 1 : 0) || (q >= lo - w && q < hi + w)) continue;
                        why = "a row next to another rank reads " + p.field(field).name + " " + std::to_string(std::abs(offset)) +
                              " cells away along axis " + std::to_string(ax) + ", its stencil width is " + std::to_string(w);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

long generated_assemblies() { return generated.load(); }
long evaluated_assemblies() { return evaluated.load(); }

GeneratedJacobian::GeneratedJacobian() : serial_(++serials) {}
GeneratedJacobian::~GeneratedJacobian() = default;

std::shared_ptr<const GeneratedJacobian> GeneratedJacobian::build(const ComposedOperator& G, std::size_t out, int arg,
                                                                  std::string& why, bool kernels, bool exterior)
{
    const auto& g = G.impl();
    Program p = lower(G, false);
    // The fields of the output and of the argument.
    const int out_node = g.outs.at(out);
    int yf = -1, xf = -1;
    for (int f = 0; f < static_cast<int>(p.fields().size()); ++f) {
        const Field& fd = p.field(f);
        if (fd.role == Role::Argument && fd.argument == arg) xf = f;
        if ((fd.role == Role::Value || fd.role == Role::Argument || fd.role == Role::Parameter) && fd.node == out_node)
            yf = f;
    }
    return build_fields(std::move(p), yf, xf, why, kernels, exterior);
}

std::shared_ptr<const GeneratedJacobian> GeneratedJacobian::build(Program p, int arg, std::string& why, bool kernels)
{
    const Step& s = p.steps().front();
    const int yf = s.output, xf = s.inputs.at(static_cast<std::size_t>(arg));
    return build_fields(std::move(p), yf, xf, why, kernels, false);
}

std::shared_ptr<const GeneratedJacobian> GeneratedJacobian::build_fields(Program p, int yf, int xf, std::string& why,
                                                                         bool kernels, bool exterior)
{
    const int dim = p.dimension();
    if (xf < 0 || yf < 0 || p.field(xf).strata == 0 || p.field(yf).strata == 0) {
        why = "the output or the argument is not on the grid";
        return nullptr;
    }
    if (on_boundary(p.field(xf)) || on_boundary(p.field(yf))) {
        why = "the output or the argument is a form on the boundary, whose entries are not numbered along the grid";
        return nullptr;
    }
    if (!join_data(p, why)) return nullptr;
    const Field& Y = p.field(yf);
    const Field& X = p.field(xf);
    // The statements of the output, inlined: one expression per value.
    std::map<std::pair<unsigned, int>, Ref> value;
    std::vector<Reduction> reductions;
    if (Y.role == Role::Value) {
        for (const auto& s : p.steps()) {
            if (s.output == yf && !s.lowered) {
                why = "node " + std::to_string(s.node) + " (" + s.name + ") is opaque";
                return nullptr;
            }
            // A reduction of the argument couples every value to all of it.
            std::vector<Reduction> mine = s.reductions;
            if (exterior)
                for (auto& r : mine)
                    for (auto& t : r.terms)
                        if (!inline_values(p, p.steps(), t.value, t.value, why, true)) return nullptr;
            if (!independent_of(p, mine, xf)) {
                why = "node " + std::to_string(s.node) + " (" + s.name + ") computes reductions";
                return nullptr;
            }
            reductions.insert(reductions.end(), mine.begin(), mine.end());
        }
        for (const auto& s : p.steps())
            if (s.output == yf)
                for (const auto& st : s.statements) {
                    // The rows of the matrix: owned values (data parts are
                    // not part of a matrix; inlined values read zero there).
                    if (st.region.kind != Region::Kind::Owned) continue;
                    Ref e;
                    if (!inline_values(p, p.steps(), st.value, e, why, exterior)) return nullptr;
                    // An adjoint too large to write out in terms of its inputs.
                    if (!ReadSets(p, e, [&](const Access& x) { return is_temporary(p, x.field); }).reads().empty()) {
                        why = "node " + std::to_string(s.node) + " (" + s.name + ") has values only through stored temporaries";
                        return nullptr;
                    }
                    value[{st.stratum, st.component}] = cut_at_walls(p, e, st.stratum);
                }
    } else {
        for (unsigned axes = 0; axes < 8; ++axes)
            if ((Y.strata >> axes) & 1u)
                for (int c = 0; c < Y.ncomp; ++c) value[{axes, c}] = p.read(yf, axes, c);
    }
    // Its rows: one term per read of the argument, with the partial
    // derivative as the coefficient.
    std::vector<FillRow> rows;
    std::vector<Statement> coefs;
    std::vector<EntryTerm> entries;
    const bool clamps = std::any_of(p.steps().begin(), p.steps().end(), [](const Step& s) { return s.clamps; });
    std::map<unsigned, RefMemo> clamped; // by the stratum of the row
    for (const auto& [sc, e] : value) {
        FillRow r;
        r.stratum = sc.first;
        r.component = sc.second;
        // Exterior values are data, not columns of the matrix.
        std::map<Access, Ref> partials;
        const auto wanted = [&](const Access& a) { return a.field == xf && !a.exterior; };
        const ReadSets sets(p, e, wanted);
        if (sets.size_apart() > max_entries_apart)
            partials = gradient(p, e, p.constant(1), wanted);
        else
            for (std::size_t q = 0; q < sets.reads().size(); ++q)
                if (const Ref d = sets.partial(p, q); d >= 0) partials.emplace(sets.reads()[q], d);
        for (const auto& [a, partial] : partials) {
            Ref d = partial;
            if (beyond_walls(p, d, a)) continue;
            // From the row's point, a stencil of another wall class reaches farther than from the temporaries' points.
            if (clamps) {
                entries.push_back(EntryTerm{r.stratum, a, d});
                d = clamped_at_walls(p, d, r.stratum, &clamped[r.stratum]);
            }
            r.terms.push_back(FillTerm{a, d});
            coefs.push_back(Statement{yf, r.stratum, r.component, Region{}, d});
            // The column too: inlined exterior values may read farther than the statements they are read by.
            if (!exterior) continue;
            const Ref column = p.read(a.field, a.stratum, a.component, a.offset);
            coefs.push_back(Statement{yf, r.stratum, r.component, Region{},
                                      clamps ? clamped_at_walls(p, column, r.stratum, &clamped[r.stratum]) : column});
        }
        rows.push_back(std::move(r));
    }
    if (!reads_fit(p, coefs, why) || !rows_read_their_ranks(p, entries, why)) return nullptr;
    DM ydm = Y.dm, xdm = X.dm;
    const SpacePtr yspace = Y.space; // (adding a field moves Y and X)
    p.clear_steps();
    if (!reductions.empty()) {
        // Its output is not read: a step has one.
        Step s;
        s.name = "reductions";
        s.lowered = true;
        s.output = p.add_form_field(Role::Value, yspace, -1, 0, "unused");
        std::vector<Ref> roots;
        std::set<int> inputs;
        for (const auto& r : reductions) {
            if (r.op == Reduce::Component) inputs.insert(r.field);
            for (const auto& t : r.terms) roots.push_back(t.value);
        }
        for (int f : inputs_of(p, roots)) inputs.insert(f);
        s.inputs.assign(inputs.begin(), inputs.end());
        s.reductions = std::move(reductions);
        for (const auto& r : rows) s.statements.push_back(Statement{s.output, r.stratum, r.component, Region{}, p.constant(0)});
        p.add_step(std::move(s));
    }
    p.set_fill(yf, rows);
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
    std::shared_ptr<GeneratedJacobian> J(new GeneratedJacobian());
    if (kernels) {
        J->cp_ = compile(std::move(p), comm);
        if (!J->cp_->fill_kernel) {
            why = J->cp_->message;
            return nullptr;
        }
    } else {
        add_entry_steps(p);
        p.compact(); // the partial derivatives leave most of the nodes unused
        J->host_ = std::make_shared<const Program>(std::move(p));
    }
    const Program& fill = kernels ? J->cp_->program : *J->host_;
    J->comm_ = comm;
    J->nrows_ = owned_size(ydm);
    J->ncols_ = owned_size(xdm);
    for (std::size_t f = 0; f < fill.fields().size(); ++f) {
        const Field& fd = fill.fields()[f];
        if (fd.role == Role::Argument) J->args_.emplace_back(static_cast<int>(f), fd.argument);
    }
    // The pattern: rows and columns as global indices, in the order the kernel writes the values.
    const stag::detail::GlobalIndex gy(ydm), gx(xdm);
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(xdm, &N[0], &N[1], &N[2]));
    const auto per = periodic_axes(xdm);
    long count = 0;
    for (const auto& r : fill.fill()) {
        J->base_.push_back(count);
        const auto b = stag::detail::owned_cells(ydm, r.stratum);
        for (int k = b.lo[2]; k < b.hi[2]; ++k)
            for (int j = b.lo[1]; j < b.hi[1]; ++j)
                for (int i = b.lo[0]; i < b.hi[0]; ++i) {
                    const PetscInt row = gy(r.stratum, i, j, k, r.component);
                    for (const auto& t : r.terms) {
                        int q[3] = {i + t.column.offset[0], j + t.column.offset[1], k + t.column.offset[2]};
                        bool inside = true;
                        for (int a = 0; a < dim; ++a) {
                            const auto ua = static_cast<std::size_t>(a);
                            const int n = static_cast<int>(N[a]);
                            if (per[ua]) {
                                q[a] = ((q[a] % n) + n) % n;
                            } else {
                                const int top = n - (((t.column.stratum >> a) & 1u) ? 1 : 0);
                                inside = inside && q[a] >= 0 && q[a] <= top;
                            }
                        }
                        J->rows_.push_back(row);
                        J->cols_.push_back(inside ? gx(t.column.stratum, q[0], q[1], q[2], t.column.component) : -1);
                        ++count;
                    }
                }
    }
    if (kernels) J->cp_->release_expressions();
    return J;
}

Kokkos::View<PetscScalar*, Kokkos::HostSpace> GeneratedJacobian::host_values(const std::vector<const Form*>& x) const
{
    std::vector<Form> y;
    std::vector<Form*> out;
    y.reserve(host_->outputs().size());
    for (int f : host_->outputs()) y.emplace_back(host_->field(f).space);
    for (auto& f : y) out.push_back(&f);
    evaluate(*host_, x, out);
    Kokkos::View<PetscScalar*, Kokkos::HostSpace> v("declib::fill", rows_.size());
    std::vector<const PetscScalar*> a(y.size());
    PetscInt first = 0;
    for (std::size_t q = 0; q < y.size(); ++q) {
        DECLIB_PETSC(VecGetOwnershipRange(y[q].global_vec(), &first, nullptr));
        DECLIB_PETSC(VecGetArrayRead(y[q].global_vec(), &a[q]));
    }
    // The entries of a point follow one another, the rows one block each.
    const auto& rows = host_->fill();
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto n = rows[r].terms.size();
        const auto end = r + 1 < rows.size() ? static_cast<std::size_t>(base_[r + 1]) : rows_.size();
        for (auto e = static_cast<std::size_t>(base_[r]); e < end; e += n)
            for (std::size_t q = 0; q < n; ++q) v(e + q) = a[q][rows_[e + q] - first];
    }
    for (std::size_t q = 0; q < y.size(); ++q) DECLIB_PETSC(VecRestoreArrayRead(y[q].global_vec(), &a[q]));
    return v;
}

Kokkos::View<PetscScalar*, Kokkos::HostSpace> GeneratedJacobian::values(const std::vector<const Form*>& x) const
{
    if (host_) return host_values(x);
    std::vector<std::pair<int, const Form*>> inputs;
    for (const auto& [f, a] : args_) inputs.emplace_back(f, x.at(static_cast<std::size_t>(a)));
    for (std::size_t f = 0; f < cp_->program.fields().size(); ++f) {
        const Field& fd = cp_->program.fields()[f];
        if (fd.role == Role::Parameter && fd.form) inputs.emplace_back(static_cast<int>(f), fd.form);
    }
    Kokkos::View<PetscScalar*> v("declib::fill", rows_.size());
    cp_->run_fill(inputs, v.data(), base_);
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
}

Mat GeneratedJacobian::assemble(const std::vector<const Form*>& x, MatType type, bool transpose) const
{
    const auto hv = values(x);
    // MatSetPreallocationCOO may change the indices it is given.
    std::vector<PetscInt> ri = transpose ? cols_ : rows_, ci = transpose ? rows_ : cols_;
    Mat A;
    DECLIB_PETSC(MatCreate(comm_, &A));
    DECLIB_PETSC(
        MatSetSizes(A, transpose ? ncols_ : nrows_, transpose ? nrows_ : ncols_, PETSC_DETERMINE, PETSC_DETERMINE));
    DECLIB_PETSC(MatSetType(A, type));
    DECLIB_PETSC(MatSetPreallocationCOO(A, static_cast<PetscCount>(ri.size()), ri.data(), ci.data()));
    DECLIB_PETSC(MatSetValuesCOO(A, hv.data(), INSERT_VALUES));
    if (!transpose) {
        compose_number(A, tag_name, serial_);
        compose_number(A, state_name, nonzero_state(A));
    }
    ++(cp_ ? generated : evaluated);
    return A;
}

bool GeneratedJacobian::refill(const std::vector<const Form*>& x, Mat A) const
{
    // Every rank holds the same tag and nonzero state (summed over the ranks
    // at assembly): the matrix came from one collective assemble(), so the
    // ranks agree on the branch.
    if (composed_number(A, tag_name) != serial_ || composed_number(A, state_name) != nonzero_state(A)) return false;
    const auto hv = values(x);
    DECLIB_PETSC(MatSetValuesCOO(A, hv.data(), INSERT_VALUES));
    ++(cp_ ? generated : evaluated);
    return true;
}

} // namespace declib::ir
