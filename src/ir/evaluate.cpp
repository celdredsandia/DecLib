#include "ir/evaluate.hpp"

#include <limits>

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <set>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/stag/detail/layout.hpp"
#include "stag/boundary.hpp"
#include "detail/petsc.hpp"
#include "forms/boundary_grid.hpp"
#include "forms/boundary_writer.hpp"
#include "ir/group.hpp"
#include "ir/host_calls.hpp"
#include "operators/composed_impl.hpp"
#include "operators/pointwise_functions.hpp"

namespace declib::ir {

namespace {

namespace pf = detail::pointwise_functions;

// Read access to the ghosted local values of a field.
struct Reader {
    Vec vec = nullptr;    // the local vector read
    bool restore = false; // vec is a DMGetLocalVector of dm, restored at the end
    DM dm = nullptr;
    const PetscScalar* a = nullptr;
    stag::detail::LocalLayout layout;
    stag::detail::Slots slots{};

    void open(DM d, Vec v, int dim)
    {
        dm = d;
        vec = v;
        layout = stag::detail::local_layout(dm);
        slots = stag::detail::slots_of(dm, dim);
        DECLIB_PETSC(VecGetArrayRead(vec, &a));
    }
    void close()
    {
        if (!a) return;
        DECLIB_PETSC(VecRestoreArrayRead(vec, &a));
        a = nullptr;
        if (restore) DECLIB_PETSC(DMRestoreLocalVector(dm, &vec));
        restore = false;
    }
};

// Opens the values of the form x of field f: those of a form on the boundary spread over the grid (on_boundary()).
void open_form(Reader& r, const Field& f, const Form& x, int dim)
{
    if (!on_boundary(f)) {
        r.open(f.dm, x.local_vec(), dim);
        return;
    }
    r.close();
    Vec v;
    DECLIB_PETSC(DMGetLocalVector(f.dm, &v));
    DECLIB_PETSC(VecSet(v, 0));
    detail::spread_boundary(*f.space, x.global_vec(), v);
    r.restore = true;
    r.open(f.dm, v, dim);
}

// The owned values of the ghosted local vector `v` of field f into the form y.
void store_form(const Field& f, Vec v, Form& y)
{
    if (!on_boundary(f)) {
        DECLIB_PETSC(DMLocalToGlobal(f.dm, v, INSERT_VALUES, y.global_vec()));
        return;
    }
    Vec g;
    DECLIB_PETSC(DMGetGlobalVector(f.dm, &g));
    DECLIB_PETSC(DMLocalToGlobal(f.dm, v, INSERT_VALUES, g));
    detail::gather_boundary(*f.space, g, y.global_vec());
    DECLIB_PETSC(DMRestoreGlobalVector(f.dm, &g));
}

void copy_output(const Form& src, Form& dst)
{
    if (&src == &dst) return;
    DECLIB_PETSC(VecCopy(src.global_vec(), dst.global_vec()));
    dst.clear_data();
    if (src.has_data()) dst.add_data(1, src);
}

} // namespace

void evaluate(const Program& p, const std::vector<const Form*>& args, const std::vector<Form*>& outputs)
{
    const int dim = p.dimension();
    const auto& fields = p.fields();
    if (outputs.size() != p.outputs().size()) throw Error("ir::evaluate: one output form per output expected");
    std::vector<const Form*> form(fields.size(), nullptr);
    std::vector<std::unique_ptr<Form>> own(fields.size());
    std::vector<Reader> readers(fields.size()), ext_readers(fields.size());
    for (std::size_t f = 0; f < fields.size(); ++f) {
        const Field& fd = fields[f];
        switch (fd.role) {
        case Role::Argument:
            if (fd.argument < 0 || static_cast<std::size_t>(fd.argument) >= args.size() ||
                !args[static_cast<std::size_t>(fd.argument)])
                throw Error("ir::evaluate: argument " + std::to_string(fd.argument) + " missing");
            form[f] = args[static_cast<std::size_t>(fd.argument)];
            if (!form[f]->space().same_type_as(*fd.space)) throw TypeError("ir::evaluate: argument of the wrong type");
            break;
        case Role::Parameter:
            form[f] = fd.form;
            if (fd.node == -1) {
                // A form a lowering holds: read by its steps without being an input.
                open_form(readers[f], fd, *fd.form, dim);
                Vec ev = fd.form->exterior_vec();
                if (!ev) {
                    DECLIB_PETSC(DMGetLocalVector(fd.dm, &ev));
                    DECLIB_PETSC(VecSet(ev, 0));
                    ext_readers[f].restore = true;
                }
                ext_readers[f].open(fd.dm, ev, dim);
            }
            break;
        case Role::Value:
            own[f] = std::make_unique<Form>(fd.space->zeros());
            form[f] = own[f].get();
            break;
        case Role::Coefficient: {
            Reader& r = readers[f];
            Vec v = fd.vec;
            if (!fd.local) {
                DECLIB_PETSC(DMGetLocalVector(fd.dm, &v));
                DECLIB_PETSC(VecSet(v, 0));
                DECLIB_PETSC(DMGlobalToLocal(fd.dm, fd.vec, INSERT_VALUES, v));
                r.restore = true;
            }
            r.open(fd.dm, v, dim);
            break;
        }
        }
    }
    const auto& nodes = p.nodes();
    const auto& accesses = p.accesses();
    // Values are computed for up to `row` points along the first axis at once.
    constexpr int row = 8;
    using Mask = std::uint8_t; // which of them
    // Twice where some values are read below a guard_clamped: those differ from the others beyond the ghost layers.
    const bool clamps = std::any_of(p.guards().begin(), p.guards().end(),
                                    [](const GuardSpec& g) { return (g.axes & guard_clamped) != 0; });
    // What is known of a node: its values at the current points, `points` counting these. Nodes get one when they are
    // first evaluated, and it stays where it is: expressions have millions of nodes, many of them behind guards
    // that fail on this rank or only on one side of a clamped guard.
    struct Known {
        std::array<Scalar, row> value{};
        long stamp = -1;
        Mask have = 0;
    };
    constexpr std::size_t chunk = 1024;
    std::vector<std::unique_ptr<std::array<Known, chunk>>> known;
    std::vector<int> known_at(nodes.size() * (clamps ? 2 : 1), -1);
    std::size_t nknown = 0;
    long points = 0;
    const HostCalls calls(p);
    std::map<std::size_t, std::vector<Scalar>> call_values;
    // The run-time scalars, those of reductions written as their steps compute them.
    std::vector<Scalar> scalars = p.scalars();
    // The exterior flags of the forms the lowerings hold (those of the inputs below).
    for (const auto& [i, f] : p.exterior_flags()) {
        const Field& fd = fields[static_cast<std::size_t>(f)];
        if (fd.role == Role::Parameter && fd.node == -1 && fd.form)
            scalars[static_cast<std::size_t>(i)] = fd.form->has_exterior_values() ? Scalar(1) : Scalar(0);
    }
    // Steps that only write their outputs' owned values, from values that are there before all of them (the entries
    // of a matrix: a step each, a thousand and more of them), are computed point by point together: what their
    // expressions share is most of the work.
    const auto& steps = p.steps();
    const auto plain = [&](const Step& s) {
        const Field& out = fields[static_cast<std::size_t>(s.output)];
        return s.lowered && !s.stored && s.reductions.empty() && !out.written_outside && !out.written_exterior &&
               std::all_of(s.statements.begin(), s.statements.end(),
                           [](const Statement& st) { return st.region.kind == Region::Kind::Owned; });
    };
    std::size_t next = 0;
    for (std::size_t first = 0; first < steps.size(); first = next) {
        const Step& s = steps[first];
        next = first + 1;
        // The ghosted values of the inputs (with their data outside the domain).
        std::set<int> distinct(s.inputs.begin(), s.inputs.end());
        if (plain(s)) {
            std::set<int> written{s.output};
            for (; next < steps.size() && plain(steps[next]); ++next) {
                const Step& t = steps[next];
                if (std::any_of(t.inputs.begin(), t.inputs.end(), [&](int f) { return written.count(f) > 0; })) break;
                written.insert(t.output);
                distinct.insert(t.inputs.begin(), t.inputs.end());
            }
        }
        std::vector<const Form*> in;
        for (int f : s.inputs) in.push_back(form[static_cast<std::size_t>(f)]);
        Form& y = *own[static_cast<std::size_t>(s.output)];
        if (!s.lowered) {
            detail::apply_node(*s.source, in, y);
            continue;
        }
        // The exterior flags of the inputs (Program::exterior_flag()).
        for (const auto& [i, f] : p.exterior_flags())
            if (distinct.count(f))
                scalars[static_cast<std::size_t>(i)] =
                    form[static_cast<std::size_t>(f)]->has_exterior_values() ? Scalar(1) : Scalar(0);
        for (int f : distinct) {
            if (!is_stag(fields[static_cast<std::size_t>(f)].dm)) continue; // a GlobalSpace (read by Component)
            const Form* x = form[static_cast<std::size_t>(f)];
            open_form(readers[static_cast<std::size_t>(f)], fields[static_cast<std::size_t>(f)], *x, dim);
            // The exterior values (zero if the form has none).
            Reader& er = ext_readers[static_cast<std::size_t>(f)];
            DM fdm = fields[static_cast<std::size_t>(f)].dm;
            Vec ev = x->exterior_vec();
            if (!ev) {
                DECLIB_PETSC(DMGetLocalVector(fdm, &ev));
                DECLIB_PETSC(VecSet(ev, 0));
                er.restore = true;
            }
            er.open(fdm, ev, dim);
        }
        const Field& out = fields[static_cast<std::size_t>(s.output)];
        Vec yl;
        DECLIB_PETSC(DMGetLocalVector(out.dm, &yl));
        DECLIB_PETSC(VecSet(yl, 0));
        PetscScalar* ya;
        DECLIB_PETSC(VecGetArray(yl, &ya));
        // The exterior values the statements on Region::Kind::Exterior write.
        Vec ye;
        DECLIB_PETSC(DMGetLocalVector(out.dm, &ye));
        DECLIB_PETSC(VecSet(ye, 0));
        PetscScalar* yea;
        DECLIB_PETSC(VecGetArray(ye, &yea));
        const auto yl_layout = stag::detail::local_layout(out.dm);
        const auto yslots = stag::detail::slots_of(out.dm, dim);
        // Global sizes and periodic axes of the fields the guards name.
        std::vector<std::array<PetscInt, 3>> gsize(fields.size(), {0, 0, 0});
        std::vector<std::array<bool, 3>> gper(fields.size(), {true, true, true});
        std::vector<stag::detail::LocalLayout> glayout(fields.size());
        std::vector<stag::detail::Box> gowned; // of each guard
        for (const auto& g : p.guards()) {
            const auto f = static_cast<std::size_t>(g.field);
            DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
            DECLIB_PETSC(DMStagGetGlobalSizes(fields[f].dm, &gsize[f][0], &gsize[f][1], &gsize[f][2]));
            DECLIB_PETSC(DMStagGetBoundaryTypes(fields[f].dm, &bt[0], &bt[1], &bt[2]));
            for (std::size_t a = 0; a < 3; ++a) gper[f][a] = bt[a] == DM_BOUNDARY_PERIODIC;
            glayout[f] = stag::detail::local_layout(fields[f].dm);
            gowned.push_back(stag::detail::owned_cells(fields[f].dm, g.stratum));
        }
        // The cells outside the domain that statements on Region::Kind::Outside write.
        std::vector<PetscInt> outside_cells;
        std::array<PetscInt, 3> osize{1, 1, 1};
        std::array<bool, 3> oper{true, true, true};
        {
            DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
            DECLIB_PETSC(DMStagGetGlobalSizes(out.dm, &osize[0], &osize[1], &osize[2]));
            DECLIB_PETSC(DMStagGetBoundaryTypes(out.dm, &bt[0], &bt[1], &bt[2]));
            for (std::size_t a = 0; a < 3; ++a) oper[a] = bt[a] == DM_BOUNDARY_PERIODIC;
        }
        // The values of expression r at the points (i + q, j, k) with bit q of `need` set, computed on demand: a
        // guarded expression is not evaluated where its guard fails (it may read beyond the ghost layers there).
        int i = 0, j = 0, k = 0;
        std::vector<int> access_slots(accesses.size(), -1); // the reads' slots in their cells, once found
        bool clamp = false; // below a guard_clamped
        const auto eval = [&](const auto& self, Ref r, Mask need) -> const Scalar* {
            const std::size_t base = clamp ? nodes.size() : 0;
            const auto ur = base + static_cast<std::size_t>(r);
            if (known_at[ur] < 0) {
                if (nknown == known.size() * chunk) known.push_back(std::make_unique<std::array<Known, chunk>>());
                known_at[ur] = static_cast<int>(nknown++);
            }
            const auto slot_at = static_cast<std::size_t>(known_at[ur]);
            Known& kn = (*known[slot_at / chunk])[slot_at % chunk];
            Scalar* const v = kn.value.data();
            if (kn.stamp != points) {
                kn.stamp = points;
                kn.have = 0;
            }
            if (!(need & ~kn.have)) return v;
            kn.have |= need;
            const Node& n = nodes[static_cast<std::size_t>(r)];
            const auto each = [&](auto&& f) { // at the points needed
                for (int q = 0; q < row; ++q)
                    if ((need >> q) & 1u) f(q);
            };
            // Arithmetic at all points (where a value is not known, it does not matter).
            const auto unary = [&](auto&& f) {
                const Scalar* a = self(self, n.a, need);
                for (int q = 0; q < row; ++q) v[q] = f(a[q]);
            };
            const auto binary = [&](auto&& f) {
                const Scalar* a = self(self, n.a, need);
                const Scalar* b = self(self, n.b, need);
                for (int q = 0; q < row; ++q) v[q] = f(a[q], b[q]);
            };
            switch (n.op) {
            case Op::Constant: std::fill_n(v, row, n.value); break;
            case Op::Scalar: std::fill_n(v, row, scalars[static_cast<std::size_t>(n.index)]); break;
            case Op::Read: {
                const Access& acc = accesses[static_cast<std::size_t>(n.index)];
                const Reader& rd = (acc.exterior ? ext_readers : readers)[static_cast<std::size_t>(acc.field)];
                if (!rd.a) throw Error("ir::evaluate: step " + s.name + " reads a field it does not take");
                const auto& l = rd.layout;
                int& slot = access_slots[static_cast<std::size_t>(n.index)];
                if (slot < 0) slot = rd.slots.s[stag::detail::stratum_index(acc.stratum, dim)][acc.component];
                if (!clamp) { // the whole row at once where all of it is stored
                    const int pi = i + acc.offset[0], pj = j + acc.offset[1], pk = k + acc.offset[2];
                    if (pi >= l.g0[0] && pi + row <= l.g0[0] + l.gn[0] && pj >= l.g0[1] && pj < l.g0[1] + l.gn[1] &&
                        pk >= l.g0[2] && pk < l.g0[2] + l.gn[2]) {
                        const PetscInt at = l.index(pi, pj, pk, slot), next = l.index(pi + 1, pj, pk, slot) - at;
                        for (int q = 0; q < row; ++q) v[q] = rd.a[at + q * next];
                        break;
                    }
                }
                each([&](int q) {
                    int pi = i + q + acc.offset[0], pj = j + acc.offset[1], pk = k + acc.offset[2];
                    if (clamp) {
                        const auto into = [&](int x, std::size_t a) {
                            return std::min(std::max(x, static_cast<int>(l.g0[a])), static_cast<int>(l.g0[a] + l.gn[a]) - 1);
                        };
                        pi = into(pi, 0);
                        pj = into(pj, 1);
                        pk = into(pk, 2);
                    }
                    if (pi < l.g0[0] || pi >= l.g0[0] + l.gn[0] || pj < l.g0[1] || pj >= l.g0[1] + l.gn[1] ||
                        pk < l.g0[2] || pk >= l.g0[2] + l.gn[2])
                        throw Error("ir::evaluate: step " + s.name + " reads beyond the ghost layers of " +
                                    fields[static_cast<std::size_t>(acc.field)].name + " (" + stratum_name(acc.stratum) +
                                    " at (" + std::to_string(i + q) + ", " + std::to_string(j) + ", " + std::to_string(k) +
                                    ") + (" + std::to_string(acc.offset[0]) + ", " + std::to_string(acc.offset[1]) + ", " +
                                    std::to_string(acc.offset[2]) + "))");
                    v[q] = rd.a[l.index(pi, pj, pk, slot)];
                });
                break;
            }
            case Op::Negate: unary([](Scalar a) { return -a; }); break;
            case Op::Add: binary([](Scalar a, Scalar b) { return a + b; }); break;
            case Op::Subtract: binary([](Scalar a, Scalar b) { return a - b; }); break;
            case Op::Multiply: binary([](Scalar a, Scalar b) { return a * b; }); break;
            case Op::Divide: binary([](Scalar a, Scalar b) { return a / b; }); break;
            case Op::Function: {
                const Scalar* a = self(self, n.a, need);
                each([&](int q) {
                    Scalar f, df;
                    pf::unary_eval(n.index, a[q], f, df);
                    v[q] = f;
                });
                break;
            }
            case Op::Power: {
                const Scalar* a = self(self, n.a, need);
                each([&](int q) { v[q] = pf::PowF{n.value}(a[q]); });
                break;
            }
            case Op::Binary: {
                const Scalar* a = self(self, n.a, need);
                const Scalar* b = self(self, n.b, need);
                each([&](int q) {
                    Scalar g, ga, gb;
                    pf::binary_eval(n.index, a[q], b[q], g, ga, gb);
                    v[q] = g;
                });
                break;
            }
            case Op::Guard: {
                const GuardSpec& g = p.guards()[static_cast<std::size_t>(n.index)];
                if (g.axes & guard_clamped) {
                    const bool before = clamp;
                    clamp = true;
                    const Scalar* a = self(self, n.a, need);
                    clamp = before;
                    std::copy_n(a, row, v);
                    break;
                }
                const auto f = static_cast<std::size_t>(g.field);
                const auto& gl = glayout[f];
                const auto& owned = gowned[static_cast<std::size_t>(n.index)];
                const auto passes = [&](const std::array<int, 3>& at) {
                    bool in = true;
                    if (g.axes & guard_outside) {
                        // Beyond a wall (guard_outside), next to the rank's own cells (guard_owned).
                        bool out = false;
                        for (int ax = 0; ax < dim; ++ax) {
                            const auto ua = static_cast<std::size_t>(ax);
                            const int top = static_cast<int>(gsize[f][ua]) - (((g.stratum >> ax) & 1u) ? 1 : 0);
                            const int c = gper[f][ua] ? at[ua] : std::min(std::max(at[ua], 0), top);
                            out = out || c != at[ua];
                            if (g.axes & guard_owned)
                                in = in && c >= owned.lo[ax] && c < owned.hi[ax] &&
                                     at[ua] >= static_cast<int>(gl.g0[ax]) &&
                                     at[ua] < static_cast<int>(gl.g0[ax] + gl.gn[ax]);
                        }
                        return in && out;
                    }
                    if (g.axes & guard_owned) {
                        // Owned by the rank (guard_owned).
                        for (int ax = 0; ax < dim; ++ax) {
                            const auto ua = static_cast<std::size_t>(ax);
                            in = in && at[ua] >= owned.lo[ax] && at[ua] < owned.hi[ax];
                        }
                        return in;
                    }
                    for (int ax = 0; ax < dim; ++ax) {
                        const auto ua = static_cast<std::size_t>(ax);
                        if (gper[f][ua] || !((g.axes >> ax) & 1u)) continue;
                        const int top = static_cast<int>(gsize[f][ua]) - (((g.stratum >> ax) & 1u) ? 1 : 0);
                        in = in && at[ua] >= 0 && at[ua] <= top;
                    }
                    if (g.axes & guard_ghosted) // In the rank's ghosted box (guard_ghosted).
                        for (int ax = 0; ax < dim; ++ax) {
                            const auto ua = static_cast<std::size_t>(ax);
                            in = in && at[ua] >= static_cast<int>(gl.g0[ax]) &&
                                 at[ua] < static_cast<int>(gl.g0[ax] + gl.gn[ax]);
                        }
                    return in;
                };
                Mask in = 0;
                each([&](int q) {
                    if (passes({i + q + g.offset[0], j + g.offset[1], k + g.offset[2]}))
                        in |= static_cast<Mask>(1u << q);
                });
                const Scalar* a = in ? self(self, n.a, in) : nullptr;
                each([&](int q) { v[q] = (in >> q) & 1u ? a[q] : Scalar(0); });
                break;
            }
            case Op::StopGradient: unary([](Scalar a) { return a; }); break;
            case Op::Select: {
                const Scalar* c = self(self, static_cast<Ref>(n.index), need);
                Mask first = 0;
                each([&](int q) {
                    if (PetscRealPart(c[q]) >= 0) first |= static_cast<Mask>(1u << q);
                });
                const Mask second = need & static_cast<Mask>(~first);
                const Scalar* a = first ? self(self, n.a, first) : nullptr;
                const Scalar* b = second ? self(self, n.b, second) : nullptr;
                each([&](int q) { v[q] = (first >> q) & 1u ? a[q] : b[q]; });
                break;
            }
            case Op::Table: {
                const TableAccess& ta = p.table_accesses()[static_cast<std::size_t>(n.index)];
                const Table& t = p.tables()[static_cast<std::size_t>(ta.table)];
                each([&](int q) {
                    const int at[3] = {i + q, j, k};
                    v[q] = table_value(t, ta.slot, at[t.axis] + ta.shift);
                });
                break;
            }
            case Op::Pack: break; // not a scalar: its Dot nodes read the values
            case Op::Dot: {
                const DotRow& dr = p.dots()[static_cast<std::size_t>(n.index)];
                const Table& t = p.tables()[static_cast<std::size_t>(dr.table)];
                const Node& list = nodes[static_cast<std::size_t>(n.a)];
                const Scalar* m = t.values.data() + static_cast<std::size_t>(dr.row) * static_cast<std::size_t>(t.width);
                std::array<Scalar, row> sum{};
                for (int e = 0; e < list.count; ++e) {
                    if (m[e] == Scalar(0)) continue;
                    const Scalar* x = self(self, list.list[e], need);
                    for (std::size_t q = 0; q < row; ++q) sum[q] += m[e] * x[q];
                }
                std::copy_n(sum.data(), row, v);
                break;
            }
            case Op::Call: {
                // Not a scalar: the values its Entry nodes read.
                const CallSpec& c = p.calls()[static_cast<std::size_t>(n.index)];
                const Node& list = nodes[static_cast<std::size_t>(n.a)];
                std::vector<const Scalar*> args_at;
                for (int e = 0; e < list.count; ++e) args_at.push_back(self(self, list.list[e], need));
                auto& y = call_values[ur];
                const auto size = static_cast<std::size_t>(
                    call_shape(*p.functions()[static_cast<std::size_t>(c.function)], c.mode).values);
                y.resize(size * row);
                std::vector<Scalar> x(args_at.size());
                each([&](int q) {
                    for (std::size_t e = 0; e < x.size(); ++e) x[e] = args_at[e][q];
                    calls.call(c.function, c.mode, x.data(), y.data() + static_cast<std::size_t>(q) * size);
                });
                break;
            }
            case Op::Entry: {
                self(self, n.a, need);
                const auto& y = call_values.at(base + static_cast<std::size_t>(n.a));
                each([&](int q) {
                    v[q] = y[static_cast<std::size_t>(q) * (y.size() / row) + static_cast<std::size_t>(n.index)];
                });
                break;
            }
            }
            return v;
        };
        // An expression to evaluate at the points of a box (where wanted() holds, if set): store(ii, jj, kk, value).
        struct Item {
            Ref root;
            stag::detail::Box box;
            std::function<void(int, int, int, Scalar)> store;
            std::function<bool(int, int, int)> wanted = nullptr;
        };
        // All items at a point together: what their expressions share is computed once.
        const auto compute = [&](const std::vector<Item>& items) {
            if (items.empty()) return;
            stag::detail::Box all = items.front().box;
            for (const auto& it : items)
                for (int a = 0; a < 3; ++a) {
                    all.lo[a] = std::min(all.lo[a], it.box.lo[a]);
                    all.hi[a] = std::max(all.hi[a], it.box.hi[a]);
                }
            for (k = all.lo[2]; k < all.hi[2]; ++k)
                for (j = all.lo[1]; j < all.hi[1]; ++j)
                    for (i = all.lo[0]; i < all.hi[0]; i += row) {
                        ++points;
                        for (const auto& it : items) {
                            if (k < it.box.lo[2] || k >= it.box.hi[2] || j < it.box.lo[1] || j >= it.box.hi[1]) continue;
                            Mask need = 0;
                            for (int q = 0; q < row; ++q)
                                if (i + q >= it.box.lo[0] && i + q < it.box.hi[0] && (!it.wanted || it.wanted(i + q, j, k)))
                                    need |= static_cast<Mask>(1u << q);
                            if (!need) continue;
                            const Scalar* v = eval(eval, it.root, need);
                            for (int q = 0; q < row; ++q)
                                if ((need >> q) & 1u) it.store(i + q, j, k, v[q]);
                        }
                    }
        };
        // The reductions, before the statements (and those that read stored temporaries after these).
        const auto reduce = [&](std::size_t from, std::size_t to) {
            for (std::size_t ri = from; ri < to; ++ri) {
                const Reduction& r = s.reductions[ri];
                Scalar acc = r.op == Reduce::Max   ? -std::numeric_limits<Scalar>::infinity()
                             : r.op == Reduce::Min ? std::numeric_limits<Scalar>::infinity()
                                                   : Scalar(0);
                if (r.op == Reduce::Component) {
                    const PetscScalar* a = nullptr;
                    Vec l = form[static_cast<std::size_t>(r.field)]->local_vec();
                    DECLIB_PETSC(VecGetArrayRead(l, &a));
                    acc = a[r.index];
                    DECLIB_PETSC(VecRestoreArrayRead(l, &a));
                    scalars[static_cast<std::size_t>(r.scalar)] = acc;
                    continue;
                }
                for (std::size_t q = 0; q < r.terms.size(); ++q) {
                    const Statement& t = r.terms[q];
                    const stag::detail::Box box =
                        stag::detail::owned_cells(fields[static_cast<std::size_t>(t.field)].dm, t.stratum);
                    compute({{term_value(s, r, q), box, [&](int, int, int, Scalar v) {
                                  acc = r.op == Reduce::Sum ? acc + v : r.op == Reduce::Max ? std::max(acc, v) : std::min(acc, v);
                              }}});
                }
                MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(out.dm));
                MPI_Op op = r.op == Reduce::Sum ? MPI_SUM : r.op == Reduce::Max ? MPI_MAX : MPI_MIN;
                MPI_Allreduce(MPI_IN_PLACE, &acc, 1, MPIU_SCALAR, op, comm);
                scalars[static_cast<std::size_t>(r.scalar)] = acc;
            }
        };
        reduce(0, reductions_first(s));
        // Stored temporaries (Step::stored): computed at their owned points
        // first, their ghost layers exchanged, and read by the statements'
        // values in terms of them.
        std::map<int, std::unique_ptr<Form>> stored;
        if (s.stored)
            for (const auto& pass : p.passes_of(static_cast<int>(first))) {
                std::map<int, std::pair<Vec, PetscScalar*>> local; // of the fields of the pass
                std::vector<Item> items;
                for (const auto& t : pass.statements) {
                    DM tdm = fields[static_cast<std::size_t>(t.field)].dm;
                    auto& [tl, ta] = local[t.field];
                    if (!tl) {
                        DECLIB_PETSC(DMGetLocalVector(tdm, &tl));
                        DECLIB_PETSC(VecSet(tl, 0));
                        DECLIB_PETSC(VecGetArray(tl, &ta));
                    }
                    const int slot =
                        stag::detail::slots_of(tdm, dim).s[stag::detail::stratum_index(t.stratum, dim)][t.component];
                    items.push_back({t.value, stag::detail::owned_cells(tdm, t.stratum),
                                     [ta = ta, slot, l = stag::detail::local_layout(tdm)](int ii, int jj, int kk, Scalar v) {
                                         ta[l.index(ii, jj, kk, slot)] = v;
                                     }});
                }
                compute(items);
                for (auto& [f, vecs] : local) {
                    auto& [tl, ta] = vecs;
                    DM tdm = fields[static_cast<std::size_t>(f)].dm;
                    stored[f] = std::make_unique<Form>(fields[static_cast<std::size_t>(f)].space);
                    DECLIB_PETSC(VecRestoreArray(tl, &ta));
                    store_form(fields[static_cast<std::size_t>(f)], tl, *stored[f]);
                    DECLIB_PETSC(DMRestoreLocalVector(tdm, &tl));
                    open_form(readers[static_cast<std::size_t>(f)], fields[static_cast<std::size_t>(f)], *stored[f], dim);
                }
            }
        reduce(reductions_first(s), s.reductions.size());
        std::vector<Item> items;
        for (std::size_t sk = 0; sk < s.statements.size(); ++sk) {
            const Statement& st = s.statements[sk];
            const Ref root = s.stored && sk < s.local_values.size() &&
                                     s.local_values[sk] >= 0
                                 ? s.local_values[sk]
                                 : st.value;
            const int yslot = yslots.s[stag::detail::stratum_index(st.stratum, dim)][st.component];
            const bool ext_bd = st.region.kind == Region::Kind::ExteriorBoundary;
            const bool outside = st.region.kind == Region::Kind::Outside;
            const bool exterior = st.region.kind == Region::Kind::Exterior || ext_bd;
            stag::detail::Box box =
                outside ? outside_box(out) : stag::detail::owned_cells(out.dm, st.stratum);
            if (exterior)
                for (int a = 0; a < 3; ++a) {
                    box.lo[a] = static_cast<int>(yl_layout.g0[a]);
                    box.hi[a] = static_cast<int>(yl_layout.g0[a] + yl_layout.gn[a]);
                }
            Item item{root, box, [&, yslot, exterior, outside](int ii, int jj, int kk, Scalar v) {
                          const PetscInt at = yl_layout.index(ii, jj, kk, yslot);
                          (exterior ? yea : ya)[at] = v;
                          if (outside) outside_cells.push_back(at);
                      }};
            if (outside)
                item.wanted = [&](int ii, int jj, int kk) {
                    const std::array<int, 3> at{ii, jj, kk};
                    if (!outside_domain(dim, osize, oper, st.stratum, at)) return false;
                    if (!out.outside_faces) return true;
                    // Beyond one wall only: the statements may read past the ghost layers from the corner cells.
                    int walls = 0;
                    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
                        walls += !oper[a] && (at[a] < 0 || at[a] > osize[a] - (((st.stratum >> a) & 1u) ? 1 : 0));
                    return walls == 1;
                };
            else if (ext_bd)
                item.wanted = [&](int ii, int jj, int kk) {
                    return at_boundary(dim, osize, oper, st.stratum, {ii, jj, kk});
                };
            items.push_back(std::move(item));
        }
        // The other steps computed with this one.
        std::vector<std::pair<Vec, PetscScalar*>> others(next - first - 1);
        for (std::size_t o = 0; o < others.size(); ++o) {
            const Step& t = steps[first + 1 + o];
            DM tdm = fields[static_cast<std::size_t>(t.output)].dm;
            auto& [tl, ta] = others[o];
            DECLIB_PETSC(DMGetLocalVector(tdm, &tl));
            DECLIB_PETSC(VecSet(tl, 0));
            DECLIB_PETSC(VecGetArray(tl, &ta));
            const auto tslots = stag::detail::slots_of(tdm, dim);
            const auto layout = stag::detail::local_layout(tdm);
            for (const auto& st : t.statements)
                items.push_back({st.value, stag::detail::owned_cells(tdm, st.stratum),
                                 [ta = ta, layout, slot = tslots.s[stag::detail::stratum_index(st.stratum, dim)][st.component]](
                                     int ii, int jj, int kk, Scalar v) { ta[layout.index(ii, jj, kk, slot)] = v; }});
        }
        compute(items);
        for (std::size_t o = 0; o < others.size(); ++o) {
            const auto f = static_cast<std::size_t>(steps[first + 1 + o].output);
            auto& [tl, ta] = others[o];
            DECLIB_PETSC(VecRestoreArray(tl, &ta));
            store_form(fields[f], tl, *own[f]);
            DECLIB_PETSC(DMRestoreLocalVector(fields[f].dm, &tl));
        }
        DECLIB_PETSC(VecRestoreArray(yl, &ya));
        store_form(out, yl, y);
        if (out.written_outside) {
            // The data part: the cells outside the domain of y's local vector.
            y.clear_data();
            Vec l = y.local_vec();
            PetscScalar* la;
            const PetscScalar* src;
            DECLIB_PETSC(VecGetArrayRead(yl, &src));
            DECLIB_PETSC(VecGetArray(l, &la));
            for (PetscInt at : outside_cells) la[at] = src[at];
            DECLIB_PETSC(VecRestoreArray(l, &la));
            DECLIB_PETSC(VecRestoreArrayRead(yl, &src));
            // Gathered over the owned forward points: the copies summed (DataWrite::fold).
            if (out.outside_fold) stag::detail::fold_outside(out.dm, l);
            finish_data_part(out, y, [&](int f) { return form[static_cast<std::size_t>(f)]; });
        }
        DECLIB_PETSC(VecRestoreArray(ye, &yea));
        if (out.written_exterior) {
            bool fold = false;
            for (const auto& st : s.statements) fold = fold || st.region.kind == Region::Kind::ExteriorBoundary;
            if (keeps_exterior(out, [&](int f) { return form[static_cast<std::size_t>(f)]; })) {
                DECLIB_PETSC(VecCopy(ye, y.exterior_vec_mut()));
                // Exterior values at the boundary in gather form over the owned points: the copies summed.
                if (fold) stag::detail::fold_exterior(out.dm, y.exterior_vec_mut());
                else if (out.exterior_beside) stag::detail::share_exterior(out.dm, y.exterior_vec_mut());
            } else
                y.clear_exterior_values();
        }
        DECLIB_PETSC(DMRestoreLocalVector(out.dm, &ye));
        DECLIB_PETSC(DMRestoreLocalVector(out.dm, &yl));
        for (int f : distinct) {
            readers[static_cast<std::size_t>(f)].close();
            ext_readers[static_cast<std::size_t>(f)].close();
        }
        for (const auto& kv : stored) readers[static_cast<std::size_t>(kv.first)].close();
    }
    for (std::size_t f = 0; f < fields.size(); ++f)
        if (fields[f].role == Role::Coefficient || (fields[f].role == Role::Parameter && fields[f].node == -1)) {
            readers[f].close();
            ext_readers[f].close();
        }
    if (!outputs.empty()) calls.check(PetscObjectComm(reinterpret_cast<PetscObject>(outputs.front()->space().dm())));
    for (std::size_t o = 0; o < outputs.size(); ++o)
        copy_output(*form[static_cast<std::size_t>(p.outputs()[o])], *outputs[o]);
}

stag::detail::Box outside_box(const Field& out)
{
    const auto l = stag::detail::local_layout(out.dm);
    stag::detail::Box b;
    for (int a = 0; a < 3; ++a) {
        b.lo[a] = static_cast<int>(l.g0[a]);
        b.hi[a] = static_cast<int>(l.g0[a] + l.gn[a]);
    }
    if (out.outside_fold && !out.outside_owned && out.outside_layers == 0) return b;
    PetscInt dim;
    PetscInt x[3] = {0, 0, 0}, m[3] = {1, 1, 1}, N[3] = {1, 1, 1};
    DECLIB_PETSC(DMGetDimension(out.dm, &dim));
    DECLIB_PETSC(DMStagGetCorners(out.dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], nullptr, nullptr, nullptr));
    DECLIB_PETSC(DMStagGetGlobalSizes(out.dm, &N[0], &N[1], &N[2]));
    // Owned along an axis, or beyond a wall the rank touches.
    const auto per = periodic_axes(out.dm);
    for (int a = 0; a < dim; ++a) {
        // (Copies along a periodic axis count as ghosts: they are summed, or filled by finish_data_part().)
        const bool own = !out.outside_fold || out.outside_owned, cut = own && per[static_cast<std::size_t>(a)];
        if ((x[a] > 0 && own) || cut) b.lo[a] = static_cast<int>(x[a]);
        if ((x[a] + m[a] < N[a] && own) || cut) b.hi[a] = static_cast<int>(x[a] + m[a]);
        if (out.outside_layers > 0) {
            b.lo[a] = std::max(b.lo[a], -out.outside_layers);
            b.hi[a] = std::min(b.hi[a], static_cast<int>(N[a]) + out.outside_layers);
        }
    }
    return b;
}

bool keeps_data_part(const Field& out, const std::function<const Form*(int)>& form_of)
{
    bool keep = out.outside_always || (!out.outside_faces && out.outside_triggers.empty());
    for (int f : out.outside_triggers) {
        const Form* x = form_of(f);
        keep = keep || (x && x->has_boundary_values());
    }
    return keep;
}

bool keeps_exterior(const Field& out, const std::function<const Form*(int)>& form_of)
{
    return out.exterior_always || std::any_of(out.exterior_triggers.begin(), out.exterior_triggers.end(), [&](int f) {
               const Form* x = form_of(f);
               return x && x->has_exterior_values();
           });
}

void finish_data_part(const Field& out, Form& y, const std::function<const Form*(int)>& form_of)
{
    const bool keep = keeps_data_part(out, form_of);
    if (!out.outside_faces) {
        if (!keep) {
            y.clear_boundary_values();
            return;
        }
        // Computed next to the rank's own cells (outside_box()); a fold gave the copies their values.
        if (!out.outside_fold) stag::detail::share_outside(out.dm, y.local_vec());
        detail::FormBoundaryWriter::mark_gathered(y);
        return;
    }
    if (keep)
        detail::FormBoundaryWriter::mark(y);
    else
        y.clear_boundary_values();
}

} // namespace declib::ir
