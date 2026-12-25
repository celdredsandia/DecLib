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
                readers[f].open(fd.dm, fd.form->local_vec(), dim);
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
    std::vector<Scalar> val(nodes.size(), 0);
    const HostCalls calls(p);
    std::map<Ref, std::vector<Scalar>> call_values;
    // The run-time scalars, those of reductions written as their steps compute them.
    std::vector<Scalar> scalars = p.scalars();
    // The exterior flags of the forms the lowerings hold (those of the inputs below).
    for (const auto& [i, f] : p.exterior_flags()) {
        const Field& fd = fields[static_cast<std::size_t>(f)];
        if (fd.role == Role::Parameter && fd.node == -1 && fd.form)
            scalars[static_cast<std::size_t>(i)] = fd.form->has_exterior_values() ? Scalar(1) : Scalar(0);
    }
    for (const auto& s : p.steps()) {
        std::vector<const Form*> in;
        for (int f : s.inputs) in.push_back(form[static_cast<std::size_t>(f)]);
        Form& y = *own[static_cast<std::size_t>(s.output)];
        if (!s.lowered) {
            detail::apply_node(*s.source, in, y);
            continue;
        }
        // The ghosted values of the inputs (with their data outside the domain).
        const std::set<int> distinct(s.inputs.begin(), s.inputs.end());
        // The exterior flags of the inputs (Program::exterior_flag()).
        for (const auto& [i, f] : p.exterior_flags())
            if (distinct.count(f))
                scalars[static_cast<std::size_t>(i)] =
                    form[static_cast<std::size_t>(f)]->has_exterior_values() ? Scalar(1) : Scalar(0);
        for (int f : distinct) {
            if (!is_stag(fields[static_cast<std::size_t>(f)].dm)) continue; // a GlobalSpace (read by Component)
            const Form* x = form[static_cast<std::size_t>(f)];
            readers[static_cast<std::size_t>(f)].open(fields[static_cast<std::size_t>(f)].dm, x->local_vec(), dim);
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
        for (const auto& g : p.guards()) {
            const auto f = static_cast<std::size_t>(g.field);
            DMBoundaryType bt[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
            DECLIB_PETSC(DMStagGetGlobalSizes(fields[f].dm, &gsize[f][0], &gsize[f][1], &gsize[f][2]));
            DECLIB_PETSC(DMStagGetBoundaryTypes(fields[f].dm, &bt[0], &bt[1], &bt[2]));
            for (std::size_t a = 0; a < 3; ++a) gper[f][a] = bt[a] == DM_BOUNDARY_PERIODIC;
        }
        // The value of each node at the current point, computed on demand: a
        // guarded expression is not evaluated where its guard fails (it may
        // read beyond the ghost layers there).
        std::vector<long> stamp(nodes.size(), -1);
        long point = 0;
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
        // The value of expression `root` at the point (i, j, k).
        int i = 0, j = 0, k = 0;
        bool clamp = false; // below a guard_clamped
        auto at_point = [&](Ref root, int pi, int pj, int pk) -> Scalar {
            i = pi;
            j = pj;
            k = pk;
            ++point;
            std::function<Scalar(Ref)> eval = [&](Ref r) -> Scalar {
                const auto ur = static_cast<std::size_t>(r);
                if (stamp[ur] == point) return val[ur];
                const Node& n = nodes[ur];
                const auto a = [&] { return eval(n.a); };
                const auto b = [&] { return eval(n.b); };
                Scalar v = 0;
                switch (n.op) {
                case Op::Constant: v = n.value; break;
                case Op::Scalar: v = scalars[static_cast<std::size_t>(n.index)]; break;
                case Op::Read: {
                    const Access& acc = accesses[static_cast<std::size_t>(n.index)];
                    const Reader& rd = (acc.exterior ? ext_readers : readers)[static_cast<std::size_t>(acc.field)];
                    if (!rd.a)
                        throw Error("ir::evaluate: step " + s.name + " reads a field it does not take");
                    int pi = i + acc.offset[0], pj = j + acc.offset[1], pk = k + acc.offset[2];
                    const auto& l = rd.layout;
                    if (clamp) {
                        const auto into = [&](int q, std::size_t a) {
                            return std::min(std::max(q, static_cast<int>(l.g0[a])), static_cast<int>(l.g0[a] + l.gn[a]) - 1);
                        };
                        pi = into(pi, 0);
                        pj = into(pj, 1);
                        pk = into(pk, 2);
                    }
                    if (pi < l.g0[0] || pi >= l.g0[0] + l.gn[0] || pj < l.g0[1] ||
                        pj >= l.g0[1] + l.gn[1] || pk < l.g0[2] || pk >= l.g0[2] + l.gn[2])
                        throw Error("ir::evaluate: step " + s.name + " reads beyond the ghost layers of " +
                                    fields[static_cast<std::size_t>(acc.field)].name + " (" + stratum_name(acc.stratum) +
                                    " at (" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) +
                                    ") + (" + std::to_string(acc.offset[0]) + ", " + std::to_string(acc.offset[1]) + ", " +
                                    std::to_string(acc.offset[2]) + "))");
                    const int slot =
                        rd.slots.s[stag::detail::stratum_index(acc.stratum, dim)][acc.component];
                    v = rd.a[l.index(pi, pj, pk, slot)];
                    break;
                }
                case Op::Negate: v = -a(); break;
                case Op::Add: v = a() + b(); break;
                case Op::Subtract: v = a() - b(); break;
                case Op::Multiply: v = a() * b(); break;
                case Op::Divide: v = a() / b(); break;
                case Op::Function: {
                    Scalar f, df;
                    pf::unary_eval(n.index, a(), f, df);
                    v = f;
                    break;
                }
                case Op::Power: v = pf::PowF{n.value}(a()); break;
                case Op::Binary: {
                    Scalar g, ga, gb;
                    pf::binary_eval(n.index, a(), b(), g, ga, gb);
                    v = g;
                    break;
                }
                case Op::Guard: {
                    const GuardSpec& g = p.guards()[static_cast<std::size_t>(n.index)];
                    if (g.axes & guard_clamped) {
                        const bool before = clamp;
                        clamp = true;
                        v = a();
                        clamp = before;
                        break;
                    }
                    const auto f = static_cast<std::size_t>(g.field);
                    const int q[3] = {i + g.offset[0], j + g.offset[1], k + g.offset[2]};
                    bool in = true;
                    if (g.axes & guard_outside) {
                        // Beyond a wall (guard_outside), next to the rank's own cells (guard_owned).
                        const auto box = stag::detail::owned_cells(fields[f].dm, g.stratum);
                        const auto gl = stag::detail::local_layout(fields[f].dm);
                        bool out = false;
                        for (int ax = 0; ax < dim; ++ax) {
                            const auto ua = static_cast<std::size_t>(ax);
                            const int top = static_cast<int>(gsize[f][ua]) - (((g.stratum >> ax) & 1u) ? 1 : 0);
                            const int c = gper[f][ua] ? q[ax] : std::min(std::max(q[ax], 0), top);
                            out = out || c != q[ax];
                            if (g.axes & guard_owned)
                                in = in && c >= box.lo[ax] && c < box.hi[ax] && q[ax] >= static_cast<int>(gl.g0[ax]) &&
                                     q[ax] < static_cast<int>(gl.g0[ax] + gl.gn[ax]);
                        }
                        v = in && out ? a() : Scalar(0);
                        break;
                    }
                    if (g.axes & guard_owned) {
                        // Owned by the rank (guard_owned).
                        const auto box = stag::detail::owned_cells(fields[f].dm, g.stratum);
                        for (int ax = 0; ax < dim; ++ax) in = in && q[ax] >= box.lo[ax] && q[ax] < box.hi[ax];
                        v = in ? a() : Scalar(0);
                        break;
                    }
                    for (int ax = 0; ax < dim; ++ax) {
                        const auto ua = static_cast<std::size_t>(ax);
                        if (gper[f][ua] || !((g.axes >> ax) & 1u)) continue;
                        const int top = static_cast<int>(gsize[f][ua]) - (((g.stratum >> ax) & 1u) ? 1 : 0);
                        in = in && q[ax] >= 0 && q[ax] <= top;
                    }
                    if (g.axes & guard_ghosted) {
                        // In the rank's ghosted box (guard_ghosted).
                        const auto gl = stag::detail::local_layout(fields[f].dm);
                        for (int ax = 0; ax < dim; ++ax)
                            in = in && q[ax] >= static_cast<int>(gl.g0[ax]) && q[ax] < static_cast<int>(gl.g0[ax] + gl.gn[ax]);
                    }
                    v = in ? a() : Scalar(0);
                    break;
                }
                case Op::StopGradient: v = a(); break;
                case Op::Select: v = PetscRealPart(eval(static_cast<Ref>(n.index))) >= 0 ? a() : b(); break;
                case Op::Table: {
                    const TableAccess& ta = p.table_accesses()[static_cast<std::size_t>(n.index)];
                    const Table& t = p.tables()[static_cast<std::size_t>(ta.table)];
                    const int at[3] = {i, j, k};
                    v = table_value(t, ta.slot, at[t.axis] + ta.shift);
                    break;
                }
                case Op::Pack: break; // not a scalar: its Dot nodes read the values
                case Op::Dot: {
                    const DotRow& dr = p.dots()[static_cast<std::size_t>(n.index)];
                    const Table& t = p.tables()[static_cast<std::size_t>(dr.table)];
                    const Node& pk = nodes[static_cast<std::size_t>(n.a)];
                    const Scalar* m = t.values.data() + static_cast<std::size_t>(dr.row) * static_cast<std::size_t>(t.width);
                    for (int q = 0; q < pk.count; ++q)
                        if (m[q] != Scalar(0)) v += m[q] * eval(pk.list[q]);
                    break;
                }
                case Op::Call: {
                    // Not a scalar: the values its Entry nodes read.
                    const CallSpec& c = p.calls()[static_cast<std::size_t>(n.index)];
                    const Node& pk = nodes[static_cast<std::size_t>(n.a)];
                    std::vector<Scalar> x;
                    for (int q = 0; q < pk.count; ++q) x.push_back(eval(pk.list[q]));
                    auto& y = call_values[r];
                    y.resize(static_cast<std::size_t>(
                        call_shape(*p.functions()[static_cast<std::size_t>(c.function)], c.mode).values));
                    calls.call(c.function, c.mode, x.data(), y.data());
                    break;
                }
                case Op::Entry:
                    eval(n.a);
                    v = call_values.at(n.a)[static_cast<std::size_t>(n.index)];
                    break;
                }
                stamp[ur] = point;
                val[ur] = v;
                return v;
            };
            return eval(root);
        };
        // The reductions, before the statements.
        for (const auto& r : s.reductions) {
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
            for (const auto& t : r.terms) {
                const stag::detail::Box box =
                    stag::detail::owned_cells(fields[static_cast<std::size_t>(t.field)].dm, t.stratum);
                for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                    for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                        for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                            const Scalar v = at_point(t.value, ii, jj, kk);
                            acc = r.op == Reduce::Sum ? acc + v : r.op == Reduce::Max ? std::max(acc, v) : std::min(acc, v);
                        }
            }
            MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(out.dm));
            MPI_Op op = r.op == Reduce::Sum ? MPI_SUM : r.op == Reduce::Max ? MPI_MAX : MPI_MIN;
            MPI_Allreduce(MPI_IN_PLACE, &acc, 1, MPIU_SCALAR, op, comm);
            scalars[static_cast<std::size_t>(r.scalar)] = acc;
        }
        // Stored temporaries (Step::stored): computed at their owned points
        // first, their ghost layers exchanged, and read by the statements'
        // values in terms of them.
        std::map<int, std::unique_ptr<Form>> stored;
        if (s.stored) {
            for (const auto& t : s.locals)
                if (!stored.count(t.field)) stored[t.field] = std::make_unique<Form>(fields[static_cast<std::size_t>(t.field)].space);
            for (auto& [f, tf] : stored) {
                DM tdm = fields[static_cast<std::size_t>(f)].dm;
                Vec tl;
                DECLIB_PETSC(DMGetLocalVector(tdm, &tl));
                DECLIB_PETSC(VecSet(tl, 0));
                PetscScalar* ta;
                DECLIB_PETSC(VecGetArray(tl, &ta));
                const auto tlay = stag::detail::local_layout(tdm);
                const auto tslots = stag::detail::slots_of(tdm, dim);
                for (const auto& t : s.locals) {
                    if (t.field != f) continue;
                    const int slot = tslots.s[stag::detail::stratum_index(t.stratum, dim)][t.component];
                    const stag::detail::Box box = stag::detail::owned_cells(tdm, t.stratum);
                    for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                        for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                            for (int ii = box.lo[0]; ii < box.hi[0]; ++ii)
                                ta[tlay.index(ii, jj, kk, slot)] = at_point(t.value, ii, jj, kk);
                }
                DECLIB_PETSC(VecRestoreArray(tl, &ta));
                DECLIB_PETSC(DMLocalToGlobal(tdm, tl, INSERT_VALUES, tf->global_vec()));
                DECLIB_PETSC(DMRestoreLocalVector(tdm, &tl));
                readers[static_cast<std::size_t>(f)].open(tdm, tf->local_vec(), dim);
            }
        }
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
            for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                for (int jj = box.lo[1]; jj < box.hi[1]; ++jj)
                    for (int ii = box.lo[0]; ii < box.hi[0]; ++ii) {
                        if (outside && !outside_domain(dim, osize, oper, st.stratum, {ii, jj, kk})) continue;
                        if (ext_bd && !at_boundary(dim, osize, oper, st.stratum, {ii, jj, kk})) continue;
                        const Scalar v = at_point(root, ii, jj, kk);
                        const PetscInt at = yl_layout.index(ii, jj, kk, yslot);
                        if (exterior) {
                            yea[at] = v;
                            continue;
                        }
                        ya[at] = v;
                        if (outside) outside_cells.push_back(at);
                    }
        }
        DECLIB_PETSC(VecRestoreArray(yl, &ya));
        DECLIB_PETSC(DMLocalToGlobal(out.dm, yl, INSERT_VALUES, y.global_vec()));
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
            bool keep = out.exterior_always;
            for (int f : out.exterior_triggers) keep = keep || form[static_cast<std::size_t>(f)]->has_exterior_values();
            bool fold = false;
            for (const auto& st : s.statements) fold = fold || st.region.kind == Region::Kind::ExteriorBoundary;
            if (keep) {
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
    if (!out.outside_faces && !out.outside_owned && out.outside_layers == 0) return b;
    PetscInt dim;
    PetscInt x[3] = {0, 0, 0}, m[3] = {1, 1, 1}, N[3] = {1, 1, 1};
    DECLIB_PETSC(DMGetDimension(out.dm, &dim));
    DECLIB_PETSC(DMStagGetCorners(out.dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], nullptr, nullptr, nullptr));
    DECLIB_PETSC(DMStagGetGlobalSizes(out.dm, &N[0], &N[1], &N[2]));
    // Owned along an axis, or beyond a wall the rank touches.
    const auto per = periodic_axes(out.dm);
    for (int a = 0; a < dim; ++a) {
        // (Copies along a periodic axis count as ghosts where they are summed.)
        const bool cut = out.outside_owned && per[static_cast<std::size_t>(a)];
        const bool own = out.outside_faces || out.outside_owned;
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

void finish_data_part(const Field& out, Form& y, const std::function<const Form*(int)>& form_of)
{
    const bool keep = keeps_data_part(out, form_of);
    if (!out.outside_faces) {
        if (keep)
            detail::FormBoundaryWriter::mark_gathered(y);
        else
            y.clear_boundary_values();
        return;
    }
    if (keep)
        detail::FormBoundaryWriter::mark(y);
    else
        y.clear_boundary_values();
}

} // namespace declib::ir
