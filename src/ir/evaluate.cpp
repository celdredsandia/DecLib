#include "ir/evaluate.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <set>

#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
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
    std::vector<Reader> readers(fields.size());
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
        case Role::Parameter: form[f] = fd.form; break;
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
        for (int f : distinct) {
            const Form* x = form[static_cast<std::size_t>(f)];
            readers[static_cast<std::size_t>(f)].open(fields[static_cast<std::size_t>(f)].dm, x->local_vec(), dim);
        }
        const Field& out = fields[static_cast<std::size_t>(s.output)];
        Vec yl;
        DECLIB_PETSC(DMGetLocalVector(out.dm, &yl));
        DECLIB_PETSC(VecSet(yl, 0));
        PetscScalar* ya;
        DECLIB_PETSC(VecGetArray(yl, &ya));
        const auto yl_layout = stag::detail::local_layout(out.dm);
        const auto yslots = stag::detail::slots_of(out.dm, dim);
        for (const auto& st : s.statements) {
            // The nodes of the expression in index order (operands come first).
            std::set<Ref> reach;
            std::function<void(Ref)> walk = [&](Ref r) {
                if (!reach.insert(r).second) return;
                if (nodes[static_cast<std::size_t>(r)].a >= 0) walk(nodes[static_cast<std::size_t>(r)].a);
                if (nodes[static_cast<std::size_t>(r)].b >= 0) walk(nodes[static_cast<std::size_t>(r)].b);
            };
            walk(st.value);
            const std::vector<Ref> order(reach.begin(), reach.end());
            const int yslot = yslots.s[stag::detail::stratum_index(st.stratum, dim)][st.component];
            const auto box = stag::detail::owned_cells(out.dm, st.stratum);
            for (int k = box.lo[2]; k < box.hi[2]; ++k)
                for (int j = box.lo[1]; j < box.hi[1]; ++j)
                    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                        for (Ref r : order) {
                            const Node& n = nodes[static_cast<std::size_t>(r)];
                            const auto a = [&] { return val[static_cast<std::size_t>(n.a)]; };
                            const auto b = [&] { return val[static_cast<std::size_t>(n.b)]; };
                            Scalar v = 0;
                            switch (n.op) {
                            case Op::Constant: v = n.value; break;
                            case Op::Scalar: v = p.scalars()[static_cast<std::size_t>(n.index)]; break;
                            case Op::Read: {
                                const Access& acc = accesses[static_cast<std::size_t>(n.index)];
                                const Reader& rd = readers[static_cast<std::size_t>(acc.field)];
                                if (!rd.a)
                                    throw Error("ir::evaluate: step " + s.name + " reads a field it does not take");
                                const int pi = i + acc.offset[0], pj = j + acc.offset[1], pk = k + acc.offset[2];
                                const auto& l = rd.layout;
                                if (pi < l.g0[0] || pi >= l.g0[0] + l.gn[0] || pj < l.g0[1] ||
                                    pj >= l.g0[1] + l.gn[1] || pk < l.g0[2] || pk >= l.g0[2] + l.gn[2])
                                    throw Error("ir::evaluate: step " + s.name + " reads beyond the ghost layers of " +
                                                fields[static_cast<std::size_t>(acc.field)].name);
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
                            }
                            val[static_cast<std::size_t>(r)] = v;
                        }
                        ya[yl_layout.index(i, j, k, yslot)] = val[static_cast<std::size_t>(st.value)];
                    }
        }
        DECLIB_PETSC(VecRestoreArray(yl, &ya));
        DECLIB_PETSC(DMLocalToGlobal(out.dm, yl, INSERT_VALUES, y.global_vec()));
        DECLIB_PETSC(DMRestoreLocalVector(out.dm, &yl));
        for (int f : distinct) readers[static_cast<std::size_t>(f)].close();
    }
    for (std::size_t f = 0; f < fields.size(); ++f)
        if (fields[f].role == Role::Coefficient) readers[f].close();
    for (std::size_t o = 0; o < outputs.size(); ++o)
        copy_output(*form[static_cast<std::size_t>(p.outputs()[o])], *outputs[o]);
}

} // namespace declib::ir
