#include <petscvec_kokkos.hpp>

#include "ir/assemble.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <set>

#include <Kokkos_Core.hpp>
#include <petscdmstag.h>

#include "declib/core/error.hpp"
#include "declib/operators/composed.hpp"
#include "declib/stag/detail/layout.hpp"
#include "detail/petsc.hpp"
#include "ir/compile.hpp"
#include "ir/derivative.hpp"
#include "ir/group.hpp"
#include "ir/lower.hpp"
#include "operators/composed_impl.hpp"
#include "stag/global_index.hpp"

namespace declib::ir {

namespace {

std::atomic<long> assemblies{0};
std::atomic<std::uintptr_t> serials{0};

// The name under which an assembled matrix carries the serial number of the
// block that built it, so that a refill knows the matrix has its pattern.
constexpr const char* tag_name = "declib::ir::GeneratedJacobian";

// Expression r with the reads of lowered values replaced by the statements
// that write them (recursively, moved to the offsets they are read at and
// zero where that point is beyond a wall, as the node-by-node evaluation
// reads a value there): an expression of the arguments, parameters and
// coefficients. False when r reads the value of a step that is opaque.
bool inline_values(Program& p, Ref r, Ref& out, std::string& why)
{
    std::map<std::pair<int, std::pair<unsigned, int>>, Ref> writes;
    std::map<int, const Step*> step_of;
    for (const auto& s : p.steps()) {
        step_of[s.output] = &s;
        for (const auto& st : s.statements)
            if (st.region.kind != Region::Kind::Outside) writes[{st.field, {st.stratum, st.component}}] = st.value;
    }
    std::map<Ref, Ref> memo;
    bool ok = true;
    std::function<Ref(Ref)> walk = [&](Ref x) -> Ref {
        if (!ok) return x;
        if (auto it = memo.find(x); it != memo.end()) return it->second;
        const Node n = p.node(x);
        Ref y = x;
        switch (n.op) {
        case Op::Constant:
        case Op::Scalar:
        case Op::Table: break;
        case Op::Read: {
            const Access a = p.accesses()[static_cast<std::size_t>(n.index)];
            if (p.field(a.field).role != Role::Value) break;
            const Step* s = step_of.count(a.field) ? step_of.at(a.field) : nullptr;
            if (!s || !s->lowered) {
                why = "node " + (s ? std::to_string(s->node) + " (" + s->name + ")" : p.field(a.field).name) +
                      " is opaque";
                ok = false;
                return x;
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
            y = p.guard(walk(n.a), g.field, g.stratum, g.offset, g.axes);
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
        }
        memo[x] = y;
        return y;
    };
    out = walk(r);
    return ok;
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

} // namespace

long generated_assemblies() { return assemblies.load(); }

GeneratedJacobian::GeneratedJacobian() : serial_(++serials) {}
GeneratedJacobian::~GeneratedJacobian() = default;

std::shared_ptr<const GeneratedJacobian> GeneratedJacobian::build(const ComposedOperator& G, std::size_t out, int arg,
                                                                  std::string& why)
{
    const auto& g = G.impl();
    Program p = lower(G, false);
    const int dim = p.dimension();
    // The fields of the output and of the argument.
    const int out_node = g.outs.at(out);
    int yf = -1, xf = -1;
    for (int f = 0; f < static_cast<int>(p.fields().size()); ++f) {
        const Field& fd = p.field(f);
        if (fd.role == Role::Argument && fd.argument == arg) xf = f;
        if ((fd.role == Role::Value || fd.role == Role::Argument || fd.role == Role::Parameter) && fd.node == out_node)
            yf = f;
    }
    if (xf < 0 || yf < 0 || p.field(xf).strata == 0 || p.field(yf).strata == 0) {
        why = "the output or the argument is not on the grid";
        return nullptr;
    }
    const Field& Y = p.field(yf);
    const Field& X = p.field(xf);
    // The statements of the output, inlined: one expression per value.
    std::map<std::pair<unsigned, int>, Ref> value;
    if (Y.role == Role::Value) {
        for (const auto& s : p.steps()) {
            if (s.output == yf && !s.lowered) {
                why = "node " + std::to_string(s.node) + " (" + s.name + ") is opaque";
                return nullptr;
            }
            // A value scaled by a reduction is not a fixed stencil of the argument.
            if (!s.reductions.empty()) {
                why = "node " + std::to_string(s.node) + " (" + s.name + ") computes reductions";
                return nullptr;
            }
        }
        for (const auto& s : p.steps())
            if (s.output == yf)
                for (const auto& st : s.statements) {
                    // The rows of the matrix: owned values (data parts are
                    // not part of a matrix; inlined values read zero there).
                    if (st.region.kind == Region::Kind::Outside) continue;
                    Ref e;
                    if (!inline_values(p, st.value, e, why)) return nullptr;
                    value[{st.stratum, st.component}] = e;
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
    for (const auto& [sc, e] : value) {
        FillRow r;
        r.stratum = sc.first;
        r.component = sc.second;
        std::set<Access> reads;
        std::set<Ref> seen;
        std::function<void(Ref)> walk = [&](Ref x) {
            if (!seen.insert(x).second) return;
            const Node& n = p.node(x);
            if (n.op == Op::Read) {
                const Access& a = p.accesses()[static_cast<std::size_t>(n.index)];
                if (a.field == xf) reads.insert(a);
            }
            for (Ref c : operands(n))
                if (c >= 0) walk(c);
        };
        walk(e);
        for (const Access& a : reads) {
            const Ref d = tangent(p, e, [&](const Access& b) { return !(a < b) && !(b < a) ? p.constant(1) : -1; });
            if (d < 0) continue;
            r.terms.push_back(FillTerm{a, d});
            coefs.push_back(Statement{yf, r.stratum, r.component, Region{}, d});
        }
        rows.push_back(std::move(r));
    }
    if (!reads_fit(p, coefs, why)) return nullptr;
    p.clear_steps();
    p.set_fill(yf, rows);
    DM ydm = Y.dm, xdm = X.dm;
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(ydm));
    auto cp = compile(std::move(p), comm);
    if (!cp->fill_kernel) {
        why = cp->message;
        return nullptr;
    }
    std::shared_ptr<GeneratedJacobian> J(new GeneratedJacobian());
    J->comm_ = comm;
    J->nrows_ = owned_size(ydm);
    J->ncols_ = owned_size(xdm);
    for (std::size_t f = 0; f < cp->program.fields().size(); ++f) {
        const Field& fd = cp->program.fields()[f];
        if (fd.role == Role::Argument) J->args_.emplace_back(static_cast<int>(f), fd.argument);
    }
    // The pattern: rows and columns as global indices, in the order the kernel writes the values.
    const stag::detail::GlobalIndex gy(ydm), gx(xdm);
    PetscInt N[3] = {1, 1, 1};
    DECLIB_PETSC(DMStagGetGlobalSizes(xdm, &N[0], &N[1], &N[2]));
    const auto per = periodic_axes(xdm);
    long count = 0;
    for (const auto& r : cp->program.fill()) {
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
    J->cp_ = std::move(cp);
    return J;
}

Kokkos::View<PetscScalar*, Kokkos::HostSpace> GeneratedJacobian::values(const std::vector<const Form*>& x) const
{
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
        PetscContainer tag;
        DECLIB_PETSC(PetscContainerCreate(PETSC_COMM_SELF, &tag));
        DECLIB_PETSC(PetscContainerSetPointer(tag, reinterpret_cast<void*>(serial_)));
        DECLIB_PETSC(
            PetscObjectCompose(reinterpret_cast<PetscObject>(A), tag_name, reinterpret_cast<PetscObject>(tag)));
        DECLIB_PETSC(PetscContainerDestroy(&tag));
    }
    ++assemblies;
    return A;
}

bool GeneratedJacobian::refill(const std::vector<const Form*>& x, Mat A) const
{
    PetscObject tag = nullptr;
    DECLIB_PETSC(PetscObjectQuery(reinterpret_cast<PetscObject>(A), tag_name, &tag));
    void* serial = nullptr;
    if (tag) DECLIB_PETSC(PetscContainerGetPointer(reinterpret_cast<PetscContainer>(tag), &serial));
    // Every rank holds the same tag: the matrix came from one collective
    // assemble(), so the ranks agree on the branch.
    if (!tag || reinterpret_cast<std::uintptr_t>(serial) != serial_) return false;
    const auto hv = values(x);
    DECLIB_PETSC(MatSetValuesCOO(A, hv.data(), INSERT_VALUES));
    ++assemblies;
    return true;
}

} // namespace declib::ir
