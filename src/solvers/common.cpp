#include "solvers/common.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "declib/core/error.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/linear_operator.hpp"
#include "detail/coloring.hpp"
#include "detail/petsc.hpp"

// PETSc's error macros call PetscError unqualified; the callbacks live
// outside namespace declib so that nothing there can shadow it.
namespace {

// A matrix-free operator with essential conditions: (P A P + I - P) x,
// with P zeroing the constrained dofs C, so the constrained rows and
// columns are those of the identity (what apply_essential() does to an
// assembled matrix).
struct MaskedContext {
    Mat inner = nullptr;
    IS constrained = nullptr;
    ~MaskedContext()
    {
        MatDestroy(&inner);
        ISDestroy(&constrained);
    }
};

PetscErrorCode masked_apply(Mat A, Vec x, Vec y, PetscBool transpose)
{
    MaskedContext* ctx;
    Vec t, xc;
    PetscFunctionBeginUser;
    PetscCall(MatShellGetContext(A, &ctx));
    PetscCall(VecDuplicate(x, &t));
    PetscCall(VecCopy(x, t));
    PetscCall(VecISSet(t, ctx->constrained, 0));
    if (transpose)
        PetscCall(MatMultTranspose(ctx->inner, t, y));
    else
        PetscCall(MatMult(ctx->inner, t, y));
    PetscCall(VecDestroy(&t));
    PetscCall(VecGetSubVector(x, ctx->constrained, &xc));
    PetscCall(VecISCopy(y, ctx->constrained, SCATTER_FORWARD, xc));
    PetscCall(VecRestoreSubVector(x, ctx->constrained, &xc));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode masked_mult(Mat A, Vec x, Vec y) { return masked_apply(A, x, y, PETSC_FALSE); }
PetscErrorCode masked_mult_transpose(Mat A, Vec x, Vec y) { return masked_apply(A, x, y, PETSC_TRUE); }

// From PETSc 3.23 the destroy callback (PetscCtxDestroyFn) receives the
// address of the context pointer rather than the pointer itself.
PetscErrorCode masked_destroy(void* p)
{
    PetscFunctionBeginUser;
#if PETSC_VERSION_GE(3, 23, 0)
    auto** ctx = static_cast<MaskedContext**>(p);
    delete *ctx;
    *ctx = nullptr;
#else
    delete static_cast<MaskedContext*>(p);
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace declib::solver_detail {


Mat masked_shell(Mat inner, IS constrained)
{
    auto* ctx = new MaskedContext;
    ctx->inner = inner;
    DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(constrained)));
    ctx->constrained = constrained;
    PetscInt m, n, M, N;
    DECLIB_PETSC(MatGetLocalSize(inner, &m, &n));
    DECLIB_PETSC(MatGetSize(inner, &M, &N));
    Mat A;
    const PetscErrorCode ierr = MatCreateShell(PetscObjectComm(reinterpret_cast<PetscObject>(inner)), m, n, M, N, ctx, &A);
    if (ierr) {
        delete ctx;
        detail::throw_petsc(ierr, "MatCreateShell", __FILE__, __LINE__);
    }
    DECLIB_PETSC(MatShellSetContextDestroy(A, masked_destroy));
    DECLIB_PETSC(MatShellSetOperation(A, MATOP_MULT, reinterpret_cast<void (*)(void)>(masked_mult)));
    DECLIB_PETSC(MatShellSetOperation(A, MATOP_MULT_TRANSPOSE, reinterpret_cast<void (*)(void)>(masked_mult_transpose)));
    DECLIB_PETSC(MatShellSetVecType(A, VECKOKKOS));
    return A;
}

MultiSpacePtr single(const SpacePtr& V) { return MultiFormSpace::create({V}); }

bool is_shell(Mat A)
{
    PetscBool shell;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(A), MATSHELL, &shell));
    return shell;
}

MatNullSpace make_null_space(MPI_Comm comm, const NullSpace& ns)
{
    std::vector<Vec> v;
    for (const auto& f : ns.vectors()) v.push_back(f->global_vec());
    MatNullSpace out;
    DECLIB_PETSC(MatNullSpaceCreate(comm, PETSC_FALSE, static_cast<PetscInt>(v.size()), v.data(), &out));
    return out;
}

void reference(Mat A)
{
    if (A) DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(A)));
}

std::string mat_type(const std::string& option, const std::string& prefix, bool single_form)
{
    if (!option.empty()) return option;
    char buf[64];
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsGetString(nullptr, prefix.empty() ? nullptr : prefix.c_str(), "-declib_mat_type", buf,
                                       sizeof(buf), &set));
    if (set) return buf;
    return single_form ? MATAIJKOKKOS : MATNEST;
}

Mat assemble_op(const MultiOperator& A, const std::string& type)
{
    // One block: its own assembly has the same layout as the monolithic one.
    if (A.rows() == 1 && A.cols() == 1 && type != MATNEST && A.block(0, 0)) return A.block(0, 0)->assemble(type.c_str());
    Mat M = A.assemble(type.c_str());
    if (type == MATNEST) {
        // A null diagonal block becomes an explicit zero diagonal: the
        // field-split Schur complement takes its vectors from that block,
        // and PETSc would otherwise give it host vectors.
        bool changed = false;
        for (std::size_t i = 0; i < std::min(A.rows(), A.cols()); ++i) {
            if (A.block(i, i) || A.domains()->component(i)->local_size() != A.ranges()->component(i)->local_size())
                continue;
            Mat Z = diagonal(A.domains()->component(i)->zeros())->assemble(MATAIJKOKKOS);
            DECLIB_PETSC(MatNestSetSubMat(M, static_cast<PetscInt>(i), static_cast<PetscInt>(i), Z));
            DECLIB_PETSC(MatDestroy(&Z));
            changed = true;
        }
        if (changed) {
            DECLIB_PETSC(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY));
            DECLIB_PETSC(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY));
        }
    }
    return M;
}

bool refill(const MultiOperator& A, Mat M, const std::string& type)
{
    if (is_shell(M)) return false;
    const std::uint64_t before = detail::pattern_signature(M);
    if (A.rows() == 1 && A.cols() == 1 && type != MATNEST && A.block(0, 0))
        A.block(0, 0)->assemble_into(M);
    else
        A.assemble_into(M);
    return detail::pattern_signature(M) != before;
}

void forget_pattern(KSP ksp)
{
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp, &pc));
    PetscBool has_a = PETSC_FALSE, has_p = PETSC_FALSE;
    DECLIB_PETSC(PCGetOperatorsSet(pc, &has_a, &has_p));
    if (!has_p) return;
    // Setting another preconditioner matrix clears the states the preconditioner compares; setting the matrix
    // back then makes its next setup one with a different nonzero pattern.
    Mat A, P;
    DECLIB_PETSC(PCGetOperators(pc, &A, &P));
    DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(A)));
    DECLIB_PETSC(PetscObjectReference(reinterpret_cast<PetscObject>(P)));
    PetscInt m, n, M, N;
    DECLIB_PETSC(MatGetLocalSize(P, &m, &n));
    DECLIB_PETSC(MatGetSize(P, &M, &N));
    Mat other;
    DECLIB_PETSC(MatCreateShell(PetscObjectComm(reinterpret_cast<PetscObject>(P)), m, n, M, N, nullptr, &other));
    DECLIB_PETSC(KSPSetOperators(ksp, A, other));
    DECLIB_PETSC(KSPSetOperators(ksp, A, P));
    DECLIB_PETSC(MatDestroy(&other));
    DECLIB_PETSC(MatDestroy(&A));
    DECLIB_PETSC(MatDestroy(&P));
    // Inner solvers may hold the same matrix, or blocks of it (the matrix itself in a redundant or block Jacobi
    // preconditioner on one rank, the diagonal block of each rank in block Jacobi, the blocks of a MATNEST in a
    // field split), and compare their states: forget theirs too. Before the first setup some have no inner
    // solvers yet, and nothing to forget.
    PetscBool split = PETSC_FALSE, redundant = PETSC_FALSE, bjacobi = PETSC_FALSE, asm_ = PETSC_FALSE,
              inner = PETSC_FALSE;
    const auto pco = reinterpret_cast<PetscObject>(pc);
    DECLIB_PETSC(PetscObjectTypeCompare(pco, PCFIELDSPLIT, &split));
    DECLIB_PETSC(PetscObjectTypeCompare(pco, PCREDUNDANT, &redundant));
    DECLIB_PETSC(PetscObjectTypeCompare(pco, PCBJACOBI, &bjacobi));
    DECLIB_PETSC(PetscObjectTypeCompare(pco, PCASM, &asm_));
    DECLIB_PETSC(PetscObjectTypeCompare(pco, PCKSP, &inner));
    PetscInt count = 0;
    KSP* subs = nullptr;
    KSP one = nullptr;
    bool owned = false;
    DECLIB_PETSC(PetscPushErrorHandler(PetscReturnErrorHandler, nullptr));
    PetscErrorCode err = 0;
    if (split) {
        err = PCFieldSplitGetSubKSP(pc, &count, &subs);
        owned = err == 0;
    } else if (redundant) {
        err = PCRedundantGetKSP(pc, &one);
    } else if (bjacobi) {
        err = PCBJacobiGetSubKSP(pc, &count, nullptr, &subs);
    } else if (asm_) {
        err = PCASMGetSubKSP(pc, &count, nullptr, &subs);
    } else if (inner) {
        err = PCKSPGetKSP(pc, &one);
    }
    DECLIB_PETSC(PetscPopErrorHandler());
    if (err) return;
    if (one) forget_pattern(one);
    for (PetscInt i = 0; i < count; ++i) forget_pattern(subs[i]);
    if (owned) DECLIB_PETSC(PetscFree(subs));
}

void eliminate(const MultiSpacePtr& W, Mat A)
{
    MultiForm x(W), b(W);
    apply_essential(*W, A, x, b);
}

std::vector<std::vector<std::size_t>> split_indices(const MultiFormSpace& W, const SplitGroups& groups)
{
    std::vector<std::vector<std::size_t>> out;
    if (groups.empty()) {
        for (std::size_t i = 0; i < W.size(); ++i) out.push_back({i});
        return out;
    }
    std::vector<int> seen(W.size(), 0);
    for (const auto& g : groups) {
        if (g.empty()) throw TypeError("field splits: an empty group");
        std::vector<std::size_t> idx;
        for (const auto& name : g) {
            std::size_t i;
            try {
                i = W.index(name);
            } catch (const Error&) {
                throw TypeError("field splits: no component named " + name);
            }
            if (seen[i]++) throw TypeError("field splits: component " + name + " is in two groups");
            idx.push_back(i);
        }
        // The monolithic layout orders the components; a group's index set
        // follows that order so that MATNEST finds its blocks.
        std::sort(idx.begin(), idx.end());
        out.push_back(std::move(idx));
    }
    for (std::size_t i = 0; i < W.size(); ++i)
        if (!seen[i]) throw TypeError("field splits: component " + W.name(i) + " is in no group");
    return out;
}

std::string split_name(const MultiFormSpace& W, const std::vector<std::size_t>& group)
{
    std::string name;
    for (std::size_t i : group) name += (name.empty() ? "" : "_") + W.name(i);
    return name;
}

void set_field_splits(PC pc, const MultiFormSpace& W, const SplitGroups& groups)
{
    DECLIB_PETSC(PCSetType(pc, PCFIELDSPLIT));
    for (const auto& g : split_indices(W, groups)) {
        std::vector<IS> parts;
        for (std::size_t i : g) parts.push_back(W.global_is(i));
        IS is;
        if (parts.size() == 1) {
            is = parts.front();
        } else {
            DECLIB_PETSC(ISConcatenate(W.comm(), static_cast<PetscInt>(parts.size()), parts.data(), &is));
            for (IS& p : parts) DECLIB_PETSC(ISDestroy(&p));
        }
        DECLIB_PETSC(PCFieldSplitSetIS(pc, split_name(W, g).c_str(), is));
        DECLIB_PETSC(ISDestroy(&is));
    }
}

void set_schur_matrix(PC pc, Mat S, bool select)
{
    PetscBool fieldsplit;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCFIELDSPLIT, &fieldsplit));
    if (!fieldsplit) return;
    if (select) DECLIB_PETSC(PCFieldSplitSetType(pc, PC_COMPOSITE_SCHUR));
    DECLIB_PETSC(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, S));
}

bool has_nested_splits(const MultiFormSpace& W, const SplitGroups& groups)
{
    for (const auto& g : split_indices(W, groups))
        if (g.size() > 1) return true;
    return false;
}

void configure_nested_splits(KSP ksp, const MultiFormSpace& W, const SplitGroups& groups)
{
    // The sub-solvers of PCFIELDSPLIT exist once it is set up.
    DECLIB_PETSC(KSPSetUp(ksp));
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp, &pc));
    PetscBool fieldsplit;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCFIELDSPLIT, &fieldsplit));
    if (!fieldsplit) return;
    const auto idx = split_indices(W, groups);
    PetscInt nsub;
    KSP* sub;
    DECLIB_PETSC(PCFieldSplitGetSubKSP(pc, &nsub, &sub));
    const MPI_Comm comm = W.comm();
    for (std::size_t s = 0; s < idx.size() && static_cast<PetscInt>(s) < nsub; ++s) {
        const auto& g = idx[s];
        if (g.size() < 2) continue;
        PC spc;
        DECLIB_PETSC(KSPGetPC(sub[s], &spc));
        const char* prefix;
        DECLIB_PETSC(PCGetOptionsPrefix(spc, &prefix));
        PetscBool chosen = PETSC_FALSE;
        DECLIB_PETSC(PetscOptionsHasName(nullptr, prefix, "-pc_type", &chosen));
        if (!chosen) DECLIB_PETSC(PCSetType(spc, PCFIELDSPLIT));
        PetscBool nested;
        DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(spc), PCFIELDSPLIT, &nested));
        if (!nested) continue;
        // The sub-system holds, on every rank, the group's components one
        // after the other.
        PetscInt local = 0;
        for (std::size_t i : g) local += static_cast<PetscInt>(W.component(i)->local_size());
        PetscInt first = 0;
        MPI_Exscan(&local, &first, 1, MPIU_INT, MPI_SUM, comm);
        int rank;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0) first = 0;
        for (std::size_t i : g) {
            const auto n = static_cast<PetscInt>(W.component(i)->local_size());
            IS is;
            DECLIB_PETSC(ISCreateStride(comm, n, first, 1, &is));
            DECLIB_PETSC(PCFieldSplitSetIS(spc, W.name(i).c_str(), is));
            DECLIB_PETSC(ISDestroy(&is));
            first += n;
        }
        DECLIB_PETSC(PCSetFromOptions(spc));
    }
    DECLIB_PETSC(PetscFree(sub));
}

void set_null_spaces(MPI_Comm comm, Mat A, const NullSpace& kernel, const NullSpace& transpose_kernel)
{
    if (!kernel.empty()) {
        MatNullSpace ns = make_null_space(comm, kernel);
        DECLIB_PETSC(MatSetNullSpace(A, ns));
        DECLIB_PETSC(MatNullSpaceDestroy(&ns));
    }
    if (!transpose_kernel.empty()) {
        MatNullSpace ns = make_null_space(comm, transpose_kernel);
        DECLIB_PETSC(MatSetTransposeNullSpace(A, ns));
        DECLIB_PETSC(MatNullSpaceDestroy(&ns));
    }
}

namespace {

// The second components of the vectors of ns, orthonormalized, as a null
// space on comm; null if they all vanish.
MatNullSpace second_component_null_space(MPI_Comm comm, const NullSpace& ns)
{
    std::vector<Vec> q;
    for (const auto& f : ns.vectors()) {
        Vec c;
        DECLIB_PETSC(VecDuplicate(f->component(1).global_vec(), &c));
        DECLIB_PETSC(VecCopy(f->component(1).global_vec(), c));
        for (Vec p : q) {
            PetscScalar a;
            DECLIB_PETSC(VecDot(c, p, &a));
            DECLIB_PETSC(VecAXPY(c, -a, p));
        }
        PetscReal nrm;
        DECLIB_PETSC(VecNorm(c, NORM_2, &nrm));
        // A part that is (numerically) in the span of the others adds nothing.
        if (nrm > 1e-12) {
            DECLIB_PETSC(VecScale(c, 1 / nrm));
            q.push_back(c);
        } else {
            DECLIB_PETSC(VecDestroy(&c));
        }
    }
    if (q.empty()) return nullptr;
    MatNullSpace out;
    DECLIB_PETSC(MatNullSpaceCreate(comm, PETSC_FALSE, static_cast<PetscInt>(q.size()), q.data(), &out));
    for (Vec& c : q) DECLIB_PETSC(VecDestroy(&c));
    return out;
}

} // namespace

void set_schur_null_spaces(KSP ksp, const NullSpace& kernel, const NullSpace& transpose_kernel)
{
    if (kernel.empty() && transpose_kernel.empty()) return;
    const NullSpace& any = kernel.empty() ? transpose_kernel : kernel;
    if (!any.space() || any.space()->size() != 2) return;
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp, &pc));
    PetscBool fieldsplit;
    DECLIB_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCFIELDSPLIT, &fieldsplit));
    if (!fieldsplit) return;
    PCCompositeType type;
    DECLIB_PETSC(PCFieldSplitGetType(pc, &type));
    if (type != PC_COMPOSITE_SCHUR) return;
    // The Schur complement and its solver exist once the split is set up.
    DECLIB_PETSC(KSPSetUp(ksp));
    PetscInt nsub = 0;
    KSP* sub = nullptr;
    DECLIB_PETSC(PCFieldSplitSchurGetSubKSP(pc, &nsub, &sub));
    if (nsub == 2) {
        const MPI_Comm comm = any.space()->comm();
        MatNullSpace ns = second_component_null_space(comm, kernel);
        MatNullSpace tns = second_component_null_space(comm, transpose_kernel);
        Mat S, Sp;
        DECLIB_PETSC(KSPGetOperators(sub[1], &S, &Sp));
        for (Mat m : {S, Sp}) {
            if (!m) continue;
            if (ns) DECLIB_PETSC(MatSetNullSpace(m, ns));
            if (tns) DECLIB_PETSC(MatSetTransposeNullSpace(m, tns));
            if (m == S && S == Sp) break;
        }
        DECLIB_PETSC(MatNullSpaceDestroy(&ns));
        DECLIB_PETSC(MatNullSpaceDestroy(&tns));
    }
    DECLIB_PETSC(PetscFree(sub));
}

} // namespace declib::solver_detail
