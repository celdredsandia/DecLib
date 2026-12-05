#include "solvers/common.hpp"

#include <algorithm>
#include <vector>

#include "declib/operators/essential.hpp"
#include "declib/operators/linear_operator.hpp"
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
            if (A.block(i, i) || A.domain()->component(i)->local_size() != A.range()->component(i)->local_size())
                continue;
            Mat Z = diagonal(A.domain()->component(i)->zeros())->assemble(MATAIJKOKKOS);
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

void refill(const MultiOperator& A, Mat M, const std::string& type)
{
    if (is_shell(M)) return;
    if (A.rows() == 1 && A.cols() == 1 && type != MATNEST && A.block(0, 0))
        A.block(0, 0)->assemble_into(M);
    else
        A.assemble_into(M);
}

void eliminate(const MultiSpacePtr& W, Mat A)
{
    MultiForm x(W), b(W);
    apply_essential(*W, A, x, b);
}

void set_field_splits(PC pc, const MultiFormSpace& W)
{
    DECLIB_PETSC(PCSetType(pc, PCFIELDSPLIT));
    for (std::size_t i = 0; i < W.size(); ++i) {
        IS is = W.global_is(i);
        DECLIB_PETSC(PCFieldSplitSetIS(pc, W.name(i).c_str(), is));
        DECLIB_PETSC(ISDestroy(&is));
    }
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

} // namespace declib::solver_detail
