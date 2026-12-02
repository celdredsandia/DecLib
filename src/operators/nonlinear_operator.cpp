#include "declib/operators/nonlinear_operator.hpp"

#include <petscversion.h>

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"

// PETSc's error macros call PetscError unqualified; the callbacks live
// outside namespace declib so that nothing there can shadow it.

namespace {

struct SnesContext {
    declib::NonlinearPtr F;
    declib::Form b;
};

PetscErrorCode snes_residual(SNES, Vec x, Vec f, void* p)
{
    auto* ctx = static_cast<SnesContext*>(p);
    PetscFunctionBeginUser;
    try {
        const declib::Form fx = declib::Form::view_of(ctx->F->domain(), x);
        declib::Form ff = declib::Form::view_of(ctx->F->range(), f);
        ctx->F->apply(fx, ff);
        ff.axpy(-1, ctx->b);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode snes_jacobian(SNES, Vec x, Mat A, Mat P, void* p)
{
    auto* ctx = static_cast<SnesContext*>(p);
    PetscFunctionBeginUser;
    try {
        const declib::Form fx = declib::Form::view_of(ctx->F->domain(), x);
        Mat J = ctx->F->jacobian(fx)->assemble(MATAIJKOKKOS);
        PetscCall(MatHeaderReplace(P, &J));
        if (A != P) {
            PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
            PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
        }
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

// From PETSc 3.23 the destroy callback (PetscCtxDestroyFn) receives the
// address of the context pointer, although its parameter is still void*.
PetscErrorCode snes_context_destroy(void* p)
{
    PetscFunctionBeginUser;
#if PETSC_VERSION_GE(3, 23, 0)
    auto** ctx = static_cast<SnesContext**>(p);
    delete *ctx;
    *ctx = nullptr;
#else
    delete static_cast<SnesContext*>(p);
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace declib {

void NonlinearOperator::attach(SNES snes, const Form& b) const
{
    if (domain()->global_size() != range()->global_size() || domain()->local_size() != range()->local_size())
        throw TypeError("NonlinearOperator::attach: " + name() + " has different domain and range layouts");
    if (!b.space().same_type_as(*range()))
        throw TypeError("NonlinearOperator::attach: right-hand side is a " + to_string(b.type()) +
                        ", expected a " + to_string(range()->type()));
    auto* ctx = new SnesContext{shared_from_this(), b.copy()};
    PetscContainer container;
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(snes));
    PetscErrorCode ierr = PetscContainerCreate(comm, &container);
    if (ierr) {
        delete ctx;
        detail::throw_petsc(ierr, "PetscContainerCreate", __FILE__, __LINE__);
    }
    DECLIB_PETSC(PetscContainerSetPointer(container, ctx));
#if PETSC_VERSION_GE(3, 23, 0)
    DECLIB_PETSC(PetscContainerSetCtxDestroy(container, snes_context_destroy));
#else
    DECLIB_PETSC(PetscContainerSetUserDestroy(container, snes_context_destroy));
#endif
    // The SNES owns the context through the container.
    DECLIB_PETSC(PetscObjectCompose(reinterpret_cast<PetscObject>(snes), "declib_nonlinear_operator",
                                    reinterpret_cast<PetscObject>(container)));
    DECLIB_PETSC(PetscContainerDestroy(&container));

    // Initial Jacobian matrix, replaced in place at every Newton step.
    Form x0 = domain()->zeros();
    Mat J = jacobian(x0)->assemble(MATAIJKOKKOS);
    Vec r;
    DECLIB_PETSC(VecDuplicate(b.global_vec(), &r));
    DECLIB_PETSC(SNESSetFunction(snes, r, snes_residual, ctx));
    DECLIB_PETSC(SNESSetJacobian(snes, J, J, snes_jacobian, ctx));
    DECLIB_PETSC(VecDestroy(&r));
    DECLIB_PETSC(MatDestroy(&J));
}

std::string NonlinearOperator::name() const { return "NonlinearOperator"; }

std::string Functional::name() const { return "Functional"; }

} // namespace declib
