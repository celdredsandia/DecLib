#include "declib/operators/nonlinear_operator.hpp"

#include <petscversion.h>

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"

// PETSc's error macros call PetscError unqualified; the callbacks live
// outside namespace declib so that nothing there can shadow it.

namespace {

using Residual = std::shared_ptr<declib::SnesResidual>;

PetscErrorCode snes_residual(SNES, Vec x, Vec f, void* p)
{
    auto* R = static_cast<declib::SnesResidual*>(p);
    PetscFunctionBeginUser;
    try {
        const declib::Form fx = declib::Form::view_of(R->op().domain(), x);
        declib::Form ff = declib::Form::view_of(R->op().range(), f);
        R->residual(fx, ff);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode snes_jacobian(SNES, Vec x, Mat A, Mat P, void* p)
{
    auto* R = static_cast<declib::SnesResidual*>(p);
    PetscFunctionBeginUser;
    try {
        const declib::Form fx = declib::Form::view_of(R->op().domain(), x);
        Mat J = R->jacobian(fx)->assemble(MATAIJKOKKOS);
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
    auto** ctx = static_cast<Residual**>(p);
    delete *ctx;
    *ctx = nullptr;
#else
    delete static_cast<Residual*>(p);
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace declib {

SnesResidual::SnesResidual(NonlinearPtr F, Form b) : F_(std::move(F)), b_(std::move(b)) {}

void SnesResidual::set_rhs(const Form& b)
{
    if (!b.space().same_type_as(*F_->range()))
        throw TypeError("SnesResidual::set_rhs: right-hand side is a " + to_string(b.type()) + ", expected a " +
                        to_string(F_->range()->type()));
    DECLIB_PETSC(VecCopy(b.global_vec(), b_.global_vec()));
}

void SnesResidual::set_coefficients(Scalar shift, Scalar scale)
{
    if (shift != Scalar(0) && !F_->domain()->same_type_as(*F_->range()))
        throw TypeError("SnesResidual::set_coefficients: a non-zero shift needs the domain and range of " +
                        F_->name() + " to have the same type");
    shift_ = shift;
    scale_ = scale;
}

void SnesResidual::residual(const Form& x, Form& r) const
{
    F_->apply(x, r);
    if (scale_ != Scalar(1)) r.scale(scale_);
    if (shift_ != Scalar(0)) r.axpy(shift_, x);
    r.axpy(-1, b_);
}

OpPtr SnesResidual::jacobian(const Form& x) const
{
    OpPtr J = F_->jacobian(x);
    if (scale_ != Scalar(1)) J = scale_ * J;
    if (shift_ != Scalar(0)) J = shift_ * identity(F_->domain()) + J;
    return J;
}

std::shared_ptr<SnesResidual> NonlinearOperator::attach(SNES snes) const { return attach(snes, range()->zeros()); }

std::shared_ptr<SnesResidual> NonlinearOperator::attach(SNES snes, const Form& b) const
{
    if (domain()->global_size() != range()->global_size() || domain()->local_size() != range()->local_size())
        throw TypeError("NonlinearOperator::attach: " + name() + " has different domain and range layouts");
    if (!b.space().same_type_as(*range()))
        throw TypeError("NonlinearOperator::attach: right-hand side is a " + to_string(b.type()) +
                        ", expected a " + to_string(range()->type()));
    auto R = std::make_shared<SnesResidual>(shared_from_this(), b.copy());
    auto* ctx = new Residual(R);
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
    // The SNES owns the residual through the container.
    DECLIB_PETSC(PetscObjectCompose(reinterpret_cast<PetscObject>(snes), "declib_nonlinear_operator",
                                    reinterpret_cast<PetscObject>(container)));
    DECLIB_PETSC(PetscContainerDestroy(&container));

    // Initial Jacobian matrix, replaced in place at every Newton step.
    Form x0 = domain()->zeros();
    Mat J = jacobian(x0)->assemble(MATAIJKOKKOS);
    Vec r;
    DECLIB_PETSC(VecDuplicate(b.global_vec(), &r));
    DECLIB_PETSC(SNESSetFunction(snes, r, snes_residual, R.get()));
    DECLIB_PETSC(SNESSetJacobian(snes, J, J, snes_jacobian, R.get()));
    DECLIB_PETSC(VecDestroy(&r));
    DECLIB_PETSC(MatDestroy(&J));
    return R;
}

OpPtr NonlinearOperator::approximate_jacobian(const Form& x) const { return jacobian(x); }

void NonlinearOperator::apply_jacobian(const Form& x, const Form& v, Form& y) const { jacobian(x)->apply(v, y); }

void NonlinearOperator::apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const
{
    jacobian(x)->apply_transpose(w, z);
}

std::vector<Real> NonlinearOperator::check_jacobian(const Form& x, const Form& v, Real h0, int n) const
{
    Form f0 = range()->zeros();
    apply(x, f0);
    Form jv = range()->zeros();
    apply_jacobian(x, v, jv);
    std::vector<Real> r;
    Real h = h0;
    for (int i = 0; i < n; ++i, h /= 2) {
        Form xp = x.copy();
        xp.axpy(h, v);
        Form fp = range()->zeros();
        apply(xp, fp);
        fp.axpy(-1, f0).axpy(-h, jv);
        r.push_back(fp.norm_max());
    }
    return r;
}

Form NonlinearOperator::operator()(const Form& x) const
{
    Form y = range()->zeros();
    apply(x, y);
    return y;
}

std::string NonlinearOperator::name() const { return "NonlinearOperator"; }

std::string Functional::name() const { return "Functional"; }

} // namespace declib
