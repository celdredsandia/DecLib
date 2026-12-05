#include "declib/solvers/nonlinear_solver.hpp"

#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/operators/essential.hpp"
#include "detail/petsc.hpp"
#include "solvers/common.hpp"

// PETSc's error macros call PetscError unqualified; the callbacks live
// outside namespace declib so that nothing there can shadow it.
namespace {

PetscErrorCode snes_residual(SNES, Vec x, Vec f, void* p)
{
    PetscFunctionBeginUser;
    try {
        static_cast<declib::NonlinearSolver*>(p)->evaluate_residual(x, f);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode snes_jacobian(SNES, Vec x, Mat A, Mat P, void* p)
{
    PetscFunctionBeginUser;
    try {
        static_cast<declib::NonlinearSolver*>(p)->evaluate_jacobian(x, A, P);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace declib {

using namespace solver_detail;

// ---------------------------------------------------------------- NonlinearProblem

NonlinearProblem::~NonlinearProblem() = default;

NonlinearProblemPtr NonlinearProblem::create(ComposedPtr F, const MultiForm& b)
{
    if (!F) throw Error("NonlinearProblem: null operator");
    const auto& D = F->domains();
    const auto& R = F->ranges();
    if (D->global_size() != R->global_size() || D->local_size() != R->local_size())
        throw TypeError("NonlinearProblem: " + F->name() + " is not square (" + std::to_string(R->global_size()) +
                        " x " + std::to_string(D->global_size()) + ", or different partitions)");
    if (!b.space().same_type_as(*R))
        throw TypeError("NonlinearProblem: the right-hand side does not belong to the outputs of " + F->name());
    NonlinearProblemPtr p(new NonlinearProblem);
    p->F_ = std::move(F);
    p->rhs_ = std::make_unique<MultiForm>(R);
    DECLIB_PETSC(VecCopy(const_cast<MultiForm&>(b).global_vec(), p->rhs_->global_vec()));
    return p;
}

NonlinearProblemPtr NonlinearProblem::create(ComposedPtr F, const Form& b)
{
    if (!F) throw Error("NonlinearProblem: null operator");
    if (F->num_arguments() != 1 || F->num_outputs() != 1)
        throw TypeError("NonlinearProblem: " + F->name() + " needs one argument and one output for a form right-hand side");
    if (!b.space().same_type_as(*F->range()))
        throw TypeError("NonlinearProblem: the right-hand side is a " + to_string(b.type()) + ", but " + F->name() +
                        " maps to " + to_string(F->range()->type()));
    MultiForm bm(F->ranges());
    bm[0] = b.copy();
    NonlinearProblemPtr p = create(std::move(F), bm);
    p->single_ = true;
    return p;
}

NonlinearProblemPtr NonlinearProblem::create(NonlinearPtr F, const Form& b)
{
    if (!F) throw Error("NonlinearProblem: null operator");
    const Expr x = Expr::argument(F->domain(), "x");
    return create(ComposedOperator::create((*F)(x), {x}, F->name()), b);
}

NonlinearProblemPtr NonlinearProblem::create(OpPtr A, const Form& b)
{
    if (!A) throw Error("NonlinearProblem: null operator");
    const Expr x = Expr::argument(A->domain(), "x");
    return create(ComposedOperator::create((*A)(x), {x}, A->name()), b);
}

void NonlinearProblem::set_coefficients(Scalar sigma, Scalar tau)
{
    if (sigma != Scalar(0) && !S_ && !domain()->same_type_as(*range()))
        throw TypeError("NonlinearProblem::set_coefficients: a non-zero sigma needs a shift operator, or the domain "
                        "and range of " + F_->name() + " to have the same type");
    sigma_ = sigma;
    tau_ = tau;
    ++version_;
}

void NonlinearProblem::set_shift_operator(OpPtr S)
{
    if (!S) {
        set_shift_operator(MultiOpPtr{});
        return;
    }
    if (domain()->size() != 1)
        throw TypeError("NonlinearProblem::set_shift_operator: the problem is a block system; pass a MultiOperator");
    set_shift_operator(MultiOperator::create({{std::move(S)}}, domain(), range()));
}

void NonlinearProblem::set_shift_operator(MultiOpPtr S)
{
    if (S && (!S->domain()->same_type_as(*domain()) || !S->range()->same_type_as(*range())))
        throw TypeError("NonlinearProblem::set_shift_operator: " + S->name() + " does not map the domain to the range");
    if (!S && sigma_ != Scalar(0) && !domain()->same_type_as(*range()))
        throw TypeError("NonlinearProblem::set_shift_operator: sigma is not zero and the domain and range differ");
    S_ = std::move(S);
    ++version_;
}

void NonlinearProblem::set_jacobian(JacobianMode mode)
{
    if ((mode == JacobianMode::Exact || mode == JacobianMode::ExactMatrixFree) && !F_->has_exact_jacobian())
        throw TypeError("NonlinearProblem::set_jacobian: " + F_->name() + " has no exact Jacobian");
    mode_ = mode;
    ++version_;
}

JacobianMode NonlinearProblem::resolved_jacobian_mode() const noexcept
{
    if (mode_ != JacobianMode::Auto) return mode_;
    return F_->has_exact_jacobian() ? JacobianMode::Exact : JacobianMode::FiniteDifference;
}

void NonlinearProblem::set_preconditioner(OpPtr P)
{
    if (!P) {
        set_preconditioner(MultiOpPtr{});
        return;
    }
    if (domain()->size() != 1)
        throw TypeError("NonlinearProblem::set_preconditioner: the problem is a block system; pass a MultiOperator");
    if (!P->domain()->same_type_as(*domain()->component(0)) || !P->range()->same_type_as(*range()->component(0)))
        throw TypeError("NonlinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    set_preconditioner(MultiOperator::create({{std::move(P)}}, domain(), range()));
}

void NonlinearProblem::set_preconditioner(MultiOpPtr P)
{
    if (P && (!P->domain()->same_type_as(*domain()) || !P->range()->same_type_as(*range())))
        throw TypeError("NonlinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    precond_ = std::move(P);
    ++version_;
}

void NonlinearProblem::set_null_space(NullSpace kernel, NullSpace transpose_kernel)
{
    if (!kernel.empty() && !kernel.space()->same_type_as(*domain()))
        throw TypeError("NonlinearProblem::set_null_space: the null space does not belong to the domain");
    if (!transpose_kernel.empty() && !transpose_kernel.space()->same_type_as(*range()))
        throw TypeError("NonlinearProblem::set_null_space: the transpose null space does not belong to the range");
    null_ = std::move(kernel);
    tnull_ = std::move(transpose_kernel);
    ++version_;
}

void NonlinearProblem::residual(const MultiForm& x, MultiForm& r) const
{
    F_->apply(x, r);
    if (tau_ != Scalar(1)) r.scale(tau_);
    if (sigma_ != Scalar(0)) {
        if (S_) {
            MultiForm sx(range());
            S_->apply(x, sx);
            r.axpy(sigma_, sx);
        } else {
            DECLIB_PETSC(VecAXPY(r.global_vec(), sigma_, const_cast<MultiForm&>(x).global_vec()));
        }
    }
    r.axpy(-1, *rhs_);
}

MultiOpPtr NonlinearProblem::jacobian(const MultiForm& x, Linearization kind) const
{
    MultiOpPtr J = F_->jacobian(x, kind);
    if (tau_ != Scalar(1)) J = tau_ * J;
    if (sigma_ != Scalar(0)) J = sigma_ * (S_ ? S_ : declib::identity(domain())) + J;
    return J;
}

// ---------------------------------------------------------------- NonlinearSolver

NonlinearSolver::NonlinearSolver(MPI_Comm comm, NonlinearSolverOptions options) : comm_(comm), options_(std::move(options))
{
}

NonlinearSolver::~NonlinearSolver()
{
    SNESDestroy(&snes_);
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    ISDestroy(&essential_);
}

std::string NonlinearSolver::mat_type() const
{
    return solver_detail::mat_type(options_.mat_type, options_.prefix, problem_->is_single());
}

KSP NonlinearSolver::ksp() const
{
    if (!snes_) return nullptr;
    KSP k;
    DECLIB_PETSC(SNESGetKSP(snes_, &k));
    return k;
}

void NonlinearSolver::set_problem(NonlinearProblemPtr problem)
{
    if (!problem) throw Error("NonlinearSolver::set_problem: null problem");
    SNESDestroy(&snes_);
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    ISDestroy(&essential_);
    jac_a_ = jac_p_ = nullptr;
    problem_ = std::move(problem);
    const auto& W = problem_->domain();
    point_ = std::make_unique<MultiForm>(W);

    has_essential_ = false;
    if (options_.essential_conditions) {
        essential_ = W->essential_is();
        PetscInt n;
        DECLIB_PETSC(ISGetSize(essential_, &n));
        has_essential_ = n > 0;
        if (has_essential_) {
            for (std::size_t i = 0; i < W->size(); ++i)
                if (W->component(i)->global_size() != problem_->range()->component(i)->global_size())
                    throw TypeError("NonlinearSolver: essential conditions need domain and range components of equal "
                                    "sizes; component " + std::to_string(i) + " differs");
            g_ = std::make_unique<MultiForm>(W);
            set_essential_values(*W, *g_);
        }
    }

    DECLIB_PETSC(SNESCreate(comm_, &snes_));
    if (!options_.prefix.empty()) DECLIB_PETSC(SNESSetOptionsPrefix(snes_, options_.prefix.c_str()));
    DECLIB_PETSC(SNESSetTolerances(snes_, options_.atol, options_.rtol, options_.stol, options_.max_it, PETSC_DEFAULT));
    Vec r;
    DECLIB_PETSC(VecDuplicate(problem_->rhs().global_vec(), &r));
    DECLIB_PETSC(SNESSetFunction(snes_, r, snes_residual, this));
    DECLIB_PETSC(VecDestroy(&r));
    build();
    KSP k = ksp();
    if (options_.linear_rtol > 0) DECLIB_PETSC(KSPSetTolerances(k, options_.linear_rtol, PETSC_DEFAULT, PETSC_DEFAULT, PETSC_DEFAULT));
    PC pc;
    DECLIB_PETSC(KSPGetPC(k, &pc));
    if (!problem_->is_single() && W->size() > 1) set_field_splits(pc, *W);
    DECLIB_PETSC(SNESSetFromOptions(snes_));
}

void NonlinearSolver::build()
{
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    jac_a_ = jac_p_ = nullptr;
    fd_ = false;
    version_ = problem_->version();
    const std::string type = mat_type();
    const auto& P = problem_->preconditioner();
    auto assembled = [&](const MultiOpPtr& J) {
        Mat M = assemble_op(*J, type);
        if (has_essential_) eliminate(problem_->domain(), M);
        return M;
    };
    const JacobianMode mode = problem_->resolved_jacobian_mode();
    const bool exact = mode == JacobianMode::Exact || mode == JacobianMode::ExactMatrixFree;
    if (mode != JacobianMode::FiniteDifference)
        jac_a_ = problem_->jacobian(*point_, exact ? Linearization::Exact : Linearization::Approximate);

    switch (mode) {
    case JacobianMode::Exact:
    case JacobianMode::Approximate:
        amat_ = assembled(jac_a_);
        break;
    case JacobianMode::ExactMatrixFree:
        amat_ = jac_a_->shell();
        if (has_essential_) amat_ = masked_shell(amat_, essential_);
        break;
    case JacobianMode::FiniteDifference:
        DECLIB_PETSC(MatCreateSNESMF(snes_, &amat_));
        fd_ = true;
        break;
    case JacobianMode::Auto: break;
    }
    if (P) {
        jac_p_ = P;
        pmat_ = assembled(P);
        key_p_ = P->cache_key();
    } else if (mode == JacobianMode::Exact || mode == JacobianMode::Approximate) {
        pmat_ = amat_;
        reference(pmat_);
    } else {
        jac_p_ = problem_->jacobian(*point_, Linearization::Approximate);
        pmat_ = assembled(jac_p_);
    }
    set_null_spaces(comm_, amat_, problem_->null_space(), problem_->transpose_null_space());
    DECLIB_PETSC(SNESSetJacobian(snes_, amat_, pmat_, snes_jacobian, this));
}

void NonlinearSolver::copy_boundary_data(MultiForm& to) const
{
    for (std::size_t i = 0; i < sources_.size() && i < to.size(); ++i) {
        const Form* s = sources_[i];
        if (!s || s == &to[i]) continue;
        if (s->has_boundary_values()) to[i].copy_boundary_values_from(*s);
        if (s->has_exterior_values()) to[i].set_exterior_values(*s);
    }
}

void NonlinearSolver::evaluate_residual(Vec x, Vec f)
{
    MultiForm xv = MultiForm::view_of(problem_->domain(), x);
    copy_boundary_data(xv);
    MultiForm fv = MultiForm::view_of(problem_->range(), f);
    problem_->residual(xv, fv);
    if (has_essential_) {
        // x_i - g_i on the constrained values.
        Vec xs, gs, t;
        DECLIB_PETSC(VecGetSubVector(x, essential_, &xs));
        DECLIB_PETSC(VecGetSubVector(g_->global_vec(), essential_, &gs));
        DECLIB_PETSC(VecDuplicate(xs, &t));
        DECLIB_PETSC(VecWAXPY(t, -1, gs, xs));
        DECLIB_PETSC(VecRestoreSubVector(g_->global_vec(), essential_, &gs));
        DECLIB_PETSC(VecRestoreSubVector(x, essential_, &xs));
        DECLIB_PETSC(VecISCopy(f, essential_, SCATTER_FORWARD, t));
        DECLIB_PETSC(VecDestroy(&t));
    }
}

void NonlinearSolver::evaluate_jacobian(Vec x, Mat A, Mat P)
{
    // The Jacobian operators hold point_ by reference.
    DECLIB_PETSC(VecCopy(x, point_->global_vec()));
    const std::string type = mat_type();
    if (jac_a_ && !is_shell(amat_)) {
        refill(*jac_a_, amat_, type);
        if (has_essential_) eliminate(problem_->domain(), amat_);
    }
    if (pmat_ != amat_) {
        const auto& Pop = problem_->preconditioner();
        const bool fixed = Pop && jac_p_ == Pop;
        if (!fixed || Pop->cache_key() != key_p_) {
            refill(*jac_p_, pmat_, type);
            if (has_essential_) eliminate(problem_->domain(), pmat_);
            if (fixed) key_p_ = Pop->cache_key();
        }
    }
    // A finite-difference operator (ours or -snes_mf_operator's) takes the
    // new base point at assembly.
    if (fd_ || (A != amat_ && A != pmat_)) {
        DECLIB_PETSC(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
        DECLIB_PETSC(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
    }
    if (P != pmat_ && P != A) {
        DECLIB_PETSC(MatAssemblyBegin(P, MAT_FINAL_ASSEMBLY));
        DECLIB_PETSC(MatAssemblyEnd(P, MAT_FINAL_ASSEMBLY));
    }
}

NonlinearSolveResult NonlinearSolver::solve_impl(MultiForm& x, const std::vector<const Form*>& sources)
{
    if (!problem_) throw Error("NonlinearSolver::solve: no problem set");
    if (!x.space().same_type_as(*problem_->domain()))
        throw TypeError("NonlinearSolver::solve: the solution does not belong to the problem's domain");
    if (problem_->version() != version_) build();
    const auto& W = problem_->domain();
    sources_ = sources;
    copy_boundary_data(*point_);
    if (has_essential_) set_essential_values(*W, x);

    struct Clear {
        std::vector<const Form*>& s;
        ~Clear() { s.clear(); }
    } clear{sources_};
    DECLIB_PETSC(SNESSolve(snes_, nullptr, x.global_vec()));

    NonlinearSolveResult r;
    SNESConvergedReason reason;
    DECLIB_PETSC(SNESGetConvergedReason(snes_, &reason));
    DECLIB_PETSC(SNESGetIterationNumber(snes_, &r.iterations));
    DECLIB_PETSC(SNESGetLinearSolveIterations(snes_, &r.linear_iterations));
    DECLIB_PETSC(SNESGetFunctionNorm(snes_, &r.residual_norm));
    r.reason = static_cast<int>(reason);
    r.converged = reason > 0;
    // The iteration reproduces the prescribed values only to round-off.
    if (has_essential_) set_essential_values(*W, x);
    if (!r.converged && options_.throw_on_divergence)
        throw Error("NonlinearSolver: SNES diverged (" + std::string(SNESConvergedReasons[reason]) + ") after " +
                    std::to_string(r.iterations) + " iterations, residual norm " + std::to_string(r.residual_norm));
    return r;
}

NonlinearSolveResult NonlinearSolver::solve(MultiForm& x)
{
    std::vector<const Form*> sources;
    for (std::size_t i = 0; i < x.size(); ++i) sources.push_back(&x[i]);
    return solve_impl(x, sources);
}

NonlinearSolveResult NonlinearSolver::solve(Form& x)
{
    if (!problem_) throw Error("NonlinearSolver::solve: no problem set");
    if (problem_->domain()->size() != 1)
        throw TypeError("NonlinearSolver::solve: the problem is a block system; pass a multi-form");
    if (!x.space().same_type_as(*problem_->domain()->component(0)))
        throw TypeError("NonlinearSolver::solve: the solution is a " + to_string(x.type()) + ", expected a " +
                        to_string(problem_->domain()->component(0)->type()));
    MultiForm xm = MultiForm::view_of(problem_->domain(), x.global_vec());
    return solve_impl(xm, {&x});
}

} // namespace declib
