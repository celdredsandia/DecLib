#include "declib/solvers/nonlinear_solver.hpp"

#include <cmath>
#include <cstdint>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/operators/essential.hpp"
#include "detail/coloring.hpp"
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

PetscErrorCode anderson_solve(SNES snes, Vec x)
{
    PetscFunctionBeginUser;
    void* p = nullptr;
    PetscCall(SNESShellGetContext(snes, &p));
    try {
        static_cast<declib::NonlinearSolver*>(p)->anderson(x);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ksp_pre_solve(KSP ksp, Vec, Vec, void* p)
{
    PetscFunctionBeginUser;
    try {
        static_cast<declib::NonlinearSolver*>(p)->before_linear_solve(ksp);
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

// ---------------------------------------------------------------- coefficients

namespace {

using Coefficients = NonlinearProblem::Coefficients;

// c A with c = sigma or tau read when applied or assembled, so that a new
// coefficient refills the solver's matrices instead of rebuilding them.
class CoefficientScaled final : public LinearOperator {
public:
    CoefficientScaled(std::shared_ptr<const Coefficients> c, bool sigma, OpPtr A)
        : c_(std::move(c)), sigma_(sigma), A_(std::move(A))
    {
    }
    const SpacePtr& domain() const noexcept override { return A_->domain(); }
    const SpacePtr& range() const noexcept override { return A_->range(); }
    void apply(const Form& x, Form& y) const override
    {
        A_->apply(x, y);
        y.scale(coef());
    }
    void apply_transpose(const Form& y, Form& x) const override
    {
        A_->apply_transpose(y, x);
        x.scale(coef());
    }
    OpPtr pairing_adjoint() const override
    {
        return std::make_shared<const CoefficientScaled>(c_, sigma_, A_->pairing_adjoint());
    }
    Mat assemble(MatType type) const override
    {
        Mat M = A_->assemble(type);
        DECLIB_PETSC(MatScale(M, coef()));
        return M;
    }
    void assemble_into(Mat M) const override
    {
        A_->assemble_into(M);
        DECLIB_PETSC(MatScale(M, coef()));
    }
    Mat assemble_transpose(MatType type) const override
    {
        Mat M = A_->assemble_transpose(type);
        DECLIB_PETSC(MatScale(M, coef()));
        return M;
    }
    bool is_diagonal() const noexcept override { return A_->is_diagonal(); }
    PetscObjectState cache_key() const override { return A_->cache_key() + c_->state; }
    std::size_t symbolic_products() const noexcept override { return A_->symbolic_products(); }
    std::string name() const override { return std::string(sigma_ ? "sigma " : "tau ") + A_->name(); }

private:
    Scalar coef() const { return sigma_ ? c_->sigma : c_->tau; }
    std::shared_ptr<const Coefficients> c_;
    bool sigma_;
    OpPtr A_;
};

// sigma S + tau J, block by block for assembly; its action applies J by
// one sweep (composed Jacobians) instead of block by block.
class ShiftedJacobian final : public MultiOperator {
public:
    static MultiOpPtr make(std::shared_ptr<const Coefficients> c, MultiOpPtr J, MultiOpPtr S)
    {
        std::vector<std::vector<OpPtr>> blocks(J->rows(), std::vector<OpPtr>(J->cols()));
        for (std::size_t i = 0; i < J->rows(); ++i)
            for (std::size_t j = 0; j < J->cols(); ++j) {
                OpPtr b;
                if (const OpPtr& Jij = J->block(i, j)) b = std::make_shared<const CoefficientScaled>(c, false, Jij);
                if (S)
                    if (const OpPtr& Sij = S->block(i, j)) {
                        OpPtr t = std::make_shared<const CoefficientScaled>(c, true, Sij);
                        b = b ? t + b : t;
                    }
                blocks[i][j] = std::move(b);
            }
        return MultiOpPtr(new ShiftedJacobian(std::move(blocks), std::move(c), std::move(J), std::move(S)));
    }
    void apply(const MultiForm& x, MultiForm& y) const override
    {
        J_->apply(x, y);
        y.scale(c_->tau);
        if (S_) {
            MultiForm t(ranges());
            S_->apply(x, t);
            y.axpy(c_->sigma, t);
        }
    }
    void apply_transpose(const MultiForm& y, MultiForm& x) const override
    {
        J_->apply_transpose(y, x);
        x.scale(c_->tau);
        if (S_) {
            MultiForm t(domains());
            S_->apply_transpose(y, t);
            x.axpy(c_->sigma, t);
        }
    }
    std::string name() const override { return "sigma S + tau " + J_->name(); }

private:
    ShiftedJacobian(std::vector<std::vector<OpPtr>> blocks, std::shared_ptr<const Coefficients> c, MultiOpPtr J,
                    MultiOpPtr S)
        : MultiOperator(std::move(blocks), J->domains(), J->ranges()), c_(std::move(c)), J_(std::move(J)),
          S_(std::move(S))
    {
    }
    std::shared_ptr<const Coefficients> c_;
    MultiOpPtr J_, S_;
};

} // namespace

// ---------------------------------------------------------------- NonlinearProblem

NonlinearProblem::~NonlinearProblem() = default;

NonlinearProblemPtr NonlinearProblem::create(NonlinearPtr F, const MultiForm& b)
{
    if (!F) throw Error("NonlinearProblem: null operator");
    const auto& D = F->domains();
    const auto& R = F->ranges();
    if (D->global_size() != R->global_size() || D->local_size() != R->local_size())
        throw TypeError("NonlinearProblem: " + F->name() + " is not square (" + std::to_string(R->global_size()) +
                        " x " + std::to_string(D->global_size()) + ", or different partitions)");
    if (!b.space().same_type_as(*R))
        throw TypeError("NonlinearProblem: the right-hand side does not belong to the range of " + F->name());
    NonlinearProblemPtr p(new NonlinearProblem);
    p->domain_ = D;
    p->range_ = R;
    p->G_ = std::move(F);
    p->rhs_ = std::make_unique<MultiForm>(R);
    DECLIB_PETSC(VecCopy(const_cast<MultiForm&>(b).global_vec(), p->rhs_->global_vec()));
    return p;
}

NonlinearProblemPtr NonlinearProblem::create(ComposedPtr F, const MultiForm& b)
{
    if (!F) throw Error("NonlinearProblem: null operator");
    if (!b.space().same_type_as(*F->ranges()))
        throw TypeError("NonlinearProblem: the right-hand side does not belong to the outputs of " + F->name());
    NonlinearProblemPtr p = create(NonlinearOperator::from_composed(F), b);
    p->F_ = std::move(F);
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
    if (!F->has_approximate_jacobian()) {
        // Nothing to linearize: the operator itself, on one-component multi-forms.
        if (!F->domain() || !b.space().same_type_as(*F->range()))
            throw TypeError("NonlinearProblem: the right-hand side does not belong to the range of " + F->name());
        MultiForm bm(F->ranges());
        bm[0] = b.copy();
        NonlinearProblemPtr p = create(std::move(F), bm);
        p->single_ = true;
        return p;
    }
    const Expr x = Expr::argument(F->domain(), "x");
    return create(ComposedOperator::create((*F)(x), {x}, F->name()), b);
}

NonlinearProblemPtr NonlinearProblem::create(OpPtr A, const Form& b)
{
    if (!A) throw Error("NonlinearProblem: null operator");
    if (!A->domain() || !A->range())
        throw TypeError("NonlinearProblem: " + A->name() + " acts on several forms; pass a multi-form right-hand side");
    if (dynamic_cast<const MultiOperator*>(A.get())) A = MultiOperator::from(std::move(A))->as_operator();
    const Expr x = Expr::argument(A->domain(), "x");
    return create(ComposedOperator::create((*A)(x), {x}, A->name()), b);
}

void NonlinearProblem::set_coefficients(Scalar sigma, Scalar tau)
{
    if (sigma != Scalar(0) && !S_ && !domain()->same_type_as(*range()))
        throw TypeError("NonlinearProblem::set_coefficients: a non-zero sigma needs a shift operator, or the domain "
                        "and range of " + G_->name() + " to have the same type");
    // The Jacobians read the coefficients; only a shift term that appears
    // or disappears changes their structure.
    if ((sigma == Scalar(0)) != (coeffs_->sigma == Scalar(0))) ++version_;
    coeffs_->sigma = sigma;
    coeffs_->tau = tau;
    ++coeffs_->state;
}

void NonlinearProblem::set_shift_operator(OpPtr S)
{
    if (!S) {
        set_shift_operator(MultiOpPtr{});
        return;
    }
    if (dynamic_cast<const MultiOperator*>(S.get()) || !S->domain() || !S->range()) {
        set_shift_operator(MultiOperator::from(std::move(S)));
        return;
    }
    if (domain()->size() != 1)
        throw TypeError("NonlinearProblem::set_shift_operator: the problem is a block system; pass a MultiOperator");
    set_shift_operator(MultiOperator::create({{std::move(S)}}, domain(), range()));
}

void NonlinearProblem::set_shift_operator(MultiOpPtr S)
{
    if (S && (!S->domains()->same_type_as(*domain()) || !S->ranges()->same_type_as(*range())))
        throw TypeError("NonlinearProblem::set_shift_operator: " + S->name() + " does not map the domain to the range");
    if (!S && coeffs_->sigma != Scalar(0) && !domain()->same_type_as(*range()))
        throw TypeError("NonlinearProblem::set_shift_operator: sigma is not zero and the domain and range differ");
    S_ = std::move(S);
    ++version_;
}

void NonlinearProblem::set_jacobian(JacobianMode mode)
{
    if ((mode == JacobianMode::Exact || mode == JacobianMode::ExactMatrixFree) && !G_->has_exact_jacobian())
        throw TypeError("NonlinearProblem::set_jacobian: " + G_->name() + " has no exact Jacobian");
    if (mode == JacobianMode::Approximate && !G_->has_approximate_jacobian())
        throw TypeError("NonlinearProblem::set_jacobian: " + G_->name() + " has no linearization");
    if (mode == JacobianMode::Piecewise && !G_->has_piecewise_jacobian())
        throw TypeError("NonlinearProblem::set_jacobian: " + G_->name() +
                        " has neither an exact nor an active-branch Jacobian");
    mode_ = mode;
    ++version_;
}

JacobianMode NonlinearProblem::resolved_jacobian_mode() const noexcept
{
    if (mode_ != JacobianMode::Auto) return mode_;
    if (!G_->has_exact_jacobian()) return JacobianMode::FiniteDifference;
    // A dense exact Jacobian (a domain-wide dependence) is applied matrix-free, preconditioned by the sparse
    // approximate one.
    return G_->has_dense_jacobian() ? JacobianMode::ExactMatrixFree : JacobianMode::Exact;
}

void NonlinearProblem::set_preconditioner(OpPtr P)
{
    if (!P) {
        set_preconditioner(MultiOpPtr{});
        return;
    }
    if (dynamic_cast<const MultiOperator*>(P.get()) || !P->domain() || !P->range()) {
        set_preconditioner(MultiOperator::from(std::move(P)));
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
    if (P && (!P->domains()->same_type_as(*domain()) || !P->ranges()->same_type_as(*range())))
        throw TypeError("NonlinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    precond_ = std::move(P);
    if (precond_) precond_builder_ = nullptr;
    ++version_;
}

void NonlinearProblem::set_preconditioner_builder(PreconditionerBuilder build)
{
    precond_builder_ = std::move(build);
    if (precond_builder_) precond_ = nullptr;
    ++version_;
}

void NonlinearProblem::set_preconditioner_builder(std::function<OpPtr(const Form& x)> build)
{
    if (!build) {
        set_preconditioner_builder(PreconditionerBuilder{});
        return;
    }
    if (domain()->size() != 1)
        throw TypeError("NonlinearProblem::set_preconditioner_builder: the problem is a block system; build a "
                        "MultiOperator from a MultiForm");
    const MultiSpacePtr D = domain(), R = range();
    set_preconditioner_builder(PreconditionerBuilder([build = std::move(build), D, R](const MultiForm& x) {
        return MultiOperator::create({{build(x[0])}}, D, R);
    }));
}

void NonlinearProblem::set_schur_preconditioner(SchurBuilder build)
{
    if (build && domain()->size() != 2)
        throw TypeError("NonlinearProblem::set_schur_preconditioner: needs a two-component problem");
    schur_ = std::move(build);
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
    const Scalar sigma = coeffs_->sigma, tau = coeffs_->tau;
    G_->apply(x, r);
    if (tau != Scalar(1)) r.scale(tau);
    if (sigma != Scalar(0)) {
        if (S_) {
            MultiForm sx(range());
            S_->apply(x, sx);
            r.axpy(sigma, sx);
        } else {
            DECLIB_PETSC(VecAXPY(r.global_vec(), sigma, const_cast<MultiForm&>(x).global_vec()));
        }
    }
    r.axpy(-1, *rhs_);
}

MultiOpPtr NonlinearProblem::jacobian(const MultiForm& x, Linearization kind) const
{
    // The coefficients are read when the operator is used.
    MultiOpPtr S;
    if (coeffs_->sigma != Scalar(0)) S = S_ ? S_ : declib::identity(domain());
    MultiOpPtr J;
    switch (kind) {
    case Linearization::Exact: J = G_->jacobian(x); break;
    case Linearization::Piecewise: J = G_->piecewise_jacobian(x); break;
    default: J = G_->approximate_jacobian(x); break;
    }
    return ShiftedJacobian::make(coeffs_, std::move(J), std::move(S));
}

// ---------------------------------------------------------------- NonlinearSolver

namespace {

// Jacobian-free Newton-Krylov with nothing to assemble for the preconditioner.
bool without_preconditioner_matrix(const NonlinearProblem& p)
{
    return p.resolved_jacobian_mode() == JacobianMode::FiniteDifference && !p.preconditioner() &&
           !p.preconditioner_builder() && !p.residual_operator()->has_approximate_jacobian();
}

} // namespace

NonlinearSolver::NonlinearSolver(MPI_Comm comm, NonlinearSolverOptions options) : comm_(comm), options_(std::move(options))
{
    const AndersonOptions& a = options_.anderson;
    if (a.depth < 0 || a.delay < 0 || !(a.damping > 0))
        throw TypeError("NonlinearSolver: Anderson needs depth >= 0, delay >= 0 and damping > 0");
}

NonlinearSolver::~NonlinearSolver()
{
    SNESDestroy(&snes_);
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    MatDestroy(&schur_mat_);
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
    set_problem_at(std::move(problem), nullptr);
}

void NonlinearSolver::set_problem(NonlinearProblemPtr problem, const MultiForm& point)
{
    if (!problem) throw Error("NonlinearSolver::set_problem: null problem");
    if (!point.space().same_type_as(*problem->domain()))
        throw TypeError("NonlinearSolver::set_problem: the point does not belong to the problem's domain");
    set_problem_at(std::move(problem), point.global_vec());
}

void NonlinearSolver::set_problem(NonlinearProblemPtr problem, const Form& point)
{
    if (!problem) throw Error("NonlinearSolver::set_problem: null problem");
    if (!problem->is_single() || !point.space().same_type_as(*problem->domain()->component(0)))
        throw TypeError("NonlinearSolver::set_problem: the point does not belong to the problem's domain");
    set_problem_at(std::move(problem), point.global_vec());
}

void NonlinearSolver::set_problem_at(NonlinearProblemPtr problem, Vec point)
{
    if (!problem) throw Error("NonlinearSolver::set_problem: null problem");
    SNESDestroy(&snes_);
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    MatDestroy(&schur_mat_);
    ISDestroy(&essential_);
    jac_a_ = jac_p_ = nullptr;
    schur_op_ = nullptr;
    nested_done_ = false;
    configured_ = false;
    problem_ = std::move(problem);
    const auto& W = problem_->domain();
    point_ = std::make_unique<MultiForm>(W);
    if (point) DECLIB_PETSC(VecCopy(point, point_->global_vec()));

    has_essential_ = false;
    has_natural_ = has_natural_values(*W);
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
    KSP k = ksp();
    if (options_.linear_rtol > 0) DECLIB_PETSC(KSPSetTolerances(k, options_.linear_rtol, PETSC_DEFAULT, PETSC_DEFAULT, PETSC_DEFAULT));
    PC pc;
    DECLIB_PETSC(KSPGetPC(k, &pc));
    const bool unpreconditioned = without_preconditioner_matrix(*problem_);
    if (unpreconditioned) DECLIB_PETSC(PCSetType(pc, PCNONE));
    else if (!problem_->is_single() && W->size() > 1) set_field_splits(pc, *W, options_.field_splits);
    const bool anderson = options_.anderson.depth > 0;
    // The Anderson iteration needs no Jacobian.
    if (anderson)
        version_ = problem_->version();
    else
        build();
    // Nested splits need the outer split set up, which happens in the
    // first linear solve.
    if (!unpreconditioned && !problem_->is_single() && has_nested_splits(*W, options_.field_splits))
        DECLIB_PETSC(KSPSetPreSolve(k, ksp_pre_solve, this));
    DECLIB_PETSC(SNESSetFromOptions(snes_));
    if (anderson) {
        DECLIB_PETSC(SNESSetType(snes_, SNESSHELL));
        DECLIB_PETSC(SNESShellSetContext(snes_, this));
        DECLIB_PETSC(SNESShellSetSolve(snes_, anderson_solve));
    }
    configured_ = true;
}

void NonlinearSolver::anderson(Vec X)
{
    const AndersonOptions& o = options_.anderson;
    const auto m = static_cast<std::size_t>(o.depth);
    const Real beta = o.damping;
    const auto& W = problem_->domain();
    PetscInt max_it = 0;
    DECLIB_PETSC(SNESGetTolerances(snes_, nullptr, nullptr, nullptr, &max_it, nullptr));

    // Work vectors: residual, previous iterate and residual, plain step,
    // Gram-Schmidt columns, and the ring of the last m differences.
    struct Vecs {
        std::vector<Vec> v;
        ~Vecs()
        {
            for (Vec& x : v) VecDestroy(&x);
        }
        Vec make(Vec like)
        {
            Vec x;
            DECLIB_PETSC(VecDuplicate(like, &x));
            v.push_back(x);
            return x;
        }
    } vecs;
    Vec F = vecs.make(X), Xold = vecs.make(X), Fold = vecs.make(X), XM = vecs.make(X), T = vecs.make(X);
    std::vector<Vec> dX(m), dF(m), Q(m);
    for (std::size_t j = 0; j < m; ++j) {
        dX[j] = vecs.make(X);
        dF[j] = vecs.make(X);
        Q[j] = vecs.make(X);
    }
    Vec w = o.weights ? o.weights->global_vec() : nullptr;
    const auto wdot = [&](Vec a, Vec b) {
        PetscScalar r;
        if (w) {
            DECLIB_PETSC(VecPointwiseMult(T, w, a));
            DECLIB_PETSC(VecDot(T, b, &r));
        } else {
            DECLIB_PETSC(VecDot(a, b, &r));
        }
        return PetscRealPart(r);
    };
    // order[0] is the newest difference.
    std::vector<std::size_t> order;
    rejected_ = 0;

    SNESConvergedReason reason = SNES_CONVERGED_ITERATING;
    DECLIB_PETSC(SNESSetConvergedReason(snes_, reason));
    DECLIB_PETSC(SNESSetIterationNumber(snes_, 0));
    DECLIB_PETSC(SNESComputeFunction(snes_, X, F));
    Real fnorm = 0, xnorm = 0, snorm = 0;
    DECLIB_PETSC(VecNorm(F, NORM_2, &fnorm));
    DECLIB_PETSC(SNESSetFunctionNorm(snes_, fnorm));
    DECLIB_PETSC(SNESMonitor(snes_, 0, fnorm));
    DECLIB_PETSC(SNESConverged(snes_, 0, 0, 0, fnorm));
    DECLIB_PETSC(SNESGetConvergedReason(snes_, &reason));
    for (PetscInt k = 1; k <= max_it && reason == SNES_CONVERGED_ITERATING; ++k) {
        DECLIB_PETSC(VecWAXPY(XM, -beta, F, X));
        DECLIB_PETSC(VecCopy(X, Xold));
        DECLIB_PETSC(VecCopy(F, Fold));
        DECLIB_PETSC(VecCopy(XM, X));
        if (!order.empty() && k > o.delay) {
            // gamma = argmin |F - sum_j gamma_j dF_j|_w by modified Gram-Schmidt, newest first.
            std::vector<std::size_t> col;
            std::vector<std::vector<Real>> R(order.size(), std::vector<Real>(order.size(), 0));
            std::vector<Real> rhs;
            Real largest = 0;
            for (std::size_t jj : order) {
                const std::size_t c = col.size();
                DECLIB_PETSC(VecCopy(dF[jj], Q[c]));
                for (std::size_t i = 0; i < c; ++i) {
                    R[i][c] = wdot(Q[i], Q[c]);
                    DECLIB_PETSC(VecAXPY(Q[c], -R[i][c], Q[i]));
                }
                const Real d = std::sqrt(std::max(wdot(Q[c], Q[c]), Real(0)));
                if (!std::isfinite(d)) {
                    col.clear();
                    break;
                }
                largest = std::max(largest, d);
                if (!(d > 1e-10 * largest)) continue;
                DECLIB_PETSC(VecScale(Q[c], 1 / d));
                R[c][c] = d;
                rhs.push_back(wdot(Q[c], Fold));
                col.push_back(jj);
            }
            if (!col.empty()) {
                std::vector<Real> gamma(col.size());
                for (std::size_t c = col.size(); c-- > 0;) {
                    Real v = rhs[c];
                    for (std::size_t i = c + 1; i < col.size(); ++i) v -= R[c][i] * gamma[i];
                    gamma[c] = v / R[c][c];
                }
                for (std::size_t c = 0; c < col.size(); ++c) {
                    DECLIB_PETSC(VecAXPY(X, -gamma[c], dX[col[c]]));
                    DECLIB_PETSC(VecAXPY(X, beta * gamma[c], dF[col[c]]));
                }
                if (o.admissible && !o.admissible(MultiForm::view_of(W, X))) {
                    ++rejected_;
                    DECLIB_PETSC(VecCopy(XM, X));
                }
            }
        }
        DECLIB_PETSC(VecWAXPY(T, -1, Xold, X));
        DECLIB_PETSC(VecNorm(T, NORM_2, &snorm));
        DECLIB_PETSC(SNESComputeFunction(snes_, X, F));
        DECLIB_PETSC(VecNorm(F, NORM_2, &fnorm));
        DECLIB_PETSC(VecNorm(X, NORM_2, &xnorm));
        // The newest difference replaces the oldest.
        if (m > 0) {
            const std::size_t slot = order.size() < m ? order.size() : order.back();
            if (order.size() == m) order.pop_back();
            order.insert(order.begin(), slot);
            DECLIB_PETSC(VecWAXPY(dX[slot], -1, Xold, X));
            DECLIB_PETSC(VecWAXPY(dF[slot], -1, Fold, F));
        }
        DECLIB_PETSC(SNESSetIterationNumber(snes_, k));
        DECLIB_PETSC(SNESSetFunctionNorm(snes_, fnorm));
        DECLIB_PETSC(SNESMonitor(snes_, k, fnorm));
        DECLIB_PETSC(SNESConverged(snes_, k, xnorm, snorm, fnorm));
        DECLIB_PETSC(SNESGetConvergedReason(snes_, &reason));
    }
    if (reason == SNES_CONVERGED_ITERATING) DECLIB_PETSC(SNESSetConvergedReason(snes_, SNES_DIVERGED_MAX_IT));
    else if (reason > 0 && o.finish_with_update) DECLIB_PETSC(VecAXPY(X, -beta, F));
}

void NonlinearSolver::before_linear_solve(KSP k)
{
    if (nested_done_ || is_shell(pmat_)) return;
    configure_nested_splits(k, *problem_->domain(), options_.field_splits);
    nested_done_ = true;
}

void NonlinearSolver::configure_pc(bool select)
{
    // The Schur complement preconditioner of a two-way split.
    if (!schur_mat_) return;
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp(), &pc));
    set_schur_matrix(pc, schur_mat_, select);
}

bool NonlinearSolver::refill_schur()
{
    if (!schur_mat_) return false;
    const std::uint64_t before = detail::pattern_signature(schur_mat_);
    schur_op_->assemble_into(schur_mat_);
    if (has_essential_) eliminate(single(problem_->domain()->component(1)), schur_mat_);
    return detail::pattern_signature(schur_mat_) != before;
}

void NonlinearSolver::build()
{
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    MatDestroy(&schur_mat_);
    jac_a_ = jac_p_ = nullptr;
    schur_op_ = nullptr;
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
        jac_a_ = problem_->jacobian(*point_, exact                            ? Linearization::Exact
                                             : mode == JacobianMode::Piecewise ? Linearization::Piecewise
                                                                               : Linearization::Approximate);

    switch (mode) {
    case JacobianMode::Exact:
    case JacobianMode::Approximate:
    case JacobianMode::Piecewise:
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
    const auto& builder = problem_->preconditioner_builder();
    if (P) {
        jac_p_ = P;
        pmat_ = assembled(P);
        key_p_ = P->cache_key();
    } else if (builder) {
        // Built at the linearization point, so it follows the iterate.
        jac_p_ = builder(*point_);
        if (!jac_p_ || !jac_p_->domains()->same_type_as(*problem_->domain()) ||
            !jac_p_->ranges()->same_type_as(*problem_->range()))
            throw TypeError("NonlinearSolver: the preconditioner builder returned an operator that does not map "
                            "between the problem's spaces");
        pmat_ = assembled(jac_p_);
    } else if (mode == JacobianMode::Exact || mode == JacobianMode::Approximate || mode == JacobianMode::Piecewise ||
               without_preconditioner_matrix(*problem_)) {
        pmat_ = amat_;
        reference(pmat_);
    } else {
        jac_p_ = problem_->jacobian(*point_, Linearization::Approximate);
        pmat_ = assembled(jac_p_);
    }
    // The Schur complement preconditioner, from the operator assembled as Pmat.
    if (problem_->schur_preconditioner() && options_.field_splits.empty() && !is_shell(pmat_)) {
        schur_op_ = problem_->schur_preconditioner()(jac_p_ ? jac_p_ : jac_a_);
        const auto& W = problem_->domain();
        if (!schur_op_ || !schur_op_->domain()->same_type_as(*W->component(1)) ||
            !schur_op_->range()->same_type_as(*problem_->range()->component(1)))
            throw TypeError("NonlinearSolver: the Schur complement builder returned an operator that does not map "
                            "the second component to itself");
        schur_mat_ = schur_op_->assemble(MATAIJKOKKOS);
        if (has_essential_) eliminate(single(W->component(1)), schur_mat_);
        // The first build selects the Schur factorization; a rebuild keeps
        // the split type the options chose.
        configure_pc(!configured_);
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
    if (has_natural_) set_natural_values(*problem_->domain(), to);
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
    // Whether the pattern of a matrix that a preconditioner factors changed (an upwind side that flipped).
    bool grew = false;
    if (jac_a_ && !is_shell(amat_)) {
        grew = refill(*jac_a_, amat_, type) && pmat_ == amat_;
        if (has_essential_) eliminate(problem_->domain(), amat_);
    }
    if (pmat_ != amat_) {
        const auto& Pop = problem_->preconditioner();
        const bool fixed = Pop && jac_p_ == Pop;
        if (!fixed || Pop->cache_key() != key_p_) {
            grew = refill(*jac_p_, pmat_, type) || grew;
            if (has_essential_) eliminate(problem_->domain(), pmat_);
            if (fixed) key_p_ = Pop->cache_key();
        }
    }
    grew = refill_schur() || grew;
    if (grew && ksp()) forget_pattern(ksp());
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
    if (problem_->version() != version_) {
        if (options_.anderson.depth > 0)
            version_ = problem_->version();
        else
            build();
    }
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
    r.rejected_steps = options_.anderson.depth > 0 ? rejected_ : 0;
    // The iteration reproduces the prescribed values only to round-off.
    if (has_essential_) set_essential_values(*W, x);
    if (has_natural_) set_natural_values(*W, x);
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
    const NonlinearSolveResult result = solve_impl(xm, {&x});
    // The view carries no boundary data: write the declared ones into x itself.
    if (has_natural_) set_natural_values(*problem_->domain()->component(0), x);
    return result;
}

} // namespace declib
