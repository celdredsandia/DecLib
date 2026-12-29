#include "declib/solvers/linear_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/pointwise.hpp"
#include "detail/coloring.hpp"
#include "detail/petsc.hpp"
#include "solvers/common.hpp"

namespace declib {

using namespace solver_detail;

// ---------------------------------------------------------------- NullSpace

NullSpace NullSpace::constants(SpacePtr space)
{
    if (!space) throw Error("NullSpace::constants: null space");
    return constants(single(space), 0);
}

NullSpace NullSpace::constants(MultiSpacePtr space, std::size_t component)
{
    if (!space) throw Error("NullSpace::constants: null space");
    const SpacePtr& V = space->component(component);
    const int k = V->type().degree, n = V->manifold().dimension();
    if (k != 0 && k != n)
        throw TypeError("NullSpace::constants: constants are defined for 0-forms and " + std::to_string(n) +
                        "-forms, not for a " + to_string(V->type()));
    NullSpace ns;
    ns.space_ = std::move(space);
    auto m = std::make_shared<MultiForm>(ns.space_);
    (*m)[component] = pointwise::constant(V, 1);
    ns.vectors_.push_back(std::move(m));
    ns.orthonormalize();
    return ns;
}

NullSpace NullSpace::from_forms(const std::vector<const Form*>& forms)
{
    if (forms.empty() || !forms.front()) throw TypeError("NullSpace::from_forms: no forms");
    NullSpace ns;
    ns.space_ = single(forms.front()->space_ptr());
    for (const Form* f : forms) {
        if (!f || !f->space().same_type_as(*forms.front()->space_ptr()))
            throw TypeError("NullSpace::from_forms: the forms belong to different spaces");
        auto m = std::make_shared<MultiForm>(ns.space_);
        (*m)[0] = f->copy();
        ns.vectors_.push_back(std::move(m));
    }
    ns.orthonormalize();
    return ns;
}

NullSpace NullSpace::from_forms(const std::vector<const MultiForm*>& forms)
{
    if (forms.empty() || !forms.front()) throw TypeError("NullSpace::from_forms: no multi-forms");
    NullSpace ns;
    ns.space_ = forms.front()->space_ptr();
    for (const MultiForm* f : forms) {
        if (!f || !f->space().same_type_as(*ns.space_))
            throw TypeError("NullSpace::from_forms: the multi-forms belong to different spaces");
        ns.vectors_.push_back(std::make_shared<MultiForm>(f->copy()));
    }
    ns.orthonormalize();
    return ns;
}

void NullSpace::orthonormalize()
{
    // Modified Gram-Schmidt.
    for (std::size_t i = 0; i < vectors_.size(); ++i) {
        MultiForm& v = *vectors_[i];
        const Real before = v.norm2();
        for (std::size_t j = 0; j < i; ++j) v.axpy(-vectors_[j]->dot(v), *vectors_[j]);
        const Real after = v.norm2();
        if (!(after > 1e-12 * before) || before == 0)
            throw TypeError("NullSpace: the vectors are zero or linearly dependent");
        v.scale(1 / after);
    }
}

// ---------------------------------------------------------------- Schur complement

OpPtr schur_complement(const MultiOpPtr& A)
{
    if (!A || A->rows() != 2 || A->cols() != 2)
        throw TypeError("schur_complement: needs a two-by-two block operator");
    const OpPtr& A00 = A->block(0, 0);
    if (!A00 || !A00->is_diagonal())
        throw TypeError("schur_complement: the block (0, 0) of " + A->name() +
                        " must be diagonal for an exact Schur complement");
    const OpPtr &A01 = A->block(0, 1), &A10 = A->block(1, 0), &A11 = A->block(1, 1);
    OpPtr product;
    if (A01 && A10) product = A10 * (inverse(A00) * A01);
    if (!product && !A11) throw TypeError("schur_complement: the Schur complement of " + A->name() + " is zero");
    if (!product) return A11;
    return A11 ? A11 - product : Scalar(-1) * product;
}

// ---------------------------------------------------------------- LinearProblem

LinearProblem::~LinearProblem() = default;

void LinearProblem::check_square() const
{
    if (domain_->global_size() != range_->global_size() || domain_->local_size() != range_->local_size())
        throw TypeError("LinearProblem: the operator is not square (" + std::to_string(range_->global_size()) + " x " +
                        std::to_string(domain_->global_size()) + ", or different partitions)");
}

LinearProblemPtr LinearProblem::create(OpPtr A, const Form& b)
{
    if (!A) throw Error("LinearProblem: null operator");
    if (!A->domain() || !A->range())
        throw TypeError("LinearProblem: " + A->name() + " acts on several forms; pass a multi-form right-hand side");
    if (dynamic_cast<const MultiOperator*>(A.get())) A = MultiOperator::from(std::move(A))->as_operator();
    if (!b.space().same_type_as(*A->range()))
        throw TypeError("LinearProblem: the right-hand side is a " + to_string(b.type()) + ", but " + A->name() +
                        " maps to " + to_string(A->range()->type()));
    LinearProblemPtr p(new LinearProblem);
    p->domain_ = single(A->domain());
    p->range_ = single(A->range());
    p->check_square();
    p->op_ = MultiOperator::create({{std::move(A)}}, p->domain_, p->range_);
    p->rhs_ = std::make_unique<MultiForm>(p->range_);
    (*p->rhs_)[0] = b.copy();
    p->single_ = true;
    return p;
}

LinearProblemPtr LinearProblem::create(OpPtr Aop, const MultiForm& b)
{
    if (!Aop) throw Error("LinearProblem: null operator");
    MultiOpPtr A = MultiOperator::from(std::move(Aop));
    if (!b.space().same_type_as(*A->ranges()))
        throw TypeError("LinearProblem: the right-hand side does not belong to the range of " + A->name());
    LinearProblemPtr p(new LinearProblem);
    p->domain_ = A->domains();
    p->range_ = A->ranges();
    p->check_square();
    p->op_ = std::move(A);
    p->rhs_ = std::make_unique<MultiForm>(p->range_);
    DECLIB_PETSC(VecCopy(const_cast<MultiForm&>(b).global_vec(), p->rhs_->global_vec()));
    return p;
}

LinearProblemPtr LinearProblem::create(ComposedPtr G, const MultiForm& b)
{
    if (!G) throw Error("LinearProblem: null operator");
    const Structure s = G->structure();
    if (s != Structure::Linear && s != Structure::Affine)
        throw TypeError("LinearProblem: " + G->name() + " is not linear or affine in its arguments");
    LinearProblemPtr p(new LinearProblem);
    p->domain_ = G->domains();
    p->range_ = G->ranges();
    p->check_square();
    if (!b.space().same_type_as(*p->range_))
        throw TypeError("LinearProblem: the right-hand side does not belong to the outputs of " + G->name());
    if (s == Structure::Linear) {
        p->op_ = G->as_multi_linear();
    } else {
        // The Jacobian of an affine operator does not depend on the point.
        p->zero_ = std::make_unique<MultiForm>(p->domain_);
        p->op_ = G->jacobian(*p->zero_);
        p->composed_ = std::move(G);
    }
    p->rhs_ = std::make_unique<MultiForm>(p->range_);
    DECLIB_PETSC(VecCopy(const_cast<MultiForm&>(b).global_vec(), p->rhs_->global_vec()));
    return p;
}

LinearProblemPtr LinearProblem::create(ComposedPtr G, const Form& b)
{
    if (!G) throw Error("LinearProblem: null operator");
    if (G->num_arguments() != 1 || G->num_outputs() != 1)
        throw TypeError("LinearProblem: " + G->name() + " needs one argument and one output for a form right-hand side");
    MultiForm bm(G->ranges());
    if (!b.space().same_type_as(*G->range()))
        throw TypeError("LinearProblem: the right-hand side is a " + to_string(b.type()) + ", but " + G->name() +
                        " maps to " + to_string(G->range()->type()));
    bm[0] = b.copy();
    LinearProblemPtr p = create(std::move(G), bm);
    p->single_ = true;
    return p;
}

LinearProblemPtr LinearProblem::create(NonlinearPtr G, const MultiForm& b)
{
    if (!G) throw Error("LinearProblem: null operator");
    const Structure s = G->structure();
    if (s != Structure::Linear && s != Structure::Affine)
        throw TypeError("LinearProblem: " + G->name() + " is not declared linear or affine");
    if (!G->has_exact_jacobian()) throw TypeError("LinearProblem: " + G->name() + " has no exact Jacobian");
    LinearProblemPtr p(new LinearProblem);
    p->domain_ = G->domains();
    p->range_ = G->ranges();
    p->check_square();
    if (!b.space().same_type_as(*p->range_))
        throw TypeError("LinearProblem: the right-hand side does not belong to the range of " + G->name());
    // The Jacobian of a linear or affine map does not depend on the point.
    p->zero_ = std::make_unique<MultiForm>(p->domain_);
    p->op_ = G->jacobian(*p->zero_);
    p->affine_ = s == Structure::Affine;
    p->residual_ = std::move(G);
    p->rhs_ = std::make_unique<MultiForm>(p->range_);
    DECLIB_PETSC(VecCopy(const_cast<MultiForm&>(b).global_vec(), p->rhs_->global_vec()));
    return p;
}

LinearProblemPtr LinearProblem::create(NonlinearPtr G, const Form& b)
{
    if (!G) throw Error("LinearProblem: null operator");
    if (G->domains()->size() != 1 || G->ranges()->size() != 1)
        throw TypeError("LinearProblem: " + G->name() + " acts on several forms; pass a multi-form right-hand side");
    if (!b.space().same_type_as(*G->range()))
        throw TypeError("LinearProblem: the right-hand side is a " + to_string(b.type()) + ", but " + G->name() +
                        " maps to " + to_string(G->range()->type()));
    MultiForm bm(G->ranges());
    bm[0] = b.copy();
    LinearProblemPtr p = create(std::move(G), bm);
    p->single_ = true;
    return p;
}

LinearProblemPtr LinearProblem::identity(SpacePtr space)
{
    if (!space) throw Error("LinearProblem::identity: null space");
    LinearProblemPtr p = identity(single(space));
    p->single_ = true;
    return p;
}

LinearProblemPtr LinearProblem::identity(MultiSpacePtr space)
{
    if (!space) throw Error("LinearProblem::identity: null space");
    LinearProblemPtr p(new LinearProblem);
    p->domain_ = space;
    p->range_ = space;
    p->op_ = declib::identity(space);
    p->rhs_ = std::make_unique<MultiForm>(space);
    p->identity_ = true;
    return p;
}

void LinearProblem::set_preconditioner(OpPtr P)
{
    if (!P) {
        precond_ = nullptr;
        return;
    }
    if (dynamic_cast<const MultiOperator*>(P.get()) || !P->domain() || !P->range()) {
        set_preconditioner(MultiOperator::from(std::move(P)));
        return;
    }
    if (domain_->size() != 1 || !P->domain()->same_type_as(*domain_->component(0)) ||
        !P->range()->same_type_as(*range_->component(0)))
        throw TypeError("LinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    precond_ = MultiOperator::create({{std::move(P)}}, domain_, range_);
}

void LinearProblem::set_preconditioner(MultiOpPtr P)
{
    if (P && (!P->domains()->same_type_as(*domain_) || !P->ranges()->same_type_as(*range_)))
        throw TypeError("LinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    precond_ = std::move(P);
}

void LinearProblem::set_approximate_inverse(OpPtr B)
{
    if (B && (domain_->size() != 1 || !B->domain() || !B->range() || !B->domain()->same_type_as(*range_->component(0)) ||
              !B->range()->same_type_as(*domain_->component(0))))
        throw TypeError("LinearProblem::set_approximate_inverse: " + B->name() +
                        " does not map the range of a problem of one component to its domain");
    approximate_inverse_ = std::move(B);
}

void LinearProblem::set_null_space(NullSpace kernel, NullSpace transpose_kernel)
{
    if (!kernel.empty() && !kernel.space()->same_type_as(*domain_))
        throw TypeError("LinearProblem::set_null_space: the null space does not belong to the domain");
    if (!transpose_kernel.empty() && !transpose_kernel.space()->same_type_as(*range_))
        throw TypeError("LinearProblem::set_null_space: the transpose null space does not belong to the range");
    null_ = std::move(kernel);
    tnull_ = std::move(transpose_kernel);
}

void LinearProblem::set_schur_preconditioner(OpPtr S)
{
    if (domain_->size() != 2)
        throw TypeError("LinearProblem::set_schur_preconditioner: needs a two-component problem");
    if (S && (!S->domain()->same_type_as(*domain_->component(1)) || !S->range()->same_type_as(*range_->component(1))))
        throw TypeError("LinearProblem::set_schur_preconditioner: " + S->name() +
                        " does not map the second component of the domain to that of the range");
    schur_ = std::move(S);
}

void LinearProblem::apply_full(const MultiForm& x, MultiForm& y) const
{
    if (composed_)
        composed_->apply(x, y);
    else if (affine_)
        residual_->apply(x, y);
    else
        op_->apply(x, y);
}

// ---------------------------------------------------------------- LinearSolver

LinearSolver::LinearSolver(MPI_Comm comm, LinearSolverOptions options) : comm_(comm), options_(std::move(options)) {}

LinearSolver::~LinearSolver()
{
    KSPDestroy(&ksp_);
    KSPDestroy(&ksp_t_);
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    MatDestroy(&amat_t_);
    MatDestroy(&pmat_t_);
    MatDestroy(&schur_mat_);
    VecDestroy(&diag_);
    ISDestroy(&essential_);
}

std::string LinearSolver::mat_type() const
{
    return solver_detail::mat_type(options_.mat_type, options_.prefix, problem_->is_single());
}

Mat LinearSolver::assemble_op(const MultiOperator& A) const { return solver_detail::assemble_op(A, mat_type()); }

void LinearSolver::eliminate(Mat A) const
{
    if (has_essential_) solver_detail::eliminate(problem_->domain(), A);
}

void LinearSolver::set_problem(LinearProblemPtr problem)
{
    if (!problem) throw Error("LinearSolver::set_problem: null problem");
    KSPDestroy(&ksp_);
    KSPDestroy(&ksp_t_);
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    MatDestroy(&amat_t_);
    MatDestroy(&pmat_t_);
    MatDestroy(&schur_mat_);
    VecDestroy(&diag_);
    ISDestroy(&essential_);
    problem_ = std::move(problem);
    const auto& W = problem_->domain();

    has_essential_ = false;
    has_natural_ = has_natural_values(*W);
    if (options_.essential_conditions) {
        essential_ = W->essential_is();
        PetscInt n;
        DECLIB_PETSC(ISGetSize(essential_, &n));
        has_essential_ = n > 0;
        if (has_essential_)
            for (std::size_t i = 0; i < W->size(); ++i)
                if (W->component(i)->global_size() != problem_->range()->component(i)->global_size())
                    throw TypeError("LinearSolver: essential conditions need domain and range components of equal "
                                    "sizes; component " +
                                    std::to_string(i) + " differs");
    }

    const bool automatic = options_.strategy == SolverStrategy::Auto;
    if (problem_->is_identity_problem() || (automatic && !problem_->has_constant_part() && problem_->op()->is_identity()))
        path_ = Path::Identity;
    else if (automatic && !problem_->has_constant_part() && problem_->op()->is_diagonal())
        path_ = Path::Diagonal;
    else
        path_ = Path::Krylov;

    if (path_ == Path::Identity) return;
    key_ = problem_->op()->cache_key() + (problem_->preconditioner() ? problem_->preconditioner()->cache_key() : 0);
    if (path_ == Path::Diagonal) {
        Mat m = problem_->op()->assemble(MATAIJKOKKOS);
        DECLIB_PETSC(MatCreateVecs(m, nullptr, &diag_));
        DECLIB_PETSC(MatGetDiagonal(m, diag_));
        DECLIB_PETSC(MatDestroy(&m));
        if (has_essential_) DECLIB_PETSC(VecISSet(diag_, essential_, 1));
        return;
    }

    DECLIB_PETSC(KSPCreate(comm_, &ksp_));
    if (!options_.prefix.empty()) DECLIB_PETSC(KSPSetOptionsPrefix(ksp_, options_.prefix.c_str()));
    DECLIB_PETSC(KSPSetTolerances(ksp_, options_.rtol, options_.atol, PETSC_DEFAULT, options_.max_it));
    if (!options_.ksp_type.empty()) DECLIB_PETSC(KSPSetType(ksp_, options_.ksp_type.c_str()));
    DECLIB_PETSC(KSPSetInitialGuessNonzero(ksp_, options_.initial_guess_nonzero ? PETSC_TRUE : PETSC_FALSE));
    setup_matrices();
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp_, &pc));
    if (problem_->approximate_inverse()) {
        DECLIB_PETSC(PCSetType(pc, PCMAT));
    }
    else if (is_shell(pmat_)) {
        DECLIB_PETSC(PCSetType(pc, PCNONE));
    }
    else if (problem_->is_single() && !options_.pc_type.empty()) {
        DECLIB_PETSC(PCSetType(pc, options_.pc_type.c_str()));
    }
    else if (!problem_->is_single() && W->size() > 1) {
        set_field_splits(pc, *W, options_.field_splits);
        if (problem_->schur_preconditioner() && options_.field_splits.empty()) {
            assemble_schur();
            set_schur_matrix(pc, schur_mat_, true);
        }
    }
    DECLIB_PETSC(KSPSetFromOptions(ksp_));
    if (!is_shell(pmat_) && !problem_->is_single() && has_nested_splits(*W, options_.field_splits))
        configure_nested_splits(ksp_, *W, options_.field_splits);
    // A singular block system makes its Schur complement singular too.
    if (!is_shell(pmat_) && !problem_->is_single() && W->size() == 2)
        set_schur_null_spaces(ksp_, problem_->null_space(), problem_->transpose_null_space());
}

void LinearSolver::assemble_schur()
{
    const OpPtr& S = problem_->schur_preconditioner();
    if (!schur_mat_) {
        schur_mat_ = S->assemble(MATAIJKOKKOS);
    } else {
        S->assemble_into(schur_mat_);
    }
    schur_key_ = S->cache_key();
    // The essential conditions of the second component, as in the system.
    if (has_essential_) solver_detail::eliminate(single(problem_->domain()->component(1)), schur_mat_);
}

void LinearSolver::setup_matrices()
{
    MatDestroy(&amat_);
    MatDestroy(&pmat_);
    const auto& A = *problem_->op();
    const auto& P = problem_->preconditioner();
    if (options_.matrix_free) {
        amat_ = A.shell();
        if (has_essential_) amat_ = masked_shell(amat_, essential_);
    } else {
        amat_ = assemble_op(A);
        eliminate(amat_);
    }
    if (problem_->approximate_inverse()) {
        pmat_ = problem_->approximate_inverse()->shell();
    } else if (P) {
        pmat_ = assemble_op(*P);
        eliminate(pmat_);
    } else {
        pmat_ = amat_;
        reference(pmat_);
    }
    set_null_spaces(comm_, amat_, problem_->null_space(), problem_->transpose_null_space());
    DECLIB_PETSC(KSPSetOperators(ksp_, amat_, pmat_));
}

void LinearSolver::refresh()
{
    const auto& A = *problem_->op();
    const auto& P = problem_->preconditioner();
    const PetscObjectState key = A.cache_key() + (P ? P->cache_key() : 0);
    if (key == key_) return;
    key_ = key;
    // The transposed solver is rebuilt when next needed.
    KSPDestroy(&ksp_t_);
    MatDestroy(&amat_t_);
    MatDestroy(&pmat_t_);
    if (path_ == Path::Diagonal) {
        Mat m = A.assemble(MATAIJKOKKOS);
        DECLIB_PETSC(MatGetDiagonal(m, diag_));
        DECLIB_PETSC(MatDestroy(&m));
        if (has_essential_) DECLIB_PETSC(VecISSet(diag_, essential_, 1));
        return;
    }
    // Refill in place, then eliminate the essential conditions again: the
    // KSP keeps its matrices and products keep their symbolic phase.
    // A refill that changes the pattern of a matrix the preconditioner factors (an upwind side that flipped)
    // makes it redo its symbolic phase.
    bool grew = false;
    if (!options_.matrix_free) {
        grew = refill(A, amat_, mat_type()) && pmat_ == amat_;
        eliminate(amat_);
    }
    if (P && !problem_->approximate_inverse()) {
        grew = refill(*P, pmat_, mat_type()) || grew;
        eliminate(pmat_);
    }
    if (schur_mat_ && problem_->schur_preconditioner()->cache_key() != schur_key_) {
        const std::uint64_t before = detail::pattern_signature(schur_mat_);
        assemble_schur();
        grew = grew || detail::pattern_signature(schur_mat_) != before;
    }
    DECLIB_PETSC(KSPSetOperators(ksp_, amat_, pmat_));
    if (grew) forget_pattern(ksp_);
}

SolveResult LinearSolver::finish(KSP ksp) const
{
    SolveResult r;
    KSPConvergedReason reason;
    DECLIB_PETSC(KSPGetConvergedReason(ksp, &reason));
    DECLIB_PETSC(KSPGetIterationNumber(ksp, &r.iterations));
    DECLIB_PETSC(KSPGetResidualNorm(ksp, &r.residual_norm));
    r.reason = static_cast<int>(reason);
    r.converged = reason >= 0;
    r.used_ksp = true;
    if (!r.converged && options_.throw_on_divergence)
        throw Error("LinearSolver: KSP diverged (" + std::string(KSPConvergedReasons[reason]) + ") after " +
                    std::to_string(r.iterations) + " iterations");
    return r;
}

SolveResult LinearSolver::solve_impl(const MultiForm& b, MultiForm& x, const std::vector<const Form*>& sources)
{
    if (!problem_) throw Error("LinearSolver::solve: no problem set");
    if (!b.space().same_type_as(*problem_->range()))
        throw TypeError("LinearSolver::solve: the right-hand side does not belong to the problem's range");
    if (!x.space().same_type_as(*problem_->domain()))
        throw TypeError("LinearSolver::solve: the solution does not belong to the problem's domain");
    const auto& W = problem_->domain();

    if (path_ == Path::Identity) {
        if (b.global_vec() != x.global_vec()) DECLIB_PETSC(VecCopy(b.global_vec(), x.global_vec()));
        if (has_essential_) set_essential_values(*W, x);
        if (has_natural_) set_natural_values(*W, x);
        return {};
    }
    refresh();
    if (path_ == Path::Diagonal) {
        DECLIB_PETSC(VecPointwiseDivide(x.global_vec(), b.global_vec(), diag_));
        if (has_essential_) set_essential_values(*W, x);
        if (has_natural_) set_natural_values(*W, x);
        return {};
    }

    // The right-hand side of the linear part: b - A(x0), where x0 carries the
    // essential values, the natural boundary data and exterior values of the
    // solution (and the natural values its spaces declare), and the constant
    // part of an affine composed operator.
    MultiForm r = b.copy();
    bool lift = has_essential_ || has_natural_ || problem_->has_constant_part();
    for (const Form* s : sources) lift = lift || (s && (s->has_boundary_values() || s->has_exterior_values()));
    if (lift) {
        MultiForm x0(W);
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const Form* s = sources[i];
            if (!s) continue;
            if (s->has_boundary_values()) x0[i].copy_boundary_values_from(*s);
            if (s->has_exterior_values()) x0[i].set_exterior_values(*s);
        }
        if (has_essential_) set_essential_values(*W, x0);
        if (has_natural_) set_natural_values(*W, x0);
        MultiForm ax(problem_->range());
        problem_->apply_full(x0, ax);
        r.axpy(-1, ax);
        if (has_essential_) {
            Vec s;
            DECLIB_PETSC(VecGetSubVector(x0.global_vec(), essential_, &s));
            DECLIB_PETSC(VecISCopy(r.global_vec(), essential_, SCATTER_FORWARD, s));
            DECLIB_PETSC(VecRestoreSubVector(x0.global_vec(), essential_, &s));
        }
    }
    if (options_.initial_guess_nonzero && has_essential_) set_essential_values(*W, x);
    DECLIB_PETSC(KSPSolve(ksp_, r.global_vec(), x.global_vec()));
    SolveResult result = finish(ksp_);
    // The Krylov iteration reproduces the prescribed values only to round-off.
    if (has_essential_) set_essential_values(*W, x);
    if (has_natural_) set_natural_values(*W, x);
    return result;
}

SolveResult LinearSolver::solve(MultiForm& x)
{
    if (!problem_) throw Error("LinearSolver::solve: no problem set");
    std::vector<const Form*> sources;
    for (std::size_t i = 0; i < x.size(); ++i) sources.push_back(&x[i]);
    return solve_impl(problem_->rhs(), x, sources);
}

SolveResult LinearSolver::solve(const MultiForm& b, MultiForm& x)
{
    std::vector<const Form*> sources;
    for (std::size_t i = 0; i < x.size(); ++i) sources.push_back(&x[i]);
    return solve_impl(b, x, sources);
}

SolveResult LinearSolver::solve(Form& x)
{
    if (!problem_) throw Error("LinearSolver::solve: no problem set");
    return solve(problem_->rhs()[0], x);
}

SolveResult LinearSolver::solve(const Form& b, Form& x)
{
    if (!problem_) throw Error("LinearSolver::solve: no problem set");
    if (problem_->domain()->size() != 1)
        throw TypeError("LinearSolver::solve: the problem is a block system; pass multi-forms");
    if (!x.space().same_type_as(*problem_->domain()->component(0)))
        throw TypeError("LinearSolver::solve: the solution is a " + to_string(x.type()) + ", expected a " +
                        to_string(problem_->domain()->component(0)->type()));
    if (!b.space().same_type_as(*problem_->range()->component(0)))
        throw TypeError("LinearSolver::solve: the right-hand side is a " + to_string(b.type()) + ", expected a " +
                        to_string(problem_->range()->component(0)->type()));
    const MultiForm bm = MultiForm::view_of(problem_->range(), const_cast<Form&>(b).global_vec());
    MultiForm xm = MultiForm::view_of(problem_->domain(), x.global_vec());
    const SolveResult result = solve_impl(bm, xm, {&x});
    // The view carries no boundary data: write the declared ones into x itself.
    if (has_natural_) set_natural_values(*problem_->domain()->component(0), x);
    return result;
}

void LinearSolver::setup_transpose()
{
    const auto& A = *problem_->op();
    const auto& P = problem_->preconditioner();
    const std::string type = mat_type();
    auto assemble_t = [&](const MultiOperator& op) -> Mat {
        Mat M = (op.rows() == 1 && op.cols() == 1 && type != MATNEST && op.block(0, 0))
                    ? op.block(0, 0)->assemble_transpose(type.c_str())
                    : op.assemble_transpose(type.c_str());
        // The transposed system has the same constrained values.
        eliminate(M);
        return M;
    };
    DECLIB_PETSC(KSPCreate(comm_, &ksp_t_));
    if (options_.matrix_free) {
        amat_t_ = transpose(problem_->op())->shell();
        if (has_essential_) amat_t_ = masked_shell(amat_t_, essential_);
    } else {
        amat_t_ = assemble_t(A);
    }
    if (problem_->approximate_inverse()) {
        pmat_t_ = transpose(problem_->approximate_inverse())->shell();
    } else if (P) {
        pmat_t_ = assemble_t(*P);
    } else {
        pmat_t_ = amat_t_;
        reference(pmat_t_);
    }
    // The null spaces exchange roles.
    set_null_spaces(comm_, amat_t_, problem_->transpose_null_space(), problem_->null_space());
    DECLIB_PETSC(KSPSetOperators(ksp_t_, amat_t_, pmat_t_));
    if (!options_.prefix.empty()) DECLIB_PETSC(KSPSetOptionsPrefix(ksp_t_, options_.prefix.c_str()));
    DECLIB_PETSC(KSPSetTolerances(ksp_t_, options_.rtol, options_.atol, PETSC_DEFAULT, options_.max_it));
    if (!options_.ksp_type.empty()) DECLIB_PETSC(KSPSetType(ksp_t_, options_.ksp_type.c_str()));
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp_t_, &pc));
    if (problem_->approximate_inverse())
        DECLIB_PETSC(PCSetType(pc, PCMAT));
    else if (is_shell(pmat_t_))
        DECLIB_PETSC(PCSetType(pc, PCNONE));
    else if (problem_->is_single() && !options_.pc_type.empty())
        DECLIB_PETSC(PCSetType(pc, options_.pc_type.c_str()));
    else if (!problem_->is_single() && problem_->domain()->size() > 1)
        set_field_splits(pc, *problem_->range(), options_.field_splits);
    DECLIB_PETSC(KSPSetFromOptions(ksp_t_));
    if (!is_shell(pmat_t_) && !problem_->is_single() && has_nested_splits(*problem_->range(), options_.field_splits))
        configure_nested_splits(ksp_t_, *problem_->range(), options_.field_splits);
    if (!is_shell(pmat_t_) && !problem_->is_single() && problem_->range()->size() == 2)
        set_schur_null_spaces(ksp_t_, problem_->transpose_null_space(), problem_->null_space());
}

SolveResult LinearSolver::solve_transpose(const MultiForm& b, MultiForm& x)
{
    if (!problem_) throw Error("LinearSolver::solve_transpose: no problem set");
    if (!b.space().same_type_as(*problem_->domain()))
        throw TypeError("LinearSolver::solve_transpose: the right-hand side does not belong to the problem's domain");
    if (!x.space().same_type_as(*problem_->range()))
        throw TypeError("LinearSolver::solve_transpose: the solution does not belong to the problem's range");
    // The transpose of the linear part of the solution map: the constrained
    // values of b are ignored and those of x are zero.
    auto finish_x = [&] {
        if (has_essential_) DECLIB_PETSC(VecISSet(x.global_vec(), essential_, 0));
    };
    if (path_ == Path::Identity) {
        if (b.global_vec() != x.global_vec()) DECLIB_PETSC(VecCopy(b.global_vec(), x.global_vec()));
        finish_x();
        return {};
    }
    refresh();
    if (path_ == Path::Diagonal) {
        DECLIB_PETSC(VecPointwiseDivide(x.global_vec(), b.global_vec(), diag_));
        finish_x();
        return {};
    }
    MultiForm r = b.copy();
    if (has_essential_) DECLIB_PETSC(VecISSet(r.global_vec(), essential_, 0));
    SolveResult result;
    // PETSc 3.22 crashes in PCApplyTranspose_BJacobi_Singleblock on Kokkos
    // vectors (VecPlaceArray on a block vector created without an array), and
    // the transposed triangular solves of a factorization of a Kokkos matrix
    // (ILU, LU) corrupt memory once the matrix was refactored (3.26: the
    // transpose of the factor is built into row offsets that are not zeroed
    // again). Those solve with the assembled transpose instead.
    const std::string type = mat_type();
    const bool kokkos = type.find("kokkos") != std::string::npos || type == MATNEST;
#if PETSC_VERSION_GE(3, 26, 0)
    if (!kokkos) {
        // The eliminated matrix is the transpose of the eliminated transpose,
        // and KSPSolveTranspose() uses the null spaces the other way round.
        DECLIB_PETSC(KSPSolveTranspose(ksp_, r.global_vec(), x.global_vec()));
        result = finish(ksp_);
        finish_x();
        return result;
    }
#else
    (void)kokkos;
#endif
    if (!ksp_t_) setup_transpose();
    DECLIB_PETSC(KSPSolve(ksp_t_, r.global_vec(), x.global_vec()));
    result = finish(ksp_t_);
    finish_x();
    return result;
}

SolveResult LinearSolver::solve_transpose(const Form& b, Form& x)
{
    if (!problem_) throw Error("LinearSolver::solve_transpose: no problem set");
    if (problem_->domain()->size() != 1)
        throw TypeError("LinearSolver::solve_transpose: the problem is a block system; pass multi-forms");
    if (!b.space().same_type_as(*problem_->domain()->component(0)) ||
        !x.space().same_type_as(*problem_->range()->component(0)))
        throw TypeError("LinearSolver::solve_transpose: forms do not match the transposed problem");
    const MultiForm bm = MultiForm::view_of(problem_->domain(), const_cast<Form&>(b).global_vec());
    MultiForm xm = MultiForm::view_of(problem_->range(), x.global_vec());
    return solve_transpose(bm, xm);
}

} // namespace declib
