#include "declib/solvers/linear_solver.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "declib/core/error.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/manifold/discrete_manifold.hpp"
#include "declib/operators/essential.hpp"
#include "declib/operators/pointwise.hpp"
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

namespace declib {

namespace {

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

} // namespace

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

LinearProblemPtr LinearProblem::create(MultiOpPtr A, const MultiForm& b)
{
    if (!A) throw Error("LinearProblem: null operator");
    if (!b.space().same_type_as(*A->range()))
        throw TypeError("LinearProblem: the right-hand side does not belong to the range of " + A->name());
    LinearProblemPtr p(new LinearProblem);
    p->domain_ = A->domain();
    p->range_ = A->range();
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
    if (domain_->size() != 1 || !P->domain()->same_type_as(*domain_->component(0)) ||
        !P->range()->same_type_as(*range_->component(0)))
        throw TypeError("LinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    precond_ = MultiOperator::create({{std::move(P)}}, domain_, range_);
}

void LinearProblem::set_preconditioner(MultiOpPtr P)
{
    if (P && (!P->domain()->same_type_as(*domain_) || !P->range()->same_type_as(*range_)))
        throw TypeError("LinearProblem::set_preconditioner: " + P->name() + " does not map between the problem's spaces");
    precond_ = std::move(P);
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
    if (!options_.mat_type.empty()) return options_.mat_type;
    char buf[64];
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsGetString(nullptr, options_.prefix.empty() ? nullptr : options_.prefix.c_str(),
                                       "-declib_mat_type", buf, sizeof(buf), &set));
    if (set) return buf;
    return problem_->is_single() ? MATAIJKOKKOS : MATNEST;
}

Mat LinearSolver::assemble_op(const MultiOperator& A) const
{
    const std::string type = mat_type();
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

void LinearSolver::eliminate(Mat A) const
{
    if (!has_essential_) return;
    MultiForm x(problem_->domain()), b(problem_->domain());
    apply_essential(*problem_->domain(), A, x, b);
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
    if (problem_->is_identity_problem() || (automatic && !problem_->composed() && problem_->op()->is_identity()))
        path_ = Path::Identity;
    else if (automatic && !problem_->composed() && problem_->op()->is_diagonal())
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
    DECLIB_PETSC(KSPSetInitialGuessNonzero(ksp_, options_.initial_guess_nonzero ? PETSC_TRUE : PETSC_FALSE));
    setup_matrices();
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp_, &pc));
    if (is_shell(pmat_)) {
        DECLIB_PETSC(PCSetType(pc, PCNONE));
    } else if (!problem_->is_single() && W->size() > 1) {
        DECLIB_PETSC(PCSetType(pc, PCFIELDSPLIT));
        for (std::size_t i = 0; i < W->size(); ++i) {
            IS is = W->global_is(i);
            DECLIB_PETSC(PCFieldSplitSetIS(pc, W->name(i).c_str(), is));
            DECLIB_PETSC(ISDestroy(&is));
        }
        if (problem_->schur_preconditioner()) {
            schur_mat_ = problem_->schur_preconditioner()->assemble(MATAIJKOKKOS);
            DECLIB_PETSC(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, schur_mat_));
        }
    }
    DECLIB_PETSC(KSPSetFromOptions(ksp_));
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
    if (P) {
        pmat_ = assemble_op(*P);
        eliminate(pmat_);
    } else {
        pmat_ = amat_;
        reference(pmat_);
    }
    if (!problem_->null_space().empty()) {
        MatNullSpace ns = make_null_space(comm_, problem_->null_space());
        DECLIB_PETSC(MatSetNullSpace(amat_, ns));
        DECLIB_PETSC(MatNullSpaceDestroy(&ns));
    }
    if (!problem_->transpose_null_space().empty()) {
        MatNullSpace ns = make_null_space(comm_, problem_->transpose_null_space());
        DECLIB_PETSC(MatSetTransposeNullSpace(amat_, ns));
        DECLIB_PETSC(MatNullSpaceDestroy(&ns));
    }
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
    if (has_essential_) {
        // Elimination changed the matrices; assemble them afresh.
        setup_matrices();
        return;
    }
    auto refill = [&](const MultiOperator& op, Mat M) {
        if (is_shell(M)) return;
        if (op.rows() == 1 && op.cols() == 1 && mat_type() != MATNEST && op.block(0, 0))
            op.block(0, 0)->assemble_into(M);
        else
            op.assemble_into(M);
    };
    if (!options_.matrix_free) refill(A, amat_);
    if (P) refill(*P, pmat_);
    DECLIB_PETSC(KSPSetOperators(ksp_, amat_, pmat_));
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
        return {};
    }
    refresh();
    if (path_ == Path::Diagonal) {
        DECLIB_PETSC(VecPointwiseDivide(x.global_vec(), b.global_vec(), diag_));
        if (has_essential_) set_essential_values(*W, x);
        return {};
    }

    // The right-hand side of the linear part: b - A(x0), where x0 carries the
    // essential values, the natural boundary data and exterior values of the
    // solution, and the constant part of an affine composed operator.
    MultiForm r = b.copy();
    bool lift = has_essential_ || problem_->composed();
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
    return solve_impl(bm, xm, {&x});
}

void LinearSolver::setup_transpose()
{
    const auto& A = *problem_->op();
    const auto& P = problem_->preconditioner();
    const std::string type = mat_type();
    auto assemble_t = [&](const MultiOperator& op) -> Mat {
        if (op.rows() == 1 && op.cols() == 1 && type != MATNEST && op.block(0, 0))
            return op.block(0, 0)->assemble_transpose(type.c_str());
        return op.assemble_transpose(type.c_str());
    };
    DECLIB_PETSC(KSPCreate(comm_, &ksp_t_));
    amat_t_ = options_.matrix_free ? transpose(problem_->op())->shell() : assemble_t(A);
    if (P) {
        pmat_t_ = assemble_t(*P);
    } else {
        pmat_t_ = amat_t_;
        reference(pmat_t_);
    }
    DECLIB_PETSC(KSPSetOperators(ksp_t_, amat_t_, pmat_t_));
    if (!options_.prefix.empty()) DECLIB_PETSC(KSPSetOptionsPrefix(ksp_t_, options_.prefix.c_str()));
    DECLIB_PETSC(KSPSetTolerances(ksp_t_, options_.rtol, options_.atol, PETSC_DEFAULT, options_.max_it));
    if (is_shell(pmat_t_)) {
        PC pc;
        DECLIB_PETSC(KSPGetPC(ksp_t_, &pc));
        DECLIB_PETSC(PCSetType(pc, PCNONE));
    }
    DECLIB_PETSC(KSPSetFromOptions(ksp_t_));
}

SolveResult LinearSolver::solve_transpose(const Form& b, Form& x)
{
    if (!problem_) throw Error("LinearSolver::solve_transpose: no problem set");
    if (problem_->domain()->size() != 1)
        throw TypeError("LinearSolver::solve_transpose: needs a single-form problem");
    if (has_essential_) throw Error("LinearSolver::solve_transpose: not implemented with essential conditions");
    if (!b.space().same_type_as(*problem_->domain()->component(0)) ||
        !x.space().same_type_as(*problem_->range()->component(0)))
        throw TypeError("LinearSolver::solve_transpose: forms do not match the transposed problem");
    if (path_ == Path::Identity) {
        if (b.global_vec() != x.global_vec()) DECLIB_PETSC(VecCopy(b.global_vec(), x.global_vec()));
        return {};
    }
    refresh();
    if (path_ == Path::Diagonal) {
        DECLIB_PETSC(VecPointwiseDivide(x.global_vec(), b.global_vec(), diag_));
        return {};
    }
#if PETSC_VERSION_GE(3, 26, 0)
    DECLIB_PETSC(KSPSolveTranspose(ksp_, const_cast<Form&>(b).global_vec(), x.global_vec()));
    return finish(ksp_);
#else
    // PETSc 3.22 crashes in PCApplyTranspose_BJacobi_Singleblock on Kokkos
    // vectors (VecPlaceArray on a block vector created without an array), so
    // solve with the assembled transpose instead.
    if (!ksp_t_) setup_transpose();
    DECLIB_PETSC(KSPSolve(ksp_t_, const_cast<Form&>(b).global_vec(), x.global_vec()));
    return finish(ksp_t_);
#endif
}

} // namespace declib
