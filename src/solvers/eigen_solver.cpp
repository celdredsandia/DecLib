#include "declib/solvers/eigen_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include <petscksp.h>
#if defined(DECLIB_HAVE_SLEPC)
#include <slepceps.h>
#endif

#include "declib/core/error.hpp"
#include "detail/petsc.hpp"

namespace declib {

// ---------------------------------------------------------------------------
// EigenProblem
// ---------------------------------------------------------------------------

EigenProblemPtr EigenProblem::create(OpPtr A, OpPtr B, EigenProblemType type)
{
    if (!A) throw TypeError("EigenProblem: the operator A is null");
    auto P = std::shared_ptr<EigenProblem>(new EigenProblem());
    P->single_ = dynamic_cast<const MultiOperator*>(A.get()) == nullptr;
    P->A_ = MultiOperator::from(std::move(A));
    P->type_ = type;
    const MultiSpacePtr& X = P->A_->domains();
    const MultiSpacePtr& Y = P->A_->ranges();
    if (X->size() != Y->size())
        throw TypeError("EigenProblem: A has " + std::to_string(Y->size()) + " block rows and " +
                        std::to_string(X->size()) + " block columns; an eigenvalue problem needs a square operator");
    for (std::size_t c = 0; c < X->size(); ++c)
        if (X->component(c)->global_size() != Y->component(c)->global_size())
            throw TypeError("EigenProblem: component " + std::to_string(c) + " of the range of A has " +
                            std::to_string(Y->component(c)->global_size()) + " values and of the domain " +
                            std::to_string(X->component(c)->global_size()) + "; they must have equal sizes");
    P->space_ = X;
    if (B) {
        P->B_ = MultiOperator::from(std::move(B));
        if (!P->B_->domains()->same_type_as(*X) || !P->B_->ranges()->same_type_as(*Y))
            throw TypeError("EigenProblem: B must have the domain and range spaces of A");
        for (std::size_t c = 0; c < X->size(); ++c) {
            bool vanishes = true;
            for (std::size_t j = 0; j < X->size() && vanishes; ++j)
                vanishes = !P->B_->block(c, j) && !P->B_->block(j, c);
            if (vanishes) P->constraints_.push_back(c);
        }
        if (P->constraints_.size() == X->size()) throw TypeError("EigenProblem: every block of B is null");
    }
    return P;
}

// ---------------------------------------------------------------------------
// EigenSolver
// ---------------------------------------------------------------------------

#if defined(DECLIB_HAVE_SLEPC)

namespace {

// Sets an option unless it is already set.
void default_option(const std::string& name, const char* value)
{
    PetscBool set = PETSC_FALSE;
    DECLIB_PETSC(PetscOptionsHasName(nullptr, nullptr, name.c_str(), &set));
    if (!set) DECLIB_PETSC(PetscOptionsSetValue(nullptr, name.c_str(), value));
}

// A direct solve by default: MUMPS (Cholesky for symmetric matrices) when
// PETSc has it, PETSc's LU on one rank, a redundant LU otherwise. The
// options under the KSP's prefix, read after this, override it.
void direct_defaults(KSP ksp, bool symmetric)
{
    DECLIB_PETSC(KSPSetType(ksp, KSPPREONLY));
    DECLIB_PETSC(KSPSetErrorIfNotConverged(ksp, PETSC_TRUE));
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp, &pc));
#if defined(PETSC_HAVE_MUMPS)
    DECLIB_PETSC(PCSetType(pc, symmetric ? PCCHOLESKY : PCLU));
    DECLIB_PETSC(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
#else
    (void)symmetric;
    PetscMPIInt size;
    DECLIB_PETSC(MPI_Comm_size(PetscObjectComm(reinterpret_cast<PetscObject>(ksp)), &size));
    // PETSc's own LU is sequential; PCREDUNDANT gathers the matrix and
    // factors it with LU on every rank.
    DECLIB_PETSC(PCSetType(pc, size == 1 ? PCLU : PCREDUNDANT));
#endif
}

// After the options are read: when the factorization is MUMPS's, default
// pivoting threshold and workspace for it. Symmetric quasi-definite
// matrices ([-M, C; C^T, K], as mixed pencils shifted below their spectrum
// give) have an LDL^T factorization for every symmetric ordering. MUMPS's
// default threshold pivoting (0.01) delays the pivots of the -M block,
// whose entries are O(h^2) smaller than their neighbours, until its
// workspace overflows; a tiny threshold keeps the ordering (exactly 0 turns
// pivoting off, which gave NaNs with MUMPS's default scaling in 3D), and the
// few delayed pivots left need more workspace than the default estimate in
// parallel. MUMPS reads them when it factors.
void mumps_defaults(KSP ksp)
{
    PC pc;
    DECLIB_PETSC(KSPGetPC(ksp, &pc));
    PetscBool factor = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompareAny(reinterpret_cast<PetscObject>(pc), &factor, PCLU, PCCHOLESKY, ""));
    if (!factor) return;
    MatSolverType type = nullptr;
    DECLIB_PETSC(PCFactorGetMatSolverType(pc, &type));
    if (!type || std::string(type) != MATSOLVERMUMPS) return;
    const char* prefix = nullptr;
    DECLIB_PETSC(KSPGetOptionsPrefix(ksp, &prefix));
    const std::string pre = prefix ? prefix : "";
    default_option("-" + pre + "mat_mumps_cntl_1", "1e-6");
    default_option("-" + pre + "mat_mumps_icntl_14", "200");
}

// MATAIJ, so that PETSc's own and the external factorizations take it.
Mat plain_aij(Mat M)
{
    PetscBool kokkos = PETSC_FALSE;
    DECLIB_PETSC(PetscObjectTypeCompareAny(reinterpret_cast<PetscObject>(M), &kokkos, MATSEQAIJKOKKOS,
                                           MATMPIAIJKOKKOS, MATAIJKOKKOS, ""));
    if (kokkos) DECLIB_PETSC(MatConvert(M, MATAIJ, MAT_INPLACE_MATRIX, &M));
    return M;
}

// Puts explicit (zero) diagonal entries where M has none: PETSc's own LU
// needs them, and A - sigma B with sigma = 0 is A itself.
void add_diagonal(Mat M)
{
    DECLIB_PETSC(MatSetOption(M, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    Vec z;
    DECLIB_PETSC(MatCreateVecs(M, &z, nullptr));
    DECLIB_PETSC(VecSet(z, 0));
    DECLIB_PETSC(MatDiagonalSet(M, z, ADD_VALUES));
    DECLIB_PETSC(VecDestroy(&z));
}

// ||M - M^T|| <= 1e-10 ||M|| in the Frobenius norm. MatIsSymmetric would also
// require equal nonzero patterns, which entries at round-off size stored on one
// side of the diagonal only break.
bool is_symmetric(Mat M)
{
    PetscReal norm, difference;
    DECLIB_PETSC(MatNorm(M, NORM_FROBENIUS, &norm));
    Mat T;
    DECLIB_PETSC(MatTranspose(M, MAT_INITIAL_MATRIX, &T));
    DECLIB_PETSC(MatAXPY(T, -1, M, DIFFERENT_NONZERO_PATTERN));
    DECLIB_PETSC(MatNorm(T, NORM_FROBENIUS, &difference));
    DECLIB_PETSC(MatDestroy(&T));
    return difference <= 1e-10 * norm;
}

// True when M has no off-diagonal entries (relative to its Frobenius norm).
bool is_diagonal(Mat M)
{
    Vec d;
    DECLIB_PETSC(MatCreateVecs(M, &d, nullptr));
    DECLIB_PETSC(MatGetDiagonal(M, d));
    PetscReal nd, nm;
    DECLIB_PETSC(VecNorm(d, NORM_2, &nd));
    DECLIB_PETSC(MatNorm(M, NORM_FROBENIUS, &nm));
    DECLIB_PETSC(VecDestroy(&d));
    return nm * nm - nd * nd <= 1e-26 * nm * nm;
}

// SLEPc classes need SlepcInitialize(); after PetscInitialize() it only
// initializes SLEPc, and SlepcFinalize() then leaves PETSc running. The
// finalization runs inside PetscFinalize().
PetscErrorCode finalize_slepc()
{
    PetscBool done = PETSC_FALSE;
    PetscFunctionBeginUser;
    PetscCall(SlepcFinalized(&done));
    if (!done) PetscCall(SlepcFinalize());
    PetscFunctionReturn(PETSC_SUCCESS);
}

void ensure_slepc()
{
    PetscBool initialized = PETSC_FALSE;
    DECLIB_PETSC(SlepcInitialized(&initialized));
    if (initialized) return;
    DECLIB_PETSC(SlepcInitializeNoArguments());
    DECLIB_PETSC(PetscRegisterFinalize(finalize_slepc));
}

} // namespace

struct EigenSolver::Impl {
    IS free = nullptr;      // free values, in the monolithic numbering of the space
    Mat A = nullptr;        // A on the free values
    Mat B = nullptr;        // B on the free values (null for a standard problem)
    PetscObjectState key_a = 0, key_b = 0;
    bool assembled = false;
    bool hermitian = true;

    // Mixed pencils: T y = [(A - sigma B)^{-1} B y]_u on the free values of
    // the components where B is nonzero.
    bool mixed = false;
    Real sigma = 0;
    IS urows = nullptr; // those values, in the numbering of the free values
    Mat Buu = nullptr;
    Mat S = nullptr; // A - sigma B on the free values
    KSP ksp = nullptr;
    Mat shell = nullptr;
    Vec rhs = nullptr, sol = nullptr, bu = nullptr, tu = nullptr;

    // Largest real part of a large non-Hermitian problem: e^{tau A}, as `segments` Taylor polynomials of tau A / segments,
    // whose norm is at most 4 (truncated at 4^25 / 25! = 7e-11). A polynomial of A has the eigenvectors of A exactly.
    static constexpr int taylor_degree = 24;
    Mat exponential = nullptr;
    Vec term = nullptr, next = nullptr;
    PetscReal norm = 0;
    Real segment = 0;
    PetscInt segments = 1;

    EPS eps = nullptr;
    struct Pair {
        Real re, im, dist; // dist: the order of the wanted ones, from the target or -re
        PetscInt index;
    };
    std::vector<Pair> pairs; // the returned pairs of eps, in order

    ~Impl() { clear(); }

    void clear()
    {
        EPSDestroy(&eps);
        ISDestroy(&free);
        MatDestroy(&A);
        MatDestroy(&B);
        ISDestroy(&urows);
        MatDestroy(&Buu);
        MatDestroy(&S);
        KSPDestroy(&ksp);
        MatDestroy(&shell);
        MatDestroy(&exponential);
        VecDestroy(&term);
        VecDestroy(&next);
        VecDestroy(&rhs);
        VecDestroy(&sol);
        VecDestroy(&bu);
        VecDestroy(&tu);
        pairs.clear();
        assembled = false;
    }

    // t = T y (Hermitian: z = B_uu T y, the symmetric operator of the pencil (B_uu T, B_uu)).
    static PetscErrorCode mult(Mat M, Vec y, Vec z)
    {
        Impl* m;
        PetscFunctionBeginUser;
        PetscCall(MatShellGetContext(M, &m));
        PetscCall(m->apply_t(y, m->hermitian ? m->tu : z));
        if (m->hermitian) PetscCall(MatMult(m->Buu, m->tu, z));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    // z = e^{tau A} y.
    static PetscErrorCode propagate(Mat M, Vec y, Vec z)
    {
        Impl* m;
        PetscFunctionBeginUser;
        PetscCall(MatShellGetContext(M, &m));
        PetscCall(VecCopy(y, z));
        for (PetscInt s = 0; s < m->segments; ++s) {
            PetscCall(VecCopy(z, m->term));
            for (int k = 1; k <= taylor_degree; ++k) {
                PetscCall(MatMult(m->A, m->term, m->next));
                PetscCall(VecScale(m->next, m->segment / k));
                PetscCall(VecAXPY(z, 1, m->next));
                std::swap(m->term, m->next);
            }
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    // t = T y = [(A - sigma B)^{-1} E B_uu y]_u; leaves the full solution in sol.
    PetscErrorCode apply_t(Vec y, Vec t)
    {
        PetscFunctionBeginUser;
        PetscCall(MatMult(Buu, y, bu));
        PetscCall(VecSet(rhs, 0));
        PetscCall(VecISCopy(rhs, urows, SCATTER_FORWARD, bu));
        PetscCall(KSPSolve(ksp, rhs, sol));
        PetscCall(VecISCopy(sol, urows, SCATTER_REVERSE, t));
        PetscFunctionReturn(PETSC_SUCCESS);
    }
};

EigenSolver::EigenSolver(MPI_Comm comm, EigenSolverOptions options)
    : options_(std::move(options)), comm_(comm), impl_(std::make_unique<Impl>())
{
    ensure_slepc();
}

EigenSolver::~EigenSolver() = default;

bool EigenSolver::available() noexcept { return true; }

PetscObject EigenSolver::eps() const noexcept { return reinterpret_cast<PetscObject>(impl_->eps); }

void EigenSolver::set_problem(EigenProblemPtr problem)
{
    if (!problem) throw Error("EigenSolver::set_problem: the problem is null");
    problem_ = std::move(problem);
    result_ = {};
    impl_->clear();
    const EigenProblem& P = *problem_;
    Impl& m = *impl_;
    m.hermitian = P.hermitian();
    m.mixed = P.is_mixed();
    m.sigma = options_.target;
    const bool rightmost = options_.which == EigenWhich::LargestReal;
    if (rightmost && m.mixed) throw TypeError("EigenSolver: LargestReal does not take a mixed pencil (B vanishes on a component)");

    Mat A = plain_aij(P.op()->assemble(MATAIJ));
    m.key_a = P.op()->cache_key();
    PetscInt r0, r1;
    DECLIB_PETSC(MatGetOwnershipRange(A, &r0, &r1));
    if (options_.essential_conditions) {
        IS essential = P.space()->essential_is();
        IS sorted;
        DECLIB_PETSC(ISDuplicate(essential, &sorted));
        DECLIB_PETSC(ISSort(sorted));
        DECLIB_PETSC(ISComplement(sorted, r0, r1, &m.free));
        DECLIB_PETSC(ISDestroy(&sorted));
        DECLIB_PETSC(ISDestroy(&essential));
    } else {
        DECLIB_PETSC(ISCreateStride(comm_, r1 - r0, r0, 1, &m.free));
    }
    DECLIB_PETSC(MatCreateSubMatrix(A, m.free, m.free, MAT_INITIAL_MATRIX, &m.A));
    DECLIB_PETSC(MatDestroy(&A));
    add_diagonal(m.A);
    if (P.mass()) {
        Mat B = plain_aij(P.mass()->assemble(MATAIJ));
        m.key_b = P.mass()->cache_key();
        DECLIB_PETSC(MatCreateSubMatrix(B, m.free, m.free, MAT_INITIAL_MATRIX, &m.B));
        DECLIB_PETSC(MatDestroy(&B));
    }
    if (m.hermitian && options_.check_symmetry) {
        if (!is_symmetric(m.A))
            throw TypeError("EigenSolver: the problem is declared Hermitian, but A (on the values that the essential "
                            "conditions leave free) is not symmetric; declare it NonHermitian");
        if (m.B && !is_symmetric(m.B))
            throw TypeError("EigenSolver: the problem is declared Hermitian, but B (on the values that the essential "
                            "conditions leave free) is not symmetric; declare it NonHermitian");
    }
    PetscInt n;
    DECLIB_PETSC(MatGetSize(m.A, &n, nullptr));
    result_.size = n;
    result_.solver_size = n;
    result_.mixed = m.mixed;

    if (rightmost && !m.hermitian && n > options_.dense_size) {
        if (m.B)
            throw TypeError("EigenSolver: LargestReal takes a non-Hermitian problem with an operator B only up to dense_size (" +
                            std::to_string(options_.dense_size) + ") values; this one has " + std::to_string(n));
        DECLIB_PETSC(MatNorm(m.A, NORM_INFINITY, &m.norm));
        const Real time = options_.time > 0 ? options_.time : (m.norm > 0 ? 30 / m.norm : 1);
        m.segments = std::max<PetscInt>(1, static_cast<PetscInt>(std::ceil(time * m.norm / 4)));
        m.segment = time / static_cast<Real>(m.segments);
        DECLIB_PETSC(MatCreateVecs(m.A, &m.term, nullptr));
        DECLIB_PETSC(VecDuplicate(m.term, &m.next));
        PetscInt nl;
        DECLIB_PETSC(MatGetLocalSize(m.A, &nl, nullptr));
        DECLIB_PETSC(MatCreateShell(comm_, nl, nl, n, n, &m, &m.exponential));
        DECLIB_PETSC(MatShellSetOperation(m.exponential, MATOP_MULT, reinterpret_cast<void (*)(void)>(&Impl::propagate)));
    }

    if (m.mixed) {
        // The free values of the components where B is nonzero, in the
        // numbering of the free values.
        Vec mask, sub;
        DECLIB_PETSC(MatCreateVecs(m.A, &sub, nullptr));
        MultiForm full(P.space());
        DECLIB_PETSC(VecSet(full.global_vec(), 0));
        const auto& cons = P.constraint_components();
        for (std::size_t c = 0; c < P.space()->size(); ++c) {
            if (std::find(cons.begin(), cons.end(), c) != cons.end()) continue;
            IS is = P.space()->global_is(c);
            DECLIB_PETSC(VecISSet(full.global_vec(), is, 1));
            DECLIB_PETSC(ISDestroy(&is));
        }
        mask = full.global_vec();
        Vec t;
        DECLIB_PETSC(VecGetSubVector(mask, m.free, &t));
        DECLIB_PETSC(VecCopy(t, sub));
        DECLIB_PETSC(VecRestoreSubVector(mask, m.free, &t));
        PetscInt lo, nloc;
        DECLIB_PETSC(VecGetOwnershipRange(sub, &lo, nullptr));
        DECLIB_PETSC(VecGetLocalSize(sub, &nloc));
        std::vector<PetscInt> rows;
        const PetscScalar* a;
        DECLIB_PETSC(VecGetArrayRead(sub, &a));
        for (PetscInt i = 0; i < nloc; ++i)
            if (PetscRealPart(a[i]) != 0) rows.push_back(lo + i);
        DECLIB_PETSC(VecRestoreArrayRead(sub, &a));
        DECLIB_PETSC(VecDestroy(&sub));
        DECLIB_PETSC(ISCreateGeneral(comm_, static_cast<PetscInt>(rows.size()), rows.data(), PETSC_COPY_VALUES,
                                     &m.urows));
        DECLIB_PETSC(MatCreateSubMatrix(m.B, m.urows, m.urows, MAT_INITIAL_MATRIX, &m.Buu));

        // A - sigma B, factored once.
        DECLIB_PETSC(MatDuplicate(m.A, MAT_COPY_VALUES, &m.S));
        if (m.sigma != 0) DECLIB_PETSC(MatAXPY(m.S, -m.sigma, m.B, DIFFERENT_NONZERO_PATTERN));
        DECLIB_PETSC(KSPCreate(comm_, &m.ksp));
        const std::string st = options_.prefix + "st_";
        DECLIB_PETSC(KSPSetOptionsPrefix(m.ksp, st.c_str()));
        DECLIB_PETSC(KSPSetOperators(m.ksp, m.S, m.S));
        direct_defaults(m.ksp, m.hermitian);
        DECLIB_PETSC(KSPSetFromOptions(m.ksp));
        mumps_defaults(m.ksp);
        DECLIB_PETSC(MatCreateVecs(m.S, &m.sol, &m.rhs));
        DECLIB_PETSC(MatCreateVecs(m.Buu, &m.bu, &m.tu));

        PetscInt nu, Nu;
        DECLIB_PETSC(VecGetLocalSize(m.bu, &nu));
        DECLIB_PETSC(VecGetSize(m.bu, &Nu));
        DECLIB_PETSC(MatCreateShell(comm_, nu, nu, Nu, Nu, &m, &m.shell));
        DECLIB_PETSC(MatShellSetOperation(m.shell, MATOP_MULT, reinterpret_cast<void (*)(void)>(&Impl::mult)));
        if (m.hermitian) DECLIB_PETSC(MatSetOption(m.shell, MAT_SYMMETRIC, PETSC_TRUE));
        result_.solver_size = Nu;
    }
    m.assembled = true;
}

const EigenResult& EigenSolver::solve()
{
    if (!problem_) throw Error("EigenSolver::solve: no problem was set");
    const EigenProblem& P = *problem_;
    if (P.op()->cache_key() != impl_->key_a || (P.mass() && P.mass()->cache_key() != impl_->key_b) ||
        options_.target != impl_->sigma)
        set_problem(problem_);
    Impl& m = *impl_;
    const PetscInt count = std::max<PetscInt>(options_.count, 1);
    const PetscInt nmax = result_.solver_size;
    if (count > nmax)
        throw Error("EigenSolver: " + std::to_string(count) + " eigenpairs were asked for, but the problem has " +
                    std::to_string(nmax) + " values");
    const Real sigma = options_.target;
    const Real tol = options_.multiplicity_tol;
    const bool rightmost = options_.which == EigenWhich::LargestReal;

    auto make_eps = [&](PetscInt nev) {
        EPS e;
        DECLIB_PETSC(EPSCreate(comm_, &e));
        DECLIB_PETSC(EPSSetOptionsPrefix(e, options_.prefix.c_str()));
        ST st;
        DECLIB_PETSC(EPSGetST(e, &st));
        KSP k;
        DECLIB_PETSC(STGetKSP(st, &k));
        if (m.mixed) {
            DECLIB_PETSC(EPSSetOperators(e, m.shell, m.hermitian ? m.Buu : nullptr));
            DECLIB_PETSC(EPSSetProblemType(e, m.hermitian ? EPS_GHEP : EPS_NHEP));
            DECLIB_PETSC(EPSSetWhichEigenpairs(e, EPS_LARGEST_MAGNITUDE));
            // The operator is already inverted: no spectral transformation.
            // The ST's own solve is with B_uu (Hermitian only), prefix <prefix>mass_.
            DECLIB_PETSC(STSetType(st, STSHIFT));
            DECLIB_PETSC(STSetShift(st, 0));
            const std::string mass = options_.prefix + "mass_";
            DECLIB_PETSC(KSPSetOptionsPrefix(k, mass.c_str()));
            if (m.hermitian && is_diagonal(m.Buu)) {
                DECLIB_PETSC(KSPSetType(k, KSPPREONLY));
                PC pc;
                DECLIB_PETSC(KSPGetPC(k, &pc));
                DECLIB_PETSC(PCSetType(pc, PCJACOBI));
            } else {
                direct_defaults(k, true);
            }
        } else if (m.exponential) {
            DECLIB_PETSC(EPSSetOperators(e, m.exponential, nullptr));
            DECLIB_PETSC(EPSSetProblemType(e, EPS_NHEP));
            DECLIB_PETSC(EPSSetWhichEigenpairs(e, EPS_LARGEST_MAGNITUDE));
        } else {
            DECLIB_PETSC(EPSSetOperators(e, m.A, m.B));
            EPSProblemType type =
                m.hermitian ? (m.B ? EPS_GHEP : EPS_HEP) : (m.B ? EPS_GNHEP : EPS_NHEP);
            DECLIB_PETSC(EPSSetProblemType(e, type));
            if (rightmost) {
                DECLIB_PETSC(EPSSetWhichEigenpairs(e, EPS_LARGEST_REAL));
                if (!m.hermitian) DECLIB_PETSC(EPSSetType(e, EPSLAPACK));
            } else {
                DECLIB_PETSC(EPSSetWhichEigenpairs(e, EPS_TARGET_MAGNITUDE));
                DECLIB_PETSC(EPSSetTarget(e, sigma));
                DECLIB_PETSC(STSetType(st, STSINVERT));
            }
            if (!rightmost || m.B) direct_defaults(k, m.hermitian);
        }
        DECLIB_PETSC(EPSSetDimensions(e, nev, PETSC_DETERMINE, PETSC_DETERMINE));
        DECLIB_PETSC(EPSSetTolerances(e, options_.tol, options_.max_it));
        DECLIB_PETSC(EPSSetFromOptions(e));
        mumps_defaults(k);
        return e;
    };
    // The eigenvalue of the pencil for pair i of e; false for an infinite one.
    auto pair = [&](EPS e, PetscInt i, Impl::Pair& p) {
        PetscScalar a, b;
        DECLIB_PETSC(EPSGetEigenvalue(e, i, &a, &b));
        Real re = PetscRealPart(a), im = PetscRealPart(b);
        if (m.mixed) {
            const Real r2 = re * re + im * im;
            if (r2 == 0) return false;
            re = sigma + re / r2;
            im = -im / r2;
        }
        if (m.exponential) {
            // The Rayleigh quotient of A: the eigenvalue e^{tau lambda} leaves Im lambda open up to 2 pi / tau.
            Vec x[4]; // x_r, x_i, A x_r, A x_i
            DECLIB_PETSC(MatCreateVecs(m.A, &x[0], nullptr));
            for (int j = 1; j < 4; ++j) DECLIB_PETSC(VecDuplicate(x[0], &x[j]));
            DECLIB_PETSC(EPSGetEigenvector(e, i, x[0], x[1]));
            PetscScalar rr, ii, ar, ai, br, bi;
            DECLIB_PETSC(VecDot(x[0], x[0], &rr));
            DECLIB_PETSC(VecDot(x[1], x[1], &ii));
            DECLIB_PETSC(MatMult(m.A, x[0], x[2]));
            DECLIB_PETSC(MatMult(m.A, x[1], x[3]));
            DECLIB_PETSC(VecDot(x[2], x[0], &ar));
            DECLIB_PETSC(VecDot(x[3], x[1], &ai));
            DECLIB_PETSC(VecDot(x[3], x[0], &br));
            DECLIB_PETSC(VecDot(x[2], x[1], &bi));
            const Real size = PetscRealPart(rr + ii);
            re = PetscRealPart(ar + ai) / size;
            im = PetscRealPart(br - bi) / size;
            // A x - lambda x
            DECLIB_PETSC(VecAXPBYPCZ(x[2], -re, im, 1, x[0], x[1]));
            DECLIB_PETSC(VecAXPBYPCZ(x[3], -im, -re, 1, x[0], x[1]));
            PetscReal r0, r1;
            DECLIB_PETSC(VecNorm(x[2], NORM_2, &r0));
            DECLIB_PETSC(VecNorm(x[3], NORM_2, &r1));
            for (Vec& v : x) DECLIB_PETSC(VecDestroy(&v));
            if (!(std::hypot(r0, r1) <= std::max<Real>(1e-7, 100 * options_.tol) * m.norm * std::sqrt(size))) return false;
        }
        if (m.hermitian) im = 0;
        p = {re, im, rightmost ? -re : std::hypot(re - sigma, im), i};
        return std::isfinite(re) && std::isfinite(im);
    };
    auto collect = [&](EPS e) {
        PetscInt nconv;
        DECLIB_PETSC(EPSGetConverged(e, &nconv));
        std::vector<Impl::Pair> out;
        for (PetscInt i = 0; i < nconv; ++i) {
            Impl::Pair p{};
            if (pair(e, i, p)) out.push_back(p);
        }
        std::sort(out.begin(), out.end(), [](const Impl::Pair& x, const Impl::Pair& y) {
            if (x.dist != y.dist) return x.dist < y.dist;
            if (x.re != y.re) return x.re < y.re;
            return x.im < y.im;
        });
        return out;
    };
    auto iterations = [&](EPS e) {
        PetscInt its;
        DECLIB_PETSC(EPSGetIterationNumber(e, &its));
        return its;
    };
    // How many of the sorted pairs are wanted: count, and every pair as
    // near the target as the last of them.
    auto wanted = [&](const std::vector<Impl::Pair>& ps) {
        std::size_t w = std::min(ps.size(), static_cast<std::size_t>(count));
        if (w == 0 || !options_.complete_eigenspaces) return w;
        const Impl::Pair& last = ps[w - 1];
        const Real scale = tol * std::max<Real>(1, std::hypot(last.re, last.im));
        while (w < ps.size() && ps[w].dist - last.dist <= scale) ++w;
        return w;
    };

    result_.iterations = 0;
    result_.attempts = 0;
    DECLIB_PETSC(EPSDestroy(&m.eps));
    std::vector<Impl::Pair> pairs;
    std::size_t nwant = 0;
    PetscInt nev = std::min<PetscInt>(2 * count + 4, nmax);
    for (int attempt = 0;; ++attempt) {
        DECLIB_PETSC(EPSDestroy(&m.eps));
        m.eps = make_eps(nev);
        DECLIB_PETSC(EPSSolve(m.eps));
        ++result_.attempts;
        result_.iterations += iterations(m.eps);
        DECLIB_PETSC(EPSGetConverged(m.eps, &result_.converged));
        pairs = collect(m.eps);
        nwant = wanted(pairs);
        const bool last_try = attempt + 1 >= options_.max_attempts || nev == nmax;
        if (last_try) break;
        // Too few pairs, or the last wanted eigenspace may go on past the
        // pairs found: ask for more.
        if (nwant < static_cast<std::size_t>(count) ||
            (options_.complete_eigenspaces && nwant == pairs.size())) {
            nev = std::min<PetscInt>(2 * nev, nmax);
            continue;
        }
        if (!m.hermitian || !options_.check_multiplicity) break;

        // Look for a missed copy: deflate everything found below a cutoff in
        // the first gap above the wanted pairs, and solve again from a fresh
        // start. A missed copy is then the nearest remaining eigenvalue,
        // which Krylov-Schur does not miss.
        const Impl::Pair& top = pairs[nwant - 1];
        const Real scale = std::max<Real>(1, std::abs(top.re));
        const Real next = nwant < pairs.size() ? pairs[nwant].dist : top.dist + 1e-3 * scale;
        const Real cutoff = (top.dist + next) / 2;
        std::vector<Vec> below;
        for (const auto& p : pairs) {
            if (p.dist >= cutoff) break;
            Vec v;
            DECLIB_PETSC(MatCreateVecs(m.mixed ? m.shell : m.A, &v, nullptr));
            DECLIB_PETSC(EPSGetEigenvector(m.eps, p.index, v, nullptr));
            below.push_back(v);
        }
        bool missed = false;
        if (static_cast<PetscInt>(below.size()) < nmax) {
            EPS check = make_eps(std::min<PetscInt>(4, nmax - static_cast<PetscInt>(below.size())));
            DECLIB_PETSC(EPSSetDeflationSpace(check, static_cast<PetscInt>(below.size()), below.data()));
            DECLIB_PETSC(EPSSolve(check));
            result_.iterations += iterations(check);
            for (const auto& p : collect(check))
                if (p.dist < cutoff) missed = true;
            DECLIB_PETSC(EPSDestroy(&check));
        }
        for (auto& v : below) DECLIB_PETSC(VecDestroy(&v));
        if (!missed) break;
        nev = std::min<PetscInt>(2 * nev, nmax);
    }

    if (nwant < static_cast<std::size_t>(count) && options_.throw_if_not_converged)
        throw Error("EigenSolver: " + std::to_string(nwant) + " of " + std::to_string(count) +
                    " wanted eigenpairs converged (" + std::to_string(result_.attempts) +
                    " solves); raise max_it or change the eigensolver options");
    pairs.resize(nwant);
    m.pairs = pairs;
    result_.eigenvalues.clear();
    result_.imaginary.clear();
    for (const auto& p : pairs) {
        result_.eigenvalues.push_back(p.re);
        result_.imaginary.push_back(p.im);
    }
    return result_;
}

void EigenSolver::eigenvector(std::size_t i, MultiForm& re, MultiForm* im) const
{
    if (i >= result_.eigenvalues.size())
        throw Error("EigenSolver::eigenvector: index " + std::to_string(i) + " out of range (" +
                    std::to_string(result_.eigenvalues.size()) + " eigenpairs)");
    if (!re.space().same_type_as(*problem_->space()) || (im && !im->space().same_type_as(*problem_->space())))
        throw TypeError("EigenSolver::eigenvector: the forms are not in the space of the problem");
    const Impl& m = *impl_;
    const Impl::Pair& p = m.pairs[i];
    Vec xr, xi;
    DECLIB_PETSC(MatCreateVecs(m.A, &xr, nullptr));
    DECLIB_PETSC(VecDuplicate(xr, &xi));
    if (m.mixed) {
        Vec yr, yi, zr;
        DECLIB_PETSC(MatCreateVecs(m.Buu, &yr, nullptr));
        DECLIB_PETSC(VecDuplicate(yr, &yi));
        DECLIB_PETSC(EPSGetEigenvector(m.eps, p.index, yr, yi));
        // x = (lambda - sigma) (A - sigma B)^{-1} E B_uu y, in complex arithmetic.
        const Real c = p.re - m.sigma, d = p.im;
        Impl& mm = const_cast<Impl&>(m);
        DECLIB_PETSC(mm.apply_t(yr, mm.tu));
        DECLIB_PETSC(VecDuplicate(mm.sol, &zr));
        DECLIB_PETSC(VecCopy(mm.sol, zr));
        DECLIB_PETSC(VecSet(xi, 0));
        if (d != 0) {
            DECLIB_PETSC(mm.apply_t(yi, mm.tu)); // sol = z_i
            DECLIB_PETSC(VecAXPBYPCZ(xi, c, d, 0, mm.sol, zr)); // c z_i + d z_r
        }
        DECLIB_PETSC(VecAXPBY(xr, c, 0, zr));                   // c z_r
        if (d != 0) DECLIB_PETSC(VecAXPY(xr, -d, mm.sol));      // - d z_i
        DECLIB_PETSC(VecDestroy(&zr));
        DECLIB_PETSC(VecDestroy(&yr));
        DECLIB_PETSC(VecDestroy(&yi));
    } else {
        DECLIB_PETSC(EPSGetEigenvector(m.eps, p.index, xr, xi));
        if (m.hermitian) DECLIB_PETSC(VecSet(xi, 0));
    }
    DECLIB_PETSC(VecSet(re.global_vec(), 0));
    DECLIB_PETSC(VecISCopy(re.global_vec(), m.free, SCATTER_FORWARD, xr));
    if (im) {
        DECLIB_PETSC(VecSet(im->global_vec(), 0));
        DECLIB_PETSC(VecISCopy(im->global_vec(), m.free, SCATTER_FORWARD, xi));
    }
    DECLIB_PETSC(VecDestroy(&xr));
    DECLIB_PETSC(VecDestroy(&xi));
}

#else // DECLIB_HAVE_SLEPC

struct EigenSolver::Impl {};

namespace {
[[noreturn]] void no_slepc()
{
    throw Error("EigenSolver: DecLib++ was built without SLEPc; configure PETSc with --download-slepc and DecLib++ "
                "with -DDECLIB_ENABLE_SLEPC=ON");
}
} // namespace

EigenSolver::EigenSolver(MPI_Comm comm, EigenSolverOptions options)
    : options_(std::move(options)), comm_(comm), impl_(std::make_unique<Impl>())
{
}

EigenSolver::~EigenSolver() = default;

bool EigenSolver::available() noexcept { return false; }

PetscObject EigenSolver::eps() const noexcept { return nullptr; }

void EigenSolver::set_problem(EigenProblemPtr) { no_slepc(); }

const EigenResult& EigenSolver::solve() { no_slepc(); }

void EigenSolver::eigenvector(std::size_t, MultiForm&, MultiForm*) const { no_slepc(); }

#endif // DECLIB_HAVE_SLEPC

Real EigenSolver::eigenvalue(std::size_t i) const
{
    if (i >= result_.eigenvalues.size())
        throw Error("EigenSolver::eigenvalue: index " + std::to_string(i) + " out of range (" +
                    std::to_string(result_.eigenvalues.size()) + " eigenpairs)");
    return result_.eigenvalues[i];
}

void EigenSolver::eigenvector(std::size_t i, Form& re, Form* im) const
{
    if (!problem_ || problem_->space()->size() != 1)
        throw TypeError("EigenSolver::eigenvector: the problem is on multi-forms; pass MultiForms");
    MultiForm r(problem_->space());
    if (im) {
        MultiForm s(problem_->space());
        eigenvector(i, r, &s);
        DECLIB_PETSC(VecCopy(s[0].global_vec(), im->global_vec()));
    } else {
        eigenvector(i, r, nullptr);
    }
    DECLIB_PETSC(VecCopy(r[0].global_vec(), re.global_vec()));
}

} // namespace declib
