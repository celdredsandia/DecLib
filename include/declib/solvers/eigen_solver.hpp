/**
 * @file eigen_solver.hpp
 * @brief Eigenvalue problems \f$A x = \lambda B x\f$ (EigenProblem) and their solution with SLEPc (EigenSolver).
 */
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <petscsys.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/multi_operator.hpp"

namespace declib {

/// @brief Whether the pencil is symmetric (and \f$B\f$ positive definite where it is not zero).
enum class EigenProblemType {
    Hermitian,   ///< \f$A\f$ and \f$B\f$ symmetric, \f$B\f$ positive (semi-)definite: real eigenvalues (`EPS_HEP`, `EPS_GHEP`).
    NonHermitian ///< Anything else: complex eigenvalues in conjugate pairs (`EPS_NHEP`, `EPS_GNHEP`).
};

class EigenProblem;

/// @brief Shared pointer to an EigenProblem.
using EigenProblemPtr = std::shared_ptr<EigenProblem>;

/**
 * @brief The data of an eigenvalue problem \f$A x = \lambda x\f$ or
 *        \f$A x = \lambda B x\f$: what to solve, not how.
 *
 * \f$A\f$ and \f$B\f$ are LinearOperator%s on forms or MultiOperator%s on
 * multi-forms, with the same domain and with ranges of the same sizes as
 * the domain, component by component (the range may be a dual space, as
 * for \f$B = \star\f$).
 *
 * **Essential conditions** of the domain spaces (FormSpace::with_essential())
 * are homogeneous for an eigenvalue problem: the eigenvectors vanish on the
 * constrained values. EigenSolver restricts both matrices to the free values
 * (`MatCreateSubMatrix`), which, unlike zeroing the rows and columns with a
 * unit diagonal, adds no spurious eigenvalue.
 *
 * **Mixed pencils.** When \f$B\f$ vanishes on some components (their
 * diagonal block and every block in their rows and columns is null), the
 * pencil has infinite eigenvalues there, as for the mixed Hodge Laplacian
 * \f$\begin{pmatrix} -M & D^T W \\ W D & K \end{pmatrix}
 * \begin{pmatrix} \sigma \\ u \end{pmatrix}
 * = \lambda \begin{pmatrix} 0 & 0 \\ 0 & W \end{pmatrix}
 * \begin{pmatrix} \sigma \\ u \end{pmatrix}\f$.
 * constraint_components() names them, and EigenSolver solves on the other
 * components only, where the infinite eigenvalues never appear.
 */
class EigenProblem {
public:
    /**
     * @brief The problem \f$A x = \lambda B x\f$, or \f$A x = \lambda x\f$ when @p B is null.
     * @throws TypeError if a range differs in size from the domain, if
     *         \f$B\f$ has other spaces than \f$A\f$, or if \f$B\f$ is a block
     *         operator that vanishes everywhere.
     */
    [[nodiscard]] static EigenProblemPtr create(OpPtr A, OpPtr B = nullptr,
                                                EigenProblemType type = EigenProblemType::Hermitian);

    /// @brief The space of the eigenvectors (the domain of \f$A\f$; one component for a problem on forms).
    [[nodiscard]] const MultiSpacePtr& space() const noexcept { return space_; }

    /// @brief \f$A\f$ as a block operator (1x1 for a problem on forms).
    [[nodiscard]] const MultiOpPtr& op() const noexcept { return A_; }

    /// @brief \f$B\f$ as a block operator, or null for a standard problem.
    [[nodiscard]] const MultiOpPtr& mass() const noexcept { return B_; }

    /// @brief The type given to create().
    [[nodiscard]] EigenProblemType type() const noexcept { return type_; }

    /// @brief True for EigenProblemType::Hermitian.
    [[nodiscard]] bool hermitian() const noexcept { return type_ == EigenProblemType::Hermitian; }

    /// @brief True when \f$A\f$ is an operator on forms (eigenvectors are Form%s).
    [[nodiscard]] bool is_single() const noexcept { return single_; }

    /// @brief The components on which \f$B\f$ vanishes (empty for a standard problem or a definite \f$B\f$).
    [[nodiscard]] const std::vector<std::size_t>& constraint_components() const noexcept { return constraints_; }

    /// @brief True when constraint_components() is not empty.
    [[nodiscard]] bool is_mixed() const noexcept { return !constraints_.empty(); }

private:
    EigenProblem() = default;

    MultiSpacePtr space_;
    MultiOpPtr A_, B_;
    EigenProblemType type_ = EigenProblemType::Hermitian;
    bool single_ = false;
    std::vector<std::size_t> constraints_;
};

/// @brief Which eigenvalues an EigenSolver finds.
enum class EigenWhich {
    NearestTarget, ///< Those nearest EigenSolverOptions::target.
    LargestReal    ///< Those with the largest real part, the growth rates of the modes of \f$x_t = A x\f$.
};

/// @brief Options of an EigenSolver.
struct EigenSolverOptions {
    PetscInt count = 1; ///< Number of wanted eigenpairs: those nearest target.
    Real target = 0;    ///< The shift \f$\sigma\f$: eigenvalues nearest it are wanted. Below the spectrum, they are the smallest.
    std::string prefix; ///< Options prefix of the SLEPc `EPS`; the shift-and-invert solve takes `<prefix>st_`.
    Real tol = 1e-11;   ///< Relative tolerance of the eigensolver (`EPSSetTolerances`).
    PetscInt max_it = 1000; ///< Maximum number of eigensolver restarts.
    /**
     * @brief Return every copy of the last wanted eigenvalue: when
     *        eigenvalues beyond count are as near the target as the last
     *        wanted one (within multiplicity_tol), they are returned too.
     */
    bool complete_eigenspaces = true;
    /**
     * @brief For Hermitian problems, check that no copy of a repeated
     *        eigenvalue was missed, and solve again with more pairs if one was.
     *
     * Krylov-Schur finds copies of an exactly repeated eigenvalue only
     * through rounding errors (the spectra of boxes have many). The solver
     * asks for \f$2\,\mathrm{count} + 4\f$ pairs; then a second solve, with
     * the eigenvectors found up to a cutoff in the gap above the wanted ones
     * deflated, looks for one more below the cutoff.
     */
    bool check_multiplicity = true;
    int max_attempts = 4;          ///< Solves with growing numbers of pairs before giving up on the multiplicity check.
    Real multiplicity_tol = 1e-8;  ///< Relative distance under which two eigenvalues count as one repeated eigenvalue.
    bool check_symmetry = true;    ///< For Hermitian problems, check that the restricted matrices are symmetric (TypeError otherwise).
    bool throw_if_not_converged = true; ///< Throw Error when fewer than count pairs converge; otherwise return those found.
    bool essential_conditions = true;   ///< Restrict to the values the essential conditions of the domain spaces leave free.
    EigenWhich which = EigenWhich::NearestTarget; ///< Which eigenvalues; target is not read for EigenWhich::LargestReal.
    PetscInt dense_size = 1500; ///< EigenWhich::LargestReal, non-Hermitian: the largest problem solved with LAPACK (all eigenvalues).
    /**
     * @brief EigenWhich::LargestReal, larger non-Hermitian problems: the time \f$\tau\f$ of the exponential
     *        \f$e^{\tau A}\f$ whose largest eigenvalues are found; 0 for \f$30 / \|A\|_\infty\f$.
     */
    Real time = 0;
};

/// @brief What an eigensolve found.
struct EigenResult {
    std::vector<Real> eigenvalues; ///< Real parts, nearest the target first (increasing when the target is below the spectrum), or largest first (EigenWhich::LargestReal).
    std::vector<Real> imaginary;   ///< Imaginary parts (zero for Hermitian problems).
    PetscInt size = 0;             ///< Free values of the problem (after the essential conditions).
    PetscInt solver_size = 0;      ///< Size of the problem SLEPc solved: size(), or its values on the components where \f$B\f$ is nonzero for a mixed pencil.
    PetscInt converged = 0;        ///< Converged pairs of the last solve (including ones beyond count).
    PetscInt iterations = 0;       ///< Eigensolver iterations (restarts), over all solves.
    int attempts = 0;              ///< Solves with growing numbers of pairs.
    bool mixed = false;            ///< True when the mixed-pencil route ran (EigenProblem::is_mixed()).
};

/**
 * @brief Solves EigenProblem%s with a SLEPc `EPS`.
 *
 * Both matrices are assembled (`MATAIJ`) and restricted to the free values.
 * The wanted eigenvalues are those nearest the target \f$\sigma\f$, found by
 * shift-and-invert:
 *
 * - **definite or no \f$B\f$:** `STSINVERT` about \f$\sigma\f$ on the pencil
 *   (`EPS_GHEP`, `EPS_HEP`, `EPS_GNHEP` or `EPS_NHEP`);
 * - **mixed pencils** (EigenProblem::is_mixed()): the solver inverts by hand,
 *   on the components \f$u\f$ where \f$B\f$ is nonzero:
 *   \f$T y = [(A - \sigma B)^{-1} B y]_u\f$ has the eigenvalues
 *   \f$1/(\lambda - \sigma)\f$ of the finite eigenvalues \f$\lambda\f$
 *   and no others. For a Hermitian problem SLEPc gets the symmetric pencil
 *   \f$(B_{uu} T, B_{uu})\f$ (`EPS_GHEP`), for a non-Hermitian one \f$T\f$
 *   (`EPS_NHEP`). The full eigenvector, the constraint components included,
 *   is \f$(\lambda - \sigma)(A - \sigma B)^{-1} B y\f$.
 *
 * In both, \f$A - \sigma B\f$ is factored once: by default with MUMPS
 * (Cholesky for Hermitian problems, with a small pivoting threshold
 * `-mat_mumps_cntl_1 1e-6` and a larger workspace `-mat_mumps_icntl_14 200`,
 * which symmetric quasi-definite mixed matrices need) when PETSc has it,
 * PETSc's LU on one rank, and a redundant LU (`PCREDUNDANT`) on several
 * ranks otherwise. Options under `<prefix>st_` change it, for example
 * `-st_pc_factor_mat_solver_type superlu_dist`; options under the prefix
 * change the eigensolver (`-eps_type`, `-eps_view`); for a mixed pencil the
 * solve with \f$B_{uu}\f$ takes `<prefix>mass_` (Jacobi when \f$B_{uu}\f$ is
 * diagonal, the direct solve otherwise). Choose a target that is not an
 * eigenvalue: \f$A - \sigma B\f$ must be nonsingular. PETSc's own LU does
 * not pivot, so without MUMPS it also needs nonzero pivots, as definite and
 * symmetric quasi-definite matrices have. For the Hodge
 * Laplacian, whose spectrum is non-negative with harmonic forms at zero, a
 * target of \f$-1\f$ gives the smallest eigenvalues, zero modes first.
 *
 * **EigenWhich::LargestReal** finds the eigenvalues with the largest real part, without a factorization of a shifted matrix:
 *
 * - Hermitian problems: the upper end of the spectrum, by Krylov-Schur;
 * - non-Hermitian ones up to EigenSolverOptions::dense_size: all eigenvalues, with LAPACK (`EPSLAPACK`);
 * - larger ones (without \f$B\f$): the eigenvalues of largest magnitude of \f$e^{\tau A}\f$, which are the
 *   \f$e^{\tau\lambda}\f$ of largest \f$\mathrm{Re}\,\lambda\f$, wherever their imaginary parts are. The exponential is applied
 *   as a product of Taylor polynomials of \f$A\f$ (which have its eigenvectors exactly), and \f$\lambda\f$ is the Rayleigh quotient of
 *   \f$A\f$ with the eigenvector, kept if its residual is small. This converges when the wanted modes grow faster than the
 *   others: many modes with the same growth rate, such as neutral waves, do not separate.
 *
 * Mixed pencils are not supported there.
 *
 * Eigenvectors of Hermitian problems are normalized in the \f$B\f$ inner
 * product (of \f$B_{uu}\f$ for a mixed pencil; the Euclidean one without
 * \f$B\f$), those of non-Hermitian problems to unit Euclidean norm.
 *
 * SLEPc is optional: available() tells whether DecLib++ was built with it
 * (CMake option `DECLIB_ENABLE_SLEPC`).
 */
class EigenSolver {
public:
    /// @brief A solver on @p comm (the communicator of the problems it will solve).
    explicit EigenSolver(MPI_Comm comm = PETSC_COMM_WORLD, EigenSolverOptions options = {});
    ~EigenSolver();
    EigenSolver(const EigenSolver&) = delete;
    EigenSolver& operator=(const EigenSolver&) = delete;

    /// @brief True when DecLib++ was built with SLEPc; otherwise set_problem() and solve() throw Error.
    [[nodiscard]] static bool available() noexcept;

    /// @brief The options.
    [[nodiscard]] const EigenSolverOptions& options() const noexcept { return options_; }

    /**
     * @brief Set the problem: assembles and restricts the matrices.
     * @throws TypeError if the problem is declared Hermitian and the restricted
     *         matrices are not symmetric (EigenSolverOptions::check_symmetry), or for a mixed or a large generalized
     *         non-Hermitian problem with EigenWhich::LargestReal;
     *         Error without SLEPc.
     */
    void set_problem(EigenProblemPtr problem);

    /// @brief The problem, or null.
    [[nodiscard]] const EigenProblemPtr& problem() const noexcept { return problem_; }

    /**
     * @brief Find the wanted eigenpairs.
     *
     * The matrices are assembled again when an operator's cache_key()
     * changed since the last assembly.
     * @throws Error if fewer than EigenSolverOptions::count pairs converge
     *         (unless EigenSolverOptions::throw_if_not_converged is false),
     *         if there is no problem, or without SLEPc.
     */
    const EigenResult& solve();

    /// @brief The result of the last solve().
    [[nodiscard]] const EigenResult& result() const noexcept { return result_; }

    /// @brief Number of eigenpairs of the last solve() (EigenResult::eigenvalues).
    [[nodiscard]] std::size_t size() const noexcept { return result_.eigenvalues.size(); }

    /// @brief The real part of eigenvalue @p i. @throws Error if out of range.
    [[nodiscard]] Real eigenvalue(std::size_t i) const;

    /**
     * @brief Eigenvector @p i into @p re (and its imaginary part into @p im,
     *        if given), zero on the values fixed by essential conditions.
     * @throws Error if out of range; TypeError if the forms are not in the problem's space.
     */
    void eigenvector(std::size_t i, MultiForm& re, MultiForm* im = nullptr) const;

    /// @brief eigenvector() for a problem on forms (EigenProblem::is_single()). @throws TypeError otherwise.
    void eigenvector(std::size_t i, Form& re, Form* im = nullptr) const;

    /// @brief The SLEPc `EPS` of the last solve (cast it to `EPS`), or null.
    [[nodiscard]] PetscObject eps() const noexcept;

private:
    struct Impl;

    EigenSolverOptions options_;
    MPI_Comm comm_;
    EigenProblemPtr problem_;
    EigenResult result_;
    std::unique_ptr<Impl> impl_;
};

} // namespace declib
