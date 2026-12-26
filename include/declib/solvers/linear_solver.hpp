/**
 * @file linear_solver.hpp
 * @brief Linear problems \f$A x = b\f$ (LinearProblem) and their solution on PETSc `KSP` (LinearSolver).
 */
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <petscksp.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/multi_operator.hpp"

namespace declib {

/**
 * @brief A set of vectors spanning the kernel of an operator (or of its
 *        transpose), for singular systems.
 *
 * LinearProblem::set_null_space() attaches it to the matrix
 * (`MatSetNullSpace`, `MatSetTransposeNullSpace`), so Krylov methods
 * remove it from the iterates and, for the transpose null space, from the
 * right-hand side. The vectors are copied and orthonormalized.
 */
class NullSpace {
public:
    /// @brief The empty null space.
    NullSpace() = default;

    /**
     * @brief The constants of @p space: the de Rham map of 1, that is ones
     *        on a 0-form and the cell measures on an \f$n\f$-form
     *        (pointwise::constant()).
     *
     * The kernel of \f$d\f$ on 0-forms, so of the Hodge Laplacian on 0-forms
     * of a periodic grid or with natural conditions, and the kernel of the
     * codifferential on \f$n\f$-forms, so of the Hodge Laplacian on
     * \f$n\f$-forms of a periodic grid.
     * @throws TypeError unless the degree is 0 or \f$n\f$.
     */
    [[nodiscard]] static NullSpace constants(SpacePtr space);

    /// @brief The constants of component @p component of @p space, zero in the others. @throws TypeError as constants(SpacePtr).
    [[nodiscard]] static NullSpace constants(MultiSpacePtr space, std::size_t component);

    /// @brief The span of @p forms, all of one space (for instance harmonic forms). @throws TypeError for mixed spaces or an empty list.
    [[nodiscard]] static NullSpace from_forms(const std::vector<const Form*>& forms);

    /// @brief The span of @p forms, all of one multi-form space. @throws TypeError for mixed spaces or an empty list.
    [[nodiscard]] static NullSpace from_forms(const std::vector<const MultiForm*>& forms);

    /// @brief True when no vectors are held.
    [[nodiscard]] bool empty() const noexcept { return vectors_.empty(); }

    /// @brief Number of vectors.
    [[nodiscard]] std::size_t size() const noexcept { return vectors_.size(); }

    /// @brief The space of the vectors (null when empty).
    [[nodiscard]] const MultiSpacePtr& space() const noexcept { return space_; }

    /// @brief The orthonormalized vectors, in the monolithic layout of space().
    [[nodiscard]] const std::vector<std::shared_ptr<MultiForm>>& vectors() const noexcept { return vectors_; }

private:
    void orthonormalize();

    MultiSpacePtr space_;
    std::vector<std::shared_ptr<MultiForm>> vectors_;
};

/**
 * @brief The Schur complement \f$S = A_{11} - A_{10} A_{00}^{-1} A_{01}\f$
 *        of a two-by-two block operator whose block \f$A_{00}\f$ is diagonal
 *        (LinearOperator::is_diagonal()), as an operator that assembles
 *        exactly, for LinearProblem::set_schur_preconditioner() and
 *        NonlinearProblem::set_schur_preconditioner().
 *
 * Null blocks count as zero. The result follows later changes of the
 * blocks (frozen forms, a Newton iterate).
 * @throws TypeError unless @p A is two-by-two with a diagonal
 *         \f$A_{00}\f$, or if \f$A_{11}\f$ and the product are both null.
 */
[[nodiscard]] OpPtr schur_complement(const MultiOpPtr& A);

class LinearProblem;

/// @brief Shared pointer to a LinearProblem.
using LinearProblemPtr = std::shared_ptr<LinearProblem>;

/**
 * @brief The data of a linear system \f$A x = b\f$: what to solve, not how.
 *
 * The operator is a LinearOperator (one form), a MultiOperator (a block
 * system on multi-forms) or a linear or affine ComposedOperator; the
 * right-hand side is copied and can be changed between solves through
 * rhs(). The solution lives in the domain of \f$A\f$, the right-hand side
 * in its range; both must have the same size.
 *
 * Boundary conditions come from the forms and spaces, as for the
 * operators themselves:
 *
 * - **essential conditions** from the domain spaces
 *   (FormSpace::with_essential()): the solution takes the prescribed values,
 *   and the constrained rows and columns are eliminated as apply_essential()
 *   does, which keeps a symmetric matrix symmetric. The domain and range
 *   components that carry conditions must have the same sizes;
 * - **natural boundary data** and exterior values from the solution form
 *   passed to LinearSolver::solve(), and the natural values that the
 *   natural conditions of the domain spaces declare
 *   (FormSpace::with_natural(), written with set_natural_values() into the
 *   lift and into the solution): the matrix holds the linear part of
 *   \f$A\f$, and the solver moves the rest,
 *   \f$A(\mathrm{lift}) \f$ with Form::boundary_lift(), to the right-hand side;
 * - the **constant part** of an affine ComposedOperator likewise moves to
 *   the right-hand side.
 */
class LinearProblem {
public:
    /// @brief \f$A x = b\f$ on one form space. @throws TypeError if @p b is not in `A->range()` or @p A is not square.
    [[nodiscard]] static LinearProblemPtr create(OpPtr A, const Form& b);

    /// @brief A block system \f$A x = b\f$. @throws TypeError if @p b is not in `A->range()` or @p A is not square.
    [[nodiscard]] static LinearProblemPtr create(OpPtr A, const MultiForm& b);

    /**
     * @brief \f$G(x) = b\f$ for a ComposedOperator \f$G\f$ whose structure is
     *        Linear or Affine, on multi-forms of its arguments and outputs.
     * @throws TypeError for other structures, an operator without arguments,
     *         or a non-square system.
     */
    [[nodiscard]] static LinearProblemPtr create(ComposedPtr G, const MultiForm& b);

    /// @brief As create(ComposedPtr, const MultiForm&) for an operator of one argument and one output.
    [[nodiscard]] static LinearProblemPtr create(ComposedPtr G, const Form& b);

    /**
     * @brief \f$G(x) = b\f$ for a NonlinearOperator whose declared
     *        NonlinearOperator::structure() is Linear or Affine, on
     *        multi-forms of its domains() and ranges().
     *
     * The operator of the problem is its exact Jacobian (taken at zero; it
     * does not depend on the point), and for an affine \f$G\f$ the solver
     * moves \f$G(0)\f$ to the right-hand side.
     * @throws TypeError for other structures, without an exact Jacobian, or
     *         for a non-square system.
     */
    [[nodiscard]] static LinearProblemPtr create(NonlinearPtr G, const MultiForm& b);

    /// @brief As create(NonlinearPtr, const MultiForm&) for an operator on forms (or on one-component multi-forms).
    [[nodiscard]] static LinearProblemPtr create(NonlinearPtr G, const Form& b);

    /**
     * @brief The problem \f$x = b\f$ on @p space, for explicit time stepping.
     *
     * LinearSolver::solve() copies the right-hand side into the solution and
     * sets the essential values; it creates no `KSP`.
     */
    [[nodiscard]] static LinearProblemPtr identity(SpacePtr space);

    /// @brief The problem \f$x = b\f$ on a multi-form space.
    [[nodiscard]] static LinearProblemPtr identity(MultiSpacePtr space);

    ~LinearProblem();
    LinearProblem(const LinearProblem&) = delete;
    LinearProblem& operator=(const LinearProblem&) = delete;

    /// @brief The right-hand side, in the range; may be changed between solves.
    [[nodiscard]] MultiForm& rhs() noexcept { return *rhs_; }

    /// @brief The right-hand side (const).
    [[nodiscard]] const MultiForm& rhs() const noexcept { return *rhs_; }

    /// @brief The space of the solution.
    [[nodiscard]] const MultiSpacePtr& domain() const noexcept { return domain_; }

    /// @brief The space of the right-hand side.
    [[nodiscard]] const MultiSpacePtr& range() const noexcept { return range_; }

    /// @brief True when the problem was built on single forms (its solution is a Form).
    [[nodiscard]] bool is_single() const noexcept { return single_; }

    /// @brief True for identity() problems.
    [[nodiscard]] bool is_identity_problem() const noexcept { return identity_; }

    /// @brief The (linear part of the) operator as a block operator; 1x1 for single-form problems.
    [[nodiscard]] const MultiOpPtr& op() const noexcept { return op_; }

    /// @brief The affine composed operator the problem was built from, or null (null for a linear one, held by op()).
    [[nodiscard]] const ComposedPtr& composed() const noexcept { return composed_; }

    /// @brief The NonlinearOperator the problem was built from, or null.
    [[nodiscard]] const NonlinearPtr& residual_operator() const noexcept { return residual_; }

    /// @brief True when the operator is affine: apply_full() adds a constant part that the solver moves to the right-hand side.
    [[nodiscard]] bool has_constant_part() const noexcept { return composed_ || affine_; }

    /**
     * @brief The operator assembled for the preconditioner (`Pmat`) instead of \f$A\f$.
     * @throws TypeError if its spaces differ from those of the problem.
     */
    void set_preconditioner(OpPtr P);

    /// @brief set_preconditioner() for block systems.
    void set_preconditioner(MultiOpPtr P);

    /// @brief The preconditioner operator, or null for \f$A\f$ itself.
    [[nodiscard]] const MultiOpPtr& preconditioner() const noexcept { return precond_; }

    /**
     * @brief The kernel of \f$A\f$ and, for a non-symmetric \f$A\f$, the
     *        kernel of \f$A^T\f$.
     *
     * The transpose null space makes a singular non-symmetric system
     * consistent: the solver removes it from the right-hand side. For the
     * Hodge Laplacian of 0-forms, \f$\star^{-1} d^T \star d\f$, the kernel is
     * the constants and the kernel of the transpose is \f$\star\f$ applied
     * to them (the dual cell measures).
     *
     * For a two-component system with a Schur factorization, LinearSolver
     * also gives the second components of the vectors to the Schur
     * complement (which is singular too: \f$(a, b)\f$ in the kernel gives
     * \f$S b = 0\f$ when \f$A_{00}\f$ is nonsingular).
     * @throws TypeError if the spaces differ from the domain and range.
     */
    void set_null_space(NullSpace kernel, NullSpace transpose_kernel = {});

    /// @brief The null space (empty if none).
    [[nodiscard]] const NullSpace& null_space() const noexcept { return null_; }

    /// @brief The transpose null space (empty if none).
    [[nodiscard]] const NullSpace& transpose_null_space() const noexcept { return tnull_; }

    /**
     * @brief An approximate inverse \f$B \approx A^{-1}\f$, from the range of
     *        the problem to its domain, applied as the preconditioner.
     *
     * Applied as an operator, never assembled (`PCMAT` on its shell()), so it
     * can be a solve itself, such as HodgeStar::mass_approximate_inverse(). It takes
     * the place of set_preconditioner(), and LinearSolverOptions::pc_type is
     * ignored. For CG it must be symmetric positive definite. Essential
     * conditions are not eliminated from it: it should map residuals that are
     * zero at the constrained dofs to corrections that are zero there. Null
     * removes it. Its coefficients must not change while a solver uses it.
     * @throws TypeError if it does not map the range to the domain, or for a
     *         problem of several components.
     */
    void set_approximate_inverse(OpPtr B);

    /// @brief The approximate inverse (null when not set).
    [[nodiscard]] const OpPtr& approximate_inverse() const noexcept { return approximate_inverse_; }

    /**
     * @brief The operator assembled to precondition the Schur complement of
     *        a two-component block system (`PCFieldSplitSetSchurPre` with
     *        `PC_FIELDSPLIT_SCHUR_PRE_USER`).
     *
     * Setting one makes the field split a Schur factorization
     * (`-pc_fieldsplit_type schur`); options can still change the type.
     *
     * For the mixed Hodge Laplacian with the diagonal star, the exact Schur
     * complement \f$-A_{10} A_{00}^{-1} A_{01}\f$ assembles through the
     * operator algebra, and the field split then converges in one outer
     * iteration. Essential conditions of the second component are
     * eliminated from it as from the system, and it is refilled when its
     * cache_key() changes. schur_complement() builds the exact Schur
     * complement when the first diagonal block is diagonal.
     * @throws TypeError unless the problem has two components and @p S maps
     *         the second to the second.
     */
    void set_schur_preconditioner(OpPtr S);

    /// @brief The Schur complement preconditioner, or null.
    [[nodiscard]] const OpPtr& schur_preconditioner() const noexcept { return schur_; }

    /**
     * @brief \f$y = A x\f$ with the full (affine) operator, reading the
     *        boundary data of @p x: what the solver subtracts from the
     *        right-hand side.
     */
    void apply_full(const MultiForm& x, MultiForm& y) const;

private:
    LinearProblem() = default;
    void check_square() const;

    MultiSpacePtr domain_, range_;
    MultiOpPtr op_, precond_;
    OpPtr approximate_inverse_;
    ComposedPtr composed_;
    NonlinearPtr residual_;
    std::unique_ptr<MultiForm> rhs_, zero_;
    NullSpace null_, tnull_;
    OpPtr schur_;
    bool single_ = false;
    bool identity_ = false;
    bool affine_ = false;
};

/// @brief How LinearSolver solves.
enum class SolverStrategy {
    Auto,  ///< Copy for an identity operator, pointwise division for a diagonal one, `KSP` otherwise.
    Krylov ///< Always a `KSP`.
};

/// @brief Options of a LinearSolver.
struct LinearSolverOptions {
    std::string prefix;                      ///< Options prefix of the `KSP` (and of `-<prefix>declib_mat_type`).
    Real rtol = 1e-10;                       ///< Relative tolerance.
    Real atol = 1e-50;                       ///< Absolute tolerance.
    PetscInt max_it = 10000;                 ///< Maximum number of iterations.
    bool matrix_free = false;                ///< Use the operator's shell as `Amat` (the preconditioner or the operator assembled as `Pmat`).
    SolverStrategy strategy = SolverStrategy::Auto; ///< See SolverStrategy.
    bool throw_on_divergence = true;         ///< Throw Error when the `KSP` diverges; otherwise report it in SolveResult.
    bool initial_guess_nonzero = false;      ///< Start the iteration from the solution form's values.
    bool essential_conditions = true;        ///< Impose the essential conditions of the domain spaces.
    std::string mat_type;                    ///< Matrix type; empty: `MATAIJKOKKOS` for single forms, `MATNEST` for block systems, or `-<prefix>declib_mat_type`.
    std::string pc_type; ///< Default `PCType` of a single-form solve, before the options database (`-<prefix>pc_type`)
                         ///< is read; empty: PETSc's default.
    std::string ksp_type; ///< Default `KSPType`, before the options database (`-<prefix>ksp_type`) is read; empty:
                          ///< PETSc's default (GMRES).
    /**
     * @brief How the components of a block system are grouped into the
     *        splits of `PCFIELDSPLIT`, by component name; empty for one split
     *        per component.
     *
     * Every component is in exactly one group. A group of one component is
     * a split named after it; a group of several components is a split
     * named after them, joined by `_` (`{"u", "p"}` gives `u_p`), whose own
     * preconditioner is a nested `PCFIELDSPLIT` with one split per
     * component, unless `-fieldsplit_u_p_pc_type` chooses another. So
     * `{{"u", "p"}, {"T"}}` on a three-component system gives a two-way
     * split, which `-pc_fieldsplit_type schur` can use, with options such as
     * `-fieldsplit_u_p_pc_fieldsplit_type schur` and
     * `-fieldsplit_u_p_fieldsplit_u_pc_type lu` for the nested one.
     */
    std::vector<std::vector<std::string>> field_splits;
};

/// @brief What a solve did.
struct SolveResult {
    bool converged = true;       ///< True unless the `KSP` diverged.
    int reason = 0;              ///< The `KSPConvergedReason` (0 when no `KSP` ran).
    PetscInt iterations = 0;     ///< Krylov iterations (0 for the identity and diagonal paths).
    Real residual_norm = 0;      ///< Final residual norm reported by the `KSP` (0 when none ran).
    bool used_ksp = false;       ///< False for the identity and diagonal paths.
};

/**
 * @brief Solves LinearProblem%s with one PETSc `KSP`.
 *
 * The `KSP` is configured from the options database with the prefix
 * (`KSPSetFromOptions`), so `-ksp_type`, `-pc_type`, monitors and
 * `-ksp_view` work. The matrix is assembled when the problem is set and
 * reassembled when the operator's MultiOperator::cache_key() changes (a
 * frozen form or a parameter changed), so the preconditioner is rebuilt only
 * then.
 *
 * For block systems the matrix is a `MATNEST` by default and the
 * preconditioner is `PCFIELDSPLIT`, with one split per component named after
 * the MultiFormSpace components, so `-fieldsplit_<name>_pc_type` and
 * `-pc_fieldsplit_type schur` work by name; LinearSolverOptions::field_splits
 * groups components into nested splits.
 *
 * When the operator changes, the matrices are refilled in place
 * (LinearOperator::assemble_into()), with the essential conditions
 * eliminated again, so the `KSP` keeps its matrices and products keep their
 * symbolic phase.
 *
 * With SolverStrategy::Auto, an identity problem or operator is solved by a
 * copy and a diagonal one by a pointwise division, without a `KSP`; these
 * paths read no natural boundary data (identity and diagonal operators do
 * not).
 */
class LinearSolver {
public:
    /// @brief A solver on @p comm (the communicator of the problems it will solve).
    explicit LinearSolver(MPI_Comm comm = PETSC_COMM_WORLD, LinearSolverOptions options = {});
    ~LinearSolver();
    LinearSolver(const LinearSolver&) = delete;
    LinearSolver& operator=(const LinearSolver&) = delete;

    /// @brief The options.
    [[nodiscard]] const LinearSolverOptions& options() const noexcept { return options_; }

    /// @brief Set the problem: assembles the matrix (unless the identity or diagonal path applies) and configures the `KSP`.
    void set_problem(LinearProblemPtr problem);

    /// @brief The problem, or null.
    [[nodiscard]] const LinearProblemPtr& problem() const noexcept { return problem_; }

    /**
     * @brief The underlying `KSP`, for anything the options do not cover;
     *        null until a problem that needs one is set.
     */
    [[nodiscard]] KSP ksp() const noexcept { return ksp_; }

    /// @brief Solve with the problem's right-hand side into @p x (a single-form problem).
    SolveResult solve(Form& x);

    /// @brief Solve with the problem's right-hand side into @p x.
    SolveResult solve(MultiForm& x);

    /// @brief Solve with the right-hand side @p b instead of the problem's (a single-form problem).
    SolveResult solve(const Form& b, Form& x);

    /// @brief Solve with the right-hand side @p b instead of the problem's.
    SolveResult solve(const MultiForm& b, MultiForm& x);

    /**
     * @brief Solve the transposed system \f$A^T x = b\f$, with @p b in the
     *        domain and @p x in the range: the transpose of the solution map,
     *        as needed by the transpose of inverse() and by adjoints.
     *
     * With essential conditions the solution map is affine; this is the
     * transpose of its linear part, which ignores the constrained values of
     * the right-hand side and gives zero there: \f$x_I = A_{II}^{-T} b_I\f$
     * and \f$x_C = 0\f$, with \f$C\f$ the constrained values and \f$I\f$
     * the others. The null space and the transpose null space exchange
     * roles: the right-hand side is made orthogonal to the null space of
     * \f$A\f$, and the solution to that of \f$A^T\f$. Natural boundary data
     * play no part.
     * @throws TypeError if the forms do not match the transposed problem.
     */
    SolveResult solve_transpose(const MultiForm& b, MultiForm& x);

    /// @brief solve_transpose() for a single-form problem.
    SolveResult solve_transpose(const Form& b, Form& x);

private:
    enum class Path { None, Identity, Diagonal, Krylov };
    SolveResult solve_impl(const MultiForm& b, MultiForm& x, const std::vector<const Form*>& sources);
    void setup_matrices();
    void refresh();
    void eliminate(Mat A) const;
    [[nodiscard]] Mat assemble_op(const MultiOperator& A) const;
    [[nodiscard]] std::string mat_type() const;
    void setup_transpose();
    void assemble_schur();
    SolveResult finish(KSP ksp) const;

    MPI_Comm comm_;
    LinearSolverOptions options_;
    LinearProblemPtr problem_;
    Path path_ = Path::None;
    KSP ksp_ = nullptr;
    KSP ksp_t_ = nullptr;
    Mat amat_ = nullptr, pmat_ = nullptr, schur_mat_ = nullptr;
    Mat amat_t_ = nullptr, pmat_t_ = nullptr;
    Vec diag_ = nullptr;
    PetscObjectState key_ = 0, schur_key_ = 0;
    bool has_essential_ = false;
    bool has_natural_ = false; // a domain component declares natural values (set_natural_values())
    IS essential_ = nullptr;
};

} // namespace declib
