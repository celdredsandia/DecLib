/**
 * @file nonlinear_solver.hpp
 * @brief Nonlinear problems \f$\sigma S x + \tau F(x) = b\f$ (NonlinearProblem) and their solution on PETSc `SNES` (NonlinearSolver).
 */
#pragma once

#include <petscsnes.h>

#include <functional>
#include <memory>
#include <string>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/multi_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"
#include "declib/solvers/linear_solver.hpp"

namespace declib {

/**
 * @brief Which matrices a NonlinearSolver gives the `SNES` for the Jacobian.
 *
 * `Amat` is the operator of the Newton linear system, `Pmat` the matrix
 * its preconditioner is built from. A preconditioner operator set with
 * NonlinearProblem::set_preconditioner() replaces the assembled `Pmat` of
 * every mode.
 */
enum class JacobianMode {
    Auto,             ///< Exact when every node of \f$F\f$ has an exact derivative (ExactMatrixFree when that Jacobian is dense once assembled, NonlinearOperator::has_dense_jacobian()), FiniteDifference otherwise.
    Exact,            ///< `Amat` = `Pmat` = the exact Jacobian, assembled (Newton).
    ExactMatrixFree,  ///< `Amat` = the exact Jacobian, matrix-free; `Pmat` = the approximate Jacobian, assembled.
    FiniteDifference, ///< `Amat` = finite differences of the residual (`MatCreateSNESMF`); `Pmat` = the approximate Jacobian, assembled (Jacobian-free Newton–Krylov).
    Approximate,      ///< `Amat` = `Pmat` = the approximate Jacobian, assembled (Picard or quasi-Newton).
    Piecewise         ///< `Amat` = `Pmat` = the exact Jacobian where there is one, else the derivative of the active branch (Linearization::Piecewise), assembled: Newton on piecewise-smooth residuals (WENO-Z, limiters, upwind sides).
};

class NonlinearProblem;

/// @brief Shared pointer to a NonlinearProblem.
using NonlinearProblemPtr = std::shared_ptr<NonlinearProblem>;

/**
 * @brief The data of a nonlinear system \f$R(x) = \sigma S x + \tau F(x) - b = 0\f$.
 *
 * \f$F\f$ is a ComposedOperator (any expression of linear, bilinear and
 * nonlinear operators, with one or several arguments and outputs), a
 * NonlinearOperator on forms or on multi-forms (such as one given by its
 * action with NonlinearOperator::from_functions(): the tendency of a model,
 * a stack of stage equations) or a LinearOperator; \f$S\f$ is the identity unless
 * set_shift_operator() gives another linear operator (a mass matrix, for
 * implicit Runge–Kutta stages of \f$M u' = G(u)\f$). The coefficients
 * \f$\sigma\f$, \f$\tau\f$ and the right-hand side \f$b\f$ may change
 * between solves, so one problem serves every step of a time integrator.
 *
 * The Jacobian is \f$\sigma S + \tau\, DF(x)\f$, exact or approximate
 * (NonlinearOperator::jacobian() and approximate_jacobian(),
 * ComposedOperator::jacobian()); set_jacobian() chooses how the solver uses
 * it. A NonlinearOperator without any linearization
 * (NonlinearOperator::has_approximate_jacobian() false) is solved by Jacobian-free Newton–Krylov with
 * no preconditioner matrix (`PCNONE` by default), unless
 * set_preconditioner() or set_preconditioner_builder() gives one.
 *
 * Boundary conditions come from the spaces and forms, as for LinearProblem:
 * the essential conditions of the domain spaces fix those values of the
 * solution, and the natural boundary data and exterior values of the
 * solution form passed to NonlinearSolver::solve(), with the natural values
 * its spaces declare (set_natural_values()), are read by every residual
 * evaluation.
 */
class NonlinearProblem {
public:
    /**
     * @brief \f$F(x) = b\f$ for a composed operator, on multi-forms of its arguments and outputs.
     * @throws TypeError if @p b is not in the outputs of @p F or the system is not square.
     */
    [[nodiscard]] static NonlinearProblemPtr create(ComposedPtr F, const MultiForm& b);

    /// @brief As create(ComposedPtr, const MultiForm&) for an operator of one argument and one output.
    [[nodiscard]] static NonlinearProblemPtr create(ComposedPtr F, const Form& b);

    /**
     * @brief \f$F(x) = b\f$ for a nonlinear operator, on multi-forms of
     *        `F->domains()` and `F->ranges()` (one component for an operator on forms).
     * @throws TypeError if @p b is not in `F->ranges()` or the system is not square.
     */
    [[nodiscard]] static NonlinearProblemPtr create(NonlinearPtr F, const MultiForm& b);

    /// @brief \f$F(x) = b\f$ for a nonlinear operator on forms. @throws TypeError as create(ComposedPtr, const Form&).
    [[nodiscard]] static NonlinearProblemPtr create(NonlinearPtr F, const Form& b);

    /// @brief \f$A x = b\f$ for a linear operator (with a shift, an implicit step of a linear equation). @throws TypeError as create(ComposedPtr, const Form&).
    [[nodiscard]] static NonlinearProblemPtr create(OpPtr A, const Form& b);

    ~NonlinearProblem();
    NonlinearProblem(const NonlinearProblem&) = delete;
    NonlinearProblem& operator=(const NonlinearProblem&) = delete;

    /// @brief The right-hand side \f$b\f$, in the range; may be changed between solves.
    [[nodiscard]] MultiForm& rhs() noexcept { return *rhs_; }

    /// @brief The right-hand side (const).
    [[nodiscard]] const MultiForm& rhs() const noexcept { return *rhs_; }

    /// @brief The space of the solution.
    [[nodiscard]] const MultiSpacePtr& domain() const noexcept { return domain_; }

    /// @brief The space of the residual.
    [[nodiscard]] const MultiSpacePtr& range() const noexcept { return range_; }

    /**
     * @brief The operator \f$F\f$ as a ComposedOperator (problems on forms
     *        hold NonlinearOperator%s and LinearOperator%s as one), or null
     *        for a NonlinearOperator problem on multi-forms or without
     *        linearizations.
     */
    [[nodiscard]] const ComposedPtr& op() const noexcept { return F_; }

    /// @brief The operator \f$F\f$ as a NonlinearOperator on multi-forms, for every problem.
    [[nodiscard]] const NonlinearPtr& residual_operator() const noexcept { return G_; }

    /// @brief True when the problem was built on single forms (its solution is a Form).
    [[nodiscard]] bool is_single() const noexcept { return single_; }

    /**
     * @brief Set \f$\sigma\f$ and \f$\tau\f$.
     *
     * The Jacobian operators read the coefficients when they are applied or
     * assembled, so a change keeps the solver's matrices and refills them
     * in place at the next Newton step (a new time step size, for
     * instance). Only switching \f$\sigma\f$ between zero and non-zero
     * changes the structure of the Jacobian, and version().
     * @throws TypeError if @p sigma is not zero and there is no shift
     *         operator while the domain and range have different types
     *         (\f$\sigma x\f$ would not be in the range).
     */
    void set_coefficients(Scalar sigma, Scalar tau);

    /// @brief \f$\sigma\f$, the coefficient of \f$S x\f$.
    [[nodiscard]] Scalar sigma() const noexcept { return coeffs_->sigma; }

    /// @brief \f$\tau\f$, the coefficient of \f$F(x)\f$.
    [[nodiscard]] Scalar tau() const noexcept { return coeffs_->tau; }

    /**
     * @brief The shift operator \f$S\f$ (null: the identity).
     * @throws TypeError if it does not map the domain to the range.
     */
    void set_shift_operator(OpPtr S);

    /// @brief set_shift_operator() for block systems.
    void set_shift_operator(MultiOpPtr S);

    /// @brief The shift operator, or null for the identity.
    [[nodiscard]] const MultiOpPtr& shift_operator() const noexcept { return S_; }

    /**
     * @brief How the solver uses the Jacobian.
     * @throws TypeError for JacobianMode::Exact or JacobianMode::ExactMatrixFree
     *         when \f$F\f$ has no exact Jacobian, and for
     *         JacobianMode::Approximate when it has no linearization.
     */
    void set_jacobian(JacobianMode mode);

    /// @brief The Jacobian mode as set (Auto unless changed).
    [[nodiscard]] JacobianMode jacobian_mode() const noexcept { return mode_; }

    /// @brief The mode Auto stands for: Exact or FiniteDifference.
    [[nodiscard]] JacobianMode resolved_jacobian_mode() const noexcept;

    /**
     * @brief A linear operator assembled as `Pmat` in place of the Jacobian.
     *
     * It is refilled when its LinearOperator::cache_key() changes; it does
     * not follow the Newton iterate (set_preconditioner_builder() does).
     * Replaces a preconditioner builder.
     * @throws TypeError if its spaces differ from those of the problem.
     */
    void set_preconditioner(OpPtr P);

    /// @brief set_preconditioner() for block systems.
    void set_preconditioner(MultiOpPtr P);

    /// @brief The preconditioner operator, or null.
    [[nodiscard]] const MultiOpPtr& preconditioner() const noexcept { return precond_; }

    /// @brief Builds a preconditioner operator at a point of the domain (see set_preconditioner_builder()).
    using PreconditionerBuilder = std::function<MultiOpPtr(const MultiForm& x)>;

    /**
     * @brief A preconditioner operator that follows the Newton iterate:
     *        @p build is called once with the solver's linearization point,
     *        and the operator it returns, which holds that point by
     *        reference (as Jacobians do), is assembled as `Pmat` and refilled
     *        at every Newton step.
     *
     * For instance a Picard operator with coefficients frozen at the
     * iterate, or the Jacobian of a simpler model. Replaces a fixed
     * preconditioner; null removes it.
     * @throws TypeError (at the solve) if the operator does not map between the problem's spaces.
     */
    void set_preconditioner_builder(PreconditionerBuilder build);

    /// @brief set_preconditioner_builder() for a single-form problem: @p build receives the point as a Form.
    void set_preconditioner_builder(std::function<OpPtr(const Form& x)> build);

    /// @brief The preconditioner builder, or null.
    [[nodiscard]] const PreconditionerBuilder& preconditioner_builder() const noexcept { return precond_builder_; }

    /// @brief Builds the Schur complement preconditioner from the Jacobian (see set_schur_preconditioner()).
    using SchurBuilder = std::function<OpPtr(const MultiOpPtr& J)>;

    /**
     * @brief The Schur complement preconditioner of a two-component problem,
     *        built from the Jacobian at the iterate
     *        (`PC_FIELDSPLIT_SCHUR_PRE_USER`).
     *
     * Setting one makes the field split a Schur factorization
     * (`-pc_fieldsplit_type schur`); options can still change the type.
     *
     * @p build is called once with the Jacobian operator that the solver
     * assembles as `Pmat` (the approximate Jacobian, the exact one, or the
     * preconditioner operator), which follows the Newton iterate; the
     * operator it returns is assembled and refilled at every Newton step,
     * with the essential conditions of the second component eliminated.
     * schur_complement() is such a builder: the exact Schur complement when
     * the first diagonal block is diagonal. Null removes it.
     * @throws TypeError unless the problem has two components.
     */
    void set_schur_preconditioner(SchurBuilder build);

    /// @brief The Schur complement builder, or null.
    [[nodiscard]] const SchurBuilder& schur_preconditioner() const noexcept { return schur_; }

    /// @brief The kernel of the Jacobian and of its transpose, as LinearProblem::set_null_space().
    void set_null_space(NullSpace kernel, NullSpace transpose_kernel = {});

    /// @brief The null space (empty if none).
    [[nodiscard]] const NullSpace& null_space() const noexcept { return null_; }

    /// @brief The transpose null space (empty if none).
    [[nodiscard]] const NullSpace& transpose_null_space() const noexcept { return tnull_; }

    /// @brief \f$r = \sigma S x + \tau F(x) - b\f$, reading the boundary data of @p x.
    void residual(const MultiForm& x, MultiForm& r) const;

    /**
     * @brief The Jacobian \f$\sigma S + \tau\, DF(x)\f$ at @p x (held by
     *        reference, so it follows later changes of @p x).
     * @throws TypeError with Linearization::Exact if \f$F\f$ has no exact
     *         Jacobian, with Linearization::Piecewise if it has neither an
     *         exact nor an active-branch Jacobian, and with the other kinds
     *         if it has no linearization.
     */
    [[nodiscard]] MultiOpPtr jacobian(const MultiForm& x, Linearization kind = Linearization::Exact) const;

    /**
     * @brief Changes whenever the structure of the Jacobian changes (the shift
     *        operator, the Jacobian mode, the preconditioners, the null
     *        spaces, or \f$\sigma\f$ switching between zero and non-zero),
     *        so that the solver builds its matrices again.
     */
    [[nodiscard]] std::size_t version() const noexcept { return version_; }

    /// @cond INTERNAL
    struct Coefficients {
        Scalar sigma = 0, tau = 1;
        PetscObjectState state = 0;
    };
    /// @endcond

private:
    NonlinearProblem() : coeffs_(std::make_shared<Coefficients>()) {}

    ComposedPtr F_;
    NonlinearPtr G_;
    MultiSpacePtr domain_, range_;
    MultiOpPtr S_, precond_;
    PreconditionerBuilder precond_builder_;
    SchurBuilder schur_;
    std::unique_ptr<MultiForm> rhs_;
    NullSpace null_, tnull_;
    std::shared_ptr<Coefficients> coeffs_;
    JacobianMode mode_ = JacobianMode::Auto;
    std::size_t version_ = 0;
    bool single_ = false;
};

/**
 * @brief The safeguarded Anderson iteration of NonlinearSolver (NonlinearSolverOptions::anderson).
 *
 * For a residual \f$F(x) = x - G(x)\f$ of a fixed-point map \f$G\f$ (any
 * residual works, the plain step being \f$x - \beta F(x)\f$), the type-II
 * Anderson step over the last @ref depth differences
 * \f$\Delta F_j = F_{j+1} - F_j\f$, \f$\Delta x_j = x_{j+1} - x_j\f$ is
 * \f[
 *   x_{k+1} = x_k - \beta F_k - \sum_j \gamma_j (\Delta x_j - \beta \Delta F_j),
 *   \qquad \gamma = \arg\min \Big\| F_k - \sum_j \gamma_j \Delta F_j \Big\|_w ,
 * \f]
 * with the least-squares problem solved by modified Gram–Schmidt on the
 * differences, newest first, dropping a nearly dependent (older) column
 * (relative tolerance \f$10^{-10}\f$). The step check @ref admissible sees
 * each mixed iterate before the residual is evaluated there; a rejected
 * mix is replaced by the plain step \f$x_k - \beta F_k\f$
 * (NonlinearSolveResult::rejected_steps counts them), so that a map whose
 * outputs stay in a domain (bounds, positivity) is never evaluated outside
 * it. PETSc's `SNESANDERSON` offers no such hook: neither line-search
 * checks nor `SNESSetUpdate` reach its mixed iterate.
 *
 * Convergence is the `SNES` convergence test (tolerances, or one set with
 * `SNESSetConvergenceTest()`) on the residual norm and the step length;
 * the iteration runs on a `SNESSHELL`, so `-snes_monitor` works and
 * `-snes_type` does not apply.
 */
struct AndersonOptions {
    int depth = 0;   ///< Differences kept (\f$m\f$); 0 leaves the `SNES` to PETSc (Newton by default).
    Real damping = 1; ///< \f$\beta\f$.
    int delay = 0;   ///< Plain steps before the first mix.
    /**
     * @brief End with a plain step: on convergence the solution is
     *        \f$x_k - \beta F_k\f$ of the last iterate, not the iterate itself.
     *
     * For maps whose outputs carry properties their inputs need not have
     * (a limited sweep conserves and keeps bounds for any input), so the
     * result is always an output.
     */
    bool finish_with_update = false;
    /// @brief Diagonal weights \f$w\f$ of the least-squares norm, read at every step (null: Euclidean).
    std::shared_ptr<const MultiForm> weights;
    /// @brief The step check: false rejects a mixed iterate (null: every mix is kept).
    std::function<bool(const MultiForm& x)> admissible;
};

/// @brief Options of a NonlinearSolver.
struct NonlinearSolverOptions {
    std::string prefix;                 ///< Options prefix of the `SNES` (its `KSP` and `-<prefix>declib_mat_type` share it).
    Real rtol = 1e-8;                   ///< Relative tolerance on the residual norm.
    Real atol = 1e-50;                  ///< Absolute tolerance on the residual norm.
    Real stol = 1e-8;                   ///< Tolerance on the relative step length.
    PetscInt max_it = 50;               ///< Maximum number of Newton iterations.
    Real linear_rtol = 0;               ///< Relative tolerance of the `KSP`; 0 keeps PETSc's default.
    bool throw_on_divergence = true;    ///< Throw Error when the `SNES` diverges; otherwise report it in NonlinearSolveResult.
    bool essential_conditions = true;   ///< Impose the essential conditions of the domain spaces.
    std::string mat_type;               ///< Matrix type, as LinearSolverOptions::mat_type.
    std::vector<std::vector<std::string>> field_splits; ///< Component groups of the field splits, as LinearSolverOptions::field_splits.
    AndersonOptions anderson;           ///< With a positive depth, the safeguarded Anderson iteration instead of the `SNES` type.
};

/// @brief What a nonlinear solve did.
struct NonlinearSolveResult {
    bool converged = true;          ///< True unless the `SNES` diverged.
    int reason = 0;                 ///< The `SNESConvergedReason`.
    PetscInt iterations = 0;        ///< Newton (or Picard) iterations.
    PetscInt linear_iterations = 0; ///< Krylov iterations over all of them.
    Real residual_norm = 0;         ///< Final residual norm.
    PetscInt rejected_steps = 0;    ///< Anderson mixes that the step check rejected (AndersonOptions::admissible).
};

/**
 * @brief Solves NonlinearProblem%s with one PETSc `SNES`.
 *
 * The `SNES` (and its `KSP`) are configured from the options database under
 * the prefix, so `-snes_type`, line searches, `-snes_monitor`,
 * `-snes_lag_jacobian`, `-snes_mf_operator` and `-snes_test_jacobian` work.
 * Block systems get a `MATNEST` Jacobian and `PCFIELDSPLIT` with splits named
 * after the components, as LinearSolver.
 *
 * The Jacobian operator is built once per problem at an internal
 * linearization point; each Jacobian evaluation copies the Newton iterate
 * there and refills the assembled matrices in place (as do the matrices of
 * a preconditioner builder and of a Schur complement builder), so the
 * products in composed Jacobians keep their symbolic phase. Changing the
 * coefficients \f$\sigma\f$ and \f$\tau\f$ keeps the matrices too.
 *
 * Essential conditions: the solution takes the prescribed values, the
 * residual of a constrained value \f$i\f$ is \f$x_i - g_i\f$, and the
 * assembled Jacobians have the rows and columns of the identity there (as
 * apply_essential() makes them), so Newton keeps the values fixed.
 */
class NonlinearSolver {
public:
    /// @brief A solver on @p comm.
    explicit NonlinearSolver(MPI_Comm comm = PETSC_COMM_WORLD, NonlinearSolverOptions options = {});
    ~NonlinearSolver();
    NonlinearSolver(const NonlinearSolver&) = delete;
    NonlinearSolver& operator=(const NonlinearSolver&) = delete;

    /// @brief The options.
    [[nodiscard]] const NonlinearSolverOptions& options() const noexcept { return options_; }

    /// @brief Set the problem: builds the Jacobian operators and matrices and configures the `SNES`.
    ///
    /// The matrices are first assembled at the zero state; every solve
    /// refills them at its iterates. When the problem's Jacobian is not
    /// defined at zero (a logarithm or a division by the state), give a
    /// point where it is with the overloads below.
    void set_problem(NonlinearProblemPtr problem);

    /// @brief Set the problem, assembling the first Jacobian matrices at @p point
    ///        (a state of the problem's domain) instead of at zero.
    void set_problem(NonlinearProblemPtr problem, const MultiForm& point);

    /// @brief Set a single-form problem, assembling the first Jacobian matrices at @p point.
    void set_problem(NonlinearProblemPtr problem, const Form& point);

    /// @brief The problem, or null.
    [[nodiscard]] const NonlinearProblemPtr& problem() const noexcept { return problem_; }

    /// @brief The `SNES` (null before set_problem()).
    [[nodiscard]] SNES snes() const noexcept { return snes_; }

    /// @brief The `KSP` of the `SNES` (null before set_problem()).
    [[nodiscard]] KSP ksp() const;

    /**
     * @brief Solve, starting from @p x, which receives the solution.
     *
     * @p x also provides the natural boundary data and exterior values read
     * by the residual.
     * @throws Error if the `SNES` diverges and NonlinearSolverOptions::throw_on_divergence is set.
     */
    NonlinearSolveResult solve(MultiForm& x);

    /// @brief solve() for a single-form problem.
    NonlinearSolveResult solve(Form& x);

    /// @cond INTERNAL
    void evaluate_residual(Vec x, Vec f);
    void evaluate_jacobian(Vec x, Mat A, Mat P);
    void before_linear_solve(KSP ksp);
    void anderson(Vec x);
    /// @endcond

private:
    NonlinearSolveResult solve_impl(MultiForm& x, const std::vector<const Form*>& sources);
    void build();
    void set_problem_at(NonlinearProblemPtr problem, Vec point);
    void configure_pc(bool select);
    bool refill_schur(); // whether the pattern of the Schur matrix changed
    void copy_boundary_data(MultiForm& to) const;
    [[nodiscard]] std::string mat_type() const;

    MPI_Comm comm_;
    NonlinearSolverOptions options_;
    NonlinearProblemPtr problem_;
    std::size_t version_ = 0;
    SNES snes_ = nullptr;
    Mat amat_ = nullptr, pmat_ = nullptr, schur_mat_ = nullptr;
    MultiOpPtr jac_a_, jac_p_;
    OpPtr schur_op_;
    bool nested_done_ = false;
    bool configured_ = false; // SNESSetFromOptions has run for this problem
    std::unique_ptr<MultiForm> point_, g_;
    std::vector<const Form*> sources_;
    PetscObjectState key_a_ = 0, key_p_ = 0;
    bool has_essential_ = false;
    bool has_natural_ = false; // a domain component declares natural values (set_natural_values())
    bool fd_ = false;
    PetscInt rejected_ = 0; // Anderson mixes rejected by the step check in the last solve
    IS essential_ = nullptr;
};

} // namespace declib
