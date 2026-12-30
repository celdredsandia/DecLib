/**
 * @file linear_operator.hpp
 * @brief Linear operators between form spaces, and their algebra.
 */
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <petscksp.h>
#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/forms/multi_form.hpp"

namespace declib {

class ComposedOperator;
class LinearOperator;
class Expr;

/// @cond INTERNAL
namespace ir {
class NodeBuilder;
} // namespace ir
namespace detail {
class OwnStatements;
} // namespace detail
/// @endcond

/// @brief Shared pointer to an immutable LinearOperator.
using OpPtr = std::shared_ptr<const LinearOperator>;

/**
 * @brief A linear map \f$A : V \to W\f$ between form spaces, or
 *        \f$A : V_0 \times \dots \times V_{n-1} \to W_0 \times \dots
 *        \times W_{m-1}\f$ between multi-form spaces.
 *
 * Every operator takes both kinds of argument, as LinearProblem and
 * LinearSolver do. An operator on forms is the one-by-one block case of
 * the multi-form interface (domains(), ranges(), rows(), cols(), block()
 * and apply() on MultiForm%s wrap its form methods); a block operator
 * (MultiOperator, the operator algebra on block operators, the Jacobians
 * of composed operators) is an operator on multi-forms whose form methods
 * act when it is one by one. A subclass on forms overrides domain(),
 * range() and apply(const Form&, Form&); one on multi-forms overrides
 * domains(), ranges() and apply(const MultiForm&, MultiForm&).
 *
 * Operators are built once (type checks, stencil and geometry factors
 * precomputed, optional assembly) and applied many times. Construction
 * throws TypeError on incompatible spaces; apply() only checks that its
 * arguments belong to domain() and range().
 *
 * Every linear operator can present itself to PETSc either matrix-free
 * (shell()) or assembled (assemble()), so `KSP`, `SNES` and `TS` work on
 * it unchanged.
 *
 * Invariants checked by the test suite for every concrete operator:
 * - shell(), assemble() and apply() agree;
 * - \f$\langle A x, y \rangle = \langle x, A^T y \rangle\f$ in the
 *   Euclidean inner product of the coefficient vectors;
 * - \f$\langle A x, \beta \rangle = \langle x, A^\dagger \beta \rangle\f$
 *   in the duality pairing, for pairing_adjoint().
 */
class LinearOperator : public std::enable_shared_from_this<LinearOperator> {
public:
    LinearOperator() = default;
    LinearOperator(const LinearOperator&) = delete;
    LinearOperator& operator=(const LinearOperator&) = delete;
    virtual ~LinearOperator();

    /// @brief The space \f$V\f$ of inputs; for an operator on multi-forms, the one component of domains() (null for several).
    [[nodiscard]] virtual const SpacePtr& domain() const;

    /// @brief The space \f$W\f$ of outputs; for an operator on multi-forms, the one component of ranges() (null for several).
    [[nodiscard]] virtual const SpacePtr& range() const;

    /// @brief The inputs as a multi-form space; for an operator on forms, the product of domain() alone.
    [[nodiscard]] virtual const MultiSpacePtr& domains() const;

    /// @brief The outputs as a multi-form space; for an operator on forms, the product of range() alone.
    [[nodiscard]] virtual const MultiSpacePtr& ranges() const;

    /// @brief Number of block rows: the components of ranges() (1 for an operator on forms).
    [[nodiscard]] std::size_t rows() const { return ranges()->size(); }

    /// @brief Number of block columns: the components of domains() (1 for an operator on forms).
    [[nodiscard]] std::size_t cols() const { return domains()->size(); }

    /**
     * @brief Block \f$A_{ij}\f$, an operator on forms, or null for a zero
     *        block. An operator on forms is its own block (0, 0).
     * @throws Error if out of range.
     */
    [[nodiscard]] virtual OpPtr block(std::size_t i, std::size_t j) const;

    /**
     * @brief \f$y = A x\f$.
     * @throws TypeError for an operator on several forms.
     */
    virtual void apply(const Form& x, Form& y) const;

    /// @brief \f$y = A x\f$ on multi-forms of domains() and ranges(); @p y must not share memory with @p x.
    virtual void apply(const MultiForm& x, MultiForm& y) const;

    /// @brief \f$y \mathrel{+}= a A x\f$. The default calls apply() into a temporary.
    virtual void apply_add(const Form& x, Form& y, Scalar a = 1) const;

    /**
     * @brief Algebraic transpose \f$x = A^T y\f$ of the coefficient matrix.
     *
     * Every operator of the library with a matrix-free apply() also has a
     * matrix-free transpose. The default, for operators that do not
     * override it, multiplies by the transpose of the cached assembled
     * matrix.
     */
    virtual void apply_transpose(const Form& y, Form& x) const;

    /// @brief Algebraic transpose \f$x = A^T y\f$ on multi-forms.
    virtual void apply_transpose(const MultiForm& y, MultiForm& x) const;

    /// @brief Convenience: a new form \f$A x\f$ in range().
    [[nodiscard]] Form operator()(const Form& x) const;

    /// @brief Convenience: a new multi-form \f$A x\f$ in ranges().
    [[nodiscard]] MultiForm operator()(const MultiForm& x) const;

    /// @brief The expression node \f$A x\f$ (see Expr, ComposedOperator); Expr is declared with ComposedOperator.
    [[nodiscard]] Expr operator()(const Expr& x) const;

    /**
     * @brief Adjoint under the duality pairing.
     *
     * Returns \f$A^\dagger : W^* \to V^*\f$, where \f$V^*\f$ is
     * `domain()->dual_space()`, such that
     * \f$\langle A x, \beta \rangle = \langle x, A^\dagger \beta \rangle\f$
     * exactly. The default is built from apply_transpose() and the sign
     * pattern of the pairing; operators with a cheaper kernel override it.
     * For the exterior derivative it is, up to sign, the dual-complex
     * exterior derivative.
     */
    [[nodiscard]] virtual OpPtr pairing_adjoint() const;

    /// @brief A `MATSHELL` that calls apply() and apply_transpose() (on the monolithic layout of a block operator). Owned by the caller.
    [[nodiscard]] virtual Mat shell() const;

    /// @brief An assembled sparse matrix of type @p type. Owned by the caller.
    [[nodiscard]] virtual Mat assemble(MatType type = MATAIJKOKKOS) const;

    /**
     * @brief Refill @p A, a matrix returned earlier by assemble() of this
     *        operator, with the current coefficients.
     *
     * The handle @p A stays valid, so a `KSP` or `SNES` holding it sees the
     * new values (its object state changes). Operators whose coefficients
     * depend on a frozen form (fix_left(), fix_right(), Jacobians) are
     * refilled after that form changed. Products keep their assembled
     * factors and the symbolic phase of the matrix product, and redo only
     * the numeric phase while the sparsity patterns of the factors are
     * unchanged (symbolic_products() counts the symbolic phases); sums and
     * scalings refill their terms the same way. The default assembles a new
     * matrix and copies its values into @p A, which grows when the pattern
     * changed (an upwind side that flipped); this is always correct.
     *
     * @throws Error if @p A does not have the sizes of this operator.
     */
    virtual void assemble_into(Mat A) const;

    /**
     * @brief The number of symbolic matrix-product phases that assemble_into()
     *        has run in this operator and its operands, for tests and
     *        diagnostics.
     *
     * Each product runs one at its first refill (nested products
     * included), and again only when a factor's sparsity pattern changed:
     * a product refilled with unchanged factor patterns adds none. The
     * default is 0.
     */
    [[nodiscard]] virtual std::size_t symbolic_products() const noexcept { return 0; }

    /**
     * @brief The assembled transpose \f$A^T\f$ of the coefficient matrix,
     *        of type @p type. Owned by the caller.
     *
     * transpose() assembles through it, and pairing_adjoint() assembles
     * \f$S_V A^T S_W\f$ from it. The default transposes assemble()
     * (`MatTranspose`).
     */
    [[nodiscard]] virtual Mat assemble_transpose(MatType type = MATAIJKOKKOS) const;

    /// @brief True when the coefficient matrix is diagonal; inverse() is then exact.
    [[nodiscard]] virtual bool is_diagonal() const noexcept { return false; }

    /**
     * @brief True when this operator is the identity on its space.
     *
     * True for identity(), and for compositions and unit multiples of it.
     * Solvers use it to skip the solve with an identity left-hand side.
     */
    [[nodiscard]] virtual bool is_identity() const noexcept { return false; }

    /**
     * @brief The operator this one forwards every call to unchanged, or null.
     *
     * A wrapper that only keeps objects alive (such as the Python bindings'
     * operators that hold the forms they read) returns the operator it
     * wraps, so that frozen_apply() sees through it when it lowers an
     * operator to a differentiable node. Default: null.
     */
    [[nodiscard]] virtual OpPtr forwarded() const { return nullptr; }

    /**
     * @name Data: natural boundary data and exterior values
     *
     * A form carries data beside its owned values: natural boundary data
     * on the extended dual boundary cells and exterior values on the cells
     * outside the domain (see Form::add_data()). An operator that reads the
     * data of its argument is affine in the owned values,
     * \f$A x + L_A g\f$, and one that writes data of its result gives
     * them as a linear function of the argument. Assembled matrices and the
     * solvers keep the linear part in the owned values; the data parts take
     * part in derivatives: a tangent that carries data computes
     * \f$A \dot x + L_A \dot g\f$ with apply(), and when
     * has_data_transpose() holds, apply_transpose() of a covector \f$w\f$
     * returns \f$A^T w\f$ with the data part \f$L_A^T w\f$ on the
     * cells outside the domain (Form::data_dot() pairs it with \f$g\f$),
     * and reads the data part of \f$w\f$ where apply() writes data:
     * \f$\langle A x, w \rangle + \langle (A x)_{\mathrm{data}}, w_{\mathrm{data}} \rangle =
     * \langle x, A^T w \rangle + \langle g, (A^T w)_{\mathrm{data}} \rangle\f$.
     * The contract tests check that every operator states what it reads
     * and writes.
     * @{
     */

    /// @brief Whether apply() reads the natural boundary data of its argument. Default: false.
    [[nodiscard]] virtual bool reads_boundary_data() const noexcept { return false; }

    /// @brief Whether apply() reads the exterior values of its argument. Default: false.
    [[nodiscard]] virtual bool reads_exterior_values() const noexcept { return false; }

    /// @brief Whether apply() writes natural boundary data of its result. Default: false.
    [[nodiscard]] virtual bool writes_boundary_data() const noexcept { return false; }

    /// @brief Whether apply() writes exterior values of its result. Default: false.
    [[nodiscard]] virtual bool writes_exterior_values() const noexcept { return false; }

    /// @brief Whether the operator reads or writes data at all.
    [[nodiscard]] bool touches_data() const noexcept
    {
        return reads_boundary_data() || reads_exterior_values() || writes_boundary_data() || writes_exterior_values();
    }

    /**
     * @brief Whether apply_transpose() is the transpose with the data parts
     *        (see above). Default: true for an operator that neither reads
     *        nor writes data (its transpose returns no data part).
     *
     * A derivative graph that needs the transpose of an operator that
     * touches data without it throws TypeError naming the operator.
     */
    [[nodiscard]] virtual bool has_data_transpose() const noexcept { return !touches_data(); }

    /** @} */

    /**
     * @brief Summary of the state the coefficients depend on: it changes
     *        whenever the coefficients may have changed.
     *
     * Operators built from a frozen form (BilinearOperator::fix_left(),
     * fix_right()) return Form::state() of that form, so cached_matrix() is
     * reassembled after the form changes, and LinearSolver refills its
     * matrix. Products, sums, scalings, transposes and pairing adjoints
     * return the sum of their operands' keys (states only increase, so the
     * sum changes when any of them does). Operators whose coefficients are
     * fixed at construction keep the default, 0.
     */
    [[nodiscard]] virtual PetscObjectState cache_key() const { return 0; }

    /// @brief Name used in error messages and `-mat_view` output.
    [[nodiscard]] virtual std::string name() const;

    /// @cond INTERNAL
    // Writes the statements of this operator for the stencil representation
    // (src/ir/builder.hpp) into b; false when the operator has none and stays
    // an opaque call. The default lowers the operator that forwarded()
    // names, if any (wrappers such as the Python bindings' handles), or the
    // expansion of a composite (products, sums, scalings, pairing adjoints,
    // frozen interior products: detail::lower_lowerable()).
    [[nodiscard]] virtual bool lower(ir::NodeBuilder& b) const;
    // The statements of the transpose (its input b.input(0) in the range, its
    // output in the domain), for operators whose transpose the gather form
    // of lower() does not give, those that read or write data (exterior
    // values, natural boundary data), or gives with more work than needed
    // (the high-order stars, summed axis by axis). False by default; the transpose node
    // then tries the gather form.
    [[nodiscard]] virtual bool lower_transpose(ir::NodeBuilder& b) const;
    // The operator (with `transpose` its transpose) as a graph of its own
    // whose nodes all have statements, for an operator that is a chain of
    // stencils with a ghost exchange between them (the collocation Hodge
    // stars and their Chebyshev sweeps) and so has none of its own: compiled
    // graphs run the kernels of that graph in place of the operator. Null
    // when it has none; by default that of the operator forwarded() names.
    [[nodiscard]] virtual std::shared_ptr<const ComposedOperator> kernel_chain(bool transpose) const;
    /// @endcond

protected:
    /**
     * @brief assemble() computed once and kept until cache_key() changes.
     *
     * The default apply_transpose() multiplies by its transpose.
     */
    [[nodiscard]] Mat cached_matrix() const;

    /// @brief Throw TypeError unless @p x and @p y belong to domain() and range().
    void check_args(const Form& x, const Form& y) const;

    /// @cond INTERNAL
    // apply(), apply_transpose() and assemble() by the statements that
    // lower() writes, for the operators that define themselves by them:
    // their generated kernels, built at the first use, or the host evaluator
    // of the statements where kernels cannot be built. The transpose writes
    // (or clears) the data part of x; the matrix is computed on the host.
    void apply_statements(const Form& x, Form& y) const;
    void apply_statements_transpose(const Form& y, Form& x) const;
    [[nodiscard]] Mat assemble_statements(MatType type) const;
    /// @endcond

private:
    detail::OwnStatements& own_statements() const;
    mutable MultiSpacePtr domains_, ranges_; // the products of domain() and range(), built on first use
    mutable Mat cached_ = nullptr;
    mutable PetscObjectState cached_key_ = 0;
    mutable std::shared_ptr<detail::OwnStatements> own_statements_;
    mutable std::unique_ptr<Form> add_tmp_; // the temporary of the default apply_add(), kept between calls
};

/// @brief Options for operators inverted with a Krylov solver.
struct KSPOptions {
    std::string prefix;             ///< PETSc options prefix for the internal `KSP`.
    Real rtol = 1e-10;              ///< Relative tolerance.
    OpPtr preconditioner = nullptr; ///< Operator assembled for the preconditioner (Jacobi when it is diagonal); null
                                    ///< uses the operator itself.
    /// Approximate inverse \f$B \approx A^{-1}\f$, from the range of the operator to its domain, applied as the
    /// preconditioner without a matrix (symmetric positive definite for CG); excludes preconditioner and pc_type.
    OpPtr approximate_inverse = nullptr;
    std::string ksp_type;           ///< Default `KSPType` (for example `KSPCG` for an SPD operator); empty: GMRES.
    std::string pc_type;            ///< Default `PCType`; empty: Jacobi for a diagonal preconditioner, else PETSc's default.
};

// Operator algebra. Composition is lazy; each function checks space
// compatibility and throws TypeError on a mismatch. assemble() on a composite
// uses MatMatMult, MatAXPY and diagonal inversion where possible.

/// @brief \f$A \circ B\f$. Requires `B->range() == A->domain()`.
[[nodiscard]] OpPtr operator*(OpPtr A, OpPtr B);

/// @brief \f$A + B\f$. Requires equal domains and equal ranges.
[[nodiscard]] OpPtr operator+(OpPtr A, OpPtr B);

/// @brief \f$A - B\f$. Requires equal domains and equal ranges.
[[nodiscard]] OpPtr operator-(OpPtr A, OpPtr B);

/// @brief \f$a A\f$.
[[nodiscard]] OpPtr operator*(Scalar a, OpPtr A);

/**
 * @brief \f$A^{-1}\f$.
 *
 * Exact and pointwise when `A->is_diagonal()`; otherwise each application
 * runs a `KSP` solve configured by @p options. The matrix is assembled (or
 * the diagonal extracted) when the inverse is built, so an inverse of an
 * operator that depends on a frozen form does not follow later changes of
 * that form; build a new inverse instead.
 */
[[nodiscard]] OpPtr inverse(OpPtr A, KSPOptions options = {});

/// @brief The identity on @p space.
[[nodiscard]] OpPtr identity(SpacePtr space);

/**
 * @brief The identity of coefficients from @p from to @p to, two spaces
 *        with the same layout: \f$y_i = x_i\f$.
 *
 * Identifies the values of two spaces that number their cells alike, such
 * as the dual faces and the primal edges of a staggered grid whose dual
 * complex is the cell-centred one (Yee), so that a scheme that pairs them
 * one to one can be written as a graph (Expr). Not a map of the
 * represented fields. Its transpose is layout_identity(to, from), and it
 * assembles to the identity matrix.
 * @throws TypeError if the global or the local sizes differ.
 */
[[nodiscard]] OpPtr layout_identity(SpacePtr from, SpacePtr to);

/**
 * @brief The same linear map of fiber values on every cell,
 *        \f$y_{c,r} = \sum_k M_{rk}\, x_{c,k}\f$, from @p from to @p to,
 *        two spaces that number their cells alike.
 *
 * @p matrix is \f$M\f$ row by row, rank(to) rows of rank(from) entries
 * (the fiber ranks of the bundles). It writes per-cell fiber algebra as
 * graph nodes: the sum of the components of a vector-valued density
 * (one row of ones, to a scalar density on the same cells), its transpose
 * (a scalar copied to every component), and the rotation of a vector by
 * a constant matrix (a Coriolis term). Not a map of the represented
 * fields: the values are read as they are stored. Its transpose is
 * the map of \f$M^T\f$ from @p to to @p from; it assembles to a block
 * diagonal matrix.
 * @throws TypeError if the matrix has the wrong size or the spaces have
 *         different numbers of cells (globally or on some rank).
 */
[[nodiscard]] OpPtr fiber_map(SpacePtr from, SpacePtr to, std::vector<Scalar> matrix);

/**
 * @brief The diagonal operator \f$y_i = d_i x_i\f$ on the space of @p d.
 *
 * Holds @p d (pass a copy() to keep using the form). Its own transpose,
 * `is_diagonal()`, and assembled as a diagonal matrix; inverse() of it is
 * exact. Used for the Jacobians of pointwise maps (PointwiseMap) and for
 * diagonal left-hand sides.
 */
[[nodiscard]] OpPtr diagonal(Form d);

/// @brief The algebraic transpose \f$A^T : W \to V\f$ as an operator.
[[nodiscard]] OpPtr transpose(OpPtr A);


} // namespace declib
