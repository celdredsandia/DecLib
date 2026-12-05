/**
 * @file multi_operator.hpp
 * @brief Block linear operators between multi-form spaces (MultiOperator).
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <petscmat.h>

#include "declib/core/types.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

class MultiOperator;

/// @brief Shared pointer to an immutable MultiOperator.
using MultiOpPtr = std::shared_ptr<const MultiOperator>;

/**
 * @brief A block linear operator
 *        \f$A : V_0 \times \dots \times V_{n-1} \to W_0 \times \dots \times W_{m-1}\f$,
 *        \f$(A x)_i = \sum_j A_{ij} x_j\f$.
 *
 * Each block \f$A_{ij} : V_j \to W_i\f$ is a LinearOperator or null (a zero
 * block). The operator has the whole capability contract of a
 * LinearOperator, block by block:
 *
 * - apply() and the matrix-free apply_transpose(), \f$(A^T y)_j = \sum_i A_{ij}^T y_i\f$;
 * - pairing_adjoint(), \f$(A^\dagger)_{ji} = (A_{ij})^\dagger\f$, so that
 *   \f$\sum_i \langle (A x)_i, \beta_i \rangle = \sum_j \langle x_j, (A^\dagger \beta)_j \rangle\f$;
 * - shell(), a `MATSHELL` on the monolithic layout of MultiFormSpace;
 * - assemble() as a `MATNEST` of the assembled blocks (the default; what
 *   `PCFIELDSPLIT` wants) or as one monolithic matrix of an AIJ type (for
 *   direct solvers and algebraic multigrid on the whole system),
 *   assemble_transpose() and assemble_into().
 *
 * Products, sums, scalar multiples and transposes of block operators are
 * block operators (see the free functions below).
 */
class MultiOperator : public std::enable_shared_from_this<MultiOperator> {
public:
    /**
     * @brief The block operator with blocks @p blocks (row major; null for a zero block).
     *
     * The spaces are taken from the blocks; a row or column whose blocks are
     * all null needs @p range or @p domain.
     * @throws TypeError if the rows have different lengths, a block's spaces
     *         do not match its row's range or column's domain, or a space
     *         cannot be inferred.
     */
    [[nodiscard]] static MultiOpPtr create(std::vector<std::vector<OpPtr>> blocks, MultiSpacePtr domain = {},
                                           MultiSpacePtr range = {});

    virtual ~MultiOperator() = default;

    /// @brief The product of the spaces of the columns.
    [[nodiscard]] const MultiSpacePtr& domain() const noexcept { return domain_; }
    /// @brief The product of the spaces of the rows.
    [[nodiscard]] const MultiSpacePtr& range() const noexcept { return range_; }

    /// @brief Number of block rows.
    [[nodiscard]] std::size_t rows() const noexcept { return blocks_.size(); }
    /// @brief Number of block columns.
    [[nodiscard]] std::size_t cols() const noexcept { return domain_->size(); }

    /// @brief Block \f$A_{ij}\f$, null for a zero block. @throws Error if out of range.
    [[nodiscard]] const OpPtr& block(std::size_t i, std::size_t j) const;

    /// @brief \f$y = A x\f$; @p y must not share memory with @p x.
    virtual void apply(const MultiForm& x, MultiForm& y) const;

    /// @brief \f$A x\f$ as a new multi-form.
    [[nodiscard]] MultiForm operator()(const MultiForm& x) const;

    /// @brief Algebraic transpose \f$x = A^T y\f$, matrix-free when the blocks' transposes are.
    virtual void apply_transpose(const MultiForm& y, MultiForm& x) const;

    /// @brief The pairing adjoint, \f$(A^\dagger)_{ji} = (A_{ij})^\dagger\f$, between the dual spaces.
    [[nodiscard]] MultiOpPtr pairing_adjoint() const;

    /// @brief A `MATSHELL` that calls apply() and apply_transpose() on the monolithic layout. Owned by the caller.
    [[nodiscard]] Mat shell() const;

    /**
     * @brief The assembled operator, owned by the caller.
     *
     * `MATNEST` (default): each non-null block assembled in `MATAIJKOKKOS`,
     * nested with the index sets MultiFormSpace::global_is(); vectors made
     * from it are `VECKOKKOS`. An AIJ type (`MATAIJKOKKOS`, `MATAIJ`): one
     * monolithic matrix in the MultiFormSpace layout, assembled in that type.
     */
    [[nodiscard]] Mat assemble(MatType type = MATNEST) const;

    /// @brief The assembled transpose, in the same types as assemble(). Owned by the caller.
    [[nodiscard]] Mat assemble_transpose(MatType type = MATNEST) const;

    /**
     * @brief Refill @p A, a matrix previously returned by assemble(), after
     *        the forms the blocks hold changed.
     *
     * A `MATNEST` is refilled block by block (LinearOperator::assemble_into()),
     * keeping its blocks; a monolithic matrix is reassembled and copied.
     * @throws Error for a `MATNEST` without a block that is now non-null.
     */
    void assemble_into(Mat A) const;

    /// @brief True when square with identity diagonal blocks and null off-diagonal blocks.
    [[nodiscard]] bool is_identity() const noexcept;

    /// @brief True when the off-diagonal blocks are null and the diagonal blocks are diagonal.
    [[nodiscard]] bool is_diagonal() const noexcept;

    /// @brief The single block of a one-by-one operator (a zero operator if it is null). @throws TypeError otherwise.
    [[nodiscard]] OpPtr as_operator() const;

    /**
     * @brief The sum of the blocks' LinearOperator::cache_key(): changes
     *        whenever a block's coefficients may have changed.
     *
     * LinearSolver uses it to decide when to refill its matrix.
     */
    [[nodiscard]] PetscObjectState cache_key() const;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;

protected:
    /// @brief For derived classes: blocks and spaces already checked by create().
    MultiOperator(std::vector<std::vector<OpPtr>> blocks, MultiSpacePtr domain, MultiSpacePtr range);

    /// @brief Check blocks against spaces and infer the missing spaces (used by create()).
    static void check(const std::vector<std::vector<OpPtr>>& blocks, MultiSpacePtr& domain, MultiSpacePtr& range);

private:
    std::vector<std::vector<OpPtr>> blocks_;
    MultiSpacePtr domain_, range_;
};

/// @brief The block product \f$(AB)_{ik} = \sum_j A_{ij} B_{jk}\f$. Requires `B->range()` to match `A->domain()`.
[[nodiscard]] MultiOpPtr operator*(MultiOpPtr A, MultiOpPtr B);

/// @brief \f$A + B\f$, block by block. Requires equal domains and ranges.
[[nodiscard]] MultiOpPtr operator+(MultiOpPtr A, MultiOpPtr B);

/// @brief \f$A - B\f$, block by block. Requires equal domains and ranges.
[[nodiscard]] MultiOpPtr operator-(MultiOpPtr A, MultiOpPtr B);

/// @brief \f$a A\f$.
[[nodiscard]] MultiOpPtr operator*(Scalar a, MultiOpPtr A);

/// @brief The algebraic transpose, \f$(A^T)_{ji} = A_{ij}^T\f$.
[[nodiscard]] MultiOpPtr transpose(MultiOpPtr A);

/// @brief The identity on @p space.
[[nodiscard]] MultiOpPtr identity(MultiSpacePtr space);

/// @brief The block-diagonal operator with diagonal blocks @p blocks (none null).
[[nodiscard]] MultiOpPtr block_diag(std::vector<OpPtr> blocks);

} // namespace declib
