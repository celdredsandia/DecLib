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
 *        \f$(A x)_i = \sum_j A_{ij} x_j\f$: the LinearOperator on
 *        multi-forms given by its blocks.
 *
 * A MultiOperator is a LinearOperator, so every function that takes an
 * OpPtr takes it; a one-by-one block operator also acts on forms.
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
class MultiOperator : public LinearOperator {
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

    /**
     * @brief @p A as a block operator: itself when it is one, otherwise the
     *        one-by-one block operator of the operator on forms @p A.
     */
    [[nodiscard]] static MultiOpPtr from(OpPtr A);

    /// @brief The product of the spaces of the columns.
    [[nodiscard]] const MultiSpacePtr& domains() const noexcept override { return domain_; }
    /// @brief The product of the spaces of the rows.
    [[nodiscard]] const MultiSpacePtr& ranges() const noexcept override { return range_; }
    /// @brief The one column space of a one-column operator, else null.
    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    /// @brief The one row space of a one-row operator, else null.
    [[nodiscard]] const SpacePtr& range() const noexcept override;

    /// @brief Block \f$A_{ij}\f$, null for a zero block. @throws Error if out of range.
    [[nodiscard]] OpPtr block(std::size_t i, std::size_t j) const override;

    /// @brief \f$y = A x\f$; @p y must not share memory with @p x.
    void apply(const MultiForm& x, MultiForm& y) const override;

    /// @brief \f$y = A x\f$ for a one-by-one operator. @throws TypeError otherwise.
    void apply(const Form& x, Form& y) const override;

    /// @brief Algebraic transpose \f$x = A^T y\f$, matrix-free when the blocks' transposes are.
    void apply_transpose(const MultiForm& y, MultiForm& x) const override;

    /// @brief Algebraic transpose for a one-by-one operator. @throws TypeError otherwise.
    void apply_transpose(const Form& y, Form& x) const override;

    using LinearOperator::operator();

    /// @brief The pairing adjoint, \f$(A^\dagger)_{ji} = (A_{ij})^\dagger\f$, between the dual spaces.
    [[nodiscard]] OpPtr pairing_adjoint() const override;

    /// @brief A `MATSHELL` that calls apply() and apply_transpose() on the monolithic layout. Owned by the caller.
    [[nodiscard]] Mat shell() const override;

    /**
     * @brief The assembled operator: a `MATNEST` of the blocks assembled as
     *        `MATAIJKOKKOS` for @p type `MATNEST`, otherwise one monolithic
     *        matrix of @p type (assembled through COO). Owned by the caller.
     *
     * Through a MultiOpPtr the default is `MATNEST`; through an OpPtr it is
     * the LinearOperator default, a monolithic `MATAIJKOKKOS`.
     */
    [[nodiscard]] Mat assemble(MatType type = MATNEST) const override;

    /// @brief The assembled transpose, in the same types as assemble(). Owned by the caller.
    [[nodiscard]] Mat assemble_transpose(MatType type = MATNEST) const override;

    /**
     * @brief Refill @p A, a matrix returned by assemble(): block by block for
     *        a `MATNEST`, by a new assembly and a copy otherwise.
     */
    void assemble_into(Mat A) const override;

    /// @brief True when square with identity diagonal blocks and null off-diagonal blocks.
    [[nodiscard]] bool is_identity() const noexcept override;

    /// @brief True when the off-diagonal blocks are null and the diagonal blocks are diagonal.
    [[nodiscard]] bool is_diagonal() const noexcept override;

    /// @brief The single block of a one-by-one operator (a zero operator if it is null). @throws TypeError otherwise.
    [[nodiscard]] OpPtr as_operator() const;

    /// @brief The sum of the blocks' cache keys.
    [[nodiscard]] PetscObjectState cache_key() const override;

    /// @brief Name used in error messages.
    [[nodiscard]] std::string name() const override;

protected:
    /// @brief For derived classes: blocks and spaces already checked by create().
    MultiOperator(std::vector<std::vector<OpPtr>> blocks, MultiSpacePtr domain, MultiSpacePtr range);

    /// @brief Check blocks against spaces and infer the missing spaces (used by create()).
    static void check(const std::vector<std::vector<OpPtr>>& blocks, MultiSpacePtr& domain, MultiSpacePtr& range);

    /// @brief This operator as a MultiOpPtr.
    [[nodiscard]] MultiOpPtr self() const;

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
