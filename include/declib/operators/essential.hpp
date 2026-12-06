/**
 * @file essential.hpp
 * @brief Imposing essential boundary conditions on assembled systems, and writing declared boundary data into forms.
 */
#pragma once

#include <vector>

#include <petscmat.h>

#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

/**
 * @brief Impose the essential conditions of @p space on \f$A x = b\f$.
 *
 * Writes the prescribed values into @p x, then eliminates the constrained
 * rows and columns of @p A (`MatZeroRowsColumns` with unit diagonal) and
 * adjusts @p b so that the solution of the modified system satisfies the
 * conditions and the original equations at all other dofs. Symmetry of
 * @p A is preserved.
 *
 * @param space Space carrying the conditions (see FormSpace::with_essential()).
 * @param A     Square assembled operator on @p space.
 * @param x     Initial guess; receives the boundary values.
 * @param b     Right-hand side; adjusted in place.
 */
void apply_essential(const FormSpace& space, Mat A, Form& x, Form& b);

/**
 * @brief Impose the essential conditions of the components of @p space on a
 *        block system $A x = b$.
 *
 * As apply_essential() for one space, for every component that carries
 * conditions: the prescribed values are written into the component of
 * @p x, and the constrained rows and columns of @p A (a `MATNEST` or a
 * monolithic matrix from MultiOperator::assemble(), in the monolithic
 * numbering) are eliminated with a unit diagonal, moving the known values to
 * @p b. Symmetry of @p A is preserved.
 *
 * @throws TypeError if @p x or @p b do not belong to @p space.
 */
void apply_essential(const MultiFormSpace& space, Mat A, MultiForm& x, MultiForm& b);

/**
 * @brief Write the values prescribed by the essential conditions of
 *        @p space into @p x, leaving its other values unchanged.
 *
 * The first step of apply_essential(), without a matrix: the de Rham map of
 * each condition's function (or its boundary form) on the cells of its
 * region, zero for a condition without a value.
 * @throws TypeError if @p x does not belong to @p space.
 */
void set_essential_values(const FormSpace& space, Form& x);

/// @brief set_essential_values() for every component of @p space. @throws TypeError if @p x does not belong to @p space.
void set_essential_values(const MultiFormSpace& space, MultiForm& x);

/**
 * @brief Write the natural boundary data \f$\mathrm{tr}\,u\f$ declared by
 *        the natural conditions of @p space into the boundary data of @p x.
 *
 * For a space hosted on the dual complex: Form::set_boundary_values() on
 * the region of every condition, with NaturalCondition::value (zero for a
 * condition without one); the values of @p x and its data elsewhere are
 * unchanged. The other fields of a natural condition are data of
 * intermediate forms and are not written. Does nothing for a space hosted
 * on the primal complex. LinearSolver calls it on the solution and on the
 * form it lifts.
 * @throws TypeError if @p x does not belong to @p space.
 */
void set_natural_values(const FormSpace& space, Form& x);

/// @brief set_natural_values() for every component of @p space. @throws TypeError if @p x does not belong to @p space.
void set_natural_values(const MultiFormSpace& space, MultiForm& x);

/// @brief True if a natural condition of @p space carries data that set_natural_values() writes (a dual-hosted space).
[[nodiscard]] bool has_natural_values(const FormSpace& space) noexcept;

/// @brief True if a component of @p space has natural values, see has_natural_values(const FormSpace&).
[[nodiscard]] bool has_natural_values(const MultiFormSpace& space) noexcept;

/**
 * @brief The projection \f$P\f$ that zeroes the degrees of freedom of @p space on @p regions.
 *
 * A diagonal operator on @p space with entries 0 on the cells that
 * FormSpace::boundary_indices() lists for any of @p regions and 1
 * elsewhere, so \f$P^2 = P = P^T\f$. Its range is the relative cochain
 * space \f$C^k(M, \Gamma)\f$ of the cochains that vanish on
 * \f$\Gamma = \bigcup\f$ @p regions. hodge_laplacian() uses it to
 * constrain \f$\delta u\f$ on the essential faces.
 *
 * @param space   Space hosted on the primal complex. Its own essential
 *                conditions play no part.
 * @param regions Boundary regions; an empty list gives the identity.
 * @throws TypeError if @p space is hosted on the dual complex or a region
 *         is invalid for it (see FormSpace::with_essential()).
 */
[[nodiscard]] OpPtr boundary_projection(SpacePtr space, const std::vector<BoundaryRegion>& regions);

} // namespace declib
