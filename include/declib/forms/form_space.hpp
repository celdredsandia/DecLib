/**
 * @file form_space.hpp
 * @brief The discrete space of forms of one FormType.
 */
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include <petscdm.h>
#include <petscis.h>

#include "declib/core/types.hpp"
#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form_type.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/topology/cell_set.hpp"

namespace declib {

class DiscreteManifold;
class Form;
class FormSpace;

namespace detail {
/// The cell measures of a 0-form or n-form space, computed once and kept by the space (pointwise operations).
Vec cached_cell_measures(const FormSpace& space);
} // namespace detail

/// @brief Shared pointer to an immutable FormSpace.
using SpacePtr = std::shared_ptr<const FormSpace>;

/**
 * @brief The space of discrete forms of one FormType on a DiscreteManifold.
 *
 * A FormSpace plays the role of a PETSc `DM`: it fixes the layout, ghost
 * exchange and parallel decomposition, while Form plays the role of a
 * `Vec`. Spaces are created by DiscreteManifold::space() and are immutable.
 *
 * Two spaces are interchangeable for operators when they belong to the same
 * manifold and have the same FormType (see same_type_as()); essential
 * conditions do not change the layout.
 */
class FormSpace : public std::enable_shared_from_this<FormSpace> {
public:
    virtual ~FormSpace();

    /// @brief The manifold this space is defined on.
    [[nodiscard]] const DiscreteManifold& manifold() const noexcept;

    /// @brief Shared handle to the manifold.
    [[nodiscard]] const std::shared_ptr<const DiscreteManifold>& manifold_ptr() const noexcept;

    /// @brief Degree, orientation and fiber of the forms in this space.
    [[nodiscard]] const FormType& type() const noexcept;

    /// @brief Cells the values live on, from the manifold's GridMapping.
    [[nodiscard]] CellSet cells() const noexcept;

    /// @brief True if @p other has the same manifold and FormType, and both or neither are boundary spaces
    ///        (and global spaces).
    [[nodiscard]] bool same_type_as(const FormSpace& other) const noexcept;

    /// @brief True for spaces of forms on the boundary \f$\partial M\f$ (BoundaryFormSpace).
    [[nodiscard]] virtual bool is_boundary() const noexcept { return false; }

    /// @brief True for spaces of numbers shared by all ranks (GlobalSpace), which have no cells.
    [[nodiscard]] virtual bool is_global() const noexcept { return false; }

    /// @brief Layout `DM`: a `DMStag` on structured grids.
    [[nodiscard]] virtual DM dm() const noexcept = 0;

    /// @brief Number of locally owned values (cells times fiber rank).
    [[nodiscard]] virtual std::size_t local_size() const = 0;

    /// @brief Number of values over all ranks.
    [[nodiscard]] virtual PetscInt global_size() const = 0;

    /// @brief A new form with all values zero.
    [[nodiscard]] Form zeros() const;

    /**
     * @brief A new form holding the de Rham map of @p omega, given by its components.
     *
     * Same as from_function(omega, FieldKind::Components, quad).
     * @throws TypeError for degree-1 forms in 2D, which must say whether
     *         they are 1-forms or \f$(n-1)\f$-forms.
     */
    [[nodiscard]] Form from_function(const FormFunction& omega, Quadrature quad = {}) const;

    /**
     * @brief A new form holding the de Rham map of @p omega, read as @p kind.
     * @throws TypeError if @p kind does not fit this space, see components_of().
     */
    [[nodiscard]] Form from_function(const FormFunction& omega, FieldKind kind, Quadrature quad = {}) const;

    /**
     * @brief A new form holding a smooth vector field @p u.
     *
     * @p u writes \f$n\f$ components (times the fiber rank). The space
     * decides how they are stored:
     * - a 0-form with values in the tangent bundle (or a trivial bundle of
     *   rank \f$n\f$): the components at each point;
     * - a 1-form (\f$n \ne 2\f$): line integrals \f$\int u \cdot t\f$;
     * - an \f$(n-1)\f$-form (\f$n \ne 2\f$): fluxes \f$\int u \cdot \nu\f$.
     *
     * In 2D, 1-forms and \f$(n-1)\f$-forms coincide; use the overload with a
     * FieldKind.
     * @throws TypeError if the space holds none of these, or is a degree-1
     *         space in 2D.
     */
    [[nodiscard]] Form from_vector_field(const FormFunction& u, Quadrature quad = {}) const;

    /**
     * @brief A new form holding a smooth vector field @p u read as @p kind.
     *
     * @p kind is FieldKind::OneForm or FieldKind::NMinusOneForm, or
     * FieldKind::Components for a vector-valued 0-form.
     * @throws TypeError if @p kind does not fit this space.
     */
    [[nodiscard]] Form from_vector_field(const FormFunction& u, FieldKind kind, Quadrature quad = {}) const;

    /**
     * @brief The space this one pairs with.
     *
     * Same manifold, degree \f$n-k\f$, opposite orientation, dual bundle.
     * The duality pairing \f$V \times V^* \to \mathbb{R}\f$ between the two
     * is metric-free, and is where variational derivatives and pairing
     * adjoints take their values. Both spaces store their values on the same
     * primal cells, with the same layout.
     *
     * For a boundary space the partner is the boundary space of degree
     * \f$n-1-k\f$, opposite orientation and dual bundle, paired by
     * BoundaryTopologicalPairing.
     */
    [[nodiscard]] SpacePtr dual_space() const;

    /**
     * @brief The space of the same type on the boundary, `manifold().boundary_space(type())`.
     *
     * Holds the traces of forms hosted on the primal complex, or the
     * natural boundary data of forms hosted on the dual complex; see
     * BoundaryFormSpace and Form::boundary_values().
     * @throws TypeError for \f$n\f$-forms or a boundary space.
     */
    [[nodiscard]] SpacePtr boundary_space() const;

    /**
     * @brief A copy of this space with essential boundary conditions.
     *
     * The returned space has the same type and layout. Its conditions are
     * imposed on assembled systems by apply_essential().
     *
     * @throws TypeError if the forms of this space have no cells on the
     *         boundary (for example forms hosted on the dual complex), if
     *         a region names a periodic axis or overlaps a region of a
     *         natural condition, or if @ref EssentialCondition::codifferential_value
     *         is given for a 0-form.
     */
    [[nodiscard]] SpacePtr with_essential(std::vector<EssentialCondition> conditions) const;

    /// @brief Essential conditions of this space.
    [[nodiscard]] std::span<const EssentialCondition> essential_conditions() const noexcept;

    /**
     * @brief A copy of this space with natural boundary conditions (data on
     *        the extended dual boundary cells, see NaturalCondition).
     *
     * The returned space has the same type and layout, and keeps the
     * conditions it had; the new ones are added.
     *
     * @throws TypeError for a boundary space, a region that names a periodic
     *         axis or overlaps a region of an essential condition, a field
     *         that does not fit the complex hosting the forms or their degree
     *         (see NaturalCondition), or a function whose FieldKind does not
     *         fit the form it describes.
     */
    [[nodiscard]] SpacePtr with_natural(std::vector<NaturalCondition> conditions) const;

    /// @brief Natural conditions of this space.
    [[nodiscard]] std::span<const NaturalCondition> natural_conditions() const noexcept;

    /**
     * @brief Global indices of the locally owned values fixed by @p region.
     * @return A new `IS` owned by the caller.
     */
    [[nodiscard]] virtual IS boundary_indices(const BoundaryRegion& region) const = 0;

protected:
    /// @brief Called by backend implementations.
    FormSpace(std::shared_ptr<const DiscreteManifold> manifold, FormType type);

    /// @brief A copy of the backend space carrying @p essential and @p natural conditions.
    [[nodiscard]] virtual SpacePtr clone_with(std::vector<EssentialCondition> essential,
                                              std::vector<NaturalCondition> natural) const = 0;

    /**
     * @brief Check that @p region names a part of the boundary of this
     *        space's grid; throws TypeError otherwise.
     *
     * Does not look at the complex hosting the forms: with_essential() and
     * boundary_indices() check that themselves.
     */
    virtual void validate_region(const BoundaryRegion& region) const = 0;

    /**
     * @brief De Rham map of @p components into @p out, called by from_function().
     *
     * The default calls Geometry::de_rham(); boundary spaces integrate over
     * their own cells.
     */
    virtual void de_rham(const FormFunction& components, Form& out, Quadrature quad) const;

private:
    friend Vec detail::cached_cell_measures(const FormSpace& space);

    std::shared_ptr<const DiscreteManifold> manifold_;
    FormType type_;
    mutable Vec measures_ = nullptr; // cell measures, computed on first use by pointwise operations

protected:
    /// @brief Essential conditions, set by clone_with() implementations.
    std::vector<EssentialCondition> essential_;
    /// @brief Natural conditions, set by clone_with() implementations.
    std::vector<NaturalCondition> natural_;
};

} // namespace declib
