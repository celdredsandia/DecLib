/**
 * @file multi_form.hpp
 * @brief Products of form spaces (MultiFormSpace) and their elements (MultiForm).
 */
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <petscis.h>
#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"

namespace declib {

class MultiFormSpace;
class MultiForm;

/**
 * @brief Shared pointer to an immutable MultiFormSpace.
 *
 * A `std::shared_ptr<const MultiFormSpace>` that also converts implicitly
 * from a SpacePtr: a single FormSpace stands for the one-component
 * MultiFormSpace made of it (component name `"0"`), so every function that
 * takes a MultiSpacePtr accepts a FormSpace too, for instance
 * `MultiForm x(V)` or `identity(V)` on a multi-form interface. The
 * conversion is collective on the space's communicator.
 */
class MultiSpacePtr : public std::shared_ptr<const MultiFormSpace> {
public:
    using std::shared_ptr<const MultiFormSpace>::shared_ptr;

    /// @brief The null pointer.
    MultiSpacePtr() noexcept = default;

    /// @brief From a plain shared pointer.
    MultiSpacePtr(std::shared_ptr<const MultiFormSpace> p) noexcept // NOLINT(google-explicit-constructor)
        : std::shared_ptr<const MultiFormSpace>(std::move(p))
    {
    }

    /// @brief The one-component multi-form space of @p space (null for a null @p space).
    MultiSpacePtr(const SpacePtr& space); // NOLINT(google-explicit-constructor)
};

/**
 * @brief The product \f$V_0 \times V_1 \times \dots \times V_{m-1}\f$ of form
 *        spaces: the discrete analogue of a mixed function space.
 *
 * The components may be any form spaces (primal- or dual-hosted, any
 * degree, orientation and bundle, with or without essential conditions,
 * boundary spaces included) of one DiscreteManifold, so they share the
 * communicator and the partition.
 *
 * **Layout.** A MultiForm stores its values in one monolithic global
 * vector of type `VECKOKKOS`, ordered rank by rank and, within a rank,
 * component by component: the owned values of component \f$i\f$ on a rank
 * are contiguous, at local_offset(i) from the rank's first value (the
 * `DMComposite` ordering). global_is() gives the global indices of each
 * component, for `MATNEST` blocks and `PCFIELDSPLIT`.
 *
 * Components have optional names (default `"0"`, `"1"`, ...), used to look
 * them up and, by the solvers, as field-split names.
 */
class MultiFormSpace : public std::enable_shared_from_this<MultiFormSpace> {
public:
    /**
     * @brief The product of @p components.
     * @param components One space per component, at least one.
     * @param names Optional component names: empty, or one unique name per component.
     * @throws TypeError if the components live on different manifolds, or
     *         for an empty list, wrong number of names or repeated names.
     */
    [[nodiscard]] static MultiSpacePtr create(std::vector<SpacePtr> components, std::vector<std::string> names = {});

    /// @brief Number of components.
    [[nodiscard]] std::size_t size() const noexcept { return components_.size(); }

    /// @brief Component @p i. @throws Error if out of range.
    [[nodiscard]] const SpacePtr& component(std::size_t i) const;

    /// @brief All components.
    [[nodiscard]] const std::vector<SpacePtr>& components() const noexcept { return components_; }

    /// @brief Name of component @p i.
    [[nodiscard]] const std::string& name(std::size_t i) const;

    /// @brief Index of the component named @p name. @throws Error if there is none.
    [[nodiscard]] std::size_t index(const std::string& name) const;

    /// @brief The manifold of every component.
    [[nodiscard]] const DiscreteManifold& manifold() const noexcept;

    /// @brief The communicator of the components.
    [[nodiscard]] MPI_Comm comm() const noexcept;

    /// @brief The product of the dual spaces of the components, with the same names.
    [[nodiscard]] MultiSpacePtr dual_space() const;

    /// @brief True if both have as many components, each of the same type (FormSpace::same_type_as()).
    [[nodiscard]] bool same_type_as(const MultiFormSpace& other) const noexcept;

    /// @brief Number of values owned by this rank, over all components.
    [[nodiscard]] PetscInt local_size() const noexcept { return local_size_; }

    /// @brief Number of values over all ranks and components.
    [[nodiscard]] PetscInt global_size() const noexcept { return global_size_; }

    /// @brief Offset of component @p i in this rank's owned values.
    [[nodiscard]] PetscInt local_offset(std::size_t i) const;

    /// @brief Global index of this rank's first value in the monolithic vector.
    [[nodiscard]] PetscInt first_index() const noexcept { return first_; }

    /**
     * @brief The global indices, in the monolithic vector, of the values of
     *        component @p i owned by this rank (a stride). Owned by the caller.
     */
    [[nodiscard]] IS global_is(std::size_t i) const;

    /**
     * @brief The monolithic global index of index @p g of component @p i's
     *        own global numbering (any rank's).
     */
    [[nodiscard]] PetscInt monolithic_index(std::size_t i, PetscInt g) const;

    /**
     * @brief The monolithic indices of the values constrained by essential
     *        conditions of the components (owned by this rank). Owned by the caller.
     */
    [[nodiscard]] IS essential_is() const;

    /// @brief A zero MultiForm in this space.
    [[nodiscard]] MultiForm zeros() const;

private:
    MultiFormSpace(std::vector<SpacePtr> components, std::vector<std::string> names);

    std::vector<SpacePtr> components_;
    std::vector<std::string> names_;
    std::vector<PetscInt> offsets_;                 // local offsets, size()+1 entries
    std::vector<std::vector<PetscInt>> ranges_;     // per component: ownership ranges in its own numbering
    std::vector<PetscInt> firsts_;                  // per rank: first monolithic index
    std::vector<std::vector<PetscInt>> rank_offsets_; // per rank: local offsets of the components
    PetscInt local_size_ = 0, global_size_ = 0, first_ = 0;
};

/**
 * @brief An element of a MultiFormSpace: one form per component.
 *
 * The values live in one monolithic `VECKOKKOS` vector (global_vec()), the
 * one a `KSP` or `SNES` sees. Each component is a persistent Form whose
 * global vector shares memory with its slice of the monolithic vector, so
 * writes through either are seen by the other without copying. Each
 * component keeps its own ghosted local vector, natural boundary data and
 * exterior values, which survive handing the multi-form to a solver.
 * Cached data keyed on Form::state() (ghost values, frozen operators,
 * PETSc's cached norms) stays correct whichever vector is written.
 *
 * Assigning a form to a component (`x[1] = d(u)`) copies the values into
 * the view. The components are valid while the MultiForm lives.
 *
 * Shared memory between the monolithic vector and the components is exact
 * on host and unified-memory backends; separate device memory spaces are
 * untested.
 */
class MultiForm {
public:
    /// @brief A zero multi-form in @p space.
    explicit MultiForm(MultiSpacePtr space);

    /**
     * @brief A multi-form whose monolithic vector is @p vec (not copied).
     *
     * Takes a reference on @p vec. For PETSc callbacks that hand out
     * monolithic vectors. Components have no boundary data or exterior
     * values until they are set.
     * @throws TypeError if the layout of @p vec does not match @p space.
     */
    [[nodiscard]] static MultiForm view_of(MultiSpacePtr space, Vec vec);

    MultiForm(MultiForm&&) noexcept;             ///< Move; leaves the source empty.
    MultiForm& operator=(MultiForm&&) noexcept;  ///< Move assignment.
    MultiForm(const MultiForm&) = delete;        ///< Use copy() instead.
    MultiForm& operator=(const MultiForm&) = delete;
    ~MultiForm();

    /// @brief The space.
    [[nodiscard]] const MultiFormSpace& space() const noexcept { return *space_; }

    /// @brief Shared handle to the space.
    [[nodiscard]] const MultiSpacePtr& space_ptr() const noexcept { return space_; }

    /// @brief Number of components.
    [[nodiscard]] std::size_t size() const noexcept { return components_.size(); }

    /// @brief Component @p i, a view into the monolithic vector. @throws Error if out of range.
    [[nodiscard]] Form& component(std::size_t i);
    /// @brief Component @p i, a view into the monolithic vector. @throws Error if out of range.
    [[nodiscard]] const Form& component(std::size_t i) const;
    /// @brief The component named @p name.
    [[nodiscard]] Form& component(const std::string& name);
    /// @brief The component named @p name.
    [[nodiscard]] const Form& component(const std::string& name) const;

    /// @brief component(i).
    [[nodiscard]] Form& operator[](std::size_t i) { return component(i); }
    /// @brief component(i).
    [[nodiscard]] const Form& operator[](std::size_t i) const { return component(i); }
    /// @brief component(name).
    [[nodiscard]] Form& operator[](const std::string& name) { return component(name); }
    /// @brief component(name).
    [[nodiscard]] const Form& operator[](const std::string& name) const { return component(name); }

    /// @brief The monolithic vector, for PETSc solvers.
    [[nodiscard]] Vec global_vec() noexcept;
    /// @brief The monolithic vector (read only by convention).
    [[nodiscard]] Vec global_vec() const noexcept;

    /// @brief Pointers to the components, for the multi-argument interfaces of ComposedOperator.
    [[nodiscard]] std::vector<const Form*> pointers() const;
    /// @brief Pointers to the components, writable.
    [[nodiscard]] std::vector<Form*> pointers();

    /// @brief A counter that changes whenever a component changes (see Form::state()).
    [[nodiscard]] PetscObjectState state() const;

    /// @brief A deep copy, boundary data and exterior values of the components included.
    [[nodiscard]] MultiForm copy() const;

    /// @brief \f$\mathrm{this} \leftarrow \mathrm{this} + a x\f$. @throws TypeError for another space type.
    MultiForm& axpy(Scalar a, const MultiForm& x);

    /// @brief \f$\mathrm{this} \leftarrow a \cdot \mathrm{this}\f$.
    MultiForm& scale(Scalar a);

    /// @brief Set every value to @p a.
    MultiForm& fill(Scalar a);

    /// @brief Euclidean dot product of the coefficient vectors.
    [[nodiscard]] Scalar dot(const MultiForm& x) const;

    /// @brief Euclidean 2-norm of the coefficient vector.
    [[nodiscard]] Real norm2() const;

    /// @brief Maximum absolute coefficient.
    [[nodiscard]] Real norm_max() const;

private:
    MultiForm(MultiSpacePtr space, Vec vec);

    MultiSpacePtr space_;
    std::shared_ptr<detail::ViewGroup> group_;
    std::vector<std::unique_ptr<Form>> components_;
};

} // namespace declib
