/**
 * @file global_space.hpp
 * @brief A space of a few real numbers shared by all ranks: scalar parameters as forms and graph leaves.
 */
#pragma once

#include <memory>
#include <span>
#include <vector>

#include "declib/forms/form_space.hpp"

namespace declib {

class Expr;
class ScalarExpr;

/**
 * @brief The space of \f$k\f$ real numbers, stored on rank 0: scalar parameters (physical constants,
 *        controls, rates) as forms, so that they are leaves of expression graphs like any field.
 *
 * A GlobalSpace behaves as a FormSpace wherever only the vector layout matters: its forms are
 * PETSc vectors of global size \f$k\f$ whose values rank 0 owns (local_size() is \f$k\f$ there and 0
 * elsewhere), they join MultiFormSpace with field spaces (a set of controls that mixes fields and
 * numbers is one MultiForm, so one PETSc vector), and they are arguments and parameters of Expr
 * graphs, ComposedOperator and ComposedFunctional. Its `DM` is a `DMShell` whose local vector holds
 * all \f$k\f$ values on every rank (global to local broadcasts, local to global with `ADD_VALUES`
 * sums the contributions of every rank on rank 0).
 *
 * Inside a graph a number of a GlobalSpace leaf is a ScalarExpr, component(); a ScalarExpr scales a
 * form (`component(c, 0) * x`), combines with other scalars and enters functionals, so derivatives in
 * the numbers come from the tangent, adjoint and second-order adjoint graphs as for fields. The
 * covector of a number is its coefficient (the pairing of a GlobalSpace with itself is the Euclidean
 * dot product): dual_space() is the space itself, TopologicalPairing is the dot product and
 * InnerProduct the Euclidean inner product (its mass is the identity, so a Riesz representative is
 * the covector itself).
 *
 * Write values collectively (form(), or `VecSetValues` followed by the collective assembly): a write
 * on rank 0 alone changes the vector's state on rank 0 only, and the refresh of the local vectors
 * would then run on rank 0 only.
 *
 * The forms have no geometry: from_function(), boundary data, essential and natural conditions,
 * boundary spaces and the operators of the complex (\f$d\f$, \f$\star\f$, products) throw TypeError.
 * Its FormType is that of a 0-form valued in a trivial bundle of rank \f$k\f$ (a scalar 0-form for
 * \f$k = 1\f$), and is_global() tells the two apart (same_type_as() compares it).
 */
class GlobalSpace final : public FormSpace {
public:
    /**
     * @brief The space of @p k numbers on the communicator of @p manifold.
     * @throws TypeError for \f$k < 1\f$.
     */
    [[nodiscard]] static std::shared_ptr<const GlobalSpace> create(std::shared_ptr<const DiscreteManifold> manifold,
                                                                   int k);

    ~GlobalSpace() override;
    GlobalSpace(const GlobalSpace&) = delete;
    GlobalSpace& operator=(const GlobalSpace&) = delete;

    [[nodiscard]] bool is_global() const noexcept override { return true; }

    /// @brief The number of values, \f$k\f$.
    [[nodiscard]] int size() const noexcept { return k_; }

    /// @brief A `DMShell`: the global vector on rank 0, the local vector with every value on every rank.
    [[nodiscard]] DM dm() const noexcept override;
    /// @brief \f$k\f$ on rank 0, 0 elsewhere.
    [[nodiscard]] std::size_t local_size() const override;
    /// @brief \f$k\f$.
    [[nodiscard]] PetscInt global_size() const override;

    /// @brief Throws TypeError: a global space has no boundary.
    [[nodiscard]] IS boundary_indices(const BoundaryRegion& region) const override;

    /**
     * @brief A form holding @p values (the values given on rank 0 are used).
     * @throws TypeError unless @p values has size() entries.
     */
    [[nodiscard]] Form form(std::span<const Scalar> values) const;

    /// @brief The values of @p f on every rank. Collective.
    [[nodiscard]] std::vector<Scalar> values(const Form& f) const;

private:
    GlobalSpace(std::shared_ptr<const DiscreteManifold> manifold, int k);
    [[nodiscard]] SpacePtr clone_with(std::vector<EssentialCondition> essential,
                                      std::vector<NaturalCondition> natural) const override;
    void validate_region(const BoundaryRegion& region) const override;
    void de_rham(const FormFunction& components, Form& out, Quadrature quad) const override;

    int k_;
    DM dm_ = nullptr;
};

/**
 * @brief Number @p j of the GlobalSpace form @p c, as a scalar expression.
 *
 * The value of `pair(c, e_j)` with the unit covector \f$e_j\f$: its derivative in @p c is
 * \f$e_j\f$, so a graph or functional that reads it is differentiable in the numbers.
 * @throws TypeError unless @p c is in a GlobalSpace and \f$0 \le j <\f$ size().
 */
[[nodiscard]] ScalarExpr component(const Expr& c, int j);

} // namespace declib
