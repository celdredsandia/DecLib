/**
 * @file form.hpp
 * @brief A discrete differential form: an element of a FormSpace.
 */
#pragma once

#include <memory>

#include <petscvec.h>

#include "declib/core/types.hpp"
#include "declib/forms/boundary_condition.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/forms/form_type.hpp"

namespace declib {

class MultiForm;
struct HodgeOptions;

/// @cond INTERNAL
namespace detail {
struct ViewGroup;
struct FormBoundaryWriter;
}
/// @endcond

/**
 * @brief A discrete form (cochain): one fiber value per cell of its space.
 *
 * Values live in a PETSc `Vec` of type `VECKOKKOS` laid out by the space's
 * `DM`. A Form owns its vectors: copying is explicit (copy()), moving is
 * cheap. Ghost values are refreshed lazily: writing through global_vec()
 * or the vector operations marks them stale, and the next read-only local
 * access exchanges them.
 *
 * Backends provide structured accessors on top of local_values(), for
 * example declib::stag::FormView.
 *
 * The components of a MultiForm are forms whose global vectors share
 * memory with slices of the multi-form's monolithic vector. Assigning to
 * such a component (`x[0] = std::move(f)`) copies the values, boundary data
 * and exterior values of `f` into it, so the component stays a view.
 */
class Form {
public:
    /// @brief A zero form in @p space.
    explicit Form(SpacePtr space);

    /**
     * @brief A form that uses @p vec as its global vector without owning it.
     *
     * @p vec must have the layout of @p space and outlive the form. Used to
     * hand PETSc vectors (for example inside a `MATSHELL` or a `KSP`) to
     * operators without copying.
     */
    [[nodiscard]] static Form view_of(SpacePtr space, Vec vec);

    Form(Form&&) noexcept;            ///< Move; leaves the source empty.
    /// @brief Move assignment; copies the values instead into a component of a MultiForm.
    /// @throws TypeError when assigning a form of another type to a component.
    Form& operator=(Form&&);
    Form(const Form&) = delete;       ///< Use copy() instead.
    Form& operator=(const Form&) = delete;
    ~Form();

    /// @brief The space this form belongs to.
    [[nodiscard]] const FormSpace& space() const noexcept;

    /// @brief Shared handle to the space.
    [[nodiscard]] const SpacePtr& space_ptr() const noexcept;

    /// @brief Shorthand for `space().type()`.
    [[nodiscard]] const FormType& type() const noexcept;

    /// @brief Owned values, for PETSc solvers. Marks ghosts stale.
    [[nodiscard]] Vec global_vec() noexcept;

    /// @brief Owned values, read-only.
    [[nodiscard]] Vec global_vec() const noexcept;

    /// @brief Ghosted local vector, refreshed if stale.
    [[nodiscard]] Vec local_vec() const;

    /// @brief Exchange ghost values now (`DMGlobalToLocal`).
    void update_ghosts() const;

    /// @brief Ghosted local values on device, refreshed if stale.
    [[nodiscard]] Kokkos::View<const Scalar*, MemSpace> local_values() const;

    /**
     * @brief Ghosted local values on device, writable.
     *
     * After writing, call commit_local() to copy the owned values to the
     * global vector.
     */
    [[nodiscard]] Kokkos::View<Scalar*, MemSpace> local_values_mut();

    /// @brief Copy owned local values to the global vector (`DMLocalToGlobal`).
    void commit_local();

    /**
     * @brief Prescribe natural boundary data.
     *
     * Sets the values on the boundary cells of the extended dual complex
     * that lie in @p region to the de Rham map of @p omega, integrated over
     * those cells. The values live in the ghosted local vector, outside the
     * owned values: they are not degrees of freedom, solvers never see them,
     * and ghost exchanges keep them.
     *
     * Operators read them wherever their stencils reach the boundary cells.
     * The exterior derivative on the dual complex then satisfies the
     * discrete Stokes theorem with boundary terms,
     * \f$d R(\omega) = R(d\omega)\f$ on every dual cell. Applying an
     * operator to a form with boundary data is therefore affine in the
     * owned values. Matrices from assemble() and shell() hold the linear
     * part, and forms that wrap PETSc vectors (view_of()) have zero boundary
     * data. To solve \f$A x = b\f$ with boundary data \f$g\f$, solve
     * \f$A x_0 = b - A\,\mathrm{lift}(g)\f$ with the matrix, where
     * boundary_lift() gives \f$\mathrm{lift}(g)\f$.
     *
     * Forms hosted on the primal complex take essential conditions instead,
     * see FormSpace::with_essential().
     *
     * @throws TypeError if the form is hosted on the primal complex, or if
     *         @p region names a periodic axis.
     */
    void set_boundary_values(const BoundaryRegion& region, const FormFunction& omega, Quadrature quad = {});

    /**
     * @brief Prescribe natural boundary data given as a field read as @p kind.
     *
     * As set_boundary_values(region, omega, quad), with @p omega read as
     * @p kind (see FieldKind); degree-1 forms in 2D must use this overload.
     */
    void set_boundary_values(const BoundaryRegion& region, const FormFunction& omega, FieldKind kind,
                             Quadrature quad = {});

    /**
     * @brief Prescribe the natural boundary data that the Hodge star built
     *        with @p options expects, given as a field read as @p kind.
     *
     * For every scheme but two this is set_boundary_values(region, omega,
     * kind, quad), the de Rham map on the boundary dual cells: those stars
     * read dual cochains as cell integrals. The collocation star
     * (HodgeScheme::Collocation) takes the same de Rham data and also
     * reads the cells outside the domain beyond two or more walls (the
     * edges and corners of the box, where its point grid has points):
     * there the data are @p omega integrated along the axes the cell
     * spans, at the walls along the others (Geometry::de_rham_boundary_corners).
     * The plain overloads fill those cells from the faces, as for every
     * dual form, which costs the collocation star its order there (rate
     * 2.2 to 2.5 instead of 3 at order 6); boundary_values() does not see
     * them. The values written here are data of their own: copies of the
     * boundary data keep them. The summation-by-parts variant
     * (HodgeScheme::HighOrder with HighOrderVariant::Sbp, order 4 or 6)
     * reads them as norm-weighted values, so its data on the boundary dual
     * cell \f$\sigma'_F\f$ in the face \f$F\f$ are the point reduction of
     * star_reduction() on the face: the tensor product over the tangential
     * axes of \f$S^T H_c\f$ applied to point values (cell centres and the
     * two walls) along the axes \f$\sigma'_F\f$ spans and \f$H_n h\f$
     * times the value at the vertex along the others, of the component
     * \f$\omega_{I_F}\f$ (\f$I_F\f$ the axes \f$\sigma'_F\f$ spans) at
     * the wall, with the sign of the de Rham map. Only these data keep the
     * variant's Neumann problems at its order (de Rham data are O(1) wrong
     * for 1-forms). Sbp needs a rectilinear geometry or an orthogonal map;
     * on a map the reference weights apply to the reference components of
     * the pull-back of @p omega (no metric factor enters). @p quad is not
     * used for Sbp.
     *
     * @throws TypeError as set_boundary_values(region, omega, kind, quad),
     *         and for the Sbp variant on a geometry that is neither
     *         rectilinear nor an orthogonal map, or without its tables (a
     *         shifted layout, a short axis).
     */
    void set_boundary_values(const BoundaryRegion& region, const FormFunction& omega, FieldKind kind,
                             const HodgeOptions& options, Quadrature quad = {});

    /**
     * @brief Prescribe natural boundary data given as a form on the boundary.
     *
     * @p g belongs to `space().boundary_space()`: one value per boundary
     * dual cell \f$\sigma'\f$ (see BoundaryFormSpace). A cell on an edge
     * or corner of the domain is split over its parts in the faces by
     * measure, \f$\beta_{\sigma'_F} = s_{\sigma,F}\, g_\sigma |\sigma'_F| / |\sigma'|\f$,
     * so boundary_values() gives @p g back. Overwrites the boundary data on
     * every face; the owned values are kept.
     *
     * @throws TypeError if the form is hosted on the primal complex, or if
     *         @p g is not in `space().boundary_space()`.
     */
    void set_boundary_values(const Form& g);

    /**
     * @brief This form read on the boundary, as a form of `space().boundary_space()`.
     *
     * - Hosted on the primal complex: the trace, the values on primal
     *   boundary cells (see Trace).
     * - Hosted on the dual complex: the natural boundary data, gathered over
     *   the faces of each boundary dual cell,
     *   \f$g_\sigma = \sum_F s_{\sigma,F}\, \beta_{\sigma'_F}\f$.
     *
     * @throws TypeError for \f$n\f$-forms or forms already on the boundary.
     */
    [[nodiscard]] Form boundary_values() const;

    /// @brief Reset all natural boundary data to zero.
    void clear_boundary_values();

    /// @brief True if set_boundary_values() was called since the last clear_boundary_values().
    [[nodiscard]] bool has_boundary_values() const noexcept { return has_boundary_; }

    /// @brief A form with zero owned values and this form's boundary data.
    [[nodiscard]] Form boundary_lift() const;

    /**
     * @brief Give this form the natural boundary data of @p other, keeping
     *        its own owned values.
     *
     * Copies the boundary cells of the ghosted local vector only. Solvers
     * use it to put the boundary data of the unknown onto the forms that wrap
     * PETSc's vectors (view_of()), whose boundary data is otherwise zero, so
     * that a residual evaluated inside `SNES` is affine like apply() on the
     * unknown itself. If @p other has no boundary data, this form's is
     * cleared.
     *
     * @throws TypeError if @p other is not of this form's type.
     */
    void copy_boundary_values_from(const Form& other);

    /**
     * @brief Prescribe exterior values: data for the cells outside the domain.
     *
     * Writes the de Rham map of @p omega onto the cells of the ghost layers
     * beyond every non-periodic boundary, into a vector kept beside the
     * ghosted local vector (exterior_vec()). Dual cells cut by the boundary
     * (the half cells) get the integral over their part outside the domain,
     * and primal cells lying in a boundary plane get their full integral
     * (LieDerivative reads the form's own values there instead). Owned values,
     * natural boundary data and ghost exchanges are not touched.
     *
     * The extrusion interior product reads exterior values as the densities
     * of the cells outside the domain, on the upwind side of a face only:
     * they are inflow data. Without them the exterior is zero. Operators
     * that use them are affine in the owned values; their linearizations
     * (jacobian(), assemble()) hold the linear part.
     *
     * @p omega is evaluated outside the domain, on the depth of the ghost
     * layers (the topology's stencil width). Coordinates along periodic
     * axes are wrapped into the domain.
     *
     * @throws TypeError on a grid without non-periodic axes, or a geometry
     *         that cannot integrate outside the domain.
     */
    void set_exterior_values(const FormFunction& omega, Quadrature quad = {});

    /**
     * @brief Prescribe exterior values given as a field read as @p kind.
     *
     * As set_exterior_values(omega, quad), with @p omega read as @p kind
     * (see FieldKind); degree-1 forms in 2D must use this overload.
     */
    void set_exterior_values(const FormFunction& omega, FieldKind kind, Quadrature quad = {});

    /// @brief Copy the exterior values of @p other, a form of the same space (or clear them).
    void set_exterior_values(const Form& other);

    /// @brief Reset the exterior values to zero.
    void clear_exterior_values();

    /// @brief True if exterior values were set since the last clear_exterior_values().
    [[nodiscard]] bool has_exterior_values() const noexcept { return exterior_ != nullptr; }

    /// @brief True if the form carries natural boundary data or exterior values (its data).
    [[nodiscard]] bool has_data() const noexcept { return has_boundary_ || exterior_ != nullptr; }

    /// @brief Clear the natural boundary data and the exterior values.
    void clear_data();

    /**
     * @brief Add \f$a\f$ times the data of @p x (natural boundary data and
     *        exterior values) to the data of this form; the owned values are
     *        not touched.
     *
     * The data of a form are the values of its ghosted local vector on the
     * cells outside the domain: the natural boundary data one layer beyond
     * the walls (on the extended dual boundary cells, also beyond two or
     * more walls) and the exterior values on the ghost layers. The data of
     * this form become those of a sum, so cells where walls meet keep their
     * values instead of being derived again from the faces.
     *
     * @throws TypeError if @p x is not of this form's type.
     */
    Form& add_data(Scalar a, const Form& x);

    /// @brief Multiply the data of this form (natural boundary data and exterior values) by @p a.
    Form& scale_data(Scalar a);

    /**
     * @brief The Euclidean pairing of the data of this form with those of
     *        @p w: \f$\sum_c d_c w_c\f$ over the cells outside the domain
     *        that carry natural boundary data or exterior values, each cell
     *        counted once over the ranks that hold a copy of it.
     *
     * With dot() of the owned values, it is the pairing of a form that has
     * data with a covector that has data (the transposes of operators that
     * read data return covectors with a data part):
     * \f$\langle A x, w \rangle = \langle x, A^T w \rangle + \langle g, (A^T w)_{\mathrm{data}} \rangle\f$.
     * Collective. Zero if either form has no data.
     *
     * @throws TypeError if @p w is not of this form's type.
     */
    [[nodiscard]] Scalar data_dot(const Form& w) const;

    /**
     * @brief The exterior values, laid out like the ghosted local vector, or null if none are set.
     *
     * Values at cells inside the domain are not meaningful. For backends
     * and operators; set_exterior_values() is the public way to write them.
     */
    [[nodiscard]] Vec exterior_vec() const noexcept { return exterior_; }

    /**
     * @brief Writable exterior values, created (zero) if none are set.
     *
     * Marks the exterior values as changed. For operators that derive
     * exterior values from others.
     */
    [[nodiscard]] Vec exterior_vec_mut();

    /**
     * @brief A counter that changes whenever the owned values, the boundary data or the exterior values change.
     *
     * Built from the `PetscObjectState` of the global vector. Operators
     * that freeze a form use it to know when cached matrices are stale.
     */
    [[nodiscard]] PetscObjectState state() const;

    /// @brief \f$\mathrm{this} \leftarrow \mathrm{this} + a x\f$. Requires the same layout.
    Form& axpy(Scalar a, const Form& x);

    /// @brief \f$\mathrm{this} \leftarrow a \cdot \mathrm{this}\f$.
    Form& scale(Scalar a);

    /// @brief Set every value to @p a.
    Form& fill(Scalar a);

    /// @brief A deep copy in the same space, boundary data and exterior values included.
    [[nodiscard]] Form copy() const;

    /// @brief Euclidean 2-norm of the coefficient vector.
    [[nodiscard]] Real norm2() const;

    /// @brief Maximum absolute coefficient.
    [[nodiscard]] Real norm_max() const;

private:
    friend class MultiForm;
    friend struct detail::FormBoundaryWriter;
    Form(SpacePtr space, Vec vec, bool owned);
    Form(SpacePtr space, Vec vec, std::shared_ptr<detail::ViewGroup> group);
    void sync() const noexcept;

    // Record that the boundary data in the local vector were written. With
    // `corners_written` the writer also wrote the cells beyond two or more
    // walls (the collocation star), which are then data of their own and
    // are not derived from the faces.
    void mark_boundary_values_set(bool corners_written = false);

    // Record that the cells outside the domain of the local vector hold the
    // natural-data part of a covector, written with contributions in copies
    // too: sum the copies and give each the sum (stag::detail::fold_outside());
    // no derived corners. Without `fold`, every copy already holds its sum.
    void mark_covector_data(bool fold = true);
    // For a writer of every owned value: no data, the (stale) ghosted local vector zeroed.
    Vec cleared_local();

    SpacePtr space_;
    Vec global_ = nullptr;
    bool owns_global_ = true;
    mutable Vec local_ = nullptr;
    mutable PetscObjectState local_state_ = -1;
    PetscObjectState boundary_revision_ = 0;
    bool has_boundary_ = false;
    bool explicit_corners_ = false; // the corner cells hold data of their own
    Vec exterior_ = nullptr;
    std::shared_ptr<detail::ViewGroup> group_; // set for the components of a MultiForm
};

} // namespace declib
