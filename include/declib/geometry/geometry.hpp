/**
 * @file geometry.hpp
 * @brief Abstract interface of the metric data on a Topology.
 */
#pragma once

#include <functional>
#include <memory>
#include <span>

#include "declib/core/types.hpp"
#include "declib/geometry/cell_field.hpp"
#include "declib/topology/cell_set.hpp"
#include "declib/topology/topology.hpp"

namespace declib {

class BoundaryRegion;
class Material;
struct FormType;

class Form;

/// @brief Where dual vertices are placed inside primal top-dimensional cells.
enum class DualPlacement {
    Circumcentric, ///< At circumcentres; makes the diagonal Hodge star consistent on orthogonal grids.
    Barycentric,   ///< At barycentres; always inside the cell.
    /// At the images of the reference cell centres under the map of a
    /// MappedGeometry; dual cells are the images of the reference dual cells.
    ReferenceCentre
};

/**
 * @brief A continuous form evaluated at a point.
 *
 * Called with the physical coordinates @p x (length \f$n\f$) and writes the
 * form's components into @p values, in the basis
 * \f$dx^{i_1} \wedge \dots \wedge dx^{i_k}\f$ with
 * \f$i_1 < \dots < i_k\f$ in lexicographic order, times the fiber rank for
 * bundle-valued forms. Evaluated on the host.
 */
using FormFunction = std::function<void(std::span<const Real> x, std::span<Scalar> values)>;

/**
 * @brief How the de Rham map reads a FormFunction.
 *
 * In \f$n\f$ dimensions a 1-form and an \f$(n-1)\f$-form are different
 * objects, but in 2D both have degree 1 and live on edges. The de Rham map
 * of a degree-1 form in 2D therefore has to be told which one is meant:
 * integration along the edge against its tangent (a 1-form, a line
 * integral) or against its normal (an \f$(n-1)\f$-form, a flux). The two
 * readings take the same vector field to different cochains.
 *
 * For OneForm and NMinusOneForm the function writes a vector field: \f$n\f$
 * components, times the fiber rank \f$r\f$ for bundle-valued forms, with
 * component \f$b\f$ of fiber value \f$c\f$ at index \f$b r + c\f$.
 * The unit tangent \f$t\f$ of an edge points along its inner orientation
 * (the positive axis). The unit normal \f$\nu\f$ of an
 * \f$(n-1)\f$-cell points along its outer orientation, the direction with
 * \f$\nu \wedge t = dx^1 \wedge \dots \wedge dx^n\f$: in 2D the tangent
 * turned clockwise by 90 degrees, in 3D the right-hand normal of the face.
 * Both readings are the same for straight and twisted forms, on the primal
 * and on the dual complex.
 */
enum class FieldKind {
    /// Coefficients in the basis \f$dx^I\f$, see FormFunction. Rejected for
    /// degree-1 forms in 2D, where it does not say which reading is meant.
    Components,
    /// A 1-form (degree 1) given by a vector field \f$u\f$:
    /// \f$R(u)_\sigma = \int_\sigma u \cdot t \, ds\f$.
    OneForm,
    /// An \f$(n-1)\f$-form (degree \f$n-1\f$) given by a vector field
    /// \f$F\f$, the form \f$i_F\,\mathrm{vol}\f$:
    /// \f$R(F)_\sigma = \int_\sigma F \cdot \nu \, dA\f$.
    NMinusOneForm
};

/**
 * @brief The components in the basis \f$dx^I\f$ of a field read as @p kind.
 *
 * Components and OneForm return @p field unchanged (the components of a
 * 1-form are its vector proxy). NMinusOneForm returns the components
 * \f$(-1)^b F^b\f$ of \f$i_F\,\mathrm{vol} = \sum_b (-1)^b F^b\, dx^{\{b\}^c}\f$.
 *
 * @throws TypeError if @p kind does not fit forms of @p type in dimension
 *         @p n: OneForm needs degree 1, NMinusOneForm degree \f$n-1\f$,
 *         and Components is rejected for degree 1 in 2D.
 */
[[nodiscard]] FormFunction components_of(const FormFunction& field, FieldKind kind, const FormType& type, int n);

/// @brief Quadrature used by the de Rham map.
struct Quadrature {
    int order = 4; ///< Polynomial degree integrated exactly on each cell.
};

/**
 * @brief Everything metric about a discrete manifold.
 *
 * Geometry supplies vertex coordinates, the placement of dual vertices,
 * primal and dual cell measures, and anything else a metric operator needs.
 * It holds a reference to its Topology and never modifies it. Metric-free
 * operators (exterior derivative, duality pairing) never read it.
 *
 * Geometries are immutable after creation and shared through
 * `std::shared_ptr<const Geometry>`.
 */
class Geometry : public std::enable_shared_from_this<Geometry> {
public:
    virtual ~Geometry() = default;

    /// @brief The topology this geometry is attached to.
    [[nodiscard]] virtual const Topology& topology() const noexcept = 0;

    /// @brief Placement of dual vertices.
    [[nodiscard]] virtual DualPlacement dual_placement() const noexcept = 0;

    /**
     * @brief Measures \f$|\sigma|\f$ of every cell of a family.
     *
     * Lengths for \f$k=1\f$, areas for \f$k=2\f$, volumes for \f$k=3\f$ and
     * 1 for vertices, on either complex. Dual cells on an extended boundary
     * have the measure of their part on \f$\partial M\f$.
     */
    [[nodiscard]] virtual const CellField& measure(CellSet cells) const = 0;

    /// @brief Coordinates of primal vertices or dual vertices (\f$n\f$ components).
    [[nodiscard]] virtual const CellField& coordinates(Complex complex) const = 0;

    /**
     * @brief True when the metric is diagonal in the grid frame.
     *
     * Uniform and rectilinear grids are orthogonal; mapped grids are not.
     * Operators use this to select cheaper kernels and to reject schemes
     * (such as the diagonal Hodge star) that need orthogonality.
     */
    [[nodiscard]] virtual bool is_orthogonal() const noexcept = 0;

    /**
     * @brief De Rham map: integrate a continuous form over every cell.
     *
     * Writes \f$R(\omega)_\sigma = \int_\sigma \omega\f$ into @p out for every
     * cell \f$\sigma\f$ that @p out lives on, using the orientation of
     * \f$\sigma\f$ (inner for straight forms, outer for twisted forms).
     * This is the low-level entry point and always reads components; use
     * FormSpace::from_function() or FormSpace::from_vector_field() to choose
     * a FieldKind.
     *
     * @param omega Continuous form, components in the basis \f$dx^I\f$.
     * @param out   Form whose space selects degree, orientation and cells.
     * @param quad  Quadrature rule.
     */
    virtual void de_rham(const FormFunction& omega, Form& out, Quadrature quad = {}) const = 0;

    /**
     * @brief De Rham map onto the boundary cells of the extended dual complex.
     *
     * Integrates @p omega over the dual cells that lie in @p region and
     * writes the values into the ghosted local vector of @p out, which
     * must be hosted on the dual complex. Called by
     * Form::set_boundary_values(), which is the public entry point.
     */
    virtual void de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                  Quadrature quad = {}) const = 0;

    /**
     * @brief De Rham map onto the corner cells of the extended dual complex.
     *
     * The cells outside the domain beyond two or more walls (edges and
     * corners of a box) next to the boundary dual cells in @p region:
     * @p omega integrated over the cell's extent along the axes it spans,
     * taken at the walls along the others. de_rham_boundary() leaves these
     * cells alone; the collocation Hodge star reads them as natural data
     * (see Form::set_boundary_values(region, omega, kind, options, quad)).
     *
     * @throws TypeError on geometries without such cells (the default).
     */
    virtual void de_rham_boundary_corners(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                          Quadrature quad = {}) const;

    /**
     * @brief Diamond averages of a material coefficient, one per primal–dual pair.
     *
     * Computes \f$\bar w_\sigma\f$ (see CoefficientAverage) for every pair of
     * a primal \f$ks\f$-cell \f$\sigma\f$ and its dual cell, inverted if
     * @p material is a reciprocal. Called by Material::pair_weights(), which
     * is the public entry point and caches the result.
     *
     * @param material The coefficient, its average and tensor reading.
     * @param ks Dimension of the primal cells of the pairs.
     * @param straight_host The complex that holds the straight form of the pairs.
     * @return A CellField on the primal \f$ks\f$-cells, laid out like measure().
     * @throws TypeError if the geometry does not support materials, or for a
     *         tensor material on pairs with no proxy axis for its reading.
     */
    [[nodiscard]] virtual std::unique_ptr<CellField> pair_average(const Material& material, int ks,
                                                                  Complex straight_host) const;

    /**
     * @brief A function that evaluates a 0-form of this geometry at any point.
     *
     * A 0-form hosted on the dual complex (values at the centres of the
     * primal \f$n\f$-cells) is read as piecewise constant per primal
     * \f$n\f$-cell; one hosted on the primal complex (values at the
     * vertices) is interpolated multilinearly. Fiber components (a trivial
     * bundle of rank \f$r\f$) give \f$r\f$ values per point. Collective: every
     * rank gets a copy of all values, so the function can be evaluated
     * anywhere, for example on the points of a finer grid.
     *
     * @param f A 0-form on this geometry.
     * @return The interpolant, writing \f$r\f$ values.
     * @throws TypeError if @p f is not a 0-form of this geometry or the
     *         geometry does not support it.
     */
    [[nodiscard]] virtual std::function<void(std::span<const Real>, std::span<Real>)>
    interpolant(const Form& f) const;

    /**
     * @brief De Rham map onto the cells outside the domain.
     *
     * Integrates @p omega over the cells of the ghost layers beyond the
     * non-periodic boundaries (over their outer part for dual cells cut by
     * the boundary, over the whole cell for primal cells in a boundary
     * plane) and writes the values into @p ext, a local vector of the
     * space of @p form. Called by Form::set_exterior_values(), which is the
     * public entry point. The default implementation throws TypeError.
     */
    virtual void de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad = {}) const;
};

} // namespace declib
