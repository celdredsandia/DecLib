/**
 * @file material.hpp
 * @brief Spatially varying material coefficients for the material Hodge star.
 */
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <tuple>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/geometry/cell_field.hpp"
#include "declib/geometry/geometry.hpp"

namespace declib {
class CheckpointFile;
class DiscreteManifold;
} // namespace declib

namespace declib {

/**
 * @brief A material coefficient evaluated at a point.
 *
 * Called with the physical coordinates @p x (length \f$n\f$); writes the
 * coefficient into @p values: one value for a scalar coefficient, the
 * \f$n\f$ diagonal entries \f$K_1, \dots, K_n\f$ of a diagonal tensor, or
 * the \f$n(n+1)/2\f$ entries of the upper triangle of a full symmetric
 * tensor, row by row (\f$K_{11}, K_{12}, K_{22}\f$ in 2D;
 * \f$K_{11}, K_{12}, K_{13}, K_{22}, K_{23}, K_{33}\f$ in 3D), in the
 * physical frame. Evaluated on the host. On periodic axes it is called with coordinates
 * wrapped into the domain.
 */
using CoefficientFunction = std::function<void(std::span<const Real> x, std::span<Real> values)>;

/**
 * @brief How a coefficient is averaged over the diamond of a primal–dual pair.
 *
 * The diagonal material star uses one value \f$\bar w_\sigma\f$ per pair of
 * a primal cell \f$\sigma\f$ and its dual cell \f$\star\sigma\f$. The
 * average is taken over the pair's diamond, the region spanned by
 * \f$\sigma\f$ and \f$\star\sigma\f$ (on a structured grid the box
 * \f$\sigma \times (\star\sigma \cap M)\f$). All averages are second order
 * for smooth coefficients.
 */
enum class CoefficientAverage {
    /// The value at the pair centre \f$\sigma \cap \star\sigma\f$.
    Point,
    /// The mean over the diamond.
    Arithmetic,
    /// The harmonic mean over the diamond.
    Harmonic,
    /**
     * Harmonic along one cell of the pair, of the arithmetic mean across the
     * other: \f$\bar w = \big(\mathrm{mean}_{s}\, (\mathrm{mean}_{t}\, w(s,t))^{-1}\big)^{-1}\f$,
     * \f$s\f$ along the series cell (MaterialOptions::series, by default the
     * cell of the straight form) and \f$t\f$ across it.
     * "In series along the integration cell, in parallel across the flux
     * cell": exact for piecewise-constant layered media whose interfaces lie
     * on primal grid planes. The default.
     */
    Layered
};

/// @brief Lower-case name of @p a (`point`, `arithmetic`, `harmonic`, `layered`).
[[nodiscard]] std::string to_string(CoefficientAverage a);
/// @brief Parse a name returned by to_string(CoefficientAverage).
/// @throws Error for an unknown name.
[[nodiscard]] CoefficientAverage coefficient_average_from_string(const std::string& name);

/**
 * @brief The member of each primal–dual pair along which a coefficient acts in series.
 *
 * The coefficient maps the field intensity, integrated along one member of
 * the pair, to the flux, integrated over the other (\f$D = \varepsilon E\f$:
 * \f$E\f$ along edges, \f$D\f$ over dual faces). Layered averages are
 * harmonic along the intensity member. For \f$w\f$ on the straight form
 * (Straight) that is the straight member; a coefficient used through its
 * reciprocal, such as \f$1/\mu\f$ mapping the straight flux \f$B\f$ to
 * the twisted intensity \f$H\f$, acts in series along the twisted member
 * (Twisted).
 */
enum class MaterialSeries {
    Straight, ///< In series along the straight member (the coefficient maps straight to twisted).
    Twisted   ///< In series along the twisted member (the coefficient maps twisted to straight).
};

/// @brief Lower-case name of @p s (`straight`, `twisted`).
[[nodiscard]] std::string to_string(MaterialSeries s);

/// @brief Creation options of a Material.
struct MaterialOptions {
    CoefficientAverage average = CoefficientAverage::Layered; ///< Diamond average.
    /// Member of each pair the coefficient acts in series along (Layered averages only).
    MaterialSeries series = MaterialSeries::Straight;
    /// Reading of a tensor: FieldKind::OneForm or FieldKind::NMinusOneForm.
    FieldKind reading = FieldKind::OneForm;
    Quadrature quadrature{}; ///< Rule on each sub-box of a diamond (smooth coefficients).
};

/**
 * @brief A positive coefficient field for the material Hodge star \f$\star_w = w \star\f$.
 *
 * A Material holds a scalar coefficient \f$w(x) > 0\f$, a diagonal
 * tensor \f$\mathrm{diag}(K_1, \dots, K_n)\f$ or a full symmetric
 * positive definite tensor \f$K(x)\f$, on one Geometry, and gives
 * the averaged value \f$\bar w_\sigma\f$ for every primal–dual pair
 * (pair_weights()). HodgeStar::create() multiplies its diagonal by those
 * values:
 * \f[ (\star_w)_{\sigma\sigma} = \bar w_\sigma \frac{|\star\sigma|}{|\sigma|} \f]
 * and the same \f$\bar w_\sigma\f$ on the star of the opposite complex, so
 * \f$\star_w \star_w = \pm \bar w^2\f$ and \f$\star_w^{-1} = \star_{1/w}\f$
 * exactly, with reciprocal() giving the material of \f$1/w\f$ (the same
 * averages, inverted).
 *
 * **Diagonal tensors.** A tensor acts on the vector proxy of a form, so it
 * only applies to stars whose pairs have a one-dimensional member: the
 * pair's weight is \f$\bar K_i\f$, where \f$i\f$ is
 * - for the OneForm reading, the axis of the cell holding the straight
 *   form of the pair (a 1-form, proxy tangent to the edge);
 * - for the NMinusOneForm reading, the axis of the cell holding the twisted
 *   form (an \f$(n-1)\f$-form, proxy normal to the face).
 * In 2D both readings apply to degree-1 forms and give different stars, so
 * the reading is part of the material. A tensor material on a star with no
 * such axis (degrees 0 and \f$n\f$, or the wrong reading) throws.
 *
 * The components \f$K_i\f$ act along the grid lines (the grid frame):
 * along the coordinate axes on a rectilinear grid, and along the unit
 * tangents of the coordinate lines \f$R = J\,\mathrm{diag}(|J e_i|)^{-1}\f$
 * on an orthogonal mapped geometry (Geometry::is_orthogonal()), where every
 * Hodge star reads the tensor as \f$R\,\mathrm{diag}(K)\,R^T\f$. On a
 * non-orthogonal mapped geometry they are Cartesian components.
 *
 * **Full tensors.** A full symmetric tensor (\f$n(n+1)/2\f$ components,
 * \f$n \ge 2\f$, Cartesian components) couples the axes. The diagonal
 * star takes it only where it is diagonal in the grid frame
 * (\f$R^T K R\f$ diagonal at every quadrature point, up to a relative
 * \f$10^{-8}\f$), as the diagonal tensor of its diagonal entries;
 * elsewhere pair_weights() throws TypeError. The Galerkin, discrete geometric and
 * metric-averaged stars (HodgeScheme) apply it to the physical vector
 * proxy of the form of its reading: \f$D = K E\f$ for the OneForm
 * reading (\f$E\f$ a straight 1-form), \f$H = K B\f$ for the
 * NMinusOneForm reading (\f$B\f$ a straight \f$(n-1)\f$-form). Its
 * reciprocal() is the matrix inverse \f$K^{-1}\f$. matrix() turns
 * evaluated values into the \f$n \times n\f$ matrix of any kind of
 * coefficient.
 *
 * Coefficients are given per point (from_function()) or per primal
 * \f$n\f$-cell (from_cells(), piecewise constant; the usual way to give
 * material regions, whose interfaces then lie on primal cell faces).
 *
 * Immutable and shared as `std::shared_ptr<const Material>`; pair weights
 * are computed on first use and cached. Creation is collective over the
 * geometry's communicator only where noted.
 */
class Material final : public std::enable_shared_from_this<Material> {
public:
    /// @brief Creation options shared by the factories.
    using Options = MaterialOptions;

    /// @brief The constant scalar coefficient @p value.
    [[nodiscard]] static std::shared_ptr<const Material> constant(std::shared_ptr<const Geometry> geometry,
                                                                  Real value);

    /**
     * @brief A coefficient given at every point.
     * @param geometry The geometry it lives on.
     * @param f The coefficient, @p components values per point.
     * @param components 1 (scalar), \f$n\f$ (diagonal tensor) or
     *        \f$n(n+1)/2\f$ (full symmetric tensor, upper triangle row by
     *        row; \f$n \ge 2\f$).
     * @param options Average, tensor reading and quadrature.
     * @throws TypeError for another number of components or a reading other
     *         than OneForm and NMinusOneForm.
     */
    [[nodiscard]] static std::shared_ptr<const Material> from_function(std::shared_ptr<const Geometry> geometry,
                                                                       CoefficientFunction f, int components = 1,
                                                                       const Options& options = {});

    /**
     * @brief A piecewise-constant coefficient, constant on each primal \f$n\f$-cell.
     *
     * @p f is evaluated once per primal \f$n\f$-cell, at its centre; the
     * diamond averages are then exact sums over the cells a diamond
     * overlaps.
     */
    [[nodiscard]] static std::shared_ptr<const Material> from_cells(std::shared_ptr<const Geometry> geometry,
                                                                    CoefficientFunction f, int components = 1,
                                                                    const Options& options = {});

    /**
     * @brief A coefficient given by the values of a 0-form.
     *
     * @p values is a scalar 0-form (or one valued in a trivial bundle of
     * rank \f$n\f$ for a diagonal tensor, or of rank \f$n(n+1)/2\f$ for a
     * full symmetric tensor), on any structured mesh that
     * covers the domain of @p geometry. Hosted on the dual complex its
     * values sit at the centres of the primal \f$n\f$-cells and the material
     * is piecewise constant per cell of that mesh (as from_cells()); hosted
     * on the primal complex its vertex values are interpolated
     * multilinearly (as from_function()). The mesh of @p values may be the
     * mesh of @p geometry or a coarser one whose cells are unions of its
     * cells, so that one coefficient serves every level of a refinement
     * study. Collective over the communicator of @p values.
     * @throws TypeError if @p values is not a 0-form with 1, \f$n\f$ or
     *         \f$n(n+1)/2\f$ components.
     */
    [[nodiscard]] static std::shared_ptr<const Material> from_form(std::shared_ptr<const Geometry> geometry,
                                                                   const Form& values, const Options& options = {});

    /**
     * @brief Read a coefficient saved in a CheckpointFile.
     *
     * Loads the mesh of the form @p name from @p file and the form on it,
     * then calls from_form(). Save one with cell_values() or any 0-form
     * (for example from FormSpace::from_function()) and CheckpointFile::save().
     * Collective over the file's communicator.
     */
    [[nodiscard]] static std::shared_ptr<const Material> from_checkpoint(std::shared_ptr<const Geometry> geometry,
                                                                         CheckpointFile& file, const std::string& name,
                                                                         const Options& options = {});

    /**
     * @brief The coefficient at the centre of every primal \f$n\f$-cell of @p M, as a 0-form.
     *
     * A 0-form hosted on the dual complex (scalar, or valued in a trivial
     * bundle of rank components() for a tensor), not inverted for reciprocal().
     * Save it with CheckpointFile::save() to plot it or to read it back with
     * from_checkpoint().
     */
    [[nodiscard]] Form cell_values(const DiscreteManifold& M) const;

    /// @brief The material of \f$1/w\f$: pair weights exactly \f$1/\bar w\f$ (componentwise for
    /// diagonal tensors, the matrix inverse for full tensors).
    [[nodiscard]] std::shared_ptr<const Material> reciprocal() const;

    /// @brief The geometry the material lives on.
    [[nodiscard]] const Geometry& geometry() const noexcept { return *geometry_; }
    /// @brief Number of components of a full symmetric tensor in dimension @p n: \f$n(n+1)/2\f$.
    [[nodiscard]] static constexpr int full_tensor_components(int n) noexcept { return n * (n + 1) / 2; }
    /// @brief 1 for a scalar, \f$n\f$ for a diagonal tensor, \f$n(n+1)/2\f$ for a full tensor.
    [[nodiscard]] int components() const noexcept { return components_; }
    /// @brief True for a diagonal or full tensor (components() > 1).
    [[nodiscard]] bool is_tensor() const noexcept { return components_ > 1; }
    /// @brief True for a full symmetric tensor (\f$n(n+1)/2\f$ components, \f$n \ge 2\f$).
    [[nodiscard]] bool is_full_tensor() const noexcept { return full_; }
    /// @brief True if given per primal \f$n\f$-cell (from_cells()).
    [[nodiscard]] bool is_piecewise_constant() const noexcept { return piecewise_constant_; }
    /// @brief True if this is a reciprocal().
    [[nodiscard]] bool is_reciprocal() const noexcept { return reciprocal_; }
    /// @brief The diamond average.
    [[nodiscard]] CoefficientAverage average() const noexcept { return options_.average; }
    /// @brief The tensor reading.
    [[nodiscard]] FieldKind reading() const noexcept { return options_.reading; }
    /// @brief Member of each pair the coefficient acts in series along (Layered).
    [[nodiscard]] MaterialSeries series() const noexcept { return options_.series; }
    /// @brief The quadrature rule.
    [[nodiscard]] Quadrature quadrature() const noexcept { return options_.quadrature; }
    /// @brief Evaluate the coefficient at @p x (not inverted for reciprocal()).
    void evaluate(std::span<const Real> x, std::span<Real> values) const { f_(x, values); }
    /// @brief The coefficient function (not inverted for reciprocal()).
    [[nodiscard]] const CoefficientFunction& function() const noexcept { return f_; }

    /**
     * @brief The \f$n \times n\f$ coefficient matrix of values written by evaluate().
     *
     * Writes \f$w I\f$ for a scalar, \f$\mathrm{diag}(K_1, \dots, K_n)\f$
     * for a diagonal tensor and the symmetric matrix of the upper triangle
     * for a full tensor, row-major into @p K (\f$n^2\f$ values), inverted
     * for a reciprocal() (the matrix inverse). The stars that accept full
     * tensors read every coefficient through it.
     * @throws Error unless @p values has components() finite entries forming
     *         a symmetric positive definite matrix.
     */
    void matrix(std::span<const Real> values, std::span<Real> K) const;

    /// @brief evaluate() at @p x followed by matrix().
    void matrix_at(std::span<const Real> x, std::span<Real> K) const;

    /**
     * @brief Averaged values \f$\bar w_\sigma\f$ on every pair of one family of strata.
     *
     * @param ks Dimension of the primal cells of the pairs (the primal
     *        strata that a star of either direction acts on).
     * @param straight_host The complex holding the straight form of the
     *        pairs (it decides which cells are "along" for the Layered
     *        average and the axis of a tensor component).
     * @return A CellField on the primal \f$ks\f$-cells, ghosted like Geometry::measure().
     * @throws TypeError for a tensor material on pairs with no proxy axis
     *         for its reading, for a full tensor that is not diagonal in the
     *         grid frame, and on geometries without materials for the
     *         diagonal star (non-orthogonal mapped geometries).
     */
    [[nodiscard]] const CellField& pair_weights(int ks, Complex straight_host) const;

    /// @brief A short description for operator names, e.g. `w` or `1/w[layered]`.
    [[nodiscard]] std::string name() const;

private:
    Material(std::shared_ptr<const Geometry> geometry, CoefficientFunction f, int components, bool piecewise_constant,
             const Options& options, bool reciprocal);

    std::shared_ptr<const Geometry> geometry_;
    CoefficientFunction f_;
    int components_;
    bool full_ = false;
    bool piecewise_constant_;
    Options options_;
    bool reciprocal_;
    mutable std::mutex mutex_;
    mutable std::shared_ptr<const Material> reciprocal_cache_;
    mutable std::map<std::pair<int, int>, std::unique_ptr<CellField>> weights_;
};

/// @brief Shared handle to a Material.
using MaterialPtr = std::shared_ptr<const Material>;

} // namespace declib
