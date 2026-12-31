/**
 * @file grid_mapped_geometry.hpp
 * @brief Shared base of the structured mapped geometries: the image of a rectilinear reference grid.
 */
#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>

#include "declib/core/types.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "declib/stag/topology.hpp"

namespace declib::stag {

/// @brief The reference grid and placement options shared by every structured mapped geometry.
template <int Dim>
struct ReferenceGrid {
    std::array<Real, Dim> lengths{}; ///< Reference extent \f$L_a\f$ per axis; zero entries mean 1.
    std::array<Real, Dim> origin{};  ///< Low corner of the reference box.
    /// Layout of the reference cells along each axis (AxisLayout); ignored on periodic axes.
    std::array<AxisLayout, Dim> layout = default_layout();
    /// Declare that the columns of the Jacobian are orthogonal (checked on creation).
    bool orthogonal = false;
    /// Where the dual vertices are: DualPlacement::ReferenceCentre (the
    /// default) or DualPlacement::Barycentric.
    DualPlacement dual_placement = DualPlacement::ReferenceCentre;

    /// @brief AxisLayout::UniformPrimal on every axis.
    static constexpr std::array<AxisLayout, Dim> default_layout()
    {
        std::array<AxisLayout, Dim> u{};
        u.fill(AxisLayout::UniformPrimal);
        return u;
    }
};

/**
 * @brief A MappedGeometry of a structured grid: the image of a rectilinear
 *        reference grid under a map \f$\Phi\f$.
 *
 * The reference grid is the grid a RectilinearGeometry with the same
 * lengths, origin and layouts would build: one AxisGrid per axis
 * (reference_axis()). Every primal cell is the image of its reference cell,
 * and measures, coordinates and the de Rham maps are integrals over the
 * reference cells with the Jacobian of \f$\Phi\f$ (see MappedGeometry), so
 * the tangents and normals of curved edges and faces change from one
 * quadrature point to the next. Derived classes give \f$\Phi\f$ and its
 * Jacobian: AnalyticGeometry (a smooth function) and PolynomialGeometry
 * (continuous piecewise polynomials, one per primal \f$n\f$-cell).
 *
 * **Dual placement.** With DualPlacement::ReferenceCentre (the default) the
 * dual vertex of a primal \f$n\f$-cell is the image of its reference
 * centre, and every dual cell is the image of its reference dual cell. With
 * DualPlacement::Barycentric the dual vertex is the barycentre of the
 * (curved) primal \f$n\f$-cell, and a dual \f$k\f$-cell is made of one
 * multilinear patch per primal \f$n\f$-cell it crosses, whose corners are
 * the barycentres of the primal cells between its primal partner and that
 * \f$n\f$-cell (the dual edge across a face goes from the barycentre of one
 * cell through the barycentre of the face to the barycentre of the other).
 * Barycentric dual cells close up exactly (Stokes' theorem holds on them),
 * but at a curved boundary they lie on the polyhedral surface through the
 * barycentres of the boundary faces, so the dual \f$n\f$-cells tile that
 * surface rather than the curved domain. The interpolant and
 * ProxyReconstruction read dual vertices at the reference centres in both
 * placements (an \f$O(h^2)\f$ offset with barycentric placement).
 *
 * **Periodic axes.** On a periodic axis \f$a\f$ the map is shift periodic,
 * \f$\Phi(\hat x + L_a e_a) = \Phi(\hat x) + s_a\f$ (period_shift()), zero
 * for a closed map such as the angle of an annulus.
 *
 * **Orthogonal maps.** A map declared orthogonal (ReferenceGrid::orthogonal,
 * checked on creation) has \f$J = R\,\mathrm{diag}(h_1, \dots, h_n)\f$
 * with \f$R\f$ the unit tangents of the coordinate lines (the grid frame)
 * and \f$h_a\f$ the Lamé coefficients. It takes the diagonal Hodge star,
 * with materials (pair_average()), whose diagonal tensor components act
 * along the grid frame (see Material). The interior product,
 * VelocityGradient and ProxyReconstruction then use the metric in closed
 * form: \f$J^{-1} = \mathrm{diag}(h)^{-2} J^T\f$, \f$\det J = \prod_a h_a\f$.
 *
 * Not implemented yet on these geometries (they throw TypeError): materials
 * of the diagonal star on non-orthogonal maps (use the Galerkin, discrete
 * geometric or metric-averaged star) and the high-order Hodge star. The
 * extrusion interior product and VelocityGradient run on
 * reference_geometry().
 *
 * @tparam Dim Grid dimension (1, 2 or 3).
 */
template <int Dim>
class GridMappedGeometry : public declib::MappedGeometry {
public:
    ~GridMappedGeometry() override;

    /// @brief The reference grid along @p axis.
    [[nodiscard]] const AxisGrid& reference_axis(int axis) const;
    /// @brief Reference extent \f$L_a\f$ along @p axis.
    [[nodiscard]] Real length(int axis) const;
    /// @brief Low corner of the reference box along @p axis.
    [[nodiscard]] Real origin(int axis) const;
    /// @brief The layout of the reference cells along @p axis (AxisLayout::UniformPrimal on periodic axes).
    [[nodiscard]] AxisLayout layout(int axis) const;
    /// @brief The shift \f$s_a = \Phi(\hat x + L_a e_a) - \Phi(\hat x)\f$ of a periodic axis (zero otherwise).
    [[nodiscard]] std::array<Real, Dim> period_shift(int axis) const;
    /// @brief The reference grid and options this geometry was built with.
    [[nodiscard]] const ReferenceGrid<Dim>& reference() const noexcept { return ref_; }
    /**
     * @brief The reference grid as a RectilinearGeometry on the same topology.
     *
     * Its measures are those of the reference cells. The extrusion interior
     * product works on it: cochains do not change under the pull-back, and
     * \f$\Phi^*(i_X \alpha) = i_{\hat X} \Phi^* \alpha\f$ with
     * \f$\hat X = J^{-1} X\f$. Created on first use and kept.
     */
    [[nodiscard]] const RectilinearGeometry<Dim>& reference_geometry() const;

    /**
     * @brief The Jacobian at reference points, smooth from one point of the
     *        grid to the next.
     *
     * The operators that convert between reference and physical velocities
     * (the interior product, VelocityGradient) read \f$J\f$ at the points of
     * the grid. For a smooth map (AnalyticGeometry) that is jacobian(). A
     * piecewise map (PolynomialGeometry) has one Jacobian per element, which
     * jumps across element boundaries by \f$O(h^p)\f$, a first-order error
     * for degree 1, while the positions of corresponding points of
     * neighbouring cells are smooth samples. There the columns of \f$J\f$
     * are sixth-order differences of \f$\Phi\f$ along the reference axes,
     * from the seven points \f$\hat x + m h_b e_b\f$ (centred, shifted
     * inside at non-periodic boundaries; reference spacing \f$h_b\f$).
     * Next to a boundary, where the one-sided differences of a mesh with
     * irregular vertices can turn \f$\det J\f$ over, points at which
     * \f$\det J\f$ is not within a factor of two of that of the adjacent
     * edges take five, three or two points along the axis instead.
     * @param xi Reference coordinates, \f$n\f$ per point.
     * @param J  Row-major \f$n \times n\f$ matrices, one per point.
     */
    void grid_jacobian(std::span<const Real> xi, std::span<Real> J) const;

    /**
     * @brief Barycentre of a primal cell: \f$\int_\sigma x\, dA / |\sigma|\f$.
     * @param axes Axes the cell spans (bit mask; 0 for a vertex).
     * @param index Element index of the cell (ghost indices allowed).
     */
    [[nodiscard]] std::array<Real, Dim> barycentre(unsigned axes, std::array<int, Dim> index) const;

    [[nodiscard]] int physical_dimension() const noexcept override { return Dim; }
    [[nodiscard]] const declib::Topology& topology() const noexcept override;
    [[nodiscard]] DualPlacement dual_placement() const noexcept override { return ref_.dual_placement; }
    [[nodiscard]] const CellField& measure(CellSet cells) const override;
    [[nodiscard]] const CellField& coordinates(Complex complex) const override;
    [[nodiscard]] bool is_orthogonal() const noexcept override { return orthogonal_; }
    void de_rham(const FormFunction& omega, Form& out, Quadrature quad = {}) const override;
    void de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                          Quadrature quad = {}) const override;
    void de_rham_boundary_corners(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                  Quadrature quad = {}) const override;
    /**
     * @brief Evaluates a 0-form at physical points.
     *
     * Each point is first mapped back to reference coordinates (Newton's
     * method on \f$\Phi\f$, started at the nearest dual vertex); the value
     * is then interpolated as on a RectilinearGeometry, multilinearly in
     * reference coordinates. Points outside the domain take the value at
     * the nearest boundary point in reference coordinates.
     */
    [[nodiscard]] std::function<void(std::span<const Real>, std::span<Real>)>
    interpolant(const Form& f) const override;
    void de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad = {}) const override;
    /**
     * @brief Diamond averages of a material on an orthogonal map.
     *
     * The averages of RectilinearGeometry::pair_average() on the reference
     * diamonds, weighted by \f$\det J\f$, with the material evaluated at
     * the images of the quadrature points (of the reference cell centres for
     * a piecewise-constant material). Diagonal tensor components act along
     * the grid frame; a full tensor must be diagonal in it.
     * @throws TypeError on a map that is not orthogonal, and in the cases of
     *         Geometry::pair_average().
     */
    [[nodiscard]] std::unique_ptr<CellField> pair_average(const Material& material, int ks,
                                                          Complex straight_host) const override;

protected:
    /// @param piecewise True if \f$\Phi\f$ is only continuous across primal
    ///        faces: integrals are then split at the primal planes.
    GridMappedGeometry(std::shared_ptr<const Topology<Dim>> topology, const ReferenceGrid<Dim>& ref, bool piecewise,
                       const char* who);
    /// @brief Checks \f$\det J > 0\f$ and the declared orthogonality at the
    ///        reference cell centres; with @p detect_shifts, also measures
    ///        and checks the shift of each periodic axis. Collective.
    void validate(bool detect_shifts);
    /// @brief Shifts of the periodic axes, for derived classes that know them.
    void set_period_shift(int axis, const std::array<Real, Dim>& s) { shifts_[axis] = s; }

    std::shared_ptr<const Topology<Dim>> topology_;
    ReferenceGrid<Dim> ref_;
    std::array<AxisGrid, Dim> axes_;
    std::array<std::array<Real, Dim>, Dim> shifts_{};
    /// The per-axis maps of a separable map (empty otherwise): measures are
    /// then exact products of 1D lengths.
    std::array<std::function<Real(Real)>, Dim> separable_axes_{};
    bool piecewise_ = false;
    bool orthogonal_ = false;
    const char* who_;

private:
    template <int D>
    friend struct GridMappedAccess;

    mutable std::mutex mutex_, bary_mutex_, ref_mutex_;
    mutable std::shared_ptr<const RectilinearGeometry<Dim>> reference_geometry_;
    mutable std::map<std::pair<int, int>, std::unique_ptr<CellField>> measures_;
    mutable std::map<int, std::unique_ptr<CellField>> coordinates_;
    mutable std::map<std::tuple<unsigned, int, int, int>, std::array<Real, Dim>> barycentres_;
};

/**
 * @brief The reference axis grids of a structured mapped geometry, padded to 3 axes.
 *
 * Returns nothing for any other geometry (use axis_grids() for a
 * RectilinearGeometry).
 */
[[nodiscard]] std::optional<std::array<AxisGrid, 3>> reference_axis_grids(const declib::Geometry& geometry);

/**
 * @brief The reference geometry (GridMappedGeometry::reference_geometry()) of
 *        a structured mapped geometry, or null for any other geometry.
 */
[[nodiscard]] const declib::Geometry* reference_geometry(const declib::Geometry& geometry);

/**
 * @brief GridMappedGeometry::grid_jacobian() of a structured mapped
 *        geometry, MappedGeometry::jacobian() of any other.
 */
void grid_jacobian(const declib::MappedGeometry& geometry, std::span<const Real> xi, std::span<Real> J);

} // namespace declib::stag
