/**
 * @file rectilinear_geometry.hpp
 * @brief Cartesian geometry with its own uniform spacing along each axis.
 */
#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/topology.hpp"

namespace declib::stag {

/**
 * @brief Rectilinear (tensor-product) geometry with uniform spacing along each axis.
 *
 * Axis \f$a\f$ has its own spacing \f$h_a\f$, independent of the other
 * axes. Every metric quantity is a product of one-dimensional quantities,
 * one AxisGrid per axis (see axis()). The geometry is orthogonal.
 *
 * Options::layout gives the AxisLayout of each axis (ignored on periodic
 * axes, where both complexes are uniform):
 *
 * - AxisLayout::UniformPrimal (the default): \f$h_a = L_a / N_a\f$, dual
 *   vertices at the centres of the primal cells, and on a non-periodic axis
 *   the dual cells crossing the boundary planes are half cells, so their
 *   measures carry a factor \f$1/2\f$ per such axis.
 * - AxisLayout::UniformDual: \f$h_a = L_a / (N_a + 1)\f$, every dual cell
 *   (its part inside the domain) has width \f$h_a\f$ along the axis, and
 *   the primal cells next to the boundary have width \f$3h_a/2\f$, with
 *   their dual vertex \f$h_a\f$ from the boundary instead of at their
 *   centre.
 * - AxisLayout::ShiftedDual and AxisLayout::ShiftedBoth:
 *   \f$h_a = L_a / N_a\f$ with the vertices next to the walls moved (see
 *   AxisGrid), the layouts on which the high-order Hodge stars get
 *   symmetric wall closures. They need at least 6 cells along the axis.
 *
 * dual_placement() reports Circumcentric: it holds everywhere except in the
 * primal cells next to the walls of a dual-uniform or shifted axis. Equal spacings on every
 * axis give the uniform grid.
 *
 * Mapped (curvilinear) geometries, and stretched spacing along an axis,
 * are not implemented yet.
 *
 * @tparam Dim Grid dimension (1, 2 or 3).
 */
template <int Dim>
class RectilinearGeometry final : public declib::Geometry {
public:
    /// @brief Creation options. The defaults give the unit box with uniform primal cells.
    struct Options {
        std::array<Real, Dim> lengths{}; ///< Domain extent \f$L_a\f$ per axis; zero entries mean 1.
        std::array<Real, Dim> origin{};  ///< Coordinates of the low corner.
        /// Layout of the cells along each axis (AxisLayout); ignored on periodic axes.
        std::array<AxisLayout, Dim> layout = default_layout();

        /// @brief AxisLayout::UniformPrimal on every axis.
        static constexpr std::array<AxisLayout, Dim> default_layout()
        {
            std::array<AxisLayout, Dim> u{};
            u.fill(AxisLayout::UniformPrimal);
            return u;
        }
    };

    /**
     * @brief Attach a rectilinear geometry to @p topology.
     * @throws Error for a null topology, a negative length, or a shifted
     *         layout on an axis with fewer than 6 cells.
     */
    [[nodiscard]] static std::shared_ptr<const RectilinearGeometry>
    create(std::shared_ptr<const Topology<Dim>> topology, const Options& options = {});

    ~RectilinearGeometry() override;

    /// @brief Width \f$h_a\f$ of the uniform cells along @p axis.
    [[nodiscard]] Real spacing(int axis) const;

    /// @brief Domain extent \f$L_a\f$ along @p axis.
    [[nodiscard]] Real length(int axis) const;

    /// @brief Low corner coordinate along @p axis.
    [[nodiscard]] Real origin(int axis) const;

    /// @brief The layout along @p axis (AxisLayout::UniformPrimal on periodic axes).
    [[nodiscard]] AxisLayout layout(int axis) const;

    /// @brief The one-dimensional grid along @p axis.
    [[nodiscard]] const AxisGrid& axis(int axis) const;

    [[nodiscard]] const declib::Topology& topology() const noexcept override;
    [[nodiscard]] DualPlacement dual_placement() const noexcept override { return DualPlacement::Circumcentric; }
    [[nodiscard]] const CellField& measure(CellSet cells) const override;
    [[nodiscard]] const CellField& coordinates(Complex complex) const override;
    [[nodiscard]] bool is_orthogonal() const noexcept override { return true; }
    void de_rham(const FormFunction& omega, Form& out, Quadrature quad = {}) const override;
    void de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                          Quadrature quad = {}) const override;
    void de_rham_boundary_corners(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                                  Quadrature quad = {}) const override;
    [[nodiscard]] std::unique_ptr<CellField> pair_average(const Material& material, int ks,
                                                          Complex straight_host) const override;
    [[nodiscard]] std::function<void(std::span<const Real>, std::span<Real>)>
    interpolant(const Form& f) const override;
    void de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad = {}) const override;

private:
    RectilinearGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options);

    std::shared_ptr<const Topology<Dim>> topology_;
    Options options_;
    std::array<AxisGrid, Dim> axes_;
    mutable std::mutex mutex_;
    mutable std::map<std::pair<int, int>, std::unique_ptr<CellField>> measures_;
    mutable std::map<int, std::unique_ptr<CellField>> coordinates_;
};

/**
 * @brief The axis grids of a rectilinear geometry of any dimension.
 *
 * Entries beyond the geometry's dimension are default AxisGrid values.
 * Kernels use this to read positions and widths without knowing the
 * dimension at compile time.
 *
 * @return The grids, or nothing if @p geometry is not a RectilinearGeometry.
 */
[[nodiscard]] std::optional<std::array<AxisGrid, 3>> axis_grids(const declib::Geometry& geometry);

} // namespace declib::stag
