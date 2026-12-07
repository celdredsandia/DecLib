/**
 * @file analytic_geometry.hpp
 * @brief Curvilinear geometry given by an analytic map of a rectilinear reference grid.
 */
#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>

#include "declib/core/types.hpp"
#include "declib/geometry/mapped_geometry.hpp"
#include "declib/stag/axis_grid.hpp"
#include "declib/stag/topology.hpp"

namespace declib::stag {

/**
 * @brief Geometry of the image of a rectilinear reference grid under a smooth map.
 *
 * The reference grid is the grid a RectilinearGeometry with the same
 * lengths, origin and uniform complexes would build: one AxisGrid per axis
 * (reference_axis()). Every cell, primal or dual, is the image of its
 * reference cell under the map \f$\Phi\f$ given in Options::map (see
 * MappedGeometry): measures, coordinates and the de Rham maps are
 * integrals over the reference cells with the Jacobian of \f$\Phi\f$, so
 * the tangents and normals of curved edges and faces change from one
 * quadrature point to the next.
 *
 * The map is defined on all of \f$\mathbb{R}^n\f$ (the ghost cells beyond a
 * boundary and across a periodic seam are images of reference cells too).
 * On a periodic axis \f$a\f$ the map must satisfy
 * \f$\Phi(\hat x + L_a e_a) = \Phi(\hat x) + s_a\f$ for a constant shift
 * \f$s_a\f$ (period_shift()), zero for a closed map such as the angle of an
 * annulus, \f$L_a e_a\f$ for a periodic perturbation of the identity.
 * create() checks this, and \f$\det J > 0\f$, at the reference cell centres.
 *
 * Options::orthogonal declares a map whose Jacobian has orthogonal columns,
 * such as a separable stretching \f$x_a = f_a(\hat x_a)\f$; create() checks
 * it, and is_orthogonal() then returns true, so the diagonal Hodge star
 * applies. Any other map is not orthogonal, and only metric-free
 * operators work on it until non-diagonal Hodge stars exist.
 *
 * Not implemented yet on this geometry (they throw TypeError): materials
 * (pair_average()), the interior product and the operators built on it,
 * ProxyReconstruction, VelocityGradient and the high-order Hodge star.
 *
 * @tparam Dim Grid dimension (1, 2 or 3).
 */
template <int Dim>
class AnalyticGeometry final : public declib::MappedGeometry {
public:
    /// @brief Creation options.
    struct Options {
        /// \f$\Phi\f$: reference coordinates to physical coordinates, batched (MapFunction). Required.
        MapFunction map;
        /// Its Jacobian, batched (MapFunction). If empty, a sixth-order central
        /// difference of `map` with step \f$2 \cdot 10^{-3} L_a\f$ along axis \f$a\f$.
        MapFunction jacobian;
        std::array<Real, Dim> lengths{}; ///< Reference extent \f$L_a\f$ per axis; zero entries mean 1.
        std::array<Real, Dim> origin{};  ///< Low corner of the reference box.
        /// Complex with uniform reference cells along each axis; ignored on periodic axes.
        std::array<Complex, Dim> uniform = default_uniform();
        /// Declare that the columns of the Jacobian are orthogonal (checked by create()).
        bool orthogonal = false;

        /// @brief Complex::Primal on every axis.
        static constexpr std::array<Complex, Dim> default_uniform()
        {
            std::array<Complex, Dim> u{};
            u.fill(Complex::Primal);
            return u;
        }
    };

    /**
     * @brief Attach the image of the reference grid under `options.map` to @p topology.
     *
     * Collective on the topology's communicator.
     * @throws Error for a null topology or map, a negative length, a map
     *         with \f$\det J \le 0\f$ at a reference cell centre, a map that is
     *         not shift periodic on a periodic axis, or a map declared
     *         orthogonal whose Jacobian is not.
     */
    [[nodiscard]] static std::shared_ptr<const AnalyticGeometry> create(std::shared_ptr<const Topology<Dim>> topology,
                                                                        const Options& options);

    ~AnalyticGeometry() override;

    /// @brief The reference grid along @p axis.
    [[nodiscard]] const AxisGrid& reference_axis(int axis) const;
    /// @brief Reference extent \f$L_a\f$ along @p axis.
    [[nodiscard]] Real length(int axis) const;
    /// @brief Low corner of the reference box along @p axis.
    [[nodiscard]] Real origin(int axis) const;
    /// @brief The complex with uniform reference cells along @p axis (Complex::Primal on periodic axes).
    [[nodiscard]] Complex uniform_complex(int axis) const;
    /// @brief The shift \f$s_a = \Phi(\hat x + L_a e_a) - \Phi(\hat x)\f$ of a periodic axis (zero otherwise).
    [[nodiscard]] std::array<Real, Dim> period_shift(int axis) const;
    /// @brief True if Options::jacobian was given (false: finite differences).
    [[nodiscard]] bool has_jacobian() const noexcept;

    [[nodiscard]] int physical_dimension() const noexcept override { return Dim; }
    void map(std::span<const Real> xi, std::span<Real> x) const override;
    void jacobian(std::span<const Real> xi, std::span<Real> J) const override;

    [[nodiscard]] const declib::Topology& topology() const noexcept override;
    [[nodiscard]] DualPlacement dual_placement() const noexcept override { return DualPlacement::ReferenceCentre; }
    [[nodiscard]] const CellField& measure(CellSet cells) const override;
    [[nodiscard]] const CellField& coordinates(Complex complex) const override;
    [[nodiscard]] bool is_orthogonal() const noexcept override { return orthogonal_; }
    void de_rham(const FormFunction& omega, Form& out, Quadrature quad = {}) const override;
    void de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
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

private:
    AnalyticGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options);
    void validate();

    std::shared_ptr<const Topology<Dim>> topology_;
    Options options_;
    std::array<AxisGrid, Dim> axes_;
    std::array<std::array<Real, Dim>, Dim> shifts_{};
    bool orthogonal_ = false;
    mutable std::mutex mutex_;
    mutable std::map<std::pair<int, int>, std::unique_ptr<CellField>> measures_;
    mutable std::map<int, std::unique_ptr<CellField>> coordinates_;
};

} // namespace declib::stag
