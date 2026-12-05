/**
 * @file uniform_geometry.hpp
 * @brief Uniformly spaced Cartesian geometry on a structured topology.
 */
#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"
#include "declib/stag/topology.hpp"

namespace declib::stag {

/**
 * @brief Constant spacing \f$h_i = L_i / N_i\f$ along each axis.
 *
 * Orthogonal, with circumcentric (equivalently barycentric) dual vertices
 * at element centres. On a non-periodic axis the dual cells crossing the
 * boundary planes are half cells, so their measures carry a factor
 * \f$1/2\f$ per such axis.
 *
 * Rectilinear (tensor-product spacing) and mapped (curvilinear) geometries
 * are not implemented yet; they will share this interface.
 *
 * @tparam Dim Grid dimension (1, 2 or 3).
 */
template <int Dim>
class UniformGeometry final : public declib::Geometry {
public:
    /// @brief Creation options.
    struct Options {
        std::array<Real, Dim> lengths{}; ///< Domain extent \f$L_i\f$ per axis; zero entries mean 1.
        std::array<Real, Dim> origin{};  ///< Coordinates of the low corner.
    };

    /// @brief Attach a uniform geometry to @p topology.
    [[nodiscard]] static std::shared_ptr<const UniformGeometry>
    create(std::shared_ptr<const Topology<Dim>> topology, const Options& options = {});

    ~UniformGeometry() override;

    /// @brief Spacing \f$h_i\f$ along @p axis.
    [[nodiscard]] Real spacing(int axis) const;

    /// @brief Domain extent \f$L_i\f$ along @p axis.
    [[nodiscard]] Real length(int axis) const;

    /// @brief Low corner coordinate along @p axis.
    [[nodiscard]] Real origin(int axis) const;

    [[nodiscard]] const declib::Topology& topology() const noexcept override;
    [[nodiscard]] DualPlacement dual_placement() const noexcept override { return DualPlacement::Circumcentric; }
    [[nodiscard]] const CellField& measure(CellSet cells) const override;
    [[nodiscard]] const CellField& coordinates(Complex complex) const override;
    [[nodiscard]] bool is_orthogonal() const noexcept override { return true; }
    void de_rham(const FormFunction& omega, Form& out, Quadrature quad = {}) const override;
    void de_rham_boundary(const FormFunction& omega, const BoundaryRegion& region, Form& out,
                          Quadrature quad = {}) const override;
    [[nodiscard]] std::unique_ptr<CellField> pair_average(const Material& material, int ks,
                                                          Complex straight_host) const override;
    [[nodiscard]] std::function<void(std::span<const Real>, std::span<Real>)>
    interpolant(const Form& f) const override;
    void de_rham_exterior(const FormFunction& omega, const Form& form, Vec ext, Quadrature quad = {}) const override;

private:
    UniformGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options);

    std::shared_ptr<const Topology<Dim>> topology_;
    Options options_;
    mutable std::mutex mutex_;
    mutable std::map<std::pair<int, int>, std::unique_ptr<CellField>> measures_;
    mutable std::map<int, std::unique_ptr<CellField>> coordinates_;
};

} // namespace declib::stag
