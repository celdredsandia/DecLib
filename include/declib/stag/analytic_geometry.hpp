/**
 * @file analytic_geometry.hpp
 * @brief Curvilinear geometry given by an analytic map of a rectilinear reference grid.
 */
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"

namespace declib::stag {

/**
 * @brief Geometry of the image of a rectilinear reference grid under a smooth map.
 *
 * \f$\Phi\f$ is the function given in Options::map, defined on all of
 * \f$\mathbb{R}^n\f$ (the ghost cells beyond a boundary and across a
 * periodic seam are images of reference cells too). Everything else, the
 * reference grid, the dual placement, measures, de Rham maps and the
 * interpolant, is described in GridMappedGeometry. On a periodic axis
 * \f$a\f$ create() measures the shift \f$s_a\f$ of
 * \f$\Phi(\hat x + L_a e_a) = \Phi(\hat x) + s_a\f$ and checks that it is
 * constant, and it checks \f$\det J > 0\f$ at the reference cell centres.
 *
 * Options::orthogonal declares a map whose Jacobian has orthogonal columns,
 * such as a separable stretching \f$x_a = f_a(\hat x_a)\f$ or polar
 * coordinates; create() checks it, and is_orthogonal() then returns true, so
 * the diagonal Hodge star applies, with materials (see GridMappedGeometry).
 *
 * **Separable maps.** separable() builds the map \f$x_a = f_a(\hat x_a)\f$
 * from one increasing function per axis (a stretched rectilinear grid). It
 * is orthogonal with \f$R = I\f$, its measures are the exact products of
 * the 1D lengths \f$f_a(\hat x_1) - f_a(\hat x_0)\f$, and checkpoints write
 * its vertex planes, so XDMF output describes it as a rectilinear mesh.
 *
 * @tparam Dim Grid dimension (1, 2 or 3).
 */
template <int Dim>
class AnalyticGeometry final : public GridMappedGeometry<Dim> {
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
        /// Layout of the reference cells along each axis (AxisLayout); ignored on periodic axes.
        std::array<AxisLayout, Dim> layout = default_layout();
        /// Declare that the columns of the Jacobian are orthogonal (checked by create()).
        bool orthogonal = false;
        /// DualPlacement::ReferenceCentre (default) or DualPlacement::Barycentric (see GridMappedGeometry).
        DualPlacement dual_placement = DualPlacement::ReferenceCentre;
        /// Degree (2 to 5) of the CG interpolant that a checkpoint stores for
        /// loading the mesh without its map. Degree 2 stores only the images
        /// of the reference cell midpoints (`coordinates`); a higher degree
        /// also stores the PolynomialGeometry nodes of that degree, so that a
        /// reloaded mesh keeps the accuracy of the order-6 Galerkin star.
        int checkpoint_degree = 2;

        /// @brief AxisLayout::UniformPrimal on every axis.
        static constexpr std::array<AxisLayout, Dim> default_layout() { return ReferenceGrid<Dim>::default_layout(); }
    };

    /**
     * @brief Attach the image of the reference grid under `options.map` to @p topology.
     *
     * Collective on the topology's communicator.
     * @throws Error for a null topology or map, a negative length, a map
     *         with \f$\det J \le 0\f$ at a reference cell centre, a map that is
     *         not shift periodic on a periodic axis, a map declared
     *         orthogonal whose Jacobian is not, or a checkpoint degree
     *         outside 2 to 5.
     */
    [[nodiscard]] static std::shared_ptr<const AnalyticGeometry> create(std::shared_ptr<const Topology<Dim>> topology,
                                                                        const Options& options);

    /// @brief One axis of a separable map: \f$x_a = f(\hat x_a)\f$.
    struct AxisMap {
        /// The increasing function \f$f\f$ of the reference coordinate. Required.
        std::function<Real(Real)> f;
        /// Its derivative \f$f'\f$; if empty, a sixth-order central difference of @p f.
        std::function<Real(Real)> derivative;
    };

    /**
     * @brief A separable map \f$x_a = f_a(\hat x_a)\f$, one function per axis.
     *
     * Builds Options::map and Options::jacobian from @p axes and declares the
     * map orthogonal; the other fields of @p options (lengths, origin,
     * layout, dual placement) apply as in create(), whose checks it runs. On
     * a periodic axis \f$f_a(\hat x + L_a) - f_a(\hat x)\f$ must be
     * constant. Collective on the topology's communicator.
     * @throws Error for a missing function, \f$f_a' \le 0\f$ at a reference
     *         cell centre, and as create().
     */
    [[nodiscard]] static std::shared_ptr<const AnalyticGeometry>
    separable(std::shared_ptr<const Topology<Dim>> topology, const std::array<AxisMap, Dim>& axes,
              Options options = {});

    /// @brief True for a geometry built by separable().
    [[nodiscard]] bool is_separable() const noexcept { return separable_; }

    /**
     * @brief The physical coordinates of the vertex planes along @p axis of a
     *        separable map: \f$f_a\f$ at the \f$N_a + 1\f$ reference vertices.
     * @throws Error if the map is not separable.
     */
    [[nodiscard]] std::vector<Real> vertex_planes(int axis) const;

    ~AnalyticGeometry() override;

    /// @brief True if Options::jacobian was given (false: finite differences).
    [[nodiscard]] bool has_jacobian() const noexcept;

    /// @brief Options::checkpoint_degree.
    [[nodiscard]] int checkpoint_degree() const noexcept { return checkpoint_degree_; }

    void map(std::span<const Real> xi, std::span<Real> x) const override;
    void jacobian(std::span<const Real> xi, std::span<Real> J) const override;

private:
    AnalyticGeometry(std::shared_ptr<const Topology<Dim>> topology, const Options& options);

    MapFunction map_, jacobian_;
    int checkpoint_degree_;
    bool separable_ = false;
    std::array<AxisMap, Dim> axis_maps_{};
};

} // namespace declib::stag
