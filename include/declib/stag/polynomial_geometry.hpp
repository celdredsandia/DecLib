/**
 * @file polynomial_geometry.hpp
 * @brief Curvilinear geometry given by continuous piecewise-polynomial (CG) coordinates, and vertex coordinates.
 */
#pragma once

#include <array>
#include <memory>
#include <span>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/stag/grid_mapped_geometry.hpp"

namespace declib::stag {

/**
 * @brief Geometry whose map is a continuous Lagrange polynomial of degree
 *        1 to 5 on each primal \f$n\f$-cell (CG coordinates).
 *
 * On the reference cell \f$[x_e, x_{e+1}]\f$ of each axis, with local
 * coordinate \f$t \in [0, 1]\f$, the map is the tensor-product Lagrange
 * interpolant of its nodes at \f$t_j\f$: \f$\{0, 1\}\f$ for degree 1,
 * \f$\{0, \tfrac12, 1\}\f$ for degree 2 and the \f$p + 1\f$ Gauss–Lobatto
 * points for degrees 3 to 5:
 * \f$\{0, \tfrac12 \mp \tfrac{1}{2\sqrt5}, 1\}\f$ for degree 3,
 * \f$\{0, \tfrac12 \mp \tfrac12\sqrt{3/7}, \tfrac12, 1\}\f$ for degree 4 and
 * \f$\{0, \tfrac12 \mp \tfrac12\sqrt{1/3 + 2\sqrt7/21},
 * \tfrac12 \mp \tfrac12\sqrt{1/3 - 2\sqrt7/21}, 1\}\f$ for degree 5
 * (sorted). Coordinates of degree \f$p\f$ represent a smooth domain to
 * \f$O(h^{p+1})\f$, so degrees 4 and 5 match the order-6 Galerkin star
 * (HodgeOptions::mgd()). Neighbouring cells share the nodes of their common face, so
 * the map is continuous and the grid is watertight; its Jacobian jumps
 * across primal faces, and integrals over dual cells are split there.
 * Degree 1 gives straight edges and multilinear (in 3D bilinear, possibly
 * non-planar) faces; VertexGeometry builds it from vertex coordinates.
 *
 * **Nodes.** The node grid has \f$p N_a + 1\f$ nodes along axis \f$a\f$ (\f$p\f$
 * the degree), including the last plane of a periodic axis, and node
 * \f$(i, j, k)\f$ sits at reference coordinates
 * (reference_nodes(0)[i], reference_nodes(1)[j], reference_nodes(2)[k]).
 * Arrays of nodes hold \f$n\f$ coordinates per node with \f$i\f$ varying
 * fastest, then \f$j\f$, then \f$k\f$. On a periodic axis the last plane is
 * the first one shifted by a constant vector \f$s_a\f$ (period_shift()):
 * zero for a closed grid such as an annulus. Every rank holds all nodes.
 *
 * **Ghost cells.** Beyond a non-periodic boundary the map is extended by
 * point reflection through the boundary,
 * \f$\Phi(\hat x) = 2\Phi(\hat x_w) - \Phi(\hat x^*)\f$, with \f$\hat x_w\f$
 * the foot of \f$\hat x\f$ on the boundary plane and \f$\hat x^*\f$ its mirror
 * image: continuous with a continuous Jacobian across the boundary, and
 * the mirror image of the interior for affine maps (as on a
 * RectilinearGeometry).
 *
 * **Not orthogonal.** The cells of a CG interpolant are orthogonal only up
 * to the interpolation error, even for the interpolant of an orthogonal map,
 * so a PolynomialGeometry is never declared orthogonal (is_orthogonal() is
 * false in 2D and 3D) and takes the Galerkin, discrete geometric or
 * metric-averaged Hodge star. Declare an orthogonal map as an
 * AnalyticGeometry.
 *
 * @tparam Dim Grid dimension (1, 2 or 3).
 */
template <int Dim>
class PolynomialGeometry final : public GridMappedGeometry<Dim> {
public:
    /// @brief Creation options.
    struct Options {
        int degree = 2;                  ///< Polynomial degree \f$p\f$ of the coordinates: 1 to 5.
        std::array<Real, Dim> lengths{}; ///< Reference extent \f$L_a\f$ per axis; zero entries mean 1.
        std::array<Real, Dim> origin{};  ///< Low corner of the reference box.
        /// Layout of the reference cells along each axis (AxisLayout); ignored on periodic axes.
        std::array<AxisLayout, Dim> layout = default_layout();
        /// DualPlacement::ReferenceCentre (default) or DualPlacement::Barycentric (see GridMappedGeometry).
        DualPlacement dual_placement = DualPlacement::ReferenceCentre;

        /// @brief AxisLayout::UniformPrimal on every axis.
        static constexpr std::array<AxisLayout, Dim> default_layout() { return ReferenceGrid<Dim>::default_layout(); }
    };

    /**
     * @brief Build the geometry from its node coordinates.
     * @param topology The structured complex.
     * @param nodes All node coordinates (see the class description), the same on every rank.
     * @param options Degree and reference grid.
     * @throws Error for a degree outside 1 to 5, a node array of the
     *         wrong size, a periodic axis whose last node plane is not the
     *         first one shifted by a constant vector, \f$\det J \le 0\f$ at a
     *         reference cell centre.
     */
    [[nodiscard]] static std::shared_ptr<const PolynomialGeometry>
    create(std::shared_ptr<const Topology<Dim>> topology, std::span<const Real> nodes, const Options& options = {});

    /**
     * @brief Build the geometry by interpolating a map at the nodes.
     *
     * Evaluates @p map (batched, see MapFunction) at the reference nodes and
     * calls create(). The result reproduces maps that are polynomials of
     * the degree in each reference coordinate exactly.
     */
    [[nodiscard]] static std::shared_ptr<const PolynomialGeometry>
    interpolate(std::shared_ptr<const Topology<Dim>> topology, const MapFunction& map, const Options& options = {});

    /// @brief Reference positions of the \f$pN + 1\f$ nodes along an axis of @p grid.
    [[nodiscard]] static std::vector<Real> reference_nodes(const AxisGrid& grid, int degree);

    ~PolynomialGeometry() override;

    /// @brief The polynomial degree \f$p\f$.
    [[nodiscard]] int degree() const noexcept { return degree_; }
    /// @brief Number of nodes along each axis, \f$p N_a + 1\f$.
    [[nodiscard]] const std::array<int, Dim>& node_counts() const noexcept { return counts_; }
    /// @brief All node coordinates (see the class description).
    [[nodiscard]] const std::vector<Real>& nodes() const noexcept { return nodes_; }
    /// @brief Reference positions of the nodes along @p axis.
    [[nodiscard]] std::vector<Real> reference_nodes(int axis) const;

    void map(std::span<const Real> xi, std::span<Real> x) const override;
    void jacobian(std::span<const Real> xi, std::span<Real> J) const override;

private:
    PolynomialGeometry(std::shared_ptr<const Topology<Dim>> topology, std::span<const Real> nodes,
                       const Options& options);
    void eval(const Real* xi, Real* x, Real* J, int depth) const;

    int degree_;
    std::array<int, Dim> counts_{};
    std::vector<Real> nodes_;
    std::vector<Real> t_; // local node positions in [0, 1]
};

/**
 * @brief Geometry from vertex coordinates: a PolynomialGeometry of degree 1.
 *
 * Cells are multilinear in reference coordinates: straight edges, planar
 * faces in 2D and bilinear (ruled) faces in 3D, so the grid is watertight.
 */
template <int Dim>
struct VertexGeometry {
    /**
     * @brief Build the geometry from the coordinates of the primal vertices.
     * @param topology The structured complex.
     * @param vertices \f$n\f$ coordinates per vertex, for the \f$N_a + 1\f$
     *        vertex planes of every axis (including the last plane of a
     *        periodic axis), \f$i\f$ varying fastest; the same on every rank.
     * @param reference The reference grid and options.
     * @throws Error as PolynomialGeometry::create().
     * @throws TypeError if @p reference declares the map orthogonal (in 2D
     *         and 3D): only an AnalyticGeometry can be orthogonal.
     */
    [[nodiscard]] static std::shared_ptr<const PolynomialGeometry<Dim>>
    create(std::shared_ptr<const Topology<Dim>> topology, std::span<const Real> vertices,
           const ReferenceGrid<Dim>& reference = {});
};

} // namespace declib::stag
