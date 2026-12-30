/**
 * @file weighted_mass.hpp
 * @brief The mass matrix of a Hodge star weighted by a 0-form.
 */
#pragma once

#include <memory>
#include <string>

#include "declib/geometry/material.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/operators/hodge_star.hpp"

namespace declib {

/**
 * @brief The mass matrix of a Hodge star with a weight at every vertex:
 *        \f$(w, a) \mapsto M[w]\, a = \sum_v w_v M_v\, a\f$ for a 0-form
 *        \f$w\f$ and a \f$k\f$-form \f$a\f$ on the primal complex.
 *
 * The star's mass matrix \f$M\f$ (\f$a^T M b\f$ approximates
 * \f$\int a \wedge \star b\f$) is split into symmetric positive
 * semidefinite matrices, one per vertex, each of which reads the forms
 * near its vertex. So
 * - \f$M[1] = M\f$ to round-off;
 * - \f$M[w]\f$ is symmetric, and positive semidefinite for \f$w \ge 0\f$
 *   (positive definite for \f$w > 0\f$);
 * - its transpose in the weight (transpose_left()),
 *   \f$(a, b) \mapsto \rho_v = a^T M_v\, b\f$, is the energy density
 *   \f$a \cdot b\,dV\f$ integrated around the vertices: it sums to
 *   \f$a^T M b\f$ and \f$\rho(a, a) \ge 0\f$ at every vertex.
 *
 * It is what a dissipative bracket needs to divide by the temperature with
 * a star that is not diagonal: with \f$w = 1/T\f$ and \f$T\f$ at the
 * vertices, \f$\sum_v T_v \frac1{T_v} M_v = M\f$ exactly.
 *
 * With \f$M = \sum_q s_q s_q^T\f$ a sum of squares at places \f$q\f$ of the
 * grid and \f$\theta_{qv} \ge 0\f$, \f$\sum_v \theta_{qv} = 1\f$, the share
 * of vertex \f$v\f$ in the place, \f$M_v = \sum_q \theta_{qv} s_q s_q^T\f$.
 * The squares of each scheme:
 * - HodgeScheme::Diagonal: the cells, shared equally by their vertices;
 * - HodgeScheme::Galerkin (every order): the quadrature points, with the
 *   multilinear hats of the vertices of their cell. Applied without
 *   assembling a matrix, by the kernel of HodgeOptions::matrix_free, which
 *   needs a topology stencil width of the order plus one;
 * - HodgeScheme::Collocation: the staggered points. Where the metric couples
 *   the components, MetricStencil::Split and MetricStencil::Collocated
 *   have the factors of the metric at each point; MetricStencil::Averaged
 *   is split into pairs of points, which works while its point stencil is
 *   diagonally dominant (moderately skewed grids);
 * - HodgeScheme::MetricAveraged and HodgeScheme::DiscreteGeometric: pairs
 *   of cells, while the mass matrix is diagonally dominant.
 *
 * Bilinear with exact partial applications and transposes, so that it can
 * be used and differentiated in expression graphs. The metric is on the
 * primal side whatever HodgeOptions::sparse_from says.
 */
class WeightedMass final : public BilinearOperator {
public:
    /**
     * @brief The weighted mass matrix of the star of @p options on @p space.
     * @param space Scalar-valued forms hosted on the primal complex, straight or twisted.
     * @param options The star; cross-paired variants give their mass matrix.
     * @param material The material inside the star, or null.
     * @throws TypeError for other spaces, for HodgeScheme::HighOrder (use the
     *         collocation star, which has the same matrix as
     *         HighOrderVariant::Sbp on orthogonal grids), where the matrix is
     *         no such sum of squares, and as HodgeStar::create().
     */
    [[nodiscard]] static std::shared_ptr<const WeightedMass> create(SpacePtr space, const HodgeOptions& options = {},
                                                                    MaterialPtr material = nullptr);
    ~WeightedMass() override;

    /// @brief The 0-forms of the weight, on the primal vertices.
    [[nodiscard]] const SpacePtr& left() const noexcept override;
    /// @brief The space of the forms.
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    /// @brief right(): the result is a covector in the layout of the forms, as that of a mass matrix.
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    /// @brief \f$c = M[w]\, a\f$.
    void apply(const Form& w, const Form& a, Form& c) const override;
    /// @brief The density \f$\rho_v = a^T M_v\, b\f$, the transpose in the weight.
    void density(const Form& a, const Form& b, Form& rho) const;
    [[nodiscard]] OpPtr fix_left(const Form& w) const override;
    [[nodiscard]] OpPtr fix_right(const Form& a) const override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    // The stars whose squares are pairs of cells have statements; the
    // collocation star applies its two factors as matrices and the Galerkin
    // star its quadrature kernel.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

    /// @cond INTERNAL
    struct Impl;
    /// @endcond

private:
    explicit WeightedMass(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace declib
